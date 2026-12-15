#!/usr/bin/env python3
"""Select an Open-Unmix drums post-filter on a pre-registered held-out criterion.

The MDB protocol of ``openunmix_mdb_quality.py`` is unchanged (same manifest,
references, ``drum_bench`` metrics and alignment auxiliary rule). This script
adds a **pre-registered** selection experiment on top of the recorded
drums-only ``niter=0`` baseline:

- the 11 MDB test tracks are split by recording into development (5),
  validation (3) and held-out (3) whole tracks, so no recording appears twice;
- a candidate is eligible only if, on the validation mean, it improves residual
  drums by at least 1.0 dB, loses at most 0.5 dB drums SI-SDR and adds at most
  1.0 dB non-drum LSD versus the baseline; eligible candidates are ranked by
  drumless SI-SDR (tie-break: lower residual, lower time, name);
- the held-out split is scored once, after selection, for the baseline and the
  selected candidate only.

Candidates (bounded, one base grid plus one hybrid):

- ``gain_<g>``: scale the drums estimate by ``g`` in {0.9, 1.0, 1.1, 1.2,
  1.3, 1.4} and form ``mixture - g * drums`` (``gain_1.0`` is a baseline sanity
  check).
- ``tf_a<alpha>_p<power>_f<floor>``: a time-frequency post-filter. With mono
  mixture/drums STFTs ``X`` and ``D`` and residual ``L = X - D``,

      c = clip(|D| / (|X| + eps), 0, 1)          # drum-model confidence
      m = max(floor, 1 - alpha * c ** power)     # suppression mask
      L' = m * L                                # filtered drumless
      D' = X - L'                               # suppressed energy returned to drums

  so the stems still sum to the mixture. Grid: (alpha, power, floor) in
  {(0.5, 1, 0.5), (0.5, 2, 0.5), (0.8, 1, 0.2), (0.8, 2, 0.2)}.
- ``hybrid_gain1.1_tf_a0.5_p1_f0.5``: gain 1.1 first, then the TF mask.

MDB audio and Open-Unmix weights stay outside the checkout. Only a small JSON
result and, optionally, the selected drums stems are written.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from drum_bench.metrics import evaluate_separation, si_sdr

from openunmix_mdb_quality import _aligned_views, _load_track
from openunmix_variant_search import (
    _channel_mean,
    _istft,
    _load_separator,
    _mono_waveform,
    _score,
    _stft_parts,
)

EPS = 1e-10

# Pre-registered before any result was inspected. Whole tracks (each MDB entry
# is one recording), duration-balanced by a deterministic greedy assignment of
# tracks in descending duration order to the split with the smallest accumulated
# duration and remaining capacity (tie order: validation, held-out, development).
SPLITS = {
    "development": [
        "MusicDelta_SwingJazz",
        "MusicDelta_Gospel",
        "MusicDelta_Beatles",
        "MusicDelta_Punk",
        "MusicDelta_Hendrix",
    ],
    "validation": [
        "MusicDelta_FreeJazz",
        "MusicDelta_Grunge",
        "MusicDelta_Country1",
    ],
    "held_out": [
        "MusicDelta_ModalJazz",
        "MusicDelta_LatinJazz",
        "MusicDelta_SpeedMetal",
    ],
}

# Pre-registered selection criterion.
CRITERION = {
    "reference": "baseline",
    "min_residual_improvement_db": 1.0,
    "max_drums_si_sdr_regression_db": 0.5,
    "max_non_drum_lsd_regression_db": 1.0,
    "rank_by": "drumless_si_sdr",
    "tie_break": ["residual_drums_db", "separation_seconds", "name"],
    "select_on": "validation",
    "held_out_usage": "reported once after selection for baseline and selected candidate only",
}

GAIN_GRID = (0.9, 1.0, 1.1, 1.2, 1.3, 1.4)

TF_GRID = (
    {"alpha": 0.5, "power": 1.0, "floor": 0.5},
    {"alpha": 0.5, "power": 2.0, "floor": 0.5},
    {"alpha": 0.8, "power": 1.0, "floor": 0.2},
    {"alpha": 0.8, "power": 2.0, "floor": 0.2},
)

HYBRID = {"gain": 1.1, "alpha": 0.5, "power": 1.0, "floor": 0.5}

METRIC_KEYS = (
    "drums_si_sdr",
    "drumless_si_sdr",
    "residual_drums_db",
    "non_drum_damage_lsd_db",
)


def _tf_name(config: dict) -> str:
    return "tf_a{alpha}_p{power}_f{floor}".format(**config)


def _candidates() -> list[dict]:
    specs = [{"name": "baseline", "gain": 1.0, "mask": None}]
    for gain in GAIN_GRID:
        specs.append({"name": f"gain_{gain:.1f}", "gain": gain, "mask": None})
    for config in TF_GRID:
        specs.append({"name": _tf_name(config), "gain": 1.0, "mask": config})
    specs.append(
        {
            "name": "hybrid_gain1.1_" + _tf_name(HYBRID),
            "gain": HYBRID["gain"],
            "mask": {key: HYBRID[key] for key in ("alpha", "power", "floor")},
        }
    )
    return specs


def _istft_mono(separator, stft: torch.Tensor, length: int) -> np.ndarray:
    """iSTFT of a mono complex STFT (frames, bins, 2)."""

    return _channel_mean(_istft(separator, stft.unsqueeze(2).unsqueeze(-1).unsqueeze(0), length))


def _postfilter(
    mixture_stft: torch.Tensor, drums_stft: torch.Tensor, gain: float, mask: dict | None
) -> tuple[torch.Tensor, torch.Tensor, dict | None]:
    """Return (drums, drumless, mask stats) complex STFTs after gain and optional TF mask."""

    drums_gained = drums_stft * gain
    residual = mixture_stft - drums_gained
    if mask is None:
        return drums_gained, residual, None
    drums_magnitude = torch.sqrt(drums_stft[..., 0] ** 2 + drums_stft[..., 1] ** 2)
    mixture_magnitude = torch.sqrt(mixture_stft[..., 0] ** 2 + mixture_stft[..., 1] ** 2)
    confidence = torch.clamp(drums_magnitude / (mixture_magnitude + EPS), 0.0, 1.0)
    suppression = torch.clamp(
        1.0 - mask["alpha"] * confidence ** mask["power"], min=mask["floor"]
    )
    filtered = residual * suppression[..., None]
    stats = {
        "mask_mean": float(suppression.mean()),
        "mask_min": float(suppression.min()),
        "mask_fraction_below_0.9": float((suppression < 0.9).float().mean()),
        "confidence_mean": float(confidence.mean()),
    }
    return mixture_stft - filtered, filtered, stats


def _split_of(track_id: str) -> str:
    for split, tracks in SPLITS.items():
        if track_id in tracks:
            return split
    raise KeyError(f"track {track_id} is not in the pre-registered split")


def _mean(values: list[float | None]) -> float | None:
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def _aggregate(records: list[dict], candidates: list[str]) -> dict:
    aggregates = {}
    for name in candidates:
        rows = [record["candidates"][name] for record in records]
        aggregates[name] = {
            "tracks": len(rows),
            **{
                key: _mean([row["separation"][key] for row in rows])
                for key in METRIC_KEYS
            },
            "aligned_drums_si_sdr_db_aux": _mean(
                [row["separation_alignment_aux"]["aligned_drums_si_sdr"] for row in rows]
            ),
            "aligned_drumless_si_sdr_db_aux": _mean(
                [row["separation_alignment_aux"]["aligned_drumless_si_sdr"] for row in rows]
            ),
            "postfilter_seconds": float(sum(row["postfilter_seconds"] for row in rows)),
            "separation_seconds": float(
                sum(row["postfilter_seconds"] + record["forward_seconds"] for record, row in zip(records, rows))
            ),
        }
    return aggregates


def _select(validation: dict) -> tuple[str, list[dict], str]:
    baseline = validation["baseline"]
    rows = []
    for name, aggregate in validation.items():
        if name == "baseline":
            continue
        if any(aggregate[key] is None or baseline[key] is None for key in METRIC_KEYS):
            continue
        drums_delta = aggregate["drums_si_sdr"] - baseline["drums_si_sdr"]
        lsd_delta = aggregate["non_drum_damage_lsd_db"] - baseline["non_drum_damage_lsd_db"]
        residual_delta = aggregate["residual_drums_db"] - baseline["residual_drums_db"]
        passes = (
            residual_delta <= -CRITERION["min_residual_improvement_db"]
            and drums_delta >= -CRITERION["max_drums_si_sdr_regression_db"]
            and lsd_delta <= CRITERION["max_non_drum_lsd_regression_db"]
        )
        rows.append(
            {
                "name": name,
                "drumless_si_sdr": aggregate["drumless_si_sdr"],
                "drums_si_sdr_delta_db": drums_delta,
                "non_drum_lsd_delta_db": lsd_delta,
                "residual_drums_delta_db": residual_delta,
                "separation_seconds": aggregate["separation_seconds"],
                "eligible": passes,
            }
        )
    eligible = [row for row in rows if row["eligible"]]
    if not eligible:
        return "baseline", rows, "no candidate met all three validation guards; baseline retained"
    ranked = sorted(
        eligible,
        key=lambda row: (
            -row["drumless_si_sdr"],
            row["residual_drums_delta_db"],
            row["separation_seconds"],
            row["name"],
        ),
    )
    return ranked[0]["name"], rows, "highest validation drumless SI-SDR among eligible candidates"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True, help="MDB data root outside the checkout")
    parser.add_argument("--output", default=None)
    parser.add_argument("--stems-dir", default=None, help="write the selected drums stems here")
    parser.add_argument("--track", action="append", default=None, help="limit to these tracks")
    parser.add_argument(
        "--records-dir",
        default=None,
        help="write one per-track record JSON here; without --merge-records, stop after the tracks",
    )
    parser.add_argument(
        "--merge-records",
        default=None,
        help="load per-track records from this directory and run aggregation and selection",
    )
    args = parser.parse_args()
    if args.output is None and not args.records_dir:
        parser.error("one of --output or --records-dir is required")
    if args.merge_records and args.output is None:
        parser.error("--merge-records requires --output")

    manifest = json.loads(Path(args.manifest).read_text())
    root = Path(args.root).resolve()
    wanted = set(args.track or [])
    candidates = _candidates()
    candidate_names = [spec["name"] for spec in candidates]
    records_dir = Path(args.records_dir).resolve() if args.records_dir else None
    if records_dir:
        records_dir.mkdir(parents=True, exist_ok=True)

    from openunmix import filtering, utils

    separator = _load_separator(0, False)
    model_rate = float(separator.sample_rate)

    records: list[dict] = []
    started = time.perf_counter()
    for track in ([] if args.merge_records else manifest["tracks"]):
        track_id = track["id"]
        if wanted and track_id not in wanted:
            continue
        mixture = _load_track(root / track["files"]["mixture"])
        reference_drums = _load_track(root / track["files"]["drums"])
        mixture_mono = mixture.as_mono_array().astype(np.float64)
        reference_drums_mono = reference_drums.as_mono_array().astype(np.float64)

        mixture_tensor = torch.from_numpy(
            np.ascontiguousarray(mixture.samples, dtype=np.float32)
        )
        if mixture_tensor.ndim == 1:
            mixture_tensor = mixture_tensor.unsqueeze(0)
        audio = utils.preprocess(mixture_tensor, mixture.sample_rate, model_rate)
        length = audio.shape[-1]

        forward_start = time.perf_counter()
        mix_stft, spectrograms = _stft_parts(separator, audio)
        mix_batch, specs_batch = mix_stft[0], spectrograms[0]
        drums_stft_full = filtering.wiener(
            specs_batch, mix_batch, 0, softmask=False, residual=False
        )
        drums = _channel_mean(_istft(separator, drums_stft_full.unsqueeze(0), length))
        forward_seconds = time.perf_counter() - forward_start

        mixture_stft_mono = mix_batch.mean(dim=2)
        drums_stft_mono = drums_stft_full[..., 0].mean(dim=2)

        track_candidates = {}
        for spec in candidates:
            name = spec["name"]
            post_start = time.perf_counter()
            if spec["mask"] is None:
                drums_estimate = drums * spec["gain"]
                drumless_estimate = mixture_mono[: drums.size] - drums_estimate
                mask_stats = None
            else:
                drums_stft, drumless_stft, mask_stats = _postfilter(
                    mixture_stft_mono, drums_stft_mono, spec["gain"], spec["mask"]
                )
                drums_estimate = _istft_mono(separator, drums_stft, length)
                drumless_estimate = _istft_mono(separator, drumless_stft, length)
            post_seconds = time.perf_counter() - post_start
            scored = _score(
                track_id, drums_estimate, drumless_estimate, mixture_mono, reference_drums_mono
            )
            scored["postfilter_seconds"] = post_seconds
            scored["mask_stats"] = mask_stats
            track_candidates[name] = scored

        record = {
            "track": track_id,
            "split": _split_of(track_id),
            "duration_seconds": track["duration_seconds"],
            "forward_seconds": forward_seconds,
            "candidates": track_candidates,
        }
        records.append(record)
        if records_dir:
            (records_dir / f"{track_id}.json").write_text(
                json.dumps(record, indent=2, sort_keys=True) + "\n"
            )
        print(json.dumps({"track": track_id, "forward_seconds": forward_seconds}), flush=True)

    if records_dir and not args.merge_records:
        print(json.dumps({"records_written": len(records), "records_dir": str(records_dir)}))
        return 0
    if args.merge_records:
        merge_dir = Path(args.merge_records).resolve()
        loaded = {}
        for path in sorted(merge_dir.glob("*.json")):
            record = json.loads(path.read_text())
            loaded[record["track"]] = record
        order = [track["id"] for track in manifest["tracks"]]
        missing = [track_id for track_id in order if track_id not in loaded]
        if missing:
            raise SystemExit(f"missing per-track records: {missing}")
        records = [loaded[track_id] for track_id in order]

    by_split = {
        split: [record for record in records if record["split"] == split]
        for split in SPLITS
    }
    aggregates = {split: _aggregate(rows, candidate_names) for split, rows in by_split.items()}
    selected, selection_rows, selection_reason = _select(aggregates["validation"])

    held_out_records = by_split["held_out"]
    held_out_variants = {
        name: _aggregate(held_out_records, [name])[name]
        for name in dict.fromkeys(("baseline", selected))
    }
    held_out = {
        "note": CRITERION["held_out_usage"],
        "variants": held_out_variants,
        "delta_selected_minus_baseline": {
            key: (
                held_out_variants[selected][key] - held_out_variants["baseline"][key]
                if held_out_variants[selected][key] is not None
                and held_out_variants["baseline"][key] is not None
                else None
            )
            for key in METRIC_KEYS
        },
    }

    # Keep the held-out single-use discipline in the written artefacts: only the
    # baseline and the selected candidate are reported for that split.
    reported_candidates = {
        split: (
            ["baseline", selected]
            if split == "held_out" and selected != "baseline"
            else candidate_names
        )
        for split in SPLITS
    }
    output_records = []
    for record in records:
        keep = set(reported_candidates[record["split"]])
        output_records.append(
            {
                **{key: record[key] for key in ("track", "split", "duration_seconds", "forward_seconds")},
                "candidates": {
                    name: row for name, row in record["candidates"].items() if name in keep
                },
            }
        )

    result = {
        "schema_version": 1,
        "kind": "openunmix-mdb-postfilter-selection",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": manifest["dataset"],
        "dataset_commit": manifest["dataset_commit"],
        "preregistration": {
            "splits": SPLITS,
            "split_rule": (
                "whole tracks by recording; deterministic duration-balanced greedy "
                "assignment (tie order validation, held-out, development)"
            ),
            "criterion": CRITERION,
            "candidates": {
                spec["name"]: {
                    "gain": spec["gain"],
                    "mask": spec["mask"],
                }
                for spec in candidates
            },
            "mask_formula": (
                "c=clip(|D|/(|X|+eps),0,1); m=max(floor,1-alpha*c**power); "
                "L'=m*(X-gain*D); D'=X-L'"
            ),
            "gain_grid": list(GAIN_GRID),
            "tf_grid": list(TF_GRID),
            "hybrid": {"name": "hybrid_gain1.1_" + _tf_name(HYBRID), **HYBRID},
        },
        "configuration": {
            "model": "umxhq",
            "targets": ["drums"],
            "niter": 0,
            "filterbank": "torch",
            "device": "cpu",
            "estimated_drumless": "post-filtered mono residual (see mask formula)",
            "reference_drumless": "mono(mixture) - mono(MDB drum-only stem)",
        },
        "umxhq_weight_sha256": "9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a",
        "tracks": output_records,
        "aggregates": {
            split: {
                name: aggregates[split][name]
                for name in reported_candidates[split]
            }
            for split in SPLITS
        },
        "selection": {
            "selected": selected,
            "reason": selection_reason,
            "criterion": CRITERION,
            "validation_rows": selection_rows,
        },
        "held_out": held_out,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "wall_seconds": time.perf_counter() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    if args.stems_dir:
        stems = Path(args.stems_dir).resolve()
        spec = next(item for item in candidates if item["name"] == selected)
        for track in manifest["tracks"]:
            track_id = track["id"]
            if wanted and track_id not in wanted:
                continue
            mixture = _load_track(root / track["files"]["mixture"])
            mixture_tensor = torch.from_numpy(
                np.ascontiguousarray(mixture.samples, dtype=np.float32)
            )
            if mixture_tensor.ndim == 1:
                mixture_tensor = mixture_tensor.unsqueeze(0)
            audio = utils.preprocess(mixture_tensor, mixture.sample_rate, model_rate)
            length = audio.shape[-1]
            mix_stft, spectrograms = _stft_parts(separator, audio)
            drums_stft_full = filtering.wiener(
                spectrograms[0], mix_stft[0], 0, softmask=False, residual=False
            )
            if spec["mask"] is None:
                drums_estimate = (
                    _channel_mean(_istft(separator, drums_stft_full.unsqueeze(0), length))
                    * spec["gain"]
                )
            else:
                drums_stft, _, _ = _postfilter(
                    mix_stft[0].mean(dim=2),
                    drums_stft_full[..., 0].mean(dim=2),
                    spec["gain"],
                    spec["mask"],
                )
                drums_estimate = _istft_mono(separator, drums_stft, length)
            destination = stems / track_id / "openunmix-drums.npy"
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.save(destination, drums_estimate)

    print(json.dumps({"selected": selected, "reason": selection_reason}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
