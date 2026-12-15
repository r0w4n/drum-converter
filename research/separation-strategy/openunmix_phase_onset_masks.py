#!/usr/bin/env python3
"""Evaluate phase-aware and onset-aware drum-likelihood masks for Open-Unmix.

This is the named-gap follow-up from
``docs/research/records/2026-12-15-openunmix-postfilter-heldout-selection.md``:
the magnitude-ratio confidence ``|D| / |X|`` used by the time-frequency
post-filter is a weak drum-likelihood estimate.  The MDB protocol, the
development/validation/held-out split and the pre-registered selection
criterion are **reused unchanged** from ``openunmix_postfilter_selection.py``
(imported, not copied or retuned).

Only the mask weight changes.  With mono mixture/drums STFTs ``X`` and ``D``,
residual ``L = X - D``, magnitude confidence ``c_mag = clip(|D|/(|X|+eps),0,1)``
and a family weight ``w`` in [0, 1]:

    c   = c_mag * w
    m   = max(floor, 1 - alpha * c ** power)
    L'  = m * L
    D'  = X - L'

so the stems still sum to the mixture.  ``alpha``, ``power`` and ``floor`` are
the same suppression parameters as the #96 TF grid.

Families (one variable at a time around each family anchor):

- ``phase_w<W>_p<P>``: phase consistency of the mixture across time.  For bin
  ``k`` and hop ``H``/FFT ``N`` the expected stationary advance is
  ``step_k = 2*pi*k*H/N``.  With ``delta[t,k] = wrap(angle(X[t,k] conj(X[t-1,k]))
  - step_k)``, the local coherence is
  ``coh[t,k] = |mean_{tau=t-W..t+W} exp(j delta[tau,k])|`` and the drum weight is
  ``w = (1 - coh) ** P`` (stable/tonal phase is coherent, so it is protected;
  transients are incoherent).  Note that the ``niter=0`` drums estimate uses the
  mixture phase exactly, so a direct ``angle(D) - angle(X)`` coherence is
  identically one and carries no information; this temporal phase-consistency
  measure is the informative phase quantity.
- ``onset_p<P>``: onset envelope from the mixture spectral flux
  ``flux[t] = sum_k max(0, |X[t,k]| - |X[t-1,k]|)``, normalised by its
  per-track 95th percentile and clipped to [0, 1]; the drum weight is
  ``w[t] = onset[t] ** P`` broadcast over bins, so sustained/tonal frames are
  not suppressed.
- ``combo_phase_w<W>_p<P>_onset_p<Q>``: the single simple combination
  ``w = w_phase * w_onset``.

MDB audio and Open-Unmix weights stay outside the checkout.  Only a small JSON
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

from drum_bench.metrics import evaluate_separation

from openunmix_mdb_quality import _aligned_views, _load_track
from openunmix_variant_search import (
    _channel_mean,
    _istft,
    _load_separator,
    _score,
    _stft_parts,
)
from openunmix_postfilter_selection import (
    CRITERION,
    METRIC_KEYS,
    SPLITS,
    _aggregate,
    _istft_mono,
    _select,
    _split_of,
)

EPS = 1e-10

# Pre-registered mask grid: family anchors plus one-variable variations.
ANCHOR = {"alpha": 0.8, "power": 1.0, "floor": 0.2}


def _mask_name(family: str, **params) -> str:
    if family == "phase":
        return "phase_w{window}_p{weight_power}".format(**params)
    if family == "onset":
        suffix = "" if params["alpha"] == ANCHOR["alpha"] else f"_a{params['alpha']}"
        return "onset_p{weight_power}".format(**params) + suffix
    if family == "combo":
        return "combo_phase_w{window}_p{phase_power}_onset_p{onset_power}".format(**params)
    raise ValueError(family)


MASK_GRID = (
    {"family": "phase", "window": 1, "weight_power": 1.0},
    {"family": "phase", "window": 1, "weight_power": 2.0},
    {"family": "phase", "window": 3, "weight_power": 1.0},
    {"family": "phase", "window": 3, "weight_power": 2.0},
    {"family": "onset", "weight_power": 1.0},
    {"family": "onset", "weight_power": 2.0},
    {"family": "onset", "weight_power": 1.0, "alpha": 0.5},
    {
        "family": "combo",
        "window": 1,
        "phase_power": 1.0,
        "onset_power": 1.0,
    },
)


def _candidates() -> list[dict]:
    specs = [{"name": "baseline", "gain": 1.0, "mask": None}]
    for grid in MASK_GRID:
        config = {
            "alpha": ANCHOR["alpha"],
            "power": ANCHOR["power"],
            "floor": ANCHOR["floor"],
            **grid,
        }
        specs.append(
            {
                "name": _mask_name(**config),
                "gain": 1.0,
                "mask": config,
            }
        )
    return specs


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    pi = torch.pi
    return torch.remainder(angle + pi, 2 * pi) - pi


def _moving_mean(values: torch.Tensor, window: int) -> torch.Tensor:
    """Centred moving average over the frame axis (dim 0), edge-replicated."""

    if window <= 0:
        return values
    kernel = 2 * window + 1
    padded = torch.nn.functional.pad(
        values.unsqueeze(0).unsqueeze(0), (0, 0, window, window), mode="replicate"
    )
    pooled = torch.nn.functional.avg_pool2d(
        padded, kernel_size=(kernel, 1), stride=(1, 1)
    )
    return pooled.squeeze(0).squeeze(0)


def _phase_weight(mixture_stft: torch.Tensor, n_fft: int, n_hop: int, window: int, power: float) -> torch.Tensor:
    real, imag = mixture_stft[..., 0], mixture_stft[..., 1]
    angle = torch.atan2(imag, real)
    delta = _wrap(angle[1:] - angle[:-1])
    bins = torch.arange(mixture_stft.shape[1], dtype=torch.float32)
    step = 2 * torch.pi * bins * (n_hop / n_fft)
    deviation = _wrap(delta - step)
    mean_real = _moving_mean(torch.cos(deviation), window)
    mean_imag = _moving_mean(torch.sin(deviation), window)
    coherence = torch.sqrt(mean_real ** 2 + mean_imag ** 2).clamp(0.0, 1.0)
    weight = (1.0 - coherence) ** power
    # The first frame has no phase increment; give it no drum weight.
    weight = torch.cat([torch.zeros_like(weight[:1]), weight], dim=0)
    return weight


def _onset_weight(mixture_stft: torch.Tensor, power: float) -> torch.Tensor:
    magnitude = torch.sqrt(mixture_stft[..., 0] ** 2 + mixture_stft[..., 1] ** 2)
    flux = torch.clamp(magnitude[1:] - magnitude[:-1], min=0.0).sum(dim=1)
    scale = torch.quantile(flux, 0.95) if flux.numel() else torch.tensor(1.0)
    onset = torch.clamp(flux / (scale + EPS), 0.0, 1.0) ** power
    onset = torch.cat([torch.zeros_like(onset[:1]), onset], dim=0)
    return onset


def _postfilter(
    mixture_stft: torch.Tensor,
    drums_stft: torch.Tensor,
    mask: dict,
    n_fft: int,
    n_hop: int,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return (drums, drumless, mask stats) complex STFTs after the mask."""

    residual = mixture_stft - drums_stft
    drums_magnitude = torch.sqrt(drums_stft[..., 0] ** 2 + drums_stft[..., 1] ** 2)
    mixture_magnitude = torch.sqrt(mixture_stft[..., 0] ** 2 + mixture_stft[..., 1] ** 2)
    confidence = torch.clamp(drums_magnitude / (mixture_magnitude + EPS), 0.0, 1.0)

    family = mask["family"]
    if family == "phase":
        weight = _phase_weight(mixture_stft, n_fft, n_hop, mask["window"], mask["weight_power"])
    elif family == "onset":
        weight = _onset_weight(mixture_stft, mask["weight_power"]).unsqueeze(1)
    elif family == "combo":
        weight = _phase_weight(
            mixture_stft, n_fft, n_hop, mask["window"], mask["phase_power"]
        ) * _onset_weight(mixture_stft, mask["onset_power"]).unsqueeze(1)
    else:
        raise ValueError(family)

    combined = confidence * weight
    suppression = torch.clamp(
        1.0 - mask["alpha"] * combined ** mask["power"], min=mask["floor"]
    )
    filtered = residual * suppression[..., None]
    stats = {
        "mask_mean": float(suppression.mean()),
        "mask_min": float(suppression.min()),
        "mask_fraction_below_0.9": float((suppression < 0.9).float().mean()),
        "confidence_mean": float(confidence.mean()),
        "weight_mean": float(weight.mean()),
        "combined_mean": float(combined.mean()),
    }
    return mixture_stft - filtered, filtered, stats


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
    n_fft, n_hop = separator.stft.n_fft, separator.stft.n_hop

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
                    mixture_stft_mono, drums_stft_mono, spec["mask"], n_fft, n_hop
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

    # Keep the held-out single-use discipline in the written artefacts: the
    # baseline/selected pair only, deduplicated when the baseline is selected.
    reported_candidates = {
        split: (
            list(dict.fromkeys(("baseline", selected)))
            if split == "held_out"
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

    mask_grid = {}
    for spec in candidates:
        if spec["mask"] is not None:
            mask_grid[spec["name"]] = spec["mask"]

    result = {
        "schema_version": 1,
        "kind": "openunmix-mdb-phase-onset-masks",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": manifest["dataset"],
        "dataset_commit": manifest["dataset_commit"],
        "preregistration": {
            "reused_from": "openunmix_postfilter_selection.py (#96), unchanged",
            "splits": SPLITS,
            "criterion": CRITERION,
            "anchor": ANCHOR,
            "candidates": {spec["name"]: spec["mask"] for spec in candidates},
            "mask_grid": mask_grid,
            "mask_formula": (
                "c_mag=clip(|D|/(|X|+eps),0,1); c=c_mag*w; "
                "m=max(floor,1-alpha*c**power); L'=m*(X-D); D'=X-L'"
            ),
            "phase_formula": (
                "step_k=2*pi*k*H/N; delta=wrap(angle(X[t]conj(X[t-1]))-step); "
                "coh=|moving_mean_W(exp(j*delta))|; w=(1-coh)**P"
            ),
            "onset_formula": (
                "flux=sum_k max(0,|X[t]|-|X[t-1]|); onset=clip(flux/p95(flux),0,1); w=onset**P"
            ),
        },
        "configuration": {
            "model": "umxhq",
            "targets": ["drums"],
            "niter": 0,
            "filterbank": "torch",
            "device": "cpu",
            "estimated_drumless": "mask-filtered mono residual (see mask formula)",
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
                    spec["mask"],
                    n_fft,
                    n_hop,
                )
                drums_estimate = _istft_mono(separator, drums_stft, length)
            destination = stems / track_id / "openunmix-drums.npy"
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.save(destination, drums_estimate)

    print(json.dumps({"selected": selected, "reason": selection_reason}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
