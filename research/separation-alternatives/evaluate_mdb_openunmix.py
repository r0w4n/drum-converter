#!/usr/bin/env python3
"""Score Open-Unmix (umxhq) on the bounded MDB Drums subset used for Demucs.

This mirrors ``research/mdb-drums/run_mdb_baseline.py`` for the separation half
only: the same three MIREX 2017 test tracks, the same mono mixture/drum-stem
references, and the same ``drum_bench`` metric functions. It adds no metric
definition of its own. The recorded Demucs values are read back from
``research/mdb-drums/output/mdb-baseline.json`` instead of being copied by hand.

MDB audio is kept outside the checkout (``--root``); only the small JSON log is
written. Weights are downloaded to ``TORCH_HOME`` (also outside the checkout).

Usage:
    TORCH_HOME=/tmp/openunmix-weights python evaluate_mdb_openunmix.py \
        --manifest research/mdb-drums/output/mdb-manifest.json \
        --root /tmp/mdb --json-out logs/openunmix-mdb-metrics.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "benchmark"))
sys.path.insert(0, str(REPOSITORY / "research" / "mdb-drums"))

from drum_bench.audio import load_wav  # noqa: E402
from drum_bench.datasets import Manifest  # noqa: E402
from drum_bench.metrics import evaluate_separation  # noqa: E402
from run_mdb_baseline import _aligned_si_sdr, _aligned_views  # noqa: E402

import openunmix  # noqa: E402

DEFAULT_TRACKS = ("MusicDelta_Hendrix", "MusicDelta_Punk", "MusicDelta_Country1")
METRIC_KEYS = (
    "drums_si_sdr",
    "drumless_si_sdr",
    "residual_drums_db",
    "non_drum_damage_lsd_db",
)


def _mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(present)) if present else None


def _demucs_reference(manifest_tracks: list[str]) -> dict[str, object]:
    path = REPOSITORY / "research" / "mdb-drums" / "output" / "mdb-baseline.json"
    payload = json.loads(path.read_text())
    by_id = {track["track_id"]: track for track in payload["metrics"]["tracks"]}
    tracks = []
    for track_id in manifest_tracks:
        entry = by_id[track_id]
        tracks.append(
            {
                "track_id": track_id,
                "separation": {
                    key: entry["separation"][key] for key in METRIC_KEYS
                },
                "aligned_drums_si_sdr": entry["separation_alignment_aux"][
                    "aligned_drums_si_sdr"
                ],
            }
        )
    return {
        "source": str(path.relative_to(REPOSITORY)),
        "model": payload["models"]["separation"]["id"],
        "tracks": tracks,
        "mean": {
            key: _mean([track["separation"][key] for track in tracks])
            for key in METRIC_KEYS
        }
        | {
            "aligned_drums_si_sdr": _mean(
                [track["aligned_drums_si_sdr"] for track in tracks]
            )
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--track", action="append", default=None)
    parser.add_argument("--model", default="umxhq")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    manifest = Manifest.load(args.manifest, root=args.root)
    wanted = set(args.track or DEFAULT_TRACKS)
    tracks = [track for track in manifest.tracks if track.track_id in wanted]
    if {track.track_id for track in tracks} != wanted:
        raise SystemExit(f"tracks not in manifest: {sorted(wanted - {t.track_id for t in tracks})}")
    tracks.sort(
        key=lambda track: (
            DEFAULT_TRACKS.index(track.track_id)
            if track.track_id in DEFAULT_TRACKS
            else len(DEFAULT_TRACKS),
            track.track_id,
        )
    )

    start = time.perf_counter()
    load_start = time.perf_counter()
    separator = openunmix.umxhq(device="cpu")
    separator.freeze()
    model_load_seconds = time.perf_counter() - load_start
    parameters_per_target = {
        name: int(sum(p.numel() for p in model.parameters()))
        for name, model in separator.target_models.items()
    }
    parameters_total = int(sum(p.numel() for p in separator.parameters()))

    results = []
    for track in tracks:
        track.verify()
        loaded_start = time.perf_counter()
        mixture = load_wav(track.path("mixture"))
        reference_drums = load_wav(track.path("drums"))
        load_seconds = time.perf_counter() - loaded_start

        waveform = torch.from_numpy(
            mixture.samples.astype(np.float32)
        )  # (channels, samples)
        separation_start = time.perf_counter()
        with torch.no_grad():
            estimates = separator(waveform.unsqueeze(0))
        separation_seconds = time.perf_counter() - separation_start
        estimates = separator.to_dict(estimates)

        mixture_mono = mixture.as_mono_array().astype(np.float64)
        reference_drums_mono = reference_drums.as_mono_array().astype(np.float64)
        if reference_drums_mono.size != mixture_mono.size:
            raise SystemExit(
                f"{track.track_id}: mixture/drum stem length mismatch "
                f"({mixture_mono.size} vs {reference_drums_mono.size})"
            )
        drums_estimate = estimates["drums"][0].mean(dim=0).cpu().numpy().astype(np.float64)
        if drums_estimate.size != mixture_mono.size:
            raise SystemExit(
                f"{track.track_id}: Open-Unmix returned {drums_estimate.size} samples "
                f"for a {mixture_mono.size}-sample input"
            )
        drumless_estimate = mixture_mono - drums_estimate
        reference = {
            "drums": reference_drums_mono,
            "drumless": mixture_mono - reference_drums_mono,
        }
        estimated = {"drums": drums_estimate, "drumless": drumless_estimate}
        metrics = evaluate_separation(estimated, reference)

        mixture_lag, _, _ = _aligned_views(mixture_mono, reference_drums_mono)
        stem_lag, aligned_drums_si_sdr = _aligned_si_sdr(
            reference_drums_mono, drums_estimate
        )
        results.append(
            {
                "track_id": track.track_id,
                "duration_seconds": round(mixture.duration, 3),
                "sample_rate": mixture.sample_rate,
                "separation": metrics.to_dict(),
                "alignment_aux": {
                    "mixture_vs_reference_drums_lag_samples": mixture_lag,
                    "mixture_vs_reference_drums_lag_ms": round(
                        mixture_lag / mixture.sample_rate * 1000.0, 3
                    ),
                    "estimate_vs_reference_drums_lag_samples": stem_lag,
                    "aligned_drums_si_sdr": aligned_drums_si_sdr,
                },
                "timings_seconds": {
                    "audio_load": round(load_seconds, 3),
                    "separation": round(separation_seconds, 3),
                },
            }
        )

    aggregate = {
        key: _mean([track["separation"][key] for track in results])
        for key in METRIC_KEYS
    } | {
        "aligned_drums_si_sdr": _mean(
            [track["alignment_aux"]["aligned_drums_si_sdr"] for track in results]
        )
    }

    result = {
        "kind": "openunmix-mdb-separation",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model,
        "dataset": {
            "name": manifest.dataset.name,
            "version": manifest.dataset.version,
            "licence": manifest.dataset.licence,
            "manifest": str(Path(args.manifest).name),
            "tracks": [track.track_id for track in tracks],
        },
        "parameters_per_target": parameters_per_target,
        "parameters_total": parameters_total,
        "openunmix": {
            "tracks": results,
            "mean": aggregate,
        },
        "demucs_reference": _demucs_reference([track.track_id for track in tracks]),
        "timings_seconds": {
            "model_load": round(model_load_seconds, 3),
            "separation_total": round(
                sum(track["timings_seconds"]["separation"] for track in results), 3
            ),
            "total_wall": round(time.perf_counter() - start, 3),
        },
        "peak_rss_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1
        ),
        "environment": {
            "python": sys.version.split()[0],
            "packages": {
                "openunmix": "1.3.0",
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
        },
        "limitations": [
            "Only the three MDB Drums tracks already used for the Demucs baseline were run; this is a bounded, directional subset, not a population estimate.",
            "Demucs values are read from the recorded mdb-baseline.json run, not re-run here; both models are scored with the same drum_bench metric functions on the same tracks and references.",
            "The MDB drum-only stem is a close-miked mono track and is not sample-aligned with the mix on some tracks; raw metrics are primary and aligned drums SI-SDR is auxiliary.",
            "Open-Unmix runs on the stereo mixture while the reference drum stem is mono; the estimate is averaged to mono for scoring, matching the Demucs baseline's mono scoring.",
        ],
    }

    output = Path(args.json_out)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2)
    print(text)
    output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
