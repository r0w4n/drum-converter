#!/usr/bin/env python3
"""Score Open-Unmix (umxhq) drums separation on the bounded MDB Drums subset.

This mirrors the separation half of ``research/mdb-drums/run_mdb_baseline.py``
(real acoustic mixture, close-miked drum-only reference, mono metrics, raw
alignment primary) while replacing Demucs with Open-Unmix. Matching, metric
definitions and the alignment diagnostic are reused unchanged from the
benchmark package and the MDB baseline's protocol.

The ADTOF transcription half is intentionally not run: this experiment only
needs separation quality. MDB audio stays outside the checkout; only the small
JSON metrics are written.

Usage:
    TORCH_HOME=/tmp/openunmix-weights python evaluate_openunmix_mdb.py \
        --manifest research/mdb-drums/output/mdb-manifest.json \
        --root /tmp/mdb/data/extracted/MDBDrums-b29e2d6 \
        --out-dir /tmp/openunmix-mdb --json-out logs/openunmix-mdb.json
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

import openunmix
from drum_bench.audio import load_wav
from drum_bench.datasets import Manifest
from drum_bench.metrics import evaluate_separation, si_sdr


def _best_lag(reference: np.ndarray, estimate: np.ndarray) -> int:
    """Sample lag maximising cross-correlation (copied from run_mdb_baseline.py).

    Positive means ``reference`` is delayed relative to ``estimate``.
    """

    n = min(reference.size, estimate.size)
    size = 1 << int(np.ceil(np.log2(2 * n - 1)))
    cross = np.fft.irfft(
        np.fft.rfft(reference[:n], size) * np.conj(np.fft.rfft(estimate[:n], size)), size
    )
    lags = np.concatenate([np.arange(0, n), np.arange(-(n - 1), 0)])
    values = np.concatenate([cross[:n], cross[-(n - 1):]])
    return int(lags[int(np.argmax(values))])


def _alignment_slices(reference_size: int, estimate_size: int, lag: int) -> tuple[slice, slice]:
    """Slices that trim the delayed signal (copied from run_mdb_baseline.py)."""

    n = min(reference_size, estimate_size)
    if lag > 0:
        return slice(lag, n), slice(0, n - lag)
    if lag < 0:
        return slice(0, n + lag), slice(-lag, n)
    return slice(0, n), slice(0, n)


def _aligned_views(reference: np.ndarray, estimate: np.ndarray) -> tuple[int, slice, slice]:
    lag = _best_lag(reference, estimate)
    reference_slice, estimate_slice = _alignment_slices(reference.size, estimate.size, lag)
    return lag, reference_slice, estimate_slice


def _aligned_si_sdr(reference: np.ndarray, estimate: np.ndarray) -> tuple[int, float]:
    lag, reference_slice, estimate_slice = _aligned_views(reference, estimate)
    return lag, si_sdr(reference[reference_slice], estimate[estimate_slice])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json-out")
    parser.add_argument("--track", action="append", default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", default="umxhq")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    work = Path(args.out_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    manifest = Manifest.load(args.manifest, root=args.root)
    wanted = set(args.track or [])
    tracks = [
        track
        for track in manifest.tracks_for_split("validation")
        if not wanted or track.track_id in wanted
    ]
    if not tracks:
        raise SystemExit("no tracks selected")

    load_start = time.perf_counter()
    separator = openunmix.umxhq(device="cpu")
    separator.freeze()
    model_load_seconds = time.perf_counter() - load_start
    params = sum(p.numel() for p in separator.parameters())

    per_track: list[dict] = []
    for track in tracks:
        track.verify()
        mixture = load_wav(track.path("mixture"))
        reference_drums = load_wav(track.path("drums"))
        audio = torch.from_numpy(mixture.samples)  # (channels, frames)

        start = time.perf_counter()
        with torch.no_grad():
            estimates = separator(audio.unsqueeze(0))
        separation_seconds = time.perf_counter() - start
        estimates = separator.to_dict(estimates)
        drums = estimates["drums"][0].T.cpu().numpy()  # (frames, channels)

        # Same protocol as the Demucs MDB baseline: mono views, drumless is
        # mixture - estimated drums, reference drumless is mixture - drum stem.
        mixture_mono = mixture.as_mono_array()
        reference_drums_mono = reference_drums.as_mono_array()
        estimated_drums_mono = drums.mean(axis=1)
        n = min(
            mixture_mono.size, reference_drums_mono.size, estimated_drums_mono.size
        )
        mixture_mono = mixture_mono[:n]
        reference_drums_mono = reference_drums_mono[:n]
        estimated_drums_mono = estimated_drums_mono[:n]
        reference = {
            "drums": reference_drums_mono,
            "drumless": mixture_mono - reference_drums_mono,
        }
        estimated = {
            "drums": estimated_drums_mono,
            "drumless": mixture_mono - estimated_drums_mono,
        }
        metrics = evaluate_separation(estimated, reference)

        mixture_lag, mix_slice, drum_slice = _aligned_views(mixture_mono, reference_drums_mono)
        aligned_reference_drumless = mixture_mono[mix_slice] - reference_drums_mono[drum_slice]
        aligned_estimated_drumless = estimated["drumless"][mix_slice]
        stem_lag, aligned_drums_si_sdr = _aligned_si_sdr(
            reference_drums_mono, estimated_drums_mono
        )
        aligned_drumless_si_sdr = si_sdr(
            aligned_reference_drumless, aligned_estimated_drumless
        )

        per_track.append(
            {
                "track_id": track.track_id,
                "duration_seconds": round(mixture.duration, 3),
                "separation_seconds": round(separation_seconds, 3),
                "drums_si_sdr": metrics.drums_si_sdr,
                "drumless_si_sdr": metrics.drumless_si_sdr,
                "non_drum_damage_si_sdr": metrics.non_drum_damage_si_sdr,
                "residual_drums_db": metrics.residual_drums_db,
                "non_drum_damage_lsd_db": metrics.non_drum_damage_lsd_db,
                "alignment_aux": {
                    "mixture_vs_drum_stem_lag_samples": mixture_lag,
                    "drum_stem_lag_samples": stem_lag,
                    "aligned_drums_si_sdr": aligned_drums_si_sdr,
                    "aligned_drumless_si_sdr": aligned_drumless_si_sdr,
                },
            }
        )

    def mean(key: str) -> float | None:
        values = [t[key] for t in per_track if t[key] is not None]
        return round(float(np.mean(values)), 2) if values else None

    result = {
        "model": args.model,
        "device": "cpu",
        "threads": args.threads,
        "parameters_total": params,
        "model_load_seconds": round(model_load_seconds, 3),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "torch_version": torch.__version__,
        "tracks": per_track,
        "aggregate": {
            "drums_si_sdr": mean("drums_si_sdr"),
            "drumless_si_sdr": mean("drumless_si_sdr"),
            "non_drum_damage_si_sdr": mean("non_drum_damage_si_sdr"),
            "residual_drums_db": mean("residual_drums_db"),
            "non_drum_damage_lsd_db": mean("non_drum_damage_lsd_db"),
        },
        "demucs_reference_recorded": {
            "drums_si_sdr": -10.58,
            "drumless_si_sdr": 2.52,
            "residual_drums_db": -19.01,
            "non_drum_damage_lsd_db": 9.36,
            "source": "docs/research/records/2026-12-14-mdb-drums-separation-transcription-baseline.md",
        },
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
