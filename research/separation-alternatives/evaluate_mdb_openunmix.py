#!/usr/bin/env python3
"""Score Open-Unmix (umxhq) on the MDB Drums subset already used for Demucs.

This mirrors the separation half of ``research/mdb-drums/run_mdb_baseline.py``:
the same MDB tracks, the same mono reference (drum-only stem) and the same
benchmark metric definitions from ``drum_bench.metrics.evaluate_separation``
(drums SI-SDR, drumless SI-SDR, residual drums, non-drum LSD). Only the
separation model changes: Open-Unmix ``umxhq`` instead of Demucs ``htdemucs``.

The alignment diagnostic is copied from the MDB baseline so the auxiliary
numbers are comparable; raw metrics stay primary.

MDB audio is CC BY-NC-SA 4.0 and stays outside the checkout. Weights download
to ``TORCH_HOME`` and are never committed.

Usage:
    TORCH_HOME=/tmp/openunmix-weights python evaluate_mdb_openunmix.py \
        --mdb-dir /tmp/mdb --json-out logs/openunmix-mdb-separation.json
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import soundfile as sf
import torch

DEFAULT_TRACKS = [
    "MusicDelta_Hendrix",
    "MusicDelta_Punk",
    "MusicDelta_Country1",
]
METRIC_KEYS = ("drums_si_sdr", "drumless_si_sdr", "residual_drums_db", "non_drum_damage_lsd_db")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def best_lag(reference, estimate):
    """Sample lag maximising cross-correlation (positive: reference delayed).

    Mirrors ``_best_lag`` in ``research/mdb-drums/run_mdb_baseline.py``.
    """

    n = min(reference.size, estimate.size)
    size = 1 << int(np.ceil(np.log2(2 * n - 1)))
    cross = np.fft.irfft(
        np.fft.rfft(reference[:n], size) * np.conj(np.fft.rfft(estimate[:n], size)), size
    )
    lags = np.concatenate([np.arange(0, n), np.arange(-(n - 1), 0)])
    values = np.concatenate([cross[:n], cross[-(n - 1):]])
    return int(lags[int(np.argmax(values))])


def alignment_slices(reference_size, estimate_size, lag):
    n = min(reference_size, estimate_size)
    if lag > 0:
        return slice(lag, n), slice(0, n - lag)
    if lag < 0:
        return slice(0, n + lag), slice(-lag, n)
    return slice(0, n), slice(0, n)


def aligned_views(reference, estimate):
    lag = best_lag(reference, estimate)
    reference_slice, estimate_slice = alignment_slices(reference.size, estimate.size, lag)
    return lag, reference_slice, estimate_slice


def mean_of(tracks, key, subkey):
    values = [
        track[subkey][key]
        for track in tracks
        if track[subkey].get(key) is not None and np.isfinite(track[subkey][key])
    ]
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mdb-dir", required=True, help="directory with <track>_MIX.wav and <track>_Drum.wav")
    parser.add_argument("--tracks", nargs="+", default=DEFAULT_TRACKS)
    parser.add_argument("--json-out")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", default="umxhq")
    parser.add_argument(
        "--benchmark-path",
        default=str(Path(__file__).resolve().parents[2] / "benchmark"),
        help="directory containing the drum_bench package",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.benchmark_path).resolve()))
    from drum_bench.audio import load_wav
    from drum_bench.metrics import evaluate_separation, si_sdr

    import openunmix

    torch.set_num_threads(args.threads)
    mdb_dir = Path(args.mdb_dir)

    t0 = time.time()
    separator = openunmix.umxhq(device="cpu")
    separator.freeze()
    load_seconds = time.time() - t0

    hub_dir = Path(torch.hub.get_dir())
    weights = {}
    for path in sorted(hub_dir.rglob("*.pth")):
        weights[path.stem] = {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}

    tracks = []
    for track_id in args.tracks:
        mix_path = mdb_dir / f"{track_id}_MIX.wav"
        drum_path = mdb_dir / f"{track_id}_Drum.wav"
        mixture = load_wav(mix_path)
        drums = load_wav(drum_path)
        if mixture.sample_rate != drums.sample_rate:
            raise SystemExit(f"{track_id}: mixture/drums sample-rate mismatch")
        if mixture.sample_rate != int(separator.sample_rate):
            raise SystemExit(f"{track_id}: Open-Unmix expects {int(separator.sample_rate)} Hz")

        audio = torch.from_numpy(np.ascontiguousarray(mixture.samples.astype(np.float32)))
        start = time.time()
        with torch.no_grad():
            estimates = separator(audio.unsqueeze(0))
        separation_seconds = time.time() - start
        estimates = separator.to_dict(estimates)
        drums_estimate = estimates["drums"][0].cpu().numpy()
        drums_estimate_mono = drums_estimate.mean(axis=0).astype(np.float64)

        mixture_mono = mixture.as_mono_array().astype(np.float64)
        reference_drums = drums.as_mono_array().astype(np.float64)
        n = min(mixture_mono.size, reference_drums.size, drums_estimate_mono.size)
        reference = {"drums": reference_drums[:n], "drumless": mixture_mono[:n] - reference_drums[:n]}
        estimated = {"drums": drums_estimate_mono[:n], "drumless": mixture_mono[:n] - drums_estimate_mono[:n]}
        metrics = evaluate_separation(estimated, reference)

        lag, mix_slice, drum_slice = aligned_views(mixture_mono, reference_drums)
        aligned_reference_drumless = mixture_mono[mix_slice] - reference_drums[drum_slice]
        aligned_estimated_drumless = estimated["drumless"][mix_slice]
        stem_lag, ref_slice, est_slice = aligned_views(reference_drums, estimated["drums"])
        alignment = {
            "mixture_vs_reference_drums_lag_ms": 1000.0 * lag / mixture.sample_rate,
            "aligned_drums_si_sdr": si_sdr(reference_drums[ref_slice], estimated["drums"][est_slice]),
            "aligned_drumless_si_sdr": si_sdr(aligned_reference_drumless, aligned_estimated_drumless),
            "note": (
                "Auxiliary only. Raw metrics are primary. Positive lag means the first "
                "signal is delayed relative to the second."
            ),
        }

        tracks.append(
            {
                "track_id": track_id,
                "duration_seconds": round(mixture.duration, 3),
                "separation_seconds": round(separation_seconds, 4),
                "inputs": {
                    "mixture": {"sha256": sha256(mix_path), "bytes": mix_path.stat().st_size},
                    "drums": {"sha256": sha256(drum_path), "bytes": drum_path.stat().st_size},
                },
                "separation": metrics.to_dict(),
                "separation_alignment_aux": alignment,
            }
        )
        print(
            f"{track_id}: drums SI-SDR {metrics.drums_si_sdr:.2f} dB, "
            f"drumless {metrics.drumless_si_sdr:.2f} dB, "
            f"residual {metrics.residual_drums_db:.2f} dB, LSD {metrics.non_drum_damage_lsd_db:.2f} dB"
        )

    result = {
        "model": args.model,
        "device": "cpu",
        "threads": args.threads,
        "input_seconds_total": round(sum(track["duration_seconds"] for track in tracks), 3),
        "openunmix_load_seconds": round(load_seconds, 3),
        "parameters_total": sum(p.numel() for p in separator.parameters()),
        "parameters_per_target": {
            name: sum(p.numel() for p in model.parameters())
            for name, model in separator.target_models.items()
        },
        "weights": weights,
        "tracks": tracks,
        "aggregate": {
            **{key: mean_of(tracks, key, "separation") for key in METRIC_KEYS},
            "aligned_drums_si_sdr_db": mean_of(tracks, "aligned_drums_si_sdr", "separation_alignment_aux"),
            "aligned_drumless_si_sdr_db": mean_of(tracks, "aligned_drumless_si_sdr", "separation_alignment_aux"),
        },
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "torch_version": torch.__version__,
        "openunmix_version": importlib.metadata.version("openunmix"),
        "drum_bench_metrics": f"{Path(args.benchmark_path).resolve()}/drum_bench/metrics.py",
    }

    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")


if __name__ == "__main__":
    main()
