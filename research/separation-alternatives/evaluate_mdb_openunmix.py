#!/usr/bin/env python3
"""Run Open-Unmix (umxhq) on the bounded MDB Drums subset and score it.

This reuses the merged benchmark metric definitions
(``drum_bench.metrics.evaluate_separation``) exactly as the Demucs MDB baseline
does, so the drums SI-SDR, drumless SI-SDR, residual drums and non-drum LSD
values are directly comparable with
``docs/research/records/2026-12-14-mdb-drums-separation-transcription-baseline.md``.

MDB audio is kept outside the checkout (``--root``); only a small JSON log is
written. Weights are downloaded to ``TORCH_HOME``.

Usage:
    TORCH_HOME=/tmp/openunmix-weights python evaluate_mdb_openunmix.py \
        --root /tmp/mdb/extracted/MDBDrums-... \
        --manifest ../../research/mdb-drums/output/mdb-manifest.json \
        --tracks MusicDelta_Hendrix MusicDelta_Punk MusicDelta_Country1 \
        --json-out logs/openunmix-mdb-evaluation.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import soundfile as sf
import torch

import openunmix

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmark"))

from drum_bench.metrics import evaluate_separation, si_sdr  # noqa: E402


def _load(path: Path) -> tuple[np.ndarray, int]:
    data, rate = sf.read(path, always_2d=True, dtype="float32")
    return data.T, rate  # (channels, samples)


def _mono(signal: np.ndarray) -> np.ndarray:
    return signal.mean(axis=0).astype(np.float64)


def _resample(signal: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return signal
    import torchaudio.functional as F

    tensor = torch.from_numpy(signal)
    return F.resample(tensor, source_rate, target_rate).numpy()


def _best_lag(reference: np.ndarray, estimate: np.ndarray) -> int:
    """Sample lag maximising cross-correlation (same rule as the Demucs baseline).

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


def _aligned_si_sdr(reference: np.ndarray, estimate: np.ndarray) -> tuple[int, float | None]:
    lag = _best_lag(reference, estimate)
    n = min(reference.size, estimate.size)
    if lag > 0:
        return lag, si_sdr(reference[lag:n], estimate[0 : n - lag])
    if lag < 0:
        return lag, si_sdr(reference[0 : n + lag], estimate[-lag:n])
    return lag, si_sdr(reference[:n], estimate[:n])


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(present)) if present else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="extracted MDB Drums root")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--tracks", nargs="+", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", default="umxhq")
    parser.add_argument("--json-out")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    root = Path(args.root)
    manifest = json.loads(Path(args.manifest).read_text())
    entries = {track["id"]: track for track in manifest["tracks"]}
    missing = [name for name in args.tracks if name not in entries]
    if missing:
        raise SystemExit(f"tracks not in manifest: {missing}")

    t0 = time.time()
    separator = openunmix.umxhq(device="cpu")
    separator.freeze()
    load_seconds = time.time() - t0
    target_rate = int(separator.sample_rate)

    results = []
    for name in args.tracks:
        entry = entries[name]
        mixture, mix_rate = _load(root / entry["files"]["mixture"])
        drums, drum_rate = _load(root / entry["files"]["drums"])
        mixture = _resample(mixture, mix_rate, target_rate)
        drums = _resample(drums, drum_rate, target_rate)

        t1 = time.time()
        with torch.no_grad():
            estimates = separator(torch.from_numpy(mixture).unsqueeze(0))
        run_seconds = time.time() - t1
        estimates = separator.to_dict(estimates)
        est_drums = estimates["drums"][0].cpu().numpy()

        mixture_mono = _mono(mixture)
        est_drums_mono = _mono(est_drums)
        reference_drums_mono = _mono(drums)
        n = min(
            mixture_mono.size,
            est_drums_mono.size,
            reference_drums_mono.size,
        )
        reference = {
            "drums": reference_drums_mono[:n],
            "drumless": mixture_mono[:n] - reference_drums_mono[:n],
        }
        estimated = {
            "drums": est_drums_mono[:n],
            "drumless": mixture_mono[:n] - est_drums_mono[:n],
        }
        metrics = evaluate_separation(estimated, reference).to_dict()
        lag, aligned_drums = _aligned_si_sdr(reference["drums"], estimated["drums"])
        results.append(
            {
                "track_id": name,
                "sample_rate": target_rate,
                "duration_seconds": round(n / target_rate, 3),
                "separation_wall_seconds": round(run_seconds, 3),
                "separation": metrics,
                "alignment_aux": {
                    "estimate_vs_reference_drums_lag_samples": lag,
                    "estimate_vs_reference_drums_lag_ms": round(lag / target_rate * 1000.0, 3),
                    "aligned_drums_si_sdr": aligned_drums,
                },
            }
        )
        print(f"{name}: {metrics}", file=sys.stderr)

    aggregate = {
        key: _mean([track["separation"][key] for track in results])
        for key in (
            "drums_si_sdr",
            "drumless_si_sdr",
            "residual_drums_db",
            "non_drum_damage_lsd_db",
        )
    }
    aggregate["aligned_drums_si_sdr"] = _mean(
        [track["alignment_aux"]["aligned_drums_si_sdr"] for track in results]
    )
    aggregate["separation_wall_seconds"] = _mean(
        [track["separation_wall_seconds"] for track in results]
    )

    result = {
        "model": args.model,
        "device": "cpu",
        "threads": args.threads,
        "dataset": "MDB Drums (CC BY-NC-SA 4.0), MIREX 2017 test split",
        "tracks": args.tracks,
        "metric_source": "benchmark/drum_bench/metrics.py evaluate_separation",
        "reference_protocol": (
            "reference drums = mono MDB drum-only stem; reference drumless = "
            "mono mixture - mono drum stem (same as the Demucs MDB baseline)"
        ),
        "model_load_seconds": round(load_seconds, 3),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "aggregate": aggregate,
        "per_track": results,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
