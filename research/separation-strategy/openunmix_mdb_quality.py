#!/usr/bin/env python3
"""Score pinned Python Open-Unmix drums separation on the MDB Drums test split.

Runs the Open-Unmix separator (``umxhq``, filterbank ``torch``) on every track of
the committed MDB manifest, then scores the drums and drumless estimates with the
merged ``drum_bench`` metrics using the same fixed MDB protocol as
``research/mdb-drums/run_mdb_baseline.py``:

- raw separation metrics are primary;
- the alignment-corrected drums SI-SDR is auxiliary and uses the same
  cross-correlation lag rule;
- the reference drumless signal is ``mono(mixture) - mono(drum stem)``;
- the estimated drumless signal is ``mono(mixture) - mono(Open-Unmix drums)``.

MDB audio and the Open-Unmix weights stay outside the checkout. Only the small
JSON result is written.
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

from drum_bench.audio import Audio, load_wav
from drum_bench.metrics import evaluate_separation, si_sdr


def _best_lag(reference: np.ndarray, estimate: np.ndarray) -> int:
    """Sample lag maximising cross-correlation.

    Copied unchanged in behaviour from ``research/mdb-drums/run_mdb_baseline.py``:
    positive means ``reference`` is delayed relative to ``estimate``.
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
    n = min(reference_size, estimate_size)
    if lag > 0:
        return slice(lag, n), slice(0, n - lag)
    if lag < 0:
        return slice(0, n + lag), slice(-lag, n)
    return slice(0, n), slice(0, n)


def _aligned_views(reference: np.ndarray, estimate: np.ndarray) -> tuple[int, slice, slice]:
    lag = _best_lag(reference, estimate)
    reference_slice, estimate_slice = _alignment_slices(
        reference.size, estimate.size, lag
    )
    return lag, reference_slice, estimate_slice


def _load_track(path: Path) -> Audio:
    return load_wav(path)


def _separate(
    audio: Audio, targets: list[str], niter: int, wiener_win_len: int
) -> dict[str, np.ndarray]:
    from openunmix import predict

    tensor = torch.from_numpy(np.ascontiguousarray(audio.samples, dtype=np.float32))
    estimates = predict.separate(
        tensor,
        rate=audio.sample_rate,
        model_str_or_path="umxhq",
        targets=targets,
        niter=niter,
        wiener_win_len=wiener_win_len,
        filterbank="torch",
        device="cpu",
    )
    return {name: value.detach().cpu().numpy() for name, value in estimates.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True, help="MDB data root outside the checkout")
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir", required=True, help="stem cache outside the checkout")
    parser.add_argument("--track", action="append", default=None)
    parser.add_argument("--targets", default="drums", help="comma-separated Open-Unmix targets")
    parser.add_argument("--niter", type=int, default=0)
    parser.add_argument("--wiener-win-len", type=int, default=300)
    parser.add_argument("--reuse-cache", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    root = Path(args.root).resolve()
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    wanted = set(args.track or [])
    targets = [name.strip() for name in args.targets.split(",") if name.strip()]

    records: list[dict] = []
    started = time.perf_counter()
    for track in manifest["tracks"]:
        track_id = track["id"]
        if wanted and track_id not in wanted:
            continue
        track_work = work / track_id
        track_work.mkdir(parents=True, exist_ok=True)
        cached = track_work / "openunmix-drums.npy"
        mixture = _load_track(root / track["files"]["mixture"])
        reference_drums = _load_track(root / track["files"]["drums"])
        mixture_mono = mixture.as_mono_array().astype(np.float64)
        reference_drums_mono = reference_drums.as_mono_array().astype(np.float64)

        track_start = time.perf_counter()
        if args.reuse_cache and cached.is_file():
            drums_estimate = np.load(cached)
            separation_seconds = 0.0
        else:
            estimates = _separate(mixture, targets, args.niter, args.wiener_win_len)
            if "drums" not in estimates:
                raise SystemExit(f"{track_id}: Open-Unmix did not return a drums estimate")
            drums_estimate = np.asarray(estimates["drums"], dtype=np.float64).squeeze()
            if drums_estimate.ndim > 1:
                drums_estimate = drums_estimate.mean(axis=0)
            drums_estimate = drums_estimate.reshape(-1)
            n = min(drums_estimate.size, mixture_mono.size)
            drums_estimate = drums_estimate[:n]
            np.save(cached, drums_estimate)
            separation_seconds = time.perf_counter() - track_start

        mixture_mono = mixture_mono[: drums_estimate.size]
        reference_drums_mono = reference_drums_mono[: drums_estimate.size]
        reference = {
            "drums": reference_drums_mono,
            "drumless": mixture_mono - reference_drums_mono,
        }
        estimated = {
            "drums": drums_estimate,
            "drumless": mixture_mono - drums_estimate,
        }
        metrics = evaluate_separation(estimated, reference)
        lag, mix_slice, drum_slice = _aligned_views(mixture_mono, reference_drums_mono)
        aligned_reference_drumless = mixture_mono[mix_slice] - reference_drums_mono[drum_slice]
        aligned_estimated_drumless = estimated["drumless"][mix_slice]
        stem_lag_value, ref_slice, est_slice = _aligned_views(
            reference_drums_mono, drums_estimate
        )
        aligned_drums_si_sdr = si_sdr(
            reference_drums_mono[ref_slice], drums_estimate[est_slice]
        )
        aligned_drumless_si_sdr = si_sdr(
            aligned_reference_drumless, aligned_estimated_drumless
        )
        record = {
            "track": track_id,
            "duration_seconds": track["duration_seconds"],
            "separation_seconds": separation_seconds,
            "mixture_vs_drum_lag_samples": lag,
            "stem_lag_samples": stem_lag_value,
            "separation": metrics.to_dict(),
            "separation_alignment_aux": {
                "aligned_drums_si_sdr": aligned_drums_si_sdr,
                "aligned_drumless_si_sdr": aligned_drumless_si_sdr,
            },
        }
        records.append(record)
        print(json.dumps(record), flush=True)

    def _mean(key: str) -> float | None:
        values = [r["separation"][key] for r in records if r["separation"][key] is not None]
        return float(np.mean(values)) if values else None

    def _mean_aux(key: str) -> float | None:
        values = [
            r["separation_alignment_aux"][key]
            for r in records
            if r["separation_alignment_aux"][key] is not None
        ]
        return float(np.mean(values)) if values else None

    result = {
        "schema_version": 1,
        "kind": "openunmix-mdb-quality",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": manifest["dataset"],
        "dataset_commit": manifest["dataset_commit"],
        "configuration": {
            "model": "umxhq",
            "targets": targets,
            "niter": args.niter,
            "wiener_win_len": args.wiener_win_len,
            "filterbank": "torch",
            "device": "cpu",
            "estimated_drumless": "mono(mixture) - mono(Open-Unmix drums)",
            "reference_drumless": "mono(mixture) - mono(MDB drum-only stem)",
        },
        "tracks": records,
        "aggregate": {
            "tracks": len(records),
            "separation": {
                key: _mean(key)
                for key in (
                    "drums_si_sdr",
                    "drumless_si_sdr",
                    "residual_drums_db",
                    "non_drum_damage_lsd_db",
                )
            },
            "separation_alignment_aux": {
                "aligned_drums_si_sdr": _mean_aux("aligned_drums_si_sdr"),
                "aligned_drumless_si_sdr": _mean_aux("aligned_drumless_si_sdr"),
            },
            "separation_seconds": float(sum(r["separation_seconds"] for r in records)),
        },
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "wall_seconds": time.perf_counter() - started,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["aggregate"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
