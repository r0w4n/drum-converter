#!/usr/bin/env python3
"""Score Open-Unmix on the licensed MDB Drums subset used for the Demucs baseline.

This mirrors the separation half of ``research/mdb-drums/run_mdb_baseline.py``:
the same MDB manifest and checksum verification, the same mixture/drum-stem
loading, the same mono conversion, the same ``drum_bench.metrics`` definitions
(drums SI-SDR, drumless SI-SDR, residual drums, non-drum LSD) and the same
alignment diagnostic helpers. The only changed variable is the separator:
Open-Unmix ``umxhq`` instead of Demucs ``htdemucs``.

Weights, audio and separated stems stay outside the checkout. Only the small
JSON result is written into the repository when ``--json-out`` points there.

Usage:
    TORCH_HOME=/path/to/weights python evaluate_mdb_openunmix.py \
        --manifest research/mdb-drums/output/mdb-manifest.json \
        --root /path/to/mdb-root \
        --track MusicDelta_Hendrix --track MusicDelta_Punk \
        --track MusicDelta_Country1 \
        --work-dir /path/to/work --json-out logs/openunmix-mdb.json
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
import soundfile as sf  # noqa: F401  (openunmix dependency; keeps the env explicit)
import torch

import openunmix

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark"))

from drum_bench.audio import Audio, load_wav  # noqa: E402
from drum_bench.datasets import Manifest  # noqa: E402
from drum_bench.metrics import evaluate_separation, si_sdr  # noqa: E402


# The four helpers below are mirrored verbatim from
# ``research/mdb-drums/run_mdb_baseline.py`` (cross-correlation lag with a fixed
# sign convention) so the auxiliary alignment view is the same rule. They are
# copied rather than imported because that module loads the annotation stack.
def _best_lag(reference: np.ndarray, estimate: np.ndarray) -> int:
    """Sample lag maximising cross-correlation.

    Positive means ``reference`` is delayed relative to ``estimate``; the pair
    is aligned by dropping the first ``lag`` samples of the delayed signal.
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


def _aligned_si_sdr(reference: np.ndarray, estimate: np.ndarray) -> tuple[int, float | None]:
    lag, reference_slice, estimate_slice = _aligned_views(reference, estimate)
    return lag, si_sdr(reference[reference_slice], estimate[estimate_slice])


def _mono(samples: np.ndarray) -> np.ndarray:
    """Same channel fold used by ``drum_bench.audio.Audio.mono``."""

    return np.asarray(samples, dtype=np.float32).mean(axis=0)


def _run_track(separator, mixture: Audio) -> dict[str, np.ndarray]:
    samples = np.asarray(mixture.samples, dtype=np.float32)
    if samples.shape[0] == 1:
        samples = np.repeat(samples, 2, axis=0)
    audio = torch.from_numpy(samples)
    with torch.no_grad():
        estimates = separator(audio.unsqueeze(0))
    return {
        name: estimate[0].cpu().numpy()
        for name, estimate in separator.to_dict(estimates).items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--track", action="append", default=[])
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--json-out")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", default="umxhq")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest = Manifest.load(args.manifest, root=args.root)
    wanted = set(args.track)
    tracks = [track for track in manifest.tracks if not wanted or track.track_id in wanted]
    missing = wanted - {track.track_id for track in tracks}
    if missing:
        raise SystemExit(f"tracks not in manifest: {sorted(missing)}")

    load_start = time.perf_counter()
    separator = openunmix.umxhq(device="cpu")
    separator.freeze()
    model_load_seconds = time.perf_counter() - load_start
    parameters_total = sum(p.numel() for p in separator.parameters())
    per_target_parameters = {
        name: sum(p.numel() for p in model.parameters())
        for name, model in separator.target_models.items()
    }

    results = []
    total_separation = 0.0
    for track in tracks:
        track.verify()
        mixture = load_wav(track.path("mixture"))
        reference_drums = load_wav(track.path("drums"))
        if mixture.sample_rate != int(separator.sample_rate):
            raise SystemExit(
                f"{track.track_id}: {mixture.sample_rate} Hz input, model expects "
                f"{separator.sample_rate} Hz"
            )

        start = time.perf_counter()
        estimates = _run_track(separator, mixture)
        separation_seconds = time.perf_counter() - start
        total_separation += separation_seconds

        track_dir = work_dir / track.track_id
        track_dir.mkdir(parents=True, exist_ok=True)
        np.save(track_dir / "drums.npy", estimates["drums"])

        mixture_mono = _mono(mixture.samples)
        reference_drums_mono = _mono(reference_drums.samples)
        estimated_drums_mono = _mono(estimates["drums"])
        n = min(
            mixture_mono.size,
            reference_drums_mono.size,
            estimated_drums_mono.size,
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

        mixture_lag, mix_slice, drum_slice = _aligned_views(
            mixture_mono, reference_drums_mono
        )
        aligned_reference_drumless = mixture_mono[mix_slice] - reference_drums_mono[drum_slice]
        aligned_estimated_drumless = estimated["drumless"][mix_slice]
        stem_lag, aligned_drums_si_sdr = _aligned_si_sdr(
            reference_drums_mono, estimated_drums_mono
        )
        aligned_drumless_si_sdr = si_sdr(
            aligned_reference_drumless, aligned_estimated_drumless
        )

        results.append(
            {
                "track_id": track.track_id,
                "duration_seconds": n / mixture.sample_rate,
                "separation_seconds": round(separation_seconds, 3),
                "separation": metrics.to_dict(),
                "separation_alignment_aux": {
                    "aligned_drums_si_sdr": aligned_drums_si_sdr,
                    "aligned_drumless_si_sdr": aligned_drumless_si_sdr,
                    "estimate_vs_reference_drums_lag_samples": stem_lag,
                    "mixture_vs_reference_drums_lag_samples": mixture_lag,
                    "mixture_vs_reference_drums_lag_ms": round(
                        1000.0 * mixture_lag / mixture.sample_rate, 3
                    ),
                    "note": (
                        "Auxiliary diagnostic only; the primary metrics keep the "
                        "dataset's own stem alignment, exactly as the Demucs MDB baseline."
                    ),
                },
            }
        )
        print(
            f"{track.track_id}: drums SI-SDR {metrics.drums_si_sdr:.2f} dB, "
            f"drumless SI-SDR {metrics.drumless_si_sdr:.2f} dB, "
            f"residual {metrics.residual_drums_db:.2f} dB, "
            f"LSD {metrics.non_drum_damage_lsd_db:.2f} dB, {separation_seconds:.1f} s"
        )

    def mean(key: str) -> float | None:
        values = [r["separation"][key] for r in results if r["separation"][key] is not None]
        return float(np.mean(values)) if values else None

    result = {
        "model": args.model,
        "device": "cpu",
        "threads": args.threads,
        "torch_version": torch.__version__,
        "sample_rate": int(separator.sample_rate),
        "parameters_total": parameters_total,
        "parameters_per_target": per_target_parameters,
        "model_load_seconds": round(model_load_seconds, 3),
        "separation_seconds_total": round(total_separation, 3),
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "aggregate": {
            "tracks": len(results),
            "drums_si_sdr": mean("drums_si_sdr"),
            "drumless_si_sdr": mean("drumless_si_sdr"),
            "residual_drums_db": mean("residual_drums_db"),
            "non_drum_damage_lsd_db": mean("non_drum_damage_lsd_db"),
        },
        "tracks": results,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")


if __name__ == "__main__":
    main()
