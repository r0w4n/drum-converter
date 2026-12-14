#!/usr/bin/env python3
"""Score Open-Unmix on the bounded MDB Drums subset used for the Demucs baseline.

This reuses the merged benchmark's separation metrics exactly as
``research/mdb-drums/run_mdb_baseline.py`` does: mono mixture, mono drum stem,
reference drumless = mono mixture - mono drum stem, and
``drum_bench.metrics.evaluate_separation`` for drums SI-SDR, drumless SI-SDR,
residual drums and non-drum LSD.

Run inside the pinned Open-Unmix environment (see ``requirements.lock.txt``).
MDB audio and Open-Unmix weights stay outside the checkout.

Usage:
    TORCH_HOME=/tmp/openunmix-weights python evaluate_openunmix_mdb.py \
        --mdb-root "/tmp/mdb/MDBDrums-<commit>" \
        --manifest ../../mdb-drums/output/mdb-manifest.json \
        --work-dir /tmp/openunmix-mdb --json-out logs/openunmix-mdb-separation.json
"""

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import openunmix

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmark"))
sys.path.insert(0, str(REPO_ROOT / "research" / "mdb-drums"))

from drum_bench.audio import load_wav  # noqa: E402
from drum_bench.datasets import Manifest  # noqa: E402
from drum_bench.metrics import evaluate_separation, si_sdr  # noqa: E402


def best_lag(reference: np.ndarray, estimate: np.ndarray) -> int:
    """Sample lag maximising cross-correlation (matches the MDB baseline helper)."""

    n = min(reference.size, estimate.size)
    size = 1 << int(np.ceil(np.log2(2 * n - 1)))
    cross = np.fft.irfft(
        np.fft.rfft(reference[:n], size) * np.conj(np.fft.rfft(estimate[:n], size)), size
    )
    lags = np.concatenate([np.arange(0, n), np.arange(-(n - 1), 0)])
    values = np.concatenate([cross[:n], cross[-(n - 1):]])
    return int(lags[int(np.argmax(values))])


def aligned_si_sdr(reference: np.ndarray, estimate: np.ndarray) -> tuple[int, float | None]:
    lag = best_lag(reference, estimate)
    if lag > 0:
        reference, estimate = reference[lag:], estimate[: reference.size - lag]
    elif lag < 0:
        reference, estimate = reference[:lag], estimate[-lag:]
    return lag, si_sdr(reference, estimate)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mdb-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--json-out")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", default="umxhq")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    separator = openunmix.umxhq(device="cpu")
    separator.freeze()
    load_seconds = time.time() - t0

    manifest = Manifest.load(args.manifest, root=args.mdb_root)
    tracks = list(manifest.tracks_for_split("validation"))

    result = {
        "model": args.model,
        "device": "cpu",
        "threads": args.threads,
        "sample_rate": int(separator.sample_rate),
        "load_seconds": round(load_seconds, 3),
        "tracks": {},
        "aggregate": {},
    }

    per_track = []
    for track in tracks:
        mixture = load_wav(track.path("mixture"))
        reference_drums = load_wav(track.path("drums"))
        if mixture.sample_rate != int(separator.sample_rate):
            raise ValueError(f"unexpected sample rate {mixture.sample_rate}")

        audio = torch.from_numpy(mixture.samples.copy())  # (channels, samples)
        start = time.time()
        with torch.no_grad():
            estimates = separator(audio.unsqueeze(0))
        run_seconds = time.time() - start
        estimates = separator.to_dict(estimates)
        drums_stereo = estimates["drums"][0].cpu().numpy()  # (channels, samples)
        drums_est = drums_stereo.mean(axis=0, keepdims=True)

        np.save(work / f"{track.track_id}-drums-est.npy", drums_est)

        mixture_mono = mixture.as_mono_array()
        drums_ref = reference_drums.as_mono_array()
        n = min(mixture_mono.size, drums_ref.size, drums_est.shape[1])
        mixture_mono = mixture_mono[:n]
        drums_ref = drums_ref[:n]
        drums_est = drums_est[:, :n]

        reference = {
            "drums": drums_ref,
            "drumless": mixture_mono - drums_ref,
        }
        estimated = {
            "drums": drums_est,
            "drumless": mixture_mono - drums_est,
        }
        metrics = evaluate_separation(estimated, reference)
        lag, aligned = aligned_si_sdr(drums_ref, drums_est[0])

        entry = metrics.to_dict()
        entry.update(
            {
                "duration_seconds": round(n / mixture.sample_rate, 3),
                "separation_wall_seconds": round(run_seconds, 3),
                "alignment_lag_samples": lag,
                "drums_si_sdr_aligned": aligned,
            }
        )
        result["tracks"][track.track_id] = entry
        per_track.append(entry)
        print(
            f"{track.track_id}: drums SI-SDR {entry['drums_si_sdr']:.2f} dB, "
            f"drumless {entry['drumless_si_sdr']:.2f} dB, "
            f"residual {entry['residual_drums_db']:.2f} dB, "
            f"LSD {entry['non_drum_damage_lsd_db']:.2f} dB, "
            f"wall {entry['separation_wall_seconds']:.2f} s"
        )

    keys = ["drums_si_sdr", "drumless_si_sdr", "residual_drums_db", "non_drum_damage_lsd_db", "drums_si_sdr_aligned"]
    result["aggregate"] = {
        key: float(np.mean([entry[key] for entry in per_track])) for key in keys
    }
    result["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    result["torch_version"] = torch.__version__
    result["openunmix_version"] = getattr(openunmix, "__version__", "unknown")

    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w") as handle:
            handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
