#!/usr/bin/env python3
"""Transcribe audio with the pinned ADTOF Frame_RNN checkpoint.

ADTOF predicts five General MIDI classes (BD, SD, TT, HH, CY+RD) and no
velocity. The class activations are peak-picked with ADTOF's published
per-class thresholds. The output JSON keeps both the raw GM onsets and the
mapped benchmark events so the taxonomy projection is explicit.

Run inside the pinned ADTOF environment (see research/baseline/README.md).

Usage:
    python transcribe_adtof.py --adtof-root /cache/ADTOF \
        --audio mixture=/tmp/mixture.wav --audio drums=/tmp/drums.wav \
        --output /tmp/adtof.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402


# ADTOF's feature extractor is defined at 44.1 kHz. BabySlakh is 16 kHz and the
# madmom loader falls back to ffmpeg (absent here) when asked to resample, so the
# audio is resampled explicitly before it reaches ADTOF.
ADTOF_SAMPLE_RATE = 44100

# ADTOF's five classes are GM percussion pitches. CY+RD merges crash and ride.
GM_TO_BENCHMARK = {35: "kick", 38: "snare", 47: "tom", 42: "hihat", 49: "crash"}
GM_LABELS = {35: "BD", 38: "SD", 47: "TT", 42: "HH", 49: "CY+RD"}
CLASS_ORDER = [35, 38, 47, 42, 49]


def activation_statistics(activations, thresholds: list[float]) -> dict[str, dict[str, float]]:
    """Per-class activation distribution and counts above the published thresholds."""

    import numpy as np

    stats: dict[str, dict[str, float]] = {}
    for index, pitch in enumerate(CLASS_ORDER):
        values = np.asarray(activations)[:, index]
        stats[GM_LABELS[pitch]] = {
            "max": round(float(values.max()), 6),
            "mean": round(float(values.mean()), 6),
            "std": round(float(values.std()), 6),
            "p50": round(float(np.percentile(values, 50)), 6),
            "p90": round(float(np.percentile(values, 90)), 6),
            "p95": round(float(np.percentile(values, 95)), 6),
            "p99": round(float(np.percentile(values, 99)), 6),
            "threshold": float(thresholds[index]),
            "frames_above_threshold": int((values > thresholds[index]).sum()),
        }
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adtof-root", required=True, help="pinned ADTOF checkout")
    parser.add_argument(
        "--audio",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="audio to transcribe; may be repeated",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--activation-dump",
        default=None,
        help="write the full per-frame activation matrices to this .npz (one array per --audio label)",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.adtof_root).resolve()))
    from adtof.model.model import Model  # noqa: E402
    from adtof.model.peakPicking import PeakPicking  # noqa: E402
    from adtof.model.track import Track  # noqa: E402

    inputs: list[tuple[str, str]] = []
    for item in args.audio:
        label, separator, path = item.partition("=")
        if not separator or not label or not path:
            raise SystemExit(f"--audio must be LABEL=PATH, got {item!r}")
        inputs.append((label, path))

    load_start = time.perf_counter()
    model, hparams = Model.modelFactory(modelName="Frame_RNN", scenario="adtofAll", fold=0)
    if not model.weightLoadedFlag:
        raise SystemExit("pretrained ADTOF weights were not loaded")
    peak_picking = PeakPicking()
    peak_picking.setParameters(**hparams)
    model_load_seconds = time.perf_counter() - load_start

    results = []
    activation_dump: dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory(prefix="adtof-input-") as temporary:
        for label, path in inputs:
            prepared = Path(temporary) / f"{label}.wav"
            samples, sample_rate = sf.read(path, always_2d=True, dtype="float32")
            if sample_rate != ADTOF_SAMPLE_RATE:
                samples = soxr.resample(samples, sample_rate, ADTOF_SAMPLE_RATE)
            sf.write(prepared, samples, ADTOF_SAMPLE_RATE, subtype="FLOAT")

            preprocess_start = time.perf_counter()
            track = Track(str(prepared), **hparams)
            preprocess_seconds = time.perf_counter() - preprocess_start

            predict_start = time.perf_counter()
            activations = model.predict(track, **hparams)  # (frames, 5)
            predict_seconds = time.perf_counter() - predict_start

            peak_start = time.perf_counter()
            onsets = peak_picking.predict([activations], **hparams)[0]
            peak_seconds = time.perf_counter() - peak_start

            events = [
                {
                    "onset": round(float(onset), 6),
                    "gm_pitch": int(pitch),
                    "class": GM_LABELS[pitch],
                    "instrument": GM_TO_BENCHMARK[pitch],
                }
                for pitch, times in onsets.items()
                for onset in times
            ]
            events.sort(key=lambda event: (event["onset"], event["gm_pitch"]))
            activation_dump[label] = np.asarray(activations, dtype=np.float32)
            results.append(
                {
                    "label": label,
                    "audio": str(Path(path).name),
                    "input_sample_rate": sample_rate,
                    "frames": int(activations.shape[0]),
                    "preprocess_seconds": round(preprocess_seconds, 3),
                    "predict_seconds": round(predict_seconds, 3),
                    "peak_pick_seconds": round(peak_seconds, 3),
                    "peak_thresholds": [float(value) for value in hparams["peakThreshold"]],
                    "activation_max": [round(float(value), 6) for value in activations.max(axis=0)],
                    "activation_stats": activation_statistics(
                        activations, [float(value) for value in hparams["peakThreshold"]]
                    ),
                    "onset_counts": {str(pitch): len(times) for pitch, times in onsets.items()},
                    "onsets": {str(pitch): [float(t) for t in times] for pitch, times in onsets.items()},
                    "events": events,
                }
            )

    import madmom  # noqa: E402
    import tensorflow as tf  # noqa: E402

    stats = {
        "model": "ADTOF Frame_RNN / adtofAll / fold 0",
        "model_load_seconds": round(model_load_seconds, 3),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "gm_mapping": {str(pitch): GM_TO_BENCHMARK[pitch] for pitch in GM_TO_BENCHMARK},
        "velocity_predicted": False,
        "versions": {
            "tensorflow": tf.__version__,
            "madmom": getattr(madmom, "__version__", "unknown"),
            "numpy": np.__version__,
        },
        "runs": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(stats, indent=2) + "\n")
    if args.activation_dump:
        dump_path = Path(args.activation_dump)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dump_path, **activation_dump)
    print(json.dumps({key: stats[key] for key in ("model", "model_load_seconds", "peak_rss_mib")}, indent=2))
    for run in results:
        print(f"{run['label']}: frames={run['frames']} events={len(run['events'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
