#!/usr/bin/env python3
"""Generate ADTOF Frame_RNN events for the Groove velocity subset.

This is the production-transcriber wiring for the velocity matched-onset view.
It runs inside the pinned ADTOF environment from issue #100 and records the
model identity, checkout commit, checkpoint checksums, peak-picking thresholds
and input audio checksums alongside the events.  No weights or audio are
written into the repository.

Example (after sourcing the pinned environment)::

    python research/velocity/run_adtof_events.py \
        --adtof-root "$ADTOF_ROOT" \
        --selection-json research/velocity/results/groove-subset-expanded-selection.json \
        --audio-dir "$BASE/data/groove-subset-expanded" \
        --output-dir "$BASE/work/adtof-events" --split held-out --resume

Each recording becomes ``<id with / replaced by __>.json``; ``index.json``
holds the shared provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

ADTOF_SAMPLE_RATE = 44100
GM_TO_INSTRUMENT = {35: "kick", 38: "snare", 47: "tom", 42: "hihat", 49: "crash"}
GM_LABELS = {35: "BD", 38: "SD", 47: "TT", 42: "HH", 49: "CY+RD"}
CLASS_ORDER = [35, 38, 47, 42, 49]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head(root: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _checkpoint_checksums(root: Path) -> dict[str, str]:
    checksums = {}
    for path in sorted(root.glob("adtof/models/Frame_RNN_adtofAll_0*")):
        checksums[path.name] = _sha256(path)
    return checksums


def _resample(samples: np.ndarray, sample_rate: int, target: int) -> np.ndarray:
    if sample_rate == target:
        return samples
    from math import gcd

    from scipy.signal import resample_poly

    divisor = gcd(int(sample_rate), int(target))
    return resample_poly(samples, target // divisor, int(sample_rate) // divisor, axis=0).astype(
        np.float32
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adtof-root", required=True)
    parser.add_argument("--selection-json", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--split", default="held-out", choices=("development", "validation", "held-out")
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    adtof_root = Path(args.adtof_root).resolve()
    selection = json.loads(Path(args.selection_json).read_text())
    audio_dir = Path(args.audio_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(adtof_root))
    from adtof.model.model import Model  # noqa: E402
    from adtof.model.peakPicking import PeakPicking  # noqa: E402
    from adtof.model.track import Track  # noqa: E402

    load_start = time.perf_counter()
    model, hparams = Model.modelFactory(modelName="Frame_RNN", scenario="adtofAll", fold=0)
    if not model.weightLoadedFlag:
        raise SystemExit("pretrained ADTOF weights were not loaded")
    peak_picking = PeakPicking()
    peak_picking.setParameters(**hparams)
    load_seconds = time.perf_counter() - load_start

    provenance = {
        "model_id": "adtof-Frame_RNN-adtofAll-fold0",
        "model": "ADTOF Frame_RNN / adtofAll / fold 0",
        "repository": "https://github.com/MZehren/ADTOF",
        "commit": _git_head(adtof_root),
        "licence": "CC BY-NC-SA 4.0 (research use; no product adoption)",
        "checkpoint_sha256": _checkpoint_checksums(adtof_root),
        "input_sample_rate": ADTOF_SAMPLE_RATE,
        "frame_rate_hz": 100,
        "classes": {str(pitch): GM_LABELS[pitch] for pitch in CLASS_ORDER},
        "gm_to_instrument": {str(pitch): GM_TO_INSTRUMENT[pitch] for pitch in CLASS_ORDER},
        "velocity_predicted": False,
        "peak_thresholds": [float(value) for value in hparams["peakThreshold"]],
        "model_load_seconds": round(load_seconds, 3),
    }
    try:
        import madmom  # noqa: E402
        import tensorflow as tf  # noqa: E402

        provenance["versions"] = {
            "tensorflow": tf.__version__,
            "madmom": getattr(madmom, "__version__", "unknown"),
            "numpy": np.__version__,
            "soundfile": sf.__version__,
        }
    except Exception:  # pragma: no cover - provenance only
        provenance["versions"] = {}

    processed = 0
    entries = []
    for item in selection["recordings"]:
        if item.get("velocity_split") != args.split:
            continue
        if args.limit is not None and processed >= args.limit:
            break
        recording_id = item["id"]
        target = output_dir / (recording_id.replace("/", "__") + ".json")
        if args.resume and target.is_file():
            entries.append(json.loads(target.read_text())["provenance_entry"])
            continue
        audio_path = audio_dir / item["audio_filename"]
        if not audio_path.is_file():
            print(f"missing audio {audio_path}; rerun the subset fetch", flush=True)
            continue
        samples, sample_rate = sf.read(str(audio_path), always_2d=True, dtype="float32")
        samples = _resample(samples, int(sample_rate), ADTOF_SAMPLE_RATE)
        with tempfile.TemporaryDirectory(prefix="velocity-adtof-") as temporary:
            prepared = Path(temporary) / "input.wav"
            sf.write(prepared, samples, ADTOF_SAMPLE_RATE, subtype="FLOAT")
            start = time.perf_counter()
            track = Track(str(prepared), **hparams)
            activations = model.predict(track, **hparams)
            onsets = peak_picking.predict([activations], **hparams)[0]
            elapsed = time.perf_counter() - start
        events = [
            {
                "onset": round(float(onset), 6),
                "gm_pitch": int(pitch),
                "class": GM_LABELS[pitch],
                "instrument": GM_TO_INSTRUMENT[pitch],
            }
            for pitch, times in onsets.items()
            for onset in times
        ]
        events.sort(key=lambda event: (event["onset"], event["gm_pitch"]))
        entry = {
            "recording": recording_id,
            "session": item.get("session"),
            "drummer": item.get("drummer"),
            "split": item["velocity_split"],
            "audio_filename": item["audio_filename"],
            "audio_sha256": item.get("audio_sha256"),
            "audio_bytes": item.get("audio_bytes"),
            "duration_seconds": round(samples.shape[0] / ADTOF_SAMPLE_RATE, 3),
            "frames": int(activations.shape[0]),
            "inference_seconds": round(elapsed, 3),
            "event_count": len(events),
        }
        target.write_text(
            json.dumps(
                {
                    "provenance_entry": entry,
                    "transcriber": provenance,
                    "events": events,
                },
                indent=2,
            )
            + "\n"
        )
        entries.append(entry)
        processed += 1
        print(
            f"{recording_id}: {len(events)} events in {elapsed:.2f}s "
            f"({entry['duration_seconds']:.1f}s audio)",
            flush=True,
        )

    (output_dir / "index.json").write_text(
        json.dumps(
            {
                "transcriber": provenance,
                "split": args.split,
                "selection_json": str(Path(args.selection_json)),
                "recordings": entries,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {len(entries)} event files to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
