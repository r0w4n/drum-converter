#!/usr/bin/env python3
"""Run the pinned E-GMD Onsets and Frames drums ONNX graph on a fixture.

This is the optional real-graph probe.  It needs ``numpy`` and
``onnxruntime`` and a locally cached ``oaf_drums.onnx``; weights are never
committed.  Without them it prints SKIP and exits 0, so the repository's
stdlib-only checks stay runnable.

It verifies the model SHA-256 before loading it, generates a deterministic
click/pattern fixture (no download), and records:

* input/output names and shapes, and the frame-count identity;
* bit-exact determinism across two runs;
* output-column order and class mapping;
* raw velocity range versus the clipped MIDI conversion;
* amplitude response at 0.5x and 1x;
* full-file versus two-chunk inference, which measures the chunk-edge effect
  instead of assuming it is confined to the edges;
* whole-process peak RSS and wall time for a single pass, so CPU memory and
  end-to-end probe cost are measured rather than only the model file size.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import sys
import time
from typing import Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from oaf_contract import (  # noqa: E402
    PITCH_ORDER,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    frame_count,
    mapping_hazards,
    pitch_instrument,
    velocity_to_midi,
)

MODEL_SHA256 = "23d4b05ce7e9715bdb4396823d68bc886e8a958fa9f6266c0f7132b78098b521"
MODEL_SIZE = 5_966_247
MODEL_URL = "https://huggingface.co/thebluescreen/oaf-drums-onnx/resolve/main/oaf_drums.onnx"
MODEL_REPO_COMMIT = "771fd5529062b9f6f0b58f01cc4b9819db046f4a"
FIXTURE_SECONDS = 2.0
CHUNK_SECONDS = 0.5
PARITY_EPSILON = 1e-5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def peak_rss_bytes() -> int | None:
    """Process peak resident set size, or ``None`` when it cannot be reported.

    ``ru_maxrss`` is KiB on Linux and the BSDs but bytes on macOS, so the
    platform is part of the conversion.  This is the whole process, including
    the NumPy and ONNX Runtime imports, not the graph alone.
    """

    try:
        usage = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (AttributeError, ValueError):
        return None
    if usage <= 0:
        return None
    return usage if sys.platform == "darwin" else usage * 1024


def _mib(value: int | None) -> float | None:
    return None if value is None else round(value / (1024 * 1024), 3)


def fixture_audio(seconds: float = FIXTURE_SECONDS):
    """Deterministic mono 44.1 kHz fixture in [-1, 1] (no download).

    Alternating low noise and decaying transients at fixed times.  It is a
    contract fixture, not music.
    """

    import numpy as np

    rng = random.Random(0)
    samples = int(seconds * SAMPLE_RATE)
    values = [rng.uniform(-0.04, 0.04) for _ in range(samples)]
    for index in range(0, samples, 4410):
        for offset in range(min(128, samples - index)):
            values[index + offset] += 0.6 * math.exp(-offset / 20.0) * math.sin(offset / 3.0)
    audio = np.asarray(values, dtype=np.float32)
    return np.clip(audio, -1.0, 1.0)


def _session(model: Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])


def _run(session, audio):
    import numpy as np

    waveform = np.asarray(audio, dtype=np.float32).reshape(1, -1)
    onset, velocity = session.run(None, {"waveform": waveform})
    return onset[0], velocity[0]


def probe(model: Path) -> dict[str, object]:
    import numpy as np
    import onnxruntime as ort

    if model.stat().st_size != MODEL_SIZE:
        raise SystemExit(f"model size {model.stat().st_size} != pinned {MODEL_SIZE}")
    digest = sha256(model)
    if digest != MODEL_SHA256:
        raise SystemExit(f"model sha256 {digest} != pinned {MODEL_SHA256}")

    peak_before_session = peak_rss_bytes()
    session = _session(model)
    peak_after_session = peak_rss_bytes()
    inputs = [{"name": item.name, "shape": item.shape, "type": item.type} for item in session.get_inputs()]
    outputs = [{"name": item.name, "shape": item.shape, "type": item.type} for item in session.get_outputs()]

    audio = fixture_audio()
    started = time.perf_counter()
    onset, velocity = _run(session, audio)
    single_pass_seconds = time.perf_counter() - started
    onset2, velocity2 = _run(session, audio)
    frames = frame_count(len(audio))

    full_diff_onset: list[float] = []
    full_diff_velocity: list[float] = []
    chunk_frames: list[int] = []
    chunk_samples = int(CHUNK_SECONDS * SAMPLE_RATE)
    chunk_started = time.perf_counter()
    for start in range(0, len(audio), chunk_samples):
        chunk = audio[start : start + chunk_samples]
        if len(chunk) < 2049:
            continue
        chunk_onset, chunk_velocity = _run(session, chunk)
        offset = start // SAMPLES_PER_FRAME
        count = min(len(chunk_onset), frames - offset)
        chunk_frames.append(count)
        full_diff_onset.extend(
            float(value)
            for value in np.abs(chunk_onset[:count] - onset[offset : offset + count]).max(axis=1)
        )
        full_diff_velocity.extend(
            float(value)
            for value in np.abs(chunk_velocity[:count] - velocity[offset : offset + count]).max(axis=1)
        )
    chunked_seconds = time.perf_counter() - chunk_started

    scaled = fixture_audio() * 0.5
    half_onset, _half_velocity = _run(session, scaled)
    raw_velocity = velocity.reshape(-1)
    finite = raw_velocity[np.isfinite(raw_velocity)]
    midi = [velocity_to_midi(float(value)) for value in raw_velocity[:64]]
    peak_rss = peak_rss_bytes()

    column_hits = {
        str(PITCH_ORDER[index]): {
            "instrument": pitch_instrument(index),
            "frames_above_0_5": int((onset[:, index] > 0.5).sum()),
            "max_onset_probability": round(float(onset[:, index].max()), 9),
        }
        for index in range(len(PITCH_ORDER))
    }

    return {
        "schema_version": 1,
        "kind": "oaf-drums-onnx-probe",
        "model": {
            "url": MODEL_URL,
            "huggingface_repo_commit": MODEL_REPO_COMMIT,
            "size_bytes": MODEL_SIZE,
            "sha256": MODEL_SHA256,
            "verified_before_load": True,
        },
        "runtime": {"onnxruntime": ort.__version__, "numpy": np.__version__},
        "graph": {"inputs": inputs, "outputs": outputs},
        "fixture": {
            "description": "deterministic 2 s mono 44.1 kHz click/noise fixture from a fixed seed",
            "seconds": FIXTURE_SECONDS,
            "samples": int(len(audio)),
            "peak": round(float(np.abs(audio).max()), 9),
            "downloaded": False,
        },
        "frame_contract": {
            "samples": int(len(audio)),
            "samples_per_frame": SAMPLES_PER_FRAME,
            "expected_frames": frames,
            "onset_frames": int(onset.shape[0]),
            "velocity_frames": int(velocity.shape[0]),
            "columns": int(onset.shape[1]),
            "matches": int(onset.shape[0]) == frames and int(velocity.shape[0]) == frames,
            "time_origin": "frame i is i / 100 s (package convention); front-end parameters are recorded in the research record",
        },
        "determinism": {
            "onset_bit_exact": bool(np.array_equal(onset, onset2)),
            "velocity_bit_exact": bool(np.array_equal(velocity, velocity2)),
        },
        "columns": column_hits,
        "velocity": {
            "raw_min": round(float(finite.min()), 9) if finite.size else None,
            "raw_max": round(float(finite.max()), 9) if finite.size else None,
            "raw_above_one": int((finite > 1.0).sum()),
            "raw_below_zero": int((finite < 0.0).sum()),
            "non_finite": int((~np.isfinite(raw_velocity)).sum()),
            "midi_clamped_first_64": midi,
            "note": "the graph does not clip velocity; int(clip(v,0,1)*127) is the contract",
        },
        "amplitude": {
            "run_peak_1_0_onset_mean": round(float(onset.mean()), 9),
            "run_peak_1_0_onset_max": round(float(onset.max()), 9),
            "run_peak_0_5_onset_mean": round(float(half_onset.mean()), 9),
            "run_peak_0_5_onset_max": round(float(half_onset.max()), 9),
            "note": "the log-mel front end is not amplitude invariant; callers must not rescale input casually",
        },
        "chunk_edges": {
            "chunk_seconds": CHUNK_SECONDS,
            "chunk_frame_counts": chunk_frames,
            "frames_compared": len(full_diff_onset),
            "onset_max_abs_diff": round(max(full_diff_onset), 9) if full_diff_onset else None,
            "onset_frames_over_epsilon": sum(1 for value in full_diff_onset if value > PARITY_EPSILON),
            "velocity_max_abs_diff": round(max(full_diff_velocity), 9) if full_diff_velocity else None,
            "epsilon": PARITY_EPSILON,
            "naive_chunk_parity": not any(value > PARITY_EPSILON for value in full_diff_onset),
            "note": "every frame can change when the input window changes; single-pass inference is the parity reference",
        },
        "cost": {
            "platform": sys.platform,
            "measurement": "whole-process peak RSS (resource.ru_maxrss) and wall time on this CPU runner",
            "peak_rss_mib": _mib(peak_rss),
            "peak_rss_before_session_mib": _mib(peak_before_session),
            "peak_rss_after_session_mib": _mib(peak_after_session),
            "session_additional_peak_mib": (
                None
                if peak_before_session is None or peak_after_session is None
                else _mib(max(0, peak_after_session - peak_before_session))
            ),
            "single_pass_seconds": round(single_pass_seconds, 6),
            "single_pass_audio_seconds": FIXTURE_SECONDS,
            "single_pass_real_time_factor": round(single_pass_seconds / FIXTURE_SECONDS, 6),
            "chunked_pass_seconds": round(chunked_seconds, 6),
            "chunked_chunks": len(chunk_frames),
            "note": (
                "CPU-only NumPy/ONNX Runtime on one runner: this excludes audio decode, browser and UI cost. "
                "Peak RSS covers the whole process, including imports. A single wall-time run is an "
                "order-of-magnitude cost, not a latency guarantee."
            ),
        },
        "mapping_hazards": mapping_hazards(),
        "limitations": [
            "Synthetic click/noise audio: onset and velocity values are not musical accuracy evidence.",
            "One CPU-only runtime; no browser, WebGPU or device measurement.",
            "No reference chart, so precision/recall are not computed here.",
            "Chunk parity is measured at 0.5 s only; longer chunks change the normalisation context.",
            "Cost is one CPU wall-time run of the process; browser end-to-end cost and corrected-chart burden are not measured here.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help="path to a cached oaf_drums.onnx")
    parser.add_argument("--output", default=None, help="probe JSON output path")
    args = parser.parse_args(argv)

    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError as error:
        print(f"SKIP: {error.name} is not installed (optional real-graph probe)")
        return 0
    if not args.model:
        print("SKIP: pass --model with a cached oaf_drums.onnx (weights are not in the repository)")
        return 0
    model = Path(args.model)
    if not model.is_file():
        print(f"SKIP: model not found at {model}")
        return 0

    report = probe(model)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload)
        print(f"wrote {output}")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
