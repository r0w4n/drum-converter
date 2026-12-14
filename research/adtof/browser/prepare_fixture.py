#!/usr/bin/env python3
"""Prepare deterministic fixtures and the Python ONNX Runtime reference.

For each requested frame count this writes:

- ``input-<frames>.bin``: deterministic float32 input, shape (1, frames, 84, 1)
- ``expected-<frames>.bin``: Python ONNX Runtime CPU output for that input
- ``reference.json``: shapes, parity source, Python CPU latency (warm-up and
  repeats) and model checksum.

The same deterministic input is rebuilt in the browser by reading the .bin
fixture, so browser/Python parity is measured on identical bytes. No binary
fixture is committed to the repository.

Usage:
    python prepare_fixture.py MODEL.onnx OUT_DIR [--frames 400 3000 18000]
        [--repeats 3] [--warmup 1]
"""
import argparse
import hashlib
import json
import math
import os
import resource
import statistics
import time

import numpy as np
import onnxruntime as ort

DEFAULT_FRAMES = [400, 3000, 18000]  # 4 s, 30 s and 3 min at 100 fps
FPS = 100
BINS = 84


def deterministic_input(frames):
    # Same formula as research/adtof/browser/index.html's earlier smoke test:
    # sin(0.01 * t + 0.1 * f) * 0.5, rounded to float32.
    values = [math.sin(0.01 * t + 0.1 * f) * 0.5 for t in range(frames) for f in range(BINS)]
    return np.asarray(values, dtype=np.float32).reshape(1, frames, BINS, 1)


def max_rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out_dir")
    parser.add_argument("--frames", nargs="+", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    reference = {
        "model": os.path.basename(args.model),
        "model_bytes": os.path.getsize(args.model),
        "model_sha256": sha256(args.model),
        "onnxruntime": ort.__version__,
        "providers": session.get_providers(),
        "fps": FPS,
        "bins": BINS,
        "input_shape": [1, "frames", BINS, 1],
        "output_shape": [1, "frames", 5],
        "input_formula": "float32(sin(0.01 * t + 0.1 * f) * 0.5) for t in frames, f in 84 bins",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "frames": args.frames,
        "python": {},
        "rss_mib_high_water": max_rss_mib(),
    }

    for frames in args.frames:
        x = deterministic_input(frames)
        x.tofile(os.path.join(args.out_dir, f"input-{frames}.bin"))

        for _ in range(args.warmup):
            session.run([output_name], {input_name: x})
        runs = []
        output = None
        for _ in range(args.repeats):
            start = time.perf_counter()
            output = session.run([output_name], {input_name: x})[0]
            runs.append(time.perf_counter() - start)

        output.astype(np.float32).tofile(os.path.join(args.out_dir, f"expected-{frames}.bin"))
        reference["python"][str(frames)] = {
            "frames": frames,
            "audio_seconds": frames / FPS,
            "runs_ms": [round(value * 1000, 3) for value in runs],
            "median_ms": round(statistics.median(runs) * 1000, 3),
            "min_ms": round(min(runs) * 1000, 3),
            "max_ms": round(max(runs) * 1000, 3),
            "output_length": int(output.size),
            "output_shape": list(output.shape),
        }
        print(f"{frames} frames ({frames / FPS:.1f} s): "
              f"python median {reference['python'][str(frames)]['median_ms']:.1f} ms")

    with open(os.path.join(args.out_dir, "reference.json"), "w") as fh:
        json.dump(reference, fh, indent=2)
    print(f"wrote fixtures and reference.json to {args.out_dir}")


if __name__ == "__main__":
    main()
