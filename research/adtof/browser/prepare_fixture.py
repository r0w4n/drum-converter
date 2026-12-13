#!/usr/bin/env python3
"""Prepare a deterministic fixture for the browser ONNX Runtime Web harness.

Writes input.json, expected.json and a copy of the ONNX model into OUT_DIR. The
same deterministic input is reconstructed in JavaScript, so parity between the
Python CPU run and the browser WASM run can be measured without shipping any
binary fixture into the repository.

Usage:
    python prepare_fixture.py MODEL.onnx OUT_DIR [FRAMES]
"""
import json
import math
import os
import shutil
import sys

import numpy as np
import onnxruntime as ort

FRAMES = 400


def deterministic_input(frames):
    # Same formula as index.html's makeInput().
    values = [math.sin(0.01 * t + 0.1 * f) * 0.5 for t in range(frames) for f in range(84)]
    return np.asarray(values, dtype=np.float32).reshape(1, frames, 84, 1)


def main(model_path, out_dir, frames=FRAMES):
    os.makedirs(out_dir, exist_ok=True)
    x = deterministic_input(frames)
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    expected = session.run(None, {input_name: x})[0]

    with open(os.path.join(out_dir, "input.json"), "w") as fh:
        json.dump(x.reshape(-1).tolist(), fh)
    with open(os.path.join(out_dir, "expected.json"), "w") as fh:
        json.dump({"shape": list(expected.shape), "values": expected.reshape(-1).tolist()}, fh)
    shutil.copyfile(model_path, os.path.join(out_dir, "adtof_frame_rnn.onnx"))
    print(f"wrote fixture ({frames} frames) to {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        raise SystemExit(2)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) == 4 else FRAMES)
