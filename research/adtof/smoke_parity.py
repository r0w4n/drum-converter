#!/usr/bin/env python3
"""Smoke-test ONNX parity against the TensorFlow reference on a fixed input.

The fixture is deterministic: float32(sin(0.01 * t + 0.1 * f) * 0.5) for every
frame t and log-frequency bin f, the same formula used by the browser fixtures.
The TensorFlow/Keras checkpoint output is the Python reference; ONNX Runtime
output is compared against it.

The JSON result records input/output checksums, shape, per-class and overall
absolute error, and the versions involved, so a later run can be compared
without committing any binary artifact.

Requires the pinned ADTOF checkout on PYTHONPATH and TF_USE_LEGACY_KERAS=1.

Usage:
    TF_USE_LEGACY_KERAS=1 python smoke_parity.py MODEL.onnx OUT.json \
        [--frames 400] [--tolerance 1e-4]

Exit code 1 means parity exceeded the tolerance.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import tensorflow as tf

from adtof.model.model import Model

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "browser"))
from prepare_fixture import deterministic_input  # noqa: E402


def sha256_array(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--frames", type=int, default=400, help="frames at 100 fps (default: 400 = 4 s)")
    parser.add_argument("--tolerance", type=float, default=1e-4, help="max abs difference allowed (default: 1e-4)")
    args = parser.parse_args(argv)

    x = deterministic_input(args.frames)

    model, _ = Model.modelFactory(modelName="Frame_RNN", scenario="adtofAll", fold=0)
    assert model.weightLoadedFlag, "pretrained weights were not loaded"
    reference = np.asarray(model.model.predict_on_batch(x), dtype=np.float32)

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    onnx_out = np.asarray(session.run([output_name], {input_name: x})[0], dtype=np.float32)

    diff = np.abs(reference - onnx_out)
    per_class = [float(diff[:, :, c].max()) for c in range(diff.shape[-1])]
    result = {
        "model": os.path.basename(args.model),
        "model_bytes": os.path.getsize(args.model),
        "model_sha256": hashlib.sha256(open(args.model, "rb").read()).hexdigest(),
        "frames": args.frames,
        "input_shape": list(x.shape),
        "input_sha256": sha256_array(x),
        "reference_sha256": sha256_array(reference),
        "onnx_sha256": sha256_array(onnx_out),
        "reference_range": [float(reference.min()), float(reference.max())],
        "onnx_range": [float(onnx_out.min()), float(onnx_out.max())],
        "parity_max_abs": float(diff.max()),
        "parity_mean_abs": float(diff.mean()),
        "parity_max_abs_per_class": per_class,
        "tolerance": args.tolerance,
        "passed": bool(diff.max() <= args.tolerance),
        "versions": {
            "tensorflow": tf.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print(f"input {x.shape} sha256 {result['input_sha256'][:16]}")
    print(f"reference sha256 {result['reference_sha256'][:16]}  onnx sha256 {result['onnx_sha256'][:16]}")
    print(f"parity max abs {result['parity_max_abs']:.3e} (tolerance {args.tolerance:g})")
    print(f"parity mean abs {result['parity_mean_abs']:.3e}")
    print(f"per class max abs {[f'{v:.3e}' for v in per_class]}")
    print(f"wrote {args.out}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
