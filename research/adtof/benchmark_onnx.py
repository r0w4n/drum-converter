#!/usr/bin/env python3
"""Check ONNX/TensorFlow parity and measure ONNX Runtime CPU cost for ADTOF.

The reference implementation is TensorFlow/Keras (ADTOF's original runtime), so
parity is checked against it rather than against PyTorch.

Usage:
    TF_USE_LEGACY_KERAS=1 python benchmark_onnx.py MODEL.onnx [FRAMES]
"""
import os
import resource
import statistics
import sys
import time

import numpy as np
import onnxruntime as ort

from adtof.model.model import Model

FRAMES = 400  # 4 s at 100 fps, the training sequence length


def max_rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main(model_path, frames=FRAMES):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, frames, 84, 1)).astype(np.float32)

    model, _ = Model.modelFactory(modelName="Frame_RNN", scenario="adtofAll", fold=0)
    tf_out = np.asarray(model.model.predict_on_batch(x))

    rss_before = max_rss_mib()
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    for _ in range(3):
        session.run([output_name], {input_name: x})
    timings = []
    for _ in range(20):
        start = time.perf_counter()
        onnx_out = session.run([output_name], {input_name: x})[0]
        timings.append(time.perf_counter() - start)
    rss_after = max_rss_mib()

    diff = np.abs(tf_out - onnx_out)
    print(f"input shape: {x.shape} ({frames} frames = {frames / 100:.1f}s at 100 fps)")
    print(f"onnx model size: {os.path.getsize(model_path)} bytes")
    print(f"parity max abs diff: {diff.max():.3e}")
    print(f"parity mean abs diff: {diff.mean():.3e}")
    print(f"tf output range: {tf_out.min():.4f}..{tf_out.max():.4f}")
    print(f"onnx output range: {onnx_out.min():.4f}..{onnx_out.max():.4f}")
    print(f"cpu latency median: {statistics.median(timings) * 1000:.1f} ms")
    print(f"cpu latency min/max: {min(timings) * 1000:.1f} / {max(timings) * 1000:.1f} ms")
    print(f"rss before session: {rss_before:.1f} MiB")
    print(f"rss high-water after runs: {rss_after:.1f} MiB")
    print(f"onnxruntime: {ort.__version__} providers={ort.get_available_providers()}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        raise SystemExit(2)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else FRAMES)
