#!/usr/bin/env python3
"""Prepare the browser probe for the rewritten htdemucs ONNX graph.

The dynamo exporter writes weights to an external-data sidecar; onnxruntime-web
is simplest to feed a single self-contained file, so this inlines the external
data. It also dumps the deterministic mixture and the unmodified PyTorch
reference output as raw float32 so the page can measure browser parity.

Everything is written outside the repository (weights and audio are never
committed).

Usage:
    python prepare_demucs_browser.py --onnx rewrite-opset18.onnx \
        --input mixture.wav --out-dir browser-data
"""

import argparse
import json
import os

import numpy as np
import onnx
import soundfile as sf
import torch
from demucs.pretrained import get_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    model = onnx.load(args.onnx)  # follows external data
    onnx.external_data_helper.convert_model_from_external_data(model)
    onnx_path = os.path.join(args.out_dir, "htdemucs-rewrite.onnx")
    onnx.save(model, onnx_path)

    audio, sr = sf.read(args.input, always_2d=True, dtype="float32")
    mix = torch.from_numpy(audio.T)[None]
    mix.numpy().astype(np.float32).tofile(os.path.join(args.out_dir, "input.bin"))

    bag = get_model("htdemucs")
    bag.eval()
    ref = bag.models[0]
    assert sr == ref.samplerate
    with torch.no_grad():
        expected = ref(mix)
    expected.numpy().astype(np.float32).tofile(os.path.join(args.out_dir, "reference.bin"))

    meta = {
        "input_shape": list(mix.shape),
        "output_shape": list(expected.shape),
        "sources": list(ref.sources),
        "samplerate": sr,
        "onnx_bytes": os.path.getsize(onnx_path),
        "input_name": "mix",
        "output_name": "stems",
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
