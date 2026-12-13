#!/usr/bin/env python3
"""Build a tiny deterministic ONNX model for the browser WASM probe.

This model is *not* Demucs. It only proves whether onnxruntime-web can load and
run an ONNX graph with the WASM backend in headless Chromium, because htdemucs
could not be exported to ONNX (see the research record).

Usage:
    python make_tiny_onnx.py --out-dir DIR
"""

import argparse
import json
import os

import torch


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 3)
        with torch.no_grad():
            self.linear.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10.0)
            self.linear.bias.zero_()
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        return self.relu(self.linear(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    torch.manual_seed(0)
    model = Tiny().eval()
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    path = os.path.join(args.out_dir, "tiny.onnx")
    torch.onnx.export(
        model,
        x,
        path,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )
    expected = {
        "input": x.flatten().tolist(),
        "input_shape": list(x.shape),
        "output": model(x).detach().flatten().tolist(),
        "output_shape": [1, 3],
    }
    with open(os.path.join(args.out_dir, "tiny-expected.json"), "w") as f:
        json.dump(expected, f, indent=2)
        f.write("\n")
    print(json.dumps(expected, indent=2))


if __name__ == "__main__":
    main()
