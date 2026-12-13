#!/usr/bin/env python3
"""Attempt to export htdemucs to ONNX and record the outcome.

This is a feasibility probe, not a promise that export works. On failure the
full traceback is printed and no partial model is claimed. On success the file
is written outside the repository (weights must never be committed).

Usage:
    python export_onnx.py --out /tmp/demucs-work/htdemucs.onnx [--opset 17] [--dynamo]
"""

import argparse
import os
import traceback

import torch
from demucs.pretrained import get_model


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, mix):
        return self.model(mix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamo", action="store_true")
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    bag = get_model("htdemucs")
    bag.eval()
    model = bag.models[0] if hasattr(bag, "models") else bag
    model.eval()

    n = int(model.samplerate * args.seconds)
    dummy = torch.zeros(1, model.audio_channels, n, dtype=torch.float32)
    wrapper = Wrapper(model).eval()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    print(f"torch {torch.__version__}, opset {args.opset}, dynamo={args.dynamo}")
    print(f"input shape {tuple(dummy.shape)}, output path {args.out}")
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                dummy,
                args.out,
                opset_version=args.opset,
                input_names=["mix"],
                output_names=["stems"],
                do_constant_folding=True,
                dynamo=args.dynamo,
            )
    except Exception:
        print("ONNX EXPORT FAILED")
        traceback.print_exc()
        raise SystemExit(1)

    print("ONNX EXPORT SUCCEEDED")
    print(f"onnx bytes: {os.path.getsize(args.out)}")


if __name__ == "__main__":
    main()
