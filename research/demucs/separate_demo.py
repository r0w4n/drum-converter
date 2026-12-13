#!/usr/bin/env python3
"""Run Demucs separation without torchaudio's FFmpeg-backed loader.

The Demucs CLI loads audio through torchaudio, which in this environment needs
FFmpeg shared libraries that are not installed. This script keeps the real
Demucs model code and pretrained weights, reads the WAV with soundfile instead,
and calls demucs.apply.apply_model directly. It records wall time and peak RSS.

Usage:
    python separate_demo.py --input mixture.wav --out-dir OUT [--model htdemucs]
"""

import argparse
import json
import os
import resource
import time

import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="htdemucs")
    args = parser.parse_args()

    audio, sr = sf.read(args.input, always_2d=True, dtype="float32")
    mix = torch.from_numpy(audio.T)  # (channels, samples)
    model = get_model(args.model)
    model.eval()
    assert sr == model.samplerate, (sr, model.samplerate)

    torch.set_num_threads(int(os.environ.get("DEMUCS_THREADS", "4")))
    start = time.perf_counter()
    with torch.no_grad():
        sources = apply_model(
            model, mix[None], device="cpu", shifts=0, split=True, overlap=0.25, progress=False
        )[0]
    elapsed = time.perf_counter() - start

    os.makedirs(args.out_dir, exist_ok=True)
    for name, stem in zip(model.sources, sources):
        sf.write(
            os.path.join(args.out_dir, f"{name}.wav"),
            stem.T.numpy(),
            model.samplerate,
            subtype="FLOAT",
        )

    stats = {
        "model": args.model,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "input_seconds": mix.shape[1] / sr,
        "wall_seconds": round(elapsed, 3),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "shifts": 0,
        "split": True,
        "overlap": 0.25,
    }
    print(json.dumps(stats, indent=2))
    with open(os.path.join(args.out_dir, "run-stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
