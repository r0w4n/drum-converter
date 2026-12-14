#!/usr/bin/env python3
"""Run the Open-Unmix (umxhq) reference separator on the shared 3 s clip.

Records wall time, peak RSS, model parameter count and per-target weight sizes,
then writes the four stems so ``analyze_separation.py`` can score them with the
same metrics used for Demucs.

Weights are downloaded to ``TORCH_HOME`` (outside the repository).

Usage:
    TORCH_HOME=/tmp/openunmix-weights python separate_openunmix.py \
        --signal-dir /tmp/openunmix-signal --out-dir /tmp/openunmix-run \
        --json-out logs/openunmix-separation.json
"""

import argparse
import json
import os
import resource
import time

import soundfile as sf
import torch

import openunmix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signal-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json-out")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", default="umxhq")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)

    audio, rate = sf.read(os.path.join(args.signal_dir, "mixture.wav"), always_2d=True, dtype="float32")
    audio = torch.from_numpy(audio.T)  # (channels, samples)

    t0 = time.time()
    separator = openunmix.umxhq(device="cpu")
    separator.freeze()
    load_seconds = time.time() - t0

    params = sum(p.numel() for p in separator.parameters())
    per_target_params = {name: sum(p.numel() for p in m.parameters()) for name, m in separator.target_models.items()}

    t1 = time.time()
    with torch.no_grad():
        estimates = separator(audio.unsqueeze(0))
    run_seconds = time.time() - t1

    estimates = separator.to_dict(estimates)
    for name, est in estimates.items():
        sf.write(
            os.path.join(args.out_dir, f"{name}.wav"),
            est[0].T.cpu().numpy(),
            int(separator.sample_rate),
        )

    result = {
        "model": args.model,
        "device": "cpu",
        "threads": args.threads,
        "input_seconds": audio.shape[1] / rate,
        "sample_rate": int(separator.sample_rate),
        "parameters_total": params,
        "parameters_per_target": per_target_params,
        "load_seconds": round(load_seconds, 3),
        "separation_wall_seconds": round(run_seconds, 3),
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "torch_version": torch.__version__,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
