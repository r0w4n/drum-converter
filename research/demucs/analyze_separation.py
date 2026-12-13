#!/usr/bin/env python3
"""Compare Demucs stems against the synthetic ground truth components.

Metrics (all scale-aware except SI-SDR):
- stem RMS in dBFS
- SI-SDR (dB) of each estimated stem against its synthetic component
- residual drum energy in the drumless output (mixture - drums_est), relative
  to the true drum component energy
- SI-SDR of the drumless output against the true non-drum components

SI-SDR is scale-invariant; residual drum energy is not, and Demucs rescales
stems to avoid clipping by default, so both are reported.

Usage:
    python analyze_separation.py --signal-dir DIR --stems-dir DIR [--json-out PATH]
"""

import argparse
import json
import os

import numpy as np
import soundfile as sf


def load_stereo(path):
    data, sr = sf.read(path, always_2d=True, dtype="float64")
    return data.T, sr  # (channels, samples)


def si_sdr(estimate, reference):
    estimate = estimate.reshape(-1)
    reference = reference.reshape(-1)
    ref_energy = np.dot(reference, reference) + 1e-12
    scale = np.dot(estimate, reference) / ref_energy
    target = scale * reference
    noise = estimate - target
    return float(10 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(noise, noise) + 1e-12)))


def rms_dbfs(x):
    return float(20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signal-dir", required=True)
    parser.add_argument("--stems-dir", required=True)
    parser.add_argument("--json-out")
    args = parser.parse_args()

    mix, sr = load_stereo(os.path.join(args.signal_dir, "mixture.wav"))
    gt = np.load(os.path.join(args.signal_dir, "ground_truth.npz"))
    gt = {k: gt[k].T.astype("float64") for k in gt.files}

    result = {"sample_rate": sr, "duration_seconds": mix.shape[1] / sr, "stems": {}}
    for name in ["drums", "bass", "other", "vocals"]:
        est, _ = load_stereo(os.path.join(args.stems_dir, f"{name}.wav"))
        n = min(est.shape[1], gt[name].shape[1])
        result["stems"][name] = {
            "rms_dbfs": rms_dbfs(est),
            "si_sdr_db_vs_ground_truth": si_sdr(est[:, :n], gt[name][:, :n]),
        }

    drums_est, _ = load_stereo(os.path.join(args.stems_dir, "drums.wav"))
    n = min(mix.shape[1], drums_est.shape[1])
    drumless = mix[:, :n] - drums_est[:, :n]
    true_non_drum = (gt["bass"] + gt["other"] + gt["vocals"])[:, :n]
    true_drums = gt["drums"][:, :n]
    residual = np.dot(drumless.reshape(-1), true_drums.reshape(-1)) / (
        np.dot(true_drums.reshape(-1), true_drums.reshape(-1)) + 1e-12
    )
    result["drumless"] = {
        "si_sdr_db_vs_true_non_drum": si_sdr(drumless, true_non_drum),
        "residual_drum_energy_ratio_db": float(20 * np.log10(abs(residual) + 1e-12)),
        "estimated_drum_component_scale_in_drumless": float(residual),
    }

    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        with open(args.json_out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
