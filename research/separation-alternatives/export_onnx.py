#!/usr/bin/env python3
"""Export the Open-Unmix drums spectrogram model to ONNX and measure it on CPU.

The core ``OpenUnmix`` model is the compute-dominant part of the pipeline: three
bi-directional LSTM layers over a 2049-bin stereo magnitude spectrogram. The
Wiener filter and inverse STFT are parameter-free post-processing and stay out
of this probe.

For the exact 3 s mixture used by the Demucs records it records:

- ONNX file size
- parity against the PyTorch drums model output (SNR, SI-SDR, max abs error)
- onnxruntime CPU session load and real-clock inference time
- peak RSS

It also writes ``input.bin``, ``reference.bin`` and ``meta.json`` so the browser
probe can score onnxruntime-web against the same PyTorch reference.

Usage:
    TORCH_HOME=/tmp/openunmix-weights python export_onnx.py \
        --signal-dir /tmp/openunmix-signal --work-dir /tmp/openunmix-onnx \
        --json-out logs/openunmix-onnx.json
"""

import argparse
import json
import os
import resource
import time

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch

import openunmix


def parity(estimate, reference):
    estimate = estimate.reshape(-1).astype(np.float64)
    reference = reference.reshape(-1).astype(np.float64)
    err = estimate - reference
    ref_energy = float(np.dot(reference, reference) + 1e-12)
    err_energy = float(np.dot(err, err) + 1e-12)
    scale = float(np.dot(estimate, reference) / ref_energy)
    target = scale * reference
    noise = estimate - target
    return {
        "snr_db": float(10 * np.log10(ref_energy / err_energy)),
        "si_sdr_db": float(
            10 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(noise, noise) + 1e-12))
        ),
        "max_abs_error": float(np.max(np.abs(err))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signal-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--json-out")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)

    audio, rate = sf.read(os.path.join(args.signal_dir, "mixture.wav"), always_2d=True, dtype="float32")
    audio = torch.from_numpy(audio.T).unsqueeze(0)  # (1, channels, samples)

    separator = openunmix.umxhq(targets=["drums"], device="cpu")
    separator.freeze()
    drums_model = separator.target_models["drums"].eval()

    with torch.no_grad():
        mix_stft = separator.stft(audio)
        magnitude = separator.complexnorm(mix_stft)  # (1, channels, bins, frames)
        # The core OpenUnmix module takes (samples, channels, bins, frames) and
        # permutes to frame-major internally.
        x = magnitude.contiguous()
        reference = drums_model(x)

    onnx_path = os.path.join(args.work_dir, "openunmix-drums.onnx")
    export_error = None
    try:
        torch.onnx.export(
            drums_model,
            (x,),
            onnx_path,
            input_names=["spectrogram"],
            output_names=["drums_magnitude"],
            opset_version=args.opset,
            dynamo=False,
        )
    except Exception as exc:  # record the failure instead of hiding it
        export_error = f"{type(exc).__name__}: {exc}"

    result = {
        "model": "umxhq",
        "target": "drums",
        "opset": args.opset,
        "input_shape": list(x.shape),
        "sample_rate": int(rate),
        "export_succeeded": export_error is None,
        "export_error": export_error,
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
    }

    if export_error is None:
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
        result["onnx_size_bytes"] = os.path.getsize(onnx_path)
        result["onnx_parameter_tensor_bytes"] = int(
            sum(np.prod(t.dims) * 4 for t in model.graph.initializer)
        )
        result["onnx_ops"] = sorted({n.op_type for n in model.graph.node})

        np.save(os.path.join(args.work_dir, "input.npy"), x.numpy())
        np.save(os.path.join(args.work_dir, "reference.npy"), reference.detach().numpy())

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        t0 = time.time()
        session = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        result["cpu_load_seconds"] = round(time.time() - t0, 4)

        feed = {"spectrogram": x.numpy()}
        session.run(None, feed)  # warm-up
        times = []
        for _ in range(5):
            t1 = time.time()
            output = session.run(None, feed)[0]
            times.append(time.time() - t1)
        result["cpu_inference_seconds"] = times
        result["cpu_inference_median_seconds"] = round(float(np.median(times)), 4)
        result["cpu_parity"] = parity(output, reference.detach().numpy())
        result["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        # Browser fixtures (kept in the work dir, never committed).
        x.numpy().astype("<f4").tofile(os.path.join(args.work_dir, "input.bin"))
        reference.detach().numpy().astype("<f4").tofile(os.path.join(args.work_dir, "reference.bin"))
        with open(os.path.join(args.work_dir, "meta.json"), "w") as f:
            json.dump(
                {
                    "input_name": "spectrogram",
                    "output_name": "drums_magnitude",
                    "input_shape": list(x.shape),
                    "output_shape": list(reference.shape),
                    "sources": ["drums"],
                },
                f,
                indent=2,
            )

    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
