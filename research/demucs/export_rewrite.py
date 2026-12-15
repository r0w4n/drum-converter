#!/usr/bin/env python3
"""Second ONNX export attempt for htdemucs after issue #15.

Issue #15 showed two independent failures:
  * legacy TorchScript exporter (opset 17): `aten::stft` has no complex symbolic;
  * dynamo / torch.export exporter (opset 18): data-dependent guards in
    `hdemucs.pad1d`.

This script applies one of two bounded changes and records the outcome:
  --mode asserts  : remove the data-dependent asserts from pad1d only.
  --mode rewrite  : additionally replace the complex STFT/iSTFT and the
                    complex-as-channels plumbing with real-valued tensor ops
                    (explicit real/imaginary paths implemented with matmuls
                    against DFT bases).

On request (--parity) a produced ONNX graph is compared against the unmodified
PyTorch model on the same deterministic input (SI-SDR and max absolute error).

Nothing here is a production runtime; weights and exported models stay outside
the repository.
"""

import argparse
import json
import math
import os
import time
import traceback
import types

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

import demucs.htdemucs as ht
from demucs.pretrained import get_model


# ----------------------------------------------------------------------------
# 1. pad1d without the data-dependent asserts (the dynamo guard source)
# ----------------------------------------------------------------------------
def pad1d_nocheck(x, paddings, mode="constant", value=0.0):
    length = x.shape[-1]
    padding_left, padding_right = paddings
    if mode == "reflect":
        max_pad = max(padding_left, padding_right)
        if length <= max_pad:
            extra_pad = max_pad - length + 1
            extra_pad_right = min(padding_right, extra_pad)
            extra_pad_left = extra_pad - extra_pad_right
            paddings = (padding_left - extra_pad_left, padding_right - extra_pad_right)
            x = F.pad(x, (extra_pad_left, extra_pad_right))
    return F.pad(x, paddings, mode, value)


# ----------------------------------------------------------------------------
# 2. real-valued STFT / iSTFT
# ----------------------------------------------------------------------------
def _dft_bases(n_fft, device, dtype):
    """cos/sin bases of shape (n_fft // 2 + 1, n_fft).

    Built from arange so the ONNX graph carries the small index tensors rather
    than two ~33 MB constant matrices (export with constant folding disabled).
    """
    n = torch.arange(n_fft, device=device, dtype=dtype)
    k = torch.arange(n_fft // 2 + 1, device=device, dtype=dtype)
    ang = (2.0 * math.pi / n_fft) * (k[:, None] * n[None, :])
    return torch.cos(ang), torch.sin(ang)


def real_spectro(x, n_fft, hop, window):
    """Equivalent of demucs.spec.spectro (normalized, center, reflect).

    Returns (real, imag), each with shape (*x.shape[:-1], n_fft // 2 + 1, frames).
    """
    shape = x.shape
    pad = n_fft // 2
    xp = F.pad(x.reshape(-1, shape[-1]), (pad, pad), mode="reflect")
    cos_b, sin_b = _dft_bases(n_fft, x.device, x.dtype)
    # Frame extraction and DFT in one strided convolution: this is exactly
    # sum_n x[t*hop + n] * window[n] * cos/sin(2*pi*k*n/N), i.e. an ONNX Conv.
    real = F.conv1d(xp.unsqueeze(1), (cos_b * window).unsqueeze(1), stride=hop)
    imag = -F.conv1d(xp.unsqueeze(1), (sin_b * window).unsqueeze(1), stride=hop)
    scale = math.sqrt(n_fft)
    real = (real / scale).reshape(*shape[:-1], real.shape[-2], real.shape[-1])
    imag = (imag / scale).reshape(*shape[:-1], imag.shape[-2], imag.shape[-1])
    return real, imag


def real_ispectro(real, imag, hop, length, window):
    """Equivalent of demucs.spec.ispectro (normalized, center, hann window)."""
    freq = real.shape[-2]
    n_fft = 2 * (freq - 1)
    lead = real.shape[:-2]
    real = real.reshape(-1, freq, real.shape[-1])
    imag = imag.reshape(-1, freq, imag.shape[-1])
    frames_n = real.shape[-1]

    cos_b, sin_b = _dft_bases(n_fft, real.device, real.dtype)
    weights = torch.full((freq,), 2.0, device=real.device, dtype=real.dtype)
    weights[0] = 1.0
    weights[-1] = 1.0
    # x_n = 1/sqrt(N) * (r0 + 2*sum(r_k cos - i_k sin) + r_N/2 (-1)^n)
    frames = (real * weights[:, None]).transpose(1, 2) @ cos_b
    frames = frames - (imag * weights[:, None]).transpose(1, 2) @ sin_b
    frames = frames / math.sqrt(n_fft)          # (batch, frames_n, n_fft)
    frames = frames * window

    out_len = (frames_n - 1) * hop + n_fft
    # Overlap-add with index_add (ONNX ScatterElements, reduction="add").
    idx = (torch.arange(frames_n, device=real.device)[:, None] * hop +
           torch.arange(n_fft, device=real.device)[None, :]).reshape(-1)
    batch = frames.shape[0]
    oa = torch.zeros(batch, out_len, device=frames.device, dtype=frames.dtype)
    oa = oa.index_add(1, idx, frames.reshape(batch, -1))
    env_src = window.pow(2)[None, :].expand(frames_n, n_fft).reshape(1, -1)
    env = torch.zeros(1, out_len, device=frames.device, dtype=frames.dtype)
    env = env.index_add(1, idx, env_src)
    oa = oa / env.clamp(min=1e-11)
    oa = oa[..., n_fft // 2: oa.shape[-1] - n_fft // 2]
    # torch.istft pads with zeros (or trims) to the requested length.
    oa = F.pad(oa, (0, length - oa.shape[-1]))
    return oa.reshape(*lead, length)


# ----------------------------------------------------------------------------
# 3. methods replacing the complex path on a single HTDemucs instance
# ----------------------------------------------------------------------------
def patch_rewrite(model):
    n_fft = model.nfft
    hop = model.hop_length
    window = torch.hann_window(n_fft, device=next(model.parameters()).device)

    def _spec(self, x):
        le = int(math.ceil(x.shape[-1] / hop))
        pad = hop // 2 * 3
        x = pad1d_nocheck(x, (pad, pad + le * hop - x.shape[-1]), mode="reflect")
        real, imag = real_spectro(x, n_fft, hop, window)
        real = real[..., :-1, 2:2 + le]
        imag = imag[..., :-1, 2:2 + le]
        return real, imag

    def _magnitude(self, z):
        real, imag = z
        return torch.stack([real, imag], dim=2).reshape(
            real.shape[0], real.shape[1] * 2, real.shape[2], real.shape[3])

    def _mask(self, z, m):
        b, s, c2, fr, t = m.shape
        out = m.view(b, s, -1, 2, fr, t).permute(0, 1, 2, 4, 5, 3)
        return out

    def _ispec(self, z, length=None, scale=0):
        z = F.pad(z, (0, 0, 0, 0, 0, 1))   # one extra frequency bin
        z = F.pad(z, (0, 0, 2, 2, 0, 0))   # two frames each side of time
        pad = hop // 2 * 3
        le = hop * int(math.ceil(length / hop)) + 2 * pad
        real = z[..., 0]
        imag = z[..., 1]
        lead = real.shape[:-2]
        out = real_ispectro(real.reshape(-1, real.shape[-2], real.shape[-1]),
                            imag.reshape(-1, imag.shape[-2], imag.shape[-1]),
                            hop, le, window)
        out = out.reshape(*lead, le)
        return out[..., pad:pad + length]

    model._spec = types.MethodType(_spec, model)
    model._magnitude = types.MethodType(_magnitude, model)
    model._mask = types.MethodType(_mask, model)
    model._ispec = types.MethodType(_ispec, model)


# ----------------------------------------------------------------------------
# 4. export + parity
# ----------------------------------------------------------------------------
class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, mix):
        return self.model(mix)


def si_sdr(est, ref, eps=1e-8):
    est = est.reshape(-1).double()
    ref = ref.reshape(-1).double()
    alpha = (est * ref).sum() / (ref.pow(2).sum() + eps)
    target = alpha * ref
    noise = est - target
    return float(10 * torch.log10(target.pow(2).sum() / (noise.pow(2).sum() + eps) + eps))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["asserts", "rewrite"], default="rewrite")
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--dynamo", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--input", help="mixture wav for parity (default: deterministic noise)")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--constant-folding", action="store_true",
                        help="let the exporter fold constant subgraphs (embeds the "
                             "DFT bases as constants; trades graph size for runtime work)")
    parser.add_argument("--dynamic-time", action="store_true",
                        help="export a dynamic sample axis so the graph accepts "
                             "chunks of a different length than the example input")
    parser.add_argument("--metrics-out")
    args = parser.parse_args()

    torch.manual_seed(0)
    bag = get_model("htdemucs")
    bag.eval()
    ref = bag.models[0]
    ref.eval()
    import copy
    model = copy.deepcopy(ref)  # same weights, patched/exported separately
    model.eval()

    if args.mode == "asserts":
        ht.pad1d = pad1d_nocheck
    else:
        ht.pad1d = pad1d_nocheck
        patch_rewrite(model)

    if args.input:
        audio, sr = sf.read(args.input, always_2d=True, dtype="float32")
        assert sr == model.samplerate
        mix = torch.from_numpy(audio.T)[None]
    else:
        n = int(model.samplerate * args.seconds)
        mix = torch.randn(1, model.audio_channels, n) * 0.1

    wrapper = Wrapper(model).eval()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"mode={args.mode} opset={args.opset} dynamo={args.dynamo} "
          f"input={tuple(mix.shape)} out={args.out}")
    result = {"mode": args.mode, "opset": args.opset, "dynamo": args.dynamo,
              "constant_folding": args.constant_folding,
              "dynamic_time": args.dynamic_time,
              "input_shape": list(mix.shape)}
    start = time.perf_counter()
    try:
        dynamic_axes = None
        if args.dynamic_time:
            dynamic_axes = {"mix": {2: "samples"}, "stems": {3: "samples"}}
        with torch.no_grad():
            torch.onnx.export(
                wrapper, mix, args.out,
                opset_version=args.opset,
                input_names=["mix"], output_names=["stems"],
                do_constant_folding=args.constant_folding,
                dynamic_axes=dynamic_axes,
                dynamo=args.dynamo,
            )
    except Exception:
        print("ONNX EXPORT FAILED")
        traceback.print_exc()
        result["export"] = "failed"
        if args.metrics_out:
            with open(args.metrics_out, "w") as f:
                json.dump(result, f, indent=2)
        raise SystemExit(1)
    result["export"] = "ok"
    result["export_seconds"] = round(time.perf_counter() - start, 2)
    result["onnx_bytes"] = os.path.getsize(args.out)
    print(f"ONNX EXPORT SUCCEEDED ({result['onnx_bytes']} bytes, "
          f"{result['export_seconds']} s)")

    if args.parity:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            t0 = time.perf_counter()
            expected = ref(mix).numpy()
            pt_seconds = time.perf_counter() - t0
            t0 = time.perf_counter()
            actual = sess.run(None, {"mix": mix.numpy()})[0]
            ort_seconds = time.perf_counter() - t0
        names = ref.sources
        per_stem = {}
        for i, name in enumerate(names):
            e = torch.from_numpy(expected[0, i])
            a = torch.from_numpy(actual[0, i])
            per_stem[name] = {
                "si_sdr_db": round(si_sdr(a, e), 3),
                "max_abs_error": float((a - e).abs().max()),
                "ref_rms": float(e.pow(2).mean().sqrt()),
                "err_rms": float((a - e).pow(2).mean().sqrt()),
            }
        result["parity"] = per_stem
        result["pytorch_seconds"] = round(pt_seconds, 3)
        result["onnxruntime_cpu_seconds"] = round(ort_seconds, 3)
        print(json.dumps({"parity": per_stem,
                          "pytorch_seconds": result["pytorch_seconds"],
                          "onnxruntime_cpu_seconds": result["onnxruntime_cpu_seconds"]},
                         indent=2))

    if args.metrics_out:
        with open(args.metrics_out, "w") as f:
            json.dump(result, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
