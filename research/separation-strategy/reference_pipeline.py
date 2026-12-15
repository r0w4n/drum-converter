#!/usr/bin/env python3
"""Produce the pinned Python Open-Unmix reference for the JS full-pipeline parity check.

The Open-Unmix browser evidence so far measured only the LSTM core. This script
runs the *whole* separator (STFT -> per-target spectrogram model -> Wiener/EM
post-processing -> iSTFT) with the pinned ``umxhq`` package and dumps every
intermediate stage as little-endian float32 so the JavaScript pipeline can be
compared stage by stage. It also exports the per-target spectrogram models to
ONNX with a dynamic frame axis, so one graph serves the 3 s and 30 s inputs.

Weights, ONNX models, audio and fixtures stay outside the checkout; only the
small JSON summary is written into ``logs/``.

Usage:
    TORCH_HOME=/path/to/weights python reference_pipeline.py \
        --signal-dir /tmp/os72/signal --work-dir /tmp/os72/fixtures-4t \
        --targets drums bass other vocals --niter 1 --json-out logs/reference-4target.json

Stage layouts written to ``<work-dir>/<stage>.bin`` (all float32, C order):
    mixture        [channels, samples]
    stft           [channels, bins, frames, 2]      (real, imag)
    magnitude      [channels, bins, frames]
    model_<t>      [channels, bins, frames]         (target model output)
    wiener_<t>     [sources, channels, bins, frames, 2]
    stem_<t>       [channels, samples]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import soundfile as sf
import torch

import openunmix
from openunmix import filtering, utils

N_FFT = 4096
N_HOP = 1024
WIENER_WIN_LEN = 300


def tensor_to_f32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype("<f4")


def make_frames_dynamic(graph: onnx.GraphProto, input_name: str, frames: int) -> list[str]:
    """Replace trace-time frame constants in Reshape shapes with the runtime frame dim.

    ``torch.onnx.export`` with ``dynamic_axes`` still bakes the traced frame count
    into some ``Reshape`` shape constants, so the graph only runs at the exported
    length. This rewrites every such constant ``[frames, ...]`` to
    ``Concat(Unsqueeze(Gather(Shape(input), 3), 0), [...])`` so one graph serves
    every input length.
    """
    consts = {n.output[0]: n for n in graph.node if n.op_type == "Constant"}
    reshapes_by_shape: dict[str, list] = {}
    for node in graph.node:
        if node.op_type == "Reshape":
            reshapes_by_shape.setdefault(node.input[1], []).append(node)
    const_consumers: dict[str, list] = {}
    for node in graph.node:
        for inp in node.input:
            const_consumers.setdefault(inp, []).append(node)

    rewritten = []
    for name, const in list(consts.items()):
        consumers = const_consumers.get(name, [])
        if name not in reshapes_by_shape or not consumers:
            continue
        if any(c.op_type != "Reshape" for c in consumers):
            continue
        value = numpy_helper.to_array(const.attribute[0].t)
        if value.ndim != 1 or int(value[0]) != frames:
            continue
        tail = value[1:].astype(np.int64)
        suffix = f"dynamic_frames_{len(rewritten)}"
        shape_out, frame_out, frame_1d = f"/{suffix}_shape", f"/{suffix}_frame", f"/{suffix}_frame1d"
        tail_name, axis_name, axes_name = f"/{suffix}_tail", f"/{suffix}_axis", f"/{suffix}_axes"
        final_shape = f"/{suffix}_final"
        graph.initializer.extend(
            [
                numpy_helper.from_array(np.array(3, dtype=np.int64), axis_name),
                numpy_helper.from_array(np.array([0], dtype=np.int64), axes_name),
                numpy_helper.from_array(tail, tail_name),
            ]
        )
        new_nodes = [
            helper.make_node("Shape", [input_name], [shape_out]),
            helper.make_node("Gather", [shape_out, axis_name], [frame_out], axis=0),
            helper.make_node("Unsqueeze", [frame_out, axes_name], [frame_1d]),
            helper.make_node("Concat", [frame_1d, tail_name], [final_shape], axis=0),
        ]
        # Insert before the first consumer so the graph stays topologically sorted.
        first = min(i for i, n in enumerate(graph.node) if n.op_type == "Reshape" and n.input[1] == name)
        for offset, node in enumerate(new_nodes):
            graph.node.insert(first + offset, node)
        for reshape in reshapes_by_shape[name]:
            reshape.input[1] = final_shape
        graph.node.remove(const)
        rewritten.append(name)
    return rewritten


def export_core(model: torch.nn.Module, name: str, frames: int, path: Path) -> dict:
    """Export one target core model with a dynamic frame axis."""
    x = torch.zeros(1, 2, N_FFT // 2 + 1, frames, dtype=torch.float32)
    with torch.no_grad():
        reference = model(x)
    torch.onnx.export(
        model,
        (x,),
        str(path),
        input_names=["spectrogram"],
        output_names=[f"{name}_magnitude"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"spectrogram": {3: "frames"}, f"{name}_magnitude": {3: "frames"}},
    )
    graph = onnx.load(str(path))
    rewritten = make_frames_dynamic(graph.graph, "spectrogram", frames)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "opset": 17,
        "dynamic_axes": {"spectrogram": {3: "frames"}, f"{name}_magnitude": {3: "frames"}},
        "dynamic_reshape_constants_rewritten": rewritten,
        "ops": sorted({node.op_type for node in graph.graph.node}),
        "reference_shape": list(reference.shape),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--signal-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--targets", nargs="+", default=["drums"])
    parser.add_argument("--niter", type=int, default=0)
    parser.add_argument("--residual", action="store_true")
    parser.add_argument("--wiener-win-len", type=int, default=WIENER_WIN_LEN)
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--json-out")
    args = parser.parse_args()

    torch.set_num_threads(4)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    audio_np, rate = sf.read(
        os.path.join(args.signal_dir, "mixture.wav"), always_2d=True, dtype="float32"
    )
    audio = torch.from_numpy(audio_np.T).unsqueeze(0)  # (1, channels, samples)
    channels = audio.shape[1]
    samples = audio.shape[2]

    t0 = time.perf_counter()
    separator = utils.load_separator(
        model_str_or_path="umxhq",
        targets=list(args.targets),
        niter=args.niter,
        residual=args.residual,
        wiener_win_len=args.wiener_win_len,
        device="cpu",
        pretrained=True,
        filterbank="torch",
    )
    separator.freeze()
    load_seconds = time.perf_counter() - t0

    target_names = list(separator.target_models)
    stages: dict[str, dict] = {}

    def save(name: str, array: np.ndarray, shape: list[int]) -> None:
        flat = np.ascontiguousarray(array, dtype="<f4").reshape(-1)
        flat.tofile(work / f"{name}.bin")
        stages[name] = {"file": f"{name}.bin", "shape": shape, "elements": int(flat.size)}

    save("mixture", tensor_to_f32(audio[0]), [channels, samples])

    # --- STFT and magnitude (identical calls to Separator.forward) -----------
    t1 = time.perf_counter()
    with torch.no_grad():
        mix_stft = separator.stft(audio)  # (1, ch, bins, frames, 2)
        magnitude = separator.complexnorm(mix_stft)  # (1, ch, bins, frames)
    stft_seconds = time.perf_counter() - t1
    bins = mix_stft.shape[2]
    frames = mix_stft.shape[3]
    save("stft", tensor_to_f32(mix_stft[0]), [channels, bins, frames, 2])
    save("magnitude", tensor_to_f32(magnitude[0]), [channels, bins, frames])

    # --- per-target core model outputs --------------------------------------
    with torch.no_grad():
        model_outputs = {}
        for name, module in separator.target_models.items():
            out = module(magnitude.detach().clone())
            model_outputs[name] = out
            save(f"model_{name}", tensor_to_f32(out[0]), [channels, bins, frames])
            if args.export_onnx:
                export_core(module, name, frames, work / f"{name}-core.onnx")

    # --- Wiener / EM post-processing (identical to Separator.forward) -------
    spectrograms = torch.zeros(
        magnitude.shape + (len(target_names),), dtype=audio.dtype
    )
    for j, name in enumerate(target_names):
        spectrograms[..., j] = model_outputs[name]
    spectrograms = spectrograms.permute(0, 3, 2, 1, 4)  # (1, frames, bins, ch, sources)
    mix_stft_fb = mix_stft.permute(0, 3, 2, 1, 4)  # (1, frames, bins, ch, 2)

    nb_sources = len(target_names) + (1 if args.residual else 0)
    targets_stft = torch.zeros(
        mix_stft_fb.shape + (nb_sources,), dtype=audio.dtype
    )
    t2 = time.perf_counter()
    pos = 0
    wiener_win_len = args.wiener_win_len or frames
    while pos < frames:
        cur = torch.arange(pos, min(frames, pos + wiener_win_len))
        pos = int(cur[-1]) + 1
        targets_stft[0, cur] = filtering.wiener(
            spectrograms[0, cur],
            mix_stft_fb[0, cur],
            args.niter,
            softmask=False,
            residual=args.residual,
        )
    wiener_seconds = time.perf_counter() - t2

    # (frames, bins, ch, 2, sources) -> (sources, ch, bins, frames, 2)
    wiener_view = targets_stft[0].permute(4, 2, 1, 0, 3).contiguous()
    stem_names = target_names + (["residual"] if args.residual else [])
    for j, name in enumerate(stem_names):
        save(f"wiener_{name}", tensor_to_f32(wiener_view[j]), [channels, bins, frames, 2])

    t3 = time.perf_counter()
    with torch.no_grad():
        estimates = separator.istft(
            targets_stft.permute(0, 5, 3, 2, 1, 4).contiguous(), length=samples
        )
    istft_seconds = time.perf_counter() - t3
    for j, name in enumerate(stem_names):
        save(f"stem_{name}", tensor_to_f32(estimates[0, j]), [channels, samples])

    meta = {
        "model": "umxhq",
        "targets": target_names,
        "residual": args.residual,
        "niter": args.niter,
        "wiener_win_len": args.wiener_win_len,
        "n_fft": N_FFT,
        "n_hop": N_HOP,
        "sample_rate": int(rate),
        "channels": channels,
        "samples": samples,
        "bins": bins,
        "frames": frames,
        "sources": nb_sources,
        "stages": stages,
    }
    (work / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    summary = {
        "model": "umxhq",
        "targets": target_names,
        "residual": args.residual,
        "niter": args.niter,
        "wiener_win_len": args.wiener_win_len,
        "sample_rate": int(rate),
        "input_seconds": samples / rate,
        "channels": channels,
        "samples": samples,
        "bins": bins,
        "frames": frames,
        "sources": nb_sources,
        "torch_version": torch.__version__,
        "openunmix_version": getattr(openunmix, "__version__", "unknown"),
        "load_seconds": round(load_seconds, 4),
        "stft_seconds": round(stft_seconds, 4),
        "wiener_seconds": round(wiener_seconds, 4),
        "istft_seconds": round(istft_seconds, 4),
        "stages": stages,
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")


if __name__ == "__main__":
    main()
