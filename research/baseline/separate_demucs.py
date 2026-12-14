#!/usr/bin/env python3
"""Separate one BabySlakh mixture with the real pinned Demucs htdemucs model.

BabySlakh's 16 kHz release is resampled to Demucs' native 44.1 kHz, separated,
and the stems are resampled back to the mixture rate before being written as
32-bit float WAV. This keeps the benchmark metrics and the MIDI reference at the
dataset's own time base.

Run inside the pinned Demucs environment (see research/baseline/README.md).

Usage:
    python separate_demucs.py --mixture mix.wav --output-dir out/ [--model htdemucs]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio
from demucs.apply import apply_model
from demucs.pretrained import get_model


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_info(model_name: str) -> dict[str, object]:
    checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
    matches = sorted(checkpoints.glob("*.th")) if checkpoints.is_dir() else []
    if not matches:
        return {"path": None, "sha256": None, "bytes": None}
    path = matches[0]
    return {"path": path.name, "sha256": _sha256(path), "bytes": path.stat().st_size}


def _to_model_channels(samples: torch.Tensor, model_channels: int) -> torch.Tensor:
    if samples.shape[0] == model_channels:
        return samples
    if samples.shape[0] == 1:
        return samples.repeat(model_channels, 1)
    mono = samples.mean(dim=0, keepdim=True)
    return mono.repeat(model_channels, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixture", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="htdemucs")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("DEMUCS_THREADS", "4")))
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument(
        "--keep-model-rate",
        action="store_true",
        help="also write drums-model-rate.wav at the separator's native rate (cymbal round-trip test)",
    )
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    audio, sample_rate = sf.read(args.mixture, always_2d=True, dtype="float32")
    mixture = torch.from_numpy(audio.T)  # (channels, frames)

    torch.set_num_threads(args.threads)
    load_start = time.perf_counter()
    model = get_model(args.model)
    model.eval()
    model_load_seconds = time.perf_counter() - load_start
    model_channels = int(getattr(model, "audio_channels", 2))

    resample_start = time.perf_counter()
    working = _to_model_channels(mixture, model_channels)
    if sample_rate != model.samplerate:
        working = torchaudio.functional.resample(working, sample_rate, model.samplerate)
    resample_seconds = time.perf_counter() - resample_start

    start = time.perf_counter()
    with torch.no_grad():
        sources = apply_model(
            model,
            working[None],
            device="cpu",
            shifts=0,
            split=True,
            overlap=args.overlap,
            progress=False,
        )[0]
    separation_seconds = time.perf_counter() - start

    resample_start = time.perf_counter()
    target_frames = mixture.shape[1]
    stems: dict[str, np.ndarray] = {}
    drums_model_rate: np.ndarray | None = None
    for name, source in zip(model.sources, sources):
        if name == "drums" and args.keep_model_rate:
            drums_model_rate = source.numpy().astype(np.float32)
        if sample_rate != model.samplerate:
            source = torchaudio.functional.resample(source, model.samplerate, sample_rate)
        array = source.numpy()
        if array.shape[1] >= target_frames:
            array = array[:, :target_frames]
        else:
            array = np.pad(array, ((0, 0), (0, target_frames - array.shape[1])))
        stems[name] = array.astype(np.float32)
    drums = stems["drums"]
    drumless = mixture.numpy().astype(np.float32) - drums
    resample_seconds += time.perf_counter() - resample_start

    sf.write(output / "drums.wav", drums.T, sample_rate, subtype="FLOAT")
    sf.write(output / "drumless.wav", drumless.T, sample_rate, subtype="FLOAT")
    if drums_model_rate is not None:
        sf.write(
            output / "drums-model-rate.wav",
            drums_model_rate.T,
            model.samplerate,
            subtype="FLOAT",
        )

    stats = {
        "model": args.model,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "input_sample_rate": sample_rate,
        "model_sample_rate": model.samplerate,
        "input_seconds": round(mixture.shape[1] / sample_rate, 3),
        "model_load_seconds": round(model_load_seconds, 3),
        "resample_seconds": round(resample_seconds, 3),
        "separation_seconds": round(separation_seconds, 3),
        "overlap": args.overlap,
        "shifts": 0,
        "model_rate_stem": "drums-model-rate.wav" if drums_model_rate is not None else None,
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "weights": _checkpoint_info(args.model),
        "versions": {
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
        },
    }
    (output / "separation-stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
