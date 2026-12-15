#!/usr/bin/env python3
"""Prepare a long, documented mixture for the chunked browser memory probe.

The purpose is memory/latency scaling, not separation quality, so the input is a
short deterministic mixture looped to a target length. The source clip must be
self-generated or explicitly licensed; the provenance is written into meta.json
and the audio is never committed.

This writes:

  input.bin  - float32 stereo, channel-major ([1, 2, samples]), the same layout
               the existing htdemucs browser probe already feeds the graph;
  meta.json  - input shape, chunk/overlap configuration, provenance.

No PyTorch reference is computed: a full-song reference is expensive and the
question here is cost, not parity. The single 3 s parity result is recorded in
docs/research/records/2026-12-13-demucs-onnx-export-rewrite.md.

Usage:
    python prepare_long_song.py --input mixture.wav --out-dir browser-long \
        --duration-seconds 180 --chunk-seconds 7.8 --overlap-seconds 1.0
"""

import argparse
import json
import os

import numpy as np
import soundfile as sf

DEFAULT_PROVENANCE = (
    "Short self-generated synthetic mixture (make_test_signal.py, seed 1234) "
    "looped to the target length; no third-party audio. The extension is "
    "synthetic and used only for memory/latency scaling."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="short source WAV")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--duration-seconds", type=float, default=180.0)
    parser.add_argument("--chunk-seconds", type=float, default=7.8,
                        help="external chunk length fed to the graph")
    parser.add_argument("--overlap-seconds", type=float, default=1.0)
    parser.add_argument("--provenance", default=DEFAULT_PROVENANCE)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    audio, sr = sf.read(args.input, always_2d=True, dtype="float32")
    target = int(round(args.duration_seconds * sr))
    if audio.shape[0] == 0:
        raise SystemExit("empty input")
    repeats = int(np.ceil(target / audio.shape[0]))
    long = np.tile(audio, (repeats, 1))[:target]
    # Channel-major float32, matching the [1, channels, samples] graph input.
    mix = np.ascontiguousarray(long.T[None].astype(np.float32))
    mix.tofile(os.path.join(args.out_dir, "input.bin"))

    chunk_samples = int(round(args.chunk_seconds * sr))
    overlap_samples = int(round(args.overlap_seconds * sr))
    if overlap_samples >= chunk_samples:
        raise SystemExit("overlap must be smaller than the chunk")
    source_duration = audio.shape[0] / sr
    meta = {
        "input_shape": list(mix.shape),
        "sources": ["drums", "bass", "other", "vocals"],
        "samplerate": sr,
        "input_name": "mix",
        "output_name": "stems",
        "chunk_samples": chunk_samples,
        "overlap_samples": overlap_samples,
        "duration_seconds": target / sr,
        "source_duration_seconds": source_duration,
        "source_repeats": repeats,
        "provenance": args.provenance,
        "synthetic_extension": True,
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
