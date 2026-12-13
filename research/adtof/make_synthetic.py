#!/usr/bin/env python3
"""Generate a short, deterministic, synthetic drum pattern.

The signal is labelled synthetic on purpose: it exercises the ADTOF model but
cannot establish transcription accuracy. Events are placed at known times so the
raw model activations can be inspected against them.

Usage:
    python make_synthetic.py OUTPUT.wav

Events (seconds, General MIDI pitch):
    0.00 BD(35)  0.25 HH(42)  0.50 SD(38)  0.75 HH(42)
    1.00 BD(35)  1.25 HH(42)  1.50 SD(38)  1.75 HH(42)  ... repeated
"""
import sys
import wave

import numpy as np

SR = 44100
# 8 s = 800 frames at the model's 100 fps frame rate. ADTOF's predict() uses a
# 400-frame warm-up, so a shorter signal would produce no prediction window.
DURATION = 8.0
EVENTS = [
    (beat + offset, pitch)
    for beat in range(8)
    for offset, pitch in ((0.00, 35), (0.25, 42), (0.50, 38), (0.75, 42))
]


def _bd(n, rng):
    t = np.arange(n) / SR
    return (0.9 * np.sin(2 * np.pi * (55 + 80 * np.exp(-t * 30)) * t) * np.exp(-t * 12)).astype(np.float64)


def _sd(n, rng):
    t = np.arange(n) / SR
    noise = rng.standard_normal(n) * np.exp(-t * 18)
    tone = 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25)
    return (0.6 * noise + tone).astype(np.float64)


def _hh(n, rng):
    t = np.arange(n) / SR
    # High-passed noise approximation: difference of successive noise samples.
    noise = np.diff(rng.standard_normal(n + 1))
    return (0.25 * noise * np.exp(-t * 60)).astype(np.float64)


def synth(seed=0):
    rng = np.random.default_rng(seed)
    signal = np.zeros(int(SR * DURATION), dtype=np.float64)
    generators = {35: _bd, 38: _sd, 42: _hh}
    for onset, pitch in EVENTS:
        start = int(round(onset * SR))
        length = min(int(0.2 * SR), len(signal) - start)
        if length <= 0:
            continue
        hit = generators[pitch](length, rng)
        signal[start:start + length] += hit
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = 0.9 * signal / peak
    return (signal * 32767).astype(np.int16)


def write_wav(path, samples, sr=SR):
    with wave.open(path, "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(samples.tobytes())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(2)
    write_wav(sys.argv[1], synth())
    print(f"wrote synthetic pattern ({len(EVENTS)} events, {DURATION}s) to {sys.argv[1]}")
