"""Small, dependency-light audio containers and WAV I/O.

The benchmark deliberately avoids a heavyweight audio stack in its core so the
same code runs in CI and in the restricted Central AI workflow environment.
WAV (PCM 8/16/24/32-bit and 32-bit float) is supported through the standard
library. Other formats can be added by an adapter without changing the
interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np


@dataclass(frozen=True)
class Audio:
    """Multi-channel float audio.

    ``samples`` has shape ``(channels, frames)`` and values nominally in
    ``[-1, 1]``. The container does not enforce that range because some models
    return unnormalised output; metrics are scale-invariant where it matters.
    """

    samples: np.ndarray
    sample_rate: int

    def __post_init__(self) -> None:
        samples = np.asarray(self.samples, dtype=np.float32)
        if samples.ndim == 1:
            samples = samples[None, :]
        if samples.ndim != 2:
            raise ValueError(f"expected 1-D or 2-D audio, got shape {samples.shape}")
        if samples.shape[1] == 0:
            raise ValueError("audio must contain at least one frame")
        if not np.all(np.isfinite(samples)):
            raise ValueError("audio contains non-finite samples")
        if int(self.sample_rate) <= 0:
            raise ValueError("sample_rate must be positive")
        object.__setattr__(self, "samples", samples.astype(np.float32, copy=False))
        object.__setattr__(self, "sample_rate", int(self.sample_rate))

    @property
    def channels(self) -> int:
        return int(self.samples.shape[0])

    @property
    def frames(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration(self) -> float:
        return self.frames / float(self.sample_rate)

    def mono(self) -> "Audio":
        if self.channels == 1:
            return self
        return Audio(self.samples.mean(axis=0, keepdims=True), self.sample_rate)

    def as_mono_array(self) -> np.ndarray:
        return self.mono().samples[0]


def zeros_like(audio: Audio) -> Audio:
    return Audio(np.zeros_like(audio.samples), audio.sample_rate)


def _pcm_to_float(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        return (data - 128.0) / 128.0
    if sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        return data / 32768.0
    if sample_width == 3:
        data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = data[:, 0] | (data[:, 1] << 8) | (data[:, 2] << 16)
        values = np.where(values >= 1 << 23, values - (1 << 24), values)
        return values.astype(np.float32) / float(1 << 23)
    if sample_width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32)
        return data / float(1 << 31)
    raise ValueError(f"unsupported WAV sample width: {sample_width} bytes")


def load_wav(path: str | Path) -> Audio:
    """Read a PCM or float WAV file into :class:`Audio`."""

    path = Path(path)
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.getnframes()
        compression = handle.getcomptype()
        raw = handle.readframes(frames)
    if compression != "NONE":
        raise ValueError(f"unsupported WAV compression: {compression}")

    if sample_width == 4:
        # The standard library cannot distinguish 32-bit PCM from float; the
        # benchmark writes 16-bit PCM, and datasets use integer PCM.
        data = _pcm_to_float(raw, sample_width)
    else:
        data = _pcm_to_float(raw, sample_width)
    data = data.reshape(-1, channels).T
    return Audio(data, sample_rate)


def save_wav(path: str | Path, audio: Audio) -> None:
    """Write 16-bit PCM WAV. Parent directories are created."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mono = audio.samples.T  # (frames, channels)
    clipped = np.clip(mono, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(audio.channels)
        handle.setsampwidth(2)
        handle.setframerate(audio.sample_rate)
        handle.writeframes(pcm.tobytes())


def sine(frequency: float, duration: float, sample_rate: int = 22050, amplitude: float = 0.5) -> Audio:
    """Deterministic mono sine, used only to exercise the harness."""

    t = np.arange(int(round(duration * sample_rate)), dtype=np.float32) / sample_rate
    return Audio(amplitude * np.sin(2 * np.pi * frequency * t)[None, :], sample_rate)
