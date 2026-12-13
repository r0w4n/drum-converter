"""Model interfaces, a small registry and non-production reference models.

Adapters for real systems live in :mod:`drum_bench.adapters` and import their
heavy dependencies lazily. Importing this module must never import Demucs,
ADTOF, TensorFlow, PyTorch or madmom.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from .audio import Audio
from .events import DrumEvent


@runtime_checkable
class SeparationModel(Protocol):
    """Turn a mixture into named stems (at least ``drums`` and ``drumless``)."""

    model_id: str

    def separate(self, mixture: Audio) -> dict[str, Audio]: ...


@runtime_checkable
class TranscriptionModel(Protocol):
    """Turn audio into drum events."""

    model_id: str

    def transcribe(self, audio: Audio) -> list[DrumEvent]: ...


class ModelRegistryError(LookupError):
    pass


_SEPARATORS: dict[str, Callable[..., SeparationModel]] = {}
_TRANSCRIBERS: dict[str, Callable[..., TranscriptionModel]] = {}


def register_separation(name: str) -> Callable[[Callable[..., SeparationModel]], Callable[..., SeparationModel]]:
    def decorator(factory: Callable[..., SeparationModel]) -> Callable[..., SeparationModel]:
        if name in _SEPARATORS:
            raise ModelRegistryError(f"separation model {name!r} already registered")
        _SEPARATORS[name] = factory
        return factory

    return decorator


def register_transcription(name: str) -> Callable[[Callable[..., TranscriptionModel]], Callable[..., TranscriptionModel]]:
    def decorator(factory: Callable[..., TranscriptionModel]) -> Callable[..., TranscriptionModel]:
        if name in _TRANSCRIBERS:
            raise ModelRegistryError(f"transcription model {name!r} already registered")
        _TRANSCRIBERS[name] = factory
        return factory

    return decorator


def load_separation(name: str, **kwargs: Any) -> SeparationModel:
    try:
        factory = _SEPARATORS[name]
    except KeyError as exc:
        raise ModelRegistryError(f"unknown separation model {name!r}; available: {sorted(_SEPARATORS)}") from exc
    return factory(**kwargs)


def load_transcription(name: str, **kwargs: Any) -> TranscriptionModel:
    try:
        factory = _TRANSCRIBERS[name]
    except KeyError as exc:
        raise ModelRegistryError(f"unknown transcription model {name!r}; available: {sorted(_TRANSCRIBERS)}") from exc
    return factory(**kwargs)


def available_models() -> dict[str, list[str]]:
    return {"separation": sorted(_SEPARATORS), "transcription": sorted(_TRANSCRIBERS)}


@dataclass
class IdentitySeparator:
    """Non-production reference separator.

    It returns the mixture unchanged as ``drums`` and silence as ``drumless``.
    Its only purpose is to exercise the harness and the metrics plumbing; it is
    not a separation model and its scores are not quality evidence.
    """

    model_id: str = "reference-identity"
    non_production: bool = True

    def separate(self, mixture: Audio) -> dict[str, Audio]:
        return {
            "drums": mixture,
            "drumless": Audio(np.zeros_like(mixture.samples), mixture.sample_rate),
        }


@dataclass
class SpectralFluxTranscriber:
    """Non-production spectral-flux onset detector.

    Provides a deterministic reference transcription so the harness can be
    tested without any learned model. Instrument labels are a crude band-energy
    heuristic (low -> kick, mid -> snare, high -> hihat); it does not predict
    velocity and makes no accuracy claim.
    """

    model_id: str = "reference-spectral-flux"
    frame_size: int = 1024
    hop_size: int = 256
    threshold_delta: float = 1.0
    min_separation: float = 0.05
    non_production: bool = True

    def _spectrogram(self, mono: np.ndarray) -> np.ndarray:
        if len(mono) < self.frame_size:
            mono = np.pad(mono, (0, self.frame_size - len(mono)))
        window = np.hanning(self.frame_size).astype(np.float32)
        frames = 1 + (len(mono) - self.frame_size) // self.hop_size
        out = np.empty((frames, self.frame_size // 2 + 1), dtype=np.float32)
        for index in range(frames):
            start = index * self.hop_size
            out[index] = np.abs(np.fft.rfft(mono[start : start + self.frame_size] * window))
        return out

    def _instrument_for_frame(self, magnitude: np.ndarray, sample_rate: int) -> str:
        frequencies = np.fft.rfftfreq(self.frame_size, d=1.0 / sample_rate)
        energy = magnitude**2
        low = float(energy[frequencies < 150].sum())
        mid = float(energy[(frequencies >= 150) & (frequencies < 2000)].sum())
        high = float(energy[frequencies >= 2000].sum())
        total = low + mid + high + 1e-12
        if high / total > 0.5:
            return "hihat"
        if mid / total > 0.5:
            return "snare"
        return "kick"

    def transcribe(self, audio: Audio) -> list[DrumEvent]:
        mono = audio.as_mono_array()
        magnitude = self._spectrogram(mono)
        if len(magnitude) < 3:
            return []
        flux = np.maximum(0.0, np.diff(magnitude, axis=0)).sum(axis=1)
        # Adaptive threshold over a centred moving window.
        window = 21
        padded = np.pad(flux, (window // 2, window // 2), mode="edge")
        local_median = np.array(
            [np.median(padded[i : i + window]) for i in range(len(flux))]
        )
        local_std = np.array([np.std(padded[i : i + window]) for i in range(len(flux))])
        threshold = local_median + self.threshold_delta * local_std
        min_gap_frames = max(1, int(round(self.min_separation * audio.sample_rate / self.hop_size)))

        events: list[DrumEvent] = []
        last_frame = -min_gap_frames
        # Flux index i corresponds to frame i+1.
        for i in range(1, len(flux) - 1):
            if flux[i] <= threshold[i] or flux[i] < flux[i - 1] or flux[i] < flux[i + 1]:
                continue
            if i - last_frame < min_gap_frames:
                continue
            onset = (i + 1) * self.hop_size / audio.sample_rate
            events.append(DrumEvent(onset=float(onset), instrument=self._instrument_for_frame(magnitude[i + 1], audio.sample_rate)))
            last_frame = i
        return events


def register_reference_models() -> None:
    """Register the reference models once (idempotent)."""

    if "reference-identity" not in _SEPARATORS:
        register_separation("reference-identity")(IdentitySeparator)
    if "reference-spectral-flux" not in _TRANSCRIBERS:
        register_transcription("reference-spectral-flux")(SpectralFluxTranscriber)


register_reference_models()
