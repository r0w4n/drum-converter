"""Optional real-model adapters.

Importing this module is safe: every heavy dependency is imported inside the
adapter constructor. Demucs, ADTOF, PyTorch, TensorFlow and madmom are never
required by the benchmark core or its tests.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .audio import Audio
from .events import DrumEvent
from .models import register_separation, register_transcription


class OptionalDependencyError(RuntimeError):
    """Raised when an optional model extra is not installed."""


@register_separation("demucs")
class DemucsSeparator:
    """Thin adapter around Demucs' Python API (optional extra)."""

    def __init__(self, model_name: str = "htdemucs", device: str = "cpu") -> None:
        try:
            import torch  # noqa: F401
            from demucs.apply import apply_model
            from demucs.pretrained import get_model
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise OptionalDependencyError(
                "Demucs adapter requires the optional 'demucs' extra "
                "(pip install demucs). The benchmark core does not import it."
            ) from exc
        self._apply_model = apply_model
        self._torch = torch
        self._model = get_model(model_name)
        self._device = device
        self.model_id = f"demucs-{model_name}"

    def separate(self, mixture: Audio) -> dict[str, Audio]:  # pragma: no cover - optional
        if mixture.sample_rate != self._model.samplerate:
            raise ValueError(f"Demucs expects {self._model.samplerate} Hz, got {mixture.sample_rate}")
        torch = self._torch
        tensor = torch.from_numpy(mixture.samples)
        with torch.no_grad():
            sources = self._apply_model(self._model, tensor[None], device=self._device, shifts=0)[0]
        stems = {
            name: Audio(source.cpu().numpy(), mixture.sample_rate)
            for name, source in zip(self._model.sources, sources)
        }
        drums = stems.get("drums", Audio(np.zeros_like(mixture.samples), mixture.sample_rate))
        stems["drums"] = drums
        stems["drumless"] = Audio(
            mixture.samples - drums.samples, mixture.sample_rate
        )
        return stems


@register_transcription("adtof")
class AdtofTranscriber:
    """Bridge to ADTOF (optional extra).

    ADTOF's inference API changes across commits, so this adapter deliberately
    accepts a callable supplied by the caller after checking that the optional
    package is importable. That keeps ADTOF out of the benchmark core while
    still allowing a research run to plug in the pinned reference code.
    """

    def __init__(self, transcribe_fn: Callable[[Audio], list[DrumEvent]] | None = None) -> None:
        try:
            import adtof  # noqa: F401
        except ImportError as exc:
            raise OptionalDependencyError(
                "ADTOF adapter requires the optional 'adtof' extra installed from "
                "its pinned repository. The benchmark core does not import it."
            ) from exc
        if transcribe_fn is None:
            raise OptionalDependencyError(
                "ADTOF is importable but no transcribe_fn was supplied; pass the "
                "pinned inference callable explicitly (see benchmark/README.md)."
            )
        self._transcribe_fn = transcribe_fn
        self.model_id = "adtof"

    def transcribe(self, audio: Audio) -> list[DrumEvent]:  # pragma: no cover - optional
        return list(self._transcribe_fn(audio))
