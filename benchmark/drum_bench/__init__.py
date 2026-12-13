"""Reproducible, model-independent drum separation/transcription benchmark.

The package core depends only on NumPy. Optional model adapters import their
heavy dependencies lazily; importing :mod:`drum_bench` never imports Demucs,
ADTOF, PyTorch, TensorFlow or madmom.
"""

from .audio import Audio, load_wav, save_wav
from .events import DrumEvent, INSTRUMENTS
from . import adapters as _adapters  # noqa: F401  (registers optional adapters lazily)
from .models import (
    ModelRegistryError,
    SeparationModel,
    TranscriptionModel,
    available_models,
    load_separation,
    load_transcription,
)

__all__ = [
    "Audio",
    "DrumEvent",
    "INSTRUMENTS",
    "ModelRegistryError",
    "SeparationModel",
    "TranscriptionModel",
    "available_models",
    "load_separation",
    "load_transcription",
    "load_wav",
    "save_wav",
]

__version__ = "0.1.0"
