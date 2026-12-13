"""Drum event types and the instrument taxonomy used by every metric."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

# Canonical benchmark instruments. They are deliberately coarse and stable:
# changing this mapping is a protocol change and must be recorded.
INSTRUMENTS: tuple[str, ...] = ("kick", "snare", "hihat", "tom", "ride", "crash")

# General MIDI percussion keys mapped to the canonical taxonomy. Only keys that
# the supported datasets actually use are listed; unknown keys are ignored with
# a warning by the MIDI loader rather than silently mapped.
GM_DRUM_MAP: dict[int, str] = {
    35: "kick",  # Acoustic Bass Drum
    36: "kick",  # Bass Drum 1
    37: "snare",  # Side Stick (treated as snare-family)
    38: "snare",  # Acoustic Snare
    39: "snare",  # Hand Clap
    40: "snare",  # Electric Snare
    41: "tom",  # Low Floor Tom
    42: "hihat",  # Closed Hi-Hat
    43: "tom",  # High Floor Tom
    44: "hihat",  # Pedal Hi-Hat
    45: "tom",  # Low Tom
    46: "hihat",  # Open Hi-Hat
    47: "tom",  # Low-Mid Tom
    48: "tom",  # Hi-Mid Tom
    49: "crash",  # Crash Cymbal 1
    50: "tom",  # High Tom
    51: "ride",  # Ride Cymbal 1
    52: "crash",  # Chinese Cymbal
    53: "ride",  # Ride Bell
    54: "crash",  # Tambourine (cymbal-family)
    55: "crash",  # Splash Cymbal
    56: "crash",  # Cowbell (cymbal-family)
    57: "crash",  # Crash Cymbal 2
    58: "tom",  # Vibraslap
    59: "ride",  # Ride Cymbal 2
    60: "tom",  # Hi Bongo
    61: "tom",  # Low Bongo
    62: "tom",  # Mute Hi Conga
    63: "tom",  # Open Hi Conga
    64: "tom",  # Low Conga
    65: "tom",  # High Timbale
    66: "tom",  # Low Timbale
    67: "tom",  # High Agogo
    68: "tom",  # Low Agogo
    69: "crash",  # Cabasa
    70: "crash",  # Maracas
    71: "crash",  # Short Whistle
    72: "crash",  # Long Whistle
    73: "crash",  # Short Guiro
    74: "crash",  # Long Guiro
    75: "crash",  # Claves
    76: "crash",  # Hi Wood Block
    77: "crash",  # Low Wood Block
    78: "crash",  # Mute Cuica
    79: "crash",  # Open Cuica
    80: "crash",  # Mute Triangle
    81: "crash",  # Open Triangle
}


@dataclass(frozen=True, order=True)
class DrumEvent:
    """A drum hit at ``onset`` seconds.

    ``velocity`` is a MIDI-style 1-127 value. It is ``None`` when the model or
    dataset has no velocity information; metrics must then report velocity as
    unavailable instead of treating it as zero.
    """

    onset: float
    instrument: str
    velocity: int | None = None

    def __post_init__(self) -> None:
        if self.instrument not in INSTRUMENTS:
            raise ValueError(f"unknown instrument {self.instrument!r}; expected one of {INSTRUMENTS}")
        if self.onset < 0:
            raise ValueError("onset must be non-negative")
        if self.velocity is not None and not 0 <= self.velocity <= 127:
            raise ValueError("velocity must be in 0..127")


def canonical_instrument(value: str) -> str:
    """Normalise common aliases to the canonical taxonomy."""

    alias = {
        "bd": "kick",
        "bass_drum": "kick",
        "sd": "snare",
        "hh": "hihat",
        "hi_hat": "hihat",
        "closed_hihat": "hihat",
        "open_hihat": "hihat",
        "tt": "tom",
        "cy": "crash",
        "rd": "ride",
    }
    value = value.strip().lower()
    value = alias.get(value, value)
    if value not in INSTRUMENTS:
        raise ValueError(f"unknown instrument {value!r}")
    return value


def sort_events(events: Iterable[DrumEvent]) -> list[DrumEvent]:
    return sorted(events, key=lambda event: (event.onset, event.instrument))
