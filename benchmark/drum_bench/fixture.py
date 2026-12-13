"""Deterministic synthetic fixtures.

These fixtures exercise plumbing only. They are not representative music and
their scores must never be reported as accuracy evidence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import Audio, save_wav
from .events import DrumEvent
from .midi import write_drum_midi
from .datasets import sha256_file


def _hit(instrument: str, sample_rate: int, duration: float, rng: np.random.Generator) -> np.ndarray:
    length = int(duration * sample_rate)
    t = np.arange(length) / sample_rate
    if instrument == "kick":
        tone = np.sin(2 * np.pi * (55 + 70 * np.exp(-t * 30)) * t)
        envelope = np.exp(-t * 18)
    elif instrument == "snare":
        tone = rng.normal(0, 1, length) * 0.6 + np.sin(2 * np.pi * 190 * t) * 0.4
        envelope = np.exp(-t * 22)
    else:
        tone = rng.normal(0, 1, length) * 0.7 + np.sin(2 * np.pi * 8000 * t) * 0.3
        envelope = np.exp(-t * 35)
    return (tone * envelope * 0.5).astype(np.float32)


def _render(events: list[DrumEvent], sample_rate: int, duration: float, rng: np.random.Generator) -> np.ndarray:
    output = np.zeros(int(duration * sample_rate), dtype=np.float32)
    for event in events:
        start = int(event.onset * sample_rate)
        hit = _hit(event.instrument, sample_rate, 0.25, rng)
        end = min(len(output), start + len(hit))
        if start < len(output):
            output[start:end] += hit[: end - start]
    return output


def create_fixture(root: str | Path, sample_rate: int = 22050, duration: float = 2.0) -> dict[str, Path]:
    """Create a tiny BabySlakh-shaped fixture plus a MIDI-only manifest."""

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    events = [
        DrumEvent(0.10, "kick", 100),
        DrumEvent(0.50, "snare", 90),
        DrumEvent(0.90, "hihat", 80),
        DrumEvent(1.30, "kick", 110),
        DrumEvent(1.55, "snare", 70),
    ]
    drums = _render(events, sample_rate, duration, rng)
    t = np.arange(len(drums)) / sample_rate
    other = (0.1 * np.sin(2 * np.pi * 110 * t)).astype(np.float32)
    mixture = drums + other

    audio_dir = root / "audio"
    save_wav(audio_dir / "mixture.wav", Audio(mixture[None, :], sample_rate))
    save_wav(audio_dir / "drums.wav", Audio(drums[None, :], sample_rate))
    save_wav(audio_dir / "other.wav", Audio(other[None, :], sample_rate))
    midi_path = root / "midi" / "track.mid"
    write_drum_midi(midi_path, events)

    files = {
        "mixture": "audio/mixture.wav",
        "drums": "audio/drums.wav",
        "other": "audio/other.wav",
        "midi": "midi/track.mid",
    }
    checksums = {role: f"sha256:{sha256_file(root / relative)}" for role, relative in files.items()}
    baby_manifest = root / "babyslakh-fixture.manifest.json"
    import json

    baby_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset": {
                    "name": "BabySlakh",
                    "version": "fixture-v1",
                    "source_url": "synthetic://drum-bench-fixture",
                    "licence": "Synthetic fixture, no third-party material",
                },
                "tracks": [
                    {
                        "id": "fixture-track-1",
                        "recording": "fixture-recording-1",
                        "split": "development",
                        "files": files,
                        "checksums": checksums,
                    }
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    groove_manifest = root / "groove-fixture.manifest.json"
    groove_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset": {
                    "name": "Groove MIDI",
                    "version": "fixture-v1",
                    "source_url": "synthetic://drum-bench-fixture",
                    "licence": "Synthetic fixture, no third-party material",
                },
                "tracks": [
                    {
                        "id": "groove-fixture-1",
                        "recording": "groove-recording-1",
                        "split": "development",
                        "files": {"midi": "midi/track.mid"},
                        "checksums": {"midi": checksums["midi"]},
                    }
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return {
        "root": root,
        "babyslakh_manifest": baby_manifest,
        "groove_manifest": groove_manifest,
        "midi": midi_path,
    }
