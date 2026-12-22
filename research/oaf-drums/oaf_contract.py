#!/usr/bin/env python3
"""I/O and class contract for the E-GMD Onsets and Frames drums ONNX export.

This module is standard-library only.  It encodes the published contract of
``thebluescreen/oaf-drums-onnx`` (a conversion of Magenta's E-GMD Onsets and
Frames drums checkpoint) so the mapping can be tested without downloading the
weights:

* input ``waveform``: ``[1, samples]`` float32, mono, 44.1 kHz, values in
  ``[-1, 1]``, at least 2049 samples;
* output ``onset_probs`` and ``velocity``: ``[1, samples // 441 + 1, 8]`` at
  100 frames per second;
* the eight output columns are the trained pitches 36, 38, 48, 42, 51, 53, 49,
  75 in that order - which is *not* ascending pitch order.

The column order is the main hazard: sorting the pitches would swap ride (51)
and crash (49), and pitch 53 is a ride bell that the model card also calls a
cowbell.  Velocity is a raw regression output, not a MIDI value, so it must be
clipped before scaling.

Nothing here is accuracy evidence.  It is the deterministic contract that a
real-audio comparison must satisfy first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

SAMPLE_RATE = 44100
FRAME_RATE = 100
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE  # 441
MIN_SAMPLES = 2049
ONSET_THRESHOLD = 0.5

# Model-card column order.  Do not sort this tuple.
PITCH_ORDER: tuple[int, ...] = (36, 38, 48, 42, 51, 53, 49, 75)

# General MIDI percussion names for the trained pitches.
PITCH_INSTRUMENTS: dict[int, str] = {
    36: "kick",
    38: "snare",
    48: "tom",
    42: "hihat",
    51: "ride",
    53: "ride_bell",
    49: "crash",
    75: "clave",
}

# The product's five classes.  Clave is not a product class and is excluded.
PRODUCT_MAP: dict[str, str] = {
    "kick": "kick",
    "snare": "snare",
    "tom": "tom",
    "hihat": "hihat",
    "ride": "cymbal",
    "ride_bell": "cymbal",
    "crash": "cymbal",
}

# Classes whose identity is not settled enough for an independent claim.
AMBIGUOUS_INSTRUMENTS: dict[str, str] = {
    "ride_bell": (
        "column 5 is GM 53 (ride bell), but the model card names both ride bell "
        "and cowbell, so a hit cannot be attributed to one of them"
    ),
}

DETAILED_INSTRUMENTS: tuple[str, ...] = ("ride", "crash", "ride_bell")


class ContractError(ValueError):
    """A waveform or output tensor violates the published contract."""


@dataclass(frozen=True)
class WaveformContract:
    samples: int
    sample_rate: int
    channels: int
    peak: float

    @property
    def frames(self) -> int:
        return frame_count(self.samples)


def frame_count(samples: int) -> int:
    """Output frames for ``samples`` input samples: ``samples // 441 + 1``."""

    if samples < 0:
        raise ContractError("sample count must be non-negative")
    return samples // SAMPLES_PER_FRAME + 1


def frame_time(frame: int) -> float:
    """Onset time in seconds for a frame index.

    Frame ``i`` is the model's 100 Hz frame ``i``, so its time origin is 0 s and
    its nominal time is ``i / 100``.  This is a package convention: the exact
    log-mel front end (window, hop, mel bands, normalisation and centring) has
    not been verified against the Magenta source, so no claim is made here
    about how much context the first and last frames carry.
    """

    if frame < 0:
        raise ContractError("frame index must be non-negative")
    return frame / FRAME_RATE


def validate_waveform(
    *,
    samples: int,
    sample_rate: int = SAMPLE_RATE,
    channels: int = 1,
    peak: float | None = None,
) -> WaveformContract:
    """Validate the documented input contract and return its summary.

    ``peak`` is the maximum absolute amplitude, or ``None`` when it was not
    measured.  The graph accepted 2048 samples in a measured run, but the
    documented minimum is 2049, so the stricter documented bound is enforced.
    """

    if sample_rate != SAMPLE_RATE:
        raise ContractError(f"sample rate must be {SAMPLE_RATE} Hz, got {sample_rate}")
    if channels != 1:
        raise ContractError(f"input must be mono (1 channel), got {channels}")
    if samples < MIN_SAMPLES:
        raise ContractError(f"need at least {MIN_SAMPLES} samples, got {samples}")
    if peak is not None:
        if not math.isfinite(peak):
            raise ContractError("peak amplitude must be finite")
        if peak > 1.0:
            raise ContractError(f"values must be in [-1, 1], got peak {peak}")
    return WaveformContract(
        samples=samples,
        sample_rate=sample_rate,
        channels=channels,
        peak=float(peak) if peak is not None else 0.0,
    )


def velocity_to_midi(value: float | None) -> int | None:
    """Convert the raw velocity branch to MIDI 0..127, or ``None`` if missing.

    The model card specifies ``int(clip(v, 0, 1) * 127)``.  Measured raw output
    exceeded 1.0, so clipping is required.  A missing or non-finite value stays
    missing; it is never silently turned into velocity 0.
    """

    if value is None:
        return None
    v = float(value)
    if not math.isfinite(v):
        return None
    v = min(1.0, max(0.0, v))
    return int(v * 127)


def pitch_instrument(index: int) -> str:
    if not 0 <= index < len(PITCH_ORDER):
        raise ContractError(f"pitch index must be 0..{len(PITCH_ORDER) - 1}, got {index}")
    return PITCH_INSTRUMENTS[PITCH_ORDER[index]]


def product_class(instrument: str) -> str | None:
    """Product class for a native instrument, or ``None`` if excluded."""

    return PRODUCT_MAP.get(instrument)


def column_mapping() -> dict[int, str]:
    """Correct column-index to instrument mapping from the model card."""

    return {index: PITCH_INSTRUMENTS[pitch] for index, pitch in enumerate(PITCH_ORDER)}


def sorted_column_mapping() -> dict[int, str]:
    """The tempting-but-wrong mapping: columns assigned in ascending pitch order.

    Kept as an explicit counter-example so a test can show that it swaps ride
    and crash (and hi-hat and tom).  Never use it to decode the model.
    """

    return {
        index: PITCH_INSTRUMENTS[pitch]
        for index, pitch in enumerate(sorted(PITCH_ORDER))
    }


def mapping_hazards() -> dict[str, object]:
    """Machine-readable summary of the class-mapping traps."""

    naive = sorted_column_mapping()
    correct = column_mapping()
    swapped = [index for index in correct if naive[index] != correct[index]]
    return {
        "pitch_order": list(PITCH_ORDER),
        "ascending_order": PITCH_ORDER == tuple(sorted(PITCH_ORDER)),
        "correct_by_column": {str(index): correct[index] for index in correct},
        "naive_sorted_by_column": {str(index): naive[index] for index in naive},
        "swapped_by_sorting": {
            str(index): {
                "pitch": PITCH_ORDER[index],
                "correct": correct[index],
                "naive": naive[index],
            }
            for index in swapped
        },
        "ambiguous": dict(AMBIGUOUS_INSTRUMENTS),
        "excluded_from_product": ["clave"],
        "velocity": "raw regression output; clip to [0, 1] then int(v * 127); missing stays None",
    }


def decode_output(
    onset_probs: Sequence[Sequence[float]],
    velocity: Sequence[Sequence[float | None]] | None,
    *,
    threshold: float = ONSET_THRESHOLD,
    frame_offset: int = 0,
) -> list[dict[str, object]]:
    """Decode ``[frames][8]`` probabilities into onset events.

    ``velocity`` may be ``None`` (the branch is absent), shorter than the onset
    matrix, or contain ``None``/NaN entries; each case yields a missing
    velocity rather than a fabricated zero.  ``frame_offset`` shifts the frame
    index for a chunk, so the event time stays absolute.
    """

    if not 0.0 <= threshold <= 1.0:
        raise ContractError("threshold must be in [0, 1]")
    events: list[dict[str, object]] = []
    for frame, row in enumerate(onset_probs):
        if len(row) != len(PITCH_ORDER):
            raise ContractError(
                f"frame {frame} has {len(row)} columns, expected {len(PITCH_ORDER)}"
            )
        velocity_row: Sequence[float | None] | None = None
        if velocity is not None and frame < len(velocity):
            velocity_row = velocity[frame]
        for index, probability in enumerate(row):
            if not math.isfinite(float(probability)):
                raise ContractError(f"non-finite onset probability at frame {frame} column {index}")
            if float(probability) <= threshold:
                continue
            raw_velocity = None
            if velocity_row is not None and index < len(velocity_row):
                raw_velocity = velocity_row[index]
            instrument = pitch_instrument(index)
            events.append(
                {
                    "frame": frame + frame_offset,
                    "onset": round(frame_time(frame + frame_offset), 6),
                    "pitch": PITCH_ORDER[index],
                    "instrument": instrument,
                    "product_class": product_class(instrument),
                    "velocity": velocity_to_midi(raw_velocity),
                    "velocity_missing": velocity_to_midi(raw_velocity) is None,
                    "ambiguous": instrument in AMBIGUOUS_INSTRUMENTS,
                }
            )
    return events


@dataclass(frozen=True)
class Chunk:
    start_sample: int
    end_sample: int
    owned_frame_start: int
    owned_frame_end: int  # exclusive

    @property
    def samples(self) -> int:
        return self.end_sample - self.start_sample

    @property
    def frames(self) -> tuple[int, int]:
        return self.owned_frame_start, self.owned_frame_end


def chunk_plan(
    total_samples: int,
    chunk_samples: int,
    overlap_samples: int = 0,
    *,
    edge_margin_frames: int = 0,
) -> list[Chunk]:
    """Plan overlapping chunks and the frames each chunk owns.

    The plan covers every frame exactly once with no gap or duplicate.  It does
    *not* claim numerical parity: a measured run on the real graph showed that a
    chunk's output differs from the full-file output in every frame, not only at
    the edges, because the front end is normalised over the input it sees.  The
    margin is therefore an explicit, caller-measured parameter (default 0) and
    single-pass inference remains the parity reference.
    """

    if total_samples < MIN_SAMPLES:
        raise ContractError(f"need at least {MIN_SAMPLES} samples, got {total_samples}")
    if chunk_samples < MIN_SAMPLES:
        raise ContractError(f"chunk must have at least {MIN_SAMPLES} samples, got {chunk_samples}")
    if overlap_samples < 0 or overlap_samples >= chunk_samples:
        raise ContractError("overlap must be in [0, chunk_samples)")
    if edge_margin_frames < 0:
        raise ContractError("edge margin must be non-negative")

    total_frames = frame_count(total_samples)
    raw: list[Chunk] = []
    start = 0
    while start < total_samples:
        end = min(total_samples, start + chunk_samples)
        local_frames = frame_count(end - start)
        left = 0 if start == 0 else edge_margin_frames
        right = 0 if end == total_samples else edge_margin_frames
        owned_start = start // SAMPLES_PER_FRAME + left
        owned_end = start // SAMPLES_PER_FRAME + local_frames - right
        if owned_end <= owned_start:
            raise ContractError("edge margin is larger than the chunk's usable frames")
        raw.append(
            Chunk(
                start_sample=start,
                end_sample=end,
                owned_frame_start=min(owned_start, total_frames),
                owned_frame_end=min(owned_end, total_frames),
            )
        )
        if end == total_samples:
            break
        start = end - overlap_samples

    # Trim overlaps at the midpoint and refuse a plan with a gap: a margin that
    # is too large for the chosen overlap would silently drop frames.
    ranges = [[chunk.owned_frame_start, chunk.owned_frame_end] for chunk in raw]
    ranges[0][0] = 0
    ranges[-1][1] = total_frames
    for index in range(len(ranges) - 1):
        current_end = ranges[index][1]
        next_start = ranges[index + 1][0]
        if next_start > current_end:
            raise ContractError(
                "edge margin leaves a gap between chunks; increase overlap or reduce the margin"
            )
        boundary = (current_end + next_start) // 2
        ranges[index][1] = boundary
        ranges[index + 1][0] = boundary
    for index, (owned_start, owned_end) in enumerate(ranges):
        if not 0 <= owned_start <= owned_end <= total_frames:
            raise ContractError(f"chunk {index} has an invalid owned frame range")
    return [
        Chunk(
            start_sample=chunk.start_sample,
            end_sample=chunk.end_sample,
            owned_frame_start=ranges[index][0],
            owned_frame_end=ranges[index][1],
        )
        for index, chunk in enumerate(raw)
    ]


def covered_frames(chunks: Iterable[Chunk]) -> list[int]:
    """Frame indices owned by a chunk plan, in order (duplicates preserved)."""

    frames: list[int] = []
    for chunk in chunks:
        frames.extend(range(chunk.owned_frame_start, chunk.owned_frame_end))
    return frames
