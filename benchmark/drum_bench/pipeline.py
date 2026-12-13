"""Combined separation + transcription evaluation for one track or a split."""

from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np

from .datasets import LoadedTrack
from .events import DrumEvent
from .metrics import (
    DEFAULT_ONSET_TOLERANCE,
    SeparationMetrics,
    TranscriptionMetrics,
    evaluate_separation,
    evaluate_transcription,
)
from .models import SeparationModel, TranscriptionModel


@dataclass
class TrackEvaluation:
    track_id: str
    split: str
    transcription_mixture: TranscriptionMetrics
    transcription_drums: TranscriptionMetrics
    separation: SeparationMetrics | None
    timings_seconds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "track_id": self.track_id,
            "split": self.split,
            "transcription_mixture": self.transcription_mixture.to_dict(),
            "transcription_drums": self.transcription_drums.to_dict(),
            "separation": self.separation.to_dict() if self.separation else None,
            "timings_seconds": self.timings_seconds,
        }


def evaluate_track(
    track: LoadedTrack,
    separator: SeparationModel,
    transcriber: TranscriptionModel,
    tolerance: float = DEFAULT_ONSET_TOLERANCE,
    reference_events: list[DrumEvent] | None = None,
) -> TrackEvaluation:
    if track.mixture is None:
        raise ValueError(f"track {track.track_id} has no mixture audio")
    if reference_events is None:
        reference_events = track.events
    if not reference_events and not track.velocity_truth:
        # An empty reference is legitimate for a silent fixture, but callers
        # should know that no accuracy claim follows from it.
        pass

    timings: dict[str, float] = {}
    start = time.perf_counter()
    stems = separator.separate(track.mixture)
    timings["separation"] = time.perf_counter() - start
    if "drums" not in stems:
        raise ValueError(f"separator {separator.model_id} did not return a 'drums' stem")

    start = time.perf_counter()
    mixture_events = transcriber.transcribe(track.mixture)
    timings["transcription_mixture"] = time.perf_counter() - start
    start = time.perf_counter()
    drums_events = transcriber.transcribe(stems["drums"])
    timings["transcription_drums"] = time.perf_counter() - start

    mixture_metrics = evaluate_transcription(
        mixture_events, reference_events, tolerance=tolerance, velocity_truth_available=track.velocity_truth
    )
    drums_metrics = evaluate_transcription(
        drums_events, reference_events, tolerance=tolerance, velocity_truth_available=track.velocity_truth
    )

    separation_metrics: SeparationMetrics | None = None
    if "drums" in track.stems:
        reference = {"drums": track.stems["drums"].as_mono_array()}
        reference["drumless"] = track.mixture.as_mono_array() - reference["drums"]
        estimated = {
            name: audio.as_mono_array() for name, audio in stems.items() if name in {"drums", "drumless"}
        }
        separation_metrics = evaluate_separation(estimated, reference)

    return TrackEvaluation(
        track_id=track.track_id,
        split=track.split,
        transcription_mixture=mixture_metrics,
        transcription_drums=drums_metrics,
        separation=separation_metrics,
        timings_seconds=timings,
    )


def _mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(present)) if present else None


def aggregate_evaluations(evaluations: list[TrackEvaluation]) -> dict[str, object]:
    if not evaluations:
        return {"tracks": 0}
    return {
        "tracks": len(evaluations),
        "transcription_mixture": {
            "macro_f1": _mean([item.transcription_mixture.macro_f1 for item in evaluations]),
            "onset_abs_error_median": _mean(
                [item.transcription_mixture.onset_abs_error_median for item in evaluations]
            ),
            "false_positives": sum(item.transcription_mixture.false_positives for item in evaluations),
            "misses": sum(item.transcription_mixture.misses for item in evaluations),
        },
        "transcription_drums": {
            "macro_f1": _mean([item.transcription_drums.macro_f1 for item in evaluations]),
            "onset_abs_error_median": _mean(
                [item.transcription_drums.onset_abs_error_median for item in evaluations]
            ),
            "false_positives": sum(item.transcription_drums.false_positives for item in evaluations),
            "misses": sum(item.transcription_drums.misses for item in evaluations),
        },
        "separation": {
            "drums_si_sdr": _mean(
                [item.separation.drums_si_sdr for item in evaluations if item.separation]
            ),
            "drumless_si_sdr": _mean(
                [item.separation.drumless_si_sdr for item in evaluations if item.separation]
            ),
            "residual_drums_db": _mean(
                [item.separation.residual_drums_db for item in evaluations if item.separation]
            ),
            "non_drum_damage_lsd_db": _mean(
                [item.separation.non_drum_damage_lsd_db for item in evaluations if item.separation]
            ),
        },
        "timings_seconds": {
            key: _mean([item.timings_seconds.get(key) for item in evaluations])
            for key in ("separation", "transcription_mixture", "transcription_drums")
        },
    }
