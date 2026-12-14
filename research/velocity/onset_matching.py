"""Match transcribed drum onsets to MIDI ground truth for the secondary view.

The velocity estimators are trained and scored on oracle onsets in the primary
experiment. The secondary view asks whether the same conclusions hold when the
onset times come from a real transcription model instead of the MIDI. Matching is
by onset time only (one-to-one, within a tolerance); the instrument label used
for velocity features comes from the matched ground-truth event so that
instrument-classification error, which the benchmark measures separately, does
not leak into the velocity comparison. Instrument agreement is reported as a
diagnostic instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from drum_bench.events import DrumEvent


@dataclass
class MatchResult:
    pairs: list[tuple[DrumEvent, DrumEvent]] = field(default_factory=list)
    detected: int = 0
    truth: int = 0
    instrument_agreements: int = 0

    @property
    def matched(self) -> int:
        return len(self.pairs)

    @property
    def instrument_agreement(self) -> float | None:
        if not self.pairs:
            return None
        return self.instrument_agreements / len(self.pairs)

    def summary(self) -> dict[str, object]:
        return {
            "detected_onsets": self.detected,
            "truth_onsets": self.truth,
            "matched_onsets": self.matched,
            "unmatched_detected": self.detected - self.matched,
            "unmatched_truth": self.truth - self.matched,
            "instrument_agreement": self.instrument_agreement,
        }


def match_events(
    detected: list[DrumEvent],
    truth: list[DrumEvent],
    tolerance: float = 0.05,
) -> MatchResult:
    """Greedily pair detected and truth onsets by smallest time difference.

    Every event is used at most once and a pair is only accepted when the onset
    difference is at most ``tolerance`` seconds. The result is deterministic:
    candidate pairs are ordered by ``(difference, detected index, truth index)``.
    """

    candidates: list[tuple[float, int, int]] = []
    for detected_index, event in enumerate(detected):
        for truth_index, reference in enumerate(truth):
            difference = abs(event.onset - reference.onset)
            if difference <= tolerance:
                candidates.append((difference, detected_index, truth_index))
    candidates.sort()

    used_detected: set[int] = set()
    used_truth: set[int] = set()
    pairs: list[tuple[DrumEvent, DrumEvent]] = []
    for _, detected_index, truth_index in candidates:
        if detected_index in used_detected or truth_index in used_truth:
            continue
        used_detected.add(detected_index)
        used_truth.add(truth_index)
        pairs.append((detected[detected_index], truth[truth_index]))
    pairs.sort(key=lambda pair: (pair[0].onset, pair[1].onset))

    return MatchResult(
        pairs=pairs,
        detected=len(detected),
        truth=len(truth),
        instrument_agreements=sum(
            1 for event, reference in pairs if event.instrument == reference.instrument
        ),
    )
