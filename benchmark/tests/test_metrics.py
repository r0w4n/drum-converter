import math

import pytest

from drum_bench.events import DrumEvent
from drum_bench.metrics import (
    evaluate_transcription,
    si_sdr,
    sdr,
    residual_drum_energy_db,
    evaluate_separation,
)


def test_transcription_hand_computed():
    reference = [
        DrumEvent(0.10, "kick", 100),
        DrumEvent(0.50, "kick", 100),
        DrumEvent(0.30, "snare", 90),
        DrumEvent(0.70, "hihat", 80),
    ]
    predicted = [
        DrumEvent(0.12, "kick", 90),
        DrumEvent(0.60, "kick", 100),
        DrumEvent(0.32, "snare", 100),
        DrumEvent(0.74, "hihat", 70),
        DrumEvent(0.90, "tom", 60),
    ]
    metrics = evaluate_transcription(predicted, reference, tolerance=0.05, velocity_truth_available=True)
    assert metrics.true_positives == 3
    assert metrics.false_positives == 2
    assert metrics.misses == 1

    kick = metrics.per_instrument["kick"]
    assert (kick.support, kick.predicted, kick.true_positives) == (2, 2, 1)
    assert (kick.false_positives, kick.misses) == (1, 1)
    assert kick.precision == pytest.approx(0.5)
    assert kick.recall == pytest.approx(0.5)
    assert kick.f1 == pytest.approx(0.5)

    assert metrics.per_instrument["snare"].f1 == pytest.approx(1.0)
    assert metrics.per_instrument["hihat"].f1 == pytest.approx(1.0)
    assert metrics.per_instrument["tom"].f1 == pytest.approx(0.0)

    assert metrics.macro_f1 == pytest.approx((0.5 + 1.0 + 1.0 + 0.0) / 4)
    assert metrics.onset_abs_error_median == pytest.approx(0.02)
    assert metrics.onset_abs_error_p95 == pytest.approx(0.038)
    assert metrics.velocity_mae == pytest.approx(10.0)
    assert metrics.velocity_source == "midi-derived"


def test_transcription_tolerance_and_no_velocity_truth():
    reference = [DrumEvent(0.10, "kick", 100)]
    predicted = [DrumEvent(0.12, "kick", 100)]
    strict = evaluate_transcription(predicted, reference, tolerance=0.01, velocity_truth_available=True)
    assert strict.true_positives == 0
    assert strict.misses == 1
    assert strict.false_positives == 1
    assert strict.velocity_mae is None

    loose = evaluate_transcription(predicted, reference, tolerance=0.05, velocity_truth_available=False)
    assert loose.true_positives == 1
    assert loose.velocity_mae is None
    assert loose.velocity_source is None
    assert any("velocity" in note for note in loose.notes)


def test_transcription_empty_cases():
    empty = evaluate_transcription([], [], tolerance=0.05)
    assert empty.macro_f1 == pytest.approx(1.0)
    assert empty.onset_abs_error_median is None

    only_prediction = evaluate_transcription([DrumEvent(0.1, "kick")], [], tolerance=0.05)
    assert only_prediction.macro_f1 == pytest.approx(0.0)
    assert only_prediction.false_positives == 1


def test_si_sdr_and_sdr_hand_computed():
    # A silent estimate must never score as a perfect estimate.
    assert si_sdr([1.0, 2.0], [0.0, 0.0]) == -math.inf
    assert si_sdr([1.0, 1.0], [1.0, 1.0]) == math.inf
    assert si_sdr([0.0, 0.0], [1.0, 1.0]) is None
    # alpha=0.5, target=[.5,.5], noise=[.5,-.5] -> 0 dB
    assert si_sdr([1.0, 1.0], [1.0, 0.0]) == pytest.approx(0.0)
    # reference energy 2, error energy 1 -> 10 log10(2) = 3.0103 dB
    assert sdr([1.0, 1.0], [1.0, 0.0]) == pytest.approx(10 * math.log10(2))


def test_residual_drum_energy_hand_computed():
    # projection of [.1,.1] onto [1,1] has energy .02 vs reference 2 -> -20 dB
    assert residual_drum_energy_db([0.1, 0.1], [1.0, 1.0]) == pytest.approx(-20.0)
    assert residual_drum_energy_db([1.0, -1.0], [1.0, 1.0]) == -math.inf
    assert residual_drum_energy_db([1.0, 0.0], [1.0, 1.0]) == pytest.approx(10 * math.log10(0.25))


def test_evaluate_separation_hand_computed():
    reference = {"drums": [1.0, 1.0], "drumless": [1.0, 1.0]}
    estimated = {"drums": [1.0, 1.0], "drumless": [1.0, 0.0]}
    metrics = evaluate_separation(estimated, reference)
    assert metrics.drums_si_sdr == math.inf
    assert metrics.drumless_si_sdr == pytest.approx(0.0)
    assert metrics.non_drum_damage_si_sdr == pytest.approx(0.0)
    assert metrics.residual_drums_db == pytest.approx(-6.020599913)
    assert metrics.per_stem_si_sdr["drums"] == math.inf
    assert metrics.per_stem_sdr["drumless"] == pytest.approx(10 * math.log10(2))
    assert metrics.non_drum_damage_lsd_db is not None
    assert metrics.non_drum_damage_lsd_db >= 0
