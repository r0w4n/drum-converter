"""Ground-truth controls for the separation metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from drum_bench.metrics import SeparationMetrics, evaluate_separation
from drum_bench.separation_controls import (
    BACKING_SI_SDR_PASS_DB,
    DEFAULT_SEED,
    DELAY_SAMPLES,
    IMPULSE_TIMES,
    SHARED_TRANSIENT_HZ,
    SILENCE_END,
    SILENCE_START,
    build_cases,
    explicit_si_sdr,
    generate_control_mix,
    run_controls,
)


@pytest.fixture(scope="module")
def control():
    return generate_control_mix()


@pytest.fixture(scope="module")
def report():
    return run_controls()


def _case(report, name):
    return next(case for case in report["cases"] if case["name"] == name)


def test_generator_is_deterministic(control):
    again = generate_control_mix()
    assert np.array_equal(control.drums, again.drums)
    assert np.array_equal(control.backing, again.backing)
    assert control.parameters == again.parameters
    assert control.identities == again.identities


def test_generator_contents_are_recorded(control):
    parameters = control.parameters
    identities = control.identities
    assert parameters["seed"] == DEFAULT_SEED
    assert parameters["impulse_times_seconds"] == list(IMPULSE_TIMES)
    assert parameters["bass_hz"] > 0
    assert parameters["shared_transient_hz"] == SHARED_TRANSIENT_HZ
    assert parameters["delay_samples"] == DELAY_SAMPLES
    assert parameters["over_subtraction_gain"] == pytest.approx(1.1)

    # Summation is exact by construction.
    assert identities["mixture_equals_drums_plus_backing"] is True
    assert identities["mixture_identity_max_abs_error"] == 0.0
    # Channel asymmetry, a quiet tail and an exact silent gap are present.
    assert identities["drums_channels_differ"] is True
    assert identities["backing_channels_differ"] is True
    assert identities["silent_gap_exact_zero"] is True
    assert 0.0 < identities["quiet_tail_peak"] < 1e-3

    gap = slice(
        int(round(SILENCE_START * control.sample_rate)) + 200,
        int(round(SILENCE_END * control.sample_rate)) - 200,
    )
    assert np.all(control.drums[:, gap] == 0.0)
    assert np.all(control.backing[:, gap] == 0.0)
    assert identities["parameter_sha256"]


def test_all_control_assertions_pass(report):
    assert report["passed"] is True
    for assertion in report["assertions"]:
        assert assertion["passed"], assertion


def test_true_backing_wins(report):
    true_backing = _case(report, "true_backing")
    assert true_backing["backing_si_sdr"] == "inf"
    assert true_backing["non_drum_damage_lsd_db"] == pytest.approx(0.0)
    others = [
        case["backing_si_sdr"]
        for case in report["cases"]
        if case["name"] != "true_backing" and case["backing_si_sdr"] is not None
    ]
    assert all(value != "inf" for value in others)


def test_silence_and_zero_denominators_are_explicit(report):
    silence = _case(report, "silence")
    assert silence["backing_si_sdr"] is None
    assert silence["drums_si_sdr"] is None
    assert silence["zero_denominator"] is True
    assert "zero denominator" in silence["backing_si_sdr_reason"]

    # The legacy metric returns -inf for an all-zero estimate (it must never
    # look perfect). The control reports it as unscored while preserving the
    # legacy value for comparison.
    assert silence["benchmark_metrics"]["drumless_si_sdr"] == "-inf"
    assert explicit_si_sdr([1.0, 1.0], [0.0, 0.0]) == (
        None,
        "silent estimate (zero denominator)",
    )
    assert explicit_si_sdr([0.0, 0.0], [1.0, 1.0]) == (
        None,
        "silent reference (zero denominator)",
    )


@pytest.mark.parametrize("name", ["delayed_drums", "damaged_bass"])
def test_low_residual_alone_cannot_pass(report, name):
    case = _case(report, name)
    assert case["residual_drums_db"] <= -12.0
    assert case["backing_si_sdr"] < BACKING_SI_SDR_PASS_DB


def test_delayed_drums_are_an_auxiliary_alignment_result(report):
    delayed = _case(report, "delayed_drums")
    assert delayed["auxiliary"]["unaligned_drums_si_sdr"] < 0
    assert delayed["auxiliary"]["time_aligned_drums_si_sdr"] == "inf"
    assert "auxiliary" in delayed["auxiliary"]["note"]


def test_gain_and_seam_are_reported(report):
    over = _case(report, "gain_1_1_over_subtraction")
    assert over["residual_drums_db"] < -30.0
    assert over["backing_si_sdr"] < BACKING_SI_SDR_PASS_DB

    seam = _case(report, "seam_click")
    assert seam["seam"]["damaged"] is True
    assert _case(report, "true_backing")["seam"]["damaged"] is False


def test_mono_fold_conceals_channel_damage(report):
    channel = _case(report, "channel_damage")
    assert channel["channel"]["stereo_si_sdr"] < BACKING_SI_SDR_PASS_DB
    assert channel["channel"]["mono_fold_si_sdr"] == "inf"
    assert channel["channel"]["mono_minus_stereo_db"] == "inf"


def test_report_is_strict_json(report):
    payload = json.dumps(report, allow_nan=False)
    assert "Infinity" not in payload
    assert json.loads(payload)["passed"] is True


def test_committed_report_matches_generated(report):
    committed = (
        Path(__file__).resolve().parents[1]
        / "records"
        / "2026-12-22-separation-ground-truth-controls.json"
    )
    assert json.loads(committed.read_text(encoding="utf-8")) == report


def test_prior_benchmark_metric_keys_are_preserved():
    metrics = SeparationMetrics(
        per_stem_si_sdr={},
        per_stem_sdr={},
        drums_si_sdr=None,
        drumless_si_sdr=None,
        residual_drums_db=None,
        non_drum_damage_si_sdr=None,
        non_drum_damage_lsd_db=None,
    )
    assert set(metrics.to_dict()) == {
        "per_stem_si_sdr",
        "per_stem_sdr",
        "drums_si_sdr",
        "drumless_si_sdr",
        "residual_drums_db",
        "non_drum_damage_si_sdr",
        "non_drum_damage_lsd_db",
    }
    # Existing outputs and key order are unchanged by the control module.
    reference = {"drums": [1.0, 1.0], "drumless": [1.0, 1.0]}
    estimated = {"drums": [1.0, 1.0], "drumless": [1.0, 0.0]}
    baseline = evaluate_separation(estimated, reference).to_dict()
    assert set(baseline) == set(metrics.to_dict())
    assert baseline["drumless_si_sdr"] == pytest.approx(0.0)


def test_cases_cover_the_required_set(control):
    names = {case.name for case in build_cases(control)}
    assert {
        "original_mix",
        "true_backing",
        "silence",
        "delayed_drums",
        "gain_1_1_over_subtraction",
        "damaged_bass",
        "channel_damage",
        "seam_click",
    } <= names
