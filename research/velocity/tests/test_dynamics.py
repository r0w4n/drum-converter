"""Hand-computed tests for dynamics comparison and blind auditions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dynamics import (
    accent_ordering,
    class_agreement,
    common_support,
    coverage,
    evidence_class,
    fixture_chart,
    group_summary,
    level_match,
    make_audition,
    missing_hits,
    per_class_metrics,
    performance_groups,
    rms_dbfs,
    score_view,
    snapshot_matched_baseline,
    soft_drop,
    swap_truth,
    transform_velocity,
    validate_no_timing_drift,
)


def test_coverage_and_common_support_count_finite_predictions():
    predictions = {
        "a": np.array([1.0, np.nan, 3.0, 4.0]),
        "b": np.array([1.0, 2.0, np.nan, 4.0]),
    }
    assert coverage(predictions["a"]) == pytest.approx(0.75)
    assert common_support(predictions).tolist() == [True, False, False, True]


def test_class_agreement_confusion_is_hand_computed():
    result = class_agreement(
        np.array(["kick", "snare", "snare"]), np.array(["kick", "tom", "snare"])
    )
    assert result["agreed"] == 2
    assert result["agreement"] == pytest.approx(2 / 3)
    assert result["confusion_truth_by_predicted"]["snare"]["tom"] == 1


def test_accent_ordering_rewards_matching_order_and_penalises_ties():
    truth = np.array([40.0, 100.0])
    assert accent_ordering(truth, np.array([50.0, 90.0]))["accuracy"] == pytest.approx(1.0)
    assert accent_ordering(truth, np.array([100.0, 50.0]))["accuracy"] == pytest.approx(0.0)
    assert accent_ordering(truth, np.array([70.0, 70.0]))["ties"] == 1
    assert accent_ordering(truth, np.array([70.0, 70.0]))["accuracy"] == pytest.approx(0.0)


def test_accent_ordering_ignores_pairs_below_the_gap():
    assert accent_ordering(np.array([40.0, 45.0]), np.array([90.0, 10.0]))["pairs"] == 0


def test_soft_drop_can_improve_mae_while_losing_coverage():
    # Constant 100 is very wrong on the soft hits, so dropping them lowers MAE.
    truth = np.array([20.0, 20.0, 100.0, 100.0])
    predictions = np.full(4, 100.0)
    result = soft_drop(truth, predictions, threshold=40.0)
    assert result["kept"] == 2
    assert result["coverage"] == pytest.approx(0.5)
    assert result["mae_all_available"] == pytest.approx(40.0)
    assert result["mae_kept"] == pytest.approx(0.0)
    assert result["mae_change"] == pytest.approx(-40.0)


def test_missing_hits_is_reported_as_lower_coverage_not_zero_error():
    predictions = np.array([10.0, 20.0, 30.0])
    dropped = missing_hits(predictions, np.array([1]))
    assert np.isnan(dropped[1])
    assert coverage(dropped) == pytest.approx(2 / 3)
    assert coverage(predictions) == pytest.approx(1.0)


def test_swap_truth_exchanges_only_the_named_pair():
    truth = np.array([20.0, 60.0, 100.0])
    swapped = swap_truth(truth, [(0, 2)])
    assert swapped.tolist() == [100.0, 60.0, 20.0]
    assert truth.tolist() == [20.0, 60.0, 100.0]


def test_performance_groups_join_datasets_by_performance_id():
    items = [
        {"recording": "gmd-1", "dataset": "GMD", "session": "s1", "performance_id": "p1"},
        {"recording": "egmd-1", "dataset": "E-GMD", "session": "s9", "performance_id": "p1"},
        {"recording": "gmd-2", "dataset": "GMD", "session": "s2"},
    ]
    groups = performance_groups(items)
    assert groups[0] == groups[1] == "p1"
    assert groups[2] == "s2"
    assert evidence_class("held-out") == "independent"
    assert evidence_class("development") == "training-overlap"


def test_group_summary_counts_overlap_and_independent_groups():
    items = [
        {"recording": "gmd-1", "session": "s1", "performance_id": "p1", "split": "development"},
        {"recording": "egmd-1", "session": "s9", "performance_id": "p1", "split": "development"},
        {"recording": "gmd-2", "session": "s2", "split": "held-out"},
        {"recording": "gmd-3", "session": "s2", "split": "held-out"},
    ]
    summary = group_summary(items)
    assert summary["groups"] == 2
    assert summary["group_counts_by_evidence"] == {
        "independent": 1,
        "training-overlap": 1,
    }
    assert summary["mixed_split_groups"] == []
    detail = {entry["group"]: entry for entry in summary["detail"]}
    assert detail["p1"]["recordings"] == 2
    assert detail["s2"]["recordings"] == 2


def test_per_class_metrics_skip_missing_predictions_instead_of_nan():
    truth = np.array([20.0, 60.0, 100.0, 90.0])
    predictions = np.array([30.0, np.nan, 90.0, 80.0])
    instruments = np.array(["snare", "snare", "kick", "kick"])
    result = per_class_metrics(truth, predictions, instruments)
    assert result["snare"]["onsets"] == 2
    assert result["snare"]["support"] == 1
    assert result["snare"]["unpredicted"] == 1
    assert result["snare"]["mae"] == pytest.approx(10.0)
    assert result["kick"]["support"] == 2
    assert result["kick"]["mae"] == pytest.approx(10.0)
    assert np.isfinite(result["snare"]["rmse"])


def test_run_dynamics_writes_strict_json(tmp_path, monkeypatch):
    from run_dynamics import main

    output = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_dynamics.py",
            "--output",
            str(output),
            "--markdown",
            str(markdown),
            "--skip-audition",
        ],
    )
    assert main() == 0
    text = output.read_text()
    assert "NaN" not in text
    payload = json.loads(text)
    assert payload["grouping"]["groups"] > 0
    assert payload["deployment_feasibility"]["static_hosting"] == "unmeasured"
    assert "Per-class MAE" in markdown.read_text()


def test_transform_velocity_keeps_notes_and_timing():
    chart = fixture_chart()
    variant = transform_velocity(chart, "compress")
    assert [event["onset"] for event in variant] == [event["onset"] for event in chart]
    assert [event["instrument"] for event in variant] == [
        event["instrument"] for event in chart
    ]
    assert [event["velocity"] for event in variant] != [event["velocity"] for event in chart]
    timing = validate_no_timing_drift(chart, variant)
    assert timing["onsets_equal"] and timing["instruments_equal"]
    assert timing["max_onset_delta_s"] == 0.0
    assert timing["velocities_equal"] is False


def test_fixture_chart_covers_ghosts_accents_hats_and_fill():
    chart = fixture_chart()
    snares = [event["velocity"] for event in chart if event["instrument"] == "snare"]
    assert min(snares) <= 25  # ghost notes
    assert max(snares) >= 110  # accents
    assert any(event["instrument"] == "hihat" for event in chart)
    assert any(event["instrument"] == "tom" for event in chart)  # fill
    assert any(event["instrument"] == "crash" for event in chart)  # fill


def test_audition_pairs_are_level_matched_and_blinded(tmp_path):
    first = make_audition(seed=3, output_dir=tmp_path)
    second = make_audition(seed=3)
    # Deterministic key for the same seed.
    assert json.dumps(first.key, sort_keys=True) == json.dumps(second.key, sort_keys=True)
    for pair in first.key["pairs"]:
        assert pair["timing"]["onsets_equal"]
        assert pair["timing"]["max_onset_delta_s"] == 0.0
        assert pair["a"] != pair["b"]
        levels = [
            first.manifest["files"][f"{pair['pair']}-A.wav"]["rms_dbfs"],
            first.manifest["files"][f"{pair['pair']}-B.wav"]["rms_dbfs"],
        ]
        assert levels[0] == pytest.approx(levels[1], abs=1e-4)
        assert levels[0] == pytest.approx(-20.0, abs=1e-2)
    # Audio is written next to nothing else; the key stays separate.
    assert (tmp_path / "pair-00-A.wav").is_file()
    assert not (tmp_path / "key.json").exists()
    assert first.manifest["audio_committed"] is False


def test_level_match_hits_the_target():
    audio = np.full(1000, 0.1, dtype=np.float32)
    matched, gain_db = level_match(audio, -20.0)
    assert rms_dbfs(matched) == pytest.approx(-20.0, abs=1e-4)
    assert gain_db == pytest.approx(-20.0 - rms_dbfs(audio), abs=1e-4)


def test_score_view_reports_coverage_and_common_support():
    truth = np.array([20.0, 60.0, 100.0])
    instruments = np.array(["snare", "snare", "kick"])
    predictions = {
        "fixed": np.array([100.0, 100.0, 100.0]),
        "learned": np.array([30.0, np.nan, 90.0]),
    }
    view = score_view("oracle", truth, predictions, instruments)
    assert view["common_support"] == 2
    assert view["estimators"]["learned"]["coverage"] == pytest.approx(2 / 3)
    # On common support the learned estimator is scored only where both exist.
    assert view["estimators"]["learned"]["common_support_mae"] == pytest.approx(10.0)
    assert view["estimators"]["fixed"]["accent_ordering"]["pairs"] == 3


def test_fixture_views_expose_coverage_and_common_support():
    from run_dynamics import fixture_table, fixture_views

    views = fixture_views(fixture_table())
    oracle = views["oracle"]
    assert oracle["common_support"] < oracle["onsets"]  # deliberate prediction gaps
    assert oracle["estimators"]["fixed_100"]["coverage"] == pytest.approx(1.0)
    assert oracle["estimators"]["learned_per_instrument"]["coverage"] < 1.0
    assert views["matched"]["onsets"] < oracle["onsets"]
    assert views["common_support"]["common_support"] == views["common_support"]["onsets"]


def test_fixture_swapped_dynamics_penalises_informative_estimators():
    from run_dynamics import fixture_robustness, fixture_table

    swapped = fixture_robustness(fixture_table())["swapped_dynamics"]["estimators"]
    # A constant predictor cannot notice swapped dynamics; an informative one must.
    assert swapped["fixed_100"]["mae_swapped_truth"] == pytest.approx(
        swapped["fixed_100"]["mae_original"]
    )
    assert swapped["learned_per_instrument"]["mae_swapped_truth"] > (
        swapped["learned_per_instrument"]["mae_original"]
    )


def test_snapshot_matched_baseline_reproduces_recorded_headline_maes():
    path = Path(__file__).resolve().parents[1] / "results" / "velocity-adtof-matched.json"
    snapshot = snapshot_matched_baseline(path)
    assert snapshot["matched_support"] == 23074
    assert snapshot["constant_matched_mae"] == pytest.approx(37.87, abs=0.01)
    assert snapshot["learned_per_instrument_matched_mae"] == pytest.approx(15.43, abs=0.01)
    assert snapshot["learned_minus_constant"] == pytest.approx(-22.43, abs=0.02)
