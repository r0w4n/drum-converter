"""Tests for onset-time jitter training and production-transcriber event wiring."""

from __future__ import annotations

import json

import numpy as np
import pytest

from run_baseline import (
    ADTOF_PINNED_PROVENANCE,
    _jitter_config,
    _lookup_detected_onsets,
    _normalise_events,
    build_feature_table,
    draw_jitter_offsets,
    jitter_grid,
    load_transcriber_events,
)


def test_jitter_grid_is_symmetric_and_sorted():
    assert jitter_grid([10, 20, 30]) == [-30, -20, -10, 10, 20, 30]
    assert jitter_grid([20]) == [-20, 20]
    assert jitter_grid([]) == []


def test_jitter_draw_is_seeded_and_on_grid():
    first = draw_jitter_offsets(np.random.default_rng(7), [10, 20, 30], 20)
    second = draw_jitter_offsets(np.random.default_rng(7), [10, 20, 30], 20)
    assert first == second
    assert set(first) <= set(jitter_grid([10, 20, 30]))
    other = draw_jitter_offsets(np.random.default_rng(8), [10, 20, 30], 20)
    assert first != other


def test_jitter_config_records_distribution():
    config = _jitter_config([30, 10], replicates=2, seed=3)
    assert config["enabled"] is True
    assert config["magnitudes_ms"] == [10, 30]
    assert config["grid_ms"] == [-30, -10, 10, 30]
    assert config["replicates"] == 2
    assert config["seed"] == 3
    assert config["applies_to"] == "development split only"
    assert _jitter_config(None, 1, 0) == {"enabled": False}


def _cache_payload(jitter, jitter_ms):
    return {
        "X": [[0.0]],
        "y": [100],
        "instrument": ["kick"],
        "split": ["development"],
        "dataset": ["Groove MIDI"],
        "recording": ["rec-1"],
        "jitter_ms": jitter_ms,
        "jitter": jitter,
        "feature_names": ["peak_db"],
    }


def test_cache_round_trip_preserves_jitter_metadata(tmp_path):
    cache = tmp_path / "features.json"
    config = _jitter_config([10], 1, 0)
    cache.write_text(json.dumps(_cache_payload(config, [0, -10])))
    table = build_feature_table([], cache, jitter_magnitudes_ms=[10], jitter_replicates=1, jitter_seed=0)
    assert table["jitter"] == config
    assert table["jitter_ms"].tolist() == [0, -10]


def test_cache_jitter_mismatch_is_explicit(tmp_path):
    cache = tmp_path / "features.json"
    cache.write_text(json.dumps(_cache_payload({"enabled": False}, [0])))
    with pytest.raises(SystemExit, match="rebuild the cache"):
        build_feature_table([], cache, jitter_magnitudes_ms=[10])


def test_normalise_events_accepts_dicts_and_numbers():
    events = _normalise_events([{"onset": 0.2, "instrument": "snare"}, 0.1])
    assert [event["onset"] for event in events] == [0.1, 0.2]
    assert events[1]["instrument"] == "snare"


def test_load_native_adtof_output_keys_by_audio_name(tmp_path):
    path = tmp_path / "adtof.json"
    path.write_text(
        json.dumps(
            {
                "model": "ADTOF Frame_RNN / adtofAll / fold 0",
                "velocity_predicted": False,
                "provenance": ADTOF_PINNED_PROVENANCE,
                "runs": [
                    {
                        "label": "drums",
                        "audio": "rec-1.wav",
                        "events": [
                            {"onset": 1.5, "instrument": "kick"},
                            {"onset": 0.5, "instrument": "snare"},
                        ],
                    }
                ],
            }
        )
    )
    loaded = load_transcriber_events(path)
    assert loaded["meta"]["id"] == "ADTOF Frame_RNN / adtofAll / fold 0"
    assert loaded["meta"]["non_production"] is False
    assert loaded["meta"]["pinned"] is True
    assert loaded["recordings"]["rec-1.wav"][0]["onset"] == 0.5
    assert loaded["recordings"]["rec-1"][1]["instrument"] == "kick"


def test_compact_recordings_schema(tmp_path):
    path = tmp_path / "events.json"
    path.write_text(
        json.dumps(
            {
                "transcriber": "adtof-Frame_RNN-adtofAll-fold0",
                "provenance": ADTOF_PINNED_PROVENANCE,
                "recordings": {"rec-1": [{"onset": 0.3, "instrument": "hihat"}]},
            }
        )
    )
    loaded = load_transcriber_events(path)
    assert loaded["meta"]["id"] == "adtof-Frame_RNN-adtofAll-fold0"
    assert loaded["recordings"]["rec-1"][0]["onset"] == 0.3


def _write_events(tmp_path, payload, name="events.json"):
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return path


def test_events_without_transcriber_id_are_rejected(tmp_path):
    path = _write_events(tmp_path, {"recordings": {"rec-1": [{"onset": 0.3}]}})
    with pytest.raises(SystemExit, match="do not declare a transcriber id"):
        load_transcriber_events(path)


def test_unknown_transcriber_is_not_assumed_to_be_adtof(tmp_path):
    path = _write_events(
        tmp_path, {"transcriber": "some-other-model", "recordings": {"rec-1": [{"onset": 0.3}]}}
    )
    with pytest.raises(SystemExit, match="unknown transcriber id"):
        load_transcriber_events(path)


def test_explicit_non_production_transcriber_is_allowed(tmp_path):
    path = _write_events(
        tmp_path,
        {
            "transcriber": "reference-spectral-flux",
            "non_production": True,
            "recordings": {"rec-1": [{"onset": 0.3}]},
        },
    )
    loaded = load_transcriber_events(path)
    assert loaded["meta"]["non_production"] is True
    assert loaded["meta"]["pinned"] is False


def test_adtof_events_without_provenance_are_rejected(tmp_path):
    path = _write_events(
        tmp_path,
        {
            "transcriber": "adtof-Frame_RNN-adtofAll-fold0",
            "recordings": {"rec-1": [{"onset": 0.3}]},
        },
    )
    with pytest.raises(SystemExit, match="carry no provenance"):
        load_transcriber_events(path)


def test_adtof_events_with_mismatched_provenance_are_rejected(tmp_path):
    provenance = dict(ADTOF_PINNED_PROVENANCE)
    provenance["checkpoint_data_sha256"] = "0" * 64
    path = _write_events(
        tmp_path,
        {
            "transcriber": "adtof-Frame_RNN-adtofAll-fold0",
            "provenance": provenance,
            "recordings": {"rec-1": [{"onset": 0.3}]},
        },
    )
    with pytest.raises(SystemExit, match="checkpoint_data_sha256"):
        load_transcriber_events(path)


def test_missing_recording_lookup_is_none():
    item = {"id": "rec-1", "recording": "rec-1", "audio_path": "/tmp/rec-1.wav"}
    assert _lookup_detected_onsets(item, {"rec-1.wav": [{"onset": 0.1}]}) == [0.1]
    assert _lookup_detected_onsets(item, {"other": [{"onset": 0.1}]}) is None


def test_jitter_offsets_are_only_passed_for_development(monkeypatch):
    import run_baseline as rb

    seen: dict[str, list[int] | None] = {}

    def fake_extract(item, jitter_magnitudes_ms=None, jitter_replicates=1, rng=None):
        seen[item["id"]] = jitter_magnitudes_ms
        return [("kick", np.zeros(len(rb.FEATURE_NAMES)), 100, 0)]

    monkeypatch.setattr(rb, "extract_recording", fake_extract)
    recordings = [
        {"dataset": "Groove MIDI", "id": "dev", "recording": "dev", "split": "development"},
        {"dataset": "Groove MIDI", "id": "val", "recording": "val", "split": "validation"},
        {"dataset": "Groove MIDI", "id": "held", "recording": "held", "split": "held-out"},
    ]
    rb.build_feature_table(
        recordings, None, jitter_magnitudes_ms=[10], jitter_replicates=2, jitter_seed=0
    )
    assert seen["dev"] == [10]
    assert seen["val"] is None
    assert seen["held"] is None


def _heuristic_table(extra_jitter_rows: int = 0):
    import run_baseline as rb

    count = 10
    X = np.zeros((count, len(rb.FEATURE_NAMES)))
    peak = rb.FEATURE_NAMES.index("peak_db")
    X[:, peak] = np.linspace(-24.0, -6.0, count)
    y = np.linspace(60, 110, count).astype(np.int64)
    table = {
        "X": X,
        "y": y,
        "instrument": np.array(["kick"] * count),
        "split": np.array(["development"] * count),
        "jitter_ms": np.zeros(count, dtype=np.int64),
    }
    if extra_jitter_rows:
        X_j = np.zeros((extra_jitter_rows, len(rb.FEATURE_NAMES)))
        X_j[:, peak] = np.linspace(40.0, 90.0, extra_jitter_rows)
        table["X"] = np.vstack([table["X"], X_j])
        table["y"] = np.concatenate([table["y"], np.full(extra_jitter_rows, 5, dtype=np.int64)])
        table["instrument"] = np.concatenate(
            [table["instrument"], np.array(["kick"] * extra_jitter_rows)]
        )
        table["split"] = np.concatenate(
            [table["split"], np.array(["development"] * extra_jitter_rows)]
        )
        table["jitter_ms"] = np.concatenate(
            [table["jitter_ms"], np.full(extra_jitter_rows, 20, dtype=np.int64)]
        )
    return table


def test_heuristic_calibration_ignores_jittered_rows():
    import run_baseline as rb

    plain, _ = rb.fit_heuristic(_heuristic_table(), ["kick"])
    jittered, _ = rb.fit_heuristic(_heuristic_table(extra_jitter_rows=20), ["kick"])
    assert jittered == plain


def test_evaluate_matched_onsets_with_transcriber_events(monkeypatch):
    import run_baseline as rb
    from types import SimpleNamespace

    class Feature:
        values = np.zeros(len(rb.FEATURE_NAMES))

    events = [
        SimpleNamespace(onset=0.5, instrument="kick", velocity=100),
        SimpleNamespace(onset=1.0, instrument="snare", velocity=80),
    ]
    monkeypatch.setattr(rb, "load_audio", lambda path: (np.zeros(10), 16000))
    monkeypatch.setattr(
        rb, "load_drum_midi", lambda path, velocity=True: SimpleNamespace(events=events)
    )
    monkeypatch.setattr(rb, "build_recording_context", lambda *args, **kwargs: None)
    monkeypatch.setattr(rb, "extract_onset_features", lambda *args, **kwargs: Feature())
    learned = {"scope": "shared", "predict": lambda table, mask: np.full(len(table["y"]), 100.0)}
    item = {
        "id": "rec-1",
        "recording": "rec-1",
        "audio_path": "/tmp/rec-1.wav",
        "midi_path": "/tmp/rec-1.mid",
        "split": "held-out",
        "dataset": "Groove MIDI",
    }
    transcriber_events = {
        "meta": {
            "id": "adtof-Frame_RNN-adtofAll-fold0",
            "non_production": False,
            "pinned": True,
            "source": "events.json",
            "provenance": ADTOF_PINNED_PROVENANCE,
        },
        "recordings": {
            "rec-1": [
                {"onset": 0.51, "instrument": "kick"},
                {"onset": 1.0, "instrument": "snare"},
            ]
        },
    }
    result = rb.evaluate_matched_onsets(
        [item], "held-out", ["kick", "snare"], {"kick": (0.0, 100.0), "snare": (0.0, 100.0)}, learned,
        transcriber_events=transcriber_events,
    )
    assert result["truth_onsets"] == 2
    assert result["detected_onsets"] == 2
    assert result["matched_onsets"] == 2
    assert result["feature_onsets"] == 2
    assert result["detection_precision"] == pytest.approx(1.0)
    assert result["detection_recall"] == pytest.approx(1.0)
    assert result["onset_attribution"]["matched"] == 2
    assert result["onset_attribution"]["instrument"]["agreement"] == pytest.approx(1.0)
    assert result["estimators"]["learned"]["summary"]["support"] == 2
    assert result["production_transcriber"]["pinned"] is True
    assert result["production_transcriber"]["status"] == "wired via pinned ADTOF event output"

    transcriber_events["recordings"] = {"other": [{"onset": 0.5}]}
    with pytest.raises(SystemExit, match="no transcriber events for recording 'rec-1'"):
        rb.evaluate_matched_onsets(
            [item], "held-out", ["kick"], {}, learned, transcriber_events=transcriber_events
        )
