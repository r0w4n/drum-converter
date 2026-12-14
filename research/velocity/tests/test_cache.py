"""The feature cache must be rejected when the recordings or schema change."""

from __future__ import annotations

import json

import numpy as np
import pytest

from run_baseline import (
    CACHE_SCHEMA_VERSION,
    build_feature_table,
    load_feature_cache,
    recordings_fingerprint,
)
from velocity_features import FEATURE_NAMES


def _recording(tmp_path, split: str = "development") -> dict:
    audio = tmp_path / "audio.wav"
    midi = tmp_path / "notes.mid"
    audio.write_bytes(b"audio")
    midi.write_bytes(b"midi")
    return {
        "dataset": "Test",
        "id": "track-1",
        "recording": "rec-1",
        "session": "rec-1",
        "split": split,
        "official_split": "train",
        "audio_path": audio,
        "midi_path": midi,
    }


def _cache_payload(fingerprint: str) -> dict:
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "fingerprint": fingerprint,
        "X": [[1.0] * len(FEATURE_NAMES)],
        "y": [100],
        "instrument": ["kick"],
        "split": ["development"],
        "dataset": ["Test"],
        "recording": ["rec-1"],
        "feature_names": list(FEATURE_NAMES),
    }


def test_fingerprint_changes_with_split_or_file_size(tmp_path):
    recording = _recording(tmp_path)
    first = recordings_fingerprint([recording])
    assert first == recordings_fingerprint([recording])
    recording["split"] = "held-out"
    assert recordings_fingerprint([recording]) != first
    recording["split"] = "development"
    recording["audio_path"].write_bytes(b"longer audio")
    assert recordings_fingerprint([recording]) != first


def test_mismatched_cache_is_rejected(tmp_path):
    cache = tmp_path / "features.json"
    cache.write_text(json.dumps(_cache_payload("not-the-fingerprint")))
    assert load_feature_cache(cache, recordings_fingerprint([_recording(tmp_path)])) is None


def test_matching_cache_is_loaded(tmp_path):
    recording = _recording(tmp_path)
    cache = tmp_path / "features.json"
    cache.write_text(json.dumps(_cache_payload(recordings_fingerprint([recording]))))
    table = load_feature_cache(cache, recordings_fingerprint([recording]))
    assert table is not None
    assert table["y"].tolist() == [100]
    assert table["feature_names"] == FEATURE_NAMES


def test_build_rebuilds_stale_cache(tmp_path, monkeypatch):
    recording = _recording(tmp_path)
    cache = tmp_path / "features.json"
    cache.write_text(json.dumps(_cache_payload("stale")))
    monkeypatch.setattr("run_baseline.extract_recording", lambda item: [])
    table = build_feature_table([recording], cache)
    assert table["X"].shape == (0, len(FEATURE_NAMES))
    reloaded = load_feature_cache(cache, recordings_fingerprint([recording]))
    assert reloaded is not None
    assert reloaded["y"].shape == (0,)
