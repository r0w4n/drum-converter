import json

import pytest

from drum_bench.datasets import Manifest
from drum_bench.fixture import create_fixture
from drum_bench.splits import (
    HeldOutLocked,
    SplitAssignment,
    SplitError,
    assignments_from_manifest,
    check_shared_ancestry,
    detect_duplicates,
    require_heldout_access,
    validate_splits,
    write_split_manifests,
)


def assignment(track_id, recording, split, dataset="BabySlakh", audio=None, midi=None):
    return SplitAssignment(dataset, track_id, recording, split, audio, midi)


def test_recording_leakage_is_rejected():
    assignments = [
        assignment("a", "rec-1", "development"),
        assignment("b", "rec-1", "validation"),
    ]
    with pytest.raises(SplitError, match="multiple splits"):
        validate_splits(assignments)


def test_duplicate_track_is_rejected():
    assignments = [assignment("a", "rec-1", "development"), assignment("a", "rec-2", "validation")]
    with pytest.raises(SplitError, match="duplicate track"):
        validate_splits(assignments)


def test_duplicate_audio_and_midi_warn():
    assignments = [
        assignment("a", "rec-1", "development", audio="h1", midi="m1"),
        assignment("b", "rec-2", "validation", audio="h1", midi="m1"),
    ]
    warnings = detect_duplicates(assignments)
    codes = {warning.code for warning in warnings}
    assert codes == {"duplicate-audio", "duplicate-midi"}


def test_shared_ancestry_warns_across_splits():
    assignments = [
        assignment("a", "rec-1", "development", dataset="Groove MIDI"),
        assignment("b", "rec-2", "validation", dataset="E-GMD"),
    ]
    warnings = check_shared_ancestry(assignments)
    assert len(warnings) == 1
    assert warnings[0].code == "shared-ancestry"

    same_split = [
        assignment("a", "rec-1", "development", dataset="Groove MIDI"),
        assignment("b", "rec-2", "development", dataset="E-GMD"),
    ]
    assert check_shared_ancestry(same_split) == []


def test_shared_ancestry_includes_mdb_drums():
    # MDB Drums is a MedleyDB subset; a manifest pair in different splits must
    # be reported by the default ancestry groups, not only by an extended one.
    assignments = [
        assignment("a", "rec-1", "development", dataset="MDB Drums"),
        assignment("b", "rec-2", "validation", dataset="MUSDB18"),
    ]
    report = validate_splits(assignments)
    warnings = [warning for warning in report.warnings if warning.code == "shared-ancestry"]
    assert len(warnings) == 1
    assert set(warnings[0].tracks) == {"MDB Drums/a", "MUSDB18/b"}

    same_split = [
        assignment("a", "rec-1", "development", dataset="MDB Drums"),
        assignment("b", "rec-2", "development", dataset="MedleyDB"),
    ]
    assert check_shared_ancestry(same_split) == []


def test_heldout_lock():
    with pytest.raises(HeldOutLocked):
        require_heldout_access("held-out")
    with pytest.raises(HeldOutLocked):
        require_heldout_access("held-out", allow_heldout=True)
    with pytest.raises(HeldOutLocked):
        require_heldout_access("held-out", allow_heldout=True, reason="  ")
    assert require_heldout_access("held-out", allow_heldout=True, reason="final report") == "final report"
    assert require_heldout_access("validation") is None


def test_manifest_splits_and_written_manifests(tmp_path):
    paths = create_fixture(tmp_path / "data")
    manifest = Manifest.load(paths["babyslakh_manifest"], root=paths["root"])
    assignments = assignments_from_manifest(manifest)
    report = validate_splits(assignments)
    assert len(report.by_split["development"]) == 1

    written = write_split_manifests(assignments, tmp_path / "splits")
    assert set(written) == {"development", "validation", "held-out"}
    payload = json.loads(written["development"].read_text())
    assert payload["tracks"][0]["track_id"] == "fixture-track-1"
