"""Validate the committed benchmark manifests without downloading payloads.

These tests only read the JSON manifests under ``benchmark/manifests``. They
never open dataset files and never touch the network, so they are safe for CI.
Payload checksums are verified separately, in the workflow that downloads the
datasets (see ``docs/research/records/`` for the recorded commands).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from drum_bench.datasets import Manifest, ManifestError, SPLITS
from drum_bench.splits import (
    SplitAssignment,
    SplitError,
    assignments_from_manifest,
    check_shared_ancestry,
    validate_splits,
)

MANIFEST_DIR = Path(__file__).resolve().parents[1] / "manifests"
MANIFEST_PATHS = sorted(MANIFEST_DIR.glob("*.json"))
EXPECTED_MANIFESTS = {
    "babyslakh.manifest.json",
    "groove-midi.manifest.json",
    "mdb-drums-test.manifest.json",
}

# The benchmark's SHARED_ANCESTRY omits MDB Drums, which is a MedleyDB subset.
# Extend it here, without changing the library, so cross-dataset leakage is
# reviewed for the committed manifests.
EXTENDED_SHARED_ANCESTRY = (
    ("MedleyDB", "MDB Drums", "MUSDB18", "DSD100"),
    ("Groove MIDI", "E-GMD"),
)


def load_manifest(path: Path) -> Manifest:
    return Manifest.load(path, root=Path("."))


def all_manifests() -> list[Manifest]:
    return [load_manifest(path) for path in MANIFEST_PATHS]


def all_assignments():
    assignments = []
    for manifest in all_manifests():
        assignments.extend(assignments_from_manifest(manifest, hash_files=False))
    return assignments


def test_expected_manifests_are_committed():
    assert {path.name for path in MANIFEST_PATHS} == EXPECTED_MANIFESTS


@pytest.mark.parametrize("path", MANIFEST_PATHS, ids=lambda path: path.name)
def test_manifest_schema_and_uniqueness(path: Path):
    manifest = load_manifest(path)

    assert manifest.schema_version == 1
    assert manifest.dataset.name
    assert manifest.dataset.version
    assert manifest.dataset.source_url
    assert manifest.dataset.licence
    assert manifest.tracks, f"{path.name} has no tracks"

    track_ids = [track.track_id for track in manifest.tracks]
    assert len(track_ids) == len(set(track_ids)), f"{path.name} has duplicate track ids"

    for track in manifest.tracks:
        assert track.split in SPLITS
        assert track.recording
        assert track.files
        assert set(track.files) == set(track.checksums), (
            f"{path.name}:{track.track_id} must pin every declared file"
        )
        for digest in track.checksums.values():
            assert digest.startswith("sha256:")
            assert len(digest) == len("sha256:") + 64


def test_recording_level_split_exclusivity():
    # validate_splits raises on duplicate track ids and on a recording that
    # appears in more than one split, across every committed manifest.
    report = validate_splits(all_assignments())
    assert report.assignments
    assert set(report.by_split) == set(SPLITS)


def cross_dataset_warnings(warnings):
    """Keep only warnings that involve more than one dataset.

    ``check_shared_ancestry`` currently warns whenever a group appears in more
    than one split, even when that is a single dataset's own official split
    (Groove MIDI is spread across all three). Cross-dataset leakage is the
    relationship that matters here.
    """

    return [
        warning
        for warning in warnings
        if len({track.split("/", 1)[0] for track in warning.tracks}) > 1
    ]


def test_shared_ancestry_is_not_split_across_datasets():
    assignments = all_assignments()
    warnings = check_shared_ancestry(assignments, groups=EXTENDED_SHARED_ANCESTRY)
    assert cross_dataset_warnings(warnings) == []


def test_shared_ancestry_check_catches_related_dataset_in_another_split():
    assignments = all_assignments()
    # E-GMD is not committed yet; if it were added in a different split from
    # Groove MIDI the relationship must be reported, not silently ignored.
    synthetic = assignments + [
        SplitAssignment("E-GMD", "synthetic", "synthetic", "held-out")
    ]
    warnings = check_shared_ancestry(synthetic, groups=EXTENDED_SHARED_ANCESTRY)
    assert cross_dataset_warnings(warnings)


def test_duplicate_track_is_rejected(tmp_path: Path):
    source = MANIFEST_DIR / "babyslakh.manifest.json"
    payload = copy.deepcopy(json.loads(source.read_text()))
    payload["tracks"].append(copy.deepcopy(payload["tracks"][0]))
    path = tmp_path / "duplicate-track.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(ManifestError, match="duplicate track"):
        load_manifest(path)


def test_same_recording_in_two_splits_is_rejected(tmp_path: Path):
    source = MANIFEST_DIR / "babyslakh.manifest.json"
    payload = copy.deepcopy(json.loads(source.read_text()))
    track = payload["tracks"][0]
    duplicate = copy.deepcopy(track)
    duplicate["id"] = f"{track['id']}-duplicate"
    duplicate["split"] = "held-out" if track["split"] != "held-out" else "development"
    payload["tracks"].append(duplicate)
    path = tmp_path / "duplicate-recording.json"
    path.write_text(json.dumps(payload))

    manifest = load_manifest(path)  # ids are unique, so schema validation passes
    with pytest.raises(SplitError, match="multiple splits"):
        validate_splits(assignments_from_manifest(manifest, hash_files=False))
