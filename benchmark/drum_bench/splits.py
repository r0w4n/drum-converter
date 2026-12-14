"""Recording-level splits, leakage checks and the held-out lock."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

from .datasets import Manifest, SPLITS, sha256_file

# Datasets that share recordings, source material or ancestry. If members of a
# group appear in different splits, a warning is emitted for review.
#
# MDB Drums is a 23-track MedleyDB subset, and MUSDB18/DSD100 are derived from
# MedleyDB material, so all four belong to the same ancestry group.
SHARED_ANCESTRY: tuple[tuple[str, ...], ...] = (
    ("MedleyDB", "MDB Drums", "MUSDB18", "DSD100"),
    ("Groove MIDI", "E-GMD"),
)


class SplitError(ValueError):
    pass


class HeldOutLocked(PermissionError):
    pass


@dataclass(frozen=True)
class SplitAssignment:
    dataset: str
    track_id: str
    recording: str
    split: str
    audio_sha256: str | None = None
    midi_sha256: str | None = None


@dataclass(frozen=True)
class LeakageWarning:
    code: str
    message: str
    tracks: tuple[str, ...] = ()


@dataclass
class SplitReport:
    assignments: list[SplitAssignment]
    by_split: dict[str, list[SplitAssignment]] = field(default_factory=dict)
    warnings: list[LeakageWarning] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "by_split": {
                split: [assignment.track_id for assignment in items]
                for split, items in self.by_split.items()
            },
            "warnings": [
                {"code": warning.code, "message": warning.message, "tracks": list(warning.tracks)}
                for warning in self.warnings
            ],
        }


def require_heldout_access(split: str, allow_heldout: bool = False, reason: str | None = None) -> str | None:
    """Enforce the held-out lock.

    Access requires both an explicit flag and a non-empty recorded reason. The
    reason is returned so callers can put it in the result provenance.
    """

    if split != "held-out":
        return None
    if not allow_heldout:
        raise HeldOutLocked("held-out split is locked; pass --allow-heldout to access it")
    if not reason or not reason.strip():
        raise HeldOutLocked("held-out access requires a recorded reason (--heldout-reason)")
    return reason.strip()


def assignments_from_manifest(manifest: Manifest, hash_files: bool = True) -> list[SplitAssignment]:
    assignments: list[SplitAssignment] = []
    for track in manifest.tracks:
        audio_hash = midi_hash = None
        if hash_files:
            if "mixture" in track.files and track.path("mixture").is_file():
                audio_hash = sha256_file(track.path("mixture"))
            if "midi" in track.files and track.path("midi").is_file():
                midi_hash = sha256_file(track.path("midi"))
        assignments.append(
            SplitAssignment(
                dataset=manifest.dataset.name,
                track_id=track.track_id,
                recording=track.recording,
                split=track.split,
                audio_sha256=audio_hash,
                midi_sha256=midi_hash,
            )
        )
    return assignments


def _group_by_recording(assignments: list[SplitAssignment]) -> dict[str, list[SplitAssignment]]:
    grouped: dict[str, list[SplitAssignment]] = {}
    for assignment in assignments:
        grouped.setdefault(assignment.recording, []).append(assignment)
    return grouped


def validate_splits(assignments: list[SplitAssignment]) -> SplitReport:
    """Reject track duplicates and recording leakage, and warn on shared ancestry."""

    seen_tracks: set[tuple[str, str]] = set()
    for assignment in assignments:
        key = (assignment.dataset, assignment.track_id)
        if key in seen_tracks:
            raise SplitError(f"duplicate track {assignment.dataset}/{assignment.track_id}")
        seen_tracks.add(key)
        if assignment.split not in SPLITS:
            raise SplitError(f"track {assignment.track_id!r} has invalid split {assignment.split!r}")

    by_split: dict[str, list[SplitAssignment]] = {split: [] for split in SPLITS}
    for assignment in assignments:
        by_split[assignment.split].append(assignment)

    for recording, items in _group_by_recording(assignments).items():
        splits = sorted({item.split for item in items})
        if len(splits) > 1:
            raise SplitError(
                f"recording {recording!r} appears in multiple splits {splits}; split by recording"
            )

    warnings = detect_duplicates(assignments) + check_shared_ancestry(assignments)
    return SplitReport(assignments=assignments, by_split=by_split, warnings=warnings)


def detect_duplicates(assignments: list[SplitAssignment]) -> list[LeakageWarning]:
    warnings: list[LeakageWarning] = []
    for attribute, code, label in (
        ("audio_sha256", "duplicate-audio", "audio"),
        ("midi_sha256", "duplicate-midi", "MIDI"),
    ):
        seen: dict[str, list[str]] = {}
        for assignment in assignments:
            digest = getattr(assignment, attribute)
            if digest:
                seen.setdefault(digest, []).append(f"{assignment.dataset}/{assignment.track_id}")
        for digest, tracks in seen.items():
            if len(tracks) > 1:
                warnings.append(
                    LeakageWarning(
                        code=code,
                        message=f"duplicate {label} content ({digest[:12]}…) in {', '.join(tracks)}",
                        tracks=tuple(tracks),
                    )
                )
    return warnings


def check_shared_ancestry(
    assignments: list[SplitAssignment],
    groups: tuple[tuple[str, ...], ...] = SHARED_ANCESTRY,
) -> list[LeakageWarning]:
    warnings: list[LeakageWarning] = []
    for group in groups:
        members = [item for item in assignments if item.dataset in group]
        splits = sorted({item.split for item in members})
        if len(splits) > 1:
            datasets = sorted({item.dataset for item in members})
            warnings.append(
                LeakageWarning(
                    code="shared-ancestry",
                    message=(
                        f"related datasets {datasets} appear in different splits {splits}; "
                        "review for shared recordings/ancestry"
                    ),
                    tracks=tuple(f"{item.dataset}/{item.track_id}" for item in members),
                )
            )
    return warnings


def write_split_manifests(assignments: list[SplitAssignment], output_dir: str | Path) -> dict[str, Path]:
    """Write one JSON manifest per split (development/validation/held-out)."""

    report = validate_splits(assignments)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split, items in report.by_split.items():
        path = output / f"{split}.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "split": split,
                    "tracks": [
                        {
                            "dataset": item.dataset,
                            "track_id": item.track_id,
                            "recording": item.recording,
                            "audio_sha256": item.audio_sha256,
                            "midi_sha256": item.midi_sha256,
                        }
                        for item in items
                    ],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        paths[split] = path
    return paths
