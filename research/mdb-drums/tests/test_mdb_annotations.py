"""Unit tests for the MDB annotation mapping.

These use synthetic two-row annotation files invented for the test; no MDB
Drums annotation or audio content is copied into the repository.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mdb_annotations import AnnotationError, events_from_annotations, load_mapping


def _write(tmp_path: Path, name: str, rows: list[str]) -> Path:
    path = tmp_path / name
    path.write_text("\n".join(rows) + "\n")
    return path


@pytest.mark.parametrize(
    ("class_label", "subclass_label", "instrument"),
    [
        ("KD", "KD", "kick"),
        ("SD", "SD", "snare"),
        ("SD", "SDG", "snare"),
        ("HH", "CHH", "hihat"),
        ("HH", "OHH", "hihat"),
        ("HH", "PHH", "hihat"),
        ("TT", "HIT", "tom"),
        ("TT", "MHT", "tom"),
        ("TT", "HFT", "tom"),
        ("TT", "LFT", "tom"),
        ("CY", "RDC", "ride"),
        ("CY", "RDB", "ride"),
        ("CY", "CRC", "crash"),
        ("CY", "CHC", "crash"),
        ("CY", "SPC", "crash"),
    ],
)
def test_subclass_maps_to_coarse_instrument(
    tmp_path: Path, class_label: str, subclass_label: str, instrument: str
) -> None:
    class_file = _write(tmp_path, "t_class.txt", [f"0.100000 \t {class_label} "])
    subclass_file = _write(tmp_path, "t_subclass.txt", [f"0.100000 \t {subclass_label} "])
    events, diagnostics = events_from_annotations(class_file, subclass_file, load_mapping())
    assert [event.instrument for event in events] == [instrument]
    assert diagnostics["rows"] == 1
    assert diagnostics["emitted_events"] == 1


@pytest.mark.parametrize(("class_label", "subclass_label"), [("OT", "SST"), ("OT", "TMB")])
def test_non_scoring_other_is_counted_but_not_emitted(
    tmp_path: Path, class_label: str, subclass_label: str
) -> None:
    class_file = _write(tmp_path, "t_class.txt", [f"0.500000 \t {class_label} "])
    subclass_file = _write(tmp_path, "t_subclass.txt", [f"0.500000 \t {subclass_label} "])
    events, diagnostics = events_from_annotations(class_file, subclass_file, load_mapping())
    assert events == []
    assert diagnostics["skipped_non_scoring"] == {"other": 1}


def test_unknown_subclass_label_fails(tmp_path: Path) -> None:
    class_file = _write(tmp_path, "t_class.txt", ["0.1 \t KD "])
    subclass_file = _write(tmp_path, "t_subclass.txt", ["0.1 \t NOPE "])
    with pytest.raises(AnnotationError):
        events_from_annotations(class_file, subclass_file, load_mapping())


def test_class_and_subclass_disagreement_fails(tmp_path: Path) -> None:
    class_file = _write(tmp_path, "t_class.txt", ["0.1 \t KD "])
    subclass_file = _write(tmp_path, "t_subclass.txt", ["0.1 \t SD "])
    with pytest.raises(AnnotationError):
        events_from_annotations(class_file, subclass_file, load_mapping())


def test_row_count_mismatch_fails(tmp_path: Path) -> None:
    class_file = _write(tmp_path, "t_class.txt", ["0.1 \t KD ", "0.2 \t SD "])
    subclass_file = _write(tmp_path, "t_subclass.txt", ["0.1 \t KD "])
    with pytest.raises(AnnotationError):
        events_from_annotations(class_file, subclass_file, load_mapping())
