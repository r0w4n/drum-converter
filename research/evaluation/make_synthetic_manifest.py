#!/usr/bin/env python3
"""Generate the deterministic synthetic evaluation manifest.

The manifest is metadata only: no audio, MIDI, annotations or model weights.
It exercises the DC02 protocol contract offline, including the 11 real MDB
Drums test recordings as regression-only entries, a MedleyDB relative that
shares their ancestry, a fixed pilot of 12 passages from six recordings plus
four full songs, and boundary values for the release gates.

Run from the repository root::

    python3 research/evaluation/make_synthetic_manifest.py

The output is ``manifests/synthetic.manifest.json`` and is deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path

OUTPUT = Path(__file__).with_name("manifests") / "synthetic.manifest.json"

MDB_TRACKS = (
    "Beatles",
    "Country1",
    "FreeJazz",
    "Gospel",
    "Grunge",
    "Hendrix",
    "LatinJazz",
    "ModalJazz",
    "Punk",
    "SpeedMetal",
    "SwingJazz",
)

MDB_RIGHTS = {
    "licence": "CC BY-NC-SA 4.0",
    "licence_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "commercial_use": False,
    "redistributable": False,
    "cleared": True,
    "basis": "research use under ADR-0001; payload is not redistributed",
}

PERMISSIVE_RIGHTS = {
    "licence": "CC BY 4.0",
    "licence_url": "https://creativecommons.org/licenses/by/4.0/",
    "commercial_use": True,
    "redistributable": True,
    "cleared": True,
    "basis": "synthetic metadata fixture",
}


def fixture(
    fixture_id: str,
    *,
    dataset: str,
    recording: str,
    ancestry: str,
    midi_performance: str,
    kind: str,
    split: str,
    unfamiliar: bool,
    rights: dict[str, object] | None = None,
    overlap: str = "unknown",
    artifacts: list[str] | None = None,
) -> dict[str, object]:
    return {
        "id": fixture_id,
        "dataset": dataset,
        "recording": recording,
        "ancestry": ancestry,
        "midi_performance": midi_performance,
        "kind": kind,
        "split": split,
        "duration_seconds": 30.0,
        "unfamiliar": unfamiliar,
        "artifacts": artifacts or [],
        "rights": dict(rights or PERMISSIVE_RIGHTS),
        "pretraining_overlap": overlap,
        "source": "synthetic-metadata",
    }


def build() -> dict[str, object]:
    fixtures: list[dict[str, object]] = []

    # MDB-11 is regression-only. Each real test recording is its own ancestry
    # group, and a MedleyDB relative shares the first group's ancestry.
    for name in MDB_TRACKS:
        fixtures.append(
            fixture(
                f"mdb-{name.lower()}",
                dataset="MDB Drums",
                recording=f"MusicDelta_{name}",
                ancestry=f"medleydb-{name}",
                midi_performance=f"mdb-midi-{name.lower()}",
                kind="full_song",
                split="regression",
                unfamiliar=False,
                rights=MDB_RIGHTS,
            )
        )
    fixtures.append(
        fixture(
            "medleydb-beatles-relative",
            dataset="MedleyDB",
            recording="MedleyDB_Beatles_relative",
            ancestry="medleydb-Beatles",
            midi_performance="medleydb-midi-beatles",
            kind="full_song",
            split="regression",
            unfamiliar=False,
            rights=MDB_RIGHTS,
        )
    )

    # Development material: two fixtures from one recording (excerpt and
    # alternate mix) plus a shared MIDI performance across two recordings.
    fixtures.extend(
        [
            fixture(
                "dev-excerpt-1",
                dataset="SyntheticKit",
                recording="dev-rec-1",
                ancestry="dev-rec-1",
                midi_performance="dev-midi-shared",
                kind="passage",
                split="development",
                unfamiliar=False,
            ),
            fixture(
                "dev-alternate-mix-1",
                dataset="SyntheticKit",
                recording="dev-rec-1",
                ancestry="dev-rec-1",
                midi_performance="dev-midi-alternate",
                kind="passage",
                split="development",
                unfamiliar=False,
            ),
            fixture(
                "dev-excerpt-2",
                dataset="SyntheticKit",
                recording="dev-rec-2",
                ancestry="dev-rec-2",
                midi_performance="dev-midi-shared",
                kind="passage",
                split="development",
                unfamiliar=False,
            ),
        ]
    )

    # Fixed pilot: 12 passages from 6 recordings, plus 4 full songs.
    passage_ids: list[str] = []
    for recording in range(1, 7):
        for passage in (1, 2):
            passage_id = f"pilot-r{recording}-p{passage}"
            passage_ids.append(passage_id)
            fixtures.append(
                fixture(
                    passage_id,
                    dataset="SyntheticKit",
                    recording=f"pilot-rec-{recording}",
                    ancestry=f"pilot-rec-{recording}",
                    midi_performance=f"pilot-midi-{recording}",
                    kind="passage",
                    split="validation",
                    unfamiliar=True,
                )
            )
    full_song_ids = [f"pilot-song-{recording}" for recording in range(1, 5)]
    for recording in range(1, 5):
        fixtures.append(
            fixture(
                f"pilot-song-{recording}",
                dataset="SyntheticKit",
                recording=f"pilot-rec-{recording}",
                ancestry=f"pilot-rec-{recording}",
                midi_performance=f"pilot-midi-{recording}",
                kind="full_song",
                split="validation",
                unfamiliar=True,
            )
        )

    # Untouched evaluation and reserve material.
    for index in (1, 2):
        fixtures.append(
            fixture(
                f"evaluation-{index}",
                dataset="SyntheticKit",
                recording=f"eval-rec-{index}",
                ancestry=f"eval-rec-{index}",
                midi_performance=f"eval-midi-{index}",
                kind="full_song",
                split="evaluation",
                unfamiliar=True,
            )
        )
    fixtures.append(
        fixture(
            "reserve-1",
            dataset="SyntheticKit",
            recording="reserve-rec-1",
            ancestry="reserve-rec-1",
            midi_performance="reserve-midi-1",
            kind="full_song",
            split="reserve",
            unfamiliar=True,
        )
    )

    return {
        "schema_version": 1,
        "protocol_version": "dc02-v1",
        "synthetic": True,
        "description": (
            "Metadata-only fixture for the DC02 protocol. It contains no audio, "
            "MIDI, annotations or model weights, and its overlap labels exercise "
            "the contract rather than describing real training data."
        ),
        "fixtures": fixtures,
        "pilot": {
            "passage_ids": passage_ids,
            "full_song_ids": full_song_ids,
            "baseline": "baseline-v1",
            "candidate": "candidate-v1",
            "results": {
                "baseline_qualifies": True,
                "usable_ids": passage_ids[:11],
                "candidate_wins": 8,
                "baseline_wins": 3,
                "ties": 1,
                "formerly_usable_ids": passage_ids,
            },
        },
        "release_evidence": {
            "B1-first-result-model-size": {"value": 50.0},
            "B2-wasm-memory-desktop": {"value": 1024.0},
            "B2-wasm-memory-mobile": {"value": 512.0},
            "B3a-transcription-desktop-1t": {"value": 2.0},
            "B3a-transcription-desktop-4t": {"value": 1.0},
            "B3b-desktop-separation-time": {"value": 30.0},
            "B4a-cold-load": {"value": 5.0},
            "B4b-warm-load": None,
            "B5-browser-parity": {"value": 40.0},
            "B7-full-180s-conversion": {"value": 89.999},
        },
    }


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(build(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
