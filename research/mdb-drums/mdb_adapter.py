#!/usr/bin/env python3
"""Local MDB Drums adapter for the merged benchmark.

The benchmark treats MDB Drums as a gated/non-commercial dataset and has no
default adapter, so this research-local adapter supplies one without touching
``benchmark/``. It reuses the benchmark audio loader, manifest/checksum checks
and event type, and parses the MDB annotations through
:mod:`mdb_annotations`.
"""

from __future__ import annotations

from pathlib import Path

from drum_bench.audio import load_wav
from drum_bench.datasets import LoadedTrack, Manifest, TrackEntry

from mdb_annotations import Mapping, events_from_annotations, load_mapping


class MDBDrumsAdapter:
    name = "MDB Drums"

    def __init__(self, manifest: Manifest, mapping: Mapping | None = None) -> None:
        if manifest.dataset.name != self.name:
            raise ValueError(f"expected an {self.name!r} manifest, got {manifest.dataset.name!r}")
        manifest.validate()
        self.manifest = manifest
        self.mapping = mapping or load_mapping()

    def load_track(self, track: TrackEntry) -> LoadedTrack:
        track.verify()
        mixture = load_wav(track.path("mixture"))
        drums = load_wav(track.path("drums"))
        events, diagnostics = events_from_annotations(
            track.path("class_annotations"),
            track.path("subclass_annotations"),
            self.mapping,
        )
        return LoadedTrack(
            track_id=track.track_id,
            recording=track.recording,
            split=track.split,
            mixture=mixture,
            stems={"drums": drums},
            events=events,
            velocity_truth=False,
            metadata=dict(track.metadata) | {"annotation_diagnostics": diagnostics},
        )

    def iter_split(self, split: str):
        for track in self.manifest.tracks_for_split(split):
            yield self.load_track(track)


def load_manifest(path: str | Path, root: str | Path) -> Manifest:
    return Manifest.load(path, root=root)
