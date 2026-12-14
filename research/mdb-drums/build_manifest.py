#!/usr/bin/env python3
"""Build a bounded, deterministic MDB Drums manifest from an extracted tree.

MDB Drums is a 23-track MedleyDB subset published at
https://github.com/CarlSouthall/MDBDrums under CC BY-NC-SA 4.0. This script
never downloads anything; point ``--root`` at an already extracted checkout.

Selection policy (recorded in the manifest):

* only tracks in the published MIREX 2017 **test** split, so no recording is
  shared with the training split;
* tracks that have the full mix, the drum-only stem and both annotation levels;
* sorted by full-mix duration ascending, then by name, and the first
  ``--tracks`` are kept. Short excerpts keep CPU inference bounded.

Every declared file is hashed with SHA-256; no audio or annotation payload is
copied into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import wave


DATASET_NAME = "MDB Drums"
DATASET_COMMIT = "b29e2d63c3a023506f4bf353c5b2e8a558eed135"
DATASET_URL = "https://github.com/CarlSouthall/MDBDrums"
LICENCE = "CC BY-NC-SA 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


def mirex_split(path: Path) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {"train": [], "test": []}
    current: str | None = None
    for line in path.read_text().splitlines():
        match = re.match(r"^###\s+(Training|Test)\s+Set", line.strip(), re.IGNORECASE)
        if match:
            current = "train" if match.group(1).lower().startswith("train") else "test"
            continue
        if line.startswith("##") or line.startswith("###"):
            current = None
            continue
        if current and line.strip():
            splits[current].append(line.strip())
    return splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="extracted MDBDrums checkout (contains 'MDB Drums/')")
    parser.add_argument("--tracks", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    data = root / "MDB Drums"
    mirex_path = root / "MIREX2017.md"
    if not data.is_dir() or not mirex_path.is_file():
        raise SystemExit(f"expected 'MDB Drums/' and MIREX2017.md under {root}")
    splits = mirex_split(mirex_path)
    if not splits["test"]:
        raise SystemExit(f"no test tracks parsed from {mirex_path}")

    candidates: list[dict[str, object]] = []
    for track in splits["test"]:
        files = {
            "mixture": f"MDB Drums/audio/full_mix/{track}_MIX.wav",
            "drums": f"MDB Drums/audio/drum_only/{track}_Drum.wav",
            "class_annotations": f"MDB Drums/annotations/class/{track}_class.txt",
            "subclass_annotations": f"MDB Drums/annotations/subclass/{track}_subclass.txt",
        }
        missing = [role for role, relative in files.items() if not (root / relative).is_file()]
        if missing:
            raise SystemExit(f"{track}: missing files for roles {missing}")
        candidates.append(
            {
                "id": track,
                "recording": track,
                "split": "validation",
                "files": files,
                "duration_seconds": round(wav_duration(root / files["mixture"]), 3),
                "checksums": {role: f"sha256:{sha256_file(root / relative)}" for role, relative in files.items()},
                "mirex_2017_split": "test",
            }
        )

    candidates.sort(key=lambda track: (float(track["duration_seconds"]), str(track["id"])))
    selected = candidates[: args.tracks]
    if len(selected) < args.tracks:
        raise SystemExit(f"only {len(selected)} usable test tracks found under {root}")

    manifest = {
        "schema_version": 1,
        "dataset": {
            "name": DATASET_NAME,
            "version": f"github-{DATASET_COMMIT[:7]}",
            "source_url": DATASET_URL,
            "licence": LICENCE,
            "licence_url": LICENCE_URL,
        },
        "dataset_commit": DATASET_COMMIT,
        "selection": {
            "policy": (
                "MIREX 2017 test split only; tracks with mix, drum stem and both "
                "annotation levels; sorted by full-mix duration ascending then name; first N"
            ),
            "official_split_available": True,
            "mirex_2017_split": "test",
            "test_tracks_available": len(splits["test"]),
            "tracks": len(selected),
        },
        "tracks": selected,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {output} with tracks {[track['id'] for track in selected]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
