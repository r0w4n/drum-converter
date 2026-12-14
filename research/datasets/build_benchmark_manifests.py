#!/usr/bin/env python3
"""Build the committed benchmark manifests from local dataset payloads.

The manifests contain metadata only: dataset identity, licence, track IDs, file
roles, SHA-256 checksums and split assignments. No audio, MIDI or annotation
payload is copied into the repository.

Split policy (recording-level):

* BabySlakh has no official split. Numerically sorted tracks are assigned by
  ``index % 5`` to development, development, development, validation, held-out.
* Groove MIDI's official train/validation/test split is mapped to
  development/validation/held-out. The recording unit is one MIDI performance.
* MDB Drums contributes only the MIREX 2017 test split, which is held-out.

Usage:
    python research/datasets/build_benchmark_manifests.py \
        --babyslakh-root /tmp/datasets/babyslakh_16k \
        --groove-root /tmp/datasets/groove \
        --mdb-root /tmp/datasets/mdb \
        --output-dir benchmark/manifests
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import wave

SCHEMA_VERSION = 1
SPLITS = ("development", "validation", "held-out")

BABYSLAKH_ARCHIVE = {
    "url": "https://zenodo.org/api/records/4603870/files/babyslakh_16k.tar.gz/content",
    "sha256": "6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0",
    "filename": "babyslakh_16k.tar.gz",
}
GROOVE_ARCHIVE = {
    "url": "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip",
    "sha256": "651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e",
    "filename": "groove-v1.0.0-midionly.zip",
}
MDB_COMMIT = "b29e2d63c3a023506f4bf353c5b2e8a558eed135"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def checksum(path: Path) -> str:
    return f"sha256:{sha256_file(path)}"


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


def require_files(root: Path, files: dict[str, str]) -> None:
    missing = [f"{role}={relative}" for role, relative in files.items() if not (root / relative).is_file()]
    if missing:
        raise SystemExit(f"missing payload files under {root}: {missing}")


def write_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {path} ({len(payload.get('tracks', []))} tracks)")


def babyslakh_drum_source(metadata_path: Path) -> str | None:
    """Return the stem id marked ``is_drum: true`` without a YAML dependency."""

    current: str | None = None
    for raw in metadata_path.read_text().splitlines():
        match = re.match(r"^  (S\d+):\s*$", raw)
        if match:
            current = match.group(1)
            continue
        if current and re.match(r"^    is_drum:\s*true\s*$", raw):
            return current
        if re.match(r"^  \S", raw):
            current = None
    return None


def babyslakh_split(index: int) -> str:
    return ("development", "development", "development", "validation", "held-out")[index % 5]


def build_babyslakh(root: Path) -> dict:
    tracks = []
    track_dirs = sorted(
        (path for path in root.iterdir() if path.is_dir() and path.name.startswith("Track")),
        key=lambda path: int(path.name.removeprefix("Track")),
    )
    if not track_dirs:
        raise SystemExit(f"no Track* directories under {root}")
    for index, track_dir in enumerate(track_dirs):
        source = babyslakh_drum_source(track_dir / "metadata.yaml")
        if source is None:
            raise SystemExit(f"{track_dir.name}: no drum source in metadata.yaml")
        files = {
            "mixture": f"{track_dir.name}/mix.wav",
            "drums": f"{track_dir.name}/stems/{source}.wav",
            "midi": f"{track_dir.name}/MIDI/{source}.mid",
        }
        require_files(root, files)
        tracks.append(
            {
                "id": track_dir.name,
                "recording": track_dir.name,
                "split": babyslakh_split(index),
                "files": files,
                "checksums": {role: checksum(root / relative) for role, relative in files.items()},
                "drum_source_id": source,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": {
            "name": "BabySlakh",
            "version": "16k-zenodo-4603870",
            "source_url": "https://zenodo.org/records/4603870",
            "licence": "CC BY 4.0",
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        },
        "download": BABYSLAKH_ARCHIVE,
        "selection": {
            "official_split_available": False,
            "policy": "numeric track order; index % 5 -> development x3, validation, held-out",
            "tracks": len(tracks),
        },
        "tracks": tracks,
    }


GROOVE_SPLIT = {"train": "development", "validation": "validation", "test": "held-out"}


def build_groove(root: Path) -> dict:
    info = root / "info.csv"
    if not info.is_file():
        raise SystemExit(f"expected {info}")
    rows = sorted(csv.DictReader(info.open()), key=lambda row: row["midi_filename"])
    tracks = []
    seen: set[str] = set()
    for row in rows:
        relative = row["midi_filename"]
        if relative in seen:
            raise SystemExit(f"duplicate Groove MIDI file {relative}")
        seen.add(relative)
        files = {"midi": relative}
        require_files(root, files)
        official = row["split"]
        if official not in GROOVE_SPLIT:
            raise SystemExit(f"unknown Groove MIDI split {official!r}")
        tracks.append(
            {
                "id": relative.removesuffix(".mid"),
                "recording": relative.removesuffix(".mid"),
                "split": GROOVE_SPLIT[official],
                "files": files,
                "checksums": {role: checksum(root / path) for role, path in files.items()},
                "official_split": official,
                "drummer": row["drummer"],
                "session": row["session"],
                "style": row["style"],
                "bpm": float(row["bpm"]),
                "beat_type": row["beat_type"],
                "time_signature": row["time_signature"],
                "duration_seconds": round(float(row["duration"]), 3),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": {
            "name": "Groove MIDI",
            "version": "v1.0.0-midionly",
            "source_url": "https://magenta.tensorflow.org/datasets/groove",
            "licence": "CC BY 4.0",
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        },
        "download": GROOVE_ARCHIVE,
        "selection": {
            "official_split_available": True,
            "policy": "official train/validation/test -> development/validation/held-out; recording = one MIDI performance",
            "tracks": len(tracks),
        },
        "tracks": tracks,
    }


def parse_mirex(path: Path) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {"train": [], "test": []}
    current: str | None = None
    for line in path.read_text().splitlines():
        match = re.match(r"^###\s+(Training|Test)\s+Set", line.strip(), re.IGNORECASE)
        if match:
            current = "train" if match.group(1).lower().startswith("train") else "test"
            continue
        if line.startswith("##"):
            current = None
            continue
        if current and line.strip():
            splits[current].append(line.strip())
    return splits


def build_mdb(root: Path) -> dict:
    mirex = root / "MIREX2017.md"
    if not mirex.is_file():
        raise SystemExit(f"expected {mirex}")
    test_tracks = parse_mirex(mirex)["test"]
    if not test_tracks:
        raise SystemExit(f"no test tracks parsed from {mirex}")
    tracks = []
    for name in test_tracks:
        files = {
            "mixture": f"MDB Drums/audio/full_mix/{name}_MIX.wav",
            "drums": f"MDB Drums/audio/drum_only/{name}_Drum.wav",
            "class_annotations": f"MDB Drums/annotations/class/{name}_class.txt",
            "subclass_annotations": f"MDB Drums/annotations/subclass/{name}_subclass.txt",
        }
        require_files(root, files)
        tracks.append(
            {
                "id": name,
                "recording": name,
                "split": "held-out",
                "files": files,
                "checksums": {role: checksum(root / relative) for role, relative in files.items()},
                "mirex_2017_split": "test",
                "duration_seconds": round(wav_duration(root / files["mixture"]), 3),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": {
            "name": "MDB Drums",
            "version": f"github-{MDB_COMMIT[:7]}",
            "source_url": "https://github.com/CarlSouthall/MDBDrums",
            "licence": "CC BY-NC-SA 4.0",
            "licence_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        },
        "dataset_commit": MDB_COMMIT,
        "selection": {
            "official_split_available": True,
            "policy": "MIREX 2017 test split only; assigned held-out",
            "mirex_2017_split": "test",
            "tracks": len(tracks),
        },
        "tracks": tracks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babyslakh-root", required=True)
    parser.add_argument("--groove-root", required=True)
    parser.add_argument("--mdb-root", required=True)
    parser.add_argument("--output-dir", default="benchmark/manifests")
    parser.add_argument("--check", action="store_true", help="compare with committed manifests instead of writing")
    args = parser.parse_args()

    output = Path(args.output_dir)
    payloads = {
        "babyslakh.manifest.json": build_babyslakh(Path(args.babyslakh_root)),
        "groove-midi.manifest.json": build_groove(Path(args.groove_root)),
        "mdb-drums-test.manifest.json": build_mdb(Path(args.mdb_root)),
    }
    if args.check:
        failures = []
        for name, payload in payloads.items():
            expected = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            path = output / name
            if not path.is_file() or path.read_text() != expected:
                failures.append(name)
        if failures:
            raise SystemExit(f"committed manifests differ from payload-derived manifests: {failures}")
        print("committed manifests match the payload-derived manifests")
        return 0
    for name, payload in payloads.items():
        write_manifest(output / name, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
