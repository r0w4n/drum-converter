#!/usr/bin/env python3
"""Build a bounded, deterministic BabySlakh manifest from an extracted tree.

The 16 kHz BabySlakh release (Zenodo record 4603870) has no official
train/validation/test split, so the subset is chosen deterministically: tracks
are sorted numerically and only tracks with exactly one drum source are kept
(that lets the manifest point at the original drum stem and MIDI file instead of
writing derived audio). The first ``--tracks`` such tracks are used.

Every declared file is hashed with SHA-256 so the benchmark adapter can verify
it. The manifest is written outside the checkout by default; it contains no
absolute paths.

Usage:
    python build_manifest.py --root /cache/babyslakh_16k --tracks 3 \
        --output /cache/baseline/babyslakh-manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml


ARCHIVE_URL = "https://zenodo.org/api/records/4603870/files/babyslakh_16k.tar.gz/content"
ARCHIVE_SHA256 = "6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0"
ARCHIVE_FILENAME = "babyslakh_16k.tar.gz"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def drum_sources(metadata: dict) -> list[str]:
    stems = metadata.get("stems") or {}
    return sorted(
        str(stem_id)
        for stem_id, info in stems.items()
        if isinstance(info, dict) and info.get("is_drum")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="extracted babyslakh_16k directory")
    parser.add_argument("--tracks", type=int, default=3)
    parser.add_argument("--split", default="development", choices=["development", "validation", "held-out"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    track_dirs = sorted(
        (path for path in root.iterdir() if path.is_dir() and path.name.startswith("Track")),
        key=lambda path: int(path.name.removeprefix("Track")),
    )
    selected: list[dict] = []
    for track_dir in track_dirs:
        metadata = yaml.safe_load((track_dir / "metadata.yaml").read_text())
        sources = drum_sources(metadata)
        if len(sources) != 1:
            continue
        source = sources[0]
        files = {
            "mixture": f"{track_dir.name}/mix.wav",
            "drums": f"{track_dir.name}/stems/{source}.wav",
            "midi": f"{track_dir.name}/MIDI/{source}.mid",
        }
        missing = [role for role, relative in files.items() if not (root / relative).is_file()]
        if missing:
            raise SystemExit(f"{track_dir.name}: missing files for roles {missing}")
        selected.append(
            {
                "id": track_dir.name,
                "recording": track_dir.name,
                "split": args.split,
                "files": files,
                "checksums": {role: f"sha256:{sha256_file(root / relative)}" for role, relative in files.items()},
                "drum_source_id": source,
                "subset": metadata.get("subsets"),
            }
        )
        if len(selected) == args.tracks:
            break

    if len(selected) < args.tracks:
        raise SystemExit(f"only {len(selected)} tracks with a single drum source found under {root}")

    manifest = {
        "schema_version": 1,
        "dataset": {
            "name": "BabySlakh",
            "version": "16k-zenodo-4603870",
            "source_url": "https://zenodo.org/records/4603870",
            "licence": "CC BY 4.0",
            "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        },
        "download": {
            "url": ARCHIVE_URL,
            "sha256": ARCHIVE_SHA256,
            "filename": ARCHIVE_FILENAME,
        },
        "selection": {
            "policy": "numeric track order, single-drum-source tracks only, first N",
            "tracks": len(selected),
            "official_split_available": False,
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
