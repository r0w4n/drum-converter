#!/usr/bin/env python3
"""Fetch the pinned MDB Drums files for the committed manifest tracks.

Downloads only the files listed in ``research/mdb-drums/output/mdb-manifest.json``
from the pinned upstream commit on ``raw.githubusercontent.com`` (the same
publication as the 1.5 GB archive, not a mirror), verifies every SHA-256 against
the manifest, and writes them under ``--root`` outside the checkout.

MDB Drums is CC BY-NC-SA 4.0; this is non-commercial research use only
(ADR-0001). No audio is committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

UPSTREAM = "https://raw.githubusercontent.com/CarlSouthall/MDBDrums/{commit}/{path}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True, help="destination directory outside the checkout")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    commit = manifest["dataset_commit"]
    root = Path(args.root).resolve()
    fetched = skipped = 0
    for track in manifest["tracks"]:
        for kind, relative in track["files"].items():
            expected = track["checksums"][kind].removeprefix("sha256:")
            destination = root / relative
            if destination.is_file() and _sha256(destination) == expected:
                skipped += 1
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            url = UPSTREAM.format(commit=commit, path=quote(relative))
            with urlopen(url) as response, destination.open("wb") as handle:
                handle.write(response.read())
            actual = _sha256(destination)
            if actual != expected:
                raise SystemExit(f"checksum mismatch for {relative}: {actual} != {expected}")
            fetched += 1
            print(f"fetched {relative}", flush=True)
    print(json.dumps({"fetched": fetched, "already_present": skipped, "root": str(root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
