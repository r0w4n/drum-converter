"""Fetch a bounded Groove audio subset from the 5.1 GB archive with HTTP ranges.

The full Groove archive is far too large for a bounded research run, but it is a
single zip on Google Cloud Storage, which supports HTTP range requests. This
script opens the remote zip as a seekable file, reads only the central directory
and the selected WAV members, and writes them outside the repository. Nothing
else is downloaded.

Selection is deterministic: recordings are sorted by ``(drummer, id)`` and every
``stride``-th is kept until ``--count`` is reached, so the subset spans drummers
and styles without hand-picking. The selected ids and per-file SHA-256 are
written to ``selection.json`` next to the audio.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

DEFAULT_URL = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0.zip"


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP range requests."""

    def __init__(self, url: str, timeout: float = 60.0) -> None:
        self.url = url
        self.timeout = timeout
        self.pos = 0
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            self.length = int(response.headers["Content-Length"])

    def readable(self) -> bool:  # pragma: no cover - trivial
        return True

    def seekable(self) -> bool:  # pragma: no cover - trivial
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.length + offset
        else:
            raise ValueError(f"invalid whence {whence}")
        if self.pos < 0:
            raise ValueError("negative seek position")
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.length - self.pos
        if size == 0 or self.pos >= self.length:
            return b""
        end = min(self.length, self.pos + size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = response.read()
        self.pos += len(data)
        return data


def select_recordings(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    # Some Groove entries are MIDI-only (empty audio_filename); they cannot
    # provide audio features and are excluded from the audio subset.
    rows = [row for row in rows if row.get("audio_filename", "").strip()]
    ordered = sorted(rows, key=lambda row: (row["drummer"], row["id"]))
    if count >= len(ordered):
        return ordered
    stride = max(1, len(ordered) // count)
    selected = ordered[::stride][:count]
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--info-csv", required=True, help="info.csv from the Groove MIDI archive")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()

    with open(args.info_csv, newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = select_recordings(rows, args.count)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    remote = HttpRangeFile(args.url)
    archive = zipfile.ZipFile(remote)
    names = set(archive.namelist())
    records = []
    for row in selected:
        member = f"groove/{row['audio_filename']}"
        if member not in names:
            raise SystemExit(f"missing member {member} in remote archive")
        data = archive.read(member)
        target = out / Path(row["audio_filename"]).name
        target.write_bytes(data)
        records.append(
            {
                "id": row["id"],
                "drummer": row["drummer"],
                "session": row["session"],
                "style": row["style"],
                "bpm": row["bpm"],
                "beat_type": row["beat_type"],
                "official_split": row["split"],
                "midi_filename": row["midi_filename"],
                "audio_filename": row["audio_filename"],
                "audio_sha256": hashlib.sha256(data).hexdigest(),
                "audio_bytes": len(data),
            }
        )
        print(f"extracted {member} ({len(data)} bytes)")

    (out / "selection.json").write_text(
        json.dumps({"url": args.url, "count": len(records), "recordings": records}, indent=2) + "\n"
    )
    print(f"wrote {len(records)} recordings and selection.json to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
