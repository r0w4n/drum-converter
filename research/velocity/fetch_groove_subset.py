"""Fetch a bounded Groove audio subset from the 5.1 GB archive with HTTP ranges.

The full Groove archive is far too large for a bounded research run, but it is a
single zip on Google Cloud Storage, which supports HTTP range requests. This
script opens the remote zip as a seekable file, reads only the central directory
and the selected WAV members, and writes them outside the repository. Nothing
else is downloaded.

Two deterministic selection policies are supported:

* the default global policy sorts recordings by ``(drummer, id)`` and keeps every
  ``stride``-th until ``--count`` is reached;
* ``--per-session-cap`` keeps at most that many recordings per session, chosen at
  evenly spaced positions of the duration-sorted session. This spreads the
  subset over short fills and long performances without looking at model
  results, and bounds both download size and onset support.

The selected ids and per-file SHA-256 are written to ``selection.json`` next to
the audio. No audio is committed to the repository.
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


def select_per_session(
    rows: list[dict[str, str]], per_session_cap: int
) -> list[dict[str, str]]:
    """Keep at most ``per_session_cap`` recordings per session, spread by duration.

    Within a session, recordings are sorted by ``(duration, id)`` and evenly
    spaced indices are kept (always including the shortest and longest). This is
    a deterministic, model-independent way to cover both short fills and long
    performances while bounding the audio download.
    """

    if per_session_cap < 1:
        raise SystemExit("--per-session-cap must be at least 1")
    rows = [row for row in rows if row.get("audio_filename", "").strip()]
    selected: list[dict[str, str]] = []
    for session in sorted({row["session"] for row in rows}):
        items = sorted(
            (row for row in rows if row["session"] == session),
            key=lambda row: (float(row.get("duration") or 0.0), row["id"]),
        )
        if len(items) > per_session_cap:
            if per_session_cap == 1:
                indices = [0]
            else:
                indices = [
                    round(index * (len(items) - 1) / (per_session_cap - 1))
                    for index in range(per_session_cap)
                ]
            items = [items[index] for index in indices]
        selected.extend(items)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--info-csv", required=True, help="info.csv from the Groove MIDI archive")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--count", type=int, default=24, help="global selection size (default policy)")
    parser.add_argument(
        "--per-session-cap",
        type=int,
        default=None,
        help="select at most this many duration-spread recordings per session instead of --count",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse already-downloaded members whose size matches the remote archive",
    )
    parser.add_argument(
        "--max-new-files",
        type=int,
        default=None,
        help="stop after this many new downloads (selection.json is written only when complete)",
    )
    args = parser.parse_args()

    with open(args.info_csv, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.per_session_cap is not None:
        selected = select_per_session(rows, args.per_session_cap)
        selection_policy = f"per-session duration-spread cap {args.per_session_cap}"
    else:
        selected = select_recordings(rows, args.count)
        selection_policy = f"global stride, count {args.count}"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    remote = HttpRangeFile(args.url)
    archive = zipfile.ZipFile(remote)
    names = set(archive.namelist())
    records = []
    new_files = 0
    for row in selected:
        member = f"groove/{row['audio_filename']}"
        if member not in names:
            raise SystemExit(f"missing member {member} in remote archive")
        # Keep the archive-relative path: basenames collide across sessions
        # (for example two sessions both contain ``3_rock_100_beat_4-4.wav``).
        target = out / Path(row["audio_filename"])
        target.parent.mkdir(parents=True, exist_ok=True)
        expected_size = archive.getinfo(member).file_size
        if args.resume and target.is_file() and target.stat().st_size == expected_size:
            digest = hashlib.sha256()
            with target.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            data_sha256 = digest.hexdigest()
            size = expected_size
            print(f"reused {member} ({size} bytes)")
        else:
            if args.max_new_files is not None and new_files >= args.max_new_files:
                print(f"stopping after {new_files} new files; rerun with --resume to continue")
                return 0
            data = archive.read(member)
            target.write_bytes(data)
            data_sha256 = hashlib.sha256(data).hexdigest()
            size = len(data)
            new_files += 1
            print(f"extracted {member} ({size} bytes)")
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
                "audio_sha256": data_sha256,
                "audio_bytes": size,
            }
        )

    if len(records) != len(selected):
        print(f"incomplete: {len(records)} of {len(selected)} recordings; rerun with --resume")
        return 0

    (out / "selection.json").write_text(
        json.dumps(
            {
                "url": args.url,
                "archive_content_length": remote.length,
                "selection_policy": selection_policy,
                "count": len(records),
                "sessions": len({record["session"] for record in records}),
                "drummers": sorted({record["drummer"] for record in records}),
                "recordings": records,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {len(records)} recordings and selection.json to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
