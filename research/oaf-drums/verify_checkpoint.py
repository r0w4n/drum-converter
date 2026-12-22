#!/usr/bin/env python3
"""Verify the pinned E-GMD Onsets and Frames drums checkpoint archive.

The Magenta README at the pinned commit documents the checkpoint URL.  This
script checks a locally downloaded archive against pinned size and SHA-256
values plus each checkpoint member, and writes a machine-readable provenance
report.  It never commits or copies the weights: the caller supplies the
archive path and the report contains only names, sizes and hashes.

Without an archive it prints SKIP and exits 0, so the stdlib-only checks stay
runnable when the ~24.5 MiB download is not available.

Example::

    tmp=$(mktemp -d)
    curl -fsSL -o "$tmp/e-gmd_checkpoint.zip" \
      https://storage.googleapis.com/magentadata/models/onsets_frames_transcription/e-gmd_checkpoint.zip
    python3 research/oaf-drums/verify_checkpoint.py \
      --archive "$tmp/e-gmd_checkpoint.zip" \
      --output research/oaf-drums/output/2026-12-22-oaf-checkpoint-provenance.json
    rm -rf "$tmp"
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

SOURCE_COMMIT = "c15687ebd1c1cc12658cd468c737d3c24c02b918"
SOURCE_URL = (
    "https://github.com/magenta/magenta/blob/"
    f"{SOURCE_COMMIT}/magenta/models/onsets_frames_transcription/README.md"
)
ARCHIVE_URL = (
    "https://storage.googleapis.com/magentadata/models/"
    "onsets_frames_transcription/e-gmd_checkpoint.zip"
)
ARCHIVE_SIZE = 25_658_703
ARCHIVE_SHA256 = "09765ae0ff19c7d769a3c20e158eba3b9cd279429b02e498b1e911d16f82e2c0"

# Checkpoint member -> (bytes, SHA-256).
MEMBERS = {
    "model.ckpt-569400.data-00000-of-00001": (
        27_793_012,
        "6312cd6f8e29ee6f21f4a763822d554f46393e0e336812ba4a8cb324d2e8b0b5",
    ),
    "model.ckpt-569400.index": (
        2_713,
        "475ca21993e102d52e2e6c7066b598b9b9e9a097bfb2fa6b770d40eedaa6139a",
    ),
    "model.ckpt-569400.meta": (
        3_640_417,
        "e36105b27c17f2367292682df825b8ad16eb887ccad465bbb5ddf955ef75d422",
    ),
}
MANIFEST_MEMBER = "checkpoint"
MANIFEST_SHA256 = "c4afc7e992f63a290fc9b061bc36582eb08db5f4c10f8b79971982217f039a2b"
MANIFEST_TEXT = (
    'model_checkpoint_path: "model.ckpt-569400"\n'
    'all_model_checkpoint_paths: "model.ckpt-569400"\n'
)

RIGHTS = {
    "magenta_code_license": "Apache-2.0",
    "egmd_data_license": "CC BY 4.0",
    "checkpoint_archive_license": "not stated in the archive",
    "weight_redistribution_cleared": False,
    "note": (
        "The Magenta code licence does not establish checkpoint weight "
        "redistribution rights. E-GMD's CC BY 4.0 covers the data, not the "
        "weights. This remains a documented rights limitation, not clearance."
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _member_sha256(archive: zipfile.ZipFile, name: str) -> str:
    digest = hashlib.sha256()
    with archive.open(name) as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_archive(
    path: Path,
    *,
    archive_size: int = ARCHIVE_SIZE,
    archive_sha256: str = ARCHIVE_SHA256,
    members: dict[str, tuple[int, str]] = MEMBERS,
    manifest_text: str = MANIFEST_TEXT,
    manifest_sha256: str = MANIFEST_SHA256,
) -> dict:
    """Return a provenance report; ``verified`` is false if any pin differs."""

    errors: list[str] = []
    size = path.stat().st_size
    digest = sha256_file(path)
    if size != archive_size:
        errors.append(f"archive size {size} != pinned {archive_size}")
    if digest != archive_sha256:
        errors.append(f"archive SHA-256 {digest} != pinned {archive_sha256}")

    member_rows: list[dict] = []
    manifest_row: dict = {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        expected_names = set(members) | {MANIFEST_MEMBER}
        for name in sorted(expected_names - set(names)):
            errors.append(f"missing member {name}")
        for name in sorted(set(names) - expected_names):
            errors.append(f"unexpected member {name}")

        for name in sorted(members):
            expected_bytes, expected_sha256 = members[name]
            if name not in names:
                continue
            actual_bytes = archive.getinfo(name).file_size
            actual_sha256 = _member_sha256(archive, name)
            if actual_bytes != expected_bytes:
                errors.append(
                    f"{name} size {actual_bytes} != pinned {expected_bytes}"
                )
            if actual_sha256 != expected_sha256:
                errors.append(
                    f"{name} SHA-256 {actual_sha256} != pinned {expected_sha256}"
                )
            member_rows.append(
                {
                    "name": name,
                    "bytes": actual_bytes,
                    "sha256": actual_sha256,
                    "verified": (
                        actual_bytes == expected_bytes
                        and actual_sha256 == expected_sha256
                    ),
                }
            )

        if MANIFEST_MEMBER in names:
            actual_manifest = archive.read(MANIFEST_MEMBER).decode("utf-8")
            actual_manifest_sha256 = hashlib.sha256(
                actual_manifest.encode("utf-8")
            ).hexdigest()
            if actual_manifest != manifest_text:
                errors.append("checkpoint manifest content differs from the pin")
            if actual_manifest_sha256 != manifest_sha256:
                errors.append(
                    "checkpoint manifest SHA-256 "
                    f"{actual_manifest_sha256} != pinned {manifest_sha256}"
                )
            manifest_row = {
                "name": MANIFEST_MEMBER,
                "sha256": actual_manifest_sha256,
                "model_checkpoint_path": "model.ckpt-569400",
                "verified": (
                    actual_manifest == manifest_text
                    and actual_manifest_sha256 == manifest_sha256
                ),
            }

    return {
        "schema": 1,
        "source": {
            "documented_in": SOURCE_URL,
            "magenta_commit": SOURCE_COMMIT,
            "archive_url": ARCHIVE_URL,
        },
        "archive": {
            "bytes": size,
            "sha256": digest,
            "expected_bytes": archive_size,
            "expected_sha256": archive_sha256,
            "verified": size == archive_size and digest == archive_sha256,
        },
        "manifest": manifest_row,
        "members": member_rows,
        "rights": RIGHTS,
        "verified": not errors,
        "errors": errors,
        "limitations": [
            "The archive was downloaded to a temporary directory and is not committed.",
            "Hashes prove byte identity of the pinned payload, not its accuracy or licence.",
            "The ONNX export is a separate artifact; this report does not reproduce it.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Path to a downloaded e-gmd_checkpoint.zip (never committed).",
    )
    parser.add_argument("--output", type=Path, help="Write the JSON report here.")
    args = parser.parse_args(argv)

    if args.archive is None:
        print("SKIP: no checkpoint archive supplied; weights are never committed.")
        return 0

    report = verify_archive(args.archive)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if not report["verified"]:
        for error in report["errors"]:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print("PASS: checkpoint archive matches every pin.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
