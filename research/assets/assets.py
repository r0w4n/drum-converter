#!/usr/bin/env python3
"""Reproducible acquisition, verification and caching of research assets.

The manifest (``assets.json`` next to this file) pins every dataset archive,
model checkpoint and source archive the research experiments consume: URL,
licence, access method, size and SHA-256 where a primary source or a recorded
run provides one.  This CLI downloads an asset atomically into a cache outside
the repository, verifies its SHA-256 before exposing it, reuses an already
verified cache entry, and refuses gated or unverified payloads.

Nothing here commits a payload.  The cache directory is external to the
checkout and can be removed or bounded at any time.

Examples
--------
List the pinned assets::

    python3 research/assets/assets.py list

Fetch and verify the BabySlakh archive::

    python3 research/assets/assets.py fetch babyslakh-16k

Cache a gated dataset after accepting its licence::

    python3 research/assets/assets.py fetch mdb-drums-archive \
        --acknowledge-licence --from-local "$HOME/downloads/MDBDrums-b29e2d6.tar.gz"

Check the cache and the environment::

    python3 research/assets/assets.py verify
    python3 research/assets/assets.py doctor

Exit codes: ``0`` success, ``1`` an asset/verification/refusal failure or an
invalid manifest, ``2`` command-line usage error (from ``argparse``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_MANIFEST = Path(__file__).resolve().with_name("assets.json")
ACCESS_METHODS = ("direct", "acknowledgement", "local-only")
KINDS = ("file",)
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CHUNK = 1 << 20
DOWNLOAD_TIMEOUT = 60


class AssetError(Exception):
    """A manifest, access, download or verification failure."""


@dataclass(frozen=True)
class Asset:
    name: str
    description: str
    kind: str
    url: str
    filename: str
    access: str
    licence: str
    licence_url: str | None
    size_bytes: int | None
    sha256: str | None
    intended_consumers: tuple[str, ...]
    source_evidence: str
    group: str | None = None
    notes: str | None = None
    size_note: str | None = None
    checksum_note: str | None = None
    access_note: str | None = None
    licence_note: str | None = None
    extraction: str | None = None
    subset_strategy: dict[str, Any] | None = None


@dataclass(frozen=True)
class CacheStatus:
    state: str  # missing | ok | invalid | unverified
    path: Path
    detail: str


@dataclass(frozen=True)
class Manifest:
    schema_version: int
    assets: tuple[Asset, ...]

    def by_name(self) -> dict[str, Asset]:
        return {asset.name: asset for asset in self.assets}


def _require(entry: dict[str, Any], key: str, name: str) -> Any:
    if key not in entry:
        raise AssetError(f"asset {name!r}: missing required field {key!r}")
    return entry[key]


def _optional_str(entry: dict[str, Any], key: str, name: str) -> str | None:
    value = entry.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise AssetError(f"asset {name!r}: {key!r} must be a non-empty string")
    return value


def _parse_asset(entry: Any, index: int) -> Asset:
    if not isinstance(entry, dict):
        raise AssetError(f"asset #{index}: expected an object, got {type(entry).__name__}")
    name = _require(entry, "name", f"#{index}")
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise AssetError(
            f"asset #{index}: 'name' must match {NAME_RE.pattern!r}, got {name!r}"
        )
    kind = _require(entry, "kind", name)
    if kind not in KINDS:
        raise AssetError(f"asset {name!r}: 'kind' must be one of {KINDS}, got {kind!r}")
    access = _require(entry, "access", name)
    if access not in ACCESS_METHODS:
        raise AssetError(
            f"asset {name!r}: 'access' must be one of {ACCESS_METHODS}, got {access!r}"
        )
    url = _require(entry, "url", name)
    if not isinstance(url, str) or not url.strip():
        raise AssetError(f"asset {name!r}: 'url' must be a non-empty string")
    filename = _require(entry, "filename", name)
    if (
        not isinstance(filename, str)
        or not filename
        or Path(filename).name != filename
        or filename in {".", ".."}
    ):
        raise AssetError(f"asset {name!r}: 'filename' must be a plain file name")
    licence = _require(entry, "licence", name)
    if not isinstance(licence, str) or not licence.strip():
        raise AssetError(f"asset {name!r}: 'licence' must be a non-empty string")
    size = _require(entry, "size_bytes", name)
    if size is not None and (not isinstance(size, int) or isinstance(size, bool) or size <= 0):
        raise AssetError(f"asset {name!r}: 'size_bytes' must be a positive integer or null")
    sha = _require(entry, "sha256", name)
    if sha is not None and (not isinstance(sha, str) or not SHA256_RE.fullmatch(sha)):
        raise AssetError(
            f"asset {name!r}: 'sha256' must be 64 lowercase hex characters or null"
        )
    consumers = _require(entry, "intended_consumers", name)
    if (
        not isinstance(consumers, list)
        or not consumers
        or not all(isinstance(item, str) and item.strip() for item in consumers)
    ):
        raise AssetError(f"asset {name!r}: 'intended_consumers' must be a non-empty list of strings")
    evidence = _require(entry, "source_evidence", name)
    if not isinstance(evidence, str) or not evidence.strip():
        raise AssetError(f"asset {name!r}: 'source_evidence' must be a non-empty string")
    description = _require(entry, "description", name)
    if not isinstance(description, str) or not description.strip():
        raise AssetError(f"asset {name!r}: 'description' must be a non-empty string")
    strategy = entry.get("subset_strategy")
    if strategy is not None and not isinstance(strategy, dict):
        raise AssetError(f"asset {name!r}: 'subset_strategy' must be an object")
    return Asset(
        name=name,
        description=description,
        kind=kind,
        url=url,
        filename=filename,
        access=access,
        licence=licence,
        licence_url=_optional_str(entry, "licence_url", name),
        size_bytes=size,
        sha256=sha,
        intended_consumers=tuple(consumers),
        source_evidence=evidence,
        group=_optional_str(entry, "group", name),
        notes=_optional_str(entry, "notes", name),
        size_note=_optional_str(entry, "size_note", name),
        checksum_note=_optional_str(entry, "checksum_note", name),
        access_note=_optional_str(entry, "access_note", name),
        licence_note=_optional_str(entry, "licence_note", name),
        extraction=_optional_str(entry, "extraction", name),
        subset_strategy=strategy,
    )


def load_manifest(path: Path = DEFAULT_MANIFEST) -> Manifest:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise AssetError(f"manifest not found: {path}") from error
    except (OSError, json.JSONDecodeError) as error:
        raise AssetError(f"cannot read manifest {path}: {error}") from error
    if not isinstance(raw, dict):
        raise AssetError("manifest root must be an object")
    version = raw.get("schema_version")
    if version != 1:
        raise AssetError(f"unsupported manifest schema_version {version!r}; expected 1")
    entries = raw.get("assets")
    if not isinstance(entries, list) or not entries:
        raise AssetError("manifest 'assets' must be a non-empty list")
    assets = tuple(_parse_asset(entry, index) for index, entry in enumerate(entries))
    names = [asset.name for asset in assets]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise AssetError(f"duplicate asset names: {', '.join(duplicates)}")
    return Manifest(schema_version=version, assets=assets)


def default_cache_dir() -> Path:
    override = os.environ.get("DRUM_ASSETS_CACHE")
    if override:
        return Path(override).expanduser()
    base = os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()
    return Path(base) / "drum-converter-assets"


def asset_path(asset: Asset, cache_dir: Path) -> Path:
    return cache_dir / asset.name / asset.filename


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def format_size(size: int | None) -> str:
    if size is None:
        return "-"
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit} ({size} B)"
        value /= 1024
    return f"{size} B"


def check_cached(asset: Asset, cache_dir: Path) -> CacheStatus:
    path = asset_path(asset, cache_dir)
    if not path.is_file():
        return CacheStatus("missing", path, "not cached")
    size = path.stat().st_size
    if asset.size_bytes is not None and size != asset.size_bytes:
        return CacheStatus(
            "invalid",
            path,
            f"size {size} B does not match pinned {asset.size_bytes} B",
        )
    if asset.sha256 is None:
        return CacheStatus("unverified", path, "no pinned SHA-256; cannot verify")
    actual = sha256_file(path)
    if actual != asset.sha256:
        return CacheStatus("invalid", path, f"SHA-256 {actual} does not match pinned {asset.sha256}")
    return CacheStatus("ok", path, f"SHA-256 {actual}")


def _temporary_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".part",
        delete=False,
    )
    handle.close()
    return Path(handle.name)


def _download(url: str, target: Path) -> None:
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response:
        with target.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=CHUNK)


def _copy_local(source: Path, target: Path) -> None:
    if not source.is_file():
        raise AssetError(f"local path is not a file: {source}")
    shutil.copyfile(source, target)


def _verify_temporary(asset: Asset, temporary: Path) -> None:
    size = temporary.stat().st_size
    if asset.size_bytes is not None and size != asset.size_bytes:
        raise AssetError(
            f"{asset.name}: size {size} B does not match pinned {asset.size_bytes} B"
        )
    if asset.sha256 is None:
        raise AssetError(f"{asset.name}: no pinned SHA-256; refusing unverified payload")
    actual = sha256_file(temporary)
    if actual != asset.sha256:
        raise AssetError(
            f"{asset.name}: SHA-256 mismatch: got {actual}, expected {asset.sha256}"
        )


def fetch_asset(
    asset: Asset,
    cache_dir: Path,
    *,
    acknowledge_licence: bool = False,
    from_local: Path | None = None,
    force: bool = False,
) -> tuple[str, Path]:
    """Fetch one asset.  Returns (``fetched`` | ``reused``, cache path)."""

    if asset.access == "acknowledgement" and not acknowledge_licence:
        raise AssetError(
            f"{asset.name}: gated asset ({asset.licence}); pass --acknowledge-licence "
            "after accepting the licence terms"
        )
    if asset.access in {"acknowledgement", "local-only"} and from_local is None:
        raise AssetError(
            f"{asset.name}: access method {asset.access!r} requires --from-local PATH "
            "with a payload obtained under the licence terms"
        )
    if asset.sha256 is None:
        reason = asset.checksum_note or "no primary-source checksum is recorded"
        raise AssetError(
            f"{asset.name}: no pinned SHA-256 ({reason}); refusing unverified download"
        )

    destination = asset_path(asset, cache_dir)
    status = check_cached(asset, cache_dir)
    if status.state == "ok" and not force:
        return "reused", destination
    if status.state == "invalid" and not force:
        raise AssetError(
            f"{asset.name}: cached copy is invalid ({status.detail}); rerun with --force "
            "to replace it"
        )
    if status.state == "unverified" and not force:
        raise AssetError(
            f"{asset.name}: cached copy cannot be verified ({status.detail}); rerun with --force"
        )

    try:
        temporary = _temporary_path(destination)
    except OSError as error:
        raise AssetError(f"{asset.name}: cannot create cache entry: {error}") from error
    try:
        try:
            if from_local is not None:
                _copy_local(from_local, temporary)
            else:
                _download(asset.url, temporary)
            _verify_temporary(asset, temporary)
            os.replace(temporary, destination)
        except OSError as error:
            raise AssetError(f"{asset.name}: acquisition failed: {error}") from error
    finally:
        temporary.unlink(missing_ok=True)
    return "fetched", destination


def select_assets(manifest: Manifest, names: Sequence[str]) -> list[Asset]:
    if not names:
        return list(manifest.assets)
    known = manifest.by_name()
    selected: list[Asset] = []
    for name in names:
        if name not in known:
            raise AssetError(f"unknown asset {name!r}; run 'list' to see the pinned names")
        selected.append(known[name])
    return selected


def command_list(manifest: Manifest, cache_dir: Path, as_json: bool) -> int:
    if as_json:
        payload = []
        for asset in manifest.assets:
            status = check_cached(asset, cache_dir)
            payload.append(
                {
                    "name": asset.name,
                    "group": asset.group,
                    "kind": asset.kind,
                    "access": asset.access,
                    "licence": asset.licence,
                    "url": asset.url,
                    "size_bytes": asset.size_bytes,
                    "sha256": asset.sha256,
                    "intended_consumers": list(asset.intended_consumers),
                    "cache_state": status.state,
                }
            )
        print(json.dumps({"schema_version": manifest.schema_version, "assets": payload}, indent=2))
        return 0
    header = f"{'NAME':28} {'ACCESS':16} {'STATUS':10} {'SIZE':>14} {'SHA-256':10} LICENCE"
    print(header)
    print("-" * len(header))
    for asset in manifest.assets:
        status = check_cached(asset, cache_dir)
        sha = asset.sha256[:10] if asset.sha256 else "-"
        size = str(asset.size_bytes) if asset.size_bytes is not None else "-"
        print(
            f"{asset.name:28} {asset.access:16} {status.state:10} {size:>14} {sha:10} {asset.licence}"
        )
    return 0


def command_fetch(manifest: Manifest, args: argparse.Namespace) -> int:
    cache_dir = args.cache_dir
    for asset in select_assets(manifest, args.names):
        action, path = fetch_asset(
            asset,
            cache_dir,
            acknowledge_licence=args.acknowledge_licence,
            from_local=args.from_local,
            force=args.force,
        )
        print(f"{action} {asset.name}: {path} (sha256 {asset.sha256})")
    return 0


def command_verify(manifest: Manifest, cache_dir: Path, names: Sequence[str]) -> int:
    explicit = bool(names)
    failed = False
    for asset in select_assets(manifest, names):
        status = check_cached(asset, cache_dir)
        print(f"{status.state:10} {asset.name:28} {status.path} ({status.detail})")
        if status.state == "invalid" or status.state == "unverified":
            failed = True
        elif status.state == "missing" and explicit:
            failed = True
    return 1 if failed else 0


def command_doctor(manifest: Manifest, manifest_path: Path, cache_dir: Path) -> int:
    print(f"manifest: {manifest_path} (schema {manifest.schema_version}, {len(manifest.assets)} assets)")
    print(f"python:   {sys.version.split()[0]}")
    print(f"cache:    {cache_dir} (from DRUM_ASSETS_CACHE or the runner temp dir)")
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(f"error: cannot create cache directory: {error}")
        return 1
    writable = os.access(cache_dir, os.W_OK)
    print(f"writable: {writable}")

    cached_bytes = 0
    cached_count = 0
    invalid = 0
    warnings: list[str] = []
    for asset in manifest.assets:
        status = check_cached(asset, cache_dir)
        if status.state in {"ok", "unverified"}:
            cached_count += 1
            cached_bytes += status.path.stat().st_size
        if status.state == "invalid":
            invalid += 1
        if asset.access != "direct":
            warnings.append(f"{asset.name}: access {asset.access!r} ({asset.licence})")
        if asset.sha256 is None:
            warnings.append(f"{asset.name}: no pinned SHA-256; fetch is refused")
        if asset.subset_strategy:
            warnings.append(
                f"{asset.name}: bounded subset strategy in {asset.subset_strategy.get('script', '?')}"
            )
    print(f"cached:   {cached_count} assets, {format_size(cached_bytes)}")
    print(f"invalid:  {invalid}")
    if warnings:
        print("notes:")
        for warning in warnings:
            print(f"  - {warning}")
    return 1 if invalid or not writable else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assets.py",
        description="Acquire, verify and cache the pinned research assets.",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="cache directory outside the checkout (default: $DRUM_ASSETS_CACHE or $RUNNER_TEMP/drum-converter-assets)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="list pinned assets and cache status")
    list_parser.add_argument("--json", action="store_true", help="machine-readable output")

    fetch_parser = subparsers.add_parser("fetch", help="fetch, verify and cache assets")
    fetch_parser.add_argument("names", nargs="+", metavar="NAME")
    fetch_parser.add_argument(
        "--acknowledge-licence",
        action="store_true",
        help="accept the licence of a gated asset (required for access 'acknowledgement')",
    )
    fetch_parser.add_argument(
        "--from-local",
        type=Path,
        default=None,
        help="use a locally obtained payload instead of downloading (required for gated assets)",
    )
    fetch_parser.add_argument("--force", action="store_true", help="replace an invalid cache entry")

    verify_parser = subparsers.add_parser("verify", help="re-hash cached assets")
    verify_parser.add_argument("names", nargs="*", metavar="NAME")

    subparsers.add_parser("doctor", help="report environment, cache and asset status")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.cache_dir = args.cache_dir or default_cache_dir()
    try:
        manifest = load_manifest(args.manifest)
        if args.command == "list":
            return command_list(manifest, args.cache_dir, args.json)
        if args.command == "fetch":
            return command_fetch(manifest, args)
        if args.command == "verify":
            return command_verify(manifest, args.cache_dir, args.names)
        if args.command == "doctor":
            return command_doctor(manifest, args.manifest, args.cache_dir)
    except AssetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
