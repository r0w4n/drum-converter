"""Manifest-driven dataset adapters, checksum verification and gated data.

The benchmark never downloads a dataset implicitly. A manifest declares the
dataset identity, licence, files, checksums and split; adapters validate it and
load only local files. Gated/non-commercial datasets are represented by schema
metadata and require an explicit local path plus a licence acknowledgement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import urllib.request
import zipfile

from .audio import Audio, load_wav
from .events import DrumEvent
from .midi import load_drum_midi

SPLITS = ("development", "validation", "held-out")
SCHEMA_VERSION = 1


class ManifestError(ValueError):
    pass


class LicenceNotAcknowledged(PermissionError):
    pass


class GatedDatasetError(PermissionError):
    pass


class ChecksumMismatch(ValueError):
    pass


# Datasets whose terms are gated or non-commercial. They are never downloaded
# by this benchmark and never used by default.
GATED_DATASETS: dict[str, dict[str, str]] = {
    "MUSDB18": {
        "licence": "Educational/non-commercial terms; see https://sigsep.github.io/datasets/musdb.html",
        "reason": "Non-commercial and includes third-party material with unclear redistribution terms.",
    },
    "MDB Drums": {
        "licence": "Research-only; verify the current terms with the distributor.",
        "reason": "Gated research dataset.",
    },
    "ENST-Drums": {
        "licence": "Research-only; verify the current terms with the distributor.",
        "reason": "Gated research dataset.",
    },
}

DOWNLOADABLE_DATASETS = ("BabySlakh", "Groove MIDI", "E-GMD")


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksum(value: str) -> tuple[str, str]:
    if ":" in value:
        algorithm, expected = value.split(":", 1)
    else:
        algorithm, expected = "sha256", value
    algorithm = algorithm.lower()
    if algorithm != "sha256":
        raise ManifestError(f"unsupported checksum algorithm {algorithm!r}; use sha256")
    if len(expected) != 64 or any(char not in "0123456789abcdefABCDEF" for char in expected):
        raise ManifestError(f"invalid sha256 checksum {expected!r}")
    return algorithm, expected.lower()


def verify_checksum(path: str | Path, expected: str) -> None:
    algorithm, expected_hex = parse_checksum(expected)
    actual = sha256_file(path)
    if actual != expected_hex:
        raise ChecksumMismatch(
            f"checksum mismatch for {path}: expected {algorithm}:{expected_hex}, got sha256:{actual}"
        )


def _safe_relative(relative: str) -> PurePosixPath:
    if not isinstance(relative, str) or not relative:
        raise ManifestError("file path must be a non-empty string")
    path = PurePosixPath(relative.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or path.parts[:1] == ("~",):
        raise ManifestError(f"unsafe relative path: {relative!r}")
    return path


@dataclass
class DatasetInfo:
    name: str
    version: str
    source_url: str
    licence: str
    licence_url: str | None = None

    def validate(self) -> None:
        for field_name in ("name", "version", "source_url", "licence"):
            if not str(getattr(self, field_name)).strip():
                raise ManifestError(f"dataset.{field_name} is required")
        if self.name not in DOWNLOADABLE_DATASETS and self.name not in GATED_DATASETS:
            raise ManifestError(
                f"unknown dataset {self.name!r}; expected one of "
                f"{DOWNLOADABLE_DATASETS + tuple(GATED_DATASETS)}"
            )

    @property
    def gated(self) -> bool:
        return self.name in GATED_DATASETS


@dataclass
class TrackEntry:
    track_id: str
    recording: str
    split: str
    files: dict[str, str]
    checksums: dict[str, str]
    root: Path
    metadata: dict[str, object] = field(default_factory=dict)

    def path(self, role: str) -> Path:
        try:
            relative = self.files[role]
        except KeyError as exc:
            raise ManifestError(f"track {self.track_id!r} has no file role {role!r}") from exc
        candidate = (self.root / _safe_relative(relative)).resolve()
        root = self.root.resolve()
        if candidate != root and root not in candidate.parents:
            raise ManifestError(f"track path escapes dataset root: {relative!r}")
        return candidate

    def verify(self) -> None:
        for role, expected in self.checksums.items():
            if role not in self.files:
                raise ManifestError(f"checksum given for unknown file role {role!r} in {self.track_id!r}")
            path = self.path(role)
            if not path.is_file():
                raise ManifestError(f"missing file for {self.track_id!r} {role}: {path}")
            verify_checksum(path, expected)


@dataclass
class Manifest:
    schema_version: int
    dataset: DatasetInfo
    tracks: list[TrackEntry]
    root: Path
    download: dict[str, object] | None = None
    source: Path | None = None

    @classmethod
    def load(cls, path: str | Path, root: str | Path | None = None) -> "Manifest":
        path = Path(path)
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ManifestError(f"cannot read manifest {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ManifestError("manifest must be a JSON object")
        dataset_payload = payload.get("dataset")
        if not isinstance(dataset_payload, dict):
            raise ManifestError("manifest.dataset must be an object")
        dataset = DatasetInfo(
            name=str(dataset_payload.get("name", "")),
            version=str(dataset_payload.get("version", "")),
            source_url=str(dataset_payload.get("source_url", "")),
            licence=str(dataset_payload.get("licence", "")),
            licence_url=dataset_payload.get("licence_url"),
        )
        root_path = Path(root) if root is not None else Path(payload.get("root", "."))
        raw_tracks = payload.get("tracks")
        if not isinstance(raw_tracks, list):
            raise ManifestError("manifest.tracks must be a list")
        tracks: list[TrackEntry] = []
        for index, raw in enumerate(raw_tracks):
            if not isinstance(raw, dict):
                raise ManifestError(f"tracks[{index}] must be an object")
            files = raw.get("files", {})
            checksums = raw.get("checksums", {})
            if not isinstance(files, dict) or not isinstance(checksums, dict):
                raise ManifestError(f"tracks[{index}].files/checksums must be objects")
            tracks.append(
                TrackEntry(
                    track_id=str(raw.get("id", "")),
                    recording=str(raw.get("recording", "")),
                    split=str(raw.get("split", "")),
                    files={str(key): str(value) for key, value in files.items()},
                    checksums={str(key): str(value) for key, value in checksums.items()},
                    root=root_path,
                    metadata={key: value for key, value in raw.items() if key not in {"id", "recording", "split", "files", "checksums"}},
                )
            )
        download = payload.get("download")
        if download is not None and not isinstance(download, dict):
            raise ManifestError("manifest.download must be an object when present")
        manifest = cls(
            schema_version=int(payload.get("schema_version", 0)),
            dataset=dataset,
            tracks=tracks,
            root=root_path,
            download=download,
            source=path,
        )
        manifest.validate()
        return manifest

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ManifestError(f"unsupported manifest schema_version {self.schema_version}; expected {SCHEMA_VERSION}")
        self.dataset.validate()
        seen_ids: set[str] = set()
        for track in self.tracks:
            if not track.track_id:
                raise ManifestError("track.id is required")
            if track.track_id in seen_ids:
                raise ManifestError(f"duplicate track id {track.track_id!r}")
            seen_ids.add(track.track_id)
            if not track.recording:
                raise ManifestError(f"track {track.track_id!r} must name a recording")
            if track.split not in SPLITS:
                raise ManifestError(f"track {track.track_id!r} has invalid split {track.split!r}; expected {SPLITS}")
            if not track.files:
                raise ManifestError(f"track {track.track_id!r} must declare files")
            for role, relative in track.files.items():
                _safe_relative(relative)
                if role not in track.checksums:
                    raise ManifestError(
                        f"track {track.track_id!r} file {role!r} has no checksum; "
                        "manifests must pin every declared file"
                    )
            for expected in track.checksums.values():
                parse_checksum(expected)
        if self.dataset.gated and self.download is not None:
            raise ManifestError(f"{self.dataset.name} is gated and must not declare a download")
        if self.download is not None:
            for key in ("url", "sha256"):
                if not self.download.get(key):
                    raise ManifestError(f"manifest.download.{key} is required")

    def tracks_for_split(self, split: str) -> list[TrackEntry]:
        if split not in SPLITS:
            raise ManifestError(f"unknown split {split!r}")
        return [track for track in self.tracks if track.split == split]

    def verify_files(self, split: str | None = None) -> None:
        for track in self.tracks:
            if split is None or track.split == split:
                track.verify()


@dataclass
class LoadedTrack:
    track_id: str
    recording: str
    split: str
    mixture: Audio | None = None
    stems: dict[str, Audio] = field(default_factory=dict)
    events: list[DrumEvent] = field(default_factory=list)
    velocity_truth: bool = False
    ignored_midi_keys: dict[int, int] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)


class DatasetAdapter:
    name: str = ""
    audio_roles: tuple[str, ...] = ()
    midi_roles: tuple[str, ...] = ()
    requires_mixture: bool = False

    def __init__(self, manifest: Manifest) -> None:
        if manifest.dataset.name != self.name:
            raise ManifestError(f"{type(self).__name__} expects dataset {self.name!r}, got {manifest.dataset.name!r}")
        self.manifest = manifest
        self.manifest.validate()

    def load_track(self, track: TrackEntry) -> LoadedTrack:
        track.verify()
        loaded = LoadedTrack(
            track_id=track.track_id,
            recording=track.recording,
            split=track.split,
            metadata=dict(track.metadata),
        )
        if self.requires_mixture:
            loaded.mixture = load_wav(track.path("mixture"))
        for role in self.audio_roles:
            if role in track.files:
                loaded.stems[role] = load_wav(track.path(role))
        for role in self.midi_roles:
            if role in track.files:
                notes = load_drum_midi(track.path(role), velocity=True)
                loaded.events = notes.events
                loaded.velocity_truth = True
                loaded.ignored_midi_keys = notes.ignored_keys
        return loaded

    def iter_split(self, split: str):
        for track in self.manifest.tracks_for_split(split):
            yield self.load_track(track)


class BabySlakhAdapter(DatasetAdapter):
    name = "BabySlakh"
    audio_roles = ("drums", "bass", "other", "vocals")
    midi_roles = ("midi",)
    requires_mixture = True


class GrooveMidiAdapter(DatasetAdapter):
    name = "Groove MIDI"
    midi_roles = ("midi",)


class EGMDMidiAdapter(DatasetAdapter):
    name = "E-GMD"
    midi_roles = ("midi",)


ADAPTERS: dict[str, type[DatasetAdapter]] = {
    "BabySlakh": BabySlakhAdapter,
    "Groove MIDI": GrooveMidiAdapter,
    "E-GMD": EGMDMidiAdapter,
}


def get_adapter(manifest: Manifest) -> DatasetAdapter:
    if manifest.dataset.gated:
        raise GatedDatasetError(
            f"{manifest.dataset.name} is gated/non-commercial and has no default adapter. "
            "Use GatedDatasetAdapter with an explicit local path and licence acknowledgement."
        )
    try:
        return ADAPTERS[manifest.dataset.name](manifest)
    except KeyError as exc:
        raise ManifestError(f"no adapter for dataset {manifest.dataset.name!r}") from exc


class GatedDatasetAdapter:
    """Explicit, local-path-only access to a gated dataset.

    There is deliberately no ``download`` method. Construction requires both a
    local path and ``licence_acknowledged=True``.
    """

    def __init__(self, name: str, local_path: str | Path, licence_acknowledged: bool = False) -> None:
        if name not in GATED_DATASETS:
            raise ManifestError(f"{name!r} is not a known gated dataset")
        if not licence_acknowledged:
            raise LicenceNotAcknowledged(
                f"{name} requires explicit acknowledgement of its licence terms before use"
            )
        path = Path(local_path)
        if not path.exists():
            raise FileNotFoundError(f"gated dataset path does not exist: {path}")
        self.name = name
        self.local_path = path
        self.licence = GATED_DATASETS[name]["licence"]

    def download(self, *args: object, **kwargs: object) -> None:
        raise GatedDatasetError(f"{self.name} must never be downloaded by the benchmark")


def extract_archive(archive: str | Path, destination: str | Path) -> Path:
    """Extract a zip/tar archive while refusing path traversal."""

    archive = Path(archive)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    def safe(target: Path) -> Path:
        resolved = target.resolve()
        root = destination.resolve()
        if resolved != root and root not in resolved.parents:
            raise ManifestError(f"archive member escapes destination: {target}")
        return resolved

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                safe(destination / member.filename)
            bundle.extractall(destination)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                safe(destination / member.name)
            bundle.extractall(destination)
    else:
        raise ManifestError(f"unsupported archive format: {archive}")
    return destination


def download_dataset(
    manifest: Manifest,
    cache_dir: str | Path,
    acknowledge_licence: bool = False,
    extract: bool = True,
) -> Path:
    """Download the manifest archive after licence acknowledgement and checksum.

    The archive is written under ``cache_dir`` (never the repository) and is
    verified before extraction. Gated datasets are refused unconditionally.
    """

    if manifest.dataset.gated:
        raise GatedDatasetError(f"{manifest.dataset.name} is gated and must not be downloaded")
    if not acknowledge_licence:
        raise LicenceNotAcknowledged(
            f"refusing to download {manifest.dataset.name}: pass acknowledge_licence=True "
            f"after reviewing {manifest.dataset.licence}"
        )
    if manifest.download is None:
        raise ManifestError("manifest has no download section")
    url = str(manifest.download["url"])
    expected = str(manifest.download["sha256"])
    filename = str(manifest.download.get("filename") or Path(url).name or "dataset.archive")
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / filename
    if not archive.exists():
        with urllib.request.urlopen(url) as response, archive.open("wb") as output:  # noqa: S310 - explicit manifest URL
            while chunk := response.read(1 << 20):
                output.write(chunk)
    verify_checksum(archive, expected)
    if extract:
        return extract_archive(archive, cache / "extracted")
    return archive
