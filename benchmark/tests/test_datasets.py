import json
from pathlib import Path
import shutil
import zipfile

import pytest

from drum_bench.datasets import (
    ChecksumMismatch,
    GatedDatasetAdapter,
    GatedDatasetError,
    LicenceNotAcknowledged,
    Manifest,
    ManifestError,
    download_dataset,
    get_adapter,
    sha256_file,
    verify_checksum,
)
from drum_bench.fixture import create_fixture


def test_fixture_manifest_validates_and_loads(tmp_path):
    paths = create_fixture(tmp_path / "data")
    manifest = Manifest.load(paths["babyslakh_manifest"], root=paths["root"])
    assert manifest.dataset.name == "BabySlakh"
    assert len(manifest.tracks) == 1
    manifest.verify_files()
    adapter = get_adapter(manifest)
    loaded = adapter.load_track(manifest.tracks[0])
    assert loaded.mixture is not None
    assert loaded.mixture.duration == pytest.approx(2.0)
    assert "drums" in loaded.stems
    assert loaded.events and loaded.velocity_truth


def test_bad_checksum_is_rejected(tmp_path):
    paths = create_fixture(tmp_path / "data")
    manifest = Manifest.load(paths["babyslakh_manifest"], root=paths["root"])
    wav = manifest.tracks[0].path("drums")
    with wav.open("ab") as handle:
        handle.write(b"\x00\x00")
    with pytest.raises(ChecksumMismatch):
        manifest.tracks[0].verify()


def test_manifest_rejects_unsafe_path_and_missing_checksum(tmp_path):
    paths = create_fixture(tmp_path / "data")
    payload = json.loads(paths["babyslakh_manifest"].read_text())
    payload["tracks"][0]["files"]["mixture"] = "../escape.wav"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ManifestError, match="unsafe"):
        Manifest.load(path, root=paths["root"])

    payload = json.loads(paths["babyslakh_manifest"].read_text())
    del payload["tracks"][0]["checksums"]["mixture"]
    path.write_text(json.dumps(payload))
    with pytest.raises(ManifestError, match="no checksum"):
        Manifest.load(path, root=paths["root"])


def test_manifest_rejects_duplicate_track_and_bad_split(tmp_path):
    paths = create_fixture(tmp_path / "data")
    payload = json.loads(paths["babyslakh_manifest"].read_text())
    payload["tracks"].append(dict(payload["tracks"][0]))
    path = tmp_path / "dup.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ManifestError, match="duplicate track"):
        Manifest.load(path, root=paths["root"])

    payload = json.loads(paths["babyslakh_manifest"].read_text())
    payload["tracks"][0]["split"] = "test"
    path.write_text(json.dumps(payload))
    with pytest.raises(ManifestError, match="invalid split"):
        Manifest.load(path, root=paths["root"])


def test_gated_dataset_requires_acknowledgement_and_never_downloads(tmp_path):
    with pytest.raises(LicenceNotAcknowledged):
        GatedDatasetAdapter("MUSDB18", tmp_path)
    adapter = GatedDatasetAdapter("MUSDB18", tmp_path, licence_acknowledged=True)
    assert adapter.licence
    with pytest.raises(GatedDatasetError):
        adapter.download()
    with pytest.raises(ManifestError):
        GatedDatasetAdapter("NotADataset", tmp_path, licence_acknowledged=True)


def test_download_refuses_unacknowledged_licence(tmp_path):
    paths = create_fixture(tmp_path / "data")
    payload = json.loads(paths["babyslakh_manifest"].read_text())
    payload["download"] = {"url": "file:///nonexistent", "sha256": "0" * 64}
    path = tmp_path / "download.json"
    path.write_text(json.dumps(payload))
    manifest = Manifest.load(path, root=paths["root"])
    with pytest.raises(LicenceNotAcknowledged):
        download_dataset(manifest, tmp_path / "cache")


def test_download_verifies_checksum_and_extracts(tmp_path):
    archive = tmp_path / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("audio/readme.txt", "fixture")
    digest = sha256_file(archive)
    payload = {
        "schema_version": 1,
        "dataset": {
            "name": "BabySlakh",
            "version": "test",
            "source_url": "local",
            "licence": "test-only",
        },
        "download": {"url": archive.as_uri(), "sha256": digest, "filename": "bundle.zip"},
        "tracks": [],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(payload))
    manifest = Manifest.load(manifest_path, root=tmp_path)
    extracted = download_dataset(manifest, tmp_path / "cache", acknowledge_licence=True)
    assert (extracted / "audio" / "readme.txt").read_text() == "fixture"

    payload["download"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(payload))
    manifest = Manifest.load(manifest_path, root=tmp_path)
    with pytest.raises(ChecksumMismatch):
        download_dataset(manifest, tmp_path / "cache2", acknowledge_licence=True)


def test_verify_checksum_accepts_prefixed_value(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"abc")
    verify_checksum(path, f"sha256:{sha256_file(path)}")
    with pytest.raises(ManifestError):
        verify_checksum(path, "md5:abcd")
