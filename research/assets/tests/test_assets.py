"""Focused tests for the research asset manifest and CLI.

Everything runs offline: the fake payload is a committed text fixture and the
"remote" URL is a ``file://`` URI.  Tests write only under a temporary
directory and never touch the real cache.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "fake-asset.bin"
FAKE_BYTES = FIXTURE.read_bytes()
FAKE_SHA256 = hashlib.sha256(FAKE_BYTES).hexdigest()
FAKE_SIZE = len(FAKE_BYTES)
REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_MANIFEST = REPO_ROOT / "research" / "assets" / "assets.json"

REQUIRED_ASSETS = {
    "babyslakh-16k",
    "groove-midi-only",
    "groove-audio",
    "mdb-drums-archive",
    "adtof-source",
    "adtof-checkpoint-data",
    "adtof-checkpoint-index",
    "demucs-htdemucs",
    "openunmix-umxhq-drums",
    "openunmix-umxhq-bass",
    "openunmix-umxhq-other",
    "openunmix-umxhq-vocals",
}


class AssetsTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.cache = self.tmp / "cache"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def entry(self, **overrides: object) -> dict:
        entry = {
            "name": "fake-asset",
            "description": "Tiny local fixture used by the asset tests.",
            "kind": "file",
            "url": FIXTURE.as_uri(),
            "filename": "fake-asset.bin",
            "access": "direct",
            "licence": "CC0-1.0",
            "licence_url": "https://creativecommons.org/publicdomain/zero/1.0/",
            "size_bytes": FAKE_SIZE,
            "sha256": FAKE_SHA256,
            "intended_consumers": ["tests"],
            "source_evidence": "research/assets/tests/fixtures/fake-asset.bin",
        }
        entry.update(overrides)
        return entry

    def write_manifest(self, entries: list[dict]) -> Path:
        path = self.tmp / "manifest.json"
        path.write_text(json.dumps({"schema_version": 1, "assets": entries}), encoding="utf-8")
        return path

    def run_cli(self, manifest: Path, *args: str) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = assets.main(
                ["--manifest", str(manifest), "--cache-dir", str(self.cache), *args]
            )
        return code, stdout.getvalue(), stderr.getvalue()

    def cached(self, name: str = "fake-asset", filename: str = "fake-asset.bin") -> Path:
        return self.cache / name / filename


class RealManifestTests(AssetsTestCase):
    def test_real_manifest_covers_the_required_assets(self) -> None:
        manifest = assets.load_manifest(REAL_MANIFEST)
        names = {asset.name for asset in manifest.assets}
        self.assertTrue(REQUIRED_ASSETS <= names, REQUIRED_ASSETS - names)
        by_name = manifest.by_name()
        self.assertEqual(by_name["mdb-drums-archive"].access, "acknowledgement")
        self.assertIsNone(by_name["groove-audio"].sha256)
        self.assertIsNotNone(by_name["groove-audio"].subset_strategy)
        self.assertEqual(by_name["openunmix-umxhq-drums"].size_bytes, 35637796)
        for asset in manifest.assets:
            self.assertTrue(asset.intended_consumers, asset.name)
            self.assertTrue(asset.source_evidence, asset.name)

    def test_real_manifest_lists_and_reports(self) -> None:
        code, out, err = self.run_cli(REAL_MANIFEST, "list", "--json")
        self.assertEqual(code, 0, err)
        listed = json.loads(out)["assets"]
        self.assertTrue(REQUIRED_ASSETS <= {item["name"] for item in listed})
        code, out, err = self.run_cli(REAL_MANIFEST, "doctor")
        self.assertEqual(code, 0, err)
        self.assertIn("manifest:", out)


class ManifestSchemaTests(AssetsTestCase):
    def assert_invalid(self, entries: list[dict]) -> None:
        with self.assertRaises(assets.AssetError):
            assets.load_manifest(self.write_manifest(entries))

    def test_missing_required_field_is_rejected(self) -> None:
        entry = self.entry()
        del entry["sha256"]
        self.assert_invalid([entry])

    def test_duplicate_names_are_rejected(self) -> None:
        self.assert_invalid([self.entry(), self.entry()])

    def test_bad_access_method_is_rejected(self) -> None:
        self.assert_invalid([self.entry(access="public")])

    def test_bad_checksum_is_rejected(self) -> None:
        self.assert_invalid([self.entry(sha256="not-a-checksum")])

    def test_bad_size_is_rejected(self) -> None:
        self.assert_invalid([self.entry(size_bytes=0)])

    def test_empty_consumers_are_rejected(self) -> None:
        self.assert_invalid([self.entry(intended_consumers=[])])

    def test_unsupported_schema_version_is_rejected(self) -> None:
        path = self.tmp / "manifest.json"
        path.write_text(json.dumps({"schema_version": 2, "assets": [self.entry()]}))
        with self.assertRaises(assets.AssetError):
            assets.load_manifest(path)


class FetchTests(AssetsTestCase):
    def test_no_network_fetch_from_a_local_fake_asset(self) -> None:
        manifest = self.write_manifest([self.entry()])
        code, out, err = self.run_cli(manifest, "fetch", "fake-asset")
        self.assertEqual(code, 0, err)
        self.assertIn("fetched fake-asset", out)
        self.assertEqual(self.cached().read_bytes(), FAKE_BYTES)
        self.assertEqual(assets.sha256_file(self.cached()), FAKE_SHA256)

    def test_verified_cache_entry_is_reused(self) -> None:
        source = self.tmp / "source.bin"
        source.write_bytes(FAKE_BYTES)
        manifest = self.write_manifest([self.entry(url=source.as_uri())])
        code, _, err = self.run_cli(manifest, "fetch", "fake-asset")
        self.assertEqual(code, 0, err)
        source.unlink()  # a reuse must not touch the source at all
        code, out, err = self.run_cli(manifest, "fetch", "fake-asset")
        self.assertEqual(code, 0, err)
        self.assertIn("reused fake-asset", out)
        self.assertEqual(self.cached().read_bytes(), FAKE_BYTES)

    def test_checksum_mismatch_is_refused_without_exposing_the_file(self) -> None:
        manifest = self.write_manifest([self.entry(sha256="0" * 64)])
        code, _, err = self.run_cli(manifest, "fetch", "fake-asset")
        self.assertEqual(code, 1)
        self.assertIn("SHA-256 mismatch", err)
        self.assertFalse(self.cached().exists())
        self.assertEqual(list(self.cached().parent.glob("*.part")), [])

    def test_size_mismatch_is_refused(self) -> None:
        manifest = self.write_manifest([self.entry(size_bytes=FAKE_SIZE + 1)])
        code, _, err = self.run_cli(manifest, "fetch", "fake-asset")
        self.assertEqual(code, 1)
        self.assertIn("size", err)
        self.assertFalse(self.cached().exists())

    def test_invalid_cache_entry_needs_force(self) -> None:
        manifest = self.write_manifest([self.entry()])
        self.assertEqual(self.run_cli(manifest, "fetch", "fake-asset")[0], 0)
        self.cached().write_bytes(b"corrupted")
        code, _, err = self.run_cli(manifest, "fetch", "fake-asset")
        self.assertEqual(code, 1)
        self.assertIn("invalid", err)
        code, _, err = self.run_cli(manifest, "fetch", "fake-asset", "--force")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.cached().read_bytes(), FAKE_BYTES)

    def test_asset_without_a_pinned_checksum_is_refused(self) -> None:
        manifest = self.write_manifest([self.entry(sha256=None)])
        code, _, err = self.run_cli(manifest, "fetch", "fake-asset")
        self.assertEqual(code, 1)
        self.assertIn("no pinned SHA-256", err)
        self.assertFalse(self.cached().exists())

    def test_unknown_name_is_reported(self) -> None:
        manifest = self.write_manifest([self.entry()])
        code, _, err = self.run_cli(manifest, "fetch", "does-not-exist")
        self.assertEqual(code, 1)
        self.assertIn("unknown asset", err)


class AccessTests(AssetsTestCase):
    def test_gated_asset_requires_acknowledgement_and_a_local_path(self) -> None:
        manifest = self.write_manifest([self.entry(access="acknowledgement")])
        code, _, err = self.run_cli(manifest, "fetch", "fake-asset")
        self.assertEqual(code, 1)
        self.assertIn("--acknowledge-licence", err)
        code, _, err = self.run_cli(manifest, "fetch", "fake-asset", "--acknowledge-licence")
        self.assertEqual(code, 1)
        self.assertIn("--from-local", err)
        self.assertFalse(self.cached().exists())

        code, out, err = self.run_cli(
            manifest,
            "fetch",
            "fake-asset",
            "--acknowledge-licence",
            "--from-local",
            str(FIXTURE),
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(self.cached().read_bytes(), FAKE_BYTES)
        self.assertIn("fetched fake-asset", out)

    def test_local_only_asset_requires_a_local_path(self) -> None:
        manifest = self.write_manifest([self.entry(access="local-only")])
        code, _, err = self.run_cli(manifest, "fetch", "fake-asset")
        self.assertEqual(code, 1)
        self.assertIn("--from-local", err)
        code, _, err = self.run_cli(
            manifest, "fetch", "fake-asset", "--from-local", str(FIXTURE)
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(self.cached().read_bytes(), FAKE_BYTES)


class VerifyTests(AssetsTestCase):
    def test_verify_reports_ok_missing_and_invalid(self) -> None:
        manifest = self.write_manifest([self.entry()])
        code, out, _ = self.run_cli(manifest, "verify", "fake-asset")
        self.assertEqual(code, 1)  # explicitly named but missing
        self.assertIn("missing", out)

        self.assertEqual(self.run_cli(manifest, "fetch", "fake-asset")[0], 0)
        code, out, _ = self.run_cli(manifest, "verify", "fake-asset")
        self.assertEqual(code, 0)
        self.assertIn("ok", out)

        self.cached().write_bytes(b"corrupted")
        code, out, _ = self.run_cli(manifest, "verify", "fake-asset")
        self.assertEqual(code, 1)
        self.assertIn("invalid", out)

    def test_verify_without_names_tolerates_uncached_assets(self) -> None:
        manifest = self.write_manifest([self.entry()])
        code, out, _ = self.run_cli(manifest, "verify")
        self.assertEqual(code, 0)
        self.assertIn("missing", out)


if __name__ == "__main__":
    unittest.main()
