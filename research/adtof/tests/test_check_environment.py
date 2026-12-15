#!/usr/bin/env python3
"""Focused tests for check_environment.py (no downloads, no TensorFlow import)."""
import contextlib
import io
import sys
import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import check_environment  # noqa: E402


def run_main(cache, *extra):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = check_environment.main(["--cache", str(cache), *extra])
    return code, out.getvalue()


def only_installed(installed):
    """metadata.version stand-in: return pins for `installed`, else raise."""
    def version(name):
        if name in installed:
            return installed[name]
        raise metadata.PackageNotFoundError(name)
    return version


class CheckEnvironmentTest(unittest.TestCase):
    def test_absent_cache_skips_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(check_environment.metadata, "version",
                                  side_effect=metadata.PackageNotFoundError):
            code, out = run_main(tmp)
        self.assertEqual(code, 0)
        self.assertIn("SKIP ADTOF cache absent", out)

    def test_absent_cache_with_require_fails(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(check_environment.metadata, "version",
                                  side_effect=metadata.PackageNotFoundError):
            code, out = run_main(tmp, "--require")
        self.assertEqual(code, 1)
        self.assertIn("SKIP ADTOF cache absent", out)

    def test_checkpoint_checksum_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(check_environment.metadata, "version",
                                  side_effect=metadata.PackageNotFoundError):
            models = Path(tmp) / "ADTOF" / "adtof" / "models"
            models.mkdir(parents=True)
            for name in check_environment.CHECKPOINT:
                (models / name).write_bytes(b"not the pinned checkpoint")
            code, out = run_main(tmp)
        self.assertEqual(code, 1)
        self.assertIn("FAIL checkpoint", out)

    def test_locked_version_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(check_environment.metadata, "version", return_value="0.0.0"):
            code, out = run_main(tmp)
        self.assertEqual(code, 1)
        self.assertIn("FAIL tensorflow 0.0.0", out)

    def test_partial_install_skips_missing_without_require(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(check_environment.metadata, "version",
                                  side_effect=only_installed({"numpy": "2.5.5"})):
            code, out = run_main(tmp)
        self.assertEqual(code, 0)
        self.assertIn("PASS numpy 2.5.5", out)
        self.assertIn("SKIP tensorflow (not installed)", out)

    def test_partial_install_fails_with_require(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(check_environment.metadata, "version",
                                  side_effect=only_installed({"numpy": "2.5.5"})):
            code, out = run_main(tmp, "--require")
        self.assertEqual(code, 1)
        self.assertIn("FAIL missing package tensorflow", out)


if __name__ == "__main__":
    unittest.main()
