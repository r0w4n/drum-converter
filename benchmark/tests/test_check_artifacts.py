"""Unit tests for ``benchmark/scripts/check_artifacts.py``.

Written with the standard library ``unittest`` so they run without the optional
pytest pin; pytest collects them too.
"""

from __future__ import annotations

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_artifacts.py"


def load_module():
    spec = importlib.util.spec_from_file_location("check_artifacts", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


check_artifacts = load_module()


def valid_result() -> dict:
    return {
        "schema_version": 1,
        "git_sha": "abc123",
        "generated_at": "2026-12-14T00:00:00+00:00",
        "environment": {"python": "3.14"},
        "dataset": {"name": "BabySlakh"},
        "models": {"transcription": "reference-spectral-flux"},
        "split": "development",
        "metrics": {"macro_f1": 0.5},
        "timings": {"separation": 0.01},
        "limitations": ["plumbing only"],
    }


class ArtifactCheckerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.schema = check_artifacts.load_json(check_artifacts.DEFAULT_SCHEMA)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, name: str, payload) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(payload, str):
            path.write_text(payload)
        else:
            path.write_text(json.dumps(payload))
        return path

    def test_valid_baseline_accepted(self) -> None:
        payload = {
            "schema_version": 1,
            "entries": {
                "model=m|dataset=d|split=development": {
                    "metrics": {"macro_f1": 0.5, "nested": {"f1": 1.0}},
                    "note": "plumbing",
                }
            },
        }
        self.assertEqual(check_artifacts.validate_baseline(payload), [])

    def test_baseline_missing_entries_rejected(self) -> None:
        errors = check_artifacts.validate_baseline({"schema_version": 1})
        self.assertTrue(any("entries" in error for error in errors))

    def test_baseline_non_numeric_metric_rejected(self) -> None:
        payload = {"schema_version": 1, "entries": {"k": {"metrics": {"macro_f1": "high"}}}}
        errors = check_artifacts.validate_baseline(payload)
        self.assertTrue(any("expected a number" in error for error in errors))

    def test_non_finite_number_rejected(self) -> None:
        path = self._write("baseline.json", '{"schema_version": 1, "entries": {"k": {"metrics": {"x": NaN}}}}')
        with self.assertRaises(check_artifacts.ArtifactError) as caught:
            check_artifacts.load_json(path)
        self.assertIn("non-finite", str(caught.exception))

    def test_duplicate_keys_rejected(self) -> None:
        path = self._write("dup.json", '{"schema_version": 1, "schema_version": 1}')
        with self.assertRaises(check_artifacts.ArtifactError) as caught:
            check_artifacts.load_json(path)
        self.assertIn("duplicate", str(caught.exception))

    def test_valid_result_record_accepted(self) -> None:
        self.assertEqual(check_artifacts.validate_record(valid_result(), self.schema), [])

    def test_result_missing_required_key_rejected(self) -> None:
        payload = valid_result()
        del payload["metrics"]
        errors = check_artifacts.validate_record(payload, self.schema)
        self.assertTrue(any("metrics" in error and "missing" in error for error in errors))

    def test_result_invalid_split_enum_rejected(self) -> None:
        payload = valid_result()
        payload["split"] = "training"
        errors = check_artifacts.validate_record(payload, self.schema)
        self.assertTrue(any("split" in error for error in errors))

    def test_result_wrong_schema_version_rejected(self) -> None:
        payload = valid_result()
        payload["schema_version"] = 99
        errors = check_artifacts.validate_record(payload, self.schema)
        self.assertTrue(any("schema_version" in error for error in errors))

    def test_result_wrong_type_rejected(self) -> None:
        payload = valid_result()
        payload["limitations"] = "none"
        errors = check_artifacts.validate_record(payload, self.schema)
        self.assertTrue(any("limitations" in error for error in errors))

    def test_compact_record_without_schema_version_accepted(self) -> None:
        self.assertEqual(check_artifacts.validate_record({"description": "summary"}, self.schema), [])

    def test_unsupported_schema_keyword_fails_loudly(self) -> None:
        with self.assertRaises(check_artifacts.ArtifactError):
            check_artifacts.validate_schema({}, {"oneOf": []})

    def test_committed_artifacts_are_valid(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            exit_code = check_artifacts.main([])
        self.assertEqual(exit_code, 0, stdout.getvalue())
        self.assertIn("PASS", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
