"""Unit tests for ``scripts/check_qa_protocol_guard.py``.

Written with the standard library ``unittest`` so they run without the optional
pytest pin; pytest collects them too.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_qa_protocol_guard.py"
APPROVAL_FILE = "benchmark/qa-protocol-approval.json"

BASELINE = '{\n  "schema_version": 1,\n  "entries": {}\n}\n'
REGRESSION = (
    "DEFAULT_PRIMARY_TOLERANCE = 0.01\n"
    "DEFAULT_GUARD_TOLERANCE = 0.01\n"
    "METRIC_SPECS = {'macro_f1': MetricSpec('primary', 'maximize', DEFAULT_PRIMARY_TOLERANCE)}\n"
)
METRICS = "def macro_f1():\n    return 1.0\n"
SCHEMA = '{\n  "$schema": "https://json-schema.org/draft/2020-12/schema",\n  "type": "object"\n}\n'


class GuardTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name)
        self._write("benchmark/baselines/reference-fixture.json", BASELINE)
        self._write("benchmark/drum_bench/regression.py", REGRESSION)
        self._write("benchmark/drum_bench/metrics.py", METRICS)
        self._write("benchmark/schema/result.schema.json", SCHEMA)
        self._git("init", "-q")
        self._git("config", "user.email", "qa@example.invalid")
        self._git("config", "user.name", "QA Test")
        self._git("add", "-A")
        self._git("commit", "-q", "-m", "initial")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, relative: str, content: str) -> Path:
        path = self.repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def _git(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args], cwd=self.repo, capture_output=True, text=True, check=True
        )

    def _approve(self, relative: str, digest: str | None = None) -> None:
        content = (self.repo / relative).read_bytes()
        digest = digest or hashlib.sha256(content).hexdigest()
        payload = {
            "schema_version": 1,
            "approvals": [
                {
                    "path": relative,
                    "head_sha256": digest,
                    "reason": "Legitimate protocol update approved for this test.",
                    "approved_by": "maintainer",
                }
            ],
        }
        self._write(APPROVAL_FILE, json.dumps(payload, indent=2) + "\n")

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--repo", str(self.repo), *args],
            capture_output=True,
            text=True,
        )

    def test_no_changes_passes(self) -> None:
        completed = self._run("--working-tree")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("PASS (no protected changes)", completed.stdout)

    def test_unapproved_baseline_change_rejected(self) -> None:
        self._write("benchmark/baselines/reference-fixture.json", BASELINE.replace("{}", '{"k": 1}'))
        completed = self._run("--working-tree")
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertIn("[REJECTED] benchmark/baselines/reference-fixture.json", completed.stdout)
        self.assertIn("no approval for this path", completed.stdout)
        self.assertIn("FAILED", completed.stdout)

    def test_approved_baseline_change_accepted(self) -> None:
        self._write("benchmark/baselines/reference-fixture.json", BASELINE.replace("{}", '{"k": 1}'))
        self._approve("benchmark/baselines/reference-fixture.json")
        completed = self._run("--working-tree")
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("[APPROVED] benchmark/baselines/reference-fixture.json", completed.stdout)

    def test_stale_approval_is_rejected(self) -> None:
        original = hashlib.sha256((self.repo / "benchmark/baselines/reference-fixture.json").read_bytes())
        self._write("benchmark/baselines/reference-fixture.json", BASELINE.replace("{}", '{"k": 1}'))
        self._approve("benchmark/baselines/reference-fixture.json", digest=original.hexdigest())
        completed = self._run("--working-tree")
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertIn("stale or reused approval", completed.stdout)

    def test_unapproved_tolerance_change_rejected_and_shows_line(self) -> None:
        self._write(
            "benchmark/drum_bench/regression.py",
            REGRESSION.replace("DEFAULT_PRIMARY_TOLERANCE = 0.01", "DEFAULT_PRIMARY_TOLERANCE = 0.05"),
        )
        completed = self._run("--working-tree")
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertIn("[REJECTED] benchmark/drum_bench/regression.py", completed.stdout)
        self.assertIn("-DEFAULT_PRIMARY_TOLERANCE = 0.01", completed.stdout)
        self.assertIn("+DEFAULT_PRIMARY_TOLERANCE = 0.05", completed.stdout)
        self.assertIn("relaxed tolerance weakens the regression gate", completed.stdout)

    def test_approved_tolerance_change_accepted(self) -> None:
        self._write(
            "benchmark/drum_bench/regression.py",
            REGRESSION.replace("DEFAULT_PRIMARY_TOLERANCE = 0.01", "DEFAULT_PRIMARY_TOLERANCE = 0.02"),
        )
        self._approve("benchmark/drum_bench/regression.py")
        completed = self._run("--working-tree")
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("[APPROVED] benchmark/drum_bench/regression.py", completed.stdout)

    def test_metric_definition_and_schema_changes_are_protected(self) -> None:
        self._write("benchmark/drum_bench/metrics.py", METRICS + "\n# changed definition\n")
        self._write("benchmark/schema/result.schema.json", SCHEMA.replace("object", "array"))
        completed = self._run("--working-tree")
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertIn("[REJECTED] benchmark/drum_bench/metrics.py", completed.stdout)
        self.assertIn("[REJECTED] benchmark/schema/result.schema.json", completed.stdout)

    def test_malformed_approval_is_an_error(self) -> None:
        self._write("benchmark/baselines/reference-fixture.json", BASELINE.replace("{}", '{"k": 1}'))
        self._approve("benchmark/baselines/reference-fixture.json")
        payload = json.loads((self.repo / APPROVAL_FILE).read_text())
        payload["approvals"][0]["reason"] = "short"
        self._write(APPROVAL_FILE, json.dumps(payload))
        completed = self._run("--working-tree")
        self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
        self.assertIn("reason must explain the change", completed.stderr)

    def test_revision_range_detects_change(self) -> None:
        base = self._git("rev-parse", "HEAD").stdout.strip()
        self._write("benchmark/schema/result.schema.json", SCHEMA.replace("object", "array"))
        self._git("add", "-A")
        self._git("commit", "-q", "-m", "change schema")
        completed = self._run("--base", base, "--head", "HEAD")
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertIn("[REJECTED] benchmark/schema/result.schema.json", completed.stdout)


if __name__ == "__main__":
    unittest.main()
