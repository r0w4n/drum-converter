"""Unit tests for scripts/lint_research_records.py (stdlib unittest only)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import lint_research_records as linter  # noqa: E402


GOOD_RECORD = """# Experiment: synthetic linter fixture

- **Status:** complete
- **Owner / issue:** #55
- **Date:** 2026-12-14

## Hypothesis

A measurable statement that can be falsified by the recorded metrics.

## Baseline

Reference system version 1.0 with no prior benchmark metrics in this repository.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | none used | n/a | n/a | n/a |
| Transcription model | none used | n/a | n/a | n/a |

## Parameters

All defaults were left unchanged; the seed is fixed at 0.

## Execution environment

- Code commit: abc1234
- Exact command(s): `python3 scripts/example.py --seed 0`

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| F1 | harmonic mean of precision and recall | 0.50 | 0.60 | +0.10 |

## Regressions

None observed after checking each guard metric.

## Results

Measured F1 0.60 on the synthetic fixture.

## Limitations

A single synthetic run does not generalise to real recordings.

## Adoption recommendation

Repeat with a real dataset before adopting.
"""

MISSING_FIELDS_RECORD = """# Experiment: incomplete

- **Status:** complete

## Hypothesis

Something might work.
"""

LEGACY_RECORD = """# Experiment: old record

- **Status:** complete
- **Owner / issue:** #13
- **Date:** 2026-12-13

## Hypothesis

An older record that predates the template.
"""

# Frozen at the enforcement cut-off.  This duplicates the allowlist keys on
# purpose: adding a record to LEGACY_RECORDS must also be a deliberate edit
# here, so the allowlist cannot grow silently.
FROZEN_LEGACY_ALLOWLIST = frozenset(
    {
        "2026-12-13-adtof-transcription-onnx-feasibility.md",
        "2026-12-13-demucs-onnx-browser-feasibility.md",
        "2026-12-13-demucs-onnx-export-rewrite.md",
        "2026-12-13-drum-benchmark-framework.md",
        "2026-12-13-drum-dataset-survey.md",
        "2026-12-14-adtof-browser-latency-memory.md",
        "2026-12-14-babyslakh-separation-transcription-baseline.md",
        "2026-12-14-benchmark-manifests-and-split-policy.md",
        "2026-12-14-demucs-browser-cost-reduction.md",
        "2026-12-14-ground-truth-taxonomy.md",
        "2026-12-14-mdb-drums-full-test-split-alignment-production.md",
        "2026-12-14-mdb-drums-regression-baseline.md",
        "2026-12-14-mdb-drums-separation-transcription-baseline.md",
        "2026-12-14-mixture-vs-stem-transcription-diagnosis.md",
        "2026-12-14-normalized-transcription-and-cymbal-loss-isolation.md",
        "2026-12-14-permissive-drum-transcription-alternative-omnizart.md",
        "2026-12-14-qa-protocol-guard-and-artifact-checker.md",
        "2026-12-14-separation-alternatives-browser-viability.md",
    }
)


def codes(findings):
    return [finding.code for finding in findings]


class LintResearchRecordsTests(unittest.TestCase):
    def test_good_record_has_no_findings(self):
        self.assertEqual(linter.lint_text(GOOD_RECORD), [])

    def test_missing_required_fields_fail(self):
        findings = linter.lint_text(MISSING_FIELDS_RECORD)
        found = codes(findings)
        self.assertIn("missing-section", found)
        self.assertIn("missing-exact-commands", found)
        self.assertTrue(all(item.severity == "error" for item in findings))
        self.assertEqual(linter.exit_code(findings), 1)

    def test_unreasoned_placeholder_fails(self):
        record = GOOD_RECORD.replace("- **Status:** complete", "- **Status:** TBD")
        findings = linter.lint_text(record)
        self.assertIn("placeholder", codes(findings))
        self.assertEqual(linter.exit_code(findings), 1)

    def test_reasoned_placeholder_is_allowed(self):
        record = GOOD_RECORD.replace(
            "- **Status:** complete",
            "- **Status:** TBD because the run is still queued",
        )
        self.assertNotIn("placeholder", codes(linter.lint_text(record)))

    def test_angle_template_placeholders_fail(self):
        link = GOOD_RECORD.replace("- **Owner / issue:** #55", "- **Owner / issue:** <link>")
        self.assertIn("placeholder", codes(linter.lint_text(link)))
        date = GOOD_RECORD.replace("- **Date:** 2026-12-14", "- **Date:** <date>")
        self.assertIn("placeholder", codes(linter.lint_text(date)))
        command = GOOD_RECORD.replace(
            "- Exact command(s): `python3 scripts/example.py --seed 0`",
            "- Exact command(s): <command>",
        )
        found = codes(linter.lint_text(command))
        self.assertIn("placeholder", found)
        self.assertIn("missing-exact-commands", found)

    def test_https_autolink_is_not_a_placeholder(self):
        record = GOOD_RECORD.replace(
            "- **Owner / issue:** #55",
            "- **Owner / issue:** <https://github.com/r0w4n/drum-converter/issues/55>",
        )
        self.assertNotIn("placeholder", codes(linter.lint_text(record)))

    def test_legacy_record_only_warns(self):
        findings = linter.lint_text(LEGACY_RECORD, legacy=True)
        self.assertTrue(findings)
        self.assertTrue(all(item.severity == "warning" for item in findings))
        self.assertEqual(linter.exit_code(findings), 0)
        self.assertEqual(linter.exit_code(findings, strict=True), 1)

    def test_legacy_allowlist_is_explicit(self):
        name = "2026-12-13-drum-dataset-survey.md"
        self.assertIn(name, linter.LEGACY_RECORDS)
        entry = linter.LEGACY_RECORDS[name]
        self.assertEqual(len(entry.sha256), 64)
        self.assertTrue(entry.reason.strip())
        text = (linter.DEFAULT_RECORDS_DIR / name).read_text(encoding="utf-8")
        self.assertTrue(linter.is_legacy_record(name, text))
        self.assertFalse(linter.is_legacy_record(name, text + "\nmodified\n"))

    def test_allowlist_entries_predate_cutoff_and_have_reasons(self):
        self.assertTrue(linter.LEGACY_RECORDS)
        for name, entry in linter.LEGACY_RECORDS.items():
            date = linter.record_date(name)
            self.assertIsNotNone(date, name)
            self.assertLess(date, linter.CUTOFF_DATE, name)
            self.assertEqual(len(entry.sha256), 64, name)
            self.assertTrue(entry.reason.strip(), name)

    def test_post_cutoff_record_cannot_be_allowlisted(self):
        name = f"{linter.CUTOFF_DATE}-new-record.md"
        text = "# Experiment: new record\n"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with mock.patch.dict(
            linter.LEGACY_RECORDS,
            {name: linter.LegacyRecord(digest, "test-only entry")},
        ):
            self.assertFalse(linter.is_legacy_record(name, text))
        self.assertEqual(linter.exit_code(linter.lint_text(text)), 1)

    def test_legacy_allowlist_is_frozen(self):
        self.assertEqual(set(linter.LEGACY_RECORDS), set(FROZEN_LEGACY_ALLOWLIST))

    def test_new_noncompliant_record_still_fails(self):
        record = GOOD_RECORD.replace(
            "- Exact command(s): `python3 scripts/example.py --seed 0`\n", ""
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{linter.CUTOFF_DATE}-new-noncompliant.md"
            path.write_text(record, encoding="utf-8")
            findings = linter.lint_file(path)
        self.assertIn("missing-exact-commands", codes(findings))
        self.assertEqual(linter.exit_code(findings), 1)

    def test_current_record_set_lints_cleanly(self):
        paths = sorted(linter.DEFAULT_RECORDS_DIR.glob("*.md"))
        self.assertTrue(paths)
        findings = []
        for path in paths:
            findings.extend(linter.lint_file(path))
        errors = [item for item in findings if item.severity == "error"]
        self.assertEqual(errors, [])
        self.assertEqual(linter.exit_code(findings), 0)

    def test_cli_current_record_set_exits_zero(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = linter.main([])
        output = stdout.getvalue() + stderr.getvalue()
        self.assertEqual(code, 0, output)
        self.assertNotIn("ERROR ", output)

    def test_modified_legacy_record_is_strict(self):
        name = "2026-12-13-drum-dataset-survey.md"
        text = (linter.DEFAULT_RECORDS_DIR / name).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_text(text + "\nmodified\n", encoding="utf-8")
            findings = linter.lint_file(path)
        self.assertTrue(any(item.severity == "error" for item in findings))
        self.assertEqual(linter.exit_code(findings), 1)

    def test_same_content_outside_allowlist_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "2026-12-20-new-record.md"
            path.write_text(LEGACY_RECORD, encoding="utf-8")
            findings = linter.lint_file(path)
        self.assertTrue(any(item.severity == "error" for item in findings))
        self.assertEqual(linter.exit_code(findings), 1)

    def test_empty_table_fails(self):
        record = GOOD_RECORD.replace(
            "| Metric | Definition | Baseline | Change | Delta |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| F1 | harmonic mean of precision and recall | 0.50 | 0.60 | +0.10 |",
            "| Metric | Definition | Baseline | Change | Delta |\n"
            "| --- | --- | --- | --- | --- |",
        )
        self.assertIn("empty-table", codes(linter.lint_text(record)))

    def test_fabricated_table_value_fails(self):
        record = GOOD_RECORD.replace(
            "| F1 | harmonic mean of precision and recall | 0.50 | 0.60 | +0.10 |",
            "| F1 | lorem ipsum | 0.50 | 0.60 | +0.10 |",
        )
        self.assertIn("fabricated-value", codes(linter.lint_text(record)))

    def test_named_model_without_version_fails(self):
        record = GOOD_RECORD.replace(
            "| Dataset | none used | n/a | n/a | n/a |",
            "| Dataset | MUSDB18 |  | CC BY-NC-SA | development |",
        )
        self.assertIn("missing-version", codes(linter.lint_text(record)))

    def test_cli_exit_code_contract(self):
        def run(argv):
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = linter.main(argv)
            return code, stdout.getvalue(), stderr.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "2026-12-20-good.md"
            good.write_text(GOOD_RECORD, encoding="utf-8")
            bad = Path(tmp) / "2026-12-20-bad.md"
            bad.write_text(MISSING_FIELDS_RECORD, encoding="utf-8")
            missing = Path(tmp) / "2026-12-20-missing.md"

            self.assertEqual(run([str(good)])[0], 0)
            self.assertEqual(run([str(bad)])[0], 1)
            self.assertEqual(run([str(missing)])[0], 2)


if __name__ == "__main__":
    unittest.main()
