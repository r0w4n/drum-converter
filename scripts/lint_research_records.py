#!/usr/bin/env python3
"""Lint research records for reproducibility.

The experiment template (``docs/research/experiment-template.md``) defines the
fields a record needs before it counts as reproducible evidence.  This linter
checks those fields, rejects unreasoned placeholders and empty tables, and
distinguishes legacy records from records created or changed after the
enforcement cut-off.

Legacy records are warn-only, but only while their pinned content hash still
matches. New records and edited legacy records fail closed. ``--strict`` turns
legacy warnings into failures.

Legacy policy
-------------
The allowlist is frozen at the enforcement cut-off (``CUTOFF_DATE``). It is a
finite, explicit list of historical records, each pinned by content hash and a
written reason. A record dated on or after the cut-off is never legacy, even if
an entry is added by mistake, so every new record must satisfy the strict
template. Adding an allowlist entry is a deliberate policy change: update both
``LEGACY_RECORDS`` and the frozen-set test in
``scripts/tests/test_lint_research_records.py``. Do not rewrite a historical
record just to silence a warning; migrate it only when the evidence is
preserved, otherwise leave it allowlisted with its reason.

Exit-code contract
------------------
0   No errors.  Warnings are allowed unless ``--strict`` is set.
1   One or more errors, or warnings under ``--strict``.
2   Usage or configuration error: missing/unreadable record, no records, or a
    failing ``--cutoff-ref`` git lookup.

Usage
-----
``python3 scripts/lint_research_records.py``
    Lint every record under ``docs/research/records/``.
``python3 scripts/lint_research_records.py --strict``
    Also fail on legacy warnings.
``python3 scripts/lint_research_records.py --cutoff-ref origin/main``
    Additionally treat allowlisted records that differ from the given git ref
    as strict (used by CI wiring to catch modified legacy records).

CI wiring (owner)
-----------------
The owner-wired job should run from the repository root with the pull request
base ref::

    python3 scripts/lint_research_records.py --cutoff-ref origin/main

Expected exit code is ``0`` on success, ``1`` for a record error (including a
modified allowlisted record) and ``2`` for a usage or configuration error.

The focused record-set check, including the frozen-allowlist and
new-record-still-fails tests, is::

    python3 -m unittest discover -s scripts/tests -p 'test_lint_research_records.py'

Expected exit code is ``0``; any failing test exits ``1``.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RECORDS_DIR = REPO_ROOT / "docs" / "research" / "records"

# Enforcement cut-off.  Only records dated before this can ever be legacy;
# everything else is strict (fail closed).  The date check is a second gate on
# top of the allowlist so the allowlist cannot silently absorb a future record.
CUTOFF_DATE = "2026-12-15"

# Filenames start with an ISO date, which is the only date the cut-off trusts.
RECORD_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-")


@dataclass(frozen=True)
class LegacyRecord:
    """A frozen historical record: pinned content plus why it is exempt."""

    sha256: str
    reason: str


# Explicit allowlist of records that predate the linter, pinned by exact file
# name, SHA-256 of their historical content and a written reason.  The list is
# frozen as of CUTOFF_DATE.  Do not add new files here: an allowlist entry is a
# promise that the record is historical evidence, not a way to silence a new
# record.  Editing a listed record changes
# its hash and makes it strict, which is the intended fail-closed behaviour.
# A record dated on or after CUTOFF_DATE is never legacy, even if listed.
# --cutoff-ref additionally catches modified legacy records from git history
# when a ref is supplied.
LEGACY_RECORDS = {
    "2026-12-13-adtof-transcription-onnx-feasibility.md": LegacyRecord(
        "2608da57807574277959e21e5a5c963429005d0b5414d1477f54ac947150d689",
        "Pre-linter ADTOF feasibility evidence (#55); kept verbatim.",
    ),
    "2026-12-13-demucs-onnx-browser-feasibility.md": LegacyRecord(
        "2e35dfa99e592278ec690d5b0ef5787807a37d036af11fd7d87a1a4e9a40cdee",
        "Pre-linter Demucs feasibility evidence (#55); kept verbatim.",
    ),
    "2026-12-13-demucs-onnx-export-rewrite.md": LegacyRecord(
        "e43d47460014cbdfea560b5bed8706b212980a0af29fda94dd9454e283fa93c3",
        "Pre-linter ONNX export evidence (#55); kept verbatim.",
    ),
    "2026-12-13-drum-benchmark-framework.md": LegacyRecord(
        "3ecb3e638dc8aceb0ff8333b3e27a779409f8553a886488715250628099bc06e",
        "Pre-linter benchmark framework design (#55); kept verbatim.",
    ),
    "2026-12-13-drum-dataset-survey.md": LegacyRecord(
        "1c120d58de97ca23d37660c11a4076825f09bc6c3b973fd9b1b0ffaf216aebb7",
        "Pre-linter dataset survey (#55); kept verbatim.",
    ),
    "2026-12-14-adtof-browser-latency-memory.md": LegacyRecord(
        "66c163fab19915e505cf372a135f729e5aac5bbd8a749348b768ba8a95c42524",
        "Pre-linter browser latency and memory evidence (#55); kept verbatim.",
    ),
    "2026-12-14-babyslakh-separation-transcription-baseline.md": LegacyRecord(
        "12a98ec963c697ea2e04710899819c91b3af2c8cc76044ad5378f89d92f474e0",
        "Pre-linter BabySlakh baseline evidence (#55); kept verbatim.",
    ),
    "2026-12-14-benchmark-manifests-and-split-policy.md": LegacyRecord(
        "868ae9e883d1f45973a99936f07fb0bc155772634f72ead7afec6646fdd6e72b",
        "Pre-linter manifest and split policy evidence (#55); kept verbatim.",
    ),
    "2026-12-14-demucs-browser-cost-reduction.md": LegacyRecord(
        "7f4e203bb20092df93b7fb3740f6abb0370237fcf8ed82a4b351cffdb3165f84",
        "Pre-linter browser cost evidence (#55); kept verbatim.",
    ),
    "2026-12-14-ground-truth-taxonomy.md": LegacyRecord(
        "c86c0747e6451716b865df0746e0db7a2404db8cee250b561be13596f6099a09",
        "Pre-linter ground-truth taxonomy (#55); kept verbatim.",
    ),
    "2026-12-14-mdb-drums-full-test-split-alignment-production.md": LegacyRecord(
        "b66846b8dadf381b016518f1501e0f8f5b2cdf34005872e77381461f78dd1618",
        "Pre-linter MDB Drums evidence with a published erratum (#55); kept verbatim.",
    ),
    "2026-12-14-mdb-drums-regression-baseline.md": LegacyRecord(
        "62931f6d98fddd4bf0111445398f00c5c0d0585c86d3916f6e2400ab93c7eabe",
        "Merged after the #55 allowlist was pinned; MDB regression evidence is kept verbatim rather than rewritten.",
    ),
    "2026-12-14-mdb-drums-separation-transcription-baseline.md": LegacyRecord(
        "74b9ec42ea77acc49b83e96c750576442b83aa871bffc87c3bb00167bbbe990a",
        "Pre-linter MDB Drums baseline evidence (#55); kept verbatim.",
    ),
    "2026-12-14-mixture-vs-stem-transcription-diagnosis.md": LegacyRecord(
        "4e4fe1beb574dc46e4e0ea00a50f4ad847d7559cf998ca5e485a63b4331b2902",
        "Pre-linter mixture versus stem diagnosis (#55); kept verbatim.",
    ),
    "2026-12-14-normalized-transcription-and-cymbal-loss-isolation.md": LegacyRecord(
        "0ee9079e1502989610eef89302ed33475f8f5c81cba8629ecf4b80efc97a4ad7",
        "Pre-linter normalization and cymbal-loss isolation study (#55); kept verbatim.",
    ),
    "2026-12-14-permissive-drum-transcription-alternative-omnizart.md": LegacyRecord(
        "0b68fd6eb6e88b28b203c3fbb7564bbf9f3522b837e0610e9b2a549994d03d0c",
        "Pre-linter Omnizart alternative survey (#55); kept verbatim.",
    ),
    "2026-12-14-qa-protocol-guard-and-artifact-checker.md": LegacyRecord(
        "0630c44055dd4494f3f8a694feebabef8f4e73680baf221499152837f92445ab",
        "Merged after the #55 allowlist was pinned; QA guard and artifact-checker evidence is kept verbatim rather than rewritten.",
    ),
    "2026-12-14-separation-alternatives-browser-viability.md": LegacyRecord(
        "6d20a9cd08bc8d656e255212754d7d808034e7213e99acd1b4b527d5c1433e48",
        "Pre-linter separation alternatives survey (#55); kept verbatim.",
    ),
}

# Required metadata fields.  Each entry is (canonical name, accepted aliases).
REQUIRED_METADATA: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Status", ("status",)),
    ("Owner / issue", ("owner / issue", "owner/issue", "owner")),
    ("Date", ("date",)),
)

# Required sections.  Aliases cover equivalent headings used by older records
# and the template's "Baseline" / "Adoption recommendation" wording.
REQUIRED_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Hypothesis", ("hypothesis",)),
    ("Baseline", ("baseline", "baseline definition", "reference baseline", "reference")),
    (
        "Dataset and model versions",
        ("dataset and model versions", "datasets and pinned payloads"),
    ),
    ("Parameters", ("parameters",)),
    ("Execution environment", ("execution environment",)),
    ("Metrics", ("metrics",)),
    ("Regressions", ("regressions",)),
    ("Results", ("results",)),
    ("Limitations", ("limitations",)),
    ("Adoption recommendation", ("adoption recommendation", "recommendation")),
)

HEADING_RE = re.compile(r"^##\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```+|~~~+)")
BULLET_RE = re.compile(r"^\s*[-*]\s+(.*)$")
FIELD_RE = re.compile(r"^(?:\*\*)?([^:]+?)(?:\*\*)?\s*:\s*(.*)$")

WORD_PLACEHOLDER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(TBD|TODO|FIXME|TKTK|XXX+)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
ANGLE_RE = re.compile(r"<([^<>\n]{1,80})>")
ELLIPSIS_RE = re.compile(r"(?<![.\w])\.\.\.(?![.\w])")

REASON_MARKERS = (
    "because",
    "reason",
    "due to",
    "blocked",
    "pending",
    "awaiting",
    "unavailable",
    "not applicable",
    "n/a",
    "why",
)

# Whole-cell values that are obviously invented.  Deliberately conservative:
# the linter is not a truth oracle and must not reject real measurements.
FABRICATION_CELLS = frozenset(
    {
        "lorem ipsum",
        "fake",
        "dummy",
        "placeholder",
        "example",
        "fabricated",
        "made up",
        "123.456",
        "0.1234",
        "99.99%",
    }
)
FABRICATION_TEXT_RE = re.compile(r"(?i)\blorem ipsum\b")

TABLE_SEPARATOR_RE = re.compile(r"^:?-{3,}:?$")


@dataclass(frozen=True)
class Finding:
    severity: str  # "error" or "warning"
    code: str
    message: str
    line: int | None = None


@dataclass
class Section:
    title: str
    normalized: str
    line: int
    body: list[str] = field(default_factory=list)


@dataclass
class Record:
    lines: list[str]
    fields: dict[str, tuple[str, int]]
    sections: list[Section]
    fenced_lines: set[int]


def normalize_heading(title: str) -> str:
    title = title.strip().lower()
    title = re.sub(r"[`*_]", "", title)
    title = re.sub(r"\s+", " ", title)
    return title.strip(" .:;-")


def parse_record(text: str) -> Record:
    lines = text.splitlines()
    fields: dict[str, tuple[str, int]] = {}
    sections: list[Section] = []
    fenced_lines: set[int] = set()
    in_fence = False
    current: Section | None = None

    for number, line in enumerate(lines, start=1):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            fenced_lines.add(number)
            if current is not None:
                current.body.append(line)
            continue

        if in_fence:
            fenced_lines.add(number)
            if current is not None:
                current.body.append(line)
            continue

        heading = HEADING_RE.match(line)
        if heading:
            current = Section(
                title=heading.group(1).strip(),
                normalized=normalize_heading(heading.group(1)),
                line=number,
            )
            sections.append(current)
            continue

        bullet = BULLET_RE.match(line)
        if bullet:
            field_match = FIELD_RE.match(bullet.group(1).strip())
            if field_match:
                key = field_match.group(1).strip().strip("*_ ").lower()
                value = field_match.group(2).strip()
                fields.setdefault(key, (value, number))

        if current is not None:
            current.body.append(line)

    return Record(lines=lines, fields=fields, sections=sections, fenced_lines=fenced_lines)


def section_text(section: Section) -> str:
    return "\n".join(section.body).strip()


def find_section(record: Record, aliases: Sequence[str]) -> Section | None:
    accepted = {normalize_heading(alias) for alias in aliases}
    for section in record.sections:
        if section.normalized in accepted:
            return section
    return None


def find_field(record: Record, aliases: Sequence[str]) -> tuple[str, int] | None:
    for alias in aliases:
        if alias in record.fields:
            return record.fields[alias]
    return None


def split_row(line: str) -> list[str]:
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [cell.strip() for cell in row.split("|")]


def is_table_row(line: str) -> bool:
    return line.strip().startswith("|") and "|" in line.strip()[1:]


def is_separator_row(line: str) -> bool:
    if not is_table_row(line):
        return False
    cells = split_row(line)
    return bool(cells) and all(TABLE_SEPARATOR_RE.match(cell.replace(" ", "")) for cell in cells)


def iter_tables(
    record: Record,
) -> Iterable[tuple[int, list[str], list[list[str]]]]:
    """Yield (separator line number, header cells, data rows)."""
    lines = record.lines
    index = 0
    while index + 1 < len(lines):
        number = index + 1
        if (
            number not in record.fenced_lines
            and is_table_row(lines[index])
            and is_separator_row(lines[index + 1])
        ):
            header = split_row(lines[index])
            rows: list[list[str]] = []
            cursor = index + 2
            while cursor < len(lines):
                if (cursor + 1) in record.fenced_lines:
                    break
                if not is_table_row(lines[cursor]) or is_separator_row(lines[cursor]):
                    break
                rows.append(split_row(lines[cursor]))
                cursor += 1
            yield number + 1, header, rows
            index = cursor
            continue
        index += 1


def is_angle_placeholder(value: str) -> bool:
    match = ANGLE_RE.fullmatch(value.strip())
    if not match:
        return False
    inner = match.group(1).strip()
    if inner.startswith(("http://", "https://", "mailto:")) or "://" in inner:
        return False
    # HTML-ish tags without whitespace are normally real tags, not template
    # placeholders.  The template's own single-word tokens (``<link>``,
    # ``<date>``, ``<command>``, ...) are the exception and must be flagged.
    if re.fullmatch(r"/?[a-zA-Z][a-zA-Z0-9-]*", inner):
        return inner.lower() in {
            "link",
            "title",
            "name",
            "value",
            "path",
            "commit",
            "date",
            "reason",
            "metric",
            "command",
        }
    return True


def is_placeholder_value(value: str) -> bool:
    stripped = value.strip().strip("`*_ ")
    if not stripped:
        return True
    if re.fullmatch(r"(?i)(n/?a|none|\.\.\.)", stripped):
        return True
    if WORD_PLACEHOLDER_RE.fullmatch(stripped):
        return True
    return is_angle_placeholder(stripped)


def placeholder_matches(line: str, in_fence: bool) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in WORD_PLACEHOLDER_RE.finditer(line):
        spans.append((match.start(), match.end()))
    for match in ELLIPSIS_RE.finditer(line):
        spans.append((match.start(), match.end()))
    if not in_fence:
        for match in ANGLE_RE.finditer(line):
            if is_angle_placeholder(match.group(0)):
                spans.append((match.start(), match.end()))
    return spans


def placeholder_is_reasoned(line: str, start: int, end: int) -> bool:
    tail = line[end:]
    if "|" in line:
        tail = tail.split("|", 1)[0]
    tail = tail.strip().lstrip(" :;,-–—()[]")
    if not tail:
        return False
    lowered = tail.lower()
    if any(marker in lowered for marker in REASON_MARKERS):
        return True
    return len(tail.split()) >= 4


def has_exact_commands(record: Record) -> bool:
    for key, (value, _line) in record.fields.items():
        if key.startswith("exact command") and not is_placeholder_value(value):
            return True
    for section in record.sections:
        if section.normalized in {"exact commands", "commands"}:
            text = section_text(section)
            if text and not all(is_placeholder_value(part) for part in text.split()):
                return True
    return False


def lint_record(record: Record) -> list[Finding]:
    findings: list[Finding] = []

    for canonical, aliases in REQUIRED_METADATA:
        found = find_field(record, aliases)
        if found is None:
            findings.append(
                Finding("error", "missing-metadata", f"missing required metadata field {canonical!r}")
            )
            continue
        value, number = found
        if not value.strip():
            findings.append(
                Finding(
                    "error",
                    "empty-metadata",
                    f"metadata field {canonical!r} is empty",
                    number,
                )
            )

    for canonical, aliases in REQUIRED_SECTIONS:
        section = find_section(record, aliases)
        if section is None:
            findings.append(
                Finding("error", "missing-section", f"missing required section {canonical!r}")
            )
        elif not section_text(section):
            findings.append(
                Finding(
                    "error",
                    "empty-section",
                    f"required section {canonical!r} is empty",
                    section.line,
                )
            )

    if not has_exact_commands(record):
        findings.append(
            Finding(
                "error",
                "missing-exact-commands",
                "no exact command(s) recorded (field 'Exact command(s)' or section 'Exact commands')",
            )
        )

    for number, line in enumerate(record.lines, start=1):
        in_fence = number in record.fenced_lines
        for start, end in placeholder_matches(line, in_fence):
            if not placeholder_is_reasoned(line, start, end):
                token = line[start:end]
                findings.append(
                    Finding(
                        "error",
                        "placeholder",
                        f"placeholder {token!r} has no stated reason",
                        number,
                    )
                )

    for number, header, rows in iter_tables(record):
        if not rows or all(all(not cell for cell in row) for row in rows):
            findings.append(
                Finding("error", "empty-table", "table has no data rows", number)
            )
            continue
        for row in rows:
            for cell in row:
                if cell.strip().lower().strip("`*_ ") in FABRICATION_CELLS:
                    findings.append(
                        Finding(
                            "error",
                            "fabricated-value",
                            f"table cell {cell!r} looks like a fabricated value",
                            number,
                        )
                    )

    for number, line in enumerate(record.lines, start=1):
        if number in record.fenced_lines:
            continue
        if FABRICATION_TEXT_RE.search(line):
            findings.append(
                Finding("error", "fabricated-value", "text contains 'lorem ipsum'", number)
            )

    versions = find_section(record, ("dataset and model versions",))
    if versions is not None:
        for _number, header, rows in iter_tables(
            Record(
                lines=versions.body,
                fields={},
                sections=[],
                fenced_lines=set(),
            )
        ):
            version_index = None
            lowered = [cell.lower() for cell in header]
            for candidate in ("version / checksum", "version", "checksum"):
                if candidate in lowered:
                    version_index = lowered.index(candidate)
                    break
            if version_index is None:
                continue
            for row in rows:
                if not row or version_index >= len(row):
                    continue
                item = row[0].strip().lower()
                version = row[version_index].strip()
                if item in {"", "item", "n/a", "none", "none used"}:
                    continue
                if item.startswith("none"):
                    continue
                if is_placeholder_value(version) and not re.fullmatch(r"(?i)(n/?a|none)", version):
                    findings.append(
                        Finding(
                            "error",
                            "missing-version",
                            f"dataset/model {row[0]!r} has no version or checksum",
                            versions.line,
                        )
                    )

    return findings


def apply_legacy(findings: Iterable[Finding], legacy: bool) -> list[Finding]:
    if not legacy:
        return list(findings)
    return [Finding("warning", item.code, item.message, item.line) for item in findings]


def lint_text(text: str, *, legacy: bool = False) -> list[Finding]:
    return apply_legacy(lint_record(parse_record(text)), legacy)


def record_date(name: str) -> str | None:
    """Return the ISO date prefix of a record filename, or None."""
    match = RECORD_DATE_RE.match(name)
    return match.group(1) if match else None


def is_legacy_record(name: str, text: str) -> bool:
    entry = LEGACY_RECORDS.get(name)
    if entry is None:
        return False
    date = record_date(name)
    # Hard cut-off: even an accidental allowlist entry cannot exempt a record
    # dated on or after CUTOFF_DATE.  ISO dates compare correctly as strings.
    if date is None or date >= CUTOFF_DATE:
        return False
    actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return actual == entry.sha256


def lint_file(path: Path, *, legacy: bool | None = None) -> list[Finding]:
    text = path.read_text(encoding="utf-8")
    if legacy is None:
        legacy = is_legacy_record(path.name, text)
    return lint_text(text, legacy=legacy)


def exit_code(findings: Iterable[Finding], *, strict: bool = False) -> int:
    items = list(findings)
    if any(item.severity == "error" for item in items):
        return 1
    if strict and any(item.severity == "warning" for item in items):
        return 1
    return 0


def changed_paths(cutoff_ref: str, paths: Sequence[Path]) -> set[Path]:
    command = [
        "git",
        "diff",
        "--name-only",
        "--diff-filter=AM",
        cutoff_ref,
        "--",
        *[str(path) for path in paths],
    ]
    result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"git diff against {cutoff_ref!r} failed: {result.stderr.strip() or result.returncode}"
        )
    return {(REPO_ROOT / line.strip()).resolve() for line in result.stdout.splitlines() if line.strip()}


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def format_finding(path: Path, finding: Finding) -> str:
    location = display_path(path)
    if finding.line is not None:
        location = f"{location}:{finding.line}"
    label = "ERROR" if finding.severity == "error" else "WARN"
    return f"{label} {location}: [{finding.code}] {finding.message}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Lint research records for reproducibility.",
        epilog=(
            "Exit codes: 0 clean (warnings allowed unless --strict), "
            "1 lint errors (or warnings with --strict), 2 usage/configuration error."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="record files to lint (default: docs/research/records/*.md)",
    )
    parser.add_argument(
        "--records-dir",
        type=Path,
        default=None,
        help="directory of records to lint when no paths are given",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="treat legacy warnings as errors",
    )
    parser.add_argument(
        "--cutoff-ref",
        default=None,
        help=(
            "git ref for the enforcement cut-off; legacy records changed since "
            "this ref are linted strictly"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.paths:
        paths = [path.resolve() for path in args.paths]
    else:
        records_dir = (args.records_dir or DEFAULT_RECORDS_DIR).resolve()
        if not records_dir.is_dir():
            print(f"error: records directory not found: {records_dir}", file=sys.stderr)
            return 2
        paths = sorted(records_dir.glob("*.md"))

    if not paths:
        print("error: no records to lint", file=sys.stderr)
        return 2

    missing = [path for path in paths if not path.is_file()]
    if missing:
        for path in missing:
            print(f"error: record not found: {path}", file=sys.stderr)
        return 2

    changed: set[Path] = set()
    if args.cutoff_ref:
        try:
            changed = changed_paths(args.cutoff_ref, paths)
        except RuntimeError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2

    all_findings: list[Finding] = []
    for path in paths:
        # A legacy record changed since the cut-off ref is strict; otherwise the
        # pinned content hash decides legacy status inside lint_file().
        legacy: bool | None = False if path.resolve() in changed else None
        try:
            findings = lint_file(path, legacy=legacy)
        except OSError as error:
            print(f"error: cannot read {path}: {error}", file=sys.stderr)
            return 2
        for finding in findings:
            print(format_finding(path, finding))
        all_findings.extend(findings)

    errors = sum(1 for item in all_findings if item.severity == "error")
    warnings = sum(1 for item in all_findings if item.severity == "warning")
    strict_note = " (strict)" if args.strict else ""
    print(
        f"checked {len(paths)} record(s): {errors} error(s), {warnings} warning(s){strict_note}"
    )
    return exit_code(all_findings, strict=args.strict)


if __name__ == "__main__":
    raise SystemExit(main())
