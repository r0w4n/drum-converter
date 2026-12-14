#!/usr/bin/env python3
"""Reject silent QA-protocol weakening.

The benchmark gates are only meaningful while their inputs stay fixed. This
guard compares two revisions (or the working tree) and fails when any of the
following protected items change without an explicit approval:

* ``benchmark/baselines/**`` -- stored baseline values;
* ``benchmark/drum_bench/regression.py`` -- tolerances and ``MetricSpec`` values;
* ``benchmark/drum_bench/metrics.py`` -- metric definitions;
* ``benchmark/schema/result.schema.json`` -- the committed result schema.

Approval mechanism
------------------
An approval is a committed marker file, ``benchmark/qa-protocol-approval.json``,
with this exact shape::

    {
      "schema_version": 1,
      "approvals": [
        {
          "path": "benchmark/baselines/reference-fixture.json",
          "head_sha256": "<64 hex chars, or 'deleted'>",
          "reason": "Why the protocol change is legitimate (>= 10 chars).",
          "approved_by": "Who approved it."
        }
      ]
    }

Each approval pins the SHA-256 of the *head* content of the protected path, so
it only covers that exact change. Editing the file again invalidates it, and a
stale approval cannot be reused by accident. ``head_sha256`` is ``"deleted"``
when the protected path is removed. Unknown keys, duplicate paths, short
reasons and malformed hashes are rejected.

Usage::

    python scripts/check_qa_protocol_guard.py --base origin/main --head HEAD
    python scripts/check_qa_protocol_guard.py --working-tree

Exit codes: 0 = no protected change or every change approved, 1 = rejected,
2 = usage or repository error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

APPROVAL_FILE = "benchmark/qa-protocol-approval.json"
APPROVAL_SCHEMA_VERSION = 1
DELETED = "deleted"

PROTECTED_PATHS = (
    "benchmark/baselines",
    "benchmark/drum_bench/regression.py",
    "benchmark/drum_bench/metrics.py",
    "benchmark/schema/result.schema.json",
)

CATEGORIES = {
    "benchmark/baselines": (
        "regression baseline values",
        "a lowered baseline can hide a real regression",
    ),
    "benchmark/drum_bench/regression.py": (
        "metric specification / tolerance constants",
        "a relaxed tolerance weakens the regression gate",
    ),
    "benchmark/drum_bench/metrics.py": (
        "metric definitions",
        "a changed definition changes what is measured",
    ),
    "benchmark/schema/result.schema.json": (
        "result schema",
        "a changed schema changes which evidence is accepted",
    ),
}


class GuardError(RuntimeError):
    """A repository or invocation problem (exit code 2)."""


class ApprovalError(GuardError):
    """The approval marker is malformed or ambiguous."""


@dataclass(frozen=True)
class ProtectedChange:
    path: str
    status: str
    category: str
    consequence: str
    head_sha256: str
    diff_lines: tuple[str, ...]


@dataclass(frozen=True)
class Approval:
    path: str
    head_sha256: str
    reason: str
    approved_by: str


def _git(repo: Path, *args: str, text: bool = True) -> subprocess.CompletedProcess:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=text,
        check=False,
    )
    if completed.returncode != 0:
        stderr = completed.stderr if text else completed.stderr.decode("utf-8", "replace")
        raise GuardError(f"git {' '.join(args)} failed: {stderr.strip()}")
    return completed


def _category_for(path: str) -> tuple[str, str]:
    for protected in PROTECTED_PATHS:
        if path == protected or path.startswith(protected.rstrip("/") + "/"):
            return CATEGORIES[protected]
    raise GuardError(f"{path!r} is not a protected path")


def _is_protected(path: str) -> bool:
    return any(
        path == protected or path.startswith(protected.rstrip("/") + "/")
        for protected in PROTECTED_PATHS
    )


def _changed_paths(repo: Path, base: str | None, head: str | None) -> list[tuple[str, str]]:
    """Return ``(status, path)`` pairs, renames split into delete + add."""

    if base is None:
        # Working tree against HEAD, including untracked files.
        completed = _git(repo, "diff", "--name-status", "--no-renames", "HEAD", "--", *PROTECTED_PATHS)
        pairs = _parse_name_status(completed.stdout)
        untracked = _git(repo, "ls-files", "--others", "--exclude-standard", "--", *PROTECTED_PATHS)
        pairs.extend(("A", line) for line in untracked.stdout.splitlines() if line)
        return pairs
    completed = _git(
        repo,
        "diff",
        "--name-status",
        "--no-renames",
        base,
        head or "HEAD",
        "--",
        *PROTECTED_PATHS,
    )
    return _parse_name_status(completed.stdout)


def _parse_name_status(output: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        status, _, path = line.partition("\t")
        if path:
            pairs.append((status[:1], path))
    return pairs


def _head_content(repo: Path, path: str, head: str | None) -> bytes | None:
    if head is None:
        target = repo / path
        return target.read_bytes() if target.is_file() else None
    completed = subprocess.run(
        ["git", "show", f"{head}:{path}"],
        cwd=repo,
        capture_output=True,
        text=False,
        check=False,
    )
    return completed.stdout if completed.returncode == 0 else None


def _diff_lines(repo: Path, path: str, base: str | None, head: str | None) -> tuple[str, ...]:
    if base is None:
        args = ("diff", "-U0", "HEAD", "--", path)
    else:
        args = ("diff", "-U0", base, head or "HEAD", "--", path)
    completed = _git(repo, *args)
    lines: list[str] = []
    for line in completed.stdout.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-")):
            lines.append(line)
    if not lines and head is None:
        content = _head_content(repo, path, None)
        if content is not None:
            lines = ["+ " + item for item in content.decode("utf-8", "replace").splitlines()[:40]]
    return tuple(lines[:40])


def _load_approvals(repo: Path, head: str | None) -> dict[str, Approval]:
    content = _head_content(repo, APPROVAL_FILE, head)
    if content is None:
        return {}
    try:
        payload = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ApprovalError(f"{APPROVAL_FILE} is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ApprovalError(f"{APPROVAL_FILE} must contain a JSON object")
    if payload.get("schema_version") != APPROVAL_SCHEMA_VERSION:
        raise ApprovalError(
            f"{APPROVAL_FILE} schema_version must be {APPROVAL_SCHEMA_VERSION}, "
            f"got {payload.get('schema_version')!r}"
        )
    raw = payload.get("approvals")
    if not isinstance(raw, list):
        raise ApprovalError(f"{APPROVAL_FILE} must contain an 'approvals' list")

    required = {"path", "head_sha256", "reason", "approved_by"}
    approvals: dict[str, Approval] = {}
    for index, entry in enumerate(raw):
        where = f"{APPROVAL_FILE} approvals[{index}]"
        if not isinstance(entry, dict):
            raise ApprovalError(f"{where} must be an object")
        unknown = set(entry) - required
        missing = required - set(entry)
        if unknown:
            raise ApprovalError(f"{where} has unknown keys: {sorted(unknown)}")
        if missing:
            raise ApprovalError(f"{where} is missing keys: {sorted(missing)}")
        path = entry["path"]
        digest = entry["head_sha256"]
        reason = entry["reason"]
        approved_by = entry["approved_by"]
        if not isinstance(path, str) or not _is_protected(path):
            raise ApprovalError(f"{where}.path must name a protected path, got {path!r}")
        if not isinstance(digest, str) or (
            digest != DELETED and (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest))
        ):
            raise ApprovalError(f"{where}.head_sha256 must be 64 lowercase hex chars or {DELETED!r}")
        if not isinstance(reason, str) or len(reason.strip()) < 10:
            raise ApprovalError(f"{where}.reason must explain the change (>= 10 characters)")
        if not isinstance(approved_by, str) or not approved_by.strip():
            raise ApprovalError(f"{where}.approved_by must be a non-empty string")
        if path in approvals:
            raise ApprovalError(f"{where}.path duplicates an earlier approval for {path!r}")
        approvals[path] = Approval(path, digest, reason.strip(), approved_by.strip())
    return approvals


def collect_changes(
    repo: Path, base: str | None, head: str | None
) -> list[ProtectedChange]:
    changes: list[ProtectedChange] = []
    for status, path in _changed_paths(repo, base, head):
        if not _is_protected(path):
            continue
        category, consequence = _category_for(path)
        content = _head_content(repo, path, head)
        digest = DELETED if content is None else hashlib.sha256(content).hexdigest()
        changes.append(
            ProtectedChange(
                path=path,
                status=status,
                category=category,
                consequence=consequence,
                head_sha256=digest,
                diff_lines=_diff_lines(repo, path, base, head),
            )
        )
    return changes


def _status_name(status: str) -> str:
    return {"A": "added", "M": "modified", "D": "deleted", "T": "type changed"}.get(
        status, f"changed ({status})"
    )


def _render(changes: list[ProtectedChange], approvals: dict[str, Approval]) -> bool:
    if not changes:
        print("QA protocol guard: PASS (no protected changes)")
        return True

    print(f"QA protocol guard: {len(changes)} protected change(s) detected")
    rejected = 0
    for change in changes:
        approval = approvals.get(change.path)
        approved = approval is not None and approval.head_sha256 == change.head_sha256
        label = "APPROVED" if approved else "REJECTED"
        if not approved:
            rejected += 1
        print("")
        print(f"[{label}] {change.path} ({_status_name(change.status)})")
        print(f"  category: {change.category}")
        print(f"  head sha256: {change.head_sha256}")
        if change.diff_lines:
            print("  changed lines:")
            for line in change.diff_lines:
                print(f"    {line}")
        if approved:
            assert approval is not None
            print(f"  approval: {approval.reason} (approved by {approval.approved_by})")
        else:
            if approval is not None:
                print(
                    "  reason: approval head_sha256 does not match the changed content "
                    "(stale or reused approval)"
                )
            else:
                print(f"  reason: no approval for this path in {APPROVAL_FILE}")
            print(f"  why rejected: {change.consequence}")

    print("")
    if rejected:
        print(f"QA protocol guard: FAILED ({rejected} unapproved protected change(s))")
        return False
    print("QA protocol guard: PASS (all protected changes approved)")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=".", help="Repository root (default: current directory)")
    parser.add_argument("--base", help="Base revision (required unless --working-tree)")
    parser.add_argument("--head", default="HEAD", help="Head revision (default: HEAD)")
    parser.add_argument(
        "--working-tree",
        action="store_true",
        help="Compare HEAD with the working tree (including untracked files)",
    )
    args = parser.parse_args(argv)

    if args.working_tree and args.base:
        parser.error("--working-tree and --base are mutually exclusive")
    if not args.working_tree and not args.base:
        parser.error("--base is required unless --working-tree is used")

    repo = Path(args.repo).resolve()
    if not (repo / ".git").exists() and not (repo / "HEAD").exists():
        # Allow being run from a subdirectory of a work tree.
        completed = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            print(f"QA protocol guard: ERROR not a git repository: {repo}", file=sys.stderr)
            return 2
        repo = Path(completed.stdout.strip())

    try:
        approvals = _load_approvals(repo, None if args.working_tree else args.head)
        changes = collect_changes(repo, None if args.working_tree else args.base, None if args.working_tree else args.head)
    except GuardError as error:
        print(f"QA protocol guard: ERROR {error}", file=sys.stderr)
        return 2

    return 0 if _render(changes, approvals) else 1


if __name__ == "__main__":
    sys.exit(main())
