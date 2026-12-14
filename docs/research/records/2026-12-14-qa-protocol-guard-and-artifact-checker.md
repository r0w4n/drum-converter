# QA protocol guard and committed-artifact checker

- **Date:** 2026-12-14
- **Status:** Implemented and locally validated (no CI wiring).
- **Issue:** #54, agent-deliverable QA integrity work from the superseded #44.
- **Scope:** `scripts/check_qa_protocol_guard.py`,
  `benchmark/scripts/check_artifacts.py`, unit tests and this record. No existing
  baseline, metric value, record, workflow or `.github/` file was changed.

## Why

A green benchmark run must not be achievable by quietly lowering a baseline,
relaxing a tolerance, redefining a metric or loosening the result schema. #44
could not complete because its required CI wiring lives under `.github/`, which
the protected-path validator rejects. The checks themselves are independent of
CI and are delivered here; wiring them into CI remains an owner-delivered step.

## What was added

### `scripts/check_qa_protocol_guard.py`

Compares two revisions (`--base REV --head REV`) or the working tree
(`--working-tree`, including untracked files) and rejects changes to:

| Protected item | Reason it is protected |
| --- | --- |
| `benchmark/baselines/**` | A lowered baseline can hide a real regression. |
| `benchmark/drum_bench/regression.py` | Tolerances and `MetricSpec` values define the gate. |
| `benchmark/drum_bench/metrics.py` | Metric definitions change what is measured. |
| `benchmark/schema/result.schema.json` | The schema decides which evidence is accepted. |

The output names each changed path, its category, the head content SHA-256 and
the changed lines, and states why an unapproved change was rejected. Exit codes:
`0` pass, `1` rejected, `2` usage/approval error.

### Approval mechanism

An approval is a committed marker file, `benchmark/qa-protocol-approval.json`:

```json
{
  "schema_version": 1,
  "approvals": [
    {
      "path": "benchmark/baselines/reference-fixture.json",
      "head_sha256": "<64 lowercase hex chars, or 'deleted'>",
      "reason": "Why the protocol change is legitimate (>= 10 chars).",
      "approved_by": "who approved it"
    }
  ]
}
```

Each approval pins the SHA-256 of the **head** content. Editing the protected
file again invalidates the approval, so a stale approval cannot silently cover a
later change. The guard rejects unknown keys, duplicate paths, short reasons,
malformed hashes and approvals for non-protected paths.

### `benchmark/scripts/check_artifacts.py`

Validates the committed JSON under `benchmark/baselines/` and
`benchmark/records/`:

- baselines must be `{"schema_version": 1, "entries": {...}}` with object
  entries whose `metrics` contain only finite numbers;
- a record with a top-level `schema_version` is treated as a result artifact and
  validated against `benchmark/schema/result.schema.json` (required keys,
  types, `const`, `enum`, `minLength`, `items`, `additionalProperties`);
- compact records without `schema_version` only need to be well-formed JSON;
- every artifact rejects non-finite numbers (`NaN`, `Infinity`), duplicate
  object keys and non-object documents.

The built-in schema validator supports only the keywords used by the committed
schema and fails loudly on an unsupported keyword rather than ignoring it, so it
cannot silently under-validate. It uses the standard library only.

## Demonstrations

The demonstrations ran in a scratch git repository at `/tmp/opencode/qa-demo`
containing copies of the committed baseline, `regression.py` and result schema.
The guard script was invoked from the product checkout.

### 1. Unapproved baseline change is rejected

```console
$ python3 scripts/check_qa_protocol_guard.py --repo /tmp/opencode/qa-demo --working-tree
QA protocol guard: 1 protected change(s) detected

[REJECTED] benchmark/baselines/reference-fixture.json (modified)
  category: regression baseline values
  head sha256: 343f7fe7ba746100935cd976ceb234caae17ce95dce0cd2af3affe3082663349
  changed lines:
    -        "aggregate.transcription_drums.macro_f1": 0.3571428571428572,
    +        "aggregate.transcription_drums.macro_f1": 0.2,
  reason: no approval for this path in benchmark/qa-protocol-approval.json
  why rejected: a lowered baseline can hide a real regression

QA protocol guard: FAILED (1 unapproved protected change(s))
exit=1
```

### 2. Approved change is accepted

The same baseline change, with an approval entry pinning the head SHA-256:

```console
$ python3 scripts/check_qa_protocol_guard.py --repo /tmp/opencode/qa-demo --working-tree
QA protocol guard: 1 protected change(s) detected

[APPROVED] benchmark/baselines/reference-fixture.json (modified)
  category: regression baseline values
  head sha256: 343f7fe7ba746100935cd976ceb234caae17ce95dce0cd2af3affe3082663349
  changed lines:
    -        "aggregate.transcription_drums.macro_f1": 0.3571428571428572,
    +        "aggregate.transcription_drums.macro_f1": 0.2,
  approval: Demonstration: re-baselined after an explicitly reviewed protocol change. (approved by demo-maintainer)

QA protocol guard: PASS (all protected changes approved)
exit=0
```

### 3. Invalid artifacts are rejected

```console
$ python3 benchmark/scripts/check_artifacts.py \
    /tmp/opencode/qa-demo/benchmark/records/invalid-nonfinite.json \
    /tmp/opencode/qa-demo/benchmark/records/invalid-schema.json
FAIL /tmp/opencode/qa-demo/benchmark/records/invalid-nonfinite.json
  - non-finite number at $.metrics.macro_f1: nan
FAIL /tmp/opencode/qa-demo/benchmark/records/invalid-schema.json
  - $.split: 'training' is not one of ['development', 'validation', 'held-out']

check_artifacts: FAILED (2 of 2 artifact(s) invalid)
exit=1
```

### 4. Valid committed artifacts are accepted

```console
$ python3 benchmark/scripts/check_artifacts.py
OK   /home/runner/work/drum-converter/drum-converter/benchmark/baselines/reference-fixture.json
OK   /home/runner/work/drum-converter/drum-converter/benchmark/records/2026-12-13-practical-subset.json
OK   /home/runner/work/drum-converter/drum-converter/benchmark/records/2026-12-13-regression-demo.json

check_artifacts: PASS (3 artifact(s) valid)
exit=0
```

## Unit tests

`pytest` is not installed in this environment, so the tests use the standard
library `unittest`; pytest collects `unittest.TestCase` classes too.

```console
$ python3 -m unittest discover -s scripts/tests -p 'test_*.py'
.........
----------------------------------------------------------------------
Ran 9 tests in 0.510s

OK

$ python3 -m unittest benchmark.tests.test_check_artifacts
.............
----------------------------------------------------------------------
Ran 13 tests in 0.002s

OK
```

The guard tests cover: no change, unapproved baseline change, approved baseline
change, stale approval, unapproved tolerance change (including the printed diff
lines), approved tolerance change, metric-definition and schema protection,
malformed approval, and revision-range comparison. The artifact tests cover:
valid and invalid baselines, non-finite numbers, duplicate keys, valid and
invalid result records (missing key, bad enum, bad `const`, wrong type),
compact records, unsupported schema keywords and the committed artifacts.

## Limitations

- CI wiring is deliberately absent: `.github/` is owner-only. Until an owner
  adds these commands to a workflow, running them is a review step, not a gate.
- The guard is diff-based. It cannot tell whether an approval was reviewed; it
  only ensures a change is explicit, pinned to exact content and documented.
- Compact record summaries are checked for JSON validity only; records that
  carry a top-level `schema_version` are schema-checked.
- The schema validator implements the subset of JSON Schema used by the
  committed result schema, not the full specification.
- No baseline, metric value, record or schema was edited by this change.
