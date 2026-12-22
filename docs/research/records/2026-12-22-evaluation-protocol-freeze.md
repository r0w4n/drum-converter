# Evaluation protocol freeze: recording splits, comparison metrics and release thresholds

- **Status:** complete (offline contract; synthetic fixtures only)
- **Owner / issue:** r0w4n/drum-converter issue 148
- **Date:** 2026-12-22
- **Primary dependency:** issue 147 (DC01) closed as completed
- **Related decision:** [`ADR-0002`](../decisions/ADR-0002-dataset-roles-and-split-policy.md)
  and [`ADR-0003`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)
  (both proposed; neither is accepted)
- **Machine-readable outputs:**
  [`research/evaluation/protocol-v1.json`](../../../research/evaluation/protocol-v1.json),
  [`validate_protocol.py`](../../../research/evaluation/validate_protocol.py),
  [`make_synthetic_manifest.py`](../../../research/evaluation/make_synthetic_manifest.py)
  and
  [`manifests/synthetic.manifest.json`](../../../research/evaluation/manifests/synthetic.manifest.json)

> This record freezes a contract and exercises it with synthetic metadata. It
> reports no separation or transcription accuracy, runs no model and reads no
> audio. Thresholds are product targets, not measurements.

## Hypothesis

A versioned, machine-readable protocol plus an offline validator can freeze the
DC02 evaluation contract - ancestry-safe recording splits, predeclared stereo
and mono measures, the fixed pilot and the release thresholds - and
deterministically reject a cross-split relative and an unlicensed fixture without
audio, model weights or network access.

**Outcome: supported for the offline contract.** The validator rejects both
negative cases and reports a missing release proof as `unknown` rather than a
pass. The hypothesis says nothing about real-world evaluation power, which is not
measured here.

## Baseline

Before this record there was no versioned evaluation protocol and no synthetic
manifest. The existing benchmark framework already provided manifest validation,
recording-level split checks and onset matching at a default 50 ms
([benchmark framework](2026-12-13-drum-benchmark-framework.md)), and
[`ADR-0003`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)
proposed the browser budgets B1-B6. Earlier MDB Drums records used the 11 MIREX
test tracks as held-out real-acoustic evidence
([MDB 11-track run](2026-12-14-mdb-drums-full-test-split-alignment-production.md)).
This protocol assigns MDB-11 to regression only and adds a full 180 s conversion
gate; it does not rewrite the benchmark or its tolerances.

## Change

Add `research/evaluation/` with:

- `protocol-v1.json`, the frozen protocol `dc02-v1`;
- `validate_protocol.py`, a standard-library validator for the protocol and a
  manifest;
- `make_synthetic_manifest.py`, a deterministic generator;
- `manifests/synthetic.manifest.json`, the committed synthetic manifest;
- `tests/test_validate_protocol.py`, the contract tests.

The single variable is the new protocol layer. Existing benchmark definitions,
baselines, approvals and comparator tolerances are unchanged.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | None used (synthetic metadata fixtures only) | N/A - no audio payload is read | N/A - no dataset is adopted | N/A - no real split is evaluated |
| Separation model | None used | N/A - no model was run | N/A - no model is adopted | N/A - no model output exists |
| Transcription model | None used | N/A - no model was run | N/A - no model is adopted | N/A - no model output exists |
| Protocol | DC02 evaluation protocol | `dc02-v1`, SHA-256 `357a26c7eddbfd30530fe4d5c06198d7a3730b3b3c454272be25253401057873` | Repository documentation; no third-party material | N/A - protocol, not data |
| Manifest | Synthetic evaluation manifest | SHA-256 `0caf3015e5813e8462e37e6f0fced07c3197e82396c8067fb5cfc1cbc9f4d692` | Repository documentation; metadata only | N/A - synthetic fixture |

The synthetic manifest is metadata only. Its 11 MDB Drums entries reuse the
public recording names from the committed benchmark manifest and are marked
`regression`; a MedleyDB relative shares the first MDB ancestry group. No audio,
MIDI, annotation or model payload is copied into the checkout.

## Parameters

| Parameter | Frozen value |
| --- | --- |
| Split roles | development, validation, evaluation, reserve; regression is separate |
| MDB-11 role | regression only; it never fills a missing independent cell |
| Ancestry grouping keys | recording, ancestry, MIDI performance |
| Primary onset matching | 50 ms |
| Auxiliary onset matching | 20 ms and 10 ms |
| Runs | 3, median with spread reported |
| Aggregation | per song, then macro mean, with per-instrument support |
| Pilot | 12 passages from at least 6 recordings plus 4 full songs |
| Pilot gates | at least 9 usable, at least 8 candidate wins, at most 1 formerly usable lost |
| Tie policy | retain the qualifying baseline |
| First-result model size | at most 50 MB |
| WASM peak memory | at most 1024 MiB desktop, 512 MiB mobile |
| Desktop separation | at most 30 s per minute of audio |
| Full 180 s conversion | strictly less than 90 s |
| Missing release proof | `unknown`, never a pass |

## Execution environment

- Code commit: `1b43fd971eeca81b6396a00e53c73873684ea1d7` (issue #148 start)
- OS / hardware: Central AI Workflow CI runner, Linux x86_64
- Browser and version: none; this is an offline metadata check
- Runtime: CPython 3.14.4, standard library only, CPU
- Dependencies and versions: none beyond the Python standard library
- Exact command(s): see [Exact commands](#exact-commands)

## Reproducibility

- Random seeds: none; no randomness is used.
- Number of runs and aggregation: one deterministic validation of the committed
  manifest and 35 unit tests; no statistical aggregation applies.
- Raw artifacts and logs location: `research/evaluation/protocol-v1.json`,
  `research/evaluation/manifests/synthetic.manifest.json` and the test module.
- Steps for another agent to reproduce: regenerate the manifest, run the
  validator and run the tests with the commands below.
- Known nondeterminism: none. JSON is written with sorted keys and a fixed
  fixture order.

## Metrics

This is a contract record, so the metrics are validator behaviours, not accuracy.

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Cross-split relative rejection | Raise `SplitViolation` when one recording, ancestry group or MIDI performance spans splits | No validator | Rejected by test | New check |
| Unlicensed fixture rejection | Raise `RightsViolation` for empty, `unknown`, `unlicensed`, `none` or `proprietary` licences | No validator | Rejected by test | New check |
| Rights record completeness | Every fixture records a licence, clearance and an overlap label | Not encoded | Enforced | New check |
| Pilot composition | 12 distinct unfamiliar passages from at least 6 recordings plus 4 full songs | Not encoded | Enforced | New check |
| Pilot gates | At least 9 usable, at least 8 candidate wins, at most 1 formerly usable lost | Not encoded | Enforced | New check |
| Tie handling | A tie requires a qualifying baseline | Not encoded | Enforced | New check |
| Artifact rejection | Repeated click and sustained drift are rejected | Not encoded | Enforced | New check |
| Protocol freeze | Primary 50 ms, auxiliary 20/10 ms, three runs, MDB regression-only | Not encoded | Enforced | New check |
| Release thresholds | 50 MB, 1024/512 MiB, 30 s/min and strictly under 90 s for 180 s | ADR-0003 proposed budgets | Encoded with boundary tests | Full-conversion gate added |
| Missing proof | Absent or null evidence yields `unknown` | Not encoded | Enforced | New check |

## Regressions

None observed. The change adds files under `research/evaluation/` and this
record; it does not modify `benchmark/`, the QA approval file or any comparator
tolerance. `python3 scripts/check_qa_protocol_guard.py --working-tree` reports
`PASS (no protected changes)`.

## Results

- Protocol `dc02-v1` validates against its own frozen requirements.
- The synthetic manifest has 34 fixtures. The pilot has 12 passages from 6
  recordings and 4 full songs, with 11 usable, 8 candidate wins, 3 baseline wins,
  1 tie and 1 formerly usable passage lost; the baseline qualifies.
- Release gates on the synthetic manifest: 9 pass, 1 unknown and 0 fail. The
  unknown gate is B4b warm load, which has no recorded evidence, demonstrating
  that missing proof is not a pass.
- 35 unit tests pass, including boundary cases at 50 MB, 1024/512 MiB,
  30 s/min, 40 dB parity and 90 s full conversion, plus the negative cases.
- No model was run and no audio was processed, so no accuracy result exists.

## Limitations

- The manifest is synthetic metadata. It exercises the contract but says nothing
  about real recordings, model quality or statistical power.
- The thresholds are product targets carried from ADR-0003 and issue #148, not
  measurements. A future run must supply evidence per gate.
- The overlap labels in the synthetic manifest are contract fixtures, not claims
  about any real model's training data.
- MDB-11's regression-only role is a policy assignment in this protocol; no new
  MDB run was performed.
- No personal track identities are committed. The synthetic manifest uses only
  recording names already public in the committed MDB benchmark manifest.
- Hosted, physical-device and listening evidence is outside this record and was
  not collected.

## Adoption recommendation

Adopt protocol `dc02-v1` as the frozen offline evaluation contract and
`validate_protocol.py` as the manifest gate. No dataset or model is adopted.
Real evaluation runs, release-gate measurements, hosted or device evidence and
listening tests remain future work; none of them follows from this record.

## Exact commands

```bash
# Regenerate the synthetic manifest (deterministic)
python3 research/evaluation/make_synthetic_manifest.py

# Validate the manifest against the protocol
python3 research/evaluation/validate_protocol.py

# Contract tests (35 tests)
python3 -m unittest discover -s research/evaluation/tests -p 'test_validate_protocol.py'

# Research index links and completeness
python3 -m unittest discover -s scripts/tests -p 'test_research_index.py'

# Research record linter
python3 scripts/lint_research_records.py
python3 scripts/lint_research_records.py --strict docs/research/records/2026-12-22-evaluation-protocol-freeze.md

# Existing benchmark gates are untouched
python3 scripts/check_qa_protocol_guard.py --working-tree
```

## Citations

1. [Benchmark manifests and split policy](2026-12-14-benchmark-manifests-and-split-policy.md).
2. [Ground-truth taxonomy](2026-12-14-ground-truth-taxonomy.md).
3. [MDB Drums full test split, alignment and production](2026-12-14-mdb-drums-full-test-split-alignment-production.md).
4. [`ADR-0002`: dataset roles and split policy](../decisions/ADR-0002-dataset-roles-and-split-policy.md).
5. [`ADR-0003`: browser runtime and delivery architecture](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md).
6. [Benchmark framework](2026-12-13-drum-benchmark-framework.md).
