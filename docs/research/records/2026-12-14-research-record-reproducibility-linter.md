# Experiment: research-record reproducibility linter

- **Status:** complete
- **Owner / issue:** [#55](https://github.com/r0w4n/drum-converter/issues/55)
- **Date:** 2026-12-14
- **Related decision:** none; this is agent tooling, not a model or dataset decision

## Hypothesis

A standard-library linter can enforce the fields in
[`experiment-template.md`](../experiment-template.md) closely enough that a new
research record with missing versions, commands, metrics or limitations fails
closed, while the existing records stay readable as warn-only legacy evidence.
The hypothesis is supported if the rule set is explicit, the legacy allowlist is
exact, and the unit tests distinguish good, incomplete, placeholder and legacy
records.

## Baseline

No linter existed. The superseded #44 scope planned
`scripts/lint_research_records.py` but never published it, so the baseline is
manual review: 16 records under `docs/research/records/` with inconsistent
section names and completeness. The linter was run against that unchanged set as
the baseline.

## Change

One variable: add `scripts/lint_research_records.py` plus its unit tests and this
record. No existing research record, template or research README was edited.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | none used | n/a | n/a | n/a |
| Separation model | none used | n/a | n/a | n/a |
| Transcription model | none used | n/a | n/a | n/a |

No dataset or model is involved, so there are no versions or checksums to pin and
no development/validation/held-out split to leak.

## Parameters

- Enforcement cut-off date: `2026-12-15`.
- Legacy status: an exact filename match in the explicit allowlist **and** a
  matching pinned SHA-256 of the record content. Editing a legacy record changes
  its hash and makes it strict; a date alone never exempts a record.
- Placeholder rule: `TBD`, `TODO`, `FIXME`, `TKTK`, `XXX`, a bare ellipsis and
  angle-bracket template fields fail unless the same line (or table cell) states
  a reason. `<link>` is a placeholder because it is an unfilled template link;
  `<date>` is a placeholder because it is an unfilled date;
  `<command>` is a placeholder because it is an unfilled command, while real
  HTML tags and `https`/`mailto` autolinks are not. A reason is a marker such as
  `because`, `reason`, `due to`, `blocked`, `pending`, `awaiting`, `unavailable`,
  `not applicable` or `n/a`, or at least four explanatory words after the token.
- Table rule: a table with no data rows, or only empty data cells, fails.
- Fabrication rule: conservative whole-cell tokens such as obvious filler text
  fail; the linter does not claim to detect every invented number.
- Version rule: a named dataset or model row in the versions table must have a
  non-placeholder version or checksum unless it is marked `n/a` or `none`.
- `--strict` turns legacy warnings into a failing exit code.
- `--cutoff-ref REF` additionally treats an allowlisted record as strict when it
  differs from `REF`, covering CI base-ref comparisons. CI wiring that supplies
  the base ref is owner-delivered.

## Legacy allowlist

The following 16 records predate the linter and are pinned by SHA-256. Any edit
removes legacy status; no new file may be added.

- `2026-12-13-adtof-transcription-onnx-feasibility.md`
- `2026-12-13-demucs-onnx-browser-feasibility.md`
- `2026-12-13-demucs-onnx-export-rewrite.md`
- `2026-12-13-drum-benchmark-framework.md`
- `2026-12-13-drum-dataset-survey.md`
- `2026-12-14-adtof-browser-latency-memory.md`
- `2026-12-14-babyslakh-separation-transcription-baseline.md`
- `2026-12-14-benchmark-manifests-and-split-policy.md`
- `2026-12-14-demucs-browser-cost-reduction.md`
- `2026-12-14-ground-truth-taxonomy.md`
- `2026-12-14-mdb-drums-full-test-split-alignment-production.md`
- `2026-12-14-mdb-drums-separation-transcription-baseline.md`
- `2026-12-14-mixture-vs-stem-transcription-diagnosis.md`
- `2026-12-14-normalized-transcription-and-cymbal-loss-isolation.md`
- `2026-12-14-permissive-drum-transcription-alternative-omnizart.md`
- `2026-12-14-separation-alternatives-browser-viability.md`

## Execution environment

- Code commit: `e96256b` (current checkout base)
- OS / hardware: Linux CI runner
- Browser and version (if applicable): n/a, no browser code
- Runtime: CPython 3.14.4, standard library only
- Dependencies and versions: none beyond the Python standard library
- Exact command(s): `python3 scripts/lint_research_records.py`
  - `python3 scripts/lint_research_records.py --strict`
  - `python3 -m unittest discover -s scripts/tests -v`

## Reproducibility

- Random seeds: none, parsing is deterministic
- Number of runs and aggregation: one run over all records; unit tests run once
- Raw artifacts and logs location: console output only, no artifact
- Steps for another agent to reproduce: run the exact commands above from the
  repository root
- Known nondeterminism: none; the optional git lookup depends on the supplied
  `--cutoff-ref`

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Records checked | count of `docs/research/records/*.md` | 16 | 17 | +1 |
| Errors on the record set | failing findings without `--strict` | n/a | 0 | n/a |
| Warnings on the record set | legacy findings without `--strict` | n/a | 35 | n/a |
| Unit tests passing | stdlib `unittest` cases | n/a | 14 | n/a |

## Regressions

None observed. No existing record was edited, and the default run exits 0 with
warnings only. `--strict` intentionally exits 1 on the legacy records until they
are migrated.

## Results

The linter is implemented and the 14 unit tests pass. On the unchanged record
set it reports 0 errors and 35 warnings, all attached to allowlisted legacy
records. The 17th record is this one, which passes strict linting.

Demonstration output, abbreviated:

```text
$ python3 scripts/lint_research_records.py
WARN docs/research/records/2026-12-13-drum-dataset-survey.md: [missing-section] missing required section 'Baseline'
WARN docs/research/records/2026-12-14-ground-truth-taxonomy.md: [missing-exact-commands] no exact command(s) recorded
checked 17 record(s): 0 error(s), 35 warning(s)

$ python3 scripts/lint_research_records.py --strict
checked 17 record(s): 0 error(s), 35 warning(s) (strict)
exit status 1

$ python3 -m unittest discover -s scripts/tests -v
Ran 14 tests
OK
```

A new record that omits a required section or uses an unreasoned placeholder
reports an `ERROR` and exits 1 without `--strict`.

## Limitations

- Required-section names are matched by heading aliases, not by semantic
  meaning; a record can satisfy a section with weak content.
- Fabrication detection is deliberately conservative and only catches obvious
  filler tokens, not plausible but invented measurements.
- The git cut-off check requires a ref and is not wired into CI by this task.
- Legacy records remain warn-only until a separate migration updates them.

## Adoption recommendation

Adopt as agent and review tooling. Keep the allowlist frozen, migrate legacy
records separately, and let the owner-delivered CI wiring pass the PR base ref to
`--cutoff-ref`.
