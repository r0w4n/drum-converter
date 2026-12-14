# Experiment: research-record linter legacy allowlist

- **Status:** complete
- **Owner / issue:** r0w4n/drum-converter issue #68
- **Date:** 2026-12-14
- **Related decision:** none; this is agent tooling, not a model or dataset decision

## Hypothesis

Two evidence records merged after the original allowlist was pinned can be
declared legacy by exact filename, pinned SHA-256 and a written reason without
rewriting the evidence. A date cut-off keeps the allowlist from absorbing future
records. The hypothesis holds if the merged record set lints with exit code 0
and a record dated on or after the cut-off still fails even when listed.

## Baseline

`python3 scripts/lint_research_records.py` on the merged record set exited 1
with 21 errors from `2026-12-14-mdb-drums-regression-baseline.md` and
`2026-12-14-qa-protocol-guard-and-artifact-checker.md`, plus 35 legacy warnings.
The errors were missing template sections and one unreasoned ellipsis, not
incorrect measurements: both records predate the template and are complete
evidence in their own shape.

## Change

One variable: the legacy allowlist in `scripts/lint_research_records.py` gained
those two records with an explicit reason each, an entry type that requires a
reason, and a hard date cut-off. No evidence record was edited.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | none used | n/a | n/a | n/a |
| Separation model | none used | n/a | n/a | n/a |
| Transcription model | none used | n/a | n/a | n/a |

No dataset or model is involved; the linter reads Markdown text and the filename
date only, so there is no split to leak.

## Parameters

- Enforcement cut-off: `2026-12-15`. A record dated on or after it is never
  legacy, even if an entry is added by mistake.
- Legacy status: exact filename match, matching pinned SHA-256 **and** a
  non-empty written reason. Editing a record changes its hash and makes it
  strict.
- Reasons: each entry states why the record is historical evidence. The two new
  entries state that they merged after the #55 allowlist was pinned and are kept
  verbatim rather than rewritten.
- Strictness for new records is unchanged: required metadata, sections, exact
  commands, placeholder and table rules still fail closed.

## Execution environment

- Code commit: `ff20e0c` (current checkout base)
- OS / hardware: Linux CI runner
- Browser and version (if applicable): n/a, no browser code
- Runtime: CPython, standard library only
- Dependencies and versions: none beyond the Python standard library
- Exact command(s): `python3 scripts/lint_research_records.py`
  - `python3 scripts/lint_research_records.py --strict`
  - `python3 scripts/lint_research_records.py --cutoff-ref origin/main`
  - `python3 -m unittest discover -s scripts/tests -p 'test_lint_research_records.py' -v`

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Linter errors | failing findings without `--strict` | 21 | 0 | -21 |
| Legacy warnings | warn-only findings | 35 | 56 | +21 |
| Records checked | count of `docs/research/records/*.md` | 19 | 20 | +1 |
| Unit tests passing | stdlib `unittest` cases | 14 | 17 | +3 |

The +21 warnings are exactly the 21 former errors, now attributed to allowlisted
historical records. No new warning was introduced by this record.

## Regressions

None observed. `--strict` still exits 1 because legacy warnings remain warnings,
which is the intended behaviour until records are migrated. A non-allowlisted
record with the same content as a legacy record still fails, and a modified
allowlisted record still becomes strict.

## Results

The linter exits 0 on the merged record set. The three new tests prove that the
current set lints cleanly, that every allowlist entry predates the cut-off and
carries a reason, and that a post-cut-off record cannot become legacy even when
an entry is injected for it. The exact owner CI command and expected exit codes
are documented in the linter module docstring:

```bash
python3 scripts/lint_research_records.py --cutoff-ref origin/main
```

Exit code 0 means success, 1 means a record error including a modified
allowlisted record, and 2 means a usage or configuration error.

## Limitations

- The allowlist is a historical-evidence exception, not a migration; the two
  records keep their non-template shape.
- Warn-only legacy findings remain until records are migrated separately.
- The date cut-off trusts the filename date, so a misdated filename could still
  be allowlisted only if its exact content hash is also pinned on purpose.
- CI wiring is owner-delivered; this record documents the command but adds no
  workflow.

## Adoption recommendation

Adopt the frozen allowlist with per-entry reasons and the date cut-off. Have the
owner wire `python3 scripts/lint_research_records.py --cutoff-ref origin/main`
into CI with the pull request base ref.
