# Experiment: research-record lint is clean by default and required before submission

- **Status:** complete
- **Owner / issue:** [r0w4n/drum-converter issue #90](https://github.com/r0w4n/drum-converter/issues/90)
- **Date:** 2026-12-15
- **Related decision:** none; this is agent tooling and process, not a model or dataset decision

## Hypothesis

If every current research record lints cleanly and the pre-submission lint
requirement is documented in one place, then repeated linter follow-ups stop: a new
or edited record is linted before its pull request opens. The hypothesis holds if
`python3 scripts/lint_research_records.py` exits 0 on the current set, a
deliberately non-compliant new record still exits 1, and the exact command is part of
the written workflow.

## Baseline

On the base snapshot, `python3 scripts/lint_research_records.py` over 27 records
reported 0 errors and 56 warnings and exited 0.
`python3 scripts/lint_research_records.py --strict` exited 1 because allowlisted
historical records keep warn-only status. The ADTOF browser transcription demo record
already carried an `Exact commands` section from the earlier #81 cleanup, so the
`missing-exact-commands` error quoted in the issue evidence no longer reproduced on
this checkout. `--cutoff-ref origin/main` could not be exercised here because the
snapshot has no remote or `origin` ref; it is documented as the owner CI command.

## Change

One policy change with supporting tests and documentation:

- `AGENTS.md` and `docs/research/README.md` now require linting every new or modified
  record before opening a pull request, with the exact commands and expected exit
  codes.
- `docs/research/experiment-template.md` repeats the pre-submission command.
- `scripts/tests/test_lint_research_records.py` gains a CLI-level test that the real
  record set exits 0 with no `ERROR` lines.
- This record records the before and after output and the remaining owner CI wiring.

No research record was migrated or allowlisted by this change, and the strict rules
for new records were not weakened.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | none used | n/a | n/a | n/a |
| Separation model | none used | n/a | n/a | n/a |
| Transcription model | none used | n/a | n/a | n/a |

No dataset or model is involved. The linter reads Markdown text and the filename date
only, so there is no development, validation or held-out split to leak.

## Parameters

- Enforcement cut-off: `2026-12-15`; a record dated on or after it is never legacy.
- Legacy policy: exact filename, matching pinned SHA-256 and a written reason. It was
  not changed here.
- Strict rules for new records: required metadata, required sections, exact commands,
  placeholder and table rules. They were not changed here.
- Pre-submission commands: the whole-set default lint plus `--strict` on each touched
  record. Both must exit 0.

## Execution environment

- Code commit: `c5e110d` (base snapshot for this task)
- OS / hardware: Linux CI runner
- Browser and version (if applicable): n/a, no browser code
- Runtime: CPython, standard library only
- Dependencies and versions: none beyond the Python standard library

## Exact commands

```bash
python3 scripts/lint_research_records.py
python3 scripts/lint_research_records.py --strict
python3 scripts/lint_research_records.py --cutoff-ref origin/main
python3 -m unittest discover -s scripts/tests -p 'test_lint_research_records.py'
```

The `--cutoff-ref` command is the owner CI command; it returns exit 2 in this snapshot
because `origin/main` does not exist locally.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Records checked | count of `docs/research/records/*.md` | 27 | 28 | +1 |
| Linter errors | failing findings without `--strict` | 0 | 0 | 0 |
| Legacy warnings | warn-only findings | 56 | 56 | 0 |
| Default exit code | `python3 scripts/lint_research_records.py` | 0 | 0 | 0 |
| Strict exit code | `--strict` over the whole set | 1 | 1 | 0 |
| Unit tests passing | stdlib `unittest` cases | 19 | 20 | +1 |

The new record adds no warning and no error. The strict exit code stays 1 because the
frozen historical allowlist still has warnings, which is the intended behaviour.

## Regressions

None observed. The default lint still exits 0, `--strict` still exits 1 only for
allowlisted legacy warnings, a deliberately non-compliant new record still fails, and a
modified allowlisted record still becomes strict. No assertion was weakened or skipped.

## Results

After the change, `python3 scripts/lint_research_records.py` checks 28 records with 0
errors and 56 warnings and exits 0. The new CLI test asserts the same exit code and that
the output contains no `ERROR` line. The existing tests continue to prove that a
deliberately non-compliant new record fails and that the allowlist cannot absorb a
post-cut-off record. The exact owner CI command and its exit-code contract are
documented in the linter module docstring and `docs/research/README.md`.

What remains for owner CI wiring: add a workflow step that runs
`python3 scripts/lint_research_records.py --cutoff-ref origin/main` on pull requests
with the base ref available. This change deliberately adds no `.github/` or workflow
file.

## Limitations

- The 56 legacy warnings remain until allowlisted records are migrated separately;
  `--strict` over the whole set is therefore not a valid gate.
- `--cutoff-ref origin/main` could not be run in this snapshot because it has no
  remote, so only its documented contract, not its live output, is recorded.
- The pre-submission requirement is documentation and a unit test, not an enforced CI
  gate; an agent can still open a pull request without running it until the owner wires
  the workflow.
- The ADTOF demo record was migrated in an earlier change, so this record cannot show
  that migration's before and after; it records the current clean state instead.

## Adoption recommendation

Adopt the documented pre-submission lint requirement and the CLI regression test. Have
the owner wire `python3 scripts/lint_research_records.py --cutoff-ref origin/main`
into pull request CI so the requirement is enforced rather than advisory.
