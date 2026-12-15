# Experiment: <short title>

> Copy this template into a dated record. Fill every field; write `TBD` or `N/A` with a
> reason rather than guessing. Do not claim a result before it has been measured.
> Before opening a pull request, run
> `python3 scripts/lint_research_records.py --strict <record>` and require exit code 0.

- **Status:** proposed | in progress | complete | rejected | superseded
- **Owner / issue:** <link>
- **Date:** YYYY-MM-DD
- **Related decision:** <link to a record in decisions/>

## Hypothesis

<One falsifiable statement. What do you expect, and why?>

## Baseline

<The unmodified reference system, its version/commit, and the recorded baseline
metrics. A change without a baseline is not an experiment.>

## Change

<The single variable being changed. Keep unrelated changes out.>

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset |  |  |  | development / validation / held-out |
| Separation model |  |  |  |  |
| Transcription model |  |  |  |  |

Confirm that development, validation and held-out data are separate and that no
recording appears in more than one split.

## Parameters

<All thresholds, tolerances, seeds, preprocessing and postprocessing settings. State
defaults that were left unchanged.>

## Execution environment

- Code commit:
- OS / hardware:
- Browser and version (if applicable):
- Runtime: CPU / GPU / WebGPU / WebAssembly
- Dependencies and versions:
- Exact command(s):

## Reproducibility

- Random seeds:
- Number of runs and aggregation (e.g. median with spread):
- Raw artifacts and logs location:
- Steps for another agent to reproduce:
- Known nondeterminism:

## Metrics

Define each metric, unit and matching rule. Report per instrument where relevant.

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 |  |  |  |  |
| Onset error |  |  |  |  |
| False positives / misses |  |  |  |  |
| Velocity error (only with reliable truth) |  |  |  |  |
| SDR / SI-SDR |  |  |  |  |
| Residual drums |  |  |  |  |
| Non-drum damage |  |  |  |  |
| Latency / peak memory / model size |  |  |  |  |
| Compatibility / GPU vs CPU |  |  |  |  |

Also report transcription from original audio versus separated stems.

## Regressions

<List every guard metric that worsened, with magnitude. "None observed" is only valid
after checking each guard metric.>

## Results

<What was measured, including uncertainty. Include negative results and failed runs.
Do not include unmeasured expectations here.>

## Limitations

<Dataset gaps, annotation quality, hardware coverage, leakage risks, nondeterminism,
and anything that prevents generalising the result.>

## Adoption recommendation

<Adopt / reject / repeat with a specific change. Justify against the gates in
benchmark-methodology.md. Material architecture changes require human approval.>
