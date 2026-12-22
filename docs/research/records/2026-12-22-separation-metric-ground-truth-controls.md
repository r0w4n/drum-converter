# Separation-metric ground-truth controls on additive mixes

- **Status:** complete (offline synthetic controls)
- **Owner / issue:** r0w4n/drum-converter issue 152 (DC07); primary dependency issue 148 (DC02) closed as completed
- **Date:** 2026-12-22
- **Related decision:** [`ADR-0002`](../decisions/ADR-0002-dataset-roles-and-split-policy.md) and [`ADR-0003`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (both proposed; neither is accepted), and the [evaluation protocol freeze](2026-12-22-evaluation-protocol-freeze.md)
- **Machine-readable output:** [`benchmark/records/2026-12-22-separation-ground-truth-controls.json`](../../../benchmark/records/2026-12-22-separation-ground-truth-controls.json)

> This record validates metric behaviour on a synthetic additive fixture. It
> reports no separation accuracy, runs no model and reads no third-party audio.

## Hypothesis

If the separation metrics are sound, then on a mixture built as an exact sum of
known drum and non-drum buses the oracle backing scores best, an all-zero
estimate is explicitly unscored instead of perfect, and estimates with a low
residual-drum projection but damaged or delayed backing still fail a backing
SI-SDR guard. A mono fold-down should conceal anti-phase channel damage that the
stereo score detects.

**Outcome: supported for the synthetic fixture.** All seven control assertions
pass, and the silence case exposes a pre-existing edge case in the benchmark
`si_sdr` (see [Limitations](#limitations)).

## Baseline

Before this record the benchmark had hand-computed unit tests for
`si_sdr`, `sdr`, residual drum energy, log-spectral distance and
`evaluate_separation` ([benchmark framework](2026-12-13-drum-benchmark-framework.md)).
The frozen DC02 protocol predeclares `si_sdr`, `sdr`, `residual_drums_db`,
`non_drum_damage_si_sdr` and `non_drum_damage_lsd_db` for stereo and mono
([evaluation protocol freeze](2026-12-22-evaluation-protocol-freeze.md)), but no
control checked how those measures behave when the true buses are known and an
impostor is scored. The metric definitions in `benchmark/drum_bench/metrics.py`
are unchanged by this record.

## Change

Add `benchmark/drum_bench/separation_controls.py`:

- a seeded stereo generator with impulse hits, sustained bass and harmonic,
  a shared transient frequency in both buses, channel asymmetry, a quiet tail
  and an exact silent gap;
- an exact mixture identity (`mixture == drums + backing`);
- eight scored cases: original mix, true backing, silence, delayed drums, 1.1x
  over-subtraction, damaged bass, anti-phase channel damage and a seam click;
- explicit zero-denominator reporting, peak/clipping, seam step and
  per-channel/mono-fold damage alongside the unchanged benchmark metric block;
- deterministic assertions and strict-JSON output.

Add `benchmark/tests/test_separation_controls.py`, a `separation-controls` CLI
subcommand, the committed report and a benchmark README section. The single
variable is the new control layer; existing metrics, baselines and tolerances are
untouched.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Synthetic additive fixture | seed `20261222`; parameter SHA-256 `784c5a7cb70ce3a54579735785b396187024ac4cd70f1a4c32402ad87366d509` | Repository-generated; no third-party material | N/A - deterministic fixture, no real split |
| Separation model | None used | N/A - no model was run | N/A - no model is adopted | N/A - no model output exists |
| Transcription model | None used | N/A - no model was run | N/A - no model is adopted | N/A - no model output exists |
| Control harness | `drum_bench.separation_controls` | schema 1; report SHA-256 `5bcdfa24f0434b4c8c5463ac61e45a6f5200f10eb0f5216c696f29549fd3bd6b` | Repository code | N/A - metric validation |

No recording appears in more than one split because no dataset recording is
used. The fixture is generated from a fixed seed and contains no personal or
restricted audio.

## Parameters

| Parameter | Value |
| --- | --- |
| Seed | `20261222` |
| Sample rate | 22050 Hz |
| Duration | 4.0 s (88200 frames) |
| Impulse times | 0.20, 0.55, 0.90, 1.30, 1.70, 2.15, 2.60, 3.05, 3.40 s |
| Sustained bass | 55 Hz plus a 110 Hz harmonic |
| Shared transient | 180 Hz at 1.30 s in both buses |
| Silent gap | 2.80-3.00 s with 5 ms cosine edges |
| Delay | 211 samples |
| Over-subtraction gain | 1.1 |
| Residual pass guard | at most -12 dB |
| Backing SI-SDR pass guard | at least 40 dB |
| Mono concealment margin | 20 dB |
| Seam damage guard | more than 20 dB step ratio |

The thresholds are fixture guards for this control, not product gates. The
seam is sampled at 1.0 s. All defaults are recorded in the machine-readable
report.

## Execution environment

- Code commit: `6bb596e` (issue #152 start)
- OS / hardware: Central AI Workflow CI runner, Linux x86_64, CPU only
- Browser and version: none; this is an offline NumPy check
- Runtime: CPython 3.14.4, NumPy 2.5.5, pytest 9.2.0
- Dependencies and versions: the pinned benchmark set in `benchmark/requirements.lock.txt`
- Exact command(s): see [Exact commands](#exact-commands)

## Reproducibility

- Random seeds: one fixed seed, `20261222`, for the fixture; no other randomness.
- Number of runs and aggregation: one deterministic run; no statistical aggregation applies.
- Raw artifacts and logs location: the committed report under `benchmark/records/` and the test module.
- Steps for another agent to reproduce: install the pinned benchmark environment, regenerate the report with the command below and run the focused tests.
- Known nondeterminism: none in the committed report. BLAS dot-product reductions can reorder with CPU or thread count, so report floats are canonicalised to six decimals; the fixture itself is seeded and the report contains no timestamps or git state. A test compares the committed report with a fresh run.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Drums SI-SDR | Scale-invariant SDR of the raw drums estimate against the true drums bus | Hand-computed unit cases | Reported per case | New control |
| Backing SI-SDR | Scale-invariant SDR of the backing estimate against the true non-drum bus | Hand-computed unit cases | Reported per case | New control |
| Residual projection | Drum energy projected onto the true drums in the backing estimate, in dB, lower is better | Hand-computed unit cases | Reported per case | New control |
| Non-drum spectral distance | Symmetric log-spectral distance between true and estimated backing, in dB | Hand-computed unit cases | Reported per case | New control |
| Zero denominator | A silent reference or estimate is `None` with a reason, never a number | Silent reference returned `None`; silent estimate returned `+inf` | Either side is unscored in the control layer | Explicit policy |
| Peak / clipping | Peak absolute sample and count above full scale | Not reported | Reported per case | New control |
| Seam damage | Step at the seam relative to the local step median, in dB | Not reported | Reported per case | New control |
| Channel damage | Left, right, stereo, mono-fold and side SI-SDR | Not reported | Reported per case | New control |
| Time alignment | Delayed-drums SI-SDR after removing the known delay | Not reported | Auxiliary only | Never decides an assertion |

## Regressions

None observed. The control module is additive, and
`python3 scripts/check_qa_protocol_guard.py --working-tree` reports
`PASS (no protected changes)`: `benchmark/drum_bench/metrics.py`, the regression
specifications, the baselines and the result schema are untouched. The 20 focused
tests (14 control tests and the 6 existing metric tests) pass.

## Results

- The mixture identity holds exactly (`max |mixture - (drums + backing)| = 0`).
- True backing wins: backing SI-SDR is `inf` with LSD `0.00 dB`; every other
  scored case is finite.
- Silence is explicit: both SI-SDR values are `None` with a zero-denominator
  reason. The preserved legacy block shows `drumless_si_sdr = inf`, which is the
  pre-existing edge case, not a pass.
- Delayed drums: backing SI-SDR `11.20 dB` and residual `-15.50 dB`. The residual
  guard passes while the backing guard fails. The auxiliary aligned drums SI-SDR
  is `inf` versus `-24.92 dB` unaligned.
- 1.1x over-subtraction: backing SI-SDR `31.24 dB` and residual `-39.04 dB`.
- Damaged bass: backing SI-SDR `4.03 dB`, LSD `9.94 dB`, residual `-32.11 dB`.
  Residual alone would accept it.
- Channel damage: stereo backing SI-SDR `4.53 dB` while the mono fold-down is
  `inf`; the fold hides the anti-phase damage.
- Seam click: step ratio `41.0 dB` versus `0.3 dB` for the clean backing.
- No case clips; the largest backing peak is `0.645`.
- The committed report contains no `Infinity` token and parses as strict JSON.

## Limitations

- The fixture is synthetic and validates metric behaviour only. It says nothing
  about real music, model quality or statistical power.
- The existing benchmark `si_sdr` returns `+inf` for an all-zero estimate
  because both target and noise energy are zero. The control layer reports that
  case as unscored (`None`) and preserves the legacy value under
  `benchmark_metrics`. `metrics.py` is protected by the QA protocol guard, so
  this record does not change it; making the benchmark metric explicit would be
  a separate, human-approved protocol change.
- A mono fold-down is a concealment check, not a substitute for stereo
  evaluation.
- Time-aligned values are auxiliary and never decide an assertion.
- The pass guards are chosen for this fixture and are not product thresholds.
- No browser, hosted, physical-device or listening evidence was collected.

## Adoption recommendation

Adopt the control report as a metric-behaviour check for the research harness
and keep `--check` in focused review. No dataset or separation model is adopted.
A follow-up may make the benchmark `si_sdr` zero-estimate behaviour explicit,
but that needs the QA protocol approval process and is out of scope here.

## Exact commands

```bash
cd benchmark

# Regenerate the machine-readable control report
python -m drum_bench separation-controls \
  --output records/2026-12-22-separation-ground-truth-controls.json --check

# Focused control and existing metric tests (20 tests)
python -m pytest tests/test_separation_controls.py tests/test_metrics.py -q

# Protected-input guard (must stay clean)
cd ..
python3 scripts/check_qa_protocol_guard.py --working-tree

# Research record linter
python3 scripts/lint_research_records.py
python3 scripts/lint_research_records.py --strict \
  docs/research/records/2026-12-22-separation-metric-ground-truth-controls.md
```

## Citations

1. [Evaluation protocol freeze](2026-12-22-evaluation-protocol-freeze.md).
2. [Benchmark framework](2026-12-13-drum-benchmark-framework.md).
3. [`ADR-0002`: dataset roles and split policy](../decisions/ADR-0002-dataset-roles-and-split-policy.md).
4. [`ADR-0003`: browser runtime and delivery architecture](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md).
