# Experiment: measure ADTOF chart errors on the mix and drum stem

- **Status:** complete for the offline comparison contract and deterministic fixture; the real-audio MDB-11 regression and disjoint evaluation are unmeasured here
- **Owner / issue:** [r0w4n/drum-converter#160](https://github.com/r0w4n/drum-converter/issues/160), under DC15; [#152](https://github.com/r0w4n/drum-converter/issues/152) (DC07) and [#150](https://github.com/r0w4n/drum-converter/issues/150) (DC05) are the required dependencies
- **Date:** 2026-12-22
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md) (accepted) and [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (proposed). No model or dataset is adopted here.
- **Tool:** [`research/evaluation/chart_compare.py`](../../../research/evaluation/chart_compare.py)
- **Machine-readable report:** [`research/evaluation/output/2026-12-22-adtof-chart-error-comparison.json`](../../../research/evaluation/output/2026-12-22-adtof-chart-error-comparison.json)
- **Protocol:** [`research/evaluation/protocol-v1.json`](../../../research/evaluation/protocol-v1.json) (`dc02-v1`)

## Hypothesis

The exported chart should be scored on both the mixture and the separated drum
stem with one fixed event-matching rule, and the errors a user must correct
(dropped hits, duplicates, false hits, simultaneous hits) should be visible next
to precision/recall/F1. The product's five-class view (one generic merged cymbal
and one generic tom) should raise F1 over the native six-class view on the same
onsets, because ADTOF emits one CY+RD class and never a separate ride class.
The hypothesis is falsified if a class merge changes an onset multiset, if the
merge does not raise F1 on the fixture, or if the auxiliary tolerances disagree
with the hand-computed boundary cases.

## Baseline

The frozen primary score is the existing benchmark rule: greedy nearest
one-to-one matching per instrument at +/-50 ms, with the +/-20 ms and +/-10 ms
views as auxiliary only. The native view keeps separate crash and ride classes.
The product view folds reference crash and ride into one cymbal class and keeps
tom generic. This record adds measurement around that rule; it does not change
it.

| Baseline | Value | Source |
| --- | --- | --- |
| Primary tolerance | 50 ms | [`protocol-v1.json`](../../../research/evaluation/protocol-v1.json) |
| Auxiliary tolerances | 20 ms, 10 ms | same |
| Matching | one-to-one, per instrument | same |
| Native classes | kick, snare, hihat, tom, ride, crash | [`research/datasets/instrument-taxonomy.yaml`](../../../research/datasets/instrument-taxonomy.yaml) |
| Product classes | kick, snare, hihat, tom, cymbal | [`taxonomy.json`](../../../demo/drum-converter-browser/src/adtof/taxonomy.json) |

## Dataset and model versions

The only data run here is the deterministic event fixture generated from fixed
constants in `chart_compare.build_chart_fixture()`. No audio was read and no
model was executed. MDB Drums and ADTOF were not available in this offline
checkout, so the real regression and disjoint evaluation are reported as
unmeasured rather than guessed.

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Deterministic chart fixture (3 tracks, 20 s total) | `chart_compare.build_chart_fixture`, schema 1 | repository code, no third-party audio | contract fixture, not a dataset split |
| Separation model | none (offline event comparison) | n/a | n/a | none |
| Transcription model | none (offline event comparison) | n/a | n/a | none |
| MDB Drums (regression material) | MDB Drums MIREX 2017 test split, 11 tracks | commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; per-file SHA-256 in [`research/mdb-drums/output/mdb-manifest.json`](../../../research/mdb-drums/output/mdb-manifest.json) | CC BY-NC-SA 4.0 | regression only |
| ADTOF (regression material) | `Frame_RNN`/`adtofAll`/fold 0 | checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779` | CC BY-NC-SA 4.0 | none (pretrained) |

## Parameters

- Primary tolerance 0.05 s; auxiliary 0.02 s and 0.01 s. Every tolerance uses the
  same one-to-one greedy nearest matching per instrument, so the views differ
  only by tolerance.
- A match is a predicted/reference pair of the same class within tolerance.
  Unmatched references are misses; unmatched predictions are false hits.
  A false hit within tolerance of an already consumed reference is also counted
  as a duplicate.
- Simultaneous events are events within 1 ms of another event in the same chart;
  a coincident cross-instrument group contains more than one class (for example
  kick and hi-hat at the same onset). Matching stays per instrument, so a
  coincident kick and hat are two independent matches.
- Signed bias is the mean of `prediction - reference` over matches (positive is
  late); absolute error is reported as median and p95. Uncertainty is a Wilson
  95% interval for pooled precision/recall and a fixed-seed (0) percentile
  bootstrap over per-track macro F1 with 1,000 resamples; the bootstrap is a
  spread indicator across three fixture tracks, not a population interval.
- Correction burden is false hits plus misses (one deletion or insertion each),
  reported per minute using the track duration.
- Product projection is a pure relabel: `crash` and `ride` to `cymbal`; all other
  classes are unchanged. Onsets and velocities are untouched.
- The fixture is generated from fixed constants; no seed affects the events. The
  bootstrap seed is 0.
- No audio, separator or model is run, and the production app is unchanged. The
  command requires an explicit `--view`, so both passes are never run by default.

## Execution environment

- Central AI Workflow CI runner, Linux x86_64, Python 3.14.4, standard library only.
- No NumPy, audio library, ADTOF, MDB Drums audio or model weights were present in
  this offline checkout; the tool is deliberately stdlib-only so the contract can
  be exercised here.
- The fixture is deterministic: the same command produced byte-identical report
  content across repeated runs (asserted by a test).

## Exact commands

Run from the repository root:

```bash
# Contract tests (14 tests, stdlib unittest).
python3 -m unittest discover -s research/evaluation/tests -p 'test_chart_compare.py' -v

# Regenerate the committed machine-readable report.
python3 research/evaluation/chart_compare.py --fixture \
  --view drums --view mixture --merge-test \
  --output research/evaluation/output/2026-12-22-adtof-chart-error-comparison.json

# Optional: write the fixture packages for inspection.
python3 research/evaluation/chart_compare.py --fixture --write-fixture /tmp/opencode/chart-fixture \
  --view drums --output /tmp/opencode/chart-fixture-report.json
```

For a later separator change, the same command scores saved packages, one per
track, with no model code involved:

```bash
python3 research/evaluation/chart_compare.py \
  --package /tmp/opencode/charts/MusicDelta_Gospel.json \
  --view drums --view mixture \
  --output /tmp/opencode/charts/MusicDelta_Gospel-report.json
```

A package is written by `write_chart_package()` (or the `--write-fixture` flag)
with `schema_version: 1`, `kind: "drum-chart"`, `reference`, `views` and
`metadata`. The MDB-11 regression and disjoint evaluation commands are the same
package command once an authorised run exports ADTOF MIDI for the mixture and
drum stem per track and converts it to packages; that run is not available here.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Per class from pooled TP, FP and misses at each tolerance | +/-50 ms native | +/-50 ms product, plus 20/10 ms | reported below |
| Onset error | Signed bias, absolute median and p95 on matches | +/-50 ms | same, plus auxiliary | reported below |
| False positives / misses | Unmatched predictions / references, also per minute | +/-50 ms | same, plus duplicates and correction burden | reported below |
| Velocity error | Only with reliable velocity truth | not measured | not measured | ADTOF predicts no velocity and MDB has no velocity truth |
| SDR / SI-SDR | Separation quality | not applicable | not applicable | event comparison only; separation metrics are in the DC07 record |
| Residual drums / non-drum damage | Separation quality | not applicable | not applicable | event comparison only |
| Latency / peak memory / model size | Runtime cost | not applicable | not applicable | no model or browser run |
| Compatibility / GPU vs CPU | Runtime coverage | not measured | not measured | no browser run |

Per-track macro F1 is the mean over classes present in that track; pooled
per-instrument values come from summed counts across tracks. They are reported
separately because macro F1 is not recomputable from pooled counts.

## Regressions

- No production code, model, threshold or matching rule changed. The tool is a
  new research-side measurement and the fixture is new.
- The native view is unchanged by construction; the product view is a documented
  relabel. No guard metric was weakened.
- The merge test asserts that the onset/velocity multisets are identical before
  and after relabelling, so a reported F1 gain cannot hide an event change.

## Results

### Multi-tolerance summary (deterministic fixture)

Macro F1 is the mean of per-track macro F1 across the three fixture tracks;
pooled F1 comes from pooled counts. Product values are the five-class view;
native values keep crash and ride separate.

| View | Tolerance | Role | Product macro F1 | Product pooled F1 | Native macro F1 | Native pooled F1 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| drums | 50 ms | primary | 0.887949 | 0.858291 | 0.558661 | 0.604131 |
| drums | 20 ms | auxiliary | 0.846282 | 0.813846 | 0.525328 | 0.567094 |
| drums | 10 ms | auxiliary | 0.818504 | 0.797180 | 0.503106 | 0.553205 |
| mixture | 50 ms | primary | 0.781282 | 0.770946 | 0.455328 | 0.494306 |
| mixture | 20 ms | auxiliary | 0.659915 | 0.605935 | 0.357892 | 0.356798 |
| mixture | 10 ms | auxiliary | 0.633248 | 0.555935 | 0.335670 | 0.315131 |

The drum-stem view is better than the mixture in every view and tolerance, which
is the expected direction for this fixture. The auxiliary views fall
monotonically, so the frozen primary score is the most permissive and the 10 ms
view is the strictest.

### Pooled per-instrument scores at the primary tolerance (product view)

| View | Class | Support | Predicted | TP | FP | Misses | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drums | cymbal | 5 | 5 | 5 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| drums | hihat | 13 | 11 | 10 | 1 | 3 | 0.909 | 0.769 | 0.833 |
| drums | kick | 6 | 7 | 5 | 2 | 1 | 0.714 | 0.833 | 0.769 |
| drums | snare | 5 | 4 | 4 | 0 | 1 | 1.000 | 0.800 | 0.889 |
| drums | tom | 3 | 2 | 2 | 0 | 1 | 1.000 | 0.667 | 0.800 |
| mixture | cymbal | 5 | 4 | 4 | 0 | 1 | 1.000 | 0.800 | 0.889 |
| mixture | hihat | 13 | 10 | 7 | 3 | 6 | 0.700 | 0.538 | 0.609 |
| mixture | kick | 6 | 6 | 6 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| mixture | snare | 5 | 3 | 2 | 1 | 3 | 0.667 | 0.400 | 0.500 |
| mixture | tom | 3 | 4 | 3 | 1 | 0 | 0.750 | 1.000 | 0.857 |

The native view keeps the reference detail: at 50 ms the drum stem has crash
support 1 with 5 predictions (F1 0.333) and ride support 4 with 0 predictions
(F1 0.000); the mixture has crash support 1 with 4 predictions (F1 0.000) and
ride support 4 with 0 predictions (F1 0.000). The product merge is what removes
that ride-only zero, not a better model.

### Event accounting and correction burden at the primary tolerance

Counts are summed over the three tracks (32 reference, 29 stem predictions, 27
mixture predictions). Duplicates are a subset of false hits.

| View | Matched | Dropped | Duplicate | False hits | Simultaneous ref/pred | Coincident cross-instrument ref/pred | FP/min | Miss/min | Burden/min |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| drums | 26 | 6 | 1 | 3 | 12/8 | 12/8 | 9.0 | 18.0 | 27.0 |
| mixture | 22 | 10 | 1 | 5 | 12/4 | 12/4 | 15.0 | 30.0 | 45.0 |

Coincident kick and hat events are matched as two events and are visible in the
simultaneous counts; they are not collapsed. The mixture drops more simultaneous
events than the stem, which is the intended difference between the views.

### Onset error on matches at the primary tolerance

| View | Matches | Signed bias (s) | Absolute median (s) | Absolute p95 (s) | Late | Early |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| drums | 26 | +0.000269 | 0.000 | 0.015250 | 12 | 9 |
| mixture | 22 | +0.007727 | 0.000 | 0.049500 | 12 | 9 |

The mixture is biased late and its p95 sits at the 50 ms boundary; the stem's
p95 is well inside it. The fixture deliberately includes a 40 ms late flam and a
110 ms displaced fast double to exercise both a match and a miss.

### Per-track macro F1 at the primary tolerance (product view)

| Track | Duration s | Drums macro F1 | Mixture macro F1 | Drums FP/min | Drums miss/min | Mixture FP/min | Mixture miss/min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixture-groove | 10.0 | 0.847180 | 0.727180 | 18.0 | 18.0 | 18.0 | 30.0 |
| fixture-ballad | 6.0 | 0.900000 | 0.766667 | 0.0 | 20.0 | 10.0 | 30.0 |
| fixture-swing | 4.0 | 0.916667 | 0.850000 | 0.0 | 15.0 | 15.0 | 30.0 |

The 50 ms product macro F1 is 0.887949 with bootstrap [0.847180, 0.916667] for
the drum stem and 0.781282 with bootstrap [0.727180, 0.850000] for the mixture.
With three tracks these intervals only show the spread.

### Class merge: F1 rises with identical onsets

Merging reference crash and ride into the cymbal class on the drum-stem view of
track 1 changes only labels. The onset/velocity multisets are identical
(`onset_multisets_unchanged: true`), yet macro F1 rises from 0.622650 to 0.847180
(delta +0.224530). Per class, crash 0.500 and ride 0.000 become cymbal 1.000;
hihat, kick, snare and tom are unchanged. This is the same taxonomy effect the
[ADTOF cymbal and tom alignment record](2026-12-16-adtof-cymbal-tom-taxonomy-alignment.md)
measured on MDB, reproduced here as a deterministic, auditable check.

### Explicit gap: real-audio regression and disjoint evaluation

| Required evidence | Status | Why |
| --- | --- | --- |
| MDB-11 regression with ADTOF on mixture and stem | unmeasured | No MDB audio, ADTOF checkpoint or model runtime in this offline checkout |
| Disjoint held-out evaluation | unmeasured | Same missing inputs, and held-out access needs the protocol lock and an authorised run |
| Paired per-track wins/losses and uncertainty on real audio | unmeasured | Depends on the two rows above |
| Velocity error | unmeasured | ADTOF predicts no velocity and MDB has no velocity truth |

The package command above is the reproducible entry point for those runs; the
fixture evidence here validates the contract, not real-world accuracy.

## Limitations

- The fixture is hand-built and small (three tracks, 20 s). It proves that the
  matching, accounting, taxonomy and merge logic behave as specified; it says
  nothing about ADTOF accuracy on music.
- The bootstrap over three tracks is a spread indicator, not a confidence
  interval. Wilson intervals are per-class binomial approximations and ignore
  track clustering.
- No audio, separator, model, browser or device was exercised, so latency,
  memory, compatibility and separation quality are out of scope and unchanged.
- The native view deliberately penalises a merged cymbal model: ADTOF cannot
  emit ride, so ride support is always a miss natively. The product view is the
  fair five-class view, and the native detail is kept for transparency.
- The taxonomy here mirrors the committed `taxonomy.json` mapping but the tool
  does not import that file; it is a small explicit table that must be kept in
  sync with it.
- MDB Drums and ADTOF are CC BY-NC-SA 4.0; any future real-audio evidence is
  non-commercial research only under ADR-0001 and does not settle distribution
  rights.

## Adoption recommendation

Adopt the comparison tool and the deterministic fixture as the reusable contract
for chart-error measurement, and keep the explicit `--view` requirement so a
run never silently executes both passes. Do not treat the fixture numbers as
ADTOF accuracy. Next step: an authorised MDB-11 regression run that exports both
views to packages, followed by a disjoint held-out evaluation; until then the
real-audio rows are explicitly unmeasured.
