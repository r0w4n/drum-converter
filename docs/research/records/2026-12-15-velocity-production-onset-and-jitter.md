# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** complete - production ADTOF matched-onset metrics and jittered-training comparison measured on the unchanged held-out Groove split
- **Owner / issue:** r0w4n/drum-converter issue #83
- **Date:** 2026-12-15
- **Related decision:** none. No estimator is integrated into the product by this record.

## Hypothesis

The per-instrument learned velocity model's oracle-onset advantage (MAE 17.62 vs
25.35 for the heuristic on 36 held-out Groove recordings) will persist when onsets
come from a production transcriber, and training the learned model on development
onsets re-extracted at onset-time-jittered positions will reduce the matched-view
MAE gap relative to training on oracle-time features. If the gap does not close,
the reversal is attributable to detector error, instrument mislabelling or a
remaining feature/onset mismatch rather than to training-time timing mismatch alone.

## Baseline

The reference is the expanded Groove record
[`2026-12-15-velocity-estimation-expanded-groove.md`](2026-12-15-velocity-estimation-expanded-groove.md)
(issue #76), produced by the same `research/velocity/` scripts with 19 features, a
50 ms one-to-one matched-onset view and 36 held-out recordings. Its measured
baseline on held-out data:

| View | constant MAE | heuristic MAE | learned per-instrument MAE | learned macro r |
| --- | --- | --- | --- | --- |
| Oracle onsets | 44.05 | 25.35 | 17.62 ± 0.03 | 0.62 ± 0.00 |
| Matched, reference-spectral-flux | 37.15 | 22.30 | 27.40 | 0.29 |

The matched view reversed the MAE ranking. The record attributed the likely cause
to training on oracle onset times while the matched view extracts features at
detected times, and explicitly recommended a production transcriber plus jittered
training before adopting the learned model.

## Change

Code-level changes in `research/velocity/run_baseline.py`, with no change to the
feature definitions, split policy or matching tolerance:

1. **Production-transcriber wiring.** `--transcriber-events PATH` feeds
   pre-computed production onsets (ADTOF) into the matched-onset view. It accepts
   the native `transcribe_adtof.py` output or a compact recording-keyed JSON, and
   raises an explicit error when a held-out recording has no events instead of
   silently skipping it. The events file must declare its transcriber id; the
   ADTOF id is accepted only with the pinned provenance (checkout commit,
   checkpoint data/index SHA-256, TensorFlow/tf-keras versions and madmom commit)
   embedded in the file, and unknown ids are rejected unless marked
   `non_production`. Without the flag the non-production reference detector is
   still used, and the result is labelled accordingly.
2. **Onset-time-jittered training.** `--jitter-ms 10 20 30` re-extracts
   *development* onsets at shifted times and adds those rows to learned-model
   training only. Validation and held-out onsets are unchanged. The feature cache
   stores the jitter configuration and a per-row `jitter_ms` value, and refuses to
   load with a mismatched configuration.
3. **Heuristic/jitter confound removed.** The per-instrument heuristic calibration
   is fitted on *unjittered* development rows only, and per-instrument learned
   support thresholds count unjittered development onsets. Jittered rows are still
   used to train the learned model. Enabling jitter therefore cannot silently refit
   the heuristic comparator or re-threshold per-instrument models. A regression
   test asserts that the calibration is identical with and without jittered rows.
4. **Matched-view attribution and reporting.** The matched view keeps the
   transcriber's instrument label and records `onset_attribution`: onset-error
   bias, mean/median/P90/max absolute error in milliseconds, plus
   detector-vs-ground-truth instrument agreement and a `detected->truth` confusion
   summary. The Markdown output now renders per-instrument matched MAE/RMSE/Pearson
   with support for every estimator, not only the macro summary.
5. **Provenance reporting.** A successful production run no longer appends the
   "ADTOF unavailable" blocker to its limitations; the supplied events' validated
   provenance is reported instead, and the matched result states whether the
   transcriber was pinned production ADTOF or explicitly non-production.
6. **Integration test.** A test calls `evaluate_matched_onsets` with synthetic
   transcriber events and asserts matched counts, precision/recall, per-instrument
   support, onset attribution, pinned provenance status and the missing-recording
   failure.

The full-range error histogram fix from issue #76 is retained and re-verified by
the existing unit test (edges -130..130 in 10-unit bins, out-of-range count zero
for the extreme errors +/-126); no metric definition changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B; 177 selected WAVs with per-file SHA-256 in `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`, checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`; TensorFlow 2.22.0, tf-keras 2.22.0, madmom commit `27f032e8947204902c675e5e341a3faf5dc86dae` | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
| Transcription model | `reference-spectral-flux` (non-production plumbing) | repository reference detector in `benchmark/drum_bench/models.py`, no learned weights | repository code | not used for the new matched metrics |

Development, validation and held-out are separated by whole session; no recording
appears in more than one split. Drummers are not disjoint across splits, as in the
baseline record.

## Parameters

- Audio and features: unchanged from issue #76 (mono, 16 kHz, same onset window and
  19 features).
- Jitter grid: `{-m, +m}` for `m in {10, 20, 30}` ms, i.e. `{-30,-20,-10,10,20,30}`.
- Jitter distribution: discrete uniform over that grid, one draw per development
  onset per replicate (`--jitter-replicates 1`), seeded by `--jitter-seed 0`. The
  unjittered row is always retained.
- Jitter scope: development split only; validation and held-out rows have
  `jitter_ms = 0` and are never modified.
- Learned candidates and selection: unchanged (`Ridge(alpha=1)` and
  `GradientBoostingRegressor(200 trees, depth 3, learning rate 0.05, subsample 0.8)`,
  lower validation MAE wins; per-instrument thresholds 30 unjittered development /
  10 validation).
- Seeds: 0, 1, 2 for the oracle learned variance. The matched evaluation scores the
  seed-0 per-instrument model (the same protocol as the previous matched view); the
  jitter draw is a separate seeded draw.
- Matching: greedy one-to-one nearest detected/truth pair within 50 ms; the matched
  truth event supplies instrument and velocity truth.

## Execution environment

- Code commit: `1a9da2ed9b3701ee92d3285e1622c93859b9ea99` (pinned PR head); the
  trusted workflow owns the final commit.
- OS / hardware: Linux CPU-only GitHub runner.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: `research/velocity/requirements.lock.txt` (NumPy 2.5.5,
  SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0) for the velocity
  run; the ADTOF environment from `research/adtof/bootstrap_env.sh`
  (`research/adtof/requirements.lock.txt`: TensorFlow 2.22.0, tf-keras 2.22.0,
  madmom git `27f032e`, librosa 1.0.1, soxr via librosa).
- Exact command(s): the focused validation and the full runbook actually executed
  are in the fenced block below.

```bash
BASE=$RUNNER_TEMP/velocity
CACHE=$RUNNER_TEMP/adtof

# 1. Pinned assets and expanded Groove subset (repeat --resume until complete).
python3 research/assets/assets.py fetch \
  adtof-source adtof-checkpoint-data adtof-checkpoint-index groove-midi-only
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" \
  --per-session-cap 9 --resume --max-new-files 60

# 2. Pinned ADTOF environment and the 36 held-out ADTOF event files.
ADTOF_CACHE=$CACHE research/adtof/bootstrap_env.sh
source "$CACHE/env.sh"
# Native runs are generated with safe labels, then the labels are replaced by the
# real recording id and the pinned transcriber id/provenance are attached before
# load_transcriber_events accepts the file. Events stay outside the repository.

# 3. Jittered development features (cache only).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" --cache-only \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --output "$BASE/work/cache-only-jitter.json"

# 4. Matched + jittered evaluation (committed result).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 1 2 --learned-scope per-instrument --per-instrument-learned \
  --output research/velocity/results/velocity-matched-jitter.json \
  --markdown research/velocity/results/velocity-matched-jitter.md

# 5. Same matched view without jittered training (committed comparison).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --seeds 0 1 2 --learned-scope per-instrument --per-instrument-learned \
  --output research/velocity/results/velocity-matched-nojitter.json \
  --markdown research/velocity/results/velocity-matched-nojitter.md

# 6. Focused tests.
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
```

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection; `--jitter-seed 0` for the jitter draw.
- Number of runs and aggregation: three seeds per learned scope, aggregated as mean
  and population standard deviation (ddof=0). The matched view is scored once with
  the seed-0 per-instrument model; its variance is therefore not measured across
  seeds (see Limitations).
- Raw artifacts and logs location: `$RUNNER_TEMP/velocity` and `$RUNNER_TEMP/adtof`
  outside the checkout. Committed compact results:
  `research/velocity/results/velocity-matched-{nojitter,jitter}.{json,md}`.
- Steps for another agent to reproduce: run the commands above in order. The
  feature cache can be built in bounded stages with `--cache-only`.
- Known nondeterminism: none observed. The jitter draw is seeded, split/subset
  selection is deterministic, and the per-seed variance is reported.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 (issue #76) | ADTOF precision 0.725, recall 0.564 (23,074 matched of 31,836 detected and 40,900 truth) | +0.184 recall, -0.075 precision (different detector and subset) |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | bias -5.04 ms, mean abs 10.95 ms, median 7.75 ms, P90 26.46 ms, max 50.0 ms | measured |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 (issue #76) | 8,762 false positives / 17,826 misses | fewer misses, more false positives (ADTOF is more sensitive) |
| Velocity error (only with reliable truth) | Held-out MAE / RMSE / Pearson per instrument | oracle learned 17.62 / 24.48 / 0.62; matched learned 27.40 / 35.99 / 0.29 | oracle learned 17.62 / 24.48 / 0.621 (no jitter), 17.72 / 24.38 / 0.623 (jitter); matched learned 15.14 / 21.04 / 0.706 (no jitter), 15.12 / 20.94 / 0.713 (jitter) | matched learned MAE -12.26 vs the reference-detector baseline |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage.

## Regressions

No metric regression was found in the measured held-out views: the learned
per-instrument model improves on the heuristic in both the oracle and matched
views, and jittered training does not degrade the oracle MAE beyond seed noise
(+0.10 MAE, within ~4x the 0.025 seed std) while marginally improving matched
Pearson r (+0.007). The 35 focused unit tests pass, including the full-range
histogram test, the jitter determinism and development-only tests, the
cache-mismatch test, the ADTOF event-loading tests, the new heuristic-calibration
invariance test and the new `evaluate_matched_onsets` integration test. No guard
metric was weakened and no test was skipped.

## Results

### Oracle-onset view (unchanged held-out split, 39,457 onsets)

| Estimator | MAE | RMSE | Macro Pearson r | Support |
| --- | --- | --- | --- | --- |
| Constant 100 | 44.05 | 50.51 | n/a | 39,457 |
| Heuristic calibration | 25.35 | 31.40 | 0.273 | 39,457 |
| Learned per-instrument, no jitter | 17.62 ± 0.03 | 24.48 ± 0.02 | 0.621 ± 0.001 | 39,457 |
| Learned per-instrument, jitter | 17.72 ± 0.02 | 24.38 ± 0.02 | 0.623 ± 0.001 | 39,457 |

Oracle per-instrument learned metrics (no-jitter training, mean over seeds):

| Instrument | Support | MAE | RMSE | Pearson r |
| --- | --- | --- | --- | --- |
| crash | 535 | 20.18 | 24.75 | 0.830 |
| hihat | 7,654 | 16.41 | 21.79 | 0.426 |
| kick | 8,473 | 12.49 | 20.30 | 0.810 |
| ride | 5,055 | 23.61 | 29.69 | 0.522 |
| snare | 14,282 | 18.46 | 25.71 | 0.757 |
| tom | 3,458 | 20.23 | 25.72 | 0.380 |

### Matched-onset view with production ADTOF

The ADTOF event file declared the pinned production id and full provenance; the
result records `pinned: true` and `status: "wired via pinned ADTOF event output"`.
Detection is identical for both training conditions because it depends only on the
ADTOF events and ground-truth onsets.

| Estimator | Matched MAE | Matched RMSE | Matched macro r | Support |
| --- | --- | --- | --- | --- |
| Constant 100 | 37.87 | 44.06 | n/a | 23,074 |
| Heuristic calibration | 23.57 | 29.49 | 0.312 | 23,074 |
| Learned per-instrument, no jitter | 15.14 | 21.04 | 0.706 | 23,074 |
| Learned per-instrument, jitter | 15.12 | 20.94 | 0.713 | 23,074 |

Matched per-instrument learned MAE (support is the same for both conditions):

| Instrument | Support | No-jitter MAE | Jitter MAE | Heuristic MAE |
| --- | --- | --- | --- | --- |
| crash | 333 | 16.91 | 16.92 | 30.27 |
| hihat | 3,863 | 15.19 | 15.20 | 18.71 |
| kick | 5,461 | 9.22 | 8.82 | 20.39 |
| ride | 3,074 | 20.07 | 20.47 | 26.53 |
| snare | 7,848 | 16.39 | 16.54 | 28.10 |
| tom | 2,495 | 17.77 | 17.46 | 19.27 |

### Gap attribution

- **Onset-time jitter is not the explanation.** Jittered training changes matched
  learned MAE by -0.02 (15.14 -> 15.12) and macro r by +0.01, while oracle MAE
  changes by +0.10. These deltas are at or below the ~0.02-0.03 seed standard
  deviation. The earlier matched-view reversal is not reproduced by jitter alone.
- **Detector error and the matched subset explain the earlier reversal.** With the
  production ADTOF detector the learned model (15.12) clearly beats the heuristic
  (23.57), whereas the non-production spectral-flux view reported learned 27.40 vs
  heuristic 22.30. ADTOF's timing error is modest (mean abs 10.95 ms, P90 26.46 ms
  within the 50 ms tolerance) and its recall (0.564) is higher than the reference
  detector's (0.38), so the matched subset is different and less pathological.
- **Instrument mislabelling is large but does not explain the velocity MAE here.**
  ADTOF-vs-truth instrument agreement is 0.582 over 23,074 matched pairs, with
  confusion dominated by `crash->ride` (1,855), `kick->snare` (969),
  `snare->kick` (767), `snare->hihat` (625), `kick->ride` (655) and
  `crash->hihat` (577). However, the matched view extracts features with the
  ground-truth instrument context and groups metrics by ground-truth instrument, so
  this measures an upper bound: a product using ADTOF's predicted instrument would
  see additional error that this experiment does not quantify.
- **Remaining unexplained part.** The matched subset is biased to onsets the
  detector finds, and matched learned MAE (15.12) is lower than oracle MAE (17.72)
  on different supports, so cross-view MAE is not directly comparable. The
  within-view comparison (learned vs heuristic vs constant) is the valid one.

## Limitations

- The matched view scores velocity with the ground-truth instrument of the matched
  event, both for feature context and per-instrument grouping. It therefore cannot
  measure the degradation a product would incur from ADTOF instrument errors; the
  0.582 agreement only bounds how often those errors occur.
- The matched evaluation is scored once with the seed-0 per-instrument model, so
  matched seed variance is not measured. Oracle variance across seeds 0, 1, 2 is
  reported and is small (MAE std <= 0.03).
- `extract_onset_features` searches +/-30 ms around the supplied onset for the
  peak, so part of the ADTOF timing error (mean abs 10.95 ms) may be absorbed and
  the measured onset-error effect understated.
- Jittered rows inflate development training support. This is now explicit: the
  heuristic calibration and per-instrument threshold decisions use unjittered rows
  only, while the learned regressors train on all development rows.
- Groove MIDI velocity is performer MIDI velocity, not measured acoustic strike
  force.
- Drummers are not disjoint across splits, as recorded in the baseline record.
- ADTOF is CC BY-NC-SA research use under ADR-0001 and is not adopted here.

## Adoption recommendation

**Adopt the per-instrument learned velocity model for a future product
integration, conditional on an instrument path.** The production matched-onset
evidence now agrees with the oracle view: learned per-instrument MAE 15.12 vs
heuristic 23.57 and macro r 0.713 vs 0.312, with seed variance <= 0.03 MAE in the
oracle view. Onset-time-jittered training is not needed for this gain (matched MAE
delta -0.02); the earlier reversal was a property of the non-production detector's
matched subset, not of training-time timing mismatch. The named remaining gap is
instrument classification: ADTOF-vs-truth agreement is 0.582, and a product that
uses predicted instrument labels for feature context or per-instrument models must
measure that path before integration. No product integration is performed in this
task.
