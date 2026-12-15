# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** partial - wiring, jitter training and the oracle/reference-detector held-out evaluations are measured; the production ADTOF matched view is blocked (no ADTOF checkpoint/TensorFlow in this revision window)
- **Owner / issue:** r0w4n/drum-converter issue #83
- **Date:** 2026-12-15
- **Related decision:** none. No estimator is adopted by this record.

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

The matched view reversed the MAE ranking. The record attributes the likely cause
to training on oracle onset times while the matched view extracts features at
detected times, and explicitly recommends a production transcriber plus jittered
training before adopting the learned model.

## Change

Two code-level changes in `research/velocity/run_baseline.py`, no change to the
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
3. **Heuristic calibration is jitter-independent.** `fit_heuristic` excludes
   `jitter_ms != 0` rows from the per-instrument calibration (and from the global
   fallback mean), so the jitter configuration cannot move the heuristic's
   slope/intercept or any threshold decision derived from it. A unit test asserts
   that adding extreme jittered rows leaves the calibration unchanged.
4. **Provenance.** The result limitations append the "production transcriber
   blocked" text only when no transcriber events were supplied; with pinned event
   output the validated transcriber id and provenance are recorded instead.
5. **Integration test.** `test_jitter.py` drives `evaluate_matched_onsets` with
   synthetic transcriber events and monkeypatched audio/MIDI/features, asserting
   the matched counts, detection precision/recall and the explicit failure for a
   missing recording.

The full-range error histogram fix from issue #76 is retained and re-verified by
the existing unit test (edges -130..130 in 10-unit bins, out-of-range count zero
for the extreme errors +/-126); no metric definition changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B; 177 selected WAVs with per-file SHA-256 in `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`, checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`; TensorFlow 2.22.0, tf-keras 2.22.0, madmom commit `27f032e8947204902c675e5e341a3faf5dc86dae`; unavailable in this environment (blocked) | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
| Transcription model | `reference-spectral-flux` (non-production plumbing) | repository reference detector in `benchmark/drum_bench/models.py`, no learned weights | repository code | held-out only |

Development, validation and held-out are separated by whole session; no recording
appears in more than one split. Drummers are not disjoint across splits, as in the
baseline record.

## Parameters

- Audio and features: unchanged from issue #76 (mono, 16 kHz, same onset window and
  19 features).
- Jitter grid: `{-m, +m}` for `m in {10, 20, 30}` ms, i.e. `{-30,-20,-10,10,20,30}`.
- Jitter distribution: discrete uniform over that grid, one draw per development
  onset per replicate (`--jitter-replicates`, default 1), seeded by
  `--jitter-seed` (default 0). The unjittered row is always retained.
- Jitter scope: development split only; validation and held-out rows have
  `jitter_ms = 0` and are never modified.
- Learned candidates and selection: unchanged (`Ridge(alpha=1)` and
  `GradientBoostingRegressor(200 trees, depth 3, learning rate 0.05, subsample 0.8)`,
  lower validation MAE wins; per-instrument thresholds 30 development / 10
  validation).
- Seeds: 0, 1, 2 for learned variance in the baseline; the jitter configuration is
  a separate seeded draw documented with every result.
- Matching: greedy one-to-one nearest detected/truth pair within 50 ms; the matched
  truth event supplies instrument and velocity truth.
- No threshold sweep and no tuning on held-out.

## Execution environment

- Code commit: `ae651e4` (pinned revision checkout for issue #83); the trusted
  workflow owns the final commit.
- OS / hardware: Linux CPU-only GitHub runner.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: `research/velocity/requirements.lock.txt` (NumPy 2.5.5,
  SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0). The blocked
  ADTOF environment is pinned by `research/adtof/requirements.txt` (TensorFlow
  2.22.0, tf-keras 2.22.0, madmom git `27f032e`).
- Exact command(s): the focused validation that ran here, and the blocked
  end-to-end commands, are in the fenced block below.

```bash
BASE=$RUNNER_TEMP/velocity
# Focused validation that ran in this environment (32 tests pass).
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q

# Data (outside the checkout): Groove MIDI metadata and the expanded audio subset.
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" --per-session-cap 9 --resume

# Jitter cache (development rows only).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --cache-only --output "$BASE/work/cache-only-jitter.json"

# Oracle jitter runs: shared seeds 0-2, then per-instrument seeds 0 and 1-2.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 1 2 --learned-scope shared --skip-matched \
  --output "$BASE/work/jitter-oracle-shared.json"

# Reference-detector matched view (non-production), jitter-trained seed 0.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 --learned-scope per-instrument --per-instrument-learned \
  --output "$BASE/work/jitter-matched-reference.json"

# Blocked: production onsets require the ADTOF environment.
# "$BASE-adtof/venv-adtof/bin/python" research/baseline/transcribe_adtof.py \
#   --adtof-root "$BASE-adtof/ADTOF" --audio drums=rec.wav --output adtof-events.json
# then rerun run_baseline.py with --transcriber-events "$BASE/work/adtof-events.json".
```

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection; `--jitter-seed` (default 0) for the
  jitter draw.
- Number of runs and aggregation: three seeds per learned scope in the baseline,
  aggregated as mean and population standard deviation (ddof=0). The jitter runs
  used seeds 0-2 for the oracle shared and per-instrument views and seed 0 for the
  reference matched view, aggregated the same way.
- Raw artifacts and logs location: `$RUNNER_TEMP/velocity` (virtual environment,
  feature cache and run logs) outside the checkout. Compact results are committed
  at `research/velocity/results/velocity-production-onset-jitter-partial.json`.
- Steps for another agent to reproduce: create the pinned virtual environment,
  fetch the expanded Groove subset, generate ADTOF events with the pinned checkout
  and checkpoint, then run the command above. The feature cache can be built in
  bounded stages with `--cache-only`.
- Known nondeterminism: none observed in the unit tests. The jitter draw is seeded
  and the split/subset selection are deterministic.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 (issue #76) | ADTOF not measured (blocked); reference detector unchanged at precision 0.797, recall 0.381 | no change in detection |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | production ADTOF not measured (blocked); the reference detector remains bounded by the 50 ms tolerance | not measured for ADTOF |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 (issue #76) | ADTOF not measured (blocked); reference detector unchanged (19,567 detected, 15,592 matched, 40,900 truth) | no change |
| Velocity error (only with reliable truth) | Held-out MAE / RMSE / Pearson per instrument | oracle per-instrument learned 17.62 / 24.48 / 0.62; reference-matched learned 27.40 / 35.99 / 0.29 | jitter-trained oracle per-instrument 17.72 / 24.38 / 0.62 (3 seeds); jitter-trained reference-matched learned 24.07 / 32.00 / 0.36 (seed 0); ADTOF-matched not measured | oracle +0.10 MAE; reference-matched -3.33 MAE |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage.

## Regressions

The oracle per-instrument MAE moves from 17.62 to 17.72 (+0.10, about one seed
standard deviation) with jitter training, while the reference-matched learned MAE
improves from 27.40 to 24.07. Neither change is a guard regression, and no guard
metric was weakened. In the scope that did run, the 32 focused unit tests pass,
including the full-range histogram test, the jitter determinism and
development-only tests, the cache-mismatch test, the ADTOF event-loading tests,
the jitter-independent heuristic-calibration test and the `evaluate_matched_onsets`
integration test. No test was skipped.

## Results

The oracle and reference-detector matched views ran on the fetched expanded subset
(177 recordings; 36 held-out; whole-session splits). The production ADTOF matched
view is still blocked.

| View / estimator | MAE | RMSE | macro Pearson |
| --- | --- | --- | --- |
| Oracle shared, unjittered | 19.67 | 26.21 | 0.540 |
| Oracle shared, jitter-trained (3 seeds) | 19.70 ± 0.01 | 26.10 ± 0.01 | 0.553 ± 0.001 |
| Oracle per-instrument, unjittered | 17.62 ± 0.03 | 24.48 ± 0.02 | 0.621 ± 0.001 |
| Oracle per-instrument, jitter-trained (3 seeds) | 17.72 ± 0.02 | 24.38 ± 0.02 | 0.623 ± 0.001 |
| Reference-matched heuristic | 22.30 | 28.97 | 0.248 |
| Reference-matched learned, unjittered | 27.40 | 35.99 | 0.288 |
| Reference-matched learned, jitter-trained (seed 0) | 24.07 | 32.00 | 0.361 |

Per-instrument MAE/RMSE/Pearson with support and seed variance, plus the
matched-view estimator summaries, are in
`research/velocity/results/velocity-production-onset-jitter-partial.json`. The
heuristic calibration is byte-identical between the unjittered and jittered runs
(held-out MAE 25.353 in both), confirming that jittered rows no longer influence
it.

Interpretation: jitter training reduces the reference-matched learned MAE by 3.33
(27.40 -> 24.07) and raises macro r from 0.288 to 0.361, but the learned model is
still worse than the heuristic (24.07 vs 22.30) in the matched view. In the oracle
view jitter training is neutral to slightly worse for per-instrument (17.62 ->
17.72). The reference detector's precision/recall is unchanged (0.797/0.381), so
the matched-view gain comes from feature timing robustness, not from different
detections. Onset-time jitter therefore explains part of the oracle-vs-matched
gap, but not all of it: detector misses (recall 0.381), the matched-subset bias and
instrument ambiguity remain plausible contributors. The production ADTOF view
could not be measured, so this attribution is not final.

The exact blockers in this environment are:

- No pinned ADTOF checkout (`MZehren/ADTOF` `b3968fb332f69b65ee07c089fc62f436503755db`)
  and no `Frame_RNN_adtofAll_0` checkpoint are present.
- TensorFlow and madmom are not installed, and they are not part of the pinned
  velocity research environment; installing them would be a separate environment.
- Generating 36 held-out ADTOF transcriptions with the pinned checkpoint was not
  feasible inside this revision window even after the Groove audio was fetched.

The smallest follow-up is to create the pinned ADTOF CPU environment from
`research/adtof/README.md`, run `research/baseline/transcribe_adtof.py` on the 36
held-out recordings and augment the output with the pinned provenance, then rerun
`run_baseline.py --transcriber-events ...` with the same jitter cache.

The wiring is covered by tests that use hand-written ADTOF event JSON and
synthetic feature rows: the native `runs[].events` schema and the compact
`recordings` schema both load, a missing recording raises, the jitter grid is
symmetric, the seeded draw is reproducible, jitter offsets are passed only for
development recordings, and `evaluate_matched_onsets` reports the expected matched
counts, precision/recall and missing-recording failure. The full-range histogram
is already correct (issue #76's fix) and its test asserts that the extreme errors
+/-126 fall inside the -130..130 edges.

## Limitations

- This record contains no production-transcriber velocity evidence; the ADTOF
  matched view is blocked. The reference-detector matched view is non-production,
  and its 0.381 recall means the matched subset is strongly biased towards onsets
  the detector finds, so the jitter gain there may not transfer to ADTOF.
- `extract_onset_features` searches +/-30 ms around the supplied onset for the
  peak. A +/-30 ms jitter may therefore be partly absorbed and understate the
  detector-timing effect; the realised peak shift is not measured here.
- Jittered rows inflate development support, so the per-instrument support
  thresholds count them. The effect on threshold decisions is documented in the
  code but not measured.
- The matched view uses the ground-truth instrument of the matched event, so it
  cannot separate detector instrument mislabelling from onset-time error; an
  ADTOF-instrument variant would be a follow-up.
- Groove MIDI velocity is performer MIDI velocity, not measured acoustic strike
  force.
- Drummers are not disjoint across splits, as recorded in the baseline record.
- ADTOF is CC BY-NC-SA research use under ADR-0001 and is not adopted here.

## Adoption recommendation

**Keep the heuristic for now; do not adopt the learned velocity model for product
integration.** The oracle-onset acoustic evidence favours the learned model, and
jitter training narrows the reference-matched gap (learned MAE 27.40 -> 24.07), but
the jitter-trained learned model is still worse than the heuristic in the matched
view (24.07 vs 22.30) and does not improve the oracle per-instrument MAE. There is
still no production-transcriber matched-onset evidence, so the central claim is not
settled. The named remaining gap is production onset detection plus the residual
matched-view error; the next experiment is to run the pinned ADTOF command above
and repeat this jitter comparison on its events. Adopt the learned model only if
that run shows the learned model beating the heuristic in the production matched
view. No product integration is performed in this task.
