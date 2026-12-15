# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** partial - production ADTOF path still blocked (no checkpoint/TensorFlow in this environment); matched-onset and jitter training evaluated on the held-out split with the labelled non-production reference detector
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

Code-level changes in `research/velocity/run_baseline.py`, no change to the
feature definitions, split policy or matching tolerance:

1. **Production-transcriber wiring.** `--transcriber-events PATH` feeds
   pre-computed production onsets (ADTOF) into the matched-onset view. It accepts
   the native `transcribe_adtof.py` output or a compact recording-keyed JSON, and
   raises an explicit error when a held-out recording has no events instead of
   silently skipping it. Without the flag the non-production reference detector is
   still used, and the result is labelled accordingly.
2. **Onset-time-jittered training.** `--jitter-ms 10 20 30` re-extracts
   *development* onsets at shifted times and adds those rows to learned-model
   training only. Validation and held-out onsets are unchanged. The feature cache
   stores the jitter configuration and a per-row `jitter_ms` value, and refuses to
   load with a mismatched configuration.
3. **Pinned provenance and attribution.** Production event files must declare the
   ADTOF model id and provenance matching the pinned commit, checkpoint hashes,
   TensorFlow and madmom versions; unknown files are never defaulted to ADTOF. The
   matched view also records onset-error statistics and detector-vs-truth
   instrument agreement.

The full-range error histogram fix from issue #76 is retained and re-verified by
the existing unit test (edges -130..130 in 10-unit bins, out-of-range count zero
for the extreme errors +/-126); no metric definition changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B; 177 selected WAVs with per-file SHA-256 in `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`; checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`; TensorFlow 2.22.0; madmom commit `27f032e8947204902c675e5e341a3faf5dc86dae`; unavailable in this environment (blocked) | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
| Transcription model | `reference-spectral-flux` (non-production plumbing) | repository reference detector in `benchmark/drum_bench/models.py`, no learned weights | repository code | held-out only |

`load_transcriber_events` treats an event file as production ADTOF only when it
declares the pinned model id and provenance matching every value above; a file
without provenance is rejected unless it is explicitly marked
`non_production`, and is never defaulted to ADTOF.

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
  a separate seeded draw documented with every result. The new matched and jitter
  runs used seed 0 only because the bounded runner timed out with three seeds, so
  their seed variance is not re-measured; the three-seed oracle variance quoted
  below is from the baseline record.
- Matching: greedy one-to-one nearest detected/truth pair within 50 ms; the matched
  truth event supplies instrument and velocity truth.
- No threshold sweep and no tuning on held-out.

## Execution environment

- Code commit: `ba5a298` (pinned base checkout for issue #83); the trusted workflow
  owns the final commit.
- OS / hardware: Linux CPU-only GitHub runner.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: `research/velocity/requirements.lock.txt` (NumPy 2.5.5,
  SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0).
- Exact command(s): the focused validation and the held-out runs that executed
  here, plus the still-blocked production command, are in the fenced block below.

```bash
BASE=$RUNNER_TEMP/velocity
# Focused validation that ran in this environment (26 tests pass).
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q

# Expanded Groove subset (177 WAVs, HTTP range requests) and feature caches.
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" --per-session-cap 9 --resume
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --cache-only --output "$BASE/work/cache-only.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --cache-only --output "$BASE/work/cache-only.json"

# Unjittered and jitter-trained held-out runs with the reference detector.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --seeds 0 --learned-scope per-instrument --per-instrument-learned \
  --output "$BASE/work/probe-matched-reference.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 --learned-scope per-instrument --per-instrument-learned \
  --output "$BASE/work/probe-matched-reference-jitter.json"

# Blocked: production onsets require the ADTOF environment (checkpoint and
# TensorFlow/madmom absent here). Once events exist, add to either run:
#   --transcriber-events "$BASE/work/adtof-events.json"
```

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection; `--jitter-seed` (default 0) for the
  jitter draw.
- Number of runs and aggregation: three seeds per learned scope in the baseline,
  aggregated as mean and population standard deviation (ddof=0). The new matched
  and jitter runs used one seed (0), so no seed aggregate is reported for them.
- Raw artifacts and logs location: `$RUNNER_TEMP/velocity` (virtual environment,
  probe JSON and logs) outside the checkout. The compact result is committed as
  `research/velocity/results/velocity-matched-reference-jitter.json`.
- Steps for another agent to reproduce: create the pinned virtual environment,
  fetch the expanded Groove subset, generate ADTOF events with the pinned checkout
  and checkpoint, then run the command above. The feature cache can be built in
  bounded stages with `--cache-only`.
- Known nondeterminism: none observed in the unit tests. The jitter draw is seeded
  and the split/subset selection are deterministic.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 (issue #76) | reference detector precision 0.797, recall 0.381 (15,592 matched) | unchanged detector; production ADTOF still not measured |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | signed mean -22.16 ms, mean abs 28.18 ms, p50 30.30, p90 40.79, max 49.96 | detector onsets are systematically early |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 (issue #76) | 3,975 / 25,308 (19,567 detected, 40,900 truth) | unchanged detector |
| Velocity error (only with reliable truth) | Held-out MAE / RMSE / Pearson per instrument | oracle learned 17.62 / 24.48 / 0.62; matched learned 27.40 / 35.99 / 0.29 | oracle learned 17.65 / 24.50 / 0.619; matched learned 27.40 / 35.99 / 0.288; matched jitter-learned 24.07 / 32.00 / 0.361; matched heuristic 22.30 / 28.97 / 0.248 | jitter closes part, not all, of the matched gap |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage.

## Regressions

The constant and heuristic estimators are unchanged (matched MAE 37.15 and 22.30,
oracle 44.05 and 25.35). Jitter training improved the matched learned MAE from
27.40 to 24.07 but slightly worsened the oracle learned MAE from 17.65 to 17.69,
so the oracle advantage is not free. The 26 focused unit tests pass, including the
full-range histogram test, jitter determinism and development-only tests, the
cache-mismatch test, and provenance rejection for unpinned production claims. No
guard metric was weakened and no test was skipped.

## Results

The expanded Groove subset (177 recordings, matching the committed selection's
per-file SHA-256) was fetched, and both feature caches and both held-out runs
completed. **The production ADTOF transcriber is still not wired end-to-end**:
there is no pinned ADTOF checkout or `Frame_RNN_adtofAll_0` checkpoint here, and
TensorFlow/madmom are not installed. The matched view below uses the
`reference-spectral-flux` detector and is labelled non-production.

Matched view, 36 held-out recordings (support 15,592 of 19,567 detected and 40,900
truth onsets; precision 0.797, recall 0.381):

| Estimator | MAE | RMSE | macro Pearson |
| --- | --- | --- | --- |
| constant 100 | 37.15 | 43.78 | not defined |
| heuristic | 22.30 | 28.97 | 0.248 |
| learned, oracle-time training | 27.40 | 35.99 | 0.288 |
| learned, jittered training | 24.07 | 32.00 | 0.361 |

Oracle-onset held-out view for the same run: constant MAE 44.05, heuristic 25.35
(r 0.273), learned 17.65 (RMSE 24.50, r 0.619); jittered learned 17.69 (RMSE 24.36,
r 0.625).

Per-instrument matched learned results (support in parentheses):

| Instrument | Unjittered MAE / RMSE / r | Jittered MAE / RMSE / r |
| --- | --- | --- |
| crash (129) | 19.59 / 24.32 / 0.43 | 19.22 / 23.88 / 0.454 |
| hihat (2,863) | 20.11 / 25.87 / 0.17 | 18.32 / 23.41 / 0.232 |
| kick (3,890) | 23.29 / 31.38 / 0.49 | 17.58 / 25.95 / 0.643 |
| ride (1,340) | 32.06 / 40.52 / 0.23 | 31.27 / 39.24 / 0.238 |
| snare (5,395) | 33.78 / 43.50 / 0.26 | 30.67 / 38.85 / 0.390 |
| tom (1,975) | 26.01 / 31.53 / 0.14 | 22.56 / 27.57 / 0.208 |

**Oracle-versus-matched attribution.** The matched gap is not explained by
training-time jitter alone. On matched pairs the detector onset is on average
22.16 ms early (mean absolute error 28.18 ms, median 30.30 ms, p90 40.79 ms, max
49.96 ms at the matching boundary), and the detector's instrument agrees with the
matched truth instrument only 52.0% of the time (8,114 of 15,592). Recall is 38%,
so most truth onsets never reach the velocity stage. Jittered training reduces the
learned matched MAE by 3.33 and raises macro r by 0.073, which supports onset-time
mismatch as one contributor, but the remaining gap to the heuristic (1.77 MAE) and
the 52% instrument agreement and 22 ms timing bias point to detector error and
instrument mislabelling as the dominant unexplained components. This is explicit:
the gap is only partly explained by jitter; detector timing error and instrument
mislabelling remain, and the production-transcriber version of the question is
still untested.

The full-range histogram is already correct (issue #76's fix) and its test asserts
that the extreme errors +/-126 fall inside the -130..130 edges; every matched
per-instrument histogram in the new result has `histogram_out_of_range = 0`.

## Limitations

- This record contains no production-transcriber velocity evidence; the matched
  results use the non-production reference detector. The central claim about
  ADTOF is untested.
- The new runs used one seed. Seed variance for the jitter-trained model is not
  measured, and the matched metrics inherit the baseline's single learned fit.
- Onset-error and instrument-agreement statistics cover matched pairs only; the
  25,308 missed truth onsets and 3,975 false positives are counted but not
  attributed to a detector failure mode.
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
integration.** Jittered training narrows the matched-view gap (learned MAE 27.40 to
24.07, macro r 0.288 to 0.361) but the learned model is still worse than the
heuristic (22.30, r 0.248) on matched onsets, while the oracle view continues to
favour it (17.65 vs 25.35). The named remaining gap is detector onset timing
(22 ms early bias) and instrument mislabelling (52% agreement), compounded by 38%
recall. The next experiment is to run the documented command with pinned ADTOF
events, which the new provenance validation will accept only when the model id,
checkpoint hashes and dependency versions match. Adopt the learned model only if a
production-transcriber run preserves the oracle-onset MAE advantage in the matched
view. No product integration is performed in this task.
