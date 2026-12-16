# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** complete for the bounded run - ADTOF matched-onset metrics and jittered training were measured on the unchanged 36-recording held-out split. Two cells were not run within the bounded command budget: the shared-learned matched view and the seed-2 jittered matched view.
- **Owner / issue:** r0w4n/drum-converter issue #83
- **Date:** 2026-12-15
- **Related decision:** none. No estimator is adopted by this record; the recommendation is recorded below.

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

Three code-level changes in `research/velocity/run_baseline.py`, no change to the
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
3. **Matched-view attribution diagnostics.** The matched view now keeps the
   transcriber's instrument label (it previously reduced events to onset times)
   and records `onset_attribution` in its result: onset-error bias, mean/median/
   P90/max absolute error in milliseconds, plus detector-vs-ground-truth
   instrument agreement and a `detected->truth` confusion summary.

The full-range error histogram fix from issue #76 is retained and re-verified by
the existing unit test (edges -130..130 in 10-unit bins, out-of-range count zero
for the extreme errors +/-126); no metric definition changed.

This revision adds measured evidence, not code: the PR head already contained the
wiring and jitter/training paths, and the runs below exercise them end to end.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B; 177 selected WAVs with per-file SHA-256 in `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`, checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`; TensorFlow 2.22.0, tf-keras 2.22.0, madmom `27f032e8947204902c675e5e341a3faf5dc86dae` (0.17.dev0). Bootstrapped in this environment by `research/adtof/bootstrap_env.sh`; 31,836 held-out events produced. | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
| Transcription model | `reference-spectral-flux` (non-production plumbing) | repository reference detector in `benchmark/drum_bench/models.py`, no learned weights | repository code | not used in the measured matched view |

Development, validation and held-out are separated by whole session; no recording
appears in more than one split. Drummers are not disjoint across splits, as in the
baseline record.

## Parameters

- Audio and features: unchanged from issue #76 (mono, 16 kHz, same onset window and
  19 features).
- Jitter grid: `{-m, +m}` for `m in {10, 20, 30}` ms, i.e. `{-30,-20,-10,10,20,30}`.
- Jitter distribution: discrete uniform over that grid, one draw per development
  onset per replicate (`--jitter-replicates 1`), seeded by `--jitter-seed 0`. The
  unjittered row is always retained. The jittered cache has 129,679 rows, of which
  96,224 are unjittered.
- Jitter scope: development split only; validation and held-out rows have
  `jitter_ms = 0` and are never modified.
- Learned candidates and selection: unchanged (`Ridge(alpha=1)` and
  `GradientBoostingRegressor(200 trees, depth 3, learning rate 0.05, subsample 0.8)`,
  lower validation MAE wins; per-instrument thresholds 30 development / 10
  validation).
- Seeds: 0, 1, 2 for the unjittered learned variance; the jittered matched view was
  completed for seeds 0 and 1 only, and the jittered oracle for seeds 0 and 1.
- Matching: greedy one-to-one nearest detected/truth pair within 50 ms; the matched
  truth event supplies instrument and velocity truth.
- No threshold sweep and no tuning on held-out.

## Execution environment

- Code commit: PR head `b84b02a3c18250a72d3c7b0bf7e1990a24c75cc3` (pinned snapshot);
  the trusted workflow owns the final commit.
- OS / hardware: Linux, CPU-only GitHub runner, 4 vCPU, 15 GiB RAM.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: `research/velocity/requirements.lock.txt` (NumPy 2.5.5,
  SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0). The ADTOF
  environment is pinned by `research/adtof/requirements.lock.txt` (TensorFlow
  2.22.0, tf-keras 2.22.0, madmom git `27f032e`).
- Exact command(s): the runs that produced the measured evidence are in the
  fenced block below.

```bash
BASE=$RUNNER_TEMP/velocity
# 1. Pinned ADTOF environment and checkpoint (verified by bootstrap_env.sh).
ADTOF_CACHE=$RUNNER_TEMP/adtof research/adtof/bootstrap_env.sh
# 2. Bounded Groove audio subset (177 WAVs) from the 5.1 GB archive.
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" \
  --per-session-cap 9 --resume
# 3. ADTOF events for the 36 held-out WAVs (chunked to stay inside the command
#    budget, then merged into adtof-events.json with the pinned provenance).
source "$RUNNER_TEMP/adtof/env.sh"
python research/baseline/transcribe_adtof.py --adtof-root "$ADTOF_ROOT" \
  --audio "<recording-id>=<wav>" ... --output "$BASE/work/adtof-chunks/chunkNN.json"
# 4. Feature caches.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --cache-only \
  --output "$BASE/work/cache-only.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" --cache-only \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --output "$BASE/work/cache-only-jitter.json"
# 5. Unjittered per-instrument training plus ADTOF matched view.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --seeds 0 1 2 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/run-unjittered-per-adtof.json"
# 6. Jittered per-instrument training plus ADTOF matched view, one seed per run.
for SEED in 0 1; do
  "$BASE/venv/bin/python" research/velocity/run_baseline.py \
    --groove-dir "$BASE/data/groove-subset-expanded" \
    --groove-midi-root "$BASE/data/groove-midi/groove" \
    --cache "$BASE/work/features-expanded-jitter.json" \
    --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
    --seed "$SEED" --learned-scope per-instrument --per-instrument-learned \
    --transcriber-events "$BASE/work/adtof-events.json" \
    --output "$BASE/work/run-jittered-per-adtof-seed${SEED}.json"
done
```

## Reproducibility

- Random seeds: 0, 1, 2 for unjittered learned selection; `--jitter-seed 0` for the
  jitter draw; jittered matched runs for seeds 0 and 1.
- Number of runs and aggregation: three seeds for the unjittered oracle,
  aggregated as mean and population standard deviation (ddof=0); one seed per
  jittered run. The matched view uses the first learned seed of its run, so the
  jittered matched variance is across the two completed seed runs.
- Raw artifacts and logs location: `$RUNNER_TEMP/velocity/work` (feature caches,
  per-run JSON, ADTOF chunk outputs) outside the checkout. The compact summary is
  committed at
  `research/velocity/results/velocity-production-onset-jitter.json`; no audio or
  weights are committed.
- Steps for another agent to reproduce: bootstrap the ADTOF and velocity
  environments, fetch the expanded Groove subset, generate ADTOF events for the
  held-out recordings, then run the commands above. The merged events file must
  carry the pinned provenance object for `load_transcriber_events` to accept it.
- Known nondeterminism: TensorFlow CPU inference can vary slightly with thread
  count; the held-out detection counts were identical across all runs here
  (31,836 detected, 23,074 matched).

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 (issue #76) | ADTOF precision 0.7248, recall 0.5642, F1 0.6344 | +0.184 recall, -0.075 precision |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | bias -5.04 ms, mean abs 10.95 ms, median 7.75 ms, P90 26.46 ms, max 50.0 ms | measured |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 (issue #76) | 8,762 / 17,826 | more detections, fewer misses |
| Velocity error (only with reliable truth) | Held-out MAE / RMSE / Pearson per instrument | oracle learned 17.62 / 24.48 / 0.62; matched learned 27.40 / 35.99 / 0.29 | oracle learned 17.62 / 24.48 / 0.62; matched per-instrument learned 15.14 / 21.03 / 0.71 | matched MAE -12.26 vs the reference-detector baseline (different detector) |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage.

## Regressions

The unjittered oracle per-instrument result reproduces the issue #76 baseline
(MAE 17.620 ± 0.027, macro r 0.621 ± 0.001), so no baseline drift was introduced by
the new code. Jittered training is slightly worse on the oracle view (MAE 17.694
and 17.755 for seeds 0 and 1) and essentially unchanged on the matched view
(15.119 and 15.186 versus 15.138). No guard metric was weakened and no test was
skipped. The full-range histogram remains correct: every per-instrument matched
estimator reports `histogram_out_of_range = 0`.

## Results

**Matched production view (ADTOF, 36 held-out recordings).** Detection:
31,836 detected onsets against 40,900 held-out truth onsets, 23,074 matched
within 50 ms (precision 0.7248, recall 0.5642). Onset attribution over the
matched pairs: bias -5.04 ms (ADTOF is early on average), mean absolute error
10.95 ms, median 7.75 ms, P90 26.46 ms. The detector-vs-truth instrument
agreement was 0.5821 over 23,074 labelled pairs; the largest confusions were
`crash->ride` (1,855), `kick->snare` (969), `snare->kick` (767),
`kick->ride` (655) and `snare->hihat` (625).

| Matched estimator | support | MAE | RMSE | macro Pearson |
| --- | --- | --- | --- | --- |
| constant 100 | 23,074 | 37.867 | 44.061 | n/a |
| heuristic | 23,074 | 23.568 | 29.492 | 0.312 |
| per-instrument learned, unjittered | 23,074 | 15.138 | 21.035 | 0.706 |
| per-instrument learned, jittered seed 0 | 23,074 | 15.119 | 20.940 | 0.713 |
| per-instrument learned, jittered seed 1 | 23,074 | 15.186 | 21.011 | 0.707 |

Per-instrument matched velocity error for the per-instrument learned model
(unjittered / jittered seed 0), support in parentheses:

| Instrument | support | unjittered MAE | unjittered RMSE | unjittered r | jittered MAE | jittered RMSE | jittered r |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crash | 333 | 16.905 | 21.159 | 0.860 | 16.920 | 21.076 | 0.867 |
| hihat | 3,863 | 15.190 | 20.506 | 0.529 | 15.200 | 20.310 | 0.535 |
| kick | 5,461 | 9.222 | 14.571 | 0.895 | 8.821 | 14.128 | 0.901 |
| ride | 3,074 | 20.066 | 24.823 | 0.659 | 20.466 | 25.052 | 0.656 |
| snare | 7,848 | 16.386 | 23.015 | 0.796 | 16.544 | 23.101 | 0.797 |
| tom | 2,495 | 17.772 | 22.161 | 0.499 | 17.463 | 21.646 | 0.523 |

**Oracle view (unchanged held-out split).** Per-instrument learned, three seeds:
MAE 17.620 ± 0.027, RMSE 24.476 ± 0.020, macro r 0.621 ± 0.001. Per instrument
(mean over seeds): crash 20.180 (535), hihat 16.411 (7,654), kick 12.490 (8,473),
ride 23.608 (5,055), snare 18.464 (14,282), tom 20.232 (3,458). Jittered training
gave MAE 17.694 (seed 0) and 17.755 (seed 1), RMSE 24.364 and 24.405, macro r
0.625 and 0.622.

**Oracle versus matched.** The learned model's advantage over the heuristic
survives production detection: 15.14 vs 23.57 MAE in the matched view, in the
same direction as the oracle view (17.62 vs 25.35). The earlier reversal
(27.40 vs 22.30) was specific to the non-production spectral-flux detector and is
not reproduced with ADTOF. The matched MAE is lower than the oracle MAE because
the matched subset is biased toward onsets the detector finds, so the two
absolute values are not directly comparable; the within-view estimator ranking is
the valid comparison.

**Does jitter close the gap?** No material gap remains in the matched ranking to
close. Jittered training changed matched MAE by -0.02 (seed 0) and +0.05 (seed 1),
improved RMSE by about 0.06 and macro r by about 0.004 on average, and slightly
worsened the oracle MAE. The timing error it targets (mean 10.95 ms) is therefore
not the dominant residual error; the remaining error is better explained by the
matched-subset bias and by instrument labelling, which the matched view does not
exercise because it still uses the matched ground-truth instrument.

## Limitations

- The matched view still scores velocity with the ground-truth instrument of the
  matched event. It now records onset error and detector-vs-truth agreement, but
  it does not measure what happens when the product uses the detected instrument;
  with 0.582 agreement that is a real remaining gap.
- ADTOF's `CY+RD` class merges crash and ride and is mapped to `crash`, so much of
  the `crash->ride` confusion is a vocabulary projection, not a model error.
- The matched subset is biased toward onsets the detector finds (precision 0.725,
  recall 0.564), so matched MAE is optimistic relative to oracle MAE.
- `extract_onset_features` searches +/-30 ms around the supplied onset for the
  peak, so +/-30 ms jitter may be partly absorbed and understate detector timing
  error.
- Jittered rows inflate development support, so per-instrument support thresholds
  count them.
- The shared-learned estimator in the matched view and the seed-2 jittered matched
  view were not run: the bounded command budget was exhausted. Jittered matched
  variance is therefore across two seeds, not three.
- Groove MIDI velocity is performer MIDI velocity, not measured acoustic strike
  force.
- Drummers are not disjoint across splits, as recorded in the baseline record.
- ADTOF is CC BY-NC-SA research use under ADR-0001 and is not adopted here.

## Adoption recommendation

**Adopt the per-instrument learned velocity model for a future product
integration, contingent on re-evaluating it with detector-supplied instrument
labels.** The production matched-onset evidence now agrees with the oracle view:
learned 15.14 MAE versus heuristic 23.57, with the advantage present for every
instrument. Onset-time jitter is not the lever - it leaves both views essentially
unchanged - so the named remaining gap is instrument attribution, not onset
timing. The next experiment should feed ADTOF's instrument labels (not the matched
ground truth) into the feature and scoring path and measure the velocity loss that
the 0.582 agreement actually causes. No product integration is performed in this
task.
