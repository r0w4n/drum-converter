# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** partially evaluated - pinned ADTOF onsets and the matched view ran on the 36 held-out Groove recordings for the constant, heuristic and per-instrument learned estimators, and jittered-feature training was evaluated for per-instrument seeds 0-2. The shared-scope learned runs did not complete before the run's finalization window.
- **Owner / issue:** r0w4n/drum-converter issue #83
- **Date:** 2026-12-15
- **Related decision:** the ADTOF matched evidence supports the per-instrument learned model over the heuristic; no product integration is performed.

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

The full-range error histogram fix from issue #76 is retained and re-verified by
the existing unit test (edges -130..130 in 10-unit bins, out-of-range count zero
for the extreme errors +/-126); no metric definition changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B; 177 selected WAVs with per-file SHA-256 in `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`, checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`; TensorFlow 2.22.0, tf-keras 2.22.0, madmom commit `27f032e8947204902c675e5e341a3faf5dc86dae`; executed on 36 held-out recordings (31,836 onsets) | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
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

- Code commit: `013aff0` (pinned PR head for this revision); the trusted workflow
  owns the final commit.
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
# Focused validation: unit tests (29 pass).
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q

# Production onsets: pinned ADTOF checkout and checkpoint, one batch per command.
export PYTHONPATH="$BASE/ADTOF" TF_USE_LEGACY_KERAS=1
"$BASE/venv-adtof/bin/python" research/baseline/transcribe_adtof.py \
  --adtof-root "$BASE/ADTOF" --audio "<stem>=$BASE/data/groove-subset-expanded/<wav>" \
  --output "$BASE/work/adtof-heldout-<n>.json"

# Matched-onset view and per-instrument learned models (oracle-time features).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --seeds 0 1 2 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/adtof-matched-oracle-per.json"

# Jittered training (one seed per command to stay inside the 5-minute guard).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/adtof-matched-jitter-per-s0.json"
# Repeated with --seeds 1 and --seeds 2.

# Not completed: shared-scope learned runs exceeded the 5-minute guard.
```

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection; `--jitter-seed` (default 0) for the
  jitter draw.
- Number of runs and aggregation: three seeds per learned scope in the baseline,
  aggregated as mean and population standard deviation (ddof=0). The ADTOF matched
  view used seeds 0, 1, 2 for the oracle-time per-instrument run; the jittered run
  was split into one seed per command because a three-seed run exceeded the
  5-minute guard, and its seed values are reported individually and as a mean.
- Raw artifacts and logs location: `$RUNNER_TEMP/velocity` (virtual environments,
  ADTOF outputs, feature caches and per-run JSON) outside the checkout. The compact
  aggregate is `research/velocity/results/velocity-production-onset-jitter.json`.
- Steps for another agent to reproduce: create the pinned virtual environment,
  fetch the expanded Groove subset, generate ADTOF events with the pinned checkout
  and checkpoint, then run the command above. The feature cache can be built in
  bounded stages with `--cache-only`.
- Known nondeterminism: none observed in the unit tests. The jitter draw is seeded
  and the split/subset selection are deterministic.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 (issue #76) | ADTOF precision 0.7248, recall 0.5642 (31,836 detected, 23,074 matched) | recall +0.18, precision -0.075 (different detector) |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | not summarised; every match is within the 50 ms tolerance | not measured |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 (issue #76) | ADTOF false positives 8,762; misses not directly reported (recall 0.564 implies about 17,800) | fewer misses, more false positives |
| Velocity error (only with reliable truth) | Held-out MAE / RMSE / Pearson per instrument | oracle learned 17.62 / 24.48 / 0.62; matched learned 27.40 / 35.99 / 0.29 | ADTOF matched: constant 37.87 / 44.06 / n/a; heuristic 23.57 / 29.49 / 0.312; learned per-instrument 15.14 / 21.03 / 0.706; jittered learned mean 15.154 / 20.97 / 0.709 | learned MAE -12.26 vs reference matched; jitter +0.016 vs oracle-time training |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage.

## Regressions

No guard metric was weakened and no test was skipped. The 29 focused unit tests
pass, including the full-range histogram test, the jitter determinism and
development-only tests, the cache-mismatch test and the ADTOF event-loading tests.
On the held-out ADTOF matched view the jittered per-instrument model did not
regress materially against oracle-time training (MAE 15.154 vs 15.138, +0.016;
macro Pearson 0.709 vs 0.706), but it also did not improve MAE. The shared-scope
learned comparison was not produced, so no regression statement can be made for
that scope.

## Results

The pinned ADTOF environment was built in this revision (TensorFlow 2.22.0,
tf-keras 2.22.0, madmom `27f032e`, ADTOF `b3968fb`) and the 36 held-out Groove
recordings were transcribed to **31,836 onsets**. Matching within 50 ms gave
**23,074 matched onsets** (precision 0.7248, recall 0.5642, 8,762 false
positives). The matched view supplies ground-truth instrument and velocity for the
matched event.

Matched-onset summaries (ADTOF, 36 held-out recordings, support 23,074):

| Estimator | MAE | RMSE | macro Pearson |
| --- | --- | --- | --- |
| Constant 100 | 37.87 | 44.06 | n/a |
| Heuristic (oracle-time training) | 23.57 | 29.49 | 0.312 |
| Heuristic (jittered training) | 23.57 | 29.49 | 0.312 |
| Learned per-instrument (oracle-time training) | 15.14 | 21.03 | 0.706 |
| Learned per-instrument (jittered training, mean of seeds 0-2) | 15.154 | 20.97 | 0.709 |

Learned per-instrument, oracle-time training, per instrument (support sums to
23,074):

| Instrument | Support | MAE | RMSE | Pearson |
| --- | --- | --- | --- | --- |
| crash | 333 | 16.91 | 21.16 | 0.860 |
| hihat | 3,863 | 15.19 | 20.51 | 0.529 |
| kick | 5,461 | 9.22 | 14.57 | 0.895 |
| ride | 3,074 | 20.07 | 24.82 | 0.659 |
| snare | 7,848 | 16.39 | 23.02 | 0.796 |
| tom | 2,495 | 17.77 | 22.16 | 0.499 |

Jittered training (development rows re-extracted at the seeded +/-10/20/30 ms
grid, held-out unchanged) gave per-instrument MAE 15.119 / 15.186 / 15.157 and
macro Pearson 0.713 / 0.707 / 0.707 for seeds 0 / 1 / 2, a seed MAE range of
0.067. Against oracle-time training (15.138) the jittered mean is 0.016 worse;
there is no evidence that onset-time jitter explains the earlier
reference-detector reversal.

The oracle-versus-matched comparison is now explicit: the learned per-instrument
model scores MAE 17.62 on oracle onsets and **15.14** on the ADTOF matched subset,
so the matched view is not harder for ADTOF - the earlier matched reversal
(learned 27.40 vs heuristic 22.30) was specific to the non-production
reference-spectral-flux detector. With ADTOF the learned model beats the
heuristic by 8.43 MAE (15.14 vs 23.57). Onset-time jitter contributes at most
0.02 MAE, so detector onset quality (or the matched subset it selects) explains
the reversal rather than training-time timing mismatch. Instrument mislabelling
cannot be separated because the matched view uses the ground-truth instrument of
the matched event; that component remains unexplained.

The full-range error histograms are correct in the ADTOF result: every
per-instrument histogram has `histogram_out_of_range = 0` with 10-unit bins
spanning -130..130. The shared-scope learned runs did not complete before the
finalization window, so shared learned is not reported for the matched view.

Compact results: `research/velocity/results/velocity-production-onset-jitter.json`.

## Limitations

- The shared-scope learned comparison was not completed, and the jittered run reports matched summaries per seed rather than a full per-instrument table. The ADTOF matched evidence covers constant, heuristic and per-instrument learned cells only.
- The detected-minus-truth onset error distribution was not summarised; every match is within the 50 ms tolerance. ADTOF-versus-ground-truth instrument agreement was not measured.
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

**Adopt the per-instrument learned velocity model for a future product
integration, subject to browser-cost work; do not keep the heuristic as the
default.** On the pinned ADTOF matched view the learned model beats the heuristic
by 8.43 MAE (15.14 vs 23.57) with a higher macro Pearson (0.706 vs 0.312), and
jittered training neither closes nor widens that gap materially (15.154 vs 15.138
MAE). The earlier reversal was specific to the reference detector, not to detected
onsets in general. The named remaining gaps are the unmeasured ADTOF instrument
agreement (the matched view uses ground-truth instruments), the incomplete
shared-scope comparison, and the browser latency/memory cost of the learned
models. No product integration is performed in this task.
