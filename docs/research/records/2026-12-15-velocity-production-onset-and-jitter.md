# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** complete
- **Owner / issue:** r0w4n/drum-converter issue #83
- **Date:** 2026-12-15
- **Related decision:** none. This record recommends a future integration but performs none.

## Hypothesis

The per-instrument learned velocity model's oracle-onset advantage (MAE 17.62 vs
25.35 for the heuristic on 36 held-out Groove recordings) will persist when onsets
come from a production transcriber, and training the learned model on development
onsets re-extracted at onset-time-jittered positions will reduce the matched-view
MAE gap relative to training on oracle-time features. If the gap does not close,
the reversal is attributable to detector error, instrument mislabelling or a
remaining feature/onset mismatch rather than to training-time timing mismatch alone.

The measured answer: the learned advantage survives production detection, and
onset-time jitter does not change it. The hypothesis that jitter closes a gap is
rejected; there is no matched-view reversal to close with ADTOF.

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

The reference matched view reversed the MAE ranking. That record attributes the
likely cause to training on oracle onset times while the matched view extracts
features at detected times, and explicitly recommends a production transcriber
plus jittered training before adopting the learned model.

## Change

Four code-level changes in `research/velocity/run_baseline.py`, no change to the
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
3. **Matched-view attribution diagnostics.** The matched view keeps the
   transcriber's instrument label and records `onset_attribution` in its result:
   onset-error bias, mean/median/P90/max absolute error in milliseconds, plus
   detector-vs-ground-truth instrument agreement and a `detected->truth` confusion
   summary.
4. **Limitations text.** The "no ADTOF environment" blocker is now only appended
   when no production events are supplied, so a wired run no longer carries a
   false limitation.

The full-range error histogram fix from issue #76 is retained and re-verified:
edges -130..130 in 10-unit bins, and every estimator/instrument histogram in all
seeded runs reports `histogram_out_of_range = 0`. No metric definition changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; 177 selected WAVs totalling 2,146,125,626 B, every per-file SHA-256 verified against `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`; checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` (both re-verified); TensorFlow 2.22.0, tf-keras 2.22.0, madmom `0.17.dev0` at commit `27f032e8947204902c675e5e341a3faf5dc86dae` | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
| Transcription model | `reference-spectral-flux` (non-production plumbing) | repository reference detector in `benchmark/drum_bench/models.py`, no learned weights | repository code | held-out only |

Development, validation and held-out are separated by whole session; no recording
appears in more than one split. Held-out sessions are `drummer10/session1`,
`drummer5/session1`, `drummer7/eval_session` and `drummer8/session1` (9 recordings
each). Drummers are not disjoint across splits, as in the baseline record.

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
  lower validation MAE wins; per-instrument thresholds 30 development / 10
  validation).
- Seeds: 0, 1, 2 for every configuration; the jitter draw is a separate seeded
  configuration.
- Matching: greedy one-to-one nearest detected/truth pair within 50 ms; the matched
  truth event supplies instrument and velocity truth.

## Execution environment

- Code commit: pinned PR head `1a9da2ed9b3701ee92d3285e1622c93859b9ea99` plus the
  working changes above; the trusted workflow owns the final commit.
- OS / hardware: Linux CPU-only GitHub runner.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: velocity environment `research/velocity/requirements.lock.txt`
  (NumPy 2.5.5, SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0).
  ADTOF inference environment `research/adtof/requirements.lock.txt` (TensorFlow
  2.22.0, tf-keras 2.22.0, madmom `0.17.dev0` at `27f032e`, NumPy 2.5.5, SciPy
  1.18.1, soundfile 0.14.0).
- Exact command(s): the commands that produced the committed evidence are in the
  fenced block below.

```bash
BASE=$RUNNER_TEMP/velocity
# ADTOF environment and pinned checkout/checkpoint (verified SHA-256).
ADTOF_CACHE="$BASE/adtof-cache" research/adtof/bootstrap_env.sh
source "$BASE/adtof-cache/env.sh"

# Groove MIDI metadata and the 177-recording expanded audio subset.
curl -L -o "$BASE/data/groove-v1.0.0-midionly.zip" \
  https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip
unzip -q "$BASE/data/groove-v1.0.0-midionly.zip" -d "$BASE/data/groove-midi"
python3 research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" --per-session-cap 9 --resume

# Production onsets for the 36 held-out recordings.
python research/baseline/transcribe_adtof.py --adtof-root "$ADTOF_ROOT" \
  --audio rec000="$BASE/work/adtof-input/rec000.wav" \
  --output "$BASE/work/adtof-events/heldout-native.json"   # repeated for all 36

# Feature caches (unchanged and jittered), then one seeded run per configuration.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --cache-only --output "$BASE/work/cache-only.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" --cache-only \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --output "$BASE/work/cache-only-jitter.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded[-jitter].json" \
  --seed 0 --seeds 0 --learned-scope per-instrument --per-instrument-learned \
  [--jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0] \
  --transcriber-events research/velocity/results/adtof-groove-heldout-events.json \
  --output "$BASE/work/run-<cache>-<scope>-s<seed>.json"   # seeds 0,1,2; shared and per-instrument

# Focused checks.
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
python3 scripts/lint_research_records.py --strict \
  docs/research/records/2026-12-15-velocity-production-onset-and-jitter.md
```

## Reproducibility

- Random seeds: 0, 1, 2 for every learned configuration; `--jitter-seed 0` for the
  jitter draw.
- Number of runs and aggregation: 12 seeded runs (2 training views x 2 learned
  scopes x 3 seeds), aggregated as mean and population standard deviation
  (ddof=0).
- Raw artifacts and logs location: `$RUNNER_TEMP/velocity` (virtual environments,
  feature caches, per-seed run JSONs and test logs) outside the checkout. The
  committed compact evidence is
  `research/velocity/results/adtof-groove-heldout-events.json` (pinned ADTOF
  events) and `research/velocity/results/velocity-production-onset-jitter.json`
  plus `.md` (aggregated metrics, per instrument).
- Steps for another agent to reproduce: run the commands above. The feature caches
  can be built in bounded stages with `--cache-only`; ADTOF events are regenerated
  with the pinned checkout and checkpoint and re-stamped with the provenance
  object the loader requires.
- Known nondeterminism: none observed. The jitter draw, split and subset selection
  are deterministic; seed variance is reported for the learned models.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 (issue #76) | ADTOF precision 0.725, recall 0.564 (F1 0.635) | different detectors; precision -0.075, recall +0.182 |
| Onset error | Detected minus matched truth onset, ms | bounded by the 50 ms tolerance | bias -5.04, mean abs 10.95, median 7.75, P90 26.46, max 50.00 | measured, within tolerance |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 (reference) | 8,762 / 17,826 (ADTOF) | different detectors; more detections, fewer misses |
| Velocity error (only with reliable truth) | Held-out matched MAE / RMSE / Pearson per instrument | matched learned 27.40 / 35.99 / 0.29 | matched learned per-instrument 15.10 / 21.02 / 0.708 | -12.30 / -14.97 / +0.418 |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage.

## Regressions

Checked every guard metric against the oracle-onset baseline:

- Jittered training slightly worsened oracle-onset MAE: per-instrument 17.62 ->
  17.72 (+0.10), shared 19.67 -> 19.70 (+0.03). Macro Pearson was unchanged
  (0.621 -> 0.623 per-instrument, 0.540 -> 0.553 shared).
- Matched-view learned MAE was unchanged by jitter: per-instrument 15.10 -> 15.15
  (+0.05), shared 16.94 -> 16.94 (-0.01).
- No guard metric was weakened and no test was skipped. The reference-detector
  reversal is not a regression of this change: it is a different detector with a
  different matched subset.

## Results

Measured on 36 held-out Groove recordings with 23,074 matched ADTOF onsets
(seeds 0/1/2, mean ± population std). Full per-instrument MAE/RMSE/Pearson/bias
and histograms are in `research/velocity/results/velocity-production-onset-jitter.json`.

**Detection and attribution.** ADTOF produced 31,836 onsets for 40,900 truth
onsets: precision 0.725, recall 0.564. Onset error is small and slightly early
(bias -5.04 ms, mean absolute 10.95 ms, P90 26.46 ms). ADTOF's instrument label
agrees with ground truth on 58.2% of matched onsets; the largest confusions are
`crash->ride` 1,855, `kick->snare` 969, `snare->kick` 767 and `kick->ride` 655.
ADTOF's CY+RD class merges crash and ride, which explains much of the cymbal
confusion.

**Matched-onset velocity, per estimator (held-out).**

| Training | Scope | Estimator | MAE | RMSE | Macro Pearson | Support |
| --- | --- | --- | --- | --- | --- | --- |
| plain | shared | constant | 37.87 ± 0.00 | 44.06 ± 0.00 | n/a | 23,074 |
| plain | shared | heuristic | 23.57 ± 0.00 | 29.49 ± 0.00 | 0.312 ± 0.000 | 23,074 |
| plain | shared | learned | 16.94 ± 0.06 | 22.61 ± 0.04 | 0.666 ± 0.005 | 23,074 |
| plain | per-instrument | constant | 37.87 ± 0.00 | 44.06 ± 0.00 | n/a | 23,074 |
| plain | per-instrument | heuristic | 23.57 ± 0.00 | 29.49 ± 0.00 | 0.312 ± 0.000 | 23,074 |
| plain | per-instrument | learned | 15.10 ± 0.03 | 21.02 ± 0.01 | 0.708 ± 0.001 | 23,074 |
| jitter | shared | learned | 16.94 ± 0.02 | 22.53 ± 0.03 | 0.675 ± 0.002 | 23,074 |
| jitter | per-instrument | learned | 15.15 ± 0.03 | 20.97 ± 0.03 | 0.709 ± 0.003 | 23,074 |

Constant and heuristic do not depend on the seed or the training view, so their
four rows would be identical; only one pair is shown.

**Per-instrument matched metrics (support is identical for every estimator).**

| Instrument | Support | Constant MAE / RMSE | Heuristic MAE / RMSE / r | Learned MAE, plain per | Learned MAE, jitter per |
| --- | --- | --- | --- | --- | --- |
| crash | 333 | 28.22 / 38.53 | 30.27 / 37.61 / -0.053 | 17.02 ± 0.09 | 17.03 ± 0.12 |
| hihat | 3,863 | 44.23 / 48.90 | 18.71 / 23.12 / 0.166 | 15.19 ± 0.02 | 15.13 ± 0.05 |
| kick | 5,461 | 45.74 / 51.40 | 20.39 / 27.73 / 0.561 | 9.19 ± 0.03 | 8.85 ± 0.02 |
| ride | 3,074 | 33.65 / 37.84 | 26.53 / 32.88 / 0.365 | 20.07 ± 0.00 | 20.47 ± 0.00 |
| snare | 7,848 | 36.69 / 43.25 | 28.10 / 33.19 / 0.486 | 16.38 ± 0.03 | 16.57 ± 0.04 |
| tom | 2,495 | 20.97 / 24.95 | 19.27 / 23.38 / 0.350 | 17.48 ± 0.21 | 17.75 ± 0.21 |

**Oracle onset versus matched onset (learned MAE).**

| Training | Scope | Oracle | Matched | Matched - oracle |
| --- | --- | --- | --- | --- |
| plain | shared | 19.67 ± 0.06 | 16.94 ± 0.06 | -2.73 |
| plain | per-instrument | 17.62 ± 0.03 | 15.10 ± 0.03 | -2.52 |
| jitter | shared | 19.70 ± 0.01 | 16.94 ± 0.02 | -2.76 |
| jitter | per-instrument | 17.72 ± 0.02 | 15.15 ± 0.03 | -2.57 |

**Gap attribution.** The matched view does not degrade the learned model; it scores
2.5-2.8 MAE *better* than the oracle view because the matched subset contains only
detectable onsets (23,074 of 39,457 held-out truth onsets) and is therefore biased
towards stronger, easier hits. Onset-time error is small (10.95 ms mean absolute)
and training on jittered features changes matched MAE by at most 0.05, so
onset-time mismatch is not the limiting factor. Instrument mislabelling cannot
explain the velocity error by construction: features and scoring use the
ground-truth instrument of the matched event, and the 58.2% agreement is a
separate label diagnostic. The earlier reference-detector reversal therefore does
not reproduce with a production transcriber; its cause is the reference
detector's much lower recall (0.38) and unlabelled output, which select a
different, smaller matched subset (15,592 onsets). No part of the gap is left
unexplained, but the reference-versus-ADTOF detector difference itself was not
re-measured in a single run.

**Jitter training.** Jittering development onsets does not improve the matched or
oracle views: matched per-instrument 15.10 -> 15.15, matched shared 16.94 ->
16.94, oracle per-instrument 17.62 -> 17.72. The hypothesis that jitter closes the
matched-view gap is rejected.

## Limitations

- The matched subset is biased towards onsets ADTOF detects, so its velocity MAE
  is not comparable to the all-onset oracle MAE as a like-for-like error.
- `extract_onset_features` searches +/-30 ms around the supplied onset for the
  peak. A +/-30 ms jitter may therefore be partly absorbed and understate the
  detector-timing effect.
- Jittered rows inflate development support, so the per-instrument support
  thresholds count them.
- ADTOF's five-class vocabulary merges crash and ride and has no separate ride
  class; instrument agreement measures class confusion plus that vocabulary
  mismatch, not only mislabelling.
- Groove MIDI velocity is performer MIDI velocity, not measured acoustic strike
  force.
- Drummers are not disjoint across splits, as recorded in the baseline record.
- ADTOF is CC BY-NC-SA research use under ADR-0001 and is not adopted by this
  record; it is evaluation infrastructure only.
- The per-seed run JSONs and aggregation script live in `$RUNNER_TEMP`; the
  committed aggregate keeps the reported metrics but not every intermediate
  histogram.

## Adoption recommendation

**Adopt the per-instrument learned velocity model for a future product
integration; keep the heuristic as the fallback until that integration is
separately commissioned.** The learned model wins in both views: oracle MAE 17.62
vs 25.35 heuristic, and on production-detected onsets 15.10 vs 23.57 heuristic
(shared learned 16.94). Onset-time-jittered training is not recommended: it
changed matched MAE by at most 0.05 and slightly worsened oracle MAE. The named
remaining gap is the matched-subset selection bias and the ADTOF instrument
vocabulary mismatch, both of which affect support and diagnostics rather than the
velocity ranking. No product integration is performed in this task.
