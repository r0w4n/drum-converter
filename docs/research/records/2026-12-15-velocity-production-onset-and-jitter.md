# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** complete - production ADTOF matched view and jittered training measured on the held-out split; no product integration
- **Owner / issue:** r0w4n/drum-converter issue #83
- **Date:** 2026-12-15
- **Related decision:** none in this task. The record recommends a direction but no estimator is integrated.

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

The matched view with the non-production detector reversed the MAE ranking. The
record attributed the likely cause to training on oracle onset times while the
matched view extracts features at detected times, and recommended a production
transcriber plus jittered training before adopting the learned model. This record
replaces that matched-view baseline with the pinned production ADTOF detector and
measures the jitter comparison.

## Change

Three changes in `research/velocity/run_baseline.py` and its tests, no change to the
feature definitions, split policy or matching tolerance:

1. **Production-transcriber wiring.** `--transcriber-events PATH` feeds
   pre-computed production onsets (ADTOF) into the matched-onset view. It accepts
   the native `transcribe_adtof.py` output or a compact recording-keyed JSON, and
   raises an explicit error when a held-out recording has no events instead of
   silently skipping it. Without the flag the non-production reference detector is
   still used, and the result is labelled accordingly.
2. **Provenance enforcement.** An event file is reported as production only when it
   declares the ADTOF model id and carries the pinned checkout commit, checkpoint
   data/index SHA-256 and TensorFlow/madmom provenance. An unknown or
   unprovenanced file is clearly non-production; a file that claims ADTOF without
   the pinned provenance fails explicitly instead of being promoted.
3. **Onset diagnostics.** The matched view now reports matched onset-time error
   (signed and absolute: mean, median, p90, max) and detected-versus-truth
   instrument agreement with a confusion table, so detector timing error and
   instrument mislabelling can be separated.

Jitter training is unchanged from the previous revision of this PR: `--jitter-ms
10 20 30` re-extracts *development* onsets at shifted times and adds those rows to
learned-model training only; validation and held-out onsets are unchanged. The
feature cache stores the jitter configuration and a per-row `jitter_ms` value, and
refuses to load with a mismatched configuration.

The full-range error histogram fix from issue #76 is retained and re-verified by
the existing unit test (edges -130..130 in 10-unit bins, out-of-range count zero
for the extreme errors +/-126); no metric definition changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B; 177 selected WAVs with per-file SHA-256 in `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`; checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`; TensorFlow 2.22.0, tf-keras 2.22.0, madmom 0.17.dev0 from commit `27f032e8947204902c675e5e341a3faf5dc86dae` | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
| Transcription model | `reference-spectral-flux` (non-production plumbing) | repository reference detector in `benchmark/drum_bench/models.py`, no learned weights | repository code | baseline only (issue #76) |

Development, validation and held-out are separated by whole session; no recording
appears in more than one split. Drummers are not disjoint across splits, as in the
baseline record.

## Parameters

- Audio and features: unchanged from issue #76 (mono, 16 kHz, same onset window and
  19 features; 20 feature names including the derived fields).
- Jitter grid: `{-m, +m}` for `m in {10, 20, 30}` ms, i.e. `{-30,-20,-10,10,20,30}`.
- Jitter distribution: discrete uniform over that grid, one draw per development
  onset per replicate (`--jitter-replicates`, default 1), seeded by
  `--jitter-seed` (default 0). The unjittered row is always retained. The run used
  129,679 rows, of which 33,455 were jittered development rows.
- Jitter scope: development split only; validation and held-out rows have
  `jitter_ms = 0` and are never modified.
- Learned candidates and selection: unchanged (`Ridge(alpha=1)` and
  `GradientBoostingRegressor(200 trees, depth 3, learning rate 0.05, subsample 0.8)`,
  lower validation MAE wins; per-instrument thresholds 30 development / 10
  validation).
- Seeds: 0, 1, 2 for learned variance. The matched-onset view scores the model of
  the first seed only (`run_baseline.py` selects `learned_for_matched` from the
  first seed run), so matched values are single-seed; the jitter matched values are
  reported for seed 0 and seed 1.
- Matching: greedy one-to-one nearest detected/truth pair within 50 ms; the matched
  truth event supplies instrument and velocity truth.
- No threshold sweep and no tuning on held-out.

## Execution environment

- Code commit: `8415a9c7817e7992b62126bb6a41c803944f2649` (pinned PR head checkout);
  the trusted workflow owns the final commit.
- OS / hardware: Linux CPU-only GitHub runner.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: `research/velocity/requirements.lock.txt` (NumPy 2.5.5,
  SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0); ADTOF
  environment as pinned in `research/adtof/README.md` (TensorFlow 2.22.0,
  tf-keras 2.22.0, madmom 0.17.dev0 from the pinned commit, soxr for resampling).
- Exact command(s): the commands that produced the metrics are in the fenced block
  below.

```bash
BASE=/tmp/opencode/velocity
ADTOF_BASE=/tmp/opencode/velocity-adtof

# 1. Pinned ADTOF environment (research/adtof/README.md).
python3 -m venv "$ADTOF_BASE/venv"
"$ADTOF_BASE/venv/bin/pip" install tensorflow==2.22.0 tf_keras==2.22.0 librosa==1.0.1 \
  numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 matplotlib==3.11.2 \
  pretty_midi==0.2.11.post0 mir_eval==0.8.2 jellyfish==1.3.0 pyunpack==0.3 \
  ffmpeg-python==0.2.0 beautifulsoup4==4.15.0 soundfile==0.14.0 soxr
"$ADTOF_BASE/venv/bin/pip" install "setuptools<81" "cython<4"
"$ADTOF_BASE/venv/bin/pip" install --no-build-isolation \
  "madmom @ git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"

# 2. Bounded Groove audio subset (177 WAVs, 2.1 GB) and MIDI metadata.
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" --per-session-cap 9 --resume

# 3. ADTOF events for the 36 held-out recordings (one --audio per recording id).
"$ADTOF_BASE/venv/bin/python" research/baseline/transcribe_adtof.py \
  --adtof-root "$ADTOF_BASE/ADTOF" \
  --audio heldout00="$BASE/data/groove-subset-expanded/<session>/<file>.wav" \
  --output "$BASE/work/adtof-heldout-native.json"
# The 36 runs were keyed by held-out recording id and written to
# "$BASE/work/adtof-events.json" with the pinned provenance shown above.

# 4. Feature caches (oracle-time and jittered development rows).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --cache-only \
  --output "$BASE/work/cache-only.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 --cache-only \
  --output "$BASE/work/cache-only-jitter.json"

# 5. Oracle + production-matched view, unjittered training.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --seeds 0 1 2 \
  --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-matched-adtof.json"

# 6. Jittered training, same held-out set (seed 0, then seeds 1 and 2).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-matched-adtof-jitter-seed0.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 1 2 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-matched-adtof-jitter-seeds12.json"

# 7. Focused tests.
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
```

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection; `--jitter-seed 0` for the jitter draw.
- Number of runs and aggregation: three seeds per learned scope, aggregated as mean
  and population standard deviation (ddof=0) by `aggregate_seed_runs`. The jitter
  run was executed in two invocations (seed 0; seeds 1 and 2) because the 5-minute
  bounded command limit is shorter than three jittered seeds; the per-seed values
  are aggregated by hand in the table below and in the compact result JSON.
- Raw artifacts and logs location: `$BASE` and `$ADTOF_BASE` outside the checkout.
  Compact metrics are in `research/velocity/results/velocity-production-onset.json`;
  the full probe JSONs were scratch artifacts and are not committed.
- Steps for another agent to reproduce: follow the fenced commands. The feature
  cache can be built in bounded stages with `--cache-only`.
- Known nondeterminism: none observed. The jitter draw is seeded and the
  split/subset selection are deterministic. TensorFlow CPU inference was stable
  across the 36 recordings.

## Metrics

| Metric | Definition | Baseline (issue #76) | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 | ADTOF precision 0.725, recall 0.564 (23,074 matched of 31,836 detected / 40,900 truth); F1 0.634 | precision -0.075, recall +0.184 |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | mean signed -5.0 ms, mean abs 10.95 ms, median 7.75 ms, p90 26.5 ms, max 50 ms | measured, not previously reported |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 | 8,762 / 17,826 | fewer misses, more false positives |
| Velocity error (only with reliable truth) | Held-out MAE / RMSE / Pearson per instrument | oracle learned 17.62 / 24.48 / 0.62; matched learned 27.40 / 35.99 / 0.29 | oracle learned 17.62 / 24.48 / 0.621; matched learned 15.14 / 21.03 / 0.706 | matched MAE -12.26, matched r +0.416 |
| Instrument agreement | Detected vs truth instrument on matched pairs | not measured | 13,432 / 23,074 = 58.2% exact (ADTOF merges crash and ride) | measured, not previously reported |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage.

## Regressions

No held-out velocity regression against the production matched baseline (there was
none before this record). Relative to the oracle-onset baseline, jittered training
slightly increases oracle MAE (17.62 ± 0.03 to 17.72 ± 0.02) while slightly
increasing oracle macro r (0.621 to 0.623); the matched view is essentially
unchanged (15.14 to 15.12 MAE for seed 0, 15.19 for seed 1). The 27 focused unit
tests pass, including the full-range histogram test, jitter determinism and
development-only scope, cache mismatch, ADTOF event schemas, provenance rejection
and unknown-transcriber labelling. No guard metric was weakened and no test was
skipped.

## Results

The production ADTOF detector was wired and run on all 36 held-out recordings;
every acceptance criterion that asks for measured evidence is now backed by a
result.

### Detection and onset timing

| Quantity | Value |
| --- | --- |
| Truth onsets / detected onsets / matched | 40,900 / 31,836 / 23,074 |
| Detection precision / recall | 0.725 / 0.564 |
| Matched onset error, mean signed | -5.0 ms (ADTOF is early on average) |
| Matched onset error, mean abs / median / p90 / max | 10.95 / 7.75 / 26.5 / 50 ms |
| Instrument agreement on matched pairs | 58.2% (13,432 / 23,074) |

Instrument confusion (detected -> truth) is dominated by the ADTOF class merge:
1,855 matched events detected as `crash` are truth `ride`, and 655 as `kick` are
truth `ride`. Other large cells are `snare`->`hihat` (625), `kick`->`snare` (969),
`snare`->`kick` (767) and `hihat`->`kick` (484). The full table is in the compact
result JSON.

### Velocity on oracle vs production-matched onsets (unjittered training)

| View | constant MAE | heuristic MAE | learned per-instrument MAE | learned macro r | Support |
| --- | --- | --- | --- | --- | --- |
| Oracle onsets | 44.05 | 25.35 | 17.62 ± 0.03 | 0.621 ± 0.001 | 39,457 |
| Matched, ADTOF production | 37.87 | 23.57 | 15.14 | 0.706 | 23,074 |

Matched per-instrument learned model (seed 0):

| Instrument | MAE | RMSE | Pearson | Support |
| --- | --- | --- | --- | --- |
| crash | 16.91 | 21.16 | 0.860 | 333 |
| hihat | 15.19 | 20.51 | 0.529 | 3,863 |
| kick | 9.22 | 14.57 | 0.895 | 5,461 |
| ride | 20.07 | 24.82 | 0.659 | 3,074 |
| snare | 16.39 | 23.02 | 0.796 | 7,848 |
| tom | 17.77 | 22.16 | 0.499 | 2,495 |

### Jittered-feature training on the unchanged held-out set

| Quantity | Unjittered | Jittered (+/-10,20,30 ms) |
| --- | --- | --- |
| Oracle learned MAE (mean ± std, 3 seeds) | 17.62 ± 0.03 | 17.72 ± 0.02 |
| Oracle learned RMSE | 24.48 ± 0.02 | 24.38 ± 0.02 |
| Oracle learned macro r | 0.621 ± 0.001 | 0.623 ± 0.001 |
| Matched learned MAE (seed 0) | 15.14 | 15.12 |
| Matched learned RMSE (seed 0) | 21.03 | 20.94 |
| Matched learned macro r (seed 0) | 0.706 | 0.713 |
| Matched learned MAE (seed 1) | not measured | 15.19 |

Jittered matched per-instrument (seed 0) is crash 16.92 / hihat 15.20 / kick 8.82 /
ride 20.47 / snare 16.54 / tom 17.46 MAE with the same supports as the unjittered
table. The differences per instrument are at most 0.40 MAE (kick improves from 9.22
to 8.82; ride worsens from 20.07 to 20.47; tom improves from 17.77 to 17.46).

### Oracle-vs-matched gap: explanation

- **Detector error explained the earlier reversal.** With the non-production
  spectral-flux detector, matched learned MAE was 27.40 versus 22.30 for the
  heuristic. With production ADTOF the ranking is reversed back: learned 15.14
  versus heuristic 23.57, and the learned model also beats its own oracle MAE
  (15.14 versus 17.62). The matched subset is the set of onsets ADTOF detects and
  matches within 50 ms; ADTOF's timing error is small (10.95 ms mean absolute), so
  features are extracted close to the true hit.
- **Onset-time jitter is not the explanation.** Jittered training changes matched
  MAE by -0.02 and oracle MAE by +0.10, far below the >5 MAE reversal in issue #76.
  The jitter hypothesis is rejected: the reversal was not caused by training on
  oracle-time features.
- **Instrument mislabelling is a real but separate effect.** ADTOF agrees with
  truth instrument on only 58.2% of matched pairs, mostly because it merges crash
  and ride. The matched velocity view uses the *ground-truth* instrument of the
  matched event for both feature extraction and per-instrument model routing, so
  the velocity numbers above do not include the cost of detector mislabelling.
  Mislabelling does affect detection false positives/misses. This is the named
  remaining gap.
- **Left unexplained: why matched MAE is lower than oracle MAE.** The matched
  subset is biased towards onsets the detector finds, which tend to be strong,
  well-defined hits; the oracle set includes quieter or overlapping hits that are
  harder to score. This selection bias is consistent with the direction but was
  not isolated experimentally.

## Limitations

- Groove-only evidence: the result covers 36 held-out recordings from 21 sessions
  of one dataset of human drum performances. It does not establish generalisation
  to other genres, microphones or production mixes.
- The matched velocity view supplies the ground-truth instrument to the feature
  extractor and the per-instrument model. With ADTOF's 58.2% instrument agreement,
  real detector-routed velocity error may be higher; that is the named remaining
  gap and is not measured here.
- `extract_onset_features` searches +/-30 ms around the supplied onset for the
  peak. A +/-30 ms jitter may therefore be partly absorbed; this is consistent with
  the neutral jitter result but the realised peak shift was not measured.
- Jittered rows inflate development support, so the per-instrument support
  thresholds count them.
- The matched view is bounded by detector errors and the 50 ms tolerance, and the
  matched subset is biased towards onsets the detector finds.
- The matched view scores only the first seed's model, so its seed variance is
  only partly sampled (seed 0 and seed 1 reported).
- Groove MIDI velocity is performer MIDI velocity, not measured acoustic strike
  force.
- Drummers are not disjoint across splits, as recorded in the baseline record.
- ADTOF is CC BY-NC-SA research use under ADR-0001 and is not adopted here.
- Browser inference cost was not measured; this task has no product integration.

## Adoption recommendation

**Adopt the learned per-instrument velocity model for a future product
integration, conditional on solving instrument routing.** The learned model now
wins on both views: oracle MAE 17.62 versus 25.35 (heuristic), and production
matched MAE 15.14 versus 23.57 with macro r 0.706 versus 0.312. The earlier
matched-view reversal was a property of the non-production detector, not of
detected onsets. Do **not** add onset-time jitter to training: it is neutral at
best and slightly worsens oracle MAE. The named remaining gap before integration
is velocity estimation when instrument labels come from the detector rather than
ground truth (58.2% agreement here), plus browser inference cost. No product
integration is performed in this task.
