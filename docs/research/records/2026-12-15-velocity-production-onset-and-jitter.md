# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** complete - pinned ADTOF wired into the matched-onset view; matched and jittered held-out evaluation reported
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

The full-range error histogram fix from issue #76 is retained and re-verified: the
matched runs report `histogram_out_of_range = 0` for every estimator and instrument.
No metric definition changed.

This revision also executed the evaluation that the previous revision could not:
the pinned ADTOF environment and the expanded Groove audio subset were available
in this run. No new model or metric code was added.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B; 177 selected WAVs, every SHA-256 re-fetched and equal to [`groove-subset-expanded-selection.json`](../../../research/velocity/results/groove-subset-expanded-selection.json) | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`, checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`; TensorFlow 2.22.0, tf-keras 2.22.0, madmom commit `27f032e8947204902c675e5e341a3faf5dc86dae` (madmom 0.17.dev0) | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
| Transcription model | `reference-spectral-flux` (non-production plumbing) | repository reference detector in `benchmark/drum_bench/models.py`, no learned weights | repository code | held-out only (prior record) |

Development, validation and held-out are separated by whole session; no recording
appears in more than one split. Drummers are not disjoint across splits, as in the
baseline record. The re-fetched 177 audio files reproduce the committed selection
exactly, and the unjittered feature table reproduces the prior 96,224 rows
(33,498 / 23,269 / 39,457).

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
- Seeds: 0, 1, 2 for learned variance in the unjittered baseline and matched view;
  the jittered model is reported for seed 0 (see Limitations).
- Matching: greedy one-to-one nearest detected/truth pair within 50 ms; the matched
  truth event supplies instrument and velocity truth.
- No threshold sweep and no tuning on held-out.

## Execution environment

- Code commit: `ae651e4` (pinned PR head for this revision); the trusted workflow
  owns the final commit.
- OS / hardware: Linux CPU-only GitHub runner.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: velocity environment per
  `research/velocity/requirements.lock.txt` (NumPy 2.5.5, SciPy 1.16.3,
  soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0); ADTOF environment per
  `research/adtof/requirements.txt` (TensorFlow 2.22.0, tf-keras 2.22.0, madmom git
  `27f032e`, NumPy 2.5.5).
- Exact command(s): the commands that produced the committed results are in the
  fenced block below. Scratch paths are outside the checkout.

```bash
BASE=/tmp/opencode/velocity

# 1. Pinned ADTOF environment (see research/adtof/README.md):
#    git clone https://github.com/MZehren/ADTOF.git
#    git -C ADTOF checkout b3968fb332f69b65ee07c089fc62f436503755db
#    pip install -r research/adtof/requirements.txt (TensorFlow 2.22.0, tf-keras 2.22.0, madmom 27f032e)

# 2. Groove MIDI metadata and the expanded audio subset (HTTP range requests).
curl -L -o "$BASE/data/groove-v1.0.0-midionly.zip" \
  https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip
unzip -q "$BASE/data/groove-v1.0.0-midionly.zip" -d "$BASE/data/groove-midi-structured"
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" \
  --per-session-cap 9 --resume

# 3. ADTOF onsets for the 36 held-out recordings (run in bounded chunks).
"$BASE/venv-adtof/bin/python" research/baseline/transcribe_adtof.py \
  --adtof-root "$BASE/ADTOF" \
  --audio h0000=drummer10/session1/7_jazz-swing_215_beat_4-4.wav \
  --audio h0001=drummer10/session1/8_jazz-swing_215_beat_4-4.wav \
  --output "$BASE/work/adtof-chunk-00.json"
# Repeat --audio for every recording in the chunk (eight per invocation here).
# Chunk outputs are merged by recording id and tagged with the pinned provenance
# required by --transcriber-events ($BASE/work/adtof-heldout-events.json).

# 4. Unjittered feature cache (177 recordings, 96,224 rows).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi-structured/groove" \
  --cache "$BASE/work/features-expanded.json" --cache-only \
  --output "$BASE/work/cache-only.json"

# 5. Matched-onset view with pinned ADTOF events, per-instrument and shared.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi-structured/groove" \
  --cache "$BASE/work/features-expanded.json" --seeds 0 1 2 \
  --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-heldout-events.json" \
  --output "$BASE/work/matched-adtof-per.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi-structured/groove" \
  --cache "$BASE/work/features-expanded.json" --seeds 0 1 2 \
  --learned-scope shared \
  --transcriber-events "$BASE/work/adtof-heldout-events.json" \
  --output "$BASE/work/matched-adtof-shared.json"

# 6. Jittered feature cache (development rows only) and seed-0 matched run.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi-structured/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 --cache-only \
  --output "$BASE/work/cache-only-jitter.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi-structured/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 --seeds 0 \
  --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-heldout-events.json" \
  --output "$BASE/work/matched-adtof-jitter-per-seed0.json"

# Focused test suite.
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
```

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection in the unjittered views; 0 for the
  jittered model (`--jitter-seed 0` for the jitter draw, `--seeds 0` for learned
  selection).
- Number of runs and aggregation: three seeds per learned scope for unjittered
  oracle and matched views, aggregated as mean and population standard deviation
  (ddof=0). The jittered run is one seed; it is compared as a point estimate and no
  seed variance is claimed for it.
- Raw artifacts and logs location: `$BASE` outside the checkout (feature caches,
  ADTOF chunk outputs, per-run JSON). Committed artifacts are
  [`velocity-production-onset-and-jitter.json`](../../../research/velocity/results/velocity-production-onset-and-jitter.json)
  and this record. The 2.1 GB audio subset and the ADTOF weights are not committed.
- Steps for another agent to reproduce: install the two pinned environments, fetch
  the expanded subset with `--resume`, run ADTOF over the 36 held-out recordings,
  merge and tag the events, then run the cache and evaluation commands above.
- Known nondeterminism: none observed. The jitter draw is seeded, the split and
  subset selection are deterministic, and the learned models are seeded; the
  reproduced oracle metrics match the prior record exactly (17.620 ± 0.027 MAE).

## Metrics

| Metric | Definition | Baseline (issue #76) | Change (this record) | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 | ADTOF precision 0.725, recall 0.564 (23,074 matched of 31,836 detected / 40,900 truth) | production detector trades precision for substantially higher recall |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | mean -5.04 ms, median -5.76 ms, MAE 10.95 ms, p90 26.46 ms; 62.0% within 10 ms, 85.6% within 20 ms | measured, slight early bias |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 | 8,762 / 17,826 | fewer misses, more detected events |
| Instrument agreement | ADTOF class vs ground-truth class of the matched event | not measured | 13,432 / 23,074 = 58.2% | measured; ADTOF merges crash and ride |
| Velocity error (reliable MIDI truth) | Held-out MAE / RMSE / Pearson per instrument | oracle learned 17.62 / 24.48 / 0.62; matched learned 27.40 / 35.99 / 0.29 | oracle learned 17.62 / 24.48 / 0.62; matched per-instrument learned 15.14 / 21.03 / 0.71; matched shared learned 16.86 / 22.56 / 0.67 | matched learned MAE -12.26 vs the prior matched view |
| Jittered training | Oracle and matched MAE with development-only jitter | not run | oracle 17.69 / 24.36 / 0.63 (seed 0); matched 15.12 / 20.94 / 0.71 (seed 0) | oracle MAE +0.07, matched MAE -0.02 vs unjittered |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage. ADTOF peak
RSS during inference was about 1.3-2.9 GiB per chunk on CPU.

## Regressions

- No velocity regression: the learned per-instrument model now beats the heuristic
  in the production matched view (MAE 15.14 vs 23.57), reversing the prior
  non-production matched result (27.40 vs 22.30). The prior reversal is therefore a
  property of the reference spectral-flux detector, not of the learned model.
- The jittered model is slightly worse than the unjittered model on oracle MAE
  (17.69 vs 17.62) and marginally better on matched MAE (15.12 vs 15.14); both
  differences are within or near the unjittered three-seed spread (MAE std 0.03),
  so no jitter benefit is claimed.
- Detection recall is 0.564: about 44% of held-out truth onsets are missed, and the
  matched subset is biased towards onsets ADTOF finds. Matched MAE must not be read
  as an all-onset MAE.
- No guard metric was weakened and no test was skipped.

## Results

Subset and environment: 177 recordings (107 development / 34 validation / 36
held-out), 96,224 unjittered feature rows; the jittered cache has 129,679 rows
(96,224 unjittered + 33,455 jittered; 43 jittered rows were dropped because a
feature was NaN at the shifted position). ADTOF produced 31,836 detected onsets over
the 36 held-out recordings.

### Matched-onset view with pinned ADTOF

| Estimator | MAE | RMSE | Macro r | Support |
| --- | --- | --- | --- | --- |
| constant 100 | 37.87 | 44.06 | n/a | 23,074 |
| heuristic | 23.57 | 29.49 | 0.31 | 23,074 |
| learned shared (3 seeds, seed 0 used for matched) | 16.86 | 22.56 | 0.67 | 23,074 |
| learned per-instrument (3 seeds, seed 0 used for matched) | **15.14** | **21.03** | **0.71** | 23,074 |

Per-instrument matched metrics (ADTOF onsets, support identical for every
estimator):

| Instrument | Support | constant MAE | heuristic MAE | learned MAE | learned RMSE | learned r |
| --- | --- | --- | --- | --- | --- | --- |
| crash | 333 | 28.22 | 30.27 | 16.91 | 21.16 | 0.86 |
| hihat | 3,863 | 44.23 | 18.71 | 15.19 | 20.51 | 0.53 |
| kick | 5,461 | 45.74 | 20.39 | 9.22 | 14.57 | 0.89 |
| ride | 3,074 | 33.65 | 26.53 | 20.07 | 24.82 | 0.66 |
| snare | 7,848 | 36.69 | 28.10 | 16.39 | 23.02 | 0.80 |
| tom | 2,495 | 20.97 | 19.27 | 17.77 | 22.16 | 0.50 |

### Oracle view and jittered training

| Training | View | MAE | RMSE | Macro r | Seeds |
| --- | --- | --- | --- | --- | --- |
| unjittered | oracle | 17.62 ± 0.03 | 24.48 ± 0.02 | 0.62 ± 0.00 | 0,1,2 |
| jittered (±10/20/30 ms) | oracle | 17.69 | 24.36 | 0.63 | 0 |
| unjittered | matched ADTOF | 15.14 | 21.03 | 0.71 | 0 (learned object of the 3-seed run) |
| jittered (±10/20/30 ms) | matched ADTOF | 15.12 | 20.94 | 0.71 | 0 |

Per-instrument jittered matched MAE / RMSE / r: crash 16.92 / 21.08 / 0.87,
hihat 15.20 / 20.31 / 0.54, kick 8.82 / 14.13 / 0.90, ride 20.47 / 25.05 / 0.66,
snare 16.54 / 23.10 / 0.80, tom 17.46 / 21.65 / 0.52 (all seed 0).

### Oracle versus matched

The prior matched-view reversal is **explained by detector error**, not by
training-time onset jitter:

- ADTOF onsets are within 10.95 ms MAE of the matched truth (p90 26.46 ms), and the
  learned advantage survives them: matched MAE 15.14 is even lower than oracle MAE
  17.62, while the heuristic stays at 23.57. With the reference spectral-flux
  detector the learned model was 27.40 vs heuristic 22.30.
- Jittered training changes the matched MAE by -0.02 and the oracle MAE by +0.07,
  so onset-time jitter does not explain the earlier gap.
- Instrument mislabelling is substantial (58.2% agreement; ride is labelled crash
  in 1,855 of 3,074 matched ride events because ADTOF merges CY+RD, and snare/kick
  are confused in both directions). It does not affect the matched velocity table,
  which conditions on the ground-truth instrument of the matched event, but it is a
  real product risk for any pipeline that uses detector instrument labels.
- The matched view scores only detected onsets (precision 0.725, recall 0.564), so
  its lower MAE is partly selection bias towards easily detected hits; it is not an
  all-onset estimate.

## Limitations

- The jittered model is reported for seed 0 only. The three-seed jitter run exceeded
  the environment's five-minute command bound; no jitter seed variance is claimed.
- `extract_onset_features` searches +/-30 ms around the supplied onset for the
  peak, so +/-30 ms jitter may be partly absorbed and understate detector timing
  error; the realised peak shift is not measured.
- Jittered rows inflate development support, so per-instrument support thresholds
  count them.
- The matched view uses the ground-truth instrument of the matched event. ADTOF
  instrument agreement is only 58.2% (crash/ride merged, snare/kick confusion), so
  velocity accuracy with detector-predicted instruments remains unmeasured.
- Detection recall is 0.564; missed onsets carry no velocity estimate.
- Groove MIDI velocity is performer MIDI velocity, not measured acoustic strike
  force.
- Drummers are not disjoint across splits, as recorded in the baseline record.
- ADTOF is CC BY-NC-SA research use under ADR-0001 and is not adopted as a product
  dependency by this record.

## Adoption recommendation

**Adopt the per-instrument learned velocity model for a future product
integration; do not keep the heuristic as the primary estimator.** In both the
oracle view (MAE 17.62 vs 25.35) and the pinned-ADTOF matched view (MAE 15.14 vs
23.57, macro r 0.71 vs 0.31) the learned per-instrument model is clearly better,
and the earlier matched-view reversal is explained by the non-production detector.
Keep the heuristic as the fallback for instruments below the support thresholds.
The named remaining gap before integration is detector instrument classification:
ADTOF agrees with ground truth on only 58.2% of matched events, so the next
experiment should re-score velocity using ADTOF-predicted instruments (and a
non-merged cymbal taxonomy) rather than ground-truth instruments. No product
integration is performed in this task.
