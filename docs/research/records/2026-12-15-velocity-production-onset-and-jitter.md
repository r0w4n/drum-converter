# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** complete - pinned ADTOF matched-onset evaluation and jittered training ran on the 36 held-out Groove recordings; compact results are committed under `research/velocity/results/`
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
   instrument agreement and a `detected->truth` confusion summary. This makes the
   timing-versus-mislabelling question answerable from a run; the measured values
   are reported in the Results section below.

The full-range error histogram fix from issue #76 is retained and re-verified by
the existing unit test (edges -130..130 in 10-unit bins, out-of-range count zero
for the extreme errors +/-126); no metric definition changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B; 177 selected WAVs with per-file SHA-256 in `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`, checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`; TensorFlow 2.22.0, tf-keras 2.22.0, madmom commit `27f032e8947204902c675e5e341a3faf5dc86dae`; ran on the held-out split in this environment | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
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
- Seeds: 0, 1, 2 for the shared learned model; the per-instrument learned model and
  the matched-onset view were run with seed 0 only (cost bound). The jitter
  configuration is a separate seeded draw documented with every result.
- Matching: greedy one-to-one nearest detected/truth pair within 50 ms; the matched
  truth event supplies instrument and velocity truth.
- No threshold sweep and no tuning on held-out.

## Execution environment

- Code commit: PR head `d877790fdc061dcdde03d4d880c1636566335439`; the trusted
  workflow owns the final commit.
- OS / hardware: Linux, 4 vCPU, CPU-only GitHub runner.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: `research/velocity/requirements.lock.txt` (NumPy 2.5.5,
  SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0). The ADTOF
  environment is pinned by `research/adtof/requirements.lock.txt` (TensorFlow
  2.22.0, tf-keras 2.22.0, madmom git `27f032e`, madmom version 0.17.dev0).
- Exact command(s): the evaluated commands are in the fenced block below. The
  ADTOF output was normalised to the compact recording-keyed schema with the
  pinned provenance before use.

```bash
BASE=$RUNNER_TEMP/velocity
ADTOF_CACHE=$RUNNER_TEMP/adtof research/adtof/bootstrap_env.sh
source "$RUNNER_TEMP/adtof/env.sh"
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" \
  --per-session-cap 9 --resume --max-new-files 200

# One model load over the 36 held-out recordings; labels run000 to run035 are
# mapped back to recording ids. One --audio LABEL=PATH argument per recording.
python research/baseline/transcribe_adtof.py --adtof-root "$ADTOF_ROOT" \
  --audio run000=<held-out wav> --output "$BASE/work/adtof-events-native.json"

# Jittered feature cache (development rows only).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --cache-only --output "$BASE/work/cache-only-jitter.json"

# Shared learned model, three seeds.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 1 2 --learned-scope shared --skip-matched \
  --output "$BASE/work/probe-shared3.json"

# Per-instrument learned model plus the matched production-onset view (seed 0).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-matched-per0.json"
```

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection; `--jitter-seed` (default 0) for the
  jitter draw.
- Number of runs and aggregation: three seeds for the shared learned model,
  aggregated as mean and population standard deviation (ddof=0); one seed for the
  per-instrument learned model and the matched view. The combined result is
  `research/velocity/results/velocity-production-onset-jitter.json` with the
  Markdown rendered by `run_baseline.render_markdown`.
- Raw artifacts and logs location: `$RUNNER_TEMP/velocity` (virtual environment,
  feature cache, ADTOF event JSON and logs) outside the checkout. Only the compact
  combined JSON/Markdown are committed.
- Steps for another agent to reproduce: create the pinned virtual environment,
  fetch the expanded Groove subset, generate ADTOF events with the pinned checkout
  and checkpoint, then run the command above. The feature cache can be built in
  bounded stages with `--cache-only`.
- Known nondeterminism: none observed in the unit tests. The jitter draw is seeded
  and the split/subset selection are deterministic.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 (issue #76) | ADTOF precision 0.725, recall 0.564, F1 0.635 (23,074 matched of 31,836 detected / 40,900 truth) | precision -0.075, recall +0.184 |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | bias -5.04 ms; mean abs 10.95 ms; median 7.75 ms; P90 26.46 ms; max 50.00 ms | measured within tolerance |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 (issue #76) | 8,762 / 17,826 | fewer misses, more false positives |
| Velocity error (only with reliable truth) | Held-out MAE / RMSE / Pearson per instrument | oracle learned 17.62 / 24.48 / 0.62; matched learned 27.40 / 35.99 / 0.29 | jittered oracle per-instrument 17.69 / 24.36 / 0.625; jittered shared 19.70 / 26.10 / 0.553; ADTOF matched per-instrument 15.12 / 20.94 / 0.713 | oracle essentially unchanged; matched MAE -12.28 and ranking no longer reversed |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage.

## Regressions

The per-instrument oracle-view MAE is 17.69 versus 17.62 in the unjittered
baseline, a 0.07 increase (slightly above the baseline's 0.03 seed std), so this
is recorded as a small regression rather than hidden. Shared learned macro MAE is
19.70. No guard metric was weakened and no test was skipped. The matched view
improves substantially on the reference-detector baseline (learned MAE 27.40 to
15.12), though the two matched subsets are not identical. The 33 velocity tests
pass, including the full-range histogram test, the jitter determinism and
development-only tests, the cache-mismatch test, the ADTOF event-loading tests
and the hand-computed onset-attribution diagnostics.

## Results

Evaluated on the 36 held-out Groove recordings with pinned ADTOF onsets and
development-only jittered training. Compact output is
`research/velocity/results/velocity-production-onset-jitter.json`.

### Detector and matched view

ADTOF produced 31,836 detected onsets against 40,900 ground-truth onsets; 23,074
were matched one-to-one within 50 ms (precision 0.725, recall 0.564, F1 0.635;
8,762 false positives and 17,826 misses). Matched onset error is small: bias
-5.04 ms, mean absolute 10.95 ms, median 7.75 ms, P90 26.46 ms, maximum 50.00 ms.
Detector instrument agreement with ground truth is only 0.582 over the 23,074
labelled matches; the largest confusions are crash->ride (1,855), kick->snare
(969) and snare->kick (767).

Matched-onset velocity error (truth instrument of the matched event):

| Estimator | support | MAE | RMSE | macro Pearson |
| --- | --- | --- | --- | --- |
| constant | 23,074 | 37.87 | 44.06 | n/a |
| heuristic | 23,074 | 23.57 | 29.49 | 0.312 |
| learned, per-instrument | 23,074 | 15.12 | 20.94 | 0.713 |

The learned model now clearly beats the heuristic in the production matched
view; the reference-detector reversal from issue #76 is not reproduced.

### Oracle view with jittered training (unchanged held-out onsets)

Shared learned model, mean over seeds 0, 1, 2 (macro MAE 19.70, RMSE 26.10,
Pearson 0.553):

| Instrument | support | MAE | RMSE | Pearson |
| --- | --- | --- | --- | --- |
| crash | 535 | 27.40 | 33.19 | 0.574 |
| hihat | 7,654 | 16.60 | 21.97 | 0.397 |
| kick | 8,473 | 16.23 | 23.01 | 0.754 |
| ride | 5,055 | 23.26 | 29.71 | 0.536 |
| snare | 14,282 | 21.52 | 28.03 | 0.722 |
| tom | 3,458 | 21.13 | 26.46 | 0.335 |

Per-instrument learned model, seed 0 (macro MAE 17.69, RMSE 24.36, Pearson
0.625):

| Instrument | support | MAE | RMSE | Pearson |
| --- | --- | --- | --- | --- |
| crash | 535 | 20.25 | 24.75 | 0.831 |
| hihat | 7,654 | 16.37 | 21.52 | 0.435 |
| kick | 8,473 | 12.33 | 20.06 | 0.815 |
| ride | 5,055 | 23.56 | 29.33 | 0.523 |
| snare | 14,282 | 18.83 | 25.89 | 0.756 |
| tom | 3,458 | 20.11 | 25.34 | 0.391 |

Matched-view per-instrument learned metrics: crash 333 / 16.92 / 21.08 / 0.867,
hihat 3,863 / 15.20 / 20.31 / 0.535, kick 5,461 / 8.82 / 14.13 / 0.901, ride
3,074 / 20.47 / 25.05 / 0.656, snare 7,848 / 16.54 / 23.10 / 0.797, tom 2,495 /
17.46 / 21.65 / 0.523 (support / MAE / RMSE / Pearson).

### Oracle versus matched, and where the gap comes from

Jittered training leaves oracle-view error essentially unchanged from the
unjittered baseline (per-instrument MAE 17.69 versus 17.62), so onset-time
jitter in training alone does not explain the earlier matched-view reversal.
With production onsets the learned model compares favourably in both views. The
matched MAE (15.12) is *lower* than the oracle MAE (17.69), which is a subset
effect, not evidence that detected onsets are better: only onsets ADTOF finds
and matches enter the matched view, and that subset is easier. Onset-time error
is modest (P90 26 ms) while instrument mislabelling is large (agreement 0.582),
but the matched velocity score uses the ground-truth instrument, so mislabelling
does not directly inflate these velocity errors; it does mean the detector's
labels are not yet validated as product inputs. The residual gap between the two
views is therefore attributed mainly to detector-driven subset selection and
detection error; the exact share of subset bias versus detector error is left
unexplained with this evidence.

## Limitations

- Per-instrument learned models and the matched view were run with one seed
  (0), so per-instrument seed variance is not measured; shared models have three
  seeds.
- `extract_onset_features` searches +/-30 ms around the supplied onset for the
  peak. Measured matched onset error has P90 26.46 ms, so a +/-30 ms jitter may
  be partly absorbed and understate the detector-timing effect; the realised
  peak shift is not measured.
- Jittered rows inflate development support, so the per-instrument support
  thresholds count them. The effect on threshold decisions is documented in the
  code but not measured.
- The matched view scores velocity with the ground-truth instrument of the
  matched event. Detector instrument agreement is 0.582, but the product path
  would have to use detected labels; this record therefore does not validate
  end-to-end product transcription.
- The matched view only contains onsets ADTOF detected and matched, so its
  velocity error is biased low relative to the oracle view and is not directly
  comparable to it.
- ADTOF's instrument vocabulary is mapped to benchmark names by
  `transcribe_adtof.py`; an agreement value therefore measures class confusion,
  not vocabulary mismatch.
- Groove MIDI velocity is performer MIDI velocity, not measured acoustic strike
  force.
- Drummers are not disjoint across splits, as recorded in the baseline record.
- ADTOF is CC BY-NC-SA research use under ADR-0001 and is not adopted here.

## Adoption recommendation

**Keep the heuristic for product integration for now and investigate one named
remaining gap: instrument labelling from the detector.** The learned
per-instrument model is clearly better when the instrument is known (oracle MAE
17.69 versus heuristic 29.89 validation; ADTOF matched MAE 15.12 versus 23.57),
so it is a strong candidate for a future integration. But the matched evaluation
supplies the ground-truth instrument, while a product would have to use ADTOF's
labels, which agree with ground truth only 58.2% of the time. Adopt the learned
model once a detected-instrument evaluation (or a better instrument classifier)
shows the advantage survives that path. No product integration is performed in
this task.
