# Experiment: expanded Groove MIDI evidence for velocity estimation

- **Status:** complete (expanded acoustic evidence; production-transcriber view blocked)
- **Owner / issue:** r0w4n/drum-converter issue #76
- **Date:** 2026-12-15
- **Related decision:** none. No estimator is adopted by this record.

## Hypothesis

On real acoustic drum-kit audio, a per-instrument learned velocity model trained on
audio features will beat the per-instrument calibrated onset-amplitude heuristic on
held-out recordings, and the gain will persist when onsets come from a transcription
model instead of ground-truth onsets. The 2026-12-14 baseline could not test this:
its Groove held-out split had only 150 onsets and matched-onset support of 70, and it
found the heuristic sufficient.

## Baseline

The reference is the 2026-12-14 velocity baseline in
[`2026-12-14-velocity-estimation-baseline.md`](2026-12-14-velocity-estimation-baseline.md),
produced by the same `research/velocity/` scripts with the same 19 audio features,
the same three estimator families (constant 100, per-instrument linear heuristic,
shared learned regressor) and the same 50 ms one-to-one matched-onset view. On its
24-recording Groove subset validation MAE was essentially flat and slightly favoured
the learned model (constant 30.39, heuristic 33.27, learned 30.15), and the learned
model won on the 150-onset held-out split (heuristic 24.86 vs learned 19.38 MAE, macro
r 0.11 vs 0.37). Because the held-out set was tiny and the heuristic was worse than
the constant on validation, that result was reported as inconclusive.

## Change

One variable changes: the acoustic evidence. The Groove subset grows from 24 to 177
recordings (21 whole sessions, 9 drummers; 36 held-out recordings across 4 held-out
sessions and 4 drummers) and the learned family gains per-instrument models plus a
three-seed variance estimate. The heuristic, constant reference, features, split
policy and matching tolerance are unchanged. The error histogram edges are also
corrected to cover the full possible velocity-error range (see Metrics), which is a
measurement fix, not a change to MAE/RMSE/Pearson.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI metadata `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive <https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0.zip>, content length 5,111,599,714 B, read by HTTP range; 177 selected WAVs with per-file SHA-256 in [`groove-subset-expanded-selection.json`](../../../research/velocity/results/groove-subset-expanded-selection.json) | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` (from the 2026-12-14 record; payload unavailable here, so not re-run) | CC BY 4.0 | reused committed manifest in the prior record |
| Transcription model | `reference-spectral-flux` (non-production plumbing) | repository reference detector in `benchmark/drum_bench/models.py`; no learned weights | repository code | held-out only, matched to ground truth |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production candidate) | blocked: no pinned ADTOF checkout (`MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`) or `Frame_RNN_adtofAll_0` checkpoint is present, and TensorFlow/madmom are not in the pinned velocity environment | CC BY-NC-SA 4.0 (from prior feasibility record) | not run |

Development, validation and held-out are separated by whole session and no recording
appears in more than one split. Drummers are not held out as a group: for example
`drummer5` contributes a validation session and a held-out session, and `drummer7`
contributes development and held-out sessions. This is recorded as a leakage risk in
Limitations.

## Parameters

- Audio: mono, resampled to 16 kHz; same onset window, spectral frame and 19 features
  as the 2026-12-14 baseline.
- Subset selection: at most 9 recordings per session, evenly spaced over each
  session's duration-sorted order (deterministic and model-independent); audio is
  never committed.
- Split: sorted session name index `% 5` -> development (index 0/2/3), validation (1/4)
  as implemented by `assign_groove_splits`; 21 sessions give 13 development, 4
  validation and 4 held-out sessions.
- Learned candidates: `Ridge(alpha=1)` and `GradientBoostingRegressor(200 trees,
  depth 3, learning rate 0.05, subsample 0.8)`; the lower validation MAE is selected
  on validation data only, never on held-out.
- Per-instrument models: trained only when an instrument has at least 30 development
  and 10 validation onsets, otherwise the shared model is used and the fallback is
  recorded. All six instruments (kick, snare, hihat, tom, ride, crash) cleared both
  thresholds, so there were no fallbacks in this run.
- Seeds: 0, 1, 2 for the learned selection; the matched-onset view uses seed 0 only.
- Matching: greedy one-to-one nearest detected/truth onset pair within 50 ms.
- No threshold sweep and no tuning on held-out.

## Execution environment

- Code commit: pinned base `4d954edd21547c1c4f805ef3fd6afdb99f05d055`; the results
  were produced from the preserved issue #76 checkpoint `786e1a4` plus any later
  `research/velocity/` changes (the trusted workflow owns the final commit).
- OS / hardware: Linux CPU-only GitHub runner.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: [`research/velocity/requirements.lock.txt`](../../../research/velocity/requirements.lock.txt)
  (NumPy 2.5.5, SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0).
- Exact command(s): the bounded, reproducible sequence is in the fenced block below.

```bash
BASE=$RUNNER_TEMP/velocity
# Bounded, resumable subset fetch, repeated with --resume until selection.json is written.
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" \
  --per-session-cap 9 --resume --max-new-files 60
# Feature cache (bounded).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --cache-only \
  --output "$BASE/work/cache-only.json"
# Shared learned model, three seeds.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --seeds 0 1 2 \
  --learned-scope shared --skip-matched --output "$BASE/work/probe-shared3.json"
# Per-instrument learned models, three seeds.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --seeds 0 1 2 \
  --learned-scope per-instrument --per-instrument-learned --skip-matched \
  --output "$BASE/work/probe-per.json"
# Matched-onset secondary view, per-instrument, seed 0.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --seeds 0 \
  --learned-scope per-instrument --per-instrument-learned \
  --output "$BASE/work/probe-matched-per.json"
# The committed JSON is the documented concatenation of the three stage outputs:
# learned.shared from the shared stage, learned.per_instrument from the
# per-instrument stage, matched_onsets from the matched stage and seeds=[0,1,2];
# the Markdown is rendered by run_baseline.render_markdown(merged).
# Focused test suite.
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
```

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection; 0 for the matched-onset view.
- Number of runs and aggregation: three seeds per learned scope, aggregated as mean
  and population standard deviation (ddof=0) for held-out MAE, RMSE and Pearson r per
  instrument and macro. The matched-onset view is a single seed.
- Raw artifacts and logs location: `$RUNNER_TEMP/velocity` (feature cache, stage JSON,
  fetch log) outside the checkout. Committed artifacts are
  [`velocity-expanded.json`](../../../research/velocity/results/velocity-expanded.json),
  [`velocity-expanded.md`](../../../research/velocity/results/velocity-expanded.md) and
  [`groove-subset-expanded-selection.json`](../../../research/velocity/results/groove-subset-expanded-selection.json).
- Steps for another agent to reproduce: run the commands above in order; repeat the
  fetch with `--resume` until `selection.json` exists, then run the three bounded
  stages and merge them.
- Known nondeterminism: none observed. The gradient-boosting candidate is seeded and
  the split and subset selection are deterministic; seed variance is therefore small
  but nonzero.

## Metrics

- **MAE** and **RMSE** in MIDI velocity units (1-127).
- **Pearson r** per instrument, undefined (`null`) when either side has zero variance
  or fewer than two samples.
- **Support**: held-out onsets per instrument.
- **Error histogram**: prediction minus truth, fixed 10-unit bins from -130 to 130.
  Both predictions and truth are clipped to 1-127 by the estimators, so the extreme
  possible errors are +/-126 and no error can fall outside the histogram. The JSON
  records a per-instrument `histogram_out_of_range` count (0 for every estimator
  here); the 2026-12-14 edges only covered -60..60.
- **Matched onset**: greedy one-to-one nearest matching within 50 ms; the matched
  ground-truth event supplies the instrument and velocity truth, while the detector
  supplies onset time.
- Summary MAE/RMSE are support-weighted across instruments; macro r averages the
  defined per-instrument correlations.

| Metric | Definition | Baseline (2026-12-14) | Change (this record) | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | Groove precision 0.71, recall 0.45 | precision 0.80, recall 0.38 | recall lower on the larger, more varied subset |
| Onset error | Detected minus matched truth onset | within the 50 ms match tolerance | within the 50 ms match tolerance | not measured separately (matching tolerance bounds it) |
| False positives / misses | Detected but unmatched / truth but undetected | 28 / 84 on Groove | 3,975 / 25,308 | larger absolute counts because the held-out set is 36 recordings |
| Velocity error (reliable MIDI truth) | Held-out MAE / RMSE / Pearson | Groove learned 19.38 / 25.36 / 0.37 (150 onsets) | per-instrument learned 17.62 / 24.48 / 0.62 (39,457 onsets) | MAE -1.76, macro r +0.25 |
| SDR / SI-SDR | Separation quality | not applicable | not applicable | no separation stage in this experiment |
| Residual drums / non-drum damage | Separation artefacts | not applicable | not applicable | no separation stage in this experiment |
| Latency / peak memory / model size | Browser cost | not measured | not measured | out of scope for this research task |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | no browser inference in this task |

## Regressions

- The learned model is worse than the heuristic in the matched-onset view: MAE 27.40
  vs 22.30, RMSE 35.99 vs 28.97, although macro r is slightly higher (0.29 vs 0.25).
  Per instrument the learned model is worse for kick, snare and tom and better for
  crash, hihat and ride.
- The heuristic improves on the constant on the acoustic validation split (29.88 vs
  37.47 MAE) and on the matched view (22.30 vs 37.15), so there is no
  heuristic-vs-constant regression to record here.
- No guard metric is weakened: the full-range histogram fix only adds information and
  the existing unit tests still pass.

## Results

Subset: 177 recordings from 21 sessions by 9 drummers (107 development / 34
validation / 36 held-out); 96,224 onsets (33,498 / 23,269 / 39,457). All 177 audio
files have a recorded SHA-256; no audio is committed.

Held-out comparison (oracle onsets, never used for fitting or selection):

| Estimator | Validation MAE | Held-out MAE | Held-out RMSE | Held-out macro r |
| --- | --- | --- | --- | --- |
| constant 100 | 37.47 | 44.05 | 50.51 | n/a |
| heuristic | 29.88 | 25.35 | 31.40 | 0.27 |
| learned shared (3 seeds) | 24.08 | 19.67 ± 0.06 | 26.21 ± 0.05 | 0.54 ± 0.01 |
| learned per-instrument (3 seeds) | 22.66 | **17.62 ± 0.03** | **24.48 ± 0.02** | **0.62 ± 0.00** |

Validation MAE is for seed 0; held-out columns are mean ± population std over seeds
0-2. Per-instrument held-out metrics for the per-instrument learned model (mean ± std over
seeds 0-2; the support is identical for every estimator):

| Instrument | Support | constant MAE | heuristic MAE | learned MAE | learned RMSE | learned r |
| --- | --- | --- | --- | --- | --- | --- |
| crash | 535 | 31.71 | 31.65 | 20.18 ± 0.06 | 24.75 ± 0.14 | 0.83 ± 0.00 |
| hihat | 7,654 | 44.13 | 18.42 | 16.41 ± 0.02 | 21.79 ± 0.03 | 0.43 ± 0.00 |
| kick | 8,473 | 54.62 | 23.27 | 12.49 ± 0.03 | 20.30 ± 0.03 | 0.81 ± 0.00 |
| ride | 5,055 | 35.17 | 27.54 | 23.61 ± 0.00 | 29.69 ± 0.00 | 0.52 ± 0.00 |
| snare | 14,282 | 46.49 | 30.20 | 18.46 ± 0.02 | 25.71 ± 0.02 | 0.76 ± 0.00 |
| tom | 3,458 | 22.77 | 21.62 | 20.23 ± 0.14 | 25.72 ± 0.12 | 0.38 ± 0.01 |

Seed variance (macro, population std): shared MAE 19.67 ± 0.06, RMSE 26.21 ± 0.05,
r 0.54 ± 0.01; per-instrument MAE 17.62 ± 0.03, RMSE 24.48 ± 0.02, r 0.62 ± 0.00.
Per-instrument variance is in the JSON; the largest per-instrument MAE std is 0.14
(tom) and the smallest is 0.00 (ride).

Full-range error histogram, aggregated over instruments (held-out; per-instrument
histograms are in the JSON). Out-of-range counts are zero for all three estimators:

| Error bin | constant | heuristic | learned per-instrument |
| --- | --- | --- | --- |
| -130..-120 | 0 | 9 | 3 |
| -120..-110 | 0 | 9 | 3 |
| -110..-100 | 0 | 23 | 27 |
| -100..-90 | 0 | 35 | 131 |
| -90..-80 | 0 | 73 | 205 |
| -80..-70 | 0 | 243 | 253 |
| -70..-60 | 0 | 819 | 338 |
| -60..-50 | 0 | 1,448 | 487 |
| -50..-40 | 0 | 1,653 | 699 |
| -40..-30 | 0 | 2,131 | 1,063 |
| -30..-20 | 5,328 | 2,488 | 1,858 |
| -20..-10 | 1,087 | 3,472 | 3,348 |
| -10..0 | 1,379 | 3,907 | 6,640 |
| 0..10 | 1,755 | 5,519 | 9,729 |
| 10..20 | 2,505 | 5,452 | 6,874 |
| 20..30 | 3,248 | 4,774 | 4,167 |
| 30..40 | 3,367 | 3,349 | 1,964 |
| 40..50 | 3,837 | 2,122 | 889 |
| 50..60 | 4,982 | 1,103 | 414 |
| 60..70 | 5,153 | 471 | 191 |
| 70..80 | 2,838 | 281 | 93 |
| 80..90 | 2,593 | 75 | 39 |
| 90..100 | 1,385 | 1 | 35 |
| 100..110 | 0 | 0 | 6 |
| 110..120 | 0 | 0 | 1 |

Matched-onset secondary view (`reference-spectral-flux`, seed 0, held-out): 15,592
matched of 19,567 detected and 40,900 truth onsets (precision 0.80, recall 0.38).
The truth count includes all velocity-bearing MIDI events; the 39,457 oracle-onset
support excludes events whose canonical instrument/window is not used by the primary
table.

| Estimator | Matched MAE | Matched RMSE | Matched macro r |
| --- | --- | --- | --- |
| constant 100 | 37.15 | 43.78 | n/a |
| heuristic | **22.30** | **28.97** | 0.25 |
| learned per-instrument | 27.40 | 35.99 | **0.29** |

Acoustic versus synthetic comparison (held-out MAE; the synthetic row is the
2026-12-14 BabySlakh result, re-used because the payload is not present here):

| Dataset | Audio | heuristic | learned shared | learned per-instrument |
| --- | --- | --- | --- | --- |
| BabySlakh | synthesised from MIDI | 17.08 | 16.13 | not run |
| Groove MIDI (expanded) | real acoustic drums | 25.35 | 19.67 | 17.62 |

Key observations:

- With accurate onsets the learned model is now clearly ahead on real acoustic audio:
  per-instrument MAE 17.62 vs 25.35 for the heuristic (a 30% reduction) and macro r
  0.62 vs 0.27, with negligible seed variance. This is the opposite of the 2026-12-14
  inconclusive result and is consistent across all six instruments.
- The synthetic dataset still shows only a ~1 MAE learned gain, while the acoustic
  dataset shows a much larger one. That is plausible because the heuristic's linear
  peak-amplitude calibration is a better fit for synthesised MIDI rendering than for
  real drums, but it also warns that the synthetic result should not be used to
  predict acoustic behaviour.
- The matched-onset view does not confirm the gain: the learned model has higher MAE
  than the heuristic when onset times come from the non-production detector, though
  its macro correlation is slightly higher. The detector has recall 0.38, so this
  view is biased towards easily detected onsets and is bounded by 50 ms timing error.
- The production transcriber could not be run: the exact blocker is the absence of a
  pinned ADTOF checkout/checkpoint and TensorFlow/madmom in the environment. The
  reference detector is plumbing, not production evidence.

## Limitations

- Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic
  strike force; conclusions about "loudness" transfer only as far as the MIDI-to-audio
  mapping holds.
- Whole sessions are split, but drummers are not disjoint across splits (drummer1,
  drummer5, drummer6, drummer7 and drummer8 appear in more than one split). Held-out
  recordings still span four drummers, but a drummer-level leakage component cannot
  be excluded.
- The held-out split is large in onsets (39,457) but comes from four sessions, so
  session-level variation is only partly sampled. Development is 13 sessions.
- Per-instrument support thresholds (30 development, 10 validation) are a judgement
  call; all instruments cleared them here, so the fallback path is untested on real
  data.
- No hyperparameter search beyond two candidate estimators, and no calibration of the
  learned model for detected-onset timing jitter. Training uses oracle onset times
  while the matched view extracts features at detected times, which is the most
  likely explanation for the matched-view reversal.
- The matched-onset view uses the non-production `reference-spectral-flux` detector;
  its recall (0.38) and the 50 ms tolerance bound the secondary scores and bias the
  matched subset. ADTOF could not be evaluated, so no production-transcriber claim is
  made.
- The synthetic comparison re-uses the 2026-12-14 BabySlakh numbers; the BabySlakh
  payload was not available in this environment, so it was not re-run with the
  per-instrument code or the corrected histogram edges.
- Browser latency, memory and model size were not measured; these are small models
  (a linear model or a 200-tree GBR) but that is an expectation, not a measurement.

## Adoption recommendation

**Learned model justified for velocity estimation from accurate onsets; not yet
justified for product integration.** The per-instrument learned model beats the
calibrated heuristic on 36 held-out acoustic recordings across four drummers with
negligible seed variance (MAE 17.62 ± 0.03 vs 25.35, macro r 0.62 vs 0.27). However,
the matched-onset view with the only available detector reverses the MAE ranking
(27.40 vs 22.30), and the production transcriber is blocked. The acoustic evidence is
therefore no longer "thin", but it is not yet evidence that the gain survives the
product's detected-onset pipeline.

**Next experiment:** wire a production transcriber (ADTOF with pinned weights, or the
permissive Omnizart alternative) into the matched-onset view and re-run it; in
parallel, train the learned model on onset-time-jittered features and check whether
the matched-view MAE gap closes. Adopt the learned model only if the matched view with
a production transcriber preserves the oracle-onset gain.
