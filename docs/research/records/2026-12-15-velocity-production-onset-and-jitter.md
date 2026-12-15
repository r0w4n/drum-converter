# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** complete - the pinned ADTOF transcriber was wired and evaluated on the 36 held-out Groove recordings; jittered training was evaluated on the unchanged held-out split
- **Owner / issue:** r0w4n/drum-converter issue #83
- **Date:** 2026-12-15
- **Related decision:** none. No estimator is adopted by this record and no product integration is performed.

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

The matched view reversed the MAE ranking with the non-production detector. The
record attributes the likely cause to training on oracle onset times while the
matched view extracts features at detected times, and explicitly recommends a
production transcriber plus jittered training before adopting the learned model.

## Change

Three code-level changes in `research/velocity/`, no change to the feature
definitions, split policy or matching tolerance:

1. **Production-transcriber wiring.** `--transcriber-events PATH` feeds
   pre-computed production onsets (ADTOF) into the matched-onset view. It accepts
   the native `transcribe_adtof.py` output or a compact recording-keyed JSON, and
   raises an explicit error when a held-out recording has no events instead of
   silently skipping it. The events file must declare its transcriber id; the
   ADTOF id is accepted only with the pinned provenance (checkout commit,
   checkpoint data/index SHA-256, TensorFlow/tf-keras versions and madmom commit)
   embedded in the file.
2. **Onset-time-jittered training.** `--jitter-ms 10 20 30` re-extracts
   *development* onsets at shifted times and adds those rows to learned-model
   training only. Validation and held-out onsets are unchanged. The feature cache
   stores the jitter configuration and a per-row `jitter_ms` value, and refuses to
   load with a mismatched configuration.
3. **Gap attribution.** `research/velocity/analyze_matched.py` reuses the same
   greedy 50 ms matching to report onset-timing error and ADTOF-vs-truth
   instrument agreement on the held-out split. It does not train or score
   velocity, so it cannot affect the velocity metrics.

The full-range error histogram fix from issue #76 is retained and re-verified
(edges -130..130 in 10-unit bins; every reported estimator has
`histogram_out_of_range = 0`); no metric definition changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B; 177 selected WAVs (2.0 GB fetched subset) with per-file SHA-256 in `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`; checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` (both re-verified from the clone); TensorFlow 2.22.0, tf-keras 2.22.0, madmom `0.17.dev0` at commit `27f032e8947204902c675e5e341a3faf5dc86dae` | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
| Transcription model | `reference-spectral-flux` (non-production plumbing) | repository reference detector in `benchmark/drum_bench/models.py`, no learned weights | repository code | not used for the new results |

Development, validation and held-out are separated by whole session; no recording
appears in more than one split. Drummers are not disjoint across splits, as in the
baseline record.

## Parameters

- Audio and features: unchanged from issue #76 (mono, 16 kHz, same onset window and
  19 features).
- Jitter grid: `{-m, +m}` for `m in {10, 20, 30}` ms, i.e. `{-30,-20,-10,10,20,30}`.
- Jitter distribution: discrete uniform over that grid, one draw per development
  onset per replicate (`--jitter-replicates 1`), seeded by `--jitter-seed 0`. The
  unjittered row is always retained. This produced 33,455 extra development rows
  (33,498 unjittered development rows became 66,953).
- Jitter scope: development split only; validation (23,269 rows) and held-out
  (39,457 rows) have `jitter_ms = 0` and are never modified.
- Learned candidates and selection: unchanged (`Ridge(alpha=1)` and
  `GradientBoostingRegressor(200 trees, depth 3, learning rate 0.05, subsample 0.8)`,
  lower validation MAE wins; per-instrument thresholds 30 development / 10
  validation).
- Seeds: 0, 1, 2 for learned variance; the jitter configuration is a separate
  seeded draw (seed 0).
- Matching: greedy one-to-one nearest detected/truth pair within 50 ms; the matched
  truth event supplies instrument and velocity truth.
- No threshold sweep and no tuning on held-out.

## Execution environment

- Code commit: the pinned PR head `18c21ab`; the trusted workflow owns the final
  commit.
- OS / hardware: Linux CPU-only GitHub runner (4 vCPU, 15 GB RAM).
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: `research/velocity/requirements.lock.txt` for the
  velocity scripts (NumPy 2.5.5, SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0,
  pytest 9.2.0); a separate ADTOF environment from `research/adtof/requirements.txt`
  (TensorFlow 2.22.0, tf-keras 2.22.0, madmom git `27f032e`, soxr 1.2.0).
- Exact command(s): the commands that produced the reported results are in the
  fenced block below. `$BASE` is a scratch directory outside the checkout
  (`$RUNNER_TEMP/v83` in this run).

```bash
BASE=$RUNNER_TEMP/v83
# ADTOF environment (research/adtof/README.md) with the pinned checkout and checkpoint.
git clone https://github.com/MZehren/ADTOF.git "$BASE/ADTOF"
git -C "$BASE/ADTOF" checkout b3968fb332f69b65ee07c089fc62f436503755db
python3 -m venv "$BASE/venv-adtof"
"$BASE/venv-adtof/bin/pip" install tensorflow==2.22.0 tf_keras==2.22.0 \
  librosa==1.0.1 numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 matplotlib==3.11.2 \
  pretty_midi==0.2.11.post0 mir_eval==0.8.2 jellyfish==1.3.0 pyunpack==0.3 \
  ffmpeg-python==0.2.0 beautifulsoup4==4.15.0 soundfile==0.14.0 soxr==1.2.0
"$BASE/venv-adtof/bin/pip" install "setuptools<81" "cython<4"
"$BASE/venv-adtof/bin/pip" install --no-build-isolation \
  "madmom @ git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"

# Groove MIDI metadata and the bounded expanded audio subset (repeat --resume).
curl -L -o "$BASE/data/groove-v1.0.0-midionly.zip" \
  https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" --per-session-cap 9 --resume

# ADTOF events for the 36 held-out recordings (native output augmented with the
# pinned transcriber id and provenance; see research/velocity/README.md).
"$BASE/venv-adtof/bin/python" research/baseline/transcribe_adtof.py \
  --adtof-root "$BASE/ADTOF" --audio <held-out recordings> --output "$BASE/work/adtof-native.json"

# Feature caches: unjittered and jittered (development only).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --cache-only --output "$BASE/work/cache-only.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --cache-only --output "$BASE/work/cache-only-jitter.json"

# Four matched probes: {unjittered, jittered} x {shared, per-instrument}, seeds 0 1 2.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --seeds 0 1 2 --learned-scope shared \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-matched-adtof-shared.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --seeds 0 1 2 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-matched-adtof-per.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 1 2 --learned-scope shared \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-matched-adtof-jitter-shared.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 1 2 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-matched-adtof-jitter-per.json"

# Gap attribution: onset timing and ADTOF-vs-truth instrument agreement.
"$BASE/venv/bin/python" research/velocity/analyze_matched.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/matched-attribution.json"

# Focused validation.
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
```

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection; `--jitter-seed 0` for the jitter
  draw.
- Number of runs and aggregation: three seeds per learned scope, aggregated as mean
  and population standard deviation (ddof=0). Four probes total (two caches times
  two learned scopes).
- Raw artifacts and logs location: `$RUNNER_TEMP/v83` (virtual environments, feature
  caches, probe JSONs, native ADTOF output) outside the checkout. The compact
  committed result is
  `research/velocity/results/velocity-production-onset-adtof.json` (28 KB,
  containing detection counts, per-estimator summaries, per-instrument metrics and
  the attribution summary).
- Steps for another agent to reproduce: run the commands above. The native ADTOF
  output must be augmented with the pinned transcriber id and provenance before
  `--transcriber-events` accepts it; `load_transcriber_events` refuses unpinned
  events by design.
- Known nondeterminism: the jitter draw is seeded and the split/subset selection
  are deterministic. Seed variance for the learned models is reported below.

## Metrics

| Metric | Definition | Baseline (issue #76) | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 | ADTOF precision 0.725, recall 0.564 (F1 0.635) | +0.186 recall, -0.075 precision |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance, not separately reported | signed mean -5.04 ms, median -5.76 ms; absolute p90 26.46 ms, max 50 ms (23,074 pairs) | measured |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 | 8,762 / 17,826 (31,836 detected, 40,900 truth, 23,074 matched) | fewer misses, more false positives |
| Velocity error (only with reliable truth) | Held-out MAE / RMSE / Pearson per instrument | oracle learned 17.62 / 24.48 / 0.62; matched learned 27.40 / 35.99 / 0.29 | oracle per-instrument learned 17.62 / 24.48 / 0.62; ADTOF-matched per-instrument learned 15.14 / 21.04 / 0.706 | matched MAE -12.26 vs the reference detector |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage. All reported
error histograms use the full -130..130 edges and have zero out-of-range counts.

## Regressions

No held-out velocity regression was observed on oracle onsets: the per-instrument
learned MAE is 17.620 ± 0.027, identical to the issue #76 baseline (17.62 ± 0.03),
and the shared learned MAE is 19.666 ± 0.060. Jittered training slightly worsened
the oracle view (per-instrument 17.723 ± 0.025, shared 19.699 ± 0.010), a ~0.10 MAE
increase that is larger than the seed standard deviation but small in absolute
terms; it did not improve the matched view meaningfully (see Results). The 29
focused unit tests pass, including the full-range histogram test, jitter
determinism and development-only scope, cache mismatch and ADTOF event loading. No
guard metric was weakened and no test was skipped.

## Results

**Detector.** Pinned ADTOF found 31,836 onsets for 40,900 held-out truth onsets;
23,074 were matched one-to-one within 50 ms (precision 0.725, recall 0.564). All 36
held-out recordings had events; none were missing.

**Velocity, oracle versus ADTOF-matched (mean ± std across seeds).** The learned
advantage does survive production detected onsets; unlike the reference detector,
ADTOF does not reverse the MAE ranking.

| Estimator | Oracle MAE | ADTOF-matched MAE | Oracle macro r | Matched macro r |
| --- | --- | --- | --- | --- |
| Constant 100 | 44.05 | 37.87 | n/a | n/a |
| Heuristic | 25.35 | 23.57 | 0.273 | 0.312 |
| Learned shared | 19.67 ± 0.06 | 16.86 | 0.540 ± 0.006 | 0.673 |
| Learned per-instrument | 17.62 ± 0.03 | 15.14 | 0.621 ± 0.001 | 0.706 |

Matched support is 23,074 for every estimator. Matched RMSE is 44.06 (constant),
29.49 (heuristic), 22.56 (shared) and 21.04 (per-instrument). The matched MAE is
lower than the oracle MAE because matching keeps only the onsets the detector found,
a subset biased towards easier, high-amplitude events; it is not evidence that
detected onsets are better than true onsets.

**Per-instrument, ADTOF-matched, per-instrument learned (support / MAE / RMSE / r).**

| Instrument | Unjittered training | Jittered training |
| --- | --- | --- |
| crash | 333 / 16.91 / 21.16 / 0.86 | 333 / 16.92 / 21.08 / 0.87 |
| hihat | 3,863 / 15.19 / 20.51 / 0.53 | 3,863 / 15.20 / 20.31 / 0.54 |
| kick | 5,461 / 9.22 / 14.57 / 0.89 | 5,461 / 8.82 / 14.13 / 0.90 |
| ride | 3,074 / 20.07 / 24.82 / 0.66 | 3,074 / 20.47 / 25.05 / 0.66 |
| snare | 7,848 / 16.39 / 23.02 / 0.80 | 7,848 / 16.54 / 23.10 / 0.80 |
| tom | 2,495 / 17.77 / 22.16 / 0.50 | 2,495 / 17.46 / 21.65 / 0.52 |

**Jittered-feature training.** Jitter changed the matched per-instrument MAE from
15.138 to 15.119 (-0.019, well inside seed noise) and the matched shared MAE from
16.862 to 16.921 (+0.059); oracle MAE worsened from 17.620 to 17.723
(per-instrument) and from 19.666 to 19.699 (shared). Jitter does not close a
matched-view gap because there is no reversal to close with ADTOF, and it slightly
hurts the oracle view. A plausible reason is documented in Limitations: the feature
extractor searches ±30 ms around the supplied onset for the peak, so ±30 ms jitter
is partly absorbed.

**Oracle-vs-matched gap and its attribution.** The gap is not a degradation of the
learned model under detection: matched MAE (15.14) is below oracle MAE (17.62) on
the biased matched subset. Two measured factors explain the remaining difference:

- *Onset timing*: matched-pair error is small (signed median -5.76 ms, absolute
  p90 26.46 ms, all within the 50 ms tolerance), so timing error alone does not
  explain the velocity error.
- *Instrument identity*: ADTOF's instrument label agrees with the matched truth
  instrument on only 58.2% of pairs (13,432 / 23,074): crash 41.7% (139 / 333),
  hihat 51.6% (1,992 / 3,863), kick 67.0% (3,659 / 5,461), ride 0.0% (0 / 3,074),
  snare 73.3% (5,756 / 7,848), tom 75.6% (1,886 / 2,495). ADTOF merges crash and
  ride into one class, so ride is never identified.

The matched velocity view deliberately uses the truth instrument of the matched
event, so this confusion does not affect the reported velocity metrics - but it
does mean the results do not establish that a product using ADTOF instrument labels
would obtain them. The detector's instrument confusion, not onset-time jitter, is
the named remaining gap.

## Limitations

- The matched view is bounded by detector precision/recall and the 50 ms tolerance,
  and the matched subset is biased towards onsets the detector finds.
- The matched view uses the ground-truth instrument of the matched event, so it
  cannot measure the velocity impact of ADTOF's 58% instrument agreement; that is
  the named remaining gap.
- `extract_onset_features` searches ±30 ms around the supplied onset for the peak,
  so ±30 ms jitter may be partly absorbed and understate the detector-timing
  effect. The realised peak shift is not measured.
- Jittered rows inflate development support, so per-instrument support thresholds
  count them.
- Only one jitter draw (seed 0) was evaluated; the three learned seeds cover model
  variance, not jitter-draw variance.
- Groove velocity is MIDI-derived performer velocity, not measured acoustic force.
- Drummers are not disjoint across splits, as recorded in the baseline record.
- ADTOF is CC BY-NC-SA research use under ADR-0001 and is not adopted here; no audio
  or weights are committed.

## Adoption recommendation

**Adopt the per-instrument learned velocity model for a future product
integration, conditional on reliable instrument identity from the transcriber;
keep the heuristic in the product until that condition is met.** The production
ADTOF matched view preserves and strengthens the learned advantage (matched MAE
15.14 vs 23.57 heuristic, macro r 0.706 vs 0.312), and jittered training is not
worthwhile (no matched improvement, slight oracle degradation). The named remaining
gap is detector instrument confusion - especially crash/ride - which the matched
view masks by using truth instrument labels. No product integration is performed in
this task.
