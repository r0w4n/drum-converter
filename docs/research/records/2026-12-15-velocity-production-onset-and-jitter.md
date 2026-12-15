# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** complete - production ADTOF matched-onset evaluation and onset-time-jittered training measured on the unchanged held-out split
- **Owner / issue:** r0w4n/drum-converter issue #83
- **Date:** 2026-12-15
- **Related decision:** recommends the learned per-instrument velocity model for a future product integration; no product integration in this task.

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
   timing-versus-mislabelling question answerable from a run; the measured values are
   in Results.

The full-range error histogram fix from issue #76 is retained and re-verified by
the existing unit test (edges -130..130 in 10-unit bins, out-of-range count zero
for the extreme errors +/-126); no metric definition changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B; 177 selected WAVs with per-file SHA-256 in `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`, checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`; TensorFlow 2.22.0, tf-keras 2.22.0, madmom commit `27f032e8947204902c675e5e341a3faf5dc86dae` | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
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
  a separate seeded draw documented with every result. The matched-onset view
  scores the first seed's learned model by design, so its tables are seed 0 only.
  The production-matched and jittered probes in this revision ran seed 0; oracle
  three-seed variance is quoted from the expanded record.
- Matching: greedy one-to-one nearest detected/truth pair within 50 ms; the matched
  truth event supplies instrument and velocity truth.
- No threshold sweep and no tuning on held-out.

## Execution environment

- Code commit: `3d00a5837cbb405c8891b54cf06ac789d444d06d` (PR head for issue #83); the
  trusted workflow owns the final commit.
- OS / hardware: Linux CPU-only GitHub runner (4 vCPU).
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: `research/velocity/requirements.lock.txt` (NumPy 2.5.5,
  SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0) for the velocity
  pipeline, and the pinned ADTOF environment (`research/adtof/requirements.lock.txt`,
  TensorFlow 2.22.0, tf-keras 2.22.0, madmom git `27f032e`) for transcription. Both
  were bootstrapped outside the checkout under `$RUNNER_TEMP`.
- Exact command(s): the commands that produced these results are in the fenced block
  below.

```bash
BASE=$RUNNER_TEMP/velocity
ADTOF_CACHE=$RUNNER_TEMP/adtof

# 1. Pinned environments (outside the checkout).
python3 -m venv "$BASE/venv"
"$BASE/venv/bin/pip" install -r research/velocity/requirements.lock.txt
ADTOF_CACHE="$ADTOF_CACHE" research/adtof/bootstrap_env.sh
source "$ADTOF_CACHE/env.sh"

# 2. Groove MIDI metadata and the expanded 177-recording audio subset.
curl -L -o "$BASE/data/groove-v1.0.0-midionly.zip" \
  https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip
unzip -q "$BASE/data/groove-v1.0.0-midionly.zip" -d "$BASE/data/groove-midi"
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" --per-session-cap 9 --resume

# 3. Production onsets for the 36 held-out recordings, in three bounded chunks.
#    The script writes LABEL.wav into a temp dir, so labels must be slash-free:
#    use recNNN labels and restore the recording ids when merging the chunks.
mapfile -t HELDOUT < "$BASE/work/heldout_inputs.txt"   # one "recording-id=wav-path" per line
ARGS=(); i=0
for line in "${HELDOUT[@]}"; do
  ARGS+=(--audio "$(printf 'rec%03d' "$i")=${line#*=}"); i=$((i + 1))
done
for start in 0 12 24; do
  python research/baseline/transcribe_adtof.py --adtof-root "$ADTOF_ROOT" \
    "${ARGS[@]:start:12}" --output "$BASE/work/adtof-chunk$((start / 12)).json"
done
# Merge the three chunk files in order, replace each recNNN label with the
# matching recording id, and add the transcriber id plus the pinned provenance
# object (checkpoint name, checkout commit, checkpoint SHA-256 values and the
# TensorFlow/tf-keras/madmom versions listed in the model table above). The
# velocity loader validates the merged file: a missing held-out recording or a
# mismatched provenance value is an explicit error.

# 4. Unjittered production-matched probes (per-instrument and shared learned).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-adtof.json" \
  --seeds 0 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-adtof-per.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-adtof.json" \
  --seeds 0 --learned-scope shared \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-adtof-shared.json"

# 5. Onset-time-jittered training cache and matched probe.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 --cache-only \
  --output "$BASE/work/jitter-cache-only.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-adtof-jitter-per.json"
```

The merged production event file is 31,836 ADTOF events over 36 held-out
recordings, with the pinned provenance object required by the loader. Compact
result summaries are in
`research/velocity/results/velocity-production-onset-and-jitter.json`; the full
probe JSONs stayed in `$RUNNER_TEMP` because they embed per-recording rows and are
not needed for review.

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection; `--jitter-seed` (default 0) for the
  jitter draw.
- Number of runs and aggregation: three seeds per learned scope in the baseline,
  aggregated as mean and population standard deviation (ddof=0). The matched and
  jittered probes in this revision ran seed 0; the jitter draw is seeded separately.
- Raw artifacts and logs location: `$RUNNER_TEMP/velocity` (virtual environment,
  feature caches and full probe JSONs) outside the checkout. The compact shared
  summary is `research/velocity/results/velocity-production-onset-and-jitter.json`.
- Steps for another agent to reproduce: run the commands in Execution environment.
  The ADTOF checkout and checkpoint are verified by
  `research/adtof/bootstrap_env.sh`; the Groove subset is fetched with HTTP range
  requests and per-file SHA-256 in the committed selection JSON.
- Known nondeterminism: none observed in the unit tests. The jitter draw is seeded
  and the split/subset selection are deterministic.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 (issue #76) | ADTOF precision 0.725, recall 0.564, F1 0.635 (23,074 matched of 31,836 detected and 40,900 truth) | +0.20 recall, -0.07 precision |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | mean abs 10.95 ms, median 7.75 ms, P90 26.46 ms, bias -5.04 ms, max 50 ms | measured, within tolerance |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 (issue #76) | 8,762 / 17,826 | misses fall, false positives rise with the denser ADTOF output |
| Velocity error (only with reliable truth) | Held-out MAE / RMSE / Pearson per instrument | oracle learned 17.62 / 24.48 / 0.62; matched learned 27.40 / 35.99 / 0.29 | oracle per-instrument 17.65 / 24.50 / 0.619; matched per-instrument 15.14 / 21.03, shared 16.86 / 22.56, heuristic 23.57 / 29.49, constant 37.87 / 44.06; jittered matched 15.12 / 20.94 | matched learned improves 12.26 MAE over the reference-detector matched view |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage.

## Regressions

No held-out metric regression: the per-instrument learned model remains the best
estimator in both views, and the full-range histogram test still passes. In the
scope that ran, the 33 focused unit tests pass, including the full-range histogram
test, the jitter determinism and development-only tests, the cache-mismatch test,
the ADTOF event-loading tests and the hand-computed onset-attribution diagnostics.
No guard metric was weakened and no test was skipped.

## Results

The production ADTOF onsets were generated for all 36 held-out recordings with the
pinned checkpoint, so the blocked-evaluation question is now answered. Detection:
31,836 onsets detected against 40,900 ground-truth onsets, 23,074 one-to-one
matches within 50 ms (precision 0.725, recall 0.564).

### Matched-onset velocity error (seed 0)

| Estimator | MAE | RMSE | Support |
| --- | --- | --- | --- |
| constant | 37.87 | 44.06 | 23,074 |
| heuristic | 23.57 | 29.49 | 23,074 |
| shared learned | 16.86 | 22.56 | 23,074 |
| per-instrument learned | 15.14 | 21.03 | 23,074 |
| per-instrument learned, jittered training | 15.12 | 20.94 | 23,074 |

Per instrument for the per-instrument learned model:

| Instrument | Support | MAE | RMSE | Pearson | Jittered MAE | Jittered RMSE | Jittered Pearson |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crash | 333 | 16.91 | 21.16 | 0.860 | 16.92 | 21.08 | 0.867 |
| hihat | 3,863 | 15.19 | 20.51 | 0.529 | 15.20 | 20.31 | 0.535 |
| kick | 5,461 | 9.22 | 14.57 | 0.895 | 8.82 | 14.13 | 0.901 |
| ride | 3,074 | 20.07 | 24.82 | 0.659 | 20.47 | 25.05 | 0.656 |
| snare | 7,848 | 16.39 | 23.02 | 0.796 | 16.54 | 23.10 | 0.797 |
| tom | 2,495 | 17.77 | 22.16 | 0.499 | 17.46 | 21.65 | 0.523 |

### Oracle versus matched

The oracle-onset per-instrument learned model scored MAE 17.65, RMSE 24.50 and
macro Pearson 0.619 at seed 0 (the three-seed baseline is 17.62 ± 0.03). The
production-matched view scores the same model at MAE 15.14. The learned model is
therefore *not* worse on detected onsets: the earlier reversal does not reproduce
with ADTOF. The matched subset is biased towards onsets the detector finds
(23,074 of 40,900 truth events, recall 0.56), and those are easier to score than
the full held-out set.

### Explaining the gap

- **Onset-time error:** ADTOF onset error against matched truth is mean absolute
  10.95 ms, median 7.75 ms, P90 26.46 ms, bias -5.04 ms (early), maximum 50 ms.
  This is well inside the 50 ms matching tolerance and the ±30 ms feature search
  window.
- **Instrument mislabelling:** detector-versus-truth instrument agreement is
  0.582 over 23,074 labelled matches. The largest confusions are crash->ride
  (1,855), kick->snare (969), snare->kick (767), kick->ride (655), snare->hihat
  (625), crash->hihat (577), crash->snare (562), kick->hihat (484), crash->kick
  (456) and snare->ride (431). Velocity features are extracted with the
  ground-truth instrument of the matched event, so this confusion does not
  corrupt the velocity numbers; it would matter in a product that takes the
  instrument label from the detector.
- **Jittered training:** re-extracting development onsets at ±10/20/30 ms changed
  the matched MAE from 15.14 to 15.12 (RMSE 21.03 to 20.94) and the oracle MAE from
  17.654 to 17.694. Onset-time jitter in training does not close (or widen) a
  meaningful gap.
- **Conclusion:** the oracle-versus-matched reversal in the expanded record is
  explained by the non-production reference detector (recall 0.38, poor onset
  timing), not by training-time timing mismatch. With the production transcriber
  the learned advantage survives detection. The remaining unexplained/known gaps
  are detector recall (0.56), instrument agreement (0.58) and the MIDI-derived
  velocity truth.

The full-range histogram is already correct (issue #76's fix) and its test asserts
that the extreme errors +/-126 fall inside the -130..130 edges; no histogram
incompleteness remains.

## Limitations

- The matched view is biased towards onsets ADTOF detects (recall 0.564); its
  velocity MAE is not an estimate over all held-out drum hits.
- The matched view and the jittered probe ran seed 0 only, because the matched view
  scores the first seed's learned model by design. Jittered-training seed variance
  is therefore not reported; the oracle three-seed variance quoted above is from
  the expanded record.
- `extract_onset_features` searches +/-30 ms around the supplied onset for the
  peak. A +/-30 ms jitter may therefore be partly absorbed; the realised peak shift
  was not measured, which is one reason the jitter result should be read as "no
  sizeable effect", not as a tight bound.
- Jittered rows inflate development support, so per-instrument support thresholds
  count them. The effect on threshold decisions is documented in the code but not
  measured.
- The matched view scores velocity with the ground-truth instrument of the matched
  event. It records detector-vs-truth agreement (0.582), but a product that takes
  the instrument from ADTOF would additionally carry that confusion into the
  velocity features; this experiment cannot measure that extra loss.
- ADTOF's instrument vocabulary is mapped to benchmark names by
  `transcribe_adtof.py`; the agreement value therefore measures class confusion,
  not vocabulary mismatch.
- Groove MIDI velocity is performer MIDI velocity, not measured acoustic strike
  force.
- Drummers are not disjoint across splits, as recorded in the baseline record.
- ADTOF is CC BY-NC-SA research use under ADR-0001 and is not adopted here.

## Adoption recommendation

**Adopt the learned per-instrument velocity model for a future product
integration, subject to product-side review.** On the unchanged held-out split the
production-transcriber matched view gives learned MAE 15.14 versus heuristic 23.57
and constant 37.87, and the oracle-onset advantage also holds (17.65). Onset-time
jitter in training does not improve this materially (15.12), so jittered training is
not needed for adoption. The named remaining gaps are detector recall (0.564) and
instrument agreement (0.582); a product that derives instrument identity from the
transcriber should re-evaluate velocity error under that pipeline. No product
integration is performed in this task.
