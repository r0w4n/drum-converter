# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** partial - wiring and jitter training implemented and unit-tested; production ADTOF events were generated for all 177 Groove recordings and the oracle per-instrument result was reproduced, but the matched-onset and jitter runs did not complete within the per-command runtime cap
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
   timing-versus-mislabelling question answerable from a run; no matched run
   completed here, so no values are reported.

The full-range error histogram fix from issue #76 is retained and re-verified by
the existing unit test (edges -130..130 in 10-unit bins, out-of-range count zero
for the extreme errors +/-126); no metric definition changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B; 177 selected WAVs with per-file SHA-256 in `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`, checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` (both re-verified here); TensorFlow 2.22.0, tf-keras 2.22.0, madmom commit `27f032e8947204902c675e5e341a3faf5dc86dae`; events for all 177 recordings in `research/velocity/results/adtof-events-expanded.json` (83,219 events; 35 recordings shorter than 5 s zero-padded at the end) | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out for scoring; development onsets are the jitter source |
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

- Code commit: `ba5a298` (pinned base checkout for issue #83); the trusted workflow
  owns the final commit.
- OS / hardware: Linux CPU-only GitHub runner.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14.4).
- Dependencies and versions: `research/velocity/requirements.lock.txt` (NumPy 2.5.5,
  SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0). The ADTOF
  inference environment used here is pinned by `research/adtof/requirements.txt`
  (TensorFlow 2.22.0, tf-keras 2.22.0, madmom git `27f032e`); its checkpoint
  checksums were re-verified before inference.
- Exact command(s): the focused validation, ADTOF environment provisioning, subset fetch, feature cache and oracle run executed here; the matched and jitter commands did not complete (per-command runtime cap). They are listed in the fenced block below.

```bash
BASE=$RUNNER_TEMP/velocity
# Focused validation that ran in this environment (33 tests pass).
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q

# Production ADTOF environment: pinned checkout, verified checkpoint,
# TensorFlow 2.22.0 / tf-keras 2.22.0 and madmom 27f032e built from source.
git clone https://github.com/MZehren/ADTOF.git "$BASE/ADTOF"
git -C "$BASE/ADTOF" checkout b3968fb332f69b65ee07c089fc62f436503755db
python3 -m venv "$BASE/venv-adtof"
"$BASE/venv-adtof/bin/pip" install tensorflow==2.22.0 tf_keras==2.22.0 \
  librosa==1.0.1 numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 \
  matplotlib==3.11.2 pretty_midi==0.2.11.post0 mir_eval==0.8.2 jellyfish==1.3.0 \
  pyunpack==0.3 ffmpeg-python==0.2.0 beautifulsoup4==4.15.0 soundfile==0.14.0
"$BASE/venv-adtof/bin/pip" install "setuptools<81" "cython<4"
"$BASE/venv-adtof/bin/pip" install --no-build-isolation \
  "madmom @ git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"
# ADTOF inference over all 177 Groove recordings (batched); events merged to
# research/velocity/results/adtof-events-expanded.json.
TF_USE_LEGACY_KERAS=1 "$BASE/venv-adtof/bin/python" research/baseline/transcribe_adtof.py \
  --adtof-root "$BASE/ADTOF" --audio drums=rec.wav --output adtof-events.json

# Groove MIDI metadata plus the bounded, resumable 177-recording audio subset.
curl -L -o "$BASE/data/groove-v1.0.0-midionly.zip" \
  https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip
unzip -q "$BASE/data/groove-v1.0.0-midionly.zip" -d "$BASE/data/groove-midi"
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" \
  --per-session-cap 9 --resume --max-new-files 60
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --cache-only \
  --output "$BASE/work/cache-only.json"

# Oracle-only per-instrument run, seeds 0-2 (completed; reproduced 17.620 +/- 0.027).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --skip-matched \
  --seeds 0 1 2 --learned-scope per-instrument --per-instrument-learned \
  --output "$BASE/work/run-per-oracle-only.json"

# Not completed: the full matched view exceeded the 5-minute per-command cap
# twice, so no valid matched chunk was produced before the validation budget
# was exhausted. The jitter cache build and jitter run were not started.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --seed 0 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/run-per-matched-adtof.json"
```

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection; `--jitter-seed` (default 0) for the
  jitter draw.
- Number of runs and aggregation: three seeds per learned scope in the oracle run,
  aggregated as mean and population standard deviation (ddof=0). The matched and
  jitter runs were not completed, so no matched aggregate is reported.
- Raw artifacts and logs location: `$RUNNER_TEMP/velocity` (virtual environments,
  feature cache, ADTOF outputs and logs) outside the checkout. The committed
  production event file is
  [`adtof-events-expanded.json`](../../../research/velocity/results/adtof-events-expanded.json);
  no matched or jitter result JSON was produced.
- Steps for another agent to reproduce: create the pinned virtual environments,
  fetch the expanded Groove subset, generate ADTOF events with the pinned checkout
  and checkpoint, then run the matched command above in a runtime that allows it to
  finish (or add a bounded per-recording option). The feature cache can be built in
  bounded stages with `--cache-only`.
- Known nondeterminism: none observed in the unit tests. The jitter draw is seeded
  and the split/subset selection are deterministic.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 (issue #76) | not measured - matched run exceeded the per-command runtime cap | not measured |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | not measured - matched run exceeded the per-command runtime cap | not measured |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 (issue #76) | not measured - matched run exceeded the per-command runtime cap | not measured |
| Velocity error (only with reliable truth) | Held-out MAE / RMSE / Pearson per instrument | oracle learned 17.62 / 24.48 / 0.62; matched learned 27.40 / 35.99 / 0.29 | not measured - matched run exceeded the per-command runtime cap | not measured |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage.

## Regressions

No matched-view regression can be assessed because the matched run did not
complete. The oracle per-instrument result reproduced the baseline (17.620 +/-
0.027), so no oracle regression is observed. In the scope that did run, the 33
focused unit tests pass, including the full-range histogram test, the jitter
determinism and development-only tests, the cache-mismatch test, the ADTOF
event-loading tests and the hand-computed onset-attribution diagnostics. No guard
metric was weakened and no test was skipped.

## Results

The production path executed, but the matched view did not complete.

- **ADTOF environment:** the pinned checkout and checkpoint were present, and both
  checkpoint SHA-256 values matched `research/adtof/README.md` (data
  `ff611129...4779`, index `3fe35e...069f`). TensorFlow 2.22.0, tf-keras 2.22.0 and
  madmom `27f032e` were installed on Python 3.14.4.
- **Groove subset:** all 177 selected WAVs were fetched by HTTP range. The feature
  cache reproduced the baseline's 96,224 onsets (33,498 development / 23,269
  validation / 39,457 held-out), which confirms the same recording split.
- **ADTOF events:** 83,219 events across 177 recordings, committed as
  [`adtof-events-expanded.json`](../../../research/velocity/results/adtof-events-expanded.json).
  Thirty-five recordings shorter than 5 s were zero-padded at the end to satisfy
  ADTOF's context window; the file records which ones (`seconds_padded_to`).
- **Oracle reproduction:** the per-instrument learned model on ground-truth onsets
  gave held-out MAE 17.620 +/- 0.027 over seeds 0-2, matching the baseline record's
  17.62 +/- 0.03. This is a reproduction check, not new evidence about detection.
- **Matched view:** the full run exceeded the 5-minute per-command runtime cap on
  two attempts. A temporary per-recording chunking change was tried; its first
  chunks selected no held-out recordings because the slice was taken before the
  held-out filter. After that fix the validation budget was exhausted before a
  valid chunk completed. The invalid chunk outputs were discarded and the
  temporary code change was reverted. Consequently there are no matched
  precision/recall, per-instrument matched velocity, onset-attribution, jitter or
  matched seed-variance values to report.
- **Jitter training:** the jitter cache build and jittered evaluation were not
  started. Reporting jittered numbers without running them would be fabrication.

The 33 focused unit tests pass, including the full-range histogram test, the jitter
determinism and development-only tests, the cache-mismatch test, the ADTOF event
schemas and the hand-computed onset-attribution diagnostics.

## Limitations

- This record contains production-transcriber events but no matched-view
  velocity evidence. The central claim of the hypothesis is still untested.
- The matched view did not finish inside the environment's 5-minute per-command
  runtime cap. The cap, not the model or data availability, is the remaining
  blocker; a runtime that permits a longer run (or a bounded per-recording mode)
  is needed.
- Thirty-five recordings shorter than 5 s were zero-padded at the end before
  ADTOF inference. Onsets in the padded region are not real audio; the affected
  recordings are recorded in the event file.
- `extract_onset_features` searches +/-30 ms around the supplied onset for the
  peak. A +/-30 ms jitter may therefore be partly absorbed and understate the
  detector-timing effect; the realised peak shift is not measured here.
- Jittered rows inflate development support, so the per-instrument support
  thresholds count them. The effect on threshold decisions is documented in the
  code but not measured.
- The matched view scores velocity with the ground-truth instrument of the
  matched event. It also records onset error and detector-vs-truth instrument
  agreement, but no matched run completed, so timing error and mislabelling have
  not actually been separated.
- ADTOF's instrument vocabulary is mapped to benchmark names by
  `transcribe_adtof.py`; an agreement value therefore measures class confusion,
  not vocabulary mismatch.
- Groove MIDI velocity is performer MIDI velocity, not measured acoustic strike
  force.
- Drummers are not disjoint across splits, as recorded in the baseline record.
- ADTOF is CC BY-NC-SA research use under ADR-0001 and is not adopted here.

## Adoption recommendation

**Keep the heuristic for now; do not adopt the learned velocity model for product
integration.** The oracle-onset acoustic evidence favours the learned model, but
there is still no production-transcriber matched-onset evidence that the gain
survives detected onsets. The pinned ADTOF events now exist; the remaining blocker
is the per-command runtime cap, not data or model availability. The named remaining
gap is onset-time sensitivity in the matched view; the next experiment is to run
the matched command above in a longer-bounded runtime and compare oracle-time
versus jittered training on the unchanged held-out split. Adopt the learned model
only if that run preserves the oracle-onset MAE advantage in the matched view. No
product integration is performed in this task.
