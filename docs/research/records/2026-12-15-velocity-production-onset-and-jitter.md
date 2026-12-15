# Experiment: production-transcriber matched onsets and onset-time-jittered velocity training

- **Status:** complete (production ADTOF matched view and jittered training evaluated on the unchanged held-out split)
- **Owner / issue:** r0w4n/drum-converter issue #83
- **Date:** 2026-12-15
- **Related decision:** none. No estimator is adopted or integrated by this record.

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

The full-range error histogram fix from issue #76 is retained: edges span
-130..130 in 10-unit bins, covering the extreme possible errors +/-126, and the
existing unit test asserts the extreme errors fall inside the edges. No metric
definition changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI (audio + MIDI) | MIDI `groove-v1.0.0-midionly.zip` SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio archive content length 5,111,599,714 B, read by HTTP range requests; 177 selected WAVs with per-file SHA-256 in `research/velocity/results/groove-subset-expanded-selection.json` | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings (whole sessions) |
| Dataset | BabySlakh (synthetic comparison only) | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | committed manifest split; not re-run here |
| Separation model | none | not applicable - no separation stage in this experiment | not applicable | not applicable |
| Transcription model | ADTOF `Frame_RNN-adtofAll` fold 0 (production) | checkout `MZehren/ADTOF` commit `b3968fb332f69b65ee07c089fc62f436503755db`; checkpoint `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`; TensorFlow 2.22.0, tf-keras 2.22.0, madmom commit `27f032e8947204902c675e5e341a3faf5dc86dae` | CC BY-NC-SA 4.0 (research use under ADR-0001; no adoption) | held-out only |
| Transcription model | `reference-spectral-flux` (non-production plumbing) | repository reference detector in `benchmark/drum_bench/models.py`, no learned weights | repository code | held-out only |

Development, validation and held-out are separated by whole session; no recording
appears in more than one split. Drummers are not disjoint across splits, as in the
baseline record.

## Parameters

- Audio and features: unchanged from issue #76 (mono, 16 kHz, same onset window and
  19 features).
- Jitter grid: `{-m, +m}` for `m in {10, 20, 30}` ms, i.e. `{-30,-20,-10,10,20,30}`.
- Jitter distribution: discrete uniform over that grid, one draw per development
  onset per replicate (`--jitter-replicates 1`), seeded by `--jitter-seed 0`. The
  unjittered row is always retained.
- Jitter scope: development split only; validation and held-out rows have
  `jitter_ms = 0` and are never modified. The jittered table has 129,679 rows
  (33,455 jittered) versus 96,224 unjittered rows.
- Learned candidates and selection: unchanged (`Ridge(alpha=1)` and
  `GradientBoostingRegressor(200 trees, depth 3, learning rate 0.05, subsample 0.8)`,
  lower validation MAE wins; per-instrument thresholds 30 development / 10
  validation).
- Seeds: 0, 1, 2 for learned variance. The matched-onset view uses seed 0 only.
- Matching: greedy one-to-one nearest detected/truth pair within 50 ms; the matched
  truth event supplies instrument and velocity truth.
- No threshold sweep and no tuning on held-out.

## Execution environment

- Code commit: pinned PR snapshot `72cc04f406e1287d09f4b6e1ee58c3172e57a86f`;
  the trusted workflow owns the final commit.
- OS / hardware: Linux CPU-only GitHub runner.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU (Python 3.14 virtual environments).
- Dependencies and versions: `research/velocity/requirements.lock.txt` (NumPy 2.5.5,
  SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0) for the velocity
  scripts; the ADTOF environment used TensorFlow 2.22.0, tf-keras 2.22.0, madmom
  `0.17.dev0` at commit `27f032e`, librosa 1.0.1, soundfile 0.14.0 and soxr.
- Exact command(s): in the fenced block below. `$BASE` is a scratch directory
  outside the checkout (`/tmp/opencode/velocity` in this run).

```bash
BASE=/tmp/opencode/velocity
REPO=/home/runner/work/drum-converter/drum-converter

# 1. Bounded Groove audio subset, read from the 5.1 GB archive by HTTP range.
python3 research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" \
  --per-session-cap 9 --resume

# 2. Pinned ADTOF environment (outside the checkout).
git clone https://github.com/MZehren/ADTOF.git "$BASE/ADTOF"
git -C "$BASE/ADTOF" checkout b3968fb332f69b65ee07c089fc62f436503755db
python3 -m venv "$BASE/venv-adtof"
"$BASE/venv-adtof/bin/pip" install tensorflow==2.22.0 tf_keras==2.22.0 \
  librosa==1.0.1 numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 \
  matplotlib==3.11.2 pretty_midi==0.2.11.post0 mir_eval==0.8.2 jellyfish==1.3.0 \
  pyunpack==0.3 ffmpeg-python==0.2.0 beautifulsoup4==4.15.0 soundfile==0.14.0 soxr
"$BASE/venv-adtof/bin/pip" install "setuptools<81" "cython<4"
"$BASE/venv-adtof/bin/pip" install --no-build-isolation \
  "madmom @ git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"

# 3. ADTOF events for every held-out recording, run in two halves of 18.
#    --audio recNNN=<path> is repeated for each recording in the half; the
#    labels are rec000..rec035 in sorted recording-id order.
PYTHONPATH="$BASE/ADTOF" TF_USE_LEGACY_KERAS=1 "$BASE/venv-adtof/bin/python" \
  research/baseline/transcribe_adtof.py --adtof-root "$BASE/ADTOF" \
  --audio rec000="$BASE/data/groove-subset-expanded/<recording>.wav" \
  --audio rec001="$BASE/data/groove-subset-expanded/<recording>.wav" \
  --output "$BASE/adtof-heldout-1.json"
# (the same --audio form is repeated for rec002 through rec017; the second half
# uses rec018 through rec035 and writes adtof-heldout-2.json)

# 4. Compact recording-keyed events file with the pinned provenance: each
#    native runs[].events list is keyed by its recording id, and the provenance
#    object is the checkpoint commit/SHA-256 values in the table above.

# 5. Feature caches.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/features-expanded.json" --cache-only --output "$BASE/cache-only.json"
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --cache-only --output "$BASE/cache-only-jitter.json"

# 6. Unjittered training plus production matched view.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/features-expanded.json" --seeds 0 1 2 \
  --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/adtof-events.json" \
  --output "$BASE/run-matched-adtof-nojitter.json"

# 7. Jittered training plus production matched view. The three seeds were run
#    as separate bounded processes: seed 0 with the matched view, seeds 1 and 2
#    with --skip-matched. Their seed_runs were concatenated and variance was
#    recomputed with aggregate_seed_runs(seed_runs).
for SEED in 0 1 2; do
  EXTRA=""; [ "$SEED" -gt 0 ] && EXTRA="--skip-matched"
  "$BASE/venv/bin/python" research/velocity/run_baseline.py \
    --groove-dir "$BASE/data/groove-subset-expanded" \
    --groove-midi-root "$BASE/data/groove-midi/groove" \
    --cache "$BASE/features-expanded-jitter.json" \
    --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
    --seeds "$SEED" --learned-scope per-instrument --per-instrument-learned \
    --transcriber-events "$BASE/adtof-events.json" $EXTRA \
    --output "$BASE/jitter-seed$SEED.json"
done
"$BASE/venv/bin/python" - <<'PY'
import json, sys
sys.path.insert(0, "research/velocity")
from run_baseline import aggregate_seed_runs
base = json.load(open("/tmp/opencode/velocity/jitter-seed0.json"))
runs = []
for seed in (0, 1, 2):
    d = json.load(open(f"/tmp/opencode/velocity/jitter-seed{seed}.json"))
    runs += d["datasets"]["Groove MIDI"]["learned"]["per_instrument"]["seed_runs"]
base["datasets"]["Groove MIDI"]["learned"]["per_instrument"]["seed_runs"] = runs
base["datasets"]["Groove MIDI"]["learned"]["per_instrument"]["variance"] = aggregate_seed_runs(runs)
json.dump(base, open("/tmp/opencode/velocity/run-matched-adtof-jitter.json", "w"), indent=1)
PY

# 8. Focused tests and record lint.
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
python3 scripts/lint_research_records.py --strict \
  docs/research/records/2026-12-15-velocity-production-onset-and-jitter.md
```

## Reproducibility

- Random seeds: 0, 1, 2 for learned selection; `--jitter-seed 0` for the jitter draw.
- Number of runs and aggregation: three seeds per learned scope; macro and
  per-instrument values are mean and population standard deviation (ddof=0). The
  matched view is a single pinned-detector run at seed 0, so it has no seed variance.
- Raw artifacts and logs location: `$BASE` outside the checkout (ADTOF checkout,
  Groove audio, feature caches, full run JSONs). The compact result is
  `research/velocity/results/velocity-production-onset-jitter.json`.
- Steps for another agent to reproduce: follow the fenced commands. The pinned
  ADTOF checkpoint ships in the pinned checkout; the Groove archive is read by HTTP
  range so the full 5.1 GB is never downloaded. Feature extraction can be staged
  with `--cache-only`.
- Known nondeterminism: none observed. The jitter draw is seeded, the split and
  subset are deterministic, and three-seed MAE standard deviations are <= 0.15.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Matched detector onsets vs held-out ground truth | reference detector precision 0.80, recall 0.38 (issue #76) | ADTOF precision 0.725, recall 0.564, F1 0.635 (31,836 detected, 40,900 truth, 23,074 matched) | recall +0.184, precision -0.075 |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | not measured in this run (limitation) | not measured |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 (issue #76) | 8,762 / 17,826 | more false positives, far fewer misses |
| Velocity error (only with reliable truth) | Held-out MAE / RMSE / Pearson per instrument | oracle learned 17.62 / 24.48 / 0.62; matched learned 27.40 / 35.99 / 0.29 | oracle learned 17.62 / 24.48 / 0.621; matched ADTOF learned 15.14 / 21.03 / 0.706; jitter variants in Results | matched MAE -12.26 on the ADTOF view (support differs) |
| SDR / SI-SDR | Separation quality | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Residual drums | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Non-drum damage | Separation artefacts | not applicable - no separation stage | not applicable - no separation stage | not applicable |
| Latency / peak memory / model size | Browser cost | not measured - out of scope for this research task | not measured - out of scope for this research task | not applicable |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | not applicable |

Transcription from original audio versus separated stems is not applicable: Groove
is a solo drum recording and this experiment has no separation stage.

## Regressions

No metric definition changed and no guard was weakened. On the unchanged held-out
split, jittered training changed oracle per-instrument MAE from 17.620 to 17.723
(+0.103, slightly worse) and matched ADTOF MAE from 15.138 to 15.119 (-0.019,
negligible). The heuristic and constant baselines are unchanged (heuristic oracle
MAE 25.353 vs 25.372). The production matched view is a large improvement over the
issue #76 reference-detector view for the learned estimator (27.40 to 15.14), but
the matched support and detector differ, so that comparison is not like-for-like.

## Results

The learned per-instrument model wins in both views. Jittered training does not
materially change either view.

### Oracle onsets, unchanged 36-recording held-out split (support 39,457)

| Estimator | MAE | RMSE | macro Pearson |
| --- | --- | --- | --- |
| constant 100 | 44.048 | 50.514 | n/a |
| per-instrument heuristic | 25.353 | 31.397 | 0.273 |
| learned per-instrument, unjittered training | 17.620 ± 0.027 | 24.476 ± 0.020 | 0.621 ± 0.001 |
| learned per-instrument, jittered training | 17.723 ± 0.025 | 24.380 ± 0.018 | 0.623 ± 0.001 |

Learned per instrument (mean over seeds; support from the held-out split):

| Instrument | Unjittered MAE / RMSE / r | Jittered MAE / RMSE / r | Support |
| --- | --- | --- | --- |
| crash | 20.180 / 24.754 / 0.830 | 20.274 / 24.730 / 0.831 | 535 |
| hihat | 16.411 / 21.795 / 0.426 | 16.341 / 21.479 / 0.437 | 7,654 |
| kick | 12.490 / 20.296 / 0.810 | 12.328 / 20.028 / 0.816 | 8,473 |
| ride | 23.608 / 29.687 / 0.522 | 23.561 / 29.329 / 0.523 | 5,055 |
| snare | 18.464 / 25.711 / 0.757 | 18.876 / 25.910 / 0.756 | 14,282 |
| tom | 20.232 / 25.721 / 0.380 | 20.310 / 25.557 / 0.378 | 3,458 |

### Production ADTOF matched view (support 23,074)

| Estimator | MAE | RMSE | macro Pearson |
| --- | --- | --- | --- |
| constant 100 | 37.867 | 44.061 | n/a |
| per-instrument heuristic | 23.568 | 29.492 | 0.312 |
| learned per-instrument, unjittered training | 15.138 | 21.035 | 0.706 |
| learned per-instrument, jittered training | 15.119 | 20.940 | 0.713 |

Learned per instrument (seed 0; support from the matched events):

| Instrument | Unjittered MAE / RMSE / r | Jittered MAE / RMSE / r | Support |
| --- | --- | --- | --- |
| crash | 16.905 / 21.159 / 0.860 | 16.920 / 21.076 / 0.867 | 333 |
| hihat | 15.190 / 20.506 / 0.529 | 15.200 / 20.310 / 0.535 | 3,863 |
| kick | 9.222 / 14.571 / 0.895 | 8.821 / 14.128 / 0.901 | 5,461 |
| ride | 20.066 / 24.823 / 0.659 | 20.466 / 25.052 / 0.656 | 3,074 |
| snare | 16.386 / 23.015 / 0.796 | 16.544 / 23.101 / 0.797 | 7,848 |
| tom | 17.772 / 22.161 / 0.499 | 17.463 / 21.646 / 0.523 | 2,495 |

### Oracle versus matched: where the gap comes from

- **Onset-time jitter does not explain the earlier reversal.** Jittered training
  moved matched MAE by -0.019 and oracle MAE by +0.103, far smaller than the
  12.26 MAE difference between the reference-detector and ADTOF matched views.
- **Detector choice explains most of the observed reversal.** The reference
  spectral-flux detector had recall 0.38; ADTOF has recall 0.564 and many more
  matched onsets (23,074). The learned model on ADTOF onsets (15.14) beats the
  heuristic (23.57) by 8.43 MAE, so the oracle-onset ranking survives production
  detection.
- **The matched MAE is not directly comparable to the oracle MAE.** Matching keeps
  only onsets the detector found, which selects easier, clearer hits; the matched
  view's lower MAE (15.14 vs 17.62) is a selection effect, not evidence that
  detected onsets are better than ground-truth onsets.
- **Instrument mislabelling remains untested.** The matched view deliberately
  assigns the ground-truth instrument of the matched event, so it cannot separate
  ADTOF's five-class instrument errors (including ride/crash merging) from timing
  error. This is explicitly left unexplained rather than attributed.

## Limitations

- The matched view uses the ground-truth instrument of the matched event; detector
  instrument mislabelling and the onset-time error distribution are not measured.
- Matched support is conditional on detection: precision 0.725 and recall 0.564
  mean the velocity metrics describe detected onsets only, not all held-out hits.
- `extract_onset_features` searches +/-30 ms around the supplied onset for the
  peak, so +/-30 ms jitter may be partly absorbed and understate detector timing
  error; the realised peak shift is not measured.
- Jittered rows inflate development support, so per-instrument support thresholds
  count them.
- The matched view is one pinned detector checkpoint at seed 0; detector variance
  and ensemble uncertainty are not measured.
- ADTOF maps five GM classes and merges ride into crash; Groove ground truth keeps
  ride separate, so class agreement is structurally limited.
- Groove velocity is MIDI-derived performer velocity, not measured acoustic force.
- Drummers are not disjoint across splits, as recorded in the baseline record.
- ADTOF is CC BY-NC-SA research use under ADR-0001 and is not adopted for product
  distribution.

## Adoption recommendation

**Adopt the learned per-instrument velocity model with unjittered training for a
future product integration; do not add onset-time jitter to training on this
evidence.** The learned model beats the heuristic on both oracle onsets
(17.62 vs 25.35 MAE) and the pinned production ADTOF matched view (15.14 vs 23.57),
and jittered training changes MAE by less than 0.11 in either view. The remaining
named gap is instrument attribution and onset-error measurement in the matched
view, not training-time timing mismatch. No product integration is performed in
this task, and ADTOF's research-only licence still blocks its distribution.
