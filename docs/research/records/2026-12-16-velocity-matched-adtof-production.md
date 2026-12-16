# Experiment: velocity estimation on ADTOF-detected onsets

- **Status:** complete for seed 0 (the heuristic oracle discrepancy is resolved as a scoring-path bug); the three-seed variance run is deferred (it exceeded the five-minute command guard)
- **Owner / issue:** [#117](https://github.com/r0w4n/drum-converter/issues/117), bounded follow-up to [#83](https://github.com/r0w4n/drum-converter/issues/83)
- **Date:** 2026-12-16
- **Related decision:** [ADR-0001](../decisions/ADR-0001-noncommercial-distribution-policy.md) (research use only; ADTOF is not adopted)

## Hypothesis

The oracle-onset ranking from the expanded Groove record (per-instrument learned
below shared learned below heuristic below constant) survives when onsets come
from the production ADTOF `Frame_RNN` transcriber instead of ground truth. If it
does not, the gap can be attributed to detector selection, onset-time error or
instrument labelling rather than to the velocity features.

## Baseline

The reference is the expanded Groove evidence in
[`2026-12-15-velocity-estimation-expanded-groove.md`](2026-12-15-velocity-estimation-expanded-groove.md),
produced by `research/velocity/run_baseline.py` on 177 recordings from 21
sessions. Its oracle-onset held-out MAE was constant 44.05, heuristic 25.35,
shared learned 19.67 and per-instrument learned 17.62. Its matched view used the
non-production `reference-spectral-flux` detector and reversed the ranking
(heuristic 22.30 versus learned per-instrument 27.40), which is the gap this
record addresses. The production ADTOF view was blocked there.

## Change

One variable changes: the matched-onset detector is the production ADTOF
`Frame_RNN`/`adtofAll`/fold 0 model at pinned commit
`b3968fb332f69b65ee07c089fc62f436503755db`, with its published peak-picking
thresholds. The audio subset, split policy, features, estimator families,
matching tolerance and velocity metrics are unchanged. The ADTOF environment is
the reproducible bootstrap from
[`2026-12-15-adtof-reproducible-environment-and-deterministic-export.md`](2026-12-15-adtof-reproducible-environment-and-deterministic-export.md);
the Groove audio is the bounded HTTP-range subset from
[`2026-12-15-research-asset-acquisition-and-caching.md`](2026-12-15-research-asset-acquisition-and-caching.md).

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Groove MIDI audio and MIDI | MIDI metadata `groove-v1.0.0-midionly.zip` from <https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip>; audio archive <https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0.zip>, content length 5,111,599,714 B, read by HTTP range; 177 WAVs with per-file SHA-256 in [`groove-subset-expanded-selection.json`](../../../research/velocity/results/groove-subset-expanded-selection.json) | CC BY 4.0 | 107 development / 34 validation / 36 held-out recordings, whole sessions |
| Separation model | none | n/a (no separation stage) | n/a | n/a |
| Transcription model | ADTOF `Frame_RNN` / `adtofAll` / fold 0 | commit `b3968fb332f69b65ee07c089fc62f436503755db`; data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`; index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` | CC BY-NC-SA 4.0, research use only | pretrained, not re-split |
| Velocity estimator | constant, calibrated heuristic, shared learned, per-instrument learned | `research/velocity/run_baseline.py` at this snapshot; scikit-learn 1.8.0 | repository code | fitted on development, selected on validation, scored once on held-out |

Development, validation and held-out are separated by whole Groove session and
no recording appears in more than one split. Drummers are not disjoint across
splits (the held-out sessions come from drummer5, drummer7, drummer8 and
drummer10), which remains a leakage risk.

## Parameters

- Audio: mono, resampled to 16 kHz for features; ADTOF input resampled to 44.1 kHz.
- ADTOF: five GM classes (BD, SD, TT, HH, CY+RD), 100 fps, published peak
  thresholds `[0.22, 0.24, 0.32, 0.22, 0.30]`, no threshold sweep.
- Matching: greedy one-to-one nearest detected/truth onset pair within 50 ms,
  identical to the reference matched view.
- Learned candidates: `Ridge(alpha=1)` and `GradientBoostingRegressor(200 trees,
  depth 3, learning rate 0.05, subsample 0.8)`; the lower validation MAE is
  selected on validation only.
- Per-instrument models: trained only with at least 30 development and 10
  validation onsets; all six instruments cleared both thresholds.
- Seeds: 0 for this run. Seeds 1 and 2 were not run because the three-seed
  invocation exceeded the five-minute command guard.
- No tuning on held-out and no threshold sweep.

## Execution environment

- Code commit: this repository's snapshot for issue #117 (the trusted workflow owns the final commit).
- OS / hardware: Linux GitHub-hosted runner, x86_64, 4 vCPU, 15 GiB RAM, CPU only.
- Browser and version: not applicable, research scripts only.
- Runtime: CPU; Python 3.14.4.
- Dependencies and versions: velocity environment from `research/velocity/requirements.lock.txt` (NumPy 2.5.5, SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0, pytest 9.2.0). ADTOF environment from `research/adtof/requirements.lock.txt` (TensorFlow 2.22.0, tf-keras 2.22.0, madmom 0.17.dev0, NumPy 2.5.5, soundfile 0.14.0).
- Exact command(s): the commands below were run from the repository root; `BASE` is the runner temporary directory and all caches live outside the checkout.

```bash
# ADTOF environment (issue #100 bootstrap)
export ADTOF_CACHE="$RUNNER_TEMP/adtof-cache"
research/adtof/bootstrap_env.sh
source "$ADTOF_CACHE/env.sh"

# Velocity environment (issue #76 lock)
BASE="$RUNNER_TEMP/velocity"
python3 -m venv "$BASE/venv"
"$BASE/venv/bin/pip" install -r research/velocity/requirements.lock.txt

# Groove MIDI metadata and the bounded audio subset (issue #101 range fetch)
curl -sSL -o "$BASE/data/groove-v1.0.0-midionly.zip" \
  https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip
unzip -q -o "$BASE/data/groove-v1.0.0-midionly.zip" -d "$BASE/data/groove-midi"
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" --per-session-cap 9 --resume

# Feature cache with the onset column needed for the oracle join
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --cache-only --output "$BASE/work/cache-only.json"

# Pinned ADTOF events for every held-out recording
python research/velocity/run_adtof_events.py \
  --adtof-root "$ADTOF_ROOT" \
  --selection-json research/velocity/results/groove-subset-expanded-selection.json \
  --audio-dir "$BASE/data/groove-subset-expanded" \
  --output-dir "$BASE/work/adtof-events" --split held-out --resume

# Four-estimator matched evaluation, seed 0
"$BASE/venv/bin/python" research/velocity/run_matched.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --adtof-events-dir "$BASE/work/adtof-events" --seeds 0 \
  --output research/velocity/results/velocity-adtof-matched.json \
  --markdown research/velocity/results/velocity-adtof-matched.md

# Focused tests
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
```

## Reproducibility

- Random seeds: 0 for the learned selection; constant and heuristic are deterministic.
- Number of runs and aggregation: one seed. No variance estimate is reported for the learned estimators because only one seed ran; constant and heuristic have no seed variance by construction.
- Raw artifacts and logs location: `$RUNNER_TEMP/velocity` (feature cache, ADTOF event JSON, logs) and `$RUNNER_TEMP/adtof-cache` (ADTOF weights and virtualenv), outside the checkout. Committed artifacts are [`velocity-adtof-matched.json`](../../../research/velocity/results/velocity-adtof-matched.json) and [`velocity-adtof-matched.md`](../../../research/velocity/results/velocity-adtof-matched.md).
- Steps for another agent to reproduce: run the commands above in order; the ADTOF bootstrap and subset fetch are resumable. A three-seed run needs a longer allowance than five minutes or a machine where the learned fits complete within it.
- Re-run confirmation: the seed-0 matched command was re-run on the final source (2 min 10 s) and reproduced the committed JSON and Markdown exactly, so the reported tables are not from stale inputs.
- Known nondeterminism: ADTOF inference is deterministic given the weights; the learned gradient-boosting candidate is seeded; CPU timing is not a claimed metric.

## Metrics

- **MAE** and **RMSE** in MIDI velocity units (1-127).
- **Pearson r** per instrument, undefined when either side has zero variance or fewer than two samples.
- **Support**: scored onsets per instrument.
- **Detector precision / recall / F1**: matched onset pairs over detected onsets, matched pairs over ground-truth onsets, and their harmonic mean. A pair is one-to-one within 50 ms.
- **Onset error**: detected minus truth onset in milliseconds, summarised as signed mean, mean absolute, median absolute and 90th percentile absolute.
- **Instrument agreement**: a matched pair agrees when the collapsed ADTOF class equals the collapsed truth class; ride and crash both collapse to cymbal because ADTOF merges them into CY+RD.
- **Oracle versus matched attribution** is an additive decomposition of support-weighted MAE: oracle-all minus matched-ADTOF-label equals detector selection (oracle-all minus oracle-matched) plus onset timing (oracle-matched minus matched-truth-label) plus instrument labelling (matched-truth-label minus matched-ADTOF-label). The residual is reported and is zero here.

| Metric | Definition | Baseline (expanded record) | Change (this record) | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | ADTOF matched onsets versus held-out truth | non-production detector precision 0.80, recall 0.38 | ADTOF precision 0.72, recall 0.56, F1 0.63 | higher recall and F1, lower precision |
| Onset error | Detected minus matched truth onset | bounded by the 50 ms tolerance | mean absolute 10.95 ms, signed -5.04 ms, p90 absolute 26.46 ms | measured separately for the first time |
| False positives / misses | Detected but unmatched / truth but undetected | 3,975 / 25,308 with the reference detector | 8,762 / 17,826 | fewer misses, more false positives because ADTOF detects more |
| Velocity error (reliable MIDI truth) | Held-out MAE / RMSE / Pearson | oracle per-instrument learned 17.62 / 24.48 / 0.62 | matched ADTOF-label per-instrument 15.43 / 21.33 / 0.70 | matched subset is easier, not a better model |
| SDR / SI-SDR | Separation quality | not applicable | not applicable (no separation stage) | none |
| Residual drums | Separation artefacts | not applicable | not applicable (no separation stage) | none |
| Non-drum damage | Separation artefacts | not applicable | not applicable (no separation stage) | none |
| Latency / peak memory / model size | Browser cost | ADTOF documented in the browser record | not measured here (research CPU run) | not claimed |
| Compatibility / GPU vs CPU | Runtime coverage | CPU research only | CPU research only | no browser inference in this task |

There is no separation stage: ADTOF runs on the original Groove mixture, so a
mixture-versus-stem transcription comparison does not apply to this record.

## Regressions

- No guard metric was weakened. The learned per-instrument model remains better
  than the shared model, the heuristic and the constant on both oracle and
  matched views.
- Resolved during review: the first seed-0 run reported oracle heuristic MAE
  33.20 against 25.35 in the expanded record while constant and learned agreed.
  The cause was `_score_table` in `run_matched.py`: `score` masks truth and
  instrument to the requested split, but the helper passed a full-length
  prediction array, so held-out truth was paired with the first N predictions.
  Only the non-uniform heuristic oracle view was affected; constant is uniform
  and the learned oracle path calls `score` directly. The helper now masks
  predictions to the same split, a regression test pins the behaviour, and the
  regenerated oracle heuristic MAE is 25.35, matching the expanded record.
- The three-seed run was attempted first and exceeded the five-minute guard; it
  is reported as not run rather than as passed.

## Results

Subset and detector: 36 held-out recordings from 4 sessions and 4 drummers.
ADTOF detected 31,836 onsets against 40,900 velocity-bearing truth onsets;
23,074 matched one-to-one within 50 ms. All 23,074 matched onsets had an oracle
row and finite features, so the velocity support equals the matched support.

Detector summary: precision 0.725, recall 0.564, F1 0.634; 8,762 false
positives and 17,826 misses. Onset error: mean absolute 10.95 ms, signed -5.04 ms
(ADTOF is slightly early), median absolute and p90 are in the JSON, p90 absolute
26.46 ms. Instrument agreement after collapsing ride/crash to cymbal is 0.561
(12,937 agree, 10,137 disagree).

| Class | Truth | Detected | Matched truth | Matched detected | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| cymbal | 5,854 | 5,751 | 3,407 | 4,548 | 0.79 | 0.58 |
| hihat | 7,906 | 5,874 | 3,863 | 4,081 | 0.69 | 0.49 |
| kick | 8,805 | 7,176 | 5,461 | 4,690 | 0.65 | 0.62 |
| snare | 14,604 | 9,374 | 7,848 | 6,926 | 0.74 | 0.54 |
| tom | 3,731 | 3,661 | 2,495 | 2,829 | 0.77 | 0.67 |

Oracle versus matched (seed 0; MAE in velocity units):

| Estimator | Oracle MAE | Matched, truth label MAE | Matched, ADTOF label MAE | Selection | Timing | Labelling | Residual |
| --- | --- | --- | --- | --- | --- | --- | --- |
| constant | 44.05 | 37.87 | 37.87 | 6.18 | 0.00 | 0.00 | 0.00 |
| heuristic | 25.35 | 23.57 | 23.57 | 1.78 | 0.01 | 0.00 | 0.00 |
| learned shared | 19.59 | 16.86 | 17.17 | 2.85 | -0.13 | -0.31 | 0.00 |
| learned per-instrument | 17.65 | 15.14 | 15.43 | 2.68 | -0.16 | -0.29 | 0.00 |

The oracle-onset ranking survives: per-instrument learned is best, then shared
learned, then heuristic, then constant, in both the oracle and the matched
views. The matched MAE is lower than the oracle MAE because ADTOF matches are
biased towards loud, easy onsets; the selection component is positive for every
estimator (6.18 constant, 1.78 heuristic, 2.85 shared learned, 2.68
per-instrument learned). Onset timing and instrument labelling each change MAE by
less than 0.4 velocity units, so they do not explain the oracle-versus-matched
difference. The production-label penalty is small (0.0 for the heuristic and
about 0.3 for the learned models).

Per-instrument matched metrics with the ADTOF label (seed 0; support is the same
for every estimator):

| Estimator | Instrument | Support | MAE | RMSE | Pearson r |
| --- | --- | --- | --- | --- | --- |
| constant | crash | 333 | 28.22 | 38.53 | n/a (constant has no variance) |
| constant | hihat | 3,863 | 44.23 | 48.90 | n/a (constant has no variance) |
| constant | kick | 5,461 | 45.74 | 51.40 | n/a (constant has no variance) |
| constant | ride | 3,074 | 33.65 | 37.84 | n/a (constant has no variance) |
| constant | snare | 7,848 | 36.69 | 43.25 | n/a (constant has no variance) |
| constant | tom | 2,495 | 20.97 | 24.95 | n/a (constant has no variance) |
| heuristic | crash | 333 | 30.27 | 37.61 | -0.05 |
| heuristic | hihat | 3,863 | 18.71 | 23.12 | 0.17 |
| heuristic | kick | 5,461 | 20.39 | 27.73 | 0.56 |
| heuristic | ride | 3,074 | 26.53 | 32.88 | 0.37 |
| heuristic | snare | 7,848 | 28.10 | 33.19 | 0.49 |
| heuristic | tom | 2,495 | 19.27 | 23.38 | 0.35 |
| learned shared | crash | 333 | 22.62 | 27.51 | 0.78 |
| learned shared | hihat | 3,863 | 15.63 | 21.03 | 0.50 |
| learned shared | kick | 5,461 | 12.95 | 17.76 | 0.84 |
| learned shared | ride | 3,074 | 20.88 | 26.52 | 0.65 |
| learned shared | snare | 7,848 | 18.79 | 25.10 | 0.76 |
| learned shared | tom | 2,495 | 18.42 | 22.52 | 0.49 |
| learned per-instrument | crash | 333 | 17.27 | 21.75 | 0.85 |
| learned per-instrument | hihat | 3,863 | 14.97 | 20.21 | 0.54 |
| learned per-instrument | kick | 5,461 | 9.79 | 15.22 | 0.88 |
| learned per-instrument | ride | 3,074 | 20.19 | 24.93 | 0.66 |
| learned per-instrument | snare | 7,848 | 16.87 | 23.53 | 0.78 |
| learned per-instrument | tom | 2,495 | 17.89 | 22.31 | 0.49 |

MAE by absolute onset-error bucket (seed 0):

| Bucket | Support | constant | heuristic | learned shared | learned per-instrument |
| --- | --- | --- | --- | --- | --- |
| 0-10 ms | 14,314 | 35.36 | 22.08 | 14.80 | 12.99 |
| 10-20 ms | 5,437 | 38.70 | 24.49 | 16.49 | 14.72 |
| 20-30 ms | 1,429 | 46.60 | 27.45 | 24.05 | 22.41 |
| 30-40 ms | 1,053 | 47.95 | 28.63 | 27.19 | 25.85 |
| 40-50 ms | 841 | 47.62 | 30.10 | 29.26 | 28.66 |

Every estimator degrades monotonically with onset-time error. The learned
per-instrument model keeps an advantage in every bucket, but it shrinks from
about 9 MAE at 0-10 ms to about 1.4 MAE at 40-50 ms as timing error dominates.

MAE by instrument agreement (seed 0):

| Group | Support | constant | heuristic | learned shared | learned per-instrument |
| --- | --- | --- | --- | --- | --- |
| agree | 12,937 | 36.38 | 22.29 | 14.89 | 13.41 |
| disagree | 10,137 | 39.76 | 25.20 | 19.37 | 17.34 |

Instrument disagreement costs the learned models about 4 MAE, which is larger
than the attribution's aggregate labelling term because disagreement is
concentrated in weaker-support classes and partly cancels against the easier
selection.

## Limitations

- Only seed 0 ran. The three-seed invocation exceeded the five-minute command guard, so no seed variance is reported for the learned estimators; the earlier record's 0.03 MAE standard deviation is the only variance evidence and is not re-measured here. The results Markdown still prints `± 0.00` for the learned estimators because the population spread of a single seed is zero by construction; that is not a measured variance estimate.
- Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.
- ADTOF has no velocity head. It supplies onset time and instrument class only; the matched ground-truth event supplies the velocity target.
- ADTOF merges crash and ride into CY+RD. Agreement collapses them, but the per-instrument velocity view still groups by the six native truth classes, so a ride truth event can be predicted by the crash model.
- The matched subset is biased towards onsets ADTOF detects. Detector precision and recall bound the external validity, and greedy one-to-one matching within 50 ms bounds onset-time error.
- The attribution is an arithmetic decomposition of support-weighted MAE, not a causal decomposition; its components can share causes.
- Drummers are not disjoint across splits. Held-out covers four drummers and four sessions, so session-level variation is only partly sampled.
- Browser latency, memory and model size were not measured. ADTOF is CC BY-NC-SA 4.0 with unlicensed training data, so nothing here changes its distribution status.

## Adoption recommendation

**The learned per-instrument velocity estimator remains the best velocity choice, and the oracle ranking survives production ADTOF detection.** On 23,074 matched ADTOF onsets it has MAE 15.43 versus 17.17 for shared learned, 23.57 for the calibrated heuristic and 37.87 for the constant, with equal or higher per-instrument Pearson r than the shared model on every instrument (tom ties at 0.49). The oracle-versus-matched gap is dominated by detector selection (2.68 MAE for per-instrument learned), not by onset timing (-0.16) or labelling (-0.29).

**ADTOF is not adopted.** It is CC BY-NC-SA 4.0 research use under ADTOF-0001, it has no velocity head, and its instrument set merges crash and ride. The velocity conclusion should be re-checked with a permissively licensed production transcriber before product integration.

**Next experiment:** repeat with seeds 1 and 2 under a longer allowance, and add onset-time-jittered training features to see whether the residual timing cost can be reduced further.
