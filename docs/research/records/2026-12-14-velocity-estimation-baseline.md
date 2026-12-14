# Experiment: velocity-estimation baseline for drum transcription

- **Status:** complete (bounded, two-dataset baseline)
- **Owner / issue:** r0w4n/drum-converter issue #52
- **Date:** 2026-12-14
- **Related decision:** none. No estimator is adopted by this record.

## Hypothesis

Given detected drum onsets and instrument classes, audio features can estimate
MIDI velocity better than a constant, and a small learned regressor is worth its
extra complexity over a per-instrument calibrated onset-amplitude heuristic. A
negative result (features do not predict velocity well) is a valid outcome.

The measured result is **mixed and mostly negative for the learned model**: the
calibrated heuristic already captures most of the available signal on the
synthetic dataset, and on the acoustic dataset the learned model's held-out gain
is not corroborated by validation.

## Target definition

- **Target:** per-onset MIDI velocity, integer 1-127, for the canonical
  benchmark instruments (`kick`, `snare`, `hihat`, `tom`, `ride`, `crash`).
- **Estimator scope:** one shared model over instruments, with the instrument as
  a one-hot feature, plus a per-instrument heuristic calibration. Per-instrument
  learned models were not trained because several instruments have little
  development support; this is recorded as a limitation.
- **Input assumption:** onsets and instrument labels are given (oracle onsets).
  This isolates velocity estimation from onset detection.
- **Secondary view:** onsets and instrument labels are also taken from the
  non-production `reference-spectral-flux` transcriber in the benchmark core
  and matched one-to-one per instrument to the MIDI reference within 50 ms. A
  transcriber need not emit velocity: the matched reference event supplies the
  truth. The estimators are still fitted on oracle development onsets, so this
  view measures how the baseline transfers to detected onsets, conditioned on
  which onsets were detected.

## Baseline

Three estimators, all evaluated on the same held-out onsets:

1. **Constant** velocity 100 (the reference; matches what ADTOF and Omnizart
   export, see the existing records).
2. **Heuristic**: per-instrument linear calibration `velocity = a·peak_dB + b`,
   fitted on development data only, clipped to 1-127. Instruments with fewer
   than 8 development onsets fall back to the development mean velocity.
3. **Learned**: standardized audio features plus instrument one-hot, trained on
   development data; `Ridge(alpha=1)` and `GradientBoostingRegressor` (200 trees,
   depth 3, learning rate 0.05, subsample 0.8) are compared and the lower
   validation MAE is selected. Held-out is scored once with the selected model.

The matched-onset view reuses the same three fitted estimators on the detected
onsets. Matching is the benchmark's greedy nearest one-to-one policy per
instrument (`research/velocity/matched_onsets.py`, unit-tested), and detection
precision/recall are reported next to the velocity errors because the velocity
scores are conditional on detection.

**Transcriber availability.** `reference-spectral-flux` is registered in the
benchmark core (`benchmark/drum_bench/models.py`) and was used. The `adtof`
adapter (`benchmark/drum_bench/adapters.py`) was considered but not loaded: it
requires the optional `adtof` extra plus an explicit pinned inference callable,
no ADTOF weights are in the repository, and `import adtof` fails in the pinned
environment (`ModuleNotFoundError`). Installing it would add PyTorch and pinned
reference code outside the bounded research dependencies.

## Change

There is no prior velocity baseline in this repository, so this record defines
one. The single variable is the estimator family (constant → heuristic →
learned); features, matching and splits are fixed across the three.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | BabySlakh | `babyslakh_16k.tar.gz`, 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0`, <https://zenodo.org/records/4603870> | CC BY 4.0 | 20 tracks via the committed manifest |
| Dataset | Groove MIDI | `groove-v1.0.0-midionly.zip`, SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`; audio from `groove-v1.0.0.zip` read by HTTP range, <https://magenta.tensorflow.org/datasets/groove> | CC BY 4.0 | 24 recordings across 12 sessions |

Both velocity sources are **MIDI-derived**, not measured acoustic dynamics:

- BabySlakh audio is synthesised from the Slakh MIDI, so the velocity-to-loudness
  relation is partly a rendering artefact.
- Groove velocity is the performer's MIDI velocity from an electronic kit, not a
  measured strike force.

The per-recording audio SHA-256 of the Groove subset is recorded in
[`research/velocity/results/groove-subset-selection.json`](../../../research/velocity/results/groove-subset-selection.json).
No audio, archive or weight is committed.

## Split evidence

- **BabySlakh:** the committed `benchmark/manifests/babyslakh.manifest.json`
  policy (numeric track order, index % 5) gives 14 development, 3 validation and
  3 held-out tracks. Each track is one recording, so a recording cannot appear in
  two splits; the runner aborts if it detects one.
- **Groove MIDI:** whole **sessions** (not individual performances) are assigned
  to splits by sorted-session index % 5, giving 8 development, 2 validation and
  2 held-out sessions. This is stricter than the official train/validation/test
  split, which is recorded but not used for fitting. The selected subset spans
  19 official-train, 2 official-validation and 3 official-test recordings.
- Groove and E-GMD are known to share performances; E-GMD is not used here, so
  there is no cross-dataset leakage. BabySlakh and Groove are independent.
- Onset counts: BabySlakh 21,866 / 6,112 / 6,282 (development / validation /
  held-out); Groove MIDI 7,940 / 1,186 / 150.

## Parameters

- Audio: mono, resampled to 16 kHz.
- Onset window: peak search ±30 ms around the MIDI onset; 5 ms pre-roll,
  40 ms attack, 150 ms decay.
- Spectral frame: 64 ms Hann window centred on the attack.
- Frequency bands (Hz): 20-120, 120-250, 250-500, 500-1000, 1000-2000,
  2000-4000, 4000-8000.
- Features (19): absolute and recording-relative peak dB, attack/decay RMS dB,
  crest dB, attack and decay time (ms), onset strength dB, spectral centroid,
  bandwidth, rolloff-85, flatness, seven band energies dB, high-minus-low band dB.
- Random seed 0 for all models.
- No threshold sweep and no held-out tuning.

## Execution environment

- Code commit: the checkout this record was produced from (issue #52 branch).
- OS / hardware: Linux CPU-only GitHub runner.
- Runtime: CPU (Python 3.14.4).
- Dependencies: see
  [`research/velocity/requirements.lock.txt`](../../../research/velocity/requirements.lock.txt)
  (NumPy 2.5.5, SciPy 1.16.3, soundfile 0.13.1, scikit-learn 1.8.0).
- Exact commands:
  [`research/velocity/README.md`](../../../research/velocity/README.md).

## Reproducibility

- Random seeds: 0 (gradient boosting).
- One run per estimator; no aggregation across seeds. The learned selection is
  deterministic given the seed.
- Raw artifacts: the full feature cache and dataset payloads live in
  `$RUNNER_TEMP/velocity` (outside the repository). Committed artifacts are the
  small result JSON/Markdown and the Groove subset selection.
- Known nondeterminism: none observed; GBR is seeded.

## Exact commands

```bash
BASE=$RUNNER_TEMP/velocity
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --babyslakh-root "$BASE/data/babyslakh_16k" \
  --babyslakh-manifest benchmark/manifests/babyslakh.manifest.json \
  --groove-dir "$BASE/data/groove-subset" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-full.json" \
  --output research/velocity/results/velocity-baseline.json \
  --markdown research/velocity/results/velocity-baseline.md

"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
```

Dataset and environment preparation commands are in
[`research/velocity/README.md`](../../../research/velocity/README.md).

## Metrics

- **MAE** and **RMSE** in MIDI velocity units.
- **Pearson r** per instrument (undefined, reported as `null`, when either side
  has zero variance or fewer than two samples).
- **Support** = held-out onsets per instrument.
- **Error histogram** in 5-10 velocity-unit bins per instrument (stored in the
  result JSON).
- Summary MAE/RMSE are support-weighted across instruments; macro r averages the
  per-instrument correlations that are defined.

## Results

Held-out (never used for fitting or selection):

| Dataset | Estimator | Validation MAE | Held-out MAE | Held-out RMSE | Macro r |
| --- | --- | --- | --- | --- | --- |
| BabySlakh | constant 100 | 32.48 | 30.71 | 38.78 | n/a |
| BabySlakh | heuristic | **18.35** | 17.08 | 22.69 | 0.49 |
| BabySlakh | learned (ridge) | 19.11 | **16.13** | **21.18** | 0.48 |
| Groove MIDI | constant 100 | 30.39 | 40.27 | 45.00 | n/a |
| Groove MIDI | heuristic | 33.27 | 24.86 | 30.19 | 0.11 |
| Groove MIDI | learned (ridge) | **30.15** | **19.38** | **25.36** | 0.37 |

Per-instrument held-out MAE (support) for the learned model:

| Dataset | kick | snare | hihat | tom | ride | crash |
| --- | --- | --- | --- | --- | --- | --- |
| BabySlakh | 15.14 (1026) | 17.27 (702) | 13.13 (2525) | 15.02 (114) | 7.55 (718) | 27.87 (1197) |
| Groove MIDI | 18.09 (36) | 30.69 (34) | 10.49 (49) | 22.50 (31) | - | - |

Full per-instrument tables, correlations and error histograms are in
[`research/velocity/results/velocity-baseline.json`](../../../research/velocity/results/velocity-baseline.json).

### Matched-onset secondary view

Onsets detected by `reference-spectral-flux` (50 ms tolerance), scored against
the matched MIDI reference velocity. Estimators are the oracle-fitted ones.

| Dataset | Split | Matched / reference | Precision | Recall |
| --- | --- | --- | --- | --- |
| BabySlakh | validation | 827 / 6,185 | 0.28 | 0.13 |
| BabySlakh | held-out | 1,713 / 6,282 | 0.46 | 0.27 |
| Groove MIDI | validation | 527 / 1,186 | 0.66 | 0.44 |
| Groove MIDI | held-out | 48 / 154 | 0.49 | 0.31 |

| Dataset | Estimator | Validation MAE | Held-out MAE | Held-out RMSE | Held-out macro r | Held-out support |
| --- | --- | --- | --- | --- | --- | --- |
| BabySlakh | constant 100 | 22.02 | 17.66 | 23.91 | n/a | 1,713 |
| BabySlakh | heuristic | **19.24** | **16.12** | **21.28** | **0.62** | 1,713 |
| BabySlakh | learned (ridge) | 26.14 | 20.17 | 24.83 | 0.27 | 1,713 |
| Groove MIDI | constant 100 | **25.51** | 37.35 | 40.35 | n/a | 48 |
| Groove MIDI | heuristic | 44.51 | **21.84** | **28.42** | 0.24 | 48 |
| Groove MIDI | learned (ridge) | 45.12 | 22.24 | 28.97 | **0.26** | 48 |

Key observations:

- The matched-onset view **does not rescue the learned model**: on held-out
  detected onsets the heuristic beats it on both datasets (BabySlakh 16.1 vs
  20.2; Groove 21.8 vs 22.2 MAE). This corroborates the heuristic recommendation
  rather than contradicting it.
- Detection recall is low (0.13-0.44) and the transcriber's instrument labels
  are a crude band-energy heuristic, so the matched view covers a small,
  detector-biased subset and is not evidence about a production transcriber.
  On Groove validation the heuristic and learned models are worse than the
  constant, so their held-out gains remain inconclusive.
- On **BabySlakh** the heuristic cuts MAE from 30.7 to 17.1 and the learned model
  only to 16.1. The learned model's ~1 MAE advantage is within the noise expected
  from a single split and does not justify its complexity. Crash and kick remain
  the weakest instruments, consistent with overlapping cymbals and weak
  per-onset amplitude.
- On **Groove MIDI** validation MAE is essentially flat across estimators
  (30.4 constant, 33.3 heuristic, 30.1 learned), while the tiny held-out set
  (150 onsets) shows a large learned gain. The heuristic is *worse than
  constant on validation*, so the held-out improvement cannot be trusted: the
  held-out set is too small and its velocity distribution differs from
  validation. This is reported as inconclusive, not as a learned-model win.
- The cross-dataset difference is itself informative: amplitude predicts
  velocity reasonably when audio is synthesised from the MIDI (BabySlakh), but
  much less reliably for real acoustic drums (Groove), where dynamics, stick
  technique and overlapping hits break the simple amplitude relation.

## Regressions

No guard metric regressed because there is no prior baseline. Relative to the
constant reference, the heuristic regresses on the Groove validation split
(MAE 30.39 → 33.27), which is recorded rather than hidden. The matched-onset
view shows the same Groove validation regression (25.51 → 44.51 for the
heuristic, 45.12 for the learned model).

## Limitations

- MIDI-derived velocity is not acoustic dynamics; conclusions about "loudness"
  transfer only as far as the MIDI-to-audio mapping holds.
- BabySlakh is synthetic audio rendered from MIDI, so its feature-to-velocity
  relation is optimistic.
- The Groove subset is bounded (24 recordings) and its held-out split has only
  150 onsets across 2 sessions; per-instrument support is as low as 31.
- Overlapping simultaneous hits share one analysis window; per-onset amplitude
  is ambiguous by construction.
- The matched-onset view uses the non-production `reference-spectral-flux`
  transcriber: its instrument labels are a crude band-energy heuristic and its
  reference recall is only 0.13-0.44, so the view covers a small, detector-biased
  subset and is not evidence about a production transcriber. ADTOF could not be
  loaded (optional extra and pinned weights absent).
- No per-instrument learned models and no hyperparameter search beyond two
  candidate estimators.
- Browser inference cost is negligible for these estimators (a linear model of
  ~25 coefficients or a 200-tree GBR, well under 1 ms per onset), but it was not
  measured in-browser. The heuristic is a few arithmetic operations per onset.

## Adoption recommendation

**Heuristic sufficient; learned model not justified yet.** The per-instrument
calibrated onset-amplitude heuristic captures most of the measurable signal on
BabySlakh at a fraction of the complexity, and the acoustic evidence is
inconclusive. The matched-onset secondary view agrees: the learned model does not
beat the heuristic on held-out detected onsets of either dataset. No ONNX export
was produced because the learned model is not justified.

**Next experiment:** build a larger, balanced Groove subset (at least 30
held-out recordings spanning multiple drummers) with per-instrument learned
models and a proper variance estimate across seeds, then re-test whether the
learned model beats the heuristic on real acoustic drums. Repeat the
matched-onset comparison with a stronger transcriber (for example ADTOF once its
optional extra and pinned weights are available), since the reference
spectral-flux detector recalls only a small, biased fraction of hits.
