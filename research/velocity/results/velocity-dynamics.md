# Velocity dynamics comparison and blind audition

Evidence kind: `fixture-contract-plus-real-gmd-cache`. Real GMD/E-GMD evidence: `cache-scored (matched view still unmeasured)`.

## Oracle / matched / common support

| View | Onsets | Common support | Estimator | Coverage | MAE | RMSE | Pearson r | Accent order |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| oracle | 240 | 221 | fixed_100 | 1.00 | 27.14 | 34.93 | n/a | 0.00 |
| oracle | 240 | 221 | calibrated_energy | 0.95 | 4.92 | 6.06 | 0.98 | 0.90 |
| oracle | 240 | 221 | learned_per_instrument | 0.97 | 3.11 | 3.85 | 0.99 | 0.93 |
| matched | 148 | 138 | fixed_100 | 1.00 | 19.89 | 26.38 | n/a | 0.00 |
| matched | 148 | 138 | calibrated_energy | 0.96 | 4.85 | 5.94 | 0.98 | 0.91 |
| matched | 148 | 138 | learned_per_instrument | 0.97 | 3.29 | 4.06 | 0.99 | 0.95 |
| common_support | 221 | 221 | fixed_100 | 1.00 | 26.44 | 34.10 | n/a | 0.00 |
| common_support | 221 | 221 | calibrated_energy | 1.00 | 4.98 | 6.12 | 0.98 | 1.00 |
| common_support | 221 | 221 | learned_per_instrument | 1.00 | 3.12 | 3.86 | 0.99 | 1.00 |

## Per-class MAE (oracle view)

| Class | Onsets | fixed_100 MAE (support/onsets) | calibrated_energy MAE (support/onsets) | learned_per_instrument MAE (support/onsets) |
| --- | --- | --- | --- | --- |
| crash | 50 | 19.68 (50/50) | 4.90 (48/50) | 3.28 (49/50) |
| hihat | 38 | 45.01 (38/38) | 5.23 (37/38) | 2.38 (36/38) |
| kick | 41 | 16.46 (41/41) | 6.17 (38/41) | 3.60 (41/41) |
| ride | 43 | 27.93 (43/43) | 4.06 (41/43) | 2.89 (42/43) |
| snare | 30 | 27.46 (30/30) | 4.16 (29/30) | 3.30 (26/30) |
| tom | 38 | 29.49 (38/38) | 4.92 (36/38) | 3.18 (38/38) |

Per-class values for the matched and common-support views are in the JSON artifact.

Fixture detector: 148 matched of 177 detected and 240 truth onsets (precision 0.84, recall 0.62; 29 false positives, 92 misses). simulated fixture detector; not a measured transcription result.

## Robustness checks

- Missing hits: coverage falls from 0.97 to 0.78, common support 178.
- Class confusion: agreement 0.88 on 240 onsets.
- Soft-drop predictor (fixed 100, threshold 40.00): MAE 27.14 -> 21.86 while coverage falls to 0.90.

| Estimator | MAE, original truth | MAE, swapped dynamics |
| --- | --- | --- |
| fixed_100 | 27.14 | 27.14 |
| calibrated_energy | 4.92 | 17.63 |
| learned_per_instrument | 3.11 | 18.46 |

## Existing matched baseline

From `research/velocity/results/velocity-adtof-matched.json` on 23074 matched onsets: constant 100 MAE 37.87, heuristic 23.57, shared learned 17.17, per-instrument learned 15.43 (per-instrument minus constant -22.43).

## Blind audition

42 notes, 16000 Hz, 0.006 s to render, 798024 bytes estimated. Instrument counts: crash 1, hihat 16, kick 4, ride 2, snare 16, tom 3. Audio committed: False (written to /tmp/opencode/velocity/audition). Every pair is level-matched and has identical notes, samples and onsets; the key is stored separately from the audio.

## Real GMD cache (held-out)

From `/tmp/opencode/velocity/work/features.json`: 150 held-out onsets, common support 150. Matched view: `unmeasured` (no ADTOF events were supplied; matched scoring lives in run_matched.py).

| Estimator | Coverage | MAE | RMSE | Pearson r | Accent order |
| --- | --- | --- | --- | --- | --- |
| fixed_100 | 1.00 | 40.27 | 45.00 | n/a | 0.00 |
| calibrated_energy | 1.00 | 24.86 | 30.19 | 0.52 | 0.70 |
| learned_per_instrument | 1.00 | 26.13 | 31.07 | 0.48 | 0.67 |

Per-class MAE (held-out):

| Class | Onsets | fixed_100 MAE (support/onsets) | calibrated_energy MAE (support/onsets) | learned_per_instrument MAE (support/onsets) |
| --- | --- | --- | --- | --- |
| hihat | 49 | 56.04 (49/49) | 24.35 (49/49) | 38.26 (49/49) |
| kick | 36 | 44.17 (36/36) | 13.41 (36/36) | 10.50 (36/36) |
| snare | 34 | 28.03 (34/34) | 38.26 (34/34) | 28.53 (34/34) |
| tom | 31 | 24.26 (31/31) | 24.26 (31/31) | 22.47 (31/31) |

Grouping: 4 held-out recording groups.

## Performance grouping

From `research/velocity/results/groove-subset-expanded-selection.json`: 177 recordings in 21 session groups (independent 4, training-overlap 17). Mixed-split groups: 0. Datasets: GMD; cross-dataset evidence `unmeasured` (no E-GMD metadata is available in this checkout; only GMD sessions were grouped).

## Deployment feasibility

- Static hosting of the audition set: feasible: the audition set is under 1 MB and fits static hosting (798024 estimated bytes).
- Browser playback: unmeasured; latency: unmeasured; peak memory: unmeasured; model size: unmeasured.
- Needed before a real assessment: browser decode and playback latency of the audition set; peak memory while playing the audition set; the production velocity model size and inference cost.

## Limitations

- Fixture predictions are hand-shaped to exercise the metrics; no dataset or model quality is claimed.
- A real GMD feature cache was scored, but the matched-onset view and E-GMD evidence remain unmeasured.
- MIDI velocity is the performer's or renderer's MIDI value, not measured acoustic force; nothing here infers acoustic truth from a mastered record.
- The audition WAVs are synthetic sample renderings, not recorded drums; listening evidence belongs outside PR acceptance.
- Browser playback, latency and memory of the audition set were not measured; only offline render bytes and runtime are reported.
