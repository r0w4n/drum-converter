# Velocity dynamics comparison and blind audition

Evidence kind: `deterministic-contract-fixture`. Real GMD/E-GMD evidence: `unmeasured`.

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

42 notes, 16000 Hz, 0.006 s to render, 798024 bytes estimated. Instrument counts: crash 1, hihat 16, kick 4, ride 2, snare 16, tom 3. Audio committed: False (written to /tmp/opencode/velocity-dynamics-audition). Every pair is level-matched and has identical notes, samples and onsets; the key is stored separately from the audio.

## Limitations

- Fixture predictions are hand-shaped to exercise the metrics; no dataset or model quality is claimed.
- GMD/E-GMD audio, MIDI and E-GMD metadata were not available, so the real oracle, matched and common-support comparison is unmeasured.
- MIDI velocity is the performer's or renderer's MIDI value, not measured acoustic force; nothing here infers acoustic truth from a mastered record.
- The audition WAVs are synthetic sample renderings, not recorded drums; listening evidence belongs outside PR acceptance.
- Browser playback, latency and memory of the audition set were not measured; only offline render bytes and runtime are reported.
