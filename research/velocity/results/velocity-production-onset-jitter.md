# Velocity-estimation baseline

Target: per-onset MIDI velocity 1-127, per instrument. Velocity source: midi-derived (not acoustic dynamics).
Seeds: [0].

## Groove MIDI

Onsets: 96224 (129679 rows). Split counts: {'development': 66953, 'held-out': 39457, 'validation': 23269}. Jitter: discrete uniform over the symmetric grid over [-30, -20, -10, 10, 20, 30] ms, 1 replicate(s), seed 0, 33455 development rows.

| Estimator | Validation MAE | Held-out MAE | Held-out RMSE | Held-out macro r |
| --- | --- | --- | --- | --- |
| constant | 37.47 | 44.05 | 50.51 | n/a |
| heuristic | 29.89 | 25.37 | 31.41 | 0.27 |
| learned shared | 23.95 | 19.70 ± 0.01 | 26.10 ± 0.01 | 0.55 ± 0.00 |
| learned per-instrument | 22.44 | 17.69 ± 0.00 | 24.36 ± 0.00 | 0.63 ± 0.00 |

Per-instrument held-out metrics for the per-instrument learned model (mean ± std across seeds):

| Instrument | Support | MAE | RMSE | Pearson r |
| --- | --- | --- | --- | --- |
| crash | 535 | 20.25 ± 0.00 | 24.75 ± 0.00 | 0.83 ± 0.00 |
| hihat | 7654 | 16.37 ± 0.00 | 21.52 ± 0.00 | 0.43 ± 0.00 |
| kick | 8473 | 12.33 ± 0.00 | 20.06 ± 0.00 | 0.81 ± 0.00 |
| ride | 5055 | 23.56 ± 0.00 | 29.33 ± 0.00 | 0.52 ± 0.00 |
| snare | 14282 | 18.83 ± 0.00 | 25.89 ± 0.00 | 0.76 ± 0.00 |
| tom | 3458 | 20.11 ± 0.00 | 25.34 ± 0.00 | 0.39 ± 0.00 |

Matched-onset secondary view (adtof-Frame_RNN-adtofAll-fold0, ±50 ms, held-out): 23074 matched of 31836 detected and 40900 truth onsets (precision 0.72, recall 0.56).

| Estimator | Matched MAE | Matched RMSE | Matched macro r |
| --- | --- | --- | --- |
| constant | 37.87 | 44.06 | n/a |
| heuristic | 23.57 | 29.49 | 0.31 |
| learned | 15.12 | 20.94 | 0.71 |

## Limitations

- BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.
- Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.
- Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.
- Per-instrument learned models fall back to the shared model when development or validation support is below the documented thresholds; fallbacks are recorded.
- Seed variance is population variance across the listed seeds; deterministic models can legitimately report zero variance.
- Onset-time jitter is applied to development onsets only and drawn from a discrete uniform grid; validation and held-out onsets are unchanged. Jittered rows inflate development support, so per-instrument support thresholds count them.
- The matched-onset view is bounded by the detector's detection errors and the 50 ms matching tolerance, and the matched subset is biased towards onsets the detector finds. When --transcriber-events is not supplied it uses the non-production reference-spectral-flux detector.
- No pinned ADTOF checkout (MZehren/ADTOF b3968fb332f69b65ee07c089fc62f436503755db) or Frame_RNN_adtofAll_0 checkpoint is present in this environment, and TensorFlow/madmom are not part of the pinned velocity research environment. The reference spectral-flux detector is used only as clearly-labelled plumbing.
