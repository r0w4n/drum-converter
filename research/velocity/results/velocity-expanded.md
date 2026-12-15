# Velocity-estimation baseline

Target: per-onset MIDI velocity 1-127, per instrument. Velocity source: midi-derived (not acoustic dynamics).
Seeds: [0, 1, 2].

## Groove MIDI

Onsets: 96224. Split counts: {'development': 33498, 'held-out': 39457, 'validation': 23269}.

| Estimator | Validation MAE | Held-out MAE | Held-out RMSE | Held-out macro r |
| --- | --- | --- | --- | --- |
| constant | 37.47 | 44.05 | 50.51 | n/a |
| heuristic | 29.88 | 25.35 | 31.40 | 0.27 |
| learned shared | 24.08 | 19.67 ± 0.06 | 26.21 ± 0.05 | 0.54 ± 0.01 |
| learned per-instrument | 22.66 | 17.62 ± 0.03 | 24.48 ± 0.02 | 0.62 ± 0.00 |

Per-instrument held-out metrics for the per-instrument learned model (mean ± std across seeds):

| Instrument | Support | MAE | RMSE | Pearson r |
| --- | --- | --- | --- | --- |
| crash | 535 | 20.18 ± 0.06 | 24.75 ± 0.14 | 0.83 ± 0.00 |
| hihat | 7654 | 16.41 ± 0.02 | 21.79 ± 0.03 | 0.43 ± 0.00 |
| kick | 8473 | 12.49 ± 0.03 | 20.30 ± 0.03 | 0.81 ± 0.00 |
| ride | 5055 | 23.61 ± 0.00 | 29.69 ± 0.00 | 0.52 ± 0.00 |
| snare | 14282 | 18.46 ± 0.02 | 25.71 ± 0.02 | 0.76 ± 0.00 |
| tom | 3458 | 20.23 ± 0.14 | 25.72 ± 0.12 | 0.38 ± 0.01 |

Matched-onset secondary view (reference-spectral-flux, ±50 ms, held-out): 15592 matched of 19567 detected and 40900 truth onsets (precision 0.80, recall 0.38).

| Estimator | Matched MAE | Matched RMSE | Matched macro r |
| --- | --- | --- | --- |
| constant | 37.15 | 43.78 | n/a |
| heuristic | 22.30 | 28.97 | 0.25 |
| learned | 27.40 | 35.99 | 0.29 |

## Limitations

- BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.
- Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.
- Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.
- Per-instrument learned models fall back to the shared model when development or validation support is below the documented thresholds; fallbacks are recorded.
- Seed variance is population variance across the listed seeds; deterministic models can legitimately report zero variance.
- The matched-onset view uses the non-production reference-spectral-flux onset detector; its detection errors and the 50 ms matching tolerance bound the secondary scores, and the matched subset is biased towards onsets the detector finds.
- No pinned ADTOF checkout (MZehren/ADTOF b3968fb332f69b65ee07c089fc62f436503755db) or Frame_RNN_adtofAll_0 checkpoint is present in this environment, and TensorFlow/madmom are not part of the pinned velocity research environment. The reference spectral-flux detector is used only as clearly-labelled plumbing.
