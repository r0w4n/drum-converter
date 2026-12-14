# Velocity-estimation baseline

Target: per-onset MIDI velocity 1-127, per instrument. Velocity source: midi-derived (not acoustic dynamics).

## BabySlakh

Onsets: 34260. Split counts: {'development': 21866, 'validation': 6112, 'held-out': 6282}.

| Estimator | Validation MAE | Held-out MAE | Held-out RMSE | Held-out macro r |
| --- | --- | --- | --- | --- |
| constant | 32.48 | 30.71 | 38.78 | n/a |
| heuristic | 18.35 | 17.08 | 22.69 | 0.49 |
| learned (ridge) | 19.11 | 16.13 | 21.18 | 0.48 |

Per-instrument held-out MAE (support):

- **constant**: crash 53.49 (n=1197), hihat 29.56 (n=2525), kick 14.44 (n=1026), ride 33.17 (n=718), snare 18.39 (n=702), tom 23.97 (n=114)
- **heuristic**: crash 30.23 (n=1197), hihat 13.21 (n=2525), kick 14.20 (n=1026), ride 12.15 (n=718), snare 18.04 (n=702), tom 15.74 (n=114)
- **learned**: crash 27.87 (n=1197), hihat 13.13 (n=2525), kick 15.14 (n=1026), ride 7.55 (n=718), snare 17.27 (n=702), tom 15.02 (n=114)

Matched-onset secondary view (reference-spectral-flux, tolerance 0.05 s; estimators fitted on oracle development onsets):

| Split | Matched / reference | Precision | Recall |
| --- | --- | --- | --- |
| development | 4700 / 22283 | 0.48 | 0.21 |
| validation | 827 / 6185 | 0.28 | 0.13 |
| held-out | 1713 / 6282 | 0.46 | 0.27 |

| Estimator | Split | MAE | RMSE | Macro r | Support |
| --- | --- | --- | --- | --- | --- |
| constant | validation | 22.02 | 27.15 | n/a | 827 |
| constant | held-out | 17.65 | 23.91 | n/a | 1713 |
| heuristic | validation | 19.24 | 22.10 | 0.34 | 827 |
| heuristic | held-out | 16.12 | 21.28 | 0.62 | 1713 |
| learned | validation | 26.14 | 29.17 | -0.05 | 827 |
| learned | held-out | 20.17 | 24.83 | 0.27 | 1713 |

## Groove MIDI

Onsets: 9276. Split counts: {'development': 7940, 'validation': 1186, 'held-out': 150}.

| Estimator | Validation MAE | Held-out MAE | Held-out RMSE | Held-out macro r |
| --- | --- | --- | --- | --- |
| constant | 30.39 | 40.27 | 45.00 | n/a |
| heuristic | 33.27 | 24.86 | 30.19 | 0.11 |
| learned (ridge) | 30.15 | 19.38 | 25.36 | 0.37 |

Per-instrument held-out MAE (support):

- **constant**: hihat 56.04 (n=49), kick 44.17 (n=36), snare 28.03 (n=34), tom 24.26 (n=31)
- **heuristic**: hihat 24.35 (n=49), kick 13.41 (n=36), snare 38.26 (n=34), tom 24.26 (n=31)
- **learned**: hihat 10.49 (n=49), kick 18.09 (n=36), snare 30.69 (n=34), tom 22.50 (n=31)

Matched-onset secondary view (reference-spectral-flux, tolerance 0.05 s; estimators fitted on oracle development onsets):

| Split | Matched / reference | Precision | Recall |
| --- | --- | --- | --- |
| development | 1552 / 8271 | 0.39 | 0.19 |
| validation | 527 / 1186 | 0.66 | 0.44 |
| held-out | 48 / 154 | 0.49 | 0.31 |

| Estimator | Split | MAE | RMSE | Macro r | Support |
| --- | --- | --- | --- | --- | --- |
| constant | validation | 25.51 | 26.82 | n/a | 527 |
| constant | held-out | 37.35 | 40.35 | n/a | 48 |
| heuristic | validation | 44.51 | 49.76 | 0.35 | 527 |
| heuristic | held-out | 21.84 | 28.42 | 0.23 | 48 |
| learned | validation | 45.12 | 50.62 | 0.12 | 527 |
| learned | held-out | 22.24 | 28.97 | 0.26 | 48 |

## Limitations

- BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.
- Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.
- Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.
- Matched-onset scores use the non-production reference-spectral-flux transcriber; its instrument labels are a crude band heuristic and detection errors condition the velocity scores.
