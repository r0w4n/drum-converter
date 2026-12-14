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

Estimator cost on 6282 held-out onsets (20 repeats, includes standardisation and one-hot):

| Estimator | Serialized bytes | Parameters | ms/onset |
| --- | --- | --- | --- |
| heuristic | 304 | 12 | 0.000433 |
| learned (ridge) | 648 | 27 | 0.000230 |

Matched-onset secondary view (reference-spectral-flux): 1713 scored of 1713 matched (6282 reference, 3688 detected, 1975 false positives, 4569 misses, mean macro F1 0.25).

| Estimator | MAE | RMSE | Macro r | Support |
| --- | --- | --- | --- | --- |
| constant | 17.65 | 23.91 | n/a | 1713 |
| heuristic | 16.12 | 21.28 | 0.62 | 1713 |
| learned | 18.82 | 23.72 | 0.26 | 1713 |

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

Estimator cost on 150 held-out onsets (20 repeats, includes standardisation and one-hot):

| Estimator | Serialized bytes | Parameters | ms/onset |
| --- | --- | --- | --- |
| heuristic | 295 | 12 | 0.000302 |
| learned (ridge) | 648 | 27 | 0.000375 |

Matched-onset secondary view (reference-spectral-flux): 48 scored of 48 matched (154 reference, 98 detected, 50 false positives, 106 misses, mean macro F1 0.21).

| Estimator | MAE | RMSE | Macro r | Support |
| --- | --- | --- | --- | --- |
| constant | 37.35 | 40.35 | n/a | 48 |
| heuristic | 21.84 | 28.42 | 0.23 | 48 |
| learned | 38.44 | 50.20 | 0.03 | 48 |

## Limitations

- BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.
- Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.
- Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.
- The primary view scores oracle MIDI onsets. The matched-onset secondary view uses reference-spectral-flux, a non-production onset detector with crude band-energy instrument labels that emits no velocity; the estimator supplies the velocity.
