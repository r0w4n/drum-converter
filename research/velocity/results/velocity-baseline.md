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

Matched-onset secondary view (reference-spectral-flux, ±50 ms, held-out): 2885 matched of 3688 detected and 6282 truth onsets (precision 0.78, recall 0.46).

| Estimator | Matched MAE | Matched RMSE | Matched macro r |
| --- | --- | --- | --- |
| constant | 28.10 | 34.51 | n/a |
| heuristic | 15.59 | 20.84 | 0.56 |
| learned (ridge) | 16.65 | 21.58 | 0.31 |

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

Matched-onset secondary view (reference-spectral-flux, ±50 ms, held-out): 70 matched of 98 detected and 154 truth onsets (precision 0.71, recall 0.45).

| Estimator | Matched MAE | Matched RMSE | Matched macro r |
| --- | --- | --- | --- |
| constant | 38.00 | 42.69 | n/a |
| heuristic | 26.31 | 31.19 | 0.10 |
| learned (ridge) | 24.46 | 31.04 | 0.09 |

## Limitations

- BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.
- Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.
- Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.
- The matched-onset view uses the non-production reference-spectral-flux onset detector; its detection errors and the 50 ms matching tolerance bound the secondary scores, and the matched subset is biased towards onsets the detector finds.
- ADTOF was not evaluated: its optional package is not part of the pinned research environment and its adapter requires a pinned inference callable.
