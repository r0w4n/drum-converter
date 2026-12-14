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

Matched detected onsets (secondary view):

- development: 4700 scored of 9857 detected (5157 false positives, 17583 misses)
- validation: 827 scored of 2935 detected (2108 false positives, 5358 misses)
- held-out: 1713 scored of 3688 detected (1975 false positives, 4569 misses)

| Estimator | Split | Support | MAE | RMSE | Macro r |
| --- | --- | --- | --- | --- | --- |
| constant | validation | 827 | 22.02 | 27.15 | n/a |
| constant | held-out | 1713 | 17.65 | 23.91 | n/a |
| heuristic | validation | 827 | 19.24 | 22.10 | 0.34 |
| heuristic | held-out | 1713 | 16.12 | 21.28 | 0.62 |
| learned | validation | 827 | 23.95 | 27.32 | -0.03 |
| learned | held-out | 1713 | 18.82 | 23.72 | 0.26 |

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

Matched detected onsets (secondary view):

- development: 1552 scored of 3968 detected (2416 false positives, 6719 misses)
- validation: 527 scored of 795 detected (268 false positives, 659 misses)
- held-out: 48 scored of 98 detected (50 false positives, 106 misses)

| Estimator | Split | Support | MAE | RMSE | Macro r |
| --- | --- | --- | --- | --- | --- |
| constant | validation | 527 | 25.51 | 26.82 | n/a |
| constant | held-out | 48 | 37.35 | 40.35 | n/a |
| heuristic | validation | 527 | 44.51 | 49.76 | 0.35 |
| heuristic | held-out | 48 | 21.84 | 28.42 | 0.23 |
| learned | validation | 527 | 64.00 | 68.51 | 0.19 |
| learned | held-out | 48 | 38.44 | 50.20 | 0.03 |

## Limitations

- BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.
- Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.
- Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.
- The matched-onset view uses the non-production reference-spectral-flux transcriber, whose instrument labels are a crude band-energy heuristic; only kick/snare/hihat can match.
- Velocity estimators were fitted on oracle onsets with MIDI instrument labels, so applying them to detected onsets shifts the feature distribution (labels and recording context).
