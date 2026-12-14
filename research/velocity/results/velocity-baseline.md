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

Matched-onset secondary view (reference-spectral-flux, tolerance 50 ms, held-out 2885 onsets):

| Estimator | MAE | RMSE | Macro r |
| --- | --- | --- | --- |
| constant | 28.74 | 34.45 | n/a |
| heuristic | 14.25 | 20.00 | 0.54 |
| learned | 15.51 | 20.39 | 0.31 |
- `Track00005`: 818 matched (915 detected, 2455 truth), instrument agreement 0.16
- `Track00010`: 579 matched (635 detected, 1435 truth), instrument agreement 0.03
- `Track00015`: 521 matched (980 detected, 985 truth), instrument agreement 0.50
- `Track00020`: 967 matched (1158 detected, 1407 truth), instrument agreement 0.14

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

Matched-onset secondary view (reference-spectral-flux, tolerance 50 ms, held-out 70 onsets):

| Estimator | MAE | RMSE | Macro r |
| --- | --- | --- | --- |
| constant | 38.00 | 42.69 | n/a |
| heuristic | 26.31 | 31.19 | 0.10 |
| learned | 24.46 | 31.04 | 0.09 |
- `drummer3/session1/42`: 12 matched (12 detected, 16 truth), instrument agreement 0.17
- `drummer7/session2/130`: 11 matched (17 detected, 22 truth), instrument agreement 0.36
- `drummer7/session2/51`: 4 matched (15 detected, 30 truth), instrument agreement 0.25
- `drummer7/session2/92`: 43 matched (54 detected, 86 truth), instrument agreement 0.56

## Limitations

- BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.
- Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.
- Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.
- Matched-onset view: onsets from reference-spectral-flux matched to MIDI events within 50 ms; the matched ground-truth instrument is used for the velocity features, so instrument-classification error is not measured here.
- The only benchmark transcriber available without optional weights is the non-production reference-spectral-flux model; the ADTOF adapter needs the optional adtof package, an inference callable and weights.
