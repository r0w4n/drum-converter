# Velocity estimation on ADTOF-detected onsets

Production transcriber: `adtof-Frame_RNN-adtofAll-fold0` (commit `b3968fb332f69b65ee07c089fc62f436503755db`). Split: held-out, matching tolerance 50 ms, seeds [0].

Detector: 23074 matched of 31836 detected and 40900 truth onsets (precision 0.72, recall 0.56, F1 0.63). Onset error: mean abs 10.95 ms, signed -5.04 ms, p90 abs 26.46 ms. Instrument agreement 0.56 after collapsing ride/crash to cymbal.

## Oracle versus matched

| Estimator | Oracle MAE | Matched, truth label MAE | Matched, ADTOF label MAE | Selection | Timing | Labelling | Residual |
| --- | --- | --- | --- | --- | --- | --- | --- |
| constant | 44.05 | 37.87 | 37.87 | 6.18 | 0.00 | 0.00 | 0.00 |
| heuristic | 33.20 | 23.57 | 23.57 | 9.63 | 0.01 | 0.00 | 0.00 |
| learned_shared | 19.59 | 16.86 | 17.17 | 2.85 | -0.13 | -0.31 | 0.00 |
| learned_per_instrument | 17.65 | 15.14 | 15.43 | 2.68 | -0.16 | -0.29 | 0.00 |

## Per-instrument matched metrics (ADTOF label, seed 0)

| Estimator | Instrument | Support | MAE | RMSE | Pearson r |
| --- | --- | --- | --- | --- | --- |
| constant | crash | 333 | 28.22 | 38.53 | n/a |
| constant | hihat | 3863 | 44.23 | 48.90 | n/a |
| constant | kick | 5461 | 45.74 | 51.40 | n/a |
| constant | ride | 3074 | 33.65 | 37.84 | n/a |
| constant | snare | 7848 | 36.69 | 43.25 | n/a |
| constant | tom | 2495 | 20.97 | 24.95 | n/a |
| heuristic | crash | 333 | 30.27 | 37.61 | -0.05 |
| heuristic | hihat | 3863 | 18.71 | 23.12 | 0.17 |
| heuristic | kick | 5461 | 20.39 | 27.73 | 0.56 |
| heuristic | ride | 3074 | 26.53 | 32.88 | 0.37 |
| heuristic | snare | 7848 | 28.10 | 33.19 | 0.49 |
| heuristic | tom | 2495 | 19.27 | 23.38 | 0.35 |
| learned_shared | crash | 333 | 22.62 ± 0.00 | 27.51 ± 0.00 | 0.78 ± 0.00 |
| learned_shared | hihat | 3863 | 15.63 ± 0.00 | 21.03 ± 0.00 | 0.50 ± 0.00 |
| learned_shared | kick | 5461 | 12.95 ± 0.00 | 17.76 ± 0.00 | 0.84 ± 0.00 |
| learned_shared | ride | 3074 | 20.88 ± 0.00 | 26.52 ± 0.00 | 0.65 ± 0.00 |
| learned_shared | snare | 7848 | 18.79 ± 0.00 | 25.10 ± 0.00 | 0.76 ± 0.00 |
| learned_shared | tom | 2495 | 18.42 ± 0.00 | 22.52 ± 0.00 | 0.49 ± 0.00 |
| learned_per_instrument | crash | 333 | 17.27 ± 0.00 | 21.75 ± 0.00 | 0.85 ± 0.00 |
| learned_per_instrument | hihat | 3863 | 14.97 ± 0.00 | 20.21 ± 0.00 | 0.54 ± 0.00 |
| learned_per_instrument | kick | 5461 | 9.79 ± 0.00 | 15.22 ± 0.00 | 0.88 ± 0.00 |
| learned_per_instrument | ride | 3074 | 20.19 ± 0.00 | 24.93 ± 0.00 | 0.66 ± 0.00 |
| learned_per_instrument | snare | 7848 | 16.87 ± 0.00 | 23.53 ± 0.00 | 0.78 ± 0.00 |
| learned_per_instrument | tom | 2495 | 17.89 ± 0.00 | 22.31 ± 0.00 | 0.49 ± 0.00 |

## Detector by class

| Class | Truth | Detected | Matched truth | Matched detected | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| cymbal | 5854 | 5751 | 3407 | 4548 | 0.79 | 0.58 |
| hihat | 7906 | 5874 | 3863 | 4081 | 0.69 | 0.49 |
| kick | 8805 | 7176 | 5461 | 4690 | 0.65 | 0.62 |
| snare | 14604 | 9374 | 7848 | 6926 | 0.74 | 0.54 |
| tom | 3731 | 3661 | 2495 | 2829 | 0.77 | 0.67 |

## MAE by onset-error bucket (seed 0)

| Bucket | Support | constant | heuristic | learned_shared | learned_per_instrument |
| --- | --- | --- | --- | --- | --- |
| 0-10 ms | 14314 | 35.36 | 22.08 | 14.80 | 12.99 |
| 10-20 ms | 5437 | 38.70 | 24.49 | 16.49 | 14.72 |
| 20-30 ms | 1429 | 46.60 | 27.45 | 24.05 | 22.41 |
| 30-40 ms | 1053 | 47.95 | 28.63 | 27.19 | 25.85 |
| 40-50 ms | 841 | 47.62 | 30.10 | 29.26 | 28.66 |

## MAE by instrument agreement (seed 0)

| Group | Support | constant | heuristic | learned_shared | learned_per_instrument |
| --- | --- | --- | --- | --- | --- |
| agree | 12937 | 36.38 | 22.29 | 14.89 | 13.41 |
| disagree | 10137 | 39.76 | 25.20 | 19.37 | 17.34 |

## Limitations

- Groove MIDI velocity is the performer's MIDI velocity, not measured acoustic force.
- ADTOF has no velocity head; it supplies onset time and instrument class only, and the matched ground-truth event supplies the velocity target.
- ADTOF merges crash and ride into one CY+RD class; agreement is scored after collapsing truth ride/crash to cymbal, while velocity metrics keep the native six-class truth taxonomy.
- The matched subset is biased towards onsets ADTOF detects, and one-to-one greedy matching within the tolerance bounds onset-time error.
- Attribution is an arithmetic decomposition of support-weighted MAE, not a causal decomposition; components can share causes.
- ADTOF weights and Groove audio stay outside the checkout; no audio or weights are committed.
