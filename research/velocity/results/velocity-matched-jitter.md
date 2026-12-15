# Velocity-estimation baseline

Target: per-onset MIDI velocity 1-127, per instrument. Velocity source: midi-derived (not acoustic dynamics).
Seeds: [0, 1, 2].

## Groove MIDI

Onsets: 96224 (129679 rows). Split counts: {'development': 66953, 'validation': 23269, 'held-out': 39457}. Jitter: discrete uniform over the symmetric grid over [-30, -20, -10, 10, 20, 30] ms, 1 replicate(s), seed 0, 33455 development rows.

| Estimator | Validation MAE | Held-out MAE | Held-out RMSE | Held-out macro r |
| --- | --- | --- | --- | --- |
| constant | 37.47 | 44.05 | 50.51 | n/a |
| heuristic | 29.88 | 25.35 | 31.40 | 0.27 |
| learned per-instrument | 22.44 | 17.72 ± 0.02 | 24.38 ± 0.02 | 0.62 ± 0.00 |

Per-instrument held-out metrics for the per-instrument learned model (mean ± std across seeds):

| Instrument | Support | MAE | RMSE | Pearson r |
| --- | --- | --- | --- | --- |
| crash | 535 | 20.27 ± 0.10 | 24.73 ± 0.10 | 0.83 ± 0.00 |
| hihat | 7654 | 16.34 ± 0.03 | 21.48 ± 0.03 | 0.44 ± 0.00 |
| kick | 8473 | 12.33 ± 0.01 | 20.03 ± 0.03 | 0.82 ± 0.00 |
| ride | 5055 | 23.56 ± 0.00 | 29.33 ± 0.00 | 0.52 ± 0.00 |
| snare | 14282 | 18.88 ± 0.04 | 25.91 ± 0.02 | 0.76 ± 0.00 |
| tom | 3458 | 20.31 ± 0.14 | 25.56 ± 0.16 | 0.38 ± 0.01 |

Matched-onset secondary view (adtof-Frame_RNN-adtofAll-fold0, ±50 ms, held-out): 23074 matched of 31836 detected and 40900 truth onsets (precision 0.72, recall 0.56).

| Estimator | Matched MAE | Matched RMSE | Matched macro r |
| --- | --- | --- | --- |
| constant | 37.87 | 44.06 | n/a |
| heuristic | 23.57 | 29.49 | 0.31 |
| learned | 15.12 | 20.94 | 0.71 |

Onset attribution: 23074 matched pairs, bias -5.04 ms, mean |error| 10.95 ms, P90 26.46 ms, max 50.00 ms; detector instrument agreement 0.58 over 23074 labelled pairs.

Matched per-instrument metrics, constant:

| Instrument | Support | MAE | RMSE | Pearson r |
| --- | --- | --- | --- | --- |
| crash | 333 | 28.22 | 38.53 | n/a |
| hihat | 3863 | 44.23 | 48.90 | n/a |
| kick | 5461 | 45.74 | 51.40 | n/a |
| ride | 3074 | 33.65 | 37.84 | n/a |
| snare | 7848 | 36.69 | 43.25 | n/a |
| tom | 2495 | 20.97 | 24.95 | n/a |

Matched per-instrument metrics, heuristic:

| Instrument | Support | MAE | RMSE | Pearson r |
| --- | --- | --- | --- | --- |
| crash | 333 | 30.27 | 37.61 | -0.05 |
| hihat | 3863 | 18.71 | 23.12 | 0.17 |
| kick | 5461 | 20.39 | 27.73 | 0.56 |
| ride | 3074 | 26.53 | 32.88 | 0.37 |
| snare | 7848 | 28.10 | 33.19 | 0.49 |
| tom | 2495 | 19.27 | 23.38 | 0.35 |

Matched per-instrument metrics, learned:

| Instrument | Support | MAE | RMSE | Pearson r |
| --- | --- | --- | --- | --- |
| crash | 333 | 16.92 | 21.08 | 0.87 |
| hihat | 3863 | 15.20 | 20.31 | 0.54 |
| kick | 5461 | 8.82 | 14.13 | 0.90 |
| ride | 3074 | 20.47 | 25.05 | 0.66 |
| snare | 7848 | 16.54 | 23.10 | 0.80 |
| tom | 2495 | 17.46 | 21.65 | 0.52 |

## Limitations

- BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.
- Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.
- Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.
- Per-instrument learned models fall back to the shared model when development or validation support is below the documented thresholds; fallbacks are recorded.
- Seed variance is population variance across the listed seeds; deterministic models can legitimately report zero variance.
- Onset-time jitter is applied to development onsets only and drawn from a discrete uniform grid; validation and held-out onsets are unchanged. Jittered rows inflate development support, so per-instrument support thresholds count them.
- The matched-onset view is bounded by the detector's detection errors and the 50 ms matching tolerance, and the matched subset is biased towards onsets the detector finds. When --transcriber-events is not supplied it uses the non-production reference-spectral-flux detector.
- Matched onsets use event output from adtof-Frame_RNN-adtofAll-fold0 (pinned production ADTOF); the ground-truth instrument of the matched event still supplies the velocity feature context and per-instrument grouping.
