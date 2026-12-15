# Production-onset matched velocity and onset-time-jittered training

Held-out Groove MIDI, ADTOF `Frame_RNN-adtofAll` fold 0 onsets, 50 ms one-to-one matching,
seeds 0/1/2 (mean ± population std).

- Detected 31836 onsets for 40900 truth onsets: precision 0.725, recall 0.564, 23074 matched.
- Onset error (detected - truth): bias -5.04 ms, mean |error| 10.95 ms, P90 26.46 ms.
- ADTOF instrument agreement with ground truth: 0.582 over 23074 matched onsets.

## Matched-onset velocity error (held-out)

| Training | Learned scope | Estimator | MAE | RMSE | Macro Pearson | Support |
| --- | --- | --- | --- | --- | --- | --- |
| plain | shared | constant | 37.87 ± 0.00 | 44.06 ± 0.00 | n/a | 23074 |
| plain | shared | heuristic | 23.57 ± 0.00 | 29.49 ± 0.00 | 0.312 ± 0.000 | 23074 |
| plain | shared | learned | 16.94 ± 0.06 | 22.61 ± 0.04 | 0.666 ± 0.005 | 23074 |
| plain | per-instrument | constant | 37.87 ± 0.00 | 44.06 ± 0.00 | n/a | 23074 |
| plain | per-instrument | heuristic | 23.57 ± 0.00 | 29.49 ± 0.00 | 0.312 ± 0.000 | 23074 |
| plain | per-instrument | learned | 15.10 ± 0.03 | 21.02 ± 0.01 | 0.708 ± 0.001 | 23074 |
| jitter | shared | constant | 37.87 ± 0.00 | 44.06 ± 0.00 | n/a | 23074 |
| jitter | shared | heuristic | 23.57 ± 0.00 | 29.49 ± 0.00 | 0.312 ± 0.000 | 23074 |
| jitter | shared | learned | 16.94 ± 0.02 | 22.53 ± 0.03 | 0.675 ± 0.002 | 23074 |
| jitter | per-instrument | constant | 37.87 ± 0.00 | 44.06 ± 0.00 | n/a | 23074 |
| jitter | per-instrument | heuristic | 23.57 ± 0.00 | 29.49 ± 0.00 | 0.312 ± 0.000 | 23074 |
| jitter | per-instrument | learned | 15.15 ± 0.03 | 20.97 ± 0.03 | 0.709 ± 0.003 | 23074 |

## Per-instrument matched MAE (learned, seed mean ± std)

| Training | Scope | crash | hihat | kick | ride | snare | tom |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain | shared | 23.67 ± 0.63 | 15.35 ± 0.04 | 12.21 ± 0.05 | 20.99 ± 0.04 | 18.69 ± 0.15 | 18.39 ± 0.06 |
| plain | per-instrument | 17.02 ± 0.09 | 15.19 ± 0.02 | 9.19 ± 0.03 | 20.07 ± 0.00 | 16.38 ± 0.03 | 17.48 ± 0.21 |
| jitter | shared | 23.71 ± 0.11 | 15.54 ± 0.04 | 12.37 ± 0.17 | 20.79 ± 0.04 | 18.67 ± 0.07 | 18.00 ± 0.09 |
| jitter | per-instrument | 17.03 ± 0.12 | 15.13 ± 0.05 | 8.85 ± 0.02 | 20.47 ± 0.00 | 16.57 ± 0.04 | 17.75 ± 0.21 |

## Oracle-onset learned MAE (held-out, unchanged onsets)

| Training | Scope | MAE | RMSE | Macro Pearson |
| --- | --- | --- | --- | --- |
| plain | shared | 19.67 ± 0.06 | 26.21 ± 0.05 | 0.540 ± 0.006 |
| plain | per-instrument | 17.62 ± 0.03 | 24.48 ± 0.02 | 0.621 ± 0.001 |
| jitter | shared | 19.70 ± 0.01 | 26.10 ± 0.01 | 0.553 ± 0.001 |
| jitter | per-instrument | 17.72 ± 0.02 | 24.38 ± 0.02 | 0.623 ± 0.001 |

## Jitter versus unchanged training (matched learned MAE)

- shared: plain 16.94 ± 0.06 -> jitter 16.94 ± 0.02 (delta -0.01)
- per-instrument: plain 15.10 ± 0.03 -> jitter 15.15 ± 0.03 (delta +0.05)
