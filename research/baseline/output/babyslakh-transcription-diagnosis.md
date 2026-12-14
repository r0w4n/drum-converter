# BabySlakh transcription diagnosis: mixture vs Demucs stem

- Generated: 2026-12-14T10:56:03+00:00
- Git SHA: `61a19fa553b940e085dded1cd4b1cb9346776aec`
- Tracks: Track00001, Track00002, Track00003
- Threshold grid: 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50

## Input level and macro F1

| Input | Mean RMS dBFS | Mean peak dBFS | Native macro F1 | Collapsed macro F1 |
| --- | --- | --- | --- | --- |
| mixture | -20.32 | -1.071 | 0.276147 | 0.321177 |
| demucs | -27.121 | -3.86 | 0.253531 | 0.303046 |
| demucs_rms | -20.32 | 2.942 | 0.269545 | 0.322264 |
| mixture_peak | -19.249 | 0.0 | 0.274957 | 0.319303 |
| demucs_peak | -23.261 | 0.0 | 0.27296 | 0.326361 |
| oracle | -27.017 | -4.628 | 0.284138 | 0.333175 |
| oracle_rms | -20.32 | 2.069 | 0.294644 | 0.343465 |

## Per-class F1 (default thresholds, pooled counts)

| Input | BD | SD | TT | HH | CY+RD |
| --- | --- | --- | --- | --- | --- |
| mixture | 0.580 | 0.391 | 0.116 | 0.002 | 0.521 |
| demucs | 0.585 | 0.282 | 0.525 | 0.000 | 0.004 |
| oracle | 0.583 | 0.485 | 0.365 | 0.083 | 0.033 |

## Per-class activation statistics (primary inputs)

### mixture

| Class | max | mean | p95 | p99 | threshold | frames above |
| --- | --- | --- | --- | --- | --- | --- |
| BD | 0.899356 | 0.032947 | 0.225652 | 0.724948 | 0.22 | 3300 |
| SD | 0.887657 | 0.068167 | 0.368597 | 0.6791 | 0.24 | 5666 |
| TT | 0.807784 | 0.0328 | 0.183532 | 0.392385 | 0.32 | 1183 |
| HH | 0.402471 | 0.001972 | 0.008097 | 0.030685 | 0.22 | 36 |
| CY+RD | 0.852782 | 0.015491 | 0.052937 | 0.469836 | 0.3 | 1132 |

### demucs

| Class | max | mean | p95 | p99 | threshold | frames above |
| --- | --- | --- | --- | --- | --- | --- |
| BD | 0.840544 | 0.024812 | 0.168245 | 0.499286 | 0.22 | 2916 |
| SD | 0.786933 | 0.02252 | 0.103776 | 0.442392 | 0.24 | 1458 |
| TT | 0.714144 | 0.025425 | 0.147248 | 0.382852 | 0.32 | 917 |
| HH | 0.164491 | 0.001263 | 0.006076 | 0.021432 | 0.22 | 0 |
| CY+RD | 0.495098 | 0.000298 | 0.001225 | 0.003594 | 0.3 | 2 |

### oracle

| Class | max | mean | p95 | p99 | threshold | frames above |
| --- | --- | --- | --- | --- | --- | --- |
| BD | 0.874133 | 0.029215 | 0.226253 | 0.614831 | 0.22 | 3300 |
| SD | 0.83204 | 0.043416 | 0.206432 | 0.62049 | 0.24 | 2847 |
| TT | 0.815606 | 0.061486 | 0.303276 | 0.555218 | 0.32 | 3033 |
| HH | 0.623879 | 0.008336 | 0.02835 | 0.224414 | 0.22 | 672 |
| CY+RD | 0.829611 | 0.002017 | 0.004072 | 0.025304 | 0.3 | 78 |

## Threshold sweep (mean F1 across tracks; diagnosis only, not adopted)

| Input | Class | default F1 | best F1 | best threshold |
| --- | --- | --- | --- | --- |
| mixture | BD | 0.672609 | 0.677072 | 0.35 |
| mixture | SD | 0.547958 | 0.612008 | 0.35 |
| mixture | TT | 0.151161 | 0.258503 | 0.5 |
| mixture | HH | 0.001606 | 0.017484 | 0.1 |
| mixture | CY+RD | 0.28355 | 0.370577 | 0.1 |
| demucs | BD | 0.682825 | 0.682825 | 0.22 |
| demucs | SD | 0.414723 | 0.518775 | 0.1 |
| demucs | TT | 0.415357 | 0.4634 | 0.25 |
| demucs | HH | 0.0 | 0.0 | 0.1 |
| demucs | CY+RD | 0.008282 | 0.008282 | 0.1 |
| oracle | BD | 0.678964 | 0.678964 | 0.2 |
| oracle | SD | 0.66682 | 0.68701 | 0.2 |
| oracle | TT | 0.239454 | 0.296475 | 0.5 |
| oracle | HH | 0.050837 | 0.083467 | 0.1 |
| oracle | CY+RD | 0.068751 | 0.091417 | 0.1 |

## Limitations

- The subset is synthesized BabySlakh audio; the numbers are directional, not real-acoustic evidence.
- Activation statistics and the threshold sweep are diagnostic only; no threshold or model is adopted.
- The sweep changes one class threshold at a time while the other classes stay at their published values.
- Sweep F1 is the mean of per-track F1, while default per-class F1 pools counts across tracks.
- ADTOF predicts five GM classes and merges ride into its CY+RD class; the native six-class view penalises that taxonomy.
- BabySlakh is 16 kHz while ADTOF operates at 44.1 kHz, so all inputs are resampled up before inference.
- ADTOF is CC BY-NC-SA 4.0 and is used here for research evidence only, not product adoption.
