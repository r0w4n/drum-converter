# BabySlakh transcription diagnosis: normalised mixture vs Demucs stem

- Generated: 2026-12-14T12:24:57+00:00
- Git SHA: `d6399114b6c55b259cf955e06d245b2831373898`
- Tracks: Track00001, Track00002, Track00003
- Threshold grid: 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50
- Normalisation: rms (meter: rms), target -20.0 dBFS
- Crash band: 4000.0-8000.0 Hz

## Input level and macro F1

| Input | Mean RMS dBFS | Mean peak dBFS | Native macro F1 | Collapsed macro F1 | Onset median (s) |
| --- | --- | --- | --- | --- | --- |
| mixture | -20.0 | -0.751 | 0.273538 | 0.318048 | 0.009331 |
| demucs | -20.0 | 3.261 | 0.274406 | 0.328096 | 0.003358 |
| oracle | -20.0 | 2.389 | 0.294142 | 0.342868 | 0.009798 |
| mixture_raw | -20.32 | -1.071 | 0.276147 | 0.321177 | 0.009331 |
| demucs_raw | -27.121 | -3.86 | 0.253531 | 0.303046 | 0.004908 |
| oracle_raw | -27.017 | -4.628 | 0.284138 | 0.333175 | 0.009635 |
| mixture_roundtrip | -20.0 | -0.752 | 0.275755 | 0.320709 | 0.009331 |
| demucs_44k | -20.0 | 3.379 | 0.26146 | 0.312562 | 0.004163 |
| oracle_roundtrip | -20.0 | 2.39 | 0.294309 | 0.343069 | 0.009798 |

## Per-class F1 (default thresholds, pooled counts)

| Input | BD | SD | TT | HH | CY+RD |
| --- | --- | --- | --- | --- | --- |
| mixture | 0.581 | 0.386 | 0.117 | 0.002 | 0.513 |
| demucs | 0.585 | 0.392 | 0.538 | 0.000 | 0.004 |
| oracle | 0.582 | 0.511 | 0.363 | 0.107 | 0.044 |
| mixture_roundtrip | 0.580 | 0.388 | 0.131 | 0.002 | 0.511 |
| demucs_44k | 0.585 | 0.336 | 0.559 | 0.000 | 0.004 |
| oracle_roundtrip | 0.582 | 0.510 | 0.364 | 0.107 | 0.044 |

## Crash-band energy (common band, mean across tracks)

| Input | Band Hz | Band RMS dBFS | Band/total dB | Band fraction |
| --- | --- | --- | --- | --- |
| mixture | 4000.0-8000.0 | -40.018706 | -20.018706 | 0.011831 |
| demucs | 4000.0-8000.0 | -43.958843 | -23.958843 | 0.005654 |
| oracle | 4000.0-8000.0 | -39.278976 | -19.278976 | 0.012878 |
| mixture_roundtrip | 4000.0-8000.0 | -40.031313 | -20.031313 | 0.011785 |
| demucs_44k | 4000.0-8000.0 | -43.865082 | -23.865082 | 0.00575 |
| oracle_roundtrip | 4000.0-8000.0 | -39.290843 | -19.290844 | 0.012843 |

## Per-class activation statistics

### mixture

| Class | max | mean | p95 | p99 | threshold | frames above |
| --- | --- | --- | --- | --- | --- | --- |
| BD | 0.899847 | 0.032696 | 0.223607 | 0.722658 | 0.22 | 3279 |
| SD | 0.888243 | 0.068964 | 0.370995 | 0.679254 | 0.24 | 5771 |
| TT | 0.805197 | 0.033238 | 0.186612 | 0.396336 | 0.32 | 1204 |
| HH | 0.398102 | 0.00194 | 0.008021 | 0.030316 | 0.22 | 35 |
| CY+RD | 0.856143 | 0.015075 | 0.050795 | 0.460898 | 0.3 | 1087 |

### demucs

| Class | max | mean | p95 | p99 | threshold | frames above |
| --- | --- | --- | --- | --- | --- | --- |
| BD | 0.886219 | 0.028706 | 0.213653 | 0.569144 | 0.22 | 3212 |
| SD | 0.861037 | 0.029123 | 0.138257 | 0.535075 | 0.24 | 1995 |
| TT | 0.814762 | 0.028357 | 0.153645 | 0.413001 | 0.32 | 1145 |
| HH | 0.247493 | 0.001461 | 0.005009 | 0.029058 | 0.22 | 3 |
| CY+RD | 0.799825 | 0.000598 | 0.002201 | 0.007499 | 0.3 | 7 |

### oracle

| Class | max | mean | p95 | p99 | threshold | frames above |
| --- | --- | --- | --- | --- | --- | --- |
| BD | 0.884232 | 0.031294 | 0.260532 | 0.665038 | 0.22 | 3373 |
| SD | 0.870125 | 0.048285 | 0.237107 | 0.665607 | 0.24 | 3225 |
| TT | 0.835786 | 0.049572 | 0.262655 | 0.538839 | 0.32 | 2610 |
| HH | 0.591152 | 0.008336 | 0.026873 | 0.228901 | 0.22 | 687 |
| CY+RD | 0.839323 | 0.00381 | 0.008617 | 0.058441 | 0.3 | 170 |

### mixture_roundtrip

| Class | max | mean | p95 | p99 | threshold | frames above |
| --- | --- | --- | --- | --- | --- | --- |
| BD | 0.899935 | 0.032718 | 0.224471 | 0.722566 | 0.22 | 3286 |
| SD | 0.889502 | 0.068736 | 0.369198 | 0.678714 | 0.24 | 5749 |
| TT | 0.804251 | 0.033136 | 0.185371 | 0.393024 | 0.32 | 1198 |
| HH | 0.39437 | 0.001931 | 0.007996 | 0.03029 | 0.22 | 33 |
| CY+RD | 0.854606 | 0.01486 | 0.050884 | 0.452333 | 0.3 | 1067 |

### demucs_44k

| Class | max | mean | p95 | p99 | threshold | frames above |
| --- | --- | --- | --- | --- | --- | --- |
| BD | 0.86879 | 0.028243 | 0.193748 | 0.607397 | 0.22 | 3131 |
| SD | 0.832933 | 0.021272 | 0.088236 | 0.521102 | 0.24 | 1695 |
| TT | 0.808239 | 0.028572 | 0.167858 | 0.490825 | 0.32 | 1394 |
| HH | 0.16599 | 0.000748 | 0.002866 | 0.013857 | 0.22 | 0 |
| CY+RD | 0.597069 | 0.000623 | 0.002094 | 0.010467 | 0.3 | 4 |

### oracle_roundtrip

| Class | max | mean | p95 | p99 | threshold | frames above |
| --- | --- | --- | --- | --- | --- | --- |
| BD | 0.884632 | 0.031267 | 0.260516 | 0.664081 | 0.22 | 3376 |
| SD | 0.870741 | 0.048221 | 0.237074 | 0.665675 | 0.24 | 3222 |
| TT | 0.835193 | 0.049284 | 0.261892 | 0.536369 | 0.32 | 2590 |
| HH | 0.586196 | 0.00832 | 0.026864 | 0.225904 | 0.22 | 681 |
| CY+RD | 0.838577 | 0.00385 | 0.008704 | 0.059852 | 0.3 | 172 |

## Snare residual

- Classification: **separation damage remains**
- The Demucs snare F1 trails the oracle stem by 0.119 while being within 0.01 of the mixture: both mixture and stem are equally weak, so this is partly a model limitation on this material, but separation does not recover the oracle headroom.
- Snare F1: mixture 0.386404, Demucs 0.392157, oracle 0.510756

## Controlled cymbal-loss hypothesis

| Control | Treatment | Variable | CY+RD F1 | Frames above | Band/total delta dB | Recovered |
| --- | --- | --- | --- | --- | --- | --- |
| mixture | mixture_roundtrip | 16 kHz -> 44.1 kHz -> 16 kHz round trip | 0.513458 -> 0.511403 | 1087 -> 1067 | -0.012607 | False |
| demucs | demucs_44k | keep the separated stem at the model's 44.1 kHz rate | 0.003711 -> 0.003711 | 7 -> 4 | 0.093761 | False |
| oracle | oracle_roundtrip | 16 kHz -> 44.1 kHz -> 16 kHz round trip | 0.04417 -> 0.04417 | 170 -> 172 | -0.011868 | False |

**Conclusion:** The 16 kHz <-> 44.1 kHz round trip does not explain the cymbal activation loss on this subset: neither resampling the mixture/oracle up and back nor keeping the Demucs stem at 44.1 kHz recovers CY+RD F1 or doubles its activations. Separation (or the model's cymbal response) remains the leading explanation.

## Threshold sweep (mean F1 across tracks; diagnosis only, not adopted)

| Input | Class | default F1 | best F1 | best threshold |
| --- | --- | --- | --- | --- |
| mixture | BD | 0.674592 | 0.678087 | 0.35 |
| mixture | SD | 0.531717 | 0.605852 | 0.35 |
| mixture | TT | 0.152594 | 0.258503 | 0.5 |
| mixture | HH | 0.001606 | 0.015256 | 0.1 |
| mixture | CY+RD | 0.280719 | 0.363193 | 0.1 |
| demucs | BD | 0.682433 | 0.682433 | 0.22 |
| demucs | SD | 0.546864 | 0.584332 | 0.15 |
| demucs | TT | 0.408856 | 0.410292 | 0.35 |
| demucs | HH | 0.0 | 0.005556 | 0.1 |
| demucs | CY+RD | 0.008282 | 0.012346 | 0.1 |
| oracle | BD | 0.677959 | 0.677959 | 0.15 |
| oracle | SD | 0.698931 | 0.702574 | 0.25 |
| oracle | TT | 0.232088 | 0.340195 | 0.5 |
| oracle | HH | 0.064257 | 0.088854 | 0.1 |
| oracle | CY+RD | 0.091615 | 0.11784 | 0.1 |

## Limitations

- The subset is synthesized BabySlakh audio; the numbers are directional, not real-acoustic evidence.
- Activation statistics and the threshold sweep are diagnostic only; no threshold or model is adopted.
- The sweep changes one class threshold at a time while the other classes stay at their published values.
- Sweep F1 is the mean of per-track F1, while default per-class F1 pools counts across tracks.
- ADTOF predicts five GM classes and merges ride into its CY+RD class; the native six-class view penalises that taxonomy.
- BabySlakh is 16 kHz while ADTOF operates at 44.1 kHz, so all inputs are resampled up before inference.
- ADTOF is CC BY-NC-SA 4.0 and is used here for research evidence only, not product adoption.
- Normalisation is a fixed gain per input; it does not change the model or peak-picking thresholds.
- Crash-band energy is a fixed high-frequency band proxy, not a crash-specific detector.
- The round-trip hypothesis changes one stage at a time; it cannot prove where energy was lost inside Demucs.
