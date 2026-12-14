# MDB Drums separation + transcription baseline

- Generated: 2026-12-14T11:38:39+00:00
- Git SHA: `0298a2d7d4bb163cbbeefc5231bac61ef623ccf1`
- Dataset: MDB Drums `github-b29e2d6`
- Split: `validation` (MIREX 2017 test only)
- Tracks: MusicDelta_Beatles, MusicDelta_Country1, MusicDelta_FreeJazz, MusicDelta_Gospel, MusicDelta_Grunge, MusicDelta_Hendrix, MusicDelta_LatinJazz, MusicDelta_ModalJazz, MusicDelta_Punk, MusicDelta_SpeedMetal, MusicDelta_SwingJazz

## Aggregate

| Metric | Mixture | Demucs drums stem |
| --- | --- | --- |
| transcription macro_f1 | 0.6077609378295002 | 0.6281282692882811 |
| transcription onset_abs_error_median | 0.009503181818179662 | 0.00999999999999983 |
| transcription false_positives | 1314 | 1086 |
| transcription misses | 1487 | 1333 |

| Separation metric | Value |
| --- | --- |
| drums_si_sdr | -7.395491934841323 |
| drumless_si_sdr | 5.642256346080917 |
| residual_drums_db | -22.906415956850562 |
| non_drum_damage_lsd_db | 12.98640220415251 |

## Alignment protocol

- Raw separation metrics are primary. Alignment-corrected values are auxiliary, use one fixed rule for every track (cross-correlation lag; positive means the first signal is delayed), and are never substituted for the raw values.
- Mean mixture-vs-reference-drums lag: 2.632454545454545 ms (max |lag| 14.354 ms; 3 tracks at or above 5 ms).
- Mean drums SI-SDR: raw -7.395491934841323 dB, aligned -1.1867317455766158 dB; mean aligned drumless SI-SDR n/a (withdrawn).
- **Erratum:** per-track `aligned_drumless_si_sdr` and the aggregate mean aligned drumless SI-SDR are **withdrawn**. They were computed with an inverted slice pairing (`mixture[:n-lag]` against `drums[lag:]`, a `2*lag` offset). The code is fixed and covered by a synthetic regression test, but the values have not been regenerated because the MDB audio and model environments are not available in this revision environment. Raw metrics and aligned drums SI-SDR (from `_aligned_si_sdr`) are unaffected.

## Per track

| Track | Duration (s) | Mixture macro F1 | Demucs-stem macro F1 | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Residual drums (dB) | LSD (dB) | Mix-vs-drum lag (ms) | Aligned drums SI-SDR (dB) | Ride events |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MusicDelta_Beatles | 36.374 | 0.5979 | 0.5881 | -2.00 | 5.21 | -13.78 | 7.54 | 0.000 | -2.00 | 0 |
| MusicDelta_Country1 | 34.743 | 0.4022 | 0.6621 | -6.39 | 6.20 | -11.17 | 3.32 | -1.769 | -3.34 | 0 |
| MusicDelta_FreeJazz | 104.322 | 0.2922 | 0.3405 | -24.70 | 13.43 | -45.71 | 14.71 | -4.172 | 5.46 | 184 |
| MusicDelta_Gospel | 75.737 | 0.7201 | 0.7334 | -4.73 | 4.93 | -21.97 | 13.22 | 0.000 | -4.73 | 0 |
| MusicDelta_Grunge | 41.854 | 0.8480 | 0.8240 | -24.91 | -1.43 | -19.60 | 9.01 | 14.354 | -3.36 | 0 |
| MusicDelta_Hendrix | 19.844 | 0.9440 | 0.9974 | -16.55 | -1.98 | -31.76 | 8.45 | 10.476 | -7.14 | 0 |
| MusicDelta_LatinJazz | 66.966 | 0.4301 | 0.4479 | 1.69 | -1.77 | -29.22 | 27.97 | 0.000 | 1.69 | 95 |
| MusicDelta_ModalJazz | 103.779 | 0.2225 | 0.3027 | 5.90 | 17.72 | -17.18 | 11.94 | 0.000 | 5.90 | 359 |
| MusicDelta_Punk | 28.763 | 0.8198 | 0.8719 | -8.80 | 3.34 | -14.09 | 16.31 | 10.295 | -6.85 | 0 |
| MusicDelta_SpeedMetal | 36.008 | 0.9267 | 0.6449 | -3.27 | 1.73 | -22.83 | 13.73 | 0.000 | -3.27 | 0 |
| MusicDelta_SwingJazz | 89.513 | 0.4818 | 0.4965 | 2.43 | 14.68 | -24.65 | 16.64 | -0.227 | 4.59 | 3 |

## Production diagnostics

The drum-only stem is a close-miked mono track, not necessarily the drum component of the mix. `residual drums` is the drum energy left in `mixture - drum stem` (more negative is better); `stem vs multitrack sum` compares the drum-only stem with the sum of the metadata-labelled drum STEMS (RMS difference, LSD, SI-SDR).

| Track | Drum/mix RMS (dB) | Residual drums in mix-minus-drum (dB) | Multitrack drum stems | Stem vs sum RMS diff (dB) | Stem vs sum LSD (dB) | Stem vs sum SI-SDR (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| MusicDelta_Beatles | -14.81 | 0.62 | 1 | -18.96 | 14.75 | -0.78 |
| MusicDelta_Country1 | -23.28 | 6.74 | 1 | -24.86 | 16.62 | -5.52 |
| MusicDelta_FreeJazz | -15.82 | -0.42 | 1 | -27.39 | 6.90 | -29.81 |
| MusicDelta_Gospel | -12.42 | -13.11 | 1 | -19.03 | 8.80 | -3.95 |
| MusicDelta_Grunge | -12.65 | 0.63 | 1 | -17.38 | 11.97 | -31.66 |
| MusicDelta_Hendrix | -1.39 | -1.21 | 1 | -14.68 | 17.34 | -14.44 |
| MusicDelta_LatinJazz | 2.32 | -1.99 | 1 | -23.66 | 18.47 | 4.03 |
| MusicDelta_ModalJazz | -11.19 | -22.48 | 1 | -43.36 | 2.25 | 10.16 |
| MusicDelta_Punk | -11.44 | -23.16 | 1 | -21.06 | 7.67 | -6.91 |
| MusicDelta_SpeedMetal | -6.10 | -16.83 | 1 | -22.20 | 5.94 | -2.49 |
| MusicDelta_SwingJazz | -12.48 | -28.74 | 1 | -30.59 | 9.92 | -7.42 |

## Ride-cymbal coverage

- Tracks with reference ride events: 4 / 11
- Reference ride events: 641; reference crash events: 94
- ADTOF emits one merged CY+RD class. Native keeps reference ride and crash separate; cymbal_collapsed projects reference ride onto crash.

| Taxonomy view | Run | Macro F1 | Crash F1 | Ride F1 |
| --- | --- | --- | --- | --- |
| native | mixture | 0.5116 | 0.1759 | 0.0000 |
| native | drums | 0.5193 | 0.1810 | 0.0000 |
| cymbal_collapsed | mixture | 0.7486 | 0.8489 | n/a |
| cymbal_collapsed | drums | 0.7555 | 0.8429 | n/a |

## Limitations

- All 11 MIREX 2017 test tracks were run; one dataset's test split is directional, not a population estimate.
- ADTOF emits five GM classes (BD, SD, TT, HH, CY+RD); ride is merged into its crash class in the native comparison.
- ADTOF is CC BY-NC-SA 4.0 and is used for research evidence only, not product adoption.
- All tracks come from the MIREX 2017 test split of a 23-track MedleyDB subset, so genre coverage is narrow.
- CI CPU timings are not user-hardware or browser measurements.
- Demucs runs with overlap 0.1 (below its 0.25 default) to keep CPU runtime bounded.
- MDB Drums has no velocity ground truth; ADTOF also predicts no velocity, so velocity error is not reported.
- MDB Drums is CC BY-NC-SA 4.0 and is used for non-commercial research evidence only; no audio or annotations are committed.
- The reference drumless signal is the mono mixture minus the mono drum stem, not an independently mastered drumless mix.
