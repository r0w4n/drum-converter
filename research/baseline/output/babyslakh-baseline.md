# BabySlakh separation + transcription baseline

- Generated: 2026-12-14T08:22:45+00:00
- Git SHA: `4b04b0ca8fcfc2b3df5cedfba6db24a26b8b270a`
- Split: `development`
- Tracks: Track00001, Track00002, Track00003

## Aggregate

| Metric | Mixture | Demucs drums stem |
| --- | --- | --- |
| transcription macro_f1 | 0.2761475007778775 | 0.25353090445035925 |
| transcription onset_abs_error_median | 0.009330777777781426 | 0.0049083333333304795 |
| transcription false_positives | 1746 | 734 |
| transcription misses | 3787 | 4293 |

| Separation metric | Value |
| --- | --- |
| drums_si_sdr | 10.022575242543791 |
| drumless_si_sdr | 15.910948633991424 |
| residual_drums_db | -26.294972589923873 |
| non_drum_damage_lsd_db | 11.858629820510108 |

## Per track

| Track | Mixture macro F1 | Demucs-stem macro F1 | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Residual drums (dB) | LSD (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| Track00001 | 0.3724 | 0.3774 | 14.62 | 21.33 | -33.13 | 13.11 |
| Track00002 | 0.3879 | 0.3357 | 5.54 | 11.24 | -25.90 | 7.22 |
| Track00003 | 0.0681 | 0.0474 | 9.90 | 15.17 | -19.86 | 15.25 |

## Limitations

- Only three BabySlakh tracks were run; this is a bounded subset, not a population estimate.
- BabySlakh audio is synthesized from MIDI sound-font rendering, so this is not real-acoustic evidence.
- ADTOF emits five GM classes (BD, SD, TT, HH, CY+RD) and no velocity; velocity error is not reported.
- ADTOF's CY+RD class merges ride and crash; the native six-class comparison penalises that taxonomy mismatch.
- Demucs separates at 44.1 kHz while BabySlakh is 16 kHz, so the audio is resampled up and back down.
- ADTOF is CC BY-NC-SA 4.0 and is used here for research evidence only, not product adoption.
- CI CPU timings are not user-hardware or browser measurements.
