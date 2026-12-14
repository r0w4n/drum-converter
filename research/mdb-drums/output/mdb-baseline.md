# MDB Drums separation + transcription baseline

- Generated: 2026-12-14T10:55:42+00:00
- Git SHA: `59cb5794a757289763f40fdc97d77849c876b06c`
- Dataset: MDB Drums `github-b29e2d6`
- Split: `validation` (MIREX 2017 test only)
- Tracks: MusicDelta_Hendrix, MusicDelta_Punk, MusicDelta_Country1

## Aggregate

| Metric | Mixture | Demucs drums stem |
| --- | --- | --- |
| transcription macro_f1 | 0.7220221755059836 | 0.8438133518516656 |
| transcription onset_abs_error_median | 0.009459499999999288 | 0.00999999999999924 |
| transcription false_positives | 111 | 43 |
| transcription misses | 39 | 24 |

| Separation metric | Value |
| --- | --- |
| drums_si_sdr | -10.58210336856382 |
| drumless_si_sdr | 2.5217203397851766 |
| residual_drums_db | -19.00750150742942 |
| non_drum_damage_lsd_db | 9.359773602311119 |

## Per track

| Track | Duration (s) | Mixture macro F1 | Demucs-stem macro F1 | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Residual drums (dB) | LSD (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MusicDelta_Hendrix | 19.844 | 0.9440 | 0.9974 | -16.55 | -1.98 | -31.76 | 8.45 |
| MusicDelta_Punk | 28.763 | 0.8198 | 0.8719 | -8.80 | 3.34 | -14.09 | 16.31 |
| MusicDelta_Country1 | 34.743 | 0.4022 | 0.6621 | -6.39 | 6.20 | -11.17 | 3.32 |

## Limitations

- Only 3 MDB Drums tracks were run; this is a bounded, directional subset, not a population estimate.
- All tracks come from the MIREX 2017 test split of a 23-track MedleyDB subset, so genre coverage is narrow.
- MDB Drums has no velocity ground truth; ADTOF also predicts no velocity, so velocity error is not reported.
- ADTOF emits five GM classes (BD, SD, TT, HH, CY+RD); ride is merged into its crash class in the native comparison.
- The reference drumless signal is the mono mixture minus the mono drum stem, not an independently mastered drumless mix.
- MDB Drums is CC BY-NC-SA 4.0 and is used for non-commercial research evidence only; no audio or annotations are committed.
- ADTOF is CC BY-NC-SA 4.0 and is used for research evidence only, not product adoption.
- Demucs runs with overlap 0.1 (below its 0.25 default) to keep CPU runtime bounded.
- CI CPU timings are not user-hardware or browser measurements.
