# MDB Drums alignment + production diagnostics

- Generated: 2026-12-14T11:28:28+00:00
- Git SHA: `0298a2d7d4bb163cbbeefc5231bac61ef623ccf1`
- Tracks: 11
- Alignment protocol: Raw values are primary. Aligned values are auxiliary and use one fixed rule for every track: cross-correlation lag, positive meaning the first signal is delayed relative to the second.

> **Erratum:** the `Residual drums aligned` column and every `production_aligned_aux`
> value in the JSON are **withdrawn**. They were computed with an inverted slice
> pairing (`mixture[:n-lag]` against `drums[lag:]`, a `2*lag` offset). The code is
> fixed and covered by a synthetic regression test, but the values have not been
> regenerated because the MDB audio and model environments are not available in
> this revision environment. Raw values and aligned drums SI-SDR (from
> `_aligned_si_sdr`) are unaffected.

| Track | Duration (s) | Lag (ms) | Ride events | Drum/mix RMS (dB) | Residual drums raw (dB) | Residual drums aligned (dB) | MT drum stems | Stem-vs-sum SI-SDR (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MusicDelta_Hendrix | 19.844 | 10.476 | 0 | -1.39 | -1.21 | withdrawn | 1 | -14.44 |
| MusicDelta_Punk | 28.763 | 10.295 | 0 | -11.44 | -23.16 | withdrawn | 1 | -6.91 |
| MusicDelta_Country1 | 34.743 | -1.769 | 0 | -23.28 | 6.74 | withdrawn | 1 | -5.52 |
| MusicDelta_SpeedMetal | 36.008 | 0.000 | 0 | -6.10 | -16.83 | withdrawn | 1 | -2.49 |
| MusicDelta_Beatles | 36.374 | 0.000 | 0 | -14.81 | 0.62 | withdrawn | 1 | -0.78 |
| MusicDelta_Grunge | 41.854 | 14.354 | 0 | -12.65 | 0.63 | withdrawn | 1 | -31.66 |
| MusicDelta_LatinJazz | 66.966 | 0.000 | 95 | 2.32 | -1.99 | withdrawn | 1 | 4.03 |
| MusicDelta_Gospel | 75.737 | 0.000 | 0 | -12.42 | -13.11 | withdrawn | 1 | -3.95 |
| MusicDelta_SwingJazz | 89.513 | -0.227 | 3 | -12.48 | -28.74 | withdrawn | 1 | -7.42 |
| MusicDelta_ModalJazz | 103.779 | 0.000 | 359 | -11.19 | -22.48 | withdrawn | 1 | 10.16 |
| MusicDelta_FreeJazz | 104.322 | -4.172 | 184 | -15.82 | -0.42 | withdrawn | 1 | -29.81 |
