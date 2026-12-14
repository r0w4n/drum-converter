# Experiment: MDB Drums full MIREX test split with alignment and stem-production diagnosis

- **Status:** complete with erratum (all 11 MIREX test tracks; real Demucs + ADTOF; alignment and production diagnosed, aligned auxiliary values withdrawn pending regeneration)
- **Owner / issue:** r0w4n/drum-converter issue #35
- **Date:** 2026-12-14
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md)
  permits non-commercial research use of NC-licensed material. No model or
  dataset is adopted by this record.
- **Code and results:** [`research/mdb-drums/`](../../../research/mdb-drums/)
- **Previous baseline (three tracks):** [`2026-12-14-mdb-drums-separation-transcription-baseline.md`](2026-12-14-mdb-drums-separation-transcription-baseline.md)
- **Synthesized comparison:** [`2026-12-14-babyslakh-separation-transcription-baseline.md`](2026-12-14-babyslakh-separation-transcription-baseline.md)
- **Taxonomy source:** [`research/datasets/instrument-taxonomy.yaml`](../../../research/datasets/instrument-taxonomy.yaml) and [`2026-12-14-ground-truth-taxonomy.md`](2026-12-14-ground-truth-taxonomy.md)

## Hypothesis

Extending the MDB Drums baseline from three tracks to the full 11-track MIREX
2017 test split will make the mixture-versus-Demucs-stem transcription direction
and the low separation SI-SDR more reliable to interpret. Two specific
explanations for negative SI-SDR are tested: (a) the drum-only stem is not
sample-aligned with the mix, and (b) the close-miked drum-only stem is not the
drum component of the mix, so the separation metric partly measures production
rather than model error. Ride-cymbal coverage is expected to change the ADTOF
taxonomy conclusion because ADTOF emits one merged CY+RD class.

**Outcome:** supported for both diagnoses. Alignment explains a large part of the
negative drums SI-SDR (mean raw -7.40 dB, aligned -1.19 dB) but not all of it.
The drum-only stem differs substantially from the summed multi-track drum STEMS
(stem-vs-sum SI-SDR -31.66 to +10.16 dB), so production differences are a real
component of the separation result. The full split contains 641 ride events, and
ADTOF's merged CY+RD class costs about 0.24 macro F1 in the native taxonomy
(0.5116→0.7486 mixture; 0.5193→0.7555 stem when ride is collapsed onto crash).
The mixture-versus-stem transcription direction is only weakly "stem better" on
aggregate and reverses on three tracks.

## Correction (revision)

The alignment-corrected **auxiliary** values in this record and in the committed
JSON/Markdown were computed with an inverted slice pairing. The lag came from
`_best_lag(mixture, drums)` (positive means the mixture is delayed), but
`_alignment_slices` was called with the drum stem as the first ("delayed")
signal. For non-zero lag that paired `mixture[:n-lag]` with `drums[lag:]`, an
offset of `2*lag`, instead of `mixture[lag:]` with `drums[:n-lag]`.

- **Withdrawn:** the aligned drumless SI-SDR (previously mean 5.40 dB), the
  `production_aligned_aux` residual-drums and aligned stem-vs-sum values, and the
  claim that Punk's apparent cancellation was mostly misalignment (previously
  -23.16 to -0.03 dB). The affected per-track and aggregate JSON fields are set
  to `null` and marked in the Markdown outputs.
- **Not affected:** all raw metrics, the transcription and ride-coverage
  results, the lag estimates, and the aligned drums SI-SDR produced by
  `_aligned_si_sdr` (mean -1.19 dB).
- **Fix:** `_aligned_views` in `run_mdb_baseline.py` now derives the slices from
  the same signal order as the lag; both call sites use it. A synthetic
  delayed-signal regression test covers both lag directions
  (`research/mdb-drums/tests/test_alignment.py`).
- **Outstanding:** the affected values have not been regenerated. The MDB audio,
  Demucs/ADTOF environments and model weights are not available in this
  revision environment, so the real-data numbers must be regenerated where the
  pinned environment exists.

## Baseline

The previous MDB record: three tracks (`MusicDelta_Hendrix`, `MusicDelta_Punk`,
`MusicDelta_Country1`), drums SI-SDR -10.58 dB, drumless SI-SDR 2.52 dB, macro
F1 0.7220 (mixture) and 0.8438 (Demucs stem), with no ride events and a
~10.5 ms stem misalignment on two tracks. Its recommendation was a larger
subset, an alignment protocol decision, production diagnosis and ride coverage.
This record executes that recommendation with the same models, thresholds,
matching (±50 ms) and `--overlap 0.1`.

## Change

Four changes, all research-side:

1. **Full split.** All 11 MIREX 2017 test tracks instead of the three shortest.
2. **Alignment protocol.** Per-track cross-correlation lag is measured and
   reported. Raw separation metrics remain primary. Alignment-corrected values
   are auxiliary, use one fixed rule for every track, and are never substituted
   for the raw values. This is recorded as a protocol decision, not a silent
   adjustment.
3. **Production diagnosis.** The drum-only stem is compared with the sum of the
   metadata-labelled drum multi-track STEMS (RMS difference, LSD, SI-SDR), and
   the drum energy left in `mixture - drum stem` is measured before and after
   alignment.
4. **Ride coverage.** Per-track ride counts and ADTOF CY+RD native versus
   cymbal-collapsed results are reported.

No model, threshold, tolerance or benchmark metric definition changed.
`benchmark/` was used as a library and was not modified.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums (MedleyDB subset) | pinned commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; official archive SHA-256 `e797b2c8548e62433b8dcc2cecf018c23c441ece238b2ab086a6466e34abc0e3` (1,480,096,337 B) | CC BY-NC-SA 4.0 | MIREX 2017 **test** only |
| Split | 11 tracks: Beatles, Country1, FreeJazz, Gospel, Grunge, Hendrix, LatinJazz, ModalJazz, Punk, SpeedMetal, SwingJazz | per-file SHA-256 in [`research/mdb-drums/output/mdb-manifest.json`](../../../research/mdb-drums/output/mdb-manifest.json); 637.903 s of audio | CC BY-NC-SA 4.0 | validation |
| Separation model | Demucs `htdemucs` (`demucs==4.0.1`) | weights `955717e8-8726e21a.th`, 84,141,911 B, SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4` | Code MIT; weight terms unstated upstream | none |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0, commit `b3968fb332f69b65ee07c089fc62f436503755db` | checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779` (5,419,973 B); index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` (8,569 B) | CC BY-NC-SA 4.0 | none |

The manifest was regenerated for all 11 test tracks. The official 1.5 GB archive
was not used in this CI run because a single bounded command cannot complete the
download; the same pinned commit's individual files were fetched from
`raw.githubusercontent.com` at that commit. This is the same publication, not a
mirror. As a cross-check, the per-file SHA-256 values for the three tracks that
overlap the previous committed manifest (`Hendrix`, `Punk`, `Country1`) match it
exactly. `drum_bench validate-manifest --verify-files` reports `valid: true`,
`gated: true`, 11 validation tracks. Demucs weights and both ADTOF checkpoint
checksums match the previous record.

### Licence acknowledgement

MDB Drums is CC BY-NC-SA 4.0. Use here is non-commercial research only, under
ADR-0001. Attribution: MDB Drums by Carl Southall, built from MedleyDB
(NYU MARL). No MDB audio or annotation file is committed; only this
repository's own scripts, a manifest of relative paths plus checksums, and
small metric tables are kept. No derived annotation file is redistributed.

## Parameters

- Demucs: `htdemucs`, CPU, `shifts=0`, `split=True`, `overlap=0.1`.
- ADTOF: published per-class peak-picking thresholds, no retuning. Five GM
  classes: BD 35, SD 38, TT 47, HH 42, CY+RD 49.
- Matching: benchmark default ±50 ms, greedy nearest one-to-one per instrument.
- Taxonomy: MDB subclass labels through the merged taxonomy, rolled up to
  `kick, snare, hihat, tom, ride, crash`; non-scoring classes dropped.
- Multi-track stem selection: STEMS whose `instrument` label in the published
  `<track>_METADATA.yaml` contains a drum/percussion keyword (`drum`, `kick`,
  `snare`, `tom`, `hi-hat`, `hihat`, `hat`, `cymbal`, `ride`, `crash`,
  `percussion`). This is a recorded rule, not a hand-picked list.

## Execution environment

- Code commit at run time: `0298a2d7d4bb163cbbeefc5231bac61ef623ccf1`.
- OS / hardware: Linux, 4 vCPU, 15 GiB RAM, CPU only.
- Python 3.14.4. Demucs venv: `demucs 4.0.1`, `torch 2.15.0+cpu`,
  `torchaudio 2.11.1+cpu`, `numpy 2.5.5`, `soundfile 0.14.0`, `drum-bench 0.1.0`.
  ADTOF venv: `tensorflow 2.22.0`, `tf_keras 2.22.0`, `madmom 0.17.dev0`,
  `librosa 1.0.1`, `numpy 2.5.5`, `pandas 3.1.2`, `scikit-learn 1.10.0`,
  `soundfile 0.14.0`, `soxr 1.2.0`, `drum-bench 0.1.0`.
- Exact commands (paths abbreviated; `$ROOT` is the extracted pinned tree):

```bash
BASE=$RUNNER_TEMP/mdb
ROOT=$BASE/data/extracted/MDBDrums-b29e2d63c3a023506f4bf353c5b2e8a558eed135

# Manifest for the full MIREX test split
"$BASE/venv-demucs/bin/python" research/mdb-drums/build_manifest.py \
  --root "$ROOT" --tracks 11 --output research/mdb-drums/output/mdb-manifest.json
"$BASE/venv-demucs/bin/python" -m drum_bench validate-manifest \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$ROOT" --verify-files

# Model-free alignment + production diagnostics (all 11 tracks)
"$BASE/venv-demucs/bin/python" research/mdb-drums/diagnose_alignment.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$ROOT" \
  --multitrack-root "$ROOT/MDB Drums/audio/multi-tracks" \
  --output research/mdb-drums/output/mdb-alignment-production.json \
  --markdown research/mdb-drums/output/mdb-alignment-production.md

# Baseline, in five --track chunks (CPU Demucs does not fit one command budget)
"$BASE/venv-demucs/bin/python" research/mdb-drums/run_mdb_baseline.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$ROOT" \
  --track MusicDelta_Hendrix --track MusicDelta_Punk ... \
  --demucs-python "$BASE/venv-demucs/bin/python" \
  --adtof-python "$BASE/venv-adtof/bin/python" --adtof-root "$BASE/ADTOF" \
  --multitrack-root "$ROOT/MDB Drums/audio/multi-tracks" \
  --work-dir "$BASE/work-mdb" --overlap 0.1 --output "$BASE/chunks/chunkN.json"

# Merge the chunks (recomputes aggregate and pooled counts)
"$BASE/venv-demucs/bin/python" research/mdb-drums/merge_results.py \
  "$BASE"/chunks/chunk*.json \
  --output research/mdb-drums/output/mdb-baseline.json \
  --markdown research/mdb-drums/output/mdb-baseline.md

# Focused checks
cd research/mdb-drums && "$BASE/venv-demucs/bin/python" -m pytest -q tests
```

## Reproducibility

- Random seeds: none. htdemucs runs in eval mode with `shifts=0`; ADTOF
  inference is deterministic given its weights.
- Runs and aggregation: five chunk invocations without `--reuse-cache`, then
  `merge_results.py`, which concatenates the per-track entries and recomputes
  aggregate means and per-instrument pooled counts. Pooled onset error is not
  reconstructable after merging and is reported per track plus as an aggregate
  mean of per-track medians.
- Raw artefacts (audio, separated stems, ADTOF outputs, weights) stay under
  `$RUNNER_TEMP/mdb` outside the checkout. Only the manifest and small
  JSON/Markdown results are kept.
- Known nondeterminism: CPU timings and peak RSS vary with the runner;
  floating-point reductions may differ slightly across hardware.

## Metrics

### Reference events and ride coverage

All 11 tracks produced 4,074 scoring reference events. Ride events appear in
4 of 11 tracks: LatinJazz 95, ModalJazz 359, FreeJazz 184, SwingJazz 3
(641 ride events total), plus 94 crash events. The previous three-track subset
had zero ride events, so this is the first MDB evidence that exercises ADTOF's
merged CY+RD class.

### Alignment (protocol decision)

Positive lag means the mix is delayed relative to the drum-only stem. Raw
separation metrics remain primary; the aligned columns are auxiliary.

| Track | Lag (ms) | Drums SI-SDR raw (dB) | Aligned drums SI-SDR (dB) |
| --- | --- | --- | --- |
| MusicDelta_Beatles | 0.000 | -2.00 | -2.00 |
| MusicDelta_Country1 | -1.769 | -6.39 | -3.34 |
| MusicDelta_FreeJazz | -4.172 | -24.70 | 5.46 |
| MusicDelta_Gospel | 0.000 | -4.73 | -4.73 |
| MusicDelta_Grunge | 14.354 | -24.91 | -3.36 |
| MusicDelta_Hendrix | 10.476 | -16.55 | -7.14 |
| MusicDelta_LatinJazz | 0.000 | 1.69 | 1.69 |
| MusicDelta_ModalJazz | 0.000 | 5.90 | 5.90 |
| MusicDelta_Punk | 10.295 | -8.80 | -6.85 |
| MusicDelta_SpeedMetal | 0.000 | -3.27 | -3.27 |
| MusicDelta_SwingJazz | -0.227 | 2.43 | 4.59 |
| **Mean** | **2.632 (signed)** | **-7.40** | **-1.19** |

The largest offsets are Grunge 14.354 ms, Hendrix 10.476 ms and Punk 10.295 ms;
three tracks are at or above 5 ms. Alignment raises the mean drums SI-SDR by
6.21 dB. The aligned drumless SI-SDR (previously reported as 5.40 dB aligned
versus 5.64 dB raw) is withdrawn - see the correction note. Aligned drums SI-SDR
is still negative on five tracks, so alignment is a large but not complete
explanation.

### Production diagnosis

`Residual drums` is the drum energy left in `mixture - drum stem` (more negative
is better). `Stem vs sum SI-SDR` compares the drum-only stem with the summed
metadata-labelled drum STEMS (negative means they differ substantially).

| Track | Drum/mix RMS (dB) | Residual drums raw (dB) | Residual drums aligned (dB) | Stem vs sum RMS diff (dB) | Stem vs sum LSD (dB) | Stem vs sum SI-SDR (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| MusicDelta_Beatles | -14.81 | 0.62 | withdrawn | -18.96 | 14.75 | -0.78 |
| MusicDelta_Country1 | -23.28 | 6.74 | withdrawn | -24.86 | 16.62 | -5.52 |
| MusicDelta_FreeJazz | -15.82 | -0.42 | withdrawn | -27.39 | 6.90 | -29.81 |
| MusicDelta_Gospel | -12.42 | -13.11 | withdrawn | -19.03 | 8.80 | -3.95 |
| MusicDelta_Grunge | -12.65 | 0.63 | withdrawn | -17.38 | 11.97 | -31.66 |
| MusicDelta_Hendrix | -1.39 | -1.21 | withdrawn | -14.68 | 17.34 | -14.44 |
| MusicDelta_LatinJazz | 2.32 | -1.99 | withdrawn | -23.66 | 18.47 | 4.03 |
| MusicDelta_ModalJazz | -11.19 | -22.48 | withdrawn | -43.36 | 2.25 | 10.16 |
| MusicDelta_Punk | -11.44 | -23.16 | withdrawn | -21.06 | 7.67 | -6.91 |
| MusicDelta_SpeedMetal | -6.10 | -16.83 | withdrawn | -22.20 | 5.94 | -2.49 |
| MusicDelta_SwingJazz | -12.48 | -28.74 | withdrawn | -30.59 | 9.92 | -7.42 |

The residual is positive on three tracks (Beatles, Country1, Grunge), meaning
`mixture - drum stem` still contains at least as much drum-like energy as the
drum stem itself. The aligned residual column is withdrawn (see the correction
note): the earlier statement that Punk moved from -23.16 to -0.03 dB after
alignment is withdrawn with it, so whether Punk's apparent cancellation is
mostly misalignment is currently unmeasured. Stem-vs-sum SI-SDR (raw) has a
median of -5.52 dB and ranges from -31.66 to +10.16 dB. The drum-only stem is
therefore not the drum component of the mix in most tracks; separation SI-SDR is
partly a production/close-miking measurement.

### Separation and transcription, per track

| Track | Duration (s) | Mixture macro F1 | Stem macro F1 | Drumless SI-SDR (dB) | Residual drums (dB) | Non-drum LSD (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| MusicDelta_Beatles | 36.374 | 0.5979 | 0.5881 | 5.21 | -13.78 | 7.54 |
| MusicDelta_Country1 | 34.743 | 0.4022 | 0.6621 | 6.20 | -11.17 | 3.32 |
| MusicDelta_FreeJazz | 104.322 | 0.2922 | 0.3405 | 13.43 | -45.71 | 14.71 |
| MusicDelta_Gospel | 75.737 | 0.7201 | 0.7334 | 4.93 | -21.97 | 13.22 |
| MusicDelta_Grunge | 41.854 | 0.8480 | 0.8240 | -1.43 | -19.60 | 9.01 |
| MusicDelta_Hendrix | 19.844 | 0.9440 | 0.9974 | -1.98 | -31.76 | 8.45 |
| MusicDelta_LatinJazz | 66.966 | 0.4301 | 0.4479 | -1.77 | -29.22 | 27.97 |
| MusicDelta_ModalJazz | 103.779 | 0.2225 | 0.3027 | 17.72 | -17.18 | 11.94 |
| MusicDelta_Punk | 28.763 | 0.8198 | 0.8719 | 3.34 | -14.09 | 16.31 |
| MusicDelta_SpeedMetal | 36.008 | 0.9267 | 0.6449 | 1.73 | -22.83 | 13.73 |
| MusicDelta_SwingJazz | 89.513 | 0.4818 | 0.4965 | 14.68 | -24.65 | 16.64 |
| **Mean** | **637.903 total** | **0.6078** | **0.6281** | **5.64** | **-22.91** | **12.99** |

`non_drum_damage_si_sdr` repeats the drumless SI-SDR by definition; the LSD
column is the independent non-drum damage guard. The reference drumless signal
is `mono(mixture) - mono(drum stem)`, not an independently mastered drumless mix.

### Pooled transcription (native six-class taxonomy)

| Instrument | Mixture P / R / F1 (support) | Stem P / R / F1 (support) |
| --- | --- | --- |
| kick | 0.788 / 0.921 / 0.850 (878) | 0.907 / 0.969 / 0.937 (878) |
| snare | 0.828 / 0.690 / 0.752 (1350) | 0.897 / 0.766 / 0.826 (1350) |
| hihat | 0.857 / 0.702 / 0.772 (1036) | 0.876 / 0.720 / 0.790 (1036) |
| tom | 0.520 / 0.520 / 0.520 (75) | 0.389 / 0.373 / 0.381 (75) |
| ride | 0.000 / 0.000 / 0.000 (641) | 0.000 / 0.000 / 0.000 (641) |
| crash | 0.098 / 0.862 / 0.176 (94) | 0.101 / 0.872 / 0.181 (94) |

Mixture: macro F1 0.5116, TP 2587, FP 1314, misses 1487. Stem: macro F1 0.5193,
TP 2741, FP 1086, misses 1333. Onset absolute-error median is 9.50 ms (mixture)
and 10.00 ms (stem) in aggregate.

### ADTOF cymbal taxonomy: native vs collapsed

| Taxonomy view | Run | Macro F1 | Crash F1 | Ride F1 |
| --- | --- | --- | --- | --- |
| native | mixture | 0.5116 | 0.1759 | 0.0000 |
| native | drums | 0.5193 | 0.1810 | 0.0000 |
| cymbal-collapsed | mixture | 0.7486 | 0.8489 | n/a |
| cymbal-collapsed | drums | 0.7555 | 0.8429 | n/a |

In the collapsed view the pooled crash score (support 735 after projecting ride
onto crash) is P 0.802 / R 0.902 / F1 0.849 (mixture) and P 0.803 / R 0.887 /
F1 0.843 (stem). Native ride F1 is exactly zero because ADTOF has no ride output,
so 641 reference ride events become misses. The CY+RD merge is the single
largest taxonomy effect measured so far: about +0.237 macro F1.

### Mixture vs separated drum stem

- On aggregate the stem is marginally better: macro F1 0.6078 → 0.6281, pooled
  native 0.5116 → 0.5193, FP 1314 → 1086, misses 1487 → 1333.
- It is not a consistent direction: the stem is worse on Beatles (0.5979 →
  0.5881), Grunge (0.8480 → 0.8240) and SpeedMetal (0.9267 → 0.6449); it is
  better on the other eight tracks.
- This does not reproduce the sharp three-track "stem is much better" result
  (0.7220 → 0.8438) and does not reproduce the BabySlakh reversal either. With
  one dataset and 11 tracks the direction is weakly positive for the stem and
  not a population effect.
- SpeedMetal is the clearest counter-example (mixture 0.9267, stem 0.6449): a
  separation failure can hurt transcription, so aggregate-only reporting hides
  per-track failures.

### Runtime, memory and failures

| Stage | Total |
| --- | --- |
| Demucs separation | 332.37 s |
| ADTOF on mixture | 20.53 s |
| ADTOF on drums stem | 8.37 s |
| Demucs model load | 3.88 s |
| ADTOF model load | 11.38 s |
| Dataset adapter preprocessing | 0.36 s |
| **Total wall** | **474.75 s** |

637.9 s of audio were processed: separation runs at about 0.52× real time on
four CPU threads. Peak RSS: overall **1,479.3 MiB** (ADTOF/TensorFlow), Demucs
1,407.7 MiB, orchestrator 753.5 MiB. These are per-process high-water marks. No
track failed.

## Regressions

No benchmark metric definition, threshold or gate was changed, and
`benchmark/` was not modified. No MDB regression baseline is registered: the
production and alignment evidence argues against using these numbers as a gate
yet. The drift-versus-BabySlakh comparison is directional, not a regression.

## Results

**Measured:**

- All 11 MIREX 2017 test tracks ran end-to-end with the same Demucs and ADTOF
  versions, thresholds, ±50 ms matching and `--overlap 0.1` as the previous
  baseline. No track failed.
- The manifest has 11 tracks and validates (`valid: true`, `gated: true`,
  `files_verified: true`). Per-file checksums for the three tracks overlapping
  the previous manifest match it exactly.
- Per-track alignment lags, raw drums SI-SDR, aligned drums SI-SDR, raw
  production residuals, and drum-stem-vs-multitrack-sum RMS/LSD/SI-SDR are
  recorded for all 11 tracks. The aligned production residuals and aligned
  drumless SI-SDR are withdrawn (see the correction note).
- Ride coverage is 641 events in 4 of 11 tracks; native versus collapsed ADTOF
  results are recorded.
- Aggregate separation: drums SI-SDR -7.40 dB (aligned -1.19 dB), drumless
  SI-SDR 5.64 dB, residual drums -22.91 dB, non-drum LSD 12.99 dB.
- Aggregate transcription: macro F1 0.6078 (mixture) and 0.6281 (stem); pooled
  native macro F1 0.5116 and 0.5193; pooled collapsed macro F1 0.7486 and
  0.7555.
- Runtime 474.75 s, peak RSS 1,479.3 MiB, model sizes and checksums recorded.
- Focused checks: `20 passed` for the annotation-mapping unit tests.

**Not measured / negative:**

- No velocity error: MDB has no velocity truth and ADTOF predicts none.
- No browser latency, ONNX/WebAssembly path or full regression suite.
- Ride predictions are never produced natively; the CY+RD taxonomy question is
  measured but unresolved in favour of either taxonomy.
- Pooled onset error after merging is not reconstructable; only per-track values
  and the mean of per-track medians are reported.

## Limitations

- Eleven tracks from one dataset's test split remain directional, not a
  population estimate. Genre coverage is narrow.
- The drum-only stem is a close-miked mono track, not the drum component of the
  mix. Residual and stem-vs-sum differences show this affects separation
  metrics, but the exact production cause (miking, panning, processing, phase)
  is not isolated.
- The reference drumless signal inherits that production difference because it
  is `mixture - drum stem`.
- The alignment-corrected auxiliary values (aligned drumless SI-SDR and aligned
  production/stem-vs-sum diagnostics) are withdrawn and not yet regenerated:
  the inverted slice pairing was fixed in code but the dataset and model
  environments are unavailable here. Only raw values and `_aligned_si_sdr`
  aligned drums SI-SDR are current.
- Alignment lag is estimated by full-signal cross-correlation; the zero-lag
  tracks may be genuinely aligned or may have a lag below the resolution of
  that estimator. The protocol is fixed but the estimator is one choice.
- Human annotations are sparse relative to MIDI truth and may under-annotate
  ghost notes or fast hi-hat.
- ADTOF predicts five GM classes and merges ride and crash; the collapse
  projection is an auxiliary view, not a claim that the merged taxonomy is
  correct.
- `--overlap 0.1` is below the Demucs default and may reduce separation quality.
- Peak RSS is per process; the overall value is a maximum, not a sum.
- CI CPU timings are not user-hardware or browser measurements.
- MDB Drums and ADTOF are both CC BY-NC-SA 4.0; nothing here is product
  adoption or a commercial-use claim.

## Recommendation

**Is the real-acoustic baseline defensible?** It is now defensible as a
documented, directional research baseline with per-track evidence, but it is
**not** defensible as a regression gate. Three reasons: (1) the drum-only stem
is not the mix's drum component on most tracks, so separation SI-SDR partly
measures production; (2) alignment offsets up to 14.4 ms change drums SI-SDR by
6.2 dB on average; (3) one dataset's test split is not a population estimate.
Raw alignment stays primary and aligned values stay auxiliary.

**Mixture-vs-stem direction:** weakly "stem better" on aggregate
(0.6078 → 0.6281 macro F1; 0.5116 → 0.5193 pooled native), reversing on three
tracks. Do not claim a robust direction yet.

**Next experiment:** re-score separation against the summed multi-track drum
STEMS (and report the drum-only-stem view alongside) to separate production
differences from model error, then re-check whether the mixture-vs-stem
transcription direction is stable under that reference. In parallel, decide the
cymbal taxonomy explicitly: evaluate ADTOF with CY+RD collapsed as the primary
view for ride-heavy tracks, or add a ride/crash split, because the native view
currently turns 641 ride events into guaranteed misses.
