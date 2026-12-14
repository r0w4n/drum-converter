# Experiment: Normalise transcription input loudness and isolate the cymbal loss

- **Status:** complete (three-track BabySlakh subset; regression baseline deferred)
- **Owner / issue:** r0w4n/drum-converter issue #37
- **Date:** 2026-12-14
- **Related decision:** none. No threshold, model or metric definition is adopted.
  ADTOF is CC BY-NC-SA 4.0 and is used for research evidence only.
- **Depends on:** [`2026-12-14-mixture-vs-stem-transcription-diagnosis.md`](2026-12-14-mixture-vs-stem-transcription-diagnosis.md)
  (issue #31) and the #25 baseline.

## Hypothesis

Two falsifiable statements:

1. Applying one fixed loudness normalisation to the mixture, the Demucs drum
   stem and the oracle drum stem removes the input-level part of the
   mixture-versus-stem macro-F1 gap.
2. The near-disappearance of crash (ADTOF CY+RD) activation on the Demucs stem
   is caused by the 16 kHz <-> 44.1 kHz round trip rather than by separation. If
   true, resampling the mixture/oracle up and back, or keeping the Demucs stem at
   44.1 kHz, would recover CY+RD activation.

Hypothesis 1 is supported. Hypothesis 2 is **not** supported: the round trip is
nearly lossless for these metrics and separation remains the leading
explanation.

## Baseline

The unmodified reference is the #31 diagnosis on the same three tracks and the
same pinned models: mixture native macro F1 0.2761, Demucs stem 0.2535, oracle
stem 0.2841; crash F1 0.521 / 0.004 / 0.033; the stem 6.80 dB quieter than the
mixture. Those numbers are reproduced by the `*_raw` variants here
(0.276147 / 0.253531 / 0.284138).

## Change

One variable at a time:

1. **Loudness normalisation.** Every primary input is scaled by a fixed gain to
   the same RMS target (-20 dBFS) before ADTOF. No model, threshold or metric
   definition changed. The unnormalised inputs are kept as `*_raw`.
2. **Cymbal-loss isolation.** With normalisation held fixed, two controlled
   comparisons were added:
   - `mixture_roundtrip` / `oracle_roundtrip`: the input is resampled
     16 kHz -> 44.1 kHz -> 16 kHz before transcription (one variable: the round
     trip);
   - `demucs_44k`: the separated stem is kept at Demucs' native 44.1 kHz rate
     instead of being written back to 16 kHz (one variable: the stem's
     downsampling).

Crash-band energy is measured in one common 4-8 kHz band for every input, and
ADTOF's CY+RD activation column is reported for every input.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | BabySlakh 16 kHz | Zenodo 4603870; archive SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` (882,818,115 B, verified) | CC BY 4.0 | development |
| Tracks | `Track00001`-`Track00003` | per-file SHA-256 in [`research/baseline/output/babyslakh-manifest.json`](../../../research/baseline/output/babyslakh-manifest.json) | CC BY 4.0 | development |
| Separation model | Demucs `htdemucs` 4.0.1 | weights `955717e8-8726e21a.th`, 84,141,911 B, SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4` | Code MIT; weights terms unstated | - |
| Transcription model | ADTOF `Frame_RNN` / `adtofAll` / fold 0 | commit `b3968fb332f69b65ee07c089fc62f436503755db`; checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779` | CC BY-NC-SA 4.0 | - |

The 20-track release has no official split; the deterministic policy is the
same single-drum-source, numeric-order selection as #25. No validation or
held-out tracks exist, so nothing here is a population estimate.

## Parameters

- Normalisation: `--normalization rms`, `--target-dbfs -20`, applied to every
  primary and hypothesis input. RMS is the documented default; no LUFS meter
  (`pyloudnorm`) is installed in the pinned environment, so LUFS was not used.
  The provenance records `meter: "rms"` for every variant.
- Peak-picking thresholds (published, unchanged): `[0.22, 0.24, 0.32, 0.22,
  0.30]` for BD, SD, TT, HH, CY+RD. Sweep grid `0.10 ... 0.50`, one class at a
  time; diagnosis only.
- Onset tolerance: ±50 ms. Demucs `overlap=0.1`, `shifts=0`, 4 threads. ADTOF
  inference is deterministic given its weights.
- Crash band: 4-8 kHz (the band available at BabySlakh's 16 kHz rate), Hann
  window, Parseval-weighted one-sided periodogram. It is a high-frequency
  energy proxy, not a crash detector.
- Recovery rule for the hypothesis: CY+RD F1 gain >= 0.05 **or** frames above
  threshold at least doubled. This rule is documented in the result JSON.

## Execution environment

- Code commit: checkout base `d6399114b6c55b259cf955e06d245b2831373898` plus the
  uncommitted research-script changes in this workflow. The result JSON records
  the base SHA because the trusted workflow owns commits.
- OS / hardware: Linux CI runner, 4 CPUs, 15 GiB RAM, CPU only, no GPU.
- Runtime: Python 3.14.4; TensorFlow 2.22.0, tf-keras 2.22.0, madmom 0.17.dev0,
  NumPy 2.5.5, librosa 1.0.1, soundfile 0.14.0, soxr (librosa dependency);
  Demucs 4.0.1, PyTorch 2.15.0+cpu, torchaudio 2.11.1+cpu.
- The pinned environments were built from `research/baseline/README.md` in
  throwaway virtual environments outside the checkout, plus an ADTOF clone at
  the pinned commit. `venv-demucs` additionally needed `soundfile==0.14.0`; the
  README now lists it.

## Exact commands

```bash
BASE=$RUNNER_TEMP/baseline   # outside the checkout

# Environment and dataset: research/baseline/README.md.
# Dataset downloaded from Zenodo, SHA-256 verified, extracted outside the checkout.

# Deterministic manifest (same policy as #25)
"$BASE/venv-demucs/bin/python" research/baseline/build_manifest.py \
  --root "$BASE/data/extracted/babyslakh_16k" --tracks 3 \
  --output "$BASE/babyslakh-manifest.json"
"$BASE/venv-demucs/bin/python" -m drum_bench validate-manifest \
  --manifest "$BASE/babyslakh-manifest.json" \
  --root "$BASE/data/extracted/babyslakh_16k" --verify-files

# One track per invocation (bounded CPU runtime); repeat for each track.
"$BASE/venv-adtof/bin/python" research/baseline/diagnose_transcription.py \
  --manifest "$BASE/babyslakh-manifest.json" \
  --root "$BASE/data/extracted/babyslakh_16k" \
  --demucs-python "$BASE/venv-demucs/bin/python" \
  --adtof-python "$BASE/venv-adtof/bin/python" \
  --adtof-root "$BASE/ADTOF" \
  --work-dir "$BASE/work-norm" --overlap 0.1 \
  --normalization rms --target-dbfs -20 --roundtrip-hypothesis \
  --track Track00001 \
  --output "$BASE/partial-Track00001.json"

# Aggregate the three cached tracks into the committed result.
"$BASE/venv-adtof/bin/python" research/baseline/diagnose_transcription.py \
  --manifest "$BASE/babyslakh-manifest.json" \
  --root "$BASE/data/extracted/babyslakh_16k" \
  --demucs-python "$BASE/venv-demucs/bin/python" \
  --adtof-python "$BASE/venv-adtof/bin/python" \
  --adtof-root "$BASE/ADTOF" \
  --work-dir "$BASE/work-norm" --overlap 0.1 \
  --normalization rms --target-dbfs -20 --roundtrip-hypothesis \
  --reuse-cache \
  --output research/baseline/output/babyslakh-normalized-cymbal-diagnosis.json \
  --markdown research/baseline/output/babyslakh-normalized-cymbal-diagnosis.md

# Unit tests for the normalisation, crash-band and classification helpers.
python -m pytest -q research/baseline/tests
```

Per-track wall times were 113.3 s, 95.6 s and 105.4 s; cached re-aggregation
takes about 12-13 s per track.

## Reproducibility

- Random seeds: none. Demucs runs with `shifts=0`; ADTOF inference is
  deterministic given its weights.
- Runs and aggregation: one inference run per track, then one cached
  re-aggregation. Native and collapsed macro F1 are means of per-track macro F1;
  the per-class table pools counts across tracks; the onset column is the mean of
  per-track medians.
- Raw artifacts: audio, stems, weights, activation dumps and ADTOF outputs stay
  under `$BASE` outside the checkout. Only the small JSON/Markdown results are
  kept.
- Known nondeterminism: CPU timings and floating-point reductions may differ
  slightly across hardware.
- Unit tests: `22 passed` in the pinned test environment.

## Metrics

Native macro F1 is the benchmark mean over instruments with support or
predictions in the six-class BabySlakh taxonomy. Collapsed macro F1 projects
reference ride onto crash to match ADTOF's merged CY+RD class; it is auxiliary,
not the primary metric. Crash-band energy is the 4-8 kHz mean-square power as a
fraction of total power. The activation evidence is ADTOF's CY+RD column.

### Input level, macro F1 and onset error (three-track means)

| Input | RMS dBFS | Peak dBFS | Native macro F1 | Collapsed macro F1 | Onset median (s) |
| --- | --- | --- | --- | --- | --- |
| mixture (normalised) | -20.00 | -0.75 | 0.2735 | 0.3180 | 0.0093 |
| Demucs stem (normalised) | -20.00 | +3.26 | 0.2744 | 0.3281 | 0.0034 |
| oracle stem (normalised) | -20.00 | +2.39 | 0.2941 | 0.3429 | 0.0098 |
| mixture, raw | -20.32 | -1.07 | 0.2761 | 0.3212 | 0.0093 |
| Demucs stem, raw | -27.12 | -3.86 | 0.2535 | 0.3030 | 0.0049 |
| oracle stem, raw | -27.02 | -4.63 | 0.2841 | 0.3332 | 0.0096 |
| mixture, round trip | -20.00 | -0.75 | 0.2758 | 0.3207 | 0.0093 |
| Demucs stem at 44.1 kHz | -20.00 | +3.38 | 0.2615 | 0.3126 | 0.0042 |
| oracle, round trip | -20.00 | +2.39 | 0.2943 | 0.3431 | 0.0098 |

RMS normalisation moves the Demucs stem from 0.2535 to 0.2744, i.e. from
0.0226 below the mixture to 0.0009 above it. It also raises the oracle stem
(0.2841 -> 0.2941), so it is a global input-level effect, not something specific
to the stem. Peak levels above 0 dBFS are reported, not hidden: inputs are
written as 32-bit float and are not hard-clipped (the provenance counts samples
above full scale, up to 8886 of 7.7 M on Track00001).

### Per-class F1 at default thresholds (pooled counts; support 810/642/452/1688/1076)

| Input | BD (kick) | SD (snare) | TT (tom) | HH (hi-hat) | CY+RD (crash) |
| --- | --- | --- | --- | --- | --- |
| mixture | 0.581 | 0.386 | 0.117 | 0.002 | **0.513** |
| Demucs stem | 0.585 | 0.392 | 0.538 | 0.000 | **0.004** |
| oracle stem | 0.582 | 0.511 | 0.363 | 0.107 | **0.044** |
| mixture, round trip | 0.580 | 0.388 | 0.131 | 0.002 | 0.511 |
| Demucs stem at 44.1 kHz | 0.585 | 0.336 | 0.559 | 0.000 | 0.004 |
| oracle, round trip | 0.582 | 0.510 | 0.364 | 0.107 | 0.044 |

### Crash-band energy and CY+RD activation

| Input | Band/total (dB) | Band fraction | CY+RD max | CY+RD frames above 0.30 |
| --- | --- | --- | --- | --- |
| mixture | -20.02 | 0.0118 | 0.856 | 1087 |
| Demucs stem | -23.96 | 0.0057 | 0.800 | 7 |
| oracle stem | -19.28 | 0.0129 | 0.839 | 170 |
| mixture, round trip | -20.03 | 0.0118 | 0.855 | 1067 |
| Demucs stem at 44.1 kHz | -23.87 | 0.0058 | 0.597 | 4 |
| oracle, round trip | -19.29 | 0.0128 | 0.839 | 172 |

The Demucs stem keeps roughly half of the mixture's relative 4-8 kHz energy
(-3.94 dB) while its CY+RD activations above threshold fall from 1087 to 7. The
energy ratio alone does not explain the near-total activation collapse; the
oracle stem has similar band energy to the mixture and still only 170 frames.

### Controlled cymbal-loss hypothesis

| Control | Treatment | Variable | CY+RD F1 | Frames above | Band/total delta (dB) | Recovered |
| --- | --- | --- | --- | --- | --- | --- |
| mixture | mixture_roundtrip | 16k -> 44.1k -> 16k | 0.513 -> 0.511 | 1087 -> 1067 | -0.013 | no |
| Demucs stem | demucs_44k | keep stem at 44.1 kHz | 0.004 -> 0.004 | 7 -> 4 | +0.094 | no |
| oracle stem | oracle_roundtrip | 16k -> 44.1k -> 16k | 0.044 -> 0.044 | 170 -> 172 | -0.012 | no |

**Conclusion (measured):** the round trip changes CY+RD F1 by at most 0.002 and
the crash-band ratio by at most 0.013 dB on the mixture/oracle. Keeping the
Demucs stem at 44.1 kHz raises the band ratio by 0.094 dB but leaves F1 at 0.004
and reduces frames above threshold from 7 to 4. Hypothesis 2 is rejected.

### Snare residual

Under fixed normalisation: mixture 0.386, Demucs stem 0.392, oracle stem 0.511.
The Demucs stem is within 0.01 of the mixture but 0.119 below the oracle.
**Classification: separation damage remains**, with a shared model/material
limitation: both mixture and stem are equally weak, yet the oracle stem shows
headroom that separation does not recover. Level matching alone does not
explain the snare gap.

## Regressions

No metric definition, threshold default or model was changed. No baseline was
re-baselined. The #31 raw numbers were reproduced by the `*_raw` variants.

## Results

**Measured:**

- Fixed RMS normalisation removes the macro-F1 ordering between mixture and
  Demucs stem on this subset (0.2735 vs 0.2744; raw 0.2761 vs 0.2535), and the
  oracle stem stays highest (0.2941).
- The crash activation loss survives normalisation: CY+RD F1 0.513 (mixture)
  vs 0.004 (Demucs) vs 0.044 (oracle); frames above threshold 1087 / 7 / 170.
- The Demucs stem has 3.94 dB less relative 4-8 kHz energy than the mixture;
  the oracle stem has slightly more.
- The 16 kHz <-> 44.1 kHz round trip is not the cause: resampling mixture or
  oracle up and back changes CY+RD F1 by <= 0.002, and keeping the Demucs stem at
  44.1 kHz does not recover activation.
- Snare: normalisation brings the Demucs stem to the mixture's F1, but the
  oracle stem remains 0.119 higher, so separation damage remains alongside a
  shared model limitation.
- Per-track normalised macro F1 spread is large: mixture 0.372 / 0.380 / 0.068,
  Demucs 0.390 / 0.391 / 0.042, oracle 0.391 / 0.403 / 0.089.

**Not measured / negative:**

- No LUFS meter was available; RMS was used and recorded as the meter.
- No real acoustic material, browser latency or GPU path was measured.
- The round-trip test cannot locate energy loss inside Demucs; it only rules
  out the resampling stages outside it.
- Three synthesized tracks remain directional; the negative hypothesis result
  is valid but not a population estimate.

## Regression baseline decision

**Deferred; no baseline file was registered.** The comparator
(`benchmark/drum_bench/regression.py`) is ready, but the missing evidence is:

1. A fixed normalisation adopted in the baseline pipeline and a
   comparator-compatible result (the comparator reads `metrics`, while this
   diagnosis writes `aggregate`); the existing baseline JSON would need to be
   regenerated under the adopted protocol.
2. A stable subset. The per-track normalised macro F1 spans 0.042-0.403 on three
   synthesized tracks, so a ±0.01 gate would be dominated by which tracks are
   selected.
3. A validation or held-out split with real acoustic material (#35), since this
   release has none and the three tracks are all development.

Registering a baseline from this subset would encode a fragile number, so it is
deliberately not done.

## Limitations

- Three synthesized BabySlakh tracks; directional evidence only, with a large
  per-track spread.
- BabySlakh is 16 kHz; Demucs and ADTOF are 44.1 kHz, so all audio is resampled.
- RMS is a crude loudness proxy; no LUFS weighting was available.
- The crash-band proxy measures high-frequency energy, not crash identity.
- ADTOF merges ride and crash; the native view penalises that taxonomy.
- The hypothesis test changes one stage at a time and cannot prove where inside
  Demucs the cymbal transient is lost.
- ADTOF is CC BY-NC-SA 4.0; nothing here is product adoption.

## Adoption recommendation

Adopt the **fixed RMS normalisation as the documented research default** for
transcription input (already the script default, recorded in provenance) and
keep the raw variants for comparison. Reject the round-trip explanation for the
cymbal loss. Do **not** register a regression baseline yet.

Next experiment: repeat the same fixed-normalisation protocol on licensed real
acoustic drums (MDB Drums, #35); separately inspect the Demucs drum stem's
cymbal transient envelope and spectral flux against the oracle stem to locate
the loss inside separation, and compare an alternative separator or stem
configuration if that confirms transient smearing.
