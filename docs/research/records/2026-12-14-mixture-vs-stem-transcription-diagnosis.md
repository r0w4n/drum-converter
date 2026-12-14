# Experiment: Diagnose the mixture-vs-Demucs-stem ADTOF transcription drop

- **Status:** complete (diagnosis on the three-track baseline subset)
- **Owner / issue:** r0w4n/drum-converter issue #31
- **Date:** 2026-12-14
- **Related decision:** none. No threshold, model or metric definition is adopted.
  ADTOF is CC BY-NC-SA 4.0 and is used for research evidence only.
- **Depends on:** [`2026-12-14-babyslakh-separation-transcription-baseline.md`](2026-12-14-babyslakh-separation-transcription-baseline.md) (issue #25).

## Hypothesis

The lower ADTOF macro F1 on the Demucs drum stem than on the mixture is an
input-level or peak-picking artefact, not separation damage or a taxonomy
effect. If true, normalising the stem to the mixture level should recover most
of the gap, and the ground-truth ("oracle") drum stem should not be clearly
better than the Demucs stem.

## Baseline

The unmodified reference system is the #25 baseline: Demucs `htdemucs`
(`overlap=0.1`) then ADTOF `Frame_RNN`/`adtofAll`/fold 0 with published
thresholds `[0.22, 0.24, 0.32, 0.22, 0.30]`, matched at ±50 ms, on BabySlakh
`Track00001`–`Track00003`.

It was reproduced exactly on this run:

| Metric | #25 baseline | This run |
| --- | --- | --- |
| Mean per-track native macro F1, mixture | 0.2761 | 0.276147 |
| Mean per-track native macro F1, Demucs stem | 0.2535 | 0.253531 |
| Mean drums SI-SDR (dB) | 10.02 | 10.023 |

The per-track native values also match (mixture 0.3724 / 0.3879 / 0.0681;
stem 0.3774 / 0.3357 / 0.0474).

## Change

No model or metric was changed. One variable at a time, the ADTOF input was
varied: original mixture, Demucs stem, RMS-matched Demucs stem, peak-normalised
mixture and stem, oracle drum stem and RMS-matched oracle stem. Activation
statistics and a per-class threshold sweep were recorded for every input.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | BabySlakh 16 kHz | Zenodo 4603870; archive SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` (verified, 882,818,115 B) | CC BY 4.0 | development |
| Tracks | `Track00001`–`Track00003` | per-file SHA-256 in [`research/baseline/output/babyslakh-manifest.json`](../../../research/baseline/output/babyslakh-manifest.json) | CC BY 4.0 | development |
| Separation model | Demucs `htdemucs` 4.0.1 | weights `955717e8-8726e21a.th`, 84,141,911 B, SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4` | Code MIT; weights terms unstated | — |
| Transcription model | ADTOF `Frame_RNN` / `adtofAll` / fold 0 | commit `b3968fb332f69b65ee07c089fc62f436503755db`; data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`; index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` | CC BY-NC-SA 4.0 | — |

The subset is the same deterministic, single-drum-source selection as #25. No
validation or held-out tracks exist in the 20-track release, so nothing here is
a population estimate.

## Parameters

- Peak-picking thresholds (published, unchanged as the default): `[0.22, 0.24, 0.32, 0.22, 0.30]` for BD, SD, TT, HH, CY+RD.
- Sweep grid: `0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50`, one class at a time with the other classes held at their published thresholds. Each class's published threshold is also evaluated.
- Onset tolerance: ±50 ms. Demucs `overlap=0.1`, `shifts=0`, 4 threads. ADTOF is deterministic given its weights.
- Level variants: RMS matching scales the stem by `rms(mixture)/rms(stem)`; peak normalisation divides by the input's own maximum absolute sample. All inputs are written as 32-bit float WAV and resampled to 44.1 kHz by ADTOF's input path.

## Execution environment

- Code commit: `61a19fa553b940e085dded1cd4b1cb9346776aec` (checkout base; the result JSON records it).
- OS / hardware: Linux CI runner, CPU only, no GPU.
- Runtime: Python 3.14.4; TensorFlow 2.22.0, tf-keras 2.22.0, madmom 0.17.dev0, NumPy 2.5.5, librosa 1.0.1, soundfile 0.14.0, soxr 1.2.0; Demucs 4.0.1, PyTorch 2.15.0+cpu, torchaudio 2.11.1+cpu.
- Setup used the pinned commands from `research/baseline/README.md` in two throwaway virtual environments outside the checkout, plus a clone of ADTOF at the pinned commit.

## Exact commands

```bash
BASE=$RUNNER_TEMP/baseline   # outside the checkout

# Environments: research/baseline/README.md (venv-demucs, venv-adtof).
# Dataset: downloaded from Zenodo, SHA-256 verified, extracted to $BASE/data/extracted.

# Deterministic manifest (same policy as #25)
"$BASE/venv-demucs/bin/python" research/baseline/build_manifest.py \
  --root "$BASE/data/extracted/babyslakh_16k" --tracks 3 \
  --output "$BASE/babyslakh-manifest.json"
"$BASE/venv-demucs/bin/python" -m drum_bench validate-manifest \
  --manifest "$BASE/babyslakh-manifest.json" \
  --root "$BASE/data/extracted/babyslakh_16k" --verify-files

# Diagnostic (full run: 292.3 s wall for the three tracks)
"$BASE/venv-adtof/bin/python" research/baseline/diagnose_transcription.py \
  --manifest "$BASE/babyslakh-manifest.json" \
  --root "$BASE/data/extracted/babyslakh_16k" \
  --demucs-python "$BASE/venv-demucs/bin/python" \
  --adtof-python "$BASE/venv-adtof/bin/python" \
  --adtof-root "$BASE/ADTOF" \
  --work-dir "$BASE/work-diag" --overlap 0.1 \
  --output research/baseline/output/babyslakh-transcription-diagnosis.json \
  --markdown research/baseline/output/babyslakh-transcription-diagnosis.md
```

## Reproducibility

- Random seeds: none. Demucs runs with `shifts=0`; ADTOF inference is deterministic.
- Runs and aggregation: one full run over three tracks, then a cached re-run to regenerate the JSON/Markdown after a sweep-summary fix. The committed JSON's `timings_seconds.total_wall` and per-track `track_total` therefore reflect the cached re-aggregation, while the separation and transcription stage timings come from the cached full run. Native and collapsed macro F1 are means of per-track macro F1; the per-class default table pools counts across tracks; sweep F1 is the mean of per-track F1.
- Raw artifacts: audio, stems, weights and activation dumps stay under `$BASE` outside the checkout. Only the small JSON/Markdown results are committed.
- Known nondeterminism: CPU timings; floating-point reductions may differ slightly across hardware.

## Metrics

Native macro F1 is the benchmark's mean over instruments with support or predictions in the six-class BabySlakh taxonomy. The auxiliary collapsed view projects reference ride onto crash to match ADTOF's merged CY+RD class. It is not the primary metric.

### Input level and macro F1 (three tracks)

| Input | RMS dBFS | Peak dBFS | Native macro F1 | Collapsed macro F1 |
| --- | --- | --- | --- | --- |
| mixture | -20.32 | -1.07 | 0.2761 | 0.3212 |
| Demucs stem | -27.12 | -3.86 | 0.2535 | 0.3030 |
| Demucs stem, RMS-matched | -20.32 | +2.94 | 0.2695 | 0.3223 |
| Demucs stem, peak-normalised | -23.26 | 0.00 | 0.2730 | 0.3264 |
| mixture, peak-normalised | -19.25 | 0.00 | 0.2750 | 0.3193 |
| oracle drum stem | -27.02 | -4.63 | 0.2841 | 0.3332 |
| oracle drum stem, RMS-matched | -20.32 | +2.07 | 0.2946 | 0.3435 |

The Demucs stem is **6.80 dB quieter** than the mixture. RMS matching closes
0.0160 of the 0.0226 native gap (≈71%); peak normalisation closes 0.0195 (≈86%).
Peak-normalising the mixture changes almost nothing (0.2761 → 0.2750), so the
recovery comes from the stem's level, not from the operation itself.

### Per-class F1 at default thresholds (pooled counts, support 810/642/452/1688/1076)

| Input | BD (kick) | SD (snare) | TT (tom) | HH (hi-hat) | CY+RD (crash) |
| --- | --- | --- | --- | --- | --- |
| mixture | 0.580 | 0.391 | 0.116 | 0.002 | 0.521 |
| Demucs stem | 0.585 | 0.282 | 0.525 | 0.000 | 0.004 |
| Demucs stem, RMS-matched | 0.585 | 0.360 | 0.545 | 0.000 | 0.004 |
| oracle drum stem | 0.583 | 0.485 | 0.365 | 0.083 | 0.033 |
| oracle, RMS-matched | 0.582 | 0.513 | 0.367 | 0.107 | 0.044 |

### Activation statistics (frames above the published threshold / max)

| Input | BD 0.22 | SD 0.24 | TT 0.32 | HH 0.22 | CY+RD 0.30 |
| --- | --- | --- | --- | --- | --- |
| mixture | 3300 / 0.899 | 5666 / 0.888 | 1183 / 0.808 | 36 / 0.402 | 1132 / 0.853 |
| Demucs stem | 2916 / 0.841 | 1458 / 0.787 | 917 / 0.714 | 0 / 0.164 | 2 / 0.495 |
| oracle drum stem | 3300 / 0.874 | 2847 / 0.832 | 3033 / 0.816 | 672 / 0.624 | 78 / 0.830 |

The full per-class max/mean/p50/p90/p95/p99 for all seven inputs are in the
result JSON.

### Threshold sweep (mean per-track F1; diagnosis only, not adopted)

| Input | Class | default F1 | best F1 | best threshold |
| --- | --- | --- | --- | --- |
| mixture | BD | 0.673 | 0.677 | 0.35 |
| mixture | SD | 0.548 | 0.612 | 0.35 |
| mixture | TT | 0.151 | 0.259 | 0.50 |
| mixture | HH | 0.002 | 0.017 | 0.10 |
| mixture | CY+RD | 0.284 | 0.371 | 0.10 |
| Demucs stem | BD | 0.683 | 0.683 | 0.22 |
| Demucs stem | SD | 0.415 | 0.519 | 0.10 |
| Demucs stem | TT | 0.415 | 0.463 | 0.25 |
| Demucs stem | HH | 0.000 | 0.000 | 0.10 |
| Demucs stem | CY+RD | 0.008 | 0.008 | 0.10 |
| oracle stem | BD | 0.679 | 0.679 | 0.20 |
| oracle stem | SD | 0.667 | 0.687 | 0.20 |
| oracle stem | TT | 0.239 | 0.296 | 0.50 |
| oracle stem | HH | 0.051 | 0.083 | 0.10 |
| oracle stem | CY+RD | 0.069 | 0.091 | 0.10 |

No swept threshold reverses the mixture-versus-stem ordering for snare or
crash. Lowering the hi-hat threshold recovers only 0.017 (mixture) and 0.000
(stem).

### Taxonomy contribution

Collapsed minus native macro F1: mixture +0.0450, Demucs stem +0.0495, oracle
stem +0.0490. The taxonomy projection lifts all inputs by about the same
amount, so it does not explain the mixture-versus-stem difference. After RMS
matching and collapsing, the stem (0.3223) matches the mixture (0.3212).

## Regressions

No metric definition, threshold default or model was changed. No guard metric
was re-baselined. The #25 numbers were reproduced, not replaced.

## Results

**Measured:**

- The #25 baseline reproduces exactly on the pinned versions and tracks.
- The Demucs stem is 6.80 dB quieter than the mixture; RMS matching recovers
  ≈71% of the native macro-F1 gap and peak normalisation ≈86%.
- The oracle drum stem reaches only 0.2841 native (0.2946 RMS-matched), i.e.
  ADTOF itself is near 0.28–0.29 on clean drums. The Demucs stem is 0.0306 below
  the oracle at native level and 0.0251 below at matched level.
- The loss is class-specific: crash F1 falls 0.521 → 0.004 (2 frames above
  threshold vs 1132), snare 0.391 → 0.282 (0.360 when level-matched), while tom
  rises 0.116 → 0.525.
- Hi-hat activations on the stem never exceed 0.164, below the 0.22 threshold,
  so the stem produces no hi-hat predictions. Even the oracle stem only reaches
  F1 0.083, and the best swept value is 0.083.
- The threshold sweep improves individual classes modestly but does not
  reverse the ordering.
- Taxonomy raises macro F1 by ~0.045–0.05 for every input and is not the cause
  of the ordering.

**Not measured / negative:**

- No LUFS meter was available; RMS and peak dBFS are reported instead.
- Track00003 does not improve under RMS matching (0.0474 → 0.0425); the mean
  recovery is driven by Track00001 and Track00002.
- No real acoustic material, browser latency or GPU path was measured.

## Conclusion

**Classification: primarily an input-level artefact, with residual
class-specific separation damage; not a taxonomy effect.**
The stem's 6.8 dB lower level explains most of the macro-F1 drop, and after
level matching plus cymbal collapse the stem is equal to the mixture. What
remains is separation damage concentrated in cymbals (crash activation nearly
disappears) and snare, since the oracle stem still scores above the Demucs
stem. Hi-hat is a model ceiling on all inputs rather than a separation or
threshold problem.

## Limitations

- Three synthesized BabySlakh tracks; directional evidence only. The spread
  across tracks is large.
- BabySlakh is 16 kHz while Demucs and ADTOF operate at 44.1 kHz, so the
  round trip can only lose information, especially cymbal energy.
- RMS is a crude loudness proxy; no LUFS weighting was applied.
- The sweep varies one class at a time and reports mean per-track F1, not a
  jointly optimised threshold set.
- ADTOF merges ride and crash; the native view penalises that taxonomy and the
  collapsed view quantifies it only approximately.
- ADTOF is non-commercial and nothing here is product adoption.

## Adoption recommendation

Do not adopt any swept threshold. The next experiment should apply a fixed
loudness normalisation before ADTOF in the baseline pipeline, and separately
test whether the cymbal loss comes from Demucs separation or the 16k → 44.1k
round trip (for example by separating at the model's native rate and comparing
crash activation). Register a regression baseline only after that, and repeat
on licensed real acoustic drums.
