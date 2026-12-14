# Experiment: BabySlakh separation + transcription baseline

- **Status:** complete (first real-model baseline; bounded three-track subset)
- **Owner / issue:** r0w4n/drum-converter issue #25
- **Date:** 2026-12-14
- **Related decision:** none. No model or dataset is adopted by this record.
  ADTOF is CC BY-NC-SA 4.0 and is used for research evidence only.

## Hypothesis

The merged benchmark harness can run real reference models end-to-end: Demucs
`htdemucs` for separation and ADTOF `Frame_RNN` for transcription on a bounded,
licensed BabySlakh subset. It can report reproducible separation and
transcription metrics, including whether transcribing the Demucs-separated drum
stem is better than transcribing the original mixture.

This is supported for reproducibility and for producing metrics. It is **not**
supported that separation improves transcription on this subset: the measured
macro F1 is slightly lower on the separated stem than on the mixture.

## Baseline definition

There was no prior real-model baseline in this repository, so this run defines
one:

- Dataset: BabySlakh 16 kHz release, tracks `Track00001`–`Track00003`
  (development), chosen deterministically because the 20-track release has no
  official split.
- Separation: Demucs `htdemucs`, CPU, `shifts=0`, `split=True`, `overlap=0.1`.
- Transcription: ADTOF `Frame_RNN` / `adtofAll` / fold 0 with its published
  per-class peak-picking thresholds `[0.22, 0.24, 0.32, 0.22, 0.30]`.
- Matching: the benchmark's per-instrument greedy one-to-one matching at the
  default ±50 ms onset tolerance.
- Reference: the BabySlakh drum MIDI track, parsed by `drum_bench.midi`.

The earlier plumbing-fixture figures (`reference-identity` +
`reference-spectral-flux`, macro F1 0.1402) are **not comparable**: those models
are non-production fixtures, not learned systems.

## Dataset and model versions

| Item | Version / source | Checksum | Licence |
| --- | --- | --- | --- |
| BabySlakh archive | `babyslakh_16k.tar.gz`, 882,818,115 B, <https://zenodo.org/records/4603870> | SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` (Zenodo MD5 `311096dc2bde7d61c97e930edbfc7f78`) | CC BY 4.0 |
| Subset | `Track00001`–`Track00003`, one drum source each (`S01`, `S09`, `S06`) | per-file SHA-256 in [`research/baseline/output/babyslakh-manifest.json`](../../../research/baseline/output/babyslakh-manifest.json) | CC BY 4.0 |
| Demucs separator | `htdemucs` (`demucs==4.0.1`) | weights `955717e8-8726e21a.th`, 84,141,911 B, SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4` | Code MIT; weights terms unstated (see upstream) |
| ADTOF transcriber | `Frame_RNN` / `adtofAll` / fold 0, commit `b3968fb332f69b65ee07c089fc62f436503755db` | checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779` (5,419,973 B); index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` (8,569 B) | CC BY-NC-SA 4.0 |

Runtime: Python 3.14.4, NumPy 2.5.5, PyTorch 2.15.0+cpu, torchaudio 2.11.1+cpu,
TensorFlow 2.22.0, tf-keras 2.22.0, madmom 0.17.dev0. The exact environment
commands are in [`research/baseline/README.md`](../../../research/baseline/README.md).

## Exact commands

```bash
# Environment: research/baseline/README.md (two pinned venvs, Demucs and ADTOF)
BASE=$RUNNER_TEMP/baseline

# 1. Dataset: download, verify, extract outside the checkout
curl -L -o "$BASE/data/babyslakh_16k.tar.gz" \
  https://zenodo.org/api/records/4603870/files/babyslakh_16k.tar.gz/content
sha256sum "$BASE/data/babyslakh_16k.tar.gz"   # must match 6490dc83...
tar xzf "$BASE/data/babyslakh_16k.tar.gz" -C "$BASE/data/extracted"

# 2. Deterministic bounded manifest
"$BASE/venv-demucs/bin/python" research/baseline/build_manifest.py \
  --root "$BASE/data/extracted/babyslakh_16k" --tracks 3 \
  --output "$BASE/babyslakh-manifest.json"

# 3. Manifest and split checks
"$BASE/venv-demucs/bin/python" -m drum_bench validate-manifest \
  --manifest "$BASE/babyslakh-manifest.json" \
  --root "$BASE/data/extracted/babyslakh_16k" --verify-files
"$BASE/venv-demucs/bin/python" -m drum_bench splits \
  --manifest "$BASE/babyslakh-manifest.json" \
  --root "$BASE/data/extracted/babyslakh_16k" --hash-files

# 4. Baseline (real models, CPU)
"$BASE/venv-demucs/bin/python" research/baseline/run_baseline.py \
  --manifest "$BASE/babyslakh-manifest.json" \
  --root "$BASE/data/extracted/babyslakh_16k" \
  --demucs-python "$BASE/venv-demucs/bin/python" \
  --adtof-python "$BASE/venv-adtof/bin/python" \
  --adtof-root "$BASE/ADTOF" \
  --work-dir "$BASE/work-final" --overlap 0.1 \
  --output research/baseline/output/babyslakh-baseline.json \
  --markdown research/baseline/output/babyslakh-baseline.md

# 5. Focused benchmark checks (benchmark-only environment)
cd benchmark && "$BASE/venv-adtof/bin/python" -m pytest -q
```

The run used a clean work directory, so every timing below comes from the same
invocation. `--overlap 0.1` is lower than Demucs' default 0.25 to fit the CPU
budget; that is a documented parameter choice, not a hidden change.

## Reproducibility

- Random seeds: none. htdemucs runs in eval mode with `shifts=0` (no random
  shift augmentation), and ADTOF inference is deterministic given its weights.
- Runs and aggregation: one clean `run_baseline.py` invocation over three tracks
  (`--reuse-cache` was not passed). Aggregate separation and macro F1 are means
  over tracks; the pooled transcription table sums per-instrument counts and
  pools matched onset errors.
- Raw artifacts and logs: audio, separated stems, ADTOF outputs and model
  weights stay under `$BASE` outside the checkout and are not committed. Only the
  small JSON/Markdown files in `research/baseline/output/` are kept.
- Reproduction steps: create the two environments from
  [`research/baseline/README.md`](../../../research/baseline/README.md), then run
  the commands above. The result JSON records the checkout SHA at run time.
- Known nondeterminism: CPU timings and peak RSS vary with the runner, and
  floating-point reductions may differ slightly across hardware. No metric
  tolerance was applied to the recorded numbers.

## Metrics

### Separation (Demucs htdemucs, per track)

| Track | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Non-drum SI-SDR (dB) | Residual drums (dB) | Non-drum LSD (dB) |
| --- | --- | --- | --- | --- | --- |
| Track00001 | 14.62 | 21.33 | 21.33 | -33.13 | 13.11 |
| Track00002 | 5.54 | 11.24 | 11.24 | -25.90 | 7.22 |
| Track00003 | 9.90 | 15.17 | 15.17 | -19.86 | 15.25 |
| **Mean** | **10.02** | **15.91** | **15.91** | **-26.29** | **11.86** |

The merged `evaluate_separation` defines `non_drum_damage_si_sdr` as the
drumless-stem SI-SDR, so the two columns carry the same value; both are shown so
the non-drum SI-SDR requirement is explicit. Residual drums and LSD are
lower-is-better guards. The spread across tracks is large (drums SI-SDR
5.54–14.62 dB), so the mean of three tracks is fragile.

### Transcription (ADTOF, native six-class comparison)

Per track, macro F1 is the benchmark's mean over instruments with support or
predictions:

| Track | Mixture macro F1 | Demucs drums stem macro F1 |
| --- | --- | --- |
| Track00001 | 0.3724 | 0.3774 |
| Track00002 | 0.3879 | 0.3357 |
| Track00003 | 0.0681 | 0.0474 |
| **Mean** | **0.2761** | **0.2535** |

Pooled across the three tracks (counts summed, onset errors pooled):

| Metric | Mixture | Demucs drums stem |
| --- | --- | --- |
| Macro F1 (per-instrument pooled) | 0.2683 | 0.2326 |
| True positives | 1337 | 831 |
| False positives | 1746 | 734 |
| Misses | 3787 | 4293 |
| Onset abs error median (s) | 0.00066 | 0.00479 |
| Onset abs error p95 (s) | 0.0348 | 0.0200 |

Per-instrument pooled scores:

| Instrument | Mixture P / R / F1 (support) | Demucs stem P / R / F1 (support) |
| --- | --- | --- |
| kick | 0.565 / 0.595 / 0.580 (810) | 0.569 / 0.601 / 0.585 (810) |
| snare | 0.276 / 0.673 / 0.391 (642) | 0.349 / 0.237 / 0.282 (642) |
| hihat | 0.200 / 0.001 / 0.002 (1688) | 0.000 / 0.000 / 0.000 (1688) |
| tom | 0.153 / 0.093 / 0.116 (452) | 0.699 / 0.420 / 0.525 (452) |
| ride | 0.000 / 0.000 / 0.000 (456) | 0.000 / 0.000 / 0.000 (456) |
| crash | 0.997 / 0.352 / 0.521 (1076) | 1.000 / 0.002 / 0.004 (1076) |

### Mixture vs separated drum stem

- Separation is not trivially bad: drums SI-SDR is 10.02 dB and residual drum
  energy is -26.29 dB.
- Despite that, ADTOF macro F1 is **lower** on the separated stem
  (0.2535 vs 0.2761 mean; 0.2326 vs 0.2683 pooled). False positives fall
  (1746 → 734) but misses rise (3787 → 4293).
- The loss is class-specific: tom F1 rises sharply (0.116 → 0.525), while snare
  F1 falls (0.391 → 0.282), crash nearly disappears (0.521 → 0.004) and hi-hat
  is already almost entirely missed on both inputs (support 1688, 10 mixture
  predictions, 0 stem predictions).
- The onset median is worse on the stem in the pooled view (4.8 ms vs 0.7 ms),
  though the per-track-mean view is the reverse (9.3 ms vs 4.9 ms); both are
  reported because they answer different questions.

### Auxiliary taxonomy projection

ADTOF's fifth class merges crash and ride (GM 49, `CY+RD`), while BabySlakh uses
separate ride and crash classes. Projecting reference ride events onto crash
(auxiliary, not the primary metric) gives:

| Metric | Mixture | Demucs drums stem |
| --- | --- | --- |
| Macro F1 (per-instrument pooled) | 0.2971 | 0.2789 |

The projection raises macro F1 modestly but does not reverse the
mixture-versus-stem ordering. This is a taxonomy observation, not a change to
the metric definition.

### Runtime, memory and model size

| Stage | Mean per track | Total |
| --- | --- | --- |
| Demucs separation | 65.67 s | 197.00 s |
| ADTOF on mixture | 2.18 s | 6.54 s |
| ADTOF on drums stem | 2.19 s | 6.57 s |
| Demucs model load | — | 0.67 s |
| ADTOF model load | — | 1.60 s |
| Dataset adapter preprocessing | — | 0.07 s |
| **Total wall** | — | **232.0 s** |

Peak RSS: overall **2217.4 MiB** (the ADTOF/TensorFlow process), Demucs
**1690.6 MiB**, orchestrator 372.4 MiB. These are per-process high-water marks;
because the stages run sequentially the overall figure is their maximum, not a
sum. Model sizes: htdemucs 84,141,911 B; ADTOF checkpoint 5,428,542 B.

Dataset download, SHA-256 verification and extraction happened before the timed
run and were not instrumented; the 0.07 s above is only the adapter's per-track
load.

## Regressions

There is no prior real-model baseline, so no regression gate was evaluated. The
new result JSON is suitable as a future baseline entry for
`python -m drum_bench compare`. No baseline file was registered in this task, so
no claim is made that CI enforces it.

## Results

**Measured:**

- Three BabySlakh tracks ran end-to-end with real Demucs and ADTOF models.
- The dataset archive checksum, every manifest file checksum, the htdemucs
  weights checksum and both ADTOF checkpoint checksums match their recorded
  values.
- Separation, transcription, mixture-versus-stem comparison, runtime and peak
  RSS are recorded per track and in aggregate.
- The benchmark suite passes in the benchmark-only environment
  (`40 passed, 2 skipped`; the skips need the optional ONNX extra and
  Chromium). In the Demucs venv the same suite reports one expected
  environment-dependent failure: the "optional dependency missing" test
  constructs the Demucs adapter, which is installed there by design.

**Not measured / negative:**

- Only three of twenty tracks ran; this is not a population estimate.
- No real acoustic material was used: BabySlakh is synthesized from MIDI.
- ADTOF velocity error is not reported because ADTOF has no velocity output.
- Browser latency, WebGPU and the full regression suite were not run here.
- Separation did **not** improve transcription macro F1 on this subset.

## Limitations

- The subset is three tracks of synthesized audio; the numbers are directional,
  not real-acoustic evidence.
- The 20-track release has no official split; the deterministic
  numeric-order, single-drum-source policy is documented in the manifest.
- BabySlakh is 16 kHz while Demucs is 44.1 kHz, so audio is resampled up and
  back down; that round trip can only lose information.
- ADTOF predicts five GM classes and merges ride and crash; the six-class
  reference comparison therefore penalises it on ride support. The auxiliary
  collapsed view quantifies but does not remove that mismatch.
- ADTOF's hi-hat recall is near zero on both inputs, which may reflect
  peak-picking thresholds or level mismatch rather than the model's ceiling.
- The manifest carries mixture, drum stem and MIDI only; the non-drum reference
  is derived as `mixture - drums`.
- `--overlap 0.1` is below the Demucs default and may reduce separation quality.
- Peak RSS is per-process; the overall value is a maximum, not a sum.
- CI CPU timings are not user-hardware or browser measurements.
- ADTOF's code and weights are non-commercial; nothing here is product adoption.

## Recommendation

The next experiment should diagnose the mixture-versus-stem transcription
drop before any optimisation claim: normalise ADTOF's input level, sweep only
the published peak-picking thresholds, and report per-class activation
statistics for mixture and stem. After that, repeat the same fixed protocol on
licensed real acoustic drum audio, and only then register a regression baseline.
