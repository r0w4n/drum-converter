# Experiment: browser-viable separation alternatives to Demucs htdemucs

- **Status:** complete (bounded; one candidate measured on synthetic and MDB, two assessed but not run)
- **Owner / issue:** r0w4n/drum-converter issue #39
- **Date:** 2026-12-14
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md)
  (permits non-commercial research use). **No model is adopted and Demucs is not
  replaced by this record.**
- **Code and logs:** [`research/separation-alternatives/`](../../../research/separation-alternatives/)
- **Demucs baselines:** [`2026-12-13-demucs-onnx-browser-feasibility.md`](2026-12-13-demucs-onnx-browser-feasibility.md),
  [`2026-12-14-demucs-browser-cost-reduction.md`](2026-12-14-demucs-browser-cost-reduction.md),
  [`2026-12-14-mdb-drums-separation-transcription-baseline.md`](2026-12-14-mdb-drums-separation-transcription-baseline.md)

## Hypothesis

At least one credible separation model other than Demucs `htdemucs` can be
exported to ONNX, run in `onnxruntime-web` WASM, and deliver drum separation
with materially lower model size, latency and memory than the recorded Demucs
cost (171 MB ONNX, ~19 s single-thread WASM, ~2.7 GB WASM memory for a 3 s clip),
while keeping acceptable drum-separation quality. This is falsifiable: a
candidate that cannot be licensed, exported or run, or that separates drums
badly, falsifies it for that candidate.

**Outcome:** supported for **cost** and mixed for **quality** on the one
candidate measured. Open-Unmix `umxhq` is dramatically cheaper in the browser
(35.6 MB, 0.09 s, 134 MB WASM), but its drums SI-SDR on the shared 3 s clip is
12.06 dB against Demucs's 19.08 dB. On the three real acoustic MDB tracks the
quality gap is much smaller: drums SI-SDR -12.22 dB against Demucs -10.58 dB,
drumless SI-SDR 2.65 against 2.52 dB, residual drums -13.27 against -19.01 dB
and non-drum LSD 9.73 against 9.36 dB. Both models separate real acoustic drums
poorly, so the synthetic ranking does not transfer at full size, but Open-Unmix
is not shown to be better. A cheaper model exists; a *better* one was not
established.

## Baseline

Recorded, not re-run here: Demucs `htdemucs` (Demucs 4.0.1) on the same 3 s
synthetic clip (`research/demucs/make_test_signal.py`, seed 1234, 44.1 kHz
stereo), and on the three MDB tracks (MDB baseline record).

| Demucs baseline | Value | Source |
| --- | --- | --- |
| ONNX size (4 stems, fp32) | 171,377,772 B | cost-reduction record |
| WASM load, 1 thread | 3.20 s (rerun 3.02 ± 0.16 s) | cost-reduction record |
| WASM inference, 1 thread | 19.01 s (rerun 19.41 ± 0.83 s) | cost-reduction record |
| WASM memory after run | 2.71 GB | cost-reduction record |
| Parity vs PyTorch | 58.24 dB SNR / 58.35 dB SI-SDR | cost-reduction record |
| CPU separation, 4 threads | 3.604 s, 1038 MiB peak RSS | feasibility record |
| Drums SI-SDR (synthetic) | 19.08 dB | feasibility record |
| Drumless SI-SDR (synthetic) | 14.62 dB | feasibility record |
| Residual drums (synthetic) | -48.44 dB | feasibility record |
| Drums SI-SDR (MDB, 3 tracks) | -10.58 dB | MDB baseline record |
| Drumless SI-SDR (MDB) | 2.52 dB | MDB baseline record |
| Residual drums (MDB) | -19.01 dB | MDB baseline record |
| Non-drum LSD (MDB) | 9.36 dB | MDB baseline record |

## Change

The single changed variable is the **separation model family**: Open-Unmix
(`umxhq`, PyTorch) instead of Demucs `htdemucs`. On the synthetic clip the
input, sample rate, metric definitions and matching are unchanged. On MDB the
material, reference signals and metric code are the Demucs baseline's; only the
separator changed. Spleeter and MDX-Net were assessed on paper but not run (see
[Selection](#selection-criteria-and-ranking)).

## Candidate assessment

All licence facts below are from primary sources (repository LICENSE files,
model cards/Zenodo records, README tables). "Unknown" is **blocking**, not
permission.

| Candidate | Code licence | Weight licence | Training-data provenance | Stems / input | Params | Weight / ONNX size | ONNX path | Published drum quality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Open-Unmix** (`umxhq`) | MIT (`sigsep/open-unmix-pytorch` LICENSE) | **MIT** per Zenodo record 3370489 | MUSDB18-HQ (documented; MUSDB terms are non-commercial) | vocals, drums, bass, other; 44.1 kHz stereo waveform → STFT 4096/1024 | 35,577,488 total; **8,893,348 per target** (measured) | 35,637,796 B per target `.pth`; **35,637,614 B** drums ONNX (measured) | Native PyTorch; exported here, opset 17, ORT WASM runs `LSTM` | MUSDB18 drums SDR **6.04** (umxhq, README table) |
| **Spleeter** (4stems) | MIT (`deezer/spleeter` LICENSE) | **Not stated.** README says only "the code of Spleeter is MIT-licensed" and the repo explicitly declines weight-licensing questions | README/wiki: pretrained models trained on a **large private Deezer dataset**; not publicly documented | vocals, drums, bass, other; TensorFlow U-Net | Not published; would require loading the TensorFlow checkpoint (not done) | 146,308,147 B for the official `4stems.tar.gz` release asset; ONNX size unknown | No official ONNX export; would need TF→ONNX (`tf2onnx`) | MUSDB18 drums SDR **5.93** (mask) / **6.71** (MWF), wiki |
| **MDX-Net** (KUIELab / UVR community models) | MIT for the UVR application code (`Anjok07/ultimatevocalremovergui` LICENSE); KUIELab research code is a separate repo | **Per model, often unknown.** UVR README: "check each model's license"; MIT covers code only | Per model; MDX-Net training code uses MUSDB18 (+ augmentation); community checkpoints add unstated data | Usually vocals/instrumental; drum-specific checkpoints exist | Per checkpoint; no canonical MDX-Net model | Per checkpoint; not measured | Already ONNX in UVR; WASM operator support likely good | No single primary drum number; per-checkpoint, not verifiable |

Also considered: **Bandit** (`kwatcharasupat/bandit`). It is a credible
efficient bandsplit model (32.6-64.5 M params depending on band config per its
README complexity table), but it targets **cinematic** stems (dialogue, music,
effects), not a drum/non-drum split, and its weights are per-checkpoint. It was
not shortlisted for stem mismatch; `query-bandit`/Banquet would be a different
investigation.

## Selection criteria and ranking

Criteria fixed before running anything. 1 = worst, 5 = best; only documented
evidence is scored, never popularity.

| Criterion | Open-Unmix | Spleeter | MDX-Net |
| --- | --- | --- | --- |
| Licence compatibility for a non-commercial product | **4** - code and umxhq weights MIT; training data NC, needs legal review | **1** - weight licence unstated | **1** - per-model, often unstated |
| Model size well below 171 MB | **5** - 35.6 MB drums / ~142 MB four targets | 2 - official archive 146.3 MB, not well below 171 MB; ONNX size unknown | not scored - per checkpoint, no canonical model |
| `onnxruntime-web` WASM operator support | **5** - exported and ran (LSTM supported) | 2 - TF export path unmaintained | 5 - already ONNX |
| Expected memory | **5** - 134 MB WASM measured | not scored - unmeasured | not scored - per checkpoint, unmeasured |
| Drum-separation quality evidence | 3 - SDR 6.04 published; 12.06 dB synthetic, -12.22 dB MDB | 3 - SDR 5.93/6.71 published | 4 - strong community results, not primary-verifiable |
| ONNX export path | **5** - exported here | 2 | 5 |

Unscored cells are excluded from the ranking rather than treated as zero or as
best. **Selected for the bounded experiment: Open-Unmix** (highest total and the
only candidate whose weight licence and ONNX path are both verifiable). Spleeter
and MDX-Net were rejected for the run because their weight/training-data terms
are unknown, which is blocking under the issue constraints - not because of
popularity. Their published quality is comparable to Open-Unmix, so licence was
the deciding factor.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Signal | Synthetic mixture (`make_test_signal.py`, seed 1234) | 3.0 s, 44.1 kHz, stereo | Self-generated, no third-party audio | Development only |
| Separation model | Open-Unmix `umxhq`, `openunmix==1.3.0` | drums weights SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a`; bass `8d85a5bd3f996a8867fca0e8442e077e5a3f5ec747a6112742452a8f347b39c8`; other `b52fbbf76479e752bd72e02304c602ac7802aa5bfbfb9cd12054b2695d5093ab`; vocals `b62c91cedbc7a066f1778ead5b5cecb377aa3a46a31af1cce7c5c8769339d083` (each 35,637,796 B) | Code MIT; `umxhq` weights MIT (Zenodo 3370489); trained on MUSDB18-HQ (NC terms) | Pretrained, not retrained |
| Real material | MDB Drums (MedleyDB subset) | commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; the six mix/drum files fetched from that commit match `research/mdb-drums/output/mdb-manifest.json` SHA-256 | CC BY-NC-SA 4.0 | validation (MIREX 2017 test), same three tracks |
| ONNX graph | drums core model, opset 17 | 35,637,614 B, SHA-256 `301f7aeeeff314af24b5aa12711d8b464b82f5757a31331b5ca4b75e2ccc2934` | Derived weights | Not committed |

The three MDB tracks (`MusicDelta_Hendrix`, `MusicDelta_Punk`,
`MusicDelta_Country1`) are the ones in the Demucs baseline record, and no MDB
recording is used for training or selection here. No weights, ONNX models,
audio or `node_modules` are committed; they stay in `RUNNER_TEMP`.

## Parameters

- Signal: 44,100 Hz, stereo, 3.0 s (132,300 samples), 120 BPM, seed 1234.
- Open-Unmix: `umxhq`, all four targets, `niter=1`, `wiener_win_len=300`,
  `filterbank="torch"`, `n_fft=4096`, `n_hop=1024`, Hann window, eval mode.
- Separation threads: 4 (`torch.set_num_threads(4)`, matching the Demucs
  feasibility run). ONNX Runtime CPU: 4 intra-op threads.
- MDB evaluation: the same three tracks and reference protocol as
  `research/mdb-drums/run_mdb_baseline.py` - mono mixture, drum-only stem as
  the drum reference, drumless reference `mixture - drum stem`, estimates
  `mixture - Open-Unmix drums`, and `drum_bench.metrics.evaluate_separation`
  for drums SI-SDR, drumless SI-SDR, residual drums and non-drum LSD. Four
  PyTorch threads; `umxhq` four targets with `niter=1` and the defaults above.
- Browser: `onnxruntime-web` 1.23.2, WASM backend, `numThreads=1`,
  `--disable-gpu`, headless Chromium.
- ONNX export: legacy TorchScript exporter (`dynamo=False`), opset 17, fixed
  input `[1, 2, 2049, 130]`.

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM (not user
  hardware).
- Chromium 158.0.8127.0, headless; Node 24.22.3; `puppeteer-core` 24.34.0.
- Python 3.14.4, `openunmix==1.3.0`, `torch==2.15.0+cpu`,
  `torchaudio==2.11.1+cpu`, `onnx==1.23.2`, `onnxruntime==1.32.0`,
  `numpy==2.5.5`, `soundfile==0.14.0`, `tqdm==4.70.1`.
- Exact commands: `research/separation-alternatives/README.md`.

## Reproducibility

- Seeds: 1234 for the signal; Open-Unmix inference is deterministic in eval
  mode.
- Runs: one separation run; one ONNX CPU run with 5 timed repeats; three
  browser runs, each with a warm-up and 5 timed repeats; one MDB run over the
  three tracks. Browser timings are reported as mean ± sample standard
  deviation over the three run medians.
- Raw artifacts: `research/separation-alternatives/logs/` (small JSON only).
  Weights, ONNX models, audio and `node_modules` remain in `RUNNER_TEMP`.
- MDB command (the three mixes and drum stems were fetched from the pinned
  commit rather than the 1.5 GB archive, and verified against the committed
  manifest; audio stayed outside the checkout):

  ```bash
  BASE=$RUNNER_TEMP/sep-alt
  TORCH_HOME=$BASE/weights "$BASE/venv/bin/python" \
    research/separation-alternatives/evaluate_mdb_openunmix.py \
    --mdb-dir "$BASE/mdb" \
    --json-out research/separation-alternatives/logs/openunmix-mdb-separation.json
  ```

- Known nondeterminism: CPU/WASM wall times vary per runner; WASM float32
  rounding differs from CPU PyTorch kernels.

## Metrics

"WASM mem" is `WebAssembly.Memory.buffer.byteLength`, captured by observing
`WebAssembly.Memory` construction and `WebAssembly.instantiate*` imports/exports
(the same instrumentation as the Demucs browser record). Parity is SNR
(scale-sensitive), SI-SDR (scale-invariant after projecting onto the reference)
and maximum absolute error. The synthetic separation metrics are defined exactly
as in the Demucs record (`analyze_separation.py` is a mirror). The MDB metrics use
`drum_bench.metrics.evaluate_separation`, exactly as `run_mdb_baseline.py`.

### Browser WASM (3 s clip, Open-Unmix drums core model)

| Run | Load (ms) | Inference median (ms) | WASM memory after run | Overall SNR | Overall SI-SDR | Max abs err |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 894.2 | 87.9 | 134,479,872 B | 129.36 dB | 126.17 dB | 7.06e-5 |
| 2 | 919.9 | 88.1 | 134,479,872 B | 129.36 dB | 126.17 dB | 7.06e-5 |
| 3 | 929.1 | 87.3 | 134,479,872 B | 129.36 dB | 126.17 dB | 7.06e-5 |
| **Mean ± sd** | **914.4 ± 17.9** | **87.8 ± 0.4** | **134.5 MB** | 129.36 dB | 126.17 dB | 7.06e-5 |

Parity is deterministic across the three runs. The 40 dB overall-SNR parity gate
used by the Demucs record passes with a wide margin.

### ONNX CPU pre-check (same input/reference)

| Load | Inference median (5 repeats) | Overall SNR | Overall SI-SDR | Max abs err | ONNX size |
| --- | --- | --- | --- | --- | --- |
| 0.059 s | 0.019 s | 128.88 dB | 129.01 dB | 7.44e-5 | 35,637,614 B |

ONNX operators in the graph: `Add, BatchNormalization, Concat, Constant, Expand,
Gather, LSTM, MatMul, Mul, Relu, Reshape, Shape, Slice, Tanh, Transpose,
Unsqueeze`. All ran in `onnxruntime-web` WASM.

### Separation quality (same synthetic clip and metric definitions as Demucs)

| Metric | Demucs htdemucs (recorded) | Open-Unmix umxhq (measured) |
| --- | --- | --- |
| Drums SI-SDR | **19.08 dB** | 12.06 dB |
| Drumless SI-SDR | **14.62 dB** | 7.46 dB |
| Residual drums | **-48.44 dB** | -28.83 dB |
| Bass SI-SDR | -0.93 dB | 0.86 dB |
| Other SI-SDR | -38.68 dB | -6.51 dB |
| Vocals SI-SDR | -112.70 dB (truth is silence) | -120.81 dB (truth is silence) |

Per-stem `other`/`vocals` are **not meaningful quality results**: the synthetic
components do not match each model's source definitions and the vocals ground
truth is silence. They are reported for completeness only. Non-drum damage is
the drumless SI-SDR by the benchmark definition (7.46 dB here); the independent
LSD guard was not computed for this synthetic probe (the MDB evaluation below
reports it).

### Separation quality on MDB Drums (real acoustic, same protocol as the Demucs baseline)

The same three MDB tracks and reference definitions as
`research/mdb-drums/run_mdb_baseline.py`; only the separator changed. Raw
metrics are primary. Demucs values are the recorded baseline; Open-Unmix values
are from this run.

| Track | Drums SI-SDR (dB) OU | Demucs | Drumless SI-SDR (dB) OU | Demucs | Residual drums (dB) OU | Demucs | Non-drum LSD (dB) OU | Demucs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MusicDelta_Hendrix | -20.01 | -16.55 | -2.39 | -1.98 | -24.24 | -31.76 | 5.82 | 8.45 |
| MusicDelta_Punk | -9.20 | -8.80 | 3.79 | 3.34 | -11.82 | -14.09 | 19.58 | 16.31 |
| MusicDelta_Country1 | -7.45 | -6.39 | 6.56 | 6.20 | -3.74 | -11.17 | 3.78 | 3.32 |
| **Mean** | **-12.22** | **-10.58** | **2.65** | **2.52** | **-13.27** | **-19.01** | **9.73** | **9.36** |

- Drums SI-SDR is 1.64 dB worse than Demucs on the mean and worse on all three
  tracks; drumless SI-SDR is 0.13 dB better on the mean (better on Punk and
  Country1, worse on Hendrix); residual drums are 5.74 dB worse and LSD is
  0.37 dB worse on the mean.
- The auxiliary alignment view (same rule as the Demucs baseline) gives mean
  aligned drums SI-SDR -6.01 dB for Open-Unmix, against -5.78 dB for Demucs
  (from the recorded -7.14, -6.85 and -3.34 dB). The MDB drum-only stem is
  delayed about 10.5 ms against the mix on two tracks, which penalises both
  models.
- CPU separation was 5.16 s for 83.35 s of audio (1.24 + 1.81 + 2.11 s per
  track, 4 threads) against the recorded Demucs 46.21 s; peak RSS was
  1,625.9 MiB against Demucs 1,255.0 MiB. Open-Unmix loads in 0.26 s once the
  weights are cached. The recorded Demucs run used `--overlap 0.1`, below its
  default, which may penalise Demucs.

### Cost comparison

| Metric | Demucs htdemucs | Open-Unmix umxhq | Ratio |
| --- | --- | --- | --- |
| ONNX size | 171,377,772 B (4 stems) | 35,637,614 B (drums only); ~142.6 MB for 4 targets (inferred: 4 × 35.6 MB) | **4.8× smaller** for drums-only |
| WASM load, 1 thread | 3.20 s | 0.914 s | 3.5× faster |
| WASM inference, 1 thread | 19.01 s | 0.0878 s | **~217× faster** |
| WASM memory after run | 2.71 GB | 134.5 MB | **~20× less** |
| CPU separation, 4 threads | 3.604 s, 1038 MiB | 0.831 s, 551 MiB | 4.3× faster |
| Parity vs PyTorch | 58.24 dB SNR | 129.36 dB SNR | - |
| Drums SI-SDR (synthetic) | 19.08 dB | 12.06 dB | worse |

The four-target Open-Unmix figure and its compute are **inferred** by
multiplying the single-target measurement (the models are independent and the
Wiener filter is cheap); they were not measured as a bundle. The Demucs ONNX is
a four-stem graph while the Open-Unmix ONNX measured here is the drums target
only, which is the relevant unit for a drum-removal product but is not an
identical scope.

## Regressions

- Separation quality regresses against Demucs on every drum metric on the
  shared clip: drums SI-SDR -7.02 dB, drumless SI-SDR -7.16 dB, residual drums
  +19.6 dB (worse).
- `other` and `bass` SI-SDR are *better* than Demucs here, but those are not the
  product targets and the synthetic stems do not match either model's source
  definitions; they are not evidence of an overall quality win.
- No guard metric improved in a way that offsets the drum metrics.
- On the MDB tracks the drums SI-SDR regresses by 1.64 dB, residual drums by
  5.74 dB and non-drum LSD by 0.37 dB; drumless SI-SDR improves by 0.13 dB. No
  metric shows a material quality win.

## Results

**Measured:**

- Open-Unmix `umxhq` drums core model exports to ONNX (opset 17, legacy
  exporter) with all operators supported by `onnxruntime-web` WASM.
- 35.6 MB ONNX, 0.914 s WASM load, 87.8 ms WASM inference, 134.5 MB WASM
  memory, 129.36 dB SNR parity on the shared 3 s clip.
- Full four-target PyTorch separation: 0.831 s wall, 551 MiB peak RSS, 4
  threads; 35,577,488 parameters total (8,893,348 per target).
- Drums SI-SDR 12.06 dB, drumless SI-SDR 7.46 dB, residual drums -28.83 dB on
  the synthetic clip.
- On the three MDB tracks (real acoustic, same protocol as the Demucs
  baseline): drums SI-SDR -12.22 dB (Demucs -10.58), drumless SI-SDR 2.65 dB
  (2.52), residual drums -13.27 dB (-19.01), non-drum LSD 9.73 dB (9.36);
  CPU separation 5.16 s for 83.35 s of audio.

**Negative / not measured:**

- Spleeter and MDX-Net were not run: weight/training-data licences are unknown
  (blocking). No negative runtime result is claimed for them.
- The MDB evaluation covers only the same three tracks; it is not a population
  estimate, and both models score poorly on real acoustic drums (negative
  drums SI-SDR on all three tracks for Open-Unmix).
- The drums-only mask path (one target, no four-target Wiener filter) was not
  scored separately; the measured quality used all four targets.
- WebGPU was not attempted; threaded WASM was not attempted (no COOP/COEP
  server here).
- `umxl` (larger, CC BY-NC-SA 4.0) was not evaluated.

## Limitations

- One 3 s synthetic clip is not music. The quality numbers are a feasibility
  check, not a benchmark; the Demucs and Open-Unmix values come from the same
  clip and metric code, but from different runs/runners.
- No real-acoustic population estimate: the MDB comparison is three tracks,
  and the Open-Unmix and Demucs values come from separate runs on the same
  tracks and protocol. The drum-only stem is a close-miked mono track, not the
  drum component of the mix, so it penalises both models.
- The browser probe measures the drums spectrogram model, not the full
  STFT + Wiener-filter + iSTFT pipeline; the JavaScript/iSTFT cost is additional
  and unmeasured.
- Weight-file sizes are per target; the four-target ONNX size is an inference.
- WASM memory is captured at checkpoints (after load/run), not a true peak.
- Three browser runs give a spread estimate, not a confidence interval, on a
  shared CI machine.
- Open-Unmix weights are MIT, but they were trained on MUSDB18-HQ whose terms
  are non-commercial. Whether the weights inherit those terms is a legal
  question, not resolved here. Demucs's weight terms remain unresolved too.
- `other`/`vocals` stem scores are meaningless on this clip (see Metrics).

## Adoption recommendation

**Investigate Open-Unmix further; do not substitute it for Demucs.** It is the
first candidate in this repository that is both licence-verifiable and
browser-viable, and it is roughly two orders of magnitude cheaper at inference
than Demucs. On the shared synthetic clip it loses 7 dB of drums SI-SDR; on the
three real acoustic MDB tracks the drums gap is 1.64 dB (both models negative),
drumless SI-SDR is 0.13 dB better, and residual drums and LSD are worse. That
narrows the synthetic penalty but does not show a quality win. Any material
substitution would require comparative evidence and **human approval**; this
task makes no architecture decision.

Exact next experiments, in order:

1. **Expand the real-acoustic quality evaluation** to the full 11-track MDB test
   split (drums SI-SDR, drumless SI-SDR, residual drums, non-drum LSD), with the
   alignment diagnostic, compared against Demucs. Three tracks cannot establish
   the ranking.
2. **Drums-only pipeline parity**: score the one-target mask + subtraction path
   against the four-target Wiener path, since a product would ship one model.
3. **End-to-end browser cost** including STFT/iSTFT and the mask in JS, not just
   the LSTM graph.
4. Only then revisit the MUSDB18 training-data terms with legal review.
