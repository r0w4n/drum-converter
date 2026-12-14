# Experiment: browser-viable separation alternatives to Demucs htdemucs

- **Status:** complete (bounded; one candidate measured, two assessed but not run)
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

**Outcome:** supported for **cost**, not supported for **quality** on the one
candidate measured. Open-Unmix `umxhq` is dramatically cheaper in the browser
(35.6 MB, 0.09 s, 134 MB WASM), but its drums SI-SDR on the shared 3 s clip is
12.06 dB against Demucs's 19.08 dB. On the three real-acoustic MDB Drums tracks
its drums SI-SDR is also worse (-12.22 vs -10.58 dB), and its residual drums
(-13.28 vs -19.01 dB) and non-drum LSD (34.47 vs 9.36 dB) are substantially
worse. A cheaper model exists; a *better* one was not established.

## Baseline

Recorded, not re-run here: Demucs `htdemucs` (Demucs 4.0.1) on the same 3 s
synthetic clip (`research/demucs/make_test_signal.py`, seed 1234, 44.1 kHz
stereo).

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
| Drumless SI-SDR (MDB, 3 tracks) | 2.52 dB | MDB baseline record |
| Residual drums (MDB, 3 tracks) | -19.01 dB | MDB baseline record |
| Non-drum LSD (MDB, 3 tracks) | 9.36 dB | MDB baseline record |

## Change

The single changed variable is the **separation model family**: Open-Unmix
(`umxhq`, PyTorch) instead of Demucs `htdemucs`. The input clips, sample rate,
metric definitions and matching are unchanged. Cost/parity and the synthetic
quality probe use the shared 3 s clip; the real-acoustic quality comparison uses
the same three MDB Drums tracks as the Demucs baseline. Spleeter and MDX-Net were
assessed on paper but not run (see [Selection](#selection-criteria-and-ranking)).

## Candidate assessment

All licence facts below are from primary sources (repository LICENSE files,
model cards/Zenodo records, README tables). "Unknown" is **blocking**, not
permission.

| Candidate | Code licence | Weight licence | Training-data provenance | Stems / input | Params | Weight / ONNX size | ONNX path | Published drum quality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Open-Unmix** (`umxhq`) | MIT (`sigsep/open-unmix-pytorch` LICENSE) | **MIT** per Zenodo record 3370489 | MUSDB18-HQ (documented; MUSDB terms are non-commercial) | vocals, drums, bass, other; 44.1 kHz stereo waveform → STFT 4096/1024 | 35,577,488 total; **8,893,348 per target** (measured) | 35,637,796 B per target `.pth`; **35,637,614 B** drums ONNX (measured) | Native PyTorch; exported here, opset 17, ORT WASM runs `LSTM` | MUSDB18 drums SDR **6.04** (umxhq, README table) |
| **Spleeter** (4stems) | MIT (`deezer/spleeter` LICENSE) | **Not stated.** README says only "the code of Spleeter is MIT-licensed" and the repo explicitly declines weight-licensing questions | README/wiki: pretrained models trained on a **large private Deezer dataset**; not publicly documented | vocals, drums, bass, other; TensorFlow U-Net | Not published by a primary source (only the architecture config is public; the TensorFlow model was not built here) | 146,308,147 B for the official `4stems.tar.gz` release asset (GitHub v1.4.0); extracted checkpoint size and ONNX size not measured | No official ONNX export; would need TF→ONNX (`tf2onnx`) | MUSDB18 drums SDR **5.93** (mask) / **6.71** (MWF), wiki |
| **MDX-Net** (KUIELab / UVR community models) | MIT for the UVR application code (`Anjok07/ultimatevocalremovergui` LICENSE); KUIELab research code is a separate repo | **Per model, often unknown.** UVR README: "check each model's license"; MIT covers code only | Per model; MDX-Net training code uses MUSDB18 (+ augmentation); community checkpoints add unstated data | Usually vocals/instrumental; drum-specific checkpoints exist | Not attributable: UVR distributes many independent checkpoints with no canonical primary-source model | Not attributable for the same reason; per-checkpoint ONNX files are tens of MB but no single figure is cited | Already ONNX in UVR; WASM operator support likely good | No single primary drum number; per-checkpoint, not verifiable |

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
| Model size well below 171 MB | **5** - 35.6 MB drums / ~142 MB four targets | not scored - no measured ONNX size (official 4stems archive 146.3 MB compressed; extracted/ONNX size unknown) | not scored - no canonical checkpoint to measure |
| `onnxruntime-web` WASM operator support | **5** - exported and ran (LSTM supported) | 2 - TF export path unmaintained | 5 - already ONNX |
| Expected memory | **5** - 134 MB measured | 3 | 4 |
| Drum-separation quality evidence | 3 - SDR 6.04 published; 12.06 dB measured | 3 - SDR 5.93/6.71 published | 4 - strong community results, not primary-verifiable |
| ONNX export path | **5** - exported here | 2 | 5 |

**Selected for the bounded experiment: Open-Unmix** (highest total and the only
candidate whose weight licence and ONNX path are both verifiable). Spleeter and
MDX-Net were rejected for the run because their weight/training-data terms are
unknown, which is blocking under the issue constraints - not because of
popularity. Their published quality is comparable to Open-Unmix, so licence was
the deciding factor.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Signal | Synthetic mixture (`make_test_signal.py`, seed 1234) | 3.0 s, 44.1 kHz, stereo | Self-generated, no third-party audio | Development only |
| Quality material | MDB Drums (MedleyDB subset), commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135` | archive SHA-256 `e797b2c8548e62433b8dcc2cecf018c23c441ece238b2ab086a6466e34abc0e3` (1,480,096,337 B); per-file checksums in [`mdb-manifest.json`](../../../research/mdb-drums/output/mdb-manifest.json) | CC BY-NC-SA 4.0 | MIREX 2017 test only; same three tracks as the Demucs baseline (`MusicDelta_Hendrix`, `MusicDelta_Punk`, `MusicDelta_Country1`) |
| Separation model | Open-Unmix `umxhq`, `openunmix==1.3.0` | drums weights SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a`, bass `8d85a5bd3f996a8867fca0e8442e077e5a3f5ec747a6112742452a8f347b39c8`, other `b52fbbf76479e752bd72e02304c602ac7802aa5bfbfb9cd12054b2695d5093ab`, vocals `b62c91cedbc7a066f1778ead5b5cecb377aa3a46a31af1cce7c5c8769339d083` (35,637,796 B each) | Code MIT; `umxhq` weights MIT (Zenodo 3370489); trained on MUSDB18-HQ (NC terms) | Pretrained, not retrained |
| ONNX graph | drums core model, opset 17 | 35,637,614 B, SHA-256 `301f7aeeeff314af24b5aa12711d8b464b82f5757a31331b5ca4b75e2ccc2934` | Derived weights | Not committed |

No model is trained or fine-tuned here, so there is no train/validation/held-out
split to leak. The MDB Drums audio is CC BY-NC-SA 4.0 and used only for
non-commercial research under ADR-0001; no MDB audio or annotation file is
committed. Weights, ONNX models, audio and `node_modules` stay in `RUNNER_TEMP`
and are never committed.

## Parameters

- Signal: 44,100 Hz, stereo, 3.0 s (132,300 samples), 120 BPM, seed 1234.
- Open-Unmix: `umxhq`, all four targets, `niter=1`, `wiener_win_len=300`,
  `filterbank="torch"`, `n_fft=4096`, `n_hop=1024`, Hann window, eval mode.
- Separation threads: 4 (`torch.set_num_threads(4)`, matching the Demucs
  feasibility run). ONNX Runtime CPU: 4 intra-op threads.
- Browser: `onnxruntime-web` 1.23.2, WASM backend, `numThreads=1`,
  `--disable-gpu`, headless Chromium.
- ONNX export: legacy TorchScript exporter (`dynamo=False`), opset 17, fixed
  input `[1, 2, 2049, 130]`.
- MDB Drums: the three-track manifest from `research/mdb-drums/output/mdb-manifest.json`
  (44.1 kHz), scored with the merged benchmark's `evaluate_separation`. The
  reference drums signal is the MDB drum-only stem and the reference drumless
  signal is `mono(mixture) - mono(drum stem)`; the estimated drums signal is the
  Open-Unmix drums stem and the estimated drumless signal is the sum of its
  bass/other/vocals stems (the same "model's own drumless output" convention as
  the Demucs run).

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM (not user
  hardware).
- Chromium 158.0.8127.0, headless; Node 24.22.3; `puppeteer-core` 24.34.0.
- Python 3.14.4, `openunmix==1.3.0`, `torch==2.15.0+cpu`,
  `torchaudio==2.11.1+cpu`, `onnx==1.23.2`, `onnxruntime==1.32.0`,
  `numpy==2.5.5`, `soundfile==0.14.0`, `tqdm==4.70.1`, `pyyaml==6.0.4`; the MDB
  scoring also imports `drum_bench` (repository `benchmark/`).
- Exact commands: `research/separation-alternatives/README.md`.

## Reproducibility

- Seeds: 1234 for the signal; Open-Unmix inference is deterministic in eval
  mode.
- Runs: one separation run; one ONNX CPU run with 5 timed repeats; three
  browser runs, each with a warm-up and 5 timed repeats. Browser timings are
  reported as mean ± sample standard deviation over the three run medians.
- MDB Drums: one `evaluate_mdb.py` invocation over the three tracks (83.35 s of
  audio), scoring each track and averaging the four aggregate metrics; the raw
  per-track output is `logs/openunmix-mdb-metrics.json`.
- Raw artifacts: `research/separation-alternatives/logs/` (small JSON only).
  Weights, ONNX models, audio and `node_modules` remain in `RUNNER_TEMP`.
- Known nondeterminism: CPU/WASM wall times vary per runner; WASM float32
  rounding differs from CPU PyTorch kernels.

## Metrics

"WASM mem" is `WebAssembly.Memory.buffer.byteLength`, captured by observing
`WebAssembly.Memory` construction and `WebAssembly.instantiate*` imports/exports
(the same instrumentation as the Demucs browser record). Parity is SNR
(scale-sensitive), SI-SDR (scale-invariant after projecting onto the reference)
and maximum absolute error. The synthetic separation metrics are defined
exactly as in the Demucs record (`analyze_separation.py` is a mirror); the MDB
metrics use the merged benchmark's `evaluate_separation`, as the Demucs MDB
baseline did.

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
LSD guard was not computed for this synthetic probe, but it is computed for the
MDB evaluation below.

### Separation quality on MDB Drums (real acoustic, same three tracks as Demucs)

Scored with the merged benchmark's `evaluate_separation`, exactly as in the
Demucs MDB baseline. Audio is CC BY-NC-SA 4.0 and stays outside the checkout.

| Track | Duration (s) | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Residual drums (dB) | Non-drum LSD (dB) |
| --- | --- | --- | --- | --- | --- |
| MusicDelta_Hendrix | 19.844 | -20.01 | -2.39 | -24.25 | 43.97 |
| MusicDelta_Punk | 28.763 | -9.20 | 3.78 | -11.84 | 25.57 |
| MusicDelta_Country1 | 34.743 | -7.45 | 6.56 | -3.76 | 33.86 |
| **Mean** | **83.35 (total)** | **-12.22** | **2.65** | **-13.28** | **34.47** |

| Aggregate metric | Demucs htdemucs (recorded) | Open-Unmix umxhq (measured) | Difference |
| --- | --- | --- | --- |
| Drums SI-SDR | -10.58 dB | -12.22 dB | 1.64 dB worse |
| Drumless SI-SDR | 2.52 dB | 2.65 dB | 0.13 dB better (inside the noise of three tracks) |
| Residual drums | -19.01 dB | -13.28 dB | 5.73 dB worse |
| Non-drum LSD | 9.36 dB | 34.47 dB | 25.11 dB worse |

The real-acoustic ranking agrees with the synthetic one on drums SI-SDR (both
worse than Demucs), but the margin is much smaller on MDB (1.64 dB vs 7.02 dB).
The residual-drum and LSD guards are substantially worse on MDB, so the cheaper
model also leaves more drums in the drumless output and damages the non-drum
content more. Three tracks do not establish a population effect, and the MDB
drum-only stem is not sample-aligned with the mix on two tracks (see the MDB
record), which penalises both models equally but adds variance.

Runtime on the same runner: Open-Unmix separated the 83.35 s of MDB audio in
4.24 s (4 threads, model load 0.19 s), peak RSS 1,467 MiB in the scoring
process; the recorded Demucs MDB separation was 46.21 s, peak RSS 1,255 MiB.
The Open-Unmix figure includes PyTorch plus the loaded MDB audio, so it is not a
like-for-like peak-memory comparison.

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
- On MDB Drums the drums SI-SDR is 1.64 dB worse, residual drums 5.73 dB worse
  and non-drum LSD 25.11 dB worse; drumless SI-SDR is 0.13 dB better, which is
  not meaningful over three tracks.
- `other` and `bass` SI-SDR are *better* than Demucs here, but those are not the
  product targets and the synthetic stems do not match either model's source
  definitions; they are not evidence of an overall quality win.
- No guard metric improved in a way that offsets the drum metrics.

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
- On the three MDB Drums tracks: drums SI-SDR -12.22 dB, drumless SI-SDR
  2.65 dB, residual drums -13.28 dB, non-drum LSD 34.47 dB (4.24 s separation,
  83.35 s of audio).

**Negative / not measured:**

- Spleeter and MDX-Net were not run: weight/training-data licences are unknown
  (blocking). No negative runtime result is claimed for them.
- The MDB evaluation uses only the three tracks from the existing Demucs
  baseline and keeps the dataset's own stem alignment (no alignment
  correction), matching the Demucs primary protocol.
- The drums-only mask path (one target, no four-target Wiener filter) was not
  scored separately; the measured quality used all four targets.
- WebGPU was not attempted; threaded WASM was not attempted (no COOP/COEP
  server here).
- `umxl` (larger, CC BY-NC-SA 4.0) was not evaluated.

## Limitations

- The 3 s synthetic clip is not music, and the MDB subset is only three tracks.
  Both quality results are bounded checks, not a population benchmark; the
  Demucs and Open-Unmix values use the same material and metric code but come
  from different runs/runners.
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
than Demucs. But it loses drums SI-SDR on both the shared clip (7.02 dB) and the
MDB subset (1.64 dB), and on MDB it leaves more residual drums and damages the
non-drum content more, so it cannot be called a quality-preserving replacement
on current evidence. Any material substitution would require comparative
evidence and **human approval**; this task makes no architecture decision.

Exact next experiments, in order:

1. **Drums-only pipeline parity**: score the one-target mask + subtraction path
   against the four-target Wiener path, since a product would ship one model.
2. **End-to-end browser cost** including STFT/iSTFT and the mask in JS, not just
   the LSTM graph.
3. **MDB alignment diagnostic** for Open-Unmix (the Demucs record needed it on
   two tracks), and a larger MDB subset if the bounded runtime allows.
4. Only then revisit the MUSDB18 training-data terms with legal review.
