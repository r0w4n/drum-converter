# Experiment: resolving the htdemucs ONNX/browser export blocker

- **Status:** complete (export resolved with a bounded rewrite; browser WASM measured; licences still blocking)
- **Owner / issue:** r0w4n/drum-converter issue #19 (follow-up to #15)
- **Date:** 2026-12-13
- **Related decision:** none yet

## Hypothesis

The two issue #15 export failures - complex STFT in the legacy exporter and
data-dependent shape guards in the dynamo exporter - are fixable with a bounded
model rewrite (real-valued STFT/iSTFT and removal of the `pad1d` assertions)
that preserves the model numerics. If so, the real `htdemucs` graph can be
exported, parity-checked and run under `onnxruntime-web` WASM in a browser.

This is falsifiable: a failed export, a materially different output, or a
browser load/run failure falsifies it.

## Baseline

The issue #15 record
([`2026-12-13-demucs-onnx-browser-feasibility.md`](2026-12-13-demucs-onnx-browser-feasibility.md))
is the baseline:

- PyTorch CPU separation of the same 3 s synthetic mixture: **3.604 s**, 1038 MiB
  peak RSS.
- Both ONNX exporters failed; no ONNX model existed.
- Browser WASM was proven only with a tiny `Linear+ReLU` model; WebGPU was never
  run.

## Change

One variable: **the exported graph**. The weights, input signal, sample rate and
separation path are held fixed. A bounded rewrite of the graph only:

1. `hdemucs.pad1d`: drop the two data-dependent `assert`s (the padding itself is
   unchanged).
2. `HTDemucs._spec` / `_ispec` / `_magnitude` / `_mask`: replace the complex
   STFT/iSTFT and `view_as_real`/`view_as_complex` plumbing with explicit
   real/imaginary tensor paths:
   - forward STFT as a strided 1-D convolution with Hann-windowed DFT bases
     (`cos`, `sin`), normalized by `1/sqrt(n_fft)` and reflect-padded, matching
     `torch.stft(..., normalized=True, center=True, pad_mode="reflect")`;
   - inverse STFT as a matmul against the inverse DFT bases, `index_add`
     overlap-add, division by the squared-window envelope, and the same
     centre-trim/zero-pad-to-length behaviour as `torch.istft`;
   - complex-as-channels kept as a trailing real/imag dimension instead of a
     complex dtype.

No weights were changed and no model was retrained.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Synthetic mixture (`make_test_signal.py`, seed 1234) | metadata in `logs/`; no third-party audio | Self-generated, no dataset licence | Development only |
| Separation model | `htdemucs` (Demucs 4.0.1) | weights SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4`, 84,141,911 bytes | Code MIT; weights terms unstated (see Licences) | Pretrained, not retrained |
| Exported graph | rewritten `htdemucs` | single-file ONNX SHA-256 `6d231951fd879a7b4b4cea8074b78885d762741a5a8b70e61ed5960942f58c68`, 171,390,202 bytes | Derived weights, same terms as above | Not committed |

No real recordings were used, so there is no development/validation/held-out
split and no recording-leakage risk. The synthetic signal is explicitly
labelled synthetic. The exported graph and all audio stay in `RUNNER_TEMP` and
are never committed.

## Parameters

- Signal: 44,100 Hz, stereo, 3.0 s (`132300` samples), 120 BPM, seed 1234.
- Model: `htdemucs`, `use_train_segment=True` (the model pads to its 7.8 s
  training segment internally), `n_fft=4096`, `hop_length=1024`, Hann window.
- ONNX export: dynamo/`torch.export` exporter, opset **18**,
  `do_constant_folding=False` (keeps the DFT bases as small runtime `Cos`/`Sin`
  nodes instead of ~67 MB of constants).
- Browser: `onnxruntime-web` **1.23.2**, WASM backend, `numThreads=1`,
  headless Chromium **158.0.8127.0**, `--disable-gpu`; WebGPU never requested.

## Execution environment

- Code commit: repository base for issue #19 (`d56b2d4`).
- OS / hardware: Linux x86_64, 4 vCPU, 15 GiB RAM (CI runner; not user hardware).
- Browser and version: Chromium 158.0.8127.0, headless.
- Runtime: CPU for PyTorch/ONNX Runtime; WebAssembly for the browser probe.
- Dependencies and versions: Python 3.14.4, `demucs==4.0.1`,
  `torch==2.15.0+cpu`, `torchaudio==2.11.1+cpu`, `onnx==1.23.2`,
  `onnxruntime==1.32.0`, `onnxscript==0.7.2`, `numpy==2.5.5`,
  `soundfile==0.14.0`; Node 24.22.3, `onnxruntime-web==1.23.2`,
  `puppeteer-core==24.34.0`. `torchcodec` is not needed because the probe reads
  WAV with `soundfile`; the pinned `torchcodec==1.0.0+cpu` wheel is no longer
  published under that tag.
- Exact commands: `research/demucs/README.md`.

## Reproducibility

- Random seeds: 1234 for the synthetic signal; `torch.manual_seed(0)` before
  model loading.
- Number of runs and aggregation: one export, one parity run, two browser runs
  (the first used an arbitrary max-abs gate; the second reports per-stem SNR).
  Timings are single measurements.
- Raw artifacts and logs location: small text and JSON in
  `research/demucs/logs/` (`onnx-export-rewrite-opset18.txt`,
  `parity-rewrite-opset18.json`, `browser-wasm-htdemucs.txt`,
  `onnx-export-asserts-only-opset18.txt`,
  `onnx-export-rewrite-opset17.txt`); the 171 MB ONNX file, `node_modules`,
  weights and audio remain in `RUNNER_TEMP`.
- Steps for another agent to reproduce: `research/demucs/README.md`.
- Known nondeterminism: CPU/WASM timings vary per runner; WASM float32 rounding
  differs from the CPU PyTorch kernels.

## Metrics

| Metric | Definition | Baseline (issue #15) | Change (rewrite) | Delta |
| --- | --- | --- | --- | --- |
| ONNX export (dynamo, opset 18) | Graph produced and loads | **Failed** (pad1d guard) | **Succeeds** | Resolved |
| ONNX export (legacy, opset 17) | Graph produced and loads | **Failed** (complex STFT) | **Still fails** (`_native_multi_head_attention`) | Partially resolved |
| ONNX file size | Bytes on disk | N/A | 171,390,202 (single file) | - |
| ONNX Runtime CPU latency | Wall time, 3 s input | N/A | 4.03 s | - |
| PyTorch CPU latency | Wall time, 3 s input | 3.604 s | 3.818 s | +0.21 s (run variance) |
| Parity, drums SI-SDR | ONNX vs unmodified PyTorch | N/A | 76.99 dB | - |
| Parity, bass SI-SDR | " | N/A | 75.71 dB | - |
| Parity, other SI-SDR | " | N/A | 62.15 dB | - |
| Parity, vocals SI-SDR | " | N/A | 52.04 dB | - |
| Parity, max abs error | Over all stems | N/A | 4.59e-4 | - |
| Browser WASM load | `InferenceSession.create` | tiny model only | 4.07 s | - |
| Browser WASM inference | Real clock, 3 s input | tiny model only | 24.05 s | - |
| Browser parity | Overall SNR vs PyTorch | N/A | 58.24 dB (max abs 3.0e-3) | - |
| Browser JS heap | `performance.memory` after run | N/A | 13.45 MB (WASM heap not exposed) | - |
| WebGPU | Measured GPU session | Unvalidated | **Unvalidated** (never requested) | - |

## Regressions

No guard metric applies: the baseline had no ONNX model, so there is no prior
ONNX parity or browser latency to regress against. The rewrite does change
numerics slightly (browser 58 dB SNR, CPU ONNX 52-77 dB SI-SDR per stem), which
is float32 accumulation error in the DFT matmuls, not a changed model. Eager
PyTorch parity of the rewrite before export was 70-100 dB SI-SDR (max abs
4.7e-5), isolating the remaining error to ONNX/WASM execution.

## Results

### 1. Failure classification (measured)

- **Legacy TorchScript exporter, opset 17 (issue #15):** fails in
  `aten::stft` with `STFT does not currently support complex types`. This is a
  *conversion-tool limitation* for complex operators, not an architectural
  impossibility.
- **Dynamo/`torch.export`, opset 18, asserts removed only (new):**
  `torch.export` graph capture now **succeeds**, but ONNX translation fails with
  `No ONNX function found for aten.pad ... No decompositions registered for the
  complex-valued input`, on `%pad_6 = aten.pad(view_as_complex, [0, 0, 0, 1])`
  in `_ispec`. So the dynamo blocker is the *complex-valued tensor path*
  (`view_as_complex` + pad), reached only after the `pad1d` guard is removed.
- **Legacy exporter, opset 17, after the rewrite (new):** the STFT failure is
  gone, but export now fails later on
  `aten::_native_multi_head_attention`, a second independent legacy-exporter
  limitation. The legacy path is therefore not the viable one even after the
  rewrite.
- **Architectural incompatibility:** not established. The graph is exportable
  and runs; the remaining practical limits are size (171 MB) and speed
  (24 s WASM for a 3 s clip on one thread).

### 2. Rewrite (measured)

The rewritten model reproduces the unmodified PyTorch output in eager mode on
the same mixture: per-stem SI-SDR 81.8 dB (drums), 100.0 dB (bass), 71.1 dB
(other), 70.3 dB (vocals); overall max abs error 4.7e-5. The real STFT/iSTFT
alone matches `torch.stft`/`torch.istft` to ~1e-5 relative error on random input.

### 3. ONNX export and parity (measured)

Dynamo export, opset 18, succeeded in 13.4 s. The model is 1601 nodes / 665
initializers (dominant ops: Mul, Reshape, Add, Transpose, Conv, MatMul,
LayerNormalization, ScatterND). ONNX Runtime CPU parity against the unmodified
model: drums 76.99 dB, bass 75.71 dB, other 62.15 dB, vocals 52.04 dB SI-SDR;
max abs error 4.59e-4. The vocals stem has very low reference RMS, so its lower
SI-SDR reflects numerical noise on an almost silent stem, not a changed
prediction.

### 4. Browser WASM (measured, actual model)

The single-file ONNX model (171,390,202 bytes) loaded and ran in headless
Chromium with `onnxruntime-web` WASM, one thread:

```json
{"load": true, "run": true, "load_ms": 4069.7, "run_ms": 24054.4,
 "overall_snr_db": 58.24, "max_abs_error": 0.0030,
 "per_stem_snr_db": {"drums": 62.06, "bass": 56.75, "other": 44.30, "vocals": 33.42}}
```

This is the first time the real `htdemucs` graph has run in a browser.
`navigator.gpu` is present, but **no WebGPU session was created**, so WebGPU
remains **unvalidated**. Only the JS heap is exposed (13.45 MB after the run);
the WASM linear-memory peak is not exposed to the page, so peak memory is
**not measured**.

## Licences

Documented per subject with primary sources. The exported graph inherits the
pretrained-weight terms.

- **Demucs code:** MIT,
  <https://github.com/facebookresearch/demucs/blob/main/LICENSE>.
- **htdemucs weights:** the README says "Demucs is released under the MIT
  license", but **no separate weight licence or model card was found**.
  Whether MIT covers binary weights is unstated - **blocking** uncertainty.
- **htdemucs training data:** MUSDB HQ plus 800 extra songs. MUSDB18-HQ is
  "for educational purposes only" and non-commercial; components include
  MedleyDB (CC BY-NC-SA 4.0) and The Easton Ellises (CC BY-NC-SA 3.0). Primary
  sources: <https://zenodo.org/records/3338373> and
  <https://sigsep.github.io/datasets/musdb.html>. The provenance of the 800
  extra songs is undocumented - **blocking** for commercial use.

Fallback candidates (licence evidence gathered; not pursued because the export
was resolved, so no model was run):

- **Open-Unmix** (UMX): code MIT,
  <https://github.com/sigsep/open-unmix-pytorch/blob/master/LICENSE>. Primary
  README (<https://github.com/sigsep/open-unmix-pytorch>) states the `umxl`
  weights are **CC BY-NC-SA 4.0, non-commercial**, and `umxhq`/`umx` were
  trained on MUSDB18 - same blocking training-data issue.
- **Spleeter:** code MIT,
  <https://github.com/deezer/spleeter/blob/master/LICENSE>. The README only
  says "the code ... is MIT-licensed" and does not state weight terms; the
  models were trained on MUSDB and other data - **weight licence unstated**,
  same blocking pattern.

Conclusion: code terms are clear for all three, but **no candidate has clearly
redistributable, commercially usable weights and training data**. Legal review
is required before any of them is integrated.

## Limitations

- One 3 s synthetic clip; separation quality is not benchmarked, only parity.
- Single WASM thread; 24 s for a 3 s clip is not representative of a full song
  or of user hardware. No warm-up or repeats; timings are indicative.
- Browser peak WASM memory is not exposed and was not measured.
- WebGPU was not measured at all.
- The ONNX graph is 171 MB (weights dominate); delivery cost in a static web
  app is unaddressed.
- `do_constant_folding=False` keeps the DFT bases as runtime `Cos`/`Sin`; a
  different folding choice trades graph size against constants.
- Weight redistribution and commercial training-data terms remain unresolved.

## Adoption recommendation

**Investigate further; do not adopt yet.** The export blocker is *resolved*, not
an architectural dead end: the real model exports, preserves parity and runs in
browser WASM. The remaining blockers are licensing and cost, not convertibility.

Exact next experiment and cost:

1. **Licence review** (human/legal, not an agent): whether htdemucs weights may
   be redistributed and whether MUSDB-derived training data permits commercial
   use. This gates everything else.
2. **Performance/size experiment** (one bounded task): compare float16 or
   quantized weights and a smaller STFT basis, re-measuring browser latency and
   parity on a longer licensed clip; target is a several-fold reduction in the
   24 s WASM time and 171 MB size before any product work.
3. Only then, benchmark separation quality (SDR/SI-SDR, residual drums,
   non-drum damage) on a licensed dataset.
