# Experiment: reducing the browser cost of the exported htdemucs ONNX graph

- **Status:** complete (bounded result: threading helps, precision reduction does not preserve parity)
- **Owner / issue:** r0w4n/drum-converter issue #29 (follow-up to #19)
- **Date:** 2026-12-14
- **Related decision:** none yet

## Hypothesis

The 171 MB / 24 s single-thread WASM cost measured in
[`2026-12-13-demucs-onnx-export-rewrite.md`](2026-12-13-demucs-onnx-export-rewrite.md)
is reducible by standard means - threaded WASM, lower-precision weights, or a
smaller/folded graph - while keeping parity against PyTorch. This is falsifiable:
a variant that does not load, does not speed up, or loses parity falsifies it for
that variant.

## Baseline

Re-measured, not trusted from the old record. The unchanged rewritten graph
(`fp32`, 171,377,772 bytes) on one WASM thread in headless Chromium:

- load 3.20 s, inference 19.01 s (real clock) for the 3 s clip;
- overall SNR 58.24 dB vs PyTorch, max abs error 3.00e-3;
- per-stem SNR: drums 62.06, bass 56.75, other 44.30, vocals 33.42 dB;
- overall SI-SDR 58.35 dB, per-stem SI-SDR: drums 62.07, bass 57.78,
  other 44.30, vocals 33.42 dB (SI-SDR measured in the 2026-12-14 rerun, see
  [Metrics](#metrics)).

These reproduce the issue #19 record (58.24 dB overall and the same per-stem
values), so the old numbers are confirmed on this runner. The first baseline run
did not expose WASM memory, so it was re-run on the final instrumented page
(which also observes `WebAssembly.Memory` construction): 2.98 s load, 18.79 s
inference, identical 58.24 dB parity, and WASM memory 1.19 GB after load /
2.71 GB after run. Timing moved within run-to-run variance; parity did not change.

## Changes (one variable at a time)

| Variant | Change | File size |
| --- | --- | --- |
| `fp32` | none (baseline) | 171,377,772 B |
| `fp32` 4 threads | `ort.env.wasm.numThreads=4`, COOP/COEP headers | same graph |
| `fp16` | float16 weights, float32 I/O | 87,180,758 B |
| `fp16b` | float16 weights, `ScatterND` kept fp32 | 87,183,414 B |
| `int8` | dynamic int8 weight quantisation | 59,867,296 B |
| `int4` | dynamic 4-bit weight quantisation | not built |
| folded | `do_constant_folding=True` | byte-identical to baseline |

The "smaller STFT basis" idea was rejected analytically: `htdemucs` is trained
with `n_fft=4096`, and the encoder convolutions consume 2049 frequency bins.
Changing the basis changes the feature dimension the weights expect, so it is a
different architecture requiring retraining, not a cost-reduction variant.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Signal | Synthetic mixture (`make_test_signal.py`, seed 1234) | 3.0 s, 44.1 kHz, stereo | Self-generated, no third-party audio | Development only |
| Model | `htdemucs` (Demucs 4.0.1) | weights SHA-256 `8726e21a...faa8b4`, 84,141,911 B | Code MIT; weights terms unstated | Pretrained, not retrained |
| Graph | rewritten htdemucs ONNX (opset 18, dynamo) | external-data weight sidecar inlined per variant | Derived weights | Not committed |

No real recordings were used, so there is no train/validation/held-out split and
no recording-leakage risk. All ONNX models, audio and `node_modules` stay in
`RUNNER_TEMP` and are never committed.

## Parameters

- Signal: 44,100 Hz, stereo, 3.0 s (132,300 samples), 120 BPM, seed 1234.
- Model: `htdemucs`, `use_train_segment=True`, `n_fft=4096`, `hop_length=1024`, Hann window.
- Export: dynamo/`torch.export`, opset 18, `do_constant_folding=False` unless noted.
- Browser: `onnxruntime-web` 1.23.2, WASM backend, `--disable-gpu`, headless Chromium.
- Threads: 1 (default) and 4 (only with COOP/COEP so `SharedArrayBuffer` exists).

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM (not user hardware).
- Chromium 158.0.8127.0, headless; Node 24.22.3; `puppeteer-core` 24.34.0.
- Python 3.14.4, `demucs==4.0.1`, `torch==2.15.0+cpu`, `torchaudio==2.11.1+cpu`,
  `onnx==1.23.2`, `onnxruntime==1.32.0`, `onnxscript==0.7.2`, `numpy==2.5.5`,
  `soundfile==0.14.0`.
- Exact commands: `research/demucs/README.md`.

## Reproducibility

- Seeds: 1234 for the signal; `torch.manual_seed(0)` before model loading.
- Runs: the original sweep used one browser run per variant. The 2026-12-14 rerun
  used three browser runs per loading variant (`fp32` 1 thread, `fp32` 4 threads,
  `fp16b` 1 thread), so timing uncertainty is reported as mean ± sample standard
  deviation over three runs. Parity values are deterministic and reproduce exactly
  across runs and repeats.
- Raw artifacts: `research/demucs/logs/2026-12-14-cost-reduction-summary.json`
  (measured fields only, including the repeat runs). Models, audio and
  `node_modules` remain in `RUNNER_TEMP` and are not committed; the repeat runs can
  be reproduced with the commands in `research/demucs/README.md`.
- Known nondeterminism: WASM/CPU wall times vary per runner; WASM float32 rounding
  differs from CPU PyTorch kernels.

## Metrics

Browser, real clock, 3 s input. "WASM mem" is `WebAssembly.Memory.buffer.byteLength`,
captured by observing `WebAssembly.Memory` construction and `WebAssembly.instantiate*`
imports/exports. Parity is reported as SNR (scale-sensitive), SI-SDR (scale-invariant
SDR after projecting the estimate onto the reference) and maximum absolute error.
SI-SDR is measured for every browser-loading variant in the 2026-12-14 rerun with the
updated harness (`page_demucs.html` emits `si_sdr_db`/`overall_si_sdr_db`);
`fp16` and `int8` never create a session, so they have no output to score.

| Variant | Loads | Load | Inference | Overall SNR | Overall SI-SDR | Max abs err | WASM mem after run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fp32, 1 thread | yes | 3.20 s | 19.01 s | 58.24 dB | 58.35 dB | 3.00e-3 | 2.71 GB (memory re-measure) |
| fp32, 4 threads | yes | 3.14 s | **10.06 s** | 58.24 dB | 58.35 dB | 3.00e-3 | 2.70 GB |
| fp16, 1 thread | **no** | - | - | - | - | - | - |
| fp16b, 1 thread | yes | 2.25 s | 22.32 s | **3.35 dB** | **3.11 dB** | 0.569 | 3.24 GB |
| int8, 1 thread | **no** | - | - | - | - | - | - |
| int4 | not built | - | - | - | - | - | - |
| folded | byte-identical graph, not re-run | - | - | - | - | - | - |

Repeated timings (three headless-Chromium runs per loading variant, same runner and
input; parity identical in every repeat; mean ± sample standard deviation, range in
brackets):

| Variant | Load (s) | Inference (s) | Overall SI-SDR |
| --- | --- | --- | --- |
| fp32, 1 thread | 3.02 ± 0.16 [2.87-3.19] | 19.41 ± 0.83 [18.80-20.36] | 58.35 dB |
| fp32, 4 threads | 3.11 ± 0.01 [3.09-3.12] | **9.98 ± 0.07 [9.93-10.06]** | 58.35 dB |
| fp16b, 1 thread | 2.29 ± 0.02 [2.28-2.31] | 22.06 ± 0.02 [22.04-22.08] | 3.11 dB |

The 1.9x threading speedup is larger than the observed spread (9.98 s vs 19.41 s
mean; the single-thread range 18.80-20.36 s does not overlap the threaded range).

CPU pre-check (onnxruntime CPUExecutionProvider, same input/reference):

| Variant | Loads | Overall SNR | Overall SI-SDR | Max abs err | Note |
| --- | --- | --- | --- | --- | --- |
| fp32 | yes | 75.29 dB | 75.30 dB | 4.59e-4 | - |
| fp16 | **no** | - | - | - | child process SIGSEGV on MLFloat16 `ScatterND` |
| fp16b | yes | 3.36 dB | 3.11 dB | 0.569 | parity lost |
| int8 | yes | **0.32 dB** | -2.71 dB | 0.553 | parity lost |
| int4 | not built | - | - | - | quantizer rejects 4-bit Conv packing |

Per-stem browser SI-SDR for fp16b: drums 2.52, bass 25.64, other -11.79,
vocals -11.42 dB (per-stem SNR: drums 2.76, bass 25.32, other -8.14, vocals -9.88 dB).

## Regressions

- Threading does not change parity (identical 58.24 dB) and roughly halves time,
  but its WASM memory peak (2.70 GB) is a deployment concern.
- fp16 is both **larger in runtime cost** (22.32 s vs 19.01 s) and **broken in
  parity** (3.35 dB); it is a regression on every axis except file size.
- int8 shrinks the file to 59.9 MB but destroys parity (0.32 dB on CPU) and does
  not load in the browser at all.

## Results

### 1. Threaded WASM (positive, with a hosting constraint)

With COOP/COEP headers (`crossOriginIsolated=true`, `SharedArrayBuffer` present)
and `numThreads=4`, inference drops from 19.01 s to 10.06 s (about 1.9x) at
identical parity. This is the only reduction that worked. **Deployability:** threaded
WASM requires cross-origin isolation, which a static host such as GitHub Pages
cannot provide without COOP/COEP response headers; the single-thread path remains
the deployment-realistic fallback. The peak WASM memory (2.70 GB) is also high for
a browser tab.

### 2. float16 (negative)

The plain fp16 graph aborts session creation in both CPU ONNX Runtime (SIGSEGV,
MLFloat16 `ScatterND` with reduction add) and the browser (numeric ORT abort
`186442728`). Keeping `ScatterND` in fp32 lets it load, but parity collapses to
3.35 dB overall (other/vocals stems are worse than the reference) and it runs
*slower* than fp32. fp16 is not usable without per-layer mixed-precision
sensitivity work, which is out of scope here.

### 3. int8 / int4 (negative)

Dynamic int8 shrinks the file to 59.9 MB but loses parity on CPU (0.32 dB) and the
browser WASM backend has no `ConvInteger` kernel, so the session cannot be created.
int4 is rejected by the quantizer (`must be 8-bit before packing as 4-bit`).

### 4. Graph-size reductions (negative / no-op)

`do_constant_folding=True` produced a graph byte-identical to the baseline
(same SHA-256), because the DFT bases are runtime `Cos`/`Sin` that the exporter
does not fold. A smaller STFT basis is not parity-preserving (see Changes).

### 5. WebGPU (unvalidated)

`navigator.gpu` is present, but running the model on the WebGPU backend under
headless Chromium with SwiftShader/Vulkan flags never returns a result: the probe
is still waiting for the page when the harness/protocol timeout fires
(`Runtime.callFunctionOn timed out`), and the run is killed at 280 s (exit 124).
This was rerun once on the final harness with the exact same command
(`MODEL=model-fp32.onnx BACKEND=webgpu node run_demucs.mjs`) and reproduced
identically, so it is not retried again. **No adapter-backed session actually
ran**, so WebGPU remains unvalidated. GPU support is not inferred from
`navigator.gpu` presence. The specification explicitly allows WebGPU to remain
unvalidated on this CPU-only runner.

## Limitations

- One 3 s synthetic clip; only parity is measured, not separation quality.
- The original sweep had a single timing per variant; the rerun adds three repeats
  per loading variant (mean ± sd above). Three repeats give a spread estimate, not a
  confidence interval, and the runner is a shared CI machine.
- WASM peak memory is captured at coarse checkpoints (after load/run), not a true peak.
  The baseline figure comes from a re-run whose page also observes
  `WebAssembly.Memory` construction, because single-thread ORT does not expose its
  memory through the instantiate imports/exports instrumented in the first run.
- fp16 was only tried as a whole-graph cast plus one blocked-op variant; a careful
  mixed-precision recipe was not explored.
- int8 used default dynamic quantisation only; QDQ/static calibration was not tried.
- WebGPU could not be validated on this CPU-only runner.
- The original runs recorded SNR only, because the raw models and tensors were
  discarded before SI-SDR could be computed. The 2026-12-14 rerun rebuilt the pinned
  environment, re-exported the graph and repeated every browser-loading variant with
  the updated harness, so per-stem and overall SI-SDR are now measured (above and in
  the summary JSON). `fp16` and `int8` never load and therefore have no SI-SDR; their
  CPU pre-check values are from the CPU session that did load (`int8`) or are absent
  (`fp16`).
- Weight redistribution and commercial training-data terms (issue #19) remain
  unresolved and gate any adoption.

## Adoption recommendation

**Needs a different approach for size; threading is the only measured win.**
Precision reduction (fp16/int8/int4) does not preserve parity in this model with
standard tooling, and constant folding is a no-op. Threaded WASM gives ~1.9x but
needs COOP/COEP hosting and peaks near 2.7 GB of WASM memory, so it is not by
itself enough for whole-song use.

Exact next experiment:

1. **Memory/latency characterisation of the threaded path** on a longer licensed
   clip, with repeats and a real WASM peak, to see whether 2.7 GB scales with input
   length or is fixed by the graph.
2. **Selective mixed precision**: keep attention/STFT/`ScatterND` paths in fp32 and
   cast only large MatMul/Conv weights, validating per-stem parity after each group
   rather than casting the whole graph.
3. **Static QDQ int8 with calibration** on the drum-relevant ops only, if the WASM
   `ConvInteger` gap can be avoided.
4. Only then revisit licensing (issue #19) before any product work.
