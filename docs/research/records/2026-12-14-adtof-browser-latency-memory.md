# Experiment: ADTOF browser latency and WASM memory scaling with a real clock

- **Status:** complete
- **Owner / issue:** [#41](https://github.com/r0w4n/drum-converter/issues/41)
- **Date:** 2026-12-14
- **Related decision:** none yet (ADTOF remains a candidate; licensing is still blocking)

## Hypothesis

With a real (non virtual-time) clock and `WebAssembly.Memory` instrumentation, the
exported ADTOF Frame_RNN ONNX model runs in headless Chromium WASM on
whole-song-length inputs (4 s, 30 s, 3 min), latency and memory grow roughly with
input length, and 4-thread WASM reduces latency when COOP/COEP isolation is
available. Browser latency should stay within a small factor of Python ONNX
Runtime CPU on the same inputs.

The latency/memory part is supported by the measurements below. The "small
factor" part is **not**: the browser is 4.3x-14.3x slower than Python ONNX Runtime
on the same CPU. The licensing blocker from the earlier ADTOF record is unchanged.

## Baseline

The unmodified reference is the same exported ADTOF model measured by Python
ONNX Runtime CPU on the same deterministic inputs (median of 3 repeats after one
warm-up). The prior record
[`2026-12-13-adtof-transcription-onnx-feasibility.md`](2026-12-13-adtof-transcription-onnx-feasibility.md)
established ONNX export parity but reported browser latency as **unmeasured**
because Chromium virtual time froze the clock, and did not measure memory.

## Change

Single measurement change: the browser harness now runs on the real clock (no
`--virtual-time-budget`), wraps `WebAssembly.Memory` and `WebAssembly.instantiate*`
so linear memory is observable, and measures four input lengths with warm-up and
three repeats. Model, deterministic input formula and parity reference are
unchanged. Thread count (1 vs 4 WASM threads) and input length are the two
variables compared; no model or threshold was changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | none (deterministic synthetic signal) | n/a | n/a | n/a |
| Separation model | none | n/a | n/a | n/a |
| Transcription model | ADTOF `Frame_RNN` / `adtofAll` / fold 0, exported to ONNX opset 17 (87 nodes) | ADTOF commit `b3968fb332f69b65ee07c089fc62f436503755db`; ONNX `sha256 3fe9cbcd5d7d6ac59b608600e241126ae61b1b4a1f53eb32c04ca5784056a05c`, 1,817,439 bytes | CC BY-NC-SA 4.0 (repository and weights) | pretrained, not re-split |

No dataset is used, so there is no development/validation/held-out split to leak.
No accuracy claim is made.

## Parameters

- Frame rate 100 fps; 84 log-frequency bins; mono input `(1, frames, 84, 1)`.
- Deterministic input: `float32(sin(0.01 * t + 0.1 * f) * 0.5)` for frame `t` and
  bin `f`, written as raw float32 `.bin` and read identically by Python and JS.
- Lengths: 400, 3,000, 18,000 frames (4 s, 30 s, 3 min) and a supplementary
  30,000 frames (5 min).
- Warm-up 1 run, 3 timed repeats, median reported; min/max reported too.
- WASM threads: 1 (plain static server) and 4 (COOP/COEP + SharedArrayBuffer).
- ORT Web 1.31.1, ORT Python 1.32.0; no thresholding or model change.
- Onset post-processing is a simplified per-class peak picker (documented
  thresholds, local maximum, 20 ms separation), **not** the madmom reference.
  Onset accuracy is not measured.

## Execution environment

- Code commit: base snapshot `867e4c4` for issue #41; ADTOF reference at
  `b3968fb332f69b65ee07c089fc62f436503755db`.
- OS / hardware: Ubuntu CI runner, 4 vCPU, 15 GiB RAM, CPU only, no GPU.
- Browser: Chromium 158.0.8127.0, headless, `--disable-gpu` for WASM runs.
- Runtime: WebAssembly (onnxruntime-web) and Python ONNX Runtime CPU.
- Dependencies: `research/adtof/requirements.lock.txt`; browser
  `onnxruntime-web@1.31.1` and `puppeteer-core@24.34.0` (temporary `node_modules`).
- Exact commands: `research/adtof/README.md`.

## Reproducibility

- Random seeds: none needed; the input is a deterministic formula.
- Runs and aggregation: 1 warm-up + 3 timed runs per length, median (min/max
  shown in the logs).
- Raw artifacts and logs: `research/adtof/logs/browser-summary.txt`; model,
  fixtures and full JSON results were kept outside the checkout.
- Steps for another agent: follow `research/adtof/README.md`, export the pinned
  model, run `prepare_fixture.py`, then `run_browser.mjs` for each scenario.
- Known nondeterminism: CPU scheduling and ONNX Runtime kernel selection affect
  timing. The 4-thread 3,000-frame run varied from 370.8 to 936.5 ms across three
  repeats; medians are therefore reported with their spread, not as tight bounds.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Browser inference latency, 4 s | median of 3 real-clock runs, 1 thread | n/a (unmeasured) | 148.0 ms | n/a |
| Browser inference latency, 4 s | same, 4 threads | n/a | 112.7 ms | 1.3x faster |
| Browser inference latency, 30 s | 1 thread | n/a | 701.3 ms | n/a |
| Browser inference latency, 30 s | 4 threads | n/a | 513.3 ms (370.8-936.5) | 1.4x faster |
| Browser inference latency, 3 min | 1 thread | n/a | 4,215.8 ms | n/a |
| Browser inference latency, 3 min | 4 threads | n/a | 2,317.7 ms | 1.8x faster |
| Browser inference latency, 5 min | 1 / 4 threads (supplementary) | n/a | 7,035.7 / 3,874.1 ms | 1.8x faster |
| Python ORT CPU latency | same inputs, median of 3 | 10.4 / 82.7 / 533.5 / 899.5 ms (4 s / 30 s / 3 min / 5 min) |  |  |
| Browser / Python ratio | 1 thread | 1.0x (same CPU) | 14.3x / 8.5x / 7.9x / 7.8x | browser is slower |
| Browser / Python ratio | 4 threads | 1.0x | 10.9x / 6.2x / 4.3x / 4.3x | browser is slower |
| Session load | onnxruntime-web session creation | n/a | 866 ms (1 thread), 1,073 ms (4 threads) | n/a |
| WASM memory after load | `WebAssembly.Memory.buffer.byteLength` | n/a | 16.0 MiB | n/a |
| WASM memory after 4 s | cumulative high-water | n/a | 23.1 MiB | +7.1 MiB over load |
| WASM memory after 30 s | cumulative high-water | n/a | 76.1 MiB | n/a |
| WASM memory after 3 min | cumulative high-water | n/a | 389.5 MiB | n/a |
| WASM memory after 5 min | cumulative high-water | n/a | 639.5 MiB | ~22 KiB/frame |
| Parity (max abs diff) | browser output vs Python ORT, same input | 0 | 1.25e-06 / 2.35e-06 / 6.29e-06 / 1.59e-05 | float32 noise |
| WebGPU | validated only if an adapter session runs | n/a | **unvalidated** | no completed session |
| Transcription accuracy | precision/recall/F1 | n/a | **not measured** (synthetic only) | n/a |

## Regressions

N/A: no product baseline exists yet, so no guard metric was regressed.

## Results

**Measured (this run):**

- Real-clock browser latency (median of 3, WASM, Chromium on 4 vCPU CI):
  - 1 thread: 148.0 ms (4 s), 701.3 ms (30 s), 4,215.8 ms (3 min), 7,035.7 ms (5 min).
  - 4 threads with COOP/COEP: 112.7 ms, 513.3 ms, 2,317.7 ms, 3,874.1 ms.
- Python ONNX Runtime CPU on identical inputs: 10.4 ms, 82.7 ms, 533.5 ms, 899.5 ms.
  The browser is 7.8x-14.3x slower single-threaded and 4.3x-10.9x slower with four
  threads. Fixed per-run overhead dominates the 4 s case.
- WASM linear memory: 16 MiB after load, 23.1 MiB after 4 s, 76.1 MiB after 30 s,
  389.5 MiB after 3 min, 639.5 MiB after 5 min (~22 KiB per frame).
- Browser output matches the Python reference for every length; max abs diff grows
  from 1.25e-06 to 1.59e-05 with sequence length, consistent with float32
  accumulation in the recurrent layers.
- 4-thread WASM only works with cross-origin isolation: with COOP/COEP the page
  reports `crossOriginIsolated: true` and `SharedArrayBuffer` present; without it
  threads stay at 1. Static hosting must therefore send those headers to deploy
  threaded WASM (a deployment constraint, not worked around here).
- WebGPU: `navigator.gpu` exists in this Chromium, but no adapter-backed session
  completed. Attempts on the CPU-only runner (SwiftShader/Vulkan flags) did not
  reach a result within bounded timeouts. **Explicitly unvalidated.**

**Not measured / inferred:**

- Onset/MIDI accuracy: the simplified in-browser peak picker produced countable
  events (for example 38 HH, 1 BD, 1 CY+RD at 3 min), but it is not the madmom
  reference and no ground truth exists. Post-processing quality is not measured.
- Feature extraction from real audio: the harness feeds precomputed 84-bin
  log-frequency features. Computing them in JS from an audio file is not measured.
- User hardware, mobile browsers and GPU performance: CI CPU only.
- The 5 min point is supplementary; the required 4 s / 30 s / 3 min points are
  measured with repeats.

## Limitations

- Synthetic input only: it exercises shape, timing, memory and numerical parity,
  not musical content or accuracy.
- Input is the model's feature representation, not raw audio; browser feature
  extraction is a separate, unmeasured step.
- WASM memory is a cumulative high-water mark in one session; linear memory does
  not shrink, so each row includes earlier lengths. It still shows the allocation
  needed for the largest input.
- CI CPU timings do not represent user hardware or mobile browsers, and the
  4-thread results have visible run-to-run variance. The harness requests four
  threads and records cross-origin isolation and `SharedArrayBuffer`, but it does
  not read ONNX Runtime's internal worker count, so actual thread usage is
  inferred from that environment and the observed 1.3x-1.8x speedup.
- WebGPU and the exact madmom post-processing were not validated.
- Licensing remains blocking: ADTOF code and weights are CC BY-NC-SA 4.0 and the
  training data has no stated licence. Technical viability does not change that.

## Adoption recommendation

**Technically browser-viable for typical song lengths; still reject for product
distribution on licensing grounds.** The model runs on-device with confirmed
numerical parity, processes a 5-minute input in ~3.9 s with 4 threads (or ~7 s
single-threaded) and needs ~640 MiB of WASM memory. Five minutes is the maximum
length actually measured; at ~22 KiB/frame, 10 minutes would need ~1.3 GiB, so
memory, not latency, is the next constraint.

Next experiments, in order:

1. Streaming or chunked inference (with overlap) to cap WASM memory for long songs.
2. JS feature extraction (FFT + log filterbank) from real audio, measured against
   the Python features used here.
3. Resolve licensing, then benchmark onset accuracy on a licensed dataset and
   validate WebGPU on hardware that has an adapter.
