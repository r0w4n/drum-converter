# Implementation: chunked separation/transcription in a Web Worker

- **Status:** implemented and partially measured. Chunked overlap-add, chunked
  ADTOF inference, the worker protocol and the page-side worker lifecycle are in
  the demo and covered by Node tests. The real ONNX models and a multi-minute
  licensed clip were **not available in this environment**, so end-to-end time,
  WASM memory and real-model parity are not measured here.
- **Owner / issue:** [r0w4n/drum-converter#94](https://github.com/r0w4n/drum-converter/issues/94)
- **Date:** 2026-12-15
- **Related decision:** [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)
  (D6 chunking/worker, budgets B2/B3b), [`ADR-0001-dataset-strategy.md`](../decisions/ADR-0001-dataset-strategy.md)
  (licensed audio). **No model is adopted by this record.**
- **Code:** [`demo/drum-converter-browser/`](../../../demo/drum-converter-browser/)

## Hypothesis

Full-song Float64 spectrograms, not the model graph, dominate the demo's browser
memory. If separation is run on overlapping fixed-length chunks and stitched
with overlap-add, then the STFT/Wiener/iSTFT working set is bounded by the chunk,
while the stitched waveform matches the unchunked DSP in the region where both
chunks have valid context. Moving the pipeline into a worker should also keep
the page responsive and make cancellation a worker termination.

This is falsifiable: a seam outside valid context, a chunk tensor of the wrong
shape, a stitched waveform that diverges from the unchunked output, or a worker
message that cannot be cancelled/validated would falsify it.

## Baseline

Recorded from the merged end-to-end demo record, not re-run for the model path:

| Baseline | Value | Source |
| --- | --- | --- |
| 30 s end-to-end page | 5.69 s, 440.5 MiB JS heap, 184.8 MiB WASM | [`2026-12-15-drum-converter-browser-end-to-end-demo.md`](2026-12-15-drum-converter-browser-end-to-end-demo.md) |
| 30 s DSP-only probe | 2330.5 ms median, 449.4 MiB JS heap | same |
| ADR-0003 B2 memory | ≤ 1 GiB desktop / ≤ 512 MiB mobile | [`ADR-0003`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) |
| ADR-0003 B3b separation time | ≤ 30 s per minute of audio (RTF ≤ 0.5) | same |

The demo has no whole-song baseline: the unchunked path is expected to exceed
practical browser memory for multi-minute input, which is the motivation.

## Change

- `src/chunking.js` adds `planChunks`, `seamWeights`, `overlapAdd` and
  `processChunked`. The last chunk is pinned to the signal end, so its overlap
  can be larger than requested.
- `src/separation.js` adds `separateDrumsChunked`. Default chunk is 30 s,
  overlap 2 s, aligned to the 1024-sample hop. The seam crossfade is confined to
  `[chunk start + n_fft/2, previous end - n_fft/2]`, so both neighbours have
  valid STFT context. The full separated waveform and drumless buffer are still
  materialised.
- `src/adtof/inference.js` adds `runInferenceChunked`: 3000-frame chunks with
  100-frame overlap, class count inferred from the first output, activations
  overlap-added and normalised.
- `src/worker-protocol.js` defines versioned `run`, `cancel`, `progress`,
  `partial`, `result`, `error` and `cancelled` messages. `src/job-runner.js`
  owns the page-side lifecycle: it validates and dispatches messages to
  callbacks and terminates the worker on result, error, cancelled or cancel.
  `src/pipeline-worker.js` imports `onnxruntime-web` itself, loads both local
  models, posts a drumless WAV partial after separation, and posts MIDI plus
  onset metadata at the end. `src/app.js` decodes on the page, transfers
  stereo/mono buffers to the worker, renders progress/partials, and delegates
  worker handling to the job runner.
- `test/dsp-browser.html` gained `?chunked=1&chunk=<s>&overlap=<s>` so the DSP
  path can be measured on long synthetic input without models.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Signal | Deterministic synthetic stereo signal from `test/dsp-browser.html` | In-repo generator, 44.1 kHz, LCG seed 1234 | Self-generated, no third-party audio | Development only |
| Separation model | `model/drums-core.onnx` | **not present in this environment**; weights are gitignored and not committed | Open-Unmix `umxhq` is MIT-distributed but trained on non-commercial MUSDB18-HQ | n/a |
| Transcription model | `model/adtof.onnx` | **not present in this environment**; weights are gitignored and not committed | CC BY-NC-SA 4.0 | n/a |
| Runtime | `onnxruntime-web` | 1.23.2 (installed) | MIT | n/a |

No weights or audio are committed. The model-dependent rows are absent rather
than substituted, so no real-model number in this record is inferred.

## Parameters

- Separation chunk 30 s, overlap 2 s (defaults); parity probe used 10 s chunks
  with 2 s overlap on a 30 s signal, `fadePad = 2048`.
- DSP: `n_fft=4096`, `hop=1024`, periodic Hann, `wiener_win_len=300`,
  `niter=0`, one target, no residual.
- ADTOF chunk 3000 frames, overlap 100 frames, 84 bands, 100 fps.
- DSP long-run probe: 10 s chunks, 2 s overlap, stub magnitude model
  (`magnitude * 0.4`), 60 s and 180 s synthetic stereo.
- One WASM thread; no COOP/COEP, so threaded WASM is not used.

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM.
- Node 24.22.3; headless Chromium 158.0.0.0 via `puppeteer-core` 24.34.0.
- `onnxruntime-web` 1.23.2 installed, but no exported ONNX weights present.
## Exact commands

```bash
cd demo/drum-converter-browser
npm install
node --test test/*.test.mjs
CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs --allow-missing-models
# DSP-only long runs, headless Chromium:
#   test/dsp-browser.html?seconds=60&chunked=1&chunk=10&overlap=2
#   test/dsp-browser.html?seconds=180&chunked=1&chunk=10&overlap=2
```

## Reproducibility

- Seeds: LCG seed 1234 for the synthetic signal; no randomness in the DSP.
- Runs: the 30 s parity probe ran once; the browser long runs report two timed
  runs after a warm-up. The 60 s and 180 s probes each ran once.
- Raw artifacts: browser results were printed to the terminal and are not
  committed; the JSON report from the partial smoke is reproducible with
  `--json-out`.
- Known nondeterminism: wall-clock time varies with CI load. Heap is
  `performance.memory.usedJSHeapSize`, a sampled used-heap figure, not a peak.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Node unit tests | `node --test test/*.test.mjs` | 27 passed | **47 passed, 0 failed** | +20 |
| Chunked separation parity, drums, 30 s | Stub frame-local model vs unchunked | n/a | **SI-SDR 155.81 dB**, max abs error **8.98e-9** | n/a |
| Chunked separation parity, drumless, 30 s | Same | n/a | **SI-SDR 155.81 dB**, max abs error **8.98e-9** | n/a |
| Chunks in the 30 s parity probe | 10 s / 2 s overlap | n/a | 4 | n/a |
| 30 s DSP-only probe (this runner) | Unchunked, stub model | 2330.5 ms / 449.4 MiB | **1825.2 ms median, 480.4 MiB heap** | runner variance; memory same order |
| 60 s DSP-only, chunked | 10 s / 2 s, stub model | n/a | **4.13 / 4.29 s**, 8 chunks, **362.7 MiB heap** | n/a |
| 180 s DSP-only, chunked | 10 s / 2 s, stub model | n/a | **12.69 / 12.86 s**, 23 chunks, **566.4 MiB heap** | n/a |
| Memory vs duration | Heap at 60 s vs 180 s | n/a | **+203.7 MiB over +120 s (≈1.7 MiB/s)** | grows, does not plateau |
| Worker protocol | Progress/cancel/error/partial message constructors and validation | n/a | Unit tests pass | n/a |
| Worker lifecycle | Fake worker: progress -> partial -> result, cancel posts cancel and terminates, error/`onerror` surfaced, stale/version-mismatched messages ignored | n/a | **6 integration tests pass** (`test/job-runner.test.mjs`) | n/a |
| Chunked cancellation | Fake session: per-chunk progress, abort between chunks rejects with `AbortError` and stops further progress | n/a | **Test passes** (`test/separation.test.mjs`) | n/a |
| Model-present browser smoke | Full page | n/a | **not run (weights absent)** | unverified |
| Model-free browser smoke | Page load, missing-model error, DSP probe | n/a | **passed**, no page errors | n/a |
| Real-model chunked parity | SI-SDR / max abs per stem | n/a | **not measured** | unverified |
| Worker WASM memory | Observable `WebAssembly.Memory` | 184.8 MiB (30 s) | **not measured (no model)** | unverified |

The parity tolerance used by the test is SI-SDR ≥ 120 dB and max absolute error
≤ 1e-6 for the frame-local stub. That is a check of the overlap-add maths, not a
claim about Open-Unmix: its bidirectional LSTM sees truncated context per chunk,
so real-model parity will be lower and must be measured before any product
adoption.

## Regressions

None observed in what ran: all 47 unit tests pass, the model-free browser smoke
passes, and the page loads without page errors. The full end-to-end page and the
real-model parity gate were **not** run because the ONNX weights are absent, so
they are unverified, not passed. Drumless WAV and MIDI encoders are unchanged and
their structural tests still pass.

## Results

- The stitched 30 s waveform matches the unchunked DSP for the frame-local stub
  within float summation noise (155.81 dB SI-SDR, 8.98e-9 max abs error) for
  both the drums stem and `mixture - drums`.
- The 3-minute DSP-only run completed 23 chunks in 12.69-12.86 s with 566.4 MiB
  JS heap. The 1-minute run completed 8 chunks in 4.13-4.29 s with 362.7 MiB.
- Heap **grows with duration** instead of plateauing: roughly 1.7 MiB per second
  of audio between 60 s and 180 s. That is consistent with the retained
  full-length input, separated waveform and drumless buffer (about
  1.4 MiB/s for two stereo Float64 outputs alone), not with the spectrogram,
  which is now bounded by the chunk.
- The worker path is exercised end to end only up to the missing-model error:
  the page spawns the worker, the worker fetches the model URL, and the error
  is surfaced. The page-side lifecycle is now covered by fake-worker
  integration tests (progress sequence, cancel terminating the worker, error
  and `onerror` surfacing), but no test drives a live worker through a model
  run.
- ADR-0003 budget comparison for the real pipeline cannot be made: B2 (WASM
  memory) and B3b (separation time) need the ONNX session. The DSP-only run
  shows the spectrogram is no longer the unbounded term, but output buffers
  still are. The one-minute chunked DSP run is 4.2 s of processing for 60 s of
  audio (RTF ≈ 0.07) with the stub model; that is not a separation-time claim.

## Acceptance criteria status

| Criterion | Status | Evidence |
| --- | --- | --- |
| Chunked separation matches unchunked within a documented tolerance on 30 s, per stem | **Partially met**: stub measured, real model blocked | Stub: SI-SDR 155.81 dB, max abs 8.98e-9 (gate >= 120 dB / <= 1e-6). Real Open-Unmix parity needs the exported `drums-core.onnx`, absent here; its LSTM context is truncated per chunk so parity will be lower. |
| Worker handles progress, cancellation and errors; page stays responsive | **Met at the protocol/lifecycle level** | `test/worker-protocol.test.mjs`, `test/job-runner.test.mjs` (fake worker: progress sequence, cancel posts cancel and terminates, error/`onerror` surfaced) and `test/separation.test.mjs` (fake session: abort between chunks rejects). The page runs the pipeline off the main thread; a synchronous WASM call is not interruptible mid-call. |
| Drumless WAV and MIDI exports remain valid | **Met** | Existing WAV/MIDI structural tests pass; the chunked drumless WAV test passes; export code is unchanged. |
| Multi-minute run reports total time, JS heap, WASM memory and whether memory plateaus | **Partially met**: DSP stub only | 60 s and 180 s synthetic DSP runs (362.7 / 566.4 MiB heap, grows ~1.7 MiB/s). No licensed clip and no real-model run, so WASM memory and per-stage real-model times are not measured. |
| Results compared with the 30 s run and ADR-0003 budgets | **Blocked** | The 30 s baseline and B2/B3b budgets are tabulated above, but B2 (WASM memory) and B3b (separation RTF) need the ONNX session. The stub RTF ~0.07 is not a separation-time claim. |
| Tests cover chunking parity, worker protocol and exports | **Met for the available assets** | 47 Node tests; parity is stub-only. A real-model parity test needs the weights. |
| No weights or audio committed; only allowed paths change; CI passes | **Met** | No weights/audio added; changes are under `demo/drum-converter-browser/` and this record. Repository CI validates the checkout only, so the Node test run is recorded from an exact-head local run, not from CI. |

## Limitations

- No exported ONNX weights and no licensed multi-minute clip were available, so
  there is no real-model long-run measurement, no WASM memory figure and no
  end-to-end parity table.
- The parity probe uses a frame-local stub. It proves the seam/overlap-add
  maths, not LSTM-context parity.
- The long-run probes measure the DSP path only (stub mask). Heap is sampled
  used heap, not peak, and the 60 s/180 s runs are single runs.
- Chunking bounds the spectrogram but not the output waveform, drumless buffer
  or the input samples. Memory therefore still grows linearly with song length.
- Single-thread WASM only; threaded WASM needs COOP/COEP. WebGPU is not used.
- The worker is recreated per run, so model load is repeated; model caching in a
  persistent worker is not implemented.
- The page still reports no velocity (fixed 100) and uses simplified peak
  picking, unchanged by this work.

## Adoption recommendation

Keep the demo as a prototype and do not adopt a model. The chunked overlap-add
and worker split are a real improvement over the unchunked full-song path, but
they are not yet memory-bounded end to end. The next step is to stream: encode
the drumless WAV chunk by chunk, accumulate the drums mono signal incrementally
for ADTOF, and release each chunk's buffers, so heap plateaus instead of growing
with output length. Then re-run parity with the real Open-Unmix core on a
licensed multi-minute clip and record WASM memory, per-stage time and whether
heap plateaus before comparing against ADR-0003 B2/B3b.
