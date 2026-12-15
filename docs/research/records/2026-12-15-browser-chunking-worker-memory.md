# Implementation: chunked separation/transcription in a Web Worker

- **Status:** implemented and partially measured. Chunked overlap-add, chunked
  ADTOF inference, the worker protocol and the page-side worker lifecycle are in
  the demo and covered by Node tests. The Open-Unmix drums core was exported
  locally for this revision and the real-model 30 s parity and 30 s/180 s memory
  scaling are now measured (`tools/model_probe.mjs`). Chunked overlap-add now
  folds each chunk into a preallocated accumulator and releases it, and the
  page exposes the drumless download as soon as a partial result arrives. The
  ADTOF weights and a multi-minute **licensed** clip were still **not
  available** in this environment, so the full worker/ADTOF end-to-end run and
  a licensed long run remain unmeasured.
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
  can be larger than requested. `createOverlapAccumulator` computes the seam
  weights from the plan once, folds each chunk into one preallocated output and
  keeps no reference to the chunk; `processChunked` uses it instead of
  retaining a chunks array and building a duplicate full-size copy.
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
  worker handling to the job runner. On a partial result the page reveals the
  results area and the drumless WAV download immediately (stale download links
  are cleared at the start of a run), so the partial export remains usable after
  a later error or cancellation.
- `test/dsp-browser.html` gained `?chunked=1&chunk=<s>&overlap=<s>` so the DSP
  path can be measured on long synthetic input without models.
- `test/model-probe.html` and `tools/model_probe.mjs` add a real-model probe:
  `--mode parity` compares chunked and unchunked 30 s separation per stem and
  enforces the documented tolerance; `--mode memory --seconds <n>` samples JS
  heap and observable WASM memory after every chunk.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Signal | Deterministic synthetic stereo signal from `test/dsp-browser.html` | In-repo generator, 44.1 kHz, LCG seed 1234 | Self-generated, no third-party audio | Development only |
| Separation model | `model/drums-core.onnx` | **exported locally for this revision** from `umxhq` drums core, 35,638,364 B; weights are gitignored and not committed | Open-Unmix `umxhq` is MIT-distributed but trained on non-commercial MUSDB18-HQ | n/a |
| Transcription model | `model/adtof.onnx` | **not present in this environment**; weights are gitignored and not committed | CC BY-NC-SA 4.0 | n/a |
| Runtime | `onnxruntime-web` | 1.23.2 (installed) | MIT | n/a |

No weights or audio are committed. The Open-Unmix weights were used only from
the gitignored `model/` directory for this probe; the ADTOF row is absent rather
than substituted, so no ADTOF number in this record is inferred.

## Parameters

- Separation chunk 30 s, overlap 2 s (defaults); parity probe used 10 s chunks
  with 2 s overlap on a 30 s signal, `fadePad = 2048`.
- DSP: `n_fft=4096`, `hop=1024`, periodic Hann, `wiener_win_len=300`,
  `niter=0`, one target, no residual.
- ADTOF chunk 3000 frames, overlap 100 frames, 84 bands, 100 fps.
- DSP long-run probe: 10 s chunks, 2 s overlap, stub magnitude model
  (`magnitude * 0.4`), 60 s and 180 s synthetic stereo.
- Real-model probe: 10 s chunks, 2 s overlap, Open-Unmix drums core, 30 s and
  180 s synthetic stereo; parity also reported at the 30 s single-chunk default.
- One WASM thread; no COOP/COEP, so threaded WASM is not used.

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM.
- Node 24.22.3; headless Chromium 158.0.0.0 via `puppeteer-core` 24.34.0.
- `onnxruntime-web` 1.23.2 installed. The Open-Unmix drums core was exported
  locally for this revision (Python 3.14, torch 2.15.0+cpu, openunmix 1.3.0);
  `model/adtof.onnx` is still absent.

## Exact commands

```bash
cd demo/drum-converter-browser
npm install
node --test test/*.test.mjs
CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs --allow-missing-models
# Real-model 30 s parity and memory scaling (needs model/drums-core.onnx):
CHROME_PATH=/usr/bin/chromium node tools/model_probe.mjs --mode parity
CHROME_PATH=/usr/bin/chromium node tools/model_probe.mjs --mode memory --seconds 30
CHROME_PATH=/usr/bin/chromium node tools/model_probe.mjs --mode memory --seconds 180
# DSP-only long runs, headless Chromium:
#   test/dsp-browser.html?seconds=60&chunked=1&chunk=10&overlap=2
#   test/dsp-browser.html?seconds=180&chunked=1&chunk=10&overlap=2
# Worker end-to-end on an existing clip (needs both models; the clip is not committed):
#   CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs --audio /path/to/clip.wav
```

## Reproducibility

- Seeds: LCG seed 1234 for the synthetic signal; no randomness in the DSP.
- Runs: the 30 s parity probe ran once; the browser long runs report two timed
  runs after a warm-up. The 60 s and 180 s DSP probes each ran once. The
  real-model parity and 30 s/180 s memory probes ran once each and are
  reproducible with `tools/model_probe.mjs`.
- Raw artifacts: browser results were printed to the terminal and are not
  committed; the JSON report from the partial smoke is reproducible with
  `--json-out`.
- Known nondeterminism: wall-clock time varies with CI load. Heap is
  `performance.memory.usedJSHeapSize`, a sampled used-heap figure, not a peak.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Node unit tests | `node --test test/*.test.mjs` | 27 passed | **48 passed, 0 failed** | +21 |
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
| Chunk retention | `--expose-gc` child process: 64 chunks of 512 KiB through `processChunked`, WeakRefs plus heap delta | n/a | **≤ 1 of 64 chunks alive; retained heap < 16 MiB** (`test/memory.test.mjs`) | does not grow with chunk count |
| Partial-result usability | Page reveals results and drumless download on the partial message; MIDI links stay absent until the final result | n/a | Implemented in `src/app.js`; no DOM-level automated test | n/a |
| Model-present browser smoke | Full page (needs both models) | n/a | **not run (ADTOF weights absent)** | unverified |
| Model-free browser smoke | Page load, missing-model error, DSP probe | n/a | **passed**, no page errors | n/a |
| Real-model chunked parity, drums, 30 s | `model_probe.mjs --mode parity`, 10 s chunks / 2 s overlap (4 chunks) | n/a | **SI-SDR 40.20 dB**, max abs error **1.40e-2** | within gate |
| Real-model chunked parity, drumless, 30 s | Same | n/a | **SI-SDR 50.28 dB**, max abs error **1.40e-2** | within gate |
| Real-model single-chunk parity, 30 s | 30 s chunk (1 chunk) vs unchunked | n/a | **SI-SDR 156.79 / 168.13 dB**, max abs **0** | identical path |
| Real-model 30 s separation | Chunked, 4 chunks, page thread | n/a | **4.05 s wall**; DSP 2.54 s, model 1.36 s | RTF 0.135 |
| Real-model 180 s separation | Chunked, 23 chunks, page thread | n/a | **23.47 s wall**; DSP 14.71 s, model 7.85 s | RTF 0.130 (7.8 s/min) |
| Real-model WASM memory, 30 s / 180 s | Observable `WebAssembly.Memory` high-water mark | 184.8 MiB (30 s end-to-end) | **128.25 MiB at both 30 s and 180 s** | **plateaus** |
| Real-model JS heap, 30 s / 180 s | Peak sampled `usedJSHeapSize` during the run | 440.5 MiB (30 s end-to-end) | **433.6 MiB / 603.9 MiB peak** | grows ≈1.1 MiB/s |
| Worker WASM memory | Observable memory inside the app worker | 184.8 MiB (30 s) | **not measured separately**; the probe runs on the page thread with the same single-thread ORT session | partially verified |

Two tolerances are documented. The stub test uses SI-SDR ≥ 120 dB and max
absolute error ≤ 1e-6 because a frame-local model differs only by float
summation order. The real-model gate in `tools/model_probe.mjs` is
**SI-SDR ≥ 30 dB and max absolute error ≤ 0.02** for multi-chunk separation:
30 dB is a transparent reconstruction and 0.02 is about -34 dBFS. Open-Unmix's
bidirectional LSTM sees truncated context at each chunk boundary, so it cannot
match the stub gate. Measured at 10 s chunks / 2 s overlap on 30 s: drums
40.20 dB / 1.40e-2 and drumless 50.28 dB / 1.40e-2, both inside the gate. With
the 30 s default the 30 s input is a single chunk and the output is identical
(max abs 0), which is why the probe also reports the multi-chunk configuration.

## Regressions

None observed in what ran: all Node unit tests pass, the model-free browser smoke
passes, the real-model parity probe passes its documented tolerance, and the page
loads without page errors. The full end-to-end page was **not** run because the
ADTOF weights are absent, so the ADTOF/worker end-to-end path is unverified, not
passed. Drumless WAV and MIDI encoders are unchanged and their structural tests
still pass.

## Results

- The stitched 30 s waveform matches the unchunked DSP for the frame-local stub
  within float summation noise (155.81 dB SI-SDR, 8.98e-9 max abs error) for
  both the drums stem and `mixture - drums`.
- With the real Open-Unmix drums core, 4 chunks (10 s / 2 s overlap) give
  drums SI-SDR 40.20 dB / max abs 1.40e-2 and drumless 50.28 dB / 1.40e-2,
  inside the documented 30 dB / 0.02 gate. The single-chunk path is identical
  to the unchunked path.
- The 3-minute DSP-only run completed 23 chunks in 12.69-12.86 s with 566.4 MiB
  JS heap. The 1-minute run completed 8 chunks in 4.13-4.29 s with 362.7 MiB.
- The real-model 3-minute run completed 23 chunks in 23.47 s (DSP 14.71 s,
  model 7.85 s) with a **128.25 MiB WASM high-water mark, identical to the 30 s
  run**, and a 603.9 MiB peak JS heap. Separation real-time factor is 0.130
  (7.8 s per minute of audio) against the ADR-0003 B3b target of 30 s/min.
- Observable WASM memory **plateaus**: it is 134,479,872 B (128.25 MiB) after
  every chunk at both 30 s and 180 s. It is within B2 on desktop (≤ 1 GiB) and
  mobile (≤ 512 MiB) for this model, though mobile is unvalidated hardware.
- Heap **grows with duration** instead of plateauing: peak rises from 433.6 MiB
  at 30 s to 603.9 MiB at 180 s, about 1.1 MiB per second of audio. That is
  consistent with the retained full-length input, separated waveform and
  drumless buffer (about 1.4 MiB/s for two stereo Float64 outputs alone), not
  with the spectrogram, which is now bounded by the chunk.
- The worker path is exercised end to end only up to the missing-model error:
  the page spawns the worker, the worker fetches the model URL, and the error
  is surfaced. The page-side lifecycle is covered by fake-worker integration
  tests (progress sequence, cancel terminating the worker, error and `onerror`
  surfacing), but no test drives a live worker through a model run.
- ADR-0003 budget comparison, real model: **B2 WASM memory met** (128.25 MiB
  observed vs ≤ 1 GiB desktop / ≤ 512 MiB mobile); **B3b separation time met**
  (7.8 s/min vs ≤ 30 s/min) on this CPU-only CI runner for separation alone.
  The JS heap is not a B2 figure and still grows with output length. The probe
  does not cover ADTOF or the worker thread, so the full-pipeline budgets remain
  unvalidated.

## Acceptance criteria status

| Criterion | Status | Evidence |
| --- | --- | --- |
| Chunked separation matches unchunked within a documented tolerance on 30 s, per stem | **Met for the Open-Unmix drums core** | Real model, 10 s chunks / 2 s overlap: drums 40.20 dB / 1.40e-2, drumless 50.28 dB / 1.40e-2 against the documented 30 dB / 0.02 gate (`tools/model_probe.mjs`). Stub: 155.81 dB / 8.98e-9 against 120 dB / 1e-6. Single 30 s chunk is identical. |
| Worker handles progress, cancellation and errors; page stays responsive | **Met at the protocol/lifecycle level** | `test/worker-protocol.test.mjs`, `test/job-runner.test.mjs` (fake worker: progress sequence, cancel posts cancel and terminates, error/`onerror` surfaced) and `test/separation.test.mjs` (fake session: abort between chunks rejects). The page runs the pipeline off the main thread; a synchronous WASM call is not interruptible mid-call. |
| Drumless WAV and MIDI exports remain valid | **Met** | Existing WAV/MIDI structural tests pass; the chunked drumless WAV test passes; export code is unchanged. |
| Multi-minute run reports total time, JS heap, WASM memory and whether memory plateaus | **Partially met: real model on synthetic audio; licensed clip missing** | 180 s real-model run: 23.47 s, DSP 14.71 s, model 7.85 s, 603.9 MiB peak heap, 128.25 MiB WASM (plateaus), RTF 0.130. The signal is synthetic, not a licensed clip, and the probe runs on the page thread rather than the app worker. `browser_smoke.mjs --audio <clip>` can drive an existing clip through the worker once both models are present, but the ADTOF weights and a licensed multi-minute clip are both absent from this environment, so the worker end-to-end licensed run remains **unverified**. |
| Results compared with the 30 s run and ADR-0003 budgets | **Met for separation; full pipeline unvalidated** | B2 WASM: 128.25 MiB vs ≤ 1 GiB desktop / ≤ 512 MiB mobile, met. B3b: 7.8 s/min vs ≤ 30 s/min, met for separation on this runner. Heap grows ~1.1 MiB/s. ADTOF and worker-thread budgets are not measured. |
| Tests cover chunking parity, worker protocol and exports | **Met** | Node tests cover the stub parity, worker protocol/lifecycle and exports; `tools/model_probe.mjs` adds a real-model parity gate with a documented tolerance. |
| No weights or audio committed; only allowed paths change; CI passes | **Met** | No weights/audio added (the exported model stayed in gitignored `model/` and was removed after the probe); changes are under `demo/drum-converter-browser/` and this record. Repository CI validates the checkout only, so the Node test run is recorded from an exact-head local run, not from CI. |

## Limitations

- No licensed multi-minute clip was available, so the long run uses the
  deterministic synthetic stereo signal, which is self-generated and is **not**
  a licensed music substitute. The ADTOF weights are also absent, so the full
  page and the worker thread were not driven through a model run. This
  checkout contains no MDB Drums or BabySlakh audio, the runner caches held
  none, and there is no `model/` directory (both ONNX weights are gitignored and
  absent). Reproducing the run therefore needs external model and audio
  downloads that this bounded central environment did not provide; no licensed
  alternative was available. The requested worker
  end-to-end run on a licensed clip stays outstanding and is not claimed as
  measured. `tools/browser_smoke.mjs --audio <clip>` uploads an existing clip
  for that run once both models exist.
- The real-model parity probe runs on the page thread; it uses the same
  single-thread ORT session as the worker but does not measure worker-specific
  memory. WASM memory is an observable high-water mark, not a true peak.
- The parity gate is 30 dB SI-SDR / 0.02 max abs for multi-chunk separation.
  It is met at 10 s chunks with 2 s overlap; a smaller overlap or a different
  model could fail it, and the LSTM context truncation is still a real cost.
- The long-run probe measures separation only (DSP + Open-Unmix), not ADTOF.
  Heap is sampled used heap, not peak, and the 30 s/180 s runs are single runs.
- Chunking bounds the spectrogram but not the output waveform, drumless buffer
  or the input samples. Memory therefore still grows linearly with song length.
- Single-thread WASM only; threaded WASM needs COOP/COEP. WebGPU is not used.
- The worker is recreated per run, so model load is repeated; model caching in a
  persistent worker is not implemented.
- The page still reports no velocity (fixed 100) and uses simplified peak
  picking, unchanged by this work.

## Adoption recommendation

Keep the demo as a prototype and do not adopt a model. The chunked overlap-add
and worker split are a real improvement over the unchunked full-song path, and
the real-model probe now shows the WASM working set plateaus at 128.25 MiB while
separation stays within B3b. They are not yet memory-bounded end to end because
the JS heap still grows with output length. The next step is to stream: encode
the drumless WAV chunk by chunk, accumulate the drums mono signal incrementally
for ADTOF, and release each chunk's buffers, so heap plateaus instead of growing
with output length. Then re-run the probe on a licensed multi-minute clip inside
the worker with both models and re-check B2/B3b for the full pipeline.
