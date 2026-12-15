# Implementation: chunked separation/transcription in a Web Worker

- **Status:** implemented and measured on a licensed multi-minute clip.
  Chunked overlap-add, chunked ADTOF inference, the worker protocol and the
  page-side worker lifecycle are in the demo and covered by Node tests. Both
  ONNX cores (Open-Unmix drums core and ADTOF) were exported locally for this
  revision and the real worker path (separation, ADTOF, WAV/MIDI export) ran end
  to end on MDB Drums `MusicDelta_Disco` (124.78 s, CC BY-NC-SA 4.0): **22.56 s
  total, 184.8 MiB WASM linear memory**. A 33.49 s MDB track reports the same
  184.8 MiB WASM high-water mark, so WASM memory plateaus between 33 s and
  125 s. The worker JS heap is not separately observable, and the longest MDB
  track is 124.78 s, so the 180 s point is a shorter clip than requested.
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
- `tools/browser_smoke.mjs` now waits for the final `End-to-end` timing (or an
  error) instead of mere results visibility. The partial drumless result reveals
  the results area before the MIDI links exist, which previously let the smoke
  read placeholder HTML; the fix is what makes the full worker run on an
  existing clip reliably assertable.
- `test/model-probe.html` and `tools/model_probe.mjs` add a real-model probe:
  `--mode parity` compares chunked and unchunked 30 s separation per stem and
  enforces the documented tolerance; `--mode memory --seconds <n>` samples JS
  heap and observable WASM memory after every chunk.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Signal | Deterministic synthetic stereo signal from `test/dsp-browser.html` | In-repo generator, 44.1 kHz, LCG seed 1234 | Self-generated, no third-party audio | Development only |
| Licensed clip | MDB Drums `MusicDelta_Disco` full mix | `MDBDrums` commit `b29e2d6`, 124.78 s, 44.1 kHz stereo; archive SHA-256 `e797b2c8…`; used from a cache outside the checkout | CC BY-NC-SA 4.0 (ADR-0001 non-commercial use) | Single track, not the MIREX test split |
| Short comparison clip | MDB Drums `MusicDelta_Shadows` full mix | Same archive, 33.49 s, 44.1 kHz stereo | CC BY-NC-SA 4.0 | Single track |
| Separation model | `model/drums-core.onnx` | **exported locally for this revision** from `umxhq` drums core, 35,638,364 B; weights are gitignored and not committed | Open-Unmix `umxhq` is MIT-distributed but trained on non-commercial MUSDB18-HQ | n/a |
| Transcription model | `model/adtof.onnx` | **exported locally for this revision** from the pinned `Frame_RNN_adtofAll_0` checkpoint, 1,817,467 B, 87 nodes, opset 17; weights are gitignored and not committed | CC BY-NC-SA 4.0 | n/a |
| Runtime | `onnxruntime-web` | 1.23.2 (installed) | MIT | n/a |

No weights or audio are committed. The models were used only from the
gitignored `model/` directory and the MDB audio only from an external cache for
these runs.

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
- Licensed worker run: demo defaults (30 s separation chunk / 2 s overlap, 3000
  ADTOF frames / 100 frame overlap), both exported models, MDB
  `MusicDelta_Disco` (124.78 s) and `MusicDelta_Shadows` (33.49 s) full mixes
  driven through `tools/browser_smoke.mjs --audio`.
- One WASM thread; no COOP/COEP, so threaded WASM is not used.

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM.
- Node 24.22.3; headless Chromium 158.0.0.0 via `puppeteer-core` 24.34.0.
- `onnxruntime-web` 1.23.2 installed. Both cores were exported locally for this
  revision: the Open-Unmix drums core (Python 3.14, torch 2.15.0+cpu,
  openunmix 1.3.0) and ADTOF (pinned TensorFlow 2.22.0 / tf2onnx 1.17.0 from
  `research/adtof/bootstrap_env.sh`).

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
# Worker end-to-end on a licensed clip (needs both models; the clip is not committed):
#   CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs \
#     --audio <MDB root>/MDB\ Drums/audio/full_mix/MusicDelta_Disco_MIX.wav \
#     --json-out /tmp/mdb-disco-smoke.json
```

The licensed run's data and weights were prepared outside the checkout:
`python3 research/assets/assets.py fetch mdb-drums-archive --acknowledge-licence
--from-local <MDBDrums archive>` (cache pinned by SHA-256), extraction with
`tar xzf`, the Open-Unmix export from `research/separation-strategy/README.md`,
and the ADTOF export from `demo/adtof-browser/README.md` after
`research/adtof/bootstrap_env.sh`.

## Reproducibility

- Seeds: LCG seed 1234 for the synthetic signal; no randomness in the DSP.
- Runs: the 30 s parity probe ran once; the browser long runs report two timed
  runs after a warm-up. The 60 s and 180 s DSP probes each ran once. The
  real-model parity and 30 s/180 s memory probes ran once each and are
  reproducible with `tools/model_probe.mjs`. The licensed worker runs on
  124.78 s and 33.49 s MDB tracks ran once each through
  `tools/browser_smoke.mjs --audio`.
- Raw artifacts: browser results were printed to the terminal and are not
  committed; the JSON reports are reproducible with `--json-out` (the licensed
  run used `/tmp/mdb-disco-smoke.json` and `/tmp/mdb-shadows-smoke.json`).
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
| Model-present browser smoke | Full page through the worker (needs both models) | n/a | **passed** on MDB `MusicDelta_Shadows` (33.49 s) and `MusicDelta_Disco` (124.78 s); no page errors; WAV `RIFF/WAVE` and both MIDI `MThd` valid | n/a |
| Model-free browser smoke | Page load, missing-model error, DSP probe | n/a | **passed**, no page errors | n/a |
| Real-model chunked parity, drums, 30 s | `model_probe.mjs --mode parity`, 10 s chunks / 2 s overlap (4 chunks) | n/a | **SI-SDR 40.20 dB**, max abs error **1.40e-2** | within gate |
| Real-model chunked parity, drumless, 30 s | Same | n/a | **SI-SDR 50.28 dB**, max abs error **1.40e-2** | within gate |
| Real-model single-chunk parity, 30 s | 30 s chunk (1 chunk) vs unchunked | n/a | **SI-SDR 156.79 / 168.13 dB**, max abs **0** | identical path |
| Real-model 30 s separation | Chunked, 4 chunks, page thread | n/a | **4.05 s wall**; DSP 2.54 s, model 1.36 s | RTF 0.135 |
| Real-model 180 s separation | Chunked, 23 chunks, page thread | n/a | **23.47 s wall**; DSP 14.71 s, model 7.85 s | RTF 0.130 (7.8 s/min) |
| Real-model WASM memory, 30 s / 180 s | Observable `WebAssembly.Memory` high-water mark | 184.8 MiB (30 s end-to-end) | **128.25 MiB at both 30 s and 180 s** | **plateaus** |
| Real-model JS heap, 30 s / 180 s | Peak sampled `usedJSHeapSize` during the run | 440.5 MiB (30 s end-to-end) | **433.6 MiB / 603.9 MiB peak** | grows ≈1.1 MiB/s |
| Licensed worker end-to-end, 124.78 s | MDB `MusicDelta_Disco`, both models, 30 s / 2 s separation chunks, WAV + MIDI export | 30 s end-to-end 5.69 s / 440.5 MiB heap / 184.8 MiB WASM | **22.56 s total**; separation 10.76 s, ADTOF 10.65 s, decode 0.19 s, model load 0.75 s, exports 0.21 s; **184.8 MiB WASM**, 22.9 MiB page heap | RTF 0.181; 5 chunks |
| Licensed worker end-to-end, 33.49 s | MDB `MusicDelta_Shadows`, same path | same | **7.05 s total**; separation 3.06 s, ADTOF 3.11 s; **184.8 MiB WASM**, 19.0 MiB page heap | RTF 0.211; 2 chunks |
| Worker WASM memory vs duration | Observable `WebAssembly.Memory` high-water mark inside the app worker | 184.8 MiB (30 s end-to-end) | **184.8 MiB at 33.49 s and 124.78 s** | **plateaus** |
| ADR-0003 B2, licensed worker run | Observable memory vs ≤ 1 GiB desktop / ≤ 512 MiB mobile | n/a | **184.8 MiB WASM + 22.9 MiB page heap** | within budget for observable memory; worker JS heap not observable |
| ADR-0003 B3b, licensed worker run | Time per minute of audio vs ≤ 30 s/min (RTF ≤ 0.5) | n/a | **separation 5.17 s/min, ADTOF 5.12 s/min, total 10.85 s/min** | within budget |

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

None observed: all 48 Node tests pass, the model-free browser smoke passes,
the real-model parity probe passes its documented tolerance, and the full page
through the worker completed on both MDB tracks with no page errors and valid
WAV/MIDI exports. The first licensed smoke attempt did expose a test race: the
results area is revealed on the partial drumless result, so the smoke read the
DOM before the final MIDI result and saw placeholder HTML. `browser_smoke.mjs`
now waits for the final `End-to-end` timing (or an error) instead; the re-run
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
- Licensed worker run (MDB `MusicDelta_Disco`, 124.78 s, 5 chunks): **22.56 s
  end to end** (decode 0.19 s, model load 0.75 s, separation 10.76 s, ADTOF
  10.65 s, exports 0.21 s), no page errors, drumless WAV and both MIDI files
  structurally valid. The 33.49 s track took 7.05 s (separation 3.06 s, ADTOF
  3.11 s).
- Observable WASM memory in the app worker is **184.8 MiB on both the 33.49 s
  and 124.78 s tracks**, identical to the recorded 30 s end-to-end figure, so it
  plateaus rather than growing with duration. Page JS heap is 19.0 MiB at
  33.49 s and 22.9 MiB at 124.78 s (about 0.04 MiB/s), because the pipeline
  runs in the worker. The worker's own JS heap is not exposed by the report, so
  total memory is a lower bound.
- ADR-0003 budget comparison, full worker pipeline on the licensed clip:
  **B2 met for observable memory** (184.8 MiB WASM + 22.9 MiB page heap vs
  ≤ 1 GiB desktop / ≤ 512 MiB mobile; worker JS heap unobservable) and **B3b
  met** (separation 5.17 s/min, ADTOF 5.12 s/min, total 10.85 s/min vs
  ≤ 30 s/min) on this CPU-only CI runner. Mobile hardware remains unvalidated.
- The worker path is now exercised end to end through both models. The
  page-side lifecycle is also covered by fake-worker integration tests
  (progress sequence, cancel terminating the worker, error and `onerror`
  surfacing).

## Acceptance criteria status

| Criterion | Status | Evidence |
| --- | --- | --- |
| Chunked separation matches unchunked within a documented tolerance on 30 s, per stem | **Met for the Open-Unmix drums core** | Real model, 10 s chunks / 2 s overlap: drums 40.20 dB / 1.40e-2, drumless 50.28 dB / 1.40e-2 against the documented 30 dB / 0.02 gate (`tools/model_probe.mjs`). Stub: 155.81 dB / 8.98e-9 against 120 dB / 1e-6. Single 30 s chunk is identical. |
| Worker handles progress, cancellation and errors; page stays responsive | **Met at the protocol/lifecycle level** | `test/worker-protocol.test.mjs`, `test/job-runner.test.mjs` (fake worker: progress sequence, cancel posts cancel and terminates, error/`onerror` surfaced) and `test/separation.test.mjs` (fake session: abort between chunks rejects). The page runs the pipeline off the main thread; a synchronous WASM call is not interruptible mid-call. |
| Drumless WAV and MIDI exports remain valid | **Met** | Existing WAV/MIDI structural tests pass; the chunked drumless WAV test passes; export code is unchanged. |
| Multi-minute run reports total time, JS heap, WASM memory and whether memory plateaus | **Met on a licensed MDB Drums track** | Worker end-to-end on MDB `MusicDelta_Disco` (124.78 s, CC BY-NC-SA 4.0): 22.56 s total, separation 10.76 s, ADTOF 10.65 s, 184.8 MiB WASM, 22.9 MiB page heap. A 33.49 s track gives the same 184.8 MiB WASM, so it plateaus. The longest MDB track is 124.78 s, not 180 s; the worker JS heap is not separately observable. |
| Results compared with the 30 s run and ADR-0003 budgets | **Met for observable memory and time** | WASM is 184.8 MiB, identical to the 30 s end-to-end figure, vs ≤ 1 GiB desktop / ≤ 512 MiB mobile. Total 10.85 s/min vs ≤ 30 s/min (separation 5.17, ADTOF 5.12). Page heap is 22.9 MiB at 124.78 s because work is in the worker; worker JS heap is unobservable, so total memory is a lower bound. |
| Tests cover chunking parity, worker protocol and exports | **Met** | Node tests cover the stub parity, worker protocol/lifecycle and exports; `tools/model_probe.mjs` adds a real-model parity gate with a documented tolerance. |
| No weights or audio committed; only allowed paths change; CI passes | **Met in the checkout** | Exported models stayed in gitignored `model/` and MDB audio in an external cache; no weights or audio are tracked. Changes are under `demo/drum-converter-browser/` and this record. Node tests pass locally (48); repository CI is left to PR CI. |

## Limitations

- The licensed clip is the longest MDB Drums track available, `MusicDelta_Disco`
  at 124.78 s, not the 180 s in the runbook; MDB has no longer track, and the
  run is a single track outside the MIREX test split rather than a quality
  benchmark. Both tracks ran once. WASM memory is an observable high-water
  mark, not a true peak, and the worker's own JS heap is not exposed by the
  report, so total memory is a lower bound. The MDB payload was obtained under
  its CC BY-NC-SA acknowledgement and kept outside the checkout; only
  non-commercial research use is permitted (ADR-0001).
- The real-model parity probe runs on the page thread; it uses the same
  single-thread ORT session as the worker but does not measure worker-specific
  memory. WASM memory is an observable high-water mark, not a true peak.
- The parity gate is 30 dB SI-SDR / 0.02 max abs for multi-chunk separation.
  It is met at 10 s chunks with 2 s overlap; a smaller overlap or a different
  model could fail it, and the LSTM context truncation is still a real cost.
- The earlier synthetic long-run probe measures separation only (DSP +
  Open-Unmix). The licensed worker run covers separation and ADTOF, but it is a
  single run per track, and heap is sampled used heap, not peak.
- Chunking bounds the spectrogram but not the output waveform, drumless buffer
  or the input samples. Those full-length buffers are still materialised, so
  the worker's total memory is not proven to plateau even though its observable
  WASM memory does.
- Single-thread WASM only; threaded WASM needs COOP/COEP. WebGPU is not used.
- The worker is recreated per run, so model load is repeated; model caching in a
  persistent worker is not implemented.
- The page still reports no velocity (fixed 100) and uses simplified peak
  picking, unchanged by this work.

## Adoption recommendation

Keep the demo as a prototype and do not adopt a model. The chunked overlap-add
and worker split are a real improvement over the unchunked full-song path. On
the licensed 124.78 s MDB track the full worker path took 22.56 s with
184.8 MiB WASM, the same WASM high-water mark as the 33.49 s track, so
observable WASM memory plateaus and B2 (observable) and B3b are met. Total
memory is not yet proven bounded: the worker still materialises the full input,
separated waveform and drumless buffer, and its JS heap is not observable. The
next step is to stream the drumless WAV export and consume the drums mono signal
incrementally, release each chunk's buffers, and expose worker heap in the
report; then repeat on a longer licensed clip and on mobile hardware.
