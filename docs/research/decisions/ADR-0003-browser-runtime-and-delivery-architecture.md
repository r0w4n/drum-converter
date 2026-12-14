# ADR-0003: Browser runtime and delivery architecture for Drum Converter

- Status: proposed
- Date: 2026-12-14
- Issue: [r0w4n/drum-converter#63](https://github.com/r0w4n/drum-converter/issues/63)
- Supersedes / superseded by: none
- Approver: Project owner (required before this architecture is accepted)

> This record **proposes** a browser runtime and delivery architecture. It is not
> accepted, it adopts no model, and it changes no product code or UI. Its budgets
> are targets justified below, not measured guarantees. Where a current
> measurement cannot meet a target, the gap is shown rather than the target being
> relaxed.

## Context

Drum Converter is a standalone browser product: the user selects an audio file
and receives drumless audio plus MIDI with instrument identity, onset timing and
estimated velocity. The product constraints are fixed by [`AGENTS.md`](../../../AGENTS.md)
and the [research README](../README.md): all audio processing and inference run
**on-device in the browser**, there is **no audio upload, backend processing or
remote inference**, and hosting is **static**. Python is a research tool only.

The project now has browser measurements for two separation candidates (Demucs
`htdemucs`, Open-Unmix `umxhq`) and one transcription candidate (ADTOF
`Frame_RNN`), plus a benchmark browser harness. The evidence is uneven:

- **Demucs** is the most expensive: a 171 MB four-stem ONNX graph, ~19 s of
  single-thread WASM inference for a 3 s clip, and ~2.7 GB of WASM memory. It is
  also the best-scoring separator on the small material measured so far.
- **Open-Unmix** is far cheaper in the browser (35.6 MB drums core, 87.8 ms,
  134.5 MB) but scores worse on drums than Demucs.
- **ADTOF** is small (1.73 MiB) and scales predictably with input length
  (~1.4 s per minute of audio single-threaded, ~130 MiB per minute of WASM
  memory), but it has no velocity head and its licensing is blocking.
- **WebGPU has never completed an adapter-backed session** in this repository.
  `navigator.gpu` being present is not evidence of GPU support.
- Every browser number was measured in **headless Chromium on a CPU-only CI
  runner**. Firefox, Safari, mobile browsers and user hardware are unmeasured.

Separately, [`ADR-0001`](ADR-0001-noncommercial-distribution-policy.md)
establishes a free, non-commercial distribution policy and
[`ADR-0002`](ADR-0002-dataset-roles-and-split-policy.md) proposes dataset roles.
This ADR is about runtime and delivery; it does not resolve licensing or model
choice, and it is independent of the in-flight velocity baseline and browser
demo.

## Decision

The proposed architecture is summarised here and specified in the subsections
below. It becomes a decision only when the project owner approves it.

1. **Static, private delivery**: static assets only; audio never leaves the
   device; no backend or remote inference, ever.
2. **Worker inference**: ONNX Runtime Web runs in a dedicated Web Worker; the UI
   thread only decodes audio, renders, and exchanges transferable buffers.
3. **WASM as the supported execution provider**, with WebGPU as an experimental,
   explicitly gated provider. The attempted provider order is WebGPU → WASM
   *only when* an adapter session, parity check and bounded timeout all succeed;
   otherwise WASM.
4. **Single-thread WASM by default**; threaded WASM is a progressive enhancement
   that requires COOP/COEP cross-origin isolation.
5. **Content-addressed model delivery** with SHA-256 verification and Cache
   Storage caching.
6. **Chunked, overlap-add processing** for long songs, with an explicit memory
   cap and cancellation by worker termination.
7. **WAV drumless export and Standard MIDI File export**; compressed audio
   encoding is deferred.
8. **Chromium desktop is the only supportable baseline today**; Firefox, Safari
   and mobile are unsupported until measured, and WebGPU is off by default.

### What this ADR does not decide

- It does **not** adopt Demucs, Open-Unmix, ADTOF or any other model.
- It does **not** fix a chunk size, thread cap or exact ORT version; those are
  implementation parameters to be pinned after the experiments in
  [Open measurements](#open-measurements).
- It does **not** claim WebGPU or cross-browser support.
- It does **not** resolve model or training-data licensing.

## Evidence

All numbers below are browser measurements unless a row says otherwise. The
environment is the Central AI Workflow CI runner (Linux x86_64, 4 vCPU, 15 GiB
RAM, CPU only) with headless Chromium 158.0.8127.0 and `onnxruntime-web`; timings
are single runs or medians of three repeats as the source record states. They are
**not user-hardware results**. "WASM mem" is
`WebAssembly.Memory.buffer.byteLength` captured at checkpoints, not a true peak.

### Evidence table

| Model / variant | Size | Load | Inference | WASM memory | Threads | Parity | Source record |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Demucs `htdemucs`, fp32, 4 stems | 171,377,772 B | 3.02 ± 0.16 s | 19.41 ± 0.83 s (3 s input) | 2.71 GB | 1 | 58.24 dB SNR / 58.35 dB SI-SDR | [cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md) |
| Demucs `htdemucs`, fp32, 4 stems | same graph | 3.11 ± 0.01 s | **9.98 ± 0.07 s** (3 s input) | 2.70 GB | 4 (COOP/COEP) | identical | [cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md) |
| Demucs `htdemucs`, fp16 weights + fp32 `ScatterND` | 87,183,414 B | 2.29 ± 0.02 s | 22.06 ± 0.02 s | 3.24 GB | 1 | **3.35 dB SNR / 3.11 dB SI-SDR (fails)** | [cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md) |
| Demucs `htdemucs`, fp16 | 87,180,758 B | **does not load** | - | - | 1 | - | [cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md) |
| Demucs `htdemucs`, int8 | 59,867,296 B | **does not load** | - | - | 1 | - | [cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md) |
| Demucs `htdemucs`, WebGPU | 171 MB graph | - | **no completed session** (killed at 280 s) | - | - | **unvalidated** | [cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md) |
| Demucs `htdemucs`, first browser run | 171,390,202 B | 4.07 s | 24.05 s | not measured (JS heap 13.45 MB) | 1 | 58.24 dB SNR | [export rewrite](../records/2026-12-13-demucs-onnx-export-rewrite.md) |
| Open-Unmix `umxhq`, drums core model | 35,637,614 B | 914.4 ± 17.9 ms | **87.8 ± 0.4 ms** (3 s input) | **134.5 MB** | 1 | 129.36 dB SNR / 126.17 dB SI-SDR | [separation alternatives](../records/2026-12-14-separation-alternatives-browser-viability.md) |
| Open-Unmix `umxhq`, four targets | ~142.6 MB (inferred: 4 × 35.6 MB) | not measured as a bundle | not measured as a bundle | not measured | - | - | [separation alternatives](../records/2026-12-14-separation-alternatives-browser-viability.md) |
| ADTOF `Frame_RNN`, 4 s input | 1,817,439 B | 866 ms session | 148.0 ms | 23.1 MiB | 1 | max abs 1.25e-06 | [ADTOF latency/memory](../records/2026-12-14-adtof-browser-latency-memory.md) |
| ADTOF, 30 s input | same | - | 701.3 ms | 76.1 MiB | 1 | 2.35e-06 | [ADTOF latency/memory](../records/2026-12-14-adtof-browser-latency-memory.md) |
| ADTOF, 3 min input | same | - | 4,215.8 ms | 389.5 MiB | 1 | 6.29e-06 | [ADTOF latency/memory](../records/2026-12-14-adtof-browser-latency-memory.md) |
| ADTOF, 5 min input | same | - | 7,035.7 ms | 639.5 MiB | 1 | 1.59e-05 | [ADTOF latency/memory](../records/2026-12-14-adtof-browser-latency-memory.md) |
| ADTOF, 4 s input | same | 1,073 ms session | 112.7 ms | - | 4 | same | [ADTOF latency/memory](../records/2026-12-14-adtof-browser-latency-memory.md) |
| ADTOF, 30 s input | same | - | 513.3 ms | - | 4 | same | [ADTOF latency/memory](../records/2026-12-14-adtof-browser-latency-memory.md) |
| ADTOF, 3 min input | same | - | 2,317.7 ms | - | 4 | same | [ADTOF latency/memory](../records/2026-12-14-adtof-browser-latency-memory.md) |
| ADTOF, 5 min input | same | - | 3,874.1 ms | - | 4 | same | [ADTOF latency/memory](../records/2026-12-14-adtof-browser-latency-memory.md) |
| ADTOF, WASM after load | - | - | - | 16.0 MiB | - | - | [ADTOF latency/memory](../records/2026-12-14-adtof-browser-latency-memory.md) |
| Reference self-test, tiny `Relu(x+1)` | - | 585.8-840.8 ms | 9.6-16.4 ms | - | 1 | max abs 0.0 | [benchmark framework](../records/2026-12-13-drum-benchmark-framework.md) |
| Demucs probe, tiny `Linear+ReLU` | - | 803.1 ms | 10.8 ms | - | 1 | max abs 0 | [Demucs feasibility](../records/2026-12-13-demucs-onnx-browser-feasibility.md) |

Threading summary: 4 threads gave 1.9x for Demucs (19.41 → 9.98 s), 1.3x-1.8x for
ADTOF depending on length, and required COOP/COEP cross-origin isolation in every
case.

### Quality context (not a runtime budget)

These values compare models, not runtime, and no model is adopted:

| Metric (same 3 s synthetic clip) | Demucs `htdemucs` | Open-Unmix `umxhq` | Source |
| --- | --- | --- | --- |
| Drums SI-SDR | 19.08 dB | 12.06 dB | [Demucs feasibility](../records/2026-12-13-demucs-onnx-browser-feasibility.md), [separation alternatives](../records/2026-12-14-separation-alternatives-browser-viability.md) |
| Drumless SI-SDR | 14.62 dB | 7.46 dB | same |
| Residual drums | -48.44 dB | -28.83 dB | same |
| Drums SI-SDR, mean of 3 MDB tracks | -10.58 dB | -12.22 dB | [separation alternatives](../records/2026-12-14-separation-alternatives-browser-viability.md) |

Demucs is better on drums but far more expensive; Open-Unmix is cheaper but
weaker. That trade-off is unresolved and is one reason this ADR adopts no model.

### Measured vs inferred

- **Measured**: every row of the evidence table, on the CI runner named above.
- **Inferred (labelled)**: the four-target Open-Unmix size (4 × a measured
  single-target file); per-minute extrapolations in the budget table; the
  effect of Demucs's internal 7.8 s training segment on per-minute cost.
- **Unmeasured**: WebGPU, Firefox, Safari, mobile, warm-cache load, true WASM
  peak, long-song separation, JavaScript feature extraction, export/encoding.

## Performance budgets

Each budget is a **target** with its basis stated. "Best measured" is the
strongest recorded evidence. A measured value over budget is a **gap**, not a
reason to change the budget. These targets are product limits proposed here and
require owner approval.

| ID | Budget | Target | Basis | Best measured | Status |
| --- | --- | --- | --- | --- | --- |
| B1 | Initial model download for a first result (all models needed) | **≤ 50 MB** | Product target: keep the first run usable on a constrained mobile connection and a small cache footprint. Not measured as a user experience. | ADTOF 1.73 MiB + Open-Unmix drums core 35.6 MB ≈ 37.5 MB | **Met** for that pair; **gap** for Demucs 171.4 MB and four-target Open-Unmix ~142.6 MB (inferred) |
| B2 | WASM memory per tab | **≤ 1 GiB desktop; ≤ 512 MiB mobile** | Product target: leave headroom for decoded audio, output buffers, UI and other tabs. A chosen cap pending real-device measurement. | Open-Unmix 134.5 MB; ADTOF 389.5 MiB at 3 min, 639.5 MiB at 5 min; Demucs 2.70-2.71 GB | **Met** by Open-Unmix and ADTOF at 3 min; **gap** for ADTOF at 5 min on mobile and for Demucs on both; mobile **unvalidated** |
| B3a | Transcription time per minute of audio | **≤ 2 s/min single-thread; ≤ 1 s/min with 4 threads** (desktop) | Derivation: a 5 min song in ≤ 10 s / ≤ 5 s keeps the interaction responsive. ADTOF measured ~1.4 s/min and ~0.77 s/min. | 1.40 s/min (1 thread), 0.77 s/min (4 threads) | **Met** on CI desktop; excludes JS feature extraction; mobile **unvalidated** |
| B3b | Separation time per minute of audio | **≤ 30 s/min** (real-time factor ≤ 0.5, desktop) | Product target: a 5 min song finishes in ≤ 2.5 min with progress. | Demucs 19.01 s for a 3 s input: 380 s/min naive, or ~146 s/min if normalised by the 7.8 s internal segment (inferred); 4 threads halve it. Open-Unmix drums core is 1.76 s/min but excludes STFT/Wiener/iSTFT. | **Gap** for Demucs (77-380 s/min depending on threading and how the 7.8 s segment is accounted; ≥ 2.6x over target even in the best case); full-pipeline separation **unvalidated** |
| B4a | Cold load: session creation after download | **≤ 5 s** desktop | Product target for perceived startup; measured session creates are all below it. | ADTOF 0.866 s; Open-Unmix 0.914 s; Demucs 3.02-3.20 s | **Met**; network download time is separate and not measured |
| B4b | Warm load: session creation from cache | **≤ 1.5 s** desktop | Product target for a repeat visit. Not separately measured; the recorded "load" values come from a local static server. | Same values as B4a | **Met** except Demucs (3.0 s, **gap**); warm-cache path **unvalidated** |
| B5 | Browser parity for the same model | **≥ 40 dB overall SNR** or max abs error within float32 noise | Reuses the 40 dB parity gate from the Demucs browser record. | Demucs 58.24 dB; Open-Unmix 129.36 dB; ADTOF max abs 1.59e-05 at 5 min | **Met** on Chromium |
| B6 | Mobile operation | B2 mobile and ≤ 2x B3 desktop | Product target: mobile hardware is slower and more memory-constrained. | **none** | **Unvalidated** |

Notes on the gaps:

- Demucs's 2.7 GB is more than twice the desktop cap and five times the mobile
  cap, and its inference is at least an order of magnitude over the separation
  budget. Precision reduction did not fix this (fp16 lost parity; int8 did not
  load).
- ADTOF's memory is linear at ~22 KiB/frame (~130 MiB/min), so a 10 min song would
  need ~1.3 GiB (inferred from the measured 5 min point). Chunking is required to
  meet B2 for long songs.
- No measurement exists on a phone or tablet, so B6 cannot be claimed.

## Architecture

### D1. Static hosting and privacy

- Ship only static HTML, JS, WASM and model files. No API calls that carry audio,
  no server-side inference, no telemetry of audio.
- Audio decoding, inference, export and playback all happen in the page/worker.
- Optional network use is limited to fetching model files from the same static
  origin (or a pinned CDN) and is disclosed to the user.
- If threaded WASM is offered, the host must send `Cross-Origin-Opener-Policy:
  same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. The records show
  GitHub Pages cannot provide these headers, so single-thread is the
  deployment-realistic default.

### D2. Web Worker inference and message protocol

One inference worker owns the ONNX Runtime session. The UI thread never runs a
model. The protocol (proposed; exact field names to be pinned in implementation):

| Message | Direction | Payload |
| --- | --- | --- |
| `load` | UI → worker | `modelId`, URL or buffer, expected SHA-256, provider preference, thread cap |
| `ready` | worker → UI | `modelId`, actual `backend` (`wasm`/`webgpu`), actual `threads`, load timings |
| `run` | UI → worker | `jobId`, decoded PCM channels as transferable `Float32Array`s, sample rate, options |
| `progress` | worker → UI | `jobId`, stage (`separate`/`transcribe`/`export`), fraction, elapsed |
| `result` | worker → UI | `jobId`, drumless PCM (transferable), MIDI bytes, events, timings, peak memory if observable |
| `error` | worker → UI | `jobId`, code, message, whether a fallback was tried |
| `cancel` | UI → worker | `jobId` |
| `dispose` | UI → worker | Release the session and buffers |

Rules: use transferables to avoid copying large buffers; never send an
`AudioBuffer`; one heavy job at a time; the UI shows progress and a cancel
button. Because a single synchronous ONNX run cannot be interrupted from inside,
`cancel` is best-effort between chunks and **worker termination is the hard
cancel**.

### D3. Execution providers and honest capability detection

Proposed order: **WebGPU → WASM**, but only behind a gate:

1. `navigator.gpu` exists **and** `requestAdapter()` returns an adapter.
2. A bounded-timeout smoke-test session is created on the actual model (or a
   small graph).
3. One parity check against the WASM/reference output passes (B5).
4. If any step fails, is null, or times out, fall back to WASM and tell the user.

This is deliberately conservative because the evidence shows `navigator.gpu`
present while no adapter-backed session ever completed, and the Demucs WebGPU
probe hung until it was killed at 280 s. Presence of the API is never treated as
support. Until a real-hardware measurement exists, WebGPU is **off by default**
and WASM is the only supported provider.

### D4. Threading and hosting

- Default `numThreads = 1`. It needs no special headers and is the only path
  proven under plain static hosting.
- If `crossOriginIsolated` is true and `SharedArrayBuffer` exists, opt in to at
  most `min(max(hardwareConcurrency - 1, 1), 4)` threads, with a UI toggle and a
  memory warning. Measured gains are 1.3x-1.9x, but Demucs still peaked at 2.70 GB and
  the ADTOF 4-thread timings had visible variance.
- Never silently enable threads: without COOP/COEP the runtime stays at one
  thread anyway, and the user should know which mode is active (`ready.threads`).

### D5. Model download, caching and integrity

- Each model is described by a manifest entry: `modelId`, version, byte size,
  SHA-256, licence note, and the graph's expected input shape.
- Fetch with streaming progress and a visible size; verify SHA-256 with
  `crypto.subtle.digest` **before** creating a session; refuse a mismatch.
- Cache in Cache Storage (available in workers) keyed by the content hash.
  Never overwrite a cached model silently: a new hash is a new entry.
- Cache eviction and a "clear cached models" control are part of the design,
  because B1/B2 assume a small cache.
- No model is fetched from an unpinned URL at runtime; the hash is the identity.

### D6. Audio decode and long-song processing

- Decode with Web Audio (`decodeAudioData` / `OfflineAudioContext`) on the UI
  side, then transfer channel `Float32Array`s to the worker. Decoding in a worker
  via WebCodecs is unvalidated and deferred.
- Process in chunks with overlap-add to bound memory (B2). Chunk length is a
  parameter, not a decision: a starting point such as 30 s with ~1 s overlap is
  plausible but **unvalidated** and must be tuned by the memory experiment.
- For the bidirectional ADTOF GRU, chunk boundaries lose context; overlap must be
  large enough to preserve onset accuracy, and that accuracy cost is unmeasured.
  For Demucs, overlap-add already exists in the separation path, at a compute
  cost.
- Accumulate drumless output into a preallocated buffer or stream it to the WAV
  writer instead of holding every chunk.

### D7. Memory lifecycle and cancellation

- One session and one heavy job at a time; dispose the session and drop buffers
  after each job; terminate the worker after an idle timeout.
- On cancel or error, terminate the worker and recreate it; this is the only
  reliable way to stop a long run and to release its WASM heap.
- Catch `RangeError`/allocation failure from `WebAssembly.Memory` growth and show
  a clear "not enough memory; try a shorter clip" message rather than crashing the
  tab.
- Do not retain decoded audio, model buffers or job results longer than needed;
  revoke object URLs.

### D8. MIDI and drumless export

- **MIDI**: write a Standard MIDI File (format 1) with a percussion track on
  channel 10 using the General MIDI drum map. `@tonejs/midi` is a reference
  candidate but is **not adopted**; a small SMF writer is an alternative.
  Velocity must be honest: ADTOF has no velocity head, so any fixed velocity must
  be labelled as such, and "estimated velocity" remains an unmet product
  requirement until a model produces it.
- **Drumless audio**: export WAV (PCM) from the separated/mixture-minus-drums
  signal. Compressed export (MP3/AAC) is deferred: it needs an encoder whose
  browser support, size and licensing are unmeasured.

### D9. Browser support matrix and graceful degradation

| Browser / mode | Evidence | Position |
| --- | --- | --- |
| Chromium desktop, WASM 1 thread | Measured (headless CI) | **Supported baseline** |
| Chromium desktop, cross-origin isolated, 4 threads | Measured | Optional enhancement |
| Chromium desktop, WebGPU | Never completed a session | **Experimental, off by default** |
| Firefox desktop | None | **Unsupported until measured** |
| Safari desktop | None | **Unsupported until measured** |
| Chromium mobile | None | **Unsupported/limited until measured** |
| Safari iOS | None | **Unsupported/limited until measured** |

Degradation rules: if the model cannot load, the browser is unsupported, or
memory allocation fails, show an actionable message (shorter clip, different
browser) and do not pretend to have processed the audio. A WebGPU failure falls
back to WASM **with the same model** and a visible notice; it never silently
switches to a lower-quality model.

## Alternatives considered

| Alternative | Evidence | Why not chosen |
| --- | --- | --- |
| Main-thread inference | None needed; UI would block for seconds to minutes | Rejected: freezes the interface during 19 s (Demucs) or multi-second (ADTOF) runs |
| Server-side processing | Product constraint | Rejected: violates no-upload, on-device and static-hosting constraints |
| Native desktop/mobile app | Product scope | Out of scope: the product is a browser tool |
| WebGPU-first or GPU-only | WebGPU never completed a session; Demucs probe killed at 280 s | Deferred: cannot be claimed without an adapter-backed measurement; WASM stays default |
| Threaded WASM as the default | 1.3x-1.9x gain but needs COOP/COEP; GitHub Pages cannot send it; Demucs still 2.70 GB | Deferred: progressive enhancement only |
| Whole-song single-pass inference | ADTOF ~22 KiB/frame; Demucs 2.7 GB for 3 s | Rejected for long songs: exceeds B2; chunked processing instead |
| fp16/int8 quantisation for Demucs | fp16 3.11 dB SI-SDR; int8 does not load in the browser | Rejected for that graph: parity or load failure. May be retried per model |
| Four separate single-target models (e.g. Open-Unmix) | 35.6 MB and 87.8 ms per target, but ~142.6 MB for four and lower drums SI-SDR | Not chosen: cheaper per target but quality is lower; model choice is unresolved |
| Separate decode worker / AudioWorklet inference | No measurement | Deferred: the worker design above is sufficient until measured |

## Consequences

- **Positive**
  - The architecture is proportionate to a static, private browser product: no
    backend, no upload, no remote inference.
  - It is evidence-linked: every budget and capability claim points at a record,
    and unmeasured items are marked unvalidated rather than assumed.
  - The worker/message/caching design is independent of which model is finally
    chosen.
- **Negative**
  - Separation is currently far over budget for Demucs, and the cheaper candidate
    is lower quality; the product's core separation step is not yet proven
    browser-feasible at B2/B3b.
  - Supported browsers are narrow (Chromium desktop) until cross-browser work is
    done.
  - ADTOF provides no velocity, so one product requirement has no model support.
  - Model and training-data licensing remains unresolved under ADR-0001.
- **Follow-up work**
  - Run the two experiments in [Next experiments](#next-experiments).
  - Resolve licensing before shipping any model.
  - Add a real-device capability matrix to the benchmark browser harness.
  - Revisit this ADR when a separation pipeline meets B3b or when WebGPU is
    measured.
- **Risks and mitigations**
  - *Risk:* WASM out-of-memory crashes the tab. *Mitigation:* chunking, a memory
    cap, allocation-error handling and a shorter-clip fallback.
  - *Risk:* a WebGPU session hangs. *Mitigation:* bounded timeout, smoke test,
    parity gate and WASM fallback.
  - *Risk:* a corrupted or swapped model. *Mitigation:* SHA-256 verification and
    content-addressed caching.
  - *Risk:* claiming cross-browser support from a Chromium-only measurement.
    *Mitigation:* the support matrix marks unmeasured browsers unsupported.
  - *Risk:* battery/heat on mobile from long runs. *Mitigation:* explicit user
    start, progress, cancel, and no background auto-processing.

## Open measurements

These must be closed (or explicitly accepted as limitations by the owner) before
this ADR can be accepted.

| # | Unvalidated measurement | Why it blocks acceptance | Experiment that closes it |
| --- | --- | --- | --- |
| 1 | WebGPU adapter-backed session, parity, latency and memory on real hardware | The provider order cannot be confirmed; every WebGPU claim is currently unsupported | Run the smoke test + parity + latency/memory on a machine with a working adapter, for ADTOF first, then a separator |
| 2 | Firefox behaviour: WASM memory limits, SIMD, threads, Web Audio decode | The support matrix has no evidence | Run the same browser harness in Firefox |
| 3 | Safari behaviour (desktop and iOS) | Same; mobile memory is the least validated part of B2 | Run the same harness in Safari and on one iPhone |
| 4 | Mobile WASM memory and latency | B2 mobile and B6 have no measurement | Run on one Android phone and one iPhone, short and long clips |
| 5 | Long-song peak WASM memory for separation | B2 cannot be checked; Demucs is already 2.7 GB for 3 s | Instrument a true peak and run chunked separation on a 3-5 min licensed clip |
| 6 | Warm-cache load and model-cache behaviour | B4b is not separately measured | Measure session creation from Cache Storage after a first download |
| 7 | Separation feasibility at B3b, including STFT/mask/iSTFT/Wiener in JS | The core product step is unproven | Full-pipeline browser run on a licensed clip with timings |
| 8 | JavaScript feature extraction for ADTOF from real audio | The measured ADTOF latency starts from precomputed features | Implement FFT + log filterbank in JS and compare against the Python features |
| 9 | End-to-end export cost (MIDI + WAV) | Delivery is unmeasured | Time and size a real export |
| 10 | Accuracy on licensed datasets | Model choice is unresolved | The benchmark with ADR-0002 roles (separate research) |

## Next experiments

In priority order, these two most reduce architecture risk:

1. **Chunked separation memory and latency on a 3-5 min licensed clip.** Measure a
   true WASM peak and whether Demucs's 2.7 GB is fixed by the graph or scales with
   input length, and measure the full STFT + mask + iSTFT/Wiener pipeline in the
   browser. This closes items 5 and 7 and decides whether separation at B2/B3b is
   possible at all.
2. **Cross-browser and WebGPU capability matrix on real hardware**, starting with
   the small ADTOF model: Chromium, Firefox and Safari desktop plus one phone,
   and a WebGPU adapter session with parity. This closes items 1-4 and turns the
   support matrix from a placeholder into evidence.

## Approval

This record is **proposed**. It requires human approval from the project owner
for:

- the runtime architecture and delivery design (D1-D9);
- the performance budgets B1-B6, which are proposed product limits;
- the browser support matrix and the WASM-first/WebGPU-experimental provider
  order;
- chunked processing with overlap, and the worker-termination cancellation model;
- any model adoption or licensing decision (separate from this ADR).

No approval has been recorded yet. Until then this ADR has no authority, and no
part of it should be cited as an accepted architecture decision.
