# Experiment: Demucs long-song browser WASM memory and separation time

- **Status:** complete (bounded result: memory is fixed by the graph, not the song length; separation time is far over budget)
- **Owner / issue:** r0w4n/drum-converter issue #74 (ADR-0003 open items 5/7, ADR-0004 bounded experiment)
- **Date:** 2026-12-15
- **Related decision:** [ADR-0003](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md), [ADR-0004](../decisions/ADR-0004-separation-model-strategy.md)

## Hypothesis

The ~2.7 GB of WASM memory measured for a 3 s clip
([cost reduction](2026-12-14-demucs-browser-cost-reduction.md)) is either fixed
by the exported graph's internal 7.8 s training segment or grows with the length
of the song. This is falsifiable: if per-chunk WASM memory rises with the number
of chunks, it scales with song length; if it stays flat, it is graph-bound.

## Baseline

- Single 3 s clip, fp32 rewritten graph, one WASM thread: 19.41 ± 0.83 s
  inference, WASM memory 1.19 GB after load / 2.71 GB after run
  ([cost reduction](2026-12-14-demucs-browser-cost-reduction.md)).
- The model runs in eval mode with `use_train_segment=True`, so every call pads
  or processes its 7.8 s training segment and trims the output. A chunk shorter
  than 7.8 s costs the same as a 7.8 s chunk; a longer chunk is processed in full
  but still trimmed to 7.8 s of output (`demucs.htdemucs.HTDemucs.forward`,
  Demucs 4.0.1).

## Change

One variable: the **input length**. The graph, weights, browser, backend and
thread count are unchanged. The long input is split into external 7.8 s chunks
with 1 s overlap and each chunk is run through the same graph; WASM memory is
captured after every chunk.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Signal | 3 s synthetic mixture (`make_test_signal.py`, seed 1234) looped to 180 s | `input.bin` SHA-256 `63378137d218518a2f8f71a0fffccd31ac787b80f3b3be0b391fba9cba2b5e73`, 63,504,000 B | Self-generated, no third-party audio; synthetic extension | Development only |
| Separation model | `htdemucs` (Demucs 4.0.1) | weights SHA-256 `8726e21a...faa8b4`, 84,141,911 B | Code MIT; weight terms unstated | Pretrained, not retrained |
| Graph | rewritten htdemucs ONNX, opset 18, dynamo, dynamic time axis | SHA-256 `52468280cad09ea0c2fe38f8c387e23552ce25f0b49206dceadb85bc5353e2ac`, 171,381,428 B | Derived weights, same terms | Not committed |

The input is a 3 s self-generated clip repeated 60 times to 180 s. The extension
is synthetic and used only for memory/latency scaling, not quality; it carries no
dataset licence because no third-party audio is involved. No real recordings were
used, so there is no split or recording-leakage risk. The model, graph and audio
stay in `RUNNER_TEMP` and are never committed.

## Parameters

- Signal: 44,100 Hz, stereo, 180.0 s (7,938,000 samples).
- Chunking: external chunk 7.8 s (343,980 samples), overlap 1.0 s (44,100
  samples), hop 6.8 s (299,880 samples) → **27 chunks**. The final chunk is
  pinned to the end, so the tail overlap is larger (246,960 samples).
- A 2 s overlap would need 32 chunks and a shorter chunk needs more calls for
  less output; since per-call cost is fixed at the 7.8 s segment, 7.8 s / 1 s is
  the cheapest measured configuration.
- Model: `htdemucs`, `use_train_segment=True`, `n_fft=4096`, hop 1024, Hann.
- Browser: `onnxruntime-web` 1.23.2, WASM backend, 1 thread, `--disable-gpu`,
  headless Chromium, plain HTTP (no COOP/COEP, so 4-thread WASM is not measured).
- Export: dynamo, opset 18, `do_constant_folding=False`, `--dynamic-time`.

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM (not user
  hardware).
- Chromium 158.0.8127.0 headless; Node 24.22.3; `puppeteer-core` 24.34.0.
- Python 3.14.4, `demucs==4.0.1`, `torch==2.15.0+cpu`, `torchaudio==2.11.1+cpu`,
  `onnx==1.23.2`, `onnxruntime==1.32.0`, `onnxscript==0.7.2`, `numpy==2.5.5`,
  `soundfile==0.14.0`.
- Exact commands: `research/demucs/README.md` ("Long-song chunked memory").

## Reproducibility

- Seeds: 1234 for the synthetic signal; `torch.manual_seed(0)` before export.
- Runs: one single-chunk run, one two-chunk same-session run (which crashed on
  the third chunk), and one fresh-session run per chunk for all 27 chunks.
- Raw artifacts and logs location: `research/demucs/logs/2026-12-15-long-song-summary.json`
  (aggregated measured fields). Models, audio and `node_modules` remain in
  `RUNNER_TEMP`.
- Known nondeterminism: WASM/CPU wall times vary per runner and per chunk.

## Metrics

"WASM mem" is `WebAssembly.Memory.buffer.byteLength`, captured by observing
`WebAssembly.Memory` construction and `WebAssembly.instantiate*` imports/exports.
It is a checkpoint/high-water figure, not a true allocation peak. Real-time
factor (RTF) is processing seconds per audio second; ADR-0003 B3b is
≤ 30 s/min (RTF ≤ 0.5).

## Regressions

Not applicable: this measures cost, not quality, and changes no model output.

## Results

### 1. Memory is graph-bound, not song-bound (measured)

Repeated runs in one page/session, 7.8 s chunks:

| Chunk | Run (s) | WASM mem after run | JS heap used |
| --- | --- | --- | --- |
| 0 | 19.36 | 2,701,262,848 B | 31.95 MB |
| 1 | 18.57 | 2,701,262,848 B | 47.68 MB |
| 2 | **renderer crashed** | - | - |

WASM memory is **identical after chunks 0 and 1** (2.70 GB), so it does not grow
with the amount of audio processed. The renderer then crashed on the third
repeated run in the same session; the sweep therefore used one fresh session per
chunk. The crash is a harness/session limitation, not evidence of memory growth.

Single-chunk baseline in a fresh session: 3.11 s load, 19.35 s run, WASM memory
1.18 GB after load and 2.70 GB after the run.

### 2. Full 3-minute sweep (fresh session per chunk, measured)

27 chunks over 180 s of audio, one fresh page/session per chunk:

| Metric | Measured |
| --- | --- |
| Total separation time (sum of chunk runs) | **521.36 s (8.69 min)** |
| Separation time per minute of audio | **173.8 s/min** |
| Real-time factor (RTF) | **2.896** |
| Per-chunk run time, min / median / max | 18.90 / 19.17 / 19.88 s |
| WASM memory after session load (every chunk) | 1,176,567,808 B (1.096 GiB) |
| WASM memory after run (all 27 chunks) | **2,701,262,848 B (2.516 GiB), identical every chunk** |
| Mean session load per chunk | 2.97 s |
| Total including per-chunk session load | ≈ 601.6 s (10.03 min) |
| JS heap used | 177.1–178.1 MB |

Because every chunk has the same shape (the graph's 7.8 s segment), the WASM
memory after the run is byte-identical for all 27 chunks: it **plateaus at
2.70 GB and does not grow with song length**. The 3-minute song is processed in
27 × 19.2 s ≈ 8.7 min of pure inference.

### 3. Chunking configuration comparison

Chunk length is effectively pinned to 7.8 s by the graph: a shorter chunk costs
the same per call for less output, and a longer chunk is processed in full but
trimmed to 7.8 s of output. The compared variable is therefore overlap:

| Overlap | Hop | Chunks (180 s) | Separation time | Basis |
| --- | --- | --- | --- | --- |
| 1.0 s | 6.8 s | **27** | **521.4 s** | measured |
| 2.0 s | 5.8 s | 31 | ≈ 594 s (198 s/min) | extrapolated from the measured median chunk time |

### 4. Budget comparison (ADR-0003)

| Budget | Target | Measured | Status |
| --- | --- | --- | --- |
| B2 WASM memory | ≤ 1 GiB desktop / ≤ 512 MiB mobile | 2.516 GiB (2.70 GB) | **Gap: 2.52× desktop, 5.03× mobile** |
| B3b separation time | ≤ 30 s/min (RTF ≤ 0.5) | 173.8 s/min (RTF 2.90) | **Gap: 5.79×** |
| B1 model size | ≤ 50 MB | 171.4 MB graph | Gap (unchanged from the earlier records) |
| B4a cold load | ≤ 5 s | 2.97 s mean per session | Met |
| B5 parity | ≥ 40 dB SNR | not re-measured here (prior 58.24 dB on the 3 s clip) | Prior met; not re-measured |
| B6 mobile | unvalidated | none | Unvalidated |

Even the ~1.9x threading gain measured earlier would leave separation at
≈ 91 s/min, still ~3× over B3b (inferred, not measured here). WebGPU remains
**unvalidated**: no adapter-backed session has ever completed in
this repository, and none was attempted here (CPU-only runner, WASM backend
explicitly requested). Presence of `navigator.gpu` is not GPU support.

4-thread WASM was **not measured**: it requires COOP/COEP cross-origin
isolation, and this sweep served plain HTTP. ADR-0003 D1 notes GitHub Pages
cannot send those headers, so single-thread is the deployment-realistic path.

## Limitations

- One synthetic 3-minute input (a 3 s clip looped); the purpose is cost scaling,
  not separation quality. No SDR/SI-SDR is reported.
- WASM memory is checkpointed after load and after each chunk, not a true peak.
- The same-session overlap-add path crashes the renderer after two chunks, so the
  full sweep measures each chunk in a fresh session and does not produce a single
  overlap-added output for the whole song. Total run time is the sum of per-chunk
  run times; browser launch and session load are reported separately and excluded.
- CI CPU timing is not user hardware; chunk times vary by runner.
- 4-thread WASM and WebGPU are unmeasured here.
- Weight redistribution and training-data terms remain unresolved (issue #19).

## Adoption recommendation

**Not viable for whole-song use in its current browser form; do not adopt.**
Chunking answers the memory question: the 2.70 GB is fixed by the graph's 7.8 s
segment, not by song length, so streaming bounds *growth* but cannot lower the
per-chunk peak below B2. It also cannot fix B3b: 173.8 s/min single-threaded is
5.8× over the 30 s/min target, and even the measured ~1.9x threading gain would
leave it ~3× over. A memory cap/streaming design is necessary but not
sufficient; Demucs would need a fundamentally smaller or faster graph (or a
different separator) before it can meet B2/B3b. The renderer crash after two
repeated runs in one session is an additional stability limitation for a
long-lived worker session.

Exact next experiment: measure the same 3-minute sweep with 4 threads under
COOP/COEP (expected ≈ 45-50 s/min if the 1.9x gain holds) and, in parallel,
pursue the Open-Unmix full-pipeline path from ADR-0004, whose drums core is
already ~20x cheaper in WASM memory (134.5 MB).
