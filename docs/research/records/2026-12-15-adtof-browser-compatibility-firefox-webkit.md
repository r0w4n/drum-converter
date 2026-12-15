# Experiment: ADTOF browser compatibility in Chromium, Firefox and WebKit

- **Status:** complete (Chromium and Firefox pass; WebKit launch blocked by runner libraries)
- **Owner / issue:** r0w4n/drum-converter issue #78
- **Date:** 2026-12-15
- **Related decision:** [ADR-0003](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)

## Hypothesis

The ADTOF Frame_RNN ONNX model, already validated in headless Chromium WASM,
also loads and runs under `onnxruntime-web` in Firefox (Gecko) and WebKit with
numerical parity against the Python ONNX Runtime reference. Falsifiable: an
engine that cannot instantiate WASM, create a session or complete inference,
or that produces a materially different output, is rejected for that engine.
Latency and memory observability may differ by engine; parity should not.

## Baseline

The prior browser evidence is Chromium-only
([browser latency and memory](2026-12-14-adtof-browser-latency-memory.md)):
Chromium 158.0.8127.0, `onnxruntime-web` 1.31.1, one WASM thread, 148.0 ms for
400 frames and 701.3 ms for 3,000 frames, parity `1.25e-06` / `2.35e-06`, WASM
memory 16 MiB after load. That record measured no other engine. The Python ONNX
Runtime CPU reference is the parity baseline and is regenerated with the
fixtures. This run's Chromium is Playwright's Chromium 160 build, so absolute
timings are not directly comparable across records; parity is.

## Change

One variable: the **browser engine** driving the same inference page. The page,
the pinned `onnxruntime-web` 1.31.1, the exported model, the deterministic
fixtures and the Python reference are unchanged. Playwright 1.66.0 replaces the
Chromium-only Puppeteer driver, and the page now records explicit capability
and WASM-instantiation fields plus a failure classification. No model,
threshold or fixture changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Input signal | Deterministic 84-bin feature fixture, `sin(0.01 * t + 0.1 * f) * 0.5` | `input-400.bin` SHA-256 `912edbf3ae4b6f0318f1d432f96bd5ef4adf6f7177cf29f4802cd57427fa06fc`; `input-3000.bin` SHA-256 `3542733cfab259bb317a4de1af61ab088387fef0162264c9757d622d961c64bf` | Self-generated, no third-party audio | Development only |
| Transcription model | ADTOF `Frame_RNN` / `adtofAll` / fold 0, exported to ONNX opset 17 (87 nodes) | ONNX SHA-256 `931cd80c711bc330407fb262106e6999de0b7f6501ba8aa6c4d594dc0f8c778a`, 1,817,497 B; ADTOF commit `b3968fb332f69b65ee07c089fc62f436503755db` | CC BY-NC-SA 4.0 | Pretrained, not re-split |
| Python reference | ONNX Runtime CPU output for each input | `onnxruntime` 1.32.0; `expected-400.bin` SHA-256 `6667ca2f5454c0eb4875b91acfdfc3c93229aa99ec144d1e8ee2d11e78b4531a`; `expected-3000.bin` SHA-256 `7bc8dfb66b1d15d7fe44fa0eb2bfd7f76d07868b2e2fae4b206a6960d19a1333` | Model-derived, not committed | n/a |

The ONNX serialisation hash differs from the earlier record (`3fe9cbcd…`)
because TensorFlow and tf2onnx versions change the serialisation; the graph and
weights come from the same pinned ADTOF checkpoint. The model and fixtures stay
outside the checkout.

## Parameters

- Input: mono features `(1, frames, 84, 1)` at 100 fps; 400 and 3,000 frames
  (4 s and 30 s). One warm-up run and three timed repeats; median reported with
  min/max.
- Runtime: `onnxruntime-web` 1.31.1, WASM execution provider, one thread,
  plain HTTP without COOP/COEP, so `SharedArrayBuffer` is absent.
- Automation: Playwright 1.66.0; Chromium 160.0.8195.19, Firefox 162.0
  (Playwright build), WebKit 2405 revision attempted.
- Per-browser timeout 180 s, repeats 3, warm-up 1.
- Onset post-processing is the simplified per-class picker in the page, not the
  madmom reference; onset accuracy is not measured.

## Execution environment

- Central AI Workflow CI runner: Ubuntu 26.04 container, x86_64, 4 vCPU,
  15 GiB RAM, CPU only, no GPU, headless.
- Node 24.22.3; Playwright 1.66.0 with browsers in `/tmp`; `onnxruntime-web`
  1.31.1.
- Python 3.14.4; `onnxruntime` 1.32.0; `tensorflow` 2.22.0; `tf_keras` 2.22.0;
  `tf2onnx` 1.17.0; `onnx` 1.23.2; `numpy` 2.5.5; pinned ADTOF checkout on
  `PYTHONPATH`.
- Exact commands: `research/adtof/README.md` ("cross-browser compatibility
  matrix") and the section below.

## Exact commands

```bash
# dependencies outside the checkout
npm install onnxruntime-web@1.31.1 playwright@1.66.0
npx playwright install firefox webkit chromium

# export the pinned checkpoint and build fixtures + Python reference
export PYTHONPATH=/tmp/ADTOF TF_USE_LEGACY_KERAS=1
python export_onnx.py /tmp/adtof_frame_rnn.onnx 17
python browser/prepare_fixture.py /tmp/adtof_frame_rnn.onnx /tmp/adtof-fixtures \
  --frames 400 3000

# compatibility matrix
PLAYWRIGHT_BROWSERS_PATH=/tmp/pw-browsers \
PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1 \
node browser/run_browser_matrix.mjs \
  --model /tmp/adtof_frame_rnn.onnx \
  --fixtures /tmp/adtof-fixtures \
  --node-modules /tmp/adtof-browser-deps/node_modules \
  --out /tmp/adtof-matrix.json
```

## Reproducibility

- Seeds: none needed; the input is a deterministic formula and the reference is
  computed from it.
- Runs: one warm-up plus three timed runs per length per browser; the matrix was
  executed three times to expose timing variance.
- Raw artifacts and logs: `research/adtof/logs/browser-matrix.txt` (summary).
  The model, fixtures, `node_modules` and full JSON stay outside the checkout.
- Known nondeterminism: CPU scheduling and JIT warm-up; Chromium's 400-frame
  median varied 117.5-137.7 ms and its 3,000-frame median 750.7-800.5 ms across
  the three invocations, while Firefox varied 104.0-106.0 ms and 758.0-765.0 ms.

## Metrics

- **Page load:** the inference page reached `window.__result`.
- **WASM instantiation:** calls counted by wrapping `WebAssembly.instantiate*`,
  plus the number of captured `WebAssembly.Memory` objects.
- **Session creation:** `InferenceSession.create` completed, reported as
  `load_ms`.
- **Inference:** `session.run` completed for every requested length.
- **Parity:** maximum absolute difference between browser and Python ONNX
  Runtime activations on identical input bytes (threshold 1e-4 for a pass,
  matching the demo smoke test).
- **Latency:** real-clock `performance.now()` around `session.run`, median of
  three runs after warm-up.
- **Memory:** `WebAssembly.Memory.buffer.byteLength` high-water checkpoint; the
  JS heap only where `performance.memory` exists.
- **Classification:** failure grouped as environment-missing-native-library,
  timeout, threading, memory, wasm, ort-web or unknown.

## Regressions

Not applicable: no product baseline exists yet. The existing Chromium demo path
is unchanged and parity stays at float32 noise (`2.65e-06` here versus
`1.25e-06`-`2.35e-06` earlier, with a different ONNX serialisation).

## Results

| Browser | Version | Page load | WASM | Session | Inference | Parity max abs diff | 400 frames median | 3,000 frames median | WASM memory after load | Classification |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Chromium (Blink) | 160.0.8195.19 | ok | ok | ok | ok | 2.65e-06 | 117.5 ms | 774.2 ms | 16.0 MiB | none |
| Firefox (Gecko) | 162.0 | ok | ok | ok | ok | 2.65e-06 | 104.0 ms | 758.0 ms | 16.0 MiB | none |
| WebKit | could not launch | failed | not reached | not reached | not reached | n/a | n/a | n/a | n/a | environment-missing-native-library |

**Measured (this run):**

- Chromium: session load 847.6 ms; one WASM instantiation and three captured
  memory objects; 400-frame runs 114.0/127.0/117.5 ms; 3,000-frame runs
  791.1/774.2/769.1 ms; output lengths 2,000 and 15,000 as expected; WASM memory
  16,777,216 B after load, 25,231,360 B after 400 frames and 81,133,568 B after
  3,000 frames.
- Firefox: session load 819 ms; one WASM instantiation and three memory objects;
  400-frame runs 107/104/103 ms; 3,000-frame runs 757/763/758 ms; the same output
  lengths, WASM memory checkpoints and max abs differences as Chromium.
  `performance.memory` is absent, so the JS heap is not observable in Firefox;
  `WebAssembly.Memory` is.
- WebKit: the browser process exited before any page loaded:
  `/tmp/pw-browsers/webkit-2405/minibrowser-wpe/bin/MiniBrowser: error while
  loading shared libraries: libgstcodecparsers-1.0.so.0: cannot open shared
  object file: No such file or directory`. Classification:
  **environment-missing-native-library**. This is a host dependency gap in the
  container, not a WebKit or ONNX Runtime Web result; no WebKit page, WASM or
  inference outcome exists.
- Python ONNX Runtime CPU on the same inputs: 16.5 ms (400 frames) and 126.4 ms
  (3,000 frames), so the browsers are 6.0x-8.4x slower in single-threaded WASM.
- WebGPU: **unvalidated**. Chromium exposes `navigator.gpu` but no
  adapter-backed session was attempted; this Firefox build has no
  `navigator.gpu`; WebKit was not reached.
- Threaded WASM: **unvalidated here**. No COOP/COEP headers were served, so
  `SharedArrayBuffer` was absent and both engines ran one thread.

**Not measured / inferred:**

- Real Safari, real Firefox on user hardware, mobile browsers and GPU paths.
- Onset/MIDI accuracy: synthetic features only, no ground truth.
- Feature extraction from audio in Firefox or WebKit.

## Limitations

- Playwright Firefox is a patched automation build (162.0), not the stock
  Firefox 161 installed on the runner; real Firefox may differ.
- Playwright WebKit is not Safari, and it could not launch at all in this
  container. WebKit/Safari compatibility remains **unvalidated**, not negative.
- Headless engines on CI CPU only; no user hardware or mobile measurement.
- The input is the model's 84-bin feature representation, not audio, and the
  deterministic signal exercises shape, parity, timing and memory rather than
  musical content.
- WASM memory is a high-water checkpoint, not a true allocation peak, and the
  JS heap is observable only in Chromium.
- Only 400 and 3,000 frames were measured; long-song behaviour was not re-run
  across engines.
- ADTOF licensing is unchanged: code and weights are CC BY-NC-SA 4.0 and the
  training data has no stated licence.

## Adoption recommendation

**Use Chromium and Firefox as the measured WASM targets; do not claim
WebKit/Safari support yet.** Both measured engines load WASM, create a session,
complete 4 s and 30 s inference and reach parity with the Python reference
(`2.65e-06` maximum absolute difference) at comparable latency and identical
WASM memory. WebKit is unvalidated only because the runner lacks its native
libraries; the next experiment is to run the same matrix on a host with WebKit
dependencies installed or on a real Safari device before any Safari claim.
WebGPU and threaded WASM remain unvalidated everywhere. ADTOF's licence remains
the blocking adoption issue independent of browser compatibility.
