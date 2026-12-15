# ADTOF browser transcription demo

Minimal, fully local prototype of the transcription half of Drum Converter:

```
WAV/MP3 file ──Web Audio──▶ mono 44.1 kHz
             ──JS──▶ 84-bin log-frequency features at 100 fps
             ──onnxruntime-web WASM──▶ ADTOF Frame_RNN activations
             ──JS peak picking──▶ onsets ──JS──▶ MIDI download
```

No upload, backend or remote inference: the page is static and the model is
served from the same directory. This is a research demo, **not the product UI**.

## What is and is not validated

Validated in the CI environment (see the dated record in
`docs/research/records/`): JS feature extraction against ADTOF's madmom
preprocessing (max absolute error `2.4e-7`, correlation `1.0`), ONNX inference
in headless Chromium WASM against Python ONNX Runtime (`2.1e-7`), MIDI file
structure, and the full page flow on a 30 s clip (`1.64 s` end to end).

Not validated: musical accuracy (only synthetic signals were used), velocity
(ADTOF has no velocity output), drum separation (the mix is transcribed
directly), WebGPU, and threaded WASM. ADTOF code and weights are
**CC BY-NC-SA 4.0**, so the model is not distributed here.

## Browser support matrix

Measured 2026-12-15 in the CPU-only CI container with headless engines, on the
ADTOF ONNX inference path (`onnxruntime-web` 1.31.1, WASM, one thread, plain HTTP
without COOP/COEP). Full evidence: [browser compatibility record](../../docs/research/records/2026-12-15-adtof-browser-compatibility-firefox-webkit.md).

| Engine | Browser version | WASM load | Session | Inference | Parity (max abs diff) | 4 s median | 30 s median | WASM memory after 30 s | Status |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Blink | Chromium 160.0.8195.19 | yes | yes | yes | 2.65e-6 | 117.5 ms | 774.2 ms | 77.4 MiB | supported (measured) |
| Gecko | Firefox 162.0 (Playwright build) | yes | yes | yes | 2.65e-6 | 104.0 ms | 758.0 ms | 77.4 MiB | supported (measured) |
| WebKit | WebKit 2405 revision, could not launch | not reached | not reached | not reached | n/a | n/a | n/a | n/a | unvalidated |

Recommendation: treat **Chromium and Firefox** as the measured WASM targets.
Both reach numerical parity with the Python ONNX Runtime reference and complete
4 s and 30 s inputs; Firefox is slightly faster here but the difference is
within run-to-run variance. **Do not claim Safari/WebKit support**: the
Playwright WebKit build could not start in this container because native
libraries (`libgstcodecparsers-1.0.so.0` and others) are missing, which is a host
dependency gap, not a WebKit verdict, and real Safari was never tested. WebGPU
remains unvalidated (Chromium exposes `navigator.gpu` but no adapter-backed
session was attempted; this Firefox build has no `navigator.gpu`), and threaded
WASM remains unvalidated because it needs COOP/COEP isolation.

These are headless engine numbers on CI hardware, not real Firefox or Safari on
a user's machine. The Playwright Firefox build is a patched automation build,
not the stock browser.

## Layout

| Path | Purpose |
| --- | --- |
| `index.html`, `styles.css` | Demo page and limitations panel |
| `src/audio.js` | Decode, downmix, resample to 44.1 kHz |
| `src/fft.js` | Radix-2 FFT |
| `src/filterbank.js` | madmom-compatible logarithmic filterbank (84 bands) |
| `src/features.js` | 2048-point STFT, 100 fps framing, log filtering |
| `src/transcriber.js` | Local ONNX model loading and WASM inference |
| `src/peak-picking.js` | Per-class thresholds, local maxima, 20 ms separation |
| `src/midi.js` | Standard MIDI File writer (GM drum map, fixed velocity) |
| `src/app.js` | Progress, cancellation, error states, MIDI download |
| `test/features.test.mjs` | Feature parity against the committed fixture |
| `test/midi.test.mjs` | MIDI structure, GM mapping, peak picking |
| `test/inference-browser.html` | Browser ONNX parity page |
| `test/fixtures/feature-parity.json` | Deterministic signal + madmom features |
| `tools/make_parity_fixture.py` | Regenerate the feature fixture (needs madmom) |
| `tools/make_inference_fixture.py` | Python ONNX Runtime reference activations |
| `tools/export_model.py` | Export the pinned ADTOF checkpoint to ONNX |
| `tools/serve.mjs` | Static server with correct `.mjs`/`.wasm` MIME types |
| `tools/browser_smoke.mjs` | Headless Chromium parity + end-to-end smoke test |

## Run

```bash
cd demo/adtof-browser
npm install            # pinned: onnxruntime-web 1.31.1, puppeteer-core 24.34.0
node tools/serve.mjs   # http://localhost:8080
```

Then open the page, choose an audio file and press **Transcribe**. Without a
model the page explains how to export one instead of failing silently.

## Export the ADTOF model (not committed)

The weights are CC BY-NC-SA 4.0 and must not be redistributed in this
repository. Obtain the pinned ADTOF checkout (`b3968fb…`) and a Python
environment as described in `research/adtof/README.md`, then:

```bash
mkdir -p model
PYTHONPATH=/path/to/ADTOF TF_USE_LEGACY_KERAS=1 \
  python tools/export_model.py model/adtof.onnx
```

`model/` is gitignored. The exported model is 1,817,507 bytes (87 nodes,
opset 17) in the recorded environment; the exact serialisation hash depends on
the TensorFlow/tf2onnx versions.

## Tests

```bash
node --test test/*.test.mjs
```

Feature parity fixture (requires madmom, numpy, soundfile):

```bash
python tools/make_parity_fixture.py
python tools/make_inference_fixture.py model/adtof.onnx
```

The inference reference is model-derived and gitignored. Browser smoke test
(needs `node_modules`, `model/adtof.onnx`, the inference reference and Chromium):

```bash
CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs --seconds 30
```

## Feature extraction details

The JS port follows ADTOF's `openMadmom()` exactly: symmetric Hann window,
2048-sample frames at 441 frames hop (100 fps), window centred on the frame
reference sample with zero padding, FFT bins `0…1023` (no Nyquist), logarithmic
filterbank with 12 bands/octave from 20 Hz to 20 kHz, area-normalised triangular
filters and `log10(magnitude + 1)`. The filterbank's unique-bin handling yields
the model's 84 input bins. Input must already be mono at 44.1 kHz; browser
resampling is used for other rates and is not part of the parity measurement.

## MIDI output

Five ADTOF classes map to General MIDI drum notes: BD 35, SD 38, TT 47, HH 42,
CY+RD 49. Velocity is fixed at 100 because ADTOF predicts class activations
only. Peak picking is simplified compared with madmom's
`NotePeakPickingProcessor`: documented thresholds, a strict local maximum and a
20 ms separation, without madmom's moving-average normalisation or note
combination.

## WASM threading

The demo sets `ort.env.wasm.numThreads = 1`. Threaded WASM requires
`SharedArrayBuffer`, which static hosting only provides with COOP/COEP
cross-origin isolation headers; plain static hosting is not isolated.
