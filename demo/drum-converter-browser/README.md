# Drum Converter end-to-end browser demo

Fully local prototype of the Drum Converter pipeline:

```
WAV/MP3 ──Web Audio──▶ stereo + mono 44.1 kHz
         ──Open-Unmix DSP + ONNX WASM──▶ drums stem
         ──mixture - drums──▶ drumless WAV download
         ──ADTOF features + ONNX WASM──▶ onsets (drum stem and mixture)
         ──MIDI writer──▶ MIDI downloads
```

No upload, backend or remote inference. The page is static; both ONNX models and
`onnxruntime-web` are served from the same directory. This is a research demo,
**not the product UI**.

## Status and evidence

The demo integrates already-merged components; it does not adopt a model.
Measured evidence for this demo is in
[`docs/research/records/2026-12-15-drum-converter-browser-end-to-end-demo.md`](../../docs/research/records/2026-12-15-drum-converter-browser-end-to-end-demo.md).
Headline results from that record:

- Unit tests: 27 pass, covering DSP (Wiener multi-window), ADTOF feature parity,
  MIDI structure, WAV structure, audio helpers, separation shape/subtraction and
  source identity.
- Full page in headless Chromium with both exported ONNX models on a 30 s
  synthetic, licence-free WAV: 5.69 s end to end (decode 0.12 s, model load
  0.79 s, separation 2.19 s, drumless WAV 0.05 s, ADTOF 2.53 s for both passes,
  MIDI 0.01 s), 184.8 MiB WASM memory and 440.5 MiB JS heap. The drumless WAV and
  both MIDI downloads passed structural checks.
- Headless Chromium DSP probe on a 30 s stereo synthetic signal: 2330.5 ms
  median for STFT + mask + iSTFT (1292 frames, 2049 bins), 449.4 MiB JS heap
  after the run. This uses a stub magnitude model, not ONNX.

The 30 s clip is synthetic, so the run demonstrates the integrated path and
exports, not musical quality. The smoke test drives the full page when both
models are exported and fails when they are missing unless the model-free mode
is requested.

## Layout

| Path | Purpose |
| --- | --- |
| `index.html`, `styles.css` | Page, controls, progress/cancel/errors and limitations |
| `src/app.js` | Stage orchestration, downloads, WASM memory/JS heap reporting |
| `src/audio.js` | Decode at 44.1 kHz, stereo/mono conversion, drumless subtraction |
| `src/separation.js` | Local Open-Unmix ONNX session + drums-only separation |
| `src/dsp.mjs` | Merged Open-Unmix DSP, copied byte-identically (see below) |
| `src/wav.js` | 16-bit PCM WAV encoder |
| `src/adtof/` | ADTOF FFT, filterbank, features, ONNX inference, peak picking, MIDI |
| `test/*.test.mjs` | Node unit tests |
| `test/dsp-browser.html` | Browser DSP-only timing/heap probe (no ONNX) |
| `tools/serve.mjs` | Static server with correct `.mjs`/`.wasm` MIME types |
| `tools/browser_smoke.mjs` | Headless Chromium smoke test and DSP probe |
| `model/` | Local ONNX models, **gitignored**, never committed |

## Reuse of merged code

- `src/dsp.mjs` is copied unchanged from
  `research/separation-strategy/js/dsp.mjs` at commit `548682d`.
  `test/source-identity.test.mjs` fails if the copy diverges.
- `src/adtof/{fft,filterbank,features,peak-picking,midi}.js` are copied from
  `demo/adtof-browser/src/` at commit `548682d`. `inference.js` is adapted from
  `transcriber.js` for this page's model paths and error text.
- `test/features.test.mjs` reuses the committed fixture from
  `demo/adtof-browser/test/fixtures/feature-parity.json` rather than duplicating
  it.

## Run

```bash
cd demo/drum-converter-browser
npm install            # pinned: onnxruntime-web 1.23.2, puppeteer-core 24.34.0
node tools/serve.mjs   # http://localhost:8080
```

Open the page, choose a WAV/MP3, and press **Separate, transcribe and export**.
Without both models the page explains what is missing and disables the button.

For static hosting, vendor the ONNX Runtime Web bundle: the page loads
`node_modules/onnxruntime-web/dist/ort.min.js` (and its `.wasm` files) from the
served tree, and `node_modules/` is not committed.

## Model setup (not committed)

Weights are not distributed in this repository. `model/` is gitignored.

### Open-Unmix drums core

Follow `research/separation-strategy/README.md` to create the pinned Python
environment, then export the drums core graph:

```bash
cd research/separation-strategy
python3 -m venv venv
venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchaudio==2.11.1+cpu
venv/bin/pip install numpy==2.5.5 onnx==1.23.2 onnxruntime==1.32.0 soundfile==0.14.0 tqdm==4.70.1
venv/bin/pip install --no-deps openunmix==1.3.0

venv/bin/python make_test_signal.py --out-dir /tmp/dc-model/signal
TORCH_HOME=/tmp/dc-model/torch-home venv/bin/python reference_pipeline.py \
  --signal-dir /tmp/dc-model/signal --work-dir /tmp/dc-model/fixtures-drums0 \
  --targets drums --niter 0 --export-onnx
mkdir -p ../../demo/drum-converter-browser/model
cp /tmp/dc-model/fixtures-drums0/drums-core.onnx ../../demo/drum-converter-browser/model/
```

The export rewrites the traced frame constants so one graph runs at any frame
count.

### ADTOF

Follow `demo/adtof-browser/README.md` for the pinned ADTOF checkout and Python
environment, then:

```bash
cd demo/adtof-browser
mkdir -p model
PYTHONPATH=/path/to/ADTOF TF_USE_LEGACY_KERAS=1 python tools/export_model.py model/adtof.onnx
cp model/adtof.onnx ../drum-converter-browser/model/adtof.onnx
```

## Tests

```bash
cd demo/drum-converter-browser
npm install
npm test
```

Headless browser smoke test (needs `node_modules` and Chromium; the full flow
also needs both exported models):

```bash
# Full page: separation, drumless WAV, ADTOF on stem and mixture, MIDI downloads.
# Fails when either model is missing. --seconds sets the deterministic,
# licence-free synthetic WAV length (default 2; use 30 for the recorded run).
CHROME_PATH=/usr/bin/chromium npm run browser-smoke -- --seconds 30

# Model-free checks: missing-model state/error and the merged DSP probe.
CHROME_PATH=/usr/bin/chromium npm run browser-smoke:partial
```

The full run selects a WAV file, waits for the page to separate and transcribe,
then asserts the drumless WAV and both MIDI downloads have the expected RIFF/
`MThd` signatures and that the onset table matches the summary. It also reports
stage timings and WASM memory. The partial run checks the page's missing-model
state and actionable error, then runs the merged DSP on a 30 s stereo signal in
Chromium (`test/dsp-browser.html`) and reports timings and JS heap. Add
`--json-out /tmp/smoke.json` to save the report.

## Notes

- **Stereo input:** mono files are duplicated to stereo for Open-Unmix; files
  with more than two channels keep the first two. ADTOF uses the channel average.
- **Drums-only configuration:** separation uses one target with `niter=0`
  (Wiener EM needs more than one target), the configuration measured in the
  merged Open-Unmix browser record.
- **Drumless audio:** `mixture - drums`, exported as 16-bit PCM WAV. Samples
  outside `[-1, 1]` are clamped by the encoder.
- **Cancellation:** checked between stages. A synchronous WASM inference run
  cannot be interrupted mid-call.
- **Memory:** the merged DSP is Float64 and keeps the full spectrogram in
  memory. A 30 s stereo clip used 480.9 MiB JS heap in the browser probe; long
  songs need chunked processing before this is a product path.
- **Threading:** one WASM thread. Threaded WASM requires `SharedArrayBuffer`,
  which needs COOP/COEP cross-origin isolation; plain static hosting is not
  isolated. WebGPU is not used or validated.

## Licences and limitations

- Open-Unmix `umxhq` weights are MIT-distributed but trained on MUSDB18-HQ,
  which is non-commercial. **The model is not adopted.**
- ADTOF code and weights are **CC BY-NC-SA 4.0**.
- No velocity prediction: ADTOF emits class activations only, so MIDI velocity
  is fixed at 100.
- Peak picking is simplified compared with madmom's
  `NotePeakPickingProcessor`.
- Quality is not benchmarked by this demo; see the dated research records for
  separation and transcription accuracy.
