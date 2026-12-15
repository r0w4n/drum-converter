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
[`docs/research/records/2026-12-15-drum-converter-browser-end-to-end-demo.md`](../../docs/research/records/2026-12-15-drum-converter-browser-end-to-end-demo.md)
and, for the chunked worker pipeline,
[`docs/research/records/2026-12-15-browser-chunking-worker-memory.md`](../../docs/research/records/2026-12-15-browser-chunking-worker-memory.md).
Headline results from those records:

- Unit tests: 48 pass, covering DSP (Wiener multi-window), ADTOF feature parity,
  MIDI structure, WAV structure, audio helpers, separation shape/subtraction,
  chunk planning/overlap-add, 30 s chunked-vs-unchunked parity, chunked ADTOF
  inference, the worker protocol, the app worker lifecycle (progress, cancel,
  error) and source identity.
- Full page in headless Chromium with both exported ONNX models on a 30 s
  synthetic, licence-free WAV: 5.69 s end to end (decode 0.12 s, model load
  0.79 s, separation 2.19 s, drumless WAV 0.05 s, ADTOF 2.53 s for both passes,
  MIDI 0.01 s), 184.8 MiB WASM memory and 440.5 MiB JS heap. The drumless WAV and
  both MIDI downloads passed structural checks.
- Headless Chromium DSP probe on a 30 s stereo synthetic signal: 2330.5 ms
  median for STFT + mask + iSTFT (1292 frames, 2049 bins), 449.4 MiB JS heap
  after the run. This uses a stub magnitude model, not ONNX.
- Real-model probe with the exported Open-Unmix drums core (`tools/model_probe.mjs`):
  30 s parity at 10 s chunks / 2 s overlap is drums SI-SDR 40.20 dB / max abs
  1.40e-2 and drumless 50.28 dB / 1.40e-2 against the documented 30 dB / 0.02
  gate. A 180 s run took 23.47 s (DSP 14.71 s, model 7.85 s), with **128.25 MiB
  WASM memory at both 30 s and 180 s (it plateaus)** and a 603.9 MiB peak JS heap
  (heap still grows with output length).

The 30 s clip is synthetic, so the run demonstrates the integrated path and
exports, not musical quality. The smoke test drives the full page when both
models are exported and fails when they are missing unless the model-free mode
is requested.

## Layout

| Path | Purpose |
| --- | --- |
| `index.html`, `styles.css` | Page, controls, progress/cancel/errors and limitations |
| `src/app.js` | UI wiring, decode, downloads, result rendering |
| `src/job-runner.js` | Page-side worker lifecycle: message dispatch, cancel, termination |
| `src/pipeline-worker.js` | Web Worker: separation, transcription, WAV/MIDI encoding |
| `src/worker-protocol.js` | Page/worker message protocol (progress, partial, result, cancel, error) |
| `src/chunking.js` | Chunk planning, seam weights and overlap-add stitching |
| `src/wasm-memory.js` | Observable WASM linear-memory capture for the worker |
| `src/audio.js` | Decode at 44.1 kHz, stereo/mono conversion, drumless subtraction |
| `src/separation.js` | Local Open-Unmix ONNX session, unchunked and chunked drums-only separation |
| `src/dsp.mjs` | Merged Open-Unmix DSP, copied byte-identically (see below) |
| `src/wav.js` | 16-bit PCM WAV encoder |
| `src/adtof/` | ADTOF FFT, filterbank, features, ONNX inference (chunked), peak picking, MIDI |
| `test/*.test.mjs` | Node unit tests |
| `test/dsp-browser.html` | Browser DSP-only timing/heap probe (no ONNX) |
| `test/model-probe.html` | Browser real-model parity/memory probe |
| `tools/serve.mjs` | Static server with correct `.mjs`/`.wasm` MIME types |
| `tools/browser_smoke.mjs` | Headless Chromium smoke test and DSP probe |
| `tools/model_probe.mjs` | Headless Chromium real-model parity and memory probe |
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

For static hosting, vendor the ONNX Runtime Web bundle: the worker imports
`node_modules/onnxruntime-web/dist/ort.min.mjs` (and the runtime loads its `.wasm`
files from the same directory) from the served tree, and `node_modules/` is not
committed.

## Chunking and worker parameters

| Parameter | Default | Where |
| --- | --- | --- |
| Separation chunk | 30 s (aligned to the 1024-sample hop) | `DEFAULT_CHUNK_SECONDS` |
| Separation overlap | 2 s | `DEFAULT_OVERLAP_SECONDS` |
| Seam crossfade | Inside the overlap, one `n_fft / 2` margin from each chunk edge | `seamWeights(..., {fadePad: N_FFT / 2})` |
| ADTOF chunk | 3000 frames (30 s at 100 fps) | `DEFAULT_CHUNK_FRAMES` |
| ADTOF overlap | 100 frames (1 s) | `DEFAULT_OVERLAP_FRAMES` |

The overlap must exceed one STFT window so the crossfade uses only frames with
valid context. Both defaults do. Chunks are folded into a preallocated weighted
accumulator (`createOverlapAccumulator`) and released immediately after
stitching, so retained memory does not grow with the chunk count. The worker is
created per run and is terminated on cancel, after a result, or after an error;
`src/job-runner.js` owns that lifecycle on the page side and
`src/worker-protocol.js` defines the messages (`run`, `cancel`, `progress`,
`partial`, `result`, `error`, `cancelled`).

## Reproducing the long DSP run

The DSP-only probe can run chunked without any model or weights:

```bash
cd demo/drum-converter-browser
# 3 minutes of synthetic stereo audio, 10 s chunks with 2 s overlap.
CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs --allow-missing-models
# Or open test/dsp-browser.html?seconds=180&chunked=1&chunk=10&overlap=2
```

The measured heap at 60 s and 180 s, and why it still grows, are in the
[chunking record](../../docs/research/records/2026-12-15-browser-chunking-worker-memory.md).

## Reproducing the licensed long run

With both models exported (see below) and MDB Drums available under its
CC BY-NC-SA acknowledgement, the full worker path (separation + ADTOF + WAV/MIDI
exports) runs on a real track:

```bash
cd demo/drum-converter-browser
# Fetch the pinned archive under the licence acknowledgement, then extract it
# outside the checkout. The audio is never committed.
python3 ../../research/assets/assets.py fetch mdb-drums-archive \
  --acknowledge-licence --from-local "$MDB_ARCHIVE"
MDB_ROOT=$(mktemp -d) && tar xzf "$MDB_ARCHIVE" -C "$MDB_ROOT"

CHROME_PATH=/usr/bin/chromium npm run browser-smoke -- \
  --audio "$MDB_ROOT/MDBDrums-b29e2d63c3a023506f4bf353c5b2e8a558eed135/MDB Drums/audio/full_mix/MusicDelta_Disco_MIX.wav" \
  --json-out /tmp/mdb-disco-smoke.json
```

`--seconds` is ignored when `--audio` is given, so the clip length is the track's
own. `MusicDelta_Disco` is the longest MDB track at 124.78 s. On the 4-vCPU CI
runner it took **22.56 s end to end** (separation 10.76 s, ADTOF 10.65 s) with
**184.8 MiB WASM linear memory** and 22.9 MiB page JS heap. A 33.49 s track gives
the same 184.8 MiB WASM high-water mark, so WASM memory plateaus; the worker JS
heap is not separately exposed. The full table is in the
[chunking record](../../docs/research/records/2026-12-15-browser-chunking-worker-memory.md).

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

# Same worker path on an existing clip instead of the synthetic WAV. The clip
# stays outside the repository; use a licensed multi-minute track for the long
# run (needs both models).
CHROME_PATH=/usr/bin/chromium npm run browser-smoke -- --audio /path/to/clip.wav

# Model-free checks: missing-model state/error and the merged DSP probe.
CHROME_PATH=/usr/bin/chromium npm run browser-smoke:partial

# Real-model parity and memory (needs model/drums-core.onnx; see Model setup):
CHROME_PATH=/usr/bin/chromium node tools/model_probe.mjs --mode parity
CHROME_PATH=/usr/bin/chromium node tools/model_probe.mjs --mode memory --seconds 180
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
- **Cancellation:** the page terminates the worker on cancel; the worker also
  checks an abort flag between chunks. A synchronous WASM inference call cannot
  be interrupted mid-call. The results area (with the drumless WAV download) is
  revealed as soon as the partial result arrives, so it stays usable after a
  later transcription error or cancellation.
- **Memory:** the merged DSP is Float64. Chunking bounds the spectrogram to one
  chunk, but the full separated waveform, drumless buffer and input samples are
  still held, so heap grows with duration (measured in the chunking record).
  Streaming the WAV export and consuming the drums mono buffer incrementally is
  the next step to a true plateau.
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
