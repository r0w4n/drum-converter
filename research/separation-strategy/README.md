# Separation strategy - Open-Unmix full pipeline probe

Bounded experiment for issue #72: measure the **full** Open-Unmix drums browser
pipeline (STFT, spectrogram-model mask, Wiener/EM reconstruction, iSTFT), not
just the LSTM core, and (second priority) its MDB Drums quality. No model is
adopted and Demucs remains the reference candidate.

The dated record is
[`docs/research/records/2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md`](../../docs/research/records/2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md).

## Status

Measured: JavaScript DSP parity against the pinned Python Open-Unmix on the
shared 3 s clip, for the complete four-target pipeline. Every stage clears the
ADR-0003 B5 gate (worst 63.3 dB SI-SDR).

Not measured in this run: browser cost (the `onnxruntime-web` install did not
complete), 30 s cost, 11-track MDB quality and ADTOF transcription. See the
record's Limitations.

## Layout

| Path | Purpose |
| --- | --- |
| `make_test_signal.py` | Deterministic 3 s (or `--duration`) synthetic mixture, seed 1234 |
| `reference_pipeline.py` | Pinned Python Open-Unmix reference; dumps every stage and exports dynamic-frame ONNX cores |
| `js/dsp.mjs` | Full JS DSP: FFT, STFT, magnitude, Wiener/EM, iSTFT |
| `js/node_parity.mjs` | Runs the JS pipeline with reference model outputs and scores every stage |
| `js/browser/page.html` | onnxruntime-web WASM page for the full pipeline (parity, timings, WASM memory) |
| `js/browser/run_pipeline.mjs` | Headless-Chromium server/runner for the page |
| `logs/` | Small measured JSON outputs |
| `package.json` | Pinned `onnxruntime-web` 1.23.2 and `puppeteer-core` 24.34.0 |

Weights, ONNX models, audio and `node_modules` stay outside the checkout or are
gitignored.

## Reproduce

Python reference (weights download to `TORCH_HOME`):

```bash
python3 -m venv venv
venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchaudio==2.11.1+cpu
venv/bin/pip install numpy==2.5.5 onnx==1.23.2 onnxruntime==1.32.0 soundfile==0.14.0 tqdm==4.70.1
venv/bin/pip install --no-deps openunmix==1.3.0

venv/bin/python make_test_signal.py --out-dir /tmp/os72/signal
TORCH_HOME=/tmp/os72/torch-home venv/bin/python reference_pipeline.py \
  --signal-dir /tmp/os72/signal --work-dir /tmp/os72/fixtures-4t \
  --targets drums bass other vocals --niter 1 --export-onnx \
  --json-out logs/reference-4target-3s.json
```

JavaScript DSP parity (Node 24):

```bash
cd js && node node_parity.mjs /tmp/os72/fixtures-4t --json /tmp/os72/parity.json
```

Browser cost (requires `npm install` in this directory first):

```bash
node js/browser/run_pipeline.mjs --reference-dir /tmp/os72/fixtures-4t \
  --targets drums bass other vocals --niter 1 --repeats 3 \
  --json-out logs/browser-4target-3s.json
```

For the 30 s drums-only cost run, generate a 30 s mixture and pass
`--mixture-bin` with `--targets drums --niter 0`.
