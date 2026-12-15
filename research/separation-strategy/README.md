# Separation strategy - Open-Unmix full pipeline probe

Bounded experiment for issue #72: measure the **full** Open-Unmix drums browser
pipeline (STFT, spectrogram-model mask, Wiener/EM reconstruction, iSTFT), not
just the LSTM core, and (second priority) its MDB Drums quality. No model is
adopted and Demucs remains the reference candidate.

The dated record is
[`docs/research/records/2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md`](../../docs/research/records/2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md).

## Status

Measured: JavaScript DSP parity against the pinned Python Open-Unmix on the
shared 3 s clip for the complete four-target pipeline and for the drums-only
`niter=0` configuration, and the full pipeline under `onnxruntime-web` WASM
single-thread in headless Chromium for a 3 s four-target input and a post-fix
30 s drums-only input. Every parity stage clears the ADR-0003 B5 gate (worst
four-target 63.3 dB, drums-only `niter=0` Node 135.5 dB / browser 126.9 dB
SI-SDR). The 30 s browser log is the post-fix rerun and processes all 1292
frames.

Not measured in this run: 11-track MDB quality and ADTOF transcription. See the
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

The ONNX export rewrites the trace-time `Reshape` frame constants that
`torch.onnx.export` leaves behind despite `dynamic_axes`, so one core graph runs
at every frame count (verified at 130, 431, 862 and 1292 frames).

JavaScript DSP parity (Node 24):

```bash
cd js && node node_parity.mjs /tmp/os72/fixtures-4t --json /tmp/os72/parity.json
```

Focused DSP tests (no weights or fixtures needed):

```bash
cd js && node --test dsp.test.mjs
```

Browser cost (requires `npm install` in this directory first). `--targets` is
comma-separated:

```bash
node js/browser/run_pipeline.mjs --reference-dir /tmp/os72/fixtures-4t \
  --targets drums,bass,other,vocals --niter 1 --repeats 3 \
  --json-out logs/browser-4target-3s.json
```

For the 30 s drums-only cost run, generate a 30 s mixture, write it as
channel-major float32 (`mixture30.bin`), and pass `--mixture-bin` with
`--targets drums --niter 0`. Reusing the 3 s reference directory supplies the
core model and parameters; parity comparison is disabled automatically because
the mixture is not the reference clip:

```bash
venv/bin/python make_test_signal.py --duration 30 --out-dir /tmp/os72/signal30
venv/bin/python -c "import soundfile as sf, numpy as np; x,_=sf.read('/tmp/os72/signal30/mixture.wav',always_2d=True,dtype='float32'); np.ascontiguousarray(x.T,dtype='<f4').tofile('/tmp/os72/mixture30.bin')"
node js/browser/run_pipeline.mjs --reference-dir /tmp/os72/fixtures-4t \
  --mixture-bin /tmp/os72/mixture30.bin --targets drums --niter 0 --repeats 3 \
  --json-out logs/browser-drums-30s.json
```

The committed `logs/browser-drums-30s.json` is the post-fix rerun of this
command (all 1292 Wiener frames). For drums-only `niter=0` parity, generate a
matching Python reference and run both harnesses on the 3 s clip:

```bash
TORCH_HOME=/tmp/os72/torch-home venv/bin/python reference_pipeline.py \
  --signal-dir /tmp/os72/signal --work-dir /tmp/os72/fixtures-drums-n0 \
  --targets drums --niter 0 --export-onnx \
  --json-out logs/reference-drums-n0-3s.json
cd js && node node_parity.mjs /tmp/os72/fixtures-drums-n0 \
  --json ../logs/node-parity-drums-n0-3s.json
cd .. && node js/browser/run_pipeline.mjs \
  --reference-dir /tmp/os72/fixtures-drums-n0 --targets drums --niter 0 \
  --repeats 3 --json-out logs/browser-drums-n0-3s.json
```
