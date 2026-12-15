# Separation strategy - Open-Unmix full pipeline probe

Bounded experiment for issues #72 and #85: measure the **full** Open-Unmix
drums browser pipeline (STFT, spectrogram-model mask, Wiener/EM reconstruction,
iSTFT), not just the LSTM core, and its MDB Drums quality and transcription
impact against Demucs. No model is adopted and Demucs remains the reference
candidate.

The dated records are
[`docs/research/records/2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md`](../../docs/research/records/2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md)
and
[`docs/research/records/2026-12-15-openunmix-mdb-quality-and-transcription.md`](../../docs/research/records/2026-12-15-openunmix-mdb-quality-and-transcription.md).

## Status

Measured: JavaScript DSP parity against the pinned Python Open-Unmix on the
shared 3 s clip for the complete four-target pipeline (`niter=1`) and for the
drums-only `niter=0` configuration; the full pipeline under
`onnxruntime-web` WASM single-thread in headless Chromium for a 3 s four-target
input and a 30 s drums-only input; and, for issue #85, all 11 MDB Drums MIREX
2017 test tracks with Open-Unmix separation (drums-only `niter=0` and
four-target `niter=1`) plus ADTOF transcription of the mixture and the
Open-Unmix drum stem. Every parity stage clears the ADR-0003 B5 gate (worst
63.3 dB SI-SDR for four targets, 135.5 dB for drums-only); the 30 s browser log
was rerun after the Wiener windowing fix and processes all 1292 frames. The
11-track quality comparison against the recorded Demucs baseline is in the
second record.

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
| `fetch_mdb_pinned.py` | Fetch the pinned MDB Drums files with manifest checksum verification |
| `openunmix_mdb_quality.py` | Open-Unmix separation on MDB plus `drum_bench` metrics and the fixed alignment rule |
| `openunmix_variant_search.py` | Bounded one-variable Open-Unmix variants (EM/residual, mask sharpening, drums gain, mono downmix) under the same MDB protocol |
| `openunmix_postfilter_selection.py` | Pre-registered development/validation/held-out selection of a drums post-filter (fixed gain, confidence TF mask, one hybrid); supports per-track records plus a merge step |
| `openunmix_phase_onset_masks.py` | Follow-up to #96: pre-registered evaluation of phase-consistency, onset-envelope and one combined drum-likelihood masks under the same split and criterion |
| `transcribe_mdb_views.py` | ADTOF on the MDB mixture and the Open-Unmix drum stem, native and cymbal-collapsed |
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

Drums-only `niter=0` reference (used by the 30 s cost configuration):

```bash
TORCH_HOME=/tmp/os72/torch-home venv/bin/python reference_pipeline.py \
  --signal-dir /tmp/os72/signal --work-dir /tmp/os72/fixtures-drums0 \
  --targets drums --niter 0 --export-onnx \
  --json-out logs/reference-drums0-3s.json
```

JavaScript DSP parity (Node 24):

```bash
cd js && node node_parity.mjs /tmp/os72/fixtures-4t --json /tmp/os72/parity.json
cd js && node node_parity.mjs /tmp/os72/fixtures-drums0 --json /tmp/os72/parity-drums0.json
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
node js/browser/run_pipeline.mjs --reference-dir /tmp/os72/fixtures-drums0 \
  --mixture-bin /tmp/os72/mixture30.bin --targets drums --niter 0 --repeats 3 \
  --json-out logs/browser-drums-30s.json
```

The committed `logs/browser-drums-30s.json` is the post-fix rerun (all 1292
Wiener frames); the earlier pre-fix log was superseded.
