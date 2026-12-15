# ADTOF feasibility harness

Research-only scripts for the ADTOF transcription / ONNX / browser-WASM
feasibility study. Nothing here is product code and no weights or audio are
committed.

See the dated record in
[`docs/research/records/`](../../docs/research/records/) for results and the
licence conclusion.

## Pinned reference

- ADTOF: `https://github.com/MZehren/ADTOF` at
  `b3968fb332f69b65ee07c089fc62f436503755db` (2025-09-18, no release tags).
- Pretrained checkpoint `adtof/models/Frame_RNN_adtofAll_0`:
  - data `sha256 ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`
  - index `sha256 3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`

## Environment (CPU only, Python 3.14.4)

```bash
git clone https://github.com/MZehren/ADTOF.git
git -C ADTOF checkout b3968fb332f69b65ee07c089fc62f436503755db
python3 -m venv venv
./venv/bin/pip install -U pip setuptools wheel

# Install everything except madmom first (madmom is a source build).
./venv/bin/pip install tensorflow==2.22.0 tf_keras==2.22.0 librosa==1.0.1 \
  numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 matplotlib==3.11.2 \
  pretty_midi==0.2.11.post0 mir_eval==0.8.2 jellyfish==1.3.0 pyunpack==0.3 \
  ffmpeg-python==0.2.0 beautifulsoup4==4.15.0 soundfile==0.14.0 \
  onnx==1.23.2 onnxruntime==1.32.0 tf2onnx==1.17.0
./venv/bin/pip install "setuptools<81"
./venv/bin/pip install "cython<4"
./venv/bin/pip install --no-build-isolation \
  "madmom @ git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"
```

`requirements.txt` records the same pins. `setuptools<81` is needed because
`madmom` imports `pkg_resources`.

`madmom` 0.16.1 does not import on Python >= 3.10, so it is built from the pinned
commit above. `tf-keras` is required because ADTOF uses the Keras 2 API; export and
inference commands set `TF_USE_LEGACY_KERAS=1`. The ADTOF package itself is not
installed: put the checkout on `PYTHONPATH`.

## Commands

All outputs below are scratch artifacts and must be written outside the checkout.

```bash
export PYTHONPATH=/path/to/ADTOF
export TF_USE_LEGACY_KERAS=1

# 1. deterministic synthetic pattern + inference
python make_synthetic.py /tmp/synthetic.wav
python run_inference.py /tmp/synthetic.wav /tmp/inference-out

# 2. ONNX export (opset 17)
python export_onnx.py /tmp/adtof_frame_rnn.onnx 17

# 3. parity + CPU latency/memory
python benchmark_onnx.py /tmp/adtof_frame_rnn.onnx 400

# 4. browser fixtures + Python ONNX Runtime reference (4 s, 30 s, 3 min, 5 min)
python browser/prepare_fixture.py /tmp/adtof_frame_rnn.onnx /tmp/adtof-fixtures \
  --frames 400 3000 18000 30000

# 5. browser dependencies, kept outside the checkout
mkdir -p /tmp/adtof-browser-deps && cd /tmp/adtof-browser-deps
npm install onnxruntime-web@1.31.1 puppeteer-core@24.34.0

# 6. real-clock browser runs (no --virtual-time-budget)
cd /path/to/repo/research/adtof/browser
node run_browser.mjs \
  --model /tmp/adtof_frame_rnn.onnx \
  --fixtures /tmp/adtof-fixtures \
  --node-modules /tmp/adtof-browser-deps/node_modules \
  --threads 1 --backend wasm > /tmp/browser-wasm-1.json
# threaded WASM needs COOP/COEP, which --coop-coep serves
node run_browser.mjs \
  --model /tmp/adtof_frame_rnn.onnx \
  --fixtures /tmp/adtof-fixtures \
  --node-modules /tmp/adtof-browser-deps/node_modules \
  --threads 4 --backend wasm --coop-coep > /tmp/browser-wasm-4.json

# 7. browser vs Python table
python summarize.py /tmp/adtof-fixtures /tmp/browser-wasm-1.json /tmp/browser-wasm-4.json

# 8. cross-browser compatibility matrix (Chromium, Firefox, WebKit)
#    needs playwright@1.66.0 next to onnxruntime-web and its browsers:
#    npm install playwright@1.66.0 && npx playwright install firefox webkit chromium
PLAYWRIGHT_BROWSERS_PATH=/tmp/pw-browsers \
PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1 \
node browser/run_browser_matrix.mjs \
  --model /tmp/adtof_frame_rnn.onnx \
  --fixtures /tmp/adtof-fixtures \
  --node-modules /tmp/adtof-browser-deps/node_modules \
  --out /tmp/adtof-matrix.json
```

`--backend webgpu` is supported, but WebGPU is only reported as validated when an
adapter-backed session actually runs. On a CPU-only runner it stays unvalidated.
`run_browser.mjs` locates Chromium via `--chrome`, `CHROME_PATH` or the usual
`/usr/bin` paths, and accepts `--lengths 400,3000,18000` to override the lengths.

## Files

| File | Purpose |
| --- | --- |
| `make_synthetic.py` | Deterministic synthetic drum pattern (labelled synthetic) |
| `run_inference.py` | ADTOF inference, peak picking, GM MIDI mapping, text summary |
| `export_onnx.py` | TensorFlow/Keras to ONNX export |
| `benchmark_onnx.py` | TensorFlow/ONNX parity, ONNX Runtime CPU latency and RSS |
| `browser/prepare_fixture.py` | Deterministic `.bin` fixtures, Python ONNX Runtime reference output and latency |
| `browser/index.html` | Real-clock onnxruntime-web page with `WebAssembly.Memory` instrumentation |
| `browser/run_browser.mjs` | Headless Chromium driver (threads, COOP/COEP, WebGPU attempt) |
| `browser/run_browser_matrix.mjs` | Playwright driver for the Chromium/Firefox/WebKit compatibility matrix |
| `browser/summarize.py` | Browser vs Python comparison table |
| `browser/package.json` | Pinned browser dependencies (installed outside the checkout) |
| `requirements.txt` | Direct pinned dependencies |
| `requirements.lock.txt` | Full resolved environment |
| `logs/` | Captured text output from each step |
