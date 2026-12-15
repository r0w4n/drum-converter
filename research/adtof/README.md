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

## One-command bootstrap (CPU only, Python 3.14)

```bash
# everything is created outside the checkout, by default in ~/.cache/adtof
research/adtof/bootstrap_env.sh
source "${ADTOF_CACHE:-$HOME/.cache/adtof}/env.sh"

# verify only (no downloads or installs); exits 0 with a SKIP when no cache exists
research/adtof/bootstrap_env.sh --check
python research/adtof/check_environment.py --require
```

`bootstrap_env.sh` creates an isolated virtualenv from
`requirements.lock.txt`, checks out ADTOF at the pinned commit, verifies both
checkpoint SHA-256 values, installs a static `ffmpeg` when the host has none,
and writes `env.sh` with `PYTHONPATH`, `PATH` and `TF_USE_LEGACY_KERAS=1`.
It is safe to re-run: each step is skipped when it is already correct. Set
`ADTOF_CACHE=/scratch/adtof` to choose another location; the script refuses a
cache inside the repository.

Prerequisites: `git`, network access to GitHub and PyPI, a C compiler plus the
Python development headers (madmom builds Cython extensions), and about 6 GiB
free disk. The recorded cold bootstrap took under three minutes on a 4-vCPU
CPU-only runner (the dependency install and madmom source build dominate); allow
more time on slower hosts or cold package mirrors. Python **3.14** is required:
the lock was resolved and validated on 3.14.4. Python 3.11 is not supported by
this lock (madmom needs the pinned git build on any Python >= 3.10, and the
dependency set differs), so no 3.11 commands are documented.

Workarounds applied without sudo:

- **madmom** is built last with `--no-build-isolation` using the lock's
  `setuptools` (< 81, for `pkg_resources`) and `Cython` (< 4).
- **PortAudio/pyaudio** is *not* installed. It is only needed for madmom
  realtime playback, which this file-based harness does not use. Do not
  `pip install pyaudio`; it needs PortAudio headers that require root.
- **ffmpeg** is required by madmom's audio loader. If it is not on the host,
  the bootstrap installs the pinned `imageio-ffmpeg` wheel and exposes its
  static binary as `$ADTOF_CACHE/bin/ffmpeg` on `PATH`.
- **TensorFlow/Keras**: `TF_USE_LEGACY_KERAS=1` is exported because ADTOF uses
  the Keras 2 API through the `tf_keras` shim.

## Environment (manual equivalent, CPU only, Python 3.14.4)

The commands below are what `bootstrap_env.sh` automates; use them only when
debugging the bootstrap.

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

# 2. ONNX export (opset 17). Writes a .manifest.json sidecar with size/sha256.
#    ONNX bytes are not deterministic across exports (only tf2onnx naming and
#    serialization order differ; runtime outputs are identical). Compare parity,
#    not hashes.
python export_onnx.py /tmp/adtof_frame_rnn.onnx 17

# parity smoke test on a deterministic fixture (TensorFlow reference vs ONNX Runtime)
python smoke_parity.py /tmp/adtof_frame_rnn.onnx /tmp/parity.json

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

## Getting ADTOF events for an audio file (caller usage)

After `source .../env.sh`, a caller such as #83 gets instrument/onset events
with the following, run from `research/adtof`:

```bash
python run_inference.py INPUT.wav OUT_DIR
# OUT_DIR/transcription.mid (GM drum pitches, fixed velocity 100)
# OUT_DIR/activations.csv   (per-frame per-class activations)
# OUT_DIR/summary.txt       (frames, thresholds, detected onsets)
```

ADTOF predicts no velocity; any velocity in the product must be estimated
separately.

## Files

| File | Purpose |
| --- | --- |
| `make_synthetic.py` | Deterministic synthetic drum pattern (labelled synthetic) |
| `bootstrap_env.sh` | One-command sudo-free environment, pinned checkout, checkpoint verification |
| `check_environment.py` | Lightweight version/checkpoint check; skips when the cache is absent |
| `tests/test_check_environment.py` | Focused tests for the skip and mismatch paths |
| `run_inference.py` | ADTOF inference, peak picking, GM MIDI mapping, text summary |
| `export_onnx.py` | TensorFlow/Keras to ONNX export with a checksum manifest |
| `smoke_parity.py` | Deterministic TensorFlow vs ONNX Runtime parity smoke test |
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
