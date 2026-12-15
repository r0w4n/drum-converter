# Demucs ONNX / browser-local inference feasibility

Small scripts and pinned configuration for the feasibility experiment recorded in
[`docs/research/records/2026-12-13-demucs-onnx-browser-feasibility.md`](../../docs/research/records/2026-12-13-demucs-onnx-browser-feasibility.md).

Nothing here is a production runtime. Python is used for research only.

## Layout

| Path | Purpose |
| --- | --- |
| `requirements-cpu.txt` | Pinned CPU-only Python environment |
| `make_test_signal.py` | Deterministic synthetic drum/bass/chord mixture (no third-party audio) |
| `separate_demo.py` | Runs the real pinned Demucs model without torchaudio's FFmpeg loader; records latency and peak RSS |
| `analyze_separation.py` | SI-SDR and residual-drum metrics against the synthetic ground truth |
| `export_onnx.py` | ONNX export attempt (legacy or dynamo exporter), full error capture |
| `export_rewrite.py` | Second export attempt: removes the `pad1d` asserts and/or rewrites the complex STFT path to real-valued ops, with optional ONNX parity |
| `browser/` | Headless-Chromium `onnxruntime-web` probes: the tiny-model WASM check and the rewritten htdemucs model |
| `browser/prepare_variants.py` | Builds fp32/fp16/int8/int4 variants of the rewrite graph and CPU-validates each |
| `logs/` | Small text evidence only |

## Reproduction

Heavy artifacts (virtualenv, model weights, ONNX files, separated audio, `node_modules`)
are never committed. Use a scratch directory outside the checkout, e.g. `$RUNNER_TEMP`.

```bash
python3 -m venv "$RUNNER_TEMP/venv"
"$RUNNER_TEMP/venv/bin/pip" install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.15.0+cpu torchaudio==2.11.1+cpu
"$RUNNER_TEMP/venv/bin/pip" install -r research/demucs/requirements-cpu.txt

"$RUNNER_TEMP/venv/bin/python" research/demucs/make_test_signal.py --out-dir "$RUNNER_TEMP/signal"
"$RUNNER_TEMP/venv/bin/python" research/demucs/separate_demo.py \
  --input "$RUNNER_TEMP/signal/mixture.wav" --out-dir "$RUNNER_TEMP/separated/htdemucs/mixture"
"$RUNNER_TEMP/venv/bin/python" research/demucs/analyze_separation.py \
  --signal-dir "$RUNNER_TEMP/signal" --stems-dir "$RUNNER_TEMP/separated/htdemucs/mixture"
"$RUNNER_TEMP/venv/bin/python" research/demucs/export_onnx.py \
  --out "$RUNNER_TEMP/htdemucs-opset17.onnx" --opset 17

# Browser probe (tiny model, not Demucs)
cp research/demucs/browser/* "$RUNNER_TEMP/browser/"
cd "$RUNNER_TEMP/browser" && npm ci
"$RUNNER_TEMP/venv/bin/python" make_tiny_onnx.py --out-dir .
node run_wasm.mjs
```

## Resolving the export blocker (issue #19)

`export_rewrite.py` retries the export with a bounded rewrite. On a successful
export it can measure parity against the unmodified PyTorch model
(`--parity`); a produced ONNX graph stays outside the repository.

```bash
# Classify the failure: remove only the data-dependent pad1d asserts.
"$RUNNER_TEMP/venv/bin/python" research/demucs/export_rewrite.py \
  --mode asserts --dynamo --opset 18 --input "$RUNNER_TEMP/signal/mixture.wav" \
  --out "$RUNNER_TEMP/asserts.onnx"

# Real-valued STFT/iSTFT rewrite + export + parity.
"$RUNNER_TEMP/venv/bin/python" research/demucs/export_rewrite.py \
  --mode rewrite --dynamo --opset 18 --input "$RUNNER_TEMP/signal/mixture.wav" \
  --out "$RUNNER_TEMP/rewrite.onnx" --parity \
  --metrics-out "$RUNNER_TEMP/rewrite.json"
```

The dynamo exporter writes weights to an external-data sidecar. To run the real
model in the browser, prepare a single-file model plus the deterministic input
and PyTorch reference, then run the headless probe:

```bash
"$RUNNER_TEMP/venv/bin/python" research/demucs/browser/prepare_demucs_browser.py \
  --onnx "$RUNNER_TEMP/rewrite.onnx" --input "$RUNNER_TEMP/signal/mixture.wav" \
  --out-dir "$RUNNER_TEMP/browser-demucs"
cp research/demucs/browser/package*.json research/demucs/browser/page_demucs.html \
  research/demucs/browser/run_demucs.mjs "$RUNNER_TEMP/browser-demucs/"
cd "$RUNNER_TEMP/browser-demucs" && npm ci && node run_demucs.mjs
```

`run_demucs.mjs` requests the WASM backend only; WebGPU is never attempted and
remains unvalidated. The measured results are recorded in
[`docs/research/records/2026-12-13-demucs-onnx-export-rewrite.md`](../../docs/research/records/2026-12-13-demucs-onnx-export-rewrite.md).

## Cost reduction variants (issue #29)

`prepare_variants.py` inlines the weights and builds single-file variants
(`fp32`, `fp16`, `fp16b`, `int8`, `int4`), CPU-checking each against the PyTorch
reference in a forked child so an ONNX Runtime abort is recorded instead of
crashing the build. `run_demucs.mjs` is configuration-driven:

```bash
"$RUNNER_TEMP/venv/bin/python" research/demucs/browser/prepare_variants.py \
  --onnx "$RUNNER_TEMP/rewrite.onnx" --input "$RUNNER_TEMP/signal/mixture.wav" \
  --variants fp32,fp16,fp16b,int8,int4 --out-dir "$RUNNER_TEMP/variants"
cp "$RUNNER_TEMP/variants"/model-*.onnx "$RUNNER_TEMP/variants"/*.bin \
  "$RUNNER_TEMP/browser-demucs/"   # plus meta.json from variants.json base_meta
cd "$RUNNER_TEMP/browser-demucs"
MODEL=model-fp32.onnx THREADS=1 node run_demucs.mjs
# Threaded WASM needs cross-origin isolation:
MODEL=model-fp32.onnx THREADS=4 COOP_COEP=1 node run_demucs.mjs
# WebGPU is only valid if an adapter-backed session actually runs:
MODEL=model-fp32.onnx BACKEND=webgpu node run_demucs.mjs
```

`export_rewrite.py --constant-folding` exports the folded graph (a no-op for this
model). Results are recorded in
[`docs/research/records/2026-12-14-demucs-browser-cost-reduction.md`](../../docs/research/records/2026-12-14-demucs-browser-cost-reduction.md).

## Long-song chunked memory and separation time (issue #74)

`browser/prepare_long_song.py` loops a short mixture to a documented long input
and writes the chunk/overlap configuration into `meta.json`; `page_demucs.html`
then runs it chunk by chunk and records `WebAssembly.Memory` after every chunk.
Audio and models stay outside the repository.

```bash
# Long input (here: 3 min, 7.8 s chunks, 1 s overlap -> 27 chunks).
"$RUNNER_TEMP/venv/bin/python" research/demucs/browser/prepare_long_song.py \
  --input "$RUNNER_TEMP/signal/mixture.wav" --out-dir "$RUNNER_TEMP/browser-long" \
  --duration-seconds 180 --chunk-seconds 7.8 --overlap-seconds 1.0

# Inline the exported graph (dynamic time axis) into a single file.
"$RUNNER_TEMP/venv/bin/python" research/demucs/export_rewrite.py \
  --mode rewrite --dynamo --opset 18 --input "$RUNNER_TEMP/signal/mixture.wav" \
  --out "$RUNNER_TEMP/rewrite-dynamic.onnx" --dynamic-time
# prepare_variants.py / prepare_demucs_browser.py inlines the external weights.

cp research/demucs/browser/package*.json research/demucs/browser/page_demucs.html \
  research/demucs/browser/run_demucs.mjs "$RUNNER_TEMP/browser-long/"
cd "$RUNNER_TEMP/browser-long" && npm ci
# One chunk per fresh session (repeated runs in one session crash the renderer
# after two chunks; see the record).
CHUNK_START=0 MODEL=model-fp32.onnx THREADS=1 TIMEOUT_MS=120000 node run_demucs.mjs
```

Without `CHUNK_START` the page overlap-adds every chunk in one session and
reports the per-chunk memory trajectory; with it, one chunk is measured per page
load. Results are recorded in
[`docs/research/records/2026-12-15-demucs-long-song-browser-memory.md`](../../docs/research/records/2026-12-15-demucs-long-song-browser-memory.md).

The htdemucs weights are downloaded by `demucs.pretrained.get_model` from
`https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th`
(SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4`,
84,141,911 bytes). They are not stored in this repository.
