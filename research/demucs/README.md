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
| `browser/` | Headless-Chromium `onnxruntime-web` WASM probe with a tiny ONNX model |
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

The htdemucs weights are downloaded by `demucs.pretrained.get_model` from
`https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th`
(SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4`,
84,141,911 bytes). They are not stored in this repository.
