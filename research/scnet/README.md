# SCNet ONNX export

Export of the pinned SCNet base checkpoint to ONNX, in fp32 and int8, for the
in-browser separation research. Nothing here is a production runtime, and no
weights or exported graphs are committed.

- `metadata.json` is the authoritative pin: upstream commit and source file
  hashes, checkpoint size/SHA-256, model config, opset and the input/output
  shape contract.
- `export_onnx.py` verifies those pins, builds the upstream model, exports ONNX
  and asserts the output shapes.
- `tests/` holds the offline contract tests (no weights, no torch required for
  the metadata/pin tests).

The dated evidence is
[`docs/research/records/2026-12-21-scnet-onnx-export.md`](../../docs/research/records/2026-12-21-scnet-onnx-export.md).

## Pinned inputs

| Item | Pin |
| --- | --- |
| Upstream code | `starrytong/SCNet` commit `5d95bf96b19c3eede63248d171efeca8e3abb948` (MIT) |
| Checkpoint | `scnet-base.th`, 42,434,545 B, SHA-256 `f8aff3bc8dd816aad392800d9d69519add719a2fbd22550af6f8cb2138d25ff5` |
| Checkpoint licence | MIT for the released weights per the author's statement in `starrytong/SCNet#35`; trained on MUSDB18-HQ, whose terms remain unresolved |
| Model | SCNet base, 10,578,768 parameters, 4 sources, stereo, 44.1 kHz |
| Export | ONNX opset 18, legacy TorchScript exporter, fixed-length input |

The checkpoint and source archive are downloaded to
`$RUNNER_TEMP/scnet-assets` on first use and verified before anything runs.
They are never written into the checkout.

## Reproduction

Heavy dependencies and artifacts stay outside the checkout.

```bash
python3 -m venv "$RUNNER_TEMP/scnet-venv"
"$RUNNER_TEMP/scnet-venv/bin/pip" install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.16.0+cpu
"$RUNNER_TEMP/scnet-venv/bin/pip" install -r research/scnet/requirements-cpu.txt

"$RUNNER_TEMP/scnet-venv/bin/python" research/scnet/export_onnx.py \
  --out-dir "$RUNNER_TEMP/scnet-export"

# Offline contract tests (the torch-dependent tests skip when torch is absent).
"$RUNNER_TEMP/scnet-venv/bin/python" -m unittest discover \
  -s research/scnet/tests -v
```

The same contract tests and full export run in the path-filtered `SCNet export`
job in `.github/workflows/ci.yml` for changes under `research/scnet/`.

Reusing already downloaded inputs:

```bash
"$RUNNER_TEMP/scnet-venv/bin/python" research/scnet/export_onnx.py \
  --checkpoint "$RUNNER_TEMP/scnet-assets/scnet-base.th" \
  --source "$RUNNER_TEMP/scnet-assets/SCNet-5d95bf96b19c3eede63248d171efeca8e3abb948" \
  --out-dir "$RUNNER_TEMP/scnet-export"
```

## Shape contract

For the 3 s fixture (132,300 samples), the exported graph is:

| Tensor | Shape |
| --- | --- |
| input `mix` | `[1, 2, 132300]` |
| output `stems` | `[1, 4, 2, 132300]` |

The four sources are `drums`, `bass`, `other`, `vocals`; the channel order is the
upstream model order. The graph is fixed-length because the upstream padding and
band splits are traced from the input length: re-run the export with
`--seconds N` for another length.

## What the export wrapper changes

The legacy exporter cannot translate `torch.stft(return_complex=True)`,
`torch.istft` or the complex `rfft`/`irfft` in `FeatureConversion`. The wrapper
therefore:

1. calls `torch.stft(return_complex=False)`, which maps to the ONNX `STFT` op;
2. replaces the dual-path `rfft`/`irfft` with equivalent real-valued MatMul DFT
   matrices for the fixed time length;
3. replaces `torch.istft` with a real-valued inverse DFT and explicit
   overlap-add using the same rectangular window as the upstream call.

This is numerically equivalent, not bit-exact: the recorded fp32 parity against
PyTorch is max abs 5.5e-4, mean abs 3.0e-5 on the deterministic fixture.

## int8 scope

`quantize_dynamic` is applied only to `MatMul` weights, with the DFT and
inverse-STFT MatMul constants excluded. Quantising every operator (including
LSTM) was measured to be numerically unusable, and quantising the DFT constants
amplified the error further. The exported int8 graph therefore has fp32
convolutions and fp32 FFT matrices; it is a partial int8 export, and its parity
is recorded in the manifest rather than claimed as a quality result.

## Web inference harness

The ONNX Runtime Web harness lives in the browser demo:
[`demo/drum-converter-browser/src/scnet.js`](../../demo/drum-converter-browser/src/scnet.js),
with the probe at `tools/scnet_probe.mjs` and regression tests at
`test/scnet.test.mjs`. It reuses the demo's checksum-verified session seam, runs a
deterministic 3 s stereo clip and asserts the finite `[1, 4, 2, 132300]` output
and 3 s duration in WASM. Latency and memory are single-run samples, not device
claims; the `SCNet web harness` CI job (#184) runs the harness and probe against
the exported fp32 artifact and publishes the probe JSON in its job summary. The
probe verifies the pinned export digest (or `--sha256`) rather than the file's
own digest. The evidence is
[`docs/research/records/2026-12-21-scnet-web-inference-harness.md`](../../docs/research/records/2026-12-21-scnet-web-inference-harness.md).

```bash
cd demo/drum-converter-browser
node tools/scnet_probe.mjs --model "$RUNNER_TEMP/scnet-export/scnet-base-3s-fp32.onnx"
```

## Not claimed

No separation quality, latency, browser compatibility or device envelope is
measured here. The checkpoint's MUSDB18-HQ training-data terms remain
unresolved.
