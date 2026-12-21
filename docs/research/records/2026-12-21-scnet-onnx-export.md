# Experiment: SCNet base ONNX export (fp32 and int8)

- **Status:** complete
- **Owner / issue:** [r0w4n/drum-converter#139](https://github.com/r0w4n/drum-converter/issues/139)
- **Date:** 2026-12-21
- **Related decision:** [`ADR-0004-separation-model-strategy.md`](../decisions/ADR-0004-separation-model-strategy.md) (proposed)

## Hypothesis

The pinned SCNet base checkpoint can be exported to ONNX at a fixed input length with a verified checkpoint/source pin, a deterministic shape contract (`[1, 2, L]` in, `[1, 4, 2, L]` out), and a recorded fp32 numerical parity against the upstream PyTorch model. A weight-only int8 variant can be produced, but its parity must be recorded rather than assumed.

## Baseline

The unmodified upstream SCNet base model at commit `5d95bf96b19c3eede63248d171efeca8e3abb948`, loaded with the pinned checkpoint and run eagerly in PyTorch on the same deterministic 3 s fixture (`numpy.random.default_rng(0)` input, seed 0). Its output is `[1, 4, 2, 132300]` at 44.1 kHz.

No prior ONNX export of this checkpoint exists. Upstream publishes no ONNX file, and third-party exports were not validated.

## Change

Added `research/scnet/`: the pinned `metadata.json`, `export_onnx.py`, `requirements-cpu.txt`, offline contract tests and a README. The export wrapper replaces the non-exportable complex STFT/iSTFT/FFT operations with numerically equivalent real-valued operations while keeping the upstream encoder, separation network and decoder unchanged.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | None accessed | Not applicable: no audio dataset was read in this task | Not applicable | Not applicable |
| Separation code | `starrytong/SCNet` | Commit `5d95bf96b19c3eede63248d171efeca8e3abb948` | MIT | Not applicable |
| Separation model | SCNet base checkpoint | `scnet-base.th`, 42,434,545 B, SHA-256 `f8aff3bc8dd816aad392800d9d69519add719a2fbd22550af6f8cb2138d25ff5` | MIT for the weights per the author's statement; MUSDB18-HQ training data terms unresolved | Pretrained |
| Transcription model | None | Not applicable | Not applicable | Not applicable |

No development, validation or held-out audio split was touched. The checkpoint was downloaded to `$RUNNER_TEMP` and never committed.

## Parameters

- Upstream model config from `conf/config.yaml`: 4 sources, stereo, 44.1 kHz, STFT 4096/1024/4096 normalised, dims `[4, 32, 64, 128]`, bands `[0.175, 0.392, 0.433]`, strides `[1, 4, 16]`, kernels `[3, 4, 16]`, six dual-path RNN layers.
- Fixture: 3 s, 44.1 kHz, stereo, 132,300 samples, `numpy.random.default_rng(0)` standard normal input.
- ONNX opset 18, legacy TorchScript exporter (`dynamo=False`), input name `mix`, output name `stems`.
- fp32 parity gate: `atol=1e-3`, `rtol=1e-3` against the PyTorch output.
- int8: `onnxruntime.quantization.quantize_dynamic`, `QInt8`, per-channel, applied to `MatMul` only, excluding the 12 `FeatureConversion` MatMul nodes and the 2 inverse-STFT MatMul nodes.
- Defaults left unchanged: upstream model code, checkpoint, source order and sample rate.

## Execution environment

- Code commit: `ce6194d` (this task's checkout; the trusted workflow owns branches and commits)
- OS / hardware: Linux x86_64, 4 vCPU, 15 GiB RAM, Central AI Workflow runner
- Browser and version: none - no browser ran in this task
- Runtime: CPU (PyTorch eager and ONNX Runtime `CPUExecutionProvider`)
- Dependencies and versions: Python 3.14.4, `torch==2.16.0+cpu`, `onnx==1.23.2`, `onnxruntime==1.32.0`, `numpy==2.5.5`, `julius==0.2.8`, `PyYAML==6.0.4`
- Exact command(s): recorded under [Exact commands](#exact-commands).

## Exact commands

```bash
python3 -m venv "$RUNNER_TEMP/scnet-venv"
"$RUNNER_TEMP/scnet-venv/bin/pip" install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
"$RUNNER_TEMP/scnet-venv/bin/pip" install -r research/scnet/requirements-cpu.txt
"$RUNNER_TEMP/scnet-venv/bin/python" research/scnet/export_onnx.py \
  --checkpoint "$RUNNER_TEMP/scnet-assets/scnet-base.th" \
  --source "$RUNNER_TEMP/scnet-assets/SCNet-5d95bf96b19c3eede63248d171efeca8e3abb948" \
  --out-dir "$RUNNER_TEMP/scnet-export"
"$RUNNER_TEMP/scnet-venv/bin/python" -m unittest discover -s research/scnet/tests -v
```

## Reproducibility

- Random seeds: fixture input from `numpy.random.default_rng(0)`; no training or stochastic inference.
- Number of runs and aggregation: two export runs per variant on the same pinned environment; the second reproduced both ONNX SHA-256 values exactly. No aggregation needed.
- Raw artifacts and logs location: `$RUNNER_TEMP/scnet-export/` (about 219 MB of ONNX files plus `scnet-base-3s-export.json`). The manifest is the machine-readable evidence; the ONNX payloads are not committed.
- Steps for another agent to reproduce: run the commands above. The script re-downloads the checkpoint and pinned source into `$RUNNER_TEMP/scnet-assets` if they are absent, verifies both against `metadata.json`, exports, and fails if the shapes or fp32 parity gate do not match.
- CI reproduction: the `SCNet export` job in `.github/workflows/ci.yml` runs the 13 contract tests and the full export (shape and fp32 parity assertions) with the pinned CPU dependencies. It is path-filtered to changes under `research/scnet/**` or the workflow file, and caches the verified checkpoint/source download. The [run for commit `e0aa64e`](https://github.com/r0w4n/drum-converter/actions/runs/50876212443) passed in 54 s and reproduced the recorded fp32 (`c87caaf0...`) and int8 (`5aa9947e...`) ONNX SHA-256 values exactly.
- Known nondeterminism: ONNX serialization and dynamic quantization are not byte-deterministic across dependency versions, so the recorded ONNX SHA-256 values are evidence from this run, not a pin. The checkpoint and source file hashes are the stable pins. Google Drive content can change, but the checkpoint hash check fails closed if it does.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Checkpoint size / hash | Bytes and SHA-256 of `scnet-base.th` | Recorded by the earlier exploration record | 42,434,545 B / `f8aff3bc8dd816aad392800d9d69519add719a2fbd22550af6f8cb2138d25ff5` | Verified again by `export_onnx.py` |
| Parameter count | Sum of state-dict elements | Paper reports 10.08 M | 10,578,768 | Consistent with the paper's rounded figure |
| fp32 ONNX size | Serialized bytes | No prior export | 110,999,670 B, SHA-256 `c87caaf0d37e1fe8cc346bc864d50b5b339d622c38d2fa6ca23ab52ace5c6e0c` | First measured export |
| int8 ONNX size | Serialized bytes | No prior export | 108,433,532 B, SHA-256 `5aa9947e67dd30b4c718a72630639d720a795b9afe65eac79e0c60553e5952b5` | 2,566,138 B smaller |
| Input shape | ONNX graph input | PyTorch `[1, 2, 132300]` | `mix` `[1, 2, 132300]` | Exact match |
| Output shape | ONNX Runtime output | PyTorch `[1, 4, 2, 132300]` | `stems` `[1, 4, 2, 132300]` for fp32 and int8 | Exact match |
| fp32 parity | ONNX Runtime vs PyTorch on the fixture | Same model | Max abs 5.5e-4, mean abs 3.0e-5 | Passes the 1e-3 gate |
| int8 parity | int8 vs fp32 ONNX Runtime | fp32 export | Max abs 0.146, mean abs 0.00498, max relative to fp32 peak 4.05% | Recorded; not a quality claim |
| Separation quality | SI-SDR / SDR on MDB Drums | Open-Unmix and Demucs baselines in earlier records | Not measured | No comparison |
| Latency / peak memory | Browser or CPU inference time and memory | Open-Unmix browser baseline | Not measured | No comparison |

## Regressions

None observed. No product code, model or pipeline changed; this task adds research scripts and metadata only. The int8 parity figure is a property of the new artifact, not a regression of an existing guard metric.

## Results

- The checkpoint verifies at 42,434,545 B with the pinned SHA-256, and the pinned source files verify against the hashes in `metadata.json`.
- The upstream PyTorch model produced `[1, 4, 2, 132300]` for the 3 s fixture.
- The fp32 ONNX export produced the same output shape in ONNX Runtime with max abs error 5.5e-4 and mean abs error 3.0e-5 against PyTorch, within the recorded tolerance.
- The int8 export ran and produced the same output shape, with max abs error 0.146 against the fp32 export (4.05% of the fp32 peak). This is recorded, not presented as acceptable separation quality.
- The legacy exporter required a real-valued rewrite: `torch.stft(return_complex=True)`, `torch.istft` and `rfft`/`irfft` are not supported by the TorchScript ONNX exporter. The dynamo exporter was attempted three times (3 s and 1 s fixtures) and did not finish within the runner's five-minute project-check budget, so it is not the recorded path.
- Full-operator int8 quantization was measured to be numerically unusable (relative error in the thousands for the default scope) and quantizing the DFT MatMul constants worsened the error. The recorded int8 scope therefore stays conservative and partial.
- The path-filtered CI job reproduced the export on a GitHub Actions runner: 13/13 contract tests and the shape/parity checks passed, and the fp32 and int8 ONNX SHA-256 values matched this record exactly.

## Limitations

- Only the 3 s fixed-length graph was exported. The upstream padding and sparse-band splits are traced from the input length, so another chunk length needs a new export; this record does not claim the 30 s product chunk.
- No browser, `onnxruntime-web`, WebGPU, memory or latency measurement was made.
- No separation quality was measured. The int8 parity number says nothing about perceptual or SI-SDR quality, and the int8 artifact is only partially quantized (convolutions and FFT matrices remain fp32).
- The export used `torch==2.16.0+cpu`, while upstream pins `torch==2.8.0`. The graph is guarded by shape and parity checks, but byte-level output can differ with the PyTorch version.
- The checkpoint's MUSDB18-HQ training-data terms remain unresolved, the same class of risk as the Open-Unmix weights.
- Only the base checkpoint was exported; SCNet-large was not downloaded or exported.

## Adoption recommendation

Use this export as the pinned baseline for the next SCNet steps (browser runtime and MDB Drums quality). Do not adopt the int8 artifact for the product until its separation quality is measured; the fp32 export is the reference artifact. Re-export at the product chunk length before any browser memory or latency work, and keep the checkpoint/source hashes as the reproducibility contract rather than the ONNX byte hashes.
