# Experiment: SCNet ONNX Runtime Web synthetic-clip inference harness

- **Status:** complete
- **Owner / issue:** [r0w4n/drum-converter#140](https://github.com/r0w4n/drum-converter/issues/140)
- **Date:** 2026-12-21
- **Related decision:** [`ADR-0004-separation-model-strategy.md`](../decisions/ADR-0004-separation-model-strategy.md) (proposed)

## Hypothesis

The SCNet base ONNX export from
[`2026-12-21-scnet-onnx-export.md`](2026-12-21-scnet-onnx-export.md) can be loaded
through the existing integrity-checked ONNX session seam in the browser demo and
run in `onnxruntime-web` on a deterministic 3 s stereo synthetic clip, producing a
finite `[1, 4, 2, 132300]` output whose implied duration is exactly 3 s. Latency
and WASM memory can be recorded from that run as runner numbers, without claiming
anything about a device.

## Baseline

The existing browser demo seam (`loadModel` in
`demo/drum-converter-browser/src/separation.js`) verifies a model's SHA-256
against a manifest entry before creating a WASM `InferenceSession`. It was used
only for the Open-Unmix drums core and ADTOF, whose input contracts are
spectrogram/mask and feature tensors; no SCNet graph had been loaded by
`onnxruntime-web`, and no web inference harness existed for it.

The reference artifact is the fp32 SCNet export from the preceding record:
110,999,670 B, SHA-256
`c87caaf0d37e1fe8cc346bc864d50b5b339d622c38d2fa6ca23ab52ace5c6e0c`, with
declared input `mix` `[1, 2, 132300]` and output `stems` `[1, 4, 2, 132300]`.

## Change

Added `src/scnet.js`, a harness that:

- generates the deterministic 3 s / 44.1 kHz / stereo clip
  (`makeSyntheticClip`, seed 1234);
- loads the graph through the existing `loadModel` seam (the seam now takes
  optional `role`/`label` so a non-Open-Unmix model is described correctly);
- asserts the session interface is exactly `mix` -> `stems`, then runs one
  `session.run({mix: float32[1,2,132300]})` and asserts the output name, exact
  shape, data length, every value finite and the 3 s duration;
- reports load/inference/wall time and WASM linear-memory high-water, each
  report carrying an explicit `deviceClaim: false` measurement label.

Added `tools/scnet_probe.mjs` (CLI over the harness, JSON report),
`test/scnet.test.mjs` (contract, seam and WASM regression tests), and a
`synthetic-models.mjs` graph builder whose `Reshape`+`Expand` graph has the SCNet
shape contract so the real `onnxruntime-web` WASM path is tested without the
111 MB weights.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | None accessed | Not applicable: the clip is deterministic synthetic audio, not a dataset | Not applicable | Not applicable |
| Separation model | SCNet base, fp32 ONNX | 110,999,670 B, SHA-256 `c87caaf0d37e1fe8cc346bc864d50b5b339d622c38d2fa6ca23ab52ace5c6e0c` | MIT for the weights per the author's statement; MUSDB18-HQ training-data terms unresolved | Pretrained |
| Separation model | SCNet base, partial-int8 ONNX | 108,433,532 B, SHA-256 `5aa9947e67dd30b4c718a72630639d720a795b9afe65eac79e0c60553e5952b5` | Same as fp32 | Pretrained |
| Transcription model | None | Not applicable | Not applicable | Not applicable |

No development, validation or held-out audio was read. The ONNX files are
scratch artifacts under `$RUNNER_TEMP`/`/tmp` and are never committed.

## Parameters

- Clip: 3 s, 44,100 Hz, 2 channels, 132,300 samples per channel, channel-major
  float32, deterministic LCG seed 1234 with two sines and 1% noise.
- Graph contract: input `mix` `[1, 2, 132300]`; output `stems`
  `[1, 4, 2, 132300]`; source order `drums`, `bass`, `other`, `vocals`.
- Assertions: exact dims, data length `4 * 2 * 132300 = 1,058,400`, every value
  finite, duration `132300 / 44100 = 3 s`.
- Runtime: `onnxruntime-web` 1.23.2, WASM execution provider, one thread,
  `graphOptimizationLevel: "all"`.
- Model integrity: SHA-256 verified against the seam before session creation.
  The probe and the opt-in test use the export-manifest digests pinned in
  `SCNET_EXPORT_SHA256` (fp32
  `c87caaf0d37e1fe8cc346bc864d50b5b339d622c38d2fa6ca23ab52ace5c6e0c`, int8
  `5aa9947e67dd30b4c718a72630639d720a795b9afe65eac79e0c60553e5952b5`), never the
  digest of the file being verified. `--sha256` / `SCNET_ONNX_SHA256` override
  them for another artifact.
- Defaults left unchanged: the exported graph, checkpoint, source order, sample
  rate and the Open-Unmix/ADTOF code paths.

## Execution environment

- Code commit: `956b754` base checkout plus this task's working-tree changes
  (the trusted workflow owns branches and commits)
- OS / hardware: Linux x86_64, 4 vCPU, 15 GiB RAM, Central AI Workflow runner
  (CI infrastructure; this local run predates the #184 CI job)
- Browser and version: none - headless Node.js, no browser
- Runtime: WebAssembly, single thread (CPU execution provider inside WASM)
- Dependencies and versions: Node.js v24.24.0, `onnxruntime-web` 1.23.2; export
  used Python 3.14.4, `torch==2.16.0+cpu`, `onnx==1.23.2`, `onnxruntime==1.32.0`,
  `numpy==2.5.5`, `julius==0.2.8`, `PyYAML==6.0.4`
- Exact command(s): recorded under [Exact commands](#exact-commands)

## Exact commands

```bash
# Export the pinned model (already recorded for #139; repeated here to get the
# artifact this harness consumes).
python3 -m venv /tmp/opencode/scnet-venv
/tmp/opencode/scnet-venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
/tmp/opencode/scnet-venv/bin/pip install -r research/scnet/requirements-cpu.txt
/tmp/opencode/scnet-venv/bin/python research/scnet/export_onnx.py \
  --out-dir /tmp/opencode/scnet-export --cache-dir /tmp/opencode/scnet-assets

# Harness regression tests, including the real onnxruntime-web WASM contract run.
cd demo/drum-converter-browser
npm ci
node --test test/scnet.test.mjs

# Real exported model through the harness (opt-in; weights are not committed).
SCNET_ONNX=/tmp/opencode/scnet-export/scnet-base-3s-fp32.onnx \
  node --test --test-name-pattern="exported SCNet model" test/scnet.test.mjs

# Latency/memory probe (one sample per variant; the CI job publishes the fp32
# probe JSON in its job summary).
node tools/scnet_probe.mjs \
  --model /tmp/opencode/scnet-export/scnet-base-3s-fp32.onnx \
  --json-out /tmp/opencode/scnet-web-fp32.json
node tools/scnet_probe.mjs \
  --model /tmp/opencode/scnet-export/scnet-base-3s-int8.onnx \
  --variant int8 \
  --json-out /tmp/opencode/scnet-web-int8.json
```

## Reproducibility

- Random seeds: clip seed 1234; the model is deterministic inference with no
  sampling.
- Number of runs and aggregation: the probe runs once per variant; its timings
  are a single sample; the #184 CI job summary publishes them and they are not
  stabilised metrics (see Limitations).
- Raw artifacts and logs location: `/tmp/opencode/scnet-export/` (ONNX files plus
  the export manifest) and `/tmp/opencode/scnet-web-{fp32,int8}.json`; not
  committed.
- Steps for another agent to reproduce: run the commands above. The export
  reproduces the recorded fp32/int8 SHA-256 values, and the probe fails when the
  shape, finiteness or duration assertion fails.
- Known nondeterminism: wall-clock latency and WASM linear memory depend on the
  runner, JIT warm-up, thread scheduling and ONNX Runtime version. ONNX
  serialization is not byte-deterministic across dependency versions (recorded
  in the export record); the checkpoint/source hashes and shape/parity checks are
  the stable contract.

## Metrics

Latency and memory are not copied here as fixed metrics. Since #184 a
path-filtered `SCNet web harness` CI job runs this harness and the probe against
the exported fp32 artifact and publishes the probe JSON (load, inference and
wall time plus WASM linear memory) in its job summary. Those summary numbers are
the CI numbers the issue accepts: one sample per run, never device claims. The
local implementation run is not quoted as a CI number.

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Input shape | `session.run` input dims | No prior SCNet web run | `[1, 2, 132300]` | Contract match |
| Output shape | Runtime output dims | No prior SCNet web run | `[1, 4, 2, 132300]` fp32 and int8 | Contract match |
| Output duration | Samples / 44,100 | No prior SCNet web run | 3.0 s | Contract match |
| Finiteness | Every output element `Number.isFinite` | No prior SCNet web run | All 1,058,400 values finite | Pass |
| Output range | Min / max over the output | No prior SCNet web run | fp32 -0.3923 / 0.3645; int8 -0.3915 / 0.3633 | Recorded, not a quality metric |
| Model size | ONNX bytes | No prior SCNet web run | 110,999,670 B fp32; 108,433,532 B int8 | From the export record |
| Session load | `performance.now()` around the seam + session creation | No prior SCNet web run | In the `SCNet web harness` job summary (CI) | Single sample per run; not a device claim |
| Inference | `performance.now()` around one `session.run` | No prior SCNet web run | In the `SCNet web harness` job summary (CI) | Single sample per run; not a device claim |
| WASM linear memory | High-water `WebAssembly.Memory.buffer.byteLength` | No prior SCNet web run | In the `SCNet web harness` job summary (CI) | Single sample per run; not RSS and not a device claim |
| Separation quality | SI-SDR / SDR on MDB Drums | Open-Unmix and Demucs baselines in earlier records | Not measured | No comparison |
| Browser / device compatibility | Chrome/Firefox/Safari, mobile, GPU | Existing browser records for other models | Not measured | No claim |

## Regressions

None observed. `npm test` in `demo/drum-converter-browser` ran 92 tests: 91
passed, 1 was skipped (the opt-in real-model test when `SCNET_ONNX` is unset and
`SCNET_REQUIRE_ONNX` is not `1`), 0 failed. The `loadModel` change only adds
optional `role`/`label` parameters with the previous values as defaults, and the
existing separation tests still pass.

## Results

- The harness loaded the real exported fp32 SCNet graph through the existing
  checksum-verified seam in `onnxruntime-web` WASM and produced a finite
  `[1, 4, 2, 132300]` output, i.e. exactly 3 s at 44.1 kHz. The partial-int8
  graph produced the same contract.
- Latency and WASM memory are published by the `SCNet web harness` CI job
  summary as one sample per run. They are CI numbers, not device claims, and are
  not repeated here as if they were stable.
- The output range is about ±0.39 for the synthetic standard-ish input. It is
  reported only to show the tensor is populated with finite values; it is not a
  separation-quality measurement.
- The WASM regression test also runs a synthetic `Reshape`+`Expand` graph with
  the same interface, so `npm test` exercises the real `onnxruntime-web` path
  even when the weights are absent. That run took 184 ms in the focused test.

## Limitations

- One runner, one run per variant. No repeat, median or percentile, so the CI
  job summary's latency and memory figures are a single sample, not a metric
  with spread.
- WASM linear memory is the observable high-water of the runtime's memory, not
  process RSS, and Node.js heap is not the browser's JS heap. The WASM
  linear-memory number in the job summary is not comparable to the browser
  records for Open-Unmix/ADTOF.
- No browser, WebGPU, WebNN, multi-thread or mobile/device run. The label
  `deviceClaim: false` is part of every report for this reason.
- The graph is fixed-length (3 s), so this record says nothing about the 30 s
  product chunk or about chunking.
- No separation quality, residual-drums or non-drum damage was measured. The
  four stems are only checked for shape, duration and finiteness.
- The checkpoint's MUSDB18-HQ training-data terms remain unresolved.
- The `SCNet web harness` CI job added in #184 consumes the fp32 artifact from
  the path-filtered SCNet export job and sets `SCNET_REQUIRE_ONNX=1`, so the
  real-model assertion fails rather than skips when the artifact is missing, and
  the probe verifies the pinned export digest. The job summary is a single-run
  sample on a GitHub-hosted runner: no repeat, median or spread, and WASM linear
  memory is not process RSS or browser JS heap. Locally the real-model assertion
  remains opt-in (`SCNET_ONNX`); an explicitly requested path that does not exist
  is always a failure.

## Adoption recommendation

Keep this as a research harness, not a product runtime. It proves the exported graph executes in ONNX Runtime Web WASM with the expected finite output contract and gives a reproducible place to record runner numbers, now wired as the `SCNet web harness` CI job. Its summary numbers are single-run samples, so none should be quoted as device performance. The next SCNet step (4/4) should measure separation quality on MDB Drums and compare it with Open-Unmix before any product integration decision.
