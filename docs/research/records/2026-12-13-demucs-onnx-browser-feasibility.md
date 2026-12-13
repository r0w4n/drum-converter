# Experiment: Demucs separation and ONNX/browser-local inference feasibility

- **Status:** complete (ONNX conversion: negative result; browser Demucs runtime unverified)
- **Owner / issue:** r0w4n/drum-converter issue #15
- **Date:** 2026-12-13
- **Related decision:** none yet

## Hypothesis

`htdemucs` can be separated on CPU, converted to ONNX, and run locally in a
browser (`onnxruntime-web`, WebAssembly backend) with acceptable model size,
latency and memory, and its code, weights and training data are licensed for
distribution in a static web application.

This is falsifiable: a failed ONNX export, or unclear redistribution terms,
falsifies the "can be converted and distributed" part even if separation works.

## Baseline

Unmodified reference: **Demucs 4.0.1** (`htdemucs`, PyTorch 2.15.0+cpu), the
default single Hybrid Transformer model, run on CPU. No earlier benchmark exists
in this repository, so the baseline is the PyTorch CPU run measured here:

- 3.0 s synthetic stereo mixture, 4 threads: **3.604 s** wall time, **1038 MiB**
  peak RSS (includes the Python/Torch interpreter).
- Pretrained weights: 84,141,911 bytes.

## Change

The single variable is **execution format**: export the same `htdemucs` graph to
ONNX and run it with `onnxruntime-web` in headless Chromium instead of PyTorch.
Everything else (weights, model, input signal, sample rate) is held fixed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Synthetic mixture (`make_test_signal.py`, seed 1234) | metadata in `logs/`; no third-party audio | Self-generated, no dataset licence | Development only |
| Separation model | `htdemucs` (Demucs 4.0.1) | weights `955717e8-8726e21a.th`, SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4` | Code MIT; weights terms unstated (see Licences) | Pretrained, not retrained |
| Transcription model | N/A | - | - | Out of scope |

No real recordings were used, so there is no development/validation/held-out
split and no recording-leakage risk in this experiment. The synthetic signal is
explicitly labelled synthetic.

### Model and architecture facts

- Model: `BagOfModels` wrapping one `HTDemucs` (Hybrid Transformer Demucs v4).
- Parameters: **41,984,456**.
- Weight file: **84,141,911 bytes** (80.2 MiB), downloaded from
  `https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th`.
- Sample rate 44,100 Hz, 2 audio channels, 4 stems (`drums`, `bass`, `other`, `vocals`).
- Training segment length: **7.8 s** (`39/5`).
- Measured CPU need for a 3 s clip: 1038 MiB peak RSS, 4 threads.

`htdemucs` was chosen over `htdemucs_ft` because it is the single (non
fine-tuned) default model: `htdemucs_ft` runs four models and is roughly 4x
slower with the same training data, which is the wrong trade-off for a first
feasibility probe.

## Parameters

- Signal: 44,100 Hz, stereo, 3.0 s, 120 BPM, seed 1234.
- Separation: `apply_model(model, mix, device="cpu", shifts=0, split=True,
  overlap=0.25)`; `torch.set_num_threads(4)`. `shifts=0` makes the run
  deterministic; defaults otherwise unchanged.
- ONNX export: fixed input `[1, 2, 132300]` (3 s), `do_constant_folding=True`.
  - Legacy TorchScript exporter, opset **17**.
  - Dynamo/`torch.export` exporter, opset **18**, `onnxscript` 0.7.2.
- Browser: `onnxruntime-web` **1.23.2**, WASM backend, `numThreads=1`,
  headless Chromium **158.0.8127.0**, no GPU flags.

## Execution environment

- Code commit: repository base `2d3f07b` (issue #15 implementation checkout).
- OS / hardware: Linux x86_64, 4 vCPU, 15 GiB RAM (CI runner; not user hardware).
- Browser and version: Chromium 158.0.8127.0, headless.
- Runtime: CPU only for PyTorch and ONNX probes; WebAssembly for the browser probe.
- Dependencies and versions: Python 3.14.4, `demucs==4.0.1`, `torch==2.15.0+cpu`,
  `torchaudio==2.11.1+cpu`, `torchcodec==1.0.0+cpu`, `onnx==1.23.2`,
  `onnxruntime==1.32.0`, `onnxscript==0.7.2`, `numpy==2.5.5`,
  `soundfile==0.14.0`; Node 24.22.3, `onnxruntime-web==1.23.2`,
  `puppeteer-core==24.34.0`. Full pin list: `research/demucs/requirements-cpu.txt`.
- Exact commands: see `research/demucs/README.md` and the raw logs.

## Reproducibility

- Random seeds: 1234 for the synthetic signal; `torch.manual_seed(0)` for the tiny
  browser-probe model. Demucs inference uses `shifts=0`.
- Number of runs and aggregation: one run each. Browser timings are single
  measurements with no warm-up or repeats, so they are indicative only.
- Raw artifacts and logs location: `research/demucs/logs/` (small text); full
  ONNX export logs, weights, separated audio and `node_modules` remain in
  `RUNNER_TEMP` and are not committed.
- Steps for another agent to reproduce: `research/demucs/README.md`.
- Known nondeterminism: CPU timing and memory vary per runner; ONNX exporter
  behaviour changes across PyTorch versions.

## Metrics

| Metric | Definition | Baseline (PyTorch) | Change (ONNX) | Delta |
| --- | --- | --- | --- | --- |
| Separation completes | Run finishes on 3 s mixture | Yes, 3.604 s | N/A - no ONNX model | - |
| Drums SI-SDR | Scale-invariant SDR vs synthetic drum component | 19.08 dB | N/A | - |
| Drumless SI-SDR | Scale-invariant SDR of `mix - drums_est` vs true non-drum | 14.62 dB | N/A | - |
| Residual drums | Projection of drumless output onto true drum component | -48.44 dB | N/A | - |
| ONNX export | Graph produced and loads | - | **Failed, both exporters** | - |
| ONNX file size | Bytes on disk | 84,141,911 (`.th`) | N/A | - |
| CPU latency | Wall time for 3 s input | 3.604 s | N/A | - |
| Peak memory | Max RSS | 1038 MiB | N/A | - |
| Browser WASM | Load and run in Chromium | - | Tiny model: load 803.1 ms, run 10.8 ms, exact output | Not Demucs |
| WebGPU | Measured GPU session | - | **Unvalidated** (`navigator.gpu` present, never run) | - |

Other stem SI-SDR values (bass -0.93 dB, other -38.68 dB, vocals -112.70 dB) are
**not meaningful quality results**: the synthetic components do not match
Demucs's source definitions, and the vocals ground truth is silence. They are
reported in `logs/separation-metrics.json` only for completeness.

## Regressions

No guard metric applies to the ONNX change because no ONNX model was produced.
The separation baseline itself was not compared against a prior benchmark
(none exists), so "no regression" is not claimed. Bass/other/vocals estimates
are weak on this synthetic clip, which is a limitation of the probe, not an
established model regression.

## Results

### 1. Separation run (measured)

The Demucs CLI could not load audio: `torchaudio` 2.11 requires `torchcodec`,
and `torchcodec` needs system FFmpeg shared libraries (`libavutil.so.*`) that are
not installed in the runner. The real model and weights were still used by
reading the WAV with `soundfile` and calling `demucs.apply.apply_model`:

```json
{"model": "htdemucs", "device": "cpu", "threads": 4, "input_seconds": 3.0,
 "wall_seconds": 3.604, "peak_rss_mib": 1038.0, "shifts": 0, "split": true, "overlap": 0.25}
```

Measured separation on the synthetic clip: drums SI-SDR **19.08 dB**, drumless
SI-SDR **14.62 dB**, residual drum energy **-48.44 dB** relative to the true drum
component. This shows the model does remove drums on a simple synthetic signal;
it is not a quality benchmark.

### 2. ONNX export (measured, negative)

Both exporters failed. No ONNX file was produced, so parity, ONNX size, ONNX
Runtime CPU latency and peak memory are **N/A**.

Legacy TorchScript exporter, opset 17:

```
torch.onnx.errors.SymbolicValueError: STFT does not currently support complex types
  [Caused by ... aten::stft ... demucs/spec.py]
```

The graph also contains data-dependent Python control flow (TracerWarnings for
`if mix.shape[-1] < training_length`, shape assertions in `hdemucs.pad1d`) that
cannot be traced faithfully.

Dynamo/`torch.export` exporter, opset 18 (after installing `onnxscript`):

```
torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode:
Could not guard on data-dependent expression Eq(u0, 1) ...
Caused by ... demucs/hdemucs.py", line 39, in pad1d
    assert (out[..., padding_left: padding_left + length] == x0).all()
torch.onnx._internal.exporter._errors.TorchExportError: Failed to export the model with torch.export.
```

The two failures are for different reasons: complex STFT in the legacy path,
and data-dependent shape guards in the dynamo path. A viable conversion would
need a rewritten model (real-valued STFT, removed data-dependent asserts), not
just a different opset flag.

### 3. Browser WASM (measured, but not Demucs)

Because no Demucs ONNX model exists, the browser probe ran a tiny deterministic
`Linear+ReLU` ONNX model to test whether the runtime itself works:

```json
{"userAgent": "... HeadlessChrome/158.0.0.0 ...", "webgpu_navigator_gpu_present": true,
 "backend_requested": "wasm", "load": true, "run": true,
 "load_ms": 803.1, "run_ms": 10.8, "output": [2, 6, 10],
 "expected_output": [2, 6, 10], "max_abs_error": 0}
```

`onnxruntime-web` WASM loads and runs an ONNX graph correctly in headless
Chromium. **This says nothing about Demucs**, which was never loaded there.
`navigator.gpu` exists in this Chromium, but no WebGPU session was created or
measured, so **WebGPU remains unvalidated**. No GPU support is inferred from the
WASM result.

## Licences

Separated by subject, with primary sources.

- **Demucs code:** MIT. Primary source:
  <https://github.com/facebookresearch/demucs/blob/main/LICENSE> (Copyright (c)
  Meta Platforms, Inc. and affiliates). MIT requires retaining the copyright and
  permission notice in distributions.
- **Pretrained weights:** the repository README says "Demucs is released under
  the MIT license", and the weights are downloaded from Meta's
  `dl.fbaipublicfiles.com` host. **No separate weight licence or model card was
  found.** Whether the MIT statement covers binary weights is unstated. This is
  a **blocking** uncertainty; do not assume MIT applies to the weights.
- **Training data:** `htdemucs` was trained on MUSDB HQ plus 800 extra songs
  (<https://github.com/facebookresearch/demucs>). MUSDB18-HQ is distributed
  "for educational purposes only" and "should not be used for any commercial
  purpose without the express permission of the copyright holders"; its
  components include MedleyDB (CC BY-NC-SA 4.0) and The Easton Ellises
  (CC BY-NC-SA 3.0), plus DSD100/Mixing Secrets and Native Instruments material.
  Primary sources:
  <https://zenodo.org/records/3338373> and
  <https://sigsep.github.io/datasets/musdb.html>. The provenance of the 800
  extra songs is not documented in the README. This is a **blocking** risk for a
  commercial product and needs legal review.
- **Test signal:** synthesised by this repository; no third-party audio.

Conclusion: code terms are clear (MIT, attribution required). Weight
redistribution and commercial use are **not clearly licensed** and must be
treated as blocking until reviewed by a lawyer.

## Limitations

- One 3 s synthetic clip is not representative of music; the separation numbers
  are a feasibility check, not quality evidence.
- Single run, no warm-up or repeats; CI CPU timings and memory are not user
  hardware results.
- Demucs 4.0.1 was pinned for this run; 4.1.0 was available and not evaluated.
- The ONNX failure is specific to `htdemucs` with these PyTorch/`onnxscript`
  versions; a rewritten model or future exporter could behave differently.
- The browser probe used a tiny model, so browser compatibility for Demucs is
  entirely unverified. WebGPU was not measured at all.
- Weight and training-data licences are unresolved.

## Adoption recommendation

**Investigate further; do not adopt yet.** Separation works on CPU, but the
ONNX/browser path is currently blocked and the redistribution terms are unclear.

Next steps, in order:

1. **Legal review** of pretrained-weight redistribution and the MUSDB18
   non-commercial training-data terms before any integration work.
2. Evaluate a **real-valued STFT rewrite** (or an existing maintained Demucs
   ONNX conversion) that also removes data-dependent assertions; re-run export
   and record parity (max absolute/relative error, correlation).
3. Only if export succeeds: measure ONNX size, ONNX Runtime CPU latency and peak
   memory, then run the actual model with `onnxruntime-web` WASM and, separately,
   WebGPU if a GPU session can genuinely be measured.
4. Separately, benchmark separation quality on a licensed dataset with
   SDR/SI-SDR, residual drums and non-drum damage before choosing Demucs.
