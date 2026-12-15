# Experiment: minimal local audio-to-MIDI browser transcription demo with ADTOF

- **Status:** complete
- **Owner / issue:** [#60](https://github.com/r0w4n/drum-converter/issues/60)
- **Date:** 2026-12-14
- **Related decision:** none (demo prototype; ADTOF licensing remains blocking)

## Hypothesis

A static browser page can decode a local drum audio file, compute ADTOF's 84-bin
log-frequency features in JavaScript, run the exported ADTOF ONNX model with
`onnxruntime-web` WASM, peak-pick onsets and download a MIDI file, entirely
on-device - and the JS feature extraction can be measured against ADTOF's Python
(madmom) preprocessing instead of asserted.

Supported by the measurements below for the synthetic fixtures used. Musical
accuracy is **not** measured, and the licensing blocker from
[`2026-12-13-adtof-transcription-onnx-feasibility.md`](2026-12-13-adtof-transcription-onnx-feasibility.md)
is unchanged.

## Baseline

There is no prior browser pipeline in this repository. The unmodified references
are ADTOF's own preprocessing (madmom `SignalProcessor` → `FramedSignalProcessor`
→ `ShortTimeFourierTransformProcessor` → `LogarithmicFilteredSpectrogramProcessor`)
and the pinned ADTOF `Frame_RNN` / `adtofAll` / fold 0 checkpoint, both at ADTOF
commit `b3968fb332f69b65ee07c089fc62f436503755db`. The previous browser work
(#41) fed precomputed features to the model, so feature extraction from audio was
unmeasured.

## Change

Single implementation added: `demo/adtof-browser/`, a static prototype with

- Web Audio decoding, mono downmix and resampling to 44.1 kHz;
- a JS port of the madmom framing, Hann-windowed 2048-point FFT and 84-band
  logarithmic filterbank;
- local ONNX model loading, single-threaded WASM inference and per-class peak
  picking;
- a Standard MIDI File writer using the documented GM drum map and a fixed
  velocity, with progress, cancellation and error states.

No model, threshold or existing research record was modified.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | none (deterministic synthetic signals) | n/a | n/a | n/a |
| Separation model | none | n/a | n/a | n/a |
| Transcription model | ADTOF `Frame_RNN` / `adtofAll` / fold 0, exported to ONNX opset 17 (87 nodes) | ADTOF commit `b3968fb…`; local export `sha256 889f34f65d46d27d30019f4e9ca7876947c01cc5b4f6f05780bec4b666ca5754`, 1,817,507 bytes | CC BY-NC-SA 4.0 | pretrained, not re-split |

No dataset is used, so there is no development/validation/held-out split to leak.
The model is not committed; it was exported outside the checkout for these runs.

## Parameters

- 44.1 kHz mono; frame size 2048; hop 441 (100 fps); symmetric Hann window;
  FFT bins 0-1023 (Nyquist excluded); 12 bands/octave, fmin 20 Hz, fmax 20 kHz,
  A4 = 440 Hz, normalised triangular filters, unique bins.
- Feature fixture: 0.5 s signal = `0.4 sin(2π·220·n/fs) + 0.25 sin(2π·1234.5·n/fs)
  + 0.15 sin(2π·8000·n/fs)`, plus `+0.8` every 1500 samples, stored as float32.
- Feature tolerance: max absolute error ≤ `1e-4` and Pearson correlation
  ≥ `0.99999` (JS accumulates in float64, madmom in float32).
- Inference tolerance: max absolute difference ≤ `1e-4` against Python ONNX
  Runtime on identical features.
- Peak-picking thresholds `[0.22, 0.24, 0.32, 0.22, 0.30]`, strict local maximum,
  20 ms separation (simplified, not madmom).
- MIDI: GM pitches BD 35, SD 38, TT 47, HH 42, CY+RD 49; velocity 100; 50 ms notes;
  480 ticks/quarter at 120 bpm.

## Execution environment

- Code commit: base snapshot `21a21a7` for issue #60.
- OS / hardware: Ubuntu CI runner, 4 vCPU, 15 GiB RAM, CPU only, no GPU.
- Browser: Headless Chromium 158.0.8127.0 (`--no-sandbox --disable-gpu`).
- Runtime: browser WebAssembly via `onnxruntime-web` 1.31.1 (1 thread); Python
  CPU ONNX Runtime 1.32.0 for references.
- Dependencies: Node 24.22.3, npm 11.19.1; Python 3.14.4 with madmom
  `0.17.dev0` (commit `27f032e`), tensorflow-cpu 2.22.0, tf-keras 2.22.0,
  tf2onnx 1.17.0, onnx 1.23.2, onnxruntime 1.32.0, soundfile; puppeteer-core
  24.34.0.
- Exact commands:
  - `node --test test/*.test.mjs`
  - `python tools/make_parity_fixture.py`
  - `PYTHONPATH=/path/to/ADTOF TF_USE_LEGACY_KERAS=1 python tools/export_model.py model/adtof.onnx`
  - `python tools/make_inference_fixture.py model/adtof.onnx`
  - `CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs --seconds 30`

## Reproducibility

- Random seeds: none needed; all signals are deterministic formulas.
- Runs and aggregation: one feature-parity comparison over 50 frames × 84 bands;
  one browser inference parity run; one end-to-end run at 30 s (timings are a
  single run, not a median).
- Raw artifacts and logs: model, inference reference and browser dependencies
  were kept outside the checkout; the committed feature fixture is
  `demo/adtof-browser/test/fixtures/feature-parity.json`.
- Steps for another agent: follow `demo/adtof-browser/README.md` (install pinned
  npm dependencies, export the model, regenerate fixtures, run tests and the
  smoke test).
- Known nondeterminism: float32 accumulation order in the FFT/filterbank and in
  ONNX Runtime kernels; CPU scheduling affects the timings.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Feature frame count | frames for 0.5 s at 100 fps | madmom 50 | JS 50 | exact |
| Feature band count | filterbank output bins | madmom 84 | JS 84 | exact |
| Feature max abs error | over all frames/bands | 0 (float32 madmom is reference) | `2.384e-7` | within `1e-4` |
| Feature RMSE | over all frames/bands | n/a | `4.232e-8` | n/a |
| Feature correlation | Pearson over all values | 1 | `1.00000000` | within gate |
| Browser ONNX parity | max abs diff vs Python ORT, same features | 0 (Python ORT) | `2.086e-7` | float32 noise |
| Browser ONNX correlation | Pearson over 250 outputs | 1 | `0.99999999999979` | n/a |
| ONNX model size | bytes on disk | n/a | 1,817,507 (~1.73 MiB) | n/a |
| 30 s end-to-end | decode + features + model load + inference | n/a | 1.64 s | n/a |
| 30 s decode | Web Audio decode/downmix/resample | n/a | 0.04 s | n/a |
| 30 s features | 3000 frames × 84 bands in JS | n/a | 0.66 s | n/a |
| Model load | WASM session creation | n/a | 0.28 s | n/a |
| 30 s inference | WASM Frame_RNN run | n/a | 0.66 s | n/a |
| MIDI structure | header, track length, drum channel, GM pitches, velocity 100, note pairs | n/a | valid (test) | n/a |
| Transcription accuracy | precision/recall/F1 | n/a | **not measured** | n/a |
| Velocity error | n/a | n/a | **not applicable** (no velocity head) | n/a |

## Regressions

N/A: no product baseline exists yet, so no guard metric was regressed. The
previous research records were not edited.

## Results

**Measured (this run):**

- The JS feature extractor reproduces madmom's ADTOF preprocessing on the
  deterministic fixture: 50 frames, 84 bands, maximum absolute error
  `2.384e-7`, RMSE `4.232e-8`, correlation `1.0`. The first and last frames are
  zero-padded by madmom's centred framing and match as well.
- The locally exported ONNX model (87 nodes) runs under `onnxruntime-web` WASM
  in headless Chromium and matches Python ONNX Runtime on the same feature
  input: maximum absolute difference `2.086e-7`, correlation
  `0.99999999999979` over 250 outputs (50 frames × 5 classes).
- The full page flow (upload 30 s WAV → decode → features → model load →
  inference → onset list → MIDI blob) completes in 1.64 s on the CI CPU
  (decode 0.04 s, features 0.66 s, model load 0.28 s, inference 0.66 s).
- The MIDI writer produces a format-1 file at 480 ticks/quarter, tempo 500000 µs,
  a program change on channel 10, the documented GM pitches, velocity 100,
  50 ms note pairs and an end-of-track event. An independent parser in
  `test/midi.test.mjs` checks these properties, including an empty transcription.

**Not measured / inferred:**

- Musical accuracy: the only audio is a synthetic sine/impulse signal, so onset
  counts (for example 1666 onsets in the 30 s run) are meaningless musically and
  no precision/recall/F1 is claimed.
- Resampling parity: the feature fixture is already 44.1 kHz; browser resampling
  of other rates is not compared with madmom's ffmpeg path.
- WebGPU and threaded WASM: single-threaded WASM only; WebGPU remains
  unvalidated.
- Timing spread: the 30 s figures are a single run on a CI CPU, not a median.
- The exact ONNX serialisation hash differs from record #41's model because the
  export environment differs; parity here is between the local export and local
  Python ONNX Runtime, not a cross-environment claim.

## Limitations

- Synthetic material only: feature and inference parity exercise shape,
  alignment and numerics, not musical content.
- No separation: the mix is transcribed directly; no residual-drum or
  non-drum-damage metric exists.
- No velocity: ADTOF emits class activations only, so MIDI velocity is fixed.
- Simplified peak picking, not madmom's NotePeakPickingProcessor.
- One browser and one CPU class; no mobile or GPU coverage.
- The model cannot be committed: ADTOF code/weights are CC BY-NC-SA 4.0 and the
  training data has no stated licence. The demo is therefore not distributable
  as a product without resolving licensing.

## Adoption recommendation

**Adopt as the project's first working browser transcription demo; do not treat
it as a product.** The whole local pipeline now runs and its two numerical joins
(features and ONNX inference) are measured against Python references within
float32 noise. Next: replace the synthetic smoke signal with a licensed drum
recording for an accuracy baseline, implement madmom-equivalent peak picking,
and resolve ADTOF licensing before any distribution.
