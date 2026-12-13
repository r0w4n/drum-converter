# Experiment: ADTOF transcription and ONNX/browser-local inference

- **Status:** complete
- **Owner / issue:** [#13](https://github.com/r0w4n/drum-converter/issues/13)
- **Date:** 2026-12-13
- **Related decision:** none yet (candidate remains unvalidated as a product choice)

## Hypothesis

ADTOF can transcribe drum audio into instrument/onset MIDI, be exported to ONNX
with numerical parity, and run under `onnxruntime-web` with the WASM backend at an
acceptable model size and latency, and its code and pretrained weights are
licensed for distribution in a static browser application.

The technical part is supported by the measurements below. The licensing part is
**not**: the code and weights are CC BY-NC-SA 4.0 (non-commercial) and the
training data has no stated licence. The hypothesis is therefore only partly
supported, and the distribution question is a blocking negative result.

## Baseline

The unmodified reference is the ADTOF repository at commit
`b3968fb332f69b65ee07c089fc62f436503755db` (2025-09-18, the only available
reference; the repository has no release tags) with its checked-in checkpoint
`adtof/models/Frame_RNN_adtofAll_0`. No prior transcription benchmark exists in
this repository, so there are no baseline metrics to compare against.

## Change

Single variable investigated: can the unmodified reference model be run, exported
to ONNX and loaded in a browser WASM runtime. No model or threshold was modified.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | none used (synthetic signal only) | n/a | n/a | n/a |
| Separation model | none | n/a | n/a | n/a |
| Transcription model | ADTOF `Frame_RNN` / `adtofAll` / fold 0 | commit `b3968fb…`; checkpoint data `sha256 ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index `sha256 3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` | CC BY-NC-SA 4.0 (repository) | pretrained, not re-split |

No dataset is used: the only audio is a synthesised pattern, so there is no
development/validation/held-out split to leak. No accuracy claim is made.

## Model facts

| Fact | Value | Source |
| --- | --- | --- |
| Architecture | 2 convolutional blocks (32/64 filters) + 3 bidirectional GRU (60 units) + dense sigmoid | `adtof/model/model.py`, `hyperparameters.py` |
| Parameters | 450,125 | `model.count_params()` in this run |
| Checkpoint size | ~5.42 MB (data 5,419,973 B + index 8,569 B) | `ls`/`sha256sum` |
| Input | `(batch, frames, 84 log-frequency bins, 1 channel)`, 100 frames/s, mono | model input shape + `mir.getDim` |
| Instrument classes | 5: GM 35 BD, 38 SD, 47 TT, 42 HH, 49 CY+RD | `config.LABELS_5`, `LABELS_5TXT` |
| Output | per-frame sigmoid activation per class; no velocity head | model output `(None, None, 5)` |
| Post-processing | per-class `madmom` `NotePeakPickingProcessor`, thresholds `[0.22, 0.24, 0.32, 0.22, 0.30]` | `peakPicking.py`, `hyperparameters.py` |
| Velocity | **not produced**; MIDI notes use a fixed velocity (100 in the harness) | dense output is class activation only |

## Parameters

- Frame rate 100 fps; FFT frame size 2048; 12 bands/octave, fmin 20 Hz, fmax 20 kHz.
- Peak-picking per class as above (`smooth=0, pre_avg=0.1, post_avg=0.01, pre_max=0.02, post_max=0.01, combine=0.02`).
- ONNX opset 17; deterministic random input for parity (`numpy` seed 0, shape `(1, 400, 84, 1)`).
- Browser input: deterministic `sin(0.01·t + 0.1·f)·0.5`, 400 frames.

## Licences

Primary sources were the repository `LICENSE`/`README`, PyPI package metadata and
the Zenodo API.

### ADTOF code, weights and training data

| Item | Terms | Primary source | Assessment |
| --- | --- | --- | --- |
| ADTOF code | CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike) | `github.com/MZehren/ADTOF` `LICENSE`, `README.md` | **Non-commercial and share-alike: blocking for a commercial product.** |
| Pretrained weights | Checked into the same repository under `adtof/models/`; the README licenses "the content of this repository" as CC BY-NC-SA 4.0 | same | **Blocking.** An ONNX conversion is plausibly an adaptation, so share-alike may apply to the converted model. |
| Training data | ADTOF datasets on Zenodo: `access_right: restricted`, no licence stated | `https://zenodo.org/api/records/10084510` (record 10084511, DOI 10.5281/zenodo.10084511) | **Unclear/blocking.** No licence and restricted access; the data was derived from rhythm-game charts whose copyright is not owned by the authors. |
| `setup.py` metadata | Classifier claims "GNU General Public License v3" | `setup.py` | **Inconsistent** with the CC BY-NC-SA `LICENSE`; treat the `LICENSE` file as authoritative but flag the conflict. |

### Runtime dependency licences

| Dependency | Version | Licence | Primary source |
| --- | --- | --- | --- |
| tensorflow | 2.22.0 | Apache-2.0 | PyPI metadata |
| keras / tf-keras | 3.16.0 / 2.22.0 | Apache-2.0 | PyPI metadata |
| madmom (git) | `27f032e` | BSD for source; bundled data/models CC BY-NC-SA | PyPI metadata + upstream `LICENSE` (only source code is used here) |
| librosa | 1.0.1 | ISC | PyPI metadata |
| numpy | 2.5.5 | BSD-3-Clause | PyPI metadata |
| pandas | 3.1.2 | BSD-3-Clause | PyPI metadata |
| scikit-learn | 1.10.0 | BSD-3-Clause | PyPI metadata |
| matplotlib | 3.11.2 | PSF-based matplotlib licence | PyPI metadata |
| pretty_midi | 0.2.11.post0 | MIT | PyPI metadata |
| mir_eval | 0.8.2 | MIT | PyPI metadata |
| jellyfish | 1.3.0 | No licence declared in metadata | PyPI metadata (verify upstream before shipping) |
| pyunpack | 0.3 | BSD | PyPI metadata |
| ffmpeg-python | 0.2.0 | Apache-2.0 (upstream) | upstream repository |
| beautifulsoup4 | 4.15.0 | MIT | PyPI metadata |
| onnx / tf2onnx | 1.23.2 / 1.17.0 | Apache-2.0 | PyPI metadata |
| onnxruntime | 1.32.0 | MIT | PyPI metadata |
| onnxruntime-web | 1.31.1 | MIT | npm package metadata |
| tapcorrect (listed by `setup.py`) | git | **No licence file** | upstream repository has no `LICENSE`; not installed because inference does not use it |

The dependency licences are compatible with a static browser app. The ADTOF code,
weights and training-data terms are the blockers.

## Execution environment

- Code commit: ADTOF `b3968fb332f69b65ee07c089fc62f436503755db`; this repository's
  base snapshot for issue #13.
- OS / hardware: Ubuntu CI runner, 4 vCPU, 15 GiB RAM, CPU only (no GPU).
- Browser: Chromium 158.0.8127.0, headless.
- Runtime: Python 3.14.4 CPU; browser WebAssembly (1 thread).
- Dependencies: see `research/adtof/requirements.lock.txt`.
- Exact commands: `research/adtof/README.md`.

## Reproducibility

- Random seeds: synthetic audio `numpy` seed 0; parity input seed 0.
- Runs and aggregation: 3 warm-up + 20 timed ONNX Runtime runs, median reported.
- Raw artifacts/logs: `research/adtof/logs/`; model weights and audio were kept
  outside the checkout and are not committed.
- Known nondeterminism: CPU thread scheduling and oneDNN kernel selection affect
  timing and last-bit floating point results.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| ONNX export | opset 17 export of the checkpoint | n/a | succeeded, 87 nodes | n/a |
| ONNX file size | bytes on disk | n/a | 1,817,549 B (~1.73 MiB) | n/a |
| Parity (max abs diff) | ONNX Runtime vs TensorFlow output, same input | 0 (TF reference) | 9.24e-07 | within float32 noise |
| Parity (mean abs diff) | as above | 0 | 3.72e-08 | within float32 noise |
| CPU latency | median ONNX Runtime CPU, 400 frames (4 s audio) | n/a | 13.2 ms (13.1–22.8) | n/a |
| Peak RSS | process high-water mark | 957.6 MiB before session (TF loaded) | 989.4 MiB after runs | +31.8 MiB |
| Browser WASM load | onnxruntime-web session creation | n/a | success, ~20 ms wall clock | n/a |
| Browser WASM parity | max abs diff vs Python CPU output | 0 | 1.25e-06 | within float32 noise |
| Browser inference latency | — | n/a | **not measured** (virtual clock) | n/a |
| WebGPU | — | n/a | **not measured** (no GPU) | n/a |
| Transcription accuracy | precision/recall/F1 | n/a | **not measured** (synthetic only) | n/a |

## Regressions

N/A: no product baseline exists yet, so no guard metric was regressed.

## Results

**Measured (this run):**

- Inference runs on a synthetic 8 s pattern (32 events) and produces onset MIDI
  with the documented GM mapping. ADTOF emits class activations only; velocity is
  not predicted.
- ONNX export succeeds at opset 17 (87 nodes, 1.73 MiB) and matches TensorFlow
  within float32 noise.
- ONNX Runtime CPU runs 4 s of audio in a 13.2 ms median on the CI CPU.
- The exported model loads and runs under `onnxruntime-web` 1.31.1 in headless
  Chromium with the WASM backend and matches the Python output within 1.25e-06.

**Not measured / inferred:**

- Browser inference latency: the headless harness used Chromium's virtual time,
  which freezes the clock during synchronous inference, so the page reported
  ~0 ms. This is not a latency measurement. The Python CPU figure is the only
  measured latency and is not a user-hardware result.
- WebGPU: the runner has no GPU; explicitly unvalidated.
- Transcription accuracy and velocity: the signal is synthetic and there is no
  ground-truth dataset; no precision/recall/F1 or velocity error is claimed.
- Memory in the browser: not measured.

## Limitations

- Only one model variant (`Frame_RNN`, `adtofAll`, fold 0) and one synthetic
  signal were tested. Synthetic material cannot establish accuracy.
- Python 3.14 is not the version ADTOF was tested on (3.10). Inference required a
  `tf-keras` compatibility shim and a `madmom` git build; these are environment
  workarounds, not model changes.
- CI CPU timings do not represent user hardware or mobile browsers.
- The browser test ran single-threaded WASM without cross-origin isolation; the
  threaded WASM path and WebGPU are untested.
- Licensing conclusions are a technical reading of the published terms, not legal
  advice.

## Adoption recommendation

**Reject for product distribution as-is; technically feasible.** The pipeline
runs, exports cleanly and executes in the browser, but ADTOF's code and weights
are CC BY-NC-SA 4.0 and the training data has no stated licence. That is a
material licensing risk requiring legal review before any redistribution.

Next steps if the candidate is pursued:

1. Legal review of CC BY-NC-SA 4.0 for a static, non-commercial-or-commercial
   browser app, including whether ONNX conversion triggers share-alike.
2. Investigate a permissively licensed ADTOF reimplementation/weights (for
   example the PyTorch port mentioned in the upstream README) and re-check its
   weight provenance.
3. Only after licensing is resolved, benchmark transcription accuracy on a
   licensed dataset (depends on the dataset survey) and measure real browser
   latency/memory on target hardware, including WebGPU.
