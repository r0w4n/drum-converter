# Experiment: Open-Unmix full browser pipeline parity and MDB drum quality

- **Status:** in progress (full-pipeline JavaScript DSP parity measured against the pinned Python reference; browser cost and 11-track quality not completed in this bounded run)
- **Owner / issue:** [r0w4n/drum-converter#72](https://github.com/r0w4n/drum-converter/issues/72)
- **Date:** 2026-12-15
- **Related decision:** [`ADR-0004-separation-model-strategy.md`](../decisions/ADR-0004-separation-model-strategy.md)
  (proposed; Option D, bounded experiment), [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)
  (proposed; budgets B1-B6). **No model is adopted by this record.**
- **Code and logs:** [`research/separation-strategy/`](../../../research/separation-strategy/)
- **Prior evidence:** [`2026-12-14-separation-alternatives-browser-viability.md`](2026-12-14-separation-alternatives-browser-viability.md),
  [`2026-12-14-mdb-drums-full-test-split-alignment-production.md`](2026-12-14-mdb-drums-full-test-split-alignment-production.md)

## Hypothesis

The Open-Unmix drums-only **full** pipeline - STFT, spectrogram-model mask and
iSTFT/Wiener reconstruction, not just the LSTM graph - can be reimplemented in
plain JavaScript and reproduce the pinned Python Open-Unmix output within the
B5 parity gate of ADR-0003 (>= 40 dB SNR, or maximum absolute error within
float32 noise), while its browser cost stays within B2 and B3b. This is
falsifiable: a stage that falls below the gate, or a browser cost over budget,
falsifies it for that stage.

## Baseline

Recorded, not re-run here: the previous separation-alternatives record measured
only the **drums core LSTM graph** in `onnxruntime-web`:

| Baseline (core graph only) | Value | Source |
| --- | --- | --- |
| Drums ONNX size (fixed 130 frames) | 35,637,614 B | separation-alternatives record |
| WASM load, 1 thread | 914.4 +/- 17.9 ms | same |
| WASM inference, 3 s clip, 1 thread | 87.8 +/- 0.4 ms | same |
| WASM memory after run | 134.5 MB | same |
| Core parity vs PyTorch | 129.36 dB SNR | same |
| Full-pipeline browser cost | not measured | same (named limitation) |

The Python reference for this record is the pinned `umxhq` separator itself
(`openunmix` 1.3.0, all four targets, `niter=1`, `wiener_win_len=300`,
`filterbank="torch"`), run fresh on the shared 3 s clip.

## Change

The single changed variable is the **scope of the JavaScript implementation**:
the full separator DSP is implemented in
[`research/separation-strategy/js/dsp.mjs`](../../../research/separation-strategy/js/dsp.mjs)
(radix-2 FFT, reflect-padded Hann STFT, magnitude, the Wiener/EM post-processing
ported from `openunmix.filtering`, and torch-compatible iSTFT), driven by
per-target ONNX core models exported with a **dynamic frame axis**. Input clip,
sample rate, window, hop, target order and metric definitions are unchanged from
the Python reference.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Signal | Shared synthetic mixture (`make_test_signal.py`, seed 1234) | 3.0 s, 44.1 kHz, stereo, 132,300 samples; 30 s variant generated for cost | Self-generated, no third-party audio | Development only |
| Separation model | Open-Unmix `umxhq`, `openunmix==1.3.0` | Four `.pth` files, 35,637,796 B each (size matches the prior record; SHA-256 not re-verified this run) | Code MIT; `umxhq` weights MIT (Zenodo 3370489); trained on MUSDB18-HQ (non-commercial terms) | Pretrained, not retrained |
| ONNX graphs | drums/bass/other/vocals core models, opset 17, dynamic frames | drums 35,637,624 B; bass 35,637,622 B; other 35,637,624 B; vocals 35,637,626 B | Derived weights | Not committed |
| Real-acoustic material | MDB Drums (MedleyDB subset), commit `b29e2d6` | Archive SHA-256 `e797b2c8548e62433b8dcc2cecf018c23c441ece238b2ab086a6466e34abc0e3` verified; audio extracted outside the checkout | CC BY-NC-SA 4.0 | MIREX 2017 test subset |

The synthetic clip has no train/validation/held-out split and no leakage risk.
The MDB audio was fetched and checksum-verified but no quality evaluation ran,
so no MDB result is claimed here.

## Parameters

- Signal: 44,100 Hz, stereo, 3.0 s for parity; 30 s variant prepared for cost.
- Open-Unmix: `umxhq`, targets `drums bass other vocals`, `niter=1`,
  `wiener_win_len=300`, `filterbank="torch"`, `n_fft=4096`, `n_hop=1024`,
  periodic Hann window, `center=True`, `pad_mode="reflect"`, eval mode.
- Wiener: `softmask=False`, `residual=False`, `eps=1e-10`, `scale_factor=10`.
- JavaScript DSP runs in Float64; only ONNX input/output is Float32.
- Python reference threads: 4. Browser probe targets `onnxruntime-web` WASM with
  `numThreads=1` and `--disable-gpu`.

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM (not user
  hardware).
- Python 3.14.4, `openunmix==1.3.0`, `torch==2.15.0+cpu`,
  `torchaudio==2.11.1+cpu`, `onnx==1.23.2`, `onnxruntime==1.32.0`,
  `numpy==2.5.5`, `soundfile==0.14.0`, `tqdm==4.70.1`.
- Node 24.22.3 for the JavaScript parity harness; Chromium available for the
  browser harness.
- Exact commands: [`research/separation-strategy/README.md`](../../../research/separation-strategy/README.md).

## Reproducibility

- Seeds: 1234 for the signal; Open-Unmix inference is deterministic in eval mode.
- Runs: one Python reference run (3 s, four targets, with ONNX export) and one
  Node parity run of the complete JS pipeline. Browser and quality runs: zero.
- Aggregation: parity is reported per stage; there is one run per stage, so no
  spread is claimed.
- Raw artifacts: [`research/separation-strategy/logs/`](../../../research/separation-strategy/logs/)
  (small JSON). Weights, ONNX models, audio and `node_modules` stay outside the
  checkout or are gitignored.
- Known nondeterminism: the Python reference is float32 while the JS DSP is
  float64; WASM float32 rounding differs from CPU PyTorch kernels; wall times
  vary per runner.

## Metrics

Parity is computed elementwise between the JS stage output and the Python
fixture: SNR (scale-sensitive), SI-SDR (scale-invariant after projecting onto
the reference) and maximum absolute error. The gate is the B5 rule: SI-SDR at
least 40 dB. iSTFT is measured twice: once as the final stem stage, and once as
an isolated stage that feeds the *reference* Wiener output through the JS iSTFT,
so a waveform error is attributed to the transform rather than the EM.

| Metric | Definition | Baseline (core) | Change (full pipeline) | Delta |
| --- | --- | --- | --- | --- |
| STFT parity | JS STFT vs Python `torch.stft` | not measured | 135.59 dB SI-SDR | new measurement |
| Magnitude parity | JS magnitude vs `complexnorm` | not measured | 138.23 dB SI-SDR | new measurement |
| Model-mask parity | ORT core output vs PyTorch | 126.17 dB SI-SDR | not re-measured in the browser | browser run not completed |
| Wiener parity | JS EM vs `filtering.wiener` | not measured | 63.28-81.93 dB SI-SDR | new measurement |
| iSTFT parity | JS iSTFT vs `torch.istft` | not measured | 120.75-138.67 dB SI-SDR | new measurement |
| Stem parity | JS stems vs Python stems | not measured | 66.65-87.02 dB SI-SDR | new measurement |
| Browser load / inference / WASM memory | ADR-0003 B2/B3b/B4 | core only: 914 ms / 88 ms / 134.5 MB | not measured | blocked this run |
| MDB drums/drumless/residual/LSD | `drum_bench.metrics` | Demucs 11-track row exists | not measured | not run |
| ADTOF macro F1 (mixture vs stem) | transcription comparison | Demucs rows exist | not measured | not run |

## Parity results (measured)

Node harness, 3 s clip, four targets, `niter=1`, `wiener_win_len=300`, exact
float32 Python model outputs used as the stub ONNX runner. The Python reference
is float32; the JS DSP is float64.

| Stage | SI-SDR (dB) | Max abs error | Gate |
| --- | --- | --- | --- |
| stft | 135.59 | 1.19e-05 | pass |
| magnitude | 138.23 | 1.43e-05 | pass |
| wiener_drums | 64.38 | 1.55e-01 | pass |
| wiener_bass | 81.93 | 1.26e-02 | pass |
| wiener_other | 72.59 | 2.45e-02 | pass |
| wiener_vocals | 63.28 | 1.03e-02 | pass |
| istft_drums | 138.67 | 8.07e-08 | pass |
| istft_bass | 137.57 | 3.00e-08 | pass |
| istft_other | 132.75 | 1.97e-08 | pass |
| istft_vocals | 120.75 | 9.48e-09 | pass |
| stem_drums | 71.27 | 9.35e-05 | pass |
| stem_bass | 87.02 | 7.84e-06 | pass |
| stem_other | 77.40 | 1.37e-05 | pass |
| stem_vocals | 66.65 | 1.54e-05 | pass |

Every stage clears the 40 dB gate; the worst is `wiener_vocals` at 63.28 dB.
The large `wiener_drums` maximum absolute error (0.155) occurs on spectrogram
values whose magnitude is up to ~110, so it is a relative error near 1e-3, not a
waveform error: the reconstructed stem maximum absolute error is 9.35e-05.
The final stems are better than the Wiener stage because iSTFT averages 130
overlapping frames.

Documented tolerance: a stage passes when its SI-SDR is at least 40 dB (B5).
The measured worst case is 23 dB above that, so the tolerance has a wide margin.
The residual difference is dominated by the float32 Python reference, not by the
JS DSP: the isolated iSTFT of the reference spectrogram already reproduces the
reference stem at 120-139 dB.

## Regressions

- No guard metric was measured on the full pipeline beyond parity, so no
  regression can be claimed or excluded from this run.
- The one observed limitation is that stem parity (66-87 dB) is lower than
  isolated iSTFT parity (121-139 dB); this is expected because the stem also
  inherits the float32 Wiener difference, and it stays far above the gate.
- Browser and quality regressions against Demucs are **unknown**: those runs did
  not execute.

## Results

**Measured:**

- The full four-target Open-Unmix DSP pipeline (STFT, magnitude, Wiener/EM,
  iSTFT) is implemented in plain JavaScript and matches the pinned Python
  reference at every stage: STFT 135.6 dB, magnitude 138.2 dB, Wiener
  63.3-81.9 dB, iSTFT 120.8-138.7 dB, stems 66.7-87.0 dB SI-SDR.
- Four core ONNX graphs exported with a dynamic frame axis, 35.64 MB each, so a
  single graph serves both the 3 s and 30 s inputs.
- Python reference on the 3 s clip (4 threads): load 0.298 s, STFT 0.003 s,
  Wiener/EM 0.145 s, iSTFT 0.019 s; 130 frames, 2049 bins, 4 sources.
- MDB Drums archive fetched and SHA-256 verified against the dataset record.

**Negative / not measured:**

- Browser load, real-clock inference and observable WASM memory for 3 s and
  30 s inputs were **not measured**. The browser harness
  (`js/browser/page.html`, `js/browser/run_pipeline.mjs`) is written, but the
  pinned `onnxruntime-web` and `puppeteer-core` dependencies could not be
  installed before the command guard reached its finalization window, so no
  browser number exists. Reporting one would be fabrication.
- The 11-track MDB quality run (drums/drumless/residual/non-drum LSD) and the
  ADTOF mixture-vs-Open-Unmix-vs-Demucs transcription comparison were **not
  run**. The MDB audio is staged and verified, but the bounded run did not reach
  the quality evaluation.
- Demucs chunked long-song memory was not measured.
- WebGPU, threaded WASM and mobile were not attempted.

## Limitations

- Only the JavaScript DSP has parity evidence; the onnxruntime-web path for the
  full pipeline is unexecuted. The browser harness may still contain defects
  since it has not run once.
- Parity uses one 3 s synthetic clip, not music; it is a numerical check, not a
  quality benchmark.
- The Python reference is float32 and the JS DSP float64, so the reported stage
  differences include the reference's own rounding.
- The 30 s clip and the MDB quality work have no results in this record; their
  30 s browser cost and 11-track quality remain open.
- Whether MDB overlaps Open-Unmix's MUSDB18 training material is still not
  verified.
- Weight SHA-256 values were not re-verified this run; only file sizes matched.
- Browser timings on a shared CI runner would be noisy even if they had run.

## Adoption recommendation

**Keep Option D (continue investigating). Do not adopt a model.** The measured
part supports the hypothesis for numerical parity of the JavaScript DSP, which
removes one named unknown from ADR-0004 ("STFT/Wiener/iSTFT must be implemented
in JS"). It does **not** satisfy ADR-0004 gate 1, because the browser cost
(B1/B2/B3b) and the 11-track quality and transcription comparison are still
unmeasured. No budget is claimed met.

Bounded follow-up, in order:

1. `npm install` in `research/separation-strategy`, then run the browser harness
   for the drums-only pipeline at 3 s and 30 s, and for the four-target pipeline
   at 3 s, recording load, real-clock inference, WASM memory and per-stage
   parity against the existing fixtures.
2. Run the 11-track MDB separation quality with the pinned Python Open-Unmix and
   compare to the Demucs 11-track baseline.
3. Run the ADTOF transcription comparison on mixture, Open-Unmix stem and
   Demucs stem.
4. Only then apply the ADR-0004 gates. Any material model choice still needs
   human approval.
