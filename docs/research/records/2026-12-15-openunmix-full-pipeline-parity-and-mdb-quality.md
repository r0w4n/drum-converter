# Experiment: Open-Unmix full browser pipeline parity and MDB drum quality

- **Status:** partial (full-pipeline JavaScript DSP parity and browser cost measured for the 3 s four-target and 30 s drums-only inputs; 11-track MDB quality and ADTOF transcription not run in this bounded run)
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

The single changed variable is the **scope of the implementation**: the full
separator DSP is implemented in
[`research/separation-strategy/js/dsp.mjs`](../../../research/separation-strategy/js/dsp.mjs)
(radix-2 FFT, reflect-padded Hann STFT, magnitude, the Wiener/EM post-processing
ported from `openunmix.filtering`, and torch-compatible iSTFT), driven by
per-target ONNX core models. Input clip, sample rate, window, hop, target order
and metric definitions are unchanged from the Python reference.

Two harness defects were found and fixed while running the browser probe:

- The static server resolved `/node_modules/...` without the `node_modules`
  segment, so the ORT Web bundle 404'd.
- `torch.onnx.export` with `dynamic_axes` still baked the traced frame count into
  two `Reshape` shape constants (`[130, 1, 512]` and `[130, 1, 2, 2049]`). The
  reference export now rewrites them to `Concat(frame_dim, rest)` derived from
  the runtime input shape, so one graph runs at 130, 431, 862 and 1292 frames
  (verified with `onnxruntime` CPU). The browser probe also derives its frame
  count from the actual mixture and only compares against the reference when the
  mixture is the reference clip.

A third defect was found in review and fixed: the Wiener window loop advanced
by `end - 1 + wiener_win_len` instead of `end`. For inputs longer than one
300-frame window this skipped `wiener_win_len - 1` frames per iteration (694 of
1292 frames were processed for the 30 s input). The loop now advances by the
consumed window length in
[`research/separation-strategy/js/dsp.mjs`](../../../research/separation-strategy/js/dsp.mjs),
and [`js/dsp.test.mjs`](../../../research/separation-strategy/js/dsp.test.mjs)
checks multi-window completeness for `niter=0` and `niter=1` against independent
per-window references, plus the `niter=0` mix-phase mask identity. The 130-frame
3 s parity clip is a single window, so its parity numbers are unaffected.

The pre-fix 30 s browser log was replaced by a post-fix rerun on the same 30 s
mixture: all 1292 frames are now processed (Wiener stage 776.6 ms versus 505.8 ms
pre-fix), so the committed log is a complete-pipeline measurement. A drums-only
`niter=0` Python reference was also generated on the shared 3 s clip, so that
configuration now has measured Node and browser parity instead of only
JS-internal tests.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Signal | Shared synthetic mixture (`make_test_signal.py`, seed 1234) | 3.0 s and 30 s variants, 44.1 kHz, stereo | Self-generated, no third-party audio | Development only |
| Separation model | Open-Unmix `umxhq`, `openunmix==1.3.0` | drums `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a`, bass `8d85a5bd3f996a8867fca0e8442e077e5a3f5ec747a6112742452a8f347b39c8`, other `b52fbbf76479e752bd72e02304c602ac7802aa5bfbfb9cd12054b2695d5093ab`, vocals `b62c91cedbc7a066f1778ead5b5cecb377aa3a46a31af1cce7c5c8769339d083`; 35,637,796 B each (SHA-256 computed this run) | Code MIT; `umxhq` weights MIT (Zenodo 3370489); trained on MUSDB18-HQ (non-commercial terms) | Pretrained, not retrained |
| ONNX graphs | drums/bass/other/vocals core models, opset 17, dynamic frames | drums 35,638,364 B; bass 35,638,362 B; other 35,638,364 B; vocals 35,638,366 B | Derived weights | Not committed |
| Real-acoustic material | MDB Drums (MedleyDB subset) | Not fetched or used in this run | CC BY-NC-SA 4.0 | MIREX 2017 test subset |

The synthetic clip has no train/validation/held-out split and no leakage risk.
No MDB audio was used, so no MDB result is claimed here.

The `umxhq` weights were loaded through `openunmix` 1.3.0. That release does not
expose `__version__`, so the checked-in reference log records
`openunmix_version: "unknown"` even though the install command pins 1.3.0.

## Parameters

- Signal: 44,100 Hz, stereo, 3.0 s for parity and the four-target cost run;
  30.0 s for the drums-only cost run.
- Open-Unmix: `umxhq`, targets `drums bass other vocals`, `niter=1`,
  `wiener_win_len=300`, `filterbank="torch"`, `n_fft=4096`, `n_hop=1024`,
  periodic Hann window, `center=True`, `pad_mode="reflect"`, eval mode.
- Wiener: `softmask=False`, `residual=False`, `eps=1e-10`, `scale_factor=10`.
  The 30 s drums-only run uses `niter=0` (EM needs more than one target).
- JavaScript DSP runs in Float64; only ONNX input/output is Float32.
- Python reference threads: 4. Browser probe: `onnxruntime-web` WASM,
  `numThreads=1`, `--disable-gpu`.

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM (not user
  hardware).
- Python 3.14.4, `openunmix==1.3.0`, `torch==2.15.0+cpu`,
  `torchaudio==2.11.1+cpu`, `onnx==1.23.2`, `onnxruntime==1.32.0`,
  `numpy==2.5.5`, `soundfile==0.14.0`, `tqdm==4.70.1`.
- Node 24.22.3; `onnxruntime-web==1.23.2`, `puppeteer-core==24.34.0`;
  Headless Chrome 158 (Chromium 1204) via `/usr/bin/chromium`.
- Exact commands: [`research/separation-strategy/README.md`](../../../research/separation-strategy/README.md).

## Reproducibility

- Seeds: 1234 for the signal; Open-Unmix inference is deterministic in eval mode.
- Runs: one Python reference run (3 s, four targets, with ONNX export), one
  drums-only `niter=0` Python reference run (3 s, with ONNX export), two Node
  parity runs (four-target `niter=1` and drums-only `niter=0`), one 3 s
  four-target browser run, one 3 s drums-only `niter=0` browser parity run
  (each with one warm-up plus three timed repeats), and one post-fix 30 s
  drums-only `niter=0` browser run (same repeat policy, all 1292 frames).
  Quality runs: zero.
- Aggregation: parity is reported per stage; browser timings are the median of
  three repeats. There is one parity run per stage, so no spread is claimed.
- Raw artifacts: [`research/separation-strategy/logs/`](../../../research/separation-strategy/logs/)
  (small JSON). The browser logs and the drums-only `niter=0` Node parity log
  are machine-written; the four-target Node parity log was transcribed from
  printed output (SI-SDR/SNR rounded to two decimals), and the machine-written
  browser log reproduces the same worst stage at full precision.
  Weights, ONNX models, audio and `node_modules` stay outside the checkout or are
  gitignored.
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
| Model-mask parity | ORT core output vs PyTorch | 126.17 dB SI-SDR | not re-measured in isolation; the worst full-pipeline stage is 63.28 dB (`wiener_vocals`), identical in browser and Node | full pipeline added around the unchanged core graph |
| Wiener parity | JS EM vs `filtering.wiener` | not measured | 63.28-81.93 dB SI-SDR | new measurement |
| iSTFT parity | JS iSTFT vs `torch.istft` | not measured | 120.75-138.67 dB SI-SDR | new measurement |
| Stem parity | JS stems vs Python stems | not measured | 66.65-87.02 dB SI-SDR | new measurement |
| Drums-only `niter=0` parity | JS mask+Wiener+iSTFT vs Python | not measured | Node worst stage 135.47 dB, browser worst stage 126.91 dB SI-SDR | new measurement |
| Browser load / inference / WASM memory | ADR-0003 B2/B3b/B4 | core only: 914 ms / 88 ms / 134.5 MB | 3 s four-target: 2418.7 ms / 1106.3 ms / 279,052,288 B; 30 s drums-only (post-fix): 893.1 ms / 2595.4 ms / 193,724,416 B | both measured |
| MDB drums/drumless/residual/LSD | `drum_bench.metrics` | Demucs 11-track row exists | not measured | not run |
| ADTOF macro F1 (mixture vs stem) | transcription comparison | Demucs rows exist | not measured | not run |

## Parity results (measured)

Node harness, 3 s clip, four targets, `niter=1`, `wiener_win_len=300`, exact
float32 Python model outputs used as the stub ONNX runner. The Python reference
is float32; the JS DSP is float64. The browser run (real ONNX/WASM models)
reproduced the same worst stage at 63.28 dB and reported `matches_reference:
true`.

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

Drums-only `niter=0` parity was measured separately against the pinned Python
reference on the same 3 s clip (`--targets drums --niter 0`). The `niter=0` path
is the mix-phase mask without EM. Both harnesses clear the 40 dB gate:

| Stage | Node SI-SDR (dB) | Browser SI-SDR (dB) | Max abs error (Node) |
| --- | --- | --- | --- |
| stft | 135.59 | - | 1.19e-05 |
| magnitude | 138.23 | - | 1.43e-05 |
| wiener_drums | 135.47 | 126.91 | 8.37e-06 |
| istft_drums | 137.91 | - | 1.11e-07 |
| stem_drums | 136.36 | - | 1.13e-07 |

The browser worst stage is `wiener_drums` at 126.91 dB; the Node harness isolates
the DSP from WASM float32 rounding, which explains its higher value. The browser
run reports `matches_reference: true`. `js/dsp.test.mjs` additionally checks the
analytic mask identity and multi-window completeness.

## Browser cost results (measured)

Headless Chromium, `onnxruntime-web` 1.23.2 WASM, one thread, no GPU. Timings
are the median of three timed repeats after one warm-up; "WASM memory" is the
observable linear-memory buffer, not an instrumented true peak.

| Run | Load (session create) | Inference median | Per minute | RTF | WASM memory |
| --- | --- | --- | --- | --- | --- |
| 3 s, four targets, `niter=1` | 2418.7 ms | 1106.3 ms | 22.13 s/min | 0.369 | 279,052,288 B (266.1 MiB) |
| 30 s, drums only, `niter=0` (post-fix) | 893.1 ms | 2595.4 ms | 5.19 s/min | 0.087 | 134,479,872 B after load, 193,724,416 B after run (184.8 MiB) |

The 30 s row is the post-fix rerun: the Wiener loop processed all 1292 frames in
five windows, so its 2595.4 ms, 5.19 s/min and RTF 0.087 are complete-pipeline
values (the earlier pre-fix log reported 2615.1 ms while processing only 694
frames). The 3 s four-target run is 130 frames (one window) and is unaffected.
The 30 s run is drums-only `niter=0`; a 30 s four-target Wiener/EM run was not
made.

Stage breakdown (median):

| Run | STFT | Core models | Wiener/EM | iSTFT |
| --- | --- | --- | --- | --- |
| 3 s, four targets | 67.0 ms | 421.2 ms (105.3 ms each) | 419.1 ms | 182.6 ms |
| 30 s, drums only (post-fix) | 497.2 ms | 889.1 ms | 776.6 ms | 442.5 ms |

The 30 s input is 1292 frames (five Wiener windows, all processed); the 3 s run
is 130 frames. The JS DSP, not the model, dominates: at 3 s the four core models
together are 38% of the total, and at 30 s the single drums model is 34% of the
total.

### ADR-0003 budget comparison

| Budget | Target | Measured here | Status |
| --- | --- | --- | --- |
| B1 download | <= 50 MB for a first result | Drums core 35.6 MB (met); four targets 4 x 35.6 = 142.6 MB (gap, inferred from file sizes; download not timed) | Mixed |
| B2 WASM memory | <= 1 GiB desktop, <= 512 MiB mobile | 266.1 MiB (3 s, four targets), 184.8 MiB (30 s, drums, post-fix) | Met on desktop for both runs; true peak not instrumented; mobile unvalidated |
| B3b separation time | <= 30 s/min (RTF <= 0.5) | 22.13 s/min (3 s, four targets); 5.19 s/min (30 s, drums only) | Met for both measured runs; 30 s four-target not measured |
| B4a cold load | <= 5 s desktop | 2.42 s (four targets, 3 s); 0.89 s (drums, 30 s); 1.47 s (drums, 3 s) | Met; excludes network download |
| B5 parity | >= 40 dB overall | 63.28 dB worst stage | Met on Chromium |
| B6 mobile | B2 mobile and <= 2x B3 desktop | none | Unvalidated |

## Regressions

- No guard metric was measured on the full pipeline beyond parity, so no
  regression can be claimed or excluded from this run.
- Stem parity (66-87 dB) is lower than isolated iSTFT parity (121-139 dB); this
  is expected because the stem also inherits the float32 Wiener difference, and
  it stays far above the gate.
- Browser parity matched the Node parity, so the real ORT/WASM path introduced
  no additional stage failure.
- The Wiener chunking defect affected only inputs longer than 300 frames and
  silently left frames unwritten. `js/dsp.test.mjs` now fails on the pre-fix
  loop and passes after the fix; the 3 s parity is unaffected because it is a
  single window. The post-fix 30 s rerun processes all 1292 frames and its
  Wiener stage is 776.6 ms versus 505.8 ms in the incomplete run, which is the
  expected increase for the missing 598 frames.
- Quality regressions against Demucs are **unknown**: the quality run did not
  execute.

## Results

**Measured:**

- The full four-target Open-Unmix DSP pipeline (STFT, magnitude, Wiener/EM,
  iSTFT) is implemented in plain JavaScript and matches the pinned Python
  reference at every stage: STFT 135.6 dB, magnitude 138.2 dB, Wiener
  63.3-81.9 dB, iSTFT 120.8-138.7 dB, stems 66.7-87.0 dB SI-SDR.
- The same pipeline runs under ORT Web WASM single-thread in headless Chromium
  for the 3 s four-target input: 1106.3 ms (22.13 s/min, RTF 0.369, 266.1 MiB),
  and for the 30 s drums-only `niter=0` input: 2595.4 ms (5.19 s/min, RTF 0.087,
  184.8 MiB), with all 1292 Wiener frames processed.
- Drums-only `niter=0` parity against the pinned Python reference passes in both
  harnesses: Node worst stage `wiener_drums` 135.47 dB, browser worst stage
  `wiener_drums` 126.91 dB SI-SDR (gate 40 dB).
- Four core ONNX graphs exported at 35.64 MB each, with the trace-time frame
  constants rewritten so one graph runs at every frame count.
- Python reference on the 3 s clip (4 threads): load 0.298 s, STFT 0.003 s,
  Wiener/EM 0.145 s, iSTFT 0.019 s; 130 frames, 2049 bins, 4 sources.

**Negative / not measured:**

- The 11-track MDB quality run (drums/drumless/residual/non-drum LSD) and the
  ADTOF mixture-vs-Open-Unmix-vs-Demucs transcription comparison were **not
  run**. The Demucs 11-track SI-SDR baseline is already recorded (ADR-0004:
  drums -7.40 dB), so it does not need to be rerun for the SI-SDR comparison.
  Two separate blockers remain: (a) MDB audio and the pinned Python Open-Unmix
  runtime/weights are not present in this bounded CPU-only run (the prior MDB
  record fetched pinned-commit individual files rather than the 1.5 GB
  archive, so the fetch itself is bounded); (b) the ADTOF transcription
  comparison needs per-track Demucs stems, which are not recorded (only the
  aggregate SI-SDR row is), so Demucs inference would have to be rerun to
  produce them.
- A 30 s four-target run (Wiener/EM for four sources) was not made; the 30 s
  measurement is drums-only `niter=0`.
- True peak memory was not instrumented; only the observable WASM linear memory
  is reported.
- Demucs chunked long-song memory was not measured.
- WebGPU, threaded WASM and mobile were not attempted.

## Limitations

- Parity uses one 3 s synthetic clip, not music; it is a numerical check, not a
  quality benchmark.
- The Python reference is float32 and the JS DSP float64, so the reported stage
  differences include the reference's own rounding.
- Browser timings come from a shared CI runner and are noisy; the medians of
  three repeats reduce but do not remove that.
- WASM memory is the linear-memory size at sample points, not a peak; the true
  peak may be higher.
- The 30 s run is drums-only `niter=0` (post-fix, all 1292 frames); the
  four-target Wiener cost at 30 s is not measured. The 3 s parity clip is a
  single window, so it does not exercise the fixed loop; the 30 s drums-only run
  does, and the multi-window tests compare against independent per-window
  references.
- 11-track quality, the transcription comparison and Demucs long-song memory
  remain open.
- Whether MDB overlaps Open-Unmix's MUSDB18 training material is still not
  verified.

## Adoption recommendation

**Keep Option D (continue investigating). Do not adopt a model.** The measured
part supports the hypothesis for numerical parity of the full JavaScript DSP on
the four-target 3 s clip and for the browser cost of the 3 s four-target input,
which removes two named unknowns from ADR-0004 ("STFT/Wiener/iSTFT must be
implemented in JS" and "the browser cost of the full pipeline"). It does **not**
satisfy ADR-0004's quality gate, because the 11-track quality and the
transcription comparison are unmeasured, and the 30 s four-target cost is not
measured. No budget is claimed met beyond the rows in the table above.

Bounded follow-up, in order:

1. 11-track MDB separation quality with the pinned Python Open-Unmix, using the
   fixed protocol from the MDB record, and compare to the recorded Demucs
   11-track baseline.
2. ADTOF transcription comparison on mixture, Open-Unmix stem and regenerated
   Demucs stem.
3. A 30 s four-target browser run and a true-peak memory instrumentation.
4. Only then apply the ADR-0004 gates. Any material model choice still needs
   human approval.
