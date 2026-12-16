# Experiment: browser E2E validation across the MDB Drums MIREX test split

- **Status:** complete (11 of 11 MDB Drums MIREX 2017 test tracks through the full page)
- **Owner / issue:** [r0w4n/drum-converter#109](https://github.com/r0w4n/drum-converter/issues/109)
- **Date:** 2026-12-15
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md)
  permits non-commercial research use of NC material;
  [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)
  (proposed). No model or dataset is adopted by this record.
- **Code:** [`demo/drum-converter-browser/`](../../../demo/drum-converter-browser/)
- **Supersedes nothing:** this record extends the single-track validation in
  [`2026-12-15-browser-e2e-mdb-real-music.md`](2026-12-15-browser-e2e-mdb-real-music.md)
  (issue #107) to the complete test split. That record remains the detailed
  protocol description; the page, models, parameters and matching rule are
  unchanged here.

## Hypothesis

The integrated static page (local file selection, worker-based chunked
Open-Unmix separation, drumless WAV export, ADTOF transcription of the separated
stem and the mixture, instrument-aware MIDI export) runs end to end on every MDB
Drums MIREX 2017 test track, keeps all audio in the browser, produces
structurally valid exports, and shows an observable WASM-memory plateau rather
than growth with input length. Across tracks, mixture transcription is expected
to be close to separated-stem transcription, but the sign of the difference is
not assumed: the earlier single track was mixture-better while the Demucs
research baseline was stem-better. The hypothesis is falsified by a track that
cannot run locally, an export that fails structural parsing, an external network
request carrying audio, or WASM memory that keeps growing with input length
instead of plateauing.

## Baseline

Two recorded references, neither re-run except where stated:

| Baseline | Value | Source |
| --- | --- | --- |
| Integrated browser page, one MDB track `MusicDelta_Gospel` (75.737 s) | 19.31 s end to end, 184.8 MiB WASM, 14.3 MiB page heap; stem macro F1 0.6831, mixture 0.7105 | [`2026-12-15-browser-e2e-mdb-real-music.md`](2026-12-15-browser-e2e-mdb-real-music.md) |
| MDB Drums `MusicDelta_Gospel`, Demucs `htdemucs` + ADTOF (research pipeline, CPU) | drums SI-SDR -4.73 dB, drumless 4.93 dB, residual drums -21.97 dB, LSD 13.22 dB; macro F1 0.7201 (mixture) / 0.7334 (Demucs stem) | [`research/mdb-drums/output/mdb-baseline.md`](../../../research/mdb-drums/output/mdb-baseline.md) |

The Gospel row was reproduced in this run: 19.27 s (timing noise only),
184.8 MiB WASM, and identical stem/mixture macro F1 (0.6831 / 0.7105). The
Demucs row is a different separation model and runtime and is context, not a
controlled comparison. This record validates the demo; it does not select a
model.

## Change

The material and the validation depth change, not the page. The same page
defaults process the complete 11-track MIREX test split, one run per track, and
two analysis-only views are added:

- `tools/analyze_e2e.py` now also reports an auxiliary **collapsed cymbal view**
  that maps reference and predicted `ride` events to `crash`, because ADTOF
  emits one merged CY+RD class and has no ride output. Native metrics remain
  primary.
- `tools/aggregate_e2e.py` aggregates per-track metrics into mean and spread,
  pooled per-instrument support/precision/recall/F1, per-track
  mixture-minus-stem direction, and the quantified taxonomy effects.

No model, weight, threshold, chunk size, overlap, matching tolerance or page
setting was tuned.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums (MedleyDB subset), all 11 MIREX 2017 test tracks | commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; per-file SHA-256 from [`research/mdb-drums/output/mdb-manifest.json`](../../../research/mdb-drums/output/mdb-manifest.json) | CC BY-NC-SA 4.0 | MIREX 2017 **test** (validation) |
| Separation model | Open-Unmix `umxhq` drums core, ONNX | checkpoint `drums-9619578f.pth` SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a`; exported ONNX 35,638,364 B, SHA-256 `d62281c730631782421473afbad76229cfae5159ce175a69c29053c80c93fa3d` | MIT code/weights; trained on non-commercial MUSDB18-HQ; **not adopted** | none (pretrained) |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0, ONNX | checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`; exported ONNX 1,817,433 B, SHA-256 `e76c1f785e8f0053fe2576e6b144878589c928d502cb20fa7135eb6c5772a5e7` | CC BY-NC-SA 4.0 | none (pretrained) |
| Runtime | `onnxruntime-web` | 1.23.2, WebAssembly, one thread | Apache-2.0 | not applicable because this is a runtime, not a dataset |
| Browser driver | Chromium via `puppeteer-core` | Chromium 158.0.8127.0; `puppeteer-core` 24.34.0 | BSD-3-Clause for the driver | not applicable because this is tooling |

The ADTOF ONNX hash differs from the #107 record (`28b97ab4`) because tf2onnx
serialisation is not byte-deterministic across exports; the checkpoint hashes
identify the weights and the exported node count (87, opset 17) is unchanged.
The Open-Unmix ONNX hash is identical to the recorded one.

### Track set and checksums

All 11 tracks of the MIREX 2017 test split, sorted by full-mix duration. Every
mixture, drum stem, class annotation and subclass annotation was downloaded from
the pinned upstream commit and verified against the manifest SHA-256 before use.
The mixture hashes below identify each track; the other three files per track are
in the manifest.

| Track | Duration s | Mixture SHA-256 |
| --- | ---: | --- |
| MusicDelta_Hendrix | 19.844 | `05b96f1d332e2a5becc50a71318de22bcf64b4754de0e58cd1fd6bcedf455f1e` |
| MusicDelta_Punk | 28.763 | `532adaa1e09a44d4f8cb63d1e2c6d70e3870b73cca60984e3fce0565b6844360` |
| MusicDelta_Country1 | 34.743 | `18c3503e51991093b335a87caaddb6946173160cd4cfc930d6ce3fa7204c0675` |
| MusicDelta_SpeedMetal | 36.008 | `f06822eb6ff3be072ddb208f8a5d176919fd0c9d040be73489789a29cceb776c` |
| MusicDelta_Beatles | 36.374 | `067361cc522ba15e19544d56357a06cec2cd1001ea823a27b0f25b3cf8d6d9cb` |
| MusicDelta_Grunge | 41.854 | `04525544158c988648067badc830485b8cf159cf4f72e9cc0b48b1654176fc91` |
| MusicDelta_LatinJazz | 66.966 | `a641411b727cd5776f65a99d6cbf0dd53992bc942e683b76c112915fcb1e324d` |
| MusicDelta_Gospel | 75.737 | `6ef416529e04da940f63588d4fa50d3ad51bf7164d349ab27e4ae29bfe1b26b0` |
| MusicDelta_SwingJazz | 89.513 | `2ee44312d1b417460bd81b646ab750a6b29317f07673e996bd42bb2f424bb163` |
| MusicDelta_ModalJazz | 103.779 | `d46f38558ecac334245eae8fdccac222df09713937301942d566b56f9cff2c73` |
| MusicDelta_FreeJazz | 104.322 | `e4634f2e4f1a6ebeee9a5a41773a4ba3f0770c49d678f26b40f2646d798f611e` |

### Licence acknowledgement

MDB Drums is CC BY-NC-SA 4.0, by Carl Southall, built from MedleyDB (NYU MARL).
Use here is non-commercial research only under ADR-0001. No audio or annotation
payload is committed; only this repository's scripts, small JSON/Markdown metric
summaries and the committed checksum manifest are kept. Derived annotation
material would be share-alike, but none is redistributed by this record.

## Parameters

- Page defaults unchanged: 44.1 kHz; stereo for separation; mono channel
  average for ADTOF; separation chunk 30 s, overlap 2 s; ADTOF chunk 3000
  frames, overlap 100 frames; `n_fft=4096`, hop 1024, `wiener_win_len=300`,
  `niter=0`, one target, no residual.
- ADTOF peak picking unchanged (per-class thresholds, strict local maximum,
  20 ms separation), fixed MIDI velocity 100.
- Scoring: benchmark default ±50 ms, greedy nearest one-to-one matching per
  instrument, coarse instruments `kick, snare, hihat, tom, ride, crash`.
- Alignment: cross-correlation over ±50 ms as an auxiliary view; raw values are
  primary. Positive lag means the drum stem is delayed.
- Taxonomy: native view is primary (ADTOF CY+RD maps to `crash`). The auxiliary
  collapsed view maps `ride` to `crash` on both reference and prediction; it
  changes no model output.
- Memory comparison: full 104.322 s FreeJazz track versus a 60 s excerpt of the
  same recording, both through the same page and worker.

## Execution environment

- Code commit: `87299630b130d288edc2c0f70496f83590dc6b62` (task base); the
  analyzer and aggregate tool changes are part of this task's pull request.
- OS / hardware: Central AI Workflow CI runner, Linux x86_64, 4 vCPU, 15 GiB RAM.
- Browser and version: headless Chromium 158.0.8127.0 via `puppeteer-core` 24.34.0.
- Runtime: `onnxruntime-web` 1.23.2, WebAssembly, one thread, plain HTTP without
  COOP/COEP; the DSP is JavaScript Float64 in V8.
- Node: 24.22.3. Open-Unmix/analysis Python: 3.11.18. ADTOF export Python:
  3.14.10. Open-Unmix 1.3.0, torch 2.15.0+cpu, numpy 2.4.6, soundfile 0.14.0.
  TensorFlow 2.22.0, tf_keras 2.22.0, tf2onnx 1.17.0 for ADTOF export.
- Deviation from the #107 pins: the Open-Unmix environment used numpy 2.4.6
  because numpy 2.5.5 requires Python 3.12 or newer and that environment was
  Python 3.11. The page runtime and the exported model graph are unaffected; the
  browser metrics are the evidence, not the export environment.

## Exact commands

```bash
cd demo/drum-converter-browser
npm install

# Assets and dataset (all outside the checkout; checksums verified by the tools).
python3 ../../research/assets/assets.py fetch \
  openunmix-umxhq-drums adtof-source adtof-checkpoint-data adtof-checkpoint-index
python3 ../../research/separation-strategy/fetch_mdb_pinned.py \
  --manifest ../../research/mdb-drums/output/mdb-manifest.json \
  --root /tmp/opencode/mdb/root

# Model export (not committed), following README.md.
cd ../../research/separation-strategy
/tmp/opencode/venv-ou/bin/python make_test_signal.py --out-dir /tmp/opencode/signal
TORCH_HOME=/tmp/opencode/torch-home /tmp/opencode/venv-ou/bin/python reference_pipeline.py \
  --signal-dir /tmp/opencode/signal --work-dir /tmp/opencode/fixtures-drums0 \
  --targets drums --niter 0 --export-onnx
cd ../../demo/adtof-browser
PYTHONPATH=/tmp/opencode/adtof-src/ADTOF-b3968fb332f69b65ee07c089fc62f436503755db \
  TF_USE_LEGACY_KERAS=1 /tmp/opencode/venv-adtof14/bin/python tools/export_model.py /tmp/opencode/adtof.onnx
cp /tmp/opencode/fixtures-drums0/drums-core.onnx ../drum-converter-browser/model/
cp /tmp/opencode/adtof.onnx ../drum-converter-browser/model/

# Full page, one run per track.
cd ../drum-converter-browser
for mix in "/tmp/opencode/mdb/root/MDB Drums/audio/full_mix/"*_MIX.wav; do
  track=$(basename "$mix" _MIX.wav)
  mkdir -p "/tmp/opencode/e2e/$track"
  CHROME_PATH=/usr/bin/chromium node tools/e2e_mdb.mjs --audio "$mix" \
    --out-dir "/tmp/opencode/e2e/$track" --json-out "/tmp/opencode/e2e/$track/report.json"
done

# Ground-truth analysis per track.
for mix in "/tmp/opencode/mdb/root/MDB Drums/audio/full_mix/"*_MIX.wav; do
  track=$(basename "$mix" _MIX.wav)
  PYTHONPATH=benchmark:research/mdb-drums /tmp/opencode/venv-ou/bin/python \
    tools/analyze_e2e.py --report "/tmp/opencode/e2e/$track/report.json" \
    --mixture "$mix" \
    --drums "/tmp/opencode/mdb/root/MDB Drums/audio/drum_only/${track}_Drum.wav" \
    --class-file "/tmp/opencode/mdb/root/MDB Drums/annotations/class/${track}_class.txt" \
    --subclass-file "/tmp/opencode/mdb/root/MDB Drums/annotations/subclass/${track}_subclass.txt" \
    --output "/tmp/opencode/e2e/$track/metrics.json"
done

# Cross-track summary.
/tmp/opencode/venv-ou/bin/python tools/aggregate_e2e.py /tmp/opencode/e2e/*/metrics.json \
  --json-out /tmp/opencode/e2e/aggregate.json --markdown-out /tmp/opencode/e2e/aggregate.md

# WASM plateau comparison on the longest track.
CHROME_PATH=/usr/bin/chromium node tools/e2e_mdb.mjs \
  --audio "/tmp/opencode/mdb/root/MDB Drums/audio/full_mix/MusicDelta_FreeJazz_MIX.wav" \
  --excerpt-seconds 60 --out-dir /tmp/opencode/e2e-excerpt/FreeJazz-60 \
  --json-out /tmp/opencode/e2e-excerpt/FreeJazz-60/report.json

# Focused checks.
npm test
python3 ../../scripts/lint_research_records.py --strict \
  ../../docs/research/records/2026-12-15-browser-e2e-mdb-multi-track.md
```

## Reproducibility

- Random seeds: the demo is deterministic; separation and inference have no
  random sampling. ADTOF checkpoint loading is deterministic.
- Runs: one full-page run per track, plus one 60 s excerpt of FreeJazz. The
  Gospel run reproduces the #107 F1 values exactly, which is the cross-record
  determinism check. Reported timings are single-run values, not medians.
- Raw artifacts and logs: `/tmp/opencode/e2e/<track>/report.json`, the saved
  drumless WAV and both MIDI files, `/tmp/opencode/e2e/<track>/metrics.json`,
  `/tmp/opencode/e2e/aggregate.json`, `/tmp/opencode/e2e/aggregate.md`, and
  `/tmp/opencode/e2e-excerpt/FreeJazz-60/report.json`. All are outside the
  checkout and not committed.
- Another agent can reproduce with the commands above after `npm install`,
  local model export and the pinned dataset fetch.
- Known nondeterminism: wall-clock timings vary with CI load; page JS heap is
  GC-dependent (19.3 MiB on the full FreeJazz run but 142.1 MiB on its 60 s
  excerpt) and is not a growth measurement; worker JS heap is not observable in
  headless Chromium.

## Metrics

Matching rule: ±50 ms, one-to-one per coarse instrument. SI-SDR is
scale-invariant SDR in dB. Residual drums is the energy of the true drum stem
projected into the drumless estimate, relative to the stem energy (more negative
is better). LSD is symmetric log-spectral distance on the non-drum reference
(lower is better). Macro F1 is the mean over instruments that have support or
predictions. The collapsed cymbal view is auxiliary and maps ride to crash.

Baseline is the single-track #107 Gospel row; change is the 11-track mean ±
population SD. Deltas are not controlled comparisons because the material set
differs.

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Drums SI-SDR | Estimated drums vs MDB drum stem | -5.52 dB | -8.55 ± 8.35 dB | not controlled |
| Drumless SI-SDR | `mixture - drums` estimate vs `mixture - MDB stem` | 5.02 dB | 5.00 ± 6.30 dB | not controlled |
| Residual drums | True drum energy left in the drumless estimate | -15.00 dB | -16.56 ± 7.79 dB | not controlled |
| Non-drum LSD | Log-spectral distance on the non-drum reference | 10.20 dB | 10.35 ± 4.19 dB | not controlled |
| Macro F1, drum stem | Per-instrument F1 mean, ADTOF on separated stem | 0.6831 | 0.5999 ± 0.2374 | not controlled |
| Macro F1, mixture | Per-instrument F1 mean, ADTOF on mixture | 0.7105 | 0.5915 ± 0.2318 | not controlled |
| Macro F1, stem, collapsed | Same with ride folded into crash | not measured | 0.6808 ± 0.1686 | new aux view |
| Macro F1, mixture, collapsed | Same with ride folded into crash | not measured | 0.6622 ± 0.1659 | new aux view |
| Mixture minus stem F1 | Positive means mixture better | +0.0274 (Gospel) | -0.0084 ± 0.0199 | sign not consistent |
| Onset absolute error | Median / p95 of matched pairs | 10.2 / 20.1 ms stem; 9.8 / 19.8 ms mixture | 9.69 / 22.17 ms mean across both views | n/a |
| TP / FP / misses | ±50 ms matching, pooled across tracks | 469 / 55 / 31 stem; 472 / 45 / 28 mixture (Gospel) | 2,725 / 1,448 / 1,349 stem; 2,762 / 1,621 / 1,312 mixture | not controlled |
| Velocity error | Only with reliable truth | fixed 100, no truth | fixed 100, no truth | not measurable |
| Latency | Decode to MIDI download | 19.31 s for 75.74 s audio | 15.12 ± 6.86 s for 19.8-104.3 s audio | not controlled |
| WASM memory | Observable `WebAssembly.Memory` high-water mark | 184.8 MiB | 179.18 ± 11.92 MiB; plateau 184.8 | plateau confirmed |
| Page JS heap | `performance.memory.usedJSHeapSize` after run | 14.3 MiB | 11.86 ± 4.79 MiB | GC-dependent |
| Model size | Exported ONNX | 35.64 MB + 1.82 MB | unchanged | unchanged |
| Compatibility / GPU | Browser backend | Chromium WASM CPU | Chromium WASM CPU only | GPU not tested |

## Regressions

No regression in the checked structural and privacy guards: all 11 runs
produced downloads that the WAV and MIDI parsers read, and every run had zero
external requests and zero requests carrying a body. The 48 demo unit tests pass
(48 passed, 0 failed). The Gospel quality metrics are identical to #107, so the
page path did not regress on that track. Musical quality is not a regression
guard here: the spread across tracks is a property of the material and the
model, not of this change.

## Results

### Per track

Ref events are the MDB reference onsets after taxonomy mapping. TP/FP/miss are
±50 ms matching counts. Drums and drumless SI-SDR are raw (unaligned) primary
values; lag is the auxiliary cross-correlation alignment.

| Track | Audio s | Ref events | Stem TP | Stem FP | Stem miss | Mix TP | Mix FP | Mix miss | Drums SI-SDR dB | Drumless SI-SDR dB | Residual drums dB | Non-drum LSD dB | Lag ms | E2E s | Sep s | ADTOF s | WASM MiB | Page heap MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MusicDelta_Beatles | 36.4 | 122 | 95 | 68 | 27 | 96 | 70 | 26 | -2.74 | 5.12 | -10.38 | 7.39 | 0.00 | 10.48 | 4.56 | 4.64 | 184.8 | 7.3 |
| MusicDelta_Country1 | 34.7 | 69 | 68 | 67 | 1 | 68 | 96 | 1 | -6.92 | 5.89 | -9.30 | 4.55 | -1.77 | 9.91 | 4.42 | 4.27 | 184.8 | 7.0 |
| MusicDelta_FreeJazz | 104.3 | 699 | 329 | 317 | 370 | 368 | 405 | 331 | -21.65 | 14.09 | -34.65 | 10.71 | -4.17 | 25.82 | 12.62 | 11.59 | 184.8 | 19.3 |
| MusicDelta_Gospel | 75.7 | 500 | 469 | 55 | 31 | 472 | 45 | 28 | -5.52 | 5.02 | -15.00 | 10.20 | 0.00 | 19.27 | 8.98 | 8.88 | 184.8 | 14.3 |
| MusicDelta_Grunge | 41.9 | 280 | 262 | 12 | 18 | 271 | 17 | 9 | -23.28 | -1.51 | -16.94 | 8.25 | 14.35 | 11.29 | 5.08 | 4.89 | 184.8 | 8.3 |
| MusicDelta_Hendrix | 19.8 | 128 | 126 | 10 | 2 | 124 | 20 | 4 | -18.73 | -2.55 | -26.62 | 7.91 | 10.48 | 6.42 | 2.27 | 2.83 | 153.9 | 12.2 |
| MusicDelta_LatinJazz | 67.0 | 593 | 410 | 202 | 183 | 401 | 219 | 192 | -1.43 | -2.90 | -22.45 | 20.69 | 0.00 | 16.89 | 7.97 | 7.57 | 184.8 | 12.9 |
| MusicDelta_ModalJazz | 103.8 | 816 | 240 | 599 | 576 | 245 | 652 | 571 | 1.04 | 14.32 | -8.40 | 6.77 | 0.00 | 25.66 | 12.65 | 11.45 | 184.8 | 19.3 |
| MusicDelta_Punk | 28.8 | 206 | 185 | 20 | 21 | 187 | 28 | 19 | -9.45 | 2.60 | -13.81 | 13.61 | 10.29 | 7.97 | 3.30 | 3.42 | 153.9 | 6.0 |
| MusicDelta_SpeedMetal | 36.0 | 290 | 282 | 11 | 8 | 281 | 12 | 9 | -5.60 | 0.89 | -12.39 | 10.26 | 0.00 | 10.04 | 4.50 | 4.28 | 184.8 | 7.3 |
| MusicDelta_SwingJazz | 89.5 | 371 | 259 | 87 | 112 | 249 | 57 | 122 | 0.20 | 14.03 | -12.20 | 13.49 | -0.23 | 22.54 | 11.10 | 9.93 | 184.8 | 16.6 |

Drums SI-SDR is negative on 9 of 11 tracks; only ModalJazz (+1.04 dB) and
SwingJazz (+0.20 dB) are positive. Drumless SI-SDR is negative on 3 of 11
(Grunge, Hendrix, LatinJazz). The aligned auxiliary drums SI-SDR mean is
-3.19 dB, so alignment explains part of the negative drums SI-SDR but not all of
it. Raw values remain primary.

### Aggregate (mean ± population SD)

| Metric | Value |
| --- | --- |
| Drums SI-SDR | -8.55 ± 8.35 dB [min -23.28, max 1.04] |
| Drumless SI-SDR | 5.00 ± 6.30 dB [-2.90, 14.32] |
| Residual drums | -16.56 ± 7.79 dB [-34.65, -8.40] |
| Non-drum LSD | 10.35 ± 4.19 dB [4.55, 20.69] |
| Drums SI-SDR, aligned aux | -3.19 ± 2.94 dB [-7.42, 1.71] |
| Drumless SI-SDR, aligned aux | -8.09 ± 14.49 dB [-31.21, 14.32] |
| Alignment lag | 2.63 ± 5.77 ms [-4.17, 14.35] |
| Macro F1, stem | 0.5999 ± 0.2374 [0.2323, 0.9677] |
| Macro F1, mixture | 0.5915 ± 0.2318 [0.2179, 0.9280] |
| Macro F1, stem, collapsed | 0.6808 ± 0.1686 [0.4052, 0.9677] |
| Macro F1, mixture, collapsed | 0.6622 ± 0.1659 [0.3853, 0.9280] |
| Mixture minus stem F1 | -0.0084 ± 0.0199 [-0.0460, 0.0274] |
| Mixture minus stem F1, collapsed | -0.0186 ± 0.0323 [-0.1000, 0.0274] |
| End-to-end | 15.12 ± 6.86 s [6.42, 25.82] |
| Separation | 7.04 ± 3.62 s [2.27, 12.65] |
| ADTOF, both views | 6.70 ± 3.13 s [2.83, 11.59] |
| Model load | 1.12 ± 0.03 s [1.07, 1.18] |
| WASM memory | 179.18 ± 11.92 MiB [153.90, 184.80] |
| Page JS heap | 11.86 ± 4.79 MiB [6.00, 19.30] |

### Per-instrument transcription, pooled across tracks

Native view is primary. Support is the reference count; predicted is the model
count; P/R/F1 use the pooled TP/FP/misses.

| View | Instrument | Support | Predicted | TP | FP | Misses | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stem | kick | 878 | 1,056 | 820 | 236 | 58 | 0.777 | 0.934 | 0.848 |
| stem | snare | 1,350 | 1,189 | 1,030 | 159 | 320 | 0.866 | 0.763 | 0.811 |
| stem | hihat | 1,036 | 953 | 752 | 201 | 284 | 0.789 | 0.726 | 0.756 |
| stem | tom | 75 | 98 | 44 | 54 | 31 | 0.449 | 0.587 | 0.509 |
| stem | crash (native) | 94 | 877 | 79 | 798 | 15 | 0.090 | 0.840 | 0.163 |
| stem | ride (native) | 641 | 0 | 0 | 0 | 641 | 0.000 | 0.000 | 0.000 |
| stem | crash (collapsed) | 735 | 877 | 672 | 205 | 63 | 0.766 | 0.914 | 0.834 |
| mixture | kick | 878 | 1,099 | 822 | 277 | 56 | 0.748 | 0.936 | 0.832 |
| mixture | snare | 1,350 | 1,342 | 1,058 | 284 | 292 | 0.788 | 0.784 | 0.786 |
| mixture | hihat | 1,036 | 918 | 746 | 172 | 290 | 0.813 | 0.720 | 0.764 |
| mixture | tom | 75 | 114 | 49 | 65 | 26 | 0.430 | 0.653 | 0.519 |
| mixture | crash (native) | 94 | 910 | 87 | 823 | 7 | 0.096 | 0.926 | 0.173 |
| mixture | ride (native) | 641 | 0 | 0 | 0 | 641 | 0.000 | 0.000 | 0.000 |
| mixture | crash (collapsed) | 735 | 910 | 682 | 228 | 53 | 0.749 | 0.928 | 0.829 |

### Mixture-vs-stem direction

Native per-track differences (mixture minus stem macro F1) are, in track order
Beatles, Country1, FreeJazz, Gospel, Grunge, Hendrix, LatinJazz, ModalJazz,
Punk, SpeedMetal, SwingJazz:
`[-0.0033, -0.0198, +0.0063, +0.0274, -0.0460, -0.0398, -0.0063, -0.0144,
+0.0029, -0.0024, +0.0025]`. The mixture is better on 4 of 11 tracks. Mean
-0.0084 ± 0.0199. The sign is **not consistent per track**.

Collapsed per-track differences are
`[-0.0033, -0.0198, +0.0039, +0.0274, -0.0460, -0.0398, -0.0086, -0.0193,
+0.0029, -0.0024, -0.1000]`. The mixture is better on 3 of 11. Mean
-0.0186 ± 0.0323. The sign is **not consistent per track** either. The
SwingJazz -0.1000 is partly a macro-F1 denominator artefact: after collapse the
mixture view predicts a zero-support tom class, which enters the mean as F1 0,
while the stem view does not.

### WASM memory plateau

WASM high-water marks are 153.9 MiB on the two shortest tracks (Hendrix 19.8 s,
Punk 28.8 s) and 184.8 MiB on every track from Country1 (34.7 s) through
FreeJazz (104.3 s). The 60 s FreeJazz excerpt also reports 184.8 MiB, the same
as the full 104.3 s track. The observable WASM memory therefore grows briefly
and then plateaus; it does not grow with input length over the 34.7-104.3 s
range. Page JS heap is GC-dependent and not a plateau measurement; worker JS
heap is not observable in headless Chromium.

### Privacy and network

Every one of the 11 full runs and the 60 s excerpt recorded zero external-origin
requests and zero requests with a body; all requests were localhost or `blob:`
URLs with GET/HEAD methods. This repeats the #107 assertion on all runs rather
than one.

### Taxonomy effects

ADTOF has no ride output: its CY+RD class is written as GM 49 and scored as
`crash`. In the native view the reference ride events are therefore unmatched
misses (641 per view, 1,282 across both views), and ride predictions are
counted as crash false positives. The crash row consequently has 798 stem and
823 mixture false positives against only 94 true crash reference events, with
F1 0.163 and 0.173.

Folding ride into crash on both sides (auxiliary) raises crash support from 94
to 735 and gives crash F1 0.834 (stem) and 0.829 (mixture). The macro-F1 effect
is substantial: stem 0.5999 to 0.6808 (+0.0809) and mixture 0.5915 to 0.6622
(+0.0707). This is a taxonomy/measurement effect, not a model improvement.

Tom has no merged class but shows false positives: support 75, stem predicted
98 with 54 FP and F1 0.509; mixture predicted 114 with 65 FP and F1 0.519. Tom
F1 is low in both views and the zero-support tom predictions can depress macro
F1, as the SwingJazz row shows.

## Limitations

- The dataset is 11 tracks from one dataset and one official test split. There
  is no held-out set here, and all tracks are validation material. The spread is
  descriptive, not a confidence interval for other music.
- Drums SI-SDR is negative on most tracks. The MDB drum stem and the mixture may
  have production, phase or alignment differences; the auxiliary alignment
  reduces but does not remove the gap. Raw SI-SDR remains primary and the
  drumless reference is `mixture - MDB stem`, which assumes the stem is exact.
- Only one run per track was made. Timing is single-run and varies with CI load;
  F1 is deterministic and the Gospel values reproduce #107 exactly.
- ADTOF predicts no velocity. MDB has no velocity ground truth, so velocity
  error is not measurable and the MIDI velocity stays fixed at 100.
- The collapsed cymbal view is an analysis convention, not a model change. It
  improves aggregate macro F1 but changes per-track ordering, and macro F1 is
  sensitive to zero-support instruments.
- WASM memory is a high-water mark, not a time series, and worker JS heap is not
  observable. Page heap is GC-dependent.
- Only Chromium WASM CPU was measured. Firefox, WebKit, WebGPU and threaded WASM
  are not covered by this run.
- The Open-Unmix export environment used numpy 2.4.6 on Python 3.11 rather than
  the #107 numpy 2.5.5 on Python 3.14; the exported graph hash matches the #107
  Open-Unmix hash exactly, so this did not change the browser model.
- MDB Drums is CC BY-NC-SA 4.0. The evidence is non-commercial research only
  under ADR-0001 and does not settle distribution rights for a product.

## Adoption recommendation

**Next MVP step: taxonomy handling.** Align ADTOF's merged CY+RD output with the
evaluation and product taxonomy (emit separate ride/crash or explicitly present a
merged cymbal class), and handle tom false positives explicitly. This is the
cheapest measured quality gain: it raises macro F1 from 0.5999 to 0.6808 on the
separated stem and from 0.5915 to 0.6622 on the mixture without changing a model,
and it removes the largest measurement artefact (crash F1 0.163 to 0.834 on the
stem). Streaming export is not the next step because WASM memory plateaus and
the WAV/MIDI exports were valid on all 11 tracks. Velocity is not actionable
because ADTOF has no velocity output and MDB has no velocity truth. Product UI is
premature while separation quality is still the dominant limitation: drums
SI-SDR is negative on 9 of 11 tracks, so the next research priority after
taxonomy is separation quality, not UI. No model or dataset is adopted here.
