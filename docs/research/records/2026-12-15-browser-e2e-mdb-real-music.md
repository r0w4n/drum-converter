# Experiment: end-to-end browser app on a real MDB Drums track

- **Status:** complete (one full MDB Drums MIREX test track; bounded single-run evidence)
- **Owner / issue:** [r0w4n/drum-converter#107](https://github.com/r0w4n/drum-converter/issues/107)
- **Date:** 2026-12-15
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md)
  permits non-commercial research use of NC material;
  [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)
  (proposed). No model or dataset is adopted by this record.
- **Code:** [`demo/drum-converter-browser/`](../../../demo/drum-converter-browser/)
- **Supersedes nothing:** the synthetic end-to-end record
  [`2026-12-15-drum-converter-browser-end-to-end-demo.md`](2026-12-15-drum-converter-browser-end-to-end-demo.md)
  remains the structural integration evidence; this record replaces its
  synthetic signal with real music for one track.

## Hypothesis

The integrated static page (local file selection, worker-based chunked Open-Unmix
separation, drumless WAV export, ADTOF transcription of the separated stem and
the mixture, instrument-aware MIDI export) runs end to end on a real MDB Drums
recording, keeps all audio in the browser, and produces exports whose separation
and transcription can be scored against the MDB stem and annotations. It is
falsified by a stage that cannot run locally, an export that fails structural
parsing, an external network request carrying audio, or WASM memory that keeps
growing with input length instead of plateauing.

## Baseline

Two recorded references, neither re-run here:

| Baseline | Value | Source |
| --- | --- | --- |
| Integrated browser page, 30 s synthetic clip | 5.69 s end to end, 184.8 MiB WASM, 440.5 MiB page heap; structural exports only | [`2026-12-15-drum-converter-browser-end-to-end-demo.md`](2026-12-15-drum-converter-browser-end-to-end-demo.md) |
| MDB Drums `MusicDelta_Gospel`, Demucs `htdemucs` + ADTOF (research pipeline, CPU) | drums SI-SDR -4.73 dB, drumless 4.93 dB, residual drums -21.97 dB, LSD 13.22 dB; macro F1 0.7201 (mixture) / 0.7334 (Demucs stem) | [`research/mdb-drums/output/mdb-baseline.md`](../../../research/mdb-drums/output/mdb-baseline.md) |

The second row is a different separation model (Demucs) and a different runtime
(Python, not browser WASM); it is context for the quality numbers, not a
controlled single-variable comparison. This record validates the demo; it does
not select a model.

## Change

The material and the validation depth change, not the page. The same demo
(default 30 s separation chunks, 2 s overlap, 3000-frame ADTOF chunks,
drums-only Open-Unmix `niter=0`, ADTOF `Frame_RNN`/`adtofAll`/fold 0) processes
one full MDB Drums track, and a new harness keeps the real exports and network
log instead of only checking their signatures. Two tools were added under the
demo: `tools/e2e_mdb.mjs` (drive the page, save exports, capture every request)
and `tools/analyze_e2e.py` (score against MDB ground truth). The page itself is
unchanged.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums (MedleyDB subset), track `MusicDelta_Gospel`, 75.737 s | commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; archive SHA-256 `e797b2c8548e62433b8dcc2cecf018c23c441ece238b2ab086a6466e34abc0e3` (1,480,096,337 B); per-file SHA-256 from [`research/mdb-drums/output/mdb-manifest.json`](../../../research/mdb-drums/output/mdb-manifest.json) | CC BY-NC-SA 4.0 | MIREX 2017 **test** (validation) |
| Separation model | Open-Unmix `umxhq` drums core, ONNX | 35,638,364 B, SHA-256 `d62281c730631782421473afbad76229cfae5159ce175a69c29053c80c93fa3d`; checkpoint `drums-9619578f.pth` SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a` | MIT code/weights; trained on non-commercial MUSDB18-HQ; **not adopted** | none (pretrained) |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0, ONNX | 1,817,495 B, SHA-256 `28b97ab4207dbb5f331b6fa1d822c3e4a09d675d882d95e5cf1556a63dd1e82d`; checkpoint data `ff611129…a04779`, index `3fe35e42…aa069f` | CC BY-NC-SA 4.0 | none (pretrained) |
| Runtime | `onnxruntime-web` | 1.23.2, WASM, one thread | Apache-2.0 | n/a |

The ADTOF ONNX hash differs from the earlier record because tf2onnx
serialisation is not byte-deterministic across exports; the checkpoint
checksums identify the weights, and runtime parity is what matters. The track is
from the MIREX 2017 test split, which is disjoint from the models' training
material as recorded in the MDB baseline. No MDB recording is used for
development here: the single track is validation material and the 60 s excerpt is
the same recording, not a second track.

### Licence acknowledgement

MDB Drums is CC BY-NC-SA 4.0, by Carl Southall, built from MedleyDB (NYU MARL).
Use here is non-commercial research only under ADR-0001. No audio or annotation
payload is committed; only this repository's scripts, small JSON/Markdown metric
summaries and a checksum manifest are kept. Derived annotation material would be
share-alike, but none is redistributed by this record.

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
- Memory comparison: full 75.737 s track versus a 60 s excerpt of the same
  recording, both through the same page and worker.

## Execution environment

- Code commit: `d01829a4dc316eae89e1401092c61f054a7cac58` (task base).
- OS / hardware: Central AI Workflow CI runner, Linux x86_64, 4 vCPU, 15 GiB RAM.
- Browser and version: headless Chromium 158.0.8127.0 via `puppeteer-core` 24.34.0.
- Runtime: `onnxruntime-web` 1.23.2, WebAssembly, one thread, plain HTTP without
  COOP/COEP; the DSP is JavaScript Float64 in V8.
- Dependencies: Node 24.22.3; Python 3.14.4 (model export and analysis). Model
  export used `torch==2.15.0+cpu`, `openunmix==1.3.0`, `tensorflow==2.22.0`,
  `tf_keras==2.22.0`, `tf2onnx==1.17.0` and the pinned ADTOF checkout
  `b3968fb332f69b65ee07c089fc62f436503755db`.
## Exact commands

```bash
cd demo/drum-converter-browser
npm install
npm test

# Models (not committed) are exported as README.md describes into model/.
# MDB Drums is gated; the manifest-pinned test-split files were fetched outside
# the checkout with the documented alternative in research/mdb-drums/README.md.
python3 ../../research/separation-strategy/fetch_mdb_pinned.py \
  --manifest ../../research/mdb-drums/output/mdb-manifest.json \
  --root /tmp/opencode/mdb/root

CHROME_PATH=/usr/bin/chromium node tools/e2e_mdb.mjs \
  --audio "/tmp/opencode/mdb/root/MDB Drums/audio/full_mix/MusicDelta_Gospel_MIX.wav" \
  --out-dir /tmp/opencode/e2e-gospel --json-out /tmp/opencode/e2e-gospel/report.json

CHROME_PATH=/usr/bin/chromium node tools/e2e_mdb.mjs \
  --audio "/tmp/opencode/mdb/root/MDB Drums/audio/full_mix/MusicDelta_Gospel_MIX.wav" \
  --excerpt-seconds 60 \
  --out-dir /tmp/opencode/e2e-gospel-60 --json-out /tmp/opencode/e2e-gospel-60/report.json

PYTHONPATH=benchmark:research/mdb-drums /tmp/opencode/venv-ou/bin/python \
  demo/drum-converter-browser/tools/analyze_e2e.py \
  --report /tmp/opencode/e2e-gospel/report.json \
  --mixture "/tmp/opencode/mdb/root/MDB Drums/audio/full_mix/MusicDelta_Gospel_MIX.wav" \
  --drums "/tmp/opencode/mdb/root/MDB Drums/audio/drum_only/MusicDelta_Gospel_Drum.wav" \
  --class-file "/tmp/opencode/mdb/root/MDB Drums/annotations/class/MusicDelta_Gospel_class.txt" \
  --subclass-file "/tmp/opencode/mdb/root/MDB Drums/annotations/subclass/MusicDelta_Gospel_subclass.txt" \
  --output /tmp/opencode/e2e-gospel/metrics.json
```

The 1.4 GB MDB archive could not be downloaded inside one 60 s command window and
codeload does not support byte ranges, so the pinned per-file fetch documented in
`research/mdb-drums/README.md` was used instead. It is the same publication and
commit, and every file is checked against the manifest SHA-256.

## Reproducibility

- Random seeds: the demo is deterministic; separation and inference have no
  random sampling. The synthetic unit-test signal is fixed.
- Runs: one full-track run was repeated twice; onsets, MIDI sizes and all
  quality metrics were identical, and only wall-clock timing differed
  (19.46 s, then 19.31 s). The 60 s excerpt ran once. The reported timings are
  single-run values, not medians.
- Raw artifacts and logs: `/tmp/opencode/e2e-gospel/report.json` plus the saved
  `MusicDelta_Gospel_MIX-drumless.wav` and both MIDI files; the excerpt report is
  in `/tmp/opencode/e2e-gospel-60/`. All are outside the checkout and not
  committed.
- Another agent can reproduce with the commands above after `npm install` and
  local model export.
- Known nondeterminism: wall-clock timings vary with CI load; page JS heap is
  GC-dependent (14.3 MiB on the full run, 106.6 MiB on the 60 s excerpt of the
  same recording) and is not a growth measurement. Worker JS heap is not
  observable in headless Chromium.

## Metrics

Matching rule: ±50 ms, one-to-one per coarse instrument. SI-SDR is
scale-invariant SDR in dB. Residual drums is the energy of the true drum stem
projected into the drumless estimate, relative to the stem energy (more negative
is better). LSD is symmetric log-spectral distance on the non-drum reference.

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| End-to-end (full track) | Decode to MIDI download | 5.69 s (30 s synthetic) | 19.31 s (75.74 s) | n/a (different material) |
| Decode | Web Audio decode/resample | 0.12 s | 0.19 s | n/a |
| Model load | Both ONNX sessions | 0.79 s | 1.11 s | n/a |
| Separation | STFT + ONNX mask + Wiener + iSTFT, 3 chunks | 2.19 s | 9.33 s | n/a |
| STFT / ONNX / Wiener / iSTFT | Within separation | 0.48 / 0.70 / 0.63 / 0.34 s | 1.64 / 2.93 / 2.63 / 1.45 s | n/a |
| Drumless WAV export | `mixture - drums`, 16-bit PCM | 0.05 s | 0.13 s | n/a |
| ADTOF | Features + inference, stem and mixture | 2.53 s | 8.54 s | n/a |
| MIDI export | Both files | 0.01 s | 0.01 s | n/a |
| Drums SI-SDR | Estimated drums vs MDB drum stem | -4.73 dB (Demucs, research) | **-5.52 dB** | not controlled |
| Drumless SI-SDR | `mixture - drums` estimate vs `mixture - MDB stem` | 4.93 dB (Demucs, research) | **5.02 dB** | not controlled |
| Residual drums | Projection of true drums left in the drumless estimate | -21.97 dB (Demucs, research) | **-15.00 dB** | not controlled |
| Non-drum LSD | Log-spectral distance on the non-drum reference | 13.22 dB (Demucs, research) | **10.20 dB** | not controlled |
| Alignment lag | Cross-correlation, mixture vs drum stem | 0.000 ms (Gospel) | 0.0 ms (0 samples) | unchanged |
| Macro F1, drum stem | Per-instrument F1 mean, ADTOF on separated stem | 0.7334 (Demucs stem) | **0.6831** | not controlled |
| Macro F1, mixture | Per-instrument F1 mean, ADTOF on mixture | 0.7201 (mixture) | **0.7105** | not controlled |
| Onset abs error, drum stem | Median / p95 of matched pairs | 10.0 ms (research Demucs stem) | **10.2 / 20.1 ms** | n/a |
| Onset abs error, mixture | Median / p95 of matched pairs | 9.5 ms (research mixture) | **9.8 / 19.8 ms** | n/a |
| TP / FP / misses, drum stem | ±50 ms matching | n/a | **469 / 55 / 31** | n/a |
| TP / FP / misses, mixture | ±50 ms matching | n/a | **472 / 45 / 28** | n/a |
| WASM memory, full track | Observable `WebAssembly.Memory` high-water mark | 184.8 MiB (30 s synthetic) | **184.8 MiB** | same |
| WASM memory, 60 s excerpt | Same recording, trimmed | not measured | **184.8 MiB** | plateau vs full track |
| Page JS heap | `performance.memory.usedJSHeapSize` after run | 440.5 MiB (synthetic) | **14.3 MiB** (full), 106.6 MiB (excerpt) | n/a; work is in the worker |
| Drumless WAV | Structural check | Pass (synthetic) | **Pass**, 13,360,104 B, `RIFF`/`WAVE`, stereo 16-bit PCM, 3,340,015 frames | n/a |
| Drums MIDI | Structural check | Pass | **Pass**, 4,468 B, `MThd` format 1, 1 track, 480 tpq, 524 notes | n/a |
| Mixture MIDI | Structural check | Pass | **Pass**, 4,401 B, `MThd` format 1, 1 track, 480 tpq, 517 notes | n/a |
| MIDI instrument awareness | Distinct GM drum pitches | n/a | **5** (35, 38, 42, 47, 49) | n/a |
| MIDI velocity | Value and provenance | fixed 100 | **fixed 100** (ADTOF has no velocity output; MDB has no velocity truth) | n/a |
| Network requests | Every request during the run | n/a | **36**, methods GET/HEAD, **0** external origins, **0** with a request body | n/a |
| Node unit tests | `node --test test/*.test.mjs` | n/a | **48 passed, 0 failed** | n/a |

Per-instrument transcription (full track, ±50 ms):

| Instrument | Reference | Predicted | TP | FP | Misses | Precision | Recall | F1 | View |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| kick | 140 | 141 | 138 | 3 | 2 | 0.979 | 0.986 | 0.982 | drum stem |
| snare | 137 | 131 | 130 | 1 | 7 | 0.992 | 0.949 | 0.970 | drum stem |
| hihat | 212 | 202 | 191 | 11 | 21 | 0.946 | 0.901 | 0.923 | drum stem |
| tom | 0 | 24 | 0 | 24 | 0 | 0.000 | 0.000 | 0.000 | drum stem |
| crash (ADTOF CY+RD) | 11 | 26 | 10 | 16 | 1 | 0.385 | 0.909 | 0.541 | drum stem |
| kick | 140 | 142 | 140 | 2 | 0 | 0.986 | 1.000 | 0.993 | mixture |
| snare | 137 | 129 | 128 | 1 | 9 | 0.992 | 0.934 | 0.962 | mixture |
| hihat | 212 | 205 | 194 | 11 | 18 | 0.946 | 0.915 | 0.930 | mixture |
| tom | 0 | 22 | 0 | 22 | 0 | 0.000 | 0.000 | 0.000 | mixture |
| crash (ADTOF CY+RD) | 11 | 19 | 10 | 9 | 1 | 0.526 | 0.909 | 0.667 | mixture |

## Regressions

None observed in the checks that ran: the 48 demo unit tests pass, the page
reported no page errors, and both the full-track and excerpt runs produced valid
exports with no network requests carrying a body or leaving localhost. The
browser smoke test and the model-probe parity gates were not re-run here; the
merged records remain their reference and are not superseded.

## Results

- `MusicDelta_Gospel` (75.737 s, stereo mixture, mono close-miked drum stem)
  ran through the complete page in headless Chromium: 3 separation chunks of
  30 s with 2 s overlap, chunked ADTOF on both the separated stem and the
  mixture, drumless WAV and two MIDI downloads. End to end 19.31 s (repeat run
  19.46 s).
- The drumless WAV is valid stereo 16-bit PCM and the two MIDI files are valid
  format-1 drum tracks with five GM pitches; velocity is fixed at 100.
- Separation against the MDB stem: drums SI-SDR **-5.52 dB**, drumless
  **5.02 dB**, residual drums **-15.00 dB**, non-drum LSD **10.20 dB**. The
  mixture-to-stem lag was 0 samples, so the aligned auxiliary view equals the raw
  view on this track.
- Transcription at ±50 ms: macro F1 **0.6831** from the separated stem and
  **0.7105** from the mixture. Kick/snare/hihat are strong; tom F1 is 0 because
  ADTOF emitted 24 (stem) and 22 (mixture) tom events while the track's
  annotations contain no toms, and the merged crash/ride class has low
  precision. On this track the mixture is marginally better than the separated
  stem, the opposite of the recorded three-track Demucs baseline; one track
  cannot establish a direction.
- Memory: WASM linear memory was **184.8 MiB at 60 s and at 75.74 s**, so it
  plateaus; page JS heap was 14.3 MiB (full) and 106.6 MiB (excerpt), which is
  GC noise rather than a trend. Worker heap is not observable.
- Privacy: 36 requests, all GET/HEAD to `localhost` static assets (scripts,
  the two model files, the ONNX runtime WASM) plus three in-page `blob:` object
  URL reads by the harness when saving downloads. No external origin, no POST,
  no request body. The audio is read by the file input and never uploaded, and
  no remote inference occurs.

## Limitations

- One track (`MusicDelta_Gospel`) from a 23-track NC subset; the MIREX test split
  is directional, not a population estimate.
- The MDB drum stem is a close-miked mono track, not necessarily the drum
  component of the mixture, so separation SI-SDR and residual drums are bounded
  by that mismatch even at zero measured lag. The drumless reference is
  `mixture - stem`, not an independently mastered drumless mix.
- ADTOF taxonomy is coarser: ride is merged into its crash class, and toms are a
  single class. The Gospel annotations happen to contain no toms, so the tom
  precision is 0 by construction of that mismatch, not a general tom verdict.
- MDB has no velocity ground truth and ADTOF predicts no velocity, so velocity
  error is not reported; the MIDI velocity is fixed and labelled.
- NC material: MDB is CC BY-NC-SA 4.0 and ADTOF weights are CC BY-NC-SA 4.0, so
  this is research evidence only, not a product licensing conclusion.
- Single-thread WASM only (plain static hosting is not COOP/COEP isolated);
  WebGPU, Firefox and WebKit were not tested. Headless CI timings are not user
  hardware.
- The 1.4 GB MDB archive was not cached through `research/assets/assets.py`
  because of the 60 s command window and the lack of server range support; the
  pinned per-file fetch was used instead.
- The page JS heap does not observe the worker heap, so the plateau claim is
  about WASM linear memory, not total process memory.

## Adoption recommendation

Do not adopt a model or a dataset from this record. Keep the demo as the
integration prototype and repeat this validation on several MDB tracks (at least
the 11-track test split or a documented subset) before drawing quality
conclusions.

Next MVP step: make the worker stream the drumless WAV export and consume the
drums mono buffer incrementally, so retained heap stops growing with song length;
then add per-instrument cymbal/tom taxonomy handling and a velocity estimate,
and re-run this harness across multiple tracks with the same protocol.
