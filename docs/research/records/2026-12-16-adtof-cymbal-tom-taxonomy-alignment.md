# Experiment: align ADTOF cymbal and tom taxonomy in browser output and evaluation

- **Status:** complete for the taxonomy implementation, the JavaScript tests and the executed Python mapping test; the 11-track re-run is deferred because this environment has no dataset, models or prior run artifacts
- **Owner / issue:** [r0w4n/drum-converter#111](https://github.com/r0w4n/drum-converter/issues/111)
- **Date:** 2026-12-16
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md) and [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (proposed). No model or dataset is adopted here.
- **Code:** [`demo/drum-converter-browser/`](../../../demo/drum-converter-browser/)
- **Evidence base:** [`2026-12-15-browser-e2e-mdb-multi-track.md`](2026-12-15-browser-e2e-mdb-multi-track.md) (issue #109) supplies every measured number below; this record re-derives the product taxonomy from its published tables and does not claim a new run.

## Hypothesis

ADTOF has one merged CY+RD activation and one generic TT activation. Scoring CY+RD as `crash`
against separate crash and ride references creates a taxonomy artefact, not a model error:
ride references become automatic misses and ride predictions become crash false positives.
Making the merged cymbal class explicit in both the MIDI output and the evaluation, while
keeping tom as a distinct generic class, raises macro F1 without changing any model,
threshold or audio. The hypothesis is falsified if the product view lowers macro F1, if the
MIDI pitches are invalid, or if tom events disappear from the output.

## Baseline

The before view is the native taxonomy in issue #109: ADTOF CY+RD is written as GM 49 and
scored as `crash`, while reference crash and ride stay separate.

| Baseline | Value | Source |
| --- | --- | --- |
| Macro F1, drum stem, native | 0.5999 | [`2026-12-15-browser-e2e-mdb-multi-track.md`](2026-12-15-browser-e2e-mdb-multi-track.md) |
| Macro F1, mixture, native | 0.5915 | same record |
| Crash pooled F1, stem / mixture, native | 0.163 / 0.173 | same record, per-instrument table |
| Ride support per view, native | 641 | same record |

## Dataset and model versions

Nothing new was downloaded or run. The measured evidence is the pinned material of issue #109,
repeated here so the comparison is auditable.

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums (MedleyDB subset), 11 MIREX 2017 test tracks | commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; per-file SHA-256 in [`research/mdb-drums/output/mdb-manifest.json`](../../../research/mdb-drums/output/mdb-manifest.json) | CC BY-NC-SA 4.0 | MIREX 2017 test (validation) |
| Separation model | Open-Unmix `umxhq` drums core, ONNX | ONNX SHA-256 `d62281c730631782421473afbad76229cfae5159ce175a69c29053c80c93fa3d` | MIT code/weights; trained on non-commercial MUSDB18-HQ; not adopted | none (pretrained) |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0, ONNX | checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779` | CC BY-NC-SA 4.0 | none (pretrained) |
| Runtime | `onnxruntime-web` | 1.23.2, WebAssembly, one thread | Apache-2.0 | not applicable because this is a runtime |
| Browser driver | Chromium via `puppeteer-core` | Chromium 158.0.8127.0; `puppeteer-core` 24.34.0 | BSD-3-Clause for the driver | not applicable because this is tooling |

## Parameters

- Scoring tolerance ±50 ms, greedy nearest one-to-one matching per instrument, unchanged.
- ADTOF peak picking unchanged: per-class thresholds, strict local maximum, 20 ms separation,
  fixed MIDI velocity 100.
- Product taxonomy is a pure label projection. No activation threshold, chunk size, overlap,
  separation setting or model was changed.
- Cymbal rule: reference `crash` and `ride` both project to `cymbal`; predicted GM 49 projects
  to `cymbal`. The benchmark event vocabulary has no `cymbal` member, so the product class is
  scored in the existing `crash` bucket and renamed to `cymbal` in the reported metrics.
- Tom rule: the ADTOF TT class projects to the generic `tom` class. No tom event is suppressed
  or folded into another instrument.

## Execution environment

- This task: Central AI Workflow CI runner, Linux x86_64; Node 24.22.3 for the unit tests;
  Python 3.14.4 with numpy 2.5.5 (installed outside the checkout from
  `benchmark/requirements.lock.txt`) for the executed Python mapping test, syntax checks and
  record linting. The MDB audio, annotations, both ONNX
  models and the #109 per-track artifacts are not present in this checkout, so the browser
  protocol could not be re-run here. No browser run is claimed.
- The measured numbers come from the #109 environment: headless Chromium 158.0.8127.0 via
  `puppeteer-core` 24.34.0, `onnxruntime-web` 1.23.2 WebAssembly single-thread, Node 24.22.3,
  Python 3.11.18 for analysis.

## Exact commands

Run from the repository root unless stated otherwise.

```bash
# Focused JavaScript mapping and MIDI tests (run here, 10 passed).
cd demo/drum-converter-browser
node --test test/taxonomy.test.mjs test/midi.test.mjs

# Model-free demo tests (run here, 37 passed). The separation test needs
# node_modules and is left to CI.
node --test test/chunking.test.mjs test/wav.test.mjs test/audio.test.mjs \
  test/worker-protocol.test.mjs test/job-runner.test.mjs test/smoke-config.test.mjs \
  test/dsp.test.mjs test/features.test.mjs test/source-identity.test.mjs \
  test/memory.test.mjs

# Python tool syntax (run here).
python3 -m py_compile tools/analyze_e2e.py tools/aggregate_e2e.py tools/product_taxonomy.py

# Executed Python mapping test (run here, 5 passed). numpy 2.5.5 from
# benchmark/requirements.lock.txt is installed outside the checkout; the
# benchmark package is on PYTHONPATH.
cd tools
PYTHONPATH=../../../benchmark python3 -m unittest test_product_taxonomy -v

# Per-track before/after table test (run here, 2 passed).
python3 -m unittest test_aggregate_e2e -v

# Research record lint (run here, must exit 0).
cd ../../..
python3 scripts/lint_research_records.py --strict \
  docs/research/records/2026-12-16-adtof-cymbal-tom-taxonomy-alignment.md
```

The deferred browser protocol is exactly the 11-track loop in
[`2026-12-15-browser-e2e-mdb-multi-track.md`](2026-12-15-browser-e2e-mdb-multi-track.md):
`tools/e2e_mdb.mjs`, then `tools/analyze_e2e.py`, then `tools/aggregate_e2e.py`.
It requires the pinned MDB audio and annotations plus both exported ONNX models,
which are absent here.

## Metrics

- Macro F1 is the per-track mean over instruments that have support or predictions, then the
  mean across tracks. It is not recomputable from pooled counts.
- Per-instrument precision, recall and F1 come from pooled true positives, false positives and
  misses. Support is the reference count, predicted is the model count.
- The product view is the taxonomy after the change. The native view is the before view.
- SI-SDR, residual drums and non-drum LSD are unchanged by this task and are not repeated.

## Regressions

- No model or audio path changed. The 10 focused Node tests for the taxonomy and MIDI writer
  pass, the 5 Python mapping tests pass, and the 37 model-free demo tests that do not need
  `node_modules` pass.
- `test/separation.test.mjs` needs `onnxruntime-web`, which is not installed in this checkout,
  so the full `npm test` command was not run here. That is an environment gap, not a pass.
- No browser smoke or e2e run was possible without the models and dataset. Those checks are
  deferred to PR CI, not reported as passed.

## Results

### Taxonomy decision

Decision: **an explicit merged cymbal class**, option (a). ADTOF exposes one CY+RD sigmoid
with no ride/crash evidence, so splitting it would be an unevidenced relabel. The product and
evaluation taxonomy therefore use one `cymbal` class. GM has no merged-cymbal key, so MIDI
writes GM 49 (Crash Cymbal 1) as the documented merged key. Consumers must read GM 49 from this
pipeline as `cymbal`, not as `crash`.

### Mapping table

The canonical table is [`taxonomy.json`](../../../demo/drum-converter-browser/src/adtof/taxonomy.json).
The browser imports it in `src/adtof/taxonomy.js`; the Python tools read the same file in
`tools/product_taxonomy.py`.

| ADTOF class | Product class | GM pitch | GM name | Reference labels folded in |
| --- | --- | ---: | --- | --- |
| BD | kick | 35 | Acoustic Bass Drum | KD |
| SD | snare | 38 | Acoustic Snare | SD |
| TT | tom | 47 | Low-Mid Tom | TT |
| HH | hihat | 42 | Closed Hi-Hat | HH |
| CY+RD | cymbal | 49 | Crash Cymbal 1 | CY, CRC, CHC, SPC, RDC, RDB |

### Tom false positives

ADTOF predicts a generic TT class with no tier and no merged class. MDB has 75 reference tom
events across the 11 tracks, and the model predicts 98 on the stem and 114 on the mixture.
The policy is to keep them as a distinct generic tom class in MIDI and evaluation, not to
suppress them. A confidence-based suppression rule would be threshold tuning, which this task
excludes, and there is no calibrated tom confidence to justify one.

| View | Support | Predicted | TP | FP | Misses | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stem, generic tom | 75 | 98 | 44 | 54 | 31 | 0.449 | 0.587 | 0.509 |
| Mixture, generic tom | 75 | 114 | 49 | 65 | 26 | 0.430 | 0.653 | 0.519 |

### Before/after per instrument, pooled across tracks

Before rows are the native view; after rows are the product view. Non-cymbal instruments are
identical before and after by construction, so their after values are the same measured rows,
not a new run. Cymbal support 735 is the sum of native crash support 94 and ride support 641.

| View | Instrument | Support | Predicted | TP | FP | Misses | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before stem | kick | 878 | 1,056 | 820 | 236 | 58 | 0.777 | 0.934 | 0.848 |
| Before stem | snare | 1,350 | 1,189 | 1,030 | 159 | 320 | 0.866 | 0.763 | 0.811 |
| Before stem | hihat | 1,036 | 953 | 752 | 201 | 284 | 0.789 | 0.726 | 0.756 |
| Before stem | tom | 75 | 98 | 44 | 54 | 31 | 0.449 | 0.587 | 0.509 |
| Before stem | crash | 94 | 877 | 79 | 798 | 15 | 0.090 | 0.840 | 0.163 |
| Before stem | ride | 641 | 0 | 0 | 0 | 641 | 0.000 | 0.000 | 0.000 |
| After stem | kick | 878 | 1,056 | 820 | 236 | 58 | 0.777 | 0.934 | 0.848 |
| After stem | snare | 1,350 | 1,189 | 1,030 | 159 | 320 | 0.866 | 0.763 | 0.811 |
| After stem | hihat | 1,036 | 953 | 752 | 201 | 284 | 0.789 | 0.726 | 0.756 |
| After stem | tom | 75 | 98 | 44 | 54 | 31 | 0.449 | 0.587 | 0.509 |
| After stem | cymbal | 735 | 877 | 672 | 205 | 63 | 0.766 | 0.914 | 0.834 |
| Before mixture | kick | 878 | 1,099 | 822 | 277 | 56 | 0.748 | 0.936 | 0.832 |
| Before mixture | snare | 1,350 | 1,342 | 1,058 | 284 | 292 | 0.788 | 0.784 | 0.786 |
| Before mixture | hihat | 1,036 | 918 | 746 | 172 | 290 | 0.813 | 0.720 | 0.764 |
| Before mixture | tom | 75 | 114 | 49 | 65 | 26 | 0.430 | 0.653 | 0.519 |
| Before mixture | crash | 94 | 910 | 87 | 823 | 7 | 0.096 | 0.926 | 0.173 |
| Before mixture | ride | 641 | 0 | 0 | 0 | 641 | 0.000 | 0.000 | 0.000 |
| After mixture | kick | 878 | 1,099 | 822 | 277 | 56 | 0.748 | 0.936 | 0.832 |
| After mixture | snare | 1,350 | 1,342 | 1,058 | 284 | 292 | 0.788 | 0.784 | 0.786 |
| After mixture | hihat | 1,036 | 918 | 746 | 172 | 290 | 0.813 | 0.720 | 0.764 |
| After mixture | tom | 75 | 114 | 49 | 65 | 26 | 0.430 | 0.653 | 0.519 |
| After mixture | cymbal | 735 | 910 | 682 | 228 | 53 | 0.749 | 0.928 | 0.829 |

### Aggregate macro F1

| View | Before (native) | After (product cymbal) | Delta |
| --- | ---: | ---: | ---: |
| Drum stem | 0.5999 | 0.6808 | +0.0809 |
| Mixture | 0.5915 | 0.6622 | +0.0707 |

The gain is a measurement and taxonomy effect, not a model improvement. It is large because
ride was 641 of the 735 cymbal reference events and could never match a separate ride class
that ADTOF does not predict.

### Per-track evidence

These are the #109 per-track native counts and the per-track mixture-minus-stem macro F1
before and after. The after delta is the product taxonomy delta published in #109. Absolute
per-track after macro F1 is not published there, so it is not inferred here.

| Track | Audio s | Ref events | Stem TP | Stem FP | Stem miss | Mix TP | Mix FP | Mix miss | Before mix−stem | After mix−stem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MusicDelta_Beatles | 36.4 | 122 | 95 | 68 | 27 | 96 | 70 | 26 | -0.0033 | -0.0033 |
| MusicDelta_Country1 | 34.7 | 69 | 68 | 67 | 1 | 68 | 96 | 1 | -0.0198 | -0.0198 |
| MusicDelta_FreeJazz | 104.3 | 699 | 329 | 317 | 370 | 368 | 405 | 331 | +0.0063 | +0.0039 |
| MusicDelta_Gospel | 75.7 | 500 | 469 | 55 | 31 | 472 | 45 | 28 | +0.0274 | +0.0274 |
| MusicDelta_Grunge | 41.9 | 280 | 262 | 12 | 18 | 271 | 17 | 9 | -0.0460 | -0.0460 |
| MusicDelta_Hendrix | 19.8 | 128 | 126 | 10 | 2 | 124 | 20 | 4 | -0.0398 | -0.0398 |
| MusicDelta_LatinJazz | 67.0 | 593 | 410 | 202 | 183 | 401 | 219 | 192 | -0.0063 | -0.0086 |
| MusicDelta_ModalJazz | 103.8 | 816 | 240 | 599 | 576 | 245 | 652 | 571 | -0.0144 | -0.0193 |
| MusicDelta_Punk | 28.8 | 206 | 185 | 20 | 21 | 187 | 28 | 19 | +0.0029 | +0.0029 |
| MusicDelta_SpeedMetal | 36.0 | 290 | 282 | 11 | 8 | 281 | 12 | 9 | -0.0024 | -0.0024 |
| MusicDelta_SwingJazz | 89.5 | 371 | 259 | 87 | 112 | 249 | 57 | 122 | +0.0025 | -0.1000 |

The mixture is better on 4 of 11 tracks before and 3 of 11 after. The SwingJazz after value
is partly a macro-F1 denominator artefact: the mixture product view has a zero-support tom
prediction that enters the mean as F1 0. The sign is not consistent in either view.

### MIDI validity

The MIDI writer is unchanged structurally: format 1, one drum track on channel 10, 480 ticks
per quarter, 120 bpm, GM drum kit program, fixed velocity 100, note-off before note-on at equal
ticks. The taxonomy only fixes the pitch source. New tests assert that class 4 writes GM 49
and class 2 writes GM 47, that a mismatched class/pitch pair is rejected, and that the parsed
file contains both note-ons. The existing structural parser test still passes.

### Python evaluation mapping test

`tools/test_product_taxonomy.py` exercises the Python path that the browser record cannot:
`product_taxonomy.project_events` and `evaluate_product_transcription` on synthetic
`DrumEvent` fixtures. It ran here against the pinned benchmark package with numpy 2.5.5 and
5 tests passed:

| Assertion | Observed |
| --- | --- |
| Reference crash + 2 ride pool into `cymbal` | support 3, predicted 2, TP 2, FP 0, misses 1 |
| Predicted GM 49 events match pooled cymbal | 2 TP, including the ride at 0.5 matched by the 0.52 prediction |
| Tom stays distinct | support 1, predicted 1, TP 1, FP 0 |
| Native view unchanged | crash support 1 / predicted 2 / TP 1 / FP 1; ride support 2 / predicted 0 / misses 2 |
| Projection uses scoring buckets | output instruments `crash, crash, crash, tom, kick`; no `cymbal` event |

The reported `cymbal` entry carries `scoring_bucket: crash`, which is the documented alias,
not a silent relabel.

## Limitations

- The 11-track protocol was not re-run in this environment: the MDB audio and annotations, the
  two ONNX models and the #109 per-track metrics artifacts are absent. The aggregate after
  values are the #109 collapsed-view measurements, which are mathematically identical to the
  product view because folding ride into crash is the only change. No per-track absolute after
  F1 or per-track after per-instrument table exists in the published #109 record, so those are
  not reported rather than reconstructed approximately. `aggregate_e2e.py` now emits
  absolute native (before) and product (after) stem and mixture macro F1 per track in its
  `## Per track` markdown table (`tools/test_aggregate_e2e.py` covers the table), so filling
  it needs the pinned dataset, models and a re-run, not another code change.
- The #109 material is 11 tracks from one dataset and one official test split, all validation
  material. The spread is descriptive, not a confidence interval.
- The merged cymbal class cannot distinguish crash from ride. A future split would need
  measurable evidence, for example spectral or temporal features validated against ride and
  crash support; none is presented here.
- Tom false positives stay in the score. They are visible, but they can lower macro F1 when a
  track has no tom support. No suppression rule is applied.
- GM 49 is a proxy key for the merged class because General MIDI has no merged-cymbal key.
  Downstream consumers must apply the documented interpretation.
- Macro F1 is sensitive to zero-support instruments and the pooled per-instrument table is not
  the same average as macro F1.
- MDB Drums is CC BY-NC-SA 4.0. The evidence is non-commercial research only under ADR-0001
  and does not settle distribution rights for a product.

## Adoption recommendation

Adopt the explicit merged `cymbal` product class and the generic `tom` class for the demo and
its evaluation tools. The taxonomy is now one shared table, the MIDI output uses documented GM
keys, and the before/after effect is +0.0809 macro F1 on the stem and +0.0707 on the mixture
from #109's measurements.

Next step: **separation quality**, not UI or streaming. Drums SI-SDR was negative on 9 of 11
tracks in #109, while WASM memory already plateaus and the exports are structurally valid.
When the pinned models and dataset are available, the deferred work is to re-run the 11-track
protocol with the updated tools and fill the per-track after table; that run needs no code
change beyond the tools in this task.
