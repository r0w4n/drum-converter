# Experiment: align ADTOF cymbal and tom taxonomy in browser output and evaluation

- **Status:** complete: taxonomy implementation, JavaScript and Python mapping tests, and the 11-track MDB browser protocol re-run (11 of 11 tracks) with the per-track before/after table
- **Owner / issue:** [r0w4n/drum-converter#111](https://github.com/r0w4n/drum-converter/issues/111)
- **Date:** 2026-12-16
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md) and [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (proposed). No model or dataset is adopted here.
- **Code:** [`demo/drum-converter-browser/`](../../../demo/drum-converter-browser/)
- **Evidence base:** [`2026-12-15-browser-e2e-mdb-multi-track.md`](2026-12-15-browser-e2e-mdb-multi-track.md) (issue #109) is the before view. This record re-runs the same protocol on the same pinned 11 tracks with the product taxonomy and reports both views from the new run.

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

The pinned MDB files and model weights were fetched with the merged asset tooling, the two
ONNX models were exported locally, and the browser protocol was re-run. Audio, weights and
exports stayed outside the checkout and nothing new is committed.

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

- This task: Central AI Workflow CI runner, Linux x86_64, 4 vCPU, 15 GiB RAM. Headless
  Chromium 158.0.8127.0 via `puppeteer-core` 24.34.0, `onnxruntime-web` 1.23.2 WebAssembly
  single-thread, Node 24.22.3, plain HTTP without COOP/COEP. Python 3.14.4: Open-Unmix export
  with torch 2.15.0+cpu, openunmix 1.3.0, numpy 2.5.5, onnx 1.23.2, soundfile 0.14.0; ADTOF
  export with TensorFlow 2.22.0, tf_keras 2.22.0, tf2onnx 1.17.0; analysis with numpy 2.5.5,
  soundfile 0.14.0 and PyYAML 6.0.5.
- The MDB files were fetched from the pinned upstream commit with
  `fetch_mdb_pinned.py`, which verifies every manifest SHA-256. All 11 tracks ran, with no page
  error and no failed run. The native values reproduce the #109 record exactly, which is the
  cross-record determinism check; the browser version is the same.
- The exported Open-Unmix ONNX is byte-identical to the recorded model
  (SHA-256 `d62281c7…`). The ADTOF ONNX export is 1,817,494 B with 87 nodes and opset 17; its
  serialisation hash differs from #109 (`540a9b94…` versus `e76c1f78…`) because tf2onnx
  serialisation is not byte-deterministic. The checkpoint SHA-256 values identify the weights.

## Exact commands

Run from the repository root unless stated otherwise. Paths under `/tmp/opencode` are scratch
space outside the checkout; the dataset, weights and exports are not committed.

```bash
# Pinned MDB files (every SHA-256 verified against the manifest) and model weights.
python3 research/separation-strategy/fetch_mdb_pinned.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root /tmp/opencode/mdb/root
DRUM_ASSETS_CACHE=/tmp/opencode/assets python3 research/assets/assets.py fetch \
  openunmix-umxhq-drums adtof-source adtof-checkpoint-data adtof-checkpoint-index

# Model export (not committed), following demo/drum-converter-browser/README.md.
cd research/separation-strategy
/tmp/opencode/venv-ou/bin/python make_test_signal.py --out-dir /tmp/opencode/signal
TORCH_HOME=/tmp/opencode/torch-home /tmp/opencode/venv-ou/bin/python reference_pipeline.py \
  --signal-dir /tmp/opencode/signal --work-dir /tmp/opencode/fixtures-drums0 \
  --targets drums --niter 0 --export-onnx
cd ../../demo/adtof-browser
PYTHONPATH=/tmp/opencode/adtof-src/ADTOF-b3968fb332f69b65ee07c089fc62f436503755db \
  TF_USE_LEGACY_KERAS=1 /tmp/opencode/venv-adtof/bin/python tools/export_model.py model/adtof.onnx
cp model/adtof.onnx ../drum-converter-browser/model/
cp /tmp/opencode/fixtures-drums0/drums-core.onnx ../drum-converter-browser/model/

# 11-track browser protocol: one full-page run per track.
cd ../drum-converter-browser
for mix in "/tmp/opencode/mdb/root/MDB Drums/audio/full_mix/"*_MIX.wav; do
  track=$(basename "$mix" _MIX.wav)
  mkdir -p "/tmp/opencode/e2e/$track"
  CHROME_PATH=/usr/bin/chromium node tools/e2e_mdb.mjs --audio "$mix" \
    --out-dir "/tmp/opencode/e2e/$track" --json-out "/tmp/opencode/e2e/$track/report.json"
done

# Ground-truth scoring per track, then the cross-track summary.
cd ../..
for mix in "/tmp/opencode/mdb/root/MDB Drums/audio/full_mix/"*_MIX.wav; do
  track=$(basename "$mix" _MIX.wav)
  PYTHONPATH=benchmark:research/mdb-drums /tmp/opencode/venv-ou/bin/python \
    demo/drum-converter-browser/tools/analyze_e2e.py \
    --report "/tmp/opencode/e2e/$track/report.json" --mixture "$mix" \
    --drums "/tmp/opencode/mdb/root/MDB Drums/audio/drum_only/${track}_Drum.wav" \
    --class-file "/tmp/opencode/mdb/root/MDB Drums/annotations/class/${track}_class.txt" \
    --subclass-file "/tmp/opencode/mdb/root/MDB Drums/annotations/subclass/${track}_subclass.txt" \
    --output "/tmp/opencode/e2e/$track/metrics.json"
done
/tmp/opencode/venv-ou/bin/python demo/drum-converter-browser/tools/aggregate_e2e.py \
  /tmp/opencode/e2e/*/metrics.json \
  --json-out /tmp/opencode/e2e/aggregate.json --markdown-out /tmp/opencode/e2e/aggregate.md

# Focused checks (10 Node tests and 7 Python tests passed here).
cd demo/drum-converter-browser
node --test test/taxonomy.test.mjs test/midi.test.mjs
cd tools
PYTHONPATH=../../../benchmark /tmp/opencode/venv-ou/bin/python \
  -m unittest test_product_taxonomy test_aggregate_e2e -v
python3 -m py_compile analyze_e2e.py aggregate_e2e.py product_taxonomy.py
cd ../../..
python3 scripts/lint_research_records.py --strict \
  docs/research/records/2026-12-16-adtof-cymbal-tom-taxonomy-alignment.md
```

The full 11-track loop is the protocol of
[`2026-12-15-browser-e2e-mdb-multi-track.md`](2026-12-15-browser-e2e-mdb-multi-track.md):
`tools/e2e_mdb.mjs`, then `tools/analyze_e2e.py`, then `tools/aggregate_e2e.py`. The aggregate
tool emits absolute native and product stem and mixture macro F1 per track in its
`## Per track` table, which is reproduced below.

## Metrics

- Macro F1 is the per-track mean over instruments that have support or predictions, then the
  mean across tracks. It is not recomputable from pooled counts.
- Per-instrument precision, recall and F1 come from pooled true positives, false positives and
  misses. Support is the reference count, predicted is the model count.
- The product view is the taxonomy after the change. The native view is the before view.
- SI-SDR, residual drums and non-drum LSD are unchanged by this task and are not repeated.

## Regressions

- No model or audio path changed. All 11 runs completed with no page error, no failed run,
  zero external network requests and zero requests carrying a body. The 10 focused Node tests
  for the taxonomy and MIDI writer pass, and the 7 Python mapping and per-track-table tests
  pass.
- `npm test` (the full demo suite including `test/separation.test.mjs`) is left to PR CI;
  the focused taxonomy, MIDI and Python tests cover this change.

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

Before rows are the native view; after rows are the product view, both from the 11-track
re-run. Non-cymbal instruments are identical before and after by construction. Cymbal support
735 is the sum of native crash support 94 and ride support 641.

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
| Drum stem | 0.5999 ± 0.2374 | 0.6808 ± 0.1686 | +0.0809 |
| Mixture | 0.5915 ± 0.2318 | 0.6622 ± 0.1659 | +0.0707 |

These are the re-run means ± population SD across the 11 tracks, and they reproduce the #109
collapsed-view values exactly. The gain is a measurement and taxonomy effect, not a model
improvement. It is large because ride was 641 of the 735 cymbal reference events and could
never match a separate ride class that ADTOF does not predict.

### Per-track evidence

Absolute macro F1 for the before (native) and after (product) views from the 11-track re-run,
one row per track. Reference support is the `Ref events` column (4,074 events in each view);
per-instrument support is in the pooled table above.

| Track | Audio s | Ref events | Native stem F1 | Product stem F1 | Native mix F1 | Product mix F1 | Native mix−stem | Product mix−stem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MusicDelta_Beatles | 36.4 | 122 | 0.5853 | 0.5853 | 0.5820 | 0.5820 | -0.0033 | -0.0033 |
| MusicDelta_Country1 | 34.7 | 69 | 0.4052 | 0.4052 | 0.3853 | 0.3853 | -0.0198 | -0.0198 |
| MusicDelta_FreeJazz | 104.3 | 699 | 0.3292 | 0.5238 | 0.3356 | 0.5277 | +0.0063 | +0.0039 |
| MusicDelta_Gospel | 75.7 | 500 | 0.6831 | 0.6831 | 0.7105 | 0.7105 | +0.0274 | +0.0274 |
| MusicDelta_Grunge | 41.9 | 280 | 0.8852 | 0.8852 | 0.8392 | 0.8392 | -0.0460 | -0.0460 |
| MusicDelta_Hendrix | 19.8 | 128 | 0.9677 | 0.9677 | 0.9280 | 0.9280 | -0.0398 | -0.0398 |
| MusicDelta_LatinJazz | 67.0 | 593 | 0.4315 | 0.6368 | 0.4252 | 0.6282 | -0.0063 | -0.0086 |
| MusicDelta_ModalJazz | 103.8 | 816 | 0.2323 | 0.5074 | 0.2179 | 0.4882 | -0.0144 | -0.0193 |
| MusicDelta_Punk | 28.8 | 206 | 0.8913 | 0.8913 | 0.8942 | 0.8942 | +0.0029 | +0.0029 |
| MusicDelta_SpeedMetal | 36.0 | 290 | 0.7295 | 0.7295 | 0.7270 | 0.7270 | -0.0024 | -0.0024 |
| MusicDelta_SwingJazz | 89.5 | 371 | 0.4591 | 0.6739 | 0.4616 | 0.5739 | +0.0025 | -0.1000 |

The mixture is better on 4 of 11 tracks before and 3 of 11 after. The SwingJazz after value
is partly a macro-F1 denominator artefact: the mixture product view has a zero-support tom
prediction that enters the mean as F1 0. The sign is not consistent in either view.

### MIDI validity

All 22 MIDI exports from the 11-track re-run (drum stem and mixture) parsed as format 1 with
one drum track, 480 ticks per quarter, tempo 500,000 µs, fixed velocity 100 and pitches drawn
only from `{35, 38, 42, 47, 49}` (the documented GM keys). No invalid note was found. The MIDI
writer is structurally unchanged: one drum track on channel 10, GM drum kit program, note-off
before note-on at equal ticks. The taxonomy only fixes the pitch source. Tests assert that
class 4 writes GM 49 and class 2 writes GM 47, that a mismatched class/pitch pair is rejected,
and that the parsed file contains both note-ons. The existing structural parser test passes.

### Python evaluation mapping test

`tools/test_product_taxonomy.py` exercises the Python path that the browser record cannot:
`product_taxonomy.project_events` and `evaluate_product_transcription` on synthetic
`DrumEvent` fixtures. It ran here against the pinned benchmark package with numpy 2.5.5, and
its 5 tests plus the 2 per-track table tests in `tools/test_aggregate_e2e.py` passed:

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

- The re-run is one run per track on the 11-track MIREX test split; timings are single-run and
  vary with CI load. F1 is deterministic and the native values reproduce #109 exactly. The
  per-track table reports macro F1 and total reference support; per-instrument support is in
  the pooled table, and per-track per-instrument details stay in the scratch aggregate JSON
  outside the checkout.
- The 11-track material is from one dataset and one official test split, all validation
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
from the 11-track re-run.

Next step: **separation quality**, not UI or streaming. Drums SI-SDR was negative on 9 of 11
tracks in this re-run as well, while WASM memory already plateaus and the exports are
structurally valid. The 11-track protocol has now been re-run with these tools (11 of 11
tracks) and the per-track before/after table is filled above; no further code change was
needed.
