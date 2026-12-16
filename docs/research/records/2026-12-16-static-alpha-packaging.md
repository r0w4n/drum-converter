# Experiment: package the Drum Converter alpha for static hosting

- **Status:** complete for the agent deliverable: reproducible static build, project-site base path, model-integrity manifest, alpha interface, model-free browser smoke and a full browser smoke with synthetic Identity ONNX models. A full smoke with the real licensed weights and Pages deployment are deferred to an owner or CI run with those weights.
- **Owner / issue:** [r0w4n/drum-converter#113](https://github.com/r0w4n/drum-converter/issues/113) (agent-deliverable part of [#106](https://github.com/r0w4n/drum-converter/issues/106))
- **Date:** 2026-12-16
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md) and [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (proposed). No model is adopted and no deployment is executed.

## Hypothesis

A static bundle can be assembled reproducibly for the project site
`https://r0w4n.github.io/drum-converter/` using only relative asset paths, shipping the
ONNX Runtime Web runtime but no model weights. The page can require a local
SHA-256 manifest before creating an inference session, so absent or mismatched models
produce actionable errors instead of silent inference. The hypothesis is falsified if
two builds differ, if a root-relative path appears in the bundle, if weights or audio
enter the bundle, or if integrity failures are not rejected.

## Baseline

Before this change the demo was served from its source directory: the worker imported
`node_modules/onnxruntime-web/dist/ort.min.mjs`, there was no static bundle, no
base-path check, no model manifest and no checksum verification. Existing merged
evidence: [`2026-12-15-drum-converter-browser-end-to-end-demo.md`](2026-12-15-drum-converter-browser-end-to-end-demo.md)
and [`2026-12-15-browser-chunking-worker-memory.md`](2026-12-15-browser-chunking-worker-memory.md).
The recorded unit-test baseline was 48 tests; the current checkout has 66 after later
merged work, all passing.

## Change

One packaging variable: add a deterministic static build plus local model identity
checking, without changing DSP, model, thresholds, chunking or the worker pipeline.
`tools/build-static.mjs` copies the page, source modules and sorted ONNX Runtime Web
`ort*.mjs`/`ort*.wasm` files, optionally a model manifest, and writes a sorted
`build-manifest.json`. It rejects model/audio extensions and root-relative URLs.
`src/model-manifest.js` parses the manifest and verifies byte size and SHA-256 with Web
Crypto before `InferenceSession.create`; both model loaders require the expected hash and
the worker forwards it, so an omitted hash is rejected with the missing-entry error
instead of creating an unverified session. The page can read user-selected ONNX files
locally (never uploaded) when `model/` is absent, and the documented static build includes
the manifest because a bundle without it cannot verify or run any model.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | None used for this packaging check | N/A: no audio dataset was processed in this task | N/A | N/A |
| Separation model | Open-Unmix `umxhq` drums core, ONNX | Recorded ONNX SHA-256 `d62281c730631782421473afbad76229cfae5159ce175a69c29053c80c93fa3d` (from the taxonomy record); not present in this environment | MIT code/weights, trained on non-commercial MUSDB18-HQ; not adopted | none (pretrained) |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0 | Recorded checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`; ONNX serialisation is not byte-deterministic | CC BY-NC-SA 4.0; not adopted | none (pretrained) |
| Runtime | `onnxruntime-web` | 1.23.2 | Apache-2.0 | not applicable because this is a runtime |
| Browser driver | Chromium via `puppeteer-core` | Chromium 158.0.8127.0; `puppeteer-core` 24.34.0 | BSD-3-Clause for the driver | not applicable because this is tooling |

No weights or audio are committed. The manifest records identities and licence notes
only, and each entry carries `redistribution: "not-approved"`.

## Parameters

- Build inventory order: sorted relative paths; no timestamps or environment values in
  `build-manifest.json`.
- Runtime copy filter: `^ort.*\.(mjs|wasm)$` from `onnxruntime-web/dist`; all matching
  variants are kept so the runtime cannot request a missing file. Profile pruning is
  left for a future full browser run.
- Integrity: SHA-256 over the exact fetched or selected bytes is mandatory; a missing
  expected hash is rejected before `InferenceSession.create`. The byte-size check is
  optional. No model is passed to ONNX Runtime before the check succeeds.
- Base-path patterns rejected: root-relative HTML `src`/`href`/`action`, module imports,
  dynamic imports and CSS `url()`.
- Unchanged defaults: 30 s separation chunks with 2 s overlap, 3000 ADTOF frames with
  100-frame overlap, single-thread WASM, fixed MIDI velocity 100.

## Execution environment

- Code commit: `c3d892d` (clean local snapshot; the trusted workflow owns branches and commits).
- OS / hardware: Linux x86_64, 4 vCPU, 15 GiB RAM, Central AI Workflow runner.
- Browser and version: Headless Chromium 158.0.8127.0 via `puppeteer-core` 24.34.0.
- Runtime: Node.js 24.22.3; WebAssembly single-thread in the browser.
- Dependencies: `onnxruntime-web` 1.23.2, `puppeteer-core` 24.34.0 (pinned in `package-lock.json`).

## Exact commands

```bash
cd demo/drum-converter-browser
npm ci
node --test test/*.test.mjs
node tools/build-static.mjs --out /tmp/dc-dist-a
node tools/build-static.mjs --out /tmp/dc-dist-b
diff -r /tmp/dc-dist-a /tmp/dc-dist-b
CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs --allow-missing-models --json-out /tmp/dc-smoke-partial.json
CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs --synthetic-models --seconds 2 --json-out /tmp/dc-smoke-synthetic.json
```

The recorded build commands ran without weights, so they did not include a model
manifest. A runnable bundle adds `--manifest model/manifest.json`, generated with
`tools/model-manifest.mjs` from the exported ONNX files. The `--synthetic-models`
smoke derives a temporary manifest from the generated Identity models, so it validates
the integrity plumbing without claiming the real weights were present.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Unit tests | `node --test test/*.test.mjs`, pass count | 48 at the earlier browser record; later merged work added tests | 66 pass, 0 fail, including 13 new build/manifest tests | +13 new tests, 0 regressions |
| Build reproducibility | `diff -r` between two builds plus per-file SHA-256 | no build existed | identical, 42 files and 77,479,511 bytes in both | reproducible |
| Base-path safety | Rejected root-relative references in the built tree | unchecked | 0 problems; all references relative | project-site safe |
| Weights/audio in bundle | Forbidden extension scan | unchecked | 0 ONNX/WAV/MP3/MIDI files; `weightsIncluded: false` | no redistribution |
| Manifest integrity | Match, mismatch, size mismatch, missing entry, unknown role | no verification | all rejected/accepted as specified; mismatch reports expected and actual | enforced |
| Browser smoke (model-free) | Page load, missing-model error, 30 s merged DSP probe, request log | prior recorded run | pass; no page errors; no network problems | pass |
| Browser smoke (full, synthetic) | Page load, served models, local-file re-selection, separation, drumless WAV, ADTOF, MIDI, request log | no full run without weights | pass; `fullRun.error` null, all downloads valid, 44 requests and 0 with a body, no page errors | plumbing validated, accuracy not |
| Network requests | Every browser request logged for origin and body | not asserted in smoke before | all same-origin/blob/data, no request body; `problems: []` | no upload observed |
| DSP latency / JS heap | 30 s stereo synthetic signal, merged DSP, median of 2 | 2330.5 ms / 449.4 MiB recorded earlier | 2960.0 ms / 408.3 MiB this run | within run-to-run hardware variation |

The recorded build manifest index for `index.html` is
`0c3260bac00decc8d2a74decda66702ee6be854fda6b1fed198837c720a64d34` (7699 bytes).

## Regressions

None observed: all 66 unit tests pass, including every pre-existing DSP, separation,
chunking, worker-protocol, MIDI, WAV, taxonomy and smoke-config test. The model-free
browser smoke reports no page errors and no non-local or body-carrying requests. Full
browser inference was not run, so a runtime regression there is unverified, not absent.

## Results

- The real build over the installed runtime produced 42 files and 77,479,511 bytes;
  two independent builds were byte-identical under `diff -r`. The manifest contains
  sorted path, byte size and SHA-256 for each file and no timestamp.
- The base-path scan found no root-relative URL in HTML, CSS, modules or JSON.
- No `.onnx`, `.wav`, `.mp3` or `.mid` file entered the bundle; the build refuses those
  extensions and the test asserts their absence.
- Model integrity: Web Crypto SHA-256 matched the known `abc` vector
  (`ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad`); matching bytes
  were accepted; checksum mismatch, size mismatch, missing manifest entry and unknown
  role were rejected with actionable messages. These are synthetic fixtures, not the
  real ONNX weights.
- Model-free browser smoke passed: the page reported missing models, the forced run
  produced the expected not-found error, the 30 s DSP probe ran twice at 1292 frames
  and 2049 bins, and the request log had no non-local request and no request body.
- Full-page browser smoke with synthetic Identity ONNX models passed
  (`tools/synthetic-models.mjs`, deterministic bytes, deleted afterwards). The page
  detected the served models, the same files were re-selected through the local file
  inputs and accepted after SHA-256 verification, and the run produced a drumless WAV
  (RIFF/WAVE, 352844 bytes) and two MIDI files (`MThd`). The 44 logged requests were
  all same-origin/blob/data and none carried a body; there were no page errors. These
  models have the real tensor shapes but no trained behaviour, so this is plumbing
  evidence only.
- Owner-only Pages settings and workflow were documented in
  [`docs/static-alpha-build-and-deployment.md`](../../docs/static-alpha-build-and-deployment.md)
  and were not executed.

## Limitations

- The real Open-Unmix and ADTOF weights were not available, so the full browser path
  was run with synthetic Identity ONNX models instead. That exercises file selection,
  integrity verification, session creation, the worker, WAV/MIDI downloads and the
  network log, but not trained inference, musical output or the recorded model hashes.
  Accuracy and real-model parity remain unverified.
- A manifest-free build is interface-only: the page rejects every model without an
  expected checksum. The documented build and owner workflow now include the manifest,
  but no deployed Pages bundle was produced or visited here.
- No Pages deployment was executed; repository settings and `.github/` workflows remain
  owner-only. The documented runbook is unverified against a live Pages deployment.
- The 77 MB runtime bundle is dominated by ONNX Runtime Web WASM variants. Pruning to
  the single-thread non-JSEP profile needs a full browser run before it is safe.
- The page still holds the separated waveform and drumless buffer, so memory grows with
  song length; cancellation cannot interrupt a synchronous WASM call.
- Browser coverage is one Chromium version on one Linux runner. Firefox, Safari,
  mobile and WebGPU are not validated.
- Model licences remain unresolved for redistribution: Open-Unmix weights derive from
  non-commercial MUSDB18-HQ and ADTOF is CC BY-NC-SA 4.0. Serving user-supplied local
  files does not change that position.

## Adoption recommendation

Repeat with weights present in the owner/CI environment: run the full browser smoke,
verify the real manifest entries, and only then decide whether to prune the runtime
profile or enable Pages. Do not treat this record as evidence of musical accuracy,
model adoption or deployment. No architecture change is proposed.
