# Experiment: verify the deployed Pages alpha end to end against the live URL

- **Status:** complete: the live GitHub Pages alpha was driven in headless Chromium with the hosted real models and a licensed clip, and the remaining live acceptance gap in #106 is satisfied for this environment. Failures, if any, are recorded rather than masked.
- **Owner / issue:** [r0w4n/drum-converter#128](https://github.com/r0w4n/drum-converter/issues/128) (remaining live acceptance gap in [#106](https://github.com/r0w4n/drum-converter/issues/106))
- **Date:** 2026-12-16
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md) and [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (proposed). No model is adopted, no deployment is executed by this task, and the owner-managed Pages workflow is not modified.

## Hypothesis

The deployed project site `https://r0w4n.github.io/drum-converter/` serves a model
manifest that matches both hosted ONNX files, and the page detects them automatically
without manual file selection. Driving it with a licensed clip should complete
separation, the drumless WAV download, ADTOF transcription of the drum stem and the
mixture, and both MIDI downloads, with every request same-origin and body-free. The
hypothesis is falsified by a missing or mismatched hosted model, a page that needs
manual model selection, an invalid download, a page error, or any non-same-origin,
POST or body-carrying request.

## Baseline

The smoke harness could only drive a directory served by the local `tools/serve.mjs`
(`--root`), so the live URL had never been exercised by an agent. The packaged-page
record [`2026-12-16-static-alpha-real-model-validation.md`](2026-12-16-static-alpha-real-model-validation.md)
explicitly states that Pages deployment is owner-only and the live project URL was not
visited; it measured a locally served static bundle (29.38 s end to end on the 160.62 s
BabySlakh clip, 6.21 s on a 30 s synthetic WAV, 184.8 MiB WASM memory). The deployed site
was reachable in this run (`index.html` HTTP 200) and served the models described below.
There was no previous live measurement to compare against.

## Change

One tooling variable: `tools/browser_smoke.mjs` accepts `--base-url URL` and then

- does not start a local server or read a local model directory;
- fetches `model/manifest.json` and both ONNX files from the deployed site, checks each
  file's byte size and SHA-256 against the manifest, and fails on a missing or mismatched
  file before launching the browser;
- requires the page to report both models as found automatically, with no file input;
- checks every browser request against the deployed origin (GET/HEAD, no body,
  same-origin or blob/data) instead of the localhost origin;
- records page load and model-detection time and skips the DSP-only probe, which is not
  part of the deployed artifact.

`tools/smoke-config.mjs` gained the pure helpers `resolveBaseUrl` and `networkProblems`,
covered by `test/smoke-config.test.mjs`. No product code, model, threshold, chunking or
worker behaviour changed.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums MIREX test track `MusicDelta_Hendrix`, mixture WAV | 3,500,516 bytes, 19.844 s, SHA-256 `05b96f1d332e2a5becc50a71318de22bcf64b4754de0e58cd1fd6bcedf455f1e` (matches the committed manifest), fetched from pinned commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135` | CC BY-NC-SA 4.0, non-commercial research use under ADR-0001 | single smoke clip, not an accuracy split |
| Separation model | Open-Unmix `umxhq` drums core, ONNX as served live | 35,638,364 bytes, SHA-256 `d62281c730631782421473afbad76229cfae5159ce175a69c29053c80c93fa3d` | MIT weights trained on non-commercial MUSDB18-HQ; not adopted | none (pretrained) |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0, ONNX as served live | 1,817,478 bytes, SHA-256 `890f3870db1c1b506fa381b2e8c7d96db1a9e1400f335f596eef68d57dcde409` | CC BY-NC-SA 4.0; not adopted | none (pretrained) |
| Runtime | `onnxruntime-web` served by the site | 1.23.2 | Apache-2.0 | not applicable because this is a runtime |
| Browser driver | Chromium via `puppeteer-core` | Chromium 158.0.8127.0; `puppeteer-core` 24.34.0 | BSD-3-Clause for the driver | not applicable because this is tooling |

No weights or audio are committed. The clip is kept outside the checkout under
`/tmp/opencode/dc-live/`. No model training or evaluation split is used: the single
licensed clip is a functional smoke input, so there is no development, validation or
held-out partition to leak between.

The ADTOF ONNX serialisation is not byte-deterministic. The deployed file
(`890f3870`, 1,817,478 bytes) is a different valid serialisation from the earlier local
export (`9807008d`, 1,817,441 bytes), but the deployed manifest and the deployed file
agree exactly, which is what this check requires.

## Parameters

- Page: `https://r0w4n.github.io/drum-converter/index.html` over HTTPS, project-site base path.
- Separation: default 30 s chunks with 2 s overlap and a 1024-sample hop; the 19.844 s clip is one chunk.
- ADTOF: default 3000-frame chunks with 100-frame overlap, 100 fps.
- Runtime: single-thread WebAssembly, CPU only; WebGPU not used.
- MIDI: fixed velocity 100, simplified peak picking.
- Harness HTTP fetches use `cache: "no-store"`; the browser run itself used the normal HTTP cache on a first visit, and GitHub Pages serves `cache-control: max-age=600` for model files.
- No file input for models: automatic detection only.
- Clip length was not trimmed; `--seconds` is ignored when `--audio` is given.

## Execution environment

- Code commit: `3c914e2c37d8bd34d9b7b19154e79763d2389484` (clean base) plus the uncommitted `--base-url` harness change for this task; the trusted workflow owns branches and commits.
- OS / hardware: Linux 7.0.0-1020-azure x86_64, 4 vCPU, 15 GiB RAM, Central AI Workflow runner.
- Browser and version: headless Chromium 158.0.8127.0 via `puppeteer-core` 24.34.0.
- Runtime: Node.js 24.22.3 for the harness; WebAssembly single-thread in the browser.
- Dependencies: `onnxruntime-web` 1.23.2 and `puppeteer-core` 24.34.0 from `package-lock.json`.
- Live URL: `https://r0w4n.github.io/drum-converter/`.

## Exact commands

```bash
# Licensed clip (outside the checkout); the checksum matches the committed MDB manifest.
curl -fsSL -o /tmp/opencode/dc-live/MusicDelta_Hendrix_MIX.wav \
  'https://raw.githubusercontent.com/CarlSouthall/MDBDrums/b29e2d63c3a023506f4bf353c5b2e8a558eed135/MDB%20Drums/audio/full_mix/MusicDelta_Hendrix_MIX.wav'
sha256sum /tmp/opencode/dc-live/MusicDelta_Hendrix_MIX.wav

cd demo/drum-converter-browser
npm ci
node --test test/smoke-config.test.mjs
CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs \
  --base-url https://r0w4n.github.io/drum-converter/ \
  --audio /tmp/opencode/dc-live/MusicDelta_Hendrix_MIX.wav \
  --json-out /tmp/opencode/dc-live/live-smoke.json
npm test
```

## Reproducibility

- Random seeds: none; the models are fixed and inference is deterministic enough for a functional check.
- Number of runs and aggregation: one live run. Timings are single observations, not medians.
- Raw artifacts and logs: `/tmp/opencode/dc-live/live-smoke.json` and the clip, both outside the repository and not committed. The harness prints the same JSON to stdout.
- Steps for another agent: run the commands above with network access to the live site and the pinned MDB file; the harness fails on a missing or mismatched hosted model before launching Chromium.
- Known nondeterminism: wall-clock timings, HTTP cache state, GitHub Pages content at run time and model-load time vary between runs. The manifest and model checksums are the stable identity anchors.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Live model integrity | Hosted ONNX SHA-256 and size versus the hosted manifest | No live check existed | drums and ADTOF both match, `problems: []` | live check added |
| Page load | Wall time from `page.goto` to the load event | No live measurement | 621 ms (navigation `loadEventEnd` 616.9 ms, DOMContentLoaded 616.5 ms, transfer 3414 bytes) | not comparable |
| Automatic model detection | Wall time from load to the page's model status | No live measurement | 103 ms; both models reported found from the manifest, no file input | not comparable |
| End-to-end run | Page-reported total for the clip | Local packaged 29.38 s on a 160.62 s clip | 9.37 s on the 19.844 s clip | not comparable (different clip and network model load) |
| Stage timings | Page-reported per stage | Local packaged record | decode 0.34 s, model load 4.50 s, separation 2.30 s (STFT 0.60, ONNX 0.72, Wiener 0.65, iSTFT 0.31), drumless WAV 0.04 s, ADTOF 2.19 s, MIDI 0.00 s | model load includes downloading 37.5 MB over the network |
| WASM memory | Page-reported WASM linear memory after the run | 184.8 MiB plateau in longer runs | 153.9 MiB on this short clip | not a plateau test |
| Page JS heap | Page-reported `performance.memory` after the run | 28.8 MiB on the long licensed clip | 4.6 MiB | shorter clip; worker heap is not observable |
| Drumless WAV | Download name, bytes, RIFF/WAVE tags | Structural check in local runs | `MusicDelta_Hendrix_MIX-drumless.wav`, 3,500,516 bytes, RIFF/WAVE | valid |
| Drums MIDI | Download name, bytes, `MThd` tag | Structural check in local runs | `MusicDelta_Hendrix_MIX-drums.mid`, 1180 bytes, `MThd` | valid |
| Mixture MIDI | Download name, bytes, `MThd` tag | Structural check in local runs | `MusicDelta_Hendrix_MIX-mixture.mid`, 1236 bytes, `MThd` | valid |
| Onsets | Rendered rows versus the summary | Local runs checked the same invariant | 136 on the drum stem (HH 71, SD 33, BD 32), 144 on the mixture (HH 74, SD 38, BD 32), 280 rows | matches the summary |
| Network requests | Count, origin, method and body | Local runs had no body or foreign origin | 43 requests, all `https://r0w4n.github.io/` or `blob:`, GET/HEAD only, 0 with a body, `problems: []` | no upload or external inference origin |
| Page errors | Uncaught page errors | None in local runs | 0 | unchanged |

Accuracy metrics (precision, recall, F1, onset error, false positives and misses,
velocity error, SDR/SI-SDR, residual drums and non-drum damage) are **not reported**:
this record validates the deployed functional path, and the MDB run in
[`2026-12-15-browser-e2e-mdb-multi-track.md`](2026-12-15-browser-e2e-mdb-multi-track.md)
remains the accuracy evidence. Transcription from the original mixture versus the
separated stem is exercised (136 versus 144 onsets), but it is not scored here.

## Regressions

None observed. `test/smoke-config.test.mjs` passes 8 of 8 tests including the new
base-URL and network-check cases, and the full `npm test` suite passes (see Results).
The local mode still works: the model-free partial run loads the page, shows the
missing-model error and completes the 30 s DSP probe. The deployed run skipped the DSP
probe because `test/dsp-browser.html` is intentionally not part of the static artifact;
that is a documented scope limit, not a hidden failure. No product metric was changed,
so no accuracy guard was affected.

## Results

- The live manifest at `https://r0w4n.github.io/drum-converter/model/manifest.json` returned HTTP 200. The hosted drums model (35,638,364 bytes) and ADTOF model (1,817,478 bytes) both matched its SHA-256 and byte size, so the deployed model set is internally consistent.
- The page loaded in 621 ms, detected both models automatically in 103 ms and enabled the run button without any model file selection.
- The full flow completed with no page error and no run error. End to end took 9.37 s: decode 0.34 s, model load 4.50 s, separation 2.30 s, drumless WAV 0.04 s, ADTOF 2.19 s and MIDI 0.00 s. Model load includes downloading the 37.5 MB of ONNX weights over the network.
- The drumless WAV was 3,500,516 bytes with RIFF/WAVE tags; the drums MIDI was 1180 bytes and the mixture MIDI 1236 bytes, both with `MThd`. All three downloads passed the structural checks (`downloadProblems: []`).
- WASM linear memory after the run was 153.9 MiB and page JS heap 4.6 MiB. Worker JS heap is not observable in headless Chromium.
- All 43 browser requests were same-origin to `https://r0w4n.github.io/` or in-page `blob:` URLs, all were GET or HEAD, none carried a request body, and there were no POST requests. The only model requests were the two HEAD probes and the two GET downloads from the project site; ONNX Runtime Web and its WASM binary came from the same site. No external inference origin was contacted.
- The live acceptance statement for #106 is: **satisfied in this environment**. The deployed URL was exercised in headless Chromium with the hosted real models and a licensed clip, the full flow produced structurally valid downloads, network evidence shows no upload, and time, heap and WASM memory are recorded.

## Limitations

- One Chromium version on one Linux runner; Firefox, Safari, mobile and WebGPU are not validated.
- One 19.844 s MDB track used as a smoke input, not an accuracy evaluation. No precision, recall, F1, SI-SDR or velocity metric is claimed, and the onset counts are not ground-truth scores.
- The downloads are checked structurally (RIFF/WAVE and `MThd`), not by listening or by comparing the drumless content to the mixture.
- WASM memory and heap are single short-clip observations. They do not demonstrate the plateau seen on longer clips, and worker heap is unobservable.
- The live site is mutable: a later deployment, CDN cache state or `cache-control: max-age=600` can change what a repeat run sees. Re-run the harness after any deployment.
- Model licences remain unresolved for general redistribution: Open-Unmix weights derive from non-commercial MUSDB18-HQ and ADTOF is CC BY-NC-SA 4.0. Serving user-supplied local files or the approved alpha does not change that position.
- Pages deployment is owner-managed; this record does not change or re-run the workflow, and the MDB clip is used only under the non-commercial research terms of ADR-0001.

## Adoption recommendation

Accept the live verification for #106 in this environment and keep the `--base-url` harness as the repeatable live check. Re-run it after deployment changes. Do not adopt either model or change the architecture on the strength of this record: it demonstrates the deployed functional path, not musical quality or a general redistribution right.
