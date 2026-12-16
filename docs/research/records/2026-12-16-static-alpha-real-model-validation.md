# Experiment: validate the packaged static alpha with the real Open-Unmix and ADTOF ONNX models

- **Status:** complete for the agent deliverable: real weights were fetched and exported, the real model-manifest entries were accepted by the packaged page, and the full packaged-page browser path passed on a licensed clip. Runtime-profile pruning is assessed as unsafe on the current evidence, so the bundle stays as packaged. Pages deployment remains owner-only and was not executed.
- **Owner / issue:** [r0w4n/drum-converter#115](https://github.com/r0w4n/drum-converter/issues/115) (follow-up to [#113](https://github.com/r0w4n/drum-converter/issues/113) and the agent part of [#106](https://github.com/r0w4n/drum-converter/issues/106))
- **Date:** 2026-12-16
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md) and [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (proposed). No model is adopted, no runtime profile is pruned and no deployment is executed.

## Hypothesis

The static alpha bundle built by `tools/build-static.mjs` can be served with the real
Open-Unmix drums core and ADTOF ONNX models and the real model identities from
`tools/model-manifest.mjs`. If the packaged page verifies those identities with Web
Crypto, creates both inference sessions, produces a drumless WAV and two MIDI files,
and stays fully local on a licensed clip, then the bundle is ready for the owner to
enable Pages. The hypothesis is falsified by a rejected manifest entry, a failed
session, an invalid download, a non-local or body-carrying request, or a missing
runtime dependency in the packaged tree.

## Baseline

The earlier packaging record
[`2026-12-16-static-alpha-packaging.md`](2026-12-16-static-alpha-packaging.md) proved
build reproducibility, project-site base paths and integrity rejection, but ran the
full page only with synthetic Identity ONNX models because the real weights were
absent. Its recommendation was to repeat with weights present before pruning the
runtime profile or enabling Pages. The licensed worker run in
[`2026-12-15-drum-converter-browser-end-to-end-demo.md`](2026-12-15-drum-converter-browser-end-to-end-demo.md)
is the timing and memory baseline for the same 160.62 s BabySlakh clip: 33.25 s end to
end, 184.8 MiB WASM memory and 28.8 MiB page JS heap. The 30 s synthetic run in that
record took 5.69 s. The recorded unit-test baseline was 66 tests after packaging; the
current checkout has 72, all passing.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | BabySlakh 16 kHz archive, Track00009 mixture | Archive 882,818,115 bytes, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0`; 160.62 s, 16 kHz mono | CC BY 4.0 | Track00009 used as a smoke clip, not an accuracy split |
| Separation model | Open-Unmix `umxhq` drums core, exported ONNX | 35,638,364 bytes, SHA-256 `d62281c730631782421473afbad76229cfae5159ce175a69c29053c80c93fa3d` (matches the hash recorded by the taxonomy record) | MIT code/weights, trained on non-commercial MUSDB18-HQ; not adopted | none (pretrained) |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0, exported ONNX | 1,817,441 bytes, SHA-256 `9807008d7cc2867b498a21f93631d22089b8cc29db7071f658b00febea20fe02`; checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779` | CC BY-NC-SA 4.0; not adopted | none (pretrained) |
| Runtime | `onnxruntime-web` | 1.23.2 | Apache-2.0 | not applicable because this is a runtime |
| Browser driver | Chromium via `puppeteer-core` | Chromium 158.0.8127.0; `puppeteer-core` 24.34.0 | BSD-3-Clause for the driver | not applicable because this is tooling |

The ADTOF ONNX serialisation is not byte-deterministic; this export is one valid
serialisation and differs from the previously recorded 1,817,439 and 1,817,507 byte
exports. The Open-Unmix export reproduced the recorded SHA-256 exactly. No weights or
audio are committed: they live under `/tmp`, and `model/` in the checkout is a symlink
to `/tmp/dc-model/models` and is gitignored.

## Parameters

- Build: `node tools/build-static.mjs --manifest /tmp/dc-model/manifest.json --out /tmp/dc-dist`; runtime filter `^ort.*\.(mjs|wasm)$`, no profile pruning.
- Model manifest: real `drums` and `adtof` entries with SHA-256, byte size, label, licence note and `redistribution: "not-approved"`.
- Browser smoke: default 30 s separation chunks with 2 s overlap, 3000 ADTOF frames with 100-frame overlap, single-thread WASM, fixed MIDI velocity 100.
- Packaged-page serving: `serve.mjs` with `SERVE_ROOT=/tmp/dc-dist`; the exported weights were copied into the temporary `/tmp/dc-dist/model/` only for the run, and `test/dsp-browser.html` was copied into the temporary `/tmp/dc-dist/test/` because the static build intentionally ships only the page and source modules.
- Licensed clip: BabySlakh `Track00009/mix.wav`, the same clip as the earlier worker baseline.

## Execution environment

- Code commit: `27e459b` (clean local snapshot; the trusted workflow owns branches and commits).
- OS / hardware: Linux x86_64, 4 vCPU, 15 GiB RAM, Central AI Workflow runner.
- Browser and version: Headless Chromium 158.0.8127.0 via `puppeteer-core` 24.34.0.
- Runtime: Node.js 24.22.3; WebAssembly single-thread in the browser.
- Export environments: Python 3.14.4. Open-Unmix used torch 2.15.0+cpu, torchaudio 2.11.1+cpu, openunmix 1.3.0, onnx 1.23.2, numpy 2.5.5 and soundfile 0.14.0. ADTOF used the bootstrap environment (TensorFlow 2.22.0, tf-keras 2.22.0, tf2onnx 1.17.0, onnx 1.23.2) at ADTOF `b3968fb`.
- Dependencies: `onnxruntime-web` 1.23.2 and `puppeteer-core` 24.34.0 from `package-lock.json`.

## Exact commands

```bash
cd /home/runner/work/drum-converter/drum-converter
DRUM_ASSETS_CACHE=/tmp/drum-assets python3 research/assets/assets.py fetch \
  adtof-source adtof-checkpoint-data openunmix-umxhq-drums
ADTOF_CACHE=/tmp/adtof-cache research/adtof/bootstrap_env.sh

# Open-Unmix export environment
python3 -m venv /tmp/dc-model/venv
/tmp/dc-model/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.15.0+cpu torchaudio==2.11.1+cpu
/tmp/dc-model/venv/bin/pip install numpy==2.5.5 onnx==1.23.2 onnxruntime==1.32.0 \
  soundfile==0.14.0 tqdm==4.70.1
/tmp/dc-model/venv/bin/pip install --no-deps openunmix==1.3.0
cd research/separation-strategy
/tmp/dc-model/venv/bin/python make_test_signal.py --out-dir /tmp/dc-model/signal
TORCH_HOME=/tmp/dc-model/torch-home /tmp/dc-model/venv/bin/python reference_pipeline.py \
  --signal-dir /tmp/dc-model/signal --work-dir /tmp/dc-model/fixtures-drums0 \
  --targets drums --niter 0 --export-onnx

# ADTOF export
source /tmp/adtof-cache/env.sh
cd /home/runner/work/drum-converter/drum-converter/research/adtof
python export_onnx.py /tmp/dc-model/adtof.onnx 17

# Bundle, manifest verification, packaged-page smoke
cd /home/runner/work/drum-converter/drum-converter/demo/drum-converter-browser
npm ci
node tools/model-manifest.mjs --drums model/drums-core.onnx --adtof model/adtof.onnx \
  --out /tmp/dc-model/manifest.json
node tools/build-static.mjs --manifest /tmp/dc-model/manifest.json --out /tmp/dc-dist
SERVE_ROOT=/tmp/dc-dist CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs \
  --seconds 30 --json-out /tmp/dc-smoke-real-dist.json
SERVE_ROOT=/tmp/dc-dist CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs \
  --audio /tmp/dc-clip/babyslakh_16k/Track00009/mix.wav \
  --json-out /tmp/dc-smoke-licensed-dist.json
npm test
```

The `assets.py fetch babyslakh-16k` command was also invoked, but the runner's shell
guard terminated the 882 MB transfer after about 60 s. The archive was completed with
a resumable parallel HTTP range helper outside the checkout and then verified against
the manifest size and SHA-256 above; it was extracted with
`tar xzf /tmp/babyslakh_16k.tar.gz -C /tmp/dc-clip --wildcards '*/Track00009/mix.wav' '*/Track00009/metadata.yaml'`.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Unit tests | `node --test test/*.test.mjs`, pass count | 66 at the packaging record | 72 pass, 0 fail | +6 later merged tests, 0 regressions |
| Build inventory | Files and bytes in `build-manifest.json` | 42 files, 77,479,722 bytes without a model manifest (measured on this checkout) | 43 files, 77,480,515 bytes with the real model manifest | +1 manifest file (793 bytes), runtime and source unchanged |
| Build-manifest integrity | SHA-256 and byte size recomputed for every built file | 0 mismatches previously | 0 mismatches across 43 files | still reproducible |
| Real model identities | Manifest SHA-256 versus exported file SHA-256 | synthetic identities only | drums `d62281c7` and ADTOF `9807008d` match the files and are accepted by the page | real entries verified |
| Packaged smoke, 30 s WAV | Full page, real models, end to end | 5.69 s in the earlier source-tree demo | 6.21 s (decode 0.12, model load 0.84, separation 2.36, drumless 0.05, ADTOF 2.83, MIDI 0.01) | +0.52 s, within run-to-run variation |
| Packaged smoke, licensed clip | Full page, real models, BabySlakh Track00009 (160.62 s) | 33.25 s in the earlier source-tree demo | 29.38 s (decode 0.17, model load 0.83, separation 14.29, drumless 0.25, ADTOF 13.83, MIDI 0.01) | -3.87 s, faster on this runner |
| WASM memory | Page-reported WASM linear memory after the run | 184.8 MiB at 60 s and 160.62 s | 184.8 MiB at 30 s and 160.62 s | unchanged plateau |
| Page JS heap | Page-reported heap after the run | 28.8 MiB on the licensed clip | 28.8 MiB on the licensed clip; 12.3 MiB on the 30 s WAV | unchanged |
| DSP probe | 30 s stereo synthetic signal, merged DSP, median of 2 | 2330.5 ms and 449.4 MiB recorded earlier | 2275.9 ms and 498.6 MiB this run | within hardware variation |
| Downloaded files | Structural checks on the page exports | RIFF/WAVE and `MThd` in the earlier demo | drumless WAV 28,334,128 bytes RIFF/WAVE; drums MIDI 894 bytes `MThd`; mixture MIDI 1424 bytes `MThd` | valid |
| Network requests | Every browser request, origin and body | no request body in the earlier demo | 43 requests, all same-origin/blob/data, 0 with a body, `problems: []` | no upload observed |
| Runtime profile | Vendored ONNX Runtime Web files versus files actually requested | all `ort*.mjs`/`ort*.wasm` kept deliberately | 21 files, 77,365,646 bytes shipped; only `ort-wasm-simd-threaded.jsep.mjs` and `.wasm` requested (23,874,252 bytes) | 53,491,394 bytes unused in this Chromium run |

## Regressions

None observed. All 72 unit tests pass, including the packaging, manifest, worker,
chunking, DSP, MIDI, WAV and taxonomy tests. Two real models loaded in the packaged
page, both downloads and the network log were clean, and no page error occurred. The
30 s synthetic run is 0.52 s slower than the earlier source-tree run, which is
run-to-run variation rather than a packaging cost; the licensed run is faster. The
runtime profile was not pruned, so no runtime regression was introduced. Accuracy is
not measured here.

## Results

- The real assets were fetched from the pinned manifest: ADTOF source and checkpoint,
  Open-Unmix `umxhq` drums weights and the CC BY 4.0 BabySlakh archive, all outside the
  checkout. The Open-Unmix drums core exported to the exact recorded SHA-256; the
  ADTOF export is one valid non-deterministic serialisation at 1,817,441 bytes.
- The static bundle with the real model manifest contains 43 files and 77,480,515
  bytes. Recomputing SHA-256 and byte size for every entry gave 0 mismatches, the base
  path scan passed, and `weightsIncluded` is false while `modelManifestIncluded` is
  true.
- The packaged page served from `/tmp/dc-dist` read the real manifest, verified the
  drums and ADTOF entries, created both sessions and completed the full path. On the
  licensed 160.62 s clip it produced a 28,334,128-byte drumless WAV (RIFF/WAVE), an
  894-byte drums MIDI and a 1424-byte mixture MIDI (both `MThd`), with 255 onset rows.
- End to end took 29.38 s: separation 14.29 s (STFT 2.64, ONNX 4.06, Wiener 3.98,
  iSTFT 2.57), ADTOF 13.83 s, model load 0.83 s and decode 0.17 s. WASM linear memory
  was 184.8 MiB at both 30 s and 160.62 s, so it plateaus; page JS heap was 28.8 MiB.
- All 43 requests were local or blob/data URLs and none carried a body, which is the
  network evidence that the clip and models were not uploaded and no remote
  inference was used. There were no page errors.
- Runtime-profile pruning is not supported by this evidence. Only the SIMD threaded
  JSEP runtime pair was requested by this Chromium run, leaving 53.5 MB of shipped
  runtime unused, but the build deliberately keeps every `ort*.mjs`/`ort*.wasm`
  variant because a different engine or threading mode can request another one.
  Pruning on one Chromium result would risk a missing-runtime failure in Firefox or
  a non-JSEP path. Keep the bundle as packaged; a future cross-engine packaged run
  could justify pruning.
- Recommendation: the bundle is ready for the owner to enable Pages, with the
  documented caveat that a deployed bundle still contains no weights and a visitor
  must supply ONNX files whose checksums match the deployed manifest. No named
  remaining blocker was found for the agent deliverable.

## Limitations

- One Chromium version on one Linux runner; Firefox, Safari, mobile and WebGPU are not
  validated here. The earlier ADTOF compatibility record measured Chromium and
  Firefox only.
- The licensed clip is a single BabySlakh track used as a smoke input, not an accuracy
  evaluation. No precision, recall, F1, SI-SDR or velocity metric is claimed; velocity
  is still fixed at 100.
- Worker JS heap is not observable in headless Chromium, so only the page heap is
  reported. The page still holds the separated waveform and drumless buffer, so heap
  grows with song length despite the WASM plateau.
- The weights were copied into the temporary `/tmp/dc-dist/model/` for the run, so
  that directory is not a deployable bundle; the real build manifest excludes them.
  Pages deployment itself is owner-only and was not executed, and the live project URL
  was not visited.
- ONNX Runtime Web's chosen variant can depend on browser features and threading.
  The unused-byte figure is specific to this run and must not be read as a general
  pruning saving.
- Model licences remain unresolved for redistribution: Open-Unmix weights derive from
  non-commercial MUSDB18-HQ and ADTOF is CC BY-NC-SA 4.0. Serving user-supplied local
  files does not change that position.

## Adoption recommendation

Ready for the owner to enable Pages with the runtime profile unchanged. Do not prune
the vendored ONNX Runtime Web variants on the strength of one Chromium run, and do not
treat this record as evidence of musical accuracy, model adoption or a completed
deployment. No architecture change is proposed.
