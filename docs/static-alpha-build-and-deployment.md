# Static alpha build and deployment

This document covers the agent-deliverable part of
[#106](https://github.com/r0w4n/drum-converter/issues/106): building and serving a
reproducible static alpha bundle for a GitHub Pages project site at
`https://r0w4n.github.io/drum-converter/`. Repository settings and the Pages
workflow are owner-only and are documented here, not changed.

## What the build produces

`demo/drum-converter-browser/tools/build-static.mjs` assembles a deployable
directory (default `demo/drum-converter-browser/dist/`, gitignored):

| Path | Contents |
| --- | --- |
| `index.html`, `styles.css` | The alpha interface |
| `src/**` | Application, worker and DSP modules (`.js`, `.mjs`, `.json`) |
| `node_modules/onnxruntime-web/dist/ort*.mjs`, `ort*.wasm` | Vendored ONNX Runtime Web runtime |
| `model/manifest.json` | Model identities and licence notes (never weights); required for inference |
| `build-manifest.json` | Sorted inventory with byte sizes and SHA-256 per file |

The build refuses to copy `*.onnx`, `*.wav`, `*.mp3`, `*.mid` and other model or
audio extensions. Weights and audio stay outside the repository.

## Build and local serve

Export the two ONNX models first (see
`demo/drum-converter-browser/README.md`), then generate the identity manifest and
build with it:

```bash
cd demo/drum-converter-browser
npm ci
node tools/model-manifest.mjs \
  --drums model/drums-core.onnx \
  --adtof model/adtof.onnx \
  --out model/manifest.json
node tools/build-static.mjs --manifest model/manifest.json
node tools/serve.mjs --root dist 8080   # http://localhost:8080/
```

Open the page, choose audio, and supply the two ONNX models as described below.
A project-site deployment is served from `/drum-converter/`, so every asset
reference in the built tree is relative (`./`). The build fails if it finds a
root-relative `src="/..."`, `href="/..."`, module import or CSS `url(/...)`.

A build without `--manifest` contains no model identities. The page then cannot
verify any model and refuses to run inference, so a manifest-free bundle is only
useful for inspecting the interface. The build prints a warning in that case.

Two builds from the same commit and inputs are byte-identical: files are copied
verbatim in sorted order and `build-manifest.json` contains no timestamps. The
`test/build-static.test.mjs` check builds twice into temporary directories and
compares every file.

## Model loading without redistributing weights

No ONNX weights are committed or shipped in the build. Export the models as
described in `demo/drum-converter-browser/README.md`, then generate a local
manifest of identities:

```bash
cd demo/drum-converter-browser
node tools/model-manifest.mjs \
  --drums model/drums-core.onnx \
  --adtof model/adtof.onnx \
  --out model/manifest.json
```

The manifest contains SHA-256, byte size, labels, licence notes and
`redistribution: "not-approved"` for each model. The page verifies a model's
size and SHA-256 before creating an inference session and refuses to run when an
entry is absent or the checksum does not match:

- absent entry: tells the user to generate the manifest with `tools/model-manifest.mjs`;
- size/checksum mismatch: names expected and actual values and does not load the file;
- missing file: names the URL and the local export instructions.

Models can be served from `model/` or selected with the page's file inputs. A
selected file is read with `File.arrayBuffer()` and kept in memory as a blob URL;
it is never uploaded. The worker receives the model URL and the expected SHA-256
and repeats the check on the fetched bytes.

### Licence position

- Open-Unmix `umxhq` weights are MIT-distributed but trained on MUSDB18-HQ,
  whose terms are non-commercial.
- ADTOF code and weights are CC BY-NC-SA 4.0.

Neither model is adopted and redistribution is not approved. That is why the
build ships the runtime and the interface but never the weights. Users supply
them locally.

## Alpha interface

The page is labelled **experimental alpha** and provides:

- local audio selection (WAV, MP3 and other browser-decodable formats);
- staged progress with a cancel button (cancel terminates the worker);
- actionable errors for missing/invalid models and decode/inference failures;
- drumless WAV and drum-stem/mixture MIDI downloads;
- visible limitations: accuracy is not a product claim, MIDI velocity is fixed
  at 100, simplified peak picking, chunked rather than streaming memory, one
  WASM thread (no WebGPU claim), and browser support is not exhaustively tested.

A synchronous WASM call cannot be interrupted mid-call, so cancellation takes
effect between chunks.

## Verification

Focused, model-free checks:

```bash
cd demo/drum-converter-browser
npm test
CHROME_PATH=/usr/bin/chromium npm run browser-smoke:partial
```

`browser-smoke:partial` records every network request and fails on any
non-local request or any request with a body, which is the network evidence that
user audio is not uploaded. The full browser smoke needs both models and is run
by the owner or CI with `CHROME_PATH=/usr/bin/chromium npm run browser-smoke --
--seconds 30`. Where the licensed weights are absent, `npm run browser-smoke --
--synthetic-models` runs the same full page path with tiny Identity ONNX models:
it proves the runtime plumbing and file-selection integrity checks, not
Open-Unmix/ADTOF accuracy.

## Owner-only deployment steps (documented, not executed)

These require repository settings or protected workflow files and must be done
by the repository owner:

1. **Pages settings:** Settings → Pages → Source: *GitHub Actions* (or *Deploy
   from a branch* with the chosen branch and `/` folder). Project site URL:
   `https://r0w4n.github.io/drum-converter/`.
2. **Deployment workflow:** add a `.github/workflows/pages.yml` that provides the
   exported ONNX files from an owner-controlled location outside the repository
   (private artifact, secret store or self-hosted runner workspace), runs
   `npm ci`, generates `model/manifest.json` with `tools/model-manifest.mjs`, runs
   `node tools/build-static.mjs --manifest model/manifest.json`, and publishes
   `dist/` with `actions/upload-pages-artifact` and `actions/deploy-pages`. Never
   commit the weights. The agent did not create or modify this workflow.
3. **Branch protection:** require the build, unit-test and research-record lint
   checks before merge; restrict who can approve Pages deployments.
4. **First deploy:** merge the workflow, run it once, and confirm the project
   URL serves `index.html`, `model/manifest.json` and the vendored runtime with
   the correct `text/javascript` / `application/wasm` MIME types. A visitor can
   only run inference with ONNX files whose checksums match that manifest.

## Rollback

The build is a static artifact and no repository settings are changed by it:

- re-run the Pages deployment from the last known-good commit;
- or revert the deployment commit / disable the Pages workflow in repository
  settings (owner action);
- or switch Pages back to *Deploy from a branch* and serve the previous artifact.

No data migration is involved. Local model files are not part of the deployment.

## Known limitations

- No model weights are included, so a fresh deployment cannot run inference
  until the user supplies local ONNX files that match the deployed manifest.
  The manifest contains identities only; a bundle built without it cannot
  verify or run any model.
- Full browser smoke and real-music validation are not run in this environment
  because the weights and licensed audio are absent; those remain CI/owner runs.
- Accuracy, velocity estimation, multi-browser support and WebGPU are not
  claimed. Single-thread WASM is the default; threaded WASM needs COOP/COEP
  cross-origin isolation that plain GitHub Pages does not provide.
- Memory still grows with song length because the separated waveform and
  drumless buffer are retained (see the chunking research record).
