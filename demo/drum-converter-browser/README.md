# Drum Converter end-to-end browser demo

Fully local prototype of the Drum Converter pipeline. The page is an
**experimental alpha** and **non-commercial research software**: it demonstrates
the integrated path, not product accuracy. It is not a commercial service.

Model assets are licensed separately from the application source; see
[`MODEL-LICENSES.md`](MODEL-LICENSES.md).

> Static alpha packaging, project-site base paths, the model-integrity manifest
> and the owner-only Pages runbook are documented in
> [`docs/static-alpha-build-and-deployment.md`](../../docs/static-alpha-build-and-deployment.md).

Pipeline:

```
WAV/MP3 ──Web Audio──▶ stereo + mono 44.1 kHz
         ──Open-Unmix DSP + ONNX WASM──▶ drums stem
         ──mixture - drums──▶ drumless WAV download
         ──ADTOF features + ONNX WASM──▶ onsets (drum stem by default;
                                          mixture only with ?compare=mixture)
         ──MIDI writer──▶ MIDI downloads
```

No upload, backend or remote inference. The page is static; both ONNX models and
`onnxruntime-web` are served from the same directory. This is a research demo,
**not the product UI**.

## Status and evidence

The demo integrates already-merged components; it does not adopt a model.
Measured evidence for this demo is in
[`docs/research/records/2026-12-15-drum-converter-browser-end-to-end-demo.md`](../../docs/research/records/2026-12-15-drum-converter-browser-end-to-end-demo.md)
and, for the chunked worker pipeline,
[`docs/research/records/2026-12-15-browser-chunking-worker-memory.md`](../../docs/research/records/2026-12-15-browser-chunking-worker-memory.md).
Headline results from those records:

- Unit tests: 48 pass, covering DSP (Wiener multi-window), ADTOF feature parity,
  MIDI structure, WAV structure, audio helpers, separation shape/subtraction,
  chunk planning/overlap-add, 30 s chunked-vs-unchunked parity, chunked ADTOF
  inference, the worker protocol, the app worker lifecycle (progress, cancel,
  error) and source identity.
- Full page in headless Chromium with both exported ONNX models on a 30 s
  synthetic, licence-free WAV: 5.69 s end to end (decode 0.12 s, model load
  0.79 s, separation 2.19 s, drumless WAV 0.05 s, ADTOF 2.53 s for both passes,
  MIDI 0.01 s), 184.8 MiB WASM memory and 440.5 MiB JS heap. The drumless WAV and
  both MIDI downloads passed structural checks. That recorded ADTOF figure is
  for the two-pass comparator; the production path now transcribes only the
  drum stem once.
- Headless Chromium DSP probe on a 30 s stereo synthetic signal: 2330.5 ms
  median for STFT + mask + iSTFT (1292 frames, 2049 bins), 449.4 MiB JS heap
  after the run. This uses a stub magnitude model, not ONNX.
- Real-model probe with the exported Open-Unmix drums core (`tools/model_probe.mjs`):
  30 s parity at 10 s chunks / 2 s overlap is drums SI-SDR 40.20 dB / max abs
  1.40e-2 and drumless 50.28 dB / 1.40e-2 against the documented 30 dB / 0.02
  gate. A 180 s run took 23.47 s (DSP 14.71 s, model 7.85 s), with **128.25 MiB
  WASM memory at both 30 s and 180 s (it plateaus)** and a 603.9 MiB peak JS heap
  (heap still grows with output length).
- Full worker pipeline with both exported models on a **licensed** multi-minute
  clip (BabySlakh `Track00009`, CC BY 4.0, 160.62 s): **33.25 s end to end**
  (decode 0.20 s, model load 0.93 s, separation 16.49 s, drumless WAV 0.23 s,
  ADTOF 15.40 s, MIDI 0.00 s), **184.8 MiB WASM memory at both 60 s and 160.62 s
  (it plateaus)** and 28.8 MiB page JS heap. A 60 s excerpt of the same clip took
  13.21 s. The drumless WAV and both MIDI downloads passed structural checks.
  Worker JS heap is not observable in headless Chromium.

The 30 s synthetic clip demonstrates the integrated path and exports; the
licensed BabySlakh run demonstrates the worker path and memory scaling. Neither
claims musical quality. The smoke test drives the full page when both
models are exported and fails when they are missing unless the model-free mode
is requested.

Real-music evidence across all 11 MDB Drums MIREX test tracks is in
[`docs/research/records/2026-12-15-browser-e2e-mdb-multi-track.md`](../../docs/research/records/2026-12-15-browser-e2e-mdb-multi-track.md):
WASM memory plateaus at 184.8 MiB, every run stayed local, and the aggregate
native macro F1 is 0.5999 (drum stem) / 0.5915 (mixture), improving to
0.6808 / 0.6622 with the explicit merged cymbal product taxonomy described
below. Drums SI-SDR remains negative on 9 of 11 tracks, so the run validates the
page, not musical quality. The taxonomy decision and its evidence are in
[`2026-12-16-adtof-cymbal-tom-taxonomy-alignment.md`](../../docs/research/records/2026-12-16-adtof-cymbal-tom-taxonomy-alignment.md).

## Layout

| Path | Purpose |
| --- | --- |
| `index.html`, `styles.css` | Page, controls, progress/cancel/errors and limitations |
| `src/app.js` | UI wiring, decode, downloads, result rendering |
| `src/job-runner.js` | Page-side worker lifecycle: message dispatch, cancel, termination |
| `src/cancel-control.js` | Cancel button and Escape wiring; terminates the active job and aborts preflight/decode |
| `src/pipeline-worker.js` | Web Worker: separation, transcription, WAV/MIDI encoding |
| `src/transcription.js` | One-pass production transcription, explicit two-pass comparator and the chart-stage failure contract |
| `src/conversion-plan.js` | What a run can do with the available models (separation required, ADTOF optional) |
| `src/worker-protocol.js` | Page/worker message protocol (progress, partial, result, cancel, error) |
| `src/chunking.js` | Chunk planning, seam weights and overlap-add stitching |
| `src/wasm-memory.js` | Observable WASM linear-memory capture for the worker |
| `src/audio.js` | Decode at 44.1 kHz, stereo/mono conversion, drumless subtraction |
| `src/separation.js` | Local Open-Unmix ONNX session, unchunked and chunked drums-only separation |
| `src/scnet.js` | SCNet ONNX WASM inference harness: 3 s synthetic clip, shape/duration/finiteness assertions, CI-run measurement labels |
| `src/dsp.mjs` | Merged Open-Unmix DSP, copied byte-identically (see below) |
| `src/wav.js` | 16-bit PCM WAV encoder (channel arrays and channel-major streaming) |
| `src/pipeline-memory.js` | Session release, direct drumless WAV export and the allocation ledger |
| `src/song-package.js` | Versioned `.rudimentsong` ZIP reader/writer: manifest, events, tempo, edits and safety limits |
| `src/backing-session.js` | Offline backing session: WAV decode, exact sample clock, package reopen, chart-optional state and resource release |
| `src/rudiment-import.js` | Standalone Rudiment import adapter: package read, tempo/beat mapping, GM event shape, backing-only degradation and a one-clock transport |
| `src/chart-editor.js` | Editable draft chart: lanes, uncertain regions, review gate, edits/undo, one-clock event audition |
| `src/chart-fixture.js` | Offline eight-bar correction fixture and deterministic correction-versus-blank comparison |
| `src/tempo-map.js` | Manual sample-to-beat anchors, derived interval tempos, time signatures and an explicit unknown grid |
| `src/resource-report.js` | Header-based size estimates, storage checks, stage/counter recorder and redacted local reports |
| `src/adtof/` | ADTOF FFT, filterbank, features, ONNX inference (chunked), peak picking, MIDI |
| `test/*.test.mjs` | Node unit tests |
| `test/dsp-browser.html` | Browser DSP-only timing/heap probe (no ONNX) |
| `test/model-probe.html` | Browser real-model parity/memory probe |
| `tools/serve.mjs` | Static server with correct `.mjs`/`.wasm` MIME types |
| `tools/browser_smoke.mjs` | Headless Chromium smoke test and DSP probe |
| `tools/model_probe.mjs` | Headless Chromium real-model parity and memory probe |
| `tools/scnet_probe.mjs` | Headless WASM probe for an exported SCNet ONNX graph |
| `tools/e2e_mdb.mjs` | Full-page MDB run: keeps exports and records every request |
| `tools/rudiment-fixture.mjs` | Deterministic package builder for the Rudiment conformance fixture |
| `tools/generate-rudiment-fixture.mjs` | Generates/checks the versioned Rudiment fixture with exact rational expected times |
| `test/fixtures/rudiment-conformance/v1/conformance.json` | Versioned generated conformance fixture (WAV-only, pickup, two tempos, simultaneity, edits, ghost, uncertain cymbal, bad hash, unknown schema) |
| `tools/analyze_e2e.py` | Scores exports against MDB ground truth, product and native views |
| `tools/product_taxonomy.py` | Single Python reader of the shared product taxonomy table |
| `tools/test_product_taxonomy.py` | Python unit tests for the product projection and evaluation mapping |
| `tools/test_aggregate_e2e.py` | Unit tests for the per-track native/product (before/after) F1 table in the aggregate tool |
| `tools/aggregate_e2e.py` | Cross-track mean/spread, pooled support, direction and taxonomy effects |
| `src/adtof/taxonomy.json` | Canonical ADTOF-class to product-class and GM-pitch table |
| `src/adtof/taxonomy.js` | Browser-side taxonomy accessors used by peak picking and the MIDI writer |
| `tools/model-manifest.mjs` | Builds the identity, licence, attribution and conversion-provenance manifest |
| `tools/export-models.sh` | Reproducible in-CI export of both ONNX models with checkpoint verification |
| `MODEL-LICENSES.md` | Verified model licence terms, attribution, provenance and separation from source licensing |
| `model/` | Local ONNX models, **gitignored**, never committed |

## Reuse of merged code

- `src/dsp.mjs` is copied unchanged from
  `research/separation-strategy/js/dsp.mjs` at commit `548682d`.
  `test/source-identity.test.mjs` fails if the copy diverges.
- `src/adtof/{fft,filterbank,features,peak-picking,midi}.js` are copied from
  `demo/adtof-browser/src/` at commit `548682d`. `inference.js` is adapted from
  `transcriber.js` for this page's model paths and error text.
- `test/features.test.mjs` reuses the committed fixture from
  `demo/adtof-browser/test/fixtures/feature-parity.json` rather than duplicating
  it.

## Run

```bash
cd demo/drum-converter-browser
npm install            # pinned: onnxruntime-web 1.23.2, puppeteer-core 24.34.0
node tools/serve.mjs   # http://localhost:8080
```

Open the page, choose a WAV/MP3, and press **Separate, transcribe and export**.
Without both models the page explains what is missing and disables the button.

For static hosting, generate the local model manifest (identities only, no
weights) so the page can verify models before inference, then build the
project-site-safe bundle (it vendors ONNX Runtime Web):

```bash
node tools/model-manifest.mjs \
  --drums model/drums-core.onnx --adtof model/adtof.onnx \
  --out model/manifest.json
# Safe default: no weights in the artifact.
node tools/build-static.mjs --manifest model/manifest.json   # writes dist/
# Owner-approved Pages deployment: explicitly copy the exported ONNX files
# from the gitignored model/ directory into dist/model/.
node tools/build-static.mjs --manifest model/manifest.json --include-models
node tools/serve.mjs --root dist 8080                         # http://localhost:8080/
```

`--include-models` is refused unless the model source is the gitignored
`model/` directory (or a path outside the source tree), and the build refuses to
write weights to an output directory git does not ignore. The default build
never copies ONNX or audio. A build without `--manifest` cannot verify any
model, so the page will refuse to run inference from it; use that only to
inspect the interface.

See [`docs/static-alpha-build-and-deployment.md`](../../docs/static-alpha-build-and-deployment.md)
for the full build, model-loading, owner-only Pages and rollback procedure.

## Chunking and worker parameters

| Parameter | Default | Where |
| --- | --- | --- |
| Separation chunk | 30 s (aligned to the 1024-sample hop) | `DEFAULT_CHUNK_SECONDS` |
| Separation overlap | 2 s | `DEFAULT_OVERLAP_SECONDS` |
| Seam crossfade | Inside the overlap, one `n_fft / 2` margin from each chunk edge | `seamWeights(..., {fadePad: N_FFT / 2})` |
| ADTOF chunk | 3000 frames (30 s at 100 fps) | `DEFAULT_CHUNK_FRAMES` |
| ADTOF overlap | 100 frames (1 s) | `DEFAULT_OVERLAP_FRAMES` |

The overlap must exceed one STFT window so the crossfade uses only frames with
valid context. Both defaults do. Chunks are folded into a preallocated weighted
accumulator (`createOverlapAccumulator`) and released immediately after
stitching, so retained memory does not grow with the chunk count. The worker is
created per run and is terminated on cancel, after a result, or after an error;
`src/job-runner.js` owns that lifecycle on the page side and
`src/worker-protocol.js` defines the messages (`run`, `cancel`, `progress`,
`partial`, `result`, `error`, `cancelled`).

## Reproducing the long DSP run

The DSP-only probe can run chunked without any model or weights:

```bash
cd demo/drum-converter-browser
# 3 minutes of synthetic stereo audio, 10 s chunks with 2 s overlap.
CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs --allow-missing-models
# Or open test/dsp-browser.html?seconds=180&chunked=1&chunk=10&overlap=2
```

The measured heap at 60 s and 180 s, and why it still grows, are in the
[chunking record](../../docs/research/records/2026-12-15-browser-chunking-worker-memory.md).

Buffer lifetime, the streaming WAV export and the allocation bound are verified
deterministically in Node (no browser or model needed):

```bash
cd demo/drum-converter-browser
node --test test/buffer-lifetime.test.mjs test/pipeline-memory.test.mjs \
  test/wav.test.mjs test/separation.test.mjs test/job-runner.test.mjs
```

## Reproducing the licensed worker run

With both models exported (see below), fetch a licensed clip, extract one
mixture and drive it through the real worker:

```bash
cd demo/drum-converter-browser
export DRUM_ASSETS_CACHE=/tmp/drum-assets
python3 ../../research/assets/assets.py fetch babyslakh-16k
mkdir -p /tmp/dc-clip && tar xzf "$DRUM_ASSETS_CACHE/babyslakh-16k/babyslakh_16k.tar.gz" \
  -C /tmp/dc-clip --wildcards '*/mix.wav' '*/metadata.yaml'
# Track00009 is 160.62 s, 16 kHz mono, CC BY 4.0.
CHROME_PATH=/usr/bin/chromium node tools/browser_smoke.mjs \
  --audio /tmp/dc-clip/babyslakh_16k/Track00009/mix.wav --json-out /tmp/dc-smoke.json
```

The recorded run used the default 30 s separation chunks, 2 s overlap and 3000
ADTOF frames. `--seconds` is ignored when `--audio` is given.

## Reproducing the real-music MDB Drums validation

With both models exported, the end-to-end validator keeps the page's actual
drumless WAV and MIDI on disk and records every network request. Generate
`model/manifest.json` first (see the static build section), because the page
refuses to create an inference session without expected checksums:

```bash
cd demo/drum-converter-browser

# MDB Drums is gated (CC BY-NC-SA 4.0). Either cache the official archive with
# research/assets/assets.py --acknowledge-licence --from-local, or fetch the
# manifest-pinned files of the MIREX test split (the documented alternative in
# research/mdb-drums/README.md). Nothing is written into the checkout.
python3 ../../research/separation-strategy/fetch_mdb_pinned.py \
  --manifest ../../research/mdb-drums/output/mdb-manifest.json \
  --root /tmp/dc-mdb

CHROME_PATH=/usr/bin/chromium node tools/e2e_mdb.mjs \
  --audio "/tmp/dc-mdb/MDB Drums/audio/full_mix/MusicDelta_Gospel_MIX.wav" \
  --out-dir /tmp/dc-e2e --json-out /tmp/dc-e2e/report.json

# Score separation and MIDI against the MDB stem and annotations. The script
# needs numpy, soundfile and pyyaml; the Open-Unmix venv from the model setup has
# them, and it imports drum_bench plus research/mdb-drums.
PYTHONPATH=../../benchmark:../../research/mdb-drums \
  /tmp/dc-model/venv/bin/python tools/analyze_e2e.py \
  --report /tmp/dc-e2e/report.json \
  --mixture "/tmp/dc-mdb/MDB Drums/audio/full_mix/MusicDelta_Gospel_MIX.wav" \
  --drums "/tmp/dc-mdb/MDB Drums/audio/drum_only/MusicDelta_Gospel_Drum.wav" \
  --class-file "/tmp/dc-mdb/MDB Drums/annotations/class/MusicDelta_Gospel_class.txt" \
  --subclass-file "/tmp/dc-mdb/MDB Drums/annotations/subclass/MusicDelta_Gospel_subclass.txt" \
  --output /tmp/dc-e2e/metrics.json

# Repeat for each track (one subdirectory per track), then aggregate:
# mean and spread, pooled per-instrument support, mixture-vs-stem direction and
# taxonomy effects.
python3 tools/aggregate_e2e.py /tmp/dc-e2e/*/metrics.json \
  --json-out /tmp/dc-e2e/aggregate.json --markdown-out /tmp/dc-e2e/aggregate.md
```

`--excerpt-seconds 60` trims the input in the page first, for the memory-plateau
comparison. `e2e_mdb.mjs` exits non-zero when the page reports an error, a page
error occurs, or any network request is non-local or carries a request body.
`analyze_e2e.py` reports the product taxonomy as primary and keeps the native
crash/ride view as the documented before comparison.

## Output semantics: MIDI and evaluation taxonomy

ADTOF predicts five classes: BD, SD, TT, HH and CY+RD. It cannot distinguish
crash from ride, and its TT class has no tom tier. The product semantics are:

| ADTOF class | Product class | GM pitch | GM name | Evaluation reference |
| --- | --- | ---: | --- | --- |
| BD | kick | 35 | Acoustic Bass Drum | kick |
| SD | snare | 38 | Acoustic Snare | snare |
| TT | tom (generic) | 47 | Low-Mid Tom | tom |
| HH | hihat | 42 | Closed Hi-Hat | hihat |
| CY+RD | cymbal (merged) | 49 | Crash Cymbal 1 | crash and ride |

GM has no merged-cymbal key, so GM 49 is the documented merged key: a MIDI
consumer of this pipeline must read it as `cymbal`, not as `crash`. The
evaluation folds both reference crash and reference ride into the same class.
Tom predictions stay a distinct generic class and are never suppressed. The
table lives in `src/adtof/taxonomy.json`; the browser and the Python tools both
read that one file.

## Model setup and export (not committed)

Weights are not distributed in this repository. `model/` is gitignored, and the
static build refuses to copy any `.onnx` file unless `--include-models` is
passed explicitly for the owner-approved deployment artifact. The
owner-approved hosting for the non-commercial research alpha is described in
[`MODEL-LICENSES.md`](MODEL-LICENSES.md); model assets stay separately licensed
from the application source.

### Reproducible export script

[`tools/export-models.sh`](tools/export-models.sh) is the in-CI export path. It:

- bootstraps the pinned ADTOF environment with `research/adtof/bootstrap_env.sh`
  and exports `adtof.onnx` with `research/adtof/export_onnx.py` (opset 17);
- creates the pinned Open-Unmix environment and exports `drums-core.onnx` with
  `research/separation-strategy/reference_pipeline.py --targets drums --niter 0 --export-onnx`;
- verifies the Open-Unmix drums checkpoint (`drums-9619578f.pth`, 35,637,796 B,
  SHA-256 `9619578f…`) and the ADTOF checkpoint data/index SHA-256 values against
  the research records;
- writes only into the gitignored `model/` directory or an external `--out`/`--work-dir`,
  reuses verified caches, and fails clearly if a checkpoint cannot be obtained.

```bash
# From the repository root. Needs network access, Python 3.14, a C compiler and
# roughly 10-20 minutes for the ADTOF bootstrap plus the torch install.
demo/drum-converter-browser/tools/export-models.sh

# Verify existing outputs and cached checkpoints without installing anything.
demo/drum-converter-browser/tools/export-models.sh --check

# External work/output directory instead of model/.
DRUM_MODEL_WORK_DIR=/tmp/dc-models demo/drum-converter-browser/tools/export-models.sh \
  --out /tmp/dc-models/out
```

Useful environment overrides: `DRUM_ASSETS_CACHE` (pinned payload cache),
`ADTOF_CACHE`, `TORCH_HOME` and `DRUM_UNMIX_VENV`. None may live inside the
checkout except the gitignored `model/` output.

### Owner Pages workflow command

The owner-controlled Pages workflow (not modified by this repository's agents)
should call, from the repository root:

```bash
demo/drum-converter-browser/tools/export-models.sh \
  --out demo/drum-converter-browser/model
cd demo/drum-converter-browser
node tools/model-manifest.mjs \
  --drums model/drums-core.onnx --adtof model/adtof.onnx --out model/manifest.json
node tools/build-static.mjs --manifest model/manifest.json --include-models
```

Expected model file names: `drums-core.onnx`, `adtof.onnx` and `manifest.json`.
The manifest records each model's label, source URL, upstream licence and licence
URL, attribution, training-data caveat, conversion details (source checkpoint
SHA-256, ONNX SHA-256 and size, tool and versions) and the bounded
`redistribution: "approved-noncommercial-alpha"` status. It contains no weights.

### Manual fallback

The individual steps are documented in
[`research/separation-strategy/README.md`](../../research/separation-strategy/README.md)
and [`research/adtof/README.md`](../../research/adtof/README.md). Pinned
Open-Unmix packages are torch 2.15.0+cpu, torchaudio 2.11.1+cpu, numpy 2.5.5,
onnx 1.23.2, onnxruntime 1.32.0, soundfile 0.14.0, tqdm 4.70.1 and openunmix
1.3.0. Pinned ADTOF packages come from `research/adtof/requirements.lock.txt`.

The ADTOF ONNX serialisation is not byte-deterministic (several sizes and
checksums are numerically equivalent), so a manifest checksum identifies one
export rather than a reproducible upstream constant.

## Auditioning a passage

The excerpt fields live in the Convert card and are visible before a run. Start
and end are exact sample boundaries, and context is the surrounding audio kept
while separating. When a sub-excerpt is chosen, the worker separates the excerpt
together with its context **before** the full song and posts a preview, so the
passage is playable without waiting for the whole run; the context is trimmed
back to the exact excerpt afterwards. The full separation is retained, so
editing the excerpt fields later re-slices the already loaded backing instead of
running the pipeline again.

Once a passage is loaded, the audition card loops it on a single Web Audio clock
and lets you:

- play, pause, seek and loop with mouse, touch or keyboard (Space, Left/Right,
  `L`, `[` and `]`);
- change the drum level while it plays: 0 % returns the backing and 100 %
  reconstructs the original (`backing + drums`) within `1e-6` before any
  playback-only protection;
- switch between original-level playback and a matched audition level. The
  matched gain is bounded by the worst-case peak so it cannot clip; it only
  changes monitoring and never the exported WAV or MIDI.

`src/audition.js` is DOM-free: excerpt selection/trimming, the excerpt-plus-context
assembly, the mix, level matching, peak protection, the clock/loop transport and
the worker-message generation guard are unit tested. `src/audition-player.js`
owns the Web Audio graph and is tested with a fake context. A transcription
failure or cancellation after separation leaves the passage playable.

Focused verification:

```bash
cd demo/drum-converter-browser
node --test test/audition.test.mjs test/audition-player.test.mjs
npm test
```

## Local song packages (`.rudimentsong`)

`src/song-package.js` is a dependency-free ZIP reader/writer for a versioned
local song package. A package always contains `manifest.json` and
`backing.wav`, and may contain `drums.mid`, `events.json`, `tempo.json` and
`edits.json`. The manifest records the schema version, sample rate, exact
sample count, time origin, component offsets, the backing audio SHA-256,
processing identity, warnings and review status. No original song or model
binary is an allowed entry.

Events keep an integer sample position, instrument family, supported
articulation, detector score, velocity source and optional edit override. A
generic cymbal stays distinct from a definite crash (or ride) even though MIDI
has no merged-cymbal key and writes GM 49 for them; `events.json` is the
authoritative record. Pickup, leading silence, simultaneous hits, doubles and
tempo changes are preserved.

The reader validates the central directory, UTF-8 path names, duplicate
entries, declared expanded sizes and the audio hash before parsing documents,
and the writer only emits stored entries. `createSongPackageStore` assigns a
new package only after a complete successful read, so a rejected package leaves
the previous state intact. `readZipArchive`/`writeZipArchive` are exported for
container-level use; compressed entries are rejected by design.

Focused verification:

```bash
cd demo/drum-converter-browser
node --test test/song-package.test.mjs
```

## Reopening a backing without a chart

`src/backing-session.js` connects the package codec to the audition view. The
page's **Backing without a chart** card accepts a saved `.rudimentsong` package
or a plain WAV backing even when the models are unavailable; nothing is
separated and nothing leaves the browser. A package with no `drums.mid` still
plays, seeks and loops, and an invalid file leaves the previous backing intact
because the session only replaces audio after a complete successful read.

The session reports the exact sample clock (frame count, channels, sample rate,
audible first/last markers and leading/trailing silence). Replacing a backing
releases the previous player and samples through the page's release hook, and a
finished run exports the backing WAV, the optional chart and the package as
separate downloads. When ADTOF is unavailable, transcription is cancelled or
the package export is interrupted, the separated audio stays usable and the
failure is recorded rather than hidden.

Focused verification:

```bash
cd demo/drum-converter-browser
node --test test/backing-session.test.mjs
# Full export -> fresh session -> offline reopen -> play/seek/loop/restart,
# including a three-minute stereo song:
CHROME_PATH=/usr/bin/chromium npm run browser-smoke -- \
  --synthetic-models --backing --seconds 180
```

## Rudiment song import conformance

`src/rudiment-import.js` is a standalone adapter that proves the converter side
of a thin Rudiment song-import contract. It is not a Rudiment dependency and it
does not write to Rudiment or run a second practice engine. It reads a local
`.rudimentsong` package, reproduces Rudiment's cumulative tempo/beat semantics
([`crates/core/src/lib.rs`](https://github.com/r0w4n/Rudiment/blob/main/crates/core/src/lib.rs))
and maps the chart to a Rudiment-shaped `Exercise`.

Thin integration API:

```js
import { readRudimentImport, createRudimentTransport } from "./src/rudiment-import.js";

const imported = readRudimentImport(packageBytes);
// imported.audio, imported.reviewStatus, imported.tempo, imported.finalMarkerSample
// imported.exercise: null when only the backing can be proven
// imported.capabilities: no model, network, worker, automatic scoring or sync

const transport = createRudimentTransport({
  now: () => audioContext.currentTime, // the only clock
  sampleRate: imported.audio.sampleRate,
  endSample: imported.finalMarkerSample + 1,
  tempoMap, // createTempoMap({ sampleRate, anchors: imported.tempo.anchors })
  countInBeats: 2,
  loop: true,
});
```

`readRudimentImport` keeps the package's review state but never enables scoring;
a reviewer still has to approve. Hits keep tick, beat, GM instrument and
articulation, velocity, accent, grace, uncertainty, pickup and the product's own
instrument/articulation identity. The adapter uses one sample clock for audio
position and the package tempo map for beats, so `sample -> beat -> sample`
stays within one MIDI tick. `createRudimentTransport` covers seek, count-in,
pause, resume, restart, loop across a tempo change and the final marker. Its
position is always derived from the injected monotonic clock and an anchor, so
repeated loops cannot accumulate drift.

If `drums.mid` disagrees with `tempo.json`, or an event cannot be mapped
accurately, the adapter rejects the chart and returns backing-only with a
warning instead of importing wrong timing. Invalid audio hashes and unknown
major schema versions are rejected by the package reader.

The versioned fixture at
`test/fixtures/rudiment-conformance/v1/conformance.json` is generated by
`tools/generate-rudiment-fixture.mjs`. It covers WAV-only import, a pickup, two
tempos, simultaneous hits, external edits, a ghost note, an uncertain generic
cymbal, an inaccurate MIDI tempo map, an invalid audio hash and an unknown
schema. Expected beats and elapsed times are computed with exact rational
arithmetic in the generator, independently of the adapter.

What the adapter can prove: package read and validation, tempo integration,
event mapping, review-state preservation, backing-only degradation and one-clock
transport behaviour. What it cannot prove: that Rudiment's real UI imports the
package, notation/sticking/hand inference, scoring or grading, live device
drift, audio quality or cross-repository compatibility. A fixture pass is not a
live Rudiment compatibility claim; the supervisor checks the real consumer
separately.

Focused verification:

```bash
cd demo/drum-converter-browser
node tools/generate-rudiment-fixture.mjs --check
node --test test/rudiment-import.test.mjs
```

## Editing and auditioning the draft chart

`src/chart-editor.js` turns the optional chart into one editable draft instead of
two research MIDI outputs:

- broad hit lanes (kick, snare, hi-hat, tom, cymbal) each carry a text label, a
  symbol and a colour token; marked uncertain regions say whether they are there
  because of a low detector score or ambiguous close spacing. A raw activation is
  always labelled a detector score, never a calibrated confidence.
- solo/mute a lane, add, move, delete, reassign and undo a hit (buttons or
  keyboard: `N` add, `M` move to playhead, `R` reassign, `Delete`/`Backspace`
  delete, `Ctrl/Cmd+Z` undo). Simultaneous hits and generic cymbal/tom identity
  are preserved.
- generated events stay untouched in `events.json`; every change is an explicit
  override in `edits.json`, so a package save/reopen keeps the original chart and
  the edits. Added hits are ordinary events and deleted hits keep their event
  with a `deleted` override.
- generated sections start unreviewed. `scoringEnabled` stays false after an
  import, an edit, an undo, a low-confidence hit or a failed detection; it needs
  every section to be explicitly reviewed and the chart explicitly approved.
- `createChartAuditioner` schedules lane-filtered events on the same injected
  clock as the backing, so simultaneous hits arrive together.

The eight-bar correction fixture (`src/chart-fixture.js`) has a repeated wrong
backbeat and a wrong fill. Correcting it by script must reproduce the reference
chart, and the deterministic action-time comparison with entering the same chart
from blank must show at least a 2x saving. That comparison is a reproducible
model, not a human timing study; the supervisor measures real correction time
after merge.

Focused verification:

```bash
cd demo/drum-converter-browser
node --test test/chart-editor.test.mjs
npm test
```

## Manual beat grid and tempo map

`src/tempo-map.js` stores a drummer's known beats and downbeats as monotone
`{sample, beat}` anchors plus time signatures at beat positions. The original
samples never move: interval tempos are derived from the anchor spacing, so
pickups, the first bar, tempo changes and metre changes are all represented.
Duplicate or inverted anchors and impossible tempos are rejected, and an empty
grid is explicitly unknown (`known === false`) rather than an implicit 120 BPM.

`writeMidi` accepts an optional `tempoMap`. Every derived tempo change is
written (not only the first), note ticks come from the map's beat anchors, and
channel 10 plus note-off-before-note-on ordering are preserved. Notation
quantisation stays separate: the map only converts performed positions.
`tools/midi_timing.py` integrates the full tempo map when scoring an exported
MIDI, and `tools/analyze_e2e.py` uses it.

Focused verification:

```bash
cd demo/drum-converter-browser
node --test test/tempo-map.test.mjs test/midi.test.mjs
cd tools && python3 -m unittest test_midi_timing.py -v
```

## Resource measurement and safe rejection

`src/resource-report.js` measures the existing browser path before changing any
memory behaviour:

- `readAudioMetadata` reads the WAV header for an exact frame count, duration,
  decoded size, exported WAV size and peak working estimate **before** samples
  are allocated. Compressed containers (MP3/FLAC/OGG/M4A) report the duration as
  unknown rather than guessing; decoding remains the authority.
- `assessResources` compares those estimates with the file size, the browser
  storage quota (`navigator.storage.estimate()`) and documented limits. A
  missing quota is *unobservable*, never zero; a measured zero is a real zero
  and rejects a non-zero requirement.
- Rejections carry an actionable fallback: choose a shorter excerpt, or import
  a backing WAV without a chart (the existing local playback path).
- `createResourceRecorder` records stage timings and counters for model
  transfer, verification, session creation, separation DSP, ADTOF inference,
  first playable output, chart and export. Counters keep a measured `0`
  distinct from `null` (not observable). The worker's WASM high-water mark is
  observed; worker JS heap and GPU memory are listed as unobservable.
- `redactReport` keeps only numbers, booleans and short enumerated labels. It
  drops audio buffers, filenames, paths, URLs and free-form error text, so the
  report can be shown in the page or saved locally without personal data.

The worker includes the report in its partial and final messages; the page
renders it under Results. Cancellation is available from the Cancel button
(touch or mouse), the keyboard Escape key and the existing focus order.
Escape also aborts preflight and decode before a worker exists;
`src/cancel-control.js` owns that wiring and `test/cancel-control.test.mjs`
exercises it with synthetic events and a fake worker.

Focused verification:

```bash
cd demo/drum-converter-browser
node --test test/resource-report.test.mjs test/job-runner.test.mjs \
  test/cancel-control.test.mjs test/backing-session.test.mjs \
  test/separation.test.mjs test/inference.test.mjs
npm test
```

## Tests

```bash
cd demo/drum-converter-browser
npm install
npm test
```

The Python evaluation mapping is tested separately. It needs the benchmark
package and the pinned benchmark dependencies (`numpy`):

```bash
cd demo/drum-converter-browser/tools
PYTHONPATH=../../../benchmark python3 -m unittest test_product_taxonomy -v
```

### SCNet WASM inference harness

`src/scnet.js` loads an exported SCNet graph through the same checksum-verified
session seam as the other models, runs one deterministic 3 s stereo clip and
asserts the finite `[1, 4, 2, 132300]` output shape and 3 s duration. It needs
`node_modules` and an exported ONNX file from
[`research/scnet`](../../research/scnet/README.md); weights are not committed.

```bash
cd demo/drum-converter-browser
node --test test/scnet.test.mjs        # contract, seam and real WASM tests

# Real exported graph (opt-in).
SCNET_ONNX=/path/to/scnet-base-3s-fp32.onnx \
  node --test --test-name-pattern="exported SCNet model" test/scnet.test.mjs

# JSON report with timings and WASM memory.
node tools/scnet_probe.mjs --model /path/to/scnet-base-3s-fp32.onnx
```

Latency and WASM memory in the report are single-run samples. The `SCNet web
harness` CI job (#184) runs the harness and probe against the exported fp32
artifact and publishes the probe JSON in its job summary, so those are CI
numbers; every report still carries `deviceClaim: false` because they are not
device performance claims. The probe verifies the pinned export digest by
default (`--variant fp32` or `int8`, or an explicit `--sha256`) instead of the
file's own digest. Locally the harness is opt-in via `SCNET_ONNX`.

Headless browser smoke test (needs `node_modules` and Chromium; the full flow
also needs both exported models):

```bash
# Full page: separation, drumless WAV, ADTOF on the drum stem, MIDI downloads.
# Add ?compare=mixture to the page URL for the two-pass comparator.
# Fails when the separator model is missing. --seconds sets the deterministic,
# licence-free synthetic WAV length (default 2; use 30 for the recorded run).
CHROME_PATH=/usr/bin/chromium npm run browser-smoke -- --seconds 30

# Same worker path on an existing clip instead of the synthetic WAV. The clip
# stays outside the repository; use a licensed multi-minute track for the long
# run (needs both models).
CHROME_PATH=/usr/bin/chromium npm run browser-smoke -- --audio /path/to/clip.wav

# Full plumbing run without the licensed weights: generates tiny deterministic
# Identity ONNX models, serves them, then re-selects them through the local file
# inputs. It exercises integrity checks, the worker, WAV/MIDI downloads and the
# network log, but says nothing about Open-Unmix/ADTOF accuracy.
CHROME_PATH=/usr/bin/chromium npm run browser-smoke -- --synthetic-models

# Same full page path against a built static artifact instead of the source tree
# (build it first, e.g. with --include-models), so what is exercised is exactly
# the deployable layout. --root defaults to this demo directory; the DSP-only
# probe is skipped when the served root does not contain test/dsp-browser.html.
CHROME_PATH=/usr/bin/chromium npm run browser-smoke -- --synthetic-models --root dist

# Drive the deployed Pages alpha instead of a local server. The harness checks
# model/manifest.json and both ONNX SHA-256 values over HTTP, requires automatic
# model detection (no file selection), records page load time, and checks every
# request against the deployed origin. The DSP-only probe is skipped because the
# static artifact does not include it. Pass a licensed clip; it stays outside
# the repository.
CHROME_PATH=/usr/bin/chromium npm run browser-smoke -- \
  --base-url https://r0w4n.github.io/drum-converter/ --audio /path/to/clip.wav

# Model-free checks: missing-model state/error and the merged DSP probe.
CHROME_PATH=/usr/bin/chromium npm run browser-smoke:partial

# Real-model parity and memory (needs model/drums-core.onnx; see Model setup):
CHROME_PATH=/usr/bin/chromium node tools/model_probe.mjs --mode parity
CHROME_PATH=/usr/bin/chromium node tools/model_probe.mjs --mode memory --seconds 180
```

The full run selects a WAV file, waits for the page to separate and transcribe,
then asserts the drumless WAV and the drum-stem MIDI download have the expected
RIFF/`MThd` signatures (the mixture MIDI is checked when the comparator is
enabled) and that the onset table matches the summary. It also reports
stage timings and WASM memory. The partial run checks the page's missing-model
state and actionable error, then runs the merged DSP on a 30 s stereo signal in
Chromium (`test/dsp-browser.html`) and reports timings and JS heap. Add
`--json-out /tmp/smoke.json` to save the report.

## Notes

- **Stereo input:** mono files are duplicated to stereo for Open-Unmix; files
  with more than two channels keep the first two. ADTOF uses the channel average.
- **One transcription pass by default:** the production worker transcribes the
  drum stem once. Transcribing the mixture as well is the explicit research /
  comparison path, requested with `?compare=mixture` (used by `e2e_mdb.mjs`); it
  is never what the default page calls.
- **ADTOF is optional:** with the separator available but ADTOF absent or
  failing, the run still exports the drumless WAV and the backing stays
  playable, seekable and loopable without a chart. Run is enabled when the
  separator is available; only a missing separator blocks a conversion.
- **Drums-only configuration:** separation uses one target with `niter=0`
  (Wiener EM needs more than one target), the configuration measured in the
  merged Open-Unmix browser record.
- **Drumless audio:** `mixture - drums`, exported as 16-bit PCM WAV. Samples
  outside `[-1, 1]` are clamped by the encoder.
- **Cancellation:** the page terminates the worker on cancel; the worker also
  checks an abort flag between chunks. A synchronous WASM inference call cannot
  be interrupted mid-call. The results area (with the drumless WAV download) is
  revealed as soon as the partial result arrives, so it stays usable after a
  later transcription error or cancellation.
- **Memory:** the merged DSP is Float64. Chunking bounds the spectrogram to one
  chunk, and the worker now ends the separation session before it creates the
  transcription session. The drumless backing is encoded directly from
  `mixture - drums` into the single WAV allocation (no full-length drumless
  Float64 copy and no deinterleaved Float32 copies), the drum stem is released
  after its mono conversion, and feature tensors are dropped after inference.
  Still duration-dependent and not yet streamed: the mixture input, the
  stitched drum stem, the mono stem/mixture, the ADTOF feature/activation
  tensors and the exported WAV/MIDI buffers. Peak is therefore linear in
  duration with a smaller constant, not yet a true plateau. The deterministic
  30/180/300 s instrumentation is in `test/buffer-lifetime.test.mjs`; real
  browser heap numbers are in the chunking record.
- **Threading:** one WASM thread. Threaded WASM requires `SharedArrayBuffer`,
  which needs COOP/COEP cross-origin isolation; plain static hosting is not
  isolated. WebGPU is not used or validated.

## Licences and limitations

- The application is **non-commercial research software**. Model assets are
  licensed separately from the application source; see
  [`MODEL-LICENSES.md`](MODEL-LICENSES.md).
- Open-Unmix `umxhq` weights are MIT-distributed but trained on MUSDB18-HQ,
  which is non-commercial. **The model is not adopted as a product model.**
  Hosting is approved only for the non-commercial research alpha.
- ADTOF code and weights are **CC BY-NC-SA 4.0**; the derived ONNX is
  share-alike and non-commercial.
- Neither model licence resolves third-party training-data rights.
- No velocity prediction: ADTOF emits class activations only, so MIDI velocity
  is fixed at 100.
- Peak picking is simplified compared with madmom's
  `NotePeakPickingProcessor`.
- Quality is not benchmarked by this demo; see the dated research records for
  separation and transcription accuracy.
