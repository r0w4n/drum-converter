# Experiment: reproducible model export and licence provenance for the Pages alpha

- **Status:** complete. The export script, manifest provenance, model-licence notices, page labelling, tests and documentation were implemented and checked, and the real-model path was then run in this environment: both ONNX models were exported from their verified published checkpoints, the manifest was generated from the real files, the static build consumed it, and the full browser smoke passed on a bounded 30 s clip with recorded checksums, timing and memory.
- **Owner / issue:** [r0w4n/drum-converter#121](https://github.com/r0w4n/drum-converter/issues/121), dependent on merged [#100](https://github.com/r0w4n/drum-converter/pull/100), [#101](https://github.com/r0w4n/drum-converter/pull/101), [#107](https://github.com/r0w4n/drum-converter/pull/107), [#113](https://github.com/r0w4n/drum-converter/pull/113) and [#115](https://github.com/r0w4n/drum-converter/pull/115)
- **Date:** 2026-12-16
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md) (accepted). The owner approved Option B (host both models) for the non-commercial research alpha on 2026-12-16.

## Hypothesis

One documented script can rebuild both ONNX models from their official published checkpoints, verify the checkpoints against recorded SHA-256 values, write only to gitignored or external directories, and feed a manifest that carries complete licence, attribution, training-data and conversion provenance. The hypothesis is falsified if the script writes inside tracked files, accepts a checkpoint without verification, omits provenance for either model, or cannot be rerun safely.

The real-model part of the issue is a separate, measurable claim: that the exported weights load in the built page and complete the full pipeline within the recorded memory and time envelope. It is tested below and passes for one Chromium run on a 30 s bounded clip.

## Baseline

Before this change the demo could consume ONNX files but had no single export entry point. `tools/model-manifest.mjs` recorded only `sha256`, `bytes`, `label`, a prose `licence` and `redistribution: "not-approved"`. The page called itself an experimental alpha but not non-commercial research software, and there was no `MODEL-LICENSES.md`.

The recorded model identities from earlier runs are the reference for provenance:

- Open-Unmix drums checkpoint `drums-9619578f.pth`: 35,637,796 bytes, SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a`.
- ADTOF checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`; index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`.
- Earlier exported ONNX identities include drums 35,638,364 bytes `d62281c730631782421473afbad76229cfae5159ce175a69c29053c80c93fa3d` and ADTOF 1,817,441 bytes `9807008d7cc2867b498a21f93631d22089b8cc29db7071f658b00febea20fe02`. ADTOF ONNX bytes are not deterministic, so only the Open-Unmix value is a reproducible constant.

## Change

1. Added `demo/drum-converter-browser/tools/export-models.sh`, which bootstraps ADTOF, creates the pinned Open-Unmix environment, verifies both checkpoints, exports both ONNX models, supports `--check`, `--force`, `--skip-adtof`, `--skip-drums`, and refuses to write inside the repository outside the gitignored `model/` directory.
2. Extended `tools/model-manifest.mjs` with source URL, upstream licence and licence URL, attribution, training-data caveat, source-checkpoint SHA-256, ONNX SHA-256 and size, conversion tool and versions, and the bounded redistribution status.
3. Added `MODEL-LICENSES.md` with the verified terms and an explicit statement that model assets are licensed separately from the application source.
4. Labelled the page as non-commercial research software and linked the model notices; `build-static.mjs` now ships `MODEL-LICENSES.md`.
5. Added focused tests for the manifest generator and the export script's syntax and help path.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | None used | Not applicable because this change ran no accuracy evaluation | Not applicable | Not applicable |
| Separation model | Open-Unmix `umxhq` drums checkpoint | `drums-9619578f.pth`, 35,637,796 B, SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a` | MIT weights; MUSDB18-HQ training data non-commercial | none (pretrained) |
| Separation model export | `drums-core.onnx` | 35,638,364 B, SHA-256 `d62281c730631782421473afbad76229cfae5159ce175a69c29053c80c93fa3d` | MIT weights with training-data caveat; see `MODEL-LICENSES.md` | none (pretrained) |
| Transcription model | ADTOF `Frame_RNN` / `adtofAll` / fold 0 | Commit `b3968fb332f69b65ee07c089fc62f436503755db`; data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`; index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` | CC BY-NC-SA 4.0 | none (pretrained) |
| Transcription model export | `adtof.onnx` | 1,817,468 B, SHA-256 `ec2233137180bbae2573eaf9764c37a515c6842680c655d12d0e5dc14d25668d` | CC BY-NC-SA 4.0 (derived work, share-alike) | none (pretrained) |
| Runtime | `onnxruntime-web` | 1.23.2 | Apache-2.0 | not applicable because this is a runtime |
| Browser driver | Chromium via `puppeteer-core` | Chromium 159.0.0.0; `puppeteer-core` 24.34.0 | BSD-3-Clause for the driver | not applicable because this is tooling |
| Export runtime | torch / openunmix / onnx | torch 2.15.0+cpu, torchaudio 2.11.1+cpu, openunmix 1.3.0, onnx 1.23.2 | Open-Unmix code MIT; torch BSD-3-Clause | not applicable because this is tooling |
| Export runtime | ADTOF bootstrap environment | TensorFlow 2.22.0, tf-keras 2.22.0, tf2onnx 1.17.0, onnx 1.23.2, onnxruntime 1.32.0 | Apache-2.0 for the tooling | not applicable because this is tooling |

No development, validation or held-out audio split is involved. No model weights or audio were added to the repository: every exported file lives under the gitignored `model/` directory or `$RUNNER_TEMP`.

## Parameters

- Export script defaults: output `demo/drum-converter-browser/model`, work directory `$RUNNER_TEMP/drum-converter-model-export`, asset cache `$RUNNER_TEMP/drum-converter-assets`, ADTOF cache `<work>/adtof-cache`, `TORCH_HOME=<work>/torch-home`, Open-Unmix venv `<work>/openunmix-venv`.
- Open-Unmix export: `--targets drums --niter 0 --export-onnx`, opset 17, dynamic frame axis, 44.1 kHz stereo synthetic signal from `make_test_signal.py` (seed 1234).
- ADTOF export: `export_onnx.py OUTPUT.onnx 17` with `TF_USE_LEGACY_KERAS=1`.
- Browser pipeline defaults were not changed: 30 s separation chunks, 2 s overlap, 3000 ADTOF frames, 100-frame overlap, single-thread WASM, fixed MIDI velocity 100.
- Manifest constants are pinned in `tools/model-manifest.mjs`; ONNX hashes and sizes are computed from the supplied files.

## Execution environment

- Code commit: `468f687` (pinned PR head snapshot; the trusted workflow owns branches and commits).
- OS / hardware: Linux x86_64, 4 vCPU, 15 GiB RAM, Central AI Workflow runner.
- Browser and version: Headless Chromium 159.0.0.0 via `puppeteer-core` 24.34.0.
- Runtime: Node.js 24.24.0; Python 3.14.4; WebAssembly single-thread in the browser.
- Dependencies and versions: `npm ci` installed `onnxruntime-web` 1.23.2 and `puppeteer-core` 24.34.0 from `package-lock.json`. The export used the pinned environments listed above, bootstrapped outside the checkout.
- Exact command(s): these are the commands that produced the evidence below. Paths under `$RUNNER_TEMP` are scratch and are not committed.

```bash
cd demo/drum-converter-browser && npm ci
cd /home/runner/work/drum-converter/drum-converter
# Fetch the published checkpoints into an external cache (verified by SHA-256).
python3 research/assets/assets.py --cache-dir "$RUNNER_TEMP/drum-converter-assets" fetch \
  openunmix-umxhq-drums adtof-checkpoint-data adtof-checkpoint-index
# Bootstrap the pinned ADTOF environment and the pinned Open-Unmix environment.
ADTOF_CACHE="$RUNNER_TEMP/dc-adtof-cache" PYTHON=python3 research/adtof/bootstrap_env.sh
python3 -m venv "$RUNNER_TEMP/dc-unmix-venv"
"$RUNNER_TEMP/dc-unmix-venv/bin/pip" install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.15.0+cpu torchaudio==2.11.1+cpu
"$RUNNER_TEMP/dc-unmix-venv/bin/pip" install numpy==2.5.5 onnx==1.23.2 onnxruntime==1.32.0 \
  soundfile==0.14.0 tqdm==4.70.1
"$RUNNER_TEMP/dc-unmix-venv/bin/pip" install --no-deps openunmix==1.3.0
# Export both models through the documented script.
DRUM_ASSETS_CACHE="$RUNNER_TEMP/drum-converter-assets" TORCH_HOME="$RUNNER_TEMP/dc-torch-home" \
  DRUM_UNMIX_VENV="$RUNNER_TEMP/dc-unmix-venv" DRUM_MODEL_WORK_DIR="$RUNNER_TEMP/dc-model-work" \
  demo/drum-converter-browser/tools/export-models.sh --skip-adtof --out demo/drum-converter-browser/model
ADTOF_CACHE="$RUNNER_TEMP/dc-adtof-cache" DRUM_MODEL_WORK_DIR="$RUNNER_TEMP/dc-model-work" \
  demo/drum-converter-browser/tools/export-models.sh --skip-drums --out demo/drum-converter-browser/model
# ADTOF numerical parity against the TensorFlow reference.
. "$RUNNER_TEMP/dc-adtof-cache/env.sh"
cd research/adtof
TF_USE_LEGACY_KERAS=1 python smoke_parity.py \
  /home/runner/work/drum-converter/drum-converter/demo/drum-converter-browser/model/adtof.onnx \
  "$RUNNER_TEMP/dc-model-work/adtof-parity.json"
# Manifest, static build and full browser smoke.
cd /home/runner/work/drum-converter/drum-converter/demo/drum-converter-browser
node tools/model-manifest.mjs --drums model/drums-core.onnx --adtof model/adtof.onnx --out model/manifest.json
node tools/build-static.mjs --manifest model/manifest.json --out "$RUNNER_TEMP/dc-dist"
SERVE_ROOT="$RUNNER_TEMP/dc-dist" CHROME_PATH=/usr/bin/chromium \
  node tools/browser_smoke.mjs --seconds 30 --json-out "$RUNNER_TEMP/dc-smoke-real.json"
# Focused unit tests and record lint.
node --test test/model-manifest-tool.test.mjs test/export-models.test.mjs
cd /home/runner/work/drum-converter/drum-converter
python3 scripts/lint_research_records.py --strict docs/research/records/2026-12-16-model-export-and-licence-provenance.md
```

The 30 s smoke run served the static build from `$RUNNER_TEMP/dc-dist`. The exported ONNX files and `test/dsp-browser.html` were copied into that temporary directory for the run only, because the static build deliberately ships neither weights nor test pages; the directory is therefore not a deployable bundle. The manifest is copied into the build by `--manifest`.

## Reproducibility

- Random seeds: Open-Unmix's synthetic signal uses seed 1234. ONNX export itself has no seed control; ADTOF serialisation is nondeterministic.
- Number of runs and aggregation: one export per model, one browser smoke run, and one DSP probe (reported as the two runs the probe performs). No timing aggregation beyond the probe median.
- Raw artifacts and logs location: the smoke JSON is in `$RUNNER_TEMP/dc-smoke-real.json` and the parity JSON in `$RUNNER_TEMP/dc-model-work/adtof-parity.json`; both are outside the checkout. The generated ONNX files live in the gitignored `model/` directory. No model or audio artifact is committed.
- Steps for another agent to reproduce: run the commands above from a clean checkout. The export is idempotent: an existing output is skipped unless `--force` is passed, and `--check` verifies existing outputs and cached checkpoints without installing.
- Known nondeterminism: ADTOF ONNX bytes differ between equivalent exports. Open-Unmix reproduced its recorded ONNX SHA-256 exactly. The browser timings vary with runner load.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Export script syntax | `bash -n` exit code | No script existed | Exit 0 | Added and syntactically valid |
| Export script help | `--help` exit code and documented options | No script existed | Exit 0; documents output names and `--check` | Documented owner path |
| Checkpoint verification | Checkpoint SHA-256 and size checked before export | Not checked by one entry point | Both checkpoints verified before export | Enforced |
| Open-Unmix ONNX identity | SHA-256 and size of `drums-core.onnx` | Recorded example `d62281c7...` | `d62281c730631782421473afbad76229cfae5159ce175a69c29053c80c93fa3d`, 35,638,364 B | Reproduced exactly |
| ADTOF ONNX identity | SHA-256 and size of `adtof.onnx` | Recorded examples 1,817,441 / 1,817,507 B | `ec2233137180bbae2573eaf9764c37a515c6842680c655d12d0e5dc14d25668d`, 1,817,468 B | New valid serialisation |
| ADTOF numerical parity | Max absolute error versus TensorFlow reference on the fixed 400-frame fixture | Not recorded for this export | 1.445e-06 max, 1.670e-07 mean (tolerance 1e-4); passed | Within tolerance |
| Manifest provenance | Required fields present for both roles | 5 identity/prose fields | Label, source URL, licence, licence URL, attribution, training-data caveat, checkpoint SHA-256, ONNX SHA-256 and size, tool and versions, bounded redistribution | Complete for both models |
| Static build inventory | Files, bytes and integrity of the build | 43 files, 77,480,515 B with a real manifest in the #115 record | 44 files, 77,489,893 B, base path safe, no weights | +1 file (`MODEL-LICENSES.md`) |
| Browser smoke, 30 s clip | Full page, real models, end to end | 6.21 s packaged / 5.69 s source-tree in earlier records | 8.07 s (decode 0.05, model load 1.16, separation 3.28, drumless 0.06, ADTOF 3.50, MIDI 0.01) | Slower runner; same order of magnitude |
| WASM memory | Page-reported WASM linear memory after the run | 184.8 MiB in earlier records | 184.8 MiB | Unchanged plateau |
| Page JS heap | Page-reported heap after the run | 12.3 MiB on a 30 s clip in the #115 record | 6.5 MiB | Lower on this run |
| Download structure | RIFF/WAVE and `MThd` checks on the page exports | Valid in earlier records | drumless WAV 5,292,044 B RIFF/WAVE; drums MIDI 1,342 B `MThd`; mixture MIDI 13,375 B `MThd` | Valid |
| Network requests | Every browser request, origin and body | No request body in earlier records | 43 requests, all same-origin/blob/data, 0 with a body, `problems: []` | No upload observed |
| DSP probe | 30 s stereo synthetic signal, merged DSP, median of 2 | 2275.9 ms / 498.6 MiB in the #115 record | 2,944.75 ms median, 480,119,703 B JS heap | Slower, within hardware variation |
| Focused unit tests | `node --test test/model-manifest-tool.test.mjs test/export-models.test.mjs` | 4 tests from this change | 4 pass, 0 fail | No regression |
| Record lint | `scripts/lint_research_records.py --strict <record>` | Not applicable before this record | 0 errors, 0 warnings | Reproducible record |

## Regressions

None observed. The export script reproduced the Open-Unmix ONNX hash exactly; the ADTOF export passed numerical parity at 1.4e-06 against a 1e-4 tolerance; the built page loaded both real models, produced valid downloads and made no request with a body or to a non-local origin; there were no page errors. The focused unit tests pass. The 30 s smoke is slower than earlier runs (8.07 s versus 6.21 s) and the DSP probe is slower (2,944.75 ms versus 2,275.9 ms), consistent with run-to-run and hardware variation on this runner rather than a code change; no browser code changed in this PR. Accuracy is not measured here.

## Results

- `tools/export-models.sh` exists, is executable, passes `bash -n`, and its `--help` path exits 0 without installing or downloading anything.
- Running it in this environment exported both models from the verified checkpoints: the Open-Unmix drums core at 35,638,364 B / `d62281c7...` and ADTOF at 1,817,468 B / `ec223313...`. The script refused nothing, wrote only to the gitignored `model/` directory, and its second invocation skipped nothing because each run used `--skip-*` for the other model.
- The ADTOF export passed numerical parity on the fixed fixture: max absolute error 1.445e-06 and mean 1.670e-07 against a 1e-4 tolerance, so the non-deterministic byte serialisation is numerically equivalent to the TensorFlow reference.
- `tools/model-manifest.mjs` emitted the full provenance set for both roles from the real ONNX files. The focused test parsed a synthetic manifest with the page's own `parseModelManifest` and confirmed the extra fields do not break integrity checking.
- `tools/build-static.mjs --manifest` built 44 files / 77,489,893 B with a safe base path and no weights.
- The full browser smoke passed against that build with both real models on a 30 s bounded clip: 8.07 s end to end, 184.8 MiB WASM memory, 6.5 MiB page JS heap, 161 drum-stem onsets and 1666 mixture onsets, and valid WAV/MIDI downloads. All 43 requests were local or blob/data and none carried a body.
- The page says it is non-commercial research software, links `MODEL-LICENSES.md`, names both upstream licences, and states that model assets are licensed separately from source. The static build includes `MODEL-LICENSES.md`.

## Limitations

- The browser smoke used the deterministic 30 s synthetic clip, not a licensed multi-minute music clip; the worker path is exercised but long-clip memory scaling is not re-measured here. The #115 record remains the evidence for a 160.62 s licensed clip.
- One Chromium version on one Linux CPU runner; Firefox, Safari, mobile and WebGPU are not validated here.
- Worker JS heap is not observable in headless Chromium, so only the page heap is reported.
- ADTOF ONNX bytes are not deterministic: the checksum identifies this serialisation, not a reproducible upstream constant. Numerical parity is the reproducibility evidence for that model.
- The Open-Unmix ONNX hash is reproducible for the pinned environment, but a different torch or onnx version could change the bytes.
- Model licences still do not resolve training-data rights. Hosting approval is bounded to the non-commercial alpha and is not a general redistribution permission.
- The temporary dist directory contained copies of the weights and the DSP test page for the run; it is not a deployable bundle and was not deployed.
- Accuracy (precision, recall, F1, velocity) is not measured here.

## Adoption recommendation

The export, manifest, build and browser smoke path is now demonstrated end to end on one CPU runner and can be called by the owner Pages workflow with the documented command. Keep the models as separately licensed research assets; do not treat this record as model adoption, a licence clearance or evidence of musical accuracy. No architecture change is proposed.
