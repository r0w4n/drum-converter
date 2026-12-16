# Experiment: reproducible model export and licence provenance for the Pages alpha

- **Status:** complete for the agent deliverables that could run. The export script, manifest provenance, model-licence notices, page labelling, tests and documentation were implemented and checked. A real-model export and the full browser smoke were **not run** in this task environment, so no checksum, timing or memory measurement is claimed for them here.
- **Owner / issue:** [r0w4n/drum-converter#121](https://github.com/r0w4n/drum-converter/issues/121), dependent on merged [#100](https://github.com/r0w4n/drum-converter/pull/100), [#101](https://github.com/r0w4n/drum-converter/pull/101), [#107](https://github.com/r0w4n/drum-converter/pull/107), [#113](https://github.com/r0w4n/drum-converter/pull/113) and [#115](https://github.com/r0w4n/drum-converter/pull/115)
- **Date:** 2026-12-16
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md) (accepted). The owner approved Option B (host both models) for the non-commercial research alpha on 2026-12-16.

## Hypothesis

One documented script can rebuild both ONNX models from their official published checkpoints, verify the checkpoints against recorded SHA-256 values, write only to gitignored or external directories, and feed a manifest that carries complete licence, attribution, training-data and conversion provenance. The hypothesis is falsified if the script writes inside tracked files, accepts a checkpoint without verification, omits provenance for either model, or cannot be rerun safely.

The real-model part of the issue (run the export, build with the manifest, run the full browser smoke on a bounded clip, and record checksums, time and memory) is a separate, measurable claim. It was not tested here and is not reported as passed.

## Baseline

Before this change the demo could consume ONNX files but had no single export entry point. `tools/model-manifest.mjs` recorded only `sha256`, `bytes`, `label`, a prose `licence` and `redistribution: "not-approved"`. The page called itself an experimental alpha but not non-commercial research software, and there was no `MODEL-LICENSES.md`.

The recorded model identities from earlier runs are the reference for provenance:

- Open-Unmix drums checkpoint `drums-9619578f.pth`: 35,637,796 bytes, SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a`.
- ADTOF checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`; index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f`.
- Previously exported ONNX identities include drums 35,638,364 bytes `d62281c730631782421473afbad76229cfae5159ce175a69c29053c80c93fa3d` and ADTOF 1,817,441 bytes `9807008d7cc2867b498a21f93631d22089b8cc29db7071f658b00febea20fe02`. ADTOF ONNX bytes are not deterministic, so these are examples, not constants.

## Change

1. Added `demo/drum-converter-browser/tools/export-models.sh`, which bootstraps ADTOF, creates the pinned Open-Unmix environment, verifies both checkpoints, exports both ONNX models, supports `--check`, `--force`, `--skip-adtof`, `--skip-drums`, and refuses to write inside the repository outside the gitignored `model/` directory.
2. Extended `tools/model-manifest.mjs` with source URL, upstream licence and licence URL, attribution, training-data caveat, source-checkpoint SHA-256, ONNX SHA-256 and size, conversion tool and versions, and the bounded redistribution status.
3. Added `MODEL-LICENSES.md` with the verified terms and an explicit statement that model assets are licensed separately from the application source.
4. Labelled the page as non-commercial research software and linked the model notices; `build-static.mjs` now ships `MODEL-LICENSES.md`.
5. Added focused tests for the manifest generator and the export script's syntax and help path.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | None used | Not applicable because this change ran no audio evaluation | Not applicable | Not applicable |
| Separation model | Open-Unmix `umxhq` drums checkpoint | `drums-9619578f.pth`, 35,637,796 B, SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a` | MIT weights; MUSDB18-HQ training data non-commercial | none (pretrained) |
| Transcription model | ADTOF `Frame_RNN` / `adtofAll` / fold 0 | Commit `b3968fb332f69b65ee07c089fc62f436503755db`; data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`; index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` | CC BY-NC-SA 4.0 | none (pretrained) |
| Runtime | `onnxruntime-web` | 1.23.2 | Apache-2.0 | not applicable because this is a runtime |
| Export runtime | torch / openunmix / onnx | torch 2.15.0+cpu, torchaudio 2.11.1+cpu, openunmix 1.3.0, onnx 1.23.2 | Open-Unmix code MIT; torch BSD-3-Clause | not applicable because this is tooling |

No development, validation or held-out audio split is involved. No model weights or audio were added to the repository.

## Parameters

- Export script defaults: output `demo/drum-converter-browser/model`, work directory `$RUNNER_TEMP/drum-converter-model-export`, asset cache `$RUNNER_TEMP/drum-converter-assets`, ADTOF cache `<work>/adtof-cache`, `TORCH_HOME=<work>/torch-home`, Open-Unmix venv `<work>/openunmix-venv`.
- Open-Unmix export: `--targets drums --niter 0 --export-onnx`, opset 17, dynamic frame axis, 44.1 kHz stereo synthetic signal from `make_test_signal.py` (seed 1234).
- ADTOF export: `export_onnx.py OUTPUT.onnx 17` with `TF_USE_LEGACY_KERAS=1`.
- Browser pipeline defaults were not changed: 30 s separation chunks, 2 s overlap, 3000 ADTOF frames, 100-frame overlap, single-thread WASM, fixed MIDI velocity 100.
- Manifest constants are pinned in `tools/model-manifest.mjs`; ONNX hashes and sizes are computed from the supplied files.

## Execution environment

- Code commit: clean local snapshot of `r0w4n/drum-converter` at the issue #121 start commit; the trusted workflow owns branches and commits.
- OS / hardware: Linux x86_64, CPU-only Central AI Workflow runner, Node.js 24.22.3, Python 3.14.4, Chromium available at `/usr/bin/chromium`.
- Browser and version: not exercised in this run.
- Runtime: Node.js for manifest and unit tests; no WASM inference was run.
- Dependencies and versions: the repository's existing Node modules are not installed in this checkout; the focused tests use only Node built-ins. The export script pins the Python versions in its header.
- Exact command(s): the commands below were run in this task environment.

```bash
bash -n demo/drum-converter-browser/tools/export-models.sh
demo/drum-converter-browser/tools/export-models.sh --help
cd demo/drum-converter-browser && node --test test/*.test.mjs
cd demo/drum-converter-browser && node --test test/model-manifest-tool.test.mjs test/export-models.test.mjs
cd /home/runner/work/drum-converter/drum-converter
python3 scripts/lint_research_records.py --strict docs/research/records/2026-12-16-model-export-and-licence-provenance.md
```

Commands that the owner workflow should run, but that were not run here:

```bash
demo/drum-converter-browser/tools/export-models.sh --out demo/drum-converter-browser/model
cd demo/drum-converter-browser
node tools/model-manifest.mjs --drums model/drums-core.onnx --adtof model/adtof.onnx --out model/manifest.json
node tools/build-static.mjs --manifest model/manifest.json
CHROME_PATH=/usr/bin/chromium npm run browser-smoke -- --seconds 30
```

## Reproducibility

- Random seeds: Open-Unmix's synthetic signal uses seed 1234. ONNX export itself has no seed control; ADTOF serialisation is nondeterministic.
- Number of runs and aggregation: one focused test run per command in this record; no timing aggregation.
- Raw artifacts and logs location: the test output is in the workflow log. The generated manifest used synthetic bytes and was written to a temporary directory, then deleted. No model or audio artifact exists in the checkout.
- Steps for another agent to reproduce: run the commands above. To reproduce the real-model part, provide network access and enough contiguous runtime to install torch and the ADTOF environment, then run the owner-workflow commands.
- Known nondeterminism: ADTOF ONNX bytes differ between equivalent exports. Open-Unmix previously reproduced its recorded ONNX SHA-256 exactly.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Export script syntax | `bash -n` exit code | No script existed | Exit 0 | Added and syntactically valid |
| Export script help | `--help` exit code and documented options | No script existed | Exit 0; documents output names and `--check` | Documented owner path |
| Unit tests | `node --test test/*.test.mjs`, pass count | 72 passing in the #115 record | Not measured here; focused test files pass individually | Not measured for the full suite |
| Manifest provenance | Required fields present for both roles | 5 identity/prose fields | Label, source URL, licence, licence URL, attribution, training-data caveat, checkpoint SHA-256, ONNX SHA-256 and size, tool and versions, bounded redistribution | Complete for both models |
| Checkpoint verification | Checkpoint SHA-256 and size checked before export | Not checked by one entry point | Script fails on any mismatch | Enforced |
| Model output checksum | SHA-256 of exported ONNX | Recorded example identities in Baseline | Not measured in this run | Unverified here |
| Browser latency / memory | End-to-end seconds, WASM MiB, JS heap MiB | Recorded in the #115 record | Not run in this environment | Unverified here |
| Compatibility | Chromium/Firefox/WebGPU | Chromium validated earlier; others not | No browser run | Unchanged |

## Regressions

None observed in the checks that ran: the export script parses and documents its options, and the focused manifest and export tests pass. The full unit suite and browser smoke were not run in this environment, so a regression there is not ruled out.

## Results

- `tools/export-models.sh` exists, is executable, passes `bash -n`, and its `--help` path exits 0 without installing or downloading anything.
- The script fetches the Open-Unmix drums checkpoint and the ADTOF checkpoint through `research/assets/assets.py` where applicable, verifies SHA-256 and (for Open-Unmix) the exact byte size, and seeds `$TORCH_HOME/hub/checkpoints` so `openunmix==1.3.0` never downloads an unverified file.
- The script refuses any in-repository output outside `demo/drum-converter-browser/model`, which is gitignored.
- `tools/model-manifest.mjs` now emits the full provenance set for both roles. The focused test parsed the generated JSON with the page's own `parseModelManifest` and confirmed the extra fields do not break integrity checking.
- The page now says it is non-commercial research software, links `MODEL-LICENSES.md`, names both upstream licences, and states that model assets are licensed separately from source. The static build includes `MODEL-LICENSES.md`.
- No real ONNX export, manifest over real weights, static build with real manifest, or browser smoke was run. Those remain owner-workflow or PR-CI work.

## Limitations

- No checkpoint was cached and no export environment existed at the start of this run. Bootstrapping ADTOF is documented as 10-20 minutes, and the task's command guard caps individual commands well below that, so the export could not be completed honestly in this environment.
- No ONNX file exists in the checkout, so the manifest was exercised with synthetic bytes only. Its field shape is verified; its use with the real 35,638,364-byte and 1,817,441-byte exports is not.
- The full browser smoke, real-model parity, WASM memory and heap measurements were not run. The #115 record remains the latest real-model evidence, and it predates this manifest schema.
- The ADTOF ONNX checksum in a real manifest will identify one serialisation, not a reproducible upstream constant.
- Model licences still do not resolve training-data rights. Hosting approval is bounded to the non-commercial alpha and is not a general redistribution permission.
- One Linux CPU runner only; Firefox, Safari, mobile and WebGPU are not covered.

## Adoption recommendation

Repeat the real-model validation in an environment that permits the full export and browser smoke, then compare its ONNX identities, timings and memory with the #115 record. Keep the models as separately licensed research assets; do not treat this record as model adoption, a licence clearance or evidence of musical accuracy. No architecture change is proposed.
