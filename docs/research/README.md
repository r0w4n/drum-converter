# Research

This directory holds the research process, protocols and records for Drum Converter.
It is documentation only: nothing here establishes that a model, dataset or browser
technology is feasible, licensed for use, or benchmarked. Treat every candidate and
every protocol as **provisional** until reproducible evidence says otherwise.

Repository-wide agent instructions live in [`AGENTS.md`](../../AGENTS.md).

## Product target

A standalone browser tool: the user selects an MP3, WAV or other supported audio file
and receives drumless audio and MIDI with instrument identity, onset timing and
estimated velocity. All production audio processing and inference must run on-device in
the browser, with no audio upload, backend processing or remote inference. Hosting is
static. Python is allowed for research, conversion and benchmarking, not production
runtime.

## Phase sequence and dependencies

Each phase depends on the evidence from the previous one. Do not skip a phase or
present a later phase as complete because a protocol exists.

1. **Feasibility and legal ground truth** - candidate datasets, models and libraries
   are identified, their licences and availability are verified, and the browser
   runtime constraints are understood. Output: a recorded assessment, not a claim of
   feasibility.
2. **Reproducible automated benchmark** - a deterministic evaluation harness with
   pinned versions, fixed splits and recorded commands. Depends on phase 1.
3. **Reference baseline** - run the unmodified reference system through the benchmark
   and record all metrics and failures. Depends on phase 2.
4. **Evidence-driven optimisation** - change one variable at a time against the
   baseline, keeping the benchmark and gates fixed. Depends on phase 3.
5. **Browser product delivery** - integrate the validated pipeline into the browser
   product with latency, memory and compatibility measurements. Depends on phase 4.

A phase may end in a documented negative result. Negative results and limitations are
first-class records and must not be discarded.

## Reference candidates (unvalidated)

- Separation: Demucs
- Transcription: ADTOF
- Browser inference: ONNX Runtime Web, WebGPU, WebAssembly CPU fallback
- Audio and MIDI: Web Audio API, `@tonejs/midi`
- Research and tooling: Python, GitHub Pages for static hosting
- Datasets: ENST-Drums, MDB Drums, MUSDB18

These are candidates for investigation, not decisions. See
[`decisions/README.md`](decisions/README.md) before treating any of them as chosen.

## Research integrity rules

- Sequence work as described above; do not optimise before a baseline exists.
- Keep development, validation and held-out evaluation data separate. Split by
  recording, not by clip, and check for recording leakage.
- Report per-instrument precision, recall and F1, onset errors, false positives and
  misses, and velocity error only where reliable ground truth exists.
- Report residual drums and non-drum damage, and SDR/SI-SDR where appropriate.
- Measure browser latency, peak memory, model size, compatibility, and GPU/CPU
  performance.
- Compare transcription from original audio with transcription from separated stems.
- Never fabricate results, silently change a metric definition, make unsupported
  claims, or weaken a gate to obtain a pass. Record limitations and negative results.

## Research records and index

Records use a dated, descriptive name (for example
`records/2026-01-01-musdb18-licence-review.md`). Every record and decision record
on the default branch is indexed below, grouped by research phase, with its date,
status and a one-line conclusion. A one-line conclusion is a pointer, not a
substitute for the record, and being indexed does not upgrade a result.

Programme status - demonstrated capability, plausible but unverified capability,
negative results, licensing uncertainty versus confirmed restriction, and open
questions with a recommended next experiment - is summarised in
[`STATUS.md`](STATUS.md).

### Dated errata

Historical records are preserved as written; these dated notes correct or supersede them.

- **2026-12-22 - ONNX Runtime Web licence.** Records that list `onnxruntime-web`
  1.23.2 as Apache-2.0 are corrected to **MIT**. The demo `package-lock.json` records
  `license: MIT`, and the upstream `LICENSE` at tag `v1.23.2` is MIT (Copyright (c)
  Microsoft Corporation). The runtime notice ships in
  [`demo/drum-converter-browser/THIRD-PARTY-NOTICES.md`](../../demo/drum-converter-browser/THIRD-PARTY-NOTICES.md).
- **2026-12-22 - Velocity records.** The earlier statement that no dedicated velocity
  record existed is superseded by the three records in the Velocity section. No
  velocity model is adopted.
- **2026-12-22 - Evidence classes.** Performance numbers are headless-Chromium
  observations on a CPU-only CI runner unless a record says otherwise. Proposed
  budgets live in [ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)
  and are proposals, not measurements. The live Pages record is deployed-alpha
  evidence from one run. Firefox is measured for ADTOF only; WebKit/Safari, mobile
  devices and user hardware remain unmeasured.

### Process documents

| Document | Purpose | Status |
| --- | --- | --- |
| [`benchmark-methodology.md`](benchmark-methodology.md) | Initial evaluation protocol | Provisional |
| [`experiment-template.md`](experiment-template.md) | Template for individual experiments | Provisional |
| [`decisions/README.md`](decisions/README.md) | Decision process and record template | Active process |
| [`STATUS.md`](STATUS.md) | Programme status and open questions | Living summary |

### Decision records

| ID | Date | Status | One-line conclusion |
| --- | --- | --- | --- |
| [ADR-0001](decisions/ADR-0001-noncommercial-distribution-policy.md) | 2026-12-14 | accepted | Sets a free, non-commercial distribution policy under which CC BY-NC material may be used conditionally; it adopts no model or dataset. |
| [ADR-0002](decisions/ADR-0002-dataset-roles-and-split-policy.md) | 2026-12-14 | proposed | Proposes dataset roles and a recording-level split policy; no dataset is adopted and owner approval is pending. |
| [ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) | 2026-12-14 | proposed | Proposes a browser runtime and delivery architecture with performance budgets; no model is adopted, WebGPU stays experimental and owner approval is pending. |

### Feasibility and licensing

| Date | Record | Status | One-line conclusion |
| --- | --- | --- | --- |
| 2026-12-13 | [ADTOF transcription and ONNX/browser-local inference](records/2026-12-13-adtof-transcription-onnx-feasibility.md) | complete | ADTOF exports to ONNX and runs in browser WASM with float32 parity, but its code and weights are CC BY-NC-SA 4.0 and its training data is unlicensed, so distribution is blocked. |
| 2026-12-13 | [Demucs separation and ONNX/browser-local inference](records/2026-12-13-demucs-onnx-browser-feasibility.md) | complete (ONNX negative; browser runtime unverified) | Demucs separates on CPU, but both ONNX exporters failed and its weight and training-data terms are unresolved. |
| 2026-12-14 | [Permissively licensed transcription alternative (Omnizart)](records/2026-12-14-permissive-drum-transcription-alternative-omnizart.md) | complete | Omnizart's MIT code reaches ADTOF-comparable average F1 with a complementary error profile, but it emits only three classes, no velocity, and its weight and training-data terms remain unresolved, so it does not reduce licence risk. |
| 2026-12-15 | [Reproducible ADTOF environment and deterministic export](records/2026-12-15-adtof-reproducible-environment-and-deterministic-export.md) | complete | The ADTOF research environment is pinned and the export path is recorded; this does not change ADTOF's licence or training-data terms. |
| 2026-12-15 | [Research asset acquisition and caching](records/2026-12-15-research-asset-acquisition-and-caching.md) | complete | Research assets are fetched and verified by checksum through a cache, so experiments are reproducible without committing payloads. |
| 2026-12-16 | [Model export and licence provenance](records/2026-12-16-model-export-and-licence-provenance.md) | complete | One export script rebuilds both ONNX models from verified checkpoints, and a manifest carries licence, attribution, training-data and conversion provenance; it does not clear training-data rights. |

### Datasets and ground truth

| Date | Record | Status | One-line conclusion |
| --- | --- | --- | --- |
| 2026-12-13 | [Drum dataset survey](records/2026-12-13-drum-dataset-survey.md) | complete (metadata-only) | No legally clean dataset combines a real acoustic mixture, per-hit instrument truth and velocity; the acoustic-truth sets are non-commercial or gated. |
| 2026-12-14 | [Ground-truth taxonomy](records/2026-12-14-ground-truth-taxonomy.md) | complete (metadata-only) | Velocity truth exists only as MIDI-derived data and no verified source has acoustic velocity truth; a 15-class taxonomy and leakage audit plan are proposed. |
| 2026-12-14 | [Benchmark manifests and split policy](records/2026-12-14-benchmark-manifests-and-split-policy.md) | complete | BabySlakh, Groove MIDI and the MDB Drums MIREX test split are pinned with checksums and recording-level splits; no dataset is adopted. |

### Separation

| Date | Record | Status | One-line conclusion |
| --- | --- | --- | --- |
| 2026-12-14 | [Separation alternatives browser viability](records/2026-12-14-separation-alternatives-browser-viability.md) | complete | Open-Unmix is far cheaper in the browser than Demucs (35.6 MB, 88 ms, 134 MB) but scores worse on drums, so no substitution is made. |
| 2026-12-14 | [MDB Drums separation + transcription baseline](records/2026-12-14-mdb-drums-separation-transcription-baseline.md) | complete | On the first real-acoustic three-track baseline, drums SI-SDR is negative (-10.58 dB) and stem transcription beats mixture transcription, reversing BabySlakh. |
| 2026-12-14 | [MDB Drums full test split, alignment and production](records/2026-12-14-mdb-drums-full-test-split-alignment-production.md) | complete with erratum | Across all 11 test tracks, alignment explains much but not all of the negative drums SI-SDR, production differences are real, and aligned auxiliary values are withdrawn pending regeneration. |
| 2026-12-17 | [SCNet separation candidate exploration](records/2026-12-17-scnet-separation-model-exploration.md) | partial (metadata-only) | SCNet code and author-confirmed weights are MIT, but the MUSDB18-HQ training-data terms remain unresolved and the model was not run here, so Open-Unmix is not replaced. |
| 2026-12-21 | [SCNet base ONNX export](records/2026-12-21-scnet-onnx-export.md) | complete | The pinned checkpoint and source export to fp32 and partial-int8 ONNX with an exact `[1, 4, 2, L]` shape contract and 5.5e-4 fp32 parity; no quality, latency or browser claim is made. |
| 2026-12-21 | [SCNet ONNX Runtime Web inference harness](records/2026-12-21-scnet-web-inference-harness.md) | complete | The exported SCNet graph runs in onnxruntime-web WASM on a 3 s synthetic clip with a finite `[1, 4, 2, 132300]` output; the `SCNet web harness` CI job runs it against the exported fp32 artifact and publishes the probe's latency/memory JSON in the job summary, and none of those numbers are device claims. |
| 2026-12-22 | [Full-song SCNet comparison against Open-Unmix and backing truth](records/2026-12-22-scnet-full-song-comparison.md) | complete (offline contract); real MDB-11 comparison unmeasured | The fixed 3 s graph is run per segment with padded overlap-add, source order and stereo layout are proved with a rejected permuted control, report rules block a winner on an incomplete run, and the pinned MDB-11 command joins the unchanged Open-Unmix drums-only baseline; no real SCNet quality result was measured in this task. |
| 2026-12-22 | [Compact spectral SCNet export against the float reference](records/2026-12-22-scnet-compact-spectral-export.md) | complete (provenance and offline contract); parity and equivalence unmeasured | The 12.9 MB compact artifact is pinned and shape-checked, but it comes from a different checkpoint and spectral interface with unresolved training terms, so unknown equivalence disallows substitution. |
| 2026-12-15 | [Demucs long-song browser memory](records/2026-12-15-demucs-long-song-browser-memory.md) | complete (bounded) | WASM memory is fixed by the graph rather than the song length, while Demucs separation time stays far over budget. |
| 2026-12-15 | [Open-Unmix full-pipeline parity and MDB quality](records/2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md) | partial | Full-pipeline JavaScript DSP parity and 3 s/30 s browser costs are measured, but 11-track MDB quality and ADTOF transcription were not run in this bounded run. |
| 2026-12-15 | [Open-Unmix MDB quality and transcription](records/2026-12-15-openunmix-mdb-quality-and-transcription.md) | complete | Across all 11 MDB Drums test tracks Open-Unmix separation and ADTOF transcription are measured, with Demucs compared from its recorded baseline. |
| 2026-12-15 | [Phase-aware and onset-aware drum masks](records/2026-12-15-openunmix-phase-onset-drum-masks.md) | complete (negative) | No phase-aware or onset-aware mask met the pre-registered validation guards, so the baseline is retained and no model is adopted. |
| 2026-12-15 | [Open-Unmix post-filter held-out selection](records/2026-12-15-openunmix-postfilter-heldout-selection.md) | complete | A pre-registered post-filter selected on validation did not justify adoption on the held-out report. |
| 2026-12-15 | [Open-Unmix residual drum leakage variants](records/2026-12-15-openunmix-residual-drum-leakage-variants.md) | complete (bounded) | A one-variable variant search on 11 MDB test tracks adopted no model and ran no browser rerun. |

SCNet remains **evaluation-only**: its records establish licence/provenance, an ONNX export and a web inference harness, not product inclusion. No SCNet artifact is part of the shipped alpha. The compact int8 export is not a substitute for the pinned float reference: it comes from a different checkpoint and spectral interface, and its equivalence is unknown.

### Transcription

| Date | Record | Status | One-line conclusion |
| --- | --- | --- | --- |
| 2026-12-14 | [BabySlakh separation + transcription baseline](records/2026-12-14-babyslakh-separation-transcription-baseline.md) | complete | The first real-model baseline finds macro F1 slightly lower on the Demucs stem than on the mixture, with near-zero hi-hat recall on both. |
| 2026-12-14 | [Mixture-vs-stem transcription diagnosis](records/2026-12-14-mixture-vs-stem-transcription-diagnosis.md) | complete | The drop is primarily an input-level artefact (the stem is 6.8 dB quieter), with residual class-specific separation damage; it is not a taxonomy effect. |
| 2026-12-14 | [Normalised transcription and cymbal-loss isolation](records/2026-12-14-normalized-transcription-and-cymbal-loss-isolation.md) | complete | Fixed RMS normalisation removes the mixture/stem ordering, the crash loss is not caused by the 16 kHz/44.1 kHz round trip, and a regression baseline is deliberately deferred. |
| 2026-12-14 | [ADTOF browser transcription demo](records/2026-12-14-adtof-browser-transcription-demo.md) | complete | A minimal local audio-to-MIDI page runs ADTOF transcription in the browser; it is a working demo, not an accuracy claim. |
| 2026-12-16 | [ADTOF cymbal and tom taxonomy alignment](records/2026-12-16-adtof-cymbal-tom-taxonomy-alignment.md) | complete | Scoring ADTOF's merged crash+ride as a product cymbal class and keeping a generic tom raises macro F1 on the same 11 tracks without changing the model, threshold or audio. |
| 2026-12-22 | [E-GMD Onsets and Frames drums versus ADTOF](records/2026-12-22-egmd-onsets-frames-vs-adtof.md) | complete for the offline contract; real comparison unmeasured | The OAF drums ONNX export is contract-tested (non-sorted 8-column order, 100 fps frame identity, velocity clipping, no chunk parity) and compared with ADTOF on deterministic fixtures; weight rights and converter terms stay unverified, so it is evaluation-only. |

### Benchmark and QA

| Date | Record | Status | One-line conclusion |
| --- | --- | --- | --- |
| 2026-12-13 | [Reproducible drum benchmark framework](records/2026-12-13-drum-benchmark-framework.md) | complete | The manifest-driven harness, metrics, regression comparator and browser self-test work; the bundled reference models are plumbing, not accuracy evidence. |
| 2026-12-14 | [MDB Drums regression baseline](records/2026-12-14-mdb-drums-regression-baseline.md) | complete | The first real-data baseline for the comparator passes unchanged metrics and rejects a 0.02 macro-F1 drop; CI wiring is left to the owner. |
| 2026-12-14 | [QA protocol guard and artifact checker](records/2026-12-14-qa-protocol-guard-and-artifact-checker.md) | complete | A SHA-pinned approval guard blocks unapproved baseline, metric, tolerance and schema changes, and an artifact checker validates committed JSON; neither is wired into CI. |
| 2026-12-14 | [Research-record reproducibility linter](records/2026-12-14-research-record-reproducibility-linter.md) | complete | A standard-library linter enforces experiment-template fields, treating 16 legacy records as warn-only by pinned hash; 14 unit tests pass. |
| 2026-12-14 | [Research-record linter legacy allowlist](records/2026-12-14-research-record-linter-legacy-allowlist.md) | complete | The legacy allowlist is frozen by content hash with written reasons, so editing a listed record makes it strict rather than silently exempt. |
| 2026-12-15 | [Research-record lint before submission](records/2026-12-15-research-record-lint-pre-submission.md) | complete | The current set lints with 0 errors and the pre-submission lint command is documented; owner CI wiring remains. |
| 2026-12-22 | [Evaluation protocol freeze](records/2026-12-22-evaluation-protocol-freeze.md) | complete (offline contract) | Protocol `dc02-v1` freezes ancestry-safe splits, predeclared metrics, the fixed pilot and release thresholds, and its validator rejects cross-split relatives and unlicensed fixtures while treating missing proof as unknown. |
| 2026-12-22 | [Separation-metric ground-truth controls](records/2026-12-22-separation-metric-ground-truth-controls.md) | complete (offline synthetic controls) | On exact additive stereo mixes the oracle backing wins, silence is explicitly unscored, and low residual drums cannot hide delayed or damaged backing; a mono fold-down conceals anti-phase channel damage. |
| 2026-12-22 | [ADTOF chart errors on the mix and drum stem](records/2026-12-22-adtof-chart-error-comparison.md) | complete for the offline contract; real-audio regression unmeasured | A reusable package-compatible comparator keeps the frozen 50 ms score, adds 20/10 ms views, drops/duplicates/simultaneous accounting and correction burden, and shows a crash+ride merge raising fixture macro F1 from 0.6227 to 0.8472 with identical onsets; MDB-11 and disjoint evaluation were not run offline. |
| 2026-12-22 | [Beat and downbeat suggestions against manual anchors](records/2026-12-22-beat-downbeat-suggestion-vs-manual-anchors.md) | complete (offline synthetic fixtures; no-go) | One local candidate saved modelled editing time on most held-out fixtures, but a long intro was tracked at half tempo with beat F1 0.40 and swing and tempo change still needed manual repair, so manual anchors remain the reliable path. |

### Browser and runtime

| Date | Record | Status | One-line conclusion |
| --- | --- | --- | --- |
| 2026-12-13 | [Resolving the htdemucs ONNX/browser export blocker](records/2026-12-13-demucs-onnx-export-rewrite.md) | complete | A bounded real-valued STFT rewrite lets htdemucs export and run in browser WASM at 58.24 dB SNR, but the graph is 171 MB, takes 24 s for a 3 s clip and its licences are still blocking. |
| 2026-12-14 | [Reducing the browser cost of htdemucs](records/2026-12-14-demucs-browser-cost-reduction.md) | complete | Threaded WASM is the only measured win (~1.9x), while fp16 loses parity, int8 does not load and WebGPU never completes a session. |
| 2026-12-14 | [ADTOF browser latency and WASM memory](records/2026-12-14-adtof-browser-latency-memory.md) | complete | With a real clock, ADTOF scales predictably (~1.4 s/min single-threaded, ~22 KiB/frame memory); 4 threads help 1.3-1.8x only with COOP/COEP, and WebGPU remains unvalidated. |
| 2026-12-15 | [ADTOF browser compatibility in Firefox and WebKit](records/2026-12-15-adtof-browser-compatibility-firefox-webkit.md) | complete | ADTOF runs in Chromium and Firefox; WebKit could not launch because of runner libraries, so Safari remains unmeasured. |
| 2026-12-15 | [Chunked separation and transcription in a Web Worker](records/2026-12-15-browser-chunking-worker-memory.md) | implemented and measured | Chunked overlap-add separation and chunked ADTOF in a Web Worker bound memory for long inputs. |
| 2026-12-15 | [Browser E2E across the MDB Drums test split](records/2026-12-15-browser-e2e-mdb-multi-track.md) | complete | All 11 MDB Drums MIREX 2017 test tracks complete through the full page. |
| 2026-12-15 | [Browser E2E on a real MDB track](records/2026-12-15-browser-e2e-mdb-real-music.md) | complete (bounded) | One full MDB Drums track runs end to end in the browser as a single bounded observation. |
| 2026-12-15 | [Drum Converter browser end-to-end demo](records/2026-12-15-drum-converter-browser-end-to-end-demo.md) | measured | The combined page performs Open-Unmix separation, drumless WAV export, ADTOF transcription and MIDI export locally in one flow. |
| 2026-12-16 | [Live Pages alpha end to end](records/2026-12-16-live-pages-alpha-end-to-end.md) | complete | The deployed project site serves a matching manifest and both models, auto-detects them, and completes the pipeline on a licensed clip in headless Chromium; this is deployed-alpha evidence, not device coverage. |
| 2026-12-16 | [Opt-in model inclusion in the static build](records/2026-12-16-opt-in-model-inclusion-static-build.md) | complete (packaging) | `--include-models` copies exported ONNX files from the gitignored model directory and records their hashes, while still refusing tracked or committable weights. |
| 2026-12-16 | [Static alpha packaging](records/2026-12-16-static-alpha-packaging.md) | complete (agent deliverable) | The alpha builds reproducibly for a project site with a model-integrity manifest; real-weight smoke and Pages deployment were deferred. |
| 2026-12-16 | [Static alpha real-model validation](records/2026-12-16-static-alpha-real-model-validation.md) | complete (agent deliverable) | A locally served packaged page accepts the real manifest and runs the full path on a licensed clip; Pages deployment remains owner-only. |
| 2026-12-22 | [Device qualification workloads](records/2026-12-22-device-qualification-workloads.md) | complete (offline contract); device evidence unmeasured | A deterministic workload runner and validator keep conversion and playback eligibility separate, reject crashes, broken outputs and monotonic retention, leave missing or unknown evidence unqualified, and never equate WASM bytes with total tab peak. |

### Velocity

| Date | Record | Status | One-line conclusion |
| --- | --- | --- | --- |
| 2026-12-14 | [Velocity-estimation baseline](records/2026-12-14-velocity-estimation-baseline.md) | complete (bounded) | A calibrated onset-amplitude heuristic already captures most available signal, and the learned model's acoustic gain is not corroborated by validation. |
| 2026-12-15 | [Expanded Groove MIDI velocity evidence](records/2026-12-15-velocity-estimation-expanded-groove.md) | complete | On 177 Groove recordings the per-instrument learned model beats the heuristic (MAE -1.76, macro r +0.25), but the production-transcriber view is still blocked. |
| 2026-12-16 | [Velocity on ADTOF-detected onsets](records/2026-12-16-velocity-matched-adtof-production.md) | complete (seed 0) | On ADTOF-detected onsets the per-instrument learned estimator still ranks best, but only one seed ran and ADTOF has no velocity head and merges crash with ride. |

No velocity model is adopted. [Ground-truth taxonomy](records/2026-12-14-ground-truth-taxonomy.md)
establishes that velocity truth is MIDI-derived only and that no verified source has
acoustic velocity truth; ADTOF and Omnizart predict no velocity. This is a research
direction, not a demonstrated product capability.

## Conducting authorised research

Central AI implementation agents authorised by an issue may implement and run scoped
research or QA in their workflow environment. The local R&D lead commissions and
reviews but does not implement. Every experiment should fill in
[`experiment-template.md`](experiment-template.md), link its raw artifacts, and state
its limitations honestly.

Before opening a pull request that adds or edits a research record, lint it:

```bash
python3 scripts/lint_research_records.py
python3 scripts/lint_research_records.py --strict docs/research/records/<record>.md
```

Both commands must exit 0. The first lints the whole record set and fails closed for
new or modified records; the second also rejects legacy warnings on the touched record.
`--strict` over the whole set still exits 1 because allowlisted historical records keep
their warn-only status. The owner CI command for the future gate is
`python3 scripts/lint_research_records.py --cutoff-ref origin/main` (exit 0 clean,
1 record error, 2 usage or configuration error); no workflow is wired yet.
