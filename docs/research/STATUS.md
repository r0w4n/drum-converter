# Research programme status

- **Date:** 2026-12-22 (last reconciled with the record set)
- **Nature:** summary of already recorded evidence; it adds no result.

This page distinguishes what the linked records demonstrate, what is plausible
but unverified, what failed, and what is a licensing restriction versus an
uncertainty. Every line points at a record. The full record index is in
[`README.md`](README.md).

## Dated reconciliation (2026-12-22)

This note reconciles the summary below with records landed since 2026-12-14. Where it
conflicts with an older bullet, this note wins; the older text is preserved as history.

- **Evidence classes.** Performance numbers are headless-Chromium observations on a
  CPU-only CI runner unless a record says otherwise. The performance budgets remain
  *proposals* in [ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md),
  not measurements. The live Pages run is *deployed-alpha evidence* from one run.
  Firefox is measured for ADTOF only; WebKit/Safari, mobile devices and user hardware
  remain *unmeasured*.
- **Deployed alpha.** The live project site served a matching manifest and both models,
  auto-detected them, and completed separation, drumless WAV, transcription and MIDI
  downloads on a licensed clip in headless Chromium
  ([live Pages](records/2026-12-16-live-pages-alpha-end-to-end.md)).
- **Static alpha.** The build is reproducible for the project site, ships the model and
  third-party notices, and can include exported ONNX files only through the explicit
  opt-in ([packaging](records/2026-12-16-static-alpha-packaging.md),
  [opt-in inclusion](records/2026-12-16-opt-in-model-inclusion-static-build.md),
  [real-model validation](records/2026-12-16-static-alpha-real-model-validation.md)).
- **Worker and chunking.** Chunked overlap-add separation and chunked ADTOF in a Web
  Worker are implemented and measured, so the older "no chunked run has been measured"
  bullet is superseded ([worker memory](records/2026-12-15-browser-chunking-worker-memory.md)).
- **Velocity.** Three velocity records now exist; the per-instrument learned estimator
  beats the heuristic on held-out Groove recordings, but no velocity model is adopted
  and only MIDI-derived truth exists
  ([baseline](records/2026-12-14-velocity-estimation-baseline.md),
  [expanded Groove](records/2026-12-15-velocity-estimation-expanded-groove.md),
  [ADTOF onsets](records/2026-12-16-velocity-matched-adtof-production.md)).
- **ONNX Runtime Web licence erratum.** Records listing `onnxruntime-web` 1.23.2 as
  Apache-2.0 are corrected to **MIT**: the demo lockfile records MIT and the upstream
  `v1.23.2` `LICENSE` is MIT (Copyright (c) Microsoft Corporation). See
  `demo/drum-converter-browser/THIRD-PARTY-NOTICES.md`.
- **SCNet stays evaluation-only.** Its MIT code/weights and ONNX export are recorded,
  but MUSDB18-HQ training terms remain unresolved and no SCNet artifact is shipped
  ([exploration](records/2026-12-17-scnet-separation-model-exploration.md),
  [ONNX export](records/2026-12-21-scnet-onnx-export.md)).
- **Beat/downbeat suggestions are not adopted.** On synthetic onset fixtures one
  local candidate saved modelled editing time on most held-out cases, but a long
  intro was tracked at half tempo (beat F1 0.40), so manual anchors remain the
  reliable path ([suggestions vs anchors](records/2026-12-22-beat-downbeat-suggestion-vs-manual-anchors.md)).

**No model or dataset is adopted unless an ADR says so.** As of this summary no
ADR adopts a model or dataset: [ADR-0001](decisions/ADR-0001-noncommercial-distribution-policy.md)
(accepted) sets a distribution policy only, while
[ADR-0002](decisions/ADR-0002-dataset-roles-and-split-policy.md) and
[ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) are
proposed.

## Demonstrated capability

- **ONNX export and browser WASM execution with numerical parity** for ADTOF
  (max abs error 1.25e-06; [ADTOF feasibility](records/2026-12-13-adtof-transcription-onnx-feasibility.md)),
  the rewritten Demucs graph (58.24 dB SNR / 58.35 dB SI-SDR;
  [export rewrite](records/2026-12-13-demucs-onnx-export-rewrite.md),
  [cost reduction](records/2026-12-14-demucs-browser-cost-reduction.md)) and the
  Open-Unmix drums core (129.36 dB SNR;
  [separation alternatives](records/2026-12-14-separation-alternatives-browser-viability.md)).
- **Measured browser cost** for those graphs: Demucs 171 MB, ~19.4 s and ~2.7 GB
  WASM memory for a 3 s clip ([cost reduction](records/2026-12-14-demucs-browser-cost-reduction.md));
  Open-Unmix drums core 35.6 MB, 87.8 ms and 134.5 MB
  ([separation alternatives](records/2026-12-14-separation-alternatives-browser-viability.md));
  ADTOF 1.73 MiB at ~1.4 s/min single-threaded and ~22 KiB/frame
  ([ADTOF latency/memory](records/2026-12-14-adtof-browser-latency-memory.md)).
- **Threaded WASM speeds inference** by 1.3-1.9x when COOP/COEP isolation is
  available ([ADTOF latency/memory](records/2026-12-14-adtof-browser-latency-memory.md),
  [cost reduction](records/2026-12-14-demucs-browser-cost-reduction.md)).
- **A working benchmark harness** with manifest validation, recording-level
  splits, a held-out lock, separation and transcription metrics, a regression
  comparator and a browser self-test
  ([benchmark framework](records/2026-12-13-drum-benchmark-framework.md)).
- **Pinned, payload-verified manifests** for BabySlakh, Groove MIDI and the MDB
  Drums MIREX test split ([manifests](records/2026-12-14-benchmark-manifests-and-split-policy.md)).
- **Real-model baselines** on synthesized BabySlakh and real-acoustic MDB Drums
  ([BabySlakh baseline](records/2026-12-14-babyslakh-separation-transcription-baseline.md),
  [MDB 3-track baseline](records/2026-12-14-mdb-drums-separation-transcription-baseline.md),
  [MDB 11-track run](records/2026-12-14-mdb-drums-full-test-split-alignment-production.md)).
- **A documented dataset and ground-truth map**: what each dataset legally
  provides and which truth it carries
  ([dataset survey](records/2026-12-13-drum-dataset-survey.md),
  [taxonomy](records/2026-12-14-ground-truth-taxonomy.md)).
- **QA tooling**: a protocol guard, an artifact checker and a record linter
  ([QA guard](records/2026-12-14-qa-protocol-guard-and-artifact-checker.md),
  [record linter](records/2026-12-14-research-record-reproducibility-linter.md)).
- **A directional real-data regression baseline** that passes unchanged metrics
  and rejects a deliberate 0.02 macro-F1 drop
  ([MDB regression baseline](records/2026-12-14-mdb-drums-regression-baseline.md)).

## Plausible but unverified

- **A browser product meeting the performance budgets.** Demucs separation is far
  over the memory and time targets; Open-Unmix is cheaper but lower quality; the
  full STFT/mask/iSTFT/Wiener pipeline in JavaScript is unmeasured
  ([ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md),
  [separation alternatives](records/2026-12-14-separation-alternatives-browser-viability.md)).
- **Chunked or streaming processing for long songs.** Chunked overlap-add and chunked
  ADTOF in a Web Worker are implemented and measured
  ([worker memory](records/2026-12-15-browser-chunking-worker-memory.md)), but meeting
  the proposed budgets on long songs is still unverified, and ADTOF memory stays linear
  (~1.3 GiB for 10 minutes)
  ([ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md),
  [ADTOF latency/memory](records/2026-12-14-adtof-browser-latency-memory.md)).
- **WebGPU acceleration.** `navigator.gpu` exists, but no adapter-backed session has ever completed; presence is not support
  ([cost reduction](records/2026-12-14-demucs-browser-cost-reduction.md),
  [ADTOF latency/memory](records/2026-12-14-adtof-browser-latency-memory.md),
  [export rewrite](records/2026-12-13-demucs-onnx-export-rewrite.md)).
- **Cross-browser and mobile support.** Headless Chromium desktop on a CPU-only CI
  runner is the main evidence; ADTOF also passed in Firefox, while WebKit could not
  launch and Safari, mobile and user hardware are unmeasured
  ([compatibility](records/2026-12-15-adtof-browser-compatibility-firefox-webkit.md),
  [ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)).
- **Threaded WASM in production.** It needs COOP/COEP headers that the records
  note static hosts such as GitHub Pages cannot send
  ([cost reduction](records/2026-12-14-demucs-browser-cost-reduction.md),
  [ADTOF latency/memory](records/2026-12-14-adtof-browser-latency-memory.md)).
- **Separation improving transcription.** The direction is dataset-dependent:
  worse on BabySlakh, weakly better on the 11 MDB tracks and reversing on three
  of them ([BabySlakh baseline](records/2026-12-14-babyslakh-separation-transcription-baseline.md),
  [MDB 11-track run](records/2026-12-14-mdb-drums-full-test-split-alignment-production.md)).
- **Velocity estimation.** Research estimators beat the calibrated heuristic on
  held-out Groove recordings, but no model is adopted, ADTOF has no velocity head, and
  only MIDI-derived velocity truth exists
  ([baseline](records/2026-12-14-velocity-estimation-baseline.md),
  [expanded Groove](records/2026-12-15-velocity-estimation-expanded-groove.md),
  [ADTOF onsets](records/2026-12-16-velocity-matched-adtof-production.md),
  [taxonomy](records/2026-12-14-ground-truth-taxonomy.md),
  [ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)).
- **Open-Unmix as a Demucs replacement.** It is cheaper but loses drums quality,
  and its drums-only pipeline parity is unmeasured
  ([separation alternatives](records/2026-12-14-separation-alternatives-browser-viability.md)).
- **ADTOF as the product transcriber.** It is technically browser-viable but
  licence-blocked, has no velocity head, and JavaScript feature extraction from
  real audio is unmeasured
  ([ADTOF latency/memory](records/2026-12-14-adtof-browser-latency-memory.md),
  [ADTOF feasibility](records/2026-12-13-adtof-transcription-onnx-feasibility.md)).
- **Continuous regression enforcement.** The baseline and QA guard exist but are
  not wired into CI ([MDB regression baseline](records/2026-12-14-mdb-drums-regression-baseline.md),
  [QA guard](records/2026-12-14-qa-protocol-guard-and-artifact-checker.md)).

## Technical failure or negative result

- **Demucs precision reduction failed.** fp16 was slower and lost parity (3.35 dB
  SNR / 3.11 dB SI-SDR), int8 did not load in the browser, int4 was rejected by
  the quantizer, and constant folding was a no-op
  ([cost reduction](records/2026-12-14-demucs-browser-cost-reduction.md)).
- **The WebGPU Demucs probe never returned** and was killed at 280 s; no adapter-backed session ran
  ([cost reduction](records/2026-12-14-demucs-browser-cost-reduction.md)).
- **The first Demucs ONNX exports failed** with both exporters; the rewrite fixed the dynamo path, while the legacy path still fails
  ([Demucs feasibility](records/2026-12-13-demucs-onnx-browser-feasibility.md),
  [export rewrite](records/2026-12-13-demucs-onnx-export-rewrite.md)).
- **Open-Unmix drums quality is worse than Demucs** on the shared clip (-7.02 dB
  drums SI-SDR) and on MDB (-1.64 dB), with worse residual drums and non-drum LSD
  ([separation alternatives](records/2026-12-14-separation-alternatives-browser-viability.md)).
- **The 16 kHz/44.1 kHz round trip does not explain the cymbal activation loss**
  ([normalised transcription](records/2026-12-14-normalized-transcription-and-cymbal-loss-isolation.md)).
- **Real-acoustic separation SI-SDR is negative** on MDB: -10.58 dB on three
  tracks and -7.40 dB raw (-1.19 dB aligned) on eleven; alignment and production
  differences are real confounds
  ([MDB 3-track baseline](records/2026-12-14-mdb-drums-separation-transcription-baseline.md),
  [MDB 11-track run](records/2026-12-14-mdb-drums-full-test-split-alignment-production.md)).
- **Omnizart emits no tom, ride or crash events** through its shipped inference and has no validated browser path
  ([Omnizart](records/2026-12-14-permissive-drum-transcription-alternative-omnizart.md)).
- **MUSDB18 has no per-hit drum truth**, and its access is contradictory between the official page and Zenodo
  ([dataset survey](records/2026-12-13-drum-dataset-survey.md),
  [manifests](records/2026-12-14-benchmark-manifests-and-split-policy.md)).

## Licensing: uncertainty versus confirmed restriction

Unknown terms are treated as a blocker, not as permission.

### Confirmed restrictions

- **ADTOF** code and weights are CC BY-NC-SA 4.0 ([ADTOF feasibility](records/2026-12-13-adtof-transcription-onnx-feasibility.md)).
- **MDB Drums** is CC BY-NC-SA 4.0 ([dataset survey](records/2026-12-13-drum-dataset-survey.md),
  [manifests](records/2026-12-14-benchmark-manifests-and-split-policy.md)).
- **MUSDB18 / MUSDB18-HQ** are non-commercial/educational ([dataset survey](records/2026-12-13-drum-dataset-survey.md)).
- **ENST-Drums** is research-only under a signed contract, and **IDMT-SMT-Drums** is CC BY-NC-ND 4.0
  ([dataset survey](records/2026-12-13-drum-dataset-survey.md)).
- The product distribution policy is **free and non-commercial**; CC BY-NC use is conditional and any monetisation requires re-review
  ([ADR-0001](decisions/ADR-0001-noncommercial-distribution-policy.md)).

### Confirmed permissive (for the stated component)

- **BabySlakh, Groove MIDI and Slakh2100** are CC BY 4.0
  ([dataset survey](records/2026-12-13-drum-dataset-survey.md)).
- **Demucs code** is MIT; **Open-Unmix code and `umxhq` weights** are MIT per their
  records; **Omnizart code** is MIT; **ONNX Runtime Web 1.23.2** is MIT; **SCNet code
  and author-confirmed weights** are MIT, subject to unresolved training data
  ([Demucs feasibility](records/2026-12-13-demucs-onnx-browser-feasibility.md),
  [separation alternatives](records/2026-12-14-separation-alternatives-browser-viability.md),
  [Omnizart](records/2026-12-14-permissive-drum-transcription-alternative-omnizart.md),
  [SCNet exploration](records/2026-12-17-scnet-separation-model-exploration.md)).

### Unresolved uncertainty

- **Demucs pretrained-weight terms** are unstated ([Demucs feasibility](records/2026-12-13-demucs-onnx-browser-feasibility.md)).
- **ADTOF training data** has no stated licence ([ADTOF feasibility](records/2026-12-13-adtof-transcription-onnx-feasibility.md)).
- **Omnizart weights and training data** are unresolved ([Omnizart](records/2026-12-14-permissive-drum-transcription-alternative-omnizart.md)).
- **Open-Unmix `umxhq`** was trained on MUSDB18-HQ; whether its non-commercial terms attach to the weights is a legal question ([separation alternatives](records/2026-12-14-separation-alternatives-browser-viability.md)).
- **Spleeter and MDX-Net weight terms** are unknown ([separation alternatives](records/2026-12-14-separation-alternatives-browser-viability.md)).
- **ENST-Drums and IDMT-SMT-Drums velocity fields** are unknown, not verified absent ([taxonomy](records/2026-12-14-ground-truth-taxonomy.md)).

## Open questions and recommended next experiments

| Open question | Why it matters | Recommended next experiment |
| --- | --- | --- |
| Can separation meet the browser memory and time budgets? | The core product step is unproven at the proposed budgets ([ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)). | Run chunked separation on a 3-5 min licensed clip with a true WASM peak and the full JS STFT/mask/iSTFT/Wiener pipeline ([ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) items 5 and 7). |
| Can WebGPU be used? | Every WebGPU claim is currently unsupported ([cost reduction](records/2026-12-14-demucs-browser-cost-reduction.md)). | Run an adapter-backed smoke test, parity check and latency/memory measurement on real hardware, ADTOF first ([ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) item 1). |
| Which browsers and devices are supported? | The support matrix has no evidence beyond Chromium desktop ([ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)). | Run the same harness in Firefox, Safari and on one phone ([ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) items 2-4). |
| Does separation improve transcription? | The direction reverses between datasets ([BabySlakh baseline](records/2026-12-14-babyslakh-separation-transcription-baseline.md), [MDB 11-track run](records/2026-12-14-mdb-drums-full-test-split-alignment-production.md)). | Re-score separation against the summed multi-track drum STEMS and report the drum-only-stem view alongside ([MDB 11-track run](records/2026-12-14-mdb-drums-full-test-split-alignment-production.md)). |
| Which instrument taxonomy is official? | Ride/crash merging costs ~0.24 macro F1 in the native view ([MDB 11-track run](records/2026-12-14-mdb-drums-full-test-split-alignment-production.md)). | Approve the proposed 15-class taxonomy, then re-run metric tests against the unchanged coarse default ([taxonomy](records/2026-12-14-ground-truth-taxonomy.md)). |
| Is the E-GMD Onsets and Frames drums export a viable ADTOF alternative? | It has a velocity head and pinned checkpoint bytes, but its weight rights, converter terms and real accuracy are unverified ([OAF record](records/2026-12-22-egmd-onsets-frames-vs-adtof.md)). | Run OAF and ADTOF on identical drum stems, score five classes first then disjoint ride/crash, and obtain weight-rights and converter terms before any adoption claim ([OAF record](records/2026-12-22-egmd-onsets-frames-vs-adtof.md)). |
| Is velocity estimable? | A product requirement has no model support or acoustic truth ([taxonomy](records/2026-12-14-ground-truth-taxonomy.md)). | Keep reporting MIDI-derived velocity only until acoustic velocity truth is found and verified; add a velocity-head model only after that ([ADR-0003](decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) D8). |
| Which dataset plays which role? | Dataset roles and held-out policy are unapproved ([ADR-0002](decisions/ADR-0002-dataset-roles-and-split-policy.md)). | Approve or revise ADR-0002, resolve MUSDB18 access, audit MedleyDB overlap and review the ENST contract ([ADR-0002](decisions/ADR-0002-dataset-roles-and-split-policy.md)). |
| May any model be redistributed? | Unknown weight and training-data terms block distribution ([ADR-0001](decisions/ADR-0001-noncommercial-distribution-policy.md)). | Obtain legal review of the weight and training-data terms for Demucs, ADTOF, Omnizart and Open-Unmix ([ADR-0001](decisions/ADR-0001-noncommercial-distribution-policy.md)). |
| Can the withdrawn aligned auxiliary values be regenerated? | The alignment erratum left some values null ([MDB 11-track run](records/2026-12-14-mdb-drums-full-test-split-alignment-production.md)). | Re-run the fixed alignment code in the pinned MDB environment and regenerate the baseline if values change ([MDB regression baseline](records/2026-12-14-mdb-drums-regression-baseline.md)). |
| Are the regression gate and QA checks enforced in CI? | They exist but run only as review steps ([MDB regression baseline](records/2026-12-14-mdb-drums-regression-baseline.md), [QA guard](records/2026-12-14-qa-protocol-guard-and-artifact-checker.md)). | The owner adds the comparator and guard commands to a workflow ([MDB regression baseline](records/2026-12-14-mdb-drums-regression-baseline.md)). |
