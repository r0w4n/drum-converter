# Device qualification contract: offline workloads and separate conversion/playback decisions

- **Status:** complete (offline contract); browser and device evidence unmeasured
- **Owner / issue:** r0w4n/drum-converter issue 158 (DC13)
- **Date:** 2026-12-22
- **Primary dependency:** issue 157 (DC12); its completion is not verified by this record
- **Also required before admission:** issue 155 (DC10a); its outcome is not verified by this record
- **Related decision:** [`ADR-0003`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (proposed; not accepted)
- **Machine-readable outputs:**
  [`research/device-qualification/results/offline-contract.json`](../../../research/device-qualification/results/offline-contract.json),
  [`validate.mjs`](../../../research/device-qualification/validate.mjs),
  [`worker.mjs`](../../../research/device-qualification/worker.mjs) and
  [`fixtures/provider-probes.json`](../../../research/device-qualification/fixtures/provider-probes.json)

> This record freezes and tests a support-decision contract with deterministic
> fixtures. It runs no ONNX session, reads no model, opens no browser and measures
> no device. Every performance number in the committed report is synthetic
> instrumentation, not a measurement of hardware.

## Hypothesis

A dependency-free validator consuming the existing worker instrumentation can
keep conversion and playback eligibility separate, reject crashes, broken outputs
and monotonic retention, and leave a missing run, an unknown counter or an
unmeasured WASM high-water mark unqualified rather than eligible. It can also
require a failed optional provider to fall back cleanly within a bounded number
of attempts without treating an available WebGPU adapter as support.

**Outcome: supported for the offline contract.** Fourteen focused tests and the
committed 113-workload report satisfy the declared expectations with zero
mismatches. The hypothesis says nothing about whether real hardware passes; that
is not measured here.

## Baseline

Before this task there was no workload runner or results validator for a device
support decision. The repository already had:

- worker instrumentation that records stage timings, counters, model sizes and
  memory in [`resource-report.js`](../../../demo/drum-converter-browser/src/resource-report.js),
  keeping unobservable values separate from a measured zero;
- a deterministic allocation ledger in
  [`pipeline-memory.js`](../../../demo/drum-converter-browser/src/pipeline-memory.js);
- the proposed browser budgets B1-B6 in
  [`ADR-0003`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md);
- headless-Chromium observations on a CPU-only CI runner, and no Safari, mobile
  or user-hardware evidence.

The product limits (50 MB first-result models, 1 GiB desktop or 512 MiB mobile
WASM, 30 s/min separation and strictly under 90 s for a 180 s conversion) are
targets carried from that ADR and the issue. They are not measurements.

## Change

Add `research/device-qualification/` with:

- `matrix.mjs`, which defines and generates the 30/180/300 s input matrix at
  44.1 and 48 kHz as WAV and MP3 and the seven run shapes;
- `worker.mjs`, which drives the production recorder and allocation ledger with
  deterministic stage values;
- `run-workloads.mjs`, the runner that writes the machine-readable report;
- `validate.mjs` and `validate-results.mjs`, the pure decision logic and its CLI;
- `limits.mjs`, one place for the product limits;
- `fixtures/provider-probes.json`, deterministic WASM/WebGPU capability and
  failure fixtures;
- `tests/device-qualification.test.mjs`, the focused contract tests.

Production code, CI configuration, model files and the benchmark are unchanged.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | None used | No dataset is read; inputs are generated from a fixed formula | No third-party material | Not applicable |
| Separation model | None used | No model is loaded | No model is adopted | Not applicable |
| Transcription model | None used | No model is loaded | No model is adopted | Not applicable |
| Input fixtures | Deterministic WAV and MP3 files generated per run | SHA-256 per input is recorded in the results JSON; WAV `30s-44100hz-wav` is `842df2755724655bbbb9237e46f1384c680d4c629142bdefc4421e1152b7308f` (generated, not committed) | Repository-generated | Not applicable |
| Provider fixtures | `provider-probes.json` | Committed with the task | Repository documentation | Not applicable |

The generated inputs total 110,244,189 bytes for the full matrix and are removed
after the run. No audio payload is committed. The MP3 fixtures are structurally
valid silent MPEG-1 Layer III frames for container and size accounting; decoder
acceptance is not claimed.

## Parameters

| Parameter | Frozen value |
| --- | --- |
| Durations | 30, 180 and 300 s |
| Sample rates | 44100 and 48000 Hz |
| Input formats | WAV and MP3 |
| Run shapes | cold, warm, repeated-warm, back-to-back, cancel-retry, low-storage, interruption-restart |
| Device classes | desktop and mobile |
| First-result model limit | at most 52,428,800 bytes (50 MiB) |
| WASM limit | at most 1,073,741,824 bytes desktop; at most 536,870,912 bytes mobile |
| Separation limit | at most 30 s per minute of audio |
| Total limit for 180 s | strictly less than 90,000 ms |
| Provider attempt bound | at most 2 |
| Retention rule | reject when retained bytes are non-decreasing and the last value exceeds the first |
| Missing or unknown evidence | unqualified, never eligible |

## Execution environment

- Code commit: the issue-158 implementation snapshot in the Central AI Workflow checkout.
- OS / hardware: Linux x86_64 CI runner; CPU only.
- Browser and version: none; this is an offline Node contract.
- Runtime: Node.js v24.24.0.
- Dependencies and versions: Node standard library only, plus the production
  browser modules imported read-only for instrumentation.
- Exact command(s): see [Exact commands](#exact-commands).

## Reproducibility

- Random seeds: none; no randomness is used.
- Number of runs and aggregation: one deterministic report of 12 inputs and 113
  workloads; no statistical aggregation applies.
- Raw artifacts and logs location:
  `research/device-qualification/results/offline-contract.json` and the test
  module. Generated audio lives only in scratch space and is deleted.
- Steps for another agent to reproduce: run the two commands below from the
  repository root. Input hashes in the report must match when the same duration
  and rate subset is generated.
- Known nondeterminism: none in the report. Wall-clock values are not measured:
  the worker clock is deterministic and every duration is a fixture value.

### Exact commands

```bash
node --test research/device-qualification/tests/device-qualification.test.mjs
node research/device-qualification/run-workloads.mjs \
  --out "$RUNNER_TEMP/dc13-inputs" \
  --json-out research/device-qualification/results/offline-contract.json
node research/device-qualification/validate-results.mjs \
  research/device-qualification/results/offline-contract.json --expect
python3 scripts/lint_research_records.py
python3 scripts/lint_research_records.py --strict docs/research/records/2026-12-22-device-qualification-workloads.md
```

## Metrics

These are contract behaviours, not accuracy metrics.

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Conversion eligibility | All conversion checks pass | Not encoded | Three outcomes, separately reported | New check |
| Playback eligibility | All playback checks pass | Not encoded | Computed independently of conversion | New check |
| First-result size boundary | Sum of models marked first-result compared with 50 MiB | Not encoded | Inclusive boundary tested | New check |
| WASM boundary | WASM high-water compared with 1 GiB desktop or 512 MiB mobile | Proposed budgets only | Inclusive boundaries tested | New check |
| Separation boundary | Separation seconds per input minute | Proposed budget only | Exactly 30 passes; 30.001 fails | New check |
| Total boundary | Total seconds for a 180 s input | Proposed budget only | 89.999 s passes; 90 s fails | New check |
| Run rejection | Crash, broken output, low storage | Not encoded | Ineligible | New check |
| Retention | Repeated retained bytes | Not encoded | Monotonic growth rejected; flat and decreasing sequences pass | New check |
| Missing run | No executed workload | Not encoded | Unqualified | New check |
| Unknown counter or memory | Unmeasured value | Silent zero risk | Unqualified | New check |
| Provider use | Actual provider, operators, parity, device loss, attempts | Presence is not support | Bounded clean fallback required | New check |
| Memory reporting | WASM versus total process peak | Not encoded | Both reported; never substituted | New check |
| Expectation check | Declared fixture outcome versus observed | Not encoded | Zero mismatches over 113 workloads | New check |

## Regressions

None observed in production behaviour because production code is unchanged. The
new package imports existing browser modules read-only. Focused tests pass; the
full browser and benchmark suites were not run for this offline contract.

## Results

- The input matrix has 12 entries: 3 durations by 2 rates by 2 formats. Total
  generated input size is 110,244,189 bytes. WAV files are read by the production
  metadata reader; MP3 duration remains unobservable before decoding, as the
  reader already documents.
- The committed report has 113 workloads. Conversion decisions: 86 eligible,
  24 ineligible and 3 unqualified. Playback decisions: 94 eligible, 17
  ineligible and 2 unqualified.
- All 113 declared expectations matched: zero mismatches.
- Negative controls are ineligible for the intended reason: a model one byte
  over 50 MiB, WASM one byte over each device budget, separation at 30.001 s/min,
  a 180 s total of exactly 90 s, a crash, a broken output, monotonic retention, a
  five-attempt provider retry and WebGPU kept after failed parity.
- Unknown evidence is unqualified, not eligible: a missing run, an unknown frame
  counter and an unmeasured WASM high-water mark.
- A record with 300 MiB WASM and a 2 GiB reported total process peak remains
  eligible on the WASM budget while both values are reported. This demonstrates
  that the two measurements are not equated.
- Playback and conversion diverge as designed: a playback device loss is
  playback-ineligible while conversion stays eligible; a missing playback probe
  is playback-unqualified while conversion stays eligible.
- Supported negative result: with 180 s of audio, separation at exactly
  30 s/min already consumes 90 s, so the strict total-time gate cannot also pass.
  The contract records that interaction instead of relaxing either limit.
- Fourteen focused tests pass, covering the matrix, deterministic input bytes,
  metadata reading, every boundary, missing and unknown evidence, retention,
  provider probes, independent decisions and summary counts.

## Limitations

- Every workload value is synthetic. No separation, transcription, export or
  playback ran, and no model was loaded. The report is not device evidence.
- WASM high-water bytes are fixture values, not a true peak. No total process
  peak was measured on a real browser; where a value appears it is a fixture.
- MP3 inputs are structural frames. Whether Chromium or Safari decode them, and
  the decoded duration, is unmeasured.
- The limits are product targets, not measurements, and the 50 MB unit is
  interpreted as 50 MiB. A deliberate unit decision can change this.
- A real support decision still needs the supervisor's runs on M4 MacBook Air
  Chromium and Safari, then iPad Air 4 Safari where accessible, with three runs
  per supported class including tab switch and screen lock. Missing devices stay
  unqualified.
- Issues 157 and 155 are external dependencies. This checkout does not verify
  that they closed, and this record makes no claim about them.
- The full browser, benchmark and research suites were not run; only the focused
  contract tests and record linters were.

## Adoption recommendation

Keep the contract and use it to validate future worker reports. Do not read the
committed report as a support statement for any device. The next step is to feed
real reports from the supervisor's M4 and iPad runs through the same validator,
recording total process peak where the platform exposes it and leaving absent
devices unqualified. No production change and no model or dataset adoption is
recommended.
