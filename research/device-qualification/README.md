# Device qualification contract

Offline workload runner and results validator for the DC13 support decision.
It consumes the production worker instrumentation shape (the stage recorder in
`demo/drum-converter-browser/src/resource-report.js` and the allocation ledger in
`pipeline-memory.js`) but runs no ONNX session, reads no model and measures no
device. Its reports are labelled `offline-contract` and are not evidence about a
real browser or device.

## What it does

- Generates the pinned input matrix: 30, 180 and 300 s at 44.1 and 48 kHz as WAV
  and MP3 (mono 16-bit WAV; structurally valid silent MPEG-1 Layer III frames for
  the MP3 container path). Inputs go to a scratch directory and are removed after
  the run unless `--keep-inputs` is set.
- Covers cold, warm, repeated warm, back-to-back, cancel/retry, low-storage and
  interruption/restart run shapes.
- Records the provider actually used, unsupported WebGPU operators, parity,
  device loss and clean fallback from deterministic probe fixtures. WASM is the
  serial control. A failed provider is bounded to two attempts.
- Computes **separate conversion and playback eligibility** with three outcomes:
  `eligible`, `ineligible` and `unqualified`. A missing run, missing counter or
  unknown memory value is `unqualified`, never `eligible`.
- Compares WASM high-water bytes with the WASM budget only. A total process peak
  is reported beside them and is never substituted for WASM bytes.

## Limits

| Limit | Value |
| --- | --- |
| First-result models | at most 50 MiB |
| WASM high-water, desktop | at most 1 GiB |
| WASM high-water, mobile | at most 512 MiB |
| Separation time | at most 30 s per minute of audio |
| Total conversion for a 180 s input | strictly less than 90 s |
| Optional provider attempts | at most 2 |

The product budgets say "50 MB"; this contract uses binary MiB and records that
choice. The limits are targets from ADR-0003 and the DC13 issue, not
measurements.

## Commands

```bash
# Focused contract tests (14 tests).
node --test research/device-qualification/tests/device-qualification.test.mjs

# Generate inputs, run every shape and write machine-readable results.
node research/device-qualification/run-workloads.mjs \
  --out "$RUNNER_TEMP/dc13-inputs" \
  --json-out research/device-qualification/results/offline-contract.json

# Skip input generation when only the report contract is needed.
node research/device-qualification/run-workloads.mjs --skip-inputs --json-out /tmp/report.json

# Validate, checking the fixture's declared expectations.
node research/device-qualification/validate-results.mjs \
  research/device-qualification/results/offline-contract.json --expect
```

Without `--expect`, the validator exits 1 when any class is ineligible, which is
the right behaviour for a real support report. `--expect` is for the committed
contract fixture, whose negative controls are deliberately ineligible: it exits
1 only when an observed decision differs from the declared expectation.

## Evidence boundary

This package establishes an offline contract and nothing about real hardware.
Hosted, physical-device and listening evidence (M4 MacBook Air Chromium and
Safari, iPad Air 4 Safari) belongs outside PR acceptance. A device that was not
run stays unqualified. MP3 decode acceptance and a true process peak are
unmeasured here.
