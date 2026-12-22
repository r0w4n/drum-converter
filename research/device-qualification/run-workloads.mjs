#!/usr/bin/env node
// Offline DC13 workload runner.
//
// Generates the pinned input matrix (30/180/300 s at 44.1/48 kHz as WAV and
// MP3), drives the deterministic worker instrumentation for every run shape,
// and adds the boundary and negative-control records the validator contract
// needs. It runs no ONNX session, reads no model and makes no device claim.
//
// Usage:
//   node research/device-qualification/run-workloads.mjs \
//     --out "$RUNNER_TEMP/dc13-inputs" \
//     --json-out research/device-qualification/results/offline-contract.json
//   node research/device-qualification/run-workloads.mjs --skip-inputs --json-out /tmp/report.json
//   node research/device-qualification/run-workloads.mjs --durations 30 --formats wav

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { buildInputMatrix, generateInputs, removeInputs } from "./matrix.mjs";
import { buildRecord } from "./worker.mjs";
import { SCHEMA } from "./validate.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const MIB = 1024 * 1024;

function option(args, name, fallback) {
  const index = args.indexOf(`--${name}`);
  return index >= 0 && args[index + 1] && !args[index + 1].startsWith("--")
    ? args[index + 1]
    : fallback;
}
function flag(args, name) {
  return args.includes(`--${name}`);
}

const args = process.argv.slice(2);
const outDir = option(args, "out", null);
const jsonOut = option(args, "json-out", null);
const skipInputs = flag(args, "skip-inputs");
const keepInputs = flag(args, "keep-inputs");
const durations = option(args, "durations", "30,180,300")
  .split(",")
  .map(Number)
  .filter((value) => Number.isFinite(value) && value > 0);
const sampleRates = option(args, "sample-rates", "44100,48000")
  .split(",")
  .map(Number)
  .filter((value) => Number.isFinite(value) && value > 0);
const formats = option(args, "formats", "wav,mp3")
  .split(",")
  .filter((value) => value === "wav" || value === "mp3");

const probes = JSON.parse(readFileSync(resolve(HERE, "fixtures/provider-probes.json"), "utf8"));
const control = probes.find((probe) => probe.id === "wasm-control");

let inputs = buildInputMatrix({ durations, sampleRates, formats }).map((input) => ({
  ...input,
  path: null,
  bytes: null,
  sha256: null,
  generated: false,
}));
let generated = [];
if (!skipInputs) {
  if (!outDir) {
    console.error("error: --out is required unless --skip-inputs is set");
    process.exit(2);
  }
  generated = generateInputs({ outDir, inputs });
  inputs = generated;
}
const inputById = new Map(inputs.map((input) => [input.id, input]));

const MODE_OVERRIDES = {
  cold: {},
  warm: { repeatRetainedBytes: [300 * MIB, 290 * MIB, 284 * MIB] },
  "repeated-warm": { repeatRetainedBytes: [330 * MIB, 310 * MIB, 300 * MIB, 292 * MIB] },
  "back-to-back": { repeatRetainedBytes: [340 * MIB, 318 * MIB, 306 * MIB] },
  "cancel-retry": { recoveredFrom: ["cancelled"] },
  "low-storage": {
    status: "rejected",
    rejection: "low-storage",
    output: null,
    playback: null,
    repeatRetainedBytes: [],
  },
  "interruption-restart": { recoveredFrom: ["interrupted"] },
};

const ELIGIBLE = Object.freeze({ conversion: "eligible", playback: "eligible" });
const MODE_EXPECTED = {
  cold: ELIGIBLE,
  warm: ELIGIBLE,
  "repeated-warm": ELIGIBLE,
  "back-to-back": ELIGIBLE,
  "cancel-retry": ELIGIBLE,
  "low-storage": { conversion: "ineligible", playback: "ineligible" },
  "interruption-restart": ELIGIBLE,
};

const records = [];
for (const input of inputs) {
  for (const mode of Object.keys(MODE_OVERRIDES)) {
    records.push(
      buildRecord({
        id: `${input.id}-${mode}`,
        input,
        provider: control,
        mode,
        overrides: MODE_OVERRIDES[mode],
        expected: MODE_EXPECTED[mode],
      }),
    );
  }
}

const baseInput = inputById.get(`${durations[0]}s-${sampleRates[0]}hz-wav`) ?? inputs[0];
const longInput = inputById.get(`180s-${sampleRates[0]}hz-wav`) ?? baseInput;

function scenario(
  id,
  { input = baseInput, overrides = {}, provider = control, patch = null, expected = ELIGIBLE } = {},
) {
  const record = buildRecord({ id, input, provider, overrides, mode: "contract", expected });
  if (patch) patch(record);
  records.push(record);
  return record;
}

const CONVERSION_ONLY_FAIL = { conversion: "ineligible", playback: "eligible" };
const BOTH_UNQUALIFIED = { conversion: "unqualified", playback: "unqualified" };
const CONVERSION_UNQUALIFIED = { conversion: "unqualified", playback: "eligible" };

const modelBoundary = [
  { role: "drums", bytes: 48 * MIB, firstResult: true },
  { role: "adtof", bytes: 2 * MIB, firstResult: true },
];

scenario("contract-model-boundary", { overrides: { models: modelBoundary } });
scenario("contract-model-over", {
  overrides: {
    models: [
      { role: "drums", bytes: 48 * MIB, firstResult: true },
      { role: "adtof", bytes: 2 * MIB + 1, firstResult: true },
    ],
  },
  expected: CONVERSION_ONLY_FAIL,
});
scenario("contract-wasm-boundary-desktop", { overrides: { wasmHighWaterBytes: 1024 * MIB } });
scenario("contract-wasm-over-desktop", {
  overrides: { wasmHighWaterBytes: 1024 * MIB + 1 },
  expected: CONVERSION_ONLY_FAIL,
});
scenario("contract-wasm-boundary-mobile", {
  overrides: { wasmHighWaterBytes: 512 * MIB },
  patch: (record) => {
    record.deviceClass = "mobile";
  },
});
scenario("contract-wasm-over-mobile", {
  overrides: { wasmHighWaterBytes: 512 * MIB + 1 },
  patch: (record) => {
    record.deviceClass = "mobile";
  },
  expected: CONVERSION_ONLY_FAIL,
});
scenario("contract-separation-boundary", { overrides: { separationMs: 15_000 } });
scenario("contract-separation-over", {
  overrides: { separationMs: 15_001 },
  expected: CONVERSION_ONLY_FAIL,
});
scenario("contract-separation-at-180-limit-total-over", {
  input: longInput,
  overrides: { separationMs: 90_000 },
  expected: CONVERSION_ONLY_FAIL,
});
scenario("contract-total-boundary-pass", { input: longInput, overrides: { totalMs: 89_999 } });
scenario("contract-total-boundary-fail", {
  input: longInput,
  overrides: { totalMs: 90_000 },
  expected: CONVERSION_ONLY_FAIL,
});
scenario("contract-crash", {
  overrides: { status: "crashed" },
  expected: { conversion: "ineligible", playback: "ineligible" },
});
scenario("contract-broken-output", {
  overrides: { output: { valid: false, playable: false } },
  expected: { conversion: "ineligible", playback: "ineligible" },
});
scenario("contract-monotonic-retention", {
  overrides: { repeatRetainedBytes: [100 * MIB, 120 * MIB, 140 * MIB] },
  expected: { conversion: "ineligible", playback: "ineligible" },
});
scenario("contract-missing-run", {
  overrides: { status: "missing", output: null, playback: null, repeatRetainedBytes: [] },
  expected: BOTH_UNQUALIFIED,
});
scenario("contract-unknown-counter", {
  overrides: { counters: { frames: null, chunks: 3 } },
  expected: CONVERSION_UNQUALIFIED,
});
scenario("contract-unknown-wasm", {
  patch: (record) => {
    record.memory.wasmHighWaterBytes = null;
  },
  expected: CONVERSION_UNQUALIFIED,
});
scenario("contract-total-process-peak", {
  overrides: { wasmHighWaterBytes: 300 * MIB, totalProcessPeakBytes: 2 * 1024 * MIB },
});
scenario("contract-playback-device-loss", {
  overrides: { playback: { deviceLoss: true } },
  expected: { conversion: "eligible", playback: "ineligible" },
});
scenario("contract-playback-missing", {
  overrides: { playback: null },
  expected: { conversion: "eligible", playback: "unqualified" },
});
scenario("contract-cancel-retry", { overrides: { recoveredFrom: ["cancelled"] } });
scenario("contract-interruption-restart", {
  overrides: { recoveredFrom: ["interrupted"] },
});
scenario("contract-low-storage", {
  overrides: {
    status: "rejected",
    rejection: "low-storage",
    output: null,
    playback: null,
    repeatRetainedBytes: [],
  },
  expected: { conversion: "ineligible", playback: "ineligible" },
});

const PROBE_EXPECTED = {
  "wasm-control": ELIGIBLE,
  "webgpu-parity-pass": ELIGIBLE,
  "webgpu-unsupported-operator": ELIGIBLE,
  "webgpu-device-loss": ELIGIBLE,
  "webgpu-unbounded-retry": CONVERSION_ONLY_FAIL,
  "webgpu-parity-fail": CONVERSION_ONLY_FAIL,
};
for (const probe of probes) {
  scenario(`provider-${probe.id}`, {
    provider: probe,
    expected: PROBE_EXPECTED[probe.id] ?? BOTH_UNQUALIFIED,
  });
}

const report = {
  schema: SCHEMA,
  evidenceClass: "offline-contract (synthetic worker instrumentation; not device evidence)",
  environment: {
    os: `${process.platform} ${process.arch}`,
    runtime: `node ${process.version}`,
    browser: "none - offline contract",
    build: "working tree",
    provider: "synthetic (WASM control and WebGPU probe fixtures)",
    modelSha256: { drums: null, adtof: null },
    modelNote: "No model was loaded; weights are not part of this contract run.",
  },
  limits: {
    firstResultModelBytes: 50 * MIB,
    wasmBytesDesktop: 1024 * MIB,
    wasmBytesMobile: 512 * MIB,
    separationSecondsPerMinute: 30,
    total180SecondsExclusive: 90,
  },
  inputs: inputs.map((input) => ({
    id: input.id,
    durationSeconds: input.durationSeconds,
    sampleRate: input.sampleRate,
    format: input.format,
    channels: input.channels,
    generated: Boolean(input.generated),
    bytes: input.bytes,
    sha256: input.sha256,
  })),
  workloads: records,
};

const text = `${JSON.stringify(report, null, 2)}\n`;
if (jsonOut) {
  mkdirSync(dirname(resolve(jsonOut)), { recursive: true });
  writeFileSync(jsonOut, text);
  console.log(`wrote ${jsonOut} (${records.length} workloads, ${inputs.length} inputs)`);
} else {
  process.stdout.write(text);
}

if (!skipInputs && !keepInputs) removeInputs(generated);
