import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { readAudioMetadata } from "../../../demo/drum-converter-browser/src/resource-report.js";
import {
  buildInputMatrix,
  buildWorkloadMatrix,
  writeInputFixture,
} from "../matrix.mjs";
import {
  DECISION,
  checkTotalFor180,
  conversionDecision,
  playbackDecision,
  reportedMemory,
  validateReport,
  validateWorkload,
} from "../validate.mjs";
import { buildRecord } from "../worker.mjs";

const MIB = 1024 * 1024;
const INPUT = { durationSeconds: 180, sampleRate: 48000, format: "wav", channels: 1 };
const CONTROL = {
  id: "wasm-control",
  requested: "wasm",
  used: "wasm",
  attempts: 1,
  unsupportedOperators: [],
  parity: { compared: false, passed: null },
  deviceLoss: false,
  fallback: "none",
};

function record(overrides = {}, options = {}) {
  return buildRecord({
    id: options.id ?? "test-run",
    input: options.input ?? INPUT,
    provider: options.provider ?? CONTROL,
    overrides,
    deviceClass: options.deviceClass ?? "desktop",
  });
}

function decision(overrides, options) {
  return conversionDecision(record(overrides, options));
}

function checkStatus(result, id) {
  return result.checks.find((entry) => entry.id === id)?.status;
}

test("input matrix covers 30/180/300 s at both rates in WAV and MP3", () => {
  const inputs = buildInputMatrix();
  assert.equal(inputs.length, 3 * 2 * 2);
  for (const duration of [30, 180, 300]) {
    for (const rate of [44100, 48000]) {
      for (const format of ["wav", "mp3"]) {
        assert.ok(inputs.some((input) =>
          input.durationSeconds === duration && input.sampleRate === rate && input.format === format,
        ));
      }
    }
  }
  const runs = buildWorkloadMatrix();
  assert.equal(runs.length, inputs.length * 7);
  for (const mode of [
    "cold", "warm", "repeated-warm", "back-to-back",
    "cancel-retry", "low-storage", "interruption-restart",
  ]) {
    assert.ok(runs.some((run) => run.mode === mode), `missing run shape ${mode}`);
  }
});

test("generated inputs are deterministic, sized and readable by the production metadata reader", () => {
  const dir = mkdtempSync(join(process.env.RUNNER_TEMP || tmpdir(), "dc13-"));
  try {
    const wavPath = join(dir, "input.wav");
    const first = writeInputFixture({
      path: wavPath, durationSeconds: 1, sampleRate: 44100, format: "wav",
    });
    const second = writeInputFixture({
      path: wavPath, durationSeconds: 1, sampleRate: 44100, format: "wav",
    });
    assert.equal(first.sha256, second.sha256);
    assert.equal(first.bytes, second.bytes);
    const metadata = readAudioMetadata(new Uint8Array(readFileSync(wavPath)));
    assert.equal(metadata.format, "wav");
    assert.equal(metadata.sampleRate, 44100);
    assert.equal(metadata.durationSeconds, 1);
    assert.equal(metadata.channels, 1);

    const mp3Path = join(dir, "input.mp3");
    const mp3 = writeInputFixture({
      path: mp3Path, durationSeconds: 2, sampleRate: 48000, format: "mp3",
    });
    const sniff = readAudioMetadata(readFileSync(mp3Path));
    assert.equal(sniff.format, "mp3");
    assert.equal(sniff.durationSeconds, null, "MP3 duration stays unobservable before decoding");
    assert.ok(mp3.bytes > 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("a complete desktop run is eligible for both conversion and playback", () => {
  const result = validateWorkload(record());
  assert.equal(result.conversion.decision, DECISION.ELIGIBLE);
  assert.equal(result.playback.decision, DECISION.ELIGIBLE);
});

test("a missing run is unqualified, never eligible", () => {
  const result = validateWorkload(null);
  assert.equal(result.conversion.decision, DECISION.UNQUALIFIED);
  assert.equal(result.playback.decision, DECISION.UNQUALIFIED);
  const missing = validateWorkload(record({ status: "missing", output: null, playback: null, repeatRetainedBytes: [] }));
  assert.equal(missing.conversion.decision, DECISION.UNQUALIFIED);
});

test("first-result model size is inclusive at 50 MiB", () => {
  const boundary = decision({
    models: [
      { role: "drums", bytes: 48 * MIB, firstResult: true },
      { role: "adtof", bytes: 2 * MIB, firstResult: true },
    ],
  });
  assert.equal(checkStatus(boundary, "first-result-models"), "pass");
  const over = decision({
    models: [
      { role: "drums", bytes: 48 * MIB, firstResult: true },
      { role: "adtof", bytes: 2 * MIB + 1, firstResult: true },
    ],
  });
  assert.equal(checkStatus(over, "first-result-models"), "fail");
  assert.equal(over.decision, DECISION.INELIGIBLE);
  const nonFirstResult = decision({
    models: [
      { role: "drums", bytes: 40 * MIB, firstResult: true },
      { role: "extra", bytes: 100 * MIB, firstResult: false },
    ],
  });
  assert.equal(checkStatus(nonFirstResult, "first-result-models"), "pass");
});

test("WASM budget is inclusive and separate for desktop and mobile", () => {
  assert.equal(checkStatus(decision({ wasmHighWaterBytes: 1024 * MIB }), "wasm-memory"), "pass");
  assert.equal(
    checkStatus(decision({ wasmHighWaterBytes: 1024 * MIB + 1 }), "wasm-memory"),
    "fail",
  );
  assert.equal(
    checkStatus(decision({ wasmHighWaterBytes: 512 * MIB }, { deviceClass: "mobile" }), "wasm-memory"),
    "pass",
  );
  assert.equal(
    checkStatus(decision({ wasmHighWaterBytes: 512 * MIB + 1 }, { deviceClass: "mobile" }), "wasm-memory"),
    "fail",
  );
  const noClass = record();
  delete noClass.deviceClass;
  assert.equal(checkStatus(conversionDecision(noClass), "wasm-memory"), "unknown");
});

test("total process peak is reported beside WASM bytes and never replaces them", () => {
  const run = record({ wasmHighWaterBytes: 300 * MIB, totalProcessPeakBytes: 2 * 1024 * MIB });
  const result = validateWorkload(run);
  assert.equal(result.conversion.decision, DECISION.ELIGIBLE);
  assert.equal(result.memory.wasmHighWaterBytes, 300 * MIB);
  assert.equal(result.memory.totalProcessPeakBytes, 2 * 1024 * MIB);
  assert.match(result.memory.note, /never substituted/);
  const memory = reportedMemory({ memory: { wasmBytes: 100, totalProcessPeakBytes: 900 } });
  assert.equal(memory.wasmHighWaterBytes, null);
  assert.equal(memory.wasmBytesAtCheckpoint, 100);
  assert.equal(memory.totalProcessPeakBytes, 900);
});

test("separation rate is inclusive at 30 s/min and the 180 s total is strict", () => {
  assert.equal(checkStatus(decision({ separationMs: 90_000 }), "separation-rate"), "pass");
  assert.equal(checkStatus(decision({ separationMs: 90_001 }), "separation-rate"), "fail");
  const total = (ms) =>
    checkTotalFor180({ durationSeconds: 180, timings: { totalMs: ms } });
  assert.equal(total(89_999).status, "pass");
  assert.equal(total(90_000).status, "fail");
  assert.equal(total(90_001).status, "fail");
  assert.equal(
    checkTotalFor180({ durationSeconds: 30, timings: { totalMs: 500_000 } }).status,
    "not-applicable",
  );
});

test("crashes, broken outputs and low-storage rejections are ineligible", () => {
  for (const [overrides, id] of [
    [{ status: "crashed" }, "crash"],
    [{ output: { valid: false, playable: false } }, "broken"],
    [{ status: "rejected", rejection: "low-storage", output: null, playback: null }, "storage"],
  ]) {
    const run = record(overrides, { id });
    assert.equal(conversionDecision(run).decision, DECISION.INELIGIBLE, id);
    assert.equal(playbackDecision(run).decision, DECISION.INELIGIBLE, id);
  }
});

test("monotonic retention is rejected while a decreasing sequence passes", () => {
  const monotonic = decision({ repeatRetainedBytes: [100 * MIB, 120 * MIB, 140 * MIB] });
  assert.equal(checkStatus(monotonic, "retention"), "fail");
  assert.equal(monotonic.decision, DECISION.INELIGIBLE);
  const flat = decision({ repeatRetainedBytes: [100 * MIB, 100 * MIB, 100 * MIB] });
  assert.equal(checkStatus(flat, "retention"), "pass");
  const released = record({ sessionReleasedAtIndex: [true, false, true] });
  assert.equal(checkStatus(conversionDecision(released), "retention"), "fail");
  const oneRun = record({ repeatRetainedBytes: [100 * MIB] });
  assert.equal(checkStatus(conversionDecision(oneRun), "retention"), "unknown");
  assert.equal(conversionDecision(oneRun).decision, DECISION.UNQUALIFIED);
});

test("unknown counters and unknown memory are unqualified, not passes", () => {
  const counters = decision({ counters: { frames: null, chunks: 3 } });
  assert.equal(checkStatus(counters, "counters"), "unknown");
  assert.equal(counters.decision, DECISION.UNQUALIFIED);
  const mismatch = decision({ counters: { frames: 1, chunks: 3 } });
  assert.equal(checkStatus(mismatch, "counters"), "fail");
  const unknownWasm = record();
  unknownWasm.memory.wasmHighWaterBytes = null;
  const wasm = conversionDecision(unknownWasm);
  assert.equal(checkStatus(wasm, "wasm-memory"), "unknown");
  assert.equal(wasm.decision, DECISION.UNQUALIFIED);
});

test("provider probes require bounded retries, parity and clean fallback", () => {
  const probe = (overrides) => decision({}, { provider: { ...CONTROL, ...overrides } });
  assert.equal(checkStatus(probe({}), "provider-use"), "pass");
  assert.equal(
    checkStatus(probe({ requested: "webgpu", used: "wasm", fallback: "clean", unsupportedOperators: ["LayerNormalization"] }), "provider-use"),
    "pass",
  );
  assert.equal(
    checkStatus(probe({ requested: "webgpu", used: "wasm", fallback: "clean", attempts: 5, deviceLoss: true }), "provider-use"),
    "fail",
  );
  assert.equal(
    checkStatus(probe({ requested: "webgpu", used: "webgpu", parity: { compared: true, passed: false } }), "provider-use"),
    "fail",
  );
  assert.equal(
    checkStatus(probe({ requested: "webgpu", used: "webgpu", parity: { compared: true, passed: true } }), "provider-use"),
    "pass",
  );
  assert.equal(
    checkStatus(probe({ requested: "webgpu", used: "webgpu", parity: null }), "provider-use"),
    "unknown",
  );
  assert.equal(
    checkStatus(probe({ requested: "webgpu", used: "wasm", fallback: "unclean" }), "provider-use"),
    "fail",
  );
});

test("conversion and playback decisions are independent", () => {
  const playbackLost = record({ playback: { deviceLoss: true } });
  assert.equal(conversionDecision(playbackLost).decision, DECISION.ELIGIBLE);
  assert.equal(playbackDecision(playbackLost).decision, DECISION.INELIGIBLE);

  const playbackMissing = record({ playback: null });
  assert.equal(conversionDecision(playbackMissing).decision, DECISION.ELIGIBLE);
  assert.equal(playbackDecision(playbackMissing).decision, DECISION.UNQUALIFIED);

  const decodeShort = record({ playback: { decodedFrames: 1 } });
  assert.equal(conversionDecision(decodeShort).decision, DECISION.ELIGIBLE);
  assert.equal(playbackDecision(decodeShort).decision, DECISION.INELIGIBLE);
});

test("a report summary counts each decision class", () => {
  const good = record({}, { id: "good" });
  const bad = record({ status: "crashed" }, { id: "bad" });
  const unqualified = record(
    { counters: { frames: null, chunks: 1 }, playback: null },
    { id: "unknown" },
  );
  const validation = validateReport({
    schema: "dc13-workload-report/v1",
    evidenceClass: "offline-contract",
    workloads: [good, bad, unqualified],
  });
  assert.equal(validation.workloads.length, 3);
  assert.equal(validation.summary.conversion.eligible, 1);
  assert.equal(validation.summary.conversion.ineligible, 1);
  assert.equal(validation.summary.conversion.unqualified, 1);
  assert.equal(validation.summary.playback.eligible, 1);
  assert.equal(validation.summary.playback.ineligible, 1);
  assert.equal(validation.summary.playback.unqualified, 1);
});
