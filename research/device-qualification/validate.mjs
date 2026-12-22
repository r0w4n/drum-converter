// Convert an offline workload report into separate conversion and playback
// eligibility decisions.
//
// This module is DOM-free and dependency-free: it is the deterministic
// contract that a later device run (M4 MacBook Air Chromium/Safari, iPad Air 4
// Safari) must satisfy. It never treats a missing run, an unknown counter or a
// WASM byte count as a total-tab peak.
//
// Three outcomes are deliberately distinct:
//   eligible      every required check passed;
//   ineligible    at least one required check failed;
//   unqualified   nothing failed, but required evidence is missing or unknown.
// A missing device or counter is unqualified, never eligible.

import { LIMITS, wasmLimitFor } from "./limits.mjs";

export const SCHEMA = "dc13-workload-report/v1";
export const VALIDATION_SCHEMA = "dc13-qualification/v1";

export const STATUS = Object.freeze({
  PASS: "pass",
  FAIL: "fail",
  UNKNOWN: "unknown",
  NOT_APPLICABLE: "not-applicable",
});

export const DECISION = Object.freeze({
  ELIGIBLE: "eligible",
  INELIGIBLE: "ineligible",
  UNQUALIFIED: "unqualified",
});

function known(value) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

function check(id, status, detail = "") {
  return { id, status, detail };
}

function pass(id, detail) {
  return check(id, STATUS.PASS, detail);
}
function fail(id, detail) {
  return check(id, STATUS.FAIL, detail);
}
function unknown(id, detail) {
  return check(id, STATUS.UNKNOWN, detail);
}
function notApplicable(id, detail) {
  return check(id, STATUS.NOT_APPLICABLE, detail);
}

function decide(checks) {
  const failed = checks.filter((entry) => entry.status === STATUS.FAIL);
  const unknownChecks = checks.filter((entry) => entry.status === STATUS.UNKNOWN);
  if (failed.length > 0) {
    return {
      decision: DECISION.INELIGIBLE,
      eligible: false,
      checks,
      reasons: failed.map((entry) => `${entry.id}: ${entry.detail}`),
      unknown: unknownChecks.map((entry) => entry.id),
    };
  }
  if (unknownChecks.length > 0) {
    return {
      decision: DECISION.UNQUALIFIED,
      eligible: false,
      checks,
      reasons: unknownChecks.map((entry) => `${entry.id}: ${entry.detail}`),
      unknown: unknownChecks.map((entry) => entry.id),
    };
  }
  return { decision: DECISION.ELIGIBLE, eligible: true, checks, reasons: [], unknown: [] };
}

// ---------------------------------------------------------------------------
// Individual checks
// ---------------------------------------------------------------------------

export function checkRunStatus(record) {
  if (!record || !record.status) return unknown("run-status", "no run status recorded");
  if (record.status === "completed") return pass("run-status", "completed");
  if (record.status === "missing") return unknown("run-status", "run was not executed");
  if (record.status === "rejected" && record.rejection === "low-storage") {
    return fail("run-status", "rejected for low storage; no conversion output");
  }
  if (record.status === "cancelled") return fail("run-status", "run ended cancelled");
  if (record.status === "interrupted") return fail("run-status", "run ended interrupted");
  return fail("run-status", `run ended ${record.status}`);
}

export function checkOutput(record) {
  const output = record?.output;
  if (!output) return unknown("output", "no output recorded");
  if (output.valid === false) return fail("output", "output is broken or invalid");
  if (output.valid !== true) return unknown("output", "output validity is unknown");
  if (!known(output.frames) || output.frames <= 0) {
    return unknown("output", "output frame count is missing or zero");
  }
  return pass("output", `${output.frames} frames, ${output.bytes ?? "unknown"} bytes`);
}

export function checkFirstResultModels(record) {
  const models = record?.models;
  if (!Array.isArray(models) || models.length === 0) {
    return unknown("first-result-models", "no model measurements recorded");
  }
  const firstResult = models.filter((model) => model?.firstResult === true);
  if (firstResult.length === 0) {
    return unknown("first-result-models", "no model is marked as needed for the first result");
  }
  let total = 0;
  for (const model of firstResult) {
    if (!known(model.bytes)) {
      return unknown(
        "first-result-models",
        `model ${JSON.stringify(model.role ?? "unlabelled")} has no measured size`,
      );
    }
    total += model.bytes;
  }
  if (total > LIMITS.firstResultModelBytes) {
    return fail(
      "first-result-models",
      `${total} bytes exceeds ${LIMITS.firstResultModelBytes} bytes`,
    );
  }
  return pass(
    "first-result-models",
    `${total} bytes is within ${LIMITS.firstResultModelBytes} bytes`,
  );
}

export function checkWasmMemory(record) {
  const deviceClass = record?.deviceClass;
  const limit = wasmLimitFor(deviceClass);
  if (!limit) return unknown("wasm-memory", `no WASM limit for device class ${JSON.stringify(deviceClass)}`);
  const wasm = record?.memory?.wasmHighWaterBytes;
  if (!known(wasm)) return unknown("wasm-memory", "WASM high-water bytes were not measured");
  if (wasm > limit) return fail("wasm-memory", `${wasm} bytes exceeds ${limit} bytes (${deviceClass})`);
  return pass("wasm-memory", `${wasm} bytes is within ${limit} bytes (${deviceClass})`);
}

export function checkSeparationRate(record) {
  const duration = record?.durationSeconds;
  const separationMs = record?.timings?.separationMs;
  if (!known(duration) || duration <= 0) {
    return unknown("separation-rate", "input duration was not measured");
  }
  if (!known(separationMs)) {
    return unknown("separation-rate", "separation time was not measured");
  }
  const secondsPerMinute = separationMs / 1000 / (duration / 60);
  const limit = LIMITS.separationSecondsPerMinute;
  if (secondsPerMinute > limit) {
    return fail(
      "separation-rate",
      `${secondsPerMinute.toFixed(3)} s/min exceeds ${limit} s/min`,
    );
  }
  return pass("separation-rate", `${secondsPerMinute.toFixed(3)} s/min is within ${limit} s/min`);
}

export function checkTotalFor180(record) {
  if (record?.durationSeconds !== 180) {
    return notApplicable(
      "total-180",
      `the strict total-time gate is defined for a 180 s input, not ${record?.durationSeconds}`,
    );
  }
  const totalMs = record?.timings?.totalMs;
  if (!known(totalMs)) return unknown("total-180", "total conversion time was not measured");
  const seconds = totalMs / 1000;
  if (seconds >= LIMITS.total180SecondsExclusive) {
    return fail(
      "total-180",
      `${seconds.toFixed(3)} s is not strictly less than ${LIMITS.total180SecondsExclusive} s`,
    );
  }
  return pass("total-180", `${seconds.toFixed(3)} s is strictly less than ${LIMITS.total180SecondsExclusive} s`);
}

export function checkProvider(record) {
  const provider = record?.provider;
  if (!provider) return unknown("provider-use", "no provider information recorded");

  const attempts = provider.attempts;
  if (known(attempts) && attempts > LIMITS.maxProviderAttempts) {
    return fail(
      "provider-use",
      `${attempts} provider attempts exceeds the bounded ${LIMITS.maxProviderAttempts}`,
    );
  }
  if (!known(attempts)) return unknown("provider-use", "provider attempt count is unknown");

  const used = provider.used;
  if (used !== "wasm" && used !== "webgpu") {
    return unknown("provider-use", `provider ${JSON.stringify(used)} is not a recorded execution provider`);
  }

  if (used === "wasm") {
    const requested = provider.requested ?? "wasm";
    if (requested === "wasm") return pass("provider-use", "serial WASM control");
    if (provider.fallback === "unclean") {
      return fail("provider-use", "optional provider fell back uncleanly");
    }
    if (provider.fallback !== "clean") {
      return unknown("provider-use", "fallback cleanliness was not recorded");
    }
    if (provider.deviceLoss === true) {
      return pass("provider-use", "device loss fell back cleanly to WASM");
    }
    return pass("provider-use", `${requested} probe fell back cleanly to WASM`);
  }

  // WebGPU is only usable when parity, operator support and device health are
  // all recorded as good. Presence of an adapter is never enough.
  if (provider.deviceLoss === true) return fail("provider-use", "WebGPU device was lost");
  if (Array.isArray(provider.unsupportedOperators) && provider.unsupportedOperators.length > 0) {
    return fail(
      "provider-use",
      `WebGPU had unsupported operators: ${provider.unsupportedOperators.join(", ")}`,
    );
  }
  if (!provider.parity) return unknown("provider-use", "WebGPU parity was not recorded");
  if (provider.parity.passed === false) return fail("provider-use", "WebGPU parity failed");
  if (provider.parity.passed !== true) return unknown("provider-use", "WebGPU parity is unknown");
  return pass("provider-use", "WebGPU used with recorded parity");
}

/**
 * Repeated runs must not retain memory monotonically. A missing repeat set is
 * unknown, not a pass. Monotonic retention means every step is non-decreasing
 * and the last retained value is strictly larger than the first.
 */
export function checkRetention(record, id = "retention") {
  const repeats = record?.repeats;
  if (!Array.isArray(repeats) || repeats.length < 2) {
    return unknown(id, "fewer than two repeated runs; retention is not observable");
  }
  if (repeats.some((repeat) => repeat?.sessionReleased === false)) {
    return fail(id, "a run did not release its inference session");
  }
  const retained = [];
  for (const repeat of repeats) {
    if (!known(repeat?.retainedBytesAfterRun)) {
      return unknown(id, "a repeat has no measured retained bytes");
    }
    retained.push(repeat.retainedBytesAfterRun);
  }
  let nonDecreasing = true;
  for (let index = 1; index < retained.length; index++) {
    if (retained[index] < retained[index - 1]) nonDecreasing = false;
  }
  const grew = retained[retained.length - 1] > retained[0];
  if (nonDecreasing && grew) {
    return fail(id, `retained bytes grew monotonically ${retained.join(" -> ")}`);
  }
  return pass(id, `retained bytes did not grow monotonically: ${retained.join(" -> ")}`);
}

export function checkRequiredCounters(record, required = ["frames", "chunks"]) {
  const counters = record?.counters;
  if (!counters || typeof counters !== "object") {
    return unknown("counters", "no counters recorded");
  }
  const missing = required.filter((name) => !known(counters[name]));
  if (missing.length > 0) {
    return unknown("counters", `unknown counters: ${missing.join(", ")}`);
  }
  if (known(record.output?.frames) && counters.frames !== record.output.frames) {
    return fail(
      "counters",
      `counter frames ${counters.frames} does not match output frames ${record.output.frames}`,
    );
  }
  if (counters.chunks === 0) return fail("counters", "zero processed chunks with a non-empty output");
  return pass("counters", required.map((name) => `${name}=${counters[name]}`).join(", "));
}

export function checkPlaybackArtifact(record) {
  const output = record?.output;
  if (!output) return unknown("playback-artifact", "no output recorded");
  if (output.valid === false) return fail("playback-artifact", "output is broken or invalid");
  if (output.playable === false) return fail("playback-artifact", "output is not playable");
  if (output.valid !== true || output.playable !== true) {
    return unknown("playback-artifact", "output playability is unknown");
  }
  return pass("playback-artifact", "output is valid and playable");
}

export function checkPlaybackProbe(record) {
  const playback = record?.playback;
  if (!playback) return unknown("playback-probe", "no playback probe recorded");
  if (playback.attempted !== true) return unknown("playback-probe", "playback was not attempted");
  if (playback.started !== true) return fail("playback-probe", "playback did not start");
  if (playback.deviceLoss === true) return fail("playback-probe", "audio device was lost during playback");
  if (playback.completed !== true) return fail("playback-probe", "playback did not complete");
  if (known(playback.decodeErrors) && playback.decodeErrors > 0) {
    return fail("playback-probe", `${playback.decodeErrors} decode errors`);
  }
  if (!known(playback.decodeErrors)) {
    return unknown("playback-probe", "decode error count is unknown");
  }
  return pass("playback-probe", "playback completed without decode errors or device loss");
}

export function checkPlaybackDuration(record) {
  const frames = record?.output?.frames;
  const decoded = record?.playback?.decodedFrames;
  if (!known(frames) || !known(decoded)) {
    return unknown("playback-duration", "output or decoded frame count is unknown");
  }
  if (frames !== decoded) {
    return fail("playback-duration", `decoded ${decoded} frames but output has ${frames}`);
  }
  return pass("playback-duration", `${decoded} frames decoded`);
}

// ---------------------------------------------------------------------------
// Decisions
// ---------------------------------------------------------------------------

export function conversionDecision(record) {
  if (!record) {
    return decide([unknown("run-status", "no workload run for this class")]);
  }
  return decide([
    checkRunStatus(record),
    checkOutput(record),
    checkFirstResultModels(record),
    checkWasmMemory(record),
    checkSeparationRate(record),
    checkTotalFor180(record),
    checkProvider(record),
    checkRetention(record),
    checkRequiredCounters(record),
  ]);
}

export function playbackDecision(record) {
  if (!record) {
    return decide([unknown("playback-artifact", "no workload run for this class")]);
  }
  return decide([
    checkRunStatus(record),
    checkPlaybackArtifact(record),
    checkPlaybackProbe(record),
    checkPlaybackDuration(record),
    checkRetention(record, "playback-retention"),
  ]);
}

/**
 * Report the WASM high-water mark and any total process peak side by side.
 * They are different measurements: WASM bytes are never relabelled as the
 * total tab or process peak.
 */
export function reportedMemory(record) {
  const memory = record?.memory ?? {};
  return {
    wasmHighWaterBytes: known(memory.wasmHighWaterBytes) ? memory.wasmHighWaterBytes : null,
    wasmBytesAtCheckpoint: known(memory.wasmBytes) ? memory.wasmBytes : null,
    totalProcessPeakBytes: known(memory.totalProcessPeakBytes)
      ? memory.totalProcessPeakBytes
      : null,
    jsHeapBytes: known(memory.jsHeapBytes) ? memory.jsHeapBytes : null,
    gpuBytes: known(memory.gpuBytes) ? memory.gpuBytes : null,
    note:
      "WASM high-water bytes are compared with the WASM budget only; " +
      "total process peak is reported separately and is never substituted.",
  };
}

export function validateWorkload(record) {
  const conversion = conversionDecision(record);
  const playback = playbackDecision(record);
  const expected = record?.expected ?? null;
  const matchesExpectation = expected
    ? {
        conversion: expected.conversion === conversion.decision,
        playback: expected.playback === playback.decision,
        matches:
          expected.conversion === conversion.decision &&
          expected.playback === playback.decision,
      }
    : null;
  return {
    id: record?.id ?? null,
    deviceClass: record?.deviceClass ?? null,
    durationSeconds: record?.durationSeconds ?? null,
    sampleRate: record?.sampleRate ?? null,
    format: record?.format ?? null,
    conversion,
    playback,
    expected,
    matchesExpectation,
    memory: reportedMemory(record),
  };
}

export function validateReport(report) {
  if (!report || typeof report !== "object") throw new TypeError("report must be an object");
  const workloads = Array.isArray(report.workloads) ? report.workloads : [];
  const validated = workloads.map(validateWorkload);
  const summary = { conversion: {}, playback: {} };
  for (const decision of [DECISION.ELIGIBLE, DECISION.INELIGIBLE, DECISION.UNQUALIFIED]) {
    summary.conversion[decision] = validated.filter(
      (entry) => entry.conversion.decision === decision,
    ).length;
    summary.playback[decision] = validated.filter(
      (entry) => entry.playback.decision === decision,
    ).length;
  }
  return {
    schema: VALIDATION_SCHEMA,
    sourceSchema: report.schema ?? null,
    evidenceClass: report.evidenceClass ?? "unlabelled",
    environment: report.environment ?? {},
    summary: {
      ...summary,
      expectationMismatches: validated.filter(
        (entry) => entry.matchesExpectation && !entry.matchesExpectation.matches,
      ).length,
      expectationsChecked: validated.filter((entry) => entry.matchesExpectation).length,
    },
    workloads: validated,
  };
}

/** Exit code for the CLI: 1 if any class is ineligible, 0 otherwise. */
export function exitCodeFor(validation) {
  const anyIneligible = validation.workloads.some(
    (entry) =>
      entry.conversion.decision === DECISION.INELIGIBLE ||
      entry.playback.decision === DECISION.INELIGIBLE,
  );
  return anyIneligible ? 1 : 0;
}

/** Exit code when a fixture declares expectations: 1 if any declared outcome differs. */
export function expectationExitCodeFor(validation) {
  return validation.workloads.some(
    (entry) => entry.matchesExpectation && !entry.matchesExpectation.matches,
  )
    ? 1
    : 0;
}
