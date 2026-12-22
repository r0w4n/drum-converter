// Deterministic offline worker for the DC13 contract.
//
// It reuses the production worker instrumentation (the stage/counter recorder
// from resource-report.js and the allocation ledger from pipeline-memory.js)
// but runs no ONNX session and reads no model. Its reports exercise the shape
// and rules a real worker report must satisfy; they are labelled synthetic and
// are not device evidence.

import { createResourceRecorder } from "../../demo/drum-converter-browser/src/resource-report.js";
import { createBufferLedger } from "../../demo/drum-converter-browser/src/pipeline-memory.js";

const MIB = 1024 * 1024;

function deterministicClock(stepMs = 1) {
  let time = 0;
  return {
    now: () => time,
    advance(ms = stepMs) {
      time += ms;
      return time;
    },
  };
}

/**
 * Run one synthetic workload through the worker instrumentation.
 *
 * @param {object} options
 * @param {{durationSeconds:number,sampleRate:number,format:string,channels?:number}} options.input
 * @param {object} [options.provider] one provider probe fixture
 * @param {object} [options.overrides] measured fields to replace
 */
export function runInstrumentedWorker({ input, provider, overrides = {} }) {
  const clock = deterministicClock();
  const recorder = createResourceRecorder({ now: clock.now, clock: "worker" });
  const ledger = createBufferLedger();
  const durationSeconds = input.durationSeconds;
  const sampleRate = input.sampleRate;
  const nSamples = Math.round(durationSeconds * sampleRate);
  const chunks = Math.max(1, Math.ceil(durationSeconds / 10));

  // Decode and separation stages: durations are deterministic, not a model run.
  const decodeMs = Math.max(1, Math.round(durationSeconds * 2));
  clock.advance(decodeMs);
  recorder.mark("decode");

  const separationMs = overrides.separationMs ?? Math.round((durationSeconds / 60) * 20_000);
  for (let chunk = 0; chunk < chunks; chunk++) {
    const id = ledger.acquire("separation-chunk", 8 * MIB);
    ledger.release(id);
    recorder.count("chunks", 1);
  }
  clock.advance(separationMs);
  recorder.mark("separation");

  const transcriptionMs = Math.max(1, Math.round(durationSeconds * 8));
  clock.advance(transcriptionMs);
  recorder.mark("transcription");

  const exportMs = Math.max(1, Math.round(durationSeconds * 3));
  clock.advance(exportMs);
  recorder.mark("export");
  const totalMs = overrides.totalMs ?? decodeMs + separationMs + transcriptionMs + exportMs;

  const modelBytes = overrides.modelBytes ?? 40 * MIB;
  recorder.model({
    role: "drums",
    bytes: modelBytes,
    transferMs: 12,
    verifyMs: 2,
    createMs: 40,
    cold: true,
  });
  recorder.model({
    role: "adtof",
    bytes: 2 * MIB,
    transferMs: 3,
    verifyMs: 1,
    createMs: 9,
    cold: true,
  });
  // Only the separation model is required for the first usable result here.
  recorder.set("firstResultModelCount", 1);

  const wasmHighWaterBytes = overrides.wasmHighWaterBytes ?? 300 * MIB;
  recorder.setMemory({
    wasmHighWaterBytes,
    jsHeapBytes: overrides.jsHeapBytes ?? 64 * MIB,
    gpuBytes: provider?.used === "webgpu" ? 80 * MIB : null,
    wasmMemoryCount: 2,
  });
  recorder.set("outputWavBytes", 44 + nSamples * 2);
  recorder.set("inputSamples", nSamples);
  recorder.timing("total", totalMs);

  const snapshot = recorder.snapshot();
  return {
    input: { ...input, nSamples },
    provider: provider ? { ...provider } : null,
    timings: {
      separationMs,
      transcriptionMs,
      exportMs,
      totalMs,
    },
    models: [
      { role: "drums", bytes: modelBytes, firstResult: true, cold: true },
      { role: "adtof", bytes: 2 * MIB, firstResult: false, cold: true },
    ],
    memory: {
      ...snapshot.memory,
      totalProcessPeakBytes: overrides.totalProcessPeakBytes ?? 420 * MIB,
    },
    counters: {
      frames: overrides.frames ?? nSamples,
      chunks: overrides.chunks ?? chunks,
    },
    instrumentation: {
      elapsedMs: snapshot.elapsedMs,
      timings: snapshot.timings,
      counters: snapshot.counters,
      ledger: ledger.snapshot(),
      unobservable: snapshot.unobservable,
    },
    repeatRetainedBytes: overrides.repeatRetainedBytes ?? [320 * MIB, 296 * MIB, 288 * MIB],
    outputFrames: overrides.frames ?? nSamples,
  };
}

/** A worker-shaped record with defaults that a real run could produce. */
export function buildRecord({
  id,
  input,
  provider,
  overrides = {},
  mode = "cold",
  deviceClass = "desktop",
  expected = null,
}) {
  const run = runInstrumentedWorker({ input, provider, overrides });
  const repeats = run.repeatRetainedBytes.map((retainedBytesAfterRun, index) => ({
    runIndex: index,
    retainedBytesAfterRun,
    sessionReleased: overrides.sessionReleasedAtIndex?.[index] ?? true,
  }));

  const record = {
    id,
    mode,
    deviceClass,
    expected,
    durationSeconds: input.durationSeconds,
    sampleRate: input.sampleRate,
    format: input.format,
    status: overrides.status ?? "completed",
    recoveredFrom: overrides.recoveredFrom ?? [],
    rejection: overrides.rejection ?? null,
    provider: run.provider,
    models: overrides.models ?? run.models,
    memory: run.memory,
    timings: run.timings,
    counters: overrides.counters ?? run.counters,
    output:
      overrides.output === null
        ? null
        : {
            valid: true,
            playable: true,
            frames: run.outputFrames,
            bytes: 44 + run.outputFrames * 2,
            sha256: overrides.outputSha256 ?? null,
            ...(overrides.output ?? {}),
          },
    repeats,
    playback:
      overrides.playback === null
        ? null
        : {
            attempted: true,
            started: true,
            completed: true,
            deviceLoss: false,
            decodeErrors: 0,
            decodedFrames: run.outputFrames,
            ...(overrides.playback ?? {}),
          },
  };
  return record;
}
