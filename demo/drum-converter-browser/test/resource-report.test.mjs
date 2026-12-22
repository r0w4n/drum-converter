// Resource measurement and safe rejection: exact WAV metadata, size estimates,
// storage checks that keep "unobservable" separate from zero, the stage
// recorder, and report redaction (no audio, filenames or personal paths).
//
// Synthetic headers only; no browser, model or network is needed.

import assert from "node:assert/strict";
import test from "node:test";

import {
  RESOURCE_LIMITS,
  ResourceError,
  UNOBSERVABLE,
  assessResources,
  checkStorage,
  createResourceRecorder,
  estimateDecodedBytes,
  estimateDrumlessWavBytes,
  estimatePeakWorkingBytes,
  formatBytes,
  formatResourceReport,
  observableCounter,
  readAudioMetadata,
  redactReport,
  redactToken,
  sniffAudioFormat,
} from "../src/resource-report.js";
import { encodeWav } from "../src/wav.js";

const SAMPLE_RATE = 44100;

function wav({ frames = 4410, channels = 2, sampleRate = SAMPLE_RATE, bits = 16 } = {}) {
  if (bits !== 16) throw new Error("fixture helper only writes 16-bit PCM");
  const data = Array.from({ length: channels }, () => new Float32Array(frames));
  return encodeWav(data, sampleRate);
}

test("observableCounter keeps a measured zero and reports unmeasured values as null", () => {
  assert.equal(observableCounter(0), 0);
  assert.equal(observableCounter(12), 12);
  assert.equal(observableCounter(UNOBSERVABLE), UNOBSERVABLE);
  assert.equal(observableCounter(undefined), UNOBSERVABLE);
  assert.equal(observableCounter(Number.NaN), UNOBSERVABLE);
  assert.equal(observableCounter(-1), UNOBSERVABLE);
  assert.equal(formatBytes(0), "0 B");
  assert.equal(formatBytes(UNOBSERVABLE), "not observable");
  assert.equal(formatBytes(1048576), "1.0 MiB");
});

test("size estimates are exact for the known shapes and reject nonsense", () => {
  assert.equal(
    estimateDecodedBytes({ sampleRate: 44100, channels: 2, seconds: 1 }),
    44100 * 2 * 8,
  );
  assert.equal(estimateDrumlessWavBytes({ nSamples: 44100, channels: 2 }), 44 + 44100 * 4);
  assert.equal(estimatePeakWorkingBytes({ nSamples: 10, channels: 2, copies: 3 }), 480);
  assert.equal(estimateDrumlessWavBytes({ nSamples: 0, channels: 2 }), 44);
  assert.throws(() => estimateDecodedBytes({ sampleRate: 0, seconds: 1 }), RangeError);
  assert.throws(() => estimateDrumlessWavBytes({ nSamples: -1 }), RangeError);
});

test("reads exact WAV metadata before allocating samples", () => {
  const bytes = wav({ frames: 4410, channels: 2 });
  assert.equal(sniffAudioFormat(bytes), "wav");
  const meta = readAudioMetadata(bytes);
  assert.equal(meta.format, "wav");
  assert.equal(meta.supported, true);
  assert.equal(meta.channels, 2);
  assert.equal(meta.sampleRate, SAMPLE_RATE);
  assert.equal(meta.nSamples, 4410);
  assert.equal(meta.durationSeconds, 0.1);
  assert.equal(meta.decodedBytes, 44100 * 0.1 * 2 * 8);
  assert.equal(meta.outputBytes, 44 + 4410 * 4);
  assert.deepEqual(meta.warnings, []);
});

test("mono is estimated as the stereo pipeline shape", () => {
  const meta = readAudioMetadata(wav({ frames: 2205, channels: 1 }));
  assert.equal(meta.channels, 1);
  assert.equal(meta.pipelineChannels, 1);
  assert.equal(meta.nSamples, 2205);
});

test("rejects a corrupt or truncated WAV header instead of trusting it", () => {
  assert.throws(
    () => readAudioMetadata(new Uint8Array([82, 73, 70, 70, 0, 0, 0, 0, 87, 65, 86, 69])),
    (error) => error instanceof ResourceError && error.code === "corrupt-header",
  );

  const truncated = wav({ frames: 100 }).subarray(0, 30);
  assert.throws(
    () => readAudioMetadata(truncated),
    (error) => error instanceof ResourceError && error.code === "corrupt-header",
  );

  // A data chunk that claims more bytes than the file has.
  const bytes = wav({ frames: 100 });
  const view = new DataView(bytes.buffer);
  view.setUint32(40, 10_000_000, true);
  assert.throws(
    () => readAudioMetadata(bytes),
    (error) => error instanceof ResourceError && error.code === "corrupt-header",
  );
});

test("an unknown data size is reported as unobservable, not guessed", () => {
  const bytes = wav({ frames: 100 });
  new DataView(bytes.buffer).setUint32(40, 0xffffffff, true);
  // The declared data chunk then exceeds the file, which is a corrupt header.
  assert.throws(
    () => readAudioMetadata(bytes),
    (error) => error instanceof ResourceError && error.code === "corrupt-header",
  );

  const empty = wav({ frames: 0 });
  const meta = readAudioMetadata(empty);
  assert.equal(meta.nSamples, 0);
  assert.equal(meta.durationSeconds, 0);
  assert.equal(meta.outputBytes, 44);
});

test("an unsupported WAV codec is rejected with an actionable code", () => {
  const bytes = wav({ frames: 100 });
  new DataView(bytes.buffer).setUint16(20, 6, true); // A-law
  assert.throws(
    () => readAudioMetadata(bytes),
    (error) => error instanceof ResourceError && error.code === "unsupported-codec",
  );
});

test("compressed containers report an unknown duration before decoding", () => {
  for (const [magic, format] of [
    [new Uint8Array([0x49, 0x44, 0x33, 0, 0, 0]), "mp3"],
    [new Uint8Array([0x66, 0x4c, 0x61, 0x43, 0, 0]), "flac"],
    [new Uint8Array([0x4f, 0x67, 0x67, 0x53, 0, 0]), "ogg"],
    [new Uint8Array([0, 0, 0, 0x20, 0x66, 0x74, 0x79, 0x70, 0, 0, 0, 0]), "m4a"],
  ]) {
    const meta = readAudioMetadata(magic);
    assert.equal(meta.format, format);
    assert.equal(meta.durationSeconds, UNOBSERVABLE);
    assert.equal(meta.decodedBytes, UNOBSERVABLE);
    assert.ok(meta.warnings.some((warning) => /unknown/.test(warning)));
  }
  const unknown = readAudioMetadata(new Uint8Array([1, 2, 3, 4]));
  assert.equal(unknown.format, "unknown");
  assert.equal(unknown.supported, false);
  assert.ok(unknown.warnings.some((warning) => /unrecognised/.test(warning)));
});

test("storage checks distinguish an unobservable quota from a measured zero", () => {
  const unobservable = checkStorage({ requiredBytes: 100, quotaBytes: null });
  assert.equal(unobservable.checked, false);
  assert.equal(unobservable.ok, true);
  assert.equal(unobservable.availableBytes, UNOBSERVABLE);
  assert.match(unobservable.message, /not observable/);

  const zero = checkStorage({ requiredBytes: 100, quotaBytes: 0, usageBytes: 0 });
  assert.equal(zero.checked, true);
  assert.equal(zero.ok, false);
  assert.equal(zero.availableBytes, 0);
  assert.equal(zero.shortfallBytes, 100);

  const enough = checkStorage({ requiredBytes: 100, quotaBytes: 1000, usageBytes: 800 });
  assert.equal(enough.ok, true);
  assert.equal(enough.availableBytes, 200);
  const plenty = checkStorage({ requiredBytes: 100, quotaBytes: 1000, usageBytes: 100 });
  assert.equal(plenty.ok, true);
  assert.equal(plenty.availableBytes, 900);
  assert.throws(() => checkStorage({ requiredBytes: null, quotaBytes: 10 }), RangeError);
});

test("assessResources rejects huge input, long audio and low storage with fallbacks", () => {
  const huge = assessResources({
    inputBytes: RESOURCE_LIMITS.maxInputBytes + 1,
    metadata: null,
  });
  assert.equal(huge.ok, false);
  assert.equal(huge.rejections[0].code, "huge-input");
  assert.match(huge.rejections[0].fallback, /excerpt|smaller/);

  const long = assessResources({
    inputBytes: 10,
    metadata: { durationSeconds: RESOURCE_LIMITS.maxDurationSeconds + 1, warnings: [] },
  });
  assert.equal(long.ok, false);
  assert.ok(long.rejections.some((entry) => /excerpt/.test(entry.fallback || "")));

  const low = assessResources({
    inputBytes: 10,
    metadata: { durationSeconds: 1, outputBytes: 1000, warnings: [] },
    storage: { quotaBytes: 100, usageBytes: 100 },
  });
  assert.equal(low.ok, false);
  assert.ok(low.rejections.some((entry) => entry.code === "low-storage"));
  assert.equal(low.storage.checked, true);
  assert.equal(low.storage.availableBytes, 0);

  const unknownStorage = assessResources({
    inputBytes: 10,
    metadata: { durationSeconds: 1, outputBytes: 1000, warnings: [] },
    storage: { quotaBytes: null },
  });
  assert.equal(unknownStorage.ok, true);
  assert.ok(unknownStorage.warnings.some((warning) => /not observable/.test(warning)));
});

test("a job that fits every limit is accepted", () => {
  const bytes = wav({ frames: 4410 });
  const meta = readAudioMetadata(bytes);
  const assessment = assessResources({
    inputBytes: bytes.length,
    metadata: meta,
    storage: { quotaBytes: 1024 * 1024 * 1024, usageBytes: 0 },
  });
  assert.equal(assessment.ok, true);
  assert.deepEqual(assessment.rejections, []);
  assert.equal(assessment.estimates.outputBytes, meta.outputBytes);
});

test("the recorder accumulates stages, keeps zero counters and lists unobservable memory", () => {
  let time = 1000;
  const recorder = createResourceRecorder({ now: () => time, clock: "worker" });
  time += 10;
  assert.equal(recorder.mark("decode"), 10);
  time += 5;
  recorder.mark("separation");
  recorder.count("chunks", 2);
  recorder.count("chunks", 1);
  recorder.set("lateMessages", 0);
  recorder.model({
    role: "drums",
    bytes: 1024,
    transferMs: 4,
    verifyMs: 1,
    createMs: 8,
    cold: true,
  });
  recorder.model({ role: "adtof", bytes: null, transferMs: null, createMs: null, warm: true });
  recorder.setMemory({ wasmHighWaterBytes: 2048, jsHeapBytes: null, gpuBytes: null });

  const report = recorder.snapshot();
  assert.equal(report.timings.decode, 10);
  assert.equal(report.timings.separation, 5);
  assert.equal(report.counters.chunks, 3);
  assert.equal(report.counters.lateMessages, 0, "a measured zero must survive");
  assert.equal(report.models[0].cold, true);
  assert.equal(report.models[1].warm, true);
  assert.equal(report.memory.wasmHighWaterBytes, 2048);
  assert.equal(report.memory.jsHeapBytes, UNOBSERVABLE);
  assert.ok(report.unobservable.includes("jsHeapBytes"));
  assert.ok(report.unobservable.includes("gpuBytes"));
  assert.ok(report.unobservable.includes("adtof.transferMs"));
  assert.ok(report.elapsedMs >= 15);
  assert.doesNotThrow(() => JSON.stringify(report));
});

test("a report never carries audio, filenames, paths or URLs", () => {
  const report = redactReport({
    timings: { separation: 12.5 },
    inputBytes: 100,
    note: "/home/alice/Music/secret song.wav",
    filename: "secret song.wav",
    url: "https://example.com/private",
    error: "failed reading /home/alice/Music/secret song.wav",
    samples: new Float32Array([0.1, 0.2]),
    nested: { path: "C:\\Users\\alice\\song.mp3", bytes: 4 },
    safe: "separation",
  });
  const text = JSON.stringify(report);
  assert.equal(report.timings.separation, 12.5);
  assert.equal(report.inputBytes, 100);
  assert.equal(report.safe, "separation");
  assert.doesNotMatch(text, /alice|secret|example\.com|song\.(wav|mp3)/i);
  assert.equal(report.samples, undefined);
  assert.equal(report.filename, undefined);
  assert.equal(report.url, undefined);
  assert.equal(report.error, undefined);
});

test("redactToken keeps numeric and enumerated facts and drops everything else", () => {
  assert.equal(redactToken("separation"), "separation");
  assert.equal(redactToken("cold-start"), "cold-start");
  assert.equal(redactToken("12.5"), "12.5");
  assert.equal(redactToken("song.wav"), "[redacted]");
  assert.equal(redactToken("/home/alice/song"), "[redacted]");
  assert.equal(redactToken("a message with spaces"), "[redacted]");
  assert.equal(redactToken(42), "[redacted]");
});

test("formatResourceReport prints measured values and marks the rest unobservable", () => {
  const text = formatResourceReport({
    timings: { separation: 12 },
    counters: { chunks: 3, late: 0 },
    models: [{ role: "drums", bytes: 1024, transferMs: 2, createMs: null }],
    memory: { wasmHighWaterBytes: 2048, jsHeapBytes: null },
    unobservable: ["jsHeapBytes"],
  });
  assert.match(text, /separation: 12\.0 ms/);
  assert.match(text, /count late: 0/);
  assert.match(text, /model drums/);
  assert.match(text, /jsHeapBytes: not observable/);
  assert.match(text, /unobservable: jsHeapBytes/);
});
