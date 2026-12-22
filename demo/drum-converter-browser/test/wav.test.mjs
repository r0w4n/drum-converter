// Structural validation of the WAV encoder with an independent parser.

import assert from "node:assert/strict";
import test from "node:test";

import { encodeWav, encodeWavChannelMajor } from "../src/wav.js";

function ascii(bytes, offset, length) {
  return String.fromCharCode(...bytes.slice(offset, offset + length));
}

function parseWav(bytes) {
  assert.equal(ascii(bytes, 0, 4), "RIFF");
  const riffSize = bytes[4] | (bytes[5] << 8) | (bytes[6] << 16) | (bytes[7] << 24);
  assert.equal(ascii(bytes, 8, 4), "WAVE");
  assert.equal(ascii(bytes, 12, 4), "fmt ");
  const fmtSize = bytes[16] | (bytes[17] << 8) | (bytes[18] << 16) | (bytes[19] << 24);
  assert.equal(fmtSize, 16);
  const format = bytes[20] | (bytes[21] << 8);
  const channels = bytes[22] | (bytes[23] << 8);
  const sampleRate =
    bytes[24] | (bytes[25] << 8) | (bytes[26] << 16) | (bytes[27] << 24);
  const byteRate = bytes[28] | (bytes[29] << 8) | (bytes[30] << 16) | (bytes[31] << 24);
  const blockAlign = bytes[32] | (bytes[33] << 8);
  const bits = bytes[34] | (bytes[35] << 8);
  assert.equal(ascii(bytes, 36, 4), "data");
  const dataSize = bytes[40] | (bytes[41] << 8) | (bytes[42] << 16) | (bytes[43] << 24);
  assert.equal(riffSize, 36 + dataSize);
  assert.equal(bytes.length, 44 + dataSize);
  assert.equal(byteRate, sampleRate * blockAlign);
  assert.equal(blockAlign, channels * (bits / 8));

  const samples = [];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let offset = 44; offset < bytes.length; offset += 2) {
    samples.push(view.getInt16(offset, true));
  }
  return { format, channels, sampleRate, bits, dataSize, samples };
}

test("encodes a stereo 16-bit PCM WAV with interleaved samples", () => {
  const left = Float32Array.from([0, 0.5, -0.5]);
  const right = Float32Array.from([1, -1, 0.25]);
  const parsed = parseWav(encodeWav([left, right], 44100));

  assert.equal(parsed.format, 1, "PCM");
  assert.equal(parsed.channels, 2);
  assert.equal(parsed.sampleRate, 44100);
  assert.equal(parsed.bits, 16);
  assert.equal(parsed.dataSize, 3 * 2 * 2);
  assert.deepEqual(parsed.samples, [0, 32767, 16384, -32767, -16383, 8192]);
});

test("clamps out-of-range samples and encodes mono", () => {
  const parsed = parseWav(encodeWav([Float64Array.from([2, -2, 0.1])], 48000));
  assert.equal(parsed.channels, 1);
  assert.equal(parsed.sampleRate, 48000);
  assert.deepEqual(parsed.samples, [32767, -32767, 3277]);
});

test("rejects mismatched channel lengths", () => {
  assert.throws(
    () => encodeWav([Float32Array.from([0, 1]), Float32Array.from([0])], 44100),
    /same length/,
  );
  assert.throws(() => encodeWav([], 44100), /at least one channel/);
});

test("channel-major encoding matches the channel-array encoder byte for byte", () => {
  const nSamples = 257;
  const left = Float32Array.from({ length: nSamples }, (_, i) => Math.sin(i / 7));
  const right = Float32Array.from({ length: nSamples }, (_, i) => Math.cos(i / 11));
  const expected = encodeWav([left, right], 44100);

  const interleaved = new Float64Array(2 * nSamples);
  interleaved.set(left, 0);
  interleaved.set(right, nSamples);
  const actual = encodeWavChannelMajor({
    samples: interleaved,
    channels: 2,
    nSamples,
    sampleRate: 44100,
  });
  assert.deepEqual(actual, expected);
});

test("channel-major encoding subtracts a stem without a difference buffer", () => {
  const nSamples = 128;
  const mixture = Float64Array.from({ length: 2 * nSamples }, (_, i) => (i % 17) / 20 - 0.4);
  const drums = Float64Array.from({ length: 2 * nSamples }, (_, i) => (i % 13) / 40 - 0.1);
  const backing = Float64Array.from(mixture, (value, i) => value - drums[i]);

  const direct = encodeWavChannelMajor({
    samples: mixture,
    channels: 2,
    nSamples,
    sampleRate: 48000,
    subtract: drums,
  });
  const expected = encodeWav([backing.subarray(0, nSamples), backing.subarray(nSamples)], 48000);
  assert.deepEqual(direct, expected);

  // Block size only changes the loop boundary, never the bytes.
  for (const blockFrames of [1, 7, 4096]) {
    assert.deepEqual(
      encodeWavChannelMajor({
        samples: mixture,
        channels: 2,
        nSamples,
        sampleRate: 48000,
        subtract: drums,
        blockFrames,
      }),
      expected,
    );
  }
});

test("channel-major encoding reports exactly one output allocation", () => {
  const allocations = [];
  const nSamples = 1000;
  const bytes = encodeWavChannelMajor({
    samples: new Float64Array(2 * nSamples),
    channels: 2,
    nSamples,
    sampleRate: 44100,
    blockFrames: 64,
    onAllocate: (entry) => allocations.push(entry),
  });
  assert.deepEqual(allocations, [{ label: "wav-output", bytes: bytes.byteLength }]);
  assert.equal(bytes.byteLength, 44 + nSamples * 2 * 2);
});

test("channel-major encoding validates its shape", () => {
  const samples = new Float64Array(10);
  assert.throws(
    () => encodeWavChannelMajor({ samples, channels: 2, nSamples: 3, sampleRate: 44100 }),
    /channel-major/,
  );
  assert.throws(
    () =>
      encodeWavChannelMajor({
        samples,
        channels: 1,
        nSamples: 10,
        sampleRate: 44100,
        subtract: new Float64Array(4),
      }),
    /same channel-major shape/,
  );
  assert.throws(
    () => encodeWavChannelMajor({ samples, channels: 1, nSamples: 10, sampleRate: 44100, blockFrames: 0 }),
    /blockFrames/,
  );
});
