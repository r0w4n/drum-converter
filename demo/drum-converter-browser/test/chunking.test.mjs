// Chunk planning, seam weights and 30 s chunked-vs-unchunked separation parity.
//
// The stub magnitude model is frame-local (magnitude * 0.5), so with a chunk
// overlap larger than one STFT window the stitched output must match the
// unchunked DSP to floating-point noise. The real Open-Unmix core has a
// bidirectional LSTM, so its chunked parity is approximate; that limitation is
// documented in the dated research record.

import assert from "node:assert/strict";
import test from "node:test";

import { overlapAdd, planChunks, processChunked, seamWeights } from "../src/chunking.js";
import { N_FFT, HOP } from "../src/separation.js";
import { parity, separate } from "../src/dsp.mjs";

const SAMPLE_RATE = 44100;
const CHANNELS = 2;

function sliceChannels(samples, channels, nSamples, start, end) {
  const length = end - start;
  const out = new Float64Array(channels * length);
  for (let c = 0; c < channels; c++) {
    out.set(samples.subarray(c * nSamples + start, c * nSamples + end), c * length);
  }
  return out;
}

function makeSignal(seconds) {
  const nSamples = Math.round(seconds * SAMPLE_RATE);
  const samples = new Float64Array(CHANNELS * nSamples);
  let state = 1234;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x80000000 - 1;
  };
  for (let c = 0; c < CHANNELS; c++) {
    for (let i = 0; i < nSamples; i++) {
      const t = i / SAMPLE_RATE;
      samples[c * nSamples + i] =
        0.2 * Math.sin(2 * Math.PI * 220 * t + c) +
        0.1 * Math.sin(2 * Math.PI * 1234.5 * t) +
        0.01 * random() +
        (i % 22050 < 200 ? 0.5 : 0);
    }
  }
  return { samples, nSamples };
}

const stubModel = async (_index, magnitude) => Float32Array.from(magnitude, (v) => v * 0.5);
const dspOptions = {
  targetNames: ["drums"],
  runModel: stubModel,
  niter: 0,
  residual: false,
  wienerWinLen: 300,
  nFft: N_FFT,
  hop: HOP,
};

test("planChunks covers the signal with bounded, overlapping chunks", () => {
  const ranges = planChunks(1000, { chunkSamples: 400, overlapSamples: 100 });
  assert.equal(ranges[0].start, 0);
  assert.equal(ranges.at(-1).end, 1000);
  for (let i = 0; i < ranges.length; i++) {
    assert.ok(ranges[i].end - ranges[i].start <= 400);
    if (i > 0) {
      assert.ok(ranges[i].start <= ranges[i - 1].end, "consecutive chunks overlap or touch");
      assert.ok(ranges[i - 1].end - ranges[i].start >= 100);
    }
    if (i > 0) assert.equal(ranges[i].start, ranges[i - 1].start + 300);
  }
  assert.deepEqual(planChunks(0, { chunkSamples: 10, overlapSamples: 2 }), []);
  assert.throws(() => planChunks(10, { chunkSamples: 10, overlapSamples: 10 }), /overlap/);
});

test("seam weights sum to one across every sample", () => {
  const ranges = planChunks(5000, { chunkSamples: 2000, overlapSamples: 500 });
  const weights = seamWeights(ranges, 5000, { fadePad: 100 });
  const sum = new Float64Array(5000);
  for (let i = 0; i < ranges.length; i++) {
    for (let p = ranges[i].start; p < ranges[i].end; p++) {
      sum[p] += weights[i][p - ranges[i].start];
    }
  }
  for (let p = 0; p < 5000; p++) assert.ok(Math.abs(sum[p] - 1) < 1e-12, `sample ${p}: ${sum[p]}`);
});

test("overlapAdd reconstructs a constant signal exactly", () => {
  const nSamples = 5000;
  const channels = 2;
  const ranges = planChunks(nSamples, { chunkSamples: 2000, overlapSamples: 500 });
  const chunks = ranges.map(({ start, end }) => {
    const samples = new Float64Array(channels * (end - start));
    samples.fill(0.25);
    return { start, end, samples };
  });
  const out = overlapAdd({ chunks, nSamples, channels, fadePad: 100 });
  for (const value of out) assert.ok(Math.abs(value - 0.25) < 1e-12);
});

test("chunked separation matches the unchunked 30 s DSP output", async () => {
  const { samples, nSamples } = makeSignal(30);
  const full = await separate({ samples, channels: CHANNELS, nSamples, ...dspOptions });

  const chunkSamples = 10 * SAMPLE_RATE;
  const overlapSamples = 2 * SAMPLE_RATE;
  const { samples: chunked, ranges } = await processChunked({
    nSamples,
    channels: CHANNELS,
    chunkSamples,
    overlapSamples,
    fadePad: N_FFT / 2,
    processChunk: (start, end) =>
      separate({
        samples: sliceChannels(samples, CHANNELS, nSamples, start, end),
        channels: CHANNELS,
        nSamples: end - start,
        ...dspOptions,
      }).then((result) => result.stems.drums),
  });

  assert.ok(ranges.length >= 4, `expected several chunks, got ${ranges.length}`);
  const drums = parity(chunked, full.stems.drums);
  const drumless = parity(
    Float64Array.from(chunked, (value, i) => samples[i] - value),
    Float64Array.from(full.stems.drums, (value, i) => samples[i] - value),
  );

  // Frame-local stub: the only difference is float summation order at seams.
  assert.ok(drums.si_sdr_db > 120, `drums SI-SDR ${drums.si_sdr_db} dB`);
  assert.ok(drums.max_abs_error < 1e-6, `drums max abs error ${drums.max_abs_error}`);
  assert.ok(drumless.si_sdr_db > 120, `drumless SI-SDR ${drumless.si_sdr_db} dB`);
  assert.ok(drumless.max_abs_error < 1e-6, `drumless max abs error ${drumless.max_abs_error}`);
});

test("chunked drumless output still encodes a structurally valid WAV", async () => {
  const { samples, nSamples } = makeSignal(3);
  const { samples: chunked } = await processChunked({
    nSamples,
    channels: CHANNELS,
    chunkSamples: SAMPLE_RATE,
    overlapSamples: SAMPLE_RATE / 4,
    fadePad: N_FFT / 2,
    processChunk: (start, end) =>
      separate({
        samples: sliceChannels(samples, CHANNELS, nSamples, start, end),
        channels: CHANNELS,
        nSamples: end - start,
        ...dspOptions,
      }).then((result) => result.stems.drums),
  });
  const drumless = Float64Array.from(chunked, (value, i) => samples[i] - value);
  const left = Float32Array.from(drumless.subarray(0, nSamples));
  const right = Float32Array.from(drumless.subarray(nSamples));
  const { encodeWav } = await import("../src/wav.js");
  const encoded = encodeWav([left, right], SAMPLE_RATE);
  const dataBytes = nSamples * 2 * 2;
  assert.equal(String.fromCharCode(...encoded.subarray(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...encoded.subarray(8, 12)), "WAVE");
  assert.equal(encoded.length, 44 + dataBytes);
  const view = new DataView(encoded.buffer);
  assert.equal(view.getUint32(4, true), 36 + dataBytes);
  assert.equal(view.getUint32(40, true), dataBytes);
});
