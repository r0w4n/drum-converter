// Deterministic buffer-lifetime and allocation-bound instrumentation at
// 30, 180 and 300 s.
//
// A cheap frame-local transform stands in for the separation model, so this
// test measures the chunk stitching and export path (exact sample count, tail,
// transients, stereo, seam accuracy, the existing SI-SDR parity gate) without
// spending minutes in the FFT/Wiener DSP. The 8 kHz instrumentation rate keeps
// the 300 s case small while the sample-count scaling is identical.

import assert from "node:assert/strict";
import test from "node:test";

import { processChunked } from "../src/chunking.js";
import { parity } from "../src/dsp.mjs";
import { createBufferLedger, encodeDrumlessWav } from "../src/pipeline-memory.js";

const RATE = 8000;
const CHANNELS = 2;
const DURATIONS = [30, 180, 300];
const CHUNK_SECONDS = 10;
const OVERLAP_SECONDS = 2;
const GAIN = 0.5;

function makeSignal(nSamples) {
  const samples = new Float64Array(CHANNELS * nSamples);
  let seed = 1234;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x100000000 - 0.5;
  };
  for (let c = 0; c < CHANNELS; c++) {
    for (let i = 0; i < nSamples; i++) {
      const transient = i % RATE === 0 ? (c === 0 ? 0.8 : -0.6) : 0;
      samples[c * nSamples + i] = 0.15 * (((i % 101) - 50) / 50) + transient + 1e-3 * random();
    }
  }
  // Distinct tail values prove the last chunk is pinned to the signal end.
  samples[nSamples - 1] = 0.123456;
  samples[2 * nSamples - 1] = -0.654321;
  return samples;
}

function sliceChannels(samples, nSamples, start, end) {
  const length = end - start;
  const out = new Float64Array(CHANNELS * length);
  for (let c = 0; c < CHANNELS; c++) {
    out.set(samples.subarray(c * nSamples + start, c * nSamples + end), c * length);
  }
  return out;
}

function maxAbsError(actual, expected) {
  let worst = 0;
  for (let i = 0; i < expected.length; i++) {
    worst = Math.max(worst, Math.abs(actual[i] - expected[i]));
  }
  return worst;
}

function parseWav(bytes, channels) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert.equal(String.fromCharCode(...bytes.subarray(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...bytes.subarray(8, 12)), "WAVE");
  const dataBytes = view.getUint32(40, true);
  assert.equal(bytes.length, 44 + dataBytes);
  const samples = new Int16Array(dataBytes / 2);
  for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(44 + i * 2, true);
  return {
    channels: view.getUint16(22, true),
    sampleRate: view.getUint32(24, true),
    dataBytes,
    frames: dataBytes / (channels * 2),
    samples,
  };
}

function toInt16(value) {
  const clamped = value > 1 ? 1 : value < -1 ? -1 : value;
  return Math.max(-32768, Math.min(32767, Math.round(clamped * 32767)));
}

function runExport(duration) {
  const nSamples = duration * RATE;
  const samples = makeSignal(nSamples);
  const reference = Float64Array.from(samples, (value) => value * GAIN);
  const ranges = [];
  const progress = [];

  return processChunked({
    nSamples,
    channels: CHANNELS,
    chunkSamples: CHUNK_SECONDS * RATE,
    overlapSamples: OVERLAP_SECONDS * RATE,
    processChunk: async (start, end) => {
      const slice = sliceChannels(samples, nSamples, start, end);
      return Float64Array.from(slice, (value) => value * GAIN);
    },
    onProgress: (done, total) => {
      progress.push([done, total]);
      ranges.push(done);
    },
  }).then(({ samples: stitched }) => {
    const ledger = createBufferLedger();
    ledger.acquire("mixture", samples.byteLength);
    ledger.acquire("drums", stitched.byteLength);
    let wavBytes = 0;
    let wavId = null;
    const wav = encodeDrumlessWav({
      mixture: samples,
      drums: stitched,
      channels: CHANNELS,
      nSamples,
      sampleRate: RATE,
      blockFrames: 512,
      onAllocate: (entry) => {
        wavBytes = entry.bytes;
        wavId = ledger.acquire(entry.label, entry.bytes);
      },
    });
    const peak = ledger.snapshot();
    ledger.release(wavId);
    const afterWav = ledger.snapshot();
    ledger.releaseAll();
    return {
      nSamples,
      samples,
      reference,
      stitched,
      progress,
      wav,
      wavBytes,
      parsed: parseWav(wav, CHANNELS),
      peak,
      afterWav,
      final: ledger.snapshot(),
    };
  });
}

for (const duration of DURATIONS) {
  test(`30/180/300 s instrumentation: ${duration} s keeps exact length and bounded buffers`, async () => {
    const run = await runExport(duration);
    const { nSamples, samples, reference, stitched, parsed } = run;

    // Exact sample count, tail, stereo and join accuracy.
    assert.equal(stitched.length, CHANNELS * nSamples);
    assert.equal(parsed.frames, nSamples);
    assert.equal(parsed.samples.length, CHANNELS * nSamples);
    assert.equal(parsed.channels, 2);
    assert.equal(parsed.sampleRate, RATE);
    assert.ok(run.progress.length > 0);
    assert.equal(run.progress.at(-1)[0], run.progress.at(-1)[1]);

    const error = maxAbsError(stitched, reference);
    assert.ok(error < 1e-9, `max abs error ${error}`);
    assert.ok(
      Math.abs(stitched[nSamples - 1] - GAIN * 0.123456) < 1e-12,
      "left tail",
    );
    assert.ok(
      Math.abs(stitched[2 * nSamples - 1] - GAIN * -0.654321) < 1e-12,
      "right tail",
    );

    // Stereo is preserved and not duplicated.
    let differs = 0;
    for (let i = 0; i < nSamples; i++) {
      if (stitched[i] !== stitched[nSamples + i]) differs++;
    }
    assert.ok(differs > nSamples / 2, `channels differ at ${differs} samples`);

    // Transients survive the chunk joins.
    for (let second = 0; second * RATE < nSamples; second++) {
      const i = second * RATE;
      assert.ok(Math.abs(stitched[i] - reference[i]) < 1e-9, `left transient ${second}`);
      assert.ok(Math.abs(stitched[nSamples + i] - reference[nSamples + i]) < 1e-9);
      assert.ok(Math.abs(stitched[i]) > 0.3, `left transient magnitude ${second}`);
    }

    // Seam accuracy: the overlap-add region matches the direct transform.
    for (let seam = CHUNK_SECONDS * RATE; seam < nSamples; seam += (CHUNK_SECONDS - OVERLAP_SECONDS) * RATE) {
      for (let i = Math.max(0, seam - 4); i < Math.min(nSamples, seam + 4); i++) {
        assert.ok(Math.abs(stitched[i] - reference[i]) < 1e-9, `seam ${seam} sample ${i}`);
      }
    }

    // The existing chunk parity gate.
    const gate = parity(stitched, reference);
    assert.ok(gate.si_sdr_db > 120, `SI-SDR ${gate.si_sdr_db} dB`);
    assert.ok(gate.max_abs_error < 1e-6);

    // The WAV is the backing (mixture - drums), interleaved and exact.
    assert.equal(run.wavBytes, run.wav.byteLength);
    assert.equal(run.wav.byteLength, 44 + nSamples * CHANNELS * 2);
    for (const frame of [0, 1, RATE, nSamples - 1]) {
      for (let c = 0; c < CHANNELS; c++) {
        assert.equal(
          parsed.samples[frame * CHANNELS + c],
          toInt16(GAIN * samples[c * nSamples + frame]),
          `wav frame ${frame} channel ${c}`,
        );
      }
    }
    assert.notEqual(
      parsed.samples[(RATE) * CHANNELS],
      parsed.samples[(RATE) * CHANNELS + 1],
      "the exported WAV keeps the stereo transient",
    );

    // Allocation bound: mixture + stem + one WAV, never a per-block buffer.
    assert.equal(
      run.peak.totalAcquiredBytes,
      samples.byteLength + stitched.byteLength + run.wavBytes,
    );
    assert.equal(run.peak.peakBytes, run.peak.liveBytes);
    assert.equal(run.peak.liveCount, 3);
    assert.equal(run.afterWav.liveCount, 2, "the WAV is released when the transfer owns it");
    assert.equal(run.final.liveBytes, 0, "nothing outlives the export");

    // Repeated jobs: a second identical run has the same peak, no accumulation.
    const again = await runExport(duration);
    assert.equal(again.peak.peakBytes, run.peak.peakBytes);
    assert.equal(again.peak.totalAcquiredBytes, run.peak.totalAcquiredBytes);
    assert.deepEqual(again.stitched, stitched);
  });
}

test("cancel and retry leaves no partial output or retained buffers", async () => {
  const nSamples = 60 * RATE;
  const samples = makeSignal(nSamples);
  const controller = new AbortController();
  const progress = [];
  await assert.rejects(
    processChunked({
      nSamples,
      channels: CHANNELS,
      chunkSamples: CHUNK_SECONDS * RATE,
      overlapSamples: OVERLAP_SECONDS * RATE,
      processChunk: async (start, end) => {
        if (controller.signal.aborted) throw new DOMException("cancelled", "AbortError");
        return Float64Array.from(sliceChannels(samples, nSamples, start, end), (v) => v * GAIN);
      },
      onProgress: (done) => {
        progress.push(done);
        if (done === 2) controller.abort();
      },
    }),
    (error) => error.name === "AbortError",
  );
  assert.deepEqual(progress, [1, 2], "no chunk is processed after the cancel");

  // Retry in a fresh job: complete output, no stale partial result.
  const retry = await processChunked({
    nSamples,
    channels: CHANNELS,
    chunkSamples: CHUNK_SECONDS * RATE,
    overlapSamples: OVERLAP_SECONDS * RATE,
    processChunk: async (start, end) =>
      Float64Array.from(sliceChannels(samples, nSamples, start, end), (v) => v * GAIN),
  });
  assert.equal(retry.samples.length, CHANNELS * nSamples);
  assert.ok(maxAbsError(retry.samples, Float64Array.from(samples, (v) => v * GAIN)) < 1e-9);
});
