// Focused audition: exact excerpt boundaries and context trimming, A/B mixing
// (0 % backing, 100 % original), matched level, clipping protection, a single
// clock with loop wrap-around and no accumulated offset, and stale worker
// messages with playback surviving a transcription failure.
//
// Synthetic impulse trains and sustained stereo signals only; no browser,
// model or audio file is needed.

import assert from "node:assert/strict";
import test from "node:test";

import {
  addSamples,
  buildAuditionData,
  createAuditionSession,
  createAuditionTransport,
  matchedAuditionGain,
  mixAudition,
  mixOriginal,
  peak,
  protectPeak,
  rms,
  selectExcerpt,
  sliceChannelMajor,
  subtractSamples,
  trimToExcerpt,
} from "../src/audition.js";

const TOLERANCE = 1e-6;

function assertClose(actual, expected, tolerance = TOLERANCE, message = "") {
  assert.equal(actual.length, expected.length, message);
  for (let i = 0; i < actual.length; i++) {
    assert.ok(
      Math.abs(actual[i] - expected[i]) <= tolerance,
      `${message} index ${i}: ${actual[i]} vs ${expected[i]}`,
    );
  }
}

function impulseTrain(length = 64, period = 8) {
  const out = new Float32Array(length);
  for (let i = 0; i < length; i += period) out[i] = i % 16 === 0 ? 0.9 : -0.6;
  return out;
}

function sustainedStereo(length = 128) {
  const left = new Float32Array(length);
  const right = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    left[i] = Math.fround(0.4 * Math.sin((2 * Math.PI * i) / 32));
    right[i] = Math.fround(0.25 * Math.cos((2 * Math.PI * i) / 48));
  }
  return { left, right, channels: 2, nSamples: length };
}

test("excerpt selection keeps exact sample boundaries and clamps context to the source", () => {
  assert.deepEqual(selectExcerpt({ startSample: 100, endSample: 200, totalSamples: 1000, contextSamples: 50 }), {
    start: 100,
    end: 200,
    contextStart: 50,
    contextEnd: 250,
    length: 100,
    contextLength: 200,
    contextSamples: 50,
    totalSamples: 1000,
  });

  // Context cannot escape the source, and the position is preserved.
  assert.deepEqual(selectExcerpt({ startSample: 0, endSample: 10, totalSamples: 100, contextSamples: 500 }), {
    start: 0,
    end: 10,
    contextStart: 0,
    contextEnd: 100,
    length: 10,
    contextLength: 100,
    contextSamples: 500,
    totalSamples: 100,
  });

  // Reversed ranges are normalised; fractional input is floored to samples.
  const reversed = selectExcerpt({ startSample: 20.9, endSample: 10.2, totalSamples: 100 });
  assert.equal(reversed.start, 10);
  assert.equal(reversed.end, 20);

  // A collapsed range still yields one usable sample.
  assert.equal(selectExcerpt({ startSample: 5, endSample: 5, totalSamples: 10 }).length, 1);
  assert.throws(() => selectExcerpt({ totalSamples: -1 }), RangeError);
});

test("exact slicing preserves stereo, silence and source position", () => {
  const { left, right, channels, nSamples } = sustainedStereo();
  left[10] = 0;
  right[10] = 0;
  const channelMajor = new Float32Array(channels * nSamples);
  channelMajor.set(left, 0);
  channelMajor.set(right, nSamples);

  const region = selectExcerpt({ startSample: 32, endSample: 64, totalSamples: nSamples, contextSamples: 16 });
  const context = sliceChannelMajor(channelMajor, channels, nSamples, region.contextStart, region.contextEnd);
  const trimmed = trimToExcerpt(context, channels, region);

  assert.equal(trimmed.length, channels * region.length);
  for (let channel = 0; channel < channels; channel++) {
    for (let i = 0; i < region.length; i++) {
      const source = channel * nSamples + region.start + i;
      assert.equal(trimmed[channel * region.length + i], channelMajor[source]);
    }
  }
  // The silence at sample 10 is outside this excerpt but still present in the source.
  assert.equal(channelMajor[10], 0);
  assert.equal(sliceChannelMajor(channelMajor, channels, nSamples, 10, 11)[0], 0);
});

test("excerpt-plus-context separation is trimmed back to exact excerpt samples", () => {
  const channels = 2;
  const total = 100;
  const region = selectExcerpt({
    startSample: 30,
    endSample: 50,
    totalSamples: total,
    contextSamples: 10,
  });
  const original = new Float32Array(channels * region.length);
  for (let c = 0; c < channels; c++) {
    for (let i = 0; i < region.length; i++) {
      original[c * region.length + i] = (c + 1) * 0.1 + i * 0.001;
    }
  }

  // The worker processes the whole context; the excerpt part of that backing
  // is known, and the context outside it must not leak into the loop.
  const backingContext = new Float32Array(channels * region.contextLength);
  const offset = region.start - region.contextStart;
  for (let c = 0; c < channels; c++) {
    for (let i = 0; i < region.contextLength; i++) {
      backingContext[c * region.contextLength + i] = (i % 7) * 0.01 + c * 0.05;
    }
    for (let i = 0; i < region.length; i++) {
      backingContext[c * region.contextLength + offset + i] =
        original[c * region.length + i] - 0.02;
    }
  }

  const data = buildAuditionData({ original, backingContext, channels, region });
  assert.equal(data.nSamples, region.length);
  assert.equal(data.backing.length, channels * region.length);
  assert.equal(data.backing[0], backingContext[offset], "loop starts at the excerpt boundary");
  assertClose(mixAudition({ backing: data.backing, drums: data.drums, drumLevel: 0 }), data.backing, 0);
  assertClose(mixAudition({ backing: data.backing, drums: data.drums, drumLevel: 1 }), original);
  assert.throws(
    () => buildAuditionData({ original: new Float32Array(3), backingContext, channels, region }),
    RangeError,
  );
});

test("impulse train: 0 % drums is the backing, 100 % reconstructs the original", () => {
  const original = impulseTrain();
  const drums = new Float32Array(original.length);
  for (let i = 0; i < drums.length; i += 4) drums[i] = original[i] * 0.5;
  const backing = subtractSamples(original, drums);

  const atZero = mixAudition({ backing, drums, drumLevel: 0 });
  const atHundred = mixAudition({ backing, drums, drumLevel: 1 });
  assertClose(atZero, backing, 0, "0 % must return the backing");
  assertClose(atHundred, original, TOLERANCE, "100 % must reconstruct the original");
  assert.equal(peak(atZero) > 0, true);
});

test("sustained stereo: 0 % backing, 100 % original, and the sum is channel-independent", () => {
  const { left, right, channels, nSamples } = sustainedStereo();
  const original = new Float32Array(channels * nSamples);
  original.set(left, 0);
  original.set(right, nSamples);
  const drums = new Float32Array(original.length);
  for (let i = 0; i < drums.length; i++) drums[i] = Math.fround(0.3 * original[i]);
  const backing = subtractSamples(original, drums);

  assertClose(mixAudition({ backing, drums, drumLevel: 0 }), backing, 0);
  assertClose(mixAudition({ backing, drums, drumLevel: 1 }), original);
  assertClose(mixOriginal({ backing, drums }), original);
  assertClose(addSamples(backing, drums), original);

  // Half level is the midpoint of the two endpoints.
  const half = mixAudition({ backing, drums, drumLevel: 0.5 });
  for (let i = 0; i < half.length; i++) {
    assert.ok(Math.abs(half[i] - (backing[i] + 0.5 * drums[i])) <= TOLERANCE);
  }
});

test("matched audition level is bounded so peaks cannot clip", () => {
  const backing = Float32Array.from([0.1, -0.1, 0.1, -0.1]);
  const drums = Float32Array.from([0.5, -0.5, 0.5, -0.5]);
  const { gain, target, peakLimit, worstPeak } = matchedAuditionGain({ backing, drums, ceiling: 0.98 });
  assert.ok(worstPeak >= peak(backing));
  assert.ok(gain > 0 && gain <= target + 1e-9);
  assert.ok(gain <= peakLimit + 1e-9);
  assert.ok(gain * worstPeak <= 0.98 + 1e-6);

  // Matching raises the quiet backing towards the original's RMS, but the
  // peak bound can keep it below the original's level.
  const original = addSamples(backing, drums);
  const matchedBacking = mixAudition({ backing, drums, drumLevel: 0, gain });
  assert.ok(rms(matchedBacking) > rms(backing));
  assert.ok(rms(matchedBacking) <= rms(original));
  assert.ok(peak(mixAudition({ backing, drums, drumLevel: 1, gain })) <= 0.98 + 1e-6);
});

test("clipping protection scales instead of distorting and preserves the waveform shape", () => {
  const loud = Float32Array.from([2, -1, 0.5]);
  const { samples, appliedGain, peak: originalPeak } = protectPeak(loud, 0.98);
  assert.equal(originalPeak, 2);
  assert.ok(appliedGain < 1);
  assert.ok(peak(samples) <= 0.98 + 1e-6);
  for (let i = 0; i < loud.length; i++) {
    assert.ok(Math.abs(samples[i] - loud[i] * appliedGain) <= TOLERANCE);
  }
  const quiet = Float32Array.from([0.2, -0.2]);
  assert.equal(protectPeak(quiet, 0.98).appliedGain, 1);
});

test("transport uses one clock, loops at both ends and never accumulates offset", () => {
  let clock = 0;
  const transport = createAuditionTransport({ now: () => clock, duration: 10, loop: true });

  transport.seek(9.5);
  transport.play();
  clock += 1; // crosses the end and wraps to the start
  assert.ok(Math.abs(transport.position() - 0.5) < 1e-9);

  transport.seek(0);
  clock += 25; // two full loops plus 5 s
  assert.ok(Math.abs(transport.position() - 5) < 1e-9);

  // Repeated pause/play/seek stays anchored to absolute time, not deltas.
  transport.pause();
  clock += 100;
  assert.ok(Math.abs(transport.position() - 5) < 1e-9);
  transport.seek(3.25);
  transport.play();
  clock += 2.5;
  assert.ok(Math.abs(transport.position() - 5.75) < 1e-9);
  transport.pause();
  transport.seek(1);
  transport.play();
  clock += 0.5;
  assert.ok(Math.abs(transport.position() - 1.5) < 1e-9);
});

test("rapid drum-level switches never move the clock, and non-loop playback ends once", () => {
  let clock = 0;
  const transport = createAuditionTransport({ now: () => clock, duration: 2, loop: false });
  transport.seek(0.5);
  transport.play();
  clock += 0.25;
  const before = transport.position();
  for (let i = 0; i <= 100; i++) transport.setDrumLevel(i / 100);
  assert.equal(transport.drumLevel, 1);
  assert.ok(Math.abs(transport.position() - before) < 1e-9);

  clock += 5;
  const ended = transport.poll();
  assert.deepEqual(ended, { position: 2, playing: false, ended: true });
  assert.equal(transport.poll().ended, false);

  // Toggling loop while playing keeps the current position.
  const looping = createAuditionTransport({ now: () => clock, duration: 4, loop: false });
  looping.seek(1);
  looping.play();
  clock += 1;
  looping.setLoop(true);
  assert.ok(Math.abs(looping.position() - 2) < 1e-9);
  clock += 3; // 5 s total -> wraps to 1 s
  assert.ok(Math.abs(looping.position() - 1) < 1e-9);
});

test("stale worker messages are ignored and cancellation invalidates the generation", () => {
  const session = createAuditionSession();
  const first = session.begin();
  assert.equal(session.isCurrent(first), true);
  assert.equal(
    session.setSeparation(first, {
      backing: Float32Array.from([0.5, 0.5]),
      drums: Float32Array.from([0.5, -0.5]),
    }),
    true,
  );
  assert.equal(session.ready, true);

  const second = session.begin();
  assert.equal(session.ready, false);
  assert.equal(
    session.setSeparation(first, {
      backing: Float32Array.from([1, 1]),
      drums: Float32Array.from([1, 1]),
    }),
    false,
    "a message from the previous request must not be applied",
  );
  assert.equal(session.ready, false);

  assert.equal(
    session.setSeparation(second, {
      backing: Float32Array.from([0.25, 0.25]),
      drums: Float32Array.from([0.75, -0.25]),
    }),
    true,
  );
  const cancelled = session.begin();
  session.cancel();
  assert.equal(session.isCurrent(cancelled), false);
  assert.equal(session.setTranscriptionError(cancelled, "late error"), false);
});

test("a transcription failure records the error but leaves playback available", () => {
  const session = createAuditionSession();
  const token = session.begin();
  session.setSeparation(token, {
    backing: Float32Array.from([0.5, -0.5]),
    drums: Float32Array.from([0.5, 0.5]),
  });
  assert.equal(session.setTranscriptionError(token, "ADTOF failed"), true);
  assert.equal(session.transcriptionError, "ADTOF failed");
  assert.equal(session.ready, true, "playback must survive a transcription failure");
  assert.deepEqual([...session.original], [1, 0]);

  // A later successful separation clears the error.
  const next = session.begin();
  session.setSeparation(next, {
    backing: Float32Array.from([0, 0]),
    drums: Float32Array.from([0, 0]),
  });
  assert.equal(session.transcriptionError, null);
});
