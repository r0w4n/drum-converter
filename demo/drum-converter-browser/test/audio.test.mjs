// Pure audio helpers: stereo/mono conversion and drumless subtraction.

import assert from "node:assert/strict";
import test from "node:test";

import {
  deinterleaveToArrays,
  stereoToMono,
  subtractStem,
  throwIfAborted,
  toMono,
  toStereo,
} from "../src/audio.js";

function fakeBuffer(channels) {
  return {
    length: channels[0].length,
    numberOfChannels: channels.length,
    getChannelData: (index) => channels[index],
  };
}

test("toStereo duplicates mono and keeps the first two channels otherwise", () => {
  const approx = (actual, expected) => {
    assert.equal(actual.length, expected.length);
    for (let i = 0; i < actual.length; i++) assert.ok(Math.abs(actual[i] - expected[i]) < 1e-7);
  };
  const mono = toStereo(fakeBuffer([Float32Array.from([0.1, 0.2])]));
  assert.equal(mono.channels, 2);
  approx([...mono.samples], [0.1, 0.2, 0.1, 0.2]);

  const stereo = toStereo(
    fakeBuffer([Float32Array.from([0.1, 0.2]), Float32Array.from([0.3, 0.4])]),
  );
  approx([...stereo.samples], [0.1, 0.2, 0.3, 0.4]);
});

test("toMono averages channels and stereoToMono matches it", () => {
  const buffer = fakeBuffer([
    Float32Array.from([1, -1]),
    Float32Array.from([0.5, 0.5]),
  ]);
  const direct = toMono(buffer);
  const fromStereo = stereoToMono(toStereo(buffer).samples, 2, 2);
  assert.deepEqual([...direct], [0.75, -0.25]);
  for (let i = 0; i < direct.length; i++) {
    assert.ok(Math.abs(direct[i] - fromStereo[i]) < 1e-7);
  }
});

test("subtractStem computes mixture minus stem per channel", () => {
  const mixture = Float64Array.from([1, 2, 3, 4]);
  const stem = Float64Array.from([0.25, 0.5, 1, 1.5]);
  assert.deepEqual([...subtractStem(mixture, stem, 2, 2)], [0.75, 1.5, 2, 2.5]);
  assert.throws(() => subtractStem(mixture, Float64Array.from([1]), 2, 2), /same/);
});

test("deinterleaveToArrays splits channel-major data", () => {
  const arrays = deinterleaveToArrays(Float64Array.from([1, 2, 3, 4]), 2, 2);
  assert.equal(arrays.length, 2);
  assert.deepEqual([...arrays[0]], [1, 2]);
  assert.deepEqual([...arrays[1]], [3, 4]);
});

test("throwIfAborted raises AbortError only after cancellation", () => {
  const controller = new AbortController();
  assert.doesNotThrow(() => throwIfAborted(controller.signal));
  assert.doesNotThrow(() => throwIfAborted(undefined));
  controller.abort();
  assert.throws(
    () => throwIfAborted(controller.signal),
    (error) => error.name === "AbortError",
  );
});
