// Feature-extraction parity against ADTOF's Python (madmom) preprocessing.
//
// Tolerance: madmom computes in float32 while this implementation accumulates
// in float64, so small differences are expected. The gate is max absolute error
// <= 1e-4 and Pearson correlation >= 0.99999 over all frames and bands. The
// fixture covers 50 frames (0.5 s) including the zero-padded first/last frames.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { FeatureExtractor } from "../src/adtof/features.js";

const MAX_ABSOLUTE_ERROR = 1e-4;
const MIN_CORRELATION = 0.99999;

// Reuse the merged ADTOF demo's committed fixture instead of duplicating it.
const fixture = JSON.parse(
  readFileSync(
    new URL("../../adtof-browser/test/fixtures/feature-parity.json", import.meta.url),
    "utf8",
  ),
);

function decodeFloat32(base64) {
  const bytes = Buffer.from(base64, "base64");
  // Float32Array requires 4-byte alignment; Buffer pools may have an offset.
  const copy = new Uint8Array(bytes.length);
  copy.set(bytes);
  return new Float32Array(copy.buffer, 0, bytes.length / 4);
}

test("JS feature extraction matches ADTOF/madmom on the deterministic fixture", () => {
  const samples = decodeFloat32(fixture.signal.base64);
  assert.equal(samples.length, fixture.signal.length);

  const extractor = new FeatureExtractor();
  const { features, frames, bands } = extractor.extract(samples);

  assert.equal(frames, fixture.features.frames, "frame count must match madmom");
  assert.equal(bands, fixture.features.bands, "band count must be 84");
  assert.equal(bands, 84);

  const expected = fixture.features.data;
  assert.equal(features.length, expected.length);

  let maxAbsoluteError = 0;
  let sumSquaredError = 0;
  let dot = 0;
  let normActual = 0;
  let normExpected = 0;
  for (let i = 0; i < features.length; i++) {
    const actual = features[i];
    const reference = expected[i];
    const difference = Math.abs(actual - reference);
    maxAbsoluteError = Math.max(maxAbsoluteError, difference);
    sumSquaredError += difference * difference;
    dot += actual * reference;
    normActual += actual * actual;
    normExpected += reference * reference;
  }
  const correlation = dot / Math.sqrt(normActual * normExpected);
  const rootMeanSquaredError = Math.sqrt(sumSquaredError / features.length);

  const summary =
    `frames=${frames} bands=${bands} max_abs_error=${maxAbsoluteError.toExponential(3)} ` +
    `rmse=${rootMeanSquaredError.toExponential(3)} correlation=${correlation.toFixed(8)}`;
  console.log(`feature parity: ${summary}`);

  assert.ok(
    maxAbsoluteError <= MAX_ABSOLUTE_ERROR,
    `max absolute error ${maxAbsoluteError} exceeds ${MAX_ABSOLUTE_ERROR} (${summary})`,
  );
  assert.ok(
    correlation >= MIN_CORRELATION,
    `correlation ${correlation} below ${MIN_CORRELATION} (${summary})`,
  );
});

test("frame count follows madmom's end='normal' rule", () => {
  assert.equal(FeatureExtractor.numFrames(0), 0);
  assert.equal(FeatureExtractor.numFrames(1), 1);
  assert.equal(FeatureExtractor.numFrames(441), 1);
  assert.equal(FeatureExtractor.numFrames(442), 2);
  assert.equal(FeatureExtractor.numFrames(44100), 100);
});
