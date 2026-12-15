// ADTOF chunked inference: class discovery, overlap-add stitching and the
// chunk plan, exercised with a context-free fake session (no ONNX runtime).

import assert from "node:assert/strict";
import test from "node:test";

import { runInference, runInferenceChunked } from "../src/adtof/inference.js";

class FakeTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

// Five classes; each frame's activation is the frame's band sum, repeated.
function makeSession() {
  return {
    inputNames: ["features"],
    outputNames: ["activations"],
    async run(feeds) {
      const tensor = feeds.features;
      const frames = tensor.dims[1];
      const bands = tensor.dims[2];
      const out = new Float32Array(frames * 5);
      for (let f = 0; f < frames; f++) {
        let sum = 0;
        for (let b = 0; b < bands; b++) sum += tensor.data[f * bands + b];
        for (let c = 0; c < 5; c++) out[f * 5 + c] = sum / (c + 1);
      }
      return { activations: new FakeTensor("float32", out, [1, frames, 5]) };
    },
  };
}

const ort = { Tensor: FakeTensor };

test("chunked inference stitches activations and infers the class count", async () => {
  const frames = 100;
  const bands = 3;
  const features = Float32Array.from({ length: frames * bands }, (_, i) => (i % 7) / 7);
  const session = makeSession();

  const full = await runInference(ort, session, features, frames, bands);
  const chunked = await runInferenceChunked(ort, session, features, frames, bands, {
    chunkFrames: 25,
    overlapFrames: 5,
  });

  assert.equal(chunked.classes, 5);
  assert.equal(chunked.activations.length, frames * 5);
  assert.ok(chunked.chunking.chunks > 1);
  for (let i = 0; i < full.activations.length; i++) {
    assert.ok(Math.abs(chunked.activations[i] - full.activations[i]) < 1e-12, `element ${i}`);
  }
});

test("a short input runs as a single chunk and empty input returns nothing", async () => {
  const session = makeSession();
  const features = Float32Array.from({ length: 10 * 3 }, (_, i) => i / 30);
  const result = await runInferenceChunked(ort, session, features, 10, 3, {
    chunkFrames: 100,
    overlapFrames: 10,
  });
  assert.equal(result.chunking.chunks, 1);
  assert.equal(result.activations.length, 50);

  const empty = await runInferenceChunked(ort, session, new Float32Array(0), 0, 3);
  assert.equal(empty.activations.length, 0);
  assert.equal(empty.classes, 0);
});
