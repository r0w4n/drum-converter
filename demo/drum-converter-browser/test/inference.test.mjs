// ADTOF chunked inference: class discovery, overlap-add stitching and the
// chunk plan, exercised with a context-free fake session (no ONNX runtime).

import assert from "node:assert/strict";
import test from "node:test";

import { loadModel, runInference, runInferenceChunked } from "../src/adtof/inference.js";
import { sha256Hex } from "../src/model-manifest.js";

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

function modelFixture() {
  const bytes = new TextEncoder().encode("synthetic-adtof-bytes");
  const created = [];
  const fakeOrt = {
    Tensor: FakeTensor,
    InferenceSession: {
      async create(modelBytes) {
        created.push(modelBytes);
        return makeSession();
      },
    },
  };
  const fetchImpl = async () => ({
    ok: true,
    status: 200,
    arrayBuffer: async () => bytes.slice().buffer,
  });
  return { bytes, created, ort: fakeOrt, fetchImpl };
}

test("ADTOF loadModel refuses to create a session without an expected checksum", async () => {
  const { created, ort, fetchImpl } = modelFixture();
  await assert.rejects(
    () => loadModel(ort, { modelUrl: "./model/adtof.onnx", fetchImpl }),
    (error) => error.code === "missing-entry" && /model-manifest\.mjs --adtof/.test(error.message),
  );
  assert.equal(created.length, 0, "no session is created for an unverified model");
});

test("ADTOF loadModel verifies a matching checksum before creating a session", async () => {
  const { bytes, created, ort, fetchImpl } = modelFixture();
  const result = await loadModel(ort, { fetchImpl, expectedSha256: await sha256Hex(bytes) });
  assert.equal(created.length, 1);
  assert.equal(result.modelBytes, bytes.byteLength);
});

test("ADTOF loadModel rejects a mismatched checksum without creating a session", async () => {
  const { created, ort, fetchImpl } = modelFixture();
  await assert.rejects(
    () => loadModel(ort, { fetchImpl, expectedSha256: "0".repeat(64) }),
    (error) => error.code === "mismatch",
  );
  assert.equal(created.length, 0);
});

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
