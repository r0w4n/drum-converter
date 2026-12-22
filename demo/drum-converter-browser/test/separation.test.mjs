// Separation wrapper without ONNX: a fake onnxruntime-web namespace and
// session exercise tensor shape, the merged DSP call and drumless subtraction.

import assert from "node:assert/strict";
import test from "node:test";

import { BINS, loadModel, separateDrums, separateDrumsChunked } from "../src/separation.js";
import { sha256Hex } from "../src/model-manifest.js";

class FakeTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

function makeInput(nSamples = 8192) {
  const samples = new Float64Array(2 * nSamples);
  for (let c = 0; c < 2; c++) {
    for (let i = 0; i < nSamples; i++) {
      samples[c * nSamples + i] = 0.3 * Math.sin((2 * Math.PI * (220 + 100 * c) * i) / 44100);
    }
  }
  return samples;
}

function makeSession(seen) {
  return {
    inputNames: ["spectrogram"],
    outputNames: ["output"],
    async run(feeds) {
      const tensor = feeds.spectrogram;
      seen.push({ name: "spectrogram", dims: tensor.dims, length: tensor.data.length });
      // A magnitude mask, as the real core model would produce.
      return {
        output: new FakeTensor(
          "float32",
          Float32Array.from(tensor.data, (value) => value * 0.5),
          tensor.dims,
        ),
      };
    },
  };
}

function modelFixture() {
  const bytes = new TextEncoder().encode("synthetic-onnx-bytes");
  const created = [];
  const ort = {
    Tensor: FakeTensor,
    InferenceSession: {
      async create(modelBytes) {
        created.push(modelBytes);
        return { inputNames: ["spectrogram"], outputNames: ["output"] };
      },
    },
  };
  const fetchImpl = async () => ({
    ok: true,
    status: 200,
    arrayBuffer: async () => bytes.slice().buffer,
  });
  return { bytes, created, ort, fetchImpl };
}

test("loadModel refuses to create a session without an expected checksum", async () => {
  const { created, ort, fetchImpl } = modelFixture();
  await assert.rejects(
    () => loadModel(ort, { modelUrl: "./model/drums-core.onnx", fetchImpl }),
    (error) => error.code === "missing-entry" && /model-manifest\.mjs --drums/.test(error.message),
  );
  assert.equal(created.length, 0, "no session is created for an unverified model");
});

test("loadModel verifies a matching checksum before creating a session", async () => {
  const { bytes, created, ort, fetchImpl } = modelFixture();
  const expectedSha256 = await sha256Hex(bytes);
  const result = await loadModel(ort, { fetchImpl, expectedSha256 });
  assert.equal(created.length, 1);
  assert.equal(result.modelBytes, bytes.byteLength);
});

test("loadModel rejects a mismatched checksum without creating a session", async () => {
  const { created, ort, fetchImpl } = modelFixture();
  await assert.rejects(
    () => loadModel(ort, { fetchImpl, expectedSha256: "0".repeat(64) }),
    (error) => error.code === "mismatch",
  );
  assert.equal(created.length, 0);
});

test("separateDrums passes the expected tensor and subtracts the stem", async () => {
  const nSamples = 8192;
  const samples = makeInput(nSamples);
  const seen = [];
  const result = await separateDrums({
    ort: { Tensor: FakeTensor },
    session: makeSession(seen),
    samples,
    channels: 2,
    nSamples,
  });

  assert.equal(result.frames, 1 + Math.floor(nSamples / 1024));
  assert.equal(result.drums.length, samples.length);
  assert.equal(result.drumless.length, samples.length);
  for (let i = 0; i < samples.length; i++) {
    assert.equal(result.drumless[i], samples[i] - result.drums[i]);
  }
  assert.deepEqual(seen[0].dims, [1, 2, BINS, result.frames]);
  assert.equal(seen[0].length, 2 * BINS * result.frames);
  assert.ok(result.timings.total_ms >= 0);
});

test("separateDrumsChunked stitches chunks and matches the unchunked stem", async () => {
  const nSamples = 44100;
  const samples = makeInput(nSamples);
  const seen = [];
  const session = makeSession(seen);
  const full = await separateDrums({
    ort: { Tensor: FakeTensor }, session, samples, channels: 2, nSamples,
  });
  const chunked = await separateDrumsChunked({
    ort: { Tensor: FakeTensor },
    session: makeSession(seen),
    samples,
    channels: 2,
    nSamples,
    chunkSamples: 22050,
    overlapSamples: 8192,
  });

  assert.ok(chunked.chunking.chunks > 1);
  assert.equal(chunked.frames, full.frames);
  assert.equal(chunked.drums.length, samples.length);
  for (let i = 0; i < samples.length; i++) {
    assert.ok(Math.abs(chunked.drums[i] - full.drums[i]) < 1e-6, `sample ${i}`);
    assert.equal(chunked.drumless[i], samples[i] - chunked.drums[i]);
  }
  assert.ok(seen.length > 1, "the model ran once per chunk");
  assert.ok(chunked.timings.total_ms >= 0);
});

test("separateDrumsChunked can skip the full-length drumless copy", async () => {
  const nSamples = 44100;
  const samples = makeInput(nSamples);
  const withBacking = await separateDrumsChunked({
    ort: { Tensor: FakeTensor },
    session: makeSession([]),
    samples,
    channels: 2,
    nSamples,
    chunkSamples: 22050,
    overlapSamples: 8192,
  });
  const drumsOnly = await separateDrumsChunked({
    ort: { Tensor: FakeTensor },
    session: makeSession([]),
    samples,
    channels: 2,
    nSamples,
    chunkSamples: 22050,
    overlapSamples: 8192,
    includeDrumless: false,
  });

  assert.equal(drumsOnly.drumless, null, "no drumless buffer is materialised");
  assert.equal(drumsOnly.drums.length, withBacking.drums.length);
  for (let i = 0; i < samples.length; i++) {
    assert.equal(drumsOnly.drums[i], withBacking.drums[i]);
  }
  // The single-chunk path honours the same option.
  const single = await separateDrumsChunked({
    ort: { Tensor: FakeTensor },
    session: makeSession([]),
    samples,
    channels: 2,
    nSamples,
    chunkSamples: nSamples,
    overlapSamples: 0,
    includeDrumless: false,
  });
  assert.equal(single.chunking.chunks, 1);
  assert.equal(single.drumless, null);
});

test("separateDrums honours an aborted signal", async () => {
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(
    separateDrums({
      ort: { Tensor: FakeTensor },
      session: makeSession([]),
      samples: makeInput(),
      channels: 2,
      nSamples: 8192,
      signal: controller.signal,
    }),
    (error) => error.name === "AbortError",
  );
});

test("separateDrumsChunked reports chunk progress and stops when aborted", async () => {
  const nSamples = 44100 * 2;
  const samples = makeInput(nSamples);
  const progress = [];
  const controller = new AbortController();

  await assert.rejects(
    separateDrumsChunked({
      ort: { Tensor: FakeTensor },
      session: makeSession([]),
      samples,
      channels: 2,
      nSamples,
      chunkSamples: 8192,
      overlapSamples: 4096,
      signal: controller.signal,
      onProgress: (done, total) => {
        progress.push([done, total]);
        if (done === 1) controller.abort();
      },
    }),
    (error) => error.name === "AbortError",
  );

  assert.equal(progress.length, 1, "no progress is reported after the abort");
  assert.equal(progress[0][0], 1);
  assert.ok(progress[0][1] > 1, "the signal is split into several chunks");
});
