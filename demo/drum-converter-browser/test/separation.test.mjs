// Separation wrapper without ONNX: a fake onnxruntime-web namespace and
// session exercise tensor shape, the merged DSP call and drumless subtraction.

import assert from "node:assert/strict";
import test from "node:test";

import { BINS, separateDrums } from "../src/separation.js";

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
