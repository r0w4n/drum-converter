// SCNet web inference harness: synthetic clip, output-contract assertions and
// the integrity-checked session seam, with a real onnxruntime-web WASM run over
// a synthetic graph that has the exported SCNet shape contract.

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";

import {
  SCNET_CHANNELS,
  SCNET_CLIP_SECONDS,
  SCNET_SAMPLE_RATE,
  SCNET_SOURCES,
  ScnetOutputError,
  assertScnetOutput,
  makeSyntheticClip,
  runScnetClip,
} from "../src/scnet.js";
import { sha256Hex } from "../src/model-manifest.js";
import { scnetContractOnnx } from "../tools/synthetic-models.mjs";

class FakeTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

function contractData() {
  const nSamples = SCNET_CLIP_SECONDS * SCNET_SAMPLE_RATE;
  return new Float32Array(SCNET_SOURCES.length * SCNET_CHANNELS * nSamples).fill(0.25);
}

function contractTensor() {
  return new FakeTensor("float32", contractData(), [
    1,
    SCNET_SOURCES.length,
    SCNET_CHANNELS,
    SCNET_CLIP_SECONDS * SCNET_SAMPLE_RATE,
  ]);
}

function modelFixture({ seen = [] } = {}) {
  const bytes = new TextEncoder().encode("synthetic-scnet-bytes");
  const ort = {
    Tensor: FakeTensor,
    InferenceSession: {
      async create(modelBytes) {
        seen.push({ created: modelBytes });
        return {
          inputNames: ["mix"],
          outputNames: ["stems"],
          async run(feeds) {
            seen.push({ run: feeds.mix });
            return { stems: contractTensor() };
          },
        };
      },
    },
  };
  const fetchImpl = async () => ({
    ok: true,
    status: 200,
    async arrayBuffer() {
      return bytes.slice().buffer;
    },
  });
  return { bytes, ort, fetchImpl };
}

test("the 3 s synthetic clip is deterministic and has the exported input shape", () => {
  const first = makeSyntheticClip();
  const second = makeSyntheticClip();
  const otherSeed = makeSyntheticClip({ seed: 99 });

  assert.equal(first.nSamples, 3 * 44100);
  assert.equal(first.nSamples, 132300);
  assert.equal(first.samples.length, SCNET_CHANNELS * first.nSamples);
  assert.deepEqual(first.samples, second.samples);
  assert.notDeepEqual(first.samples, otherSeed.samples);
  for (const value of first.samples) assert.ok(Number.isFinite(value));
});

test("assertScnetOutput accepts the exported contract and reports the duration", () => {
  const summary = assertScnetOutput(contractTensor());
  assert.deepEqual(summary.shape, [1, 4, 2, 132300]);
  assert.equal(summary.samples, 132300);
  assert.equal(summary.seconds, 3);
  assert.equal(summary.sampleRate, SCNET_SAMPLE_RATE);
  assert.deepEqual(summary.sources, ["drums", "bass", "other", "vocals"]);
  assert.equal(summary.finite, true);
});

test("assertScnetOutput rejects a wrong shape", () => {
  const tensor = contractTensor();
  tensor.dims = [1, 4, 2, 132299];
  assert.throws(
    () => assertScnetOutput(tensor),
    (error) => error instanceof ScnetOutputError && error.code === "shape-mismatch",
  );
});

test("assertScnetOutput rejects non-finite values", () => {
  const tensor = contractTensor();
  tensor.data[1234] = Number.NaN;
  assert.throws(
    () => assertScnetOutput(tensor),
    (error) => error instanceof ScnetOutputError && error.code === "non-finite",
  );
});

test("runScnetClip verifies the model through the existing seam and runs one clip", async () => {
  const seen = [];
  const { bytes, ort, fetchImpl } = modelFixture({ seen });
  const result = await runScnetClip({
    ort,
    fetchImpl,
    expectedSha256: await sha256Hex(bytes),
  });

  assert.equal(seen[0].created.byteLength, bytes.byteLength);
  assert.deepEqual(seen[1].run.dims, [1, 2, 132300]);
  assert.equal(seen[1].run.data.length, 2 * 132300);
  assert.deepEqual(result.output.shape, [1, 4, 2, 132300]);
  assert.equal(result.output.seconds, 3);
  assert.equal(result.measurement.deviceClaim, false);
  assert.match(result.measurement.note, /not device claims/);
  assert.ok(result.timings.wallMs >= 0);
});

test("runScnetClip refuses an unverified model before creating a session", async () => {
  const seen = [];
  const { ort, fetchImpl } = modelFixture({ seen });
  await assert.rejects(
    () => runScnetClip({ ort, fetchImpl }),
    (error) => error.code === "missing-entry",
  );
  assert.equal(seen.length, 0);
});

test("onnxruntime-web WASM runs the SCNet shape contract headlessly", async () => {
  const ort = await import("onnxruntime-web");
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";
  const model = scnetContractOnnx({ seconds: SCNET_CLIP_SECONDS });
  const fetchImpl = async () => ({
    ok: true,
    status: 200,
    async arrayBuffer() {
      return model.buffer.slice(model.byteOffset, model.byteOffset + model.byteLength);
    },
  });

  const result = await runScnetClip({
    ort,
    fetchImpl,
    expectedSha256: await sha256Hex(model),
  });

  assert.deepEqual(result.input.shape, [1, 2, 132300]);
  assert.deepEqual(result.output.shape, [1, 4, 2, 132300]);
  assert.equal(result.output.seconds, 3);
  assert.equal(result.output.finite, true);
  assert.equal(result.measurement.runtime, "onnxruntime-web wasm (headless, single thread)");
  assert.equal(result.measurement.deviceClaim, false);
});

// The real exported SCNet weights are not committed. When the export job (or a
// developer) provides them, the same harness runs against the actual graph.
// SCNET_REQUIRE_ONNX makes that expectation explicit: a missing artifact fails
// the test instead of silently skipping it.
function exportedModelPath() {
  if (process.env.SCNET_ONNX) return process.env.SCNET_ONNX;
  const runnerTemp = process.env.RUNNER_TEMP;
  if (!runnerTemp) return null;
  const candidate = join(runnerTemp, "scnet-export", "scnet-base-3s-fp32.onnx");
  return existsSync(candidate) ? candidate : null;
}

function exportedModelSkipReason() {
  if (exportedModelPath()) return false;
  if (process.env.SCNET_REQUIRE_ONNX === "1") return false;
  return "set SCNET_ONNX to the exported SCNet ONNX file (or SCNET_REQUIRE_ONNX=1 to fail)";
}

test(
  "the exported SCNet model produces a finite 3 s [1,4,2,132300] output",
  { skip: exportedModelSkipReason() },
  async () => {
    const ort = await import("onnxruntime-web");
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = "error";
    const path = exportedModelPath();
    assert.ok(
      path,
      "SCNET_REQUIRE_ONNX=1 but no exported SCNet ONNX file was found; set SCNET_ONNX",
    );
    const model = readFileSync(path);
    const fetchImpl = async () => ({
      ok: true,
      status: 200,
      async arrayBuffer() {
        return model.buffer.slice(model.byteOffset, model.byteOffset + model.byteLength);
      },
    });
    const result = await runScnetClip({
      ort,
      modelUrl: path,
      fetchImpl,
      expectedSha256: await sha256Hex(model),
    });
    assert.deepEqual(result.output.shape, [1, 4, 2, 132300]);
    assert.equal(result.output.seconds, 3);
    assert.equal(result.output.finite, true);
  },
);
