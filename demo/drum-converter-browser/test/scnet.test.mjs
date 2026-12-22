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
  SCNET_EXPORT_SHA256,
  SCNET_INPUT_NAME,
  SCNET_OUTPUT_NAME,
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

function modelFixture({
  seen = [],
  inputNames = [SCNET_INPUT_NAME],
  outputNames = [SCNET_OUTPUT_NAME],
} = {}) {
  const bytes = new TextEncoder().encode("synthetic-scnet-bytes");
  const ort = {
    Tensor: FakeTensor,
    InferenceSession: {
      async create(modelBytes) {
        seen.push({ created: modelBytes });
        return {
          inputNames,
          outputNames,
          async run(feeds) {
            seen.push({ run: feeds[inputNames[0]] });
            return { [outputNames[0]]: contractTensor() };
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

test("the pinned export digests are 64 lowercase hex characters", () => {
  assert.deepEqual(Object.keys(SCNET_EXPORT_SHA256), ["fp32", "int8"]);
  for (const [variant, digest] of Object.entries(SCNET_EXPORT_SHA256)) {
    assert.match(digest, /^[0-9a-f]{64}$/, variant);
  }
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

test("runScnetClip rejects a session whose interface does not match the SCNet contract", async () => {
  const seen = [];
  const { bytes, ort, fetchImpl } = modelFixture({
    seen,
    inputNames: ["input"],
    outputNames: ["output"],
  });
  const expectedSha256 = await sha256Hex(bytes);
  await assert.rejects(
    () => runScnetClip({ ort, fetchImpl, expectedSha256 }),
    (error) =>
      error instanceof ScnetOutputError &&
      error.code === "interface-mismatch" &&
      error.message.includes(SCNET_INPUT_NAME) &&
      error.message.includes(SCNET_OUTPUT_NAME),
  );
  assert.equal(seen.length, 1, "the session was created but no inference ran");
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
// the test instead of silently skipping it. An explicitly requested SCNET_ONNX
// path that does not exist is always a failure, never a skip.
function exportedModelPath() {
  if (process.env.SCNET_ONNX) return process.env.SCNET_ONNX;
  const runnerTemp = process.env.RUNNER_TEMP;
  if (!runnerTemp) return null;
  const candidate = join(runnerTemp, "scnet-export", "scnet-base-3s-fp32.onnx");
  return existsSync(candidate) ? candidate : null;
}

// Verify against the digest pinned from the export manifest, never against the
// digest of the file being verified. SCNET_ONNX_SHA256 overrides it for a model
// that is not one of the pinned export variants.
function exportedModelExpectedSha256(path) {
  if (process.env.SCNET_ONNX_SHA256) return process.env.SCNET_ONNX_SHA256;
  return SCNET_EXPORT_SHA256[/int8/i.test(path) ? "int8" : "fp32"];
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
      "SCNET_REQUIRE_ONNX=1 but no exported SCNet ONNX file was found; " +
        "set SCNET_ONNX to the exported model path",
    );
    assert.ok(
      existsSync(path),
      `SCNET_ONNX points to ${path}, but that file does not exist; ` +
        "check the exported artifact path",
    );
    const expectedSha256 = exportedModelExpectedSha256(path);
    assert.match(
      expectedSha256 || "",
      /^[0-9a-f]{64}$/,
      `no pinned SHA-256 for ${path}; set SCNET_ONNX_SHA256 to the export manifest digest`,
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
      expectedSha256,
    });
    assert.deepEqual(result.output.shape, [1, 4, 2, 132300]);
    assert.equal(result.output.seconds, 3);
    assert.equal(result.output.finite, true);
  },
);
