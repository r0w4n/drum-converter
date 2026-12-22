#!/usr/bin/env node
// SCNet ONNX Runtime Web synthetic-clip probe (headless WASM, no browser).
//
// Loads an exported SCNet ONNX graph through the existing integrity-checked
// session seam, runs one deterministic 3 s stereo clip and asserts the finite
// [1, 4, 2, 132300] output shape and duration. Latency and WASM memory are
// printed as numbers from one implementation run only; they are not
// checkout-provable CI numbers and not device claims.
//
// Usage:
//   node tools/scnet_probe.mjs --model /path/to/scnet-base-3s-fp32.onnx
//   node tools/scnet_probe.mjs --model scnet-base-3s-int8.onnx --variant int8
//   node tools/scnet_probe.mjs --model model.onnx --sha256 <64 hex> --json-out /tmp/scnet.json
//
// The expected SHA-256 is pinned from the export manifest (`--variant`, default
// fp32) unless `--sha256` is given explicitly. It is never defaulted to the
// digest of the file being verified, which would make the check circular.
//
// Exit status is non-zero when the model is missing, its digest does not match
// the pinned value, the contract assertion fails or onnxruntime-web cannot load
// it.

import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

import * as ort from "onnxruntime-web";

import {
  SCNET_CLIP_SECONDS,
  SCNET_EXPORT_SHA256,
  SCNET_SAMPLE_RATE,
  runScnetClip,
} from "../src/scnet.js";
import { installWasmMemoryCapture, wasmMemoryBytes } from "../src/wasm-memory.js";

const args = process.argv.slice(2);
const option = (name, fallback) => {
  const index = args.indexOf(`--${name}`);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
};

const modelPath = option("model", process.env.SCNET_ONNX || null);
const jsonOut = option("json-out", null);
const variant = option("variant", "fp32");

function fail(message) {
  console.error(`error: ${message}`);
  process.exit(1);
}

if (!modelPath) {
  fail("--model is required (or set SCNET_ONNX); weights are not committed");
}

let modelBytes;
try {
  modelBytes = readFileSync(resolve(modelPath));
} catch (error) {
  fail(`cannot read ${modelPath}: ${error.message}`);
}
const actualSha256 = createHash("sha256").update(modelBytes).digest("hex");
const pinnedSha256 = SCNET_EXPORT_SHA256[variant];
if (!pinnedSha256) {
  fail(
    `--variant must be one of ${Object.keys(SCNET_EXPORT_SHA256).join(", ")}, got ${variant}`,
  );
}
const expectedSha256 = option("sha256", pinnedSha256);
const seconds = Number(option("seconds", SCNET_CLIP_SECONDS));

installWasmMemoryCapture(globalThis);
ort.env.wasm.numThreads = 1;
ort.env.logLevel = "error";

const fetchImpl = async () => ({
  ok: true,
  status: 200,
  async arrayBuffer() {
    return modelBytes.buffer.slice(
      modelBytes.byteOffset,
      modelBytes.byteOffset + modelBytes.byteLength,
    );
  },
});

let report;
let failed = false;
try {
  const result = await runScnetClip({
    ort,
    modelUrl: modelPath,
    fetchImpl,
    expectedSha256,
    seconds,
    wasmMemory: () => wasmMemoryBytes(),
  });
  report = {
    ...result,
    model: {
      path: resolve(modelPath),
      variant,
      bytes: modelBytes.byteLength,
      sha256: actualSha256,
      expectedSha256,
    },
    fixture: { seconds, sampleRate: SCNET_SAMPLE_RATE, kind: "deterministic-synthetic" },
    measurement: {
      ...result.measurement,
      note:
        "Latency and WASM memory are from one implementation run on one runner; " +
        "they are not checkout-provable CI numbers and not device claims.",
    },
  };
} catch (error) {
  failed = true;
  report = {
    error: String((error && error.stack) || error),
    model: {
      path: resolve(modelPath),
      variant,
      bytes: modelBytes.byteLength,
      sha256: actualSha256,
      expectedSha256,
    },
  };
}

const text = `${JSON.stringify(report, null, 2)}\n`;
process.stdout.write(text);
if (jsonOut) writeFileSync(jsonOut, text);
process.exitCode = failed ? 1 : 0;
