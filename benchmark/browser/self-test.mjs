#!/usr/bin/env node
/**
 * Browser self-test: generate a tiny ONNX graph (no weights) and run it under
 * onnxruntime-web WASM in headless Chromium. WebGPU is reported unvalidated
 * unless an adapter-backed session actually runs.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { runHarness } from "./harness.mjs";

function parseArgs(argv) {
  const options = {};
  for (let index = 0; index < argv.length; index += 1) {
    const key = argv[index];
    if (!key.startsWith("--")) throw new Error(`unexpected argument ${key}`);
    const value = argv[index + 1];
    if (value === undefined) throw new Error(`missing value for ${key}`);
    options[key.slice(2)] = value;
    index += 1;
  }
  return options;
}

const options = parseArgs(process.argv.slice(2));
const workdir = options.workdir || fs.mkdtempSync(path.join(os.tmpdir(), "drum-bench-browser-"));
fs.mkdirSync(workdir, { recursive: true });
const python = options.python || process.env.PYTHON || "python3";
const modelPath = path.join(workdir, "tiny.onnx");
const generated = spawnSync(python, [path.join(import.meta.dirname, "make_tiny_onnx.py"), "--output", modelPath], {
  encoding: "utf8",
});
if (generated.status !== 0) {
  console.error(generated.stdout);
  console.error(generated.stderr);
  throw new Error(`failed to generate tiny ONNX model with ${python}`);
}

const inputData = [1.0, 2.0, -3.0, 4.0];
const expected = inputData.map((value) => Math.max(value + 1, 0));
const result = await runHarness({
  onnxPath: modelPath,
  input: { shape: [1, 4], data: inputData },
  backend: "wasm",
  chromiumPath: options.chromium,
  workdir,
});
const maxAbsError = result.output
  ? Math.max(...result.output.map((value, index) => Math.abs(value - expected[index])))
  : null;
const passed = Boolean(result.run_completed) && maxAbsError !== null && maxAbsError < 1e-5;

let webgpu;
if (options["try-webgpu"]) {
  const webgpuResult = await runHarness({
    onnxPath: modelPath,
    input: { shape: [1, 4], data: inputData },
    backend: "webgpu",
    chromiumPath: options.chromium,
    workdir,
  });
  webgpu = {
    attempted: true,
    validated: Boolean(webgpuResult.webgpu && webgpuResult.webgpu.validated),
    detail: webgpuResult.webgpu,
    error: webgpuResult.error || null,
  };
} else {
  webgpu = {
    attempted: false,
    validated: false,
    reason: "WebGPU was not measured; a WASM run does not validate it.",
  };
}

const summary = {
  passed,
  model: modelPath,
  input: { shape: [1, 4], data: inputData },
  expected,
  backend_requested: result.backend_requested,
  session_created: result.session_created,
  run_completed: result.run_completed,
  load_ms: result.load_ms,
  run_ms: result.run_ms,
  output: result.output,
  max_abs_error: maxAbsError,
  memory: result.memory,
  webgpu,
  chromium: result.chromium,
  console: result.console,
  error: result.error || null,
};
console.log(JSON.stringify(summary, null, 2));
if (!passed) process.exitCode = 1;
