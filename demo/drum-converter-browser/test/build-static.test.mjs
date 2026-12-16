// Static build: reproducibility, project-site-safe base path and no weights.
// Runs the real build over the real demo sources with a synthetic ONNX Runtime
// Web runtime directory, so no network or model weights are needed.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  mkdtempSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { basePathProblems } from "../tools/build-static.mjs";

const demo = fileURLToPath(new URL("..", import.meta.url));
const script = join(demo, "tools", "build-static.mjs");

function makeRuntime(root) {
  const runtime = join(root, "runtime");
  mkdirSync(runtime, { recursive: true });
  writeFileSync(join(runtime, "ort.min.mjs"), "export const env = {};\n");
  writeFileSync(join(runtime, "ort-wasm-simd-threaded.wasm"), Buffer.from([0, 97, 115, 109]));
  writeFileSync(join(runtime, "ort-wasm-simd-threaded.mjs"), "export default {};\n");
  writeFileSync(join(runtime, "README.txt"), "not part of the runtime bundle\n");
  return runtime;
}

function runBuild(root, out, runtime, manifest) {
  const args = [script, "--out", out, "--runtime-dir", runtime];
  if (manifest) args.push("--manifest", manifest);
  const result = spawnSync(process.execPath, args, { cwd: demo, encoding: "utf8" });
  assert.equal(result.status, 0, result.stderr || result.stdout);
  return JSON.parse(readFileSync(join(out, "build-manifest.json"), "utf8"));
}

function tree(root) {
  const files = [];
  const walk = (dir) => {
    for (const name of readdirSync(dir).sort()) {
      const full = join(dir, name);
      if (statSync(full).isDirectory()) walk(full);
      else files.push(full.slice(root.length + 1));
    }
  };
  walk(root);
  return files.sort();
}

test("two builds are byte-identical and include no weights or audio", () => {
  const root = mkdtempSync(join(tmpdir(), "drum-build-"));
  try {
    const runtime = makeRuntime(root);
    const manifest = join(root, "manifest.json");
    writeFileSync(manifest, JSON.stringify({ version: 1, models: {} }));
    const first = runBuild(root, join(root, "a"), runtime, manifest);
    const second = runBuild(root, join(root, "b"), runtime, manifest);

    assert.deepEqual(first, second);
    assert.deepEqual(tree(join(root, "a")), tree(join(root, "b")));
    for (const file of tree(join(root, "a"))) {
      assert.equal(
        readFileSync(join(root, "a", file)).toString("base64"),
        readFileSync(join(root, "b", file)).toString("base64"),
        `${file} differs between builds`,
      );
    }

    const paths = first.files.map((entry) => entry.path);
    assert.ok(paths.includes("index.html"));
    assert.ok(paths.includes("src/app.js"));
    assert.ok(paths.includes("node_modules/onnxruntime-web/dist/ort.min.mjs"));
    assert.ok(paths.includes("node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm"));
    assert.ok(paths.includes("model/manifest.json"));
    assert.ok(!paths.includes("node_modules/onnxruntime-web/dist/README.txt"));
    assert.ok(!paths.some((path) => /\.(onnx|wav|mp3|mid)$/.test(path)));
    assert.equal(first.weightsIncluded, false);
    assert.equal(first.basePath, "./");
    assert.equal(first.projectSite, "https://r0w4n.github.io/drum-converter/");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("the built page uses only relative asset paths", () => {
  const root = mkdtempSync(join(tmpdir(), "drum-build-"));
  try {
    const runtime = makeRuntime(root);
    const out = join(root, "dist");
    const manifest = runBuild(root, out, runtime, null);
    assert.deepEqual(basePathProblems(out, manifest.files.map((entry) => entry.path)), []);
    assert.equal(manifest.modelManifestIncluded, false);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("basePathProblems reports root-relative references", () => {
  const root = mkdtempSync(join(tmpdir(), "drum-build-"));
  try {
    writeFileSync(join(root, "index.html"), '<script src="/src/app.js"></script>\n');
    writeFileSync(join(root, "ok.js"), 'import { x } from "./x.js";\n');
    const problems = basePathProblems(root, ["index.html", "ok.js"]);
    assert.equal(problems.length, 1);
    assert.match(problems[0], /index\.html:1: root-relative HTML attribute/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("the build fails with an install hint when the runtime is missing", () => {
  const root = mkdtempSync(join(tmpdir(), "drum-build-"));
  try {
    const result = spawnSync(
      process.execPath,
      [script, "--out", join(root, "dist"), "--runtime-dir", join(root, "absent")],
      { cwd: demo, encoding: "utf8" },
    );
    assert.equal(result.status, 1);
    assert.match(result.stderr, /npm install/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
