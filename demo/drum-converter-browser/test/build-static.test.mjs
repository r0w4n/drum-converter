// Static build: reproducibility, project-site-safe base path and no weights.
// Runs the real build over the real demo sources with a synthetic ONNX Runtime
// Web runtime directory, so no network or model weights are needed.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  existsSync,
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

import {
  basePathProblems,
  modelSourceProblems,
  weightDestinationProblems,
} from "../tools/build-static.mjs";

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

function runBuild({
  out,
  runtime,
  manifest = null,
  source = null,
  includeModels = false,
  modelsDir = null,
}) {
  const args = [script, "--out", out, "--runtime-dir", runtime];
  if (manifest) args.push("--manifest", manifest);
  if (source) args.push("--source", source);
  if (includeModels) args.push("--include-models");
  if (modelsDir) args.push("--models-dir", modelsDir);
  const result = spawnSync(process.execPath, args, { cwd: demo, encoding: "utf8" });
  assert.equal(result.status, 0, result.stderr || result.stdout);
  return JSON.parse(readFileSync(join(out, "build-manifest.json"), "utf8"));
}

function runBuildRaw(args) {
  return spawnSync(process.execPath, [script, ...args], { cwd: demo, encoding: "utf8" });
}

// A minimal source tree for model-inclusion cases: the real demo directory is
// never modified and the temp tree is not a git repository.
function makeSource(root) {
  const source = join(root, "demo");
  mkdirSync(join(source, "src"), { recursive: true });
  writeFileSync(join(source, "index.html"), '<script type="module" src="./src/app.js"></script>\n');
  writeFileSync(join(source, "styles.css"), "body { margin: 0; }\n");
  writeFileSync(join(source, "MODEL-LICENSES.md"), "# Model licences\n\nSynthetic fixture.\n");
  writeFileSync(join(source, "THIRD-PARTY-NOTICES.md"), "# Third-party notices\n\nSynthetic fixture.\n");
  writeFileSync(join(source, "src", "app.js"), "export const app = true;\n");
  return source;
}

function makeManifest(root) {
  const manifest = join(root, "manifest.json");
  writeFileSync(manifest, JSON.stringify({ version: 1, models: {} }));
  return manifest;
}

const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");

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
    const first = runBuild({ out: join(root, "a"), runtime, manifest });
    const second = runBuild({ out: join(root, "b"), runtime, manifest });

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
    assert.ok(paths.includes("MODEL-LICENSES.md"));
    assert.ok(paths.includes("THIRD-PARTY-NOTICES.md"));
    assert.ok(!paths.includes("node_modules/onnxruntime-web/dist/README.txt"));
    assert.ok(!paths.some((path) => /\.(onnx|wav|mp3|mid)$/.test(path)));
    assert.equal(first.weightsIncluded, false);
    assert.deepEqual(first.modelFiles, []);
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
    const manifest = runBuild({ out, runtime });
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

test("the build refuses to package a bundle with a missing required notice", () => {
  const root = mkdtempSync(join(tmpdir(), "drum-build-"));
  try {
    const source = makeSource(root);
    rmSync(join(source, "THIRD-PARTY-NOTICES.md"));
    const result = runBuildRaw([
      "--out",
      join(root, "dist"),
      "--runtime-dir",
      makeRuntime(root),
      "--source",
      source,
    ]);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /missing required licence notice\(s\).*THIRD-PARTY-NOTICES/);
    assert.equal(existsSync(join(root, "dist")), false);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("the default build never packages ONNX weights even when model/ exists", () => {
  const root = mkdtempSync(join(tmpdir(), "drum-build-"));
  try {
    const source = makeSource(root);
    mkdirSync(join(source, "model"), { recursive: true });
    writeFileSync(join(source, "model", "drums-core.onnx"), Buffer.from("synthetic onnx"));
    const built = runBuild({
      out: join(root, "dist"),
      runtime: makeRuntime(root),
      manifest: makeManifest(root),
      source,
    });
    const paths = built.files.map((entry) => entry.path);
    assert.ok(!paths.some((path) => path.endsWith(".onnx")));
    assert.equal(built.weightsIncluded, false);
    assert.deepEqual(built.modelFiles, []);
    assert.ok(paths.includes("MODEL-LICENSES.md"));
    assert.ok(paths.includes("THIRD-PARTY-NOTICES.md"));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("--include-models packages ONNX files from model/ and records their hashes", () => {
  const root = mkdtempSync(join(tmpdir(), "drum-build-"));
  try {
    const source = makeSource(root);
    const drums = Buffer.from("synthetic drums onnx bytes");
    const adtof = Buffer.from("synthetic adtof onnx bytes");
    mkdirSync(join(source, "model"), { recursive: true });
    writeFileSync(join(source, "model", "drums-core.onnx"), drums);
    writeFileSync(join(source, "model", "adtof.onnx"), adtof);
    writeFileSync(join(source, "model", "notes.txt"), "not a model");
    const out = join(root, "dist");
    const built = runBuild({
      out,
      runtime: makeRuntime(root),
      manifest: makeManifest(root),
      source,
      includeModels: true,
    });

    const paths = built.files.map((entry) => entry.path);
    assert.ok(paths.includes("model/drums-core.onnx"));
    assert.ok(paths.includes("model/adtof.onnx"));
    assert.ok(paths.includes("model/manifest.json"));
    assert.ok(paths.includes("MODEL-LICENSES.md"));
    assert.ok(!paths.includes("model/notes.txt"));
    assert.equal(built.weightsIncluded, true);

    const byPath = Object.fromEntries(built.modelFiles.map((entry) => [entry.path, entry]));
    assert.equal(byPath["model/drums-core.onnx"].bytes, drums.byteLength);
    assert.equal(byPath["model/drums-core.onnx"].sha256, sha256(drums));
    assert.equal(byPath["model/adtof.onnx"].sha256, sha256(adtof));
    assert.deepEqual(readFileSync(join(out, "model", "drums-core.onnx")), drums);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("--include-models refuses an in-tree model source that is not the gitignored model/", () => {
  const root = mkdtempSync(join(tmpdir(), "drum-build-"));
  try {
    const source = makeSource(root);
    const weights = join(source, "weights");
    mkdirSync(weights, { recursive: true });
    writeFileSync(join(weights, "drums-core.onnx"), Buffer.from("synthetic onnx"));
    const result = runBuildRaw([
      "--out",
      join(root, "dist"),
      "--runtime-dir",
      makeRuntime(root),
      "--source",
      source,
      "--include-models",
      "--models-dir",
      weights,
    ]);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /only the gitignored model\//);
    assert.equal(existsSync(join(root, "dist")), false);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("modelSourceProblems refuses tracked or non-ignored model files", () => {
  const tracked = modelSourceProblems(demo, join(demo, "model"), {
    tracked: () => ["model/committed.onnx"],
    ignoreStatus: () => "ignored",
  });
  assert.match(tracked.join("\n"), /tracked by git/);

  const notIgnored = modelSourceProblems(demo, join(demo, "model"), {
    tracked: () => [],
    ignoreStatus: () => "not-ignored",
  });
  assert.match(notIgnored.join("\n"), /not gitignored/);
});

test("modelSourceProblems refuses tracked weights in a real git repository", (t) => {
  if (spawnSync("git", ["--version"]).status !== 0) {
    t.skip("git is not available");
    return;
  }
  const root = mkdtempSync(join(tmpdir(), "drum-build-"));
  try {
    const source = makeSource(root);
    const modelDir = join(source, "model");
    mkdirSync(modelDir, { recursive: true });
    writeFileSync(join(modelDir, "drums-core.onnx"), Buffer.from("synthetic onnx"));
    writeFileSync(join(source, ".gitignore"), "model/\n");
    const git = (...args) => {
      const result = spawnSync("git", ["-C", source, ...args], { encoding: "utf8" });
      assert.equal(result.status, 0, result.stderr);
    };
    git("init", "-q");
    git("add", ".gitignore");
    // Force-add despite the ignore rule: the source guard must still refuse it.
    git("add", "-f", "model/drums-core.onnx");

    const problems = modelSourceProblems(source, modelDir);
    assert.match(problems.join("\n"), /tracked by git: model\/drums-core\.onnx/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("weightDestinationProblems refuses an in-tree output git does not ignore", () => {
  const problems = weightDestinationProblems(
    demo,
    join(demo, "dist"),
    ["drums-core.onnx"],
    () => "not-ignored",
  );
  assert.match(problems.join("\n"), /git does not ignore it/);
  assert.deepEqual(
    weightDestinationProblems(demo, join(tmpdir(), "outside-dist"), ["drums-core.onnx"], () => "not-ignored"),
    [],
  );
});
