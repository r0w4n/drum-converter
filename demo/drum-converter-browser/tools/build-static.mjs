#!/usr/bin/env node
// Reproducible static build for the Drum Converter alpha.
//
// Assembles a deployable directory for a GitHub Pages project site
// (https://r0w4n.github.io/drum-converter/) using only relative paths. By
// default the build never copies model weights or audio: ONNX files are
// gitignored and are supplied locally by the user at runtime. An optional model
// manifest (hashes and licence notes only) can be included.
//
// --include-models is the explicit opt-in used to build the owner-approved
// deployment artifact. It copies ONNX files from the gitignored model/
// directory (or a path outside the source tree) into dist/model/ and records
// them in build-manifest.json. The build refuses a model source inside the
// source tree that is not the gitignored model/ directory, and refuses to write
// weights to a location git does not ignore.
//
// Two builds from the same inputs are byte-identical: files are copied
// verbatim in sorted order and the generated manifest contains no timestamps.
//
// Usage:
//   node tools/build-static.mjs [--out dist] [--runtime-dir DIR]
//        [--manifest model/manifest.json] [--source .]
//        [--include-models [--models-dir model]]
//
// Exit codes: 0 success, 1 build/config error.

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { dirname, extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const SOURCE_FILES = ["index.html", "styles.css"];
// Notices are required, not optional: a bundle without them must not build.
const REQUIRED_NOTICES = ["MODEL-LICENSES.md", "THIRD-PARTY-NOTICES.md"];
const SOURCE_DIRS = ["src"];
const SOURCE_EXTENSIONS = new Set([".js", ".mjs", ".json"]);
const RUNTIME_RE = /^ort.*\.(mjs|wasm)$/;
const FORBIDDEN_EXTENSIONS = new Set([".onnx", ".wav", ".mp3", ".mid", ".midi", ".flac", ".ogg", ".m4a"]);
const MODEL_EXTENSIONS = new Set([".onnx"]);
const MODEL_DIR = "model";
const MANIFEST_NAME = "build-manifest.json";

function parseArgs(argv) {
  const options = {
    out: "dist",
    runtimeDir: "node_modules/onnxruntime-web/dist",
    manifest: null,
    source: ".",
    includeModels: false,
    modelsDir: MODEL_DIR,
  };
  for (let i = 0; i < argv.length; i++) {
    const name = argv[i];
    if (name === "--include-models") {
      options.includeModels = true;
      continue;
    }
    if (!name.startsWith("--")) throw new Error(`unexpected argument ${JSON.stringify(name)}`);
    const value = argv[++i];
    if (value === undefined) throw new Error(`--${name.slice(2)} needs a value`);
    const key = {
      "--out": "out",
      "--runtime-dir": "runtimeDir",
      "--manifest": "manifest",
      "--source": "source",
      "--models-dir": "modelsDir",
    }[name];
    if (!key) throw new Error(`unknown option ${name}`);
    options[key] = value;
  }
  return options;
}

// True when child is parent itself or lives below it.
function isWithin(parent, child) {
  const rel = relative(parent, child);
  return rel === "" || (rel !== ".." && !rel.startsWith(".." + sep) && !isAbsolute(rel));
}

// "ignored" | "not-ignored" | "not-a-repository" | "unknown"
function gitIgnoreStatus(root, target) {
  try {
    execFileSync("git", ["-C", root, "check-ignore", "-q", "--", target], { stdio: "ignore" });
    return "ignored";
  } catch (error) {
    if (error.status === 1) return "not-ignored";
    if (error.status === 128) return "not-a-repository";
    return "unknown";
  }
}

function gitTrackedFiles(root, target) {
  try {
    const output = execFileSync("git", ["-C", root, "ls-files", "-z", "--", target], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    });
    return output.split("\0").filter(Boolean);
  } catch {
    // Not a git repository (or git unavailable): nothing is tracked there.
    return [];
  }
}

/**
 * Why a model source may not be used, or an empty array when it is safe.
 *
 * Weights may come from the gitignored model/ directory inside the source tree,
 * or from a path outside the source tree. Any other in-tree location is
 * refused, as is a model/ file that git actually tracks.
 *
 * @param {string} source resolved source directory
 * @param {string} modelsDir resolved model directory
 * @param {{tracked?: (root: string, target: string) => string[], ignoreStatus?: (root: string, target: string) => string}} [git]
 * @returns {string[]}
 */
export function modelSourceProblems(source, modelsDir, git = {}) {
  const tracked = git.tracked ?? gitTrackedFiles;
  const ignoreStatus = git.ignoreStatus ?? gitIgnoreStatus;
  const problems = [];
  if (!isWithin(source, modelsDir)) return problems;

  const rel = relative(source, modelsDir).split(sep).join("/");
  const top = rel.split("/")[0];
  if (top !== MODEL_DIR) {
    problems.push(
      `model source ${modelsDir} is inside the source tree at ${rel || "."}; ` +
        `only the gitignored ${MODEL_DIR}/ directory (or a path outside the source tree) may hold weights`,
    );
    return problems;
  }
  if (ignoreStatus(source, rel) === "not-ignored") {
    problems.push(`model source ${modelsDir} is not gitignored; weights must never be committable`);
  }
  const trackedFiles = tracked(source, rel);
  if (trackedFiles.length) {
    problems.push(
      `model source ${modelsDir} contains files tracked by git: ${trackedFiles.join(", ")}; ` +
        "weights must never be committed",
    );
  }
  return problems;
}

/**
 * Why model weights may not be written to this output, or an empty array.
 *
 * Weights must never land in a directory git would track. Outside the source
 * tree this build cannot make that judgment, so it only checks in-tree output.
 *
 * @param {string} source resolved source directory
 * @param {string} out resolved output directory
 * @param {string[]} modelNames ONNX file names that will be written to model/
 * @param {(root: string, target: string) => string} [ignoreStatus]
 * @returns {string[]}
 */
export function weightDestinationProblems(source, out, modelNames, ignoreStatus = gitIgnoreStatus) {
  const problems = [];
  if (!isWithin(source, out)) return problems;
  for (const name of modelNames) {
    const destination = join(out, MODEL_DIR, name);
    const status = ignoreStatus(source, relative(source, destination));
    if (status === "not-ignored" || status === "unknown") {
      problems.push(
        `refusing to write model weights to ${destination}: git does not ignore it. ` +
          "Add the build output directory to .gitignore or choose an output outside the source tree.",
      );
    }
  }
  return problems;
}

function walk(root, directory, extensions) {
  const absolute = join(root, directory);
  if (!existsSync(absolute)) return [];
  const files = [];
  for (const name of readdirSync(absolute).sort()) {
    const full = join(absolute, name);
    const stat = statSync(full);
    const rel = relative(root, full).split(sep).join("/");
    if (stat.isDirectory()) files.push(...walk(root, rel, extensions));
    else if (extensions.has(name.slice(name.lastIndexOf(".")))) files.push(rel);
  }
  return files;
}

function assertNoWeights(path) {
  const extension = path.slice(path.lastIndexOf(".")).toLowerCase();
  if (FORBIDDEN_EXTENSIONS.has(extension)) {
    throw new Error(
      `refusing to package ${path}: model weights and audio are never redistributed by this build`,
    );
  }
}

function sha256(buffer) {
  return createHash("sha256").update(buffer).digest("hex");
}

// Root-relative URLs break a project site served from /drum-converter/.
const BASE_PATH_PATTERNS = [
  { re: /(?:src|href|action)\s*=\s*["']\//i, what: "root-relative HTML attribute" },
  { re: /\bfrom\s+["']\//, what: "root-relative module import" },
  { re: /\bimport\s*\(\s*["']\//, what: "root-relative dynamic import" },
  { re: /url\(\s*["']?\//i, what: "root-relative CSS url()" },
];

export function basePathProblems(root, files) {
  const problems = [];
  for (const file of files) {
    if (!/\.(?:html|css|m?js|json)$/.test(file)) continue;
    const text = readFileSync(join(root, file), "utf8");
    text.split("\n").forEach((line, index) => {
      for (const { re, what } of BASE_PATH_PATTERNS) {
        if (re.test(line)) problems.push(`${file}:${index + 1}: ${what}: ${line.trim()}`);
      }
    });
  }
  return problems;
}

function main() {
  const options = parseArgs(process.argv.slice(2));
  const source = resolve(options.source);
  const out = resolve(options.out);
  const runtimeDir = resolve(options.runtimeDir);

  if (!existsSync(join(source, "index.html"))) {
    throw new Error(`${source} does not look like the demo directory (no index.html)`);
  }
  const missingNotices = REQUIRED_NOTICES.filter((file) => !existsSync(join(source, file)));
  if (missingNotices.length) {
    throw new Error(
      `missing required licence notice(s) in ${source}: ${missingNotices.join(", ")}; ` +
        "a static bundle must ship every bundled component's notice",
    );
  }
  if (!existsSync(join(runtimeDir, "ort.min.mjs"))) {
    throw new Error(
      `ONNX Runtime Web is missing at ${runtimeDir}. Run \`npm install\` in demo/drum-converter-browser first.`,
    );
  }
  if (out === source || source.startsWith(out + sep)) {
    throw new Error(`refusing to write the build into ${out}: it contains the source tree`);
  }

  const runtimeFiles = readdirSync(runtimeDir)
    .filter((name) => RUNTIME_RE.test(name) && statSync(join(runtimeDir, name)).isFile())
    .sort();
  if (!runtimeFiles.includes("ort.min.mjs")) {
    throw new Error(`ort.min.mjs is missing from ${runtimeDir}`);
  }

  const sourceFiles = [
    ...SOURCE_FILES.filter((file) => existsSync(join(source, file))),
    ...REQUIRED_NOTICES,
    ...SOURCE_DIRS.flatMap((dir) => walk(source, dir, SOURCE_EXTENSIONS)),
  ].sort();

  const manifestPath = options.manifest ? resolve(options.manifest) : null;
  if (manifestPath && !existsSync(manifestPath)) {
    throw new Error(`model manifest not found: ${manifestPath}`);
  }
  if (!manifestPath) {
    console.warn(
      "warning: no --manifest supplied; the built page has no model identities and " +
        "will refuse to run inference. Use it only for UI inspection.",
    );
  }

  const modelsDir = resolve(source, options.modelsDir);
  const modelFiles = [];
  if (options.includeModels) {
    if (!existsSync(modelsDir) || !statSync(modelsDir).isDirectory()) {
      throw new Error(`--include-models was given but the model directory does not exist: ${modelsDir}`);
    }
    const problems = modelSourceProblems(source, modelsDir);
    if (problems.length) throw new Error(problems.join("\n"));
    for (const name of readdirSync(modelsDir).sort()) {
      const full = join(modelsDir, name);
      if (MODEL_EXTENSIONS.has(extname(name).toLowerCase()) && statSync(full).isFile()) {
        modelFiles.push(name);
      }
    }
    if (!modelFiles.length) {
      throw new Error(`--include-models was given but no ONNX files were found in ${modelsDir}`);
    }
    if (isWithin(out, modelsDir)) {
      throw new Error(`refusing to include models from ${modelsDir}: it is inside the build output ${out}`);
    }
    const destinationProblems = weightDestinationProblems(source, out, modelFiles);
    if (destinationProblems.length) throw new Error(destinationProblems.join("\n"));
  }

  rmSync(out, { recursive: true, force: true });
  mkdirSync(out, { recursive: true });

  const inventory = [];
  const copy = (from, to, { allowModel = false } = {}) => {
    if (!allowModel) assertNoWeights(to);
    mkdirSync(dirname(join(out, to)), { recursive: true });
    copyFileSync(from, join(out, to));
    const bytes = readFileSync(join(out, to));
    const entry = { path: to, bytes: bytes.byteLength, sha256: sha256(bytes) };
    inventory.push(entry);
    return entry;
  };

  for (const file of sourceFiles) copy(join(source, file), file);
  for (const file of runtimeFiles) {
    copy(join(runtimeDir, file), `node_modules/onnxruntime-web/dist/${file}`);
  }
  if (manifestPath) copy(manifestPath, "model/manifest.json");

  const modelEntries = [];
  for (const name of modelFiles) {
    modelEntries.push(copy(join(modelsDir, name), `${MODEL_DIR}/${name}`, { allowModel: true }));
  }

  inventory.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  modelEntries.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  const basePathSafe = basePathProblems(out, inventory.map((entry) => entry.path));
  if (basePathSafe.length) {
    throw new Error(`root-relative asset paths would break the project site:\n${basePathSafe.join("\n")}`);
  }

  const manifest = {
    name: "drum-converter-alpha",
    format: 1,
    basePath: "./",
    projectSite: "https://r0w4n.github.io/drum-converter/",
    weightsIncluded: modelEntries.length > 0,
    modelManifestIncluded: Boolean(manifestPath),
    modelFiles: modelEntries,
    files: inventory,
  };
  writeFileSync(join(out, MANIFEST_NAME), JSON.stringify(manifest, null, 2) + "\n");

  const total = inventory.reduce((sum, entry) => sum + entry.bytes, 0);
  const weightSummary = modelEntries.length
    ? `${modelEntries.length} model file(s) included`
    : "no weights";
  console.log(
    `built ${out}: ${inventory.length} files, ${total} bytes, base path safe, ${weightSummary}`,
  );
}

const isMain = process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  try {
    main();
  } catch (error) {
    console.error(`error: ${error.message}`);
    process.exit(1);
  }
}
