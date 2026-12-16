#!/usr/bin/env node
// Reproducible static build for the Drum Converter alpha.
//
// Assembles a deployable directory for a GitHub Pages project site
// (https://r0w4n.github.io/drum-converter/) using only relative paths. The
// build never copies model weights or audio: ONNX files are gitignored and are
// supplied locally by the user at runtime. An optional model manifest (hashes
// and licence notes only) can be included.
//
// Two builds from the same inputs are byte-identical: files are copied
// verbatim in sorted order and the generated manifest contains no timestamps.
//
// Usage:
//   node tools/build-static.mjs [--out dist] [--runtime-dir DIR]
//        [--manifest model/manifest.json] [--source .]
//
// Exit codes: 0 success, 1 build/config error.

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
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const SOURCE_FILES = ["index.html", "styles.css", "MODEL-LICENSES.md"];
const SOURCE_DIRS = ["src"];
const SOURCE_EXTENSIONS = new Set([".js", ".mjs", ".json"]);
const RUNTIME_RE = /^ort.*\.(mjs|wasm)$/;
const FORBIDDEN_EXTENSIONS = new Set([".onnx", ".wav", ".mp3", ".mid", ".midi", ".flac", ".ogg", ".m4a"]);
const MANIFEST_NAME = "build-manifest.json";

function parseArgs(argv) {
  const options = {
    out: "dist",
    runtimeDir: "node_modules/onnxruntime-web/dist",
    manifest: null,
    source: ".",
  };
  for (let i = 0; i < argv.length; i++) {
    const name = argv[i];
    if (!name.startsWith("--")) throw new Error(`unexpected argument ${JSON.stringify(name)}`);
    const value = argv[++i];
    if (value === undefined) throw new Error(`--${name.slice(2)} needs a value`);
    const key = {
      "--out": "out",
      "--runtime-dir": "runtimeDir",
      "--manifest": "manifest",
      "--source": "source",
    }[name];
    if (!key) throw new Error(`unknown option ${name}`);
    options[key] = value;
  }
  return options;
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

  rmSync(out, { recursive: true, force: true });
  mkdirSync(out, { recursive: true });

  const inventory = [];
  const copy = (from, to) => {
    assertNoWeights(to);
    mkdirSync(dirname(join(out, to)), { recursive: true });
    copyFileSync(from, join(out, to));
    const bytes = readFileSync(join(out, to));
    inventory.push({ path: to, bytes: bytes.byteLength, sha256: sha256(bytes) });
  };

  for (const file of sourceFiles) copy(join(source, file), file);
  for (const file of runtimeFiles) {
    copy(join(runtimeDir, file), `node_modules/onnxruntime-web/dist/${file}`);
  }
  if (manifestPath) copy(manifestPath, "model/manifest.json");

  inventory.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  const basePathSafe = basePathProblems(out, inventory.map((entry) => entry.path));
  if (basePathSafe.length) {
    throw new Error(`root-relative asset paths would break the project site:\n${basePathSafe.join("\n")}`);
  }

  const manifest = {
    name: "drum-converter-alpha",
    format: 1,
    basePath: "./",
    projectSite: "https://r0w4n.github.io/drum-converter/",
    weightsIncluded: false,
    modelManifestIncluded: Boolean(manifestPath),
    files: inventory,
  };
  writeFileSync(join(out, MANIFEST_NAME), JSON.stringify(manifest, null, 2) + "\n");

  const total = inventory.reduce((sum, entry) => sum + entry.bytes, 0);
  console.log(
    `built ${out}: ${inventory.length} files, ${total} bytes, base path safe, no weights`,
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
