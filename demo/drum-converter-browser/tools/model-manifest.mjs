#!/usr/bin/env node
// Build a local model manifest (identities only) from exported ONNX files.
//
// The manifest records SHA-256, size and licence notes for each model. It
// contains no weights and can be served with the static build. Weights stay
// outside the repository.
//
// Usage:
//   node tools/model-manifest.mjs \
//     --drums model/drums-core.onnx --adtof model/adtof.onnx \
//     --out model/manifest.json

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";

const LICENCES = {
  drums:
    "Open-Unmix umxhq weights are MIT-distributed but trained on MUSDB18-HQ (non-commercial). Not adopted; redistribution not approved.",
  adtof: "ADTOF code and weights are CC BY-NC-SA 4.0. Not adopted; redistribution not approved.",
};
const LABELS = { drums: "Open-Unmix drums core", adtof: "ADTOF" };

function parseArgs(argv) {
  const options = { drums: null, adtof: null, out: "model/manifest.json" };
  for (let i = 0; i < argv.length; i++) {
    const name = argv[i];
    const value = argv[++i];
    if (value === undefined) throw new Error(`${name} needs a value`);
    const key = { "--drums": "drums", "--adtof": "adtof", "--out": "out" }[name];
    if (!key) throw new Error(`unknown option ${name}`);
    options[key] = value;
  }
  return options;
}

function entry(path, role) {
  const bytes = readFileSync(path);
  return {
    sha256: createHash("sha256").update(bytes).digest("hex"),
    bytes: bytes.byteLength,
    label: LABELS[role],
    licence: LICENCES[role],
    redistribution: "not-approved",
  };
}

try {
  const options = parseArgs(process.argv.slice(2));
  if (!options.drums && !options.adtof) {
    throw new Error("pass at least one of --drums <file.onnx> or --adtof <file.onnx>");
  }
  const models = {};
  for (const role of ["drums", "adtof"]) {
    const path = options[role];
    if (!path) continue;
    const absolute = resolve(path);
    if (!existsSync(absolute)) throw new Error(`${role} model not found: ${absolute}`);
    if (!absolute.endsWith(".onnx")) throw new Error(`${role} model must be an .onnx file`);
    models[role] = entry(absolute, role);
  }
  const out = resolve(options.out);
  mkdirSync(dirname(out), { recursive: true });
  const manifest = {
    version: 1,
    note: "Identities and licence notes only. No model weights are included or redistributed.",
    models,
  };
  writeFileSync(out, JSON.stringify(manifest, null, 2) + "\n");
  console.log(`wrote ${out} with ${Object.keys(models).join(", ")}`);
} catch (error) {
  console.error(`error: ${error.message}`);
  process.exit(1);
}
