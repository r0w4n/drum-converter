#!/usr/bin/env node
// Build a local model manifest (identities, licence and conversion provenance)
// from exported ONNX files.
//
// The manifest records SHA-256, size, upstream licence and URL, attribution,
// the training-data caveat, conversion details and the redistribution status
// for each model. It contains no weights and can be served with the static
// build. Weights stay outside the repository.
//
// The source-checkpoint checksums and conversion versions are pinned here from
// the dated research records; they describe the documented export path in
// tools/export-models.sh. ONNX bytes are hashed from the supplied files.
//
// Usage:
//   node tools/model-manifest.mjs \
//     --drums model/drums-core.onnx --adtof model/adtof.onnx \
//     --out model/manifest.json

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";

const REDISTRIBUTION = "approved-noncommercial-alpha";
const REDISTRIBUTION_NOTE =
  "Approved only for the free non-commercial research alpha under ADR-0001 (owner Option B decision, 2026-12-16). " +
  "This is not a general redistribution approval, and it does not resolve third-party training-data rights.";

const MODELS = {
  drums: {
    label: "Open-Unmix drums core",
    sourceUrl: "https://zenodo.org/records/3370489",
    upstreamLicence: "MIT for the published umxhq weights; training data (MUSDB18-HQ) has non-commercial terms",
    licenceUrl: "https://zenodo.org/records/3370489",
    attribution:
      "Open-Unmix (SigSep/open-unmix-pytorch), umxhq pretrained drums target, exported by this project. " +
      "Copyright remains with the Open-Unmix authors.",
    trainingDataCaveat:
      "The umxhq weights were trained on MUSDB18-HQ and other material. MUSDB18-HQ terms are non-commercial. " +
      "The MIT weight licence does not grant rights to the training data or resolve third-party training-data claims.",
    checkpoint: {
      file: "drums-9619578f.pth",
      sha256: "9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a",
      bytes: 35637796,
    },
    conversion: {
      tool: "research/separation-strategy/reference_pipeline.py",
      toolVersion: "torch 2.15.0+cpu, torchaudio 2.11.1+cpu, openunmix 1.3.0, onnx 1.23.2, opset 17",
    },
  },
  adtof: {
    label: "ADTOF",
    sourceUrl: "https://github.com/MZehren/ADTOF/tree/b3968fb332f69b65ee07c089fc62f436503755db",
    upstreamLicence: "CC BY-NC-SA 4.0 (repository content, including the checkpoint)",
    licenceUrl: "https://github.com/MZehren/ADTOF",
    attribution:
      "ADTOF (M. Zehren et al.), Frame_RNN / adtofAll / fold 0 checkpoint at commit " +
      "b3968fb332f69b65ee07c089fc62f436503755db, exported to ONNX by this project. " +
      "Copyright remains with the ADTOF authors.",
    trainingDataCaveat:
      "The ADTOF training data is restricted and has no clear licence. CC BY-NC-SA 4.0 covers the repository " +
      "content as published; it does not resolve third-party training-data rights. The ONNX export is a " +
      "derived work and must be shared under CC BY-NC-SA 4.0 terms if redistributed.",
    checkpoint: {
      file: "Frame_RNN_adtofAll_0 (data + index)",
      sha256: "ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779",
      bytes: null,
      indexSha256: "3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f",
    },
    conversion: {
      tool: "research/adtof/export_onnx.py",
      toolVersion: "TensorFlow 2.22.0, tf-keras 2.22.0, tf2onnx 1.17.0, onnx 1.23.2, opset 17",
    },
  },
};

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
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  const def = MODELS[role];
  const checkpoint = { ...def.checkpoint };
  if (checkpoint.bytes === null) delete checkpoint.bytes;
  return {
    sha256,
    bytes: bytes.byteLength,
    label: def.label,
    sourceUrl: def.sourceUrl,
    upstreamLicence: def.upstreamLicence,
    licenceUrl: def.licenceUrl,
    attribution: def.attribution,
    trainingDataCaveat: def.trainingDataCaveat,
    conversion: {
      sourceCheckpoint: checkpoint,
      onnx: { sha256, bytes: bytes.byteLength },
      tool: def.conversion.tool,
      toolVersion: def.conversion.toolVersion,
    },
    redistribution: REDISTRIBUTION,
    redistributionNote: REDISTRIBUTION_NOTE,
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
    note:
      "Identities, licence/attribution and conversion provenance only. No model weights are included or " +
      "redistributed. Model assets are licensed separately from the application source.",
    models,
  };
  writeFileSync(out, JSON.stringify(manifest, null, 2) + "\n");
  console.log(`wrote ${out} with ${Object.keys(models).join(", ")}`);
} catch (error) {
  console.error(`error: ${error.message}`);
  process.exit(1);
}
