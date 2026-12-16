// Model manifest generator: provenance fields, hashes and page-parser compatibility.
// Uses synthetic bytes with an .onnx extension, never real weights.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { parseModelManifest } from "../src/model-manifest.js";

const demo = fileURLToPath(new URL("..", import.meta.url));
const script = join(demo, "tools", "model-manifest.mjs");

test("model-manifest.mjs records licence, provenance and conversion details", () => {
  const root = mkdtempSync(join(tmpdir(), "drum-manifest-"));
  try {
    const drums = Buffer.from("synthetic drums onnx bytes");
    const adtof = Buffer.from("synthetic adtof onnx bytes");
    const drumsPath = join(root, "drums-core.onnx");
    const adtofPath = join(root, "adtof.onnx");
    const out = join(root, "manifest.json");
    writeFileSync(drumsPath, drums);
    writeFileSync(adtofPath, adtof);

    const result = spawnSync(
      process.execPath,
      [script, "--drums", drumsPath, "--adtof", adtofPath, "--out", out],
      { cwd: demo, encoding: "utf8" },
    );
    assert.equal(result.status, 0, result.stderr || result.stdout);

    const text = readFileSync(out, "utf8");
    const generated = JSON.parse(text);
    const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");

    for (const [role, bytes] of [
      ["drums", drums],
      ["adtof", adtof],
    ]) {
      const entry = generated.models[role];
      assert.equal(entry.sha256, sha(bytes));
      assert.equal(entry.bytes, bytes.byteLength);
      assert.equal(entry.conversion.onnx.sha256, sha(bytes));
      assert.equal(entry.conversion.onnx.bytes, bytes.byteLength);
      assert.match(entry.conversion.sourceCheckpoint.sha256, /^[0-9a-f]{64}$/);
      assert.ok(entry.conversion.tool);
      assert.ok(entry.conversion.toolVersion);
      assert.ok(entry.upstreamLicence);
      assert.ok(entry.licenceUrl);
      assert.ok(entry.attribution);
      assert.ok(entry.trainingDataCaveat);
      assert.ok(entry.sourceUrl);
      assert.equal(entry.redistribution, "approved-noncommercial-alpha");
    }
    assert.equal(generated.models.drums.conversion.sourceCheckpoint.file, "drums-9619578f.pth");
    assert.equal(
      generated.models.adtof.conversion.sourceCheckpoint.indexSha256,
      "3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f",
    );

    // The page's parser ignores the extra provenance fields but still validates
    // the identity fields it consumes.
    const parsed = parseModelManifest(text);
    assert.equal(parsed.models.drums.sha256, sha(drums));
    assert.equal(parsed.models.adtof.bytes, adtof.byteLength);
    assert.equal(parsed.models.drums.label, "Open-Unmix drums core");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("model-manifest.mjs fails clearly for a missing model file", () => {
  const root = mkdtempSync(join(tmpdir(), "drum-manifest-"));
  try {
    const result = spawnSync(
      process.execPath,
      [script, "--drums", join(root, "absent.onnx"), "--out", join(root, "manifest.json")],
      { cwd: demo, encoding: "utf8" },
    );
    assert.equal(result.status, 1);
    assert.match(result.stderr, /drums model not found/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
