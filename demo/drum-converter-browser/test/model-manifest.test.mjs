// Model manifest parsing and integrity checks. Uses synthetic bytes only: no
// ONNX weights are needed or committed.

import assert from "node:assert/strict";
import test from "node:test";

import {
  ModelIntegrityError,
  loadModelManifest,
  parseModelManifest,
  sha256Hex,
  verifyModelIdentity,
} from "../src/model-manifest.js";

const ABC = new TextEncoder().encode("abc");
const ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

const manifest = (models = { drums: { sha256: ABC_SHA256, bytes: 3 } }) =>
  JSON.stringify({ version: 1, models });

test("sha256Hex matches the known vector for abc", async () => {
  assert.equal(await sha256Hex(ABC), ABC_SHA256);
});

test("parseModelManifest accepts a valid manifest and lowercases hashes", () => {
  const parsed = parseModelManifest(manifest({ drums: { sha256: ABC_SHA256.toUpperCase() } }));
  assert.equal(parsed.version, 1);
  assert.equal(parsed.models.drums.sha256, ABC_SHA256);
});

test("parseModelManifest rejects malformed manifests", () => {
  const cases = [
    ["not json", /not valid JSON/],
    [JSON.stringify({ version: 2, models: {} }), /version must be 1/],
    [JSON.stringify({ version: 1 }), /'models' object/],
    [manifest({ unknown: { sha256: ABC_SHA256 } }), /unknown role/],
    [manifest({ drums: { sha256: "abc" } }), /64-character/],
    [manifest({ drums: { sha256: ABC_SHA256, bytes: -1 } }), /byte size/],
  ];
  for (const [input, pattern] of cases) {
    assert.throws(() => parseModelManifest(input), pattern);
  }
});

test("verifyModelIdentity accepts matching bytes", async () => {
  const result = await verifyModelIdentity(ABC, { sha256: ABC_SHA256, bytes: 3 }, { role: "drums" });
  assert.deepEqual(result, { sha256: ABC_SHA256, bytes: 3 });
});

test("verifyModelIdentity rejects a checksum mismatch with an actionable error", async () => {
  await assert.rejects(
    () =>
      verifyModelIdentity(ABC, { sha256: "0".repeat(64) }, { role: "drums", label: "Open-Unmix" }),
    (error) => {
      assert.ok(error instanceof ModelIntegrityError);
      assert.equal(error.code, "mismatch");
      assert.equal(error.actual, ABC_SHA256);
      assert.match(error.message, /does not match/);
      assert.match(error.message, /not loaded/);
      return true;
    },
  );
});

test("verifyModelIdentity rejects a size mismatch before hashing", async () => {
  await assert.rejects(
    () => verifyModelIdentity(ABC, { sha256: ABC_SHA256, bytes: 4 }, { role: "adtof" }),
    /has 3 bytes but the manifest expects 4/,
  );
});

test("verifyModelIdentity explains how to create a missing manifest entry", async () => {
  await assert.rejects(
    () => verifyModelIdentity(ABC, null, { role: "adtof", manifestUrl: "./model/manifest.json" }),
    (error) => {
      assert.equal(error.code, "missing-entry");
      assert.match(error.message, /model-manifest\.mjs --adtof/);
      return true;
    },
  );
});

test("verifyModelIdentity rejects an unknown role", async () => {
  await assert.rejects(
    () => verifyModelIdentity(ABC, { sha256: ABC_SHA256 }, { role: "other" }),
    /unknown model role/,
  );
});

test("loadModelManifest treats a missing manifest as absent, not fatal", async () => {
  const missing = await loadModelManifest({
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  assert.equal(missing.manifest, null);
  assert.equal(missing.status, 404);

  const found = await loadModelManifest({
    fetchImpl: async () => ({ ok: true, status: 200, text: async () => manifest() }),
  });
  assert.equal(found.manifest.models.drums.sha256, ABC_SHA256);
});
