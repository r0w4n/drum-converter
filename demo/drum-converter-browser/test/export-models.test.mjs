// Export script guard: valid shell syntax and a documented, side-effect-free help path.
// The real export needs checkpoints, Python environments and network access, so it
// is exercised by the owner workflow, not by this unit test.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const demo = fileURLToPath(new URL("..", import.meta.url));
const script = join(demo, "tools", "export-models.sh");

test("export-models.sh has valid syntax", () => {
  const result = spawnSync("bash", ["-n", script], { cwd: demo, encoding: "utf8" });
  assert.equal(result.status, 0, result.stderr);
});

test("export-models.sh --help documents the owner workflow without installing anything", () => {
  const result = spawnSync("bash", [script, "--help"], { cwd: demo, encoding: "utf8" });
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /export-models\.sh --out/);
  assert.match(result.stdout, /--check/);
  assert.match(result.stdout, /drums-core\.onnx/);
  assert.match(result.stdout, /adtof\.onnx/);
});
