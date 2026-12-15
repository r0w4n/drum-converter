// Prerequisite and download checks for the browser smoke test, without
// Chromium or model weights.

import assert from "node:assert/strict";
import test from "node:test";

import { downloadProblems, expectedOnsetRows, prerequisiteState } from "../tools/smoke-config.mjs";

const models = (drums, adtof) => [
  { label: "Open-Unmix drums core", path: "model/drums-core.onnx", present: drums },
  { label: "ADTOF", path: "model/adtof.onnx", present: adtof },
];

test("missing dependencies fail with an install hint", () => {
  const state = prerequisiteState({
    nodeModules: false,
    models: models(true, true),
    allowMissingModels: true,
  });
  assert.equal(state.ok, false);
  assert.match(state.error, /npm install/);
});

test("missing models fail unless the partial mode is requested", () => {
  const required = prerequisiteState({
    nodeModules: true,
    models: models(false, true),
  });
  assert.equal(required.ok, false);
  assert.deepEqual(required.missing, ["Open-Unmix drums core (model/drums-core.onnx)"]);
  assert.match(required.error, /--allow-missing-models/);

  const partial = prerequisiteState({
    nodeModules: true,
    models: models(false, true),
    allowMissingModels: true,
  });
  assert.equal(partial.ok, true);
  assert.equal(partial.mode, "partial (--allow-missing-models)");
});

test("both models present selects the full run", () => {
  const state = prerequisiteState({ nodeModules: true, models: models(true, true) });
  assert.equal(state.ok, true);
  assert.equal(state.mode, "full");
  assert.deepEqual(state.missing, []);
});

test("download validation accepts WAV and MIDI signatures", () => {
  assert.deepEqual(
    downloadProblems(
      { download: "clip-drumless.wav", bytes: 12, magic: "RIFF", format: "WAVE" },
      { extension: ".wav", magic: "RIFF", format: "WAVE" },
    ),
    [],
  );
  assert.deepEqual(
    downloadProblems(
      { download: "clip-drums.mid", bytes: 12, magic: "MThd", format: "MThd" },
      { extension: ".mid", magic: "MThd" },
    ),
    [],
  );
});

test("download validation reports wrong names, empty blobs and bad signatures", () => {
  const problems = downloadProblems(
    { download: "clip.mid", bytes: 0, magic: "NOPE", format: "NOPE" },
    { extension: ".wav", magic: "RIFF", format: "WAVE" },
  );
  assert.equal(problems.length, 4);
  assert.deepEqual(
    downloadProblems(undefined, { extension: ".mid", magic: "MThd" }).length,
    3,
  );
});

test("onset row count is parsed and capped at the table limit", () => {
  assert.equal(expectedOnsetRows("12 onsets on the drum stem; 8 on the mixture"), 20);
  assert.equal(
    expectedOnsetRows("400 onsets on the drum stem (BD 400); 400 on the mixture (BD 400)"),
    500,
  );
  assert.equal(expectedOnsetRows("not a summary"), null);
});
