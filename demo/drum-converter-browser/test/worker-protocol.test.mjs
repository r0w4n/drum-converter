// Worker message protocol: progress clamping, validation, error mapping and
// the cancel/partial/result message shapes the page and worker exchange.

import assert from "node:assert/strict";
import test from "node:test";

import {
  MESSAGE,
  PROTOCOL_VERSION,
  STAGE,
  cancelMessage,
  clampFraction,
  errorMessage,
  isMessage,
  partialMessage,
  progressMessage,
  resultMessage,
  runMessage,
  stageLabel,
} from "../src/worker-protocol.js";

test("run and cancel messages carry a job id and protocol version", () => {
  const run = runMessage("job-1", { nSamples: 10 });
  assert.deepEqual(run, {
    type: MESSAGE.RUN,
    version: PROTOCOL_VERSION,
    id: "job-1",
    payload: { nSamples: 10 },
  });
  assert.deepEqual(cancelMessage("job-1"), {
    type: MESSAGE.CANCEL,
    version: PROTOCOL_VERSION,
    id: "job-1",
  });
  assert.ok(isMessage(run, MESSAGE.RUN));
  assert.ok(isMessage(cancelMessage("job-1"), MESSAGE.CANCEL));
});

test("progress fractions are clamped and labelled by stage", () => {
  assert.equal(clampFraction(-1), 0);
  assert.equal(clampFraction(2), 1);
  assert.equal(clampFraction(Number.NaN), 0);
  assert.equal(clampFraction(0.4), 0.4);

  const message = progressMessage("job-1", STAGE.SEPARATION, 1.5, "4/4 chunks");
  assert.equal(message.fraction, 1);
  assert.equal(message.detail, "4/4 chunks");
  assert.equal(stageLabel(STAGE.SEPARATION), "Separating drums (chunked)");
  assert.equal(stageLabel("unknown-stage"), "unknown-stage");
});

test("partial and result messages are distinguishable and carry payloads", () => {
  const partial = partialMessage("job-1", STAGE.SEPARATION, { drumlessWav: new Uint8Array([1]) });
  const result = resultMessage("job-1", { exports: { drumsMidi: new Uint8Array([2]) } });
  assert.equal(partial.type, MESSAGE.PARTIAL);
  assert.equal(result.type, MESSAGE.RESULT);
  assert.ok(isMessage(partial));
  assert.ok(isMessage(result));
  assert.equal(isMessage(partial, MESSAGE.RESULT), false);
});

test("malformed messages are rejected", () => {
  assert.equal(isMessage(null), false);
  assert.equal(isMessage({ type: MESSAGE.RUN, id: "job-1", version: 999 }), false);
  assert.equal(isMessage({ type: MESSAGE.RUN, version: PROTOCOL_VERSION }), false);
  assert.equal(isMessage({ type: "bogus", id: "job-1", version: PROTOCOL_VERSION }), false);
});

test("errors are serialized with a name and message", () => {
  const message = errorMessage("job-1", new DOMException("cancelled", "AbortError"));
  assert.equal(message.type, MESSAGE.ERROR);
  assert.equal(message.name, "AbortError");
  assert.equal(message.message, "cancelled");
  assert.equal(errorMessage("job-1", "plain failure").message, "plain failure");
});
