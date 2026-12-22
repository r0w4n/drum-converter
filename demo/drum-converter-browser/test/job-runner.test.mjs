// Page-side worker lifecycle: the app-level progress -> partial -> result
// sequence, cancellation terminating the worker, and error surfacing.
//
// A fake worker stands in for the real pipeline worker, so no browser, ONNX
// session or model weights are needed.

import assert from "node:assert/strict";
import test from "node:test";

import { createJobRunner } from "../src/job-runner.js";
import {
  MESSAGE,
  PROTOCOL_VERSION,
  STAGE,
  cancelMessage,
  errorMessage,
  partialMessage,
  progressMessage,
  resultMessage,
} from "../src/worker-protocol.js";

class FakeWorker {
  constructor() {
    this.posted = [];
    this.transfers = [];
    this.terminated = false;
    this.onmessage = null;
    this.onerror = null;
  }

  postMessage(message, transfer = []) {
    this.posted.push(message);
    this.transfers.push(transfer);
  }

  terminate() {
    this.terminated = true;
  }

  emit(message) {
    this.onmessage?.({ data: message });
  }
}

function setup(handlers = {}) {
  const workers = [];
  const runner = createJobRunner({
    spawnWorker: () => {
      const worker = new FakeWorker();
      workers.push(worker);
      return worker;
    },
    ...handlers,
  });
  return { runner, workers, worker: () => workers.at(-1) };
}

test("progress, partial and result flow through the runner and terminate the worker", () => {
  const seen = [];
  const { runner, worker } = setup({
    onProgress: (message) => seen.push(["progress", message.stage, message.fraction]),
    onPartial: (message) => seen.push(["partial", message.payload.drumlessWav.length]),
    onResult: (message) => seen.push(["result", message.payload.exports.drumsMidi.length]),
    onError: (message) => seen.push(["error", message.message]),
  });

  const transfer = [new ArrayBuffer(8)];
  runner.start("job-1", { nSamples: 4 }, transfer);
  const fake = worker();

  assert.equal(runner.active, true);
  assert.equal(runner.jobId, "job-1");
  assert.equal(fake.posted.length, 1);
  assert.deepEqual(fake.posted[0], {
    type: MESSAGE.RUN,
    version: PROTOCOL_VERSION,
    id: "job-1",
    payload: { nSamples: 4 },
  });
  assert.deepEqual(fake.transfers[0], transfer);

  fake.emit(progressMessage("job-1", STAGE.SEPARATION, 0.5, "1/2 chunks"));
  fake.emit(partialMessage("job-1", STAGE.SEPARATION, { drumlessWav: new Uint8Array([1, 2]) }));
  fake.emit(resultMessage("job-1", { exports: { drumsMidi: new Uint8Array([3]) } }));

  assert.deepEqual(seen, [
    ["progress", STAGE.SEPARATION, 0.5],
    ["partial", 2],
    ["result", 1],
  ]);
  assert.equal(fake.terminated, true);
  assert.equal(fake.onmessage, null, "late worker messages have no listener after termination");
  assert.equal(fake.onerror, null);
  assert.equal(runner.active, false);
  assert.equal(runner.jobId, null);
});

test("cancel posts a cancel message, terminates the worker and ignores late messages", () => {
  let cancelled = 0;
  let progress = 0;
  const { runner, worker } = setup({
    onCancelled: () => {
      cancelled += 1;
    },
    onProgress: () => {
      progress += 1;
    },
  });
  runner.start("job-2", {});
  const fake = worker();

  assert.equal(runner.cancel(), true);
  assert.deepEqual(fake.posted[1], cancelMessage("job-2"));
  assert.equal(fake.terminated, true);
  assert.equal(cancelled, 1);
  assert.equal(runner.active, false);

  fake.emit(progressMessage("job-2", STAGE.SEPARATION, 0.5));
  assert.equal(progress, 0);
  assert.equal(runner.cancel(), false);
});

test("worker-reported errors are surfaced and terminate the worker", () => {
  const errors = [];
  const { runner, worker } = setup({ onError: (message) => errors.push(message) });
  runner.start("job-3", {});
  const fake = worker();

  fake.emit(errorMessage("job-3", new Error("separation failed")));

  assert.equal(errors.length, 1);
  assert.equal(errors[0].type, MESSAGE.ERROR);
  assert.equal(errors[0].message, "separation failed");
  assert.equal(fake.terminated, true);
  assert.equal(runner.active, false);
});

test("worker script errors surface through onerror and terminate the worker", () => {
  const errors = [];
  const { runner, worker } = setup({ onError: (message) => errors.push(message) });
  runner.start("job-4", {});
  const fake = worker();

  fake.onerror?.({ message: "module failed to load" });
  assert.equal(errors[0].name, "WorkerError");
  assert.equal(errors[0].message, "module failed to load");
  assert.equal(fake.terminated, true);

  const { runner: second, worker: secondWorker } = setup({ onError: (message) => errors.push(message) });
  second.start("job-5", {});
  secondWorker().onerror?.({});
  assert.equal(errors.at(-1).message, "The pipeline worker failed.");
});

test("messages with a stale id or the wrong protocol version are ignored", () => {
  let progress = 0;
  const { runner, worker } = setup({ onProgress: () => { progress += 1; } });
  runner.start("job-6", {});
  const fake = worker();

  fake.emit(progressMessage("job-other", STAGE.SEPARATION, 0.5));
  fake.emit({ type: MESSAGE.PROGRESS, id: "job-6", version: 999, stage: STAGE.SEPARATION });
  fake.emit({ type: "bogus", id: "job-6", version: PROTOCOL_VERSION });
  assert.equal(progress, 0);
  assert.equal(runner.active, true);

  fake.emit(progressMessage("job-6", STAGE.SEPARATION, 0.5));
  assert.equal(progress, 1);
});

test("a second job cannot start while one is active", () => {
  const { runner } = setup();
  runner.start("job-7", {});
  assert.throws(() => runner.start("job-8", {}), /already running/);
});

test("a partial backing survives a later worker failure", () => {
  const partials = [];
  const errors = [];
  const { runner, worker } = setup({
    onPartial: (message) => partials.push(message.payload.drumlessWav),
    onError: (message) => errors.push(message.message),
  });
  runner.start("job-partial", {});
  const fake = worker();

  fake.emit(partialMessage("job-partial", STAGE.SEPARATION, { drumlessWav: new Uint8Array([7, 8]) }));
  fake.emit(errorMessage("job-partial", new Error("transcription failed")));

  assert.equal(partials.length, 1, "the already delivered backing is not retracted");
  assert.deepEqual([...partials[0]], [7, 8]);
  assert.deepEqual(errors, ["transcription failed"]);
  assert.equal(runner.active, false);
});

test("retry supersedes the active run and its late messages never replace the new output", () => {
  const results = [];
  const partials = [];
  const progress = [];
  const { runner, workers } = setup({
    onResult: (message) => results.push(message.payload.exports.drumsMidi),
    onPartial: (message) => partials.push(message.payload.drumlessWav),
    onProgress: (message) => progress.push(message.id),
  });
  runner.start("job-old", {});
  const oldWorker = workers.at(-1);

  runner.retry("job-new", {});
  const newWorker = workers.at(-1);
  assert.notEqual(oldWorker, newWorker);
  assert.equal(oldWorker.terminated, true, "the superseded worker is terminated before the retry");
  assert.equal(runner.jobId, "job-new");

  // A late message from the superseded worker must not reach the callbacks.
  oldWorker.emit(progressMessage("job-old", STAGE.SEPARATION, 0.5));
  oldWorker.emit(partialMessage("job-old", STAGE.SEPARATION, { drumlessWav: new Uint8Array([9]) }));
  oldWorker.emit(resultMessage("job-old", { exports: { drumsMidi: new Uint8Array([1]) } }));
  assert.deepEqual(progress, []);
  assert.deepEqual(partials, []);
  assert.deepEqual(results, []);

  newWorker.emit(progressMessage("job-new", STAGE.SEPARATION, 0.5));
  newWorker.emit(partialMessage("job-new", STAGE.SEPARATION, { drumlessWav: new Uint8Array([4]) }));
  newWorker.emit(resultMessage("job-new", { exports: { drumsMidi: new Uint8Array([2]) } }));
  assert.deepEqual(progress, ["job-new"]);
  assert.deepEqual(partials.map((bytes) => [...bytes]), [[4]]);
  assert.equal(results.length, 1);
  assert.deepEqual([...results[0]], [2]);
});

test("a worker that dies can be retried without keeping the failed worker", () => {
  const errors = [];
  const { runner, workers } = setup({ onError: (message) => errors.push(message) });
  runner.start("job-dead", {});
  workers.at(-1).onerror?.({ message: "worker crashed" });
  assert.equal(runner.active, false);
  assert.equal(errors.length, 1);

  runner.retry("job-recovered", {});
  assert.equal(runner.jobId, "job-recovered");
  assert.equal(runner.active, true);
  assert.equal(workers.length, 2);
});
