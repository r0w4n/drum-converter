// Page cancellation wiring: the Cancel button (the click a touch produces),
// Escape while a worker job is active, and Escape during preflight/decode
// before a worker exists.
//
// Synthetic event targets stand in for the DOM and a fake worker stands in for
// the pipeline worker, so no browser, audio asset or ONNX session is needed.

import assert from "node:assert/strict";
import test from "node:test";

import { createCancelControl } from "../src/cancel-control.js";
import { createJobRunner } from "../src/job-runner.js";
import { STAGE, cancelMessage, progressMessage } from "../src/worker-protocol.js";

class FakeWorker {
  constructor() {
    this.posted = [];
    this.terminated = false;
    this.onmessage = null;
    this.onerror = null;
  }

  postMessage(message) {
    this.posted.push(message);
  }

  terminate() {
    this.terminated = true;
  }

  emit(message) {
    this.onmessage?.({ data: message });
  }
}

class FakeTarget {
  constructor() {
    this.listeners = new Map();
  }

  addEventListener(type, listener) {
    const listeners = this.listeners.get(type) || [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }

  dispatch(type, event = {}) {
    for (const listener of this.listeners.get(type) || []) listener(event);
    return event;
  }
}

function escapeEvent() {
  return {
    code: "Escape",
    defaultPrevented: false,
    preventDefault() {
      this.defaultPrevented = true;
    },
  };
}

function setup({ runner = null, controller = null } = {}) {
  const button = new FakeTarget();
  const keyTarget = new FakeTarget();
  const cancelled = [];
  const control = createCancelControl({
    getRunner: () => runner,
    getController: () => controller,
    onCancel: () => cancelled.push("cancelled"),
    button,
    keyTarget,
  });
  return { control, button, keyTarget, cancelled };
}

function activeJob(id) {
  const workers = [];
  const late = [];
  const runner = createJobRunner({
    spawnWorker: () => {
      const worker = new FakeWorker();
      workers.push(worker);
      return worker;
    },
    onProgress: (message) => late.push(message),
    onResult: () => late.push({ type: "result" }),
  });
  runner.start(id, {});
  return { runner, worker: workers.at(-1), late };
}

test("a Cancel click during a job terminates the worker and ignores late messages", () => {
  const { runner, worker, late } = activeJob("job-touch");
  const controller = new AbortController();
  const { button, cancelled } = setup({ runner, controller });

  button.dispatch("click");

  assert.equal(worker.terminated, true);
  assert.equal(runner.active, false);
  assert.equal(controller.signal.aborted, true);
  assert.deepEqual(worker.posted.at(-1), cancelMessage("job-touch"));
  assert.deepEqual(cancelled, ["cancelled"]);

  worker.emit(progressMessage("job-touch", STAGE.SEPARATION, 0.5));
  assert.deepEqual(late, []);
});

test("Escape during a job cancels it once and prevents the browser default", () => {
  const { runner, worker, late } = activeJob("job-key");
  const controller = new AbortController();
  const { keyTarget, cancelled } = setup({ runner, controller });

  const event = keyTarget.dispatch("keydown", escapeEvent());

  assert.equal(event.defaultPrevented, true);
  assert.equal(worker.terminated, true);
  assert.equal(runner.active, false);
  assert.equal(controller.signal.aborted, true);
  assert.deepEqual(cancelled, ["cancelled"]);

  worker.emit(progressMessage("job-key", STAGE.SEPARATION, 0.5));
  assert.deepEqual(late, []);
});

test("Escape during preflight/decode aborts the controller before a worker exists", () => {
  const controller = new AbortController();
  const { keyTarget, cancelled } = setup({ controller });

  const event = keyTarget.dispatch("keydown", escapeEvent());

  assert.equal(event.defaultPrevented, true);
  assert.equal(controller.signal.aborted, true);
  assert.deepEqual(cancelled, ["cancelled"]);
});

test("a Cancel click during preflight/decode aborts the controller too", () => {
  const controller = new AbortController();
  const { button, cancelled } = setup({ controller });

  button.dispatch("click");

  assert.equal(controller.signal.aborted, true);
  assert.deepEqual(cancelled, ["cancelled"]);
});

test("Escape with nothing active leaves the audition keyboard shortcuts alone", () => {
  const { keyTarget, cancelled } = setup();

  const escape = keyTarget.dispatch("keydown", escapeEvent());
  const space = keyTarget.dispatch("keydown", { code: "Space" });

  assert.equal(escape.defaultPrevented, false);
  assert.equal(space.defaultPrevented, undefined);
  assert.deepEqual(cancelled, []);
});
