// Page-side lifecycle of one pipeline Web Worker job.
//
// Owns the worker, validates and dispatches messages to callbacks, and
// terminates the worker on result, error, cancelled or cancel. It has no DOM
// access, so the progress/cancel/error flow is testable with a fake worker.

import { MESSAGE, cancelMessage, isMessage, runMessage } from "./worker-protocol.js";

const noop = () => {};

export function createJobRunner({
  spawnWorker,
  onProgress = noop,
  onPartial = noop,
  onResult = noop,
  onError = noop,
  onCancelled = noop,
} = {}) {
  if (typeof spawnWorker !== "function") throw new TypeError("spawnWorker is required");

  let worker = null;
  let jobId = null;

  function terminate() {
    worker?.terminate();
    worker = null;
    jobId = null;
  }

  function handleMessage(message) {
    if (!worker || !isMessage(message) || message.id !== jobId) return false;
    switch (message.type) {
      case MESSAGE.PROGRESS:
        onProgress(message);
        return true;
      case MESSAGE.PARTIAL:
        onPartial(message);
        return true;
      case MESSAGE.RESULT:
        onResult(message);
        terminate();
        return true;
      case MESSAGE.ERROR:
        onError(message);
        terminate();
        return true;
      case MESSAGE.CANCELLED:
        onCancelled(message);
        terminate();
        return true;
      default:
        return false;
    }
  }

  function handleWorkerError(event) {
    if (!worker) return false;
    onError({
      name: "WorkerError",
      message: event?.message || "The pipeline worker failed.",
    });
    terminate();
    return true;
  }

  function start(id, payload, transfer = []) {
    if (worker) throw new Error("a pipeline job is already running");
    jobId = id;
    worker = spawnWorker();
    worker.onmessage = (event) => handleMessage(event?.data);
    worker.onerror = (event) => handleWorkerError(event);
    worker.postMessage(runMessage(id, payload), transfer);
    return worker;
  }

  function cancel() {
    if (!worker) return false;
    const id = jobId;
    worker.postMessage(cancelMessage(id));
    terminate();
    onCancelled({ id });
    return true;
  }

  return {
    start,
    cancel,
    terminate,
    handleMessage,
    handleWorkerError,
    get active() {
      return worker !== null;
    },
    get jobId() {
      return jobId;
    },
  };
}
