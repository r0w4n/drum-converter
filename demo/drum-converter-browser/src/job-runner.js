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
    if (worker) {
      // Detach first: a terminated worker must not deliver late messages to
      // this job's callbacks (the app may already be showing a newer result).
      worker.onmessage = null;
      worker.onerror = null;
      worker.terminate();
    }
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

  /**
   * Replace the active job with a new one. The previous worker is terminated
   * before the new one starts, so a late message from the superseded run can
   * never reach the callbacks or replace the current output.
   */
  function retry(id, payload, transfer = []) {
    if (worker) terminate();
    return start(id, payload, transfer);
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
    retry,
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
