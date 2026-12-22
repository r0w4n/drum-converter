// Page cancellation wiring for the Cancel button and the Escape key.
//
// The control is DOM-free: the page passes real event targets and state
// accessors, while tests pass synthetic targets and a fake worker. Cancelling
// terminates the active job runner (so late worker messages are ignored) and
// aborts preflight or decode work that has no runner yet.

export function createCancelControl({
  getRunner = () => null,
  getController = () => null,
  onCancel = () => {},
  button = null,
  keyTarget = null,
} = {}) {
  /**
   * Cancel whatever is active: the pipeline worker, preflight/decode, or both.
   * Returns false when there is nothing to cancel, so keyboard shortcuts keep
   * working when the page is idle.
   */
  function cancel() {
    const runner = getRunner();
    const controller = getController();
    if (!runner && !controller) return false;
    runner?.cancel();
    controller?.abort();
    onCancel();
    return true;
  }

  function handleKeydown(event) {
    if (event?.code !== "Escape") return false;
    if (!getRunner() && !getController()) return false;
    event.preventDefault?.();
    cancel();
    return true;
  }

  // A touch on the button produces a click, so one listener covers both.
  button?.addEventListener?.("click", cancel);
  keyTarget?.addEventListener?.("keydown", handleKeydown);

  return { cancel, handleKeydown };
}
