// What a conversion can do with the models that are actually available.
//
// Separation is the only required model: the drumless backing is a useful
// product on its own. ADTOF only adds the drum chart, so a missing or failed
// transcription model must not block the run or discard the backing.
//
// Pure and dependency-free so the page's decision can be unit tested without a
// browser, ONNX or model weights.

import {
  TRANSCRIPTION_MODE,
  transcriptionModeFor,
} from "./transcription.js";

/**
 * @param {object} [options]
 * @param {boolean} [options.separationAvailable]
 * @param {boolean} [options.adtofAvailable]
 * @param {boolean} [options.compareMixture] explicit research comparator
 */
export function planConversion({
  separationAvailable = false,
  adtofAvailable = false,
  compareMixture = false,
} = {}) {
  if (!separationAvailable) {
    return {
      canRun: false,
      chart: false,
      mode: null,
      warning: "The Open-Unmix drums model is required before a conversion can start.",
    };
  }
  if (!adtofAvailable) {
    return {
      canRun: true,
      chart: false,
      mode: null,
      warning:
        "ADTOF is unavailable: the drumless backing will still be exported, without a drum chart.",
    };
  }
  return {
    canRun: true,
    chart: true,
    mode: transcriptionModeFor({ compareMixture }),
    warning: null,
  };
}

/** Whether the page needs to prepare the mono mixture for transcription. */
export function needsMixtureInput(plan) {
  return plan?.mode === TRANSCRIPTION_MODE.COMPARISON;
}
