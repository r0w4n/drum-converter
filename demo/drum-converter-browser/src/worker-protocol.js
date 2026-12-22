// Message protocol between the page and the pipeline Web Worker.
//
// The protocol is intentionally small: one job at a time, identified by `id`.
// Progress and partial results flow worker -> page; run and cancel flow
// page -> worker. Cancellation in the page terminates the worker, and the
// worker also checks an abort flag between chunks so a graceful cancel works
// when it is not mid-inference.

export const PROTOCOL_VERSION = 1;

export const MESSAGE = Object.freeze({
  RUN: "run",
  CANCEL: "cancel",
  PROGRESS: "progress",
  PARTIAL: "partial",
  RESULT: "result",
  ERROR: "error",
  CANCELLED: "cancelled",
});

export const STAGE = Object.freeze({
  LOAD_SEPARATION: "load-separation",
  SEPARATION: "separation",
  AUDITION: "audition",
  DRUMLESS_EXPORT: "drumless-export",
  LOAD_ADTOF: "load-adtof",
  DRUM_FEATURES: "drum-features",
  DRUM_INFERENCE: "drum-inference",
  MIXTURE_FEATURES: "mixture-features",
  MIXTURE_INFERENCE: "mixture-inference",
  MIDI_EXPORT: "midi-export",
});

export const STAGE_LABELS = Object.freeze({
  [STAGE.LOAD_SEPARATION]: "Loading Open-Unmix drums model",
  [STAGE.SEPARATION]: "Separating drums (chunked)",
  [STAGE.AUDITION]: "Separating the audition passage",
  [STAGE.DRUMLESS_EXPORT]: "Encoding drumless WAV",
  [STAGE.LOAD_ADTOF]: "Loading ADTOF model",
  [STAGE.DRUM_FEATURES]: "Extracting features from the drum stem",
  [STAGE.DRUM_INFERENCE]: "Transcribing the drum stem (chunked)",
  [STAGE.MIXTURE_FEATURES]: "Extracting features from the mixture",
  [STAGE.MIXTURE_INFERENCE]: "Transcribing the mixture (chunked)",
  [STAGE.MIDI_EXPORT]: "Writing MIDI",
});

export function clampFraction(value) {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

export function stageLabel(stage) {
  return STAGE_LABELS[stage] || String(stage);
}

export function runMessage(id, payload) {
  return { type: MESSAGE.RUN, version: PROTOCOL_VERSION, id, payload };
}

export function cancelMessage(id) {
  return { type: MESSAGE.CANCEL, version: PROTOCOL_VERSION, id };
}

export function progressMessage(id, stage, fraction, detail = "") {
  return {
    type: MESSAGE.PROGRESS,
    version: PROTOCOL_VERSION,
    id,
    stage,
    fraction: clampFraction(fraction),
    detail,
  };
}

export function partialMessage(id, stage, payload) {
  return { type: MESSAGE.PARTIAL, version: PROTOCOL_VERSION, id, stage, payload };
}

export function resultMessage(id, payload) {
  return { type: MESSAGE.RESULT, version: PROTOCOL_VERSION, id, payload };
}

export function cancelledMessage(id) {
  return { type: MESSAGE.CANCELLED, version: PROTOCOL_VERSION, id };
}

export function errorMessage(id, error) {
  return {
    type: MESSAGE.ERROR,
    version: PROTOCOL_VERSION,
    id,
    name: error?.name || "Error",
    message: String(error?.message || error),
  };
}

/** Structural validation for messages received from the other side. */
export function isMessage(value, expectedType = null) {
  if (!value || typeof value !== "object") return false;
  if (typeof value.type !== "string" || typeof value.id !== "string") return false;
  if (value.version !== PROTOCOL_VERSION) return false;
  if (expectedType) return value.type === expectedType;
  return Object.values(MESSAGE).includes(value.type);
}
