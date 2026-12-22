// Product limits for a device support decision.
//
// These are targets carried from ADR-0003 and the DC13 issue, not measurements.
// Every check in validate.mjs compares a measured value with one of them and
// reports a boundary explicitly. A size unit called "MB" by the product budget
// is treated as MiB here (the repository reports binary sizes), and that choice
// is stated in the record so a later decision can change it deliberately.

export const LIMITS = Object.freeze({
  /** First-result models: every model needed before the first usable result. */
  firstResultModelBytes: 50 * 1024 * 1024,
  /** WASM linear memory high-water mark, per device class. */
  wasmBytes: Object.freeze({
    desktop: 1024 * 1024 * 1024,
    mobile: 512 * 1024 * 1024,
  }),
  /** Separation wall time per minute of input audio. */
  separationSecondsPerMinute: 30,
  /** Total conversion time is strictly less than this for a 180 s input. */
  total180SecondsExclusive: 90,
  /** A failed optional provider is tried at most this many times. */
  maxProviderAttempts: 2,
});

export const DEVICE_CLASSES = Object.freeze(["desktop", "mobile"]);

export function wasmLimitFor(deviceClass) {
  return LIMITS.wasmBytes[deviceClass] ?? null;
}
