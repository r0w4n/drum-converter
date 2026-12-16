// Per-class onset peak picking over ADTOF's sigmoid activations.
//
// This is a deliberately simplified picker, NOT madmom's
// NotePeakPickingProcessor used by ADTOF: it applies the published per-class
// thresholds, a strict local-maximum test and a fixed 20 ms separation. It does
// not use madmom's moving-average normalisation or note combination, so onset
// counts can differ from the Python reference.

import { CLASS_INSTRUMENTS, CLASS_LABELS, CLASS_PITCHES } from "./taxonomy.js";

export { CLASS_INSTRUMENTS, CLASS_LABELS, CLASS_PITCHES };
export const CLASS_THRESHOLDS = [0.22, 0.24, 0.32, 0.22, 0.3];
export const FIXED_VELOCITY = 100; // ADTOF has no velocity head
export const MIN_SEPARATION_FRAMES = 2; // 20 ms at 100 fps

/**
 * @param {Float32Array} activations frames x numClasses, row-major
 * @param {number} frames
 * @param {{thresholds?: number[], minSeparationFrames?: number}} [options]
 * @returns {Array<{frame:number,time:number,classIndex:number,label:string,pitch:number,activation:number}>}
 */
export function pickOnsets(
  activations,
  frames,
  { thresholds = CLASS_THRESHOLDS, minSeparationFrames = MIN_SEPARATION_FRAMES } = {},
) {
  const classes = thresholds.length;
  const onsets = [];
  for (let c = 0; c < classes; c++) {
    let last = -Infinity;
    for (let t = 1; t < frames - 1; t++) {
      const value = activations[t * classes + c];
      if (value < thresholds[c]) continue;
      const previous = activations[(t - 1) * classes + c];
      const next = activations[(t + 1) * classes + c];
      if (value >= previous && value > next && t - last >= minSeparationFrames) {
        onsets.push({
          frame: t,
          time: t / 100,
          classIndex: c,
          label: CLASS_LABELS[c],
          instrument: CLASS_INSTRUMENTS[c],
          pitch: CLASS_PITCHES[c],
          activation: value,
        });
        last = t;
      }
    }
  }
  onsets.sort((a, b) => a.time - b.time || a.classIndex - b.classIndex);
  return onsets;
}
