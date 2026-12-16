// Product taxonomy for ADTOF output, shared by peak picking and the MIDI writer.
//
// The canonical table lives in taxonomy.json so the Python evaluation tools can
// read exactly the same mapping. ADTOF's CY+RD class is an explicit merged
// cymbal, not a crash; its TT class stays a distinct generic tom.

import taxonomy from "./taxonomy.json" with { type: "json" };

export const TAXONOMY = taxonomy;
export const ADTOF_CLASSES = taxonomy.adtof_classes;
export const CLASS_LABELS = ADTOF_CLASSES.map((entry) => entry.label);
export const CLASS_PITCHES = ADTOF_CLASSES.map((entry) => entry.gm_pitch);
export const CLASS_INSTRUMENTS = ADTOF_CLASSES.map((entry) => entry.product);
export const PRODUCT_CLASSES = taxonomy.product_classes;

const BY_PITCH = new Map(ADTOF_CLASSES.map((entry) => [entry.gm_pitch, entry]));

export function classForIndex(index) {
  const entry = ADTOF_CLASSES[index];
  if (!entry) throw new Error(`unknown ADTOF class index ${index}`);
  return entry;
}

/** Product class for a GM drum pitch, or undefined for an unrelated key. */
export function instrumentForPitch(pitch) {
  return BY_PITCH.get(pitch)?.product;
}

/** The documented GM key for a product class. */
export function pitchForInstrument(instrument) {
  const entry = ADTOF_CLASSES.find((candidate) => candidate.product === instrument);
  if (!entry) throw new Error(`unknown product instrument ${instrument}`);
  return entry.gm_pitch;
}
