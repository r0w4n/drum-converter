// The product taxonomy is one table for peak picking, the MIDI writer and the
// Python evaluation tools. These tests pin the class semantics.

import assert from "node:assert/strict";
import test from "node:test";

import {
  CLASS_INSTRUMENTS,
  CLASS_LABELS,
  CLASS_PITCHES,
  PRODUCT_CLASSES,
  TAXONOMY,
  classForIndex,
  instrumentForPitch,
  pitchForInstrument,
} from "../src/adtof/taxonomy.js";
import { pickOnsets } from "../src/adtof/peak-picking.js";
import { resolveOnsetPitch, writeMidi } from "../src/adtof/midi.js";

test("ADTOF classes map to the documented product taxonomy", () => {
  assert.deepEqual(CLASS_LABELS, ["BD", "SD", "TT", "HH", "CY+RD"]);
  assert.deepEqual(CLASS_PITCHES, [35, 38, 47, 42, 49]);
  assert.deepEqual(CLASS_INSTRUMENTS, ["kick", "snare", "tom", "hihat", "cymbal"]);
  assert.deepEqual(PRODUCT_CLASSES, ["kick", "snare", "hihat", "tom", "cymbal"]);
});

test("the cymbal class is explicitly merged, not relabelled crash", () => {
  const cymbal = classForIndex(4);
  assert.equal(cymbal.label, "CY+RD");
  assert.equal(cymbal.product, "cymbal");
  assert.equal(cymbal.gm_pitch, 49);
  assert.match(TAXONOMY.cymbal_policy, /merged-cymbal|merged cymbal/i);
  assert.equal(TAXONOMY.reference_aliases.crash, "cymbal");
  assert.equal(TAXONOMY.reference_aliases.ride, "cymbal");
  assert.equal(instrumentForPitch(49), "cymbal");
  assert.equal(pitchForInstrument("cymbal"), 49);
});

test("tom is a distinct generic class and is never folded away", () => {
  const tom = classForIndex(2);
  assert.equal(tom.label, "TT");
  assert.equal(tom.product, "tom");
  assert.equal(tom.gm_pitch, 47);
  assert.match(TAXONOMY.tom_policy, /never suppressed|kept/i);
  assert.equal(instrumentForPitch(47), "tom");
});

test("the MIDI writer takes its pitch from the taxonomy when a class is present", () => {
  assert.equal(resolveOnsetPitch({ time: 0, classIndex: 4 }), 49);
  assert.equal(resolveOnsetPitch({ time: 0, classIndex: 2, pitch: 47 }), 47);
  assert.throws(() => resolveOnsetPitch({ time: 0, classIndex: 2, pitch: 49 }));
  assert.throws(() => resolveOnsetPitch({ time: 0, classIndex: 99 }));

  const midi = writeMidi(
    [
      { time: 0, classIndex: 4, instrument: "cymbal" },
      { time: 0.5, classIndex: 2, instrument: "tom" },
    ],
    { velocity: 100 },
  );
  const bytes = [...midi];
  assert.ok(bytes.some((byte, index) => byte === 0x99 && bytes[index + 1] === 49 && bytes[index + 2] === 100));
  assert.ok(bytes.some((byte, index) => byte === 0x99 && bytes[index + 1] === 47 && bytes[index + 2] === 100));
});

test("peak picking emits the product instrument with the merged cymbal pitch", () => {
  const frames = 5;
  const activations = new Float32Array(frames * 5);
  activations[2 * 5 + 4] = 0.9; // CY+RD
  activations[2 * 5 + 2] = 0.9; // TT
  const detected = pickOnsets(activations, frames);
  assert.deepEqual(
    detected.map((onset) => [onset.label, onset.instrument, onset.pitch]),
    [
      ["TT", "tom", 47],
      ["CY+RD", "cymbal", 49],
    ],
  );
});
