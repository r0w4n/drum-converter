// Sample-to-beat anchors, derived interval tempos and explicit unknown grids.

import assert from "node:assert/strict";
import test from "node:test";

import { anchorsFromTempoEntries, createTempoMap } from "../src/tempo-map.js";

const RATE = 44100;

test("an empty grid is explicitly unknown, not an implicit 120 BPM", () => {
  const map = createTempoMap();
  assert.equal(map.known, false);
  assert.equal(map.beatAtSample(0), null);
  assert.equal(map.sampleAtBeat(0), null);
  assert.equal(map.tempoAtSample(0), null);
  assert.deepEqual(map.tempoEvents(), []);
  assert.equal(map.offsetSample, null);
});

test("monotone anchors derive each interval tempo", () => {
  // 44100 samples per beat is exactly 60 BPM; then 22050 samples per beat is 120.
  const map = createTempoMap({
    sampleRate: RATE,
    anchors: [
      { sample: 0, beat: 0 },
      { sample: 44100, beat: 1 },
      { sample: 66150, beat: 2 },
    ],
  });
  assert.equal(map.known, true);
  assert.deepEqual(
    map.tempoEvents().map((event) => Math.round(event.bpm * 1000) / 1000),
    [60, 120],
  );
  assert.equal(map.tempoAtSample(44100).bpm, 120);
  assert.equal(map.beatAtSample(44100), 1);
  assert.equal(map.sampleAtBeat(2), 66150);
  // Off-grid positions interpolate inside the owning interval only.
  assert.equal(map.beatAtSample(22050), 0.5);
  assert.equal(map.beatAtSample(55125), 1.5);
  assert.equal(map.sampleAtBeat(1.5), 55125);
});

test("pickup, first bar and changing metre are stored without moving samples", () => {
  const anchors = [
    { sample: 1000, beat: 0 }, // opening offset: the grid starts here
    { sample: 45100, beat: 1 },
    { sample: 89200, beat: 2 },
    { sample: 133300, beat: 3 },
    { sample: 177400, beat: 4 },
  ];
  const map = createTempoMap({
    sampleRate: RATE,
    anchors,
    timeSignatures: [
      { beat: 1, numerator: 4, denominator: 4 }, // pickup of one beat before bar 1
      { beat: 5, numerator: 3, denominator: 4 },
    ],
  });
  assert.deepEqual(map.anchors(), anchors, "anchors are stored unchanged");
  assert.equal(map.offsetSample, 1000);
  assert.equal(map.isPickup(0.5), true);
  assert.equal(map.isPickup(1), false);
  assert.deepEqual(
    map.timeSignatures(),
    [
      { beat: 1, numerator: 4, denominator: 4 },
      { beat: 5, numerator: 3, denominator: 4 },
    ],
  );
  const first = map.barAtBeat(1);
  assert.equal(first.barIndex, 0);
  assert.equal(first.beatInBar, 0);
  assert.equal(first.downbeat, true);
  const second = map.barAtBeat(2.5);
  assert.equal(second.barIndex, 0);
  assert.equal(second.beatInBar, 1.5);
  const third = map.barAtBeat(5);
  assert.equal(third.numerator, 3);
  assert.equal(third.barIndex, 1);
  assert.equal(third.beatInBar, 0);
});

test("duplicate, inverted and impossible anchors are rejected", () => {
  assert.throws(
    () =>
      createTempoMap({
        anchors: [
          { sample: 10, beat: 0 },
          { sample: 10, beat: 1 },
        ],
      }),
    /duplicates/,
  );
  assert.throws(
    () =>
      createTempoMap({
        anchors: [
          { sample: 10, beat: 0 },
          { sample: 20, beat: 0 },
        ],
      }),
    /duplicates/,
  );
  assert.throws(
    () =>
      createTempoMap({
        anchors: [
          { sample: 10, beat: 2 },
          { sample: 20, beat: 1 },
        ],
      }),
    /inverted/,
  );
  assert.throws(
    () =>
      createTempoMap({
        anchors: [
          { sample: 0, beat: 0 },
          { sample: 1, beat: 1000 },
        ],
        maxBpm: 400,
      }),
    /impossible tempo/,
  );
  assert.throws(
    () =>
      createTempoMap({
        timeSignatures: [
          { beat: 0, numerator: 4, denominator: 3 },
        ],
      }),
    /power of two/,
  );
  assert.throws(
    () =>
      createTempoMap({
        timeSignatures: [
          { beat: 1, numerator: 4, denominator: 4 },
          { beat: 1, numerator: 3, denominator: 4 },
        ],
      }),
    /strictly increasing/,
  );
});

test("tempo entries rebuild the same beat anchors by integration", () => {
  const entries = [
    { sample: 0, microsecondsPerQuarter: 500000 }, // 120 BPM
    { sample: 22050, microsecondsPerQuarter: 1000000 }, // 60 BPM
    { sample: 44100, microsecondsPerQuarter: 1000000 },
  ];
  const anchors = anchorsFromTempoEntries(entries, { sampleRate: RATE });
  assert.deepEqual(anchors, [
    { sample: 0, beat: 0 },
    { sample: 22050, beat: 1 },
    { sample: 44100, beat: 1.5 },
  ]);
  const map = createTempoMap({ sampleRate: RATE, anchors });
  assert.equal(Math.round(map.tempoAtSample(0).bpm), 120);
  assert.equal(Math.round(map.tempoAtSample(22050).bpm), 60);
});

test("seek, restart and loop across an anchor never accumulate drift", () => {
  const map = createTempoMap({
    sampleRate: RATE,
    anchors: [
      { sample: 0, beat: 0 },
      { sample: 30000, beat: 1 },
      { sample: 50000, beat: 2 },
    ],
  });
  const loopStart = 10000;
  const loopEnd = 45000;
  const length = loopEnd - loopStart;
  const wrap = (sample) => loopStart + ((((sample - loopStart) % length) + length) % length);

  // Absolute derivation: every seek/restart/loop recomputes from the sample
  // clock through the map, never by adding a per-step delta.
  let clockSample = 12000;
  const history = [];
  for (let index = 0; index < 500; index++) {
    const elapsed = index * 137; // arbitrary sample steps crossing the anchor
    const absolute = wrap(clockSample + elapsed);
    const roundTrip = map.sampleAtBeat(map.beatAtSample(absolute));
    assert.ok(Math.abs(roundTrip - absolute) < 1e-9, `round trip at ${absolute}`);
    history.push(roundTrip);
  }
  // Restart and seek back to the same absolute position reproduce the exact
  // earlier value: no cumulative drift from the anchor crossing.
  const seek = wrap(30000 + 17);
  const first = map.sampleAtBeat(map.beatAtSample(seek));
  for (let index = 0; index < 20; index++) {
    assert.equal(map.sampleAtBeat(map.beatAtSample(seek)), first);
  }
  assert.equal(history.length, 500);
});
