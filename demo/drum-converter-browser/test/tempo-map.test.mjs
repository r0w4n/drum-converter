// Sample-to-beat anchors, derived interval tempos and explicit unknown grids.

import assert from "node:assert/strict";
import test from "node:test";

import { createChartAuditioner, createDraftChart } from "../src/chart-editor.js";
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
      { sample: 30000, beat: 1 }, // 88.2 BPM
      { sample: 50000, beat: 2 }, // 132.3 BPM
    ],
  });

  // Independent expectations written from the anchor table (samples per beat),
  // never read back through the map:
  //   0..30000 samples -> 30000 samples per beat
  //   30000..50000 samples -> 20000 samples per beat
  const expectedBeat = (sample) =>
    sample <= 30000 ? sample / 30000 : 1 + (sample - 30000) / 20000;
  const expectedSecondsFromBeat = (beat) =>
    beat <= 1 ? (beat * 30000) / RATE : 30000 / RATE + ((beat - 1) * 20000) / RATE;

  // Drive the real chart audition transport (seek/play/pause/loop) over a
  // window that contains the tempo anchor.
  const loopStart = 10000;
  const loopEnd = 45000;
  const length = loopEnd - loopStart;
  const expectedSample = (clockSeconds) => {
    const raw = 12000 + clockSeconds * RATE;
    return loopStart + ((((raw - loopStart) % length) + length) % length);
  };
  const clock = { seconds: 0 };
  const auditioner = createChartAuditioner({
    chart: createDraftChart({ sampleRate: RATE, sampleCount: 60000 }),
    now: () => clock.seconds,
    loop: true,
    startSample: loopStart,
    endSample: loopEnd,
  });
  auditioner.seekSample(12000);
  assert.equal(auditioner.play(), true);

  let crossings = 0;
  let previous = 12000;
  for (let step = 1; step <= 700; step++) {
    clock.seconds = step * 0.05; // 2205 samples per step, ~44 loops in total
    const position = auditioner.positionSample();
    const expected = expectedSample(clock.seconds);
    assert.ok(Math.abs(position - expected) < 1e-6, `position at step ${step}`);
    if (previous <= 30000 && expected > 30000) crossings += 1;
    previous = expected;

    const beat = map.beatAtSample(expected);
    assert.ok(Math.abs(beat - expectedBeat(expected)) < 1e-9, `beat at ${expected}`);
    // Elapsed time comes from integrating the anchor tempos, not from the map's
    // own sample inverse.
    assert.ok(
      Math.abs(auditioner.positionSeconds() - expectedSecondsFromBeat(beat)) < 1e-9,
      `elapsed time at ${expected}`,
    );
  }
  assert.ok(crossings > 10, `the loop crossed the anchor ${crossings} times`);

  // Known values after crossing the anchor, not a round trip through the map.
  assert.equal(map.beatAtSample(20000), 20000 / 30000);
  assert.equal(map.beatAtSample(30000), 1);
  assert.equal(map.beatAtSample(40000), 1.5);
  assert.equal(expectedSecondsFromBeat(1.5), 40000 / RATE);

  // Restart (pause/play) and repeated seeks reproduce the same absolute
  // position, beat and elapsed time: no cumulative drift.
  auditioner.pause();
  const restart = auditioner.positionSample();
  auditioner.play();
  assert.equal(auditioner.positionSample(), restart);

  auditioner.seekSample(30017);
  const seekBeat = map.beatAtSample(30017);
  const seekSeconds = auditioner.positionSeconds();
  assert.ok(Math.abs(seekBeat - (1 + 17 / 20000)) < 1e-12);
  assert.ok(Math.abs(seekSeconds - 30017 / RATE) < 1e-12);
  for (let index = 0; index < 20; index++) {
    auditioner.seekSample(30017);
    assert.equal(auditioner.positionSample(), 30017);
    assert.equal(map.beatAtSample(auditioner.positionSample()), seekBeat);
    assert.equal(auditioner.positionSeconds(), seekSeconds);
  }
});
