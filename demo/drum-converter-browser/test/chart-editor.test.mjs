// Draft chart editor, review gate, one-clock audition and correction fixture.
//
// Pure Node tests: synthetic events and WAV bytes only, no browser or model.

import assert from "node:assert/strict";
import test from "node:test";

import {
  LANE_ORDER,
  createChartAuditioner,
  createDraftChart,
  eventsFromOnsets,
} from "../src/chart-editor.js";
import {
  buildCorrectionFixture,
  compareCorrectionEffort,
} from "../src/chart-fixture.js";
import { readSongPackage, writeSongPackage } from "../src/song-package.js";
import { encodeWav } from "../src/wav.js";

const SAMPLE_RATE = 44100;
const FRAMES = 4410;

function event(overrides = {}) {
  return {
    id: "e1",
    sample: 100,
    instrument: "kick",
    articulation: "generic",
    score: 0.9,
    velocity: 100,
    velocitySource: "detector",
    ...overrides,
  };
}

function backingWav() {
  const left = new Float32Array(FRAMES);
  const right = new Float32Array(FRAMES);
  for (let i = 0; i < FRAMES; i++) {
    left[i] = Math.sin((2 * Math.PI * i) / 97) * 0.2;
    right[i] = -left[i];
  }
  return encodeWav([left, right], SAMPLE_RATE);
}

function fakeClock() {
  const clock = {
    t: 0,
    now: () => clock.t,
    advance: (seconds) => {
      clock.t += seconds;
      return clock.t;
    },
  };
  return clock;
}

function identities(editor) {
  return editor
    .events()
    .map((item) => `${item.sample}:${item.instrument}:${item.articulation}`)
    .sort();
}

test("onsets convert to one editable chart, keeping simultaneous families and generic identity", () => {
  const onsets = [
    { time: 1.5, instrument: "snare", activation: 0.8 },
    { time: 0.1, instrument: "kick", activation: 0.7 },
    { time: 0.1, instrument: "cymbal", activation: 0.6 },
    { time: 0.1, instrument: "tom", activation: 0.5 },
    { time: 0.1, instrument: "kick", activation: 0.9 }, // duplicate identity, higher score wins
    { time: 2, instrument: "unknown", activation: 0.4 }, // ignored
  ];
  const events = eventsFromOnsets(onsets, { sampleRate: 1000, sampleCount: 2001 });
  assert.deepEqual(events.map((item) => item.sample), [100, 100, 100, 1500]);
  assert.deepEqual(events.map((item) => item.instrument), ["kick", "tom", "cymbal", "snare"]);
  assert.equal(events[0].score, 0.9);
  assert.equal(events[0].articulation, "generic");
  assert.equal(events[2].articulation, "generic");
  // A last onset at the very end is clamped inside the backing.
  const clamped = eventsFromOnsets([{ time: 2, instrument: "kick" }], {
    sampleRate: 1000,
    sampleCount: 2000,
  });
  assert.equal(clamped[0].sample, 1999);
});

test("lanes carry text and symbols as well as colour, and uncertain regions explain themselves", () => {
  const editor = createDraftChart({
    events: [
      event({ id: "k1", sample: 0, instrument: "kick", score: 0.9 }),
      event({ id: "s1", sample: 100, instrument: "snare", score: 0.2 }),
      event({ id: "s2", sample: 110, instrument: "snare", score: 0.8 }),
      event({ id: "c1", sample: 200, instrument: "cymbal", score: 0.7 }),
    ],
    sampleRate: 1000,
    sampleCount: 1000,
    lowScoreThreshold: 0.5,
    clusterSeconds: 0.05,
  });
  const lanes = editor.lanes();
  assert.deepEqual(lanes.map((lane) => lane.instrument), LANE_ORDER);
  for (const lane of lanes) {
    assert.ok(lane.label.length > 0);
    assert.ok(lane.symbol.length > 0);
    assert.ok(lane.color.length > 0);
  }
  const snare = lanes.find((lane) => lane.instrument === "snare");
  assert.equal(snare.symbol, "S");
  assert.equal(snare.eventCount, 2);
  // Close double plus one low detector score.
  assert.equal(snare.uncertainCount, 1);

  const regions = editor.uncertainRegions();
  assert.equal(regions.length, 1);
  const region = regions[0];
  assert.equal(region.instrument, "snare");
  assert.equal(region.symbol, "S?");
  assert.ok(region.reasons.includes("low-detector-score"));
  assert.ok(region.reasons.includes("close-spacing"));
  assert.match(region.text, /detector score below 0\.50 \(not calibrated confidence\)/);
  assert.match(region.text, /closer than 50 ms/);
  const lowEvent = editor.events().find((item) => item.id === "s1");
  assert.equal(lowEvent.detectorScore, 0.2);
  assert.equal(lowEvent.scoreLabel, "detector score (not calibrated confidence)");
});

test("solo and mute filter lanes without dropping simultaneous hits", () => {
  const editor = createDraftChart({
    events: [
      event({ id: "k1", sample: 0, instrument: "kick" }),
      event({ id: "s1", sample: 0, instrument: "snare" }),
      event({ id: "h1", sample: 100, instrument: "hihat" }),
    ],
    sampleRate: 1000,
    sampleCount: 1000,
  });
  assert.deepEqual(editor.audibleEvents().map((item) => item.id), ["k1", "s1", "h1"]);
  assert.equal(editor.soloLane("snare"), "snare");
  assert.deepEqual(editor.audibleEvents().map((item) => item.id), ["s1"]);
  assert.equal(editor.soloLane("snare"), null);
  assert.equal(editor.muteLane("kick"), true);
  assert.deepEqual(editor.audibleEvents().map((item) => item.id), ["s1", "h1"]);
  assert.deepEqual(editor.mutedLanes(), ["kick"]);
});

test("one clock delivers simultaneous events together and respects solo/mute", () => {
  const editor = createDraftChart({
    events: [
      event({ id: "k0", sample: 0, instrument: "kick" }),
      event({ id: "s1", sample: 1000, instrument: "snare" }),
      event({ id: "h1", sample: 1000, instrument: "hihat" }),
      event({ id: "c2", sample: 2000, instrument: "cymbal" }),
    ],
    sampleRate: 1000,
    sampleCount: 4000,
  });
  const clock = fakeClock();
  const auditioner = createChartAuditioner({ chart: editor, now: clock.now });
  assert.equal(auditioner.play(), true);
  assert.deepEqual(auditioner.poll().events.map((item) => item.id), ["k0"]);

  clock.advance(1);
  assert.deepEqual(auditioner.poll().events.map((item) => item.id), ["s1", "h1"]);

  editor.soloLane("snare");
  clock.advance(1);
  assert.deepEqual(auditioner.poll().events, []);

  editor.soloLane("snare"); // clear solo
  editor.muteLane("cymbal");
  clock.advance(1);
  assert.deepEqual(auditioner.poll().events, []);

  editor.muteLane("cymbal");
  auditioner.seekSample(1999);
  clock.advance(0.002);
  assert.deepEqual(auditioner.poll().events.map((item) => item.id), ["c2"]);
  assert.equal(auditioner.pause(), true);
  assert.equal(auditioner.poll().events.length, 0);
});

test("the auditioner is scoped to the auditioned excerpt window", () => {
  const editor = createDraftChart({
    events: [
      event({ id: "before", sample: 500, instrument: "kick" }),
      event({ id: "first", sample: 1000, instrument: "snare" }),
      event({ id: "middle", sample: 1500, instrument: "hihat" }),
      event({ id: "last", sample: 1999, instrument: "cymbal" }),
      event({ id: "after", sample: 2500, instrument: "tom" }),
    ],
    sampleRate: 1000,
    sampleCount: 3000,
  });
  const clock = fakeClock();
  const auditioner = createChartAuditioner({
    chart: editor,
    now: clock.now,
    startSample: 1000,
    endSample: 2000,
  });
  assert.equal(auditioner.startSample, 1000);
  assert.equal(auditioner.endSample, 2000);
  auditioner.play();
  assert.deepEqual(auditioner.poll().events.map((item) => item.id), ["first"]);
  clock.advance(0.6);
  assert.deepEqual(auditioner.poll().events.map((item) => item.id), ["middle"]);
  clock.advance(0.5);
  assert.deepEqual(auditioner.poll().events.map((item) => item.id), ["last"]);
  // Past the window the non-looping position is clamped and nothing leaks in.
  clock.advance(1);
  assert.deepEqual(auditioner.poll().events, []);
});

test("add, move, delete, reassign and undo preserve identity and simultaneous hits", () => {
  const editor = createDraftChart({
    events: [
      event({ id: "k1", sample: 100, instrument: "kick" }),
      event({ id: "s1", sample: 100, instrument: "snare" }),
      event({ id: "c1", sample: 300, instrument: "cymbal", articulation: "generic" }),
      event({ id: "t1", sample: 300, instrument: "tom", articulation: "generic" }),
    ],
    sampleRate: 1000,
    sampleCount: 1000,
  });

  const added = editor.addHit({ instrument: "hihat", sample: 100 });
  assert.match(added, /^user-/);
  // The simultaneous kick/snare/hat at one sample are three distinct hits.
  assert.deepEqual(
    editor.events().filter((item) => item.sample === 100).map((item) => item.instrument).sort(),
    ["hihat", "kick", "snare"],
  );
  assert.throws(() => editor.addHit({ instrument: "snare", sample: 100 }), /already exists/);

  editor.moveHit("k1", 150);
  assert.equal(editor.events().find((item) => item.id === "k1").sample, 150);

  editor.deleteHit("s1");
  assert.equal(editor.events().some((item) => item.id === "s1"), false);
  assert.equal(editor.events({ includeDeleted: true }).find((item) => item.id === "s1").deleted, true);

  // Generic cymbal and tom stay distinct identities through reassignment.
  editor.reassignHit("c1", "cymbal", "ride");
  const cymbal = editor.events().find((item) => item.id === "c1");
  assert.equal(cymbal.instrument, "cymbal");
  assert.equal(cymbal.articulation, "ride");
  assert.equal(editor.events().find((item) => item.id === "t1").instrument, "tom");

  assert.equal(editor.undo(), true); // undo reassign
  assert.equal(editor.events().find((item) => item.id === "c1").articulation, "generic");
  assert.equal(editor.undo(), true); // undo delete
  assert.equal(editor.events().some((item) => item.id === "s1"), true);
  assert.equal(editor.undo(), true); // undo move
  assert.equal(editor.events().find((item) => item.id === "k1").sample, 100);
  assert.equal(editor.undo(), true); // undo add
  assert.equal(editor.events().some((item) => item.id === added), false);
  assert.equal(editor.undo(), false);
});

test("scoring needs explicit approval and is never enabled by import, edits, undo, low confidence or failed detection", () => {
  const editor = createDraftChart({
    events: [
      event({ id: "a", sample: 0, instrument: "kick", score: 0.9 }),
      event({ id: "b", sample: 5000, instrument: "snare", score: 0.9 }),
      event({ id: "c", sample: 10000, instrument: "hihat", score: 0.9 }),
    ],
    sampleRate: 1000,
    sampleCount: 20000,
    sectionSeconds: 4,
  });
  // Import: generated sections are unreviewed.
  assert.equal(editor.reviewStatus, "unreviewed");
  assert.equal(editor.scoringEnabled, false);
  assert.ok(editor.reviewSections().length >= 2);
  assert.ok(editor.reviewSections().every((section) => section.status === "unreviewed"));

  // An edit cannot approve anything.
  editor.moveHit("a", 10);
  assert.equal(editor.scoringEnabled, false);

  // Reviewing every section then approving is the only path.
  for (const section of editor.reviewSections()) editor.markSectionReviewed(section.id);
  assert.equal(editor.approveChart(), true);
  assert.equal(editor.scoringEnabled, true);

  // A later edit invalidates the approval.
  editor.moveHit("a", 20);
  assert.equal(editor.reviewStatus, "unreviewed");
  assert.equal(editor.scoringEnabled, false);

  // Undo cannot restore an enabled score either.
  for (const section of editor.reviewSections()) editor.markSectionReviewed(section.id);
  editor.approveChart();
  assert.equal(editor.scoringEnabled, true);
  editor.undo();
  assert.equal(editor.scoringEnabled, false);

  // Low detector score is not confidence and does not approve itself.
  const low = createDraftChart({
    events: [event({ id: "low", sample: 0, instrument: "snare", score: 0.1 })],
    sampleRate: 1000,
    sampleCount: 1000,
  });
  assert.equal(low.scoringEnabled, false);
  assert.equal(low.uncertainRegions().length, 1);
  assert.equal(low.approveChart(), false);

  // A failed detection disables scoring even after an approval.
  for (const section of editor.reviewSections()) editor.markSectionReviewed(section.id);
  editor.approveChart();
  assert.equal(editor.scoringEnabled, true);
  editor.setDetectionFailed("ADTOF unavailable");
  assert.equal(editor.scoringEnabled, false);
  assert.match(editor.scoringReason, /Detection failed/);
  assert.equal(editor.approveChart(), false);
});

test("a saved chart keeps original events, explicit edits, added hits and deleted hits across reopen", () => {
  const backing = backingWav();
  const generated = [
    event({ id: "k1", sample: 100, instrument: "kick", score: 0.8 }),
    event({ id: "s1", sample: 200, instrument: "snare", score: 0.4 }),
    event({ id: "c1", sample: 300, instrument: "cymbal", articulation: "generic", score: 0.7 }),
    event({ id: "t1", sample: 400, instrument: "tom", articulation: "generic", score: 0.6 }),
  ];
  const editor = createDraftChart({
    events: generated,
    sampleRate: SAMPLE_RATE,
    sampleCount: FRAMES,
  });
  editor.moveHit("k1", 150);
  editor.deleteHit("s1");
  editor.reassignHit("c1", "cymbal", "ride");
  const added = editor.addHit({ instrument: "hihat", sample: 200 });

  const documents = editor.toPackageDocuments();
  const packageBytes = writeSongPackage({
    backingWav: backing,
    events: documents.events,
    edits: documents.edits,
    manifest: {
      ...documents.manifest,
      processing: { identity: "chart-editor-test" },
    },
  });

  const reopened = readSongPackage(packageBytes);
  const restored = createDraftChart({
    events: reopened.events,
    edits: reopened.edits,
    sampleRate: SAMPLE_RATE,
    sampleCount: FRAMES,
    reviewStatus: reopened.manifest.reviewStatus,
  });

  // The original generated records are untouched.
  assert.deepEqual(
    restored.originalEvents().map((item) => item.id).sort(),
    ["c1", "k1", "s1", "t1", added].sort(),
  );
  for (const original of generated) {
    const kept = restored.originalEvents().find((item) => item.id === original.id);
    assert.equal(kept.sample, original.sample);
    assert.equal(kept.instrument, original.instrument);
    assert.equal(kept.articulation, original.articulation);
  }
  // The effective chart is the same, including added, moved, reassigned and deleted hits.
  assert.deepEqual(identities(restored), identities(editor));
  assert.equal(restored.events().find((item) => item.id === "s1"), undefined);
  assert.equal(restored.events().find((item) => item.id === "c1").articulation, "ride");
  // The added hit survives the round-trip as a real event (origin is a session
  // label, so a reopened package reports it like any stored event).
  assert.equal(restored.events().find((item) => item.id === added).instrument, "hihat");
  // Reopening does not silently score a draft.
  assert.equal(restored.scoringEnabled, false);
});

test("a reopened approved package reports its saved status but still needs explicit approval", () => {
  const backing = backingWav();
  const editor = createDraftChart({
    events: [event({ id: "a", sample: 100 })],
    sampleRate: SAMPLE_RATE,
    sampleCount: FRAMES,
  });
  for (const section of editor.reviewSections()) editor.markSectionReviewed(section.id);
  assert.equal(editor.approveChart(), true);
  const documents = editor.toPackageDocuments();
  assert.equal(documents.manifest.reviewStatus, "approved");
  const bytes = writeSongPackage({
    backingWav: backing,
    events: documents.events,
    manifest: { ...documents.manifest, processing: { identity: "chart-editor-test" } },
  });
  const reopened = readSongPackage(bytes);
  const restored = createDraftChart({
    events: reopened.events,
    edits: reopened.edits,
    sampleRate: SAMPLE_RATE,
    sampleCount: FRAMES,
    reviewStatus: reopened.manifest.reviewStatus,
  });
  assert.equal(restored.sourceReviewStatus, "approved");
  assert.equal(restored.reviewStatus, "unreviewed");
  assert.equal(restored.scoringEnabled, false);
});

test("the eight-bar fixture has a repeated wrong backbeat and a fill, and correction beats blank entry", () => {
  const fixture = buildCorrectionFixture();
  assert.equal(fixture.bars, 8);
  const report = compareCorrectionEffort({ fixture });
  assert.equal(report.correctedMatchesReference, true);
  assert.equal(report.blankMatchesReference, true);
  assert.ok(report.draftWrongHits >= 8, `expected repeated wrong hits, got ${report.draftWrongHits}`);
  assert.ok(report.correctionActions < report.blankActions);
  assert.ok(report.speedup >= 2, `expected at least 2x, got ${report.speedup}`);
  // Deterministic: the same inputs give the same numbers.
  assert.deepEqual(compareCorrectionEffort({ fixture }), report);
});
