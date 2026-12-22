#!/usr/bin/env node
// Generate the versioned Rudiment import conformance fixture.
//
// Run `node tools/generate-rudiment-fixture.mjs` to rewrite the fixture and
// `node tools/generate-rudiment-fixture.mjs --check` to verify it is current.
//
// Expected beat and elapsed times are computed here with exact BigInt rational
// arithmetic from the package tempo entries. The adapter under test never
// supplies these numbers, so the fixture is an independent oracle rather than
// a snapshot of the implementation.

import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { effectiveEvents, buildCasePackage } from "./rudiment-fixture.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const FIXTURE_PATH = resolve(HERE, "../test/fixtures/rudiment-conformance/v1/conformance.json");
const TICKS_PER_BEAT = 480;

// --- exact rational arithmetic --------------------------------------------

function gcd(a, b) {
  a = a < 0n ? -a : a;
  b = b < 0n ? -b : b;
  while (b) [a, b] = [b, a % b];
  return a;
}

function rational(numerator, denominator = 1n) {
  if (denominator === 0n) throw new Error("zero denominator");
  if (denominator < 0n) {
    numerator = -numerator;
    denominator = -denominator;
  }
  const divisor = gcd(numerator, denominator) || 1n;
  return { n: numerator / divisor, d: denominator / divisor };
}

const R = {
  add: (a, b) => rational(a.n * b.d + b.n * a.d, a.d * b.d),
  sub: (a, b) => rational(a.n * b.d - b.n * a.d, a.d * b.d),
  mul: (a, b) => rational(a.n * b.n, a.d * b.d),
  div: (a, b) => rational(a.n * b.d, a.d * b.n),
  cmp: (a, b) => {
    const left = a.n * b.d;
    const right = b.n * a.d;
    return left < right ? -1 : left > right ? 1 : 0;
  },
  max: (a, b) => (R.cmp(a, b) >= 0 ? a : b),
  toNumber: (value) => Number(value.n) / Number(value.d),
};

/**
 * Anchors for the tempo entries, in samples and exact beats. The first anchor
 * is sample 0 and the last is the backing end, so the final tempo owns an
 * interval and appears in the tempo map.
 */
function buildAnchors(entries, sampleRate, endSample) {
  const sorted = entries.length > 0
    ? [...entries].sort((a, b) => a.sample - b.sample)
    : [{ sample: 0, microsecondsPerQuarter: 500000 }];
  const rate = BigInt(sampleRate);
  const anchors = [{ sample: 0, beat: rational(0n), microsecondsPerQuarter: sorted[0].microsecondsPerQuarter }];
  let sample = 0;
  let beat = rational(0n);
  let microsecondsPerQuarter = sorted[0].microsecondsPerQuarter;
  for (const entry of sorted) {
    if (entry.sample > sample && entry.microsecondsPerQuarter !== microsecondsPerQuarter) {
      beat = R.add(
        beat,
        rational(BigInt(entry.sample - sample) * 1000000n, BigInt(microsecondsPerQuarter) * rate),
      );
      anchors.push({ sample: entry.sample, beat, microsecondsPerQuarter: entry.microsecondsPerQuarter });
      sample = entry.sample;
    }
    microsecondsPerQuarter = entry.microsecondsPerQuarter;
  }
  const end = Math.max(endSample, sample + 1);
  beat = R.add(beat, rational(BigInt(end - sample) * 1000000n, BigInt(microsecondsPerQuarter) * rate));
  anchors.push({ sample: end, beat, microsecondsPerQuarter });
  return anchors;
}

function beatAtSample(anchors, sampleRate, sample) {
  let index = 0;
  for (let i = 0; i < anchors.length; i++) {
    if (anchors[i].sample <= sample) index = i;
    else break;
  }
  const anchor = anchors[index];
  return R.add(
    anchor.beat,
    rational(BigInt(sample - anchor.sample) * 1000000n, BigInt(anchor.microsecondsPerQuarter) * BigInt(sampleRate)),
  );
}

function tempoChanges(anchors) {
  return anchors.slice(0, -1).map((anchor) => ({
    sample: anchor.sample,
    beat: R.toNumber(anchor.beat),
    tick: Math.round(R.toNumber(anchor.beat) * TICKS_PER_BEAT),
    bpm: 60000000 / anchor.microsecondsPerQuarter,
    microsecondsPerQuarter: anchor.microsecondsPerQuarter,
  }));
}

function elapsedMsAtBeat(beat, changes) {
  if (changes.length === 0) return 0;
  let cursor = rational(0n);
  let current = changes[0].microsecondsPerQuarter;
  let elapsed = rational(0n);
  for (const change of changes.slice(1)) {
    // Re-derive the exact anchor beat rather than trusting the serialised double.
    const exact = change.exactBeat;
    if (R.cmp(exact, beat) >= 0) break;
    if (R.cmp(exact, cursor) > 0) {
      elapsed = R.add(elapsed, R.div(R.mul(R.sub(exact, cursor), rational(BigInt(current))), rational(1000n)));
      cursor = exact;
    }
    current = change.microsecondsPerQuarter;
  }
  const remaining = R.max(rational(0n), R.sub(beat, cursor));
  return R.add(elapsed, R.div(R.mul(remaining, rational(BigInt(current))), rational(1000n)));
}

// --- case definitions ------------------------------------------------------

const CHART_AUDIO = { sampleRate: 8000, channels: 2, frames: 48000 };
const BACKING_AUDIO = { sampleRate: 8000, channels: 1, frames: 16000 };
const TEMPO = [
  { sample: 0, microsecondsPerQuarter: 500000 },
  { sample: 24000, microsecondsPerQuarter: 400000 },
];
const RICH_MANIFEST = {
  processing: { identity: "drum-converter/rudiment-conformance", pipeline: "drum-converter", pipelineVersion: "0.1.0" },
  timeline: { timeOriginSample: 4000 },
  reviewStatus: "approved",
  warnings: ["velocity estimated for one hit"],
};
const RICH_EVENTS = [
  {
    id: "evt-pickup",
    sample: 1000,
    instrument: "snare",
    articulation: "generic",
    score: 0.7,
    velocity: 70,
    velocitySource: "detector",
    expect: { instrument: "snare", articulation: "center", note: 38 },
  },
  {
    id: "evt-edit-velocity",
    sample: 12000,
    instrument: "kick",
    articulation: "generic",
    score: 0.75,
    velocity: 80,
    velocitySource: "detector",
    expect: { instrument: "kick", articulation: "center", note: 36 },
  },
  {
    id: "evt-ghost",
    sample: 18000,
    instrument: "snare",
    articulation: "ghost",
    score: 0.6,
    velocity: 32,
    velocitySource: "detector",
    expect: { instrument: "snare", articulation: "center", note: 38, grace: true },
  },
  {
    id: "evt-sim-kick",
    sample: 24000,
    instrument: "kick",
    articulation: "generic",
    score: 0.9,
    velocity: 110,
    velocitySource: "detector",
    expect: { instrument: "kick", articulation: "center", note: 36 },
  },
  {
    id: "evt-sim-snare",
    sample: 24000,
    instrument: "snare",
    articulation: "generic",
    score: 0.8,
    velocity: 96,
    velocitySource: "detector",
    expect: { instrument: "snare", articulation: "center", note: 38 },
  },
  {
    id: "evt-sim-hat",
    sample: 24000,
    instrument: "hihat",
    articulation: "closed",
    score: 0.85,
    velocity: 88,
    velocitySource: "estimated",
    expect: { instrument: "closed_hat", articulation: "closed", note: 42 },
  },
  {
    id: "evt-cymbal",
    sample: 36000,
    instrument: "cymbal",
    articulation: "generic",
    score: 0.2,
    velocity: 90,
    velocitySource: "detector",
    expect: { instrument: "crash", articulation: "unspecified", note: 49, uncertain: true },
  },
  {
    id: "evt-final",
    sample: 44000,
    instrument: "cymbal",
    articulation: "crash",
    score: 0.95,
    velocity: 105,
    velocitySource: "fixed",
    expect: { instrument: "crash", articulation: "unspecified", note: 49 },
  },
];
const RICH_EDITS = [{ eventId: "evt-edit-velocity", velocity: 120, velocitySource: "user" }];

const richPackage = {
  audio: CHART_AUDIO,
  tempo: TEMPO,
  events: RICH_EVENTS,
  edits: RICH_EDITS,
  drumsMidi: { tempo: "package" },
  manifest: RICH_MANIFEST,
};

const backingPackage = {
  audio: BACKING_AUDIO,
  manifest: {
    processing: { identity: "drum-converter/rudiment-conformance" },
    timeline: { timeOriginSample: 0 },
    reviewStatus: "reviewed",
  },
};

const CASES = [
  {
    name: "wav-only",
    description: "A package with backing audio and no chart imports as a backing, preserving review state.",
    package: backingPackage,
    expect: { outcome: "backing-only" },
  },
  {
    name: "rich-chart",
    description:
      "Pickup, two tempos, simultaneous hits, an edit, a ghost note and an uncertain generic cymbal map to one Rudiment exercise.",
    package: richPackage,
    expect: { outcome: "chart" },
  },
  {
    name: "inaccurate-tempo-mapping",
    description:
      "drums.mid carries fixed 120 BPM while tempo.json changes tempo; the chart is rejected and only the backing is imported.",
    package: { ...richPackage, drumsMidi: { tempo: "fixed" } },
    expect: { outcome: "backing-only", degraded: true },
  },
  {
    name: "invalid-audio-hash",
    description: "The manifest audio hash does not match backing.wav; the package is rejected.",
    package: { ...backingPackage, mutation: { audioSha256: "0".repeat(64) } },
    expect: { outcome: "error", errorCode: "audio-hash-mismatch" },
  },
  {
    name: "unknown-schema",
    description: "A newer major schema version is rejected instead of guessed.",
    package: { ...backingPackage, mutation: { schemaVersion: "2.0" } },
    expect: { outcome: "error", errorCode: "unsupported-version" },
  },
];

// --- expected values -------------------------------------------------------

function expectedCase(testCase) {
  const spec = testCase.package;
  const bytes = buildCasePackage(spec);
  const packageSha256 = createHash("sha256").update(bytes).digest("hex");
  const sampleRate = spec.audio.sampleRate;
  const timeOriginSample = spec.manifest?.timeline?.timeOriginSample ?? 0;
  const anchors = buildAnchors(spec.tempo ?? [], sampleRate, spec.audio.frames);
  const changes = tempoChanges(anchors).map((change, index) => ({
    ...change,
    exactBeat: anchors[index].beat,
  }));
  const serialisedChanges = changes.map(({ exactBeat, ...change }) => change);
  const tempo = {
    entries: spec.tempo ?? [],
    anchors: anchors.map((anchor) => ({ sample: anchor.sample, beat: R.toNumber(anchor.beat) })),
    changes: serialisedChanges,
    known: true,
  };

  if (testCase.expect.outcome === "error") {
    return {
      outcome: "error",
      errorCode: testCase.expect.errorCode,
      packageSha256,
      reviewStatus: spec.manifest?.reviewStatus ?? "unreviewed",
    };
  }

  const hits = [];
  if (testCase.expect.outcome === "chart") {
    for (const event of effectiveEvents(spec)) {
      const beat = beatAtSample(anchors, sampleRate, event.sample);
      hits.push({
        id: event.id,
        sample: event.sample,
        beat: R.toNumber(beat),
        tick: Math.round(R.toNumber(beat) * TICKS_PER_BEAT),
        elapsedMs: R.toNumber(elapsedMsAtBeat(beat, changes)),
        audioMs: (event.sample / sampleRate) * 1000,
        instrument: event.expect.instrument,
        articulation: event.expect.articulation,
        note: event.expect.note,
        velocity: event.velocity,
        accent: event.velocity >= 105,
        grace: Boolean(event.expect.grace),
        uncertain: Boolean(event.expect.uncertain),
        pickup: event.sample < timeOriginSample,
        hand: "unknown",
        channel: 9,
      });
    }
  }

  return {
    outcome: testCase.expect.outcome,
    degraded: Boolean(testCase.expect.degraded),
    packageSha256,
    reviewStatus: spec.manifest?.reviewStatus ?? "unreviewed",
    audio: {
      sampleRate,
      channels: spec.audio.channels,
      sampleCount: spec.audio.frames,
      durationSeconds: spec.audio.frames / sampleRate,
      bitsPerSample: 16,
    },
    tempo,
    hits,
    finalMarkerSample: hits.length > 0
      ? Math.max(...hits.map((hit) => hit.sample))
      : spec.audio.frames - 1,
    transport: { countInBeats: 2 },
  };
}

function buildFixture() {
  return {
    fixtureVersion: "1.0",
    generator: "tools/generate-rudiment-fixture.mjs",
    description:
      "Versioned Rudiment song-import conformance fixture. Expected beats and elapsed times are computed with exact rational arithmetic in the generator, independently of the adapter under test.",
    rudiment: {
      schemaVersion: 1,
      ticksPerBeat: TICKS_PER_BEAT,
      meter: { numerator: 4, denominator: 4 },
    },
    cases: CASES.map((testCase) => ({
      name: testCase.name,
      description: testCase.description,
      package: testCase.package,
      expect: expectedCase(testCase),
    })),
  };
}

const text = `${JSON.stringify(buildFixture(), null, 2)}\n`;
const check = process.argv.includes("--check");
if (check) {
  let existing = "";
  try {
    existing = readFileSync(FIXTURE_PATH, "utf8");
  } catch {
    console.error(`missing fixture ${FIXTURE_PATH}; run node tools/generate-rudiment-fixture.mjs`);
    process.exit(1);
  }
  if (existing !== text) {
    console.error(`fixture is stale: ${FIXTURE_PATH}`);
    process.exit(1);
  }
  console.log(`fixture is current: ${FIXTURE_PATH}`);
} else {
  mkdirSync(dirname(FIXTURE_PATH), { recursive: true });
  writeFileSync(FIXTURE_PATH, text);
  console.log(`wrote ${FIXTURE_PATH}`);
}
