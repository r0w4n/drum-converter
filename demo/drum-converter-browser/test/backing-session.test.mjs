// Backing session tests: exact sample clock, offline package reopen, plain WAV
// import, and the failure paths that must keep finished audio usable.
//
// Synthetic WAV fixtures only; no browser, model or network is needed.

import assert from "node:assert/strict";
import test from "node:test";

import {
  backingAuditionData,
  backingMarkers,
  backingTimeline,
  createBackingSession,
  decodeBackingWav,
} from "../src/backing-session.js";
import { writeMidi } from "../src/adtof/midi.js";
import { readSongPackage, writeSongPackage } from "../src/song-package.js";
import { encodeWav } from "../src/wav.js";

const SAMPLE_RATE = 44100;
const FRAMES = 4410;
const CHANNELS = 2;

function stereoBacking({ frames = FRAMES, sampleRate = SAMPLE_RATE, leading = 500, trailing = 400 } = {}) {
  const left = new Float32Array(frames);
  const right = new Float32Array(frames);
  for (let i = leading; i < frames - trailing; i++) {
    const tone = Math.sin((2 * Math.PI * (i - leading)) / 97) * 0.2;
    left[i] = tone;
    right[i] = -tone;
  }
  return encodeWav([left, right], sampleRate);
}

function drumsMidi() {
  return writeMidi([{ time: 0.1, classIndex: 4, instrument: "cymbal" }], { velocity: 100 });
}

test("decodes 16-bit stereo WAV to the exact frame count, channels and silence", () => {
  const bytes = stereoBacking();
  const decoded = decodeBackingWav(bytes);
  assert.equal(decoded.channels, CHANNELS);
  assert.equal(decoded.nSamples, FRAMES);
  assert.equal(decoded.sampleRate, SAMPLE_RATE);
  assert.equal(decoded.audioFormat, 1);
  assert.equal(decoded.bitsPerSample, 16);
  assert.equal(decoded.samples.length, CHANNELS * FRAMES);

  const markers = backingMarkers(decoded.samples, decoded.channels, decoded.nSamples);
  // 16-bit rounding keeps the boundaries within one sample of the fixture.
  assert.ok(Math.abs(markers.firstAudibleSample - 500) <= 1, String(markers.firstAudibleSample));
  assert.ok(Math.abs(markers.leadingSilentSamples - 500) <= 1);
  assert.ok(Math.abs(markers.trailingSilentSamples - 400) <= 1);
  assert.ok(markers.peak > 0.1);

  const timeline = backingTimeline(decoded);
  assert.equal(timeline.firstSample, 0);
  assert.equal(timeline.lastSample, FRAMES - 1);
  assert.equal(timeline.endSample, FRAMES);
  assert.equal(timeline.duration, FRAMES / SAMPLE_RATE);
  assert.equal(timeline.lastTime, (FRAMES - 1) / SAMPLE_RATE);
});

test("an all-silent backing keeps its timeline but reports no audible marker", () => {
  const silent = encodeWav([new Float32Array(128), new Float32Array(128)], SAMPLE_RATE);
  const decoded = decodeBackingWav(silent);
  const markers = backingMarkers(decoded.samples, decoded.channels, decoded.nSamples);
  assert.equal(markers.firstAudibleSample, -1);
  assert.equal(markers.lastAudibleSample, -1);
  assert.equal(markers.leadingSilentSamples, 128);
  assert.equal(markers.trailingSilentSamples, 128);
  assert.equal(backingTimeline(decoded).duration, 128 / SAMPLE_RATE);
});

test("rejects non-WAV input and inconsistent sample shapes", () => {
  assert.throws(() => decodeBackingWav(new Uint8Array([1, 2, 3])), /RIFF\/WAVE/);
  assert.throws(() => backingMarkers(new Float32Array(3), 2, 2), /channels \* nSamples/);
  assert.throws(() => backingTimeline({ nSamples: -1, sampleRate: 44100 }), RangeError);
});

test("opens a saved package offline, with and without an optional chart", () => {
  const backing = stereoBacking();
  const withChart = writeSongPackage({
    backingWav: backing,
    drumsMidi: drumsMidi(),
    manifest: { processing: { identity: "test+chart" } },
  });
  const withoutChart = writeSongPackage({
    backingWav: backing,
    manifest: { processing: { identity: "test+backing-only" } },
  });

  const session = createBackingSession();
  const charted = session.openPackage(withChart);
  assert.equal(charted.kind, "package");
  assert.equal(charted.chart.available, true);
  assert.equal(session.hasChart, true);
  assert.equal(charted.label, "Song package (with chart)");
  assert.equal(charted.nSamples, FRAMES);
  assert.ok(charted.chart.drumsMidi.length > 0);

  const backingOnly = session.openPackage(withoutChart);
  assert.equal(backingOnly.chart.available, false);
  assert.equal(session.hasChart, false);
  assert.equal(backingOnly.label, "Song package (backing only)");
  assert.equal(backingOnly.chart.drumsMidi, null);
  // The backing is still complete and playable.
  assert.equal(backingOnly.nSamples, FRAMES);
  const data = backingAuditionData(backingOnly);
  assert.equal(data.nSamples, FRAMES);
  assert.equal(data.sampleRate, SAMPLE_RATE);
  assert.equal(data.drums.length, data.backing.length);
  assert.deepEqual([...data.drums.slice(0, 8)], new Array(8).fill(0));
});

test("imports a user-supplied backing WAV without claiming a chart", () => {
  const session = createBackingSession();
  const entry = session.openBackingWav(stereoBacking());
  assert.equal(entry.kind, "backing-wav");
  assert.equal(entry.chart.available, false);
  assert.equal(entry.label, "Imported backing WAV (no drum chart)");
  assert.equal(session.hasBacking, true);
  assert.equal(session.hasChart, false);
  const custom = session.openBackingWav(stereoBacking({ frames: 220 }), { label: "Local backing (no chart)" });
  assert.equal(custom.label, "Local backing (no chart)");
  assert.equal(custom.nSamples, 220);
});

test("an invalid package leaves the previous backing playable and unreleased", () => {
  const released = [];
  const session = createBackingSession({ onRelease: (entry) => released.push(entry) });
  const first = session.openBackingWav(stereoBacking());

  assert.throws(() => session.openPackage(new Uint8Array([1, 2, 3, 4])), /ZIP|archive|central/i);
  assert.equal(session.current, first);
  assert.equal(released.length, 0, "a rejected load must not release the previous audio");

  // A truncated package is rejected too.
  const valid = writeSongPackage({
    backingWav: stereoBacking(),
    manifest: { processing: { identity: "test" } },
  });
  assert.throws(() => session.openPackage(valid.subarray(0, valid.length - 10)));
  assert.equal(session.current, first);
});

test("replacement releases exactly the previous backing", () => {
  const released = [];
  const session = createBackingSession({ onRelease: (entry) => released.push(entry) });
  const first = session.openBackingWav(stereoBacking());
  const second = session.openBackingWav(stereoBacking({ frames: 1000 }));
  assert.deepEqual(released, [first]);
  assert.equal(session.current, second);
  session.clear();
  assert.deepEqual(released, [first, second]);
  session.clear();
  assert.equal(released.length, 2);
});

test("a finished run keeps audio when the chart is unavailable", () => {
  const backing = stereoBacking();
  const session = createBackingSession();
  // ADTOF unavailable or transcription cancelled: no MIDI and no events.
  const entry = session.fromResult({ backingWav: backing, manifest: { processing: { identity: "no-adtof" } } });
  assert.equal(entry.chart.available, false);
  assert.equal(entry.exportError, null);
  assert.ok(entry.packageBytes?.length > 0, "the audio-only package is still exported");
  assert.ok(entry.warnings.some((warning) => /no drum chart/.test(warning)));
  assert.equal(session.current, entry);

  // The exported package reopens with the same audio and no chart.
  const reopened = createBackingSession().openPackage(entry.packageBytes);
  assert.equal(reopened.nSamples, FRAMES);
  assert.equal(reopened.chart.available, false);
});

test("an interrupted package export keeps the decoded backing", () => {
  const session = createBackingSession({
    writePackage: () => {
      throw new Error("quota exceeded");
    },
  });
  const entry = session.fromResult({ backingWav: stereoBacking(), drumsMidi: drumsMidi() });
  assert.equal(entry.packageBytes, null);
  assert.match(entry.exportError.message, /quota exceeded/);
  assert.ok(entry.warnings.some((warning) => /package export failed/.test(warning)));
  // The finished audio and chart are still available to the page.
  assert.equal(entry.nSamples, FRAMES);
  assert.equal(entry.chart.available, true);
  assert.ok(entry.chart.drumsMidi.length > 0);
  assert.equal(session.hasBacking, true);
});

test("a later chart updates the package without replacing the audio", () => {
  const released = [];
  const session = createBackingSession({ onRelease: (entry) => released.push(entry) });
  const entry = session.fromResult({
    backingWav: stereoBacking(),
    manifest: { processing: { identity: "separation-only" } },
  });
  assert.equal(entry.chart.available, false);
  const updated = session.updateChart({
    drumsMidi: drumsMidi(),
    manifest: { processing: { identity: "separation+adtof" } },
  });
  assert.equal(updated.chart.available, true);
  assert.equal(released.length, 0, "refreshing the chart must not release playable audio");
  assert.equal(updated.samples, entry.samples);
  assert.ok(updated.packageBytes.length > entry.packageBytes.length);
  assert.equal(readSongPackage(updated.packageBytes).manifest.processing.identity, "separation+adtof");
});

test("a failed chart update retains the completed backing and its last package", () => {
  let fail = false;
  const session = createBackingSession({
    writePackage: (input) => {
      if (fail) throw new Error("quota exceeded while updating the chart");
      return writeSongPackage(input);
    },
  });
  const entry = session.fromResult({
    backingWav: stereoBacking(),
    manifest: { processing: { identity: "separation-only" } },
  });
  const previousPackage = entry.packageBytes;
  fail = true;
  const updated = session.updateChart({ drumsMidi: drumsMidi() });
  assert.equal(updated.chart.available, true);
  assert.equal(updated.packageBytes, previousPackage, "the last good package is kept");
  assert.match(updated.exportError.message, /quota exceeded/);
  assert.equal(updated.nSamples, FRAMES);
  assert.equal(session.current, updated);
  assert.equal(session.hasBacking, true);
});

test("package offsets and audio hash stay validated on reopen", () => {
  const backing = stereoBacking();
  const bytes = writeSongPackage({
    backingWav: backing,
    manifest: {
      processing: { identity: "test" },
      timeline: { timeOriginSample: 123 },
    },
  });
  const pkg = readSongPackage(bytes);
  assert.equal(pkg.manifest.timeline.timeOriginSample, 123);
  const entry = createBackingSession().openPackage(bytes);
  assert.equal(entry.manifest.timeline.timeOriginSample, 123);
  assert.deepEqual(entry.backingWav, backing);
});
