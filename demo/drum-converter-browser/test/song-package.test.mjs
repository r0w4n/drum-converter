// Song package round-trip, safety and state-preservation tests.
//
// The adversarial fixtures are built by a small independent ZIP writer below so
// malformed archives (duplicate names, unsafe paths, declared oversized
// content, unsupported compression) do not depend on the production writer.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";

import { writeMidi } from "../src/adtof/midi.js";
import {
  DEFAULT_LIMITS,
  SongPackageError,
  createSongPackageStore,
  crc32,
  readSongPackage,
  readZipArchive,
  sha256Hex,
  writeSongPackage,
  writeZipArchive,
} from "../src/song-package.js";
import { encodeWav } from "../src/wav.js";

const nodeSha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
const utf8 = (text) => new TextEncoder().encode(text);

// --- independent raw ZIP writer -------------------------------------------

const TEST_CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let value = n;
    for (let bit = 0; bit < 8; bit++) {
      value = value & 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
    }
    table[n] = value >>> 0;
  }
  return table;
})();

function testCrc32(bytes) {
  let value = 0xffffffff;
  for (const byte of bytes) value = TEST_CRC_TABLE[(value ^ byte) & 0xff] ^ (value >>> 8);
  return (value ^ 0xffffffff) >>> 0;
}

/**
 * entries: [{name, data?, method?, flags?, crc?, uncompressed?, compressed?}]
 * The declared sizes can differ from the actual data so a reader can be tested
 * for rejecting content before it reads or allocates the payload.
 */
function rawZip(entries) {
  const prepared = entries.map((entry) => {
    const name = Buffer.from(entry.name, "utf8");
    const data = Buffer.from(entry.data ?? []);
    return {
      name,
      data,
      method: entry.method ?? 0,
      flags: entry.flags ?? 0x0800,
      crc: entry.crc ?? testCrc32(data),
      uncompressed: entry.uncompressed ?? data.length,
      compressed: entry.compressed ?? data.length,
    };
  });
  let localSize = 0;
  let centralSize = 0;
  for (const entry of prepared) {
    localSize += 30 + entry.name.length + entry.data.length;
    centralSize += 46 + entry.name.length;
  }
  const out = Buffer.alloc(localSize + centralSize + 22);
  let offset = 0;
  const localOffsets = [];
  for (const entry of prepared) {
    localOffsets.push(offset);
    out.writeUInt32LE(0x04034b50, offset);
    out.writeUInt16LE(20, offset + 4);
    out.writeUInt16LE(entry.flags, offset + 6);
    out.writeUInt16LE(entry.method, offset + 8);
    out.writeUInt32LE(entry.crc, offset + 14);
    out.writeUInt32LE(entry.compressed, offset + 18);
    out.writeUInt32LE(entry.uncompressed, offset + 22);
    out.writeUInt16LE(entry.name.length, offset + 26);
    out.writeUInt16LE(0, offset + 28);
    entry.name.copy(out, offset + 30);
    entry.data.copy(out, offset + 30 + entry.name.length);
    offset += 30 + entry.name.length + entry.data.length;
  }
  const centralOffset = offset;
  prepared.forEach((entry, index) => {
    out.writeUInt32LE(0x02014b50, offset);
    out.writeUInt16LE(20, offset + 4);
    out.writeUInt16LE(20, offset + 6);
    out.writeUInt16LE(entry.flags, offset + 8);
    out.writeUInt16LE(entry.method, offset + 10);
    out.writeUInt32LE(entry.crc, offset + 16);
    out.writeUInt32LE(entry.compressed, offset + 20);
    out.writeUInt32LE(entry.uncompressed, offset + 24);
    out.writeUInt16LE(entry.name.length, offset + 28);
    out.writeUInt16LE(0, offset + 30);
    out.writeUInt16LE(0, offset + 32);
    out.writeUInt16LE(0, offset + 34);
    out.writeUInt32LE(localOffsets[index], offset + 42);
    entry.name.copy(out, offset + 46);
    offset += 46 + entry.name.length;
  });
  out.writeUInt32LE(0x06054b50, offset);
  out.writeUInt16LE(prepared.length, offset + 8);
  out.writeUInt16LE(prepared.length, offset + 10);
  out.writeUInt32LE(offset - centralOffset, offset + 12);
  out.writeUInt32LE(centralOffset, offset + 16);
  return new Uint8Array(out);
}

// --- fixtures -------------------------------------------------------------

const SAMPLE_RATE = 44100;
const FRAMES = 4410;
const CHANNELS = 2;

function backingWav({ frames = FRAMES, sampleRate = SAMPLE_RATE, channels = CHANNELS } = {}) {
  const channelData = [];
  for (let channel = 0; channel < channels; channel++) {
    const samples = new Float32Array(frames);
    for (let i = 0; i < frames; i++) {
      // 500 samples of leading silence, then a deterministic tone.
      if (i < 500) continue;
      samples[i] = Math.sin((2 * Math.PI * (i - 500)) / 97) * 0.2 * (channel === 0 ? 1 : -1);
    }
    channelData.push(samples);
  }
  return encodeWav(channelData, sampleRate);
}

function baseManifest(backing, overrides = {}) {
  return {
    format: "rudimentsong",
    schemaVersion: "1.0",
    audio: {
      sampleRate: SAMPLE_RATE,
      sampleCount: FRAMES,
      channels: CHANNELS,
      sha256: nodeSha256(backing),
    },
    timeline: {
      timeOriginSample: 0,
      offsets: { backing: 0, drums: 0, events: 0, tempo: 0, edits: 0 },
    },
    processing: { identity: "drum-converter/test" },
    warnings: [],
    reviewStatus: "unreviewed",
    ...overrides,
  };
}

function rawPackage({ backing = backingWav(), manifest = undefined, extra = [] } = {}) {
  const entries = [];
  if (manifest !== null) {
    entries.push({
      name: "manifest.json",
      data: utf8(JSON.stringify(manifest ?? baseManifest(backing))),
    });
  }
  if (backing !== null) entries.push({ name: "backing.wav", data: backing });
  entries.push(...extra);
  return rawZip(entries);
}

const eventsJson = (events) => ({ name: "events.json", data: utf8(JSON.stringify({ schemaVersion: "1.0", events })) });
const tempoJson = (tempo) => ({ name: "tempo.json", data: utf8(JSON.stringify({ schemaVersion: "1.0", tempo })) });
const editsJson = (edits) => ({ name: "edits.json", data: utf8(JSON.stringify({ schemaVersion: "1.0", edits })) });

function richFixture() {
  const backing = backingWav();
  const drumsMidi = writeMidi(
    [
      { time: 3000 / SAMPLE_RATE, classIndex: 4, instrument: "cymbal" },
      { time: 3000 / SAMPLE_RATE, classIndex: 4, instrument: "cymbal" },
      { time: 3100 / SAMPLE_RATE, classIndex: 4, instrument: "cymbal" },
    ],
    { velocity: 100 },
  );
  const events = [
    {
      id: "evt-pickup",
      sample: 10, // pickup before the first beat, still inside the timeline
      instrument: "snare",
      articulation: "generic",
      score: 0.41,
      velocity: 80,
      velocitySource: "detector",
      editOverride: { velocity: 90 },
    },
    {
      id: "evt-after-silence",
      sample: 1000, // leading silence is kept in backing.wav
      instrument: "kick",
      articulation: "generic",
      score: 0.88,
      velocity: 100,
      velocitySource: "estimated",
    },
    {
      id: "evt-sim-kick",
      sample: 2000,
      instrument: "kick",
      articulation: "generic",
      score: 0.9,
      velocity: 110,
      velocitySource: "detector",
    },
    {
      id: "evt-sim-snare",
      sample: 2000, // simultaneous hit, different family
      instrument: "snare",
      articulation: "generic",
      score: 0.7,
      velocity: 96,
      velocitySource: "detector",
    },
    {
      id: "evt-double-1",
      sample: 2100,
      instrument: "snare",
      articulation: "generic",
      score: 0.55,
      velocity: 70,
      velocitySource: "estimated",
    },
    {
      id: "evt-double-2",
      sample: 2110, // a double, not a duplicate
      instrument: "snare",
      articulation: "generic",
      score: 0.58,
      velocity: 74,
      velocitySource: "estimated",
    },
    {
      id: "evt-cymbal-generic",
      sample: 3000, // generic cymbal and definite crash at the same sample
      instrument: "cymbal",
      articulation: "generic",
      score: 0.81,
      velocity: 101,
      velocitySource: "detector",
    },
    {
      id: "evt-cymbal-crash",
      sample: 3000,
      instrument: "cymbal",
      articulation: "crash",
      score: 0.95,
      velocity: 115,
      velocitySource: "detector",
    },
    {
      id: "evt-cymbal-ride",
      sample: 3100,
      instrument: "cymbal",
      articulation: "ride",
      score: 0.6,
      velocity: 88,
      velocitySource: "fixed",
    },
  ];
  const tempo = [
    { sample: 0, microsecondsPerQuarter: 500000 },
    { sample: 2000, microsecondsPerQuarter: 400000 },
  ];
  const edits = [{ eventId: "evt-double-2", velocity: 120, velocitySource: "user" }];
  return {
    backing,
    drumsMidi,
    events,
    tempo,
    edits,
    manifest: {
      timeline: {
        timeOriginSample: 250,
        offsets: { backing: 0, drums: 7, events: 0, tempo: 0, edits: 0 },
      },
      processing: {
        identity: "drum-converter/test+openunmix+adtof",
        pipeline: "drum-converter",
        pipelineVersion: "0.1.0",
      },
      warnings: ["velocity estimated for two hits"],
      reviewStatus: "reviewed",
    },
  };
}

function expectCode(fn, code) {
  assert.throws(fn, (error) => {
    assert.ok(error instanceof SongPackageError, `expected SongPackageError, got ${error}`);
    assert.equal(error.code, code, error.message);
    return true;
  });
}

// --- tests ----------------------------------------------------------------

test("SHA-256 and CRC-32 match published vectors", () => {
  assert.equal(
    sha256Hex(utf8("")),
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  );
  assert.equal(
    sha256Hex(utf8("abc")),
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
  );
  assert.equal(crc32(utf8("123456789")), 0xcbf43926);
});

test("ZIP container round-trips stored entries and rejects unsafe names", () => {
  const archive = writeZipArchive([
    { name: "manifest.json", data: utf8("{}") },
    { name: "backing.wav", data: new Uint8Array([1, 2, 3, 4]) },
  ]);
  const entries = readZipArchive(archive);
  assert.deepEqual([...entries.keys()], ["manifest.json", "backing.wav"]);
  assert.deepEqual(entries.get("backing.wav"), new Uint8Array([1, 2, 3, 4]));

  expectCode(() => writeZipArchive([{ name: "../escape", data: new Uint8Array() }]), "unsafe-path");
  expectCode(
    () =>
      writeZipArchive([
        { name: "same", data: new Uint8Array() },
        { name: "same", data: new Uint8Array() },
      ]),
    "duplicate-entry",
  );
});

test("audio-only package round-trips manifest facts and rejects wrong WAV facts", () => {
  const backing = backingWav();
  const bytes = writeSongPackage({
    backingWav: backing,
    manifest: {
      timeline: { timeOriginSample: 42 },
      processing: { identity: "audio-only" },
    },
  });
  const result = readSongPackage(bytes);
  assert.equal(result.manifest.format, "rudimentsong");
  assert.equal(result.manifest.schemaVersion, "1.0");
  assert.deepEqual(result.manifest.audio, {
    sampleRate: SAMPLE_RATE,
    sampleCount: FRAMES,
    channels: CHANNELS,
    sha256: nodeSha256(backing),
  });
  assert.equal(result.manifest.timeline.timeOriginSample, 42);
  assert.deepEqual(result.backingWav, backing);
  assert.equal(result.drumsMidi, null);
  assert.deepEqual(result.events, []);
  assert.deepEqual(result.tempo, []);
  assert.deepEqual(result.edits, []);

  // The manifest cannot claim a different sample count than the WAV contains.
  const wrong = rawPackage({
    backing,
    manifest: baseManifest(backing, {
      audio: { ...baseManifest(backing).audio, sampleCount: FRAMES + 1 },
    }),
  });
  expectCode(() => readSongPackage(wrong), "audio-mismatch");
});

test("rich package round-trips pickup, silence, simultaneity, doubles, cymbals and tempo", () => {
  const fixture = richFixture();
  const bytes = writeSongPackage({ ...fixture, backingWav: fixture.backing });
  const result = readSongPackage(bytes);

  assert.deepEqual(result.backingWav, fixture.backing);
  assert.deepEqual(result.drumsMidi, fixture.drumsMidi);
  assert.deepEqual(result.tempo, fixture.tempo);
  assert.equal(result.manifest.timeline.timeOriginSample, 250);
  assert.deepEqual(result.manifest.timeline.offsets, {
    backing: 0,
    drums: 7,
    events: 0,
    tempo: 0,
    edits: 0,
  });
  assert.equal(result.manifest.processing.identity, "drum-converter/test+openunmix+adtof");
  assert.deepEqual(result.manifest.warnings, ["velocity estimated for two hits"]);
  assert.equal(result.manifest.reviewStatus, "reviewed");

  const byId = new Map(result.events.map((event) => [event.id, event]));
  assert.equal(result.events.length, fixture.events.length);
  assert.equal(byId.get("evt-pickup").sample, 10, "pickup is preserved");
  assert.equal(byId.get("evt-pickup").editOverride.velocity, 90);
  assert.equal(byId.get("evt-after-silence").sample, 1000, "leading silence is preserved");
  assert.equal(byId.get("evt-sim-kick").sample, byId.get("evt-sim-snare").sample, "simultaneous hits");
  assert.deepEqual(
    [byId.get("evt-double-1").sample, byId.get("evt-double-2").sample],
    [2100, 2110],
    "doubles are not merged",
  );
  assert.equal(byId.get("evt-double-2").editOverride.velocity, 120);
  assert.equal(byId.get("evt-cymbal-generic").instrument, "cymbal");
  assert.equal(byId.get("evt-cymbal-generic").articulation, "generic");
  assert.equal(byId.get("evt-cymbal-crash").articulation, "crash");
  assert.equal(byId.get("evt-cymbal-ride").articulation, "ride");

  // MIDI has one GM 49 key for both cymbal hits at the same time, but the
  // package keeps the generic cymbal distinct from the definite crash.
  let gm49 = 0;
  for (let i = 0; i < fixture.drumsMidi.length - 2; i++) {
    if (fixture.drumsMidi[i] === 0x99 && fixture.drumsMidi[i + 1] === 49) gm49 += 1;
  }
  assert.equal(gm49, 2, "the two simultaneous cymbal hits collapse in MIDI only");
});

test("writer output is deterministic", () => {
  const fixture = richFixture();
  const options = { ...fixture, backingWav: fixture.backing };
  assert.deepEqual(writeSongPackage(options), writeSongPackage(options));
});

test("rejects wrong audio hash", () => {
  const backing = backingWav();
  const manifest = baseManifest(backing, {
    audio: { ...baseManifest(backing).audio, sha256: "0".repeat(64) },
  });
  expectCode(() => readSongPackage(rawPackage({ backing, manifest })), "audio-hash-mismatch");
});

test("rejects unsupported major versions", () => {
  const backing = backingWav();
  const manifest = baseManifest(backing, { schemaVersion: "2.0" });
  expectCode(() => readSongPackage(rawPackage({ backing, manifest })), "unsupported-version");

  const events = rawPackage({
    backing,
    extra: [
      {
        name: "events.json",
        data: utf8(JSON.stringify({ schemaVersion: "2.0", events: [] })),
      },
    ],
  });
  expectCode(() => readSongPackage(events), "unsupported-version");
});

test("rejects missing backing audio and missing manifest", () => {
  const backing = backingWav();
  const manifestOnly = rawZip([
    { name: "manifest.json", data: utf8(JSON.stringify(baseManifest(backing))) },
  ]);
  expectCode(() => readSongPackage(manifestOnly), "missing-entry");

  const backingOnly = rawZip([{ name: "backing.wav", data: backing }]);
  expectCode(() => readSongPackage(backingOnly), "missing-entry");
});

test("rejects invalid event positions and articulations", () => {
  const backing = backingWav();
  const tooLate = rawPackage({
    backing,
    extra: [
      eventsJson([
        {
          id: "late",
          sample: FRAMES,
          instrument: "snare",
          articulation: "generic",
          velocity: 100,
          velocitySource: "detector",
        },
      ]),
    ],
  });
  expectCode(() => readSongPackage(tooLate), "invalid-event");

  const badArticulation = rawPackage({
    backing,
    extra: [
      eventsJson([
        {
          id: "bad",
          sample: 10,
          instrument: "cymbal",
          articulation: "floor-tom",
          velocity: 100,
          velocitySource: "detector",
        },
      ]),
    ],
  });
  expectCode(() => readSongPackage(badArticulation), "invalid-event");

  const negative = rawPackage({
    backing,
    extra: [
      eventsJson([
        {
          id: "negative",
          sample: -1,
          instrument: "snare",
          velocity: 100,
          velocitySource: "detector",
        },
      ]),
    ],
  });
  assert.throws(() => readSongPackage(negative), /sample/);
});

test("rejects ambiguous duplicates in the archive, in events and in edits", () => {
  const backing = backingWav();
  const duplicateName = rawZip([
    { name: "manifest.json", data: utf8(JSON.stringify(baseManifest(backing))) },
    { name: "backing.wav", data: backing },
    { name: "events.json", data: utf8('{"events":[]}') },
    { name: "events.json", data: utf8('{"events":[]}') },
  ]);
  expectCode(() => readSongPackage(duplicateName), "duplicate-entry");

  const duplicateIdentity = rawPackage({
    backing,
    extra: [
      eventsJson([
        { id: "a", sample: 10, instrument: "snare", velocity: 100, velocitySource: "detector" },
        { id: "b", sample: 10, instrument: "snare", velocity: 90, velocitySource: "detector" },
      ]),
    ],
  });
  expectCode(() => readSongPackage(duplicateIdentity), "duplicate-event");

  const duplicateId = rawPackage({
    backing,
    extra: [
      eventsJson([
        { id: "same", sample: 10, instrument: "snare", velocity: 100, velocitySource: "detector" },
        { id: "same", sample: 20, instrument: "snare", velocity: 90, velocitySource: "detector" },
      ]),
    ],
  });
  expectCode(() => readSongPackage(duplicateId), "duplicate-event");

  const duplicateEdit = rawPackage({
    backing,
    extra: [
      eventsJson([
        { id: "a", sample: 10, instrument: "snare", velocity: 100, velocitySource: "detector" },
      ]),
      editsJson([{ eventId: "a", velocity: 80 }, { eventId: "a", velocity: 70 }]),
    ],
  });
  expectCode(() => readSongPackage(duplicateEdit), "duplicate-event");
});

test("rejects unsafe entry paths", () => {
  const names = [
    "../manifest.json",
    "/manifest.json",
    "dir/../manifest.json",
    "dir\\manifest.json",
    "C:manifest.json",
    "manifest.json/",
    "a//b",
  ];
  for (const name of names) {
    const bytes = rawZip([{ name, data: utf8("{}") }]);
    expectCode(() => readSongPackage(bytes), "unsafe-path");
  }
});

test("rejects oversized expanded content from the central directory before reading it", () => {
  const backing = backingWav();
  const declared = DEFAULT_LIMITS.maxEntryBytes + 1;
  const bytes = rawZip([
    { name: "manifest.json", data: utf8(JSON.stringify(baseManifest(backing))) },
    {
      name: "backing.wav",
      data: new Uint8Array([0]),
      uncompressed: declared,
      compressed: declared,
    },
  ]);
  expectCode(() => readSongPackage(bytes), "oversized");

  // A caller-tightened limit is honoured too.
  const valid = writeSongPackage({ backingWav: backing, manifest: { processing: { identity: "x" } } });
  expectCode(() => readSongPackage(valid, { limits: { maxEntryBytes: 100 } }), "oversized");
});

test("rejects unsupported compression, bad CRC and non-ZIP input", () => {
  const compressed = rawZip([{ name: "manifest.json", data: utf8("{}"), method: 8 }]);
  expectCode(() => readSongPackage(compressed), "unsupported-compression");

  const badCrc = rawZip([{ name: "manifest.json", data: utf8("{}"), crc: 0 }]);
  expectCode(() => readSongPackage(badCrc), "invalid-zip");

  expectCode(() => readSongPackage(utf8("not a zip")), "invalid-zip");
});

test("rejects invalid JSON", () => {
  const bytes = rawZip([
    { name: "manifest.json", data: utf8("{not json") },
    { name: "backing.wav", data: backingWav() },
  ]);
  expectCode(() => readSongPackage(bytes), "invalid-json");
});

test("excludes the original song and model binaries", () => {
  const backing = backingWav();
  for (const name of ["original.wav", "model.onnx", "drums-core.onnx"]) {
    const bytes = rawPackage({ backing, extra: [{ name, data: new Uint8Array([1]) }] });
    expectCode(() => readSongPackage(bytes), "unexpected-entry");
  }
});

test("failed loads leave the previous package state intact", () => {
  const store = createSongPackageStore();
  const first = store.load(
    writeSongPackage({ backingWav: backingWav(), manifest: { processing: { identity: "first" } } }),
  );
  assert.equal(store.state, first);

  const backing = backingWav();
  const rejected = [
    rawPackage({
      backing,
      manifest: baseManifest(backing, {
        audio: { ...baseManifest(backing).audio, sha256: "0".repeat(64) },
      }),
    }),
    rawPackage({ backing, manifest: baseManifest(backing, { schemaVersion: "2.0" }) }),
    rawZip([{ name: "manifest.json", data: utf8(JSON.stringify(baseManifest(backing))) }]),
    rawPackage({
      backing,
      extra: [
        eventsJson([
          {
            id: "late",
            sample: FRAMES,
            instrument: "snare",
            velocity: 100,
            velocitySource: "detector",
          },
        ]),
      ],
    }),
    rawZip([{ name: "../manifest.json", data: utf8("{}") }]),
    rawZip([
      { name: "manifest.json", data: utf8(JSON.stringify(baseManifest(backing))) },
      {
        name: "backing.wav",
        data: new Uint8Array([0]),
        uncompressed: DEFAULT_LIMITS.maxEntryBytes + 1,
        compressed: DEFAULT_LIMITS.maxEntryBytes + 1,
      },
    ]),
  ];
  for (const bytes of rejected) {
    assert.throws(() => store.load(bytes), SongPackageError);
    assert.equal(store.state, first, "a rejected package must not replace the loaded one");
    assert.equal(store.state.manifest.processing.identity, "first");
  }

  const second = store.load(
    writeSongPackage({ backingWav: backingWav(), manifest: { processing: { identity: "second" } } }),
  );
  assert.equal(store.state, second);
  assert.equal(store.state.manifest.processing.identity, "second");
});
