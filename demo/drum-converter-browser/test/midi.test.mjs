// Structural validation of the MIDI writer with an independent parser.

import assert from "node:assert/strict";
import test from "node:test";

import { CLASS_PITCHES, pickOnsets } from "../src/adtof/peak-picking.js";
import { TICKS_PER_QUARTER, TEMPO_MICROSECONDS, writeMidi } from "../src/adtof/midi.js";

function readVariableLength(bytes, offset) {
  let value = 0;
  for (;;) {
    const byte = bytes[offset++];
    value = (value << 7) | (byte & 0x7f);
    if (!(byte & 0x80)) return { value, offset };
  }
}

function ascii(bytes, offset, length) {
  return String.fromCharCode(...bytes.slice(offset, offset + length));
}

function parseMidi(buffer) {
  assert.equal(ascii(buffer, 0, 4), "MThd", "header chunk id");
  const headerLength = (buffer[4] << 24) | (buffer[5] << 16) | (buffer[6] << 8) | buffer[7];
  assert.equal(headerLength, 6);
  const format = (buffer[8] << 8) | buffer[9];
  const tracks = (buffer[10] << 8) | buffer[11];
  const division = (buffer[12] << 8) | buffer[13];
  assert.equal(ascii(buffer, 14, 4), "MTrk", "track chunk id");
  const trackLength =
    (buffer[18] << 24) | (buffer[19] << 16) | (buffer[20] << 8) | buffer[21];
  assert.equal(22 + trackLength, buffer.length, "track length covers the file");

  const events = [];
  let offset = 22;
  let tick = 0;
  let runningStatus = null;
  const end = 22 + trackLength;
  while (offset < end) {
    const delta = readVariableLength(buffer, offset);
    offset = delta.offset;
    tick += delta.value;
    let status = buffer[offset];
    if (status & 0x80) {
      offset++;
      if (status < 0xf0) runningStatus = status;
    } else {
      assert.ok(runningStatus !== null, "running status must follow a status byte");
      status = runningStatus;
    }
    if (status === 0xff) {
      const type = buffer[offset++];
      const length = readVariableLength(buffer, offset);
      offset = length.offset;
      const data = buffer.slice(offset, offset + length.value);
      offset += length.value;
      events.push({ tick, meta: type, data: [...data] });
      if (type === 0x2f) break;
      continue;
    }
    const type = status & 0xf0;
    const channel = status & 0x0f;
    const dataLength = type === 0xc0 || type === 0xd0 ? 1 : 2;
    const data = [...buffer.slice(offset, offset + dataLength)];
    offset += dataLength;
    events.push({ tick, type, channel, data });
  }
  return { format, tracks, division, events };
}

function onsets(spec) {
  // spec: [timeSeconds, pitch, classIndex?]
  return spec.map(([time, pitch]) => ({ time, pitch }));
}

test("writes a valid format-1 drum track with GM pitches and fixed velocity", () => {
  const input = onsets([
    [0.0, 35],
    [0.5, 38],
    [0.5, 42],
    [1.234, 47],
    [2.0, 49],
  ]);
  const midi = writeMidi(input, { velocity: 100 });
  const parsed = parseMidi(midi);

  assert.equal(parsed.format, 1);
  assert.equal(parsed.tracks, 1);
  assert.equal(parsed.division, TICKS_PER_QUARTER);

  const tempo = parsed.events.find((event) => event.meta === 0x51);
  assert.deepEqual(tempo.data, [
    (TEMPO_MICROSECONDS >> 16) & 0xff,
    (TEMPO_MICROSECONDS >> 8) & 0xff,
    TEMPO_MICROSECONDS & 0xff,
  ]);
  const program = parsed.events.find((event) => event.type === 0xc0);
  assert.equal(program.channel, 9, "drum channel 10 (zero-based 9)");
  assert.deepEqual(program.data, [0]);

  const noteOns = parsed.events.filter((event) => event.type === 0x90);
  const noteOffs = parsed.events.filter((event) => event.type === 0x80);
  assert.equal(noteOns.length, input.length);
  assert.equal(noteOffs.length, input.length);
  for (const event of noteOns) {
    assert.equal(event.channel, 9);
    assert.equal(event.data[1], 100, "fixed velocity");
    assert.ok(CLASS_PITCHES.includes(event.data[0]), "documented GM pitch");
  }
  for (const event of noteOffs) {
    assert.equal(event.data[1], 0);
  }

  // every note-on has a note-off of the same pitch 48 ticks (50 ms) later
  for (const on of noteOns) {
    const off = noteOffs.find((event) => event.data[0] === on.data[0] && event.tick > on.tick);
    assert.ok(off, `note-off for pitch ${on.data[0]}`);
    assert.equal(off.tick - on.tick, 48);
  }

  // absolute times survive the tick conversion (960 ticks per second)
  const bass = noteOns.find((event) => event.data[0] === 35);
  const snare = noteOns.find((event) => event.data[0] === 38);
  assert.equal(bass.tick, 0);
  assert.equal(snare.tick, 480);
  assert.equal(noteOns.find((event) => event.data[0] === 47).tick, Math.round(1.234 * 960));

  const endOfTrack = parsed.events.at(-1);
  assert.equal(endOfTrack.meta, 0x2f);
});

test("empty transcription still produces a structurally valid file", () => {
  const parsed = parseMidi(writeMidi([]));
  assert.equal(parsed.events.at(-1).meta, 0x2f);
  assert.equal(parsed.events.some((event) => event.type === 0x90), false);
});

test("identical simultaneous hits are merged into one note", () => {
  const parsed = parseMidi(writeMidi(onsets([[1.0, 38], [1.0, 38]])));
  const noteEvents = parsed.events.filter((event) => event.type === 0x90 || event.type === 0x80);
  assert.deepEqual(
    noteEvents.map((event) => event.type),
    [0x90, 0x80],
  );
});

test("rejects invalid pitches and velocities", () => {
  assert.throws(() => writeMidi(onsets([[0, 200]])));
  assert.throws(() => writeMidi(onsets([[0, 38]]), { velocity: 0 }));
  assert.throws(() => writeMidi(onsets([[-1, 38]])));
});

test("peak picking applies per-class thresholds and local maxima", () => {
  const frames = 6;
  const activations = new Float32Array(frames * 5);
  // class 0 (threshold 0.22): a peak at frame 2
  activations[1 * 5 + 0] = 0.1;
  activations[2 * 5 + 0] = 0.5;
  activations[3 * 5 + 0] = 0.2;
  // class 2 (threshold 0.32): below threshold
  activations[2 * 5 + 2] = 0.3;
  // class 4 (threshold 0.30): peak at frame 3
  activations[3 * 5 + 4] = 0.9;
  const detected = pickOnsets(activations, frames);
  assert.deepEqual(
    detected.map((onset) => [onset.frame, onset.label]),
    [
      [2, "BD"],
      [3, "CY+RD"],
    ],
  );
});
