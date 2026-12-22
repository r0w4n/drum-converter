// Small Standard MIDI File writer (format 1, one drum track on channel 10).
// Pinned, dependency-free and structurally tested; see test/midi.test.mjs.

import { classForIndex, instrumentForPitch } from "./taxonomy.js";

export const TICKS_PER_QUARTER = 480;
export const TEMPO_MICROSECONDS = 500000; // 120 bpm
export const TICKS_PER_SECOND = (TICKS_PER_QUARTER * 1e6) / TEMPO_MICROSECONDS; // 960
export const NOTE_DURATION_SECONDS = 0.05;
export const DRUM_CHANNEL = 9; // zero-based channel 9 == MIDI channel 10
const MAX_TEMPO_MICROSECONDS = 0xffffff;

function variableLength(value) {
  if (!Number.isInteger(value) || value < 0) throw new Error(`invalid delta ${value}`);
  const bytes = [value & 0x7f];
  let rest = value >> 7;
  while (rest > 0) {
    bytes.unshift((rest & 0x7f) | 0x80);
    rest >>= 7;
  }
  return bytes;
}

function ascii(text) {
  return [...text].map((character) => character.charCodeAt(0));
}

function uint32(value) {
  return [(value >>> 24) & 0xff, (value >>> 16) & 0xff, (value >>> 8) & 0xff, value & 0xff];
}

export function secondsToTicks(seconds) {
  return Math.round(seconds * TICKS_PER_SECOND);
}

function requireTempoMap(tempoMap) {
  if (
    !tempoMap ||
    typeof tempoMap.beatAtSample !== "function" ||
    typeof tempoMap.tempoEvents !== "function" ||
    !Number.isFinite(tempoMap.sampleRate) ||
    tempoMap.sampleRate <= 0
  ) {
    throw new TypeError("tempoMap must be a tempo map from createTempoMap");
  }
  return tempoMap;
}

/**
 * Convert seconds to MIDI ticks through a tempo map.
 *
 * Ticks are quarter-note beats times `TICKS_PER_QUARTER`, so the map's beat
 * anchors (not a fixed BPM) own the conversion. The result is rounded once,
 * from the absolute position, never accumulated.
 */
export function secondsToTicksAt(tempoMap, seconds) {
  const map = requireTempoMap(tempoMap);
  if (!Number.isFinite(seconds)) throw new Error(`invalid time ${seconds}`);
  const beat = map.beatAtSample(seconds * map.sampleRate);
  if (beat === null || beat === undefined) {
    throw new Error("the tempo grid is unknown; mark beats before exporting MIDI");
  }
  const tick = Math.round(beat * TICKS_PER_QUARTER);
  if (tick < 0) throw new Error(`time ${seconds}s is before the first marked beat (tick ${tick})`);
  return tick;
}

function tempoMetaEvents(tempoMap) {
  if (!tempoMap) {
    return [
      {
        tick: 0,
        order: -1,
        bytes: [
          0xff,
          0x51,
          0x03,
          (TEMPO_MICROSECONDS >> 16) & 0xff,
          (TEMPO_MICROSECONDS >> 8) & 0xff,
          TEMPO_MICROSECONDS & 0xff,
        ],
      },
    ];
  }
  const map = requireTempoMap(tempoMap);
  const byTick = new Map();
  for (const event of map.tempoEvents()) {
    const tick = Math.round(event.beat * TICKS_PER_QUARTER);
    const microseconds = Math.min(
      MAX_TEMPO_MICROSECONDS,
      Math.max(1, Math.round(event.microsecondsPerQuarter)),
    );
    if (!Number.isFinite(tick) || tick < 0) {
      throw new Error(`tempo anchor at beat ${event.beat} cannot be written to MIDI`);
    }
    // Two anchors that round to the same tick cannot both be represented; the
    // later anchor wins so the tempo after that tick is the derived one.
    byTick.set(tick, microseconds);
  }
  if (!byTick.has(0)) {
    const first = [...byTick.values()][0] ?? TEMPO_MICROSECONDS;
    byTick.set(0, first);
  }
  return [...byTick.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([tick, microseconds]) => ({
      tick,
      order: -1,
      bytes: [
        0xff,
        0x51,
        0x03,
        (microseconds >> 16) & 0xff,
        (microseconds >> 8) & 0xff,
        microseconds & 0xff,
      ],
    }));
}

/**
 * Resolve the GM pitch an onset is written as.
 *
 * When the onset carries an ADTOF ``classIndex`` the taxonomy owns the pitch,
 * so a picker change cannot silently change the MIDI semantics. A supplied
 * pitch must agree with it. An onset without a class is a generic MIDI note and
 * is passed through unchanged.
 * @param {{pitch?:number,classIndex?:number}} onset
 * @returns {number}
 */
export function resolveOnsetPitch(onset) {
  if (Number.isInteger(onset.classIndex)) {
    const entry = classForIndex(onset.classIndex);
    if (onset.pitch !== undefined && onset.pitch !== entry.gm_pitch) {
      throw new Error(
        `onset pitch ${onset.pitch} disagrees with taxonomy pitch ${entry.gm_pitch} for ${entry.label}`,
      );
    }
    return entry.gm_pitch;
  }
  if (!Number.isInteger(onset.pitch) || onset.pitch < 0 || onset.pitch > 127) {
    throw new Error(`invalid MIDI pitch ${onset.pitch}`);
  }
  return onset.pitch;
}

/**
 * Serialise detected onsets to a Standard MIDI File.
 *
 * Without `tempoMap` the historical fixed 120 BPM timing is kept. With a map
 * every derived tempo change is written, and note ticks come from the map's
 * beat anchors. Note-offs still sort before note-ons at the same tick.
 *
 * @param {Array<{time:number,pitch?:number,classIndex?:number}>} onsets
 * @param {{velocity?:number, durationSeconds?:number, trackName?:string, tempoMap?:object|null}} [options]
 * @returns {Uint8Array}
 */
export function writeMidi(
  onsets,
  {
    velocity = 100,
    durationSeconds = NOTE_DURATION_SECONDS,
    trackName = "ADTOF (fixed velocity)",
    tempoMap = null,
  } = {},
) {
  if (!Number.isInteger(velocity) || velocity < 1 || velocity > 127) {
    throw new Error(`velocity must be 1..127, got ${velocity}`);
  }
  const tickAt = tempoMap
    ? (seconds) => secondsToTicksAt(tempoMap, seconds)
    : (seconds) => secondsToTicks(seconds);

  const events = tempoMetaEvents(tempoMap);
  const seen = new Set();
  for (const onset of onsets) {
    if (!Number.isFinite(onset.time) || onset.time < 0) throw new Error("onset time must be >= 0");
    const pitch = resolveOnsetPitch(onset);
    // The merged cymbal class is documented as GM 49; every other product
    // class has its own GM key. Keep the reverse lookup exercised so an
    // accidental pitch change in taxonomy.json is caught here.
    const instrument = instrumentForPitch(pitch);
    if (instrument !== undefined && onset.instrument !== undefined && onset.instrument !== instrument) {
      throw new Error(`onset instrument ${onset.instrument} disagrees with pitch ${pitch}`);
    }
    const start = tickAt(onset.time);
    const key = `${start}:${pitch}`;
    if (seen.has(key)) continue; // identical simultaneous hits are one note
    seen.add(key);
    const end = tickAt(onset.time + durationSeconds);
    const length = Math.max(1, end - start);
    events.push({ tick: start, order: 1, bytes: [0x90 | DRUM_CHANNEL, pitch, velocity] });
    events.push({ tick: start + length, order: 0, bytes: [0x80 | DRUM_CHANNEL, pitch, 0] });
  }
  // At equal ticks note-offs come first so repeated pitches never overlap, and
  // tempo changes come before both so the tick they start is already timed.
  events.sort((a, b) => a.tick - b.tick || a.order - b.order || a.bytes[1] - b.bytes[1]);

  const track = [
    ...variableLength(0),
    0xff,
    0x03,
    trackName.length,
    ...ascii(trackName),
    ...variableLength(0),
    0xc0 | DRUM_CHANNEL,
    0x00, // GM standard drum kit
  ];
  let previousTick = 0;
  for (const event of events) {
    track.push(...variableLength(event.tick - previousTick), ...event.bytes);
    previousTick = event.tick;
  }
  track.push(...variableLength(0), 0xff, 0x2f, 0x00);

  const header = [...ascii("MThd"), ...uint32(6), 0x00, 0x01, 0x00, 0x01, 0x01, 0xe0];
  const trackChunk = [...ascii("MTrk"), ...uint32(track.length), ...track];
  return Uint8Array.from([...header, ...trackChunk]);
}
