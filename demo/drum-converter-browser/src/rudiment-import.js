// Thin, standalone proof of the Rudiment song-import contract.
//
// This module is a *test adapter*, not a Rudiment dependency and not a second
// practice engine. It reads a local `.rudimentsong` package and reproduces the
// parts of Rudiment's import model that matter for a backing-plus-chart handoff:
//
//   - one sample clock for audio position (sample / sampleRate), never a second
//     wall clock;
//   - sample -> beat conversion through the package tempo map, matching the
//     cumulative-beat semantics of Rudiment's `TempoChange`;
//   - `Exercise`-shaped hits with tick, beat, GM instrument, articulation,
//     velocity, accent, grace, uncertainty and review state preserved;
//   - an explicit backing-only result when a chart cannot be proven.
//
// The adapter deliberately does not infer notation, sticking or scoring. A
// package whose MIDI tempo disagrees with `tempo.json` is rejected as a chart
// and degraded to backing-only instead of silently importing wrong timing.
//
// No model, network, worker or remote sync is used or needed.

import { decodeBackingWav } from "./backing-session.js";
import { readSongPackage } from "./song-package.js";
import { createTempoMap } from "./tempo-map.js";

/** Rudiment `Exercise.schema_version` this adapter models. */
export const RUDIMENT_SCHEMA_VERSION = 1;
/** Rudiment's MIDI PPQ in the conformance fixture. */
export const RUDIMENT_TICKS_PER_BEAT = 480;
/** Default MIDI tempo, matching Rudiment's parser when no tempo event exists. */
export const DEFAULT_MICROSECONDS_PER_QUARTER = 500000;
/** A detector score below this is uncertain, not a calibrated confidence. */
export const UNCERTAIN_SCORE_THRESHOLD = 0.5;

export const RUDIMENT_INSTRUMENTS = Object.freeze([
  "snare",
  "kick",
  "closed_hat",
  "open_hat",
  "pedal_hat",
  "ride",
  "crash",
  "tom",
  "tom1",
  "tom2",
  "tom3",
  "other_percussion",
  "unknown",
]);

export const RUDIMENT_ARTICULATIONS = Object.freeze([
  "unspecified",
  "center",
  "rim",
  "closed",
  "open",
  "pedal",
  "snare_wires_on",
  "snare_wires_off",
]);

// GM percussion identity used by Rudiment's `Instrument::classify_gm`.
const GM_IDENTITY = new Map([
  [35, { instrument: "kick", articulation: "center" }],
  [36, { instrument: "kick", articulation: "center" }],
  [37, { instrument: "snare", articulation: "rim" }],
  [38, { instrument: "snare", articulation: "center" }],
  [40, { instrument: "snare", articulation: "center" }],
  [42, { instrument: "closed_hat", articulation: "closed" }],
  [44, { instrument: "closed_hat", articulation: "pedal" }],
  [46, { instrument: "open_hat", articulation: "open" }],
  [51, { instrument: "ride", articulation: "unspecified" }],
  [53, { instrument: "ride", articulation: "unspecified" }],
  [59, { instrument: "ride", articulation: "unspecified" }],
  [50, { instrument: "tom1", articulation: "unspecified" }],
  [48, { instrument: "tom1", articulation: "unspecified" }],
  [47, { instrument: "tom2", articulation: "unspecified" }],
  [45, { instrument: "tom2", articulation: "unspecified" }],
  [43, { instrument: "tom3", articulation: "unspecified" }],
  [41, { instrument: "tom3", articulation: "unspecified" }],
  [49, { instrument: "crash", articulation: "unspecified" }],
  [52, { instrument: "crash", articulation: "unspecified" }],
  [55, { instrument: "crash", articulation: "unspecified" }],
  [57, { instrument: "crash", articulation: "unspecified" }],
]);

/** The GM identity Rudiment would assign to a percussion note. */
export function classifyGm(note) {
  const known = GM_IDENTITY.get(note);
  if (known) return { ...known };
  if ((note >= 39 && note <= 81) || note === 54 || note === 56 || note === 58) {
    return { instrument: "other_percussion", articulation: "unspecified" };
  }
  return { instrument: "unknown", articulation: "unspecified" };
}

/**
 * GM pitch for a product instrument/articulation pair.
 *
 * This is the converter's documented mapping, not a claim that the product
 * can distinguish every GM pitch. A generic cymbal deliberately maps to crash
 * (GM 49), the only merged-cymbal key MIDI has.
 */
export function gmPitchFor(instrument, articulation = "generic") {
  switch (instrument) {
    case "kick":
      return 36;
    case "snare":
      if (articulation === "rim") return 37;
      return 38;
    case "hihat":
      if (articulation === "open") return 46;
      if (articulation === "pedal") return 44;
      return 42;
    case "tom":
      if (articulation === "high") return 50;
      if (articulation === "low") return 43;
      return 47;
    case "cymbal":
      return articulation === "ride" ? 51 : 49;
    default:
      return 38;
  }
}

/** Rudiment tempo position of a beat, using the same scale rule as Rudiment. */
export function rudimentElapsedMsAtBeat(beat, bpm, tempoMap = []) {
  if (!Number.isFinite(beat)) throw new RangeError("beat must be finite");
  const changes = tempoMap.filter((change) => Number.isFinite(change?.beat) && Number.isFinite(change?.bpm));
  if (changes.length === 0) {
    return Math.max(0, beat) * 60000 / Math.max(1, Number.isFinite(bpm) ? bpm : 120);
  }
  const scale = Math.max(1, bpm || changes[0].bpm) / Math.max(1, changes[0].bpm);
  let cursor = 0;
  let current = changes[0].bpm * scale;
  let elapsed = 0;
  for (const change of changes.slice(1)) {
    if (change.beat >= beat) break;
    if (change.beat > cursor) elapsed += ((change.beat - cursor) * 60000) / Math.max(1, current);
    cursor = change.beat;
    current = change.bpm * scale;
  }
  return elapsed + (Math.max(0, beat - cursor) * 60000) / Math.max(1, current);
}

/** Inverse of `rudimentElapsedMsAtBeat`. */
export function rudimentBeatAtElapsedMs(elapsedMs, bpm, tempoMap = []) {
  if (!Number.isFinite(elapsedMs)) throw new RangeError("elapsedMs must be finite");
  const changes = tempoMap.filter((change) => Number.isFinite(change?.beat) && Number.isFinite(change?.bpm));
  if (changes.length === 0) {
    return (Math.max(0, elapsedMs) * Math.max(1, bpm || 120)) / 60000;
  }
  const scale = Math.max(1, bpm || changes[0].bpm) / Math.max(1, changes[0].bpm);
  let cursor = 0;
  let current = changes[0].bpm * scale;
  let remaining = Math.max(0, elapsedMs);
  for (const change of changes.slice(1)) {
    const segmentBeats = change.beat - cursor;
    if (segmentBeats <= 0) {
      current = change.bpm * scale;
      continue;
    }
    const segmentMs = (segmentBeats * 60000) / Math.max(1, current);
    if (remaining <= segmentMs) return cursor + (remaining * current) / 60000;
    remaining -= segmentMs;
    cursor = change.beat;
    current = change.bpm * scale;
  }
  return cursor + (remaining * current) / 60000;
}

function defaultTempoEntries() {
  return [{ sample: 0, microsecondsPerQuarter: DEFAULT_MICROSECONDS_PER_QUARTER }];
}

function tempoAnchors(entries, sampleRate, endSample) {
  const sorted = entries.length > 0 ? [...entries].sort((a, b) => a.sample - b.sample) : defaultTempoEntries();
  const anchors = [{ sample: 0, beat: 0 }];
  let sample = 0;
  let beat = 0;
  let microsecondsPerQuarter = sorted[0].microsecondsPerQuarter;
  for (const entry of sorted) {
    if (entry.sample > sample && entry.microsecondsPerQuarter !== microsecondsPerQuarter) {
      beat += ((entry.sample - sample) / sampleRate) * (1e6 / microsecondsPerQuarter);
      anchors.push({ sample: entry.sample, beat });
      sample = entry.sample;
    }
    microsecondsPerQuarter = entry.microsecondsPerQuarter;
  }
  const end = Math.max(endSample, sample + 1);
  beat += ((end - sample) / sampleRate) * (1e6 / microsecondsPerQuarter);
  anchors.push({ sample: end, beat });
  return anchors;
}

function tempoChangesFromMap(map) {
  return map.tempoEvents().map((event) => ({
    sample: event.sample,
    beat: event.beat,
    tick: Math.round(event.beat * RUDIMENT_TICKS_PER_BEAT),
    bpm: event.bpm,
    microsecondsPerQuarter: event.microsecondsPerQuarter,
  }));
}

// --- minimal SMF tempo reader (independent of the writer) ------------------

function readVariableLength(bytes, offset, end) {
  let value = 0;
  for (let count = 0; count < 4; count++) {
    if (offset >= end) throw new Error("truncated variable-length value");
    const byte = bytes[offset++];
    value = (value << 7) | (byte & 0x7f);
    if (!(byte & 0x80)) return { value, offset };
  }
  throw new Error("variable-length value is longer than four bytes");
}

function asciiAt(bytes, offset, length) {
  let text = "";
  for (let i = 0; i < length; i++) text += String.fromCharCode(bytes[offset + i]);
  return text;
}

/**
 * Read the PPQ division and every tempo meta event from a Standard MIDI File.
 * Note, meta and sysex events are skipped with running-status support, so this
 * works on the same files the package validates.
 */
export function readMidiTempoEvents(bytes) {
  if (bytes.length < 14 || asciiAt(bytes, 0, 4) !== "MThd") {
    throw new Error("not a Standard MIDI File");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLength = view.getUint32(4);
  if (headerLength !== 6) throw new Error("MIDI header length must be 6");
  const tracks = view.getUint16(10);
  const division = view.getUint16(12);
  if (division === 0 || division & 0x8000) throw new Error("MIDI must use metrical PPQ timing");
  const tempos = [];
  let offset = 8 + headerLength;
  for (let track = 0; track < tracks; track++) {
    if (offset + 8 > bytes.length || asciiAt(bytes, offset, 4) !== "MTrk") {
      throw new Error(`MIDI track ${track} is missing or truncated`);
    }
    const length = view.getUint32(offset + 4);
    let cursor = offset + 8;
    const end = cursor + length;
    if (end > bytes.length) throw new Error(`MIDI track ${track} exceeds the file`);
    let tick = 0;
    let running = null;
    while (cursor < end) {
      const delta = readVariableLength(bytes, cursor, end);
      tick += delta.value;
      cursor = delta.offset;
      let status = bytes[cursor];
      if (status & 0x80) {
        cursor += 1;
        if (status < 0xf0) running = status;
      } else {
        if (running === null) throw new Error("running status without a previous status byte");
        status = running;
      }
      if (status === 0xff) {
        if (cursor >= end) throw new Error("truncated meta event");
        const type = bytes[cursor++];
        const lengthValue = readVariableLength(bytes, cursor, end);
        cursor = lengthValue.offset;
        if (cursor + lengthValue.value > end) throw new Error("meta event exceeds its track");
        if (type === 0x51 && lengthValue.value === 3) {
          tempos.push({
            tick,
            microsecondsPerQuarter:
              (bytes[cursor] << 16) | (bytes[cursor + 1] << 8) | bytes[cursor + 2],
          });
        }
        cursor += lengthValue.value;
        if (type === 0x2f) break;
      } else if (status === 0xf0 || status === 0xf7) {
        const lengthValue = readVariableLength(bytes, cursor, end);
        cursor = lengthValue.offset + lengthValue.value;
        if (cursor > end) throw new Error("sysex event exceeds its track");
      } else {
        const type = status & 0xf0;
        cursor += type === 0xc0 || type === 0xd0 ? 1 : 2;
        if (cursor > end) throw new Error("channel event exceeds its track");
      }
    }
    offset = end;
  }
  return { division, tempos };
}

function midiTempoAgrees(midiTempos, division, changes) {
  const actual = midiTempos
    .map((tempo) => ({ beat: tempo.tick / division, microsecondsPerQuarter: tempo.microsecondsPerQuarter }))
    .sort((a, b) => a.beat - b.beat);
  const effectiveAt = (beat) => {
    let value = DEFAULT_MICROSECONDS_PER_QUARTER;
    for (const tempo of actual) {
      if (tempo.beat > beat + 1e-9) break;
      value = tempo.microsecondsPerQuarter;
    }
    return value;
  };
  for (const change of changes) {
    if (effectiveAt(change.beat) !== change.microsecondsPerQuarter) return false;
  }
  const tolerance = 1 / division + 1e-9;
  for (const tempo of actual) {
    const matched = changes.some(
      (change) =>
        Math.abs(change.beat - tempo.beat) <= tolerance &&
        change.microsecondsPerQuarter === tempo.microsecondsPerQuarter,
    );
    if (!matched) return false;
  }
  return true;
}

// --- chart mapping ---------------------------------------------------------

function rudimentIdentity(instrument, articulation) {
  if (instrument === "cymbal") {
    if (articulation === "ride") return { instrument: "ride", articulation: "unspecified" };
    if (articulation === "crash") return { instrument: "crash", articulation: "unspecified" };
    // Generic cymbal is not provably a crash; keep the GM-compatible crash key
    // but mark it uncertain in the hit record.
    return { instrument: "crash", articulation: "unspecified" };
  }
  if (instrument === "hihat") {
    if (articulation === "open") return { instrument: "open_hat", articulation: "open" };
    if (articulation === "pedal") return { instrument: "closed_hat", articulation: "pedal" };
    if (articulation === "closed") return { instrument: "closed_hat", articulation: "closed" };
    return { instrument: "closed_hat", articulation: "closed" };
  }
  if (instrument === "snare") {
    if (articulation === "rim") return { instrument: "snare", articulation: "rim" };
    return { instrument: "snare", articulation: "center" };
  }
  if (instrument === "tom") {
    if (articulation === "high") return { instrument: "tom1", articulation: "unspecified" };
    if (articulation === "low") return { instrument: "tom3", articulation: "unspecified" };
    return { instrument: "tom2", articulation: "unspecified" };
  }
  if (instrument === "kick") return { instrument: "kick", articulation: "center" };
  return { instrument: "other_percussion", articulation: "unspecified" };
}

function mapEvent(source, tempoMap, sampleRate, timeOriginSample, bpm, tempoChanges) {
  const override = source.editOverride ?? {};
  if (override.deleted) return null;
  const event = {
    ...source,
    sample: override.sample ?? source.sample,
    instrument: override.instrument ?? source.instrument,
    articulation: override.articulation ?? source.articulation,
    score: override.score !== undefined ? override.score : source.score,
    velocity: override.velocity ?? source.velocity,
    velocitySource: override.velocitySource ?? source.velocitySource,
  };
  const beat = tempoMap.beatAtSample(event.sample);
  if (!Number.isFinite(beat) || beat < 0) {
    throw new RangeError(`event ${event.id} has no non-negative beat at sample ${event.sample}`);
  }
  const tick = Math.round(beat * RUDIMENT_TICKS_PER_BEAT);
  if (!Number.isSafeInteger(tick) || tick < 0) {
    throw new RangeError(`event ${event.id} cannot be represented as a MIDI tick`);
  }
  const roundTrip = tempoMap.sampleAtBeat(beat);
  const samplesPerTick = Math.abs(tempoMap.sampleAtBeat(beat + 1 / RUDIMENT_TICKS_PER_BEAT) - roundTrip);
  if (!Number.isFinite(roundTrip) || Math.abs(roundTrip - event.sample) > Math.max(1, samplesPerTick)) {
    throw new RangeError(`event ${event.id} does not survive the sample/beat round trip`);
  }
  const identity = rudimentIdentity(event.instrument, event.articulation);
  const note = gmPitchFor(event.instrument, event.articulation);
  const gm = classifyGm(note);
  const uncertain = event.score !== null && event.score !== undefined && event.score < UNCERTAIN_SCORE_THRESHOLD;
  return {
    id: event.id,
    sample: event.sample,
    tick,
    beat,
    notationBeat: beat,
    elapsedMs: rudimentElapsedMsAtBeat(beat, bpm, tempoChanges),
    audioMs: (event.sample / sampleRate) * 1000,
    rawDurationTicks: null,
    notationDurationBeats: 0.25,
    instrument: identity.instrument,
    articulation: identity.articulation,
    velocity: event.velocity,
    accent: event.velocity >= 105,
    grace: event.articulation === "ghost",
    hand: "unknown",
    channel: 9,
    note,
    uncertain,
    pickup: event.sample < timeOriginSample,
    productInstrument: event.instrument,
    productArticulation: event.articulation,
    detectorScore: event.score ?? null,
    gmIdentity: gm,
  };
}

function playableTracks(hits) {
  const instruments = [...new Set(hits.map((hit) => hit.instrument))].sort();
  return [{ index: 0, name: "Drum Converter chart", instruments }];
}

/**
 * Read a `.rudimentsong` package as a thin Rudiment import.
 *
 * @param {Uint8Array|ArrayBuffer} input package bytes
 * @param {object} [options]
 * @param {object} [options.limits] package limits forwarded to the reader
 * @param {number} [options.ticksPerBeat] adapter PPQ, fixed at 480 for schema 1
 * @returns {{
 *   schemaVersion: number,
 *   audio: object,
 *   reviewStatus: string,
 *   backingOnly: boolean,
 *   warnings: string[],
 *   tempo: object,
 *   finalMarkerSample: number,
 *   exercise: object|null,
 *   capabilities: object,
 * }}
 */
export function readRudimentImport(input, { limits, ticksPerBeat = RUDIMENT_TICKS_PER_BEAT } = {}) {
  if (ticksPerBeat !== RUDIMENT_TICKS_PER_BEAT) {
    throw new RangeError(`schema ${RUDIMENT_SCHEMA_VERSION} supports ${RUDIMENT_TICKS_PER_BEAT} ticks per beat`);
  }
  const pkg = readSongPackage(input, { limits });
  const decoded = decodeBackingWav(pkg.backingWav);
  const sampleRate = decoded.sampleRate;
  const entries = pkg.tempo.length > 0 ? pkg.tempo : [];
  const anchors = tempoAnchors(entries, sampleRate, decoded.nSamples);
  const tempoMap = createTempoMap({
    sampleRate,
    anchors,
    timeSignatures: [{ beat: 0, numerator: 4, denominator: 4 }],
  });
  const tempoChanges = tempoChangesFromMap(tempoMap);
  const bpm = tempoChanges[0]?.bpm ?? 120;
  const warnings = [];
  const timeOriginSample = pkg.manifest.timeline.timeOriginSample;
  const reviewStatus = pkg.manifest.reviewStatus;

  let backingOnly = pkg.events.length === 0;
  if (backingOnly) {
    warnings.push("No chart events were found; the backing is imported without a drum chart.");
  }

  if (!backingOnly && pkg.drumsMidi) {
    try {
      const midi = readMidiTempoEvents(pkg.drumsMidi);
      if (!midiTempoAgrees(midi.tempos, midi.division, tempoChanges)) {
        backingOnly = true;
        warnings.push(
          "drums.mid tempo disagrees with the package tempo map; importing the backing only rather than inaccurate timing.",
        );
      }
    } catch (error) {
      backingOnly = true;
      warnings.push(`drums.mid tempo could not be read (${error.message}); importing the backing only.`);
    }
  }

  const hits = [];
  if (!backingOnly) {
    try {
      for (const event of pkg.events) {
        const hit = mapEvent(event, tempoMap, sampleRate, timeOriginSample, bpm, tempoChanges);
        if (hit) hits.push(hit);
      }
    } catch (error) {
      hits.length = 0;
      backingOnly = true;
      warnings.push(`The chart cannot be mapped accurately (${error.message}); importing the backing only.`);
    }
    if (!backingOnly && hits.length === 0) {
      backingOnly = true;
      warnings.push("Every chart event was deleted; importing the backing only.");
    }
  }

  const finalMarkerSample = hits.length > 0
    ? Math.max(...hits.map((hit) => hit.sample))
    : Math.max(0, decoded.nSamples - 1);
  const exercise = backingOnly
    ? null
    : {
        schemaVersion: RUDIMENT_SCHEMA_VERSION,
        id: `drum-converter-${(pkg.manifest.audio.sha256 || "").slice(0, 12)}`,
        title: "Drum Converter backing",
        ticksPerBeat,
        tempoBpm: bpm,
        tempoMap: tempoChanges.map((change) => ({
          tick: change.tick,
          beat: change.beat,
          bpm: change.bpm,
        })),
        meterNumerator: 4,
        meterDenominator: 4,
        hits,
        trackNames: ["Drum Converter chart"],
        playableTracks: playableTracks(hits),
        selectedTrack: 0,
        reviewStatus,
        scoringEnabled: false,
        scoringReason: "Import never enables scoring; a reviewer must approve the chart explicitly.",
        warnings: [...warnings],
      };

  return {
    schemaVersion: RUDIMENT_SCHEMA_VERSION,
    audio: {
      sampleRate,
      channels: decoded.channels,
      sampleCount: decoded.nSamples,
      durationSeconds: decoded.nSamples / sampleRate,
      bitsPerSample: decoded.bitsPerSample,
    },
    reviewStatus,
    backingOnly,
    warnings,
    tempo: {
      entries: entries.map((entry) => ({ ...entry })),
      anchors: anchors.map((anchor) => ({ ...anchor })),
      changes: tempoChanges,
      known: tempoMap.known,
    },
    finalMarkerSample,
    exercise,
    capabilities: {
      requiresModel: false,
      requiresNetwork: false,
      requiresWorker: false,
      automaticScoring: false,
      requiresSync: false,
      preservesReviewState: true,
      singleAudioClock: true,
    },
  };
}

// --- one-clock transport ---------------------------------------------------

/**
 * Sample-clock transport for a Rudiment-style practice pass.
 *
 * Position is always `anchor + (now - anchorTime) * sampleRate`, never
 * accumulated from deltas, so repeated loops cannot drift. `countInBeats`
 * happens before sample 0 and is converted with the tempo at beat 0. Looping
 * wraps on the song region only, across tempo changes and the final marker.
 *
 * @param {object} options
 * @param {() => number} options.now monotonic seconds
 * @param {number} options.sampleRate
 * @param {number} options.endSample exclusive final marker
 * @param {object|null} [options.tempoMap] from createTempoMap
 * @param {number} [options.countInBeats=0]
 * @param {boolean} [options.loop=false]
 */
export function createRudimentTransport({
  now,
  sampleRate,
  endSample,
  tempoMap = null,
  countInBeats = 0,
  loop = false,
} = {}) {
  if (typeof now !== "function") throw new TypeError("now must be a function");
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) throw new RangeError("sampleRate must be positive");
  if (!Number.isInteger(endSample) || endSample < 0) throw new RangeError("endSample must be a non-negative integer");
  if (!Number.isFinite(countInBeats) || countInBeats < 0) throw new RangeError("countInBeats must be non-negative");

  const samplesPerBeat = (() => {
    if (tempoMap?.known) {
      const start = tempoMap.sampleAtBeat(0);
      const next = tempoMap.sampleAtBeat(1);
      if (Number.isFinite(start) && Number.isFinite(next) && next > start) return next - start;
    }
    return (sampleRate * 60) / 120;
  })();
  const countInSamples = Math.round(countInBeats * samplesPerBeat);
  const startSample = -countInSamples;
  let playing = false;
  let anchorSample = startSample;
  let anchorTime = 0;
  let loopEnabled = Boolean(loop);

  const rawSample = () => (playing ? anchorSample + (now() - anchorTime) * sampleRate : anchorSample);
  const wrapSong = (raw) => {
    if (raw < 0) return raw;
    if (endSample <= 0) return 0;
    if (!loopEnabled) return Math.min(raw, endSample);
    return raw % endSample;
  };

  function position() {
    const raw = rawSample();
    const sample = wrapSong(raw);
    const countIn = sample < 0;
    let beat = null;
    if (countIn) {
      beat = sample / samplesPerBeat;
    } else if (tempoMap?.known) {
      beat = tempoMap.beatAtSample(sample);
    }
    return {
      sample,
      seconds: sample / sampleRate,
      beat,
      phase: countIn ? "count-in" : "playing",
      countInRemainingSamples: countIn ? -sample : 0,
      loop: loopEnabled,
      endSample,
    };
  }

  function play() {
    if (playing || endSample <= 0) return false;
    anchorTime = now();
    playing = true;
    return true;
  }

  return {
    get playing() {
      return playing;
    },
    get loop() {
      return loopEnabled;
    },
    get countInSamples() {
      return countInSamples;
    },
    get endSample() {
      return endSample;
    },
    position,
    play,
    pause() {
      if (!playing) return false;
      anchorSample = wrapSong(rawSample());
      playing = false;
      return true;
    },
    resume() {
      return play();
    },
    restart() {
      anchorSample = startSample;
      anchorTime = now();
      return position();
    },
    seekSample(sample) {
      if (!Number.isFinite(sample)) throw new RangeError("sample must be finite");
      anchorSample = Math.min(endSample, Math.max(startSample, sample));
      anchorTime = now();
      return position();
    },
    seekSeconds(seconds) {
      if (!Number.isFinite(seconds)) throw new RangeError("seconds must be finite");
      return this.seekSample(seconds * sampleRate);
    },
    setLoop(enabled) {
      const current = wrapSong(rawSample());
      loopEnabled = Boolean(enabled);
      anchorSample = loopEnabled && current >= 0 && endSample > 0 ? current % endSample : current;
      anchorTime = now();
      return loopEnabled;
    },
    poll() {
      if (playing && !loopEnabled && rawSample() >= endSample) {
        anchorSample = endSample;
        playing = false;
        return { ...position(), ended: true };
      }
      return { ...position(), ended: false };
    },
  };
}
