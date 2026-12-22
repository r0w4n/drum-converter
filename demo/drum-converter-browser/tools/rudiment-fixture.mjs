// Deterministic package builder for the Rudiment conformance fixture.
//
// The fixture is a reviewable JSON specification; this helper turns one case
// into the exact `.rudimentsong` bytes the adapter reads. It is used by both
// the generator (to freeze package hashes) and the test (to rebuild the same
// bytes), never by production code.

import { writeMidi } from "../src/adtof/midi.js";
import {
  readZipArchive,
  writeSongPackage,
  writeZipArchive,
} from "../src/song-package.js";
import { createTempoMap } from "../src/tempo-map.js";
import { encodeWav } from "../src/wav.js";

const utf8 = new TextEncoder();
const utf8Decoder = new TextDecoder();
const json = (value) => utf8.encode(`${JSON.stringify(value, null, 2)}\n`);

/** Deterministic, small backing WAV: leading silence then a two-channel tone. */
export function makeBackingWav({ sampleRate, channels, frames }) {
  const channelData = [];
  for (let channel = 0; channel < channels; channel++) {
    const samples = new Float32Array(frames);
    const silence = Math.min(frames, Math.floor(frames / 10));
    for (let i = silence; i < frames; i++) {
      samples[i] = Math.sin((2 * Math.PI * (i - silence)) / 97) * 0.2 * (channel === 0 ? 1 : -1);
    }
    channelData.push(samples);
  }
  return encodeWav(channelData, sampleRate);
}

/** Apply the case's external edits exactly as the package reader will. */
export function effectiveEvents(spec) {
  const edits = new Map((spec.edits ?? []).map((edit) => [edit.eventId, edit]));
  return (spec.events ?? [])
    .map((event) => {
      const edit = edits.get(event.id);
      if (!edit) return { ...event };
      const { eventId, ...patch } = edit;
      return { ...event, ...patch };
    })
    .filter((event) => !event.deleted);
}

function midiTempoMap(tempo, sampleRate, endSample) {
  const entries = [...tempo].sort((a, b) => a.sample - b.sample);
  const anchors = [{ sample: 0, beat: 0 }];
  let sample = 0;
  let beat = 0;
  let microsecondsPerQuarter = entries[0].microsecondsPerQuarter;
  for (const entry of entries) {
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
  return createTempoMap({ sampleRate, anchors });
}

function buildMidi(spec) {
  if (!spec.drumsMidi) return null;
  const { sampleRate } = spec.audio;
  const onsets =
    spec.drumsMidi.onsets ??
    effectiveEvents(spec).map((event) => ({
      time: event.sample / sampleRate,
      pitch: event.expect?.note ?? 38,
    }));
  const tempoMap =
    spec.drumsMidi.tempo === "package" && spec.tempo
      ? midiTempoMap(spec.tempo, sampleRate, spec.audio.frames)
      : null;
  return writeMidi(onsets, { tempoMap, trackName: "Drums" });
}

function applyMutation(manifest, mutation) {
  if (mutation.schemaVersion !== undefined) manifest.schemaVersion = mutation.schemaVersion;
  if (mutation.audioSha256 !== undefined) manifest.audio.sha256 = mutation.audioSha256;
  if (mutation.reviewStatus !== undefined) manifest.reviewStatus = mutation.reviewStatus;
  return manifest;
}

/**
 * Build one fixture case's package bytes.
 * @param {object} spec a case's `package` object from the conformance fixture
 * @returns {Uint8Array}
 */
export function buildCasePackage(spec) {
  const backingWav = makeBackingWav(spec.audio);
  const drumsMidi = buildMidi(spec);
  const events = (spec.events ?? []).map(({ expect, ...event }) => event);
  const bytes = writeSongPackage({
    backingWav,
    drumsMidi,
    events: spec.events ? events : null,
    tempo: spec.tempo ?? null,
    edits: spec.edits ?? null,
    manifest: spec.manifest ?? {},
  });
  if (!spec.mutation) return bytes;

  const entries = readZipArchive(bytes);
  const manifest = JSON.parse(utf8Decoder.decode(entries.get("manifest.json")));
  applyMutation(manifest, spec.mutation);
  entries.set("manifest.json", json(manifest));
  return writeZipArchive(entries);
}
