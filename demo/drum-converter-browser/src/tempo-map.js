// Sample-to-beat tempo map with explicit time signatures.
//
// A drummer can mark known beats and downbeats before automatic estimation.
// Every anchor is an absolute sample position paired with a cumulative
// quarter-note beat, so the original samples and audio never move: changing an
// anchor only changes how the grid is *interpreted*.
//
//   - anchors must be strictly increasing in both sample and beat (duplicate
//     or inverted anchors are rejected);
//   - the tempo of each interval is derived from the anchor spacing, and an
//     impossible tempo is rejected rather than silently clamped;
//   - an empty map is explicitly unknown (`known === false`), never a hidden
//     120 BPM assumption;
//   - time signatures are stored separately at beat positions, so a pickup
//     (beats before the first downbeat), the first bar and metre changes are
//     all representable.
//
// This module is DOM-free and does not read or write audio.

/** Largest tempo value a Standard MIDI File can carry (24-bit microseconds). */
export const MAX_MICROSECONDS_PER_QUARTER = 0xffffff;
/** Slowest tempo representable in a MIDI file (~3.58 BPM). */
export const MIN_BPM = (60 * 1e6) / MAX_MICROSECONDS_PER_QUARTER;
export const MAX_BPM = 1000;
const DEFAULT_DENOMINATORS = Object.freeze([1, 2, 4, 8, 16, 32, 64]);

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function requireFinite(value, label, { min = -Infinity, max = Infinity } = {}) {
  if (typeof value !== "number" || !Number.isFinite(value) || value < min || value > max) {
    throw new RangeError(`${label} must be a finite number in ${min}..${max}, got ${JSON.stringify(value)}`);
  }
  return value;
}

function requireInteger(value, label, { min = 0, max = Number.MAX_SAFE_INTEGER } = {}) {
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new RangeError(`${label} must be an integer in ${min}..${max}, got ${JSON.stringify(value)}`);
  }
  return value;
}

function copyAnchor(anchor) {
  return { sample: anchor.sample, beat: anchor.beat };
}

function copySignature(signature) {
  return {
    beat: signature.beat,
    numerator: signature.numerator,
    denominator: signature.denominator,
  };
}

function normaliseAnchors(anchors) {
  if (!Array.isArray(anchors)) throw new TypeError("anchors must be an array");
  const result = [];
  let previous = null;
  for (const [index, anchor] of anchors.entries()) {
    const label = `anchors[${index}]`;
    if (!isObject(anchor)) throw new TypeError(`${label} must be an object`);
    const sample = requireInteger(anchor.sample, `${label}.sample`, { min: 0 });
    const beat = requireFinite(anchor.beat, `${label}.beat`, { min: 0 });
    if (previous) {
      if (sample === previous.sample) {
        throw new RangeError(`${label}.sample duplicates anchor ${index - 1} at ${sample}`);
      }
      if (beat === previous.beat) {
        throw new RangeError(`${label}.beat duplicates anchor ${index - 1} at ${beat}`);
      }
      if (sample < previous.sample || beat < previous.beat) {
        throw new RangeError(`${label} is inverted: samples and beats must both increase`);
      }
    }
    result.push({ sample, beat });
    previous = result.at(-1);
  }
  return result;
}

function normaliseSignatures(timeSignatures) {
  if (!Array.isArray(timeSignatures)) throw new TypeError("timeSignatures must be an array");
  const result = [];
  let previousBeat = -Infinity;
  for (const [index, signature] of timeSignatures.entries()) {
    const label = `timeSignatures[${index}]`;
    if (!isObject(signature)) throw new TypeError(`${label} must be an object`);
    const beat = requireFinite(signature.beat, `${label}.beat`, { min: 0 });
    const numerator = requireInteger(signature.numerator, `${label}.numerator`, { min: 1, max: 64 });
    const denominator = requireInteger(signature.denominator, `${label}.denominator`, {
      min: 1,
      max: 64,
    });
    if (!DEFAULT_DENOMINATORS.includes(denominator)) {
      throw new RangeError(`${label}.denominator must be a power of two, got ${denominator}`);
    }
    if (beat <= previousBeat) {
      throw new RangeError(`${label}.beat must be strictly increasing`);
    }
    previousBeat = beat;
    result.push({ beat, numerator, denominator });
  }
  return result;
}

function deriveSegments(anchors, sampleRate, minBpm, maxBpm) {
  const segments = [];
  for (let index = 0; index < anchors.length - 1; index++) {
    const start = anchors[index];
    const end = anchors[index + 1];
    const sampleDelta = end.sample - start.sample;
    const beatDelta = end.beat - start.beat;
    const bpm = (beatDelta * 60 * sampleRate) / sampleDelta;
    if (!Number.isFinite(bpm) || bpm < minBpm || bpm > maxBpm) {
      throw new RangeError(
        `anchors[${index}]..anchors[${index + 1}] imply an impossible tempo ` +
          `${Number.isFinite(bpm) ? bpm.toFixed(3) : bpm} BPM; allowed ${minBpm.toFixed(3)}..${maxBpm}`,
      );
    }
    const microsecondsPerQuarter = Math.round((60 * 1e6) / bpm);
    if (microsecondsPerQuarter < 1 || microsecondsPerQuarter > MAX_MICROSECONDS_PER_QUARTER) {
      throw new RangeError(
        `anchors[${index}]..anchors[${index + 1}] tempo cannot be written to MIDI ` +
          `(${microsecondsPerQuarter} microseconds per quarter)`,
      );
    }
    segments.push({
      startSample: start.sample,
      endSample: end.sample,
      startBeat: start.beat,
      endBeat: end.beat,
      sampleDelta,
      beatDelta,
      bpm,
      microsecondsPerQuarter,
    });
  }
  return segments;
}

function segmentIndexForSample(segments, sample) {
  let low = 0;
  let high = segments.length - 1;
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    if (segments[middle].startSample <= sample) low = middle;
    else high = middle - 1;
  }
  return low;
}

function segmentIndexForBeat(segments, beat) {
  let low = 0;
  let high = segments.length - 1;
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    if (segments[middle].startBeat <= beat) low = middle;
    else high = middle - 1;
  }
  return low;
}

/**
 * Create a sample-to-beat tempo map.
 *
 * @param {object} [options]
 * @param {number} [options.sampleRate=44100]
 * @param {Array<{sample:number, beat:number}>} [options.anchors]
 * @param {Array<{beat:number, numerator:number, denominator:number}>} [options.timeSignatures]
 * @param {number} [options.minBpm]
 * @param {number} [options.maxBpm]
 */
export function createTempoMap({
  sampleRate = 44100,
  anchors: sourceAnchors = [],
  timeSignatures: sourceSignatures = [],
  minBpm = MIN_BPM,
  maxBpm = MAX_BPM,
} = {}) {
  requireFinite(sampleRate, "sampleRate", { min: Number.MIN_VALUE });
  requireFinite(minBpm, "minBpm", { min: Number.MIN_VALUE });
  requireFinite(maxBpm, "maxBpm", { min: Number.MIN_VALUE });
  if (minBpm >= maxBpm) throw new RangeError("minBpm must be below maxBpm");
  const anchors = normaliseAnchors(sourceAnchors);
  const timeSignatures = normaliseSignatures(sourceSignatures);
  const segments = deriveSegments(anchors, sampleRate, minBpm, maxBpm);
  const known = segments.length > 0;
  const sortedSignatures = timeSignatures.map(copySignature);

  function barIndexAndSignature(beat) {
    if (sortedSignatures.length === 0) return null;
    if (beat < sortedSignatures[0].beat) {
      return {
        pickup: true,
        signaturesAhead: sortedSignatures.length,
        beatUntilDownbeat: sortedSignatures[0].beat - beat,
      };
    }
    let barIndex = 0;
    for (let index = 0; index < sortedSignatures.length; index++) {
      const signature = sortedSignatures[index];
      if (beat < signature.beat) break;
      const next = sortedSignatures[index + 1];
      const sectionEnd = next ? next.beat : Infinity;
      const barLength = (signature.numerator * 4) / signature.denominator;
      if (beat < sectionEnd) {
        const bars = Math.floor((beat - signature.beat) / barLength);
        const barStartBeat = signature.beat + bars * barLength;
        return {
          pickup: false,
          barIndex: barIndex + bars,
          numerator: signature.numerator,
          denominator: signature.denominator,
          barLength,
          barStartBeat,
          beatInBar: beat - barStartBeat,
          downbeat: beat === barStartBeat,
        };
      }
      barIndex += Math.max(0, Math.round((sectionEnd - signature.beat) / barLength));
    }
    return null;
  }

  const map = {
    sampleRate,
    /** True only when at least one interval exists; an empty map is unknown. */
    known,
    /** First marked beat: the opening offset of the grid. */
    offsetSample: anchors.length ? anchors[0].sample : null,
    anchorCount: anchors.length,
    segmentCount: segments.length,

    anchors() {
      return anchors.map(copyAnchor);
    },
    timeSignatures() {
      return sortedSignatures.map(copySignature);
    },

    /** Beat position at an absolute sample, or null when the grid is unknown. */
    beatAtSample(sample) {
      requireFinite(sample, "sample");
      if (!known) return null;
      const segment = segments[segmentIndexForSample(segments, sample)];
      return segment.startBeat + ((sample - segment.startSample) * segment.beatDelta) / segment.sampleDelta;
    },

    /** Absolute sample at a beat position, or null when the grid is unknown. */
    sampleAtBeat(beat) {
      requireFinite(beat, "beat");
      if (!known) return null;
      const segment = segments[segmentIndexForBeat(segments, beat)];
      return segment.startSample + ((beat - segment.startBeat) * segment.sampleDelta) / segment.beatDelta;
    },

    /** Interval tempo at a sample, or null when the grid is unknown. */
    tempoAtSample(sample) {
      requireFinite(sample, "sample");
      if (!known) return null;
      const segment = segments[segmentIndexForSample(segments, sample)];
      return { bpm: segment.bpm, microsecondsPerQuarter: segment.microsecondsPerQuarter };
    },

    tempoAtBeat(beat) {
      requireFinite(beat, "beat");
      if (!known) return null;
      const segment = segments[segmentIndexForBeat(segments, beat)];
      return { bpm: segment.bpm, microsecondsPerQuarter: segment.microsecondsPerQuarter };
    },

    /** One derived interval per adjacent anchor pair. */
    segments() {
      return segments.map((segment) => ({ ...segment }));
    },

    /**
     * Tempo changes to write into a MIDI file, one per derived interval, at
     * the tick of its starting anchor. All changes are returned, never only
     * the first.
     */
    tempoEvents() {
      return segments.map((segment) => ({
        sample: segment.startSample,
        beat: segment.startBeat,
        bpm: segment.bpm,
        microsecondsPerQuarter: segment.microsecondsPerQuarter,
      }));
    },

    /** True when a sample lies inside the marked anchor range. */
    withinAnchors(sample) {
      requireFinite(sample, "sample");
      if (!known) return false;
      return sample >= anchors[0].sample && sample <= anchors.at(-1).sample;
    },

    /** True for beats before the first marked downbeat (a pickup). */
    isPickup(beat) {
      requireFinite(beat, "beat");
      if (sortedSignatures.length === 0) return null;
      return beat < sortedSignatures[0].beat;
    },

    /** Bar and metre at a beat; null when no time signature is marked. */
    barAtBeat(beat) {
      requireFinite(beat, "beat");
      return barIndexAndSignature(beat);
    },

    /** Plain document for persistence (no derived tempo values). */
    toJSON() {
      return {
        anchors: anchors.map(copyAnchor),
        timeSignatures: sortedSignatures.map(copySignature),
      };
    },
  };

  return Object.freeze(map);
}

/**
 * Derive beat anchors from stored tempo entries (`{sample, microsecondsPerQuarter}`).
 *
 * The package tempo document is sample-keyed, so the cumulative beat is the
 * integral of tempo over elapsed time. This lets a reopened package rebuild the
 * same grid without inventing a fixed BPM.
 */
export function anchorsFromTempoEntries(entries = [], { sampleRate = 44100, startBeat = 0 } = {}) {
  requireFinite(sampleRate, "sampleRate", { min: Number.MIN_VALUE });
  if (!Array.isArray(entries) || entries.length === 0) return [];
  const sorted = entries
    .map((entry, index) => {
      if (!isObject(entry)) throw new TypeError(`tempo[${index}] must be an object`);
      return {
        sample: requireInteger(entry.sample, `tempo[${index}].sample`, { min: 0 }),
        microsecondsPerQuarter: requireInteger(
          entry.microsecondsPerQuarter,
          `tempo[${index}].microsecondsPerQuarter`,
          { min: 1, max: MAX_MICROSECONDS_PER_QUARTER },
        ),
      };
    })
    .sort((a, b) => a.sample - b.sample);
  const anchors = [{ sample: sorted[0].sample, beat: startBeat }];
  for (let index = 0; index < sorted.length - 1; index++) {
    const current = sorted[index];
    const next = sorted[index + 1];
    if (next.sample === current.sample) {
      throw new RangeError(`tempo entries duplicate sample ${current.sample}`);
    }
    const seconds = (next.sample - current.sample) / sampleRate;
    const beats = (seconds * 1e6) / current.microsecondsPerQuarter;
    anchors.push({ sample: next.sample, beat: anchors.at(-1).beat + beats });
  }
  return anchors;
}
