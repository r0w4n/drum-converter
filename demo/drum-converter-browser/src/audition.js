// Focused audition helpers for the browser demo.
//
// The audition view lets a listener judge one passage immediately: an excerpt
// (optionally with surrounding context) is selected on exact sample boundaries,
// the separated backing and drums are looped against the original on one audio
// clock, and the drum level can be changed while it plays.
//
// Everything here is DOM-free and clock-injectable so the behaviour that is
// easy to get wrong (boundary trimming, A/B level matching, clipping, loop
// wrap-around, accumulated offset, stale worker messages) is unit tested in
// Node. Web Audio wiring lives in `audition-player.js`.
//
// Arrays are channel-major (`[channel][sample]` flattened), matching
// `audio.js` and the separation pipeline.

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function finiteInteger(value, fallback) {
  return Number.isFinite(value) ? Math.floor(value) : fallback;
}

/**
 * Select an exact excerpt and the surrounding context that may be processed
 * around it. All values are integer sample indices in the source timeline, so
 * silence, stereo channels, tails and the source position are preserved: the
 * excerpt is never re-centred or resampled.
 *
 * @param {object} options
 * @param {number} [options.startSample=0]
 * @param {number} [options.endSample] defaults to the end of the source
 * @param {number} options.totalSamples
 * @param {number} [options.contextSamples=0] extra samples kept on each side
 * @returns {{start:number,end:number,contextStart:number,contextEnd:number,
 *   length:number,contextLength:number,contextSamples:number}}
 */
export function selectExcerpt({
  startSample = 0,
  endSample,
  totalSamples,
  contextSamples = 0,
} = {}) {
  if (!Number.isFinite(totalSamples) || totalSamples < 0) {
    throw new RangeError("totalSamples must be a finite, non-negative number");
  }
  const total = Math.floor(totalSamples);
  let start = clamp(finiteInteger(startSample, 0), 0, total);
  let end = clamp(finiteInteger(endSample, total), 0, total);
  if (end < start) [start, end] = [end, start];
  if (end === start && total > 0) {
    // Keep a usable one-sample excerpt instead of an empty one.
    if (start === total) start = total - 1;
    end = start + 1;
  }
  const context = Math.max(0, finiteInteger(contextSamples, 0));
  const contextStart = Math.max(0, start - context);
  const contextEnd = Math.min(total, end + context);
  return {
    start,
    end,
    contextStart,
    contextEnd,
    length: end - start,
    contextLength: contextEnd - contextStart,
    contextSamples: context,
    totalSamples: total,
  };
}

function checkChannels(samples, channels, nSamples) {
  if (!samples || !Number.isInteger(channels) || channels < 1) {
    throw new TypeError("samples must be channel-major data with a positive channel count");
  }
  if (!Number.isInteger(nSamples) || nSamples < 0 || samples.length !== channels * nSamples) {
    throw new RangeError("samples length must equal channels * nSamples");
  }
}

/**
 * Copy an exact sample range out of channel-major data. Each channel keeps its
 * own samples, so stereo imaging and silence are preserved.
 */
export function sliceChannelMajor(samples, channels, nSamples, start, end) {
  checkChannels(samples, channels, nSamples);
  const from = clamp(finiteInteger(start, 0), 0, nSamples);
  const to = clamp(finiteInteger(end, nSamples), from, nSamples);
  const length = to - from;
  const out = new Float32Array(channels * length);
  for (let channel = 0; channel < channels; channel++) {
    const sourceOffset = channel * nSamples + from;
    out.set(samples.subarray(sourceOffset, sourceOffset + length), channel * length);
  }
  return out;
}

/**
 * Drop the context from processed channel-major data, returning exactly the
 * requested excerpt. `processed` covers `region.contextStart..contextEnd`.
 */
export function trimToExcerpt(processed, channels, region) {
  const offset = region.start - region.contextStart;
  return sliceChannelMajor(
    processed,
    channels,
    region.contextLength,
    offset,
    offset + region.length,
  );
}

/**
 * Build playable audition data from a separated backing that covers
 * `region.contextStart..contextEnd`.
 *
 * The context is trimmed back to the exact excerpt, so the backing keeps the
 * model's boundary context while the loop still starts and ends on the exact
 * requested samples. The drums are recovered as `original - backing`, which
 * makes 0 % return the backing and 100 % reconstruct the original.
 *
 * @param {object} options
 * @param {Float32Array} options.original channel-major excerpt (`region.length`)
 * @param {Float32Array} options.backingContext channel-major over the context
 * @param {number} options.channels
 * @param {object} options.region result of `selectExcerpt`
 */
export function buildAuditionData({ original, backingContext, channels, region } = {}) {
  if (!original || !backingContext || !region) {
    throw new TypeError("original, backingContext and region are required");
  }
  const backing = trimToExcerpt(backingContext, channels, region);
  if (original.length !== backing.length) {
    throw new RangeError("original must match the excerpt length");
  }
  const drums = subtractSamples(original, backing);
  return { backing, drums, original, channels, nSamples: region.length };
}

/** Element-wise a + b. */
export function addSamples(a, b) {
  if (a.length !== b.length) throw new RangeError("sample arrays must have the same length");
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
  return out;
}

/** Element-wise a - b. */
export function subtractSamples(a, b) {
  if (a.length !== b.length) throw new RangeError("sample arrays must have the same length");
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] - b[i];
  return out;
}

/**
 * Audition mix: `backing + drumLevel * drums`.
 *
 * With `gain = 1` (the default) 0 % returns the backing unchanged and 100 %
 * reconstructs the original (`backing + drums`) to within floating-point
 * tolerance. `gain` is the optional matched-audition level and never affects
 * exported samples.
 */
export function mixAudition({ backing, drums, drumLevel = 1, gain = 1 } = {}) {
  if (!backing || !drums) throw new TypeError("backing and drums are required");
  if (backing.length !== drums.length) {
    throw new RangeError("backing and drums must have the same length");
  }
  const level = clamp(Number.isFinite(drumLevel) ? drumLevel : 1, 0, 1);
  const scale = Number.isFinite(gain) ? gain : 1;
  const out = new Float32Array(backing.length);
  for (let i = 0; i < backing.length; i++) {
    out[i] = scale * (backing[i] + level * drums[i]);
  }
  return out;
}

/** Original-level playback: the unmodified `backing + drums` sum. */
export function mixOriginal({ backing, drums } = {}) {
  return mixAudition({ backing, drums, drumLevel: 1, gain: 1 });
}

/** Root-mean-square level of a sample array. */
export function rms(samples) {
  if (!samples?.length) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
  return Math.sqrt(sum / samples.length);
}

/** Largest absolute sample value. */
export function peak(samples) {
  let value = 0;
  if (!samples?.length) return value;
  for (let i = 0; i < samples.length; i++) value = Math.max(value, Math.abs(samples[i]));
  return value;
}

/**
 * Choose a gain that matches the perceived level of the backing to the
 * original for A/B comparison, bounded so the audition cannot clip.
 *
 * The worst-case peak over every drum level in [0, 1] is bounded by
 * `peak(backing) + peak(drums)`, so a gain above `ceiling / that` is refused.
 * The result is deterministic and is reported back for the UI.
 */
export function matchedAuditionGain({ backing, drums, ceiling = 0.98, maxBoost = 8 } = {}) {
  if (!backing || !drums || backing.length !== drums.length) {
    throw new RangeError("backing and drums must be equally sized arrays");
  }
  const original = addSamples(backing, drums);
  const backingLevel = rms(backing);
  const target = backingLevel > 0 ? rms(original) / backingLevel : 1;
  const worstPeak = peak(backing) + peak(drums);
  const peakLimit = worstPeak > 0 ? ceiling / worstPeak : maxBoost;
  const gain = clamp(Math.min(target, peakLimit), 0, maxBoost);
  return { gain, target, peakLimit, worstPeak };
}

/**
 * Clipping protection for playback only: scale the whole signal down when its
 * peak exceeds `ceiling`. Scaling preserves the waveform shape instead of
 * distorting it, and is never applied to exported samples.
 */
export function protectPeak(samples, ceiling = 0.98) {
  const limit = Number.isFinite(ceiling) && ceiling > 0 ? ceiling : 0.98;
  const currentPeak = peak(samples);
  const appliedGain = currentPeak > limit ? limit / currentPeak : 1;
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) out[i] = samples[i] * appliedGain;
  return { samples: out, appliedGain, peak: currentPeak };
}

/**
 * Single-clock audition transport.
 *
 * Position is always derived from an injected monotonic clock (`now`) and an
 * anchor, never accumulated from deltas, so repeated play/pause/seek cannot
 * drift. Looping wraps at both the start and the end of the excerpt.
 *
 * @param {object} options
 * @param {() => number} options.now monotonic seconds, e.g. AudioContext.currentTime
 * @param {number} options.duration excerpt duration in seconds
 * @param {boolean} [options.loop=true]
 * @param {number} [options.drumLevel=1] 0..1
 */
export function createAuditionTransport({ now, duration, loop = true, drumLevel = 1 } = {}) {
  if (typeof now !== "function") throw new TypeError("now must be a function");
  const total = Number.isFinite(duration) ? Math.max(0, duration) : 0;
  let playing = false;
  let anchorPosition = 0;
  let anchorTime = 0;
  let loopEnabled = Boolean(loop);
  let level = clamp(Number.isFinite(drumLevel) ? drumLevel : 1, 0, 1);

  const wrap = (position) => {
    if (total <= 0) return 0;
    if (!loopEnabled) return clamp(position, 0, total);
    return ((position % total) + total) % total;
  };

  const position = () => (playing ? wrap(anchorPosition + (now() - anchorTime)) : wrap(anchorPosition));

  const seek = (seconds) => {
    anchorPosition = wrap(Number.isFinite(seconds) ? seconds : 0);
    anchorTime = now();
  };

  return {
    get duration() {
      return total;
    },
    get playing() {
      return playing;
    },
    get loop() {
      return loopEnabled;
    },
    get drumLevel() {
      return level;
    },
    position,
    play() {
      if (playing || total <= 0) return false;
      anchorTime = now();
      playing = true;
      return true;
    },
    pause() {
      if (!playing) return false;
      anchorPosition = position();
      playing = false;
      return true;
    },
    toggle() {
      return playing ? this.pause() : this.play();
    },
    seek,
    setLoop(enabled) {
      const current = position();
      loopEnabled = Boolean(enabled);
      anchorPosition = wrap(current);
      anchorTime = now();
      return loopEnabled;
    },
    setDrumLevel(value) {
      // Level changes never touch the clock or the position.
      level = clamp(Number.isFinite(value) ? value : level, 0, 1);
      return level;
    },
    /** Advance state for a non-looping excerpt; returns an end-of-excerpt fact. */
    poll() {
      if (playing && !loopEnabled) {
        const raw = anchorPosition + (now() - anchorTime);
        if (raw >= total) {
          anchorPosition = total;
          playing = false;
          return { position: total, playing: false, ended: true };
        }
      }
      return { position: position(), playing, ended: false };
    },
  };
}

/**
 * Audition session with a generation guard for worker messages.
 *
 * A new request bumps the generation; separation or transcription messages
 * carrying an older token are ignored (stale). A transcription failure records
 * an error but deliberately keeps any separated audio, so playback stays
 * available.
 */
export function createAuditionSession() {
  let generation = 0;
  let backing = null;
  let drums = null;
  let original = null;
  let transcriptionError = null;

  return {
    begin() {
      generation += 1;
      backing = null;
      drums = null;
      original = null;
      transcriptionError = null;
      return generation;
    },
    cancel() {
      generation += 1;
      return generation;
    },
    get generation() {
      return generation;
    },
    isCurrent(token) {
      return token === generation;
    },
    /** Accept separated audio only from the current request. */
    setSeparation(token, { backing: nextBacking, drums: nextDrums, original: nextOriginal } = {}) {
      if (token !== generation) return false;
      if (!nextBacking || !nextDrums) throw new TypeError("backing and drums are required");
      backing = nextBacking;
      drums = nextDrums;
      original = nextOriginal || addSamples(nextBacking, nextDrums);
      transcriptionError = null;
      return true;
    },
    /** A failed transcription must not remove playable audio. */
    setTranscriptionError(token, message) {
      if (token !== generation) return false;
      transcriptionError = String(message ?? "transcription failed");
      return true;
    },
    get ready() {
      return Boolean(backing && drums);
    },
    get transcriptionError() {
      return transcriptionError;
    },
    get backing() {
      return backing;
    },
    get drums() {
      return drums;
    },
    get original() {
      return original;
    },
  };
}
