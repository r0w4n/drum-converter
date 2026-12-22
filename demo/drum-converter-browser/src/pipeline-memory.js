// Buffer-lifetime helpers for the worker pipeline.
//
// These are DOM-free so the lifetime rules can be unit tested without a
// browser or an ONNX runtime:
//
//   - `releaseSession` ends an inference session as soon as its stage is done
//     (separation before transcription loads) and never lets a release failure
//     hide a completed job;
//   - `encodeDrumlessWav` writes the backing directly from the channel-major
//     mixture and drum stem, so no full-length difference or deinterleaved
//     copy is ever resident;
//   - `createBufferLedger` is deterministic allocation accounting used by the
//     tests to demonstrate peaks that do not grow with song duration.

import { encodeWavChannelMajor } from "./wav.js";

/**
 * End an ONNX session and let its WASM memory be reclaimed.
 *
 * A missing `release` (older runtimes, test doubles) is not an error, and a
 * throwing release is contained: the audio result is already complete, so a
 * cleanup failure must not turn it into a job failure.
 *
 * @param {{release?:()=>void|Promise<void>}|null} session
 * @returns {Promise<boolean>} whether a release was attempted and succeeded
 */
export async function releaseSession(session) {
  if (!session || typeof session.release !== "function") return false;
  try {
    await session.release();
    return true;
  } catch {
    return false;
  }
}

/**
 * Encode the drumless backing (mixture - drum stem) as a 16-bit PCM WAV.
 *
 * @param {object} options
 * @param {Float64Array|Float32Array} options.mixture channel-major
 * @param {Float64Array|Float32Array} options.drums same shape as mixture
 * @param {number} options.channels
 * @param {number} options.nSamples
 * @param {number} options.sampleRate
 * @param {number} [options.blockFrames]
 * @param {(entry:{label:string,bytes:number})=>void} [options.onAllocate]
 * @returns {Uint8Array}
 */
export function encodeDrumlessWav({
  mixture,
  drums,
  channels,
  nSamples,
  sampleRate,
  blockFrames,
  onAllocate,
}) {
  if (!mixture || !drums) throw new Error("mixture and drums are required");
  return encodeWavChannelMajor({
    samples: mixture,
    subtract: drums,
    channels,
    nSamples,
    sampleRate,
    blockFrames,
    onAllocate,
  });
}

/**
 * Deterministic allocation accounting.
 *
 * Every `acquire` records a named live buffer and updates the observed peak;
 * `release` removes it. Tests can therefore assert both that a pipeline's peak
 * is bounded (one chunk/one output at a time) and that a deliberately leaking
 * control is detected, without relying on garbage collection or heap sampling.
 *
 * A missing size is not a zero: `acquire(label, null)` records an unmeasured
 * buffer, and the snapshot then reports the affected totals (and the peak) as
 * `null` rather than pretending they were measured. `complete` says whether
 * every recorded buffer had a size, so a caller cannot mistake a partial
 * measurement for a full one.
 */
export function createBufferLedger() {
  let nextId = 1;
  const live = new Map();
  const history = [];
  let peakBytes = 0;
  let peakKnown = false;
  let totalsKnown = true;
  let totalAcquiredBytes = 0;
  let totalReleasedBytes = 0;
  let unmeasuredAcquisitions = 0;

  function liveBytes() {
    let total = 0;
    let known = true;
    for (const entry of live.values()) {
      if (entry.bytes === null) known = false;
      else total += entry.bytes;
    }
    return known ? total : null;
  }

  function acquire(label, bytes) {
    let measured = true;
    if (bytes === null || bytes === undefined) {
      measured = false;
      unmeasuredAcquisitions += 1;
    } else if (!Number.isFinite(bytes) || bytes < 0) {
      throw new RangeError(`buffer bytes must be a non-negative number, got ${bytes}`);
    }
    const id = nextId++;
    const entry = { id, label: String(label), bytes: measured ? bytes : null };
    live.set(id, entry);
    if (measured) {
      totalAcquiredBytes += bytes;
      peakBytes = Math.max(peakBytes, liveBytes() ?? peakBytes);
      peakKnown = true;
    } else {
      // An unmeasured live buffer makes both the current total and the peak
      // unknown: a lower bound is not a measurement.
      totalsKnown = false;
    }
    history.push({ type: "acquire", ...entry });
    return id;
  }

  function release(id) {
    const entry = live.get(id);
    if (!entry) return false;
    live.delete(id);
    if (entry.bytes === null) totalsKnown = false;
    else totalReleasedBytes += entry.bytes;
    history.push({ type: "release", ...entry });
    return true;
  }

  function releaseAll() {
    for (const id of [...live.keys()]) release(id);
  }

  function reset() {
    live.clear();
    history.length = 0;
    peakBytes = 0;
    peakKnown = false;
    totalsKnown = true;
    totalAcquiredBytes = 0;
    totalReleasedBytes = 0;
    unmeasuredAcquisitions = 0;
    nextId = 1;
  }

  function snapshot() {
    const liveTotal = liveBytes();
    const complete = totalsKnown && unmeasuredAcquisitions === 0;
    return {
      liveBytes: liveTotal,
      liveCount: live.size,
      // Null, not 0, when nothing was measured or a buffer had no size.
      peakBytes: peakKnown && complete ? peakBytes : null,
      // Always the measured lower bound, kept separate from `peakBytes`.
      measuredPeakBytes: peakBytes,
      totalAcquiredBytes: complete ? totalAcquiredBytes : null,
      totalReleasedBytes: complete ? totalReleasedBytes : null,
      complete,
      unmeasuredAcquisitions,
      live: [...live.values()].map((entry) => ({ ...entry })),
      history: history.map((entry) => ({ ...entry })),
    };
  }

  return { acquire, release, releaseAll, reset, snapshot, bytesNow: liveBytes };
}
