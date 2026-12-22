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
 */
export function createBufferLedger() {
  let nextId = 1;
  const live = new Map();
  const history = [];
  let peakBytes = 0;
  let totalAcquiredBytes = 0;
  let totalReleasedBytes = 0;

  function bytesNow() {
    let total = 0;
    for (const entry of live.values()) total += entry.bytes;
    return total;
  }

  function acquire(label, bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) {
      throw new RangeError(`buffer bytes must be a non-negative number, got ${bytes}`);
    }
    const id = nextId++;
    const entry = { id, label: String(label), bytes };
    live.set(id, entry);
    totalAcquiredBytes += bytes;
    peakBytes = Math.max(peakBytes, bytesNow());
    history.push({ type: "acquire", ...entry });
    return id;
  }

  function release(id) {
    const entry = live.get(id);
    if (!entry) return false;
    live.delete(id);
    totalReleasedBytes += entry.bytes;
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
    totalAcquiredBytes = 0;
    totalReleasedBytes = 0;
    nextId = 1;
  }

  function snapshot() {
    return {
      liveBytes: bytesNow(),
      liveCount: live.size,
      peakBytes,
      totalAcquiredBytes,
      totalReleasedBytes,
      live: [...live.values()].map((entry) => ({ ...entry })),
      history: history.map((entry) => ({ ...entry })),
    };
  }

  return { acquire, release, releaseAll, reset, snapshot, bytesNow };
}
