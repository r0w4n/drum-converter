// Open-Unmix drums-only separation on top of the merged JavaScript DSP.
//
// The DSP in dsp.mjs is copied byte-for-byte from
// research/separation-strategy/js/dsp.mjs at commit 548682d, so STFT,
// Wiener/EM and iSTFT parity is preserved. This module only adds local ONNX
// session loading and the per-target model call.

import { processChunked } from "./chunking.js";
import { separate } from "./dsp.mjs";
import { verifyModelIdentity } from "./model-manifest.js";

export const DRUMS_MODEL_URL = "./model/drums-core.onnx";
export const N_FFT = 4096;
export const HOP = 1024;
export const WIENER_WIN_LEN = 300;
export const BINS = N_FFT / 2 + 1; // 2049
export const SEPARATION_SAMPLE_RATE = 44100;
// Chunk length bounds the full-song Float64 spectrogram. The overlap must be
// larger than one STFT window (n_fft / 2 margin on each side) for the seam
// crossfade to stay inside valid context.
export const DEFAULT_CHUNK_SECONDS = 30;
export const DEFAULT_OVERLAP_SECONDS = 2;

export class ModelUnavailableError extends Error {
  constructor(message, { modelUrl } = {}) {
    super(message);
    this.name = "ModelUnavailableError";
    this.modelUrl = modelUrl;
  }
}

/**
 * Fetch a local ONNX model and create a WASM inference session.
 *
 * `expectedSha256` is mandatory: the bytes are verified before any session is
 * created, so a missing manifest entry fails with an actionable error instead
 * of silently running an unverified model.
 *
 * @param {object} ort onnxruntime-web namespace
 */
export async function loadModel(
  ort,
  {
    modelUrl = DRUMS_MODEL_URL,
    fetchImpl = fetch,
    signal,
    expectedSha256,
    role = "drums",
    label = "Open-Unmix drums core",
  } = {},
) {
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
  const startedAt = performance.now();
  const response = await fetchImpl(modelUrl, { signal });
  if (!response.ok) {
    throw new ModelUnavailableError(
      `The Open-Unmix ONNX model was not found at ${modelUrl} (HTTP ${response.status}). ` +
        "Export it locally as described in demo/drum-converter-browser/README.md; weights are not committed.",
      { modelUrl },
    );
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  const transferredAt = performance.now();
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
  await verifyModelIdentity(
    bytes,
    { sha256: expectedSha256 },
    { role, label },
  );
  const verifiedAt = performance.now();
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  const createdAt = performance.now();
  return {
    session,
    modelBytes: bytes.byteLength,
    timings: {
      transferMs: transferredAt - startedAt,
      verifyMs: verifiedAt - transferredAt,
      createMs: createdAt - verifiedAt,
    },
  };
}

/**
 * Separate the drums stem from a stereo mixture.
 *
 * Uses the validated drums-only configuration (one target, niter=0): EM needs
 * more than one target, and Open-Unmix's drums-only browser cost was measured
 * with niter=0.
 *
 * @param {object} ort
 * @param {object} session onnxruntime-web InferenceSession
 * @param {Float64Array} samples channel-major [2, nSamples]
 * @param {(done:number,total:number)=>void} [onModelProgress]
 * @param {boolean} [includeDrumless] materialise mixture - drums (default true)
 * @returns {Promise<{drums:Float64Array, drumless:Float64Array|null, timings:object, frames:number}>}
 */
async function separateChunk({
  ort,
  session,
  samples,
  channels,
  nSamples,
  signal,
  onModelProgress,
}) {
  const frames = 1 + Math.floor(nSamples / HOP);
  const inputName = session.inputNames[0];

  const runModel = async (_sourceIndex, magnitudeF64) => {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    const magnitude = Float32Array.from(magnitudeF64);
    const tensor = new ort.Tensor("float32", magnitude, [1, channels, BINS, frames]);
    const output = await session.run({ [inputName]: tensor });
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    onModelProgress?.(1, 1);
    return output[session.outputNames[0]].data;
  };

  const result = await separate({
    samples,
    channels,
    nSamples,
    targetNames: ["drums"],
    runModel,
    niter: 0,
    residual: false,
    wienerWinLen: WIENER_WIN_LEN,
    nFft: N_FFT,
    hop: HOP,
  });
  return { drums: result.stems.drums, timings: result.timings, frames };
}

export async function separateDrums({
  ort,
  session,
  samples,
  channels = 2,
  nSamples,
  signal,
  onModelProgress,
  includeDrumless = true,
}) {
  const { drums, timings, frames } = await separateChunk({
    ort,
    session,
    samples,
    channels,
    nSamples,
    signal,
    onModelProgress,
  });
  const drumless = includeDrumless ? new Float64Array(drums.length) : null;
  if (drumless) {
    for (let i = 0; i < drums.length; i++) drumless[i] = samples[i] - drums[i];
  }
  return { drums, drumless, timings, frames };
}

function sliceChannels(samples, channels, nSamples, start, end) {
  const length = end - start;
  const out = new Float64Array(channels * length);
  for (let c = 0; c < channels; c++) {
    out.set(samples.subarray(c * nSamples + start, c * nSamples + end), c * length);
  }
  return out;
}

function addTimings(total, timings) {
  total.stft_ms += timings.stft_ms;
  total.wiener_ms += timings.wiener_ms;
  total.istft_ms += timings.istft_ms;
  total.dsp_ms += timings.dsp_ms;
  total.model_total_ms += timings.model_total_ms;
  total.total_ms += timings.total_ms;
  total.model_ms.push(...timings.model_ms);
  return total;
}

/**
 * Memory-bounded separation: the full song is processed in overlapping chunks
 * (default 30 s with 2 s overlap) and stitched with a crossfade inside each
 * chunk's valid STFT context. Output is the same channel-major shape as
 * separateDrums; only the per-chunk spectrogram is ever resident.
 */
export async function separateDrumsChunked({
  ort,
  session,
  samples,
  channels = 2,
  nSamples,
  signal,
  onModelProgress,
  onProgress,
  chunkSamples = Math.round(DEFAULT_CHUNK_SECONDS * SEPARATION_SAMPLE_RATE),
  overlapSamples = Math.round(DEFAULT_OVERLAP_SECONDS * SEPARATION_SAMPLE_RATE),
  includeDrumless = true,
}) {
  const frames = 1 + Math.floor(nSamples / HOP);
  if (chunkSamples >= nSamples) {
    const result = await separateDrums({
      ort,
      session,
      samples,
      channels,
      nSamples,
      signal,
      onModelProgress,
      includeDrumless,
    });
    onProgress?.(1, 1);
    return {
      ...result,
      chunking: { chunkSamples, overlapSamples, chunks: 1 },
    };
  }

  const alignedChunk = Math.max(HOP * 2, Math.floor(chunkSamples / HOP) * HOP);
  const alignedOverlap = Math.min(
    alignedChunk - HOP,
    Math.max(0, Math.floor(overlapSamples / HOP) * HOP),
  );
  const timings = {
    stft_ms: 0,
    wiener_ms: 0,
    istft_ms: 0,
    dsp_ms: 0,
    model_total_ms: 0,
    total_ms: 0,
    model_ms: [],
  };

  const { samples: drums, ranges } = await processChunked({
    nSamples,
    channels,
    chunkSamples: alignedChunk,
    overlapSamples: alignedOverlap,
    fadePad: N_FFT / 2,
    onProgress,
    processChunk: async (start, end) => {
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
      const chunk = sliceChannels(samples, channels, nSamples, start, end);
      const result = await separateChunk({
        ort,
        session,
        samples: chunk,
        channels,
        nSamples: end - start,
        signal,
        onModelProgress,
      });
      addTimings(timings, result.timings);
      return result.drums;
    },
  });

  const drumless = includeDrumless ? new Float64Array(drums.length) : null;
  if (drumless) {
    for (let i = 0; i < drums.length; i++) drumless[i] = samples[i] - drums[i];
  }
  return {
    drums,
    drumless,
    timings,
    frames,
    chunking: { chunkSamples: alignedChunk, overlapSamples: alignedOverlap, chunks: ranges.length },
  };
}
