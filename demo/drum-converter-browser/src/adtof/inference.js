// ADTOF ONNX session management and inference (onnxruntime-web WASM).
//
// Copied and adapted from demo/adtof-browser/src/transcriber.js at commit
// 548682d. The model is loaded from a local path only; there is no remote
// inference.

import { planChunks, seamWeights } from "../chunking.js";
import { verifyModelIdentity } from "../model-manifest.js";

export const ADTOF_MODEL_URL = "./model/adtof.onnx";
// ADTOF inference holds the whole activation tensor; chunking bounds the input
// tensor for long songs. Frames overlap so class activations can be crossfaded.
export const DEFAULT_CHUNK_FRAMES = 3000; // 30 s at 100 fps
export const DEFAULT_OVERLAP_FRAMES = 100; // 1 s

export class ModelUnavailableError extends Error {
  constructor(message, { modelUrl } = {}) {
    super(message);
    this.name = "ModelUnavailableError";
    this.modelUrl = modelUrl;
  }
}

// `expectedSha256` is mandatory: the model bytes are verified before any
// inference session is created.
export async function loadModel(
  ort,
  { modelUrl = ADTOF_MODEL_URL, fetchImpl = fetch, signal, expectedSha256 } = {},
) {
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
  const startedAt = performance.now();
  const response = await fetchImpl(modelUrl, { signal });
  if (!response.ok) {
    throw new ModelUnavailableError(
      `The ADTOF ONNX model was not found at ${modelUrl} (HTTP ${response.status}). ` +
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
    { role: "adtof", label: "ADTOF" },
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
 * Run one inference pass over 84-bin features.
 * Cancellation cannot interrupt a synchronous WASM run; callers observe the
 * signal after it returns.
 */
export async function runInference(ort, session, features, frames, bands) {
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const tensor = new ort.Tensor("float32", features, [1, frames, bands, 1]);
  const output = await session.run({ [inputName]: tensor });
  return { activations: output[outputName].data, inputName, outputName };
}

/**
 * Chunked inference with overlap-add of activations. Frames at chunk edges see
 * truncated model context, so neighbouring chunks crossfade over the overlap.
 *
 * @param {object} ort
 * @param {object} session
 * @param {Float32Array} features frames x bands, row-major
 * @param {number} frames
 * @param {number} bands
 * @param {{chunkFrames?:number, overlapFrames?:number, signal?:AbortSignal, onProgress?:(done:number,total:number)=>void}} [options]
 * @returns {Promise<{activations:Float32Array, classes:number, chunking:{chunkFrames:number, overlapFrames:number, chunks:number}}>}
 */
export async function runInferenceChunked(
  ort,
  session,
  features,
  frames,
  bands,
  {
    chunkFrames = DEFAULT_CHUNK_FRAMES,
    overlapFrames = DEFAULT_OVERLAP_FRAMES,
    signal,
    onProgress,
  } = {},
) {
  if (frames === 0) {
    return { activations: new Float32Array(0), classes: 0, chunking: { chunkFrames, overlapFrames, chunks: 0 } };
  }
  const effectiveChunk = Math.min(chunkFrames, frames);
  const effectiveOverlap = Math.min(overlapFrames, Math.max(0, effectiveChunk - 1));
  const ranges = planChunks(frames, {
    chunkSamples: effectiveChunk,
    overlapSamples: effectiveOverlap,
  });
  const weights = seamWeights(ranges, frames);
  const norm = new Float64Array(frames);
  let activations = null;
  let classes = 0;

  for (let index = 0; index < ranges.length; index++) {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    const { start, end } = ranges[index];
    const count = end - start;
    const slice = features.subarray(start * bands, end * bands);
    const result = await runInference(ort, session, slice, count, bands);
    if (activations === null) {
      if (result.activations.length % count !== 0) {
        throw new Error("ADTOF output length is not a multiple of the frame count");
      }
      classes = result.activations.length / count;
      activations = new Float32Array(frames * classes);
    }
    const weight = weights[index];
    for (let f = 0; f < count; f++) {
      const w = weight[f];
      norm[start + f] += w;
      for (let c = 0; c < classes; c++) {
        activations[(start + f) * classes + c] += w * result.activations[f * classes + c];
      }
    }
    onProgress?.(index + 1, ranges.length);
  }

  for (let f = 0; f < frames; f++) {
    if (norm[f] > 0) {
      for (let c = 0; c < classes; c++) activations[f * classes + c] /= norm[f];
    }
  }
  return {
    activations,
    classes,
    chunking: { chunkFrames: effectiveChunk, overlapFrames: effectiveOverlap, chunks: ranges.length },
  };
}
