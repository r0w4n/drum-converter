// Open-Unmix drums-only separation on top of the merged JavaScript DSP.
//
// The DSP in dsp.mjs is copied byte-for-byte from
// research/separation-strategy/js/dsp.mjs at commit 548682d, so STFT,
// Wiener/EM and iSTFT parity is preserved. This module only adds local ONNX
// session loading and the per-target model call.

import { separate } from "./dsp.mjs";

export const DRUMS_MODEL_URL = "./model/drums-core.onnx";
export const N_FFT = 4096;
export const HOP = 1024;
export const WIENER_WIN_LEN = 300;
export const BINS = N_FFT / 2 + 1; // 2049
export const SEPARATION_SAMPLE_RATE = 44100;

export class ModelUnavailableError extends Error {
  constructor(message, { modelUrl } = {}) {
    super(message);
    this.name = "ModelUnavailableError";
    this.modelUrl = modelUrl;
  }
}

/**
 * Fetch a local ONNX model and create a WASM inference session.
 * @param {object} ort onnxruntime-web namespace
 */
export async function loadModel(
  ort,
  { modelUrl = DRUMS_MODEL_URL, fetchImpl = fetch, signal } = {},
) {
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
  const response = await fetchImpl(modelUrl, { signal });
  if (!response.ok) {
    throw new ModelUnavailableError(
      `The Open-Unmix ONNX model was not found at ${modelUrl} (HTTP ${response.status}). ` +
        "Export it locally as described in demo/drum-converter-browser/README.md; weights are not committed.",
      { modelUrl },
    );
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return { session, modelBytes: bytes.byteLength };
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
 * @returns {Promise<{drums:Float64Array, drumless:Float64Array, timings:object, frames:number}>}
 */
export async function separateDrums({
  ort,
  session,
  samples,
  channels = 2,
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

  const drums = result.stems.drums;
  const drumless = new Float64Array(drums.length);
  for (let i = 0; i < drums.length; i++) drumless[i] = samples[i] - drums[i];
  return { drums, drumless, timings: result.timings, frames };
}
