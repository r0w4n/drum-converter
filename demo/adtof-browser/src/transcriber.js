// onnxruntime-web WASM session management and inference. The model is loaded
// from a local path only; there is no remote inference.

export const DEFAULT_MODEL_URL = "./model/adtof.onnx";

export class ModelUnavailableError extends Error {
  constructor(message, { modelUrl } = {}) {
    super(message);
    this.name = "ModelUnavailableError";
    this.modelUrl = modelUrl;
  }
}

/**
 * Load a locally supplied ONNX model.
 * @param {object} ort onnxruntime-web namespace
 * @param {{modelUrl?:string, fetchImpl?:typeof fetch, signal?:AbortSignal, onProgress?:(loaded:number,total:number)=>void}} [options]
 */
export async function loadModel(
  ort,
  { modelUrl = DEFAULT_MODEL_URL, fetchImpl = fetch, signal, onProgress } = {},
) {
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
  const response = await fetchImpl(modelUrl, { signal });
  if (!response.ok) {
    throw new ModelUnavailableError(
      `The ADTOF ONNX model was not found at ${modelUrl} (HTTP ${response.status}). ` +
        "Export it locally with demo/adtof-browser/tools/export_model.sh and place adtof.onnx in demo/adtof-browser/model/.",
      { modelUrl },
    );
  }
  const total = Number(response.headers.get("content-length")) || 0;
  let bytes;
  if (response.body && onProgress && total) {
    const reader = response.body.getReader();
    const chunks = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.length;
      onProgress(loaded, total);
      if (signal?.aborted) {
        await reader.cancel();
        throw new DOMException("cancelled", "AbortError");
      }
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.length;
    }
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
  }
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return { session, modelBytes: bytes.byteLength };
}

/**
 * Run one inference pass over the 84-bin features.
 * Cancellation cannot interrupt a synchronous WASM run; callers observe the
 * signal after it returns.
 * @param {object} ort
 * @param {import("onnxruntime-web").InferenceSession} session
 * @param {Float32Array} features frames x bands
 * @param {number} frames
 * @param {number} bands
 */
export async function runInference(ort, session, features, frames, bands) {
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const tensor = new ort.Tensor("float32", features, [1, frames, bands, 1]);
  const output = await session.run({ [inputName]: tensor });
  return { activations: output[outputName].data, inputName, outputName };
}
