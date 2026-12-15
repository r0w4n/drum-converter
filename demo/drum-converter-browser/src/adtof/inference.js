// ADTOF ONNX session management and inference (onnxruntime-web WASM).
//
// Copied and adapted from demo/adtof-browser/src/transcriber.js at commit
// 548682d. The model is loaded from a local path only; there is no remote
// inference.

export const ADTOF_MODEL_URL = "./model/adtof.onnx";

export class ModelUnavailableError extends Error {
  constructor(message, { modelUrl } = {}) {
    super(message);
    this.name = "ModelUnavailableError";
    this.modelUrl = modelUrl;
  }
}

export async function loadModel(
  ort,
  { modelUrl = ADTOF_MODEL_URL, fetchImpl = fetch, signal } = {},
) {
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
  const response = await fetchImpl(modelUrl, { signal });
  if (!response.ok) {
    throw new ModelUnavailableError(
      `The ADTOF ONNX model was not found at ${modelUrl} (HTTP ${response.status}). ` +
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
