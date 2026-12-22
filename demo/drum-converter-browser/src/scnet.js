// SCNet base ONNX inference harness (onnxruntime-web WASM).
//
// This is a research harness, not a product pipeline: it loads the exported
// SCNet graph through the same integrity-checked session seam as the existing
// separation models (`loadModel` in separation.js), runs one deterministic 3 s
// synthetic stereo clip and asserts the exported shape/duration contract.
//
// The exported graph is fixed-length: input `mix` [1, 2, L] and output `stems`
// [1, 4, 2, L] for the 3 s fixture (L = 132300 at 44.1 kHz). See
// research/scnet/README.md and docs/research/records/2026-12-21-scnet-onnx-export.md.

import { loadModel } from "./separation.js";
import { wasmMemoryBytes } from "./wasm-memory.js";

export const SCNET_SAMPLE_RATE = 44100;
export const SCNET_CLIP_SECONDS = 3;
export const SCNET_CHANNELS = 2;
// Upstream source order: drums, bass, other, vocals.
export const SCNET_SOURCES = Object.freeze(["drums", "bass", "other", "vocals"]);
export const SCNET_INPUT_NAME = "mix";
export const SCNET_OUTPUT_NAME = "stems";
// SHA-256 of the exported ONNX variants, pinned from the export manifest and
// recorded in docs/research/records/2026-12-21-scnet-onnx-export.md. The probe
// and the opt-in test verify against these values instead of the digest of the
// file being checked, which would make the integrity check circular.
export const SCNET_EXPORT_SHA256 = Object.freeze({
  fp32: "c87caaf0d37e1fe8cc346bc864d50b5b339d622c38d2fa6ca23ab52ace5c6e0c",
  int8: "5aa9947e67dd30b4c718a72630639d720a795b9afe65eac79e0c60553e5952b5",
});
// Latency and memory are properties of the run that produced them, never of a
// device. Every report carries this label so a number cannot be quoted as a
// phone/laptop claim or as a reproducible CI number.
export const SCNET_MEASUREMENT_LABEL = Object.freeze({
  kind: "single-run-sample",
  runtime: "onnxruntime-web wasm (headless, single thread)",
  deviceClaim: false,
  note:
    "Latency and memory are from one implementation run on one runner; " +
    "they are not checkout-provable CI numbers and not device claims.",
});

export class ScnetOutputError extends Error {
  constructor(message, { code = "invalid-output", shape, expected } = {}) {
    super(message);
    this.name = "ScnetOutputError";
    this.code = code;
    this.shape = shape;
    this.expected = expected;
  }
}

/**
 * Deterministic 3 s stereo synthetic clip, channel-major [2, nSamples].
 *
 * A small LCG keeps it reproducible across engines without depending on
 * Math.random or a platform PRNG. It is deliberately not music: the harness
 * checks shapes, finiteness and timing, not separation quality.
 *
 * @param {{seconds?:number, sampleRate?:number, channels?:number, seed?:number}} [options]
 * @returns {{samples:Float32Array, nSamples:number, seconds:number, sampleRate:number, channels:number, seed:number}}
 */
export function makeSyntheticClip({
  seconds = SCNET_CLIP_SECONDS,
  sampleRate = SCNET_SAMPLE_RATE,
  channels = SCNET_CHANNELS,
  seed = 1234,
} = {}) {
  if (!(seconds > 0) || !Number.isFinite(seconds)) {
    throw new RangeError(`seconds must be a positive number, got ${seconds}`);
  }
  if (!Number.isInteger(sampleRate) || sampleRate <= 0) {
    throw new RangeError(`sampleRate must be a positive integer, got ${sampleRate}`);
  }
  if (!Number.isInteger(channels) || channels <= 0) {
    throw new RangeError(`channels must be a positive integer, got ${channels}`);
  }
  const nSamples = Math.round(seconds * sampleRate);
  const samples = new Float32Array(channels * nSamples);
  let state = seed >>> 0;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x80000000 - 1;
  };
  for (let c = 0; c < channels; c++) {
    for (let i = 0; i < nSamples; i++) {
      const t = i / sampleRate;
      samples[c * nSamples + i] =
        0.2 * Math.sin(2 * Math.PI * (220 + 110 * c) * t + c) +
        0.1 * Math.sin(2 * Math.PI * 1234.5 * t) +
        0.01 * random();
    }
  }
  return { samples, nSamples, seconds, sampleRate, channels, seed };
}

function product(dims) {
  return dims.reduce((total, value) => total * value, 1);
}

/**
 * Assert the SCNet output tensor against the exported contract.
 *
 * Checks rank/shape, data length, every value finite and the duration implied
 * by the sample count. Throws ScnetOutputError on the first violated contract.
 *
 * @param {{type?:string, data:ArrayLike<number>, dims:number[]}} tensor
 * @param {{seconds?:number, sampleRate?:number, channels?:number, sources?:string[]}} [options]
 * @returns {{shape:number[], samples:number, seconds:number, sampleRate:number, sources:string[], finite:boolean, min:number, max:number, absMax:number}}
 */
export function assertScnetOutput(
  tensor,
  {
    seconds = SCNET_CLIP_SECONDS,
    sampleRate = SCNET_SAMPLE_RATE,
    channels = SCNET_CHANNELS,
    sources = SCNET_SOURCES,
  } = {},
) {
  const expected = [1, sources.length, channels, Math.round(seconds * sampleRate)];
  const shape = Array.from(tensor?.dims || []);
  if (shape.length !== expected.length || shape.some((value, index) => value !== expected[index])) {
    throw new ScnetOutputError(
      `SCNet output shape [${shape.join(", ")}] does not match the contract [${expected.join(", ")}]`,
      { code: "shape-mismatch", shape, expected },
    );
  }
  const data = tensor.data;
  if (!data || data.length !== product(expected)) {
    throw new ScnetOutputError(
      `SCNet output has ${data?.length ?? 0} values but the contract needs ${product(expected)}`,
      { code: "length-mismatch", shape, expected },
    );
  }
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < data.length; i++) {
    const value = data[i];
    if (!Number.isFinite(value)) {
      throw new ScnetOutputError(`SCNet output is not finite at index ${i}: ${value}`, {
        code: "non-finite",
        shape,
        expected,
      });
    }
    if (value < min) min = value;
    if (value > max) max = value;
  }
  const absMax = Math.max(Math.abs(min), Math.abs(max));
  return {
    shape,
    samples: expected[3],
    seconds: expected[3] / sampleRate,
    sampleRate,
    sources: [...sources],
    finite: true,
    min,
    max,
    absMax,
  };
}

/**
 * Load the exported SCNet model through the existing session seam, run one
 * synthetic clip and assert the output contract.
 *
 * @param {object} options
 * @param {object} options.ort onnxruntime-web namespace
 * @param {string} [options.modelUrl] static path or opaque name for fetchImpl
 * @param {Function} [options.fetchImpl]
 * @param {string} [options.expectedSha256] mandatory manifest checksum
 * @param {AbortSignal} [options.signal]
 * @param {number} [options.seconds]
 * @param {number} [options.sampleRate]
 * @param {number} [options.channels]
 * @param {() => number} [options.now]
 * @param {() => (number|null)} [options.wasmMemory]
 */
export async function runScnetClip({
  ort,
  modelUrl,
  fetchImpl,
  expectedSha256,
  signal,
  seconds = SCNET_CLIP_SECONDS,
  sampleRate = SCNET_SAMPLE_RATE,
  channels = SCNET_CHANNELS,
  role = "drums",
  label = "SCNet base",
  now = () => performance.now(),
  wasmMemory = () => wasmMemoryBytes(),
}) {
  const clip = makeSyntheticClip({ seconds, sampleRate, channels });
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");

  const loadStart = now();
  const { session, modelBytes } = await loadModel(ort, {
    modelUrl,
    fetchImpl,
    expectedSha256,
    signal,
    role,
    label,
  });
  const loadMs = now() - loadStart;

  const inputName = session.inputNames?.[0];
  const outputName = session.outputNames?.[0];
  if (inputName !== SCNET_INPUT_NAME || outputName !== SCNET_OUTPUT_NAME) {
    throw new ScnetOutputError(
      `SCNet session interface is ${inputName ?? "<none>"} -> ${outputName ?? "<none>"}; ` +
        `expected ${SCNET_INPUT_NAME} -> ${SCNET_OUTPUT_NAME}`,
      { code: "interface-mismatch" },
    );
  }
  const tensor = new ort.Tensor("float32", clip.samples, [1, channels, clip.nSamples]);
  const inferenceStart = now();
  const output = await session.run({ [inputName]: tensor });
  const inferenceMs = now() - inferenceStart;
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");

  const summary = assertScnetOutput(output[outputName], {
    seconds,
    sampleRate,
    channels,
  });
  return {
    input: { name: inputName, shape: [1, channels, clip.nSamples], samples: clip.nSamples },
    output: { name: outputName, ...summary },
    modelBytes,
    timings: { loadMs, inferenceMs, wallMs: loadMs + inferenceMs },
    memory: { wasmBytes: wasmMemory() },
    measurement: { ...SCNET_MEASUREMENT_LABEL },
  };
}
