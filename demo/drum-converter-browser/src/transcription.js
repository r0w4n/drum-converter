// Transcription pass planning and the chart-stage contract.
//
// The production path transcribes the drum stem once. Transcribing the mixture
// as well is a research/comparison path: it changes how a chart is evaluated
// against ground truth, it doubles inference work, and it must therefore be
// requested explicitly rather than being the default.
//
// Everything here is dependency-free so the pass count and the
// backing-survives-a-chart-failure rules can be unit tested without ONNX, a
// browser or model weights.

export const TRANSCRIPTION_MODE = Object.freeze({
  PRODUCTION: "production",
  COMPARISON: "comparison",
});

const PASSES = Object.freeze({
  [TRANSCRIPTION_MODE.PRODUCTION]: Object.freeze(["drums"]),
  // Explicit research comparator: the drum stem and the mixture.
  [TRANSCRIPTION_MODE.COMPARISON]: Object.freeze(["drums", "mixture"]),
});

/**
 * The transcription passes for a mode.
 *
 * @param {string} [mode] defaults to the production path
 * @returns {string[]} source names, in order
 */
export function transcriptionPasses(mode = TRANSCRIPTION_MODE.PRODUCTION) {
  const passes = PASSES[mode];
  if (!passes) throw new Error(`unknown transcription mode: ${JSON.stringify(mode)}`);
  return [...passes];
}

/**
 * Map an explicit comparison request to a mode.
 *
 * Only a literal `true` opts in: a missing, string or otherwise truthy value
 * stays on the production path instead of silently doubling the work.
 *
 * @param {{compareMixture?:boolean}} [options]
 */
export function transcriptionModeFor({ compareMixture = false } = {}) {
  if (compareMixture !== true && compareMixture !== false) {
    throw new TypeError("compareMixture must be a boolean");
  }
  return compareMixture ? TRANSCRIPTION_MODE.COMPARISON : TRANSCRIPTION_MODE.PRODUCTION;
}

/**
 * Run the planned transcription passes.
 *
 * `extract` and `infer` are the real feature/inference stages in the worker and
 * counting fakes in the tests, so the pass count is the same code either way.
 *
 * @param {object} options
 * @param {string} [options.mode]
 * @param {Record<string, any>} options.inputs source name -> mono samples
 * @param {(input:any, source:string)=>Promise<any>} options.extract
 * @param {(features:any, source:string)=>Promise<any>} options.infer
 * @param {(stage:{phase:string, source:string})=>void} [options.onStage]
 */
export async function transcribeSources({
  mode = TRANSCRIPTION_MODE.PRODUCTION,
  inputs,
  extract,
  infer,
  onStage,
}) {
  if (typeof extract !== "function" || typeof infer !== "function") {
    throw new TypeError("extract and infer are required");
  }
  const passes = transcriptionPasses(mode);
  const output = { mode, passes, drums: null, mixture: null };
  for (const source of passes) {
    const input = inputs?.[source];
    if (input === null || input === undefined) {
      throw new Error(`missing ${source} input for ${mode} transcription`);
    }
    onStage?.({ phase: "features", source });
    const features = await extract(input, source);
    onStage?.({ phase: "inference", source });
    const inference = await infer(features, source);
    output[source] = { features, inference };
  }
  return output;
}

/** A chart result with no MIDI, used when transcription cannot run. */
export function emptyChart(reason = null) {
  return {
    onsets: { drums: [], mixture: null, drumFrames: 0, mixtureFrames: null },
    exports: { drumsMidi: null, mixtureMidi: null },
    unavailable: reason,
  };
}

/**
 * Run the optional chart stage without risking the already-exported backing.
 *
 * The worker posts the drumless WAV before calling this. Every chart failure
 * is therefore converted into an empty chart with a reason; only cancellation
 * propagates. The session is released on success and failure alike.
 *
 * @param {object} options
 * @param {boolean} options.adtofAvailable
 * @param {string} [options.mode]
 * @param {()=>Promise<any>} [options.load]
 * @param {(session:any, mode:string)=>Promise<any>} [options.transcribe]
 * @param {(transcribed:any, mode:string)=>any} [options.build]
 * @param {(session:any)=>Promise<void>|void} [options.release]
 * @param {(reason:string)=>void} [options.onUnavailable]
 */
export async function runChartStage({
  adtofAvailable,
  mode = TRANSCRIPTION_MODE.PRODUCTION,
  load,
  transcribe,
  build,
  release,
  onUnavailable,
}) {
  if (!adtofAvailable) {
    const reason = "ADTOF is unavailable; the backing was exported without a drum chart.";
    onUnavailable?.(reason);
    return emptyChart(reason);
  }
  let session = null;
  try {
    session = await load();
    const transcribed = await transcribe(session, mode);
    return build(transcribed, mode);
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    const reason =
      `Chart generation failed: ${error?.message || error}. ` +
      "The drumless backing is still available.";
    onUnavailable?.(reason);
    return emptyChart(reason);
  } finally {
    await release?.(session);
  }
}
