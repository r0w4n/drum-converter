// Audio input helpers for the end-to-end demo.
//
// A local file is decoded through the Web Audio API at 44.1 kHz. Separation
// needs stereo (Open-Unmix was trained on stereo mixtures); ADTOF needs mono.
// Nothing leaves the browser.

export const SAMPLE_RATE = 44100;

export function throwIfAborted(signal) {
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
}

/** Decode an ArrayBuffer to an AudioBuffer at 44.1 kHz. */
export async function decodeAudioData(arrayBuffer, { signal, context } = {}) {
  throwIfAborted(signal);
  const OfflineContext = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;
  if (!context && !OfflineContext) {
    throw new Error("Web Audio OfflineAudioContext is unavailable in this environment");
  }
  const audioContext = context || new OfflineContext(2, 1, SAMPLE_RATE);
  const buffer = await audioContext.decodeAudioData(arrayBuffer);
  throwIfAborted(signal);
  return buffer;
}

/**
 * Channel-major stereo Float64 samples for the DSP pipeline.
 * Mono is duplicated; more than two channels keep the first two.
 */
export function toStereo(audioBuffer) {
  const length = audioBuffer.length;
  const channels = 2;
  const out = new Float64Array(channels * length);
  const first = audioBuffer.getChannelData(0);
  const second =
    audioBuffer.numberOfChannels > 1 ? audioBuffer.getChannelData(1) : first;
  out.set(first, 0);
  out.set(second, length);
  return { samples: out, channels, nSamples: length };
}

/** Average channels to one Float32Array (ADTOF input). */
export function toMono(audioBuffer) {
  const channelCount = audioBuffer.numberOfChannels;
  const length = audioBuffer.length;
  const mono = new Float32Array(length);
  if (channelCount === 1) {
    mono.set(audioBuffer.getChannelData(0));
    return mono;
  }
  for (let c = 0; c < channelCount; c++) {
    const data = audioBuffer.getChannelData(c);
    for (let i = 0; i < length; i++) mono[i] += data[i];
  }
  for (let i = 0; i < length; i++) mono[i] = Math.fround(mono[i] / channelCount);
  return mono;
}

/** Channel-major Float64 stereo -> interleaved Float32 (for playback/export). */
export function deinterleaveToArrays(samples, channels, nSamples) {
  const arrays = [];
  for (let c = 0; c < channels; c++) {
    arrays.push(Float32Array.from(samples.subarray(c * nSamples, (c + 1) * nSamples)));
  }
  return arrays;
}

/** mixture - stem, channel by channel. */
export function subtractStem(mixture, stem, channels, nSamples) {
  if (mixture.length !== stem.length || mixture.length !== channels * nSamples) {
    throw new Error("mixture and stem must have the same channel-major shape");
  }
  const out = new Float64Array(mixture.length);
  for (let i = 0; i < out.length; i++) out[i] = mixture[i] - stem[i];
  return out;
}

/** Average channel-major stereo Float64 to mono Float32. */
export function stereoToMono(samples, channels, nSamples) {
  const mono = new Float32Array(nSamples);
  for (let c = 0; c < channels; c++) {
    const offset = c * nSamples;
    for (let i = 0; i < nSamples; i++) mono[i] += samples[offset + i];
  }
  for (let i = 0; i < nSamples; i++) mono[i] = Math.fround(mono[i] / channels);
  return mono;
}

/** Linear-interpolation resampler, fallback for environments without Web Audio. */
export function resampleLinear(samples, sourceRate, targetRate = SAMPLE_RATE) {
  if (sourceRate === targetRate) return Float32Array.from(samples);
  const ratio = sourceRate / targetRate;
  const length = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const position = i * ratio;
    const left = Math.floor(position);
    const right = Math.min(left + 1, samples.length - 1);
    const fraction = position - left;
    out[i] = samples[left] * (1 - fraction) + samples[right] * fraction;
  }
  return out;
}
