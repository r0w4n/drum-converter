// Audio input helpers: decode a local file with the Web Audio API, downmix to
// mono and (when needed) resample to 44.1 kHz. Nothing leaves the browser.

import { SAMPLE_RATE } from "./filterbank.js";

function throwIfAborted(signal) {
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
}

/** Decode an ArrayBuffer at 44.1 kHz using an OfflineAudioContext. */
export async function decodeAudioData(arrayBuffer, { signal, context } = {}) {
  throwIfAborted(signal);
  const OfflineContext = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;
  if (!context && !OfflineContext) {
    throw new Error("Web Audio OfflineAudioContext is unavailable in this environment");
  }
  const audioContext = context || new OfflineContext(1, 1, SAMPLE_RATE);
  const buffer = await audioContext.decodeAudioData(arrayBuffer);
  throwIfAborted(signal);
  return buffer;
}

/** Average all channels into one mono Float32Array (madmom remix mean). */
export function downmixToMono(audioBuffer) {
  const channels = audioBuffer.numberOfChannels;
  const length = audioBuffer.length;
  const mono = new Float32Array(length);
  if (channels === 1) {
    mono.set(audioBuffer.getChannelData(0));
    return mono;
  }
  for (let c = 0; c < channels; c++) {
    const data = audioBuffer.getChannelData(c);
    for (let i = 0; i < length; i++) mono[i] += data[i];
  }
  for (let i = 0; i < length; i++) mono[i] = Math.fround(mono[i] / channels);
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

/** High-quality resampling with an OfflineAudioContext; linear fallback. */
export async function resampleTo44100(samples, sourceRate, { signal } = {}) {
  throwIfAborted(signal);
  if (sourceRate === SAMPLE_RATE) return Float32Array.from(samples);
  const OfflineContext = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;
  if (!OfflineContext) return resampleLinear(samples, sourceRate, SAMPLE_RATE);
  const length = Math.max(1, Math.ceil((samples.length * SAMPLE_RATE) / sourceRate));
  const context = new OfflineContext(1, length, SAMPLE_RATE);
  const buffer = context.createBuffer(1, samples.length, sourceRate);
  buffer.copyToChannel(samples, 0);
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  source.start();
  const rendered = await context.startRendering();
  throwIfAborted(signal);
  return downmixToMono(rendered);
}

/** Decode a File/Blob into mono 44.1 kHz samples. */
export async function loadAudioFile(file, { signal, onStage } = {}) {
  onStage?.("decoding");
  const buffer = await decodeAudioData(await file.arrayBuffer(), { signal });
  throwIfAborted(signal);
  onStage?.("downmixing");
  const mono = downmixToMono(buffer);
  onStage?.("resampling");
  const samples = await resampleTo44100(mono, buffer.sampleRate, { signal });
  throwIfAborted(signal);
  return { samples, sampleRate: SAMPLE_RATE, duration: samples.length / SAMPLE_RATE };
}
