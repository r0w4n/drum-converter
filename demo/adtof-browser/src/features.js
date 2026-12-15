// ADTOF feature extraction in JavaScript:
// FramedSignalProcessor(frame_size=2048, fps=100)
//   -> ShortTimeFourierTransformProcessor()  (np.hanning window, no circular
//      shift, no Nyquist bin)
//   -> LogarithmicFilteredSpectrogramProcessor(num_bands=12, fmin=20,
//      fmax=20000, norm_filters=True)
// i.e. log10(filtered magnitude spectrogram + 1), 84 bins at 100 fps.

import { FFT } from "./fft.js";
import {
  FFT_SIZE,
  HOP_SIZE,
  SAMPLE_RATE,
  applyFilterbank,
  createLogFilterbank,
} from "./filterbank.js";

export const NUM_BANDS = 84;

/** Symmetric Hann window, same definition as numpy.hanning. */
export function hannWindow(size = FFT_SIZE) {
  const window = new Float64Array(size);
  for (let i = 0; i < size; i++) {
    window[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (size - 1));
  }
  return window;
}

export class FeatureExtractor {
  constructor({ sampleRate = SAMPLE_RATE, filterbank = createLogFilterbank() } = {}) {
    if (sampleRate !== SAMPLE_RATE) {
      throw new Error(`features expect ${SAMPLE_RATE} Hz input, got ${sampleRate}; resample first`);
    }
    this.sampleRate = sampleRate;
    this.filterbank = filterbank;
    this.fft = new FFT(FFT_SIZE);
    this.window = hannWindow(FFT_SIZE);
    this.real = new Float64Array(FFT_SIZE);
    this.imag = new Float64Array(FFT_SIZE);
    this.magnitudes = new Float64Array(FFT_SIZE / 2);
    this.filtered = new Float32Array(filterbank.numBands);
  }

  /** Number of 100 fps frames madmom returns for `numSamples` (end='normal'). */
  static numFrames(numSamples) {
    return Math.ceil(numSamples / HOP_SIZE);
  }

  /**
   * Extract one frame's 84 log-frequency features into `out`.
   * @param {ArrayLike<number>} samples mono 44.1 kHz samples
   * @param {number} frameIndex
   * @param {Float32Array} out length numBands
   */
  extractFrame(samples, frameIndex, out) {
    const reference = Math.trunc(frameIndex * HOP_SIZE);
    const start = reference - FFT_SIZE / 2; // origin=0: window centred
    const length = samples.length;
    for (let i = 0; i < FFT_SIZE; i++) {
      const index = start + i;
      const sample = index >= 0 && index < length ? samples[index] : 0;
      this.real[i] = sample * this.window[i];
      this.imag[i] = 0;
    }
    this.fft.transform(this.real, this.imag);
    const numBins = FFT_SIZE / 2;
    for (let k = 0; k < numBins; k++) {
      this.magnitudes[k] = Math.hypot(this.real[k], this.imag[k]);
    }
    applyFilterbank(this.magnitudes, this.filterbank, this.filtered);
    const bands = this.filterbank.numBands;
    for (let band = 0; band < bands; band++) {
      // madmom: LogarithmicSpectrogram with mul=1, add=1, log10
      out[band] = Math.fround(Math.log10(this.filtered[band] + 1));
    }
    return out;
  }

  /** Synchronous extraction; returns frames x 84 float32 features. */
  extract(samples, { onProgress } = {}) {
    const frames = FeatureExtractor.numFrames(samples.length);
    const bands = this.filterbank.numBands;
    const features = new Float32Array(frames * bands);
    const frame = new Float32Array(bands);
    for (let t = 0; t < frames; t++) {
      this.extractFrame(samples, t, frame);
      features.set(frame, t * bands);
      if (onProgress && (t % 25 === 0 || t === frames - 1)) onProgress(t + 1, frames);
    }
    return { features, frames, bands };
  }

  /**
   * Async extraction that yields to the event loop so the page can repaint and
   * observe cancellation. `signal` is an AbortSignal.
   */
  async extractAsync(samples, { onProgress, signal, yieldEvery = 25 } = {}) {
    const frames = FeatureExtractor.numFrames(samples.length);
    const bands = this.filterbank.numBands;
    const features = new Float32Array(frames * bands);
    const frame = new Float32Array(bands);
    for (let t = 0; t < frames; t++) {
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
      this.extractFrame(samples, t, frame);
      features.set(frame, t * bands);
      if (t % yieldEvery === 0) {
        if (onProgress) onProgress(t + 1, frames);
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    }
    if (onProgress) onProgress(frames, frames);
    return { features, frames, bands };
  }
}
