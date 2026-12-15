// Log-frequency filterbank that mirrors madmom's
// LogarithmicFilterbank(num_bands=12, fmin=20, fmax=20000, norm_filters=True,
// unique_filters=True) as used by ADTOF's openMadmom() preprocessing.
//
// The algorithm is a direct port of madmom.audio.filters:
//   log_frequencies(), frequencies2bins(), TriangularFilter.band_bins()
// and Filterbank.from_filters(). Keeping the same integer bin decisions is
// what makes the 84 output bins match ADTOF.

export const SAMPLE_RATE = 44100;
export const FFT_SIZE = 2048;
export const FPS = 100;
export const HOP_SIZE = SAMPLE_RATE / FPS; // 441 samples
export const BANDS_PER_OCTAVE = 12;
export const FMIN = 20;
export const FMAX = 20000;
export const FREF = 440; // A4

/** Frequencies of the non-negative FFT bins (madmom stft.fft_frequencies). */
export function fftFrequencies(numBins = FFT_SIZE / 2, sampleRate = SAMPLE_RATE, fftSize = FFT_SIZE) {
  const frequencies = new Float64Array(numBins);
  for (let k = 0; k < numBins; k++) {
    frequencies[k] = (k * sampleRate) / fftSize;
  }
  return frequencies;
}

/** Logarithmically spaced frequencies (madmom filters.log_frequencies). */
export function logFrequencies(bandsPerOctave, fmin, fmax, fref = FREF) {
  const left = Math.floor(Math.log2(fmin / fref) * bandsPerOctave);
  const right = Math.ceil(Math.log2(fmax / fref) * bandsPerOctave);
  const all = [];
  for (let i = left; i < right; i++) {
    all.push(fref * 2 ** (i / bandsPerOctave));
  }
  // drop everything below fmin ...
  let start = 0;
  while (start < all.length && all[start] < fmin) start++;
  // ... and above fmax (searchsorted(..., 'right') keeps values <= fmax)
  let stop = start;
  while (stop < all.length && all[stop] <= fmax) stop++;
  return all.slice(start, stop);
}

/** First index i with values[i] >= target (numpy searchsorted side='left'). */
function searchSorted(values, target) {
  let low = 0;
  let high = values.length;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (values[mid] < target) low = mid + 1;
    else high = mid;
  }
  return low;
}

/** Map frequencies to nearest FFT bins, optionally keeping unique bins. */
export function frequenciesToBins(frequencies, binFrequencies, uniqueBins = false) {
  const mapped = [];
  for (const frequency of frequencies) {
    let index = searchSorted(binFrequencies, frequency);
    index = Math.min(Math.max(index, 1), binFrequencies.length - 1);
    const left = binFrequencies[index - 1];
    const right = binFrequencies[index];
    if (!(frequency - left < right - frequency)) {
      // madmom: indices -= frequencies - left < right - frequencies
      // i.e. keep `index` when the right bin is at least as close
    } else {
      index -= 1;
    }
    mapped.push(index);
  }
  if (!uniqueBins) return mapped;
  return [...new Set(mapped)].sort((a, b) => a - b);
}

function triangularFilter(start, center, stop) {
  // madmom TriangularFilter.__new__: center/stop made relative to start.
  center -= start;
  stop -= start;
  const data = new Float32Array(stop);
  // rising edge, excluding the center
  for (let i = 0; i < center; i++) data[i] = i / center;
  // falling edge, including the center but excluding the last bin
  const falling = stop - center;
  for (let i = 0; i < falling; i++) data[center + i] = 1 - i / falling;
  // Filter.__new__(norm=True): normalise area to 1 in float32
  let sum = 0;
  for (let i = 0; i < data.length; i++) sum += data[i];
  for (let i = 0; i < data.length; i++) data[i] /= sum;
  return { start, data };
}

/**
 * Build the ADTOF log filterbank.
 * @returns {{numBins:number, numBands:number, bands:Array<{start:number,data:Float32Array}>}}
 */
export function createLogFilterbank({
  sampleRate = SAMPLE_RATE,
  fftSize = FFT_SIZE,
  bandsPerOctave = BANDS_PER_OCTAVE,
  fmin = FMIN,
  fmax = FMAX,
  fref = FREF,
} = {}) {
  const binFrequencies = fftFrequencies(fftSize / 2, sampleRate, fftSize);
  const targetFrequencies = logFrequencies(bandsPerOctave, fmin, fmax, fref);
  const bins = frequenciesToBins(targetFrequencies, binFrequencies, true);
  if (bins.length < 3) throw new Error("not enough bins to create a TriangularFilter");
  const bands = [];
  for (let index = 0; index + 3 <= bins.length; index++) {
    let [start, center, stop] = [bins[index], bins[index + 1], bins[index + 2]];
    if (stop - start < 2) {
      center = start;
      stop = start + 1;
    }
    bands.push(triangularFilter(start, center, stop));
  }
  return { numBins: binFrequencies.length, numBands: bands.length, bands };
}

/**
 * Apply the filterbank to one magnitude frame (float64 accumulate, float32
 * output to resemble madmom's float32 matrix product).
 * @param {Float64Array} magnitudes magnitude spectrum, length filterbank.numBins
 * @param {ReturnType<typeof createLogFilterbank>} filterbank
 * @param {Float32Array} [out]
 */
export function applyFilterbank(magnitudes, filterbank, out = new Float32Array(filterbank.numBands)) {
  for (let band = 0; band < filterbank.bands.length; band++) {
    const { start, data } = filterbank.bands[band];
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += magnitudes[start + i] * data[i];
    out[band] = sum;
  }
  return out;
}
