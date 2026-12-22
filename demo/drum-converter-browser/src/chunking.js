// Chunk planning and overlap-add stitching for long-song browser processing.
//
// The separation DSP keeps a full-song spectrogram in memory, which is what
// makes a multi-minute song exceed practical browser memory. Processing fixed
// length chunks bounds the spectrogram to one chunk. Chunks overlap so that the
// stitched waveform is seamless: the crossfade is kept inside the region where
// both neighbouring chunks have valid STFT context (one n_fft of margin), and
// the complementary weights sum to one.

/**
 * Split `nSamples` into overlapping ranges. The last range is pinned to the end
 * of the signal, so its overlap with the previous range can be larger than the
 * requested overlap.
 *
 * @param {number} nSamples
 * @param {{chunkSamples:number, overlapSamples:number}} options
 * @returns {Array<{start:number, end:number}>}
 */
export function planChunks(nSamples, { chunkSamples, overlapSamples }) {
  if (!Number.isInteger(nSamples) || nSamples < 0) {
    throw new Error(`nSamples must be a non-negative integer, got ${nSamples}`);
  }
  if (!(chunkSamples > 0)) throw new Error("chunkSamples must be positive");
  if (!(overlapSamples >= 0) || overlapSamples >= chunkSamples) {
    throw new Error("overlapSamples must be in [0, chunkSamples)");
  }
  if (nSamples === 0) return [];
  const step = chunkSamples - overlapSamples;
  const ranges = [];
  for (let start = 0; ; start += step) {
    const end = Math.min(nSamples, start + chunkSamples);
    ranges.push({ start, end });
    if (end >= nSamples) break;
  }
  return ranges;
}

/**
 * Per-sample crossfade weights for a list of overlapping ranges.
 *
 * At each seam the outgoing chunk fades out over
 * `[next.start + fadePad, end - fadePad]` while the incoming chunk fades in over
 * the same interval. Outside that interval the fully valid chunk keeps weight
 * one, so weights sum to one everywhere (the caller divides by the sum anyway).
 *
 * @param {Array<{start:number, end:number}>} ranges
 * @param {number} nSamples
 * @param {{fadePad?:number}} [options] fadePad is the STFT half-window margin
 * @returns {Float64Array[]} one weight array per range
 */
export function seamWeights(ranges, nSamples, { fadePad = 0 } = {}) {
  const ramp = (value, from, to) => {
    if (to <= from) return 1;
    return Math.min(1, Math.max(0, (value - from) / (to - from)));
  };

  return ranges.map((range, index) => {
    const length = range.end - range.start;
    const weights = new Float64Array(length);

    const previous = ranges[index - 1];
    const next = ranges[index + 1];
    const fadeIn = index > 0
      ? [range.start + fadePad, previous.end - fadePad, range.start, previous.end]
      : null;
    const fadeOut = index < ranges.length - 1
      ? [next.start + fadePad, range.end - fadePad, next.start, range.end]
      : null;

    for (let p = range.start; p < range.end; p++) {
      let weight = 1;
      if (fadeIn) {
        const [a, b, fallbackA, fallbackB] = fadeIn;
        weight *= b > a ? ramp(p, a, b) : ramp(p, fallbackA, fallbackB);
      }
      if (fadeOut) {
        const [a, b, fallbackA, fallbackB] = fadeOut;
        weight *= b > a ? 1 - ramp(p, a, b) : 1 - ramp(p, fallbackA, fallbackB);
      }
      weights[p - range.start] = weight;
    }
    return weights;
  });
}

/**
 * Incremental overlap-add accumulator.
 *
 * The seam weights depend only on the chunk plan, so they are computed once up
 * front. `add` folds one chunk into the output and keeps no reference to it, so
 * the caller can release each chunk's samples immediately after stitching
 * instead of retaining the whole chunks array (and the duplicate full-size
 * output that bulk overlap-add would need).
 *
 * `onAllocate`/`onRelease` are optional measurement hooks: every buffer this
 * accumulator really allocates is reported once (and the temporary ones are
 * released when they stop being live), so an allocation ledger observes this
 * code instead of being told what to expect.
 *
 * @param {{ranges:Array<{start:number,end:number}>, nSamples:number, channels:number, fadePad?:number,
 *   onAllocate?:(entry:{label:string,bytes:number|null})=>any,
 *   onRelease?:(id:any)=>void}} options
 */
export function createOverlapAccumulator({
  ranges,
  nSamples,
  channels,
  fadePad = 0,
  onAllocate,
  onRelease,
}) {
  const weights = seamWeights(ranges, nSamples, { fadePad });
  const samples = new Float64Array(channels * nSamples);
  const norm = new Float64Array(nSamples);
  const allocations = {
    weights: onAllocate?.({
      label: "seam-weights",
      bytes: weights.reduce((total, entry) => total + entry.byteLength, 0),
    }),
    output: onAllocate?.({ label: "overlap-output", bytes: samples.byteLength }),
    norm: onAllocate?.({ label: "overlap-norm", bytes: norm.byteLength }),
  };
  let index = 0;
  let finished = false;

  return {
    /** Fold in the next chunk, in plan order. */
    add({ start, end, samples: chunk }) {
      const range = ranges[index];
      if (!range || range.start !== start || range.end !== end) {
        throw new Error(
          `chunk ${index} is [${start}, ${end}), expected [${range?.start}, ${range?.end})`,
        );
      }
      const length = end - start;
      if (chunk.length !== channels * length) {
        throw new Error(
          `chunk ${index} returned ${chunk.length} samples, expected ${channels * length}`,
        );
      }
      const weight = weights[index];
      for (let c = 0; c < channels; c++) {
        const source = c * length;
        const destination = c * nSamples + start;
        for (let i = 0; i < length; i++) {
          samples[destination + i] += weight[i] * chunk[source + i];
        }
      }
      for (let i = 0; i < length; i++) norm[start + i] += weight[i];
      index++;
    },
    /** Normalise the accumulated output in place and return it. */
    finish() {
      if (index !== ranges.length) {
        throw new Error(`only ${index} of ${ranges.length} chunks were added`);
      }
      for (let c = 0; c < channels; c++) {
        const offset = c * nSamples;
        for (let i = 0; i < nSamples; i++) {
          if (norm[i] > 0) samples[offset + i] /= norm[i];
        }
      }
      if (!finished) {
        // The output is handed to the caller, which owns it from here; the
        // weights and normalisation scratch are no longer live.
        if (allocations.norm !== undefined) onRelease?.(allocations.norm);
        if (allocations.weights !== undefined) onRelease?.(allocations.weights);
        finished = true;
      }
      return samples;
    },
    /** Number of chunks folded in so far. */
    get count() {
      return index;
    },
  };
}

/**
 * Overlap-add channel-major chunk outputs into one channel-major waveform.
 *
 * @param {{chunks:Array<{start:number,end:number,samples:Float64Array}>, nSamples:number, channels:number, fadePad?:number}} options
 * @returns {Float64Array} [channels, nSamples]
 */
export function overlapAdd({ chunks, nSamples, channels, fadePad = 0 }) {
  if (chunks.length === 0) return new Float64Array(channels * nSamples);
  const accumulator = createOverlapAccumulator({
    ranges: chunks.map(({ start, end }) => ({ start, end })),
    nSamples,
    channels,
    fadePad,
  });
  for (const chunk of chunks) accumulator.add(chunk);
  return accumulator.finish();
}

/**
 * Process a signal in overlapping chunks and stitch the results.
 *
 * @param {object} options
 * @param {number} options.nSamples
 * @param {number} options.channels
 * @param {number} options.chunkSamples
 * @param {number} options.overlapSamples
 * @param {number} [options.fadePad]
 * @param {(start:number,end:number)=>Promise<Float64Array>} options.processChunk
 *        returns channel-major [channels, end-start]
 * @param {(done:number,total:number)=>void} [options.onProgress]
 * @param {(entry:{label:string,bytes:number|null})=>any} [options.onAllocate]
 *        measurement hook for every buffer this function allocates or receives
 * @param {(id:any)=>void} [options.onRelease] pairs with `onAllocate`
 * @returns {Promise<{samples:Float64Array, ranges:Array<{start:number,end:number}>}>}
 */
export async function processChunked({
  nSamples,
  channels,
  chunkSamples,
  overlapSamples,
  fadePad = 0,
  processChunk,
  onProgress,
  onAllocate,
  onRelease,
}) {
  const ranges = planChunks(nSamples, { chunkSamples, overlapSamples });
  const accumulator = createOverlapAccumulator({
    ranges,
    nSamples,
    channels,
    fadePad,
    onAllocate,
    onRelease,
  });
  for (let index = 0; index < ranges.length; index++) {
    const { start, end } = ranges[index];
    // Only this chunk is resident: the accumulator keeps no reference after
    // add, so `samples` becomes collectable on the next iteration.
    const samples = await processChunk(start, end);
    const chunkId = onAllocate?.({
      label: "chunk",
      bytes: Number.isFinite(samples?.byteLength) ? samples.byteLength : null,
    });
    accumulator.add({ start, end, samples });
    if (chunkId !== undefined) onRelease?.(chunkId);
    onProgress?.(index + 1, ranges.length);
  }
  return { samples: accumulator.finish(), ranges };
}
