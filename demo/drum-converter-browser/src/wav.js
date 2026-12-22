// Dependency-free WAV encoder (RIFF/WAVE, 16-bit PCM, interleaved).
//
// The drumless stem is exported with this writer; test/wav.test.mjs parses the
// header independently.

export const BITS_PER_SAMPLE = 16;

function writeAscii(bytes, offset, text) {
  for (let i = 0; i < text.length; i++) bytes[offset + i] = text.charCodeAt(i);
}

function writeUint32(bytes, offset, value) {
  bytes[offset] = value & 0xff;
  bytes[offset + 1] = (value >>> 8) & 0xff;
  bytes[offset + 2] = (value >>> 16) & 0xff;
  bytes[offset + 3] = (value >>> 24) & 0xff;
}

function writeUint16(bytes, offset, value) {
  bytes[offset] = value & 0xff;
  bytes[offset + 1] = (value >>> 8) & 0xff;
}

function writeHeader(bytes, channels, sampleRate, dataBytes) {
  const blockAlign = channels * (BITS_PER_SAMPLE / 8);
  writeAscii(bytes, 0, "RIFF");
  writeUint32(bytes, 4, 36 + dataBytes);
  writeAscii(bytes, 8, "WAVE");
  writeAscii(bytes, 12, "fmt ");
  writeUint32(bytes, 16, 16);
  writeUint16(bytes, 20, 1); // PCM
  writeUint16(bytes, 22, channels);
  writeUint32(bytes, 24, sampleRate);
  writeUint32(bytes, 28, sampleRate * blockAlign);
  writeUint16(bytes, 32, blockAlign);
  writeUint16(bytes, 34, BITS_PER_SAMPLE);
  writeAscii(bytes, 36, "data");
  writeUint32(bytes, 40, dataBytes);
}

function toInt16(value) {
  const clamped = value > 1 ? 1 : value < -1 ? -1 : value;
  // Asymmetric 16-bit range: -32768..32767.
  return Math.max(-32768, Math.min(32767, Math.round(clamped * 32767)));
}

/**
 * Encode channel arrays as an interleaved 16-bit PCM WAV.
 * @param {ArrayLike<number>[]} channelData one array per channel, equal length
 * @param {number} sampleRate
 * @returns {Uint8Array}
 */
export function encodeWav(channelData, sampleRate) {
  const channels = channelData.length;
  if (channels < 1) throw new Error("at least one channel is required");
  const frames = channelData[0].length;
  for (const channel of channelData) {
    if (channel.length !== frames) throw new Error("all channels must have the same length");
  }
  const blockAlign = channels * (BITS_PER_SAMPLE / 8);
  const dataBytes = frames * blockAlign;
  const bytes = new Uint8Array(44 + dataBytes);
  writeHeader(bytes, channels, sampleRate, dataBytes);

  const view = new DataView(bytes.buffer);
  let offset = 44;
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < channels; c++) {
      view.setInt16(offset, toInt16(channelData[c][i]), true);
      offset += 2;
    }
  }
  return bytes;
}

/**
 * Encode channel-major samples (the DSP pipeline's layout) directly into one
 * WAV allocation, one block of frames at a time.
 *
 * Unlike `encodeWav`, this never materialises per-channel or interleaved
 * intermediate arrays: the only allocation is the final byte buffer, so the
 * peak is the output itself. `subtract` is read sample-for-sample while
 * writing (mixture - stem), so a drumless export does not need a full-length
 * difference buffer either.
 *
 * @param {object} options
 * @param {Float64Array|Float32Array} options.samples channel-major [channels, nSamples]
 * @param {number} options.channels
 * @param {number} options.nSamples
 * @param {number} options.sampleRate
 * @param {ArrayLike<number>|null} [options.subtract] same shape as samples
 * @param {number} [options.blockFrames] frames written per inner loop
 * @param {(entry:{label:string,bytes:number})=>void} [options.onAllocate]
 *        deterministic allocation hook: fired once for the output buffer
 * @returns {Uint8Array}
 */
export function encodeWavChannelMajor({
  samples,
  channels,
  nSamples,
  sampleRate,
  subtract = null,
  blockFrames = 4096,
  onAllocate,
}) {
  if (!Number.isInteger(channels) || channels < 1) {
    throw new Error("channels must be a positive integer");
  }
  if (!Number.isInteger(nSamples) || nSamples < 0) {
    throw new Error("nSamples must be a non-negative integer");
  }
  if (!Number.isInteger(blockFrames) || blockFrames < 1) {
    throw new Error("blockFrames must be a positive integer");
  }
  if (samples.length !== channels * nSamples) {
    throw new Error("samples must be channel-major [channels, nSamples]");
  }
  if (subtract && subtract.length !== samples.length) {
    throw new Error("subtract must have the same channel-major shape as samples");
  }

  const blockAlign = channels * (BITS_PER_SAMPLE / 8);
  const dataBytes = nSamples * blockAlign;
  const bytes = new Uint8Array(44 + dataBytes);
  writeHeader(bytes, channels, sampleRate, dataBytes);
  onAllocate?.({ label: "wav-output", bytes: bytes.byteLength });

  const view = new DataView(bytes.buffer);
  let offset = 44;
  for (let start = 0; start < nSamples; start += blockFrames) {
    const end = Math.min(nSamples, start + blockFrames);
    for (let i = start; i < end; i++) {
      for (let c = 0; c < channels; c++) {
        const index = c * nSamples + i;
        const value = subtract ? samples[index] - subtract[index] : samples[index];
        view.setInt16(offset, toInt16(value), true);
        offset += 2;
      }
    }
  }
  return bytes;
}
