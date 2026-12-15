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

  const view = new DataView(bytes.buffer);
  let offset = 44;
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < channels; c++) {
      const value = channelData[c][i];
      const clamped = value > 1 ? 1 : value < -1 ? -1 : value;
      // Asymmetric 16-bit range: -32768..32767.
      const int16 = Math.max(-32768, Math.min(32767, Math.round(clamped * 32767)));
      view.setInt16(offset, int16, true);
      offset += 2;
    }
  }
  return bytes;
}
