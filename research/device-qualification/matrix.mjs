// Deterministic workload inputs for the DC13 device-qualification contract.
//
// The full matrix is 30/180/300 s at 44.1 and 48 kHz as WAV and MP3. Inputs are
// generated into a caller-supplied scratch directory (never committed): mono
// 16-bit PCM WAV, and structurally valid silent MPEG-1 Layer III frames for the
// MP3 container path. The MP3 bytes exercise container sniffing and size
// accounting; whether a particular decoder accepts them is not claimed here.
//
// Nothing in this module talks to a network or needs a browser.

import { createHash } from "node:crypto";
import { closeSync, openSync, writeSync, mkdirSync, rmSync, statSync } from "node:fs";
import { dirname, join } from "node:path";

export const DURATIONS_SECONDS = Object.freeze([30, 180, 300]);
export const SAMPLE_RATES = Object.freeze([44100, 48000]);
export const INPUT_FORMATS = Object.freeze(["wav", "mp3"]);

/**
 * Run shapes the acceptance record asks for. Each mode changes the worker
 * report (repeats, cancel/retry, storage rejection, restart), not the audio.
 */
export const RUN_MODES = Object.freeze([
  "cold",
  "warm",
  "repeated-warm",
  "back-to-back",
  "cancel-retry",
  "low-storage",
  "interruption-restart",
]);

export function buildInputMatrix({
  durations = DURATIONS_SECONDS,
  sampleRates = SAMPLE_RATES,
  formats = INPUT_FORMATS,
} = {}) {
  const inputs = [];
  for (const durationSeconds of durations) {
    for (const sampleRate of sampleRates) {
      for (const format of formats) {
        inputs.push({
          id: `${durationSeconds}s-${sampleRate}hz-${format}`,
          durationSeconds,
          sampleRate,
          format,
          channels: 1,
        });
      }
    }
  }
  return inputs;
}

export function buildWorkloadMatrix(options = {}) {
  const modes = options.modes ?? RUN_MODES;
  const runs = [];
  for (const input of buildInputMatrix(options)) {
    for (const mode of modes) {
      runs.push({ id: `${input.id}-${mode}`, mode, input });
    }
  }
  return runs;
}

const WAV_HEADER_BYTES = 44;
const MP3_BITRATE = 128_000;

function writeAscii(bytes, offset, text) {
  for (let index = 0; index < text.length; index++) {
    bytes[offset + index] = text.charCodeAt(index);
  }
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

/** A deterministic, bounded signal: no randomness and no stored payload. */
function sampleAt(frame, sampleRate) {
  const t = frame / sampleRate;
  const value =
    0.25 * Math.sin(2 * Math.PI * 220 * t) +
    0.1 * Math.sin(2 * Math.PI * 440 * t + 0.5) +
    0.05 * Math.sin(2 * Math.PI * 880 * t + 1.25);
  return Math.max(-32768, Math.min(32767, Math.round(value * 32767)));
}

/**
 * Write one deterministic input and return its measured size and digest.
 * The file is streamed in blocks, so a 300 s input is not held in memory.
 */
export function writeInputFixture({
  path,
  durationSeconds,
  sampleRate,
  format,
  channels = 1,
  blockFrames = 8192,
}) {
  mkdirSync(dirname(path), { recursive: true });
  const hash = createHash("sha256");
  const fd = openSync(path, "w");
  const nSamples = Math.round(durationSeconds * sampleRate);
  let bytesWritten = 0;
  const write = (bytes) => {
    writeSync(fd, bytes);
    hash.update(bytes);
    bytesWritten += bytes.length;
  };
  try {
    if (format === "wav") {
      const blockAlign = channels * 2;
      const dataBytes = nSamples * blockAlign;
      const header = new Uint8Array(WAV_HEADER_BYTES);
      writeAscii(header, 0, "RIFF");
      writeUint32(header, 4, 36 + dataBytes);
      writeAscii(header, 8, "WAVE");
      writeAscii(header, 12, "fmt ");
      writeUint32(header, 16, 16);
      writeUint16(header, 20, 1); // PCM
      writeUint16(header, 22, channels);
      writeUint32(header, 24, sampleRate);
      writeUint32(header, 28, sampleRate * blockAlign);
      writeUint16(header, 32, blockAlign);
      writeUint16(header, 34, 16);
      writeAscii(header, 36, "data");
      writeUint32(header, 40, dataBytes);
      write(header);

      const block = new Uint8Array(blockFrames * blockAlign);
      const view = new DataView(block.buffer);
      for (let start = 0; start < nSamples; start += blockFrames) {
        const frames = Math.min(blockFrames, nSamples - start);
        let offset = 0;
        for (let frame = 0; frame < frames; frame++) {
          const sample = sampleAt(start + frame, sampleRate);
          for (let channel = 0; channel < channels; channel++) {
            view.setInt16(offset, sample, true);
            offset += 2;
          }
        }
        write(block.subarray(0, frames * blockAlign));
      }
    } else if (format === "mp3") {
      // MPEG-1 Layer III, 128 kbps, mono, no CRC. Frame length is
      // floor(144 * bitrate / sampleRate) for MPEG-1 Layer III.
      const sampleRateIndex = sampleRate === 44100 ? 0 : sampleRate === 48000 ? 1 : null;
      if (sampleRateIndex === null) {
        throw new RangeError(`MP3 fixture supports 44100 or 48000 Hz, got ${sampleRate}`);
      }
      const frameBytes = Math.floor((144 * MP3_BITRATE) / sampleRate);
      const frames = Math.ceil((nSamples / 1152));
      const header = new Uint8Array(4);
      header[0] = 0xff;
      header[1] = 0xfb; // MPEG-1, Layer III, no CRC
      header[2] = (9 << 4) | (sampleRateIndex << 2); // 128 kbps, no padding
      header[3] = 0xc0; // mono
      const body = new Uint8Array(frameBytes - 4);
      for (let frame = 0; frame < frames; frame++) {
        write(header);
        write(body);
      }
    } else {
      throw new RangeError(`unsupported input format ${JSON.stringify(format)}`);
    }
  } finally {
    closeSync(fd);
  }
  return {
    path,
    format,
    durationSeconds,
    sampleRate,
    channels,
    bytes: bytesWritten,
    sha256: hash.digest("hex"),
    frames: nSamples,
  };
}

/** Generate every input of a matrix into `outDir` and return descriptors. */
export function generateInputs({ outDir, inputs = buildInputMatrix() } = {}) {
  if (!outDir) throw new RangeError("outDir is required");
  mkdirSync(outDir, { recursive: true });
  return inputs.map((input) => {
    const path = join(outDir, `${input.id}.${input.format}`);
    const written = writeInputFixture({ ...input, path });
    return { ...input, ...written, id: input.id, generated: true };
  });
}

export function removeInputs(inputs) {
  for (const input of inputs) {
    try {
      rmSync(input.path, { force: true });
    } catch {
      // Best effort: scratch cleanup must not hide a result.
    }
  }
}

export function inputBytes(input) {
  try {
    return statSync(input.path).size;
  } catch {
    return null;
  }
}
