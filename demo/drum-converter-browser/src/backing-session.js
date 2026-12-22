// Backing session: connect the song-package codec to the audition view.
//
// A backing is useful even when chart inference is unavailable. This module
// owns the DOM-free half of that path:
//
//   - decode a RIFF/WAVE backing to channel-major Float32;
//   - describe its exact sample clock (first/last markers, silence, duration);
//   - open a `.rudimentsong` package or a plain backing WAV without models or
//     network access;
//   - build a package from a finished run, keeping the audio usable when the
//     optional chart or the package export fails;
//   - replace the current backing transactionally and release the previous
//     audio resources only after a successful replacement.
//
// Everything stays local: this module only reads and writes bytes.

import { readSongPackage, writeSongPackage } from "./song-package.js";

const WAV_PCM = 1;
const WAV_FLOAT = 3;
const WAV_EXTENSIBLE = 0xfffe;

function asBytes(value, label) {
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  if (ArrayBuffer.isView(value)) return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
  throw new TypeError(`${label} must be a Uint8Array, ArrayBuffer or typed array`);
}

function ascii(bytes, offset, length) {
  let text = "";
  for (let i = 0; i < length; i++) text += String.fromCharCode(bytes[offset + i]);
  return text;
}

/**
 * Decode a RIFF/WAVE backing into channel-major Float32 samples.
 *
 * Supports PCM 8/16/24/32-bit and IEEE float 32/64-bit, including the
 * WAVE_FORMAT_EXTENSIBLE wrapper. Sample values are normalised to [-1, 1] for
 * integer formats and passed through for float formats. The sample count is
 * derived from the data chunk and block alignment, so it is the exact frame
 * count of the file, not a rounded duration.
 *
 * @param {Uint8Array|ArrayBuffer|ArrayBufferView} input
 * @returns {{samples:Float32Array, channels:number, nSamples:number,
 *   sampleRate:number, bitsPerSample:number, audioFormat:number}}
 */
export function decodeBackingWav(input) {
  const bytes = asBytes(input, "backing WAV");
  if (bytes.length < 12 || ascii(bytes, 0, 4) !== "RIFF" || ascii(bytes, 8, 4) !== "WAVE") {
    throw new Error("backing is not a RIFF/WAVE file");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const riffSize = view.getUint32(4, true);
  if (riffSize + 8 > bytes.length) throw new Error("backing RIFF size exceeds the file");

  let format = null;
  let data = null;
  let offset = 12;
  while (offset + 8 <= bytes.length) {
    const id = ascii(bytes, offset, 4);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (body + size > bytes.length) throw new Error(`backing chunk ${id} exceeds the file`);
    if (id === "fmt " && size >= 16) {
      format = {
        audioFormat: view.getUint16(body, true),
        channels: view.getUint16(body + 2, true),
        sampleRate: view.getUint32(body + 4, true),
        blockAlign: view.getUint16(body + 12, true),
        bitsPerSample: view.getUint16(body + 14, true),
      };
      if (format.audioFormat === WAV_EXTENSIBLE && size >= 40) {
        // The real format is the first two bytes of the SubFormat GUID.
        format.audioFormat = view.getUint16(body + 24, true);
      }
    } else if (id === "data") {
      data = { offset: body, size };
    }
    offset = body + size + (size & 1);
  }
  if (!format || !data) throw new Error("backing needs both a fmt and a data chunk");

  const { audioFormat, channels, sampleRate, blockAlign, bitsPerSample } = format;
  if (!Number.isInteger(channels) || channels < 1 || channels > 8) {
    throw new Error("backing channel count must be 1..8");
  }
  if (!Number.isInteger(sampleRate) || sampleRate < 1) throw new Error("backing sample rate is invalid");
  if (!Number.isInteger(blockAlign) || blockAlign < channels) {
    throw new Error("backing block alignment is invalid");
  }
  if (data.size % blockAlign !== 0) throw new Error("backing data is not a whole number of frames");

  const bytesPerSample = blockAlign / channels;
  const nSamples = data.size / blockAlign;
  const samples = new Float32Array(channels * nSamples);
  const read = sampleReader(audioFormat, bitsPerSample, bytesPerSample, view, data.offset);
  let cursor = data.offset;
  for (let i = 0; i < nSamples; i++) {
    for (let channel = 0; channel < channels; channel++) {
      samples[channel * nSamples + i] = read(cursor);
      cursor += bytesPerSample;
    }
  }
  return { samples, channels, nSamples, sampleRate, bitsPerSample, audioFormat };
}

function sampleReader(audioFormat, bitsPerSample, bytesPerSample, view, start) {
  if (audioFormat === WAV_FLOAT) {
    if (bitsPerSample === 32 && bytesPerSample === 4) {
      return (offset) => view.getFloat32(offset, true);
    }
    if (bitsPerSample === 64 && bytesPerSample === 8) {
      return (offset) => view.getFloat64(offset, true);
    }
    throw new Error(`unsupported float backing depth ${bitsPerSample}`);
  }
  if (audioFormat !== WAV_PCM) throw new Error(`unsupported backing format ${audioFormat}`);
  switch (bitsPerSample) {
    case 8:
      return (offset) => (view.getUint8(offset) - 128) / 128;
    case 16:
      return (offset) => view.getInt16(offset, true) / 32768;
    case 24:
      return (offset) => {
        const value =
          view.getUint8(offset) | (view.getUint8(offset + 1) << 8) | (view.getInt8(offset + 2) << 16);
        return value / 8388608;
      };
    case 32:
      return (offset) => view.getInt32(offset, true) / 2147483648;
    default:
      throw new Error(`unsupported PCM backing depth ${bitsPerSample}`);
  }
}

/**
 * Exact sample-clock facts for a decoded backing.
 *
 * `firstSample`/`lastSample` are the inclusive timeline markers (0 and n-1),
 * and `endSample` is the exclusive end used by the transport. Times are in
 * seconds on the file's own sample rate.
 */
export function backingTimeline({ nSamples, sampleRate }) {
  if (!Number.isInteger(nSamples) || nSamples < 0) throw new RangeError("nSamples must be a non-negative integer");
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) throw new RangeError("sampleRate must be positive");
  const lastSample = nSamples > 0 ? nSamples - 1 : 0;
  return {
    sampleRate,
    nSamples,
    duration: nSamples / sampleRate,
    firstSample: 0,
    lastSample,
    endSample: nSamples,
    firstTime: 0,
    lastTime: lastSample / sampleRate,
    endTime: nSamples / sampleRate,
  };
}

/**
 * First and last non-silent markers across all channels.
 *
 * A sample is a marker when any channel exceeds `threshold` in absolute value.
 * An all-silent backing reports -1 for both audible markers while still
 * exposing its timeline length.
 */
export function backingMarkers(samples, channels, nSamples, { threshold = 0 } = {}) {
  if (!samples || samples.length !== channels * nSamples) {
    throw new RangeError("samples length must equal channels * nSamples");
  }
  let first = -1;
  let last = -1;
  let peak = 0;
  for (let i = 0; i < nSamples; i++) {
    let value = 0;
    for (let channel = 0; channel < channels; channel++) {
      value = Math.max(value, Math.abs(samples[channel * nSamples + i]));
    }
    peak = Math.max(peak, value);
    if (value > threshold) {
      if (first < 0) first = i;
      last = i;
    }
  }
  return {
    firstAudibleSample: first,
    lastAudibleSample: last,
    leadingSilentSamples: first < 0 ? nSamples : first,
    trailingSilentSamples: last < 0 ? nSamples : nSamples - 1 - last,
    peak,
  };
}

/**
 * Audition data for a backing with no chart: the backing is both the backing
 * and the original, so the drum level has nothing to add and 0 %..100 % all
 * play the same finished audio.
 */
export function backingAuditionData(entry) {
  if (!entry?.samples) throw new TypeError("a decoded backing entry is required");
  const length = entry.channels * entry.nSamples;
  return {
    backing: entry.samples,
    drums: new Float32Array(length),
    original: entry.samples.slice(),
    channels: entry.channels,
    nSamples: entry.nSamples,
    sampleRate: entry.sampleRate,
  };
}

function emptyChart() {
  return { available: false, drumsMidi: null, events: [], tempo: [], edits: [] };
}

function packageChart(pkg) {
  return {
    available: Boolean(pkg.drumsMidi) || pkg.events.length > 0,
    drumsMidi: pkg.drumsMidi,
    events: pkg.events,
    tempo: pkg.tempo,
    edits: pkg.edits,
  };
}

function entryFromDecoded({
  kind,
  label,
  decoded,
  backingWav,
  manifest = null,
  chart = emptyChart(),
  packageBytes = null,
  exportError = null,
  warnings = [],
}) {
  return {
    kind,
    label,
    samples: decoded.samples,
    channels: decoded.channels,
    nSamples: decoded.nSamples,
    sampleRate: decoded.sampleRate,
    backingWav,
    timeline: backingTimeline(decoded),
    markers: backingMarkers(decoded.samples, decoded.channels, decoded.nSamples),
    manifest,
    chart,
    packageBytes,
    exportError,
    warnings,
  };
}

/**
 * Create the current-backing holder.
 *
 * Replacements are transactional: a package or WAV is fully validated and
 * decoded before the current backing changes, so an invalid package leaves the
 * previous audio playable. `onRelease(previous)` runs exactly once per replaced
 * backing, which is where the page revokes object URLs and drops buffers.
 *
 * The codec, decoder and release hook are injectable so the failure paths
 * (interrupted export, invalid package, unavailable chart) are tested without
 * a browser.
 *
 * @param {object} [options]
 * @param {Function} [options.decode]
 * @param {Function} [options.readPackage]
 * @param {Function} [options.writePackage]
 * @param {(previous:object) => void} [options.onRelease]
 */
export function createBackingSession({
  decode = decodeBackingWav,
  readPackage = readSongPackage,
  writePackage = writeSongPackage,
  onRelease = () => {},
} = {}) {
  let current = null;

  function replace(next) {
    const previous = current;
    current = next;
    if (previous) onRelease(previous);
    return next;
  }

  function openDecoded({ kind, label, decoded, backingWav, manifest, chart, packageBytes, exportError, warnings }) {
    if (
      manifest &&
      (decoded.sampleRate !== manifest.audio.sampleRate ||
        decoded.channels !== manifest.audio.channels ||
        decoded.nSamples !== manifest.audio.sampleCount)
    ) {
      throw new Error(
        "decoded backing disagrees with the package manifest " +
          `(${decoded.channels}ch/${decoded.sampleRate}Hz/${decoded.nSamples} samples)`,
      );
    }
    return replace(
      entryFromDecoded({
        kind,
        label,
        decoded,
        backingWav,
        manifest,
        chart,
        packageBytes,
        exportError,
        warnings,
      }),
    );
  }

  return {
    get current() {
      return current;
    },
    get hasBacking() {
      return Boolean(current);
    },
    get hasChart() {
      return Boolean(current?.chart?.available);
    },

    /** Open a validated `.rudimentsong` package without models or network. */
    openPackage(bytes, options) {
      const pkg = readPackage(asBytes(bytes, "package"), options);
      const decoded = decode(pkg.backingWav);
      const chart = packageChart(pkg);
      return openDecoded({
        kind: "package",
        label: chart.available ? "Song package (with chart)" : "Song package (backing only)",
        decoded,
        backingWav: pkg.backingWav,
        manifest: pkg.manifest,
        chart,
        packageBytes: asBytes(bytes, "package"),
      });
    },

    /**
     * Import a user-supplied local backing. This is the path when separation
     * cannot run; the label never claims a chart exists.
     */
    openBackingWav(bytes, { label = "Imported backing WAV (no drum chart)" } = {}) {
      const backingWav = asBytes(bytes, "backing WAV");
      const decoded = decode(backingWav);
      return openDecoded({ kind: "backing-wav", label, decoded, backingWav });
    },

    /**
     * Build a package from a finished run. The audio is decoded and becomes
     * current even when the optional chart is absent or the package writer
     * fails; `exportError`/`warnings` record that without hiding the audio.
     */
    fromResult({
      backingWav,
      drumsMidi = null,
      events = null,
      tempo = null,
      edits = null,
      manifest = {},
      label = "Finished backing",
    } = {}) {
      const audio = asBytes(backingWav, "backing WAV");
      const decoded = decode(audio);
      const chart = {
        available: Boolean(drumsMidi) || Boolean(events?.length),
        drumsMidi: drumsMidi ?? null,
        events: events ?? [],
        tempo: tempo ?? [],
        edits: edits ?? [],
      };
      let packageBytes = null;
      let exportError = null;
      const warnings = [];
      try {
        packageBytes = writePackage({
          backingWav: audio,
          drumsMidi,
          events,
          tempo,
          edits,
          manifest,
        });
      } catch (error) {
        exportError = error;
        warnings.push(`package export failed: ${error?.message || error}`);
      }
      if (!chart.available) warnings.push("no drum chart was produced; the backing is still usable");
      return openDecoded({
        kind: "result",
        label,
        decoded,
        backingWav: audio,
        chart,
        packageBytes,
        exportError,
        warnings,
      });
    },

    /**
     * Attach or refresh the optional chart on the current backing without
     * touching its audio. Used when a later worker message carries MIDI after
     * the backing was already made playable. A failed export is recorded but
     * never removes the existing package or audio.
     */
    updateChart({
      drumsMidi = null,
      events = null,
      tempo = null,
      edits = null,
      manifest = {},
    } = {}) {
      if (!current) return null;
      const chart = {
        available: Boolean(drumsMidi) || Boolean(events?.length),
        drumsMidi: drumsMidi ?? null,
        events: events ?? [],
        tempo: tempo ?? [],
        edits: edits ?? [],
      };
      const warnings = current.warnings.filter(
        (warning) => !/no drum chart|package export failed/.test(warning),
      );
      let packageBytes = current.packageBytes;
      let exportError = null;
      try {
        packageBytes = writePackage({
          backingWav: current.backingWav,
          drumsMidi,
          events,
          tempo,
          edits,
          manifest,
        });
      } catch (error) {
        exportError = error;
        warnings.push(`package export failed: ${error?.message || error}`);
      }
      if (!chart.available) warnings.push("no drum chart was produced; the backing is still usable");
      current = { ...current, chart, packageBytes, exportError, warnings };
      return current;
    },

    /** Release the current backing. */
    clear() {
      if (!current) return;
      const previous = current;
      current = null;
      onRelease(previous);
    },
  };
}
