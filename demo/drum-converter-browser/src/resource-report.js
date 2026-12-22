// Resource measurement, size estimation and safe rejection.
//
// Everything here is DOM-free and byte-oriented so it can be unit tested
// without a browser:
//
//   - read reliable size metadata (WAV header) before allocating samples;
//   - estimate decoded/working/output bytes and compare them with the
//     storage the browser reports;
//   - record stage timings and counters, keeping "not observable" (null)
//     distinct from a measured zero;
//   - redact a report so it never carries audio, a filename or a personal path.
//
// Nothing in this module reads a file or contacts the network. The page passes
// bytes and numbers in, and gets plain data back.

export const UNOBSERVABLE = null;

const WAV_PCM = 1;
const WAV_FLOAT = 3;
const WAV_EXTENSIBLE = 0xfffe;

const DEFAULT_LIMITS = Object.freeze({
  maxInputBytes: 512 * 1024 * 1024,
  maxDurationSeconds: 30 * 60,
  maxDecodedBytes: 1024 * 1024 * 1024,
  maxOutputBytes: 512 * 1024 * 1024,
  minFreeStorageBytes: 64 * 1024 * 1024,
});

export const RESOURCE_LIMITS = DEFAULT_LIMITS;

/** A rejection that the page can show as an actionable message. */
export class ResourceError extends Error {
  constructor(message, { code = "resource", ...detail } = {}) {
    super(message);
    this.name = "ResourceError";
    this.code = code;
    Object.assign(this, detail);
  }
}

function asBytes(value, label = "input") {
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  if (ArrayBuffer.isView(value)) {
    return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
  }
  throw new TypeError(`${label} must be a Uint8Array, ArrayBuffer or typed array`);
}

function ascii(bytes, offset, length) {
  let text = "";
  for (let i = 0; i < length; i++) text += String.fromCharCode(bytes[offset + i]);
  return text;
}

/**
 * Keep a measured counter, including a real zero, and report anything that was
 * not measured as `null`. This is what separates "0 bytes" from "unobservable":
 * a worker's JS heap is not visible from the page, but its WASM memory may be.
 */
export function observableCounter(value) {
  if (value === null || value === undefined || value === "") return UNOBSERVABLE;
  const number = Number(value);
  if (!Number.isFinite(number) || number < 0) return UNOBSERVABLE;
  return number;
}

export function formatBytes(bytes) {
  const value = observableCounter(bytes);
  if (value === UNOBSERVABLE) return "not observable";
  const units = ["B", "KiB", "MiB", "GiB"];
  let size = value;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${unit === 0 ? size : size.toFixed(1)} ${units[unit]}`;
}

function requirePositive(value, label) {
  if (!Number.isFinite(value) || value <= 0) {
    throw new RangeError(`${label} must be a positive number, got ${JSON.stringify(value)}`);
  }
  return value;
}

/** Channel-major Float64 samples, the shape the DSP pipeline holds. */
export function estimateDecodedBytes({
  sampleRate,
  channels = 2,
  seconds,
  bytesPerSample = 8,
}) {
  requirePositive(sampleRate, "sampleRate");
  requirePositive(channels, "channels");
  requirePositive(seconds, "seconds");
  requirePositive(bytesPerSample, "bytesPerSample");
  return Math.ceil(sampleRate * seconds * channels * bytesPerSample);
}

/** 16-bit PCM WAV bytes for an exported drumless backing. */
export function estimateDrumlessWavBytes({
  nSamples,
  channels = 2,
  bitsPerSample = 16,
  headerBytes = 44,
}) {
  if (!Number.isInteger(nSamples) || nSamples < 0) {
    throw new RangeError(`nSamples must be a non-negative integer, got ${JSON.stringify(nSamples)}`);
  }
  requirePositive(channels, "channels");
  requirePositive(bitsPerSample, "bitsPerSample");
  return headerBytes + nSamples * channels * (bitsPerSample / 8);
}

/**
 * Rough peak working set: mixture, drums and drumless are all held as
 * channel-major Float64 for the whole song.
 */
export function estimatePeakWorkingBytes({ nSamples, channels = 2, copies = 3 }) {
  if (!Number.isInteger(nSamples) || nSamples < 0) {
    throw new RangeError(`nSamples must be a non-negative integer, got ${JSON.stringify(nSamples)}`);
  }
  requirePositive(channels, "channels");
  requirePositive(copies, "copies");
  return nSamples * channels * 8 * copies;
}

/** Identify a container from its magic bytes; never guesses from a filename. */
export function sniffAudioFormat(input) {
  const bytes = asBytes(input);
  if (bytes.length >= 12 && ascii(bytes, 0, 4) === "RIFF" && ascii(bytes, 8, 4) === "WAVE") {
    return "wav";
  }
  if (bytes.length >= 4 && ascii(bytes, 0, 4) === "fLaC") return "flac";
  if (bytes.length >= 4 && ascii(bytes, 0, 4) === "OggS") return "ogg";
  if (bytes.length >= 3 && ascii(bytes, 0, 3) === "ID3") return "mp3";
  if (bytes.length >= 2 && bytes[0] === 0xff && (bytes[1] & 0xe0) === 0xe0) return "mp3";
  if (bytes.length >= 12 && ascii(bytes, 4, 4) === "ftyp") return "m4a";
  return "unknown";
}

function readWavMetadata(bytes) {
  if (bytes.length < 12 || ascii(bytes, 0, 4) !== "RIFF" || ascii(bytes, 8, 4) !== "WAVE") {
    throw new ResourceError("The file is not a RIFF/WAVE file.", { code: "corrupt-header" });
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const riffSize = view.getUint32(4, true);
  if (riffSize + 8 > bytes.length) {
    throw new ResourceError(
      `The WAV header declares ${riffSize + 8} bytes but the file has ${bytes.length}.`,
      { code: "corrupt-header" },
    );
  }

  let format = null;
  let data = null;
  let offset = 12;
  while (offset + 8 <= bytes.length) {
    const id = ascii(bytes, offset, 4);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (body + size > bytes.length) {
      throw new ResourceError(`WAV chunk ${JSON.stringify(id)} exceeds the file.`, {
        code: "corrupt-header",
      });
    }
    if (id === "fmt " && size >= 16) {
      format = {
        audioFormat: view.getUint16(body, true),
        channels: view.getUint16(body + 2, true),
        sampleRate: view.getUint32(body + 4, true),
        blockAlign: view.getUint16(body + 12, true),
        bitsPerSample: view.getUint16(body + 14, true),
      };
      if (format.audioFormat === WAV_EXTENSIBLE && size >= 40) {
        format.audioFormat = view.getUint16(body + 24, true);
      }
    } else if (id === "data") {
      data = { offset: body, size };
    }
    offset = body + size + (size & 1);
  }

  if (!format) throw new ResourceError("The WAV file has no fmt chunk.", { code: "corrupt-header" });
  const { audioFormat, channels, sampleRate, blockAlign, bitsPerSample } = format;
  if (!Number.isInteger(channels) || channels < 1 || channels > 8) {
    throw new ResourceError(`WAV channel count ${channels} is outside 1..8.`, {
      code: "unsupported-codec",
    });
  }
  if (!Number.isInteger(sampleRate) || sampleRate < 1) {
    throw new ResourceError("WAV sample rate is invalid.", { code: "corrupt-header" });
  }
  if (!Number.isInteger(blockAlign) || blockAlign < channels || !bitsPerSample) {
    throw new ResourceError("WAV block alignment or bit depth is invalid.", {
      code: "corrupt-header",
    });
  }
  if (audioFormat !== WAV_PCM && audioFormat !== WAV_FLOAT) {
    throw new ResourceError(
      `WAV format ${audioFormat} is not supported (only PCM and IEEE float).`,
      { code: "unsupported-codec" },
    );
  }
  if (!data) throw new ResourceError("The WAV file has no data chunk.", { code: "unknown-duration" });

  const warnings = [];
  let nSamples = null;
  let durationSeconds = null;
  if (data.size === 0xffffffff) {
    warnings.push("WAV data size is unknown; the decoder determines the duration");
  } else if (data.size % blockAlign !== 0) {
    warnings.push("WAV data is not a whole number of frames; the decoder rounds");
    nSamples = Math.floor(data.size / blockAlign);
    durationSeconds = nSamples / sampleRate;
  } else {
    nSamples = data.size / blockAlign;
    durationSeconds = nSamples / sampleRate;
  }

  const pipelineChannels = Math.min(2, Math.max(1, channels));
  const decodedBytes =
    durationSeconds === null
      ? UNOBSERVABLE
      : durationSeconds === 0
        ? 0
        : estimateDecodedBytes({ sampleRate, channels: pipelineChannels, seconds: durationSeconds });
  const outputBytes =
    nSamples === null ? UNOBSERVABLE : estimateDrumlessWavBytes({ nSamples, channels: 2 });
  return {
    format: "wav",
    supported: true,
    inputBytes: bytes.length,
    sampleRate,
    channels,
    pipelineChannels,
    bitsPerSample,
    audioFormat,
    nSamples,
    durationSeconds,
    decodedBytes,
    outputBytes,
    peakWorkingBytes:
      nSamples === null
        ? UNOBSERVABLE
        : estimatePeakWorkingBytes({ nSamples, channels: pipelineChannels }),
    warnings,
  };
}

/**
 * Metadata from the file header, before samples are allocated.
 *
 * WAV gives an exact frame count. Compressed containers (MP3/FLAC/OGG/M4A) do
 * not expose a trustworthy duration here, so it is reported as unobservable
 * rather than guessed; decoding remains the authority.
 */
export function readAudioMetadata(input, { limits = DEFAULT_LIMITS } = {}) {
  const bytes = asBytes(input);
  const format = sniffAudioFormat(bytes);
  if (format === "wav") return readWavMetadata(bytes);
  const warnings = [];
  if (format === "unknown") {
    warnings.push("unrecognised audio container; decoding decides whether it is supported");
  } else {
    warnings.push(`${format} duration is unknown before decoding`);
  }
  return {
    format,
    supported: format !== "unknown",
    inputBytes: bytes.length,
    sampleRate: UNOBSERVABLE,
    channels: UNOBSERVABLE,
    pipelineChannels: UNOBSERVABLE,
    bitsPerSample: UNOBSERVABLE,
    audioFormat: UNOBSERVABLE,
    nSamples: UNOBSERVABLE,
    durationSeconds: UNOBSERVABLE,
    decodedBytes: UNOBSERVABLE,
    outputBytes: UNOBSERVABLE,
    peakWorkingBytes: UNOBSERVABLE,
    warnings,
    limits,
  };
}

/**
 * Compare a job with the storage the browser reports.
 *
 * A missing quota is unobservable (checked: false) and must not be treated as
 * zero. A measured zero is a real zero and rejects any non-zero requirement.
 */
export function checkStorage({ requiredBytes, quotaBytes, usageBytes = 0 } = {}) {
  const required = observableCounter(requiredBytes);
  if (required === UNOBSERVABLE) throw new RangeError("requiredBytes must be a non-negative number");
  const quota = observableCounter(quotaBytes);
  const usage = observableCounter(usageBytes) ?? 0;
  if (quota === UNOBSERVABLE) {
    return {
      checked: false,
      ok: true,
      requiredBytes: required,
      availableBytes: UNOBSERVABLE,
      quotaBytes: UNOBSERVABLE,
      usageBytes: usage,
      shortfallBytes: UNOBSERVABLE,
      message: "Storage quota is not observable in this browser; it is not assumed to be zero.",
    };
  }
  const availableBytes = Math.max(0, quota - usage);
  const ok = required <= availableBytes;
  return {
    checked: true,
    ok,
    requiredBytes: required,
    availableBytes,
    quotaBytes: quota,
    usageBytes: usage,
    shortfallBytes: ok ? 0 : required - availableBytes,
    message: ok
      ? `Needs ${formatBytes(required)} of ${formatBytes(availableBytes)} available.`
      : `Needs ${formatBytes(required)} but only ${formatBytes(availableBytes)} is available.`,
  };
}

/**
 * Decide whether a job may start. Rejections carry an actionable message and
 * the fallback the page can offer; warnings never block.
 */
export function assessResources({
  inputBytes = 0,
  metadata = null,
  storage = null,
  limits = DEFAULT_LIMITS,
} = {}) {
  const rejections = [];
  const warnings = [...(metadata?.warnings || [])];
  const reject = (code, message, fallback) =>
    rejections.push({ code, message, ...(fallback ? { fallback } : {}) });

  if (observableCounter(inputBytes) > limits.maxInputBytes) {
    reject(
      "huge-input",
      `The file is ${formatBytes(inputBytes)}; this browser build accepts at most ` +
        `${formatBytes(limits.maxInputBytes)}.`,
      "Choose a shorter excerpt or a smaller file.",
    );
  }
  if (metadata && metadata.supported === false) {
    reject(
      "unsupported-codec",
      "This audio container is not recognised. Convert it to WAV or MP3, or import a backing WAV.",
      "Import a WAV backing without a chart.",
    );
  }
  const duration = metadata?.durationSeconds;
  if (duration !== UNOBSERVABLE && duration !== undefined && duration > limits.maxDurationSeconds) {
    reject(
      "huge-input",
      `The audio is ${duration.toFixed(1)} s; this browser build accepts at most ` +
        `${limits.maxDurationSeconds} s.`,
      "Set an excerpt end below the limit, or import a shorter backing.",
    );
  }
  const decoded = metadata?.decodedBytes;
  if (decoded !== UNOBSERVABLE && decoded !== undefined && decoded > limits.maxDecodedBytes) {
    reject(
      "huge-input",
      `Decoding would need about ${formatBytes(decoded)}; the limit is ` +
        `${formatBytes(limits.maxDecodedBytes)}.`,
      "Choose a shorter excerpt before decoding.",
    );
  }
  const output = metadata?.outputBytes;
  if (output !== UNOBSERVABLE && output !== undefined && output > limits.maxOutputBytes) {
    reject(
      "huge-input",
      `The exported backing would be about ${formatBytes(output)}; the limit is ` +
        `${formatBytes(limits.maxOutputBytes)}.`,
      "Choose a shorter excerpt.",
    );
  }

  let storageCheck = null;
  const requiredStorage = Math.max(
    observableCounter(output) ?? 0,
    limits.minFreeStorageBytes,
  );
  if (storage) {
    storageCheck = checkStorage({
      requiredBytes: requiredStorage,
      quotaBytes: storage.quotaBytes,
      usageBytes: storage.usageBytes,
    });
    if (storageCheck.checked && !storageCheck.ok) {
      reject(
        "low-storage",
        `Not enough browser storage: ${storageCheck.message}`,
        "Free storage or open a saved backing package instead.",
      );
    } else if (!storageCheck.checked) {
      warnings.push(storageCheck.message);
    }
  }

  return {
    ok: rejections.length === 0,
    rejections,
    warnings,
    limits,
    estimates: {
      inputBytes: observableCounter(inputBytes),
      decodedBytes: observableCounter(decoded),
      outputBytes: observableCounter(output),
      peakWorkingBytes: observableCounter(metadata?.peakWorkingBytes),
      durationSeconds: observableCounter(duration),
    },
    storage: storageCheck,
  };
}

// ---------------------------------------------------------------------------
// Measurement recorder
// ---------------------------------------------------------------------------

const SAFE_LABEL = /^[a-z0-9][a-z0-9._:-]{0,63}$/i;
const UNSAFE_KEY = /(file|path|url|name|audio|sample|payload|raw|data|error|message|input|origin)/i;
const SAFE_KEYS = new Set([
  "inputBytes",
  "inputFormat",
  "modelBytes",
  "wasmBytes",
  "wasmHighWaterBytes",
  "jsHeapBytes",
  "gpuBytes",
  "outputBytes",
  "decodedBytes",
  "peakWorkingBytes",
  "bytes",
  "sampleRate",
  "channels",
  "nSamples",
  "frames",
  "chunks",
  "count",
]);

function safeLabel(value, fallback = "unlabelled") {
  const text = String(value ?? "");
  return SAFE_LABEL.test(text) ? text : fallback;
}

/**
 * Create a stage/counter recorder.
 *
 * `mark(name)` accumulates elapsed time since the previous mark, `sinceStart`
 * records absolute elapsed time, `count`/`set` keep numeric counters (a real 0
 * survives) and `model` records transfer/verify/create time per model.
 */
export function createResourceRecorder({
  now = () => globalThis.performance?.now?.() ?? Date.now(),
  clock = "worker",
} = {}) {
  const origin = now();
  let last = origin;
  const timings = {};
  const counters = {};
  const models = [];
  const notes = [];
  let memory = {
    wasmHighWaterBytes: UNOBSERVABLE,
    jsHeapBytes: UNOBSERVABLE,
    gpuBytes: UNOBSERVABLE,
    wasmMemoryCount: UNOBSERVABLE,
  };

  function elapsed() {
    return Math.max(0, now() - origin);
  }

  function mark(name) {
    const label = safeLabel(name);
    const at = now();
    const ms = Math.max(0, at - last);
    timings[label] = (timings[label] || 0) + ms;
    last = at;
    return ms;
  }

  function sinceStart(name) {
    const label = safeLabel(name);
    const ms = elapsed();
    timings[label] = ms;
    return ms;
  }

  /** Record an already-measured duration (for example a DSP phase). */
  function timing(name, ms) {
    const label = safeLabel(name);
    const value = observableCounter(ms);
    if (value === UNOBSERVABLE) {
      timings[label] = UNOBSERVABLE;
      return UNOBSERVABLE;
    }
    timings[label] = (observableCounter(timings[label]) ?? 0) + value;
    return timings[label];
  }

  function count(name, value) {
    const label = safeLabel(name);
    const number = observableCounter(value);
    if (number === UNOBSERVABLE) {
      counters[label] = UNOBSERVABLE;
      return UNOBSERVABLE;
    }
    counters[label] = (observableCounter(counters[label]) ?? 0) + number;
    return counters[label];
  }

  function set(name, value) {
    const label = safeLabel(name);
    counters[label] = observableCounter(value);
    return counters[label];
  }

  function model({ role, bytes, transferMs, verifyMs, createMs, cold = false, warm = false } = {}) {
    models.push({
      role: safeLabel(role, "model"),
      bytes: observableCounter(bytes),
      transferMs: observableCounter(transferMs),
      verifyMs: observableCounter(verifyMs),
      createMs: observableCounter(createMs),
      cold: Boolean(cold),
      warm: Boolean(warm),
    });
  }

  function note(name) {
    const label = safeLabel(name);
    if (!notes.includes(label)) notes.push(label);
  }

  function setMemory(next = {}) {
    memory = {
      wasmHighWaterBytes: observableCounter(next.wasmHighWaterBytes ?? next.wasmBytes),
      jsHeapBytes: observableCounter(next.jsHeapBytes),
      gpuBytes: observableCounter(next.gpuBytes),
      wasmMemoryCount: observableCounter(next.wasmMemoryCount),
    };
    return memory;
  }

  function unobservableFields() {
    const fields = [];
    for (const [name, value] of Object.entries(memory)) {
      if (value === UNOBSERVABLE) fields.push(name);
    }
    for (const entry of models) {
      if (entry.transferMs === UNOBSERVABLE) fields.push(`${entry.role}.transferMs`);
      if (entry.createMs === UNOBSERVABLE) fields.push(`${entry.role}.createMs`);
    }
    return fields;
  }

  function snapshot(extra = {}) {
    return redactReport({
      clock: safeLabel(clock),
      elapsedMs: elapsed(),
      timings: { ...timings },
      counters: { ...counters },
      models: models.map((entry) => ({ ...entry })),
      memory: { ...memory },
      notes: [...notes],
      unobservable: unobservableFields(),
      ...extra,
    });
  }

  return {
    mark,
    sinceStart,
    timing,
    count,
    set,
    model,
    note,
    setMemory,
    snapshot,
    get elapsedMs() {
      return elapsed();
    },
  };
}

// ---------------------------------------------------------------------------
// Redaction
// ---------------------------------------------------------------------------

/**
 * Keep only a short, safe token. Anything that looks like a path, URL, filename
 * or free-form message becomes [redacted].
 */
export function redactToken(value) {
  if (typeof value !== "string") return "[redacted]";
  if (!SAFE_LABEL.test(value)) return "[redacted]";
  if (/\.[a-z0-9]{2,5}$/i.test(value) && !/^\d+(\.\d+)?$/.test(value)) return "[redacted]";
  return value;
}

function redactValue(key, value) {
  if (value === null || typeof value === "boolean") return value;
  if (typeof value === "number") return Number.isFinite(value) ? value : UNOBSERVABLE;
  if (typeof value === "string") return redactToken(value);
  if (Array.isArray(value)) {
    return value
      .filter((item) => typeof item === "string" || typeof item === "number")
      .map((item) => (typeof item === "string" ? redactToken(item) : redactValue(key, item)));
  }
  if (value && typeof value === "object") {
    // Typed arrays (audio, model bytes) are never copied into a report.
    if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return "[redacted]";
    return redactReport(value);
  }
  return "[redacted]";
}

/**
 * Deep-copy a report, keeping only numeric/boolean/null facts and safe short
 * labels. Audio buffers, filenames, paths, URLs and error text are dropped or
 * replaced, so the result is safe to show or save locally.
 */
export function redactReport(report) {
  const out = {};
  if (!report || typeof report !== "object") return out;
  for (const [key, value] of Object.entries(report)) {
    const safeKey = String(key);
    if (!SAFE_KEYS.has(safeKey) && UNSAFE_KEY.test(safeKey)) continue;
    // Timings and counters are maps of measured numbers. Their leaf names are
    // stage/counter labels, not free text, so keep a measured zero here.
    if ((safeKey === "timings" || safeKey === "counters") && value && typeof value === "object") {
      const map = {};
      for (const [name, number] of Object.entries(value)) {
        if (SAFE_LABEL.test(name)) map[name] = observableCounter(number);
      }
      out[safeKey] = map;
      continue;
    }
    // Model measurements are structured numbers plus a role label.
    if (safeKey === "models" && Array.isArray(value)) {
      out.models = value.map((entry) => ({
        role: safeLabel(entry?.role, "model"),
        bytes: observableCounter(entry?.bytes),
        transferMs: observableCounter(entry?.transferMs),
        verifyMs: observableCounter(entry?.verifyMs),
        createMs: observableCounter(entry?.createMs),
        cold: Boolean(entry?.cold),
        warm: Boolean(entry?.warm),
      }));
      continue;
    }
    const redacted = redactValue(safeKey, value);
    if (redacted === undefined) continue;
    out[safeKey] = redacted;
  }
  return out;
}

/** One-line-per-stage text for a local report (no audio, no filenames). */
export function formatResourceReport(report) {
  const lines = ["Drum Converter resource report (local, redacted)"];
  const timings = report?.timings || {};
  for (const [name, ms] of Object.entries(timings)) {
    const value = observableCounter(ms);
    lines.push(`  time ${name}: ${value === UNOBSERVABLE ? "not observable" : `${value.toFixed(1)} ms`}`);
  }
  const counters = report?.counters || {};
  for (const [name, value] of Object.entries(counters)) {
    const number = observableCounter(value);
    lines.push(`  count ${name}: ${number === UNOBSERVABLE ? "not observable" : number}`);
  }
  for (const model of report?.models || []) {
    const parts = [
      `bytes ${model.bytes === UNOBSERVABLE ? "not observable" : formatBytes(model.bytes)}`,
      `transfer ${model.transferMs === UNOBSERVABLE ? "not observable" : `${model.transferMs.toFixed(1)} ms`}`,
      `create ${model.createMs === UNOBSERVABLE ? "not observable" : `${model.createMs.toFixed(1)} ms`}`,
      model.cold ? "cold" : null,
      model.warm ? "warm" : null,
    ].filter(Boolean);
    lines.push(`  model ${model.role}: ${parts.join(", ")}`);
  }
  const memory = report?.memory || {};
  for (const [name, value] of Object.entries(memory)) {
    const number = observableCounter(value);
    lines.push(`  memory ${name}: ${number === UNOBSERVABLE ? "not observable" : formatBytes(number)}`);
  }
  if (report?.unobservable?.length) {
    lines.push(`  unobservable: ${report.unobservable.join(", ")}`);
  }
  return lines.join("\n");
}
