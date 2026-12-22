// Versioned local song package (`.rudimentsong`) reader and writer.
//
// A package is a deterministic ZIP archive (stored entries only) with:
//
//   manifest.json   required  format/version, audio facts, timeline, identity
//   backing.wav     required  drumless backing audio, exactly as exported
//   drums.mid       optional  Standard MIDI File
//   events.json     optional  hit events, including articulation and edits
//   tempo.json      optional  tempo map (tempo changes are preserved)
//   edits.json      optional  per-event edit overrides
//
// No original song, model weights or other binaries are allowed. The reader
// validates the central directory, path names, declared expanded sizes and the
// audio hash before it parses or returns anything, and it never mutates the
// caller's previous state (see `createSongPackageStore`).
//
// Everything stays local: this module only reads and writes bytes.

const FORMAT = "rudimentsong";
const SCHEMA_VERSION = "1.0";
const SCHEMA_MAJOR = 1;

const ENTRY = Object.freeze({
  MANIFEST: "manifest.json",
  BACKING: "backing.wav",
  DRUMS_MIDI: "drums.mid",
  EVENTS: "events.json",
  TEMPO: "tempo.json",
  EDITS: "edits.json",
});

const REQUIRED_ENTRIES = Object.freeze([ENTRY.MANIFEST, ENTRY.BACKING]);
const OPTIONAL_ENTRIES = Object.freeze([
  ENTRY.DRUMS_MIDI,
  ENTRY.EVENTS,
  ENTRY.TEMPO,
  ENTRY.EDITS,
]);
const ALLOWED_ENTRIES = new Set([...REQUIRED_ENTRIES, ...OPTIONAL_ENTRIES]);

export const SONG_PACKAGE = Object.freeze({
  FORMAT,
  SCHEMA_VERSION,
  SCHEMA_MAJOR,
  EXTENSION: ".rudimentsong",
  ENTRY,
  REQUIRED_ENTRIES,
  OPTIONAL_ENTRIES,
});

export const INSTRUMENT_FAMILIES = Object.freeze([
  "kick",
  "snare",
  "hihat",
  "tom",
  "cymbal",
]);

// Articulations the product can name for each family. "generic" is the
// unqualified family member; cymbal keeps generic separate from crash/ride even
// though MIDI has no merged-cymbal key and writes GM 49 for all of them.
export const ARTICULATIONS = Object.freeze({
  kick: Object.freeze(["generic"]),
  snare: Object.freeze(["generic", "rim", "ghost"]),
  hihat: Object.freeze(["generic", "closed", "open", "pedal"]),
  tom: Object.freeze(["generic", "high", "mid", "low"]),
  cymbal: Object.freeze(["generic", "crash", "ride"]),
});

export const VELOCITY_SOURCES = Object.freeze([
  "detector",
  "estimated",
  "fixed",
  "user",
]);

export const REVIEW_STATUSES = Object.freeze(["unreviewed", "reviewed", "approved"]);

const OFFSET_KEYS = Object.freeze(["backing", "drums", "events", "tempo", "edits"]);

export const DEFAULT_LIMITS = Object.freeze({
  maxEntries: 16,
  maxPathBytes: 128,
  maxCentralDirectoryBytes: 1024 * 1024,
  maxEntryBytes: 256 * 1024 * 1024,
  maxTotalBytes: 320 * 1024 * 1024,
  maxManifestBytes: 256 * 1024,
  maxJsonBytes: 8 * 1024 * 1024,
  maxMidiBytes: 16 * 1024 * 1024,
  maxEvents: 200000,
  maxTempoEntries: 10000,
  maxEditEntries: 200000,
  maxWarnings: 1000,
  maxWarningsBytes: 64 * 1024,
});

export class SongPackageError extends Error {
  constructor(message, { code = "invalid-package", entry = null, cause } = {}) {
    super(message, cause ? { cause } : undefined);
    this.name = "SongPackageError";
    this.code = code;
    this.entry = entry;
  }
}

function fail(code, message, { entry = null, cause } = {}) {
  throw new SongPackageError(message, { code, entry, cause });
}

function limitsWith(overrides) {
  const limits = { ...DEFAULT_LIMITS, ...(overrides || {}) };
  for (const [name, value] of Object.entries(limits)) {
    if (!Number.isInteger(value) || value < 0) {
      throw new TypeError(`limit ${name} must be a non-negative integer`);
    }
  }
  return limits;
}

function asBytes(value, label) {
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  if (ArrayBuffer.isView(value)) {
    return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
  }
  throw new TypeError(`${label} must be a Uint8Array, ArrayBuffer or typed array`);
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function requireObject(value, label) {
  if (!isPlainObject(value)) fail("invalid-manifest", `${label} must be a JSON object`);
  return value;
}

function requireInteger(
  value,
  label,
  { min = 0, max = Number.MAX_SAFE_INTEGER, code = "invalid-manifest" } = {},
) {
  if (!Number.isInteger(value) || value < min || value > max) {
    fail(code, `${label} must be an integer in ${min}..${max}, got ${JSON.stringify(value)}`);
  }
  return value;
}

function requireString(
  value,
  label,
  { pattern = null, maxLength = 4096, code = "invalid-manifest" } = {},
) {
  if (typeof value !== "string" || value.length === 0 || value.length > maxLength) {
    fail(code, `${label} must be a non-empty string of at most ${maxLength} characters`);
  }
  if (pattern && !pattern.test(value)) {
    fail(code, `${label} has an unsupported value ${JSON.stringify(value)}`);
  }
  return value;
}

function parseSchemaVersion(value, label) {
  if (typeof value !== "string" || !/^(0|[1-9]\d*)\.(0|[1-9]\d*)$/.test(value)) {
    fail("invalid-version", `${label} schemaVersion must be a "major.minor" string, got ${JSON.stringify(value)}`);
  }
  const [major, minor] = value.split(".").map(Number);
  if (major !== SCHEMA_MAJOR) {
    fail(
      "unsupported-version",
      `unsupported ${label} schema major version ${major}; this reader supports ${SCHEMA_MAJOR}.x`,
    );
  }
  return { major, minor, text: value };
}

// ---------------------------------------------------------------------------
// Checksums
// ---------------------------------------------------------------------------

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let value = n;
    for (let bit = 0; bit < 8; bit++) {
      value = value & 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
    }
    table[n] = value >>> 0;
  }
  return table;
})();

export function crc32(bytes) {
  const data = asBytes(bytes, "bytes");
  let value = 0xffffffff;
  for (let i = 0; i < data.length; i++) {
    value = CRC32_TABLE[(value ^ data[i]) & 0xff] ^ (value >>> 8);
  }
  return (value ^ 0xffffffff) >>> 0;
}

const SHA256_CONSTANTS = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
  0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
  0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
  0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
  0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
  0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
  0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
  0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
  0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

const rotr = (value, amount) => (value >>> amount) | (value << (32 - amount));

/** SHA-256 of bytes as lowercase hex, dependency-free for browser and Node. */
export function sha256Hex(bytes) {
  const data = asBytes(bytes, "bytes");
  const length = data.length;
  const paddedLength = (((length + 8) >> 6) + 1) << 6;
  const padded = new Uint8Array(paddedLength);
  padded.set(data);
  padded[length] = 0x80;
  const view = new DataView(padded.buffer);
  view.setUint32(paddedLength - 8, Math.floor((length * 8) / 0x100000000));
  view.setUint32(paddedLength - 4, (length * 8) >>> 0);

  const hash = new Uint32Array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ]);
  const words = new Uint32Array(64);
  for (let offset = 0; offset < paddedLength; offset += 64) {
    for (let i = 0; i < 16; i++) words[i] = view.getUint32(offset + i * 4);
    for (let i = 16; i < 64; i++) {
      const a = words[i - 15];
      const b = words[i - 2];
      const s0 = rotr(a, 7) ^ rotr(a, 18) ^ (a >>> 3);
      const s1 = rotr(b, 17) ^ rotr(b, 19) ^ (b >>> 10);
      words[i] = (words[i - 16] + s0 + words[i - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, h] = hash;
    for (let i = 0; i < 64; i++) {
      const s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const choice = (e & f) ^ (~e & g);
      const t1 = (h + s1 + choice + SHA256_CONSTANTS[i] + words[i]) >>> 0;
      const s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const majority = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (s0 + majority) >>> 0;
      h = g;
      g = f;
      f = e;
      e = (d + t1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) >>> 0;
    }
    hash[0] = (hash[0] + a) >>> 0;
    hash[1] = (hash[1] + b) >>> 0;
    hash[2] = (hash[2] + c) >>> 0;
    hash[3] = (hash[3] + d) >>> 0;
    hash[4] = (hash[4] + e) >>> 0;
    hash[5] = (hash[5] + f) >>> 0;
    hash[6] = (hash[6] + g) >>> 0;
    hash[7] = (hash[7] + h) >>> 0;
  }
  return [...hash].map((word) => word.toString(16).padStart(8, "0")).join("");
}

// ---------------------------------------------------------------------------
// ZIP container (stored entries)
// ---------------------------------------------------------------------------

const ZIP_LOCAL_SIGNATURE = 0x04034b50;
const ZIP_CENTRAL_SIGNATURE = 0x02014b50;
const ZIP_END_SIGNATURE = 0x06054b50;
const ZIP_UTF8_FLAG = 0x0800;
const ZIP_VERSION = 20;
const ZIP_DOS_TIME = 0;
const ZIP_DOS_DATE = 0x21; // 1980-01-01, deterministic

const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder("utf-8", { fatal: true });

function validateEntryName(name, limits) {
  if (typeof name !== "string" || name.length === 0) {
    fail("unsafe-path", "ZIP entry name must be a non-empty string");
  }
  const bytes = utf8Encoder.encode(name);
  if (bytes.length > limits.maxPathBytes) {
    fail("unsafe-path", `ZIP entry name is ${bytes.length} bytes; the limit is ${limits.maxPathBytes}`, {
      entry: name,
    });
  }
  if (/[\u0000-\u001f\u007f]/.test(name)) {
    fail("unsafe-path", `ZIP entry name contains a control character: ${JSON.stringify(name)}`, {
      entry: name,
    });
  }
  if (name.includes("\\")) {
    fail("unsafe-path", `ZIP entry name must use forward slashes: ${JSON.stringify(name)}`, {
      entry: name,
    });
  }
  if (name.startsWith("/") || /^[A-Za-z]:/.test(name)) {
    fail("unsafe-path", `ZIP entry name must be relative: ${JSON.stringify(name)}`, { entry: name });
  }
  if (name.endsWith("/")) {
    fail("unsafe-path", `ZIP entry is a directory, not a file: ${JSON.stringify(name)}`, {
      entry: name,
    });
  }
  for (const part of name.split("/")) {
    if (part === "" || part === "." || part === "..") {
      fail("unsafe-path", `ZIP entry name has an unsafe path segment: ${JSON.stringify(name)}`, {
        entry: name,
      });
    }
  }
  return name;
}

/**
 * Write a deterministic ZIP archive with stored (uncompressed) entries.
 * @param {Array<{name:string,data:Uint8Array}>|Map<string,Uint8Array>} entries
 * @param {{limits?:object}} [options]
 * @returns {Uint8Array}
 */
export function writeZipArchive(entries, { limits: limitOverrides } = {}) {
  const limits = limitsWith(limitOverrides);
  const list = entries instanceof Map
    ? [...entries].map(([name, data]) => ({ name, data }))
    : [...entries];
  if (list.length === 0) throw new TypeError("a ZIP archive needs at least one entry");
  if (list.length > limits.maxEntries) fail("oversized", `a package may contain at most ${limits.maxEntries} entries`);

  const seen = new Set();
  let total = 0;
  const prepared = list.map(({ name, data }) => {
    validateEntryName(name, limits);
    if (seen.has(name)) fail("duplicate-entry", `duplicate ZIP entry ${JSON.stringify(name)}`, { entry: name });
    seen.add(name);
    const bytes = asBytes(data, `entry ${name}`);
    if (bytes.length > limits.maxEntryBytes) {
      fail("oversized", `entry ${name} is ${bytes.length} bytes; the limit is ${limits.maxEntryBytes}`, {
        entry: name,
      });
    }
    total += bytes.length;
    if (total > limits.maxTotalBytes) {
      fail("oversized", `expanded package content exceeds ${limits.maxTotalBytes} bytes`);
    }
    return { name, nameBytes: utf8Encoder.encode(name), data: bytes, crc: crc32(bytes) };
  });

  let localSize = 0;
  let centralSize = 0;
  for (const entry of prepared) {
    localSize += 30 + entry.nameBytes.length + entry.data.length;
    centralSize += 46 + entry.nameBytes.length;
  }
  const output = new Uint8Array(localSize + centralSize + 22);
  const view = new DataView(output.buffer);
  let offset = 0;
  const localOffsets = [];

  for (const entry of prepared) {
    localOffsets.push(offset);
    view.setUint32(offset, ZIP_LOCAL_SIGNATURE, true);
    view.setUint16(offset + 4, ZIP_VERSION, true);
    view.setUint16(offset + 6, ZIP_UTF8_FLAG, true);
    view.setUint16(offset + 8, 0, true); // stored
    view.setUint16(offset + 10, ZIP_DOS_TIME, true);
    view.setUint16(offset + 12, ZIP_DOS_DATE, true);
    view.setUint32(offset + 14, entry.crc, true);
    view.setUint32(offset + 18, entry.data.length, true);
    view.setUint32(offset + 22, entry.data.length, true);
    view.setUint16(offset + 26, entry.nameBytes.length, true);
    view.setUint16(offset + 28, 0, true);
    output.set(entry.nameBytes, offset + 30);
    output.set(entry.data, offset + 30 + entry.nameBytes.length);
    offset += 30 + entry.nameBytes.length + entry.data.length;
  }

  const centralOffset = offset;
  for (let i = 0; i < prepared.length; i++) {
    const entry = prepared[i];
    view.setUint32(offset, ZIP_CENTRAL_SIGNATURE, true);
    view.setUint16(offset + 4, ZIP_VERSION, true);
    view.setUint16(offset + 6, ZIP_VERSION, true);
    view.setUint16(offset + 8, ZIP_UTF8_FLAG, true);
    view.setUint16(offset + 10, 0, true); // stored
    view.setUint16(offset + 12, ZIP_DOS_TIME, true);
    view.setUint16(offset + 14, ZIP_DOS_DATE, true);
    view.setUint32(offset + 16, entry.crc, true);
    view.setUint32(offset + 20, entry.data.length, true);
    view.setUint32(offset + 24, entry.data.length, true);
    view.setUint16(offset + 28, entry.nameBytes.length, true);
    view.setUint16(offset + 30, 0, true); // extra
    view.setUint16(offset + 32, 0, true); // comment
    view.setUint16(offset + 34, 0, true); // disk
    view.setUint16(offset + 36, 0, true); // internal attributes
    view.setUint32(offset + 38, 0, true); // external attributes
    view.setUint32(offset + 42, localOffsets[i], true);
    output.set(entry.nameBytes, offset + 46);
    offset += 46 + entry.nameBytes.length;
  }

  const centralBytes = offset - centralOffset;
  view.setUint32(offset, ZIP_END_SIGNATURE, true);
  view.setUint16(offset + 4, 0, true);
  view.setUint16(offset + 6, 0, true);
  view.setUint16(offset + 8, prepared.length, true);
  view.setUint16(offset + 10, prepared.length, true);
  view.setUint32(offset + 12, centralBytes, true);
  view.setUint32(offset + 16, centralOffset, true);
  view.setUint16(offset + 20, 0, true);
  return output;
}

function findEndOfCentralDirectory(view, length, limits) {
  const minimum = Math.max(0, length - 22 - 0xffff);
  for (let offset = length - 22; offset >= minimum; offset--) {
    if (view.getUint32(offset, true) !== ZIP_END_SIGNATURE) continue;
    if (offset + 22 + view.getUint16(offset + 20, true) === length) return offset;
  }
  fail("invalid-zip", "input is not a ZIP archive (no end-of-central-directory record)");
}

/**
 * Read and validate the ZIP container without interpreting the package.
 * Entry data is returned as views into the input, never copied.
 * @param {Uint8Array|ArrayBuffer} input
 * @param {{limits?:object, allowedNames?:Set<string>|string[]|null}} [options]
 * @returns {Map<string, Uint8Array>}
 */
export function readZipArchive(input, { limits: limitOverrides, allowedNames = null } = {}) {
  const limits = limitsWith(limitOverrides);
  const bytes = asBytes(input, "input");
  if (bytes.length < 22) fail("invalid-zip", "input is too small to be a ZIP archive");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const eocd = findEndOfCentralDirectory(view, bytes.length, limits);
  const disk = view.getUint16(eocd + 4, true);
  const centralDisk = view.getUint16(eocd + 6, true);
  const entriesOnDisk = view.getUint16(eocd + 8, true);
  const entryCount = view.getUint16(eocd + 10, true);
  const centralSize = view.getUint32(eocd + 12, true);
  const centralOffset = view.getUint32(eocd + 16, true);
  if (disk !== 0 || centralDisk !== 0 || entriesOnDisk !== entryCount) {
    fail("invalid-zip", "multi-disk ZIP archives are not supported");
  }
  if (
    entryCount === 0xffff ||
    centralSize === 0xffffffff ||
    centralOffset === 0xffffffff
  ) {
    fail("unsupported-zip", "ZIP64 song packages are not supported");
  }
  if (entryCount === 0) fail("invalid-zip", "ZIP archive has no entries");
  if (entryCount > limits.maxEntries) {
    fail("oversized", `ZIP archive has ${entryCount} entries; the limit is ${limits.maxEntries}`);
  }
  if (centralSize > limits.maxCentralDirectoryBytes) {
    fail("oversized", `central directory is ${centralSize} bytes; the limit is ${limits.maxCentralDirectoryBytes}`);
  }
  if (centralOffset + centralSize !== eocd) {
    fail("invalid-zip", "central directory is not immediately followed by the end record");
  }

  const allowed = allowedNames === null
    ? null
    : allowedNames instanceof Set
      ? allowedNames
      : new Set(allowedNames);
  const names = new Set();
  const records = [];
  let total = 0;
  let offset = centralOffset;
  for (let index = 0; index < entryCount; index++) {
    if (offset + 46 > eocd) fail("invalid-zip", "central directory entry is truncated");
    if (view.getUint32(offset, true) !== ZIP_CENTRAL_SIGNATURE) {
      fail("invalid-zip", `central directory entry ${index} has a bad signature`);
    }
    const flags = view.getUint16(offset + 8, true);
    const method = view.getUint16(offset + 10, true);
    const crc = view.getUint32(offset + 16, true);
    const compressedSize = view.getUint32(offset + 20, true);
    const uncompressedSize = view.getUint32(offset + 24, true);
    const nameLength = view.getUint16(offset + 28, true);
    const extraLength = view.getUint16(offset + 30, true);
    const commentLength = view.getUint16(offset + 32, true);
    const diskStart = view.getUint16(offset + 34, true);
    const localOffset = view.getUint32(offset + 42, true);
    const end = offset + 46 + nameLength + extraLength + commentLength;
    if (end > eocd) fail("invalid-zip", "central directory entry overflows the directory");

    let name;
    try {
      name = utf8Decoder.decode(bytes.subarray(offset + 46, offset + 46 + nameLength));
    } catch (error) {
      fail("invalid-zip", "ZIP entry name is not valid UTF-8", { cause: error });
    }
    validateEntryName(name, limits);
    if (names.has(name)) {
      fail("duplicate-entry", `duplicate ZIP entry ${JSON.stringify(name)}`, { entry: name });
    }
    names.add(name);
    if (allowed && !allowed.has(name)) {
      fail("unexpected-entry", `unexpected ZIP entry ${JSON.stringify(name)}; only package files are allowed`, {
        entry: name,
      });
    }
    if (flags & ~ZIP_UTF8_FLAG) {
      fail("unsupported-zip", `ZIP entry ${name} uses unsupported flags 0x${flags.toString(16)}`, {
        entry: name,
      });
    }
    if (method !== 0) {
      fail(
        "unsupported-compression",
        `ZIP entry ${name} uses compression method ${method}; stored entries are required`,
        { entry: name },
      );
    }
    if (diskStart !== 0) fail("invalid-zip", `ZIP entry ${name} starts on another disk`, { entry: name });
    if (compressedSize !== uncompressedSize) {
      fail("invalid-zip", `stored ZIP entry ${name} has mismatched sizes`, { entry: name });
    }
    if (uncompressedSize > limits.maxEntryBytes) {
      fail(
        "oversized",
        `ZIP entry ${name} expands to ${uncompressedSize} bytes; the limit is ${limits.maxEntryBytes}`,
        { entry: name },
      );
    }
    total += uncompressedSize;
    if (total > limits.maxTotalBytes) {
      fail("oversized", `expanded package content exceeds ${limits.maxTotalBytes} bytes`);
    }
    if (localOffset >= centralOffset) {
      fail("invalid-zip", `ZIP entry ${name} points outside the file data`, { entry: name });
    }
    records.push({
      name,
      flags,
      method,
      crc,
      compressedSize,
      uncompressedSize,
      localOffset,
    });
    offset = end;
  }
  if (offset !== eocd) fail("invalid-zip", "central directory size does not match its entries");

  const entries = new Map();
  const ranges = [];
  for (const record of records) {
    const { name, localOffset, compressedSize, uncompressedSize, crc, flags, method } = record;
    if (localOffset + 30 > centralOffset) {
      fail("invalid-zip", `local header for ${name} is truncated`, { entry: name });
    }
    if (view.getUint32(localOffset, true) !== ZIP_LOCAL_SIGNATURE) {
      fail("invalid-zip", `local header for ${name} has a bad signature`, { entry: name });
    }
    const localFlags = view.getUint16(localOffset + 6, true);
    const localMethod = view.getUint16(localOffset + 8, true);
    const localCrc = view.getUint32(localOffset + 14, true);
    const localCompressed = view.getUint32(localOffset + 18, true);
    const localUncompressed = view.getUint32(localOffset + 22, true);
    const localNameLength = view.getUint16(localOffset + 26, true);
    const localExtraLength = view.getUint16(localOffset + 28, true);
    if (localFlags !== flags || localMethod !== method) {
      fail("invalid-zip", `local header for ${name} disagrees with the central directory`, { entry: name });
    }
    if (localCrc !== crc || localCompressed !== compressedSize || localUncompressed !== uncompressedSize) {
      fail("invalid-zip", `local sizes/checksum for ${name} disagree with the central directory`, {
        entry: name,
      });
    }
    const localNameStart = localOffset + 30;
    const dataStart = localNameStart + localNameLength + localExtraLength;
    const dataEnd = dataStart + compressedSize;
    if (dataEnd > centralOffset) {
      fail("invalid-zip", `ZIP entry ${name} overflows the file data`, { entry: name });
    }
    const localNameBytes = bytes.subarray(localNameStart, localNameStart + localNameLength);
    const expectedNameBytes = utf8Encoder.encode(name);
    if (
      localNameBytes.length !== expectedNameBytes.length ||
      localNameBytes.some((byte, index) => byte !== expectedNameBytes[index])
    ) {
      fail("invalid-zip", `local header name for ${name} disagrees with the central directory`, {
        entry: name,
      });
    }
    const data = bytes.subarray(dataStart, dataEnd);
    if (crc32(data) !== crc) {
      fail("invalid-zip", `ZIP entry ${name} fails its CRC-32 check`, { entry: name });
    }
    ranges.push({ name, start: localOffset, end: dataEnd });
    entries.set(name, data);
  }

  ranges.sort((a, b) => a.start - b.start);
  for (let i = 1; i < ranges.length; i++) {
    if (ranges[i].start < ranges[i - 1].end) {
      fail("invalid-zip", `ZIP entries ${ranges[i - 1].name} and ${ranges[i].name} overlap`);
    }
  }
  return entries;
}

// ---------------------------------------------------------------------------
// WAV and MIDI headers
// ---------------------------------------------------------------------------

const ascii = (bytes, offset, length) =>
  String.fromCharCode(...bytes.subarray(offset, offset + length));

function parseWavHeader(bytes) {
  if (bytes.length < 12 || ascii(bytes, 0, 4) !== "RIFF" || ascii(bytes, 8, 4) !== "WAVE") {
    fail("invalid-wav", "backing.wav is not a RIFF/WAVE file", { entry: ENTRY.BACKING });
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const riffSize = view.getUint32(4, true);
  if (riffSize + 8 > bytes.length) {
    fail("invalid-wav", "backing.wav RIFF size exceeds the file", { entry: ENTRY.BACKING });
  }
  let offset = 12;
  let format = null;
  let data = null;
  while (offset + 8 <= bytes.length) {
    const id = ascii(bytes, offset, 4);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (body + size > bytes.length) {
      fail("invalid-wav", `backing.wav chunk ${id} exceeds the file`, { entry: ENTRY.BACKING });
    }
    if (id === "fmt " && size >= 16) {
      format = {
        audioFormat: view.getUint16(body, true),
        channels: view.getUint16(body + 2, true),
        sampleRate: view.getUint32(body + 4, true),
        byteRate: view.getUint32(body + 8, true),
        blockAlign: view.getUint16(body + 12, true),
        bitsPerSample: view.getUint16(body + 14, true),
      };
    } else if (id === "data") {
      data = { offset: body, size };
    }
    offset = body + size + (size & 1);
  }
  if (!format || !data) {
    fail("invalid-wav", "backing.wav needs both a fmt and a data chunk", { entry: ENTRY.BACKING });
  }
  const { audioFormat, channels, sampleRate, blockAlign, bitsPerSample } = format;
  if (audioFormat !== 1 && audioFormat !== 3) {
    fail("invalid-wav", `backing.wav uses unsupported audio format ${audioFormat}`, { entry: ENTRY.BACKING });
  }
  if (!Number.isInteger(channels) || channels < 1 || channels > 8) {
    fail("invalid-wav", "backing.wav channel count must be 1..8", { entry: ENTRY.BACKING });
  }
  if (!Number.isInteger(sampleRate) || sampleRate < 1 || sampleRate > 384000) {
    fail("invalid-wav", "backing.wav sample rate must be 1..384000", { entry: ENTRY.BACKING });
  }
  if (!Number.isInteger(bitsPerSample) || bitsPerSample < 8 || bitsPerSample % 8 !== 0) {
    fail("invalid-wav", "backing.wav bits per sample must be a positive multiple of 8", {
      entry: ENTRY.BACKING,
    });
  }
  const expectedBlockAlign = channels * (bitsPerSample / 8);
  if (blockAlign !== expectedBlockAlign) {
    fail("invalid-wav", "backing.wav block alignment disagrees with its channels and bit depth", {
      entry: ENTRY.BACKING,
    });
  }
  if (data.size % blockAlign !== 0) {
    fail("invalid-wav", "backing.wav data length is not a whole number of frames", {
      entry: ENTRY.BACKING,
    });
  }
  return {
    audioFormat,
    channels,
    sampleRate,
    bitsPerSample,
    blockAlign,
    sampleCount: data.size / blockAlign,
    dataBytes: data.size,
  };
}

function validateMidi(bytes, limits) {
  if (bytes.length > limits.maxMidiBytes) {
    fail("oversized", `drums.mid is ${bytes.length} bytes; the limit is ${limits.maxMidiBytes}`, {
      entry: ENTRY.DRUMS_MIDI,
    });
  }
  if (bytes.length < 14 || ascii(bytes, 0, 4) !== "MThd") {
    fail("invalid-midi", "drums.mid is not a Standard MIDI File", { entry: ENTRY.DRUMS_MIDI });
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLength = view.getUint32(4);
  if (headerLength !== 6) {
    fail("invalid-midi", "drums.mid header length must be 6", { entry: ENTRY.DRUMS_MIDI });
  }
  const tracks = view.getUint16(10);
  const division = view.getUint16(12);
  if (tracks < 1 || division === 0) {
    fail("invalid-midi", "drums.mid needs at least one track and a non-zero division", {
      entry: ENTRY.DRUMS_MIDI,
    });
  }
  let offset = 8 + headerLength;
  for (let track = 0; track < tracks; track++) {
    if (offset + 8 > bytes.length || ascii(bytes, offset, 4) !== "MTrk") {
      fail("invalid-midi", `drums.mid track ${track} is missing or truncated`, { entry: ENTRY.DRUMS_MIDI });
    }
    const length = view.getUint32(offset + 4);
    offset += 8 + length;
    if (offset > bytes.length) {
      fail("invalid-midi", `drums.mid track ${track} exceeds the file`, { entry: ENTRY.DRUMS_MIDI });
    }
  }
  if (offset !== bytes.length) {
    fail("invalid-midi", "drums.mid has trailing bytes after its tracks", { entry: ENTRY.DRUMS_MIDI });
  }
  return bytes;
}

// ---------------------------------------------------------------------------
// Package manifest
// ---------------------------------------------------------------------------

const SHA256_RE = /^[0-9a-f]{64}$/;
const ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/;

function parseOffsets(value, label = "manifest.timeline.offsets") {
  if (value === undefined) return Object.fromEntries(OFFSET_KEYS.map((key) => [key, 0]));
  const input = requireObject(value, label);
  for (const key of Object.keys(input)) {
    if (!OFFSET_KEYS.includes(key)) fail("invalid-manifest", `${label} has unknown key ${JSON.stringify(key)}`);
  }
  const offsets = {};
  for (const key of OFFSET_KEYS) {
    offsets[key] = requireInteger(input[key] ?? 0, `${label}.${key}`, { min: 0 });
  }
  return offsets;
}

function parseWarnings(value, limits) {
  if (value === undefined) return [];
  if (!Array.isArray(value)) fail("invalid-manifest", "manifest.warnings must be an array");
  if (value.length > limits.maxWarnings) {
    fail("oversized", `manifest.warnings has ${value.length} entries; the limit is ${limits.maxWarnings}`);
  }
  let total = 0;
  const warnings = value.map((warning, index) => {
    if (typeof warning !== "string" || warning.length > 2000) {
      fail("invalid-manifest", `manifest.warnings[${index}] must be a string of at most 2000 characters`);
    }
    total += utf8Encoder.encode(warning).length;
    return warning;
  });
  if (total > limits.maxWarningsBytes) {
    fail("oversized", `manifest.warnings exceeds ${limits.maxWarningsBytes} bytes`);
  }
  return warnings;
}

function parseProcessing(value) {
  if (typeof value === "string") value = { identity: value };
  const input = requireObject(value, "manifest.processing");
  const identity = requireString(input.identity, "manifest.processing.identity", { maxLength: 512 });
  const processing = { identity };
  if (input.pipeline !== undefined) {
    processing.pipeline = requireString(input.pipeline, "manifest.processing.pipeline", { maxLength: 128 });
  }
  if (input.pipelineVersion !== undefined) {
    processing.pipelineVersion = requireString(input.pipelineVersion, "manifest.processing.pipelineVersion", {
      maxLength: 128,
    });
  }
  if (input.models !== undefined) {
    const models = requireObject(input.models, "manifest.processing.models");
    for (const [role, entry] of Object.entries(models)) {
      if (!isPlainObject(entry)) {
        fail("invalid-manifest", `manifest.processing.models.${role} must be an object`);
      }
    }
    processing.models = models;
  }
  return processing;
}

function parseManifest(value, limits) {
  const input = requireObject(value, "manifest.json");
  if (input.format !== FORMAT) {
    fail("invalid-manifest", `manifest.format must be ${JSON.stringify(FORMAT)}`);
  }
  parseSchemaVersion(input.schemaVersion, "manifest");
  const audio = requireObject(input.audio, "manifest.audio");
  const sampleRate = requireInteger(audio.sampleRate, "manifest.audio.sampleRate", { min: 1, max: 384000 });
  const sampleCount = requireInteger(audio.sampleCount, "manifest.audio.sampleCount", { min: 0 });
  const channels = requireInteger(audio.channels, "manifest.audio.channels", { min: 1, max: 8 });
  const sha256 = requireString(audio.sha256, "manifest.audio.sha256", { pattern: SHA256_RE, maxLength: 64 });
  const timelineInput = requireObject(input.timeline, "manifest.timeline");
  const timeOriginSample = requireInteger(
    timelineInput.timeOriginSample ?? 0,
    "manifest.timeline.timeOriginSample",
    { min: 0 },
  );
  const offsets = parseOffsets(timelineInput.offsets);
  const processing = parseProcessing(input.processing);
  const warnings = parseWarnings(input.warnings, limits);
  const reviewStatus = input.reviewStatus ?? "unreviewed";
  if (!REVIEW_STATUSES.includes(reviewStatus)) {
    fail(
      "invalid-manifest",
      `manifest.reviewStatus must be one of ${REVIEW_STATUSES.join(", ")}, got ${JSON.stringify(reviewStatus)}`,
    );
  }
  const manifest = {
    format: FORMAT,
    schemaVersion: input.schemaVersion,
    audio: { sampleRate, sampleCount, channels, sha256 },
    timeline: { timeOriginSample, offsets },
    processing,
    warnings,
    reviewStatus,
  };
  if (input.createdAt !== undefined) {
    manifest.createdAt = requireString(input.createdAt, "manifest.createdAt", { maxLength: 64 });
  }
  return manifest;
}

function buildManifest(input, audio, limits) {
  if (input !== undefined && !isPlainObject(input)) {
    fail("invalid-manifest", "manifest options must be an object");
  }
  const source = input ?? {};
  if (source.format !== undefined && source.format !== FORMAT) {
    fail("invalid-manifest", `manifest.format must be ${JSON.stringify(FORMAT)}`);
  }
  if (source.schemaVersion !== undefined) parseSchemaVersion(source.schemaVersion, "manifest");
  const timelineSource = source.timeline ?? {};
  if (!isPlainObject(timelineSource)) fail("invalid-manifest", "manifest.timeline must be an object");
  const timeOriginSample = requireInteger(
    timelineSource.timeOriginSample ?? 0,
    "manifest.timeline.timeOriginSample",
    { min: 0 },
  );
  const offsets = parseOffsets(timelineSource.offsets);
  const processing = parseProcessing(source.processing);
  const warnings = parseWarnings(source.warnings, limits);
  const reviewStatus = source.reviewStatus ?? "unreviewed";
  if (!REVIEW_STATUSES.includes(reviewStatus)) {
    fail(
      "invalid-manifest",
      `manifest.reviewStatus must be one of ${REVIEW_STATUSES.join(", ")}, got ${JSON.stringify(reviewStatus)}`,
    );
  }
  const manifest = {
    format: FORMAT,
    schemaVersion: SCHEMA_VERSION,
    audio,
    timeline: { timeOriginSample, offsets },
    processing,
    warnings,
    reviewStatus,
  };
  if (source.createdAt !== undefined) {
    manifest.createdAt = requireString(source.createdAt, "manifest.createdAt", { maxLength: 64 });
  }
  return manifest;
}

// ---------------------------------------------------------------------------
// Events, tempo and edits
// ---------------------------------------------------------------------------

function parseEventOverride(value, label) {
  if (value === null || value === undefined) return null;
  const input = requireObject(value, label);
  const allowed = ["sample", "instrument", "articulation", "score", "velocity", "velocitySource", "deleted"];
  for (const key of Object.keys(input)) {
    if (!allowed.includes(key)) fail("invalid-event", `${label} has unknown key ${JSON.stringify(key)}`);
  }
  const override = {};
  if (input.sample !== undefined) {
    override.sample = requireInteger(input.sample, `${label}.sample`, { min: 0, code: "invalid-event" });
  }
  if (input.instrument !== undefined) {
    if (!INSTRUMENT_FAMILIES.includes(input.instrument)) {
      fail("invalid-event", `${label}.instrument must be one of ${INSTRUMENT_FAMILIES.join(", ")}`);
    }
    override.instrument = input.instrument;
  }
  if (input.articulation !== undefined) {
    if (typeof input.articulation !== "string") fail("invalid-event", `${label}.articulation must be a string`);
    override.articulation = input.articulation;
  }
  if (input.score !== undefined) {
    if (input.score !== null && !(Number.isFinite(input.score) && input.score >= 0 && input.score <= 1)) {
      fail("invalid-event", `${label}.score must be null or a number in 0..1`);
    }
    override.score = input.score;
  }
  if (input.velocity !== undefined) {
    override.velocity = requireInteger(input.velocity, `${label}.velocity`, {
      min: 1,
      max: 127,
      code: "invalid-event",
    });
  }
  if (input.velocitySource !== undefined) {
    if (!VELOCITY_SOURCES.includes(input.velocitySource)) {
      fail("invalid-event", `${label}.velocitySource must be one of ${VELOCITY_SOURCES.join(", ")}`);
    }
    override.velocitySource = input.velocitySource;
  }
  if (input.deleted !== undefined) {
    if (typeof input.deleted !== "boolean") fail("invalid-event", `${label}.deleted must be a boolean`);
    override.deleted = input.deleted;
  }
  if (Object.keys(override).length === 0) fail("invalid-event", `${label} must change at least one field`);
  return override;
}

function eventIdentity(event) {
  return `${event.sample}:${event.instrument}:${event.articulation}`;
}

function normalizeEvent(value, index, sampleCount) {
  const label = `events[${index}]`;
  const input = requireObject(value, label);
  const allowed = [
    "id",
    "sample",
    "instrument",
    "articulation",
    "score",
    "velocity",
    "velocitySource",
    "editOverride",
  ];
  for (const key of Object.keys(input)) {
    if (!allowed.includes(key)) fail("invalid-event", `${label} has unknown key ${JSON.stringify(key)}`);
  }
  const sample = requireInteger(input.sample, `${label}.sample`, { min: 0, code: "invalid-event" });
  if (sample >= sampleCount) {
    fail("invalid-event", `${label}.sample ${sample} is outside the ${sampleCount}-sample backing audio`);
  }
  if (!INSTRUMENT_FAMILIES.includes(input.instrument)) {
    fail("invalid-event", `${label}.instrument must be one of ${INSTRUMENT_FAMILIES.join(", ")}`);
  }
  const articulation = input.articulation ?? "generic";
  if (!ARTICULATIONS[input.instrument].includes(articulation)) {
    fail(
      "invalid-event",
      `${label}.articulation ${JSON.stringify(articulation)} is not supported for ${input.instrument}`,
    );
  }
  let score = null;
  if (input.score !== undefined && input.score !== null) {
    if (!Number.isFinite(input.score) || input.score < 0 || input.score > 1) {
      fail("invalid-event", `${label}.score must be a number in 0..1`);
    }
    score = input.score;
  }
  const velocity = requireInteger(input.velocity, `${label}.velocity`, {
    min: 1,
    max: 127,
    code: "invalid-event",
  });
  if (!VELOCITY_SOURCES.includes(input.velocitySource)) {
    fail("invalid-event", `${label}.velocitySource must be one of ${VELOCITY_SOURCES.join(", ")}`);
  }
  const editOverride = parseEventOverride(input.editOverride, `${label}.editOverride`);
  const id = input.id === undefined
    ? `${sample}:${input.instrument}:${articulation}`
    : requireString(input.id, `${label}.id`, { pattern: ID_RE, maxLength: 64, code: "invalid-event" });
  return {
    id,
    sample,
    instrument: input.instrument,
    articulation,
    score,
    velocity,
    velocitySource: input.velocitySource,
    editOverride,
  };
}

function parseEventsDocument(value, { sampleCount, limits }) {
  if (value === undefined || value === null) return [];
  const input = Array.isArray(value) ? { events: value } : requireObject(value, "events.json");
  parseSchemaVersion(input.schemaVersion ?? SCHEMA_VERSION, "events");
  if (!Array.isArray(input.events)) fail("invalid-event", "events.json needs an events array");
  if (input.events.length > limits.maxEvents) {
    fail("oversized", `events.json has ${input.events.length} events; the limit is ${limits.maxEvents}`);
  }
  const events = input.events.map((event, index) => normalizeEvent(event, index, sampleCount));
  const ids = new Set();
  const identities = new Set();
  for (const event of events) {
    if (ids.has(event.id)) fail("duplicate-event", `duplicate event id ${JSON.stringify(event.id)}`);
    ids.add(event.id);
    const identity = eventIdentity(event);
    if (identities.has(identity)) {
      fail("duplicate-event", `ambiguous duplicate event ${identity}; use a distinct articulation or sample`);
    }
    identities.add(identity);
  }
  return events;
}

function parseTempoDocument(value, { sampleCount, limits }) {
  if (value === undefined || value === null) return [];
  const input = Array.isArray(value) ? { tempo: value } : requireObject(value, "tempo.json");
  parseSchemaVersion(input.schemaVersion ?? SCHEMA_VERSION, "tempo");
  if (!Array.isArray(input.tempo)) fail("invalid-tempo", "tempo.json needs a tempo array");
  if (input.tempo.length > limits.maxTempoEntries) {
    fail("oversized", `tempo.json has ${input.tempo.length} entries; the limit is ${limits.maxTempoEntries}`);
  }
  let previous = -1;
  return input.tempo.map((entry, index) => {
    const label = `tempo[${index}]`;
    const item = requireObject(entry, label);
    for (const key of Object.keys(item)) {
      if (key !== "sample" && key !== "microsecondsPerQuarter") {
        fail("invalid-tempo", `${label} has unknown key ${JSON.stringify(key)}`);
      }
    }
    const sample = requireInteger(item.sample, `${label}.sample`, {
      min: 0,
      max: sampleCount,
      code: "invalid-tempo",
    });
    if (sample <= previous) fail("invalid-tempo", `${label}.sample must be strictly increasing`);
    previous = sample;
    const microsecondsPerQuarter = requireInteger(
      item.microsecondsPerQuarter,
      `${label}.microsecondsPerQuarter`,
      { min: 1, max: 0xffffff, code: "invalid-tempo" },
    );
    return { sample, microsecondsPerQuarter };
  });
}

function parseEditsDocument(value, { limits }) {
  if (value === undefined || value === null) return [];
  const input = Array.isArray(value) ? { edits: value } : requireObject(value, "edits.json");
  parseSchemaVersion(input.schemaVersion ?? SCHEMA_VERSION, "edits");
  if (!Array.isArray(input.edits)) fail("invalid-edit", "edits.json needs an edits array");
  if (input.edits.length > limits.maxEditEntries) {
    fail("oversized", `edits.json has ${input.edits.length} edits; the limit is ${limits.maxEditEntries}`);
  }
  const seen = new Set();
  return input.edits.map((entry, index) => {
    const label = `edits[${index}]`;
    const item = requireObject(entry, label);
    const eventId = requireString(item.eventId, `${label}.eventId`, {
      pattern: ID_RE,
      maxLength: 64,
      code: "invalid-edit",
    });
    if (seen.has(eventId)) {
      fail("duplicate-event", `ambiguous duplicate edit for event ${JSON.stringify(eventId)}`);
    }
    seen.add(eventId);
    const override = {};
    for (const [key, value] of Object.entries(item)) {
      if (key === "eventId") continue;
      override[key] = value;
    }
    const normalized = parseEventOverride(override, `${label} override`);
    return { eventId, ...normalized };
  });
}

function applyEdits(events, edits, sampleCount) {
  if (edits.length && events.length === 0) {
    fail("invalid-edit", "edits.json cannot be applied without events.json");
  }
  const byId = new Map(events.map((event) => [event.id, event]));
  for (const edit of edits) {
    const event = byId.get(edit.eventId);
    if (!event) fail("invalid-edit", `edit references unknown event ${JSON.stringify(edit.eventId)}`);
    if (event.editOverride) {
      fail("duplicate-event", `event ${edit.eventId} has both an embedded and an external edit override`);
    }
    const { eventId, ...override } = edit;
    event.editOverride = override;
  }
  const effective = new Set();
  for (const event of events) {
    const override = event.editOverride ?? {};
    const sample = override.sample ?? event.sample;
    const instrument = override.instrument ?? event.instrument;
    const articulation = override.articulation ?? event.articulation;
    if (sample >= sampleCount) {
      fail("invalid-event", `event ${event.id} resolves to sample ${sample}, outside the backing audio`);
    }
    if (!INSTRUMENT_FAMILIES.includes(instrument) || !ARTICULATIONS[instrument].includes(articulation)) {
      fail(
        "invalid-event",
        `event ${event.id} resolves to unsupported ${instrument}/${articulation}`,
      );
    }
    if (override.deleted) continue;
    const identity = `${sample}:${instrument}:${articulation}`;
    if (effective.has(identity)) {
      fail("duplicate-event", `edit makes event ${event.id} an ambiguous duplicate ${identity}`);
    }
    effective.add(identity);
  }
  return events;
}

function checkOffsets(manifest, present) {
  const { offsets } = manifest.timeline;
  const mapping = {
    backing: ENTRY.BACKING,
    drums: ENTRY.DRUMS_MIDI,
    events: ENTRY.EVENTS,
    tempo: ENTRY.TEMPO,
    edits: ENTRY.EDITS,
  };
  for (const [offsetKey, entryName] of Object.entries(mapping)) {
    if (offsets[offsetKey] !== 0 && !present.has(entryName)) {
      fail(
        "invalid-manifest",
        `manifest.timeline.offsets.${offsetKey} is set but ${entryName} is not in the package`,
      );
    }
  }
}

// ---------------------------------------------------------------------------
// Public package API
// ---------------------------------------------------------------------------

function decodeJson(name, bytes, limits) {
  const limit = name === ENTRY.MANIFEST ? limits.maxManifestBytes : limits.maxJsonBytes;
  if (bytes.length > limit) {
    fail("oversized", `${name} is ${bytes.length} bytes; the limit is ${limit}`, { entry: name });
  }
  let text;
  try {
    text = utf8Decoder.decode(bytes);
  } catch (error) {
    fail("invalid-json", `${name} is not valid UTF-8`, { entry: name, cause: error });
  }
  try {
    return JSON.parse(text);
  } catch (error) {
    fail("invalid-json", `${name} is not valid JSON: ${error.message}`, { entry: name, cause: error });
  }
}

function encodeJson(value) {
  return utf8Encoder.encode(`${JSON.stringify(value, null, 2)}\n`);
}

/**
 * Read and fully validate one `.rudimentsong` package.
 *
 * Validation order is deliberate: container and declared sizes, allowed names,
 * manifest and version, backing audio hash, WAV facts, then optional documents.
 * A failure throws `SongPackageError` and returns nothing.
 *
 * @param {Uint8Array|ArrayBuffer} input
 * @param {{limits?:object}} [options]
 * @returns {{
 *   manifest: object,
 *   backingWav: Uint8Array,
 *   drumsMidi: Uint8Array|null,
 *   events: object[],
 *   tempo: object[],
 *   edits: object[],
 * }}
 */
export function readSongPackage(input, { limits: limitOverrides } = {}) {
  const limits = limitsWith(limitOverrides);
  const entries = readZipArchive(input, { limits, allowedNames: ALLOWED_ENTRIES });
  for (const name of REQUIRED_ENTRIES) {
    if (!entries.has(name)) {
      fail("missing-entry", `song package is missing required ${name}`, { entry: name });
    }
  }
  const manifest = parseManifest(decodeJson(ENTRY.MANIFEST, entries.get(ENTRY.MANIFEST), limits), limits);
  const backingWav = entries.get(ENTRY.BACKING);
  if (backingWav.length > limits.maxEntryBytes) {
    fail("oversized", `backing.wav exceeds ${limits.maxEntryBytes} bytes`, { entry: ENTRY.BACKING });
  }
  const actualHash = sha256Hex(backingWav);
  if (actualHash !== manifest.audio.sha256) {
    fail(
      "audio-hash-mismatch",
      `backing.wav SHA-256 ${actualHash} does not match manifest.audio.sha256 ${manifest.audio.sha256}`,
      { entry: ENTRY.BACKING },
    );
  }
  const wav = parseWavHeader(backingWav);
  if (
    wav.sampleRate !== manifest.audio.sampleRate ||
    wav.channels !== manifest.audio.channels ||
    wav.sampleCount !== manifest.audio.sampleCount
  ) {
    fail(
      "audio-mismatch",
      "manifest audio facts disagree with backing.wav " +
        `(manifest ${manifest.audio.channels}ch/${manifest.audio.sampleRate}Hz/${manifest.audio.sampleCount} samples, ` +
        `wav ${wav.channels}ch/${wav.sampleRate}Hz/${wav.sampleCount} samples)`,
      { entry: ENTRY.BACKING },
    );
  }
  checkOffsets(manifest, new Set(entries.keys()));

  const drumsMidi = entries.has(ENTRY.DRUMS_MIDI)
    ? validateMidi(entries.get(ENTRY.DRUMS_MIDI), limits)
    : null;
  const events = parseEventsDocument(
    entries.has(ENTRY.EVENTS) ? decodeJson(ENTRY.EVENTS, entries.get(ENTRY.EVENTS), limits) : null,
    { sampleCount: manifest.audio.sampleCount, limits },
  );
  const tempo = parseTempoDocument(
    entries.has(ENTRY.TEMPO) ? decodeJson(ENTRY.TEMPO, entries.get(ENTRY.TEMPO), limits) : null,
    { sampleCount: manifest.audio.sampleCount, limits },
  );
  const edits = parseEditsDocument(
    entries.has(ENTRY.EDITS) ? decodeJson(ENTRY.EDITS, entries.get(ENTRY.EDITS), limits) : null,
    { limits },
  );
  applyEdits(events, edits, manifest.audio.sampleCount);

  return { manifest, backingWav, drumsMidi, events, tempo, edits };
}

/**
 * Write one `.rudimentsong` package.
 *
 * The manifest's audio facts and hash are always derived from `backingWav`;
 * `manifest` supplies the timeline, processing identity, warnings and review
 * status. Optional documents accept either their array or their full object
 * form. Only the six package entries can be written.
 *
 * @param {object} options
 * @param {Uint8Array} options.backingWav required 16-bit/float RIFF/WAVE bytes
 * @param {Uint8Array} [options.drumsMidi]
 * @param {object[]|object} [options.events]
 * @param {object[]|object} [options.tempo]
 * @param {object[]|object} [options.edits]
 * @param {object} [options.manifest] timeline, processing, warnings, reviewStatus
 * @param {object} [options.limits]
 * @returns {Uint8Array}
 */
export function writeSongPackage({
  backingWav,
  drumsMidi = null,
  events = null,
  tempo = null,
  edits = null,
  manifest = {},
  limits: limitOverrides,
} = {}) {
  const limits = limitsWith(limitOverrides);
  if (!backingWav) throw new TypeError("backingWav is required");
  const backing = asBytes(backingWav, "backingWav");
  const wav = parseWavHeader(backing);
  const audio = {
    sampleRate: wav.sampleRate,
    sampleCount: wav.sampleCount,
    channels: wav.channels,
    sha256: sha256Hex(backing),
  };
  const normalizedManifest = buildManifest(manifest, audio, limits);
  const eventsList = parseEventsDocument(events, {
    sampleCount: audio.sampleCount,
    limits,
  });
  const tempoList = parseTempoDocument(tempo, { sampleCount: audio.sampleCount, limits });
  const editsList = parseEditsDocument(edits, { limits });
  // Validate the effective events without folding external edits into the
  // serialised events.json; the reader applies edits.json on load.
  const effectiveEvents = eventsList.map((event) => ({
    ...event,
    editOverride: event.editOverride ? { ...event.editOverride } : null,
  }));
  applyEdits(effectiveEvents, editsList, audio.sampleCount);
  const midi = drumsMidi === null || drumsMidi === undefined
    ? null
    : validateMidi(asBytes(drumsMidi, "drumsMidi"), limits);

  const present = new Set([ENTRY.MANIFEST, ENTRY.BACKING]);
  if (midi) present.add(ENTRY.DRUMS_MIDI);
  if (events !== null && events !== undefined) present.add(ENTRY.EVENTS);
  if (tempo !== null && tempo !== undefined) present.add(ENTRY.TEMPO);
  if (edits !== null && edits !== undefined) present.add(ENTRY.EDITS);
  checkOffsets(normalizedManifest, present);

  const entries = [
    { name: ENTRY.MANIFEST, data: encodeJson(normalizedManifest) },
    { name: ENTRY.BACKING, data: backing },
  ];
  if (midi) entries.push({ name: ENTRY.DRUMS_MIDI, data: midi });
  if (present.has(ENTRY.EVENTS)) {
    entries.push({
      name: ENTRY.EVENTS,
      data: encodeJson({ schemaVersion: SCHEMA_VERSION, events: eventsList }),
    });
  }
  if (present.has(ENTRY.TEMPO)) {
    entries.push({
      name: ENTRY.TEMPO,
      data: encodeJson({ schemaVersion: SCHEMA_VERSION, tempo: tempoList }),
    });
  }
  if (present.has(ENTRY.EDITS)) {
    entries.push({
      name: ENTRY.EDITS,
      data: encodeJson({ schemaVersion: SCHEMA_VERSION, edits: editsList }),
    });
  }
  return writeZipArchive(entries, { limits });
}

/**
 * Transactional holder for the currently loaded package.
 *
 * `load` validates the whole input first and assigns only after it succeeds, so
 * a rejected package leaves the previous state byte-for-byte intact.
 */
export function createSongPackageStore(initial = null) {
  let state = initial;
  return {
    get state() {
      return state;
    },
    load(input, options) {
      const next = readSongPackage(input, options);
      state = next;
      return next;
    },
    clear() {
      state = null;
    },
  };
}
