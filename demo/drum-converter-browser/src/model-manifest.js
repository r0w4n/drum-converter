// Model identity manifest and integrity checks.
//
// Weights are never committed or redistributed by this repository. The page
// therefore accepts local ONNX files (selected by the user, never uploaded) and
// only creates an inference session after the bytes match the SHA-256 recorded
// in a local manifest. The manifest contains identities and licence notes, not
// weights, so it is safe to serve statically.

export const MODEL_MANIFEST_URL = "./model/manifest.json";
export const MODEL_MANIFEST_VERSION = 1;
export const MODEL_ROLES = Object.freeze(["drums", "adtof"]);

export class ModelIntegrityError extends Error {
  constructor(message, { role, expected = null, actual = null, code = "mismatch" } = {}) {
    super(message);
    this.name = "ModelIntegrityError";
    this.role = role;
    this.expected = expected;
    this.actual = actual;
    this.code = code;
  }
}

const SHA256_RE = /^[0-9a-f]{64}$/;

function requireRole(role) {
  if (!MODEL_ROLES.includes(role)) {
    throw new Error(`unknown model role ${JSON.stringify(role)}; expected one of ${MODEL_ROLES.join(", ")}`);
  }
}

/**
 * Parse and validate a model manifest.
 *
 * Shape:
 *   {
 *     "version": 1,
 *     "models": {
 *       "drums": { "sha256": "<64 hex>", "bytes": 123, "label": "...", "licence": "..." },
 *       "adtof": { "sha256": "<64 hex>", "label": "...", "licence": "..." }
 *     }
 *   }
 *
 * Unknown roles are rejected so a typo cannot silently disable a check.
 *
 * @param {string|object} input JSON text or an already parsed value
 * @returns {{version:number, models:Record<string, object>}}
 */
export function parseModelManifest(input) {
  let value = input;
  if (typeof input === "string") {
    try {
      value = JSON.parse(input);
    } catch (error) {
      throw new ModelIntegrityError(`model manifest is not valid JSON: ${error.message}`, {
        code: "invalid-manifest",
      });
    }
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new ModelIntegrityError("model manifest must be a JSON object", {
      code: "invalid-manifest",
    });
  }
  if (value.version !== MODEL_MANIFEST_VERSION) {
    throw new ModelIntegrityError(
      `model manifest version must be ${MODEL_MANIFEST_VERSION}, got ${JSON.stringify(value.version)}`,
      { code: "invalid-manifest" },
    );
  }
  if (!value.models || typeof value.models !== "object" || Array.isArray(value.models)) {
    throw new ModelIntegrityError("model manifest needs a 'models' object", {
      code: "invalid-manifest",
    });
  }
  const models = {};
  for (const [role, entry] of Object.entries(value.models)) {
    if (!MODEL_ROLES.includes(role)) {
      throw new ModelIntegrityError(
        `model manifest has unknown role ${JSON.stringify(role)}; expected ${MODEL_ROLES.join(" or ")}`,
        { role, code: "invalid-manifest" },
      );
    }
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
      throw new ModelIntegrityError(`model manifest entry for ${role} must be an object`, {
        role,
        code: "invalid-manifest",
      });
    }
    const sha256 = String(entry.sha256 || "").toLowerCase();
    if (!SHA256_RE.test(sha256)) {
      throw new ModelIntegrityError(
        `model manifest entry for ${role} needs a 64-character lowercase hex sha256`,
        { role, code: "invalid-manifest" },
      );
    }
    if (entry.bytes !== undefined && !(Number.isInteger(entry.bytes) && entry.bytes >= 0)) {
      throw new ModelIntegrityError(`model manifest entry for ${role} has an invalid byte size`, {
        role,
        code: "invalid-manifest",
      });
    }
    models[role] = { ...entry, sha256 };
  }
  return { ...value, models };
}

/**
 * Fetch a manifest from a static path. A missing manifest is not fatal here:
 * the caller decides whether it can run without integrity information.
 *
 * @returns {Promise<{manifest: object|null, status: number, url: string}>}
 */
export async function loadModelManifest({
  url = MODEL_MANIFEST_URL,
  fetchImpl = fetch,
  signal,
} = {}) {
  const response = await fetchImpl(url, { signal, cache: "no-store" });
  if (response.status === 404 || !response.ok) {
    return { manifest: null, status: response.status, url };
  }
  return { manifest: parseModelManifest(await response.text()), status: response.status, url };
}

/** SHA-256 of bytes as lowercase hex. */
export async function sha256Hex(bytes, { subtle = globalThis.crypto?.subtle } = {}) {
  if (!subtle?.digest) {
    throw new ModelIntegrityError(
      "SHA-256 is unavailable: this browser needs Web Crypto (crypto.subtle) over a secure context (https or localhost)",
      { code: "no-crypto" },
    );
  }
  const data = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const digest = new Uint8Array(await subtle.digest("SHA-256", data));
  return [...digest].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

/**
 * Verify bytes against one manifest entry before any session is created.
 *
 * @param {ArrayBuffer|Uint8Array} bytes
 * @param {object|null|undefined} expected manifest entry for this role
 * @param {{role:string, label?:string, manifestUrl?:string, subtle?:object}} options
 * @returns {Promise<{sha256:string, bytes:number}>}
 */
export async function verifyModelIdentity(
  bytes,
  expected,
  { role, label = role, manifestUrl = MODEL_MANIFEST_URL, subtle } = {},
) {
  requireRole(role);
  const size = bytes?.byteLength ?? bytes?.length ?? 0;
  if (!expected?.sha256) {
    throw new ModelIntegrityError(
      `No integrity entry for the ${label} model in ${manifestUrl}. ` +
        "Generate a local manifest from your exported ONNX files with " +
        `\`node tools/model-manifest.mjs --${role} <file.onnx> --out model/manifest.json\` ` +
        "and reload. Weights are not distributed with this repository.",
      { role, code: "missing-entry" },
    );
  }
  if (expected.bytes !== undefined && expected.bytes !== size) {
    throw new ModelIntegrityError(
      `The ${label} model has ${size} bytes but the manifest expects ${expected.bytes}. ` +
        "Re-export it, or regenerate the manifest if you intentionally changed the model.",
      { role, expected: expected.sha256, code: "size-mismatch" },
    );
  }
  const actual = await sha256Hex(bytes, { subtle });
  if (actual !== expected.sha256) {
    throw new ModelIntegrityError(
      `The ${label} model checksum does not match ${manifestUrl}: ` +
        `expected ${expected.sha256}, got ${actual}. ` +
        "Re-export the model or regenerate the manifest; the file is not loaded.",
      { role, expected: expected.sha256, actual, code: "mismatch" },
    );
  }
  return { sha256: actual, bytes: size };
}
