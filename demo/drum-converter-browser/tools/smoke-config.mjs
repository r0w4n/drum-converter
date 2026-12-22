// Pure helpers for tools/browser_smoke.mjs.
//
// Kept in their own module so the prerequisite and download checks can be unit
// tested without Chromium, ONNX models or model weights.

/**
 * Decide whether the smoke test may run.
 *
 * @param {object} options
 * @param {boolean} options.nodeModules installed dependencies are present
 * @param {Array<{label: string, path: string, present: boolean}>} options.models
 * @param {boolean} options.allowMissingModels run the model-free checks only
 * @returns {{ok: boolean, mode: string|null, missing: string[], error: string|null}}
 */
export function prerequisiteState({ nodeModules, models, allowMissingModels = false }) {
  const missing = models.filter((model) => !model.present).map((model) => `${model.label} (${model.path})`);
  if (!nodeModules) {
    return {
      ok: false,
      mode: null,
      missing,
      error: "dependencies are missing. Run `npm install` in demo/drum-converter-browser first.",
    };
  }
  if (missing.length && !allowMissingModels) {
    return {
      ok: false,
      mode: null,
      missing,
      error:
        `missing local model(s): ${missing.join(", ")}. Export them as described in README.md, ` +
        "or pass --allow-missing-models to run only the model-free checks.",
    };
  }
  return {
    ok: true,
    mode: missing.length ? "partial (--allow-missing-models)" : "full",
    missing,
    error: null,
  };
}

/**
 * Check one download produced by the page.
 *
 * @param {{download?: string, bytes?: number, magic?: string, format?: string}} entry
 * @param {{extension: string, magic: string, format?: string}} expected
 * @returns {string[]} human-readable problems; empty when the download is valid
 */
export function downloadProblems(entry, { extension, magic, format }) {
  const problems = [];
  if (!entry?.download?.endsWith(extension)) {
    problems.push(`download name does not end with ${extension}`);
  }
  if (!(entry?.bytes > 0)) problems.push("download is empty");
  if (entry?.magic !== magic) problems.push(`expected ${magic} signature`);
  if (format && entry?.format !== format) problems.push(`expected ${format} format tag`);
  return problems;
}

/**
 * Normalise a deployed base URL (for example the GitHub Pages project site).
 *
 * The returned `origin` always ends with "/" so it can be used as a prefix for
 * same-origin request checks. A path without a trailing slash is treated as a
 * directory, matching how the page is served.
 *
 * @param {string} value
 * @returns {{baseUrl: string, origin: string}}
 */
export function resolveBaseUrl(value) {
  const url = new URL(value);
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error(`base URL must be http(s), got ${url.protocol}`);
  }
  url.hash = "";
  url.search = "";
  if (!url.pathname.endsWith("/")) url.pathname += "/";
  return { baseUrl: url.href, origin: `${url.origin}/` };
}

/**
 * Network privacy problems for one browser run.
 *
 * Every request must stay on the origin that served the page (or be a blob/data
 * URL created in the page), must not carry a request body, and must be a plain
 * GET or HEAD. That is the evidence that audio and models were not uploaded and
 * that no remote inference service was contacted.
 *
 * @param {Array<{url: string, method?: string, hasBody?: boolean}>} requests
 * @param {string} origin page origin, with a trailing slash
 * @returns {string[]}
 */
export function networkProblems(requests, origin) {
  const problems = [];
  for (const request of requests) {
    const local =
      request.url.startsWith(origin) ||
      request.url.startsWith("blob:") ||
      request.url.startsWith("data:");
    const method = request.method || "GET";
    const reasons = [];
    if (!local) reasons.push("not same-origin");
    if (request.hasBody) reasons.push("has a request body");
    if (method !== "GET" && method !== "HEAD") reasons.push(`method ${method}`);
    if (reasons.length) problems.push(`${method} ${request.url} (${reasons.join(", ")})`);
  }
  return problems;
}

/**
 * The onset table renders at most 500 rows. Return the expected row count from
 * the summary text, or null when the summary cannot be parsed.
 */
export function expectedOnsetRows(summary) {
  const stem = /(\d+) onsets on the drum stem/.exec(summary || "");
  if (!stem) return null;
  // The mixture pass only exists on the explicit comparison path.
  const mixture = /(\d+) on the mixture/.exec(summary || "");
  return Math.min(500, Number(stem[1]) + (mixture ? Number(mixture[1]) : 0));
}
