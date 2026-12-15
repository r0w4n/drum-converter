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
 * The onset table renders at most 500 rows. Return the expected row count from
 * the summary text, or null when the summary cannot be parsed.
 */
export function expectedOnsetRows(summary) {
  const match = /(\d+) onsets on the drum stem.*?(\d+) on the mixture/.exec(summary || "");
  return match ? Math.min(500, Number(match[1]) + Number(match[2])) : null;
}
