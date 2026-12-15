#!/usr/bin/env node
/**
 * Cross-browser onnxruntime-web compatibility matrix for the ADTOF ONNX model.
 *
 * Serves the pinned ORT distribution, the exported model and the deterministic
 * fixtures over localhost, then opens research/adtof/browser/index.html in
 * Chromium, Firefox and WebKit through Playwright. For each browser it records
 * the exact browser version, page load, WASM instantiation, session creation,
 * inference success, output parity against the Python ONNX Runtime reference,
 * real-clock inference time, observable WASM memory and a classification for
 * any failure.
 *
 * Usage (node_modules and Playwright browsers may live outside the checkout):
 *   node run_browser_matrix.mjs \
 *     --model /tmp/adtof_frame_rnn.onnx \
 *     --fixtures /tmp/adtof-fixtures \
 *     --node-modules /tmp/adtof-browser-deps/node_modules \
 *     [--browsers chromium,firefox,webkit] [--lengths 400,3000] \
 *     [--repeats 3] [--warmup 1] [--out /tmp/matrix.json] \
 *     [--chromium-path /usr/bin/chromium] [--timeout 180000] [--strict]
 *
 * In a constrained container, set PLAYWRIGHT_BROWSERS_PATH to the downloaded
 * browser directory and PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1 so a
 * missing native library is reported as a launch failure instead of aborting
 * the whole matrix. A browser that cannot launch is recorded, not hidden.
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const BROWSER_DIR = path.dirname(fileURLToPath(import.meta.url));
const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".bin": "application/octet-stream",
  ".json": "application/json",
  ".map": "application/json",
};

function parseArgs(argv) {
  const options = {};
  for (let index = 0; index < argv.length; index += 1) {
    const key = argv[index];
    if (!key.startsWith("--")) throw new Error(`unexpected argument ${key}`);
    const next = argv[index + 1];
    if (next === undefined || next.startsWith("--")) {
      options[key.slice(2)] = true;
    } else {
      options[key.slice(2)] = next;
      index += 1;
    }
  }
  return options;
}

function serveFile(root, relative, response) {
  const resolvedRoot = path.resolve(root);
  const target = path.resolve(resolvedRoot, relative);
  if (target !== resolvedRoot && !target.startsWith(resolvedRoot + path.sep)) {
    response.writeHead(403).end("forbidden");
    return;
  }
  fs.readFile(target, (error, data) => {
    if (error) {
      if (process.env.ADTOF_DEBUG) console.error(`404: ${target} (${error.code})`);
      response.writeHead(404).end("not found");
      return;
    }
    response.writeHead(200, {
      "Content-Type": MIME[path.extname(target)] || "application/octet-stream",
    });
    response.end(data);
  });
}

function startServer({ onnxPath, fixturesDir, nodeModules, config }) {
  const ortDist = path.join(nodeModules, "onnxruntime-web", "dist");
  const server = http.createServer((request, response) => {
    const url = new URL(request.url, "http://localhost");
    const pathname = decodeURIComponent(url.pathname);
    if (process.env.ADTOF_DEBUG) console.error(`request: ${pathname}`);
    if (pathname === "/config.json") {
      response.writeHead(200, { "Content-Type": "application/json" });
      response.end(JSON.stringify(config));
    } else if (pathname === "/" || pathname === "/index.html") {
      serveFile(BROWSER_DIR, "index.html", response);
    } else if (pathname.startsWith("/ort/")) {
      serveFile(ortDist, pathname.slice(5), response);
    } else if (pathname === "/model.onnx") {
      serveFile(path.dirname(onnxPath), path.basename(onnxPath), response);
    } else if (pathname.startsWith("/fixtures/")) {
      serveFile(fixturesDir, pathname.slice(10), response);
    } else {
      response.writeHead(404).end("not found");
    }
  });
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve(server));
  });
}

function message(error) {
  return String(error && error.message ? error.message : error);
}

/** Group a failure by cause so the matrix distinguishes environment from engine. */
function classify(text) {
  const value = String(text || "");
  if (/cannot open shared object|error while loading shared libraries|missing dependencies/i.test(value)) {
    return "environment-missing-native-library";
  }
  if (/timed? ?out|Timeout/i.test(value)) return "timeout";
  if (/SharedArrayBuffer|numThreads|thread/i.test(value)) return "threading";
  if (/out of memory|OOM|RangeError|memory/i.test(value)) return "memory";
  if (/WebAssembly|wasm/i.test(value)) return "wasm";
  if (/onnxruntime|ort\./i.test(value)) return "ort-web";
  return "unknown";
}

function summarize(result) {
  if (!result) {
    return {
      page_load: "failed",
      wasm: "not reached",
      session: "not reached",
      inference: "not reached",
      parity_max_abs_diff: null,
      overall: "fail",
    };
  }
  const lengths = Array.isArray(result.lengths) ? result.lengths : [];
  const session = typeof result.load_ms === "number";
  const inference = lengths.length > 0 && lengths.every((entry) => typeof entry.median_ms === "number");
  const parity = lengths.length
    ? Math.max(...lengths.map((entry) => entry.max_abs_diff))
    : null;
  const capabilities = result.capabilities || {};
  return {
    page_load: "ok",
    wasm: session ? "ok" : capabilities.webAssembly === false ? "unavailable" : "session failed",
    session: session ? "ok" : "failed",
    inference: inference ? "ok" : "failed",
    parity_max_abs_diff: parity,
    overall:
      result.status === "ok" && inference && parity !== null && parity <= 1e-4
        ? "pass"
        : "fail",
  };
}

const ENGINES = {
  chromium: {
    engine: "Blink",
    launch: (type, options) =>
      type.launch({
        headless: true,
        ...(options.chromiumPath ? { executablePath: options.chromiumPath } : {}),
        args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
      }),
  },
  firefox: { engine: "Gecko", launch: (type) => type.launch({ headless: true }) },
  webkit: { engine: "WebKit", launch: (type) => type.launch({ headless: true }) },
};

async function runBrowser(name, browserType, options, port, playwrightVersion) {
  const entry = {
    browser: name,
    engine: ENGINES[name].engine,
    attempted: true,
    playwright_version: playwrightVersion,
    browser_version: null,
    launch: { status: "ok", error: null, classification: null },
    result: null,
    console: [],
    page_errors: [],
  };

  let browser;
  try {
    browser = await ENGINES[name].launch(browserType, options);
  } catch (error) {
    entry.launch = {
      status: "failed",
      error: message(error),
      classification: classify(error),
    };
    entry.summary = summarize(null);
    return entry;
  }

  entry.browser_version = browser.version();
  const consoleMessages = [];
  const pageErrors = [];
  try {
    const page = await browser.newPage();
    page.on("console", (item) => consoleMessages.push({ type: item.type(), text: item.text() }));
    page.on("pageerror", (error) => pageErrors.push(String(error)));
    await page.goto(`http://127.0.0.1:${port}/index.html`, {
      waitUntil: "load",
      timeout: options.timeout,
    });
    await page.waitForFunction("window.__result !== undefined", null, {
      timeout: options.timeout,
    });
    entry.result = await page.evaluate(() => window.__result);
  } catch (error) {
    entry.navigation_error = {
      error: message(error),
      classification: classify(error),
    };
  } finally {
    await browser.close();
    entry.console = consoleMessages;
    entry.page_errors = pageErrors;
  }

  entry.summary = summarize(entry.result);
  if (!entry.result && entry.navigation_error) {
    entry.summary.classification = entry.navigation_error.classification;
  } else if (entry.result && entry.result.status !== "ok") {
    entry.summary.classification = classify(entry.result.message);
  }
  return entry;
}

function cell(value) {
  if (value === null || value === undefined || value === "") return "n/a";
  return String(value).replaceAll("|", "\\|");
}

function printMatrix(entries, reference, ortVersion) {
  console.log(
    `onnxruntime-web ${ortVersion}; Python ONNX Runtime reference ${reference.onnxruntime}; ` +
      `Playwright ${entries[0] ? entries[0].playwright_version : "n/a"}`,
  );
  console.log();
  console.log(
    "| Browser | Version | Page load | WASM | Session | Inference | Parity max abs diff | " +
      "400 median ms | 3000 median ms | WASM MiB after load | Classification |",
  );
  console.log(
    "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
  );
  for (const entry of entries) {
    const summary = entry.summary || {};
    const result = entry.result || {};
    const lengths = result.lengths || [];
    const byFrames = Object.fromEntries(lengths.map((item) => [item.frames, item]));
    const memoryBytes = result.memory_after_load && result.memory_after_load.wasm_bytes;
    const python = reference.python || {};
    const median = (frames) => {
      const item = byFrames[frames];
      if (!item) return "n/a";
      const ratio = python[frames] ? ` (${(item.median_ms / python[frames].median_ms).toFixed(1)}x Python)` : "";
      return `${item.median_ms.toFixed(1)}${ratio}`;
    };
    console.log(
      `| ${entry.browser} | ${cell(entry.browser_version)} | ${cell(summary.page_load)} | ` +
        `${cell(summary.wasm)} | ${cell(summary.session)} | ${cell(summary.inference)} | ` +
        `${summary.parity_max_abs_diff === null || summary.parity_max_abs_diff === undefined ? "n/a" : summary.parity_max_abs_diff.toExponential(2)} | ` +
        `${median(400)} | ${median(3000)} | ` +
        `${memoryBytes ? (memoryBytes / (1024 * 1024)).toFixed(1) : "n/a"} | ` +
        `${cell(entry.launch.classification || summary.classification || (summary.overall === "pass" ? "none" : "unknown"))} |`,
    );
  }
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  if (!options.model) throw new Error("--model is required");
  if (!options.fixtures) throw new Error("--fixtures is required");
  const nodeModules = path.resolve(
    options["node-modules"] || process.env.NODE_MODULES_DIR || process.cwd(),
  );
  const require = createRequire(path.join(nodeModules, "noop.cjs"));
  const playwright = require("playwright");
  const playwrightVersion = require("playwright/package.json").version;

  const onnxPath = path.resolve(options.model);
  const fixturesDir = path.resolve(options.fixtures);
  const reference = JSON.parse(fs.readFileSync(path.join(fixturesDir, "reference.json"), "utf8"));
  const browsers = String(options.browsers || "chromium,firefox,webkit")
    .split(",")
    .map((value) => value.trim())
    .filter(Boolean);
  for (const name of browsers) {
    if (!ENGINES[name]) throw new Error(`unknown browser ${name} (expected chromium, firefox or webkit)`);
  }
  const lengths = String(options.lengths || "400,3000")
    .split(",")
    .map((value) => Number(value.trim()))
    .filter((value) => Number.isFinite(value));
  const ortPackage = JSON.parse(
    fs.readFileSync(path.join(nodeModules, "onnxruntime-web", "package.json"), "utf8"),
  );
  const config = {
    label: options.label || `matrix ${browsers.join("/")} wasm threads=1`,
    threads: 1,
    backend: "wasm",
    repeats: Number(options.repeats || "3"),
    warmup: Number(options.warmup || "1"),
    lengths,
    ort_version: ortPackage.version,
  };
  const launchOptions = {
    chromiumPath: options["chromium-path"] || process.env.CHROME_PATH,
    timeout: Number(options.timeout || "180000"),
  };

  const server = await startServer({ onnxPath, fixturesDir, nodeModules, config });
  const port = server.address().port;
  const entries = [];
  try {
    for (const name of browsers) {
      process.stderr.write(`running ${name}...\n`);
      entries.push(await runBrowser(name, playwright[name], launchOptions, port, playwrightVersion));
    }
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }

  const ortVersion = entries
    .map((entry) => entry.result && entry.result.ort_version)
    .find(Boolean) || "unknown";
  const output = {
    generated_at: new Date().toISOString(),
    label: config.label,
    playwright_version: playwrightVersion,
    onnxruntime_web_version: ortVersion,
    reference,
    browsers: entries,
  };
  if (options.out) fs.writeFileSync(path.resolve(options.out), JSON.stringify(output, null, 2));
  printMatrix(entries, reference, ortVersion);

  const anyPassed = entries.some((entry) => entry.summary && entry.summary.overall === "pass");
  const allPassed = entries.every((entry) => entry.summary && entry.summary.overall === "pass");
  process.exitCode = anyPassed && (!options.strict || allPassed) ? 0 : 1;
}

main().catch((error) => {
  console.error(String(error && error.stack ? error.stack : error));
  process.exit(1);
});
