#!/usr/bin/env node
/**
 * Real-clock onnxruntime-web harness for the ADTOF ONNX model.
 *
 * Serves the pinned ORT distribution, the exported model and a fixture
 * directory over localhost, then opens research/adtof/browser/index.html in
 * headless Chromium. The page measures session load, inference latency and
 * WebAssembly.Memory for several input lengths with warm-up and repeats.
 *
 * Usage (node_modules may live outside the checkout):
 *   node run_browser.mjs \
 *     --model /tmp/adtof_frame_rnn.onnx \
 *     --fixtures /tmp/adtof-fixtures \
 *     --node-modules /tmp/adtof-browser-deps/node_modules \
 *     --threads 1 --backend wasm [--coop-coep] [--label name]
 *
 * --coop-coep serves COOP/COEP headers, which threaded WASM needs. Without it
 * numThreads > 1 cannot use SharedArrayBuffer. WebGPU is only validated when an
 * adapter-backed session actually runs.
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

function serveFile(root, relative, response, extraHeaders) {
  const resolvedRoot = path.resolve(root);
  const target = path.resolve(resolvedRoot, relative);
  if (target !== resolvedRoot && !target.startsWith(resolvedRoot + path.sep)) {
    response.writeHead(403, extraHeaders).end("forbidden");
    return;
  }
  fs.readFile(target, (error, data) => {
    if (error) {
      if (process.env.ADTOF_DEBUG) console.error(`404: ${target} (${error.code})`);
      response.writeHead(404, extraHeaders).end("not found");
      return;
    }
    response.writeHead(200, {
      ...extraHeaders,
      "Content-Type": MIME[path.extname(target)] || "application/octet-stream",
    });
    response.end(data);
  });
}

function startServer({ onnxPath, fixturesDir, nodeModules, config, coopCoep }) {
  const ortDist = path.join(nodeModules, "onnxruntime-web", "dist");
  const isolationHeaders = coopCoep
    ? {
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Embedder-Policy": "require-corp",
        "Cross-Origin-Resource-Policy": "cross-origin",
      }
    : {};
  const server = http.createServer((request, response) => {
    const url = new URL(request.url, "http://localhost");
    const pathname = decodeURIComponent(url.pathname);
    if (process.env.ADTOF_DEBUG) console.error(`request: ${pathname}`);
    if (pathname === "/config.json") {
      response.writeHead(200, { ...isolationHeaders, "Content-Type": "application/json" });
      response.end(JSON.stringify(config));
    } else if (pathname === "/" || pathname === "/index.html") {
      serveFile(BROWSER_DIR, "index.html", response, isolationHeaders);
    } else if (pathname.startsWith("/ort/")) {
      serveFile(ortDist, pathname.slice(5), response, isolationHeaders);
    } else if (pathname === "/model.onnx") {
      serveFile(path.dirname(onnxPath), path.basename(onnxPath), response, isolationHeaders);
    } else if (pathname.startsWith("/fixtures/")) {
      serveFile(fixturesDir, pathname.slice(10), response, isolationHeaders);
    } else {
      response.writeHead(404, isolationHeaders).end("not found");
    }
  });
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve(server));
  });
}

function findChromium(explicit) {
  const candidates = [
    explicit,
    process.env.CHROME_PATH,
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
  ].filter(Boolean);
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  throw new Error(`no Chromium executable found (tried ${candidates.join(", ")})`);
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  if (!options.model) throw new Error("--model is required");
  if (!options.fixtures) throw new Error("--fixtures is required");
  const nodeModules = path.resolve(
    options["node-modules"] || process.env.NODE_MODULES_DIR || process.cwd(),
  );
  const require = createRequire(path.join(nodeModules, "noop.cjs"));
  const puppeteer = require("puppeteer-core");

  const onnxPath = path.resolve(options.model);
  const fixturesDir = path.resolve(options.fixtures);
  const threads = Number(options.threads || "1");
  const backend = options.backend || "wasm";
  const coopCoep = options["coop-coep"] === true;
  const repeats = Number(options.repeats || "3");
  const warmup = Number(options.warmup || "1");
  const lengths = String(options.lengths || "400,3000,18000")
    .split(",")
    .map((value) => Number(value.trim()))
    .filter((value) => Number.isFinite(value));
  const timeoutMs = Number(options.timeout || "300000");
  const label = options.label || `threads=${threads} backend=${backend} coop_coep=${coopCoep}`;
  const config = { label, threads, backend, repeats, warmup, lengths };

  const server = await startServer({
    onnxPath,
    fixturesDir,
    nodeModules,
    config,
    coopCoep,
  });
  const port = server.address().port;
  const executablePath = findChromium(options.chrome);

  const args = ["--no-sandbox", "--disable-dev-shm-usage", "--enable-precise-memory-info"];
  if (backend === "webgpu") {
    args.push("--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=swiftshader");
  } else {
    args.push("--disable-gpu");
  }

  const browser = await puppeteer.launch({ executablePath, headless: true, args });
  const output = { label, threads, backend, coop_coep: coopCoep };
  try {
    const page = await browser.newPage();
    const consoleMessages = [];
    page.on("console", (message) => consoleMessages.push(message.text()));
    page.on("pageerror", (error) => consoleMessages.push(String(error)));
    await page.goto(`http://127.0.0.1:${port}/index.html`, {
      waitUntil: "load",
      timeout: timeoutMs,
    });
    await page.waitForFunction("window.__result !== undefined", { timeout: timeoutMs });
    output.chromium = await browser.version();
    output.result = await page.evaluate(() => window.__result);
    output.cdp_metrics = await page.metrics();
    output.console = consoleMessages;
  } finally {
    await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }

  console.log(JSON.stringify(output, null, 2));
  const ok = output.result && output.result.status === "ok";
  process.exit(ok ? 0 : 1);
}

main().catch((error) => {
  console.error(String(error && error.stack ? error.stack : error));
  process.exit(1);
});
