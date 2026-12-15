// Headless-Chromium probe for htdemucs ONNX cost-reduction variants.
//
// Serves the current directory over HTTP, opens page_demucs.html and reports only
// what was measured: session load, real-clock inference time, parity against the
// unmodified PyTorch output, and any WASM/JS memory figure actually exposed.
//
// Configuration (environment variables), all optional:
//   MODEL      ONNX file in this directory       (default htdemucs-rewrite.onnx)
//   THREADS    ort.env.wasm.numThreads            (default 1)
//   BACKEND    "wasm" or "webgpu"                 (default wasm)
//   LABEL      human label recorded in output     (default derived from settings)
//   COOP_COEP  set to 1 to serve COOP/COEP headers (required for threaded WASM)
//   CHROME_PATH, TIMEOUT_MS
//
// WebGPU is only reported as validated when an adapter is obtained and a webgpu
// session actually runs; otherwise the fields stay false.

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import puppeteer from "puppeteer-core";

const root = process.cwd();
const model = process.env.MODEL || "htdemucs-rewrite.onnx";
const threads = Number(process.env.THREADS || "1");
const backend = process.env.BACKEND || "wasm";
const coopCoep = process.env.COOP_COEP === "1";
const chunkStart = process.env.CHUNK_START ? Number(process.env.CHUNK_START) : null;
const label = process.env.LABEL || `${model} threads=${threads} backend=${backend}`;
const timeoutMs = Number(process.env.TIMEOUT_MS || "280000");

const mime = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".json": "application/json",
  ".onnx": "application/octet-stream",
  ".bin": "application/octet-stream",
  ".wasm": "application/wasm",
};

const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent(new URL(req.url, "http://localhost").pathname);
  if (urlPath === "/config.json") {
    const headers = { "Content-Type": "application/json" };
    if (coopCoep) {
      headers["Cross-Origin-Opener-Policy"] = "same-origin";
      headers["Cross-Origin-Embedder-Policy"] = "require-corp";
      headers["Cross-Origin-Resource-Policy"] = "cross-origin";
    }
    res.writeHead(200, headers);
    res.end(JSON.stringify({ model, num_threads: threads, backend, label, chunk_start: chunkStart }));
    return;
  }
  const file = path.join(root, urlPath === "/" ? "page_demucs.html" : urlPath);
  if (!file.startsWith(root) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(404);
    res.end("not found");
    return;
  }
  const headers = { "Content-Type": mime[path.extname(file)] || "application/octet-stream" };
  if (coopCoep) {
    headers["Cross-Origin-Opener-Policy"] = "same-origin";
    headers["Cross-Origin-Embedder-Policy"] = "require-corp";
    headers["Cross-Origin-Resource-Policy"] = "cross-origin";
  }
  res.writeHead(200, headers);
  fs.createReadStream(file).pipe(res);
});

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const port = server.address().port;

const gpu = backend === "webgpu";
const args = ["--no-sandbox", "--disable-dev-shm-usage", "--enable-precise-memory-info"];
if (gpu) {
  args.push("--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=swiftshader");
} else {
  args.push("--disable-gpu");
}

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH || "/usr/bin/chromium",
  headless: true,
  args,
});

let result;
try {
  const page = await browser.newPage();
  page.on("console", (msg) => console.error(`PAGE CONSOLE: ${msg.text()}`));
  page.on("pageerror", (err) => console.error(`PAGE ERROR: ${err.message}`));
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "load" });
  await page.waitForFunction("window.__result !== undefined", { timeout: timeoutMs });
  result = await page.evaluate(() => window.__result);
  result.cdp_metrics = await page.metrics();
} finally {
  await browser.close();
  server.close();
}

console.log(JSON.stringify(result, null, 2));
const ok = result && result.run && (result.chunked
  ? result.chunks_completed === result.chunks_planned
  : result.matches_reference);
process.exit(ok ? 0 : 1);
