// Headless-Chromium WASM probe for the exported Open-Unmix drums model.
//
// Serves the working directory over HTTP, opens page_openunmix.html and reports
// only what was measured: session load, real-clock inference repeats, parity
// against the PyTorch reference, and observable WASM memory.
//
// Configuration (environment variables), all optional:
//   MODEL      ONNX file in this directory       (default openunmix-drums.onnx)
//   THREADS    ort.env.wasm.numThreads            (default 1)
//   LABEL      human label recorded in output
//   CHROME_PATH, TIMEOUT_MS

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import puppeteer from "puppeteer-core";

const root = process.cwd();
const model = process.env.MODEL || "openunmix-drums.onnx";
const threads = Number(process.env.THREADS || "1");
const label = process.env.LABEL || `${model} threads=${threads} backend=wasm`;
const timeoutMs = Number(process.env.TIMEOUT_MS || "120000");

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
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ model, num_threads: threads, backend: "wasm", label }));
    return;
  }
  const file = path.join(root, urlPath === "/" ? "page_openunmix.html" : urlPath);
  if (!file.startsWith(root) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(404);
    res.end("not found");
    return;
  }
  res.writeHead(200, { "Content-Type": mime[path.extname(file)] || "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
});

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const port = server.address().port;

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH || "/usr/bin/chromium",
  headless: true,
  args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu", "--enable-precise-memory-info"],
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
process.exit(result && result.run && result.matches_reference ? 0 : 1);
