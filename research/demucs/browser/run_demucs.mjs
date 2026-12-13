// Headless-Chromium probe for the rewritten htdemucs ONNX graph.
//
// Serves the current directory over HTTP, opens page_demucs.html and reports
// only what was measured: WASM session load, real-clock inference time, the
// parity against the unmodified PyTorch output and the JS heap where exposed.
// WebGPU is never requested and therefore remains unvalidated.
//
// Usage (from a directory containing node_modules, htdemucs-rewrite.onnx,
// input.bin, reference.bin, meta.json, page_demucs.html):
//   node run_demucs.mjs

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import puppeteer from "puppeteer-core";

const root = process.cwd();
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
  const file = path.join(root, urlPath === "/" ? "page_demucs.html" : urlPath);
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
  args: [
    "--no-sandbox",
    "--disable-dev-shm-usage",
    "--disable-gpu",
    "--enable-precise-memory-info",
  ],
});

let result;
try {
  const page = await browser.newPage();
  page.on("console", (msg) => console.error(`PAGE CONSOLE: ${msg.text()}`));
  page.on("pageerror", (err) => console.error(`PAGE ERROR: ${err.message}`));
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "load" });
  await page.waitForFunction("window.__result !== undefined", { timeout: 280000 });
  result = await page.evaluate(() => window.__result);
  result.cdp_metrics = await page.metrics();
} finally {
  await browser.close();
  server.close();
}

console.log(JSON.stringify(result, null, 2));
process.exit(result && result.run && result.matches_reference ? 0 : 1);
