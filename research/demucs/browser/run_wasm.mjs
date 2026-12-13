// Headless-Chromium probe for onnxruntime-web WASM.
//
// This runs a tiny deterministic ONNX model (not Demucs), because htdemucs could
// not be exported to ONNX. It reports only what was measured: whether the WASM
// backend loaded and ran, its latency, and whether WebGPU was even exposed by the
// browser. Do not read this as a Demucs browser-compatibility result.
//
// Usage (from a directory containing node_modules, tiny.onnx, page.html):
//   node run_wasm.mjs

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
  ".wasm": "application/wasm",
};

const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent(new URL(req.url, "http://localhost").pathname);
  const file = path.join(root, urlPath === "/" ? "page.html" : urlPath);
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
  args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
});

let result;
try {
  const page = await browser.newPage();
  page.on("console", (msg) => console.error(`PAGE CONSOLE: ${msg.text()}`));
  page.on("pageerror", (err) => console.error(`PAGE ERROR: ${err.message}`));
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "load" });
  await page.waitForFunction("window.__result !== undefined", { timeout: 60000 });
  result = await page.evaluate(() => window.__result);
} finally {
  await browser.close();
  server.close();
}

console.log(JSON.stringify(result, null, 2));
process.exit(result && result.run && result.matches_expected ? 0 : 1);
