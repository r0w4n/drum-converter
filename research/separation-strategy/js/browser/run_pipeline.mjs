// Headless-Chromium harness for the full Open-Unmix JS pipeline.
//
// Serves the pipeline module, the onnxruntime-web bundle and the fixture files
// over HTTP, opens js/browser/page.html and reports only what was measured:
// session load, real-clock pipeline timings, observable WASM memory and
// per-stage parity against the Python reference fixtures.
//
// Usage:
//   node js/browser/run_pipeline.mjs \
//     --reference-dir /tmp/os72/fixtures-4t --targets drums bass other vocals \
//     --niter 1 --repeats 3 --json-out research/separation-strategy/logs/browser-4target-3s.json

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const here = path.dirname(fileURLToPath(import.meta.url));
const jsRoot = path.resolve(here, "..");
const browserRoot = path.resolve(here, "..", "..");

function arg(name, fallback = null) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : fallback;
}
function flag(name) {
  return process.argv.includes(`--${name}`);
}

const referenceDir = arg("reference-dir");
const mixtureBin = arg("mixture-bin");
const targets = (arg("targets") || "drums").split(",").filter(Boolean);
const niter = Number(arg("niter", "0"));
const residual = flag("residual");
const wienerWinLen = Number(arg("wiener-win-len", "300"));
const repeats = Number(arg("repeats", "3"));
const threads = Number(arg("threads", "1"));
const label = arg("label", `openunmix full pipeline targets=${targets.join("+")} niter=${niter} residual=${residual}`);
const jsonOut = arg("json-out");
const chromePath = arg("chrome-path", process.env.CHROME_PATH || "/usr/bin/chromium");
const timeoutMs = Number(arg("timeout-ms", "600000"));

let meta = null;
if (referenceDir) meta = JSON.parse(fs.readFileSync(path.join(referenceDir, "meta.json"), "utf8"));

const mixturePath = mixtureBin || (referenceDir ? path.join(referenceDir, "mixture.bin") : null);
if (!mixturePath) throw new Error("--mixture-bin is required when there is no reference dir");
const mixtureBytes = fs.statSync(mixturePath).size;
const samples = mixtureBytes / 4 / (meta ? meta.channels : 2);

const models = targets.map((t) => {
  const file = path.join(referenceDir || ".", `${t}-core.onnx`);
  if (!fs.existsSync(file)) throw new Error(`missing ONNX model for ${t}: ${file}`);
  return { target: t, url: `/model/${t}-core.onnx`, file };
});

const config = {
  label,
  threads,
  targets,
  niter,
  residual,
  wiener_win_len: wienerWinLen,
  n_fft: meta ? meta.n_fft : 4096,
  n_hop: meta ? meta.n_hop : 1024,
  sample_rate: meta ? meta.sample_rate : 44100,
  channels: meta ? meta.channels : 2,
  bins: meta ? meta.bins : 2049,
  // Derive frames from the actual mixture so a --mixture-bin of a different
  // length than the reference clip is not run with the reference's frame count.
  frames: 1 + Math.floor(samples / (meta ? meta.n_hop : 1024)),
  repeats,
  models: models.map((m) => ({ target: m.target, url: m.url })),
  // Only compare against the reference fixtures when the mixture is the same
  // clip the reference was computed from (a 30 s cost run reuses the 3 s meta).
  reference: referenceDir && meta && samples === meta.samples ? true : null,
};

const mime = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".json": "application/json",
  ".onnx": "application/octet-stream",
  ".bin": "application/octet-stream",
  ".wasm": "application/wasm",
};

function streamFile(res, file) {
  if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(404);
    res.end("not found");
    return;
  }
  res.writeHead(200, { "Content-Type": mime[path.extname(file)] || "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
}

const modelByUrl = new Map(models.map((m) => [m.url, m.file]));

const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent(new URL(req.url, "http://localhost").pathname);
  if (urlPath === "/config.json") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(config));
    return;
  }
  if (urlPath === "/" || urlPath === "/page.html") return streamFile(res, path.join(here, "page.html"));
  if (urlPath === "/dsp.mjs") return streamFile(res, path.join(jsRoot, "dsp.mjs"));
  if (urlPath === "/mixture.bin") return streamFile(res, mixturePath);
  if (modelByUrl.has(urlPath)) return streamFile(res, modelByUrl.get(urlPath));
  if (urlPath.startsWith("/node_modules/")) {
    return streamFile(
      res,
      path.join(browserRoot, "node_modules", urlPath.slice("/node_modules/".length)),
    );
  }
  if (referenceDir && urlPath.startsWith("/ref/")) {
    return streamFile(res, path.join(referenceDir, urlPath.slice("/ref/".length)));
  }
  res.writeHead(404);
  res.end("not found");
});

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const port = server.address().port;

const browser = await puppeteer.launch({
  executablePath: chromePath,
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

const text = JSON.stringify(result, null, 2);
console.log(text);
if (jsonOut) {
  fs.mkdirSync(path.dirname(jsonOut), { recursive: true });
  fs.writeFileSync(jsonOut, text + "\n");
}
process.exit(result && result.run && (!result.reference || result.matches_reference) ? 0 : 1);
