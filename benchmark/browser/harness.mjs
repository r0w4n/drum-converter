#!/usr/bin/env node
/**
 * Minimal onnxruntime-web harness in headless Chromium.
 *
 * Serves the pinned ORT distribution and a work directory over localhost,
 * loads an ONNX model, runs one inference and reports backend, load time,
 * real-clock inference time, output and memory where the browser exposes it.
 * WebGPU is marked validated only if an adapter-backed session actually runs.
 */
import http from "node:http";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const BROWSER_DIR = path.dirname(fileURLToPath(import.meta.url));
const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".json": "application/json",
  ".map": "application/json",
};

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

function serveFile(root, relative, response) {
  const resolvedRoot = path.resolve(root);
  const target = path.resolve(resolvedRoot, relative);
  if (target !== resolvedRoot && !target.startsWith(resolvedRoot + path.sep)) {
    response.writeHead(403).end("forbidden");
    return;
  }
  fs.readFile(target, (error, data) => {
    if (error) {
      response.writeHead(404).end("not found");
      return;
    }
    response.writeHead(200, { "Content-Type": MIME[path.extname(target)] || "application/octet-stream" });
    response.end(data);
  });
}

function startServer(workdir, onnxPath) {
  const server = http.createServer((request, response) => {
    const url = new URL(request.url, "http://localhost");
    if (url.pathname === "/page.html") {
      serveFile(BROWSER_DIR, "page.html", response);
    } else if (url.pathname.startsWith("/ort/")) {
      serveFile(path.join(BROWSER_DIR, "node_modules", "onnxruntime-web", "dist"), url.pathname.slice(5), response);
    } else if (url.pathname === "/model.onnx") {
      serveFile(path.dirname(onnxPath), path.basename(onnxPath), response);
    } else if (url.pathname.startsWith("/work/")) {
      serveFile(workdir, url.pathname.slice(6), response);
    } else {
      response.writeHead(404).end("not found");
    }
  });
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve(server));
  });
}

export async function runHarness({
  onnxPath,
  input,
  backend = "wasm",
  chromiumPath,
  workdir,
  timeoutMs = 60000,
}) {
  const work = workdir || fs.mkdtempSync(path.join(os.tmpdir(), "drum-bench-browser-"));
  fs.mkdirSync(work, { recursive: true });
  const executablePath = findChromium(chromiumPath);
  const server = await startServer(work, onnxPath);
  const port = server.address().port;
  const browser = await puppeteer.launch({
    executablePath,
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });
  try {
    const page = await browser.newPage();
    const consoleMessages = [];
    page.on("console", (message) => consoleMessages.push(message.text()));
    page.on("pageerror", (error) => consoleMessages.push(String(error)));
    await page.goto(`http://127.0.0.1:${port}/page.html`, { waitUntil: "load", timeout: timeoutMs });
    const result = await page.evaluate(
      async ({ modelUrl, inputSpec, backendName }) => window.runModel({
        modelUrl,
        input: inputSpec,
        backend: backendName,
      }),
      { modelUrl: "/model.onnx", inputSpec: input, backendName: backend },
    );
    result.chromium = await browser.version();
    result.console = consoleMessages;
    return result;
  } finally {
    await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }
}

function parseArgs(argv) {
  const options = {};
  for (let index = 0; index < argv.length; index += 1) {
    const key = argv[index];
    if (!key.startsWith("--")) throw new Error(`unexpected argument ${key}`);
    const value = argv[index + 1];
    if (value === undefined) throw new Error(`missing value for ${key}`);
    options[key.slice(2)] = value;
    index += 1;
  }
  return options;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const options = parseArgs(process.argv.slice(2));
  if (!options.onnx) throw new Error("--onnx is required");
  const input = options.input ? JSON.parse(options.input) : { shape: [1, 4], data: [1, 2, -3, 4] };
  const result = await runHarness({
    onnxPath: path.resolve(options.onnx),
    input,
    backend: options.backend || "wasm",
    chromiumPath: options.chromium,
    workdir: options.workdir,
    timeoutMs: options.timeout ? Number(options.timeout) : 60000,
  });
  console.log(JSON.stringify(result, null, 2));
  if (!result.run_completed) process.exitCode = 1;
}
