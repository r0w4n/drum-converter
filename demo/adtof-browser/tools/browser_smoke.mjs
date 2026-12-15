#!/usr/bin/env node
// Browser smoke test for the demo. Requires `npm install` (onnxruntime-web and
// puppeteer-core) and a local model at model/adtof.onnx plus the generated
// inference reference. It starts tools/serve.mjs, drives headless Chromium and
// checks:
//   1. ONNX inference parity against the Python ONNX Runtime reference
//   2. the full page flow: upload WAV -> decode -> features -> inference -> MIDI
//
// Usage: node tools/browser_smoke.mjs [--port 8099] [--chrome /usr/bin/chromium]
// Exits non-zero on failure; prints "skipped" (exit 0) when the model is absent.

import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import puppeteer from "puppeteer-core";

const here = fileURLToPath(new URL("..", import.meta.url));
const args = process.argv.slice(2);
const option = (name, fallback) => {
  const index = args.indexOf(`--${name}`);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
};
const port = Number(option("port", 8099));
const seconds = Number(option("seconds", 1));
const chrome = option("chrome", process.env.CHROME_PATH || "/usr/bin/chromium");
const modelPath = join(here, "model", "adtof.onnx");
const referencePath = join(here, "test", "fixtures", "inference-reference.json");

if (!existsSync(modelPath) || !existsSync(referencePath)) {
  console.log(
    `skipped: ${modelPath} and ${referencePath} are required (see README; both are gitignored)`,
  );
  process.exit(0);
}

function makeWav(seconds = 1, sampleRate = 44100) {
  const length = seconds * sampleRate;
  const data = Buffer.alloc(length * 2);
  for (let n = 0; n < length; n++) {
    let value =
      0.4 * Math.sin((2 * Math.PI * 220 * n) / sampleRate) +
      0.25 * Math.sin((2 * Math.PI * 1234.5 * n) / sampleRate);
    if (n % 1500 === 0) value += 0.8;
    data.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(value * 32767))), n * 2);
  }
  const header = Buffer.alloc(44);
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + data.length, 4);
  header.write("WAVE", 8);
  header.write("fmt ", 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20); // PCM
  header.writeUInt16LE(1, 22); // mono
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(data.length, 40);
  return Buffer.concat([header, data]);
}

const server = spawn(process.execPath, [join(here, "tools", "serve.mjs"), String(port)], {
  stdio: ["ignore", "pipe", "inherit"],
});
await new Promise((resolve) => server.stdout.once("data", resolve));

const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: ["--no-sandbox", "--disable-gpu"],
});

let failed = false;
try {
  // 1. ONNX inference parity in the browser.
  const parity = await browser.newPage();
  parity.on("console", (message) => console.log("[parity]", message.text()));
  parity.on("pageerror", (error) => console.log("[parity pageerror]", String(error)));
  await parity.goto(`http://localhost:${port}/test/inference-browser.html`);
  await parity.waitForFunction(() => window.__result !== undefined, { timeout: 120000 });
  const parityResult = await parity.evaluate(() => window.__result);
  console.log("browser inference parity:", JSON.stringify(parityResult));
  if (parityResult.status !== "ok" || parityResult.maxAbsDiff > 1e-4) failed = true;

  // 2. Full page flow with a real WAV file through Web Audio.
  const directory = mkdtempSync(join(tmpdir(), "adtof-demo-"));
  const wavPath = join(directory, "smoke.wav");
  writeFileSync(wavPath, makeWav(seconds));

  const page = await browser.newPage();
  const pageErrors = [];
  page.on("pageerror", (error) => pageErrors.push(String(error)));
  await page.goto(`http://localhost:${port}/index.html`);
  const fileInput = await page.$("#file-input");
  await fileInput.uploadFile(wavPath);
  await page.waitForSelector("#run-button:not([disabled])", { timeout: 60000 });
  await page.click("#run-button");
  await page.waitForFunction(
    () => !document.getElementById("results").hidden || !document.getElementById("error").hidden,
    { timeout: 180000 },
  );
  const flow = await page.evaluate(() => ({
    resultsVisible: !document.getElementById("results").hidden,
    error: document.getElementById("error").hidden
      ? null
      : document.getElementById("error").textContent,
    timing: document.getElementById("timing").textContent,
    summary: document.getElementById("onset-summary").textContent,
    rows: document.querySelectorAll("#onset-body tr").length,
    midiHref: document.getElementById("download-midi").getAttribute("href"),
  }));
  console.log("browser end-to-end flow:", JSON.stringify(flow));
  if (!flow.resultsVisible || flow.error || !flow.midiHref || pageErrors.length) {
    if (pageErrors.length) console.log("page errors:", pageErrors);
    failed = true;
  }
} finally {
  await browser.close();
  server.kill();
}

process.exit(failed ? 1 : 0);
