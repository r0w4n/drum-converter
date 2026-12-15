#!/usr/bin/env node
// Headless browser smoke test for the end-to-end demo.
//
// Requires `npm install` (onnxruntime-web and puppeteer-core) and Chromium.
// It checks the parts that need no model weights:
//   1. the page loads, reports both missing local models and disables Run;
//   2. forcing a run with a missing model shows the actionable error;
//   3. the merged DSP runs on a 30 s stereo signal in the browser
//      (test/dsp-browser.html) and reports timings and JS heap.
//
// The model-dependent separation/transcription path is exercised only when
// model/drums-core.onnx and model/adtof.onnx exist (gitignored weights); this
// script does not pretend to run it otherwise.
//
// Usage: node tools/browser_smoke.mjs [--port 8099] [--chrome /usr/bin/chromium]

import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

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
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(data.length, 40);
  return Buffer.concat([header, data]);
}

const here = fileURLToPath(new URL("..", import.meta.url));
const args = process.argv.slice(2);
const option = (name, fallback) => {
  const index = args.indexOf(`--${name}`);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
};
const port = Number(option("port", 8099));
const chrome = option("chrome", process.env.CHROME_PATH || "/usr/bin/chromium");
const jsonOut = option("json-out", null);

if (!existsSync(join(here, "node_modules"))) {
  console.log("skipped: run `npm install` in demo/drum-converter-browser first");
  process.exit(0);
}
const { default: puppeteer } = await import("puppeteer-core");

const server = spawn(process.execPath, [join(here, "tools", "serve.mjs"), String(port)], {
  stdio: ["ignore", "pipe", "inherit"],
});
await new Promise((resolve) => server.stdout.once("data", resolve));

const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: ["--no-sandbox", "--disable-gpu", "--enable-precise-memory-info"],
});

const report = {};
let failed = false;
try {
  const page = await browser.newPage();
  const pageErrors = [];
  page.on("pageerror", (error) => pageErrors.push(String(error)));
  await page.goto(`http://localhost:${port}/index.html`, { waitUntil: "load" });
  await page.waitForFunction(
    () => document.getElementById("model-status").textContent.includes("missing at"),
    { timeout: 60000 },
  );
  report.initial = await page.evaluate(() => ({
    modelStatus: document.getElementById("model-status").textContent,
    instructionsVisible: !document.getElementById("model-instructions").hidden,
    runDisabled: document.getElementById("run-button").disabled,
  }));
  if (!report.initial.runDisabled || !report.initial.instructionsVisible) failed = true;

  const directory = mkdtempSync(join(tmpdir(), "drum-converter-demo-"));
  const wavPath = join(directory, "smoke.wav");
  writeFileSync(wavPath, makeWav(1));
  await (await page.$("#file-input")).uploadFile(wavPath);
  // Run is disabled while models are missing; force it to exercise the error.
  await page.$eval("#run-button", (button) => {
    button.disabled = false;
  });
  await page.click("#run-button");
  await page.waitForFunction(() => !document.getElementById("error").hidden, {
    timeout: 60000,
  });
  report.missingModelError = await page.evaluate(
    () => document.getElementById("error").textContent,
  );
  if (!/not found/.test(report.missingModelError)) failed = true;
  report.pageErrors = pageErrors;
  if (pageErrors.length) failed = true;

  const dspPage = await browser.newPage();
  const dspErrors = [];
  dspPage.on("pageerror", (error) => dspErrors.push(String(error)));
  await dspPage.goto(`http://localhost:${port}/test/dsp-browser.html?seconds=30`, {
    waitUntil: "load",
  });
  await dspPage.waitForFunction(() => window.__result !== undefined, { timeout: 300000 });
  report.dsp = await dspPage.evaluate(() => window.__result);
  report.dsp.pageErrors = dspErrors;
  if (dspErrors.length || report.dsp.runs.length !== 2 || report.dsp.runs[0].frames !== 1292) {
    failed = true;
  }
} finally {
  await browser.close();
  server.kill();
}

const text = JSON.stringify(report, null, 2);
console.log(text);
if (jsonOut) {
  const { writeFileSync: write } = await import("node:fs");
  write(jsonOut, text + "\n");
}
process.exit(failed ? 1 : 0);
