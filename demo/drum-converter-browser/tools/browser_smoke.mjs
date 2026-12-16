#!/usr/bin/env node
// Headless browser smoke test for the end-to-end demo.
//
// Prerequisites: `npm install` (onnxruntime-web and puppeteer-core), Chromium,
// and both exported ONNX models in model/ (gitignored weights). Missing
// prerequisites FAIL the run instead of silently passing. Pass
// --allow-missing-models to run only the model-free checks:
//   1. the page loads, reports both missing local models and disables Run;
//   2. forcing a run with a missing model shows the actionable error;
//   3. the merged DSP runs on a 30 s stereo signal in the browser
//      (test/dsp-browser.html) and reports timings and JS heap.
// With both models present it also drives the real page end to end: select a
// WAV, run separation, check the drumless WAV download, run ADTOF on the drum
// stem and the mixture, check the MIDI downloads and onset table, and record
// stage timings and WASM memory.
//
// Usage: node tools/browser_smoke.mjs [--port 8099] [--chrome /usr/bin/chromium]
//        [--seconds 30] [--audio clip.wav] [--json-out file]
//        [--root DIR] [--allow-missing-models] [--synthetic-models]
//
// --root serves another directory (for example a static build artifact from
// `tools/build-static.mjs --include-models`) instead of this demo directory.
// The page and model-loading path are then exactly what would be deployed; the
// DSP-only probe is skipped when the served root does not contain it.
//
// --seconds sets the length of the deterministic, licence-free synthetic WAV
// used for the end-to-end run (default 2). Use 30 to reproduce the recorded
// timing and memory measurement. --audio uploads an existing WAV instead, so a
// licensed multi-minute clip can be driven through the same worker path; the
// clip itself stays outside the repository.

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { downloadProblems, expectedOnsetRows, prerequisiteState } from "./smoke-config.mjs";
import { syntheticModels } from "./synthetic-models.mjs";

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
// --root serves another directory, for example a static build artifact from
// `tools/build-static.mjs --include-models`, so the same page path is exercised
// against exactly what would be deployed. The tool itself still runs from here.
const root = resolve(option("root", here));
const port = Number(option("port", 8099));
const chrome = option("chrome", process.env.CHROME_PATH || "/usr/bin/chromium");
const jsonOut = option("json-out", null);
const seconds = Number(option("seconds", 2));
const audioOption = option("audio", null);
const audioPath = audioOption ? resolve(audioOption) : null;
const allowMissingModels = args.includes("--allow-missing-models");
// --synthetic-models materialises tiny Identity ONNX models when the real
// weights are absent. They exercise the runtime plumbing, not musical accuracy.
const useSyntheticModels = args.includes("--synthetic-models");
if (audioPath && !existsSync(audioPath)) {
  console.error(`error: --audio file not found: ${audioPath}`);
  process.exit(1);
}

const modelDir = join(root, "model");
const createdModelFiles = [];
const modelDefs = [
  { label: "Open-Unmix drums core", name: "drums-core.onnx" },
  { label: "ADTOF", name: "adtof.onnx" },
].map((model) => ({ ...model, path: join(modelDir, model.name) }));
if (useSyntheticModels) {
  const synthetic = syntheticModels();
  mkdirSync(modelDir, { recursive: true });
  for (const def of modelDefs) {
    if (existsSync(def.path)) continue;
    writeFileSync(def.path, synthetic[def.name === "drums-core.onnx" ? "drums" : "adtof"]);
    createdModelFiles.push(def.path);
  }
}
const models = modelDefs.map((model) => ({ ...model, present: existsSync(model.path) }));
const prerequisites = prerequisiteState({
  nodeModules: existsSync(join(here, "node_modules")),
  models,
  allowMissingModels,
});
if (!prerequisites.ok) {
  console.error(`error: ${prerequisites.error}`);
  process.exit(1);
}
const missingModels = models.filter((model) => !model.present);

// The page refuses to create an inference session without expected checksums.
// For the smoke test, derive a temporary manifest from the local exported
// weights (the file is gitignored and removed afterwards). This proves the
// integrity plumbing, not the provenance of the weights.
const manifestPath = join(modelDir, "manifest.json");
let createdManifest = false;
if (!missingModels.length && !existsSync(manifestPath)) {
  const entries = {};
  for (const [role, file] of [
    ["drums", "drums-core.onnx"],
    ["adtof", "adtof.onnx"],
  ]) {
    const bytes = readFileSync(join(modelDir, file));
    entries[role] = {
      sha256: createHash("sha256").update(bytes).digest("hex"),
      bytes: bytes.byteLength,
      redistribution: "not-approved",
    };
  }
  writeFileSync(manifestPath, JSON.stringify({ version: 1, models: entries }, null, 2) + "\n");
  createdManifest = true;
}

const { default: puppeteer } = await import("puppeteer-core");

const server = spawn(
  process.execPath,
  [
    join(here, "tools", "serve.mjs"),
    ...(root === here ? [] : ["--root", root]),
    String(port),
  ],
  { stdio: ["ignore", "pipe", "inherit"] },
);
await new Promise((resolve) => server.stdout.once("data", resolve));

const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: ["--no-sandbox", "--disable-gpu", "--enable-precise-memory-info"],
});

const report = {
  root,
  prerequisites: {
    nodeModules: true,
    models: missingModels.length ? "missing" : "present",
    mode: prerequisites.mode,
    syntheticModels: useSyntheticModels,
    seconds,
    audio: audioOption ? "file" : "synthetic",
  },
};
let failed = false;
try {
  const page = await browser.newPage();
  const pageErrors = [];
  page.on("pageerror", (error) => pageErrors.push(String(error)));
  const requests = [];
  page.on("request", (request) => {
    requests.push({
      url: request.url(),
      method: request.method(),
      hasBody: Boolean(request.postData()),
    });
  });
  await page.goto(`http://localhost:${port}/index.html`, { waitUntil: "load" });
  await page.waitForFunction(
    () => {
      const text = document.getElementById("model-status").textContent;
      return text.includes("missing at") || text.includes("found at");
    },
    { timeout: 60000 },
  );

  if (useSyntheticModels && !missingModels.length) {
    // The page found the served models. Now feed the same bytes through the
    // local file inputs so the no-upload, integrity-checked selection path is
    // exercised before the run.
    await (await page.$("#drums-model-input")).uploadFile(join(modelDir, "drums-core.onnx"));
    await (await page.$("#adtof-model-input")).uploadFile(join(modelDir, "adtof.onnx"));
    await page.waitForFunction(
      () => document.getElementById("model-status").textContent.includes("found locally"),
      { timeout: 60000 },
    );
    report.syntheticModels = {
      note: "Identity ONNX models: runtime plumbing only, not Open-Unmix/ADTOF accuracy.",
      servedDetected: true,
      fileSelected: true,
    };
  }

  const directory = mkdtempSync(join(tmpdir(), "drum-converter-demo-"));
  let wavPath = audioPath;
  if (!wavPath) {
    wavPath = join(directory, "smoke.wav");
    writeFileSync(wavPath, makeWav(seconds));
  }

  if (missingModels.length) {
    report.initial = await page.evaluate(() => ({
      modelStatus: document.getElementById("model-status").textContent,
      instructionsVisible: !document.getElementById("model-instructions").hidden,
      runDisabled: document.getElementById("run-button").disabled,
    }));
    if (!report.initial.runDisabled || !report.initial.instructionsVisible) failed = true;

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
  } else {
    await (await page.$("#file-input")).uploadFile(wavPath);
    await page.waitForFunction(() => !document.getElementById("run-button").disabled, {
      timeout: 60000,
    });
    await page.click("#run-button");
    // The results area is revealed as soon as the partial drumless WAV arrives,
    // so wait for the run itself to finish (the run button is re-enabled by
    // finishJob) before reading the final timing, MIDI links and memory.
    await page.waitForFunction(
      () =>
        !document.getElementById("run-button").disabled &&
        (!document.getElementById("results").hidden || !document.getElementById("error").hidden),
      { timeout: 300000 },
    );
    report.fullRun = await page.evaluate(async () => {
      const error = document.getElementById("error");
      const result = {
        error: error.hidden ? null : error.textContent,
        timing: document.getElementById("timing").textContent,
        separationSummary: document.getElementById("separation-summary").textContent,
        onsetSummary: document.getElementById("onset-summary").textContent,
        heap: document.getElementById("heap").textContent,
        onsetRows: document.querySelectorAll("#onset-body tr").length,
      };
      if (result.error) return result;
      const readDownload = async (id, headerOffset, headerLength) => {
        const anchor = document.getElementById(id);
        const response = await fetch(anchor.href);
        const bytes = new Uint8Array(await response.arrayBuffer());
        const tag = (offset, length) =>
          String.fromCharCode(...bytes.subarray(offset, offset + length));
        return {
          download: anchor.download,
          bytes: bytes.length,
          magic: tag(0, 4),
          format: tag(headerOffset, headerLength),
        };
      };
      result.downloads = {
        drumless: await readDownload("download-drumless", 8, 4),
        drumsMidi: await readDownload("download-drums-midi", 0, 4),
        mixtureMidi: await readDownload("download-mixture-midi", 0, 4),
      };
      return result;
    });

    if (report.fullRun.error) {
      failed = true;
    } else {
      const { drumless, drumsMidi, mixtureMidi } = report.fullRun.downloads;
      report.fullRun.downloadProblems = [
        ...downloadProblems(drumless, { extension: ".wav", magic: "RIFF", format: "WAVE" }),
        ...downloadProblems(drumsMidi, { extension: ".mid", magic: "MThd" }),
        ...downloadProblems(mixtureMidi, { extension: ".mid", magic: "MThd" }),
      ];
      if (report.fullRun.downloadProblems.length) failed = true;
      if (!report.fullRun.timing.includes("End-to-end")) failed = true;
      if (!report.fullRun.heap.includes("After the run")) failed = true;
      const rows = expectedOnsetRows(report.fullRun.onsetSummary);
      if (rows === null || report.fullRun.onsetRows !== rows) failed = true;
    }
  }

  report.pageErrors = pageErrors;
  if (pageErrors.length) failed = true;

  // Network evidence: user audio and models are local. Every request must be
  // same-origin, a blob/data URL, and carry no request body.
  const localOrigin = `http://localhost:${port}/`;
  report.network = {
    requests,
    problems: requests
      .filter(
        (request) =>
          request.hasBody ||
          !(
            request.url.startsWith(localOrigin) ||
            request.url.startsWith("blob:") ||
            request.url.startsWith("data:")
          ),
      )
      .map((request) => `${request.method} ${request.url}${request.hasBody ? " (with body)" : ""}`),
  };
  if (report.network.problems.length) failed = true;

  if (existsSync(join(root, "test", "dsp-browser.html"))) {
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
  } else {
    report.dsp = { skipped: "test/dsp-browser.html is not part of the served root" };
  }
} finally {
  await browser.close();
  server.kill();
  if (createdManifest) rmSync(manifestPath, { force: true });
  for (const file of createdModelFiles) rmSync(file, { force: true });
}

const text = JSON.stringify(report, null, 2);
console.log(text);
if (jsonOut) {
  const { writeFileSync: write } = await import("node:fs");
  write(jsonOut, text + "\n");
}
process.exit(failed ? 1 : 0);
