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
//        [--root DIR] [--base-url URL]
//        [--allow-missing-models] [--synthetic-models] [--backing]
//
// --root serves another directory (for example a static build artifact from
// `tools/build-static.mjs --include-models`) instead of this demo directory.
// The page and model-loading path are then exactly what would be deployed; the
// DSP-only probe is skipped when the served root does not contain it.
//
// --base-url drives an already deployed site (for example
// https://r0w4n.github.io/drum-converter/) instead of a local server. No local
// server or local model directory is used: the harness fetches the deployed
// model manifest and both ONNX files over HTTP, checks their SHA-256 and size
// against the manifest, and fails on a missing or mismatched file. The page must
// detect the models automatically (no file selection), and every request is
// checked against the deployed origin. The DSP-only probe is not part of the
// deployed artifact and is skipped. --root, --allow-missing-models and
// --synthetic-models cannot be combined with --base-url.
//
// --seconds sets the length of the deterministic, licence-free synthetic WAV
// used for the end-to-end run (default 2). Use 30 to reproduce the recorded
// timing and memory measurement. --audio uploads an existing WAV instead, so a
// licensed multi-minute clip can be driven through the same worker path; the
// clip itself stays outside the repository.
//
// --backing additionally exports the local song package from the run, resets to
// a fresh page session, reopens the package (with the models removed when they
// are synthetic) and drives the backing transport. It also imports a plain
// backing WAV with known silence to verify the first/last markers, seek, loop
// and restart on the original sample clock.

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  downloadProblems,
  expectedOnsetRows,
  networkProblems,
  prerequisiteState,
  resolveBaseUrl,
} from "./smoke-config.mjs";
import { parseModelManifest } from "../src/model-manifest.js";
import { encodeWav } from "../src/wav.js";
import { syntheticModels } from "./synthetic-models.mjs";

// Deterministic stereo fixture: distinct left/right content proves the page
// keeps both channels instead of up-mixing a mono file.
function makeWav(seconds = 1, sampleRate = 44100) {
  const channels = 2;
  const frames = Math.floor(seconds * sampleRate);
  const data = Buffer.alloc(frames * channels * 2);
  const write = (offset, value) =>
    data.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(value * 32767))), offset);
  for (let n = 0; n < frames; n++) {
    const left =
      0.4 * Math.sin((2 * Math.PI * 220 * n) / sampleRate) +
      0.25 * Math.sin((2 * Math.PI * 1234.5 * n) / sampleRate) +
      (n % 1500 === 0 ? 0.8 : 0);
    const right =
      0.4 * Math.sin((2 * Math.PI * 330 * n) / sampleRate) +
      0.25 * Math.sin((2 * Math.PI * 987.5 * n) / sampleRate) +
      (n % 1500 === 0 ? 0.6 : 0);
    write(n * 4, left);
    write(n * 4 + 2, right);
  }
  const header = Buffer.alloc(44);
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + data.length, 4);
  header.write("WAVE", 8);
  header.write("fmt ", 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(channels, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * channels * 2, 28);
  header.writeUInt16LE(channels * 2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(data.length, 40);
  return Buffer.concat([header, data]);
}

// Parse the audition clock text ("12.34 s / 180.00 s") back into seconds.
function auditionPosition(text) {
  const match = /^(\d+(?:\.\d+)?) s \//.exec(text || "");
  return match ? Number(match[1]) : null;
}

// Verify what the deployed site actually serves before driving it: the manifest
// must be reachable and both ONNX files must match its SHA-256 and byte size.
// A missing or mismatched model is a deployment/caching/integrity failure, not
// something to skip.
async function checkLiveModels({ baseUrl }) {
  const manifestUrl = new URL("model/manifest.json", baseUrl).href;
  const report = { manifestUrl, manifestStatus: null, models: [] };
  const problems = [];
  let manifest = null;
  try {
    const response = await fetch(manifestUrl, { cache: "no-store" });
    report.manifestStatus = response.status;
    if (!response.ok) {
      problems.push(`model manifest ${manifestUrl} returned HTTP ${response.status}`);
    } else {
      manifest = parseModelManifest(await response.text());
    }
  } catch (error) {
    problems.push(`model manifest ${manifestUrl} could not be fetched: ${error.message}`);
  }
  for (const [role, file, label] of [
    ["drums", "drums-core.onnx", "Open-Unmix drums core"],
    ["adtof", "adtof.onnx", "ADTOF"],
  ]) {
    const url = new URL(`model/${file}`, baseUrl).href;
    const expected = manifest?.models?.[role];
    if (!expected?.sha256) {
      problems.push(`${label}: no integrity entry for ${role} in ${manifestUrl}`);
      report.models.push({ role, label, url, ok: false });
      continue;
    }
    try {
      const response = await fetch(url, { cache: "no-store" });
      if (!response.ok) {
        problems.push(`${label}: ${url} returned HTTP ${response.status}`);
        report.models.push({ role, label, url, status: response.status, ok: false });
        continue;
      }
      const bytes = new Uint8Array(await response.arrayBuffer());
      const sha256 = createHash("sha256").update(bytes).digest("hex");
      const sizeOk = expected.bytes === undefined || expected.bytes === bytes.byteLength;
      const shaOk = expected.sha256 === sha256;
      report.models.push({
        role,
        label,
        url,
        status: response.status,
        bytes: bytes.byteLength,
        expectedBytes: expected.bytes ?? null,
        sha256,
        expectedSha256: expected.sha256,
        sizeOk,
        shaOk,
        ok: sizeOk && shaOk,
      });
      if (!sizeOk) {
        problems.push(`${label}: ${bytes.byteLength} bytes but the manifest expects ${expected.bytes}`);
      }
      if (!shaOk) {
        problems.push(`${label}: sha256 ${sha256} does not match the manifest ${expected.sha256}`);
      }
    } catch (error) {
      problems.push(`${label}: ${url} could not be fetched: ${error.message}`);
      report.models.push({ role, label, url, ok: false });
    }
  }
  return { ...report, problems, ok: problems.length === 0 };
}

const here = fileURLToPath(new URL("..", import.meta.url));
const args = process.argv.slice(2);
const option = (name, fallback) => {
  const index = args.indexOf(`--${name}`);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
};
// --base-url drives an already deployed site. --root serves another directory,
// for example a static build artifact from
// `tools/build-static.mjs --include-models`, so the same page path is exercised
// against exactly what would be deployed. The tool itself still runs from here.
const baseUrlOption = option("base-url", null);
if (args.includes("--base-url") && !baseUrlOption) {
  console.error("error: --base-url needs a URL");
  process.exit(1);
}
let base = null;
if (baseUrlOption) {
  try {
    base = resolveBaseUrl(baseUrlOption);
  } catch (error) {
    console.error(`error: invalid --base-url ${JSON.stringify(baseUrlOption)}: ${error.message}`);
    process.exit(1);
  }
}
if (base && args.includes("--root")) {
  console.error("error: --base-url and --root are mutually exclusive");
  process.exit(1);
}
const root = base ? null : resolve(option("root", here));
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
if (base && useSyntheticModels) {
  console.error("error: --synthetic-models cannot be combined with --base-url");
  process.exit(1);
}
if (base && allowMissingModels) {
  console.error("error: --allow-missing-models cannot be combined with --base-url: the deployed models must be verified");
  process.exit(1);
}

const modelDir = base ? null : join(root, "model");
const createdModelFiles = [];
const modelDefs = base
  ? []
  : [
      { label: "Open-Unmix drums core", name: "drums-core.onnx" },
      { label: "ADTOF", name: "adtof.onnx" },
    ].map((model) => ({ ...model, path: join(modelDir, model.name) }));
if (!base && useSyntheticModels) {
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
const manifestPath = base ? null : join(modelDir, "manifest.json");
let createdManifest = false;
if (!base && !missingModels.length && !existsSync(manifestPath)) {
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

const liveModels = base ? await checkLiveModels(base) : null;
if (liveModels && !liveModels.ok) {
  console.error(`error: deployed models failed verification at ${base.baseUrl}`);
  for (const problem of liveModels.problems) console.error(`  - ${problem}`);
  process.exit(1);
}

const { default: puppeteer } = await import("puppeteer-core");

let server = null;
if (!base) {
  server = spawn(
    process.execPath,
    [
      join(here, "tools", "serve.mjs"),
      ...(root === here ? [] : ["--root", root]),
      String(port),
    ],
    { stdio: ["ignore", "pipe", "inherit"] },
  );
  await new Promise((resolve) => server.stdout.once("data", resolve));
}

const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: ["--no-sandbox", "--disable-gpu", "--enable-precise-memory-info"],
});

const report = {
  target: base
    ? { kind: "deployed", baseUrl: base.baseUrl, origin: base.origin }
    : { kind: "local", root, port },
  prerequisites: {
    nodeModules: true,
    models: base ? "deployed (HTTP)" : missingModels.length ? "missing" : "present",
    mode: prerequisites.mode,
    syntheticModels: useSyntheticModels,
    seconds,
    audio: audioOption ? "file" : "synthetic",
  },
  liveModels,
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
      resourceType: request.resourceType(),
      hasBody: Boolean(request.postData()),
    });
  });
  const pageUrl = base
    ? new URL("index.html", base.baseUrl).href
    : `http://localhost:${port}/index.html`;
  const loadStarted = Date.now();
  await page.goto(pageUrl, { waitUntil: "load" });
  const loadMs = Date.now() - loadStarted;
  const detectionStarted = Date.now();
  await page.waitForFunction(
    () => {
      const text = document.getElementById("model-status").textContent;
      return text.includes("missing at") || text.includes("found at");
    },
    { timeout: 60000 },
  );
  const modelDetectionMs = Date.now() - detectionStarted;
  const modelStatus = await page.$eval("#model-status", (element) => element.textContent);
  const modelsReady = !missingModels.length && modelStatus.includes("found at");
  report.pageLoad = {
    url: pageUrl,
    loadMs,
    modelDetectionMs,
    modelStatus,
    navigation: await page.evaluate(() => {
      const navigation = performance.getEntriesByType("navigation")[0];
      return navigation
        ? {
            domContentLoadedMs: navigation.domContentLoadedEventEnd,
            loadMs: navigation.loadEventEnd,
            transferSize: navigation.transferSize,
          }
        : null;
    }),
  };
  // On a deployed site the page itself must detect both models automatically;
  // manual file selection would hide a broken deployment.
  if (base && !modelsReady) failed = true;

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
  } else if (modelsReady) {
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
        // The mixture chart only exists on the explicit comparison path.
        mixtureMidi: document.getElementById("download-mixture-midi").href
          ? await readDownload("download-mixture-midi", 0, 4)
          : null,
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
        ...(mixtureMidi
          ? downloadProblems(mixtureMidi, { extension: ".mid", magic: "MThd" })
          : []),
      ];
      if (report.fullRun.downloadProblems.length) failed = true;
      if (!report.fullRun.timing.includes("End-to-end")) failed = true;
      if (!report.fullRun.heap.includes("After the run")) failed = true;
      const rows = expectedOnsetRows(report.fullRun.onsetSummary);
      if (rows === null || report.fullRun.onsetRows !== rows) failed = true;

      // --backing: export the local package, reset to a fresh session, reopen
      // it (without models when they are synthetic) and drive the backing
      // transport. This exercises the offline reopen path end to end.
      if (args.includes("--backing")) {
        const downloadDir = mkdtempSync(join(tmpdir(), "drum-converter-package-"));
        const client = await page.createCDPSession();
        await client.send("Browser.setDownloadBehavior", {
          behavior: "allow",
          downloadPath: downloadDir,
        });
        const packageHref = await page.$eval("#download-package", (anchor) => anchor.href);
        const backing = { packageHref: Boolean(packageHref) };
        if (!packageHref) {
          failed = true;
          backing.error = "the page did not publish a song package download";
        } else {
          await page.click("#download-package");
          const deadline = Date.now() + 30000;
          let packagePath = null;
          while (Date.now() < deadline && !packagePath) {
            const files = existsSync(downloadDir)
              ? readdirSync(downloadDir).filter((name) => !name.endsWith(".crdownload"))
              : [];
            if (files.length) packagePath = join(downloadDir, files[0]);
            else await new Promise((resolve) => setTimeout(resolve, 50));
          }
          if (!packagePath) {
            failed = true;
            backing.error = "the package download did not finish";
          } else {
            backing.packageBytes = readFileSync(packagePath).byteLength;
            // A synthetic-model run can prove the model-free reopen, but only
            // remove files this invocation created: a checkout may hold real
            // (gitignored) weights and unrelated files under model/.
            if (useSyntheticModels) {
              for (const file of createdModelFiles) rmSync(file, { force: true });
              if (createdManifest) rmSync(manifestPath, { force: true });
            }
            backing.removedSyntheticModels = createdModelFiles.length;
            await page.reload({ waitUntil: "load" });
            const modelFree = modelDefs.every((def) => !existsSync(def.path));
            backing.modelFreeReopen = modelFree;
            if (modelFree) {
              await page.waitForFunction(
                () => document.getElementById("model-status").textContent.includes("missing at"),
                { timeout: 60000 },
              );
            }
            await (await page.$("#package-input")).uploadFile(packagePath);
            await page.waitForFunction(
              () => document.getElementById("backing-facts").textContent.includes("samples"),
              { timeout: 60000 },
            );
            backing.packageFacts = await page.$eval("#backing-facts", (element) => element.textContent);
            backing.packageStatus = await page.$eval("#backing-status", (element) => element.textContent);

            // The reopened package must be playable on its own, before any
            // other backing replaces it: play and watch the sample clock move.
            await page.click("#audition-play");
            await new Promise((resolve) => setTimeout(resolve, 400));
            backing.packageTimeAfterPlay = await page.$eval(
              "#audition-time",
              (element) => element.textContent,
            );
            await page.click("#audition-pause");
            const packagePosition = auditionPosition(backing.packageTimeAfterPlay);
            backing.packagePlayed = packagePosition !== null && packagePosition > 0;
            if (!backing.packagePlayed) failed = true;

            // A plain backing WAV with known leading/trailing silence verifies
            // the audible first/last markers against the sample clock (an
            // identity separator can legitimately produce a silent backing).
            const markerRate = 44100;
            const markerFrames = markerRate; // 1 s
            const left = new Float32Array(markerFrames);
            const right = new Float32Array(markerFrames);
            for (let i = 1000; i < markerFrames - 2000; i++) {
              const tone = Math.sin((2 * Math.PI * i) / 97) * 0.3;
              left[i] = tone;
              right[i] = -tone;
            }
            const markerPath = join(directory, "marker-backing.wav");
            writeFileSync(markerPath, encodeWav([left, right], markerRate));
            await (await page.$("#backing-input")).uploadFile(markerPath);
            await page.waitForFunction(
              () => document.getElementById("backing-facts").textContent.includes("first marker"),
              { timeout: 60000 },
            );
            backing.facts = await page.$eval("#backing-facts", (element) => element.textContent);
            backing.status = await page.$eval("#backing-status", (element) => element.textContent);
            backing.playEnabled = await page.$eval("#audition-play", (button) => !button.disabled);
            backing.seekEnabled = await page.$eval("#audition-seek", (input) => !input.disabled);
            // Seek to the middle of the passage and check the clock itself, not
            // just that some time text exists.
            await page.$eval("#audition-seek", (input) => {
              input.value = "500";
              input.dispatchEvent(new Event("input", { bubbles: true }));
            });
            backing.timeAfterSeek = await page.$eval("#audition-time", (element) => element.textContent);
            backing.seekPosition = auditionPosition(backing.timeAfterSeek);
            if (backing.seekPosition === null || Math.abs(backing.seekPosition - 0.5) > 0.01) {
              failed = true;
            }

            // Play advances the clock from a known position.
            await page.$eval("#audition-seek", (input) => {
              input.value = "200";
              input.dispatchEvent(new Event("input", { bubbles: true }));
            });
            backing.playFrom = auditionPosition(
              await page.$eval("#audition-time", (element) => element.textContent),
            );
            await page.click("#audition-play");
            await new Promise((resolve) => setTimeout(resolve, 300));
            backing.timeAfterPlay = await page.$eval("#audition-time", (element) => element.textContent);
            backing.playLabel = await page.$eval("#audition-play", (element) => element.textContent);
            const playedPosition = auditionPosition(backing.timeAfterPlay);
            backing.playAdvanced =
              playedPosition !== null &&
              backing.playFrom !== null &&
              playedPosition > backing.playFrom + 0.05 &&
              playedPosition < 0.95;
            if (!backing.playAdvanced) failed = true;
            await page.click("#audition-pause");

            // With loop on, playback wraps at the excerpt end instead of
            // stopping there.
            await page.$eval("#audition-seek", (input) => {
              input.value = "900";
              input.dispatchEvent(new Event("input", { bubbles: true }));
            });
            backing.loopBefore = await page.$eval("#audition-loop", (element) =>
              element.getAttribute("aria-pressed"),
            );
            await page.click("#audition-play");
            await new Promise((resolve) => setTimeout(resolve, 500));
            backing.timeAfterLoop = await page.$eval("#audition-time", (element) => element.textContent);
            const loopPosition = auditionPosition(backing.timeAfterLoop);
            backing.loopWrapped = loopPosition !== null && loopPosition < 0.6;
            if (!backing.loopWrapped) failed = true;
            await page.click("#audition-pause");

            // The loop control toggles both its label and pressed state.
            await page.click("#audition-loop");
            backing.loopAfter = await page.$eval("#audition-loop", (element) =>
              element.getAttribute("aria-pressed"),
            );
            if (backing.loopBefore === backing.loopAfter) failed = true;
            await page.click("#audition-loop");

            // Pause, then restart from the first marker.
            await page.$eval("#audition-seek", (input) => {
              input.value = "0";
              input.dispatchEvent(new Event("input", { bubbles: true }));
            });
            backing.timeAfterRestart = await page.$eval("#audition-time", (element) => element.textContent);
            if (!backing.playEnabled || !backing.seekEnabled) failed = true;
            if (!/first marker/.test(backing.facts) || !/last marker/.test(backing.facts)) failed = true;
            if (!/1000 leading silent samples/.test(backing.facts)) failed = true;
            if (!/2000 trailing silent samples/.test(backing.facts)) failed = true;
            if (!backing.timeAfterRestart.startsWith("0.00 s")) failed = true;
          }
        }
        report.backing = backing;
      }
    }
  } else {
    report.modelDetection = {
      status: modelStatus,
      error: "the page did not detect both models automatically",
    };
  }

  report.pageErrors = pageErrors;
  if (pageErrors.length) failed = true;

  // Network evidence: user audio and models are local. Every request must be
  // same-origin, a blob/data URL, a plain GET/HEAD, and carry no request body.
  const pageOrigin = base ? base.origin : `http://localhost:${port}/`;
  report.network = {
    origin: pageOrigin,
    requests,
    problems: networkProblems(requests, pageOrigin),
  };
  if (report.network.problems.length) failed = true;

  if (!base && existsSync(join(root, "test", "dsp-browser.html"))) {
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
    report.dsp = {
      skipped: base
        ? "the deployed artifact does not include test/dsp-browser.html"
        : "test/dsp-browser.html is not part of the served root",
    };
  }
} finally {
  await browser.close();
  server?.kill();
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
