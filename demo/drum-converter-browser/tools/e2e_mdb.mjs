#!/usr/bin/env node
// End-to-end validation of the demo page on a real musical clip.
//
// Unlike tools/browser_smoke.mjs (which stops at structural download checks),
// this tool keeps the page's actual exports on disk and records the network
// activity of the whole run, so a separate analysis step can score the
// drumless WAV and the MIDI against ground truth and a privacy check can prove
// that no audio left the browser.
//
// Usage:
//   node tools/e2e_mdb.mjs --audio mixture.wav --out-dir /tmp/e2e \
//     [--port 8098] [--chrome /usr/bin/chromium] [--json-out report.json]
//     [--excerpt-seconds 60]
//
// Requires `npm install`, Chromium and both exported ONNX models in model/.

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = fileURLToPath(new URL("..", import.meta.url));
const args = process.argv.slice(2);
const option = (name, fallback) => {
  const index = args.indexOf(`--${name}`);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
};
const port = Number(option("port", 8098));
const chrome = option("chrome", process.env.CHROME_PATH || "/usr/bin/chromium");
const jsonOut = option("json-out", null);
const outDir = resolve(option("out-dir", "/tmp/drum-converter-e2e"));
const audioPath = resolve(option("audio", ""));
const excerptSeconds = Number(option("excerpt-seconds", 0));

if (!audioPath || !existsSync(audioPath)) {
  console.error(`error: --audio file not found: ${audioPath}`);
  process.exit(1);
}
const models = [
  { label: "Open-Unmix drums core", path: join(here, "model", "drums-core.onnx") },
  { label: "ADTOF", path: join(here, "model", "adtof.onnx") },
];
const missing = models.filter((model) => !existsSync(model.path));
if (!existsSync(join(here, "node_modules")) || missing.length) {
  console.error(
    `error: prerequisites missing (${missing.map((m) => m.label).join(", ") || "node_modules"}). ` +
      "Run `npm install` and export the models as described in README.md.",
  );
  process.exit(1);
}

const { default: puppeteer } = await import("puppeteer-core");

const server = spawn(process.execPath, [join(here, "tools", "serve.mjs"), String(port)], {
  stdio: ["ignore", "pipe", "inherit"],
});
await new Promise((resolveReady) => server.stdout.once("data", resolveReady));

const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: ["--no-sandbox", "--disable-gpu", "--enable-precise-memory-info"],
});

const report = {
  audio: audioPath,
  excerptSeconds: excerptSeconds || null,
  models,
  network: null,
  run: null,
  pageErrors: [],
};
let failed = false;

try {
  const page = await browser.newPage();
  page.on("pageerror", (error) => report.pageErrors.push(String(error)));

  const requests = [];
  page.on("request", (request) => {
    const url = request.url();
    const entry = {
      method: request.method(),
      url,
      resourceType: request.resourceType(),
      postDataBytes: request.postData()?.length ?? 0,
      // blob: URLs are in-page object URLs created by the demo's downloads.
      local: /^(http:\/\/localhost:\d+\/|blob:)/.test(url),
    };
    requests.push(entry);
  });

  // This validator scores both the drum stem and the mixture, so it explicitly
  // opts into the research/comparison transcription path. The production page
  // runs only the drum-stem pass.
  await page.goto(`http://localhost:${port}/index.html?compare=mixture`, {
    waitUntil: "load",
  });
  await page.waitForFunction(
    () => {
      const text = document.getElementById("model-status").textContent;
      return text.includes("missing at") || text.includes("found at");
    },
    { timeout: 60000 },
  );

  const inputPath = excerptSeconds > 0 ? join(outDir, "input-excerpt.wav") : audioPath;
  mkdirSync(outDir, { recursive: true });
  if (excerptSeconds > 0) {
    // Trim in the page with the same Web Audio decoder the demo uses, then
    // write a plain 16-bit WAV back to disk through a data URL.
    const dataUrl = await page.evaluate(
      async ({ bytes, seconds }) => {
        const context = new OfflineAudioContext(2, 1, 44100);
        const buffer = await context.decodeAudioData(new Uint8Array(bytes).buffer);
        const frames = Math.min(buffer.length, Math.round(seconds * buffer.sampleRate));
        const channels = Math.min(2, buffer.numberOfChannels);
        const data = new Int16Array(frames * channels);
        for (let channel = 0; channel < channels; channel++) {
          const samples = buffer.getChannelData(channel);
          for (let frame = 0; frame < frames; frame++) {
            const value = Math.max(-1, Math.min(1, samples[frame]));
            data[frame * channels + channel] = Math.round(value * 32767);
          }
        }
        const header = new DataView(new ArrayBuffer(44));
        const write = (offset, text) => {
          for (let i = 0; i < text.length; i++) header.setUint8(offset + i, text.charCodeAt(i));
        };
        write(0, "RIFF");
        header.setUint32(4, 36 + data.byteLength, true);
        write(8, "WAVE");
        write(12, "fmt ");
        header.setUint32(16, 16, true);
        header.setUint16(20, 1, true);
        header.setUint16(22, channels, true);
        header.setUint32(24, buffer.sampleRate, true);
        header.setUint32(28, buffer.sampleRate * channels * 2, true);
        header.setUint16(32, channels * 2, true);
        header.setUint16(34, 16, true);
        write(36, "data");
        header.setUint32(40, data.byteLength, true);
        const all = new Uint8Array(44 + data.byteLength);
        all.set(new Uint8Array(header.buffer), 0);
        all.set(new Uint8Array(data.buffer), 44);
        let binary = "";
        for (const byte of all) binary += String.fromCharCode(byte);
        return `data:audio/wav;base64,${btoa(binary)}`;
      },
      { bytes: [...(await import("node:fs")).readFileSync(audioPath)], seconds: excerptSeconds },
    );
    writeFileSync(inputPath, Buffer.from(dataUrl.split(",")[1], "base64"));
  }

  await (await page.$("#file-input")).uploadFile(inputPath);
  await page.waitForFunction(() => !document.getElementById("run-button").disabled, {
    timeout: 60000,
  });
  await page.click("#run-button");
  await page.waitForFunction(
    () =>
      !document.getElementById("run-button").disabled &&
      (!document.getElementById("results").hidden || !document.getElementById("error").hidden),
    { timeout: 600000 },
  );

  report.run = await page.evaluate(async () => {
    const error = document.getElementById("error");
    const result = {
      error: error.hidden ? null : error.textContent,
      timing: document.getElementById("timing").textContent,
      separationSummary: document.getElementById("separation-summary").textContent,
      onsetSummary: document.getElementById("onset-summary").textContent,
      heap: document.getElementById("heap").textContent,
    };
    if (result.error) return result;
    const readDownload = async (id) => {
      const anchor = document.getElementById(id);
      const response = await fetch(anchor.href);
      const bytes = new Uint8Array(await response.arrayBuffer());
      let binary = "";
      const step = 0x8000;
      for (let offset = 0; offset < bytes.length; offset += step) {
        binary += String.fromCharCode(...bytes.subarray(offset, offset + step));
      }
      return { download: anchor.download, bytes: bytes.length, base64: btoa(binary) };
    };
    result.downloads = {
      drumless: await readDownload("download-drumless"),
      drumsMidi: await readDownload("download-drums-midi"),
      mixtureMidi: await readDownload("download-mixture-midi"),
    };
    return result;
  });

  if (report.run.error) {
    failed = true;
  } else {
    for (const [name, download] of Object.entries(report.run.downloads)) {
      const extension = name === "drumless" ? ".wav" : ".mid";
      const file = join(outDir, download.download || `${name}${extension}`);
      writeFileSync(file, Buffer.from(download.base64, "base64"));
      download.path = file;
      delete download.base64;
    }
  }

  report.network = {
    requests,
    external: requests.filter((request) => !request.local),
    withBody: requests.filter((request) => request.postDataBytes > 0),
    methods: [...new Set(requests.map((request) => request.method))].sort(),
  };
  if (report.network.external.length || report.network.withBody.length) failed = true;
  if (report.pageErrors.length) failed = true;
} finally {
  await browser.close();
  server.kill();
}

const text = JSON.stringify(report, null, 2);
if (jsonOut) writeFileSync(jsonOut, `${text}\n`);
console.log(text);
process.exit(failed ? 1 : 0);
