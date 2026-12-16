#!/usr/bin/env node
// Real-model separation probe for the exported Open-Unmix drums core.
//
// Requires node_modules and model/drums-core.onnx (gitignored weights, see the
// README). It drives test/model-probe.html in headless Chromium and prints the
// JSON report.
//
// Usage:
//   node tools/model_probe.mjs                       # 30 s parity, 10 s chunks
//   node tools/model_probe.mjs --mode memory --seconds 180
//   node tools/model_probe.mjs --json-out /tmp/probe.json
//
// Exit status is non-zero when parity falls outside the documented tolerance
// (SI-SDR >= 30 dB and max abs error <= 0.02 for multi-chunk separation).
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const here = fileURLToPath(new URL("..", import.meta.url));
const args = process.argv.slice(2);
const option = (name, fallback) => {
  const index = args.indexOf(`--${name}`);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
};
const mode = option("mode", "parity");
const seconds = Number(option("seconds", 30));
const chunk = Number(option("chunk", 10));
const overlap = Number(option("overlap", 2));
const port = Number(option("port", 8123));
const jsonOut = option("json-out", null);
const chrome = option("chrome", process.env.CHROME_PATH || "/usr/bin/chromium");

const modelPath = join(here, "model", "drums-core.onnx");
if (!existsSync(join(here, "node_modules"))) {
  console.error("error: node_modules is missing; run npm install");
  process.exit(1);
}
if (!existsSync(modelPath)) {
  console.error(
    `error: ${modelPath} is missing; export the drums core as described in the README ` +
      "(weights are not committed)",
  );
  process.exit(1);
}

const modelSha256 = createHash("sha256").update(readFileSync(modelPath)).digest("hex");

const server = spawn(process.execPath, [join(here, "tools", "serve.mjs"), String(port)], {
  stdio: ["ignore", "pipe", "inherit"],
});
await new Promise((resolve) => server.stdout.once("data", resolve));

const { default: puppeteer } = await import("puppeteer-core");
const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: ["--no-sandbox", "--disable-gpu", "--enable-precise-memory-info"],
});
let report;
let failed = false;
try {
  const page = await browser.newPage();
  page.on("pageerror", (error) => console.error("pageerror:", String(error)));
  const query = `mode=${mode}&seconds=${seconds}&chunk=${chunk}&overlap=${overlap}&sha256=${modelSha256}`;
  await page.goto(`http://localhost:${port}/test/model-probe.html?${query}`, { waitUntil: "load" });
  await page.waitForFunction(
    () => window.__modelProbeResult || window.__modelProbeError,
    { timeout: 600000 },
  );
  report = await page.evaluate(
    () => window.__modelProbeResult || { error: window.__modelProbeError },
  );
  if (report.error) failed = true;
  if (mode !== "memory" && report.withinTolerance === false) failed = true;
} finally {
  await browser.close();
  server.kill();
}

console.log(JSON.stringify(report, null, 2));
if (jsonOut) writeFileSync(jsonOut, `${JSON.stringify(report, null, 2)}\n`);
process.exitCode = failed ? 1 : 0;
