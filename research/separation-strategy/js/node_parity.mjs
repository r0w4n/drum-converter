// Node-side DSP parity: run the JS pipeline with the Python model outputs as a
// stub ONNX runner and compare every stage against the reference fixtures.
//
// This isolates the JavaScript DSP (FFT/STFT, Wiener/EM, iSTFT) from
// onnxruntime-web rounding; the browser harness covers the ONNX path.
//
// Usage: node node_parity.mjs /path/to/fixtures [--json /path/to/out.json]

import fs from "node:fs";
import path from "node:path";
import { istft, parity, separate } from "./dsp.mjs";

const dir = process.argv[2];
if (!dir) {
  console.error("usage: node node_parity.mjs <fixtures-dir> [--json <out>]");
  process.exit(2);
}
const jsonOut = process.argv.includes("--json")
  ? process.argv[process.argv.indexOf("--json") + 1]
  : null;

const meta = JSON.parse(fs.readFileSync(path.join(dir, "meta.json"), "utf8"));

function load(name) {
  const stage = meta.stages[name];
  if (!stage) throw new Error(`fixture stage ${name} missing`);
  const buf = fs.readFileSync(path.join(dir, stage.file));
  const copy = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  return { data: new Float64Array(new Float32Array(copy)), shape: stage.shape };
}

const mixture = load("mixture");
const targetNames = meta.targets;

const t0 = performance.now();
const result = await separate({
  samples: mixture.data,
  channels: meta.channels,
  nSamples: meta.samples,
  targetNames,
  niter: meta.niter,
  residual: meta.residual,
  wienerWinLen: meta.wiener_win_len,
  nFft: meta.n_fft,
  hop: meta.n_hop,
  runModel: async (sourceIndex) => {
    const ref = load(`model_${targetNames[sourceIndex]}`);
    return ref.data; // exact reference, no float32 rounding
  },
});
const elapsedMs = performance.now() - t0;

const stages = {};
stages.stft = parity(result.stft, load("stft").data);
stages.magnitude = parity(result.magnitude, load("magnitude").data);

const frames = meta.frames;
const bins = meta.bins;
const channels = meta.channels;
const perSource = channels * bins * frames * 2;
const stemNames = [...targetNames, ...(meta.residual ? ["residual"] : [])];
for (let s = 0; s < stemNames.length; s++) {
  const name = stemNames[s];
  const w = result.wiener.subarray(s * perSource, (s + 1) * perSource);
  stages[`wiener_${name}`] = parity(w, load(`wiener_${name}`).data);
  stages[`stem_${name}`] = parity(result.stems[name], load(`stem_${name}`).data);
  // Isolate iSTFT: reconstruct the reference stem from the reference Wiener output.
  const refStem = istft(
    load(`wiener_${name}`).data,
    channels,
    bins,
    frames,
    meta.samples,
    { nFft: meta.n_fft, hop: meta.n_hop },
  );
  stages[`istft_${name}`] = parity(refStem, load(`stem_${name}`).data);
}

const worst = Object.entries(stages).reduce(
  (acc, [k, v]) => (v.si_sdr_db < acc.si_sdr_db ? { stage: k, ...v } : acc),
  { stage: null, si_sdr_db: Infinity },
);

const out = {
  fixtures: dir,
  model: meta.model,
  targets: targetNames,
  niter: meta.niter,
  residual: meta.residual,
  wiener_win_len: meta.wiener_win_len,
  frames,
  elapsed_ms: round(elapsedMs),
  stages,
  worst_stage: worst.stage,
  worst_si_sdr_db: round(worst.si_sdr_db),
};

function round(x) {
  return Number.isFinite(x) ? Number(x.toFixed(6)) : x;
}

const text = JSON.stringify(out, null, 2);
console.log(text);
if (jsonOut) {
  fs.mkdirSync(path.dirname(jsonOut), { recursive: true });
  fs.writeFileSync(jsonOut, text + "\n");
}
process.exit(worst.si_sdr_db >= 40 ? 0 : 1);
