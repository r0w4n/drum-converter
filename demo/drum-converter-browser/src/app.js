// UI wiring for the end-to-end Drum Converter browser demo.
//
// File -> Web Audio decode -> Open-Unmix drums separation (ONNX WASM) ->
// drumless WAV export -> ADTOF transcription of the drum stem and the mixture
// -> MIDI export. Every stage is local; nothing is uploaded.

import {
  SAMPLE_RATE,
  decodeAudioData,
  throwIfAborted,
  toMono,
  toStereo,
} from "./audio.js";
import {
  DEFAULT_CHUNK_SECONDS,
  DEFAULT_OVERLAP_SECONDS,
  DRUMS_MODEL_URL,
} from "./separation.js";
import {
  ADTOF_MODEL_URL,
  DEFAULT_CHUNK_FRAMES,
  DEFAULT_OVERLAP_FRAMES,
} from "./adtof/inference.js";
import { FIXED_VELOCITY } from "./adtof/peak-picking.js";
import { createJobRunner } from "./job-runner.js";
import {
  MODEL_MANIFEST_URL,
  loadModelManifest,
  verifyModelIdentity,
} from "./model-manifest.js";
import { stageLabel } from "./worker-protocol.js";

const elements = {
  fileInput: document.getElementById("file-input"),
  fileName: document.getElementById("file-name"),
  modelStatus: document.getElementById("model-status"),
  modelInstructions: document.getElementById("model-instructions"),
  drumsModelInput: document.getElementById("drums-model-input"),
  adtofModelInput: document.getElementById("adtof-model-input"),
  runButton: document.getElementById("run-button"),
  cancelButton: document.getElementById("cancel-button"),
  progress: document.getElementById("progress"),
  progressText: document.getElementById("progress-text"),
  error: document.getElementById("error"),
  results: document.getElementById("results"),
  timing: document.getElementById("timing"),
  separationSummary: document.getElementById("separation-summary"),
  onsetSummary: document.getElementById("onset-summary"),
  onsetBody: document.getElementById("onset-body"),
  downloadDrumless: document.getElementById("download-drumless"),
  downloadDrumsMidi: document.getElementById("download-drums-midi"),
  downloadMixtureMidi: document.getElementById("download-mixture-midi"),
  heap: document.getElementById("heap"),
};

const MODEL_DEFS = [
  {
    role: "drums",
    label: "Open-Unmix drums core",
    servedUrl: DRUMS_MODEL_URL,
    input: elements.drumsModelInput,
  },
  { role: "adtof", label: "ADTOF", servedUrl: ADTOF_MODEL_URL, input: elements.adtofModelInput },
];

const state = {
  file: null,
  controller: null,
  runner: null,
  jobCounter: 0,
  decodeMs: 0,
  partial: null,
  modelAvailable: false,
  manifest: null,
  manifestStatus: "not loaded",
  models: Object.fromEntries(
    MODEL_DEFS.map((def) => [
      def.role,
      { ...def, url: def.servedUrl, sha256: null, origin: "served" },
    ]),
  ),
  urls: [],
  modelUrls: [],
};

function setStage(label, fraction = null, detail = "") {
  elements.progress.value = fraction === null ? 0 : Math.min(1, Math.max(0, fraction));
  elements.progressText.textContent = detail ? `${label}: ${detail}` : label;
}

function showError(message) {
  elements.error.hidden = false;
  elements.error.textContent = message;
}

function clearError() {
  elements.error.hidden = true;
  elements.error.textContent = "";
}

function setBusy(busy) {
  elements.runButton.disabled = busy || !state.file || !state.modelAvailable;
  elements.cancelButton.disabled = !busy;
  elements.fileInput.disabled = busy;
}

const seconds = (value) => `${(value / 1000).toFixed(2)} s`;

function revokeUrls() {
  for (const url of state.urls) URL.revokeObjectURL(url);
  state.urls = [];
}

function objectUrl(blob) {
  const url = URL.createObjectURL(blob);
  state.urls.push(url);
  return url;
}

function clearDownloads() {
  for (const link of [
    elements.downloadDrumless,
    elements.downloadDrumsMidi,
    elements.downloadMixtureMidi,
  ]) {
    link.removeAttribute("href");
  }
}

function baseName() {
  return (state.file?.name || "audio").replace(/\.[^.]+$/, "");
}

async function loadManifest() {
  try {
    const { manifest, status, url } = await loadModelManifest({ url: MODEL_MANIFEST_URL });
    state.manifest = manifest;
    state.manifestStatus = manifest ? `loaded from ${url}` : `not found at ${url} (HTTP ${status})`;
  } catch (error) {
    state.manifest = null;
    state.manifestStatus = `invalid at ${MODEL_MANIFEST_URL}: ${error.message}`;
    showError(state.manifestStatus);
  }
}

function manifestEntry(role) {
  return state.manifest?.models?.[role] || null;
}

async function probeModels() {
  elements.modelStatus.replaceChildren();
  let allAvailable = true;
  for (const def of MODEL_DEFS) {
    const model = state.models[def.role];
    const entry = manifestEntry(def.role);
    let available = false;
    let detail = "";
    if (model.origin !== "served") {
      available = Boolean(model.sha256);
      detail = available
        ? `found locally (${model.origin}), sha256 ${model.sha256.slice(0, 12)}…`
        : `local file ${model.origin} was not accepted`;
    } else {
      try {
        available = (await fetch(def.servedUrl, { method: "HEAD" })).ok;
      } catch {
        available = false;
      }
      if (available && !entry?.sha256) {
        available = false;
        detail =
          `found at ${def.servedUrl}, but no integrity entry in ${MODEL_MANIFEST_URL}; ` +
          "generate it with tools/model-manifest.mjs";
      } else if (available) {
        model.sha256 = entry.sha256;
        detail = `found at ${def.servedUrl}, sha256 ${entry.sha256.slice(0, 12)}… from the manifest`;
      } else {
        detail = `missing at ${def.servedUrl}`;
      }
    }
    allAvailable &&= available;
    const row = document.createElement("li");
    row.textContent = `${def.label}: ${detail}`;
    elements.modelStatus.append(row);
  }
  state.modelAvailable = allAvailable;
  elements.modelInstructions.hidden = allAvailable;
  if (!state.manifest) {
    elements.modelStatus.append(
      Object.assign(document.createElement("li"), {
        textContent:
          `No usable model manifest (${state.manifestStatus}). The page will not run inference ` +
          "without expected checksums; model weights are never redistributed.",
      }),
    );
  }
  if (!allAvailable) {
    elements.modelStatus.append(
      Object.assign(document.createElement("li"), {
        textContent:
          "Choose locally exported ONNX files below, or place them in model/ with a manifest.",
      }),
    );
  }
  setBusy(false);
}

async function acceptModelFile(def, file) {
  if (!file) return;
  clearError();
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const entry = manifestEntry(def.role);
    const { sha256 } = await verifyModelIdentity(bytes, entry, {
      role: def.role,
      label: def.label,
      manifestUrl: MODEL_MANIFEST_URL,
    });
    const url = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
    state.modelUrls.push(url);
    state.models[def.role] = {
      ...def,
      url,
      sha256,
      origin: file.name,
    };
  } catch (error) {
    state.models[def.role] = {
      ...def,
      url: def.servedUrl,
      sha256: null,
      origin: "served",
    };
    showError(error?.message || String(error));
  }
  await probeModels();
}

function renderOnsets(drumOnsets, mixtureOnsets, frames) {
  const counts = (onsets) => {
    const map = new Map();
    for (const onset of onsets) map.set(onset.label, (map.get(onset.label) || 0) + 1);
    return [...map.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([label, count]) => `${label} ${count}`)
      .join(", ");
  };
  elements.onsetSummary.textContent =
    `${drumOnsets.length} onsets on the drum stem` +
    (counts(drumOnsets) ? ` (${counts(drumOnsets)})` : "") +
    `; ${mixtureOnsets.length} on the mixture` +
    (counts(mixtureOnsets) ? ` (${counts(mixtureOnsets)})` : "") +
    `; ${(frames / 100).toFixed(2)} s at 100 fps. Fixed velocity ${FIXED_VELOCITY}; simplified peak picking, not madmom.`;

  elements.onsetBody.replaceChildren();
  const fragment = document.createDocumentFragment();
  const rows = [
    ...drumOnsets.map((onset) => ({ ...onset, source: "drums" })),
    ...mixtureOnsets.map((onset) => ({ ...onset, source: "mixture" })),
  ]
    .sort((a, b) => a.time - b.time || a.pitch - b.pitch)
    .slice(0, 500);
  for (const onset of rows) {
    const row = document.createElement("tr");
    for (const text of [
      onset.time.toFixed(2),
      onset.source,
      onset.label,
      String(onset.pitch),
      onset.activation.toFixed(3),
    ]) {
      const cell = document.createElement("td");
      cell.textContent = text;
      row.append(cell);
    }
    fragment.append(row);
  }
  elements.onsetBody.append(fragment);
}

function finishJob() {
  state.runner = null;
  setBusy(false);
}

function renderResult(result) {
  const timings = { decode: state.decodeMs, ...result.timings };
  const dsp = timings.separationDsp || {};
  elements.timing.textContent =
    `End-to-end ${seconds((timings.decode || 0) + (timings.total || 0))}: ` +
    `decode ${seconds(timings.decode)}, ` +
    `model load ${seconds((timings.separationLoad || 0) + (timings.adtofLoad || 0))}, ` +
    `separation ${seconds(timings.separation)} (STFT ${seconds(dsp.stft_ms)}, ` +
    `ONNX ${seconds(dsp.model_total_ms)}, Wiener ${seconds(dsp.wiener_ms)}, ` +
    `iSTFT ${seconds(dsp.istft_ms)}), drumless WAV ${seconds(timings.drumlessExport)}, ` +
    `ADTOF ${seconds((timings.drumsFeatures || 0) + (timings.drumsInference || 0) + (timings.mixtureFeatures || 0) + (timings.mixtureInference || 0))}, ` +
    `MIDI ${seconds(timings.midi)}.`;

  const separation = result.chunking?.separation;
  elements.separationSummary.textContent =
    `${result.nSamples} samples per channel (${(result.nSamples / SAMPLE_RATE).toFixed(2)} s), ` +
    `${result.frames} STFT frames, drums-only Open-Unmix with niter=0, ` +
    `${separation?.chunks ?? 1} separation chunk(s) of ` +
    `${((separation?.chunkSamples ?? result.nSamples) / SAMPLE_RATE).toFixed(1)} s ` +
    `with ${((separation?.overlapSamples ?? 0) / SAMPLE_RATE).toFixed(1)} s overlap.`;

  const memory = result.memory || {};
  const parts = [];
  if (memory.jsHeapBytes) parts.push(`${(memory.jsHeapBytes / 1048576).toFixed(1)} MiB worker JS heap`);
  if (memory.wasmBytes) parts.push(`${(memory.wasmBytes / 1048576).toFixed(1)} MiB WASM linear memory`);
  if (performance.memory) parts.push(`${(performance.memory.usedJSHeapSize / 1048576).toFixed(1)} MiB page JS heap`);
  elements.heap.textContent = `After the run: ${parts.join(", ") || "memory not observable"}.`;

  renderOnsets(result.onsets.drums, result.onsets.mixture, result.onsets.drumFrames);
  elements.downloadDrumsMidi.href = objectUrl(
    new Blob([result.exports.drumsMidi], { type: "audio/midi" }),
  );
  elements.downloadDrumsMidi.download = `${baseName()}-drums.mid`;
  elements.downloadMixtureMidi.href = objectUrl(
    new Blob([result.exports.mixtureMidi], { type: "audio/midi" }),
  );
  elements.downloadMixtureMidi.download = `${baseName()}-mixture.mid`;
  elements.results.hidden = false;
  setStage("Done", 1);
}

async function run() {
  if (!state.file || state.runner) return;
  clearError();
  revokeUrls();
  clearDownloads();
  elements.results.hidden = true;
  state.partial = null;
  const controller = new AbortController();
  state.controller = controller;
  const signal = controller.signal;
  setBusy(true);
  try {
    setStage("Decoding audio", 0.03);
    const decodeStarted = performance.now();
    const fileBuffer = await state.file.arrayBuffer();
    const audioBuffer = await decodeAudioData(fileBuffer, { signal });
    throwIfAborted(signal);
    state.decodeMs = performance.now() - decodeStarted;
    const stereo = toStereo(audioBuffer);
    const monoMixture = toMono(audioBuffer);

    const jobId = `job-${++state.jobCounter}`;
    const runner = createJobRunner({
      spawnWorker: () =>
        new Worker(new URL("./pipeline-worker.js", import.meta.url), { type: "module" }),
      onProgress: (message) =>
        setStage(stageLabel(message.stage), message.fraction, message.detail),
      onPartial: (message) => {
        state.partial = message.payload;
        if (message.payload?.drumlessWav) {
          elements.downloadDrumless.href = objectUrl(
            new Blob([message.payload.drumlessWav], { type: "audio/wav" }),
          );
          elements.downloadDrumless.download = `${baseName()}-drumless.wav`;
          // Make the drumless download usable immediately, so it survives a
          // later transcription error or cancellation. MIDI links stay absent
          // until the final result fills them in.
          elements.results.hidden = false;
        }
      },
      onResult: (message) => {
        renderResult(message.payload);
        finishJob();
      },
      onError: (message) => {
        showError(message.message);
        setStage("Failed", 0);
        finishJob();
      },
      onCancelled: () => {
        setStage("Cancelled", 0);
        finishJob();
      },
    });
    state.runner = runner;

    runner.start(
      jobId,
      {
        // onnxruntime-web is imported by the worker itself.
        separationUrl: new URL(state.models.drums.url, document.baseURI).href,
        adtofUrl: new URL(state.models.adtof.url, document.baseURI).href,
        separationSha256: state.models.drums.sha256,
        adtofSha256: state.models.adtof.sha256,
        samples: stereo.samples,
        channels: stereo.channels,
        nSamples: stereo.nSamples,
        monoMixture,
        chunking: {
          separationChunkSamples: Math.round(DEFAULT_CHUNK_SECONDS * SAMPLE_RATE),
          separationOverlapSamples: Math.round(DEFAULT_OVERLAP_SECONDS * SAMPLE_RATE),
          adtofChunkFrames: DEFAULT_CHUNK_FRAMES,
          adtofOverlapFrames: DEFAULT_OVERLAP_FRAMES,
        },
      },
      [stereo.samples.buffer, monoMixture.buffer],
    );
  } catch (error) {
    if (error?.name === "AbortError") {
      setStage("Cancelled", 0);
    } else {
      showError(String(error?.message || error));
      setStage("Failed", 0);
    }
    state.runner?.terminate();
    state.runner = null;
    setBusy(false);
  } finally {
    state.controller = null;
  }
}

elements.fileInput.addEventListener("change", () => {
  state.file = elements.fileInput.files?.[0] || null;
  elements.fileName.textContent = state.file
    ? `${state.file.name} (${state.file.size} bytes)`
    : "No file selected.";
  elements.runButton.disabled = !state.file || !state.modelAvailable || !!state.runner;
});
elements.runButton.addEventListener("click", run);
elements.cancelButton.addEventListener("click", () => {
  state.runner?.cancel();
  state.controller?.abort();
  setStage("Cancelled", 0);
  setBusy(false);
});
for (const def of MODEL_DEFS) {
  def.input?.addEventListener("change", () => {
    acceptModelFile(def, def.input.files?.[0] || null);
  });
}

setBusy(false);
(async () => {
  await loadManifest();
  await probeModels();
})();
