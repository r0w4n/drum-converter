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
import {
  MESSAGE,
  cancelMessage,
  isMessage,
  runMessage,
  stageLabel,
} from "./worker-protocol.js";

const elements = {
  fileInput: document.getElementById("file-input"),
  fileName: document.getElementById("file-name"),
  modelStatus: document.getElementById("model-status"),
  modelInstructions: document.getElementById("model-instructions"),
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

const state = {
  file: null,
  controller: null,
  worker: null,
  jobId: null,
  jobCounter: 0,
  decodeMs: 0,
  partial: null,
  modelAvailable: false,
  urls: [],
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

function baseName() {
  return (state.file?.name || "audio").replace(/\.[^.]+$/, "");
}

async function probeModels() {
  elements.modelStatus.replaceChildren();
  const checks = [
    ["Open-Unmix drums core", DRUMS_MODEL_URL],
    ["ADTOF", ADTOF_MODEL_URL],
  ];
  let allAvailable = true;
  for (const [label, url] of checks) {
    let available = false;
    try {
      available = (await fetch(url, { method: "HEAD" })).ok;
    } catch {
      available = false;
    }
    allAvailable &&= available;
    const row = document.createElement("li");
    row.textContent = `${label}: ${available ? `found at ${url}` : `missing at ${url}`}`;
    elements.modelStatus.append(row);
  }
  state.modelAvailable = allAvailable;
  elements.modelInstructions.hidden = allAvailable;
  if (!allAvailable) {
    elements.modelStatus.append(
      Object.assign(document.createElement("li"), {
        textContent:
          "The demo can still decode audio, but separation and transcription need both local models.",
      }),
    );
  }
  setBusy(false);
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

function terminateWorker() {
  state.worker?.terminate();
  state.worker = null;
  state.jobId = null;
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
  if (!state.file || state.worker) return;
  clearError();
  revokeUrls();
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
    state.jobId = jobId;
    const worker = new Worker(new URL("./pipeline-worker.js", import.meta.url), {
      type: "module",
    });
    state.worker = worker;

    worker.onmessage = (event) => {
      const message = event.data;
      if (!isMessage(message) || message.id !== state.jobId) return;
      if (message.type === MESSAGE.PROGRESS) {
        setStage(stageLabel(message.stage), message.fraction, message.detail);
      } else if (message.type === MESSAGE.PARTIAL) {
        state.partial = message.payload;
        if (message.payload?.drumlessWav) {
          elements.downloadDrumless.href = objectUrl(
            new Blob([message.payload.drumlessWav], { type: "audio/wav" }),
          );
          elements.downloadDrumless.download = `${baseName()}-drumless.wav`;
        }
      } else if (message.type === MESSAGE.RESULT) {
        renderResult(message.payload);
        terminateWorker();
        setBusy(false);
      } else if (message.type === MESSAGE.ERROR) {
        showError(message.message);
        setStage("Failed", 0);
        terminateWorker();
        setBusy(false);
      } else if (message.type === MESSAGE.CANCELLED) {
        setStage("Cancelled", 0);
        terminateWorker();
        setBusy(false);
      }
    };
    worker.onerror = (event) => {
      showError(event.message || "The pipeline worker failed.");
      setStage("Failed", 0);
      terminateWorker();
      setBusy(false);
    };

    worker.postMessage(
      runMessage(jobId, {
        // onnxruntime-web is imported by the worker itself.
        separationUrl: new URL(DRUMS_MODEL_URL, document.baseURI).href,
        adtofUrl: new URL(ADTOF_MODEL_URL, document.baseURI).href,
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
      }),
      [stereo.samples.buffer, monoMixture.buffer],
    );
  } catch (error) {
    if (error?.name === "AbortError") {
      setStage("Cancelled", 0);
    } else {
      showError(String(error?.message || error));
      setStage("Failed", 0);
    }
    terminateWorker();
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
  elements.runButton.disabled = !state.file || !state.modelAvailable || !!state.worker;
});
elements.runButton.addEventListener("click", run);
elements.cancelButton.addEventListener("click", () => {
  if (state.worker && state.jobId) state.worker.postMessage(cancelMessage(state.jobId));
  terminateWorker();
  state.controller?.abort();
  setStage("Cancelled", 0);
  setBusy(false);
});

setBusy(false);
probeModels();

