// UI wiring for the ADTOF browser demo: file selection, staged processing with
// progress and cancellation, onset rendering and MIDI download.

import * as ort from "onnxruntime-web";

import { loadAudioFile } from "./audio.js";
import { FeatureExtractor } from "./features.js";
import { FIXED_VELOCITY, pickOnsets } from "./peak-picking.js";
import { writeMidi } from "./midi.js";
import { DEFAULT_MODEL_URL, ModelUnavailableError, loadModel, runInference } from "./transcriber.js";

ort.env.wasm.numThreads = 1; // plain static hosting is not cross-origin isolated
ort.env.logLevel = "error";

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
  onsetSummary: document.getElementById("onset-summary"),
  onsetBody: document.getElementById("onset-body"),
  download: document.getElementById("download-midi"),
};

const state = {
  file: null,
  controller: null,
  downloadUrl: null,
  modelAvailable: false,
  model: null,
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

function formatSeconds(value) {
  return `${value.toFixed(2)} s`;
}

async function probeModel() {
  try {
    const response = await fetch(DEFAULT_MODEL_URL, { method: "HEAD" });
    state.modelAvailable = response.ok;
  } catch {
    state.modelAvailable = false;
  }
  elements.modelInstructions.hidden = state.modelAvailable;
  elements.modelStatus.textContent = state.modelAvailable
    ? `Local model found at ${DEFAULT_MODEL_URL}.`
    : `No model at ${DEFAULT_MODEL_URL}. The demo still runs feature extraction, but transcription needs the model (see below).`;
  setBusy(false);
}

function renderOnsets(onsets, frames, elapsed) {
  const counts = new Map();
  for (const onset of onsets) counts.set(onset.label, (counts.get(onset.label) || 0) + 1);
  const summary = [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([label, count]) => `${label} ${count}`)
    .join(", ");
  elements.onsetSummary.textContent =
    `${onsets.length} onsets from ${frames} frames (${(frames / 100).toFixed(2)} s of audio)` +
    (summary ? `: ${summary}` : "") +
    `. Fixed velocity ${FIXED_VELOCITY}; simplified peak picking, not madmom.`;
  elements.timing.textContent = `End-to-end: ${formatSeconds(elapsed.total)} (decode ${formatSeconds(
    elapsed.decode,
  )}, features ${formatSeconds(elapsed.features)}, model load ${formatSeconds(
    elapsed.modelLoad,
  )}, inference ${formatSeconds(elapsed.inference)}).`;

  elements.onsetBody.replaceChildren();
  const fragment = document.createDocumentFragment();
  for (const onset of onsets.slice(0, 500)) {
    const row = document.createElement("tr");
    for (const text of [
      onset.time.toFixed(2),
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
  elements.results.hidden = false;
}

function offerMidi(onsets) {
  const midi = writeMidi(onsets, { velocity: FIXED_VELOCITY });
  if (state.downloadUrl) URL.revokeObjectURL(state.downloadUrl);
  state.downloadUrl = URL.createObjectURL(new Blob([midi], { type: "audio/midi" }));
  elements.download.href = state.downloadUrl;
  elements.download.download = "adtof-transcription.mid";
}

async function transcribe() {
  if (!state.file || state.controller) return;
  clearError();
  elements.results.hidden = true;
  const controller = new AbortController();
  state.controller = controller;
  const signal = controller.signal;
  setBusy(true);
  const timings = { decode: 0, features: 0, modelLoad: 0, inference: 0, total: 0 };
  const started = performance.now();
  try {
    let mark = performance.now();
    setStage("Decoding audio");
    const audio = await loadAudioFile(state.file, {
      signal,
      onStage: (stage) => setStage(stage[0].toUpperCase() + stage.slice(1)),
    });
    timings.decode = (performance.now() - mark) / 1000;
    mark = performance.now();

    const extractor = new FeatureExtractor();
    const extracted = await extractor.extractAsync(audio.samples, {
      signal,
      onProgress: (done, total) =>
        setStage("Extracting 84-bin features", done / total, `${done}/${total} frames`),
    });
    timings.features = (performance.now() - mark) / 1000;
    mark = performance.now();

    setStage("Loading ADTOF ONNX model");
    if (!state.model) {
      state.model = await loadModel(ort, {
        signal,
        onProgress: (loaded, total) =>
          setStage("Loading ADTOF ONNX model", loaded / total, `${loaded}/${total} bytes`),
      });
    }
    timings.modelLoad = (performance.now() - mark) / 1000;
    mark = performance.now();

    setStage("Running WASM inference");
    const { activations } = await runInference(
      ort,
      state.model.session,
      extracted.features,
      extracted.frames,
      extracted.bands,
    );
    timings.inference = (performance.now() - mark) / 1000;
    if (signal.aborted) throw new DOMException("cancelled", "AbortError");

    const onsets = pickOnsets(activations, extracted.frames);
    offerMidi(onsets);
    timings.total = (performance.now() - started) / 1000;
    renderOnsets(onsets, extracted.frames, timings);
    setStage("Done", 1);
  } catch (error) {
    if (error?.name === "AbortError") {
      setStage("Cancelled", 0);
    } else {
      const message = error instanceof ModelUnavailableError ? error.message : String(error?.message || error);
      showError(message);
      setStage("Failed", 0);
    }
  } finally {
    state.controller = null;
    setBusy(false);
  }
}

elements.fileInput.addEventListener("change", () => {
  state.file = elements.fileInput.files?.[0] || null;
  elements.fileName.textContent = state.file ? `${state.file.name} (${state.file.size} bytes)` : "No file selected.";
  elements.runButton.disabled = !state.file || !state.modelAvailable || !!state.controller;
});

elements.runButton.addEventListener("click", transcribe);
elements.cancelButton.addEventListener("click", () => state.controller?.abort());

setBusy(false);
probeModel();
