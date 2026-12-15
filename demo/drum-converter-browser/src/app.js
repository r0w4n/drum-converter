// UI wiring for the end-to-end Drum Converter browser demo.
//
// File -> Web Audio decode -> Open-Unmix drums separation (ONNX WASM) ->
// drumless WAV export -> ADTOF transcription of the drum stem and the mixture
// -> MIDI export. Every stage is local; nothing is uploaded.

import {
  SAMPLE_RATE,
  decodeAudioData,
  deinterleaveToArrays,
  stereoToMono,
  throwIfAborted,
  toMono,
  toStereo,
} from "./audio.js";
import { encodeWav } from "./wav.js";
import {
  DRUMS_MODEL_URL,
  ModelUnavailableError as SeparationModelUnavailableError,
  loadModel as loadSeparationModel,
  separateDrums,
} from "./separation.js";
import { FeatureExtractor } from "./adtof/features.js";
import {
  ADTOF_MODEL_URL,
  ModelUnavailableError as AdtofModelUnavailableError,
  loadModel as loadAdtofModel,
  runInference,
} from "./adtof/inference.js";
import { FIXED_VELOCITY, pickOnsets } from "./adtof/peak-picking.js";
import { writeMidi } from "./adtof/midi.js";

const ort = globalThis.ort;
if (ort) {
  ort.env.wasm.numThreads = 1; // plain static hosting is not cross-origin isolated
  // Absolute URL: onnxruntime-web resolves its .mjs/.wasm assets relative to
  // the loaded script, so a relative prefix would be duplicated.
  ort.env.wasm.wasmPaths = new URL(
    "./node_modules/onnxruntime-web/dist/",
    document.baseURI,
  ).href;
  ort.env.logLevel = "error";
}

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
  separationModel: null,
  adtofModel: null,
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

function wasmMemoryBytes() {
  let max = 0;
  for (const memory of globalThis.__wasmMemories || []) {
    try {
      max = Math.max(max, memory.buffer.byteLength);
    } catch {
      // A detached or closed memory cannot be measured; ignore it.
    }
  }
  return max || null;
}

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

async function run() {
  if (!state.file || state.controller) return;
  if (!ort) {
    showError(
      "onnxruntime-web is not loaded. Run `npm install` in demo/drum-converter-browser and serve the page with tools/serve.mjs.",
    );
    return;
  }
  clearError();
  revokeUrls();
  elements.results.hidden = true;
  const controller = new AbortController();
  state.controller = controller;
  const signal = controller.signal;
  setBusy(true);
  const timings = {};
  const started = performance.now();
  let mark = performance.now();
  try {
    setStage("Decoding audio", 0.03);
    const fileBuffer = await state.file.arrayBuffer();
    const audioBuffer = await decodeAudioData(fileBuffer, { signal });
    throwIfAborted(signal);
    timings.decode = performance.now() - mark;
    mark = performance.now();

    setStage("Preparing stereo and mono input", 0.08);
    const stereo = toStereo(audioBuffer);
    const monoMixture = toMono(audioBuffer);

    setStage("Loading Open-Unmix drums model", 0.12);
    if (!state.separationModel) {
      state.separationModel = await loadSeparationModel(ort, { signal });
    }
    timings.separationLoad = performance.now() - mark;
    mark = performance.now();

    setStage("Separating drums (STFT, ONNX mask, Wiener, iSTFT)", 0.2);
    const separated = await separateDrums({
      ort,
      session: state.separationModel.session,
      samples: stereo.samples,
      channels: stereo.channels,
      nSamples: stereo.nSamples,
      signal,
    });
    throwIfAborted(signal);
    timings.separation = performance.now() - mark;
    timings.separationDsp = separated.timings;
    mark = performance.now();

    setStage("Encoding drumless WAV", 0.6);
    const drumlessChannels = deinterleaveToArrays(
      separated.drumless,
      stereo.channels,
      stereo.nSamples,
    );
    const wav = encodeWav(drumlessChannels, SAMPLE_RATE);
    elements.downloadDrumless.href = objectUrl(new Blob([wav], { type: "audio/wav" }));
    elements.downloadDrumless.download = `${baseName()}-drumless.wav`;
    timings.drumlessExport = performance.now() - mark;
    mark = performance.now();

    const drumsMono = stereoToMono(separated.drums, stereo.channels, stereo.nSamples);
    const extractor = new FeatureExtractor();

    setStage("Loading ADTOF model", 0.65);
    if (!state.adtofModel) {
      state.adtofModel = await loadAdtofModel(ort, { signal });
    }
    timings.adtofLoad = performance.now() - mark;
    mark = performance.now();

    setStage("Extracting features from the drum stem", 0.7);
    const drumFeatures = await extractor.extractAsync(drumsMono, { signal });
    throwIfAborted(signal);
    timings.drumsFeatures = performance.now() - mark;
    mark = performance.now();

    setStage("Transcribing the drum stem", 0.78);
    const drumInference = await runInference(
      ort,
      state.adtofModel.session,
      drumFeatures.features,
      drumFeatures.frames,
      drumFeatures.bands,
    );
    throwIfAborted(signal);
    timings.drumsInference = performance.now() - mark;
    mark = performance.now();

    setStage("Extracting features from the mixture", 0.84);
    const mixtureFeatures = await extractor.extractAsync(monoMixture, { signal });
    throwIfAborted(signal);
    timings.mixtureFeatures = performance.now() - mark;
    mark = performance.now();

    setStage("Transcribing the mixture", 0.92);
    const mixtureInference = await runInference(
      ort,
      state.adtofModel.session,
      mixtureFeatures.features,
      mixtureFeatures.frames,
      mixtureFeatures.bands,
    );
    throwIfAborted(signal);
    timings.mixtureInference = performance.now() - mark;
    mark = performance.now();

    setStage("Writing MIDI", 0.96);
    const drumOnsets = pickOnsets(drumInference.activations, drumFeatures.frames);
    const mixtureOnsets = pickOnsets(mixtureInference.activations, mixtureFeatures.frames);
    elements.downloadDrumsMidi.href = objectUrl(
      new Blob([writeMidi(drumOnsets, { velocity: FIXED_VELOCITY, trackName: "Drum stem" })], {
        type: "audio/midi",
      }),
    );
    elements.downloadDrumsMidi.download = `${baseName()}-drums.mid`;
    elements.downloadMixtureMidi.href = objectUrl(
      new Blob([writeMidi(mixtureOnsets, { velocity: FIXED_VELOCITY, trackName: "Mixture" })], {
        type: "audio/midi",
      }),
    );
    elements.downloadMixtureMidi.download = `${baseName()}-mixture.mid`;
    timings.midi = performance.now() - mark;
    timings.total = performance.now() - started;

    const dsp = separated.timings;
    elements.timing.textContent =
      `End-to-end ${seconds(timings.total)}: decode ${seconds(timings.decode)}, ` +
      `model load ${seconds(timings.separationLoad + timings.adtofLoad)}, ` +
      `separation ${seconds(timings.separation)} (STFT ${seconds(dsp.stft_ms)}, ` +
      `ONNX ${seconds(dsp.model_total_ms)}, Wiener ${seconds(dsp.wiener_ms)}, ` +
      `iSTFT ${seconds(dsp.istft_ms)}), drumless WAV ${seconds(timings.drumlessExport)}, ` +
      `ADTOF ${seconds(timings.drumsFeatures + timings.drumsInference + timings.mixtureFeatures + timings.mixtureInference)}, ` +
      `MIDI ${seconds(timings.midi)}.`;
    elements.separationSummary.textContent =
      `${stereo.nSamples} samples per channel (${(stereo.nSamples / SAMPLE_RATE).toFixed(2)} s), ` +
      `${separated.frames} STFT frames, drums-only Open-Unmix with niter=0.`;
    if (performance.memory || wasmMemoryBytes()) {
      const heap = performance.memory
        ? `${(performance.memory.usedJSHeapSize / 1048576).toFixed(1)} MiB JS heap`
        : null;
      const wasm = wasmMemoryBytes()
        ? `${(wasmMemoryBytes() / 1048576).toFixed(1)} MiB WASM linear memory`
        : null;
      elements.heap.textContent = `After the run: ${[heap, wasm].filter(Boolean).join(", ")}.`;
    }
    renderOnsets(drumOnsets, mixtureOnsets, drumFeatures.frames);
    elements.results.hidden = false;
    setStage("Done", 1);
  } catch (error) {
    if (error?.name === "AbortError") {
      setStage("Cancelled", 0);
    } else {
      const known =
        error instanceof SeparationModelUnavailableError ||
        error instanceof AdtofModelUnavailableError;
      showError(known ? error.message : String(error?.message || error));
      setStage("Failed", 0);
    }
  } finally {
    state.controller = null;
    setBusy(false);
  }
}

elements.fileInput.addEventListener("change", () => {
  state.file = elements.fileInput.files?.[0] || null;
  elements.fileName.textContent = state.file
    ? `${state.file.name} (${state.file.size} bytes)`
    : "No file selected.";
  elements.runButton.disabled = !state.file || !state.modelAvailable || !!state.controller;
});
elements.runButton.addEventListener("click", run);
elements.cancelButton.addEventListener("click", () => state.controller?.abort());

setBusy(false);
probeModels();
