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
  needsMixtureInput,
  planConversion,
} from "./conversion-plan.js";
import { createCancelControl } from "./cancel-control.js";
import {
  buildAuditionData,
  createAuditionSession,
  selectExcerpt,
  sliceChannelMajor,
  subtractSamples,
} from "./audition.js";
import { createAuditionPlayer } from "./audition-player.js";
import { createBackingSession } from "./backing-session.js";
import {
  LANE_META,
  LANE_ORDER,
  createChartAuditioner,
  createDraftChart,
  eventsFromOnsets,
} from "./chart-editor.js";
import {
  MODEL_MANIFEST_URL,
  loadModelManifest,
  verifyModelIdentity,
} from "./model-manifest.js";
import { stageLabel } from "./worker-protocol.js";
import {
  assessResources,
  formatBytes,
  formatResourceReport,
  readAudioMetadata,
} from "./resource-report.js";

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
  downloadPackage: document.getElementById("download-package"),
  packageInput: document.getElementById("package-input"),
  backingInput: document.getElementById("backing-input"),
  backingStatus: document.getElementById("backing-status"),
  backingFacts: document.getElementById("backing-facts"),
  heap: document.getElementById("heap"),
  resourceReport: document.getElementById("resource-report"),
  audition: document.getElementById("audition"),
  excerptStart: document.getElementById("excerpt-start"),
  excerptEnd: document.getElementById("excerpt-end"),
  excerptContext: document.getElementById("excerpt-context"),
  auditionPlay: document.getElementById("audition-play"),
  auditionPause: document.getElementById("audition-pause"),
  auditionLoop: document.getElementById("audition-loop"),
  auditionMode: document.getElementById("audition-mode"),
  auditionLevel: document.getElementById("audition-level"),
  auditionLevelValue: document.getElementById("audition-level-value"),
  auditionSeek: document.getElementById("audition-seek"),
  auditionTime: document.getElementById("audition-time"),
  auditionStatus: document.getElementById("audition-status"),
  chart: document.getElementById("chart"),
  chartLanes: document.getElementById("chart-lanes"),
  chartUncertain: document.getElementById("chart-uncertain"),
  chartLane: document.getElementById("chart-lane"),
  chartAdd: document.getElementById("chart-add"),
  chartMove: document.getElementById("chart-move"),
  chartDelete: document.getElementById("chart-delete"),
  chartReassign: document.getElementById("chart-reassign"),
  chartUndo: document.getElementById("chart-undo"),
  chartReviewSection: document.getElementById("chart-review-section"),
  chartApprove: document.getElementById("chart-approve"),
  chartSave: document.getElementById("chart-save"),
  chartSelection: document.getElementById("chart-selection"),
  chartStatus: document.getElementById("chart-status"),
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

// The two-pass transcription is a research/comparison path. It must be
// requested explicitly (for example by tools/e2e_mdb.mjs) and is never the
// default production path.
const COMPARE_MIXTURE =
  new URLSearchParams(globalThis.location?.search || "").get("compare") === "mixture";

const state = {
  file: null,
  controller: null,
  runner: null,
  jobCounter: 0,
  decodeMs: 0,
  resourceReport: null,
  partial: null,
  modelAvailable: false,
  chartAvailable: false,
  compareMixture: COMPARE_MIXTURE,
  conversion: planConversion(),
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
  audioBuffer: null,
  fullBacking: null,
  originalExcerpt: null,
  originalChannels: 2,
  region: null,
  backing: createBackingSession({
    onRelease: () => {
      // The replaced backing owns the current playback graph and samples.
      state.audition.player?.stop();
      state.audition.player = null;
      state.audition.data = null;
      state.audition.session.begin();
    },
  }),
  audition: {
    session: createAuditionSession(),
    context: null,
    player: null,
    data: null,
    loop: true,
    sampleRate: SAMPLE_RATE,
  },
  chart: null,
  chartSelected: null,
  chartAuditioner: null,
};

function setStage(label, fraction = null, detail = "") {
  elements.progress.value = fraction === null ? 0 : Math.min(1, Math.max(0, fraction));
  elements.progressText.textContent = detail ? `${label}: ${detail}` : label;
}

function showError(message) {
  elements.error.hidden = false;
  elements.error.textContent = message;
}

/** Short, redacted estimate text before a run starts (no filename or path). */
function describeAssessment(assessment) {
  if (!assessment) return "";
  const estimates = assessment.estimates || {};
  const facts = [];
  if (estimates.inputBytes !== null && estimates.inputBytes !== undefined) {
    facts.push(`input ${formatBytes(estimates.inputBytes)}`);
  }
  if (estimates.durationSeconds !== null && estimates.durationSeconds !== undefined) {
    facts.push(`duration ${estimates.durationSeconds.toFixed(2)} s`);
  }
  if (estimates.decodedBytes !== null && estimates.decodedBytes !== undefined) {
    facts.push(`decoded ~${formatBytes(estimates.decodedBytes)}`);
  }
  if (estimates.outputBytes !== null && estimates.outputBytes !== undefined) {
    facts.push(`output ~${formatBytes(estimates.outputBytes)}`);
  }
  if (estimates.peakWorkingBytes !== null && estimates.peakWorkingBytes !== undefined) {
    facts.push(`peak working ~${formatBytes(estimates.peakWorkingBytes)}`);
  }
  if (assessment.storage?.checked) {
    facts.push(`storage ${formatBytes(assessment.storage.availableBytes)} available`);
  } else if (assessment.storage) {
    facts.push("storage not observable");
  }
  const lines = facts.length ? [`Resource estimate: ${facts.join(", ")}.`] : [];
  for (const warning of assessment.warnings || []) lines.push(`Note: ${warning}.`);
  for (const rejection of assessment.rejections || []) {
    lines.push(`Cannot start: ${rejection.message}` + (rejection.fallback ? ` ${rejection.fallback}` : ""));
  }
  return lines.join("\n");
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

// Release every object URL the page owns when it is left or replaced.
globalThis.addEventListener?.("pagehide", () => {
  revokeUrls();
  for (const url of state.modelUrls) URL.revokeObjectURL(url);
  state.modelUrls = [];
});

function clearDownloads() {
  for (const link of [
    elements.downloadDrumless,
    elements.downloadDrumsMidi,
    elements.downloadMixtureMidi,
    elements.downloadPackage,
  ]) {
    link.removeAttribute("href");
  }
  // A MIDI link without bytes must not look like a download.
  elements.downloadDrumsMidi.hidden = true;
  elements.downloadMixtureMidi.hidden = true;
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
  let separationAvailable = false;
  let adtofAvailable = false;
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
    if (def.role === "drums") separationAvailable = available;
    else adtofAvailable = available;
    const row = document.createElement("li");
    row.textContent = `${def.label}: ${detail}`;
    elements.modelStatus.append(row);
  }
  state.conversion = planConversion({
    separationAvailable,
    adtofAvailable,
    compareMixture: state.compareMixture,
  });
  // Separation is the only required model: without ADTOF the run still
  // exports the drumless backing, just without a chart.
  state.modelAvailable = state.conversion.canRun;
  state.chartAvailable = state.conversion.chart;
  elements.runButton.textContent = state.chartAvailable
    ? "Separate, transcribe and export"
    : "Separate and export backing";
  elements.modelInstructions.hidden = separationAvailable;
  if (!state.manifest) {
    elements.modelStatus.append(
      Object.assign(document.createElement("li"), {
        textContent:
          `No usable model manifest (${state.manifestStatus}). The page will not run inference ` +
          "without expected checksums; model weights are never redistributed.",
      }),
    );
  }
  if (!separationAvailable) {
    elements.modelStatus.append(
      Object.assign(document.createElement("li"), {
        textContent:
          "Choose locally exported ONNX files below, or place them in model/ with a manifest.",
      }),
    );
  } else if (state.conversion.warning) {
    elements.modelStatus.append(
      Object.assign(document.createElement("li"), { textContent: state.conversion.warning }),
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
    // A replacement model releases the URL it supersedes; otherwise every
    // re-pick would keep the old model bytes alive for the page's lifetime.
    const previous = state.models[def.role]?.objectUrl;
    if (previous) {
      URL.revokeObjectURL(previous);
      state.modelUrls = state.modelUrls.filter((item) => item !== previous);
    }
    state.modelUrls.push(url);
    state.models[def.role] = {
      ...def,
      url,
      objectUrl: url,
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

function renderOnsets(drumOnsets = [], mixtureOnsets = null, frames = 0) {
  const drums = drumOnsets || [];
  const mixture = mixtureOnsets || [];
  const counts = (onsets) => {
    const map = new Map();
    for (const onset of onsets) map.set(onset.label, (map.get(onset.label) || 0) + 1);
    return [...map.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([label, count]) => `${label} ${count}`)
      .join(", ");
  };
  const mixtureText =
    mixtureOnsets === null
      ? "; the mixture pass was not run"
      : `; ${mixture.length} on the mixture` +
        (counts(mixture) ? ` (${counts(mixture)})` : "");
  elements.onsetSummary.textContent =
    `${drums.length} onsets on the drum stem` +
    (counts(drums) ? ` (${counts(drums)})` : "") +
    mixtureText +
    `; ${(frames / 100).toFixed(2)} s at 100 fps. Fixed velocity ${FIXED_VELOCITY}; simplified peak picking, not madmom.`;

  elements.onsetBody.replaceChildren();
  const fragment = document.createDocumentFragment();
  const rows = [
    ...drums.map((onset) => ({ ...onset, source: "drums" })),
    ...mixture.map((onset) => ({ ...onset, source: "mixture" })),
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

function excerptRegion(totalSamples) {
  const rate = state.audition.sampleRate || SAMPLE_RATE;
  const start = Math.max(0, Number(elements.excerptStart.value) || 0) * rate;
  const endValue = elements.excerptEnd.value;
  const end = endValue === "" ? undefined : Math.max(0, Number(endValue)) * rate;
  const context = Math.max(0, Number(elements.excerptContext.value) || 0) * rate;
  return selectExcerpt({ startSample: start, endSample: end, totalSamples, contextSamples: context });
}

/** Copy an exact range from a decoded AudioBuffer, keeping channel layout. */
function sliceAudioBuffer(buffer, channels, start, end) {
  const length = end - start;
  const out = new Float32Array(channels * length);
  for (let channel = 0; channel < channels; channel++) {
    const data = buffer.getChannelData(Math.min(channel, buffer.numberOfChannels - 1));
    out.set(data.subarray(start, end), channel * length);
  }
  return out;
}

function setAuditionEnabled(enabled) {
  for (const element of [
    elements.auditionPlay,
    elements.auditionPause,
    elements.auditionLoop,
    elements.auditionMode,
    elements.auditionLevel,
    elements.auditionSeek,
  ]) {
    element.disabled = !enabled;
  }
}

function resetAudition() {
  state.audition.player?.stop();
  state.audition.player = null;
  state.audition.data = null;
  state.audition.loop = true;
  const token = state.audition.session.begin();
  elements.audition.hidden = true;
  elements.auditionPlay.textContent = "Play";
  elements.auditionLoop.textContent = "Loop: on";
  elements.auditionLoop.setAttribute("aria-pressed", "true");
  elements.auditionMode.checked = false;
  elements.auditionLevel.value = "100";
  elements.auditionLevelValue.textContent = "100%";
  elements.auditionSeek.value = "0";
  elements.auditionTime.textContent = "0.00 s / 0.00 s";
  elements.auditionStatus.textContent = "Processing… the passage loads as soon as separation finishes.";
  setAuditionEnabled(false);
  return token;
}

function auditionDuration() {
  const rate = state.audition.sampleRate || SAMPLE_RATE;
  return state.audition.data ? state.audition.data.nSamples / rate : 0;
}

function ensureAuditionPlayer() {
  if (state.audition.player) return state.audition.player;
  if (!state.audition.data) return null;
  const AudioContextClass = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!AudioContextClass) {
    elements.auditionStatus.textContent = "Web Audio is unavailable, so the passage cannot play.";
    return null;
  }
  state.audition.context ||= new AudioContextClass();
  const player = createAuditionPlayer({
    context: state.audition.context,
    sampleRate: state.audition.sampleRate || SAMPLE_RATE,
  });
  const matching = player.load(state.audition.data);
  player.setLoop(state.audition.loop);
  player.setDrumLevel(Number(elements.auditionLevel.value) / 100);
  player.setMode(elements.auditionMode.checked ? "matched" : "original");
  state.audition.player = player;
  elements.auditionStatus.textContent =
    `Passage ready: ${auditionDuration().toFixed(2)} s at source ` +
    `${(state.audition.region.start / SAMPLE_RATE).toFixed(2)} s. ` +
    `Matched audition gain ${matching.gain.toFixed(2)}× (bounded so it cannot clip).`;
  return player;
}

/** Publish playable excerpt data and keep the existing player in sync. */
function setAuditionData(data, region, note = "") {
  const rate = state.audition.sampleRate || SAMPLE_RATE;
  state.audition.data = data;
  state.audition.region = region;
  if (state.audition.player) {
    state.audition.player.load(data);
    state.audition.player.setLoop(state.audition.loop);
    state.audition.player.setDrumLevel(Number(elements.auditionLevel.value) / 100);
    state.audition.player.setMode(elements.auditionMode.checked ? "matched" : "original");
  }
  elements.audition.hidden = false;
  setAuditionEnabled(true);
  elements.auditionSeek.value = "0";
  elements.auditionTime.textContent = `0.00 s / ${(region.length / rate).toFixed(2)} s`;
  const trimmed = (region.contextLength - region.length) / rate;
  elements.auditionStatus.textContent =
    `Passage loaded: ${(region.length / rate).toFixed(2)} s at source ` +
    `${(region.start / rate).toFixed(2)} s ` +
    `(${trimmed > 0 ? `${trimmed.toFixed(2)} s context trimmed exactly` : "no context"}).` +
    (note ? ` ${note}` : "");
}

/**
 * Rebuild the passage from the already separated full backing. This is what
 * makes changing the excerpt fields cheap: the decoded original and the full
 * separation are reused instead of running the pipeline again.
 */
function applyRegionToAudition(region = state.region, note = "Re-sliced from the loaded separation.") {
  if (!region || !state.fullBacking) return false;
  // A normal run re-slices the decoded original; an imported backing has no
  // separate original, so the backing itself is the original (drums are zero).
  const original = state.audioBuffer
    ? sliceAudioBuffer(state.audioBuffer, state.originalChannels, region.start, region.end)
    : sliceChannelMajor(
        state.fullBacking.samples,
        state.fullBacking.channels,
        state.fullBacking.nSamples,
        region.start,
        region.end,
      );
  const backingContext = sliceChannelMajor(
    state.fullBacking.samples,
    state.fullBacking.channels,
    state.fullBacking.nSamples,
    region.contextStart,
    region.contextEnd,
  );
  const data = buildAuditionData({
    original,
    backingContext,
    channels: state.originalChannels,
    region,
  });
  state.region = region;
  state.originalExcerpt = original;
  state.chartAuditioner = null;
  state.audition.session.setSeparation(state.audition.session.generation, data);
  setAuditionData(data, region, note);
  return true;
}

/** Apply the worker's excerpt-plus-context preview before the full run ends. */
function applyAuditionPreview(preview, token) {
  const region = state.region;
  if (!state.audition.session.isCurrent(token) || !region || !state.originalExcerpt) return;
  if (preview.nSamples !== region.length) return;
  const data = {
    backing: preview.samples,
    drums: subtractSamples(state.originalExcerpt, preview.samples),
    original: state.originalExcerpt,
    channels: preview.channels,
    nSamples: region.length,
  };
  if (!state.audition.session.setSeparation(token, data)) return;
  setAuditionData(data, region, "Preview separated from the excerpt plus context.");
}

function updateAuditionTime() {
  const duration = auditionDuration();
  const position = state.audition.player?.position() ?? 0;
  elements.auditionTime.textContent = `${position.toFixed(2)} s / ${duration.toFixed(2)} s`;
  if (duration > 0) {
    elements.auditionSeek.value = String(Math.round((position / duration) * 1000));
  }
}

function startAuditionTicker() {
  cancelAnimationFrame(state.audition.frame || 0);
  const tick = () => {
    if (!state.audition.player?.playing) {
      updateAuditionTime();
      return;
    }
    updateAuditionTime();
    if (state.chart) {
      const auditioner = ensureChartAuditioner();
      if (auditioner) {
        if (!auditioner.playing) {
          syncChartAuditioner();
          auditioner.play();
        }
        for (const event of auditioner.poll().events) playChartEvent(event);
      }
    }
    state.audition.frame = requestAnimationFrame(tick);
  };
  state.audition.frame = requestAnimationFrame(tick);
}

function playAudition() {
  const player = ensureAuditionPlayer();
  if (!player) return;
  player.play();
  const auditioner = syncChartAuditioner();
  auditioner?.play();
  elements.auditionPlay.textContent = "Resume";
  startAuditionTicker();
}

function pauseAudition() {
  state.audition.player?.pause();
  state.chartAuditioner?.pause();
  updateAuditionTime();
}

function seekAudition(seconds) {
  const player = ensureAuditionPlayer();
  if (!player) return;
  const duration = auditionDuration();
  const target = Math.min(duration, Math.max(0, seconds));
  player.seek(target);
  state.chartAuditioner?.seekSample(
    (state.region?.start ?? 0) + Math.round(target * (state.audition.sampleRate || SAMPLE_RATE)),
  );
  updateAuditionTime();
}

function setAuditionLevel(value) {
  const percent = Math.min(100, Math.max(0, Math.round(Number(value) || 0)));
  elements.auditionLevel.value = String(percent);
  elements.auditionLevelValue.textContent = `${percent}%`;
  state.audition.player?.setDrumLevel(percent / 100);
}

function toggleAuditionLoop() {
  state.audition.loop = !state.audition.loop;
  state.audition.player?.setLoop(state.audition.loop);
  state.chartAuditioner?.setLoop(state.audition.loop);
  elements.auditionLoop.textContent = state.audition.loop ? "Loop: on" : "Loop: off";
  elements.auditionLoop.setAttribute("aria-pressed", String(state.audition.loop));
}

function setAuditionMode(matched) {
  state.audition.player?.setMode(matched ? "matched" : "original");
}

/** Manifest facts for a package built from a finished run. */
function packageManifest() {
  return {
    processing: {
      identity: "drum-converter-browser-alpha",
      pipeline: "drum-converter",
      pipelineVersion: "0.1.0",
    },
    timeline: { timeOriginSample: 0 },
  };
}

function publishPackageDownload(entry) {
  if (!entry?.packageBytes) {
    elements.downloadPackage.removeAttribute("href");
    return;
  }
  elements.downloadPackage.href = objectUrl(
    new Blob([entry.packageBytes], { type: "application/zip" }),
  );
  elements.downloadPackage.download = `${baseName()}${".rudimentsong"}`;
}

/** Report the exact sample clock and chart state of the current backing. */
function renderBacking(entry) {
  if (!entry) return;
  const { timeline, markers } = entry;
  const rate = entry.sampleRate;
  const marker = (sample) => `${sample} (${(sample / rate).toFixed(3)} s)`;
  const facts = [
    `${timeline.nSamples} samples`,
    `${entry.channels} ch @ ${rate} Hz`,
    `${timeline.duration.toFixed(3)} s`,
    markers.firstAudibleSample >= 0
      ? `first marker ${marker(markers.firstAudibleSample)}, last marker ${marker(markers.lastAudibleSample)}`
      : "silent backing",
  ];
  if (markers.leadingSilentSamples) facts.push(`${markers.leadingSilentSamples} leading silent samples`);
  if (markers.trailingSilentSamples) facts.push(`${markers.trailingSilentSamples} trailing silent samples`);
  elements.backingFacts.textContent = facts.join(" · ");

  const chart = entry.chart.available
    ? "Drum chart attached."
    : "No drum chart: the backing still plays, seeks and loops.";
  const warnings = entry.warnings.length ? ` ${entry.warnings.join("; ")}.` : "";
  elements.backingStatus.textContent = `${entry.label}. ${chart}${warnings}`;
}

/**
 * Make an opened backing playable. A normal run keeps the decoded original so
 * the excerpt fields still re-slice it; an imported package/WAV has no separate
 * original and uses the backing itself.
 */
function loadBackingEntry(entry, { fromRun = false } = {}) {
  state.audition.sampleRate = entry.sampleRate;
  state.originalChannels = entry.channels;
  if (!fromRun) state.audioBuffer = null;
  state.fullBacking = {
    samples: entry.samples,
    channels: entry.channels,
    nSamples: entry.nSamples,
  };
  state.audition.session.begin();
  const region = fromRun
    ? excerptRegion(entry.nSamples)
    : selectExcerpt({
        startSample: 0,
        endSample: entry.nSamples,
        totalSamples: entry.nSamples,
        contextSamples: 0,
      });
  applyRegionToAudition(
    region,
    fromRun ? "" : "Opened locally without models or network.",
  );
  syncChartFromEntry(entry);
}

/** Import a saved package or a plain backing WAV; a bad file keeps the old one. */
async function openLocalBacking(kind, file) {
  if (!file) return;
  elements.backingStatus.textContent = `Reading ${file.name}…`;
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const entry =
      kind === "package"
        ? state.backing.openPackage(bytes)
        : state.backing.openBackingWav(bytes, { label: `Imported backing WAV (${file.name}, no chart)` });
    loadBackingEntry(entry);
    renderBacking(entry);
    publishPackageDownload(entry);
  } catch (error) {
    // The session is transactional, so the previous backing is still loaded.
    elements.backingStatus.textContent =
      `Could not open ${file.name}: ${error?.message || error}. ` +
      (state.backing.hasBacking ? "The previous backing is unchanged." : "No backing is loaded.");
  }
}


// ---------------------------------------------------------------------------
// Draft chart editor and one-clock event audition
// ---------------------------------------------------------------------------

function chartSampleAtPlayhead() {
  const rate = state.audition.sampleRate || SAMPLE_RATE;
  return Math.max(0, Math.round((state.audition.player?.position() ?? 0) * rate));
}

/** Load the optional draft chart that belongs to the current backing. */
function syncChartFromEntry(entry) {
  const chart = entry?.chart;
  if (!chart?.available || !chart.events?.length) {
    setDraftChart(null);
    return;
  }
  setDraftChart(
    createDraftChart({
      events: chart.events,
      edits: chart.edits,
      sampleRate: entry.sampleRate,
      sampleCount: entry.nSamples,
      reviewStatus: entry.manifest?.reviewStatus ?? "unreviewed",
    }),
  );
}

function setDraftChart(editor, note = "") {
  state.chart = editor;
  state.chartSelected = null;
  state.chartAuditioner = null;
  elements.chart.hidden = !editor;
  if (editor) renderChart(note);
}

function selectChartEvent(id) {
  state.chartSelected = state.chartSelected === id ? null : id;
  renderChart();
}

function renderChart(note = "") {
  const editor = state.chart;
  if (!editor) {
    elements.chartLanes.replaceChildren();
    elements.chartUncertain.textContent = "";
    elements.chartStatus.textContent = "No draft chart loaded.";
    return;
  }
  const rate = editor.sampleRate;
  elements.chartLanes.replaceChildren();
  const fragment = document.createDocumentFragment();
  for (const lane of editor.lanes()) {
    const row = document.createElement("div");
    row.className = "chart-lane";
    row.dataset.instrument = lane.instrument;
    row.dataset.audible = String(lane.audible);
    row.setAttribute("role", "listitem");

    const label = document.createElement("span");
    label.className = "chart-lane-label";
    const symbol = document.createElement("span");
    symbol.className = "chart-symbol";
    symbol.textContent = lane.symbol;
    label.append(symbol, document.createTextNode(`${lane.label} (${lane.eventCount})`));

    const solo = document.createElement("button");
    solo.type = "button";
    solo.textContent = lane.soloed ? "Solo: on" : "Solo";
    solo.setAttribute("aria-pressed", String(lane.soloed));
    solo.addEventListener("click", () => {
      editor.soloLane(lane.instrument);
      renderChart();
    });

    const mute = document.createElement("button");
    mute.type = "button";
    mute.textContent = lane.muted ? "Mute: on" : "Mute";
    mute.setAttribute("aria-pressed", String(lane.muted));
    mute.addEventListener("click", () => {
      editor.muteLane(lane.instrument);
      renderChart();
    });

    const hits = document.createElement("div");
    hits.className = "chart-events";
    for (const hit of lane.events) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `chart-event${hit.uncertain ? " uncertain" : ""}`;
      button.dataset.eventId = hit.id;
      button.setAttribute("aria-pressed", String(state.chartSelected === hit.id));
      button.textContent = `${hit.uncertain ? "?" : ""}${hit.time.toFixed(2)}s ${hit.articulation}`;
      button.title =
        `${lane.label} ${hit.articulation} at ${hit.time.toFixed(3)} s; ` +
        `${hit.scoreLabel}: ${hit.detectorScore ?? "none"}`;
      button.addEventListener("click", () => selectChartEvent(hit.id));
      hits.append(button);
    }
    row.append(label, solo, mute, hits);
    fragment.append(row);
  }
  elements.chartLanes.append(fragment);

  const regions = editor.uncertainRegions();
  elements.chartUncertain.textContent = regions.length
    ? `Uncertain regions (review them): ${regions.map((region) => region.text).join(" · ")}`
    : "No uncertain regions marked.";

  const sections = editor.reviewSections();
  const reviewed = sections.filter((section) => section.status === "reviewed").length;
  const selected = state.chartSelected
    ? editor.events({ includeDeleted: true }).find((event) => event.id === state.chartSelected)
    : null;
  elements.chartSelection.textContent = selected
    ? `Selected ${selected.origin} ${selected.instrument}/${selected.articulation} at ` +
      `${(selected.sample / rate).toFixed(3)} s${selected.deleted ? " (deleted)" : ""}.`
    : "No hit selected.";

  const status = [
    `Review: ${editor.reviewStatus} · ${reviewed}/${sections.length} sections reviewed`,
    `Scoring: ${editor.scoringEnabled ? "enabled" : "off"} (${editor.scoringReason})`,
  ];
  if (note) status.push(note);
  elements.chartStatus.textContent = status.join(" · ");

  elements.chartDelete.disabled = !selected || selected.deleted;
  elements.chartMove.disabled = !selected || selected.deleted;
  elements.chartReassign.disabled = !selected || selected.deleted;
  elements.chartUndo.disabled = !editor.canUndo;
  elements.chartApprove.disabled =
    editor.scoringEnabled || !sections.every((section) => section.status === "reviewed");
  const at = chartSampleAtPlayhead();
  const sectionAt = sections.find((section) => at >= section.startSample && at < section.endSample);
  elements.chartReviewSection.disabled = !sectionAt || sectionAt.status === "reviewed";

  if (elements.chartLane.options.length === 0) {
    for (const instrument of LANE_ORDER) {
      const option = document.createElement("option");
      option.value = instrument;
      option.textContent = `${LANE_META[instrument].symbol} ${LANE_META[instrument].label}`;
      elements.chartLane.append(option);
    }
  }
}

function chartAction(action) {
  try {
    action();
  } catch (error) {
    renderChart(`Edit refused: ${error?.message || error}`);
    return;
  }
  renderChart();
}

function addChartHit() {
  chartAction(() => {
    if (!state.chart) return;
    const id = state.chart.addHit({
      instrument: elements.chartLane.value || "snare",
      sample: chartSampleAtPlayhead(),
    });
    state.chartSelected = id;
  });
}

function deleteChartHit() {
  if (!state.chartSelected) return;
  chartAction(() => {
    state.chart.deleteHit(state.chartSelected);
    state.chartSelected = null;
  });
}

function moveChartHit() {
  if (!state.chartSelected) return;
  chartAction(() => state.chart.moveHit(state.chartSelected, chartSampleAtPlayhead()));
}

function reassignChartHit() {
  if (!state.chartSelected) return;
  chartAction(() =>
    state.chart.reassignHit(state.chartSelected, elements.chartLane.value || "snare", "generic"),
  );
}

function undoChart() {
  chartAction(() => {
    state.chart?.undo();
    state.chartSelected = null;
  });
}

function reviewChartSection() {
  chartAction(() => {
    const at = chartSampleAtPlayhead();
    const section = state.chart?.reviewSections().find(
      (candidate) => at >= candidate.startSample && at < candidate.endSample,
    );
    if (section) state.chart.markSectionReviewed(section.id);
  });
}

function approveChart() {
  if (!state.chart) return;
  if (!state.chart.approveChart()) {
    renderChart(`Approval refused: ${state.chart.scoringReason}`);
    return;
  }
  renderChart("Chart approved for scoring.");
}

function saveChart() {
  const editor = state.chart;
  const current = state.backing.current;
  if (!editor || !current) {
    renderChart("Save needs a loaded backing and chart.");
    return;
  }
  const documents = editor.toPackageDocuments();
  const entry = state.backing.updateChart({
    drumsMidi: current.chart.drumsMidi,
    events: documents.events,
    tempo: current.chart.tempo,
    edits: documents.edits,
    manifest: { ...packageManifest(), reviewStatus: documents.manifest.reviewStatus },
  });
  if (!entry) return;
  renderBacking(entry);
  publishPackageDownload(entry);
  renderChart("Chart saved to the downloadable song package.");
}

function ensureChartAuditioner() {
  if (!state.chart || !state.audition.context) return null;
  if (!state.chartAuditioner) {
    state.chartAuditioner = createChartAuditioner({
      chart: state.chart,
      now: () => state.audition.context.currentTime,
      loop: state.audition.loop,
      startSample: state.region?.start ?? 0,
      endSample: state.region?.end ?? state.chart.sampleCount,
    });
  }
  return state.chartAuditioner;
}

function syncChartAuditioner() {
  const auditioner = ensureChartAuditioner();
  if (!auditioner) return null;
  const rate = state.audition.sampleRate || SAMPLE_RATE;
  auditioner.seekSample(
    (state.region?.start ?? 0) + Math.round((state.audition.player?.position() ?? 0) * rate),
  );
  return auditioner;
}

/** Short synthetic click for one chart event, on the backing's audio clock. */
function playChartEvent(event) {
  const context = state.audition.context;
  if (!context) return;
  const frequencies = { kick: 80, snare: 220, hihat: 7000, tom: 160, cymbal: 5000 };
  const oscillator = context.createOscillator();
  const gain = context.createGain();
  oscillator.type = event.instrument === "kick" ? "sine" : "triangle";
  oscillator.frequency.value = frequencies[event.instrument] ?? 440;
  const now = context.currentTime;
  gain.gain.setValueAtTime(0.12, now);
  gain.gain.exponentialRampToValueAtTime(0.001, now + 0.04);
  oscillator.connect(gain).connect(context.destination);
  oscillator.start(now);
  oscillator.stop(now + 0.05);
  const chip = elements.chartLanes.querySelector(`.chart-event[data-event-id="${event.id}"]`);
  if (chip) {
    chip.classList.add("due");
    setTimeout(() => chip.classList.remove("due"), 120);
  }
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

  if (result.resources) {
    state.resourceReport = result.resources;
    if (elements.resourceReport) {
      elements.resourceReport.textContent = formatResourceReport(result.resources);
    }
  }

  const onsets = result.onsets || {};
  renderOnsets(onsets.drums, onsets.mixture ?? null, onsets.drumFrames || 0);
  const exports = result.exports || {};
  const setMidiDownload = (element, bytes, suffix) => {
    if (!bytes) {
      element.removeAttribute("href");
      element.hidden = true;
      return;
    }
    element.hidden = false;
    element.href = objectUrl(new Blob([bytes], { type: "audio/midi" }));
    element.download = `${baseName()}-${suffix}.mid`;
  };
  setMidiDownload(elements.downloadDrumsMidi, exports.drumsMidi, "drums");
  setMidiDownload(elements.downloadMixtureMidi, exports.mixtureMidi, "mixture");
  if (result.chartUnavailable) {
    elements.onsetSummary.textContent += ` ${result.chartUnavailable}`;
  }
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
  state.resourceReport = null;
  if (elements.resourceReport) elements.resourceReport.textContent = "";
  const controller = new AbortController();
  state.controller = controller;
  const signal = controller.signal;
  setBusy(true);
  try {
    setStage("Decoding audio", 0.03);
    const fileBuffer = await state.file.arrayBuffer();
    // Estimate from the header before decoding allocates samples. A WAV gives
    // an exact frame count; compressed containers report an unknown duration.
    const metadata = readAudioMetadata(fileBuffer);
    let storage = null;
    if (navigator.storage?.estimate) {
      try {
        const estimate = await navigator.storage.estimate();
        storage = { quotaBytes: estimate.quota, usageBytes: estimate.usage };
      } catch {
        // Storage is unobservable; assessResources records that instead of 0.
      }
    }
    const assessment = assessResources({
      inputBytes: fileBuffer.byteLength,
      metadata,
      storage,
    });
    state.resourceReport = assessment;
    if (elements.resourceReport) {
      elements.resourceReport.textContent = describeAssessment(assessment);
    }
    if (!assessment.ok) {
      const first = assessment.rejections[0];
      throw new Error(`${first.message}${first.fallback ? ` ${first.fallback}` : ""}`);
    }
    const decodeStarted = performance.now();
    const audioBuffer = await decodeAudioData(fileBuffer, { signal });
    throwIfAborted(signal);
    state.decodeMs = performance.now() - decodeStarted;
    // Keep the decoded buffer: excerpt edits re-slice it instead of decoding
    // (or separating) the file again. `stereo.samples` is a separate copy.
    state.audioBuffer = audioBuffer;
    state.fullBacking = null;
    state.audition.sampleRate = SAMPLE_RATE;
    const stereo = toStereo(audioBuffer);
    const plan = state.conversion;
    // The production path never prepares the mixture input: only the explicit
    // comparison path transcribes it.
    const monoMixture = needsMixtureInput(plan) ? toMono(audioBuffer) : null;
    state.region = excerptRegion(stereo.nSamples);
    state.originalChannels = stereo.channels;
    state.originalExcerpt = sliceAudioBuffer(
      audioBuffer,
      stereo.channels,
      state.region.start,
      state.region.end,
    );
    const auditionToken = resetAudition();

    const jobId = `job-${++state.jobCounter}`;
    const runner = createJobRunner({
      spawnWorker: () =>
        new Worker(new URL("./pipeline-worker.js", import.meta.url), { type: "module" }),
      onProgress: (message) =>
        setStage(stageLabel(message.stage), message.fraction, message.detail),
      onPartial: (message) => {
        state.partial = message.payload;
        if (message.payload?.resources && elements.resourceReport) {
          state.resourceReport = message.payload.resources;
          elements.resourceReport.textContent = formatResourceReport(message.payload.resources);
        }
        if (message.payload?.audition) {
          applyAuditionPreview(message.payload.audition, auditionToken);
        }
        if (message.payload?.drumlessWav) {
          elements.downloadDrumless.href = objectUrl(
            new Blob([message.payload.drumlessWav], { type: "audio/wav" }),
          );
          elements.downloadDrumless.download = `${baseName()}-drumless.wav`;
          // Make the drumless download usable immediately, so it survives a
          // later transcription error or cancellation. MIDI links stay absent
          // until the final result fills them in.
          elements.results.hidden = false;
          // The audition and the local package are prepared from separation
          // alone; a later transcription failure must not remove them.
          const entry = state.backing.fromResult({
            backingWav: message.payload.drumlessWav,
            manifest: packageManifest(),
            label: "Separated backing",
          });
          loadBackingEntry(entry, { fromRun: true });
          renderBacking(entry);
          publishPackageDownload(entry);
        }
      },
      onResult: (message) => {
        renderResult(message.payload);
        const chartEvents = eventsFromOnsets(message.payload.onsets?.drums, {
          sampleRate: state.audition.sampleRate || SAMPLE_RATE,
          sampleCount: state.backing.current?.nSamples,
        });
        const entry = state.backing.current
          ? state.backing.updateChart({
              drumsMidi: message.payload.exports?.drumsMidi,
              events: chartEvents,
              manifest: packageManifest(),
            })
          : null;
        if (entry) {
          renderBacking(entry);
          publishPackageDownload(entry);
          syncChartFromEntry(entry);
        }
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
        // ADTOF is optional: absent means backing-only, not a failed run.
        adtofUrl: plan.chart
          ? new URL(state.models.adtof.url, document.baseURI).href
          : null,
        separationSha256: state.models.drums.sha256,
        adtofSha256: plan.chart ? state.models.adtof.sha256 : null,
        compareMixture: needsMixtureInput(plan),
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
        auditionRegion: {
          start: state.region.start,
          end: state.region.end,
          contextStart: state.region.contextStart,
          contextEnd: state.region.contextEnd,
        },
      },
      [stereo.samples.buffer, ...(monoMixture ? [monoMixture.buffer] : [])],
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

const cancelControl = createCancelControl({
  getRunner: () => state.runner,
  getController: () => state.controller,
  onCancel: () => {
    setStage("Cancelled", 0);
    setBusy(false);
  },
  button: elements.cancelButton,
  keyTarget: document,
});

elements.fileInput.addEventListener("change", () => {
  state.file = elements.fileInput.files?.[0] || null;
  // A new file invalidates the decoded source, the loaded separation and any
  // imported backing, and releases their playback resources.
  state.audioBuffer = null;
  state.fullBacking = null;
  state.region = null;
  state.backing.clear();
  state.audition.sampleRate = SAMPLE_RATE;
  state.audition.player?.stop();
  state.audition.player = null;
  state.audition.data = null;
  state.audition.session.begin();
  elements.audition.hidden = true;
  elements.backingStatus.textContent = "No backing loaded.";
  elements.backingFacts.textContent = "";
  setDraftChart(null);
  setAuditionEnabled(false);
  elements.fileName.textContent = state.file
    ? `${state.file.name} (${state.file.size} bytes)`
    : "No file selected.";
  elements.runButton.disabled = !state.file || !state.modelAvailable || !!state.runner;
});
elements.runButton.addEventListener("click", run);
for (const def of MODEL_DEFS) {
  def.input?.addEventListener("change", () => {
    acceptModelFile(def, def.input.files?.[0] || null);
  });
}

// Local backing import works without models or network: a saved package or a
// plain WAV can be reopened and played in a fresh session.
for (const [kind, input] of [
  ["package", elements.packageInput],
  ["backing", elements.backingInput],
]) {
  input?.addEventListener("change", async () => {
    const file = input.files?.[0] || null;
    await openLocalBacking(kind, file);
    input.value = "";
  });
}

elements.auditionPlay.addEventListener("click", playAudition);
elements.auditionPause.addEventListener("click", pauseAudition);
elements.auditionLoop.addEventListener("click", toggleAuditionLoop);
elements.auditionLevel.addEventListener("input", () =>
  setAuditionLevel(elements.auditionLevel.value),
);
elements.auditionMode.addEventListener("change", () =>
  setAuditionMode(elements.auditionMode.checked),
);
elements.auditionSeek.addEventListener("input", () =>
  seekAudition((Number(elements.auditionSeek.value) / 1000) * auditionDuration()),
);

elements.chartAdd.addEventListener("click", addChartHit);
elements.chartMove.addEventListener("click", moveChartHit);
elements.chartDelete.addEventListener("click", deleteChartHit);
elements.chartReassign.addEventListener("click", reassignChartHit);
elements.chartUndo.addEventListener("click", undoChart);
elements.chartReviewSection.addEventListener("click", reviewChartSection);
elements.chartApprove.addEventListener("click", approveChart);
elements.chartSave.addEventListener("click", saveChart);

// Chart shortcuts: all chart controls are ordinary buttons, so touch and
// keyboard both work; these are the faster keyboard equivalents.
document.addEventListener("keydown", (event) => {
  if (elements.chart.hidden || !state.chart) return;
  const tag = event.target?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if ((event.ctrlKey || event.metaKey) && event.code === "KeyZ") {
    event.preventDefault();
    undoChart();
    return;
  }
  switch (event.code) {
    case "KeyN":
      event.preventDefault();
      addChartHit();
      break;
    case "KeyR":
      if (state.chartSelected) {
        event.preventDefault();
        reassignChartHit();
      }
      break;
    case "KeyM":
      if (state.chartSelected) {
        event.preventDefault();
        moveChartHit();
      }
      break;
    case "Delete":
    case "Backspace":
      if (state.chartSelected) {
        event.preventDefault();
        deleteChartHit();
      }
      break;
    default:
      break;
  }
});

// Excerpt controls are visible before Convert. Once a separation is loaded,
// editing them re-slices the passage instead of requiring another full run.
for (const input of [elements.excerptStart, elements.excerptEnd, elements.excerptContext]) {
  input.addEventListener("change", () => {
    if (state.fullBacking) {
      applyRegionToAudition(excerptRegion(state.fullBacking.nSamples));
    } else if (state.audition.data) {
      elements.auditionStatus.textContent =
        "Excerpt changed; the loaded passage updates when separation finishes.";
    }
  });
}

document.addEventListener("keydown", (event) => {
  // Escape is handled by cancelControl's keydown listener, registered first.
  if (event.defaultPrevented) return;
  if (elements.audition.hidden || !state.audition.data) return;
  const tag = event.target?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  const position = state.audition.player?.position() ?? 0;
  switch (event.code) {
    case "Space":
      event.preventDefault();
      if (state.audition.player?.playing) pauseAudition();
      else playAudition();
      break;
    case "ArrowLeft":
      event.preventDefault();
      seekAudition(position - 1);
      break;
    case "ArrowRight":
      event.preventDefault();
      seekAudition(position + 1);
      break;
    case "KeyL":
      toggleAuditionLoop();
      break;
    case "BracketLeft":
      setAuditionLevel(Number(elements.auditionLevel.value) - 5);
      break;
    case "BracketRight":
      setAuditionLevel(Number(elements.auditionLevel.value) + 5);
      break;
    default:
      break;
  }
});

setBusy(false);
(async () => {
  await loadManifest();
  await probeModels();
})();
