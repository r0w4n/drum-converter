// Web Worker entry for the Drum Converter demo pipeline.
//
// Separation and ADTOF transcription run here so the page stays responsive.
// onnxruntime-web is imported as an ES module from the served node_modules tree;
// the page passes absolute model URLs because the worker's base URL differs.

import * as ort from "../node_modules/onnxruntime-web/dist/ort.min.mjs";
import { installWasmMemoryCapture, wasmMemoryBytes } from "./wasm-memory.js";
import { createResourceRecorder } from "./resource-report.js";
import { SAMPLE_RATE, stereoToMono, throwIfAborted } from "./audio.js";
import { encodeDrumlessWav, releaseSession } from "./pipeline-memory.js";
import { loadModel as loadSeparationModel, separateDrumsChunked } from "./separation.js";
import { FeatureExtractor } from "./adtof/features.js";
import {
  loadModel as loadAdtofModel,
  runInferenceChunked,
} from "./adtof/inference.js";
import { FIXED_VELOCITY, pickOnsets } from "./adtof/peak-picking.js";
import { writeMidi } from "./adtof/midi.js";
import {
  MESSAGE,
  STAGE,
  cancelledMessage,
  errorMessage,
  isMessage,
  partialMessage,
  progressMessage,
  resultMessage,
} from "./worker-protocol.js";

const wasmMemories = installWasmMemoryCapture();
ort.env.wasm.numThreads = 1; // plain static hosting is not cross-origin isolated
ort.env.wasm.wasmPaths = new URL("../node_modules/onnxruntime-web/dist/", import.meta.url).href;
ort.env.logLevel = "error";

const SEPARATION_FRACTION = { start: 0.12, end: 0.55 };
const ADTOF_FRACTION = { start: 0.62, end: 0.94 };

const clamp = (value) => Math.min(1, Math.max(0, value));
const within = (range, fraction) =>
  clamp(range.start + (range.end - range.start) * clamp(fraction));

let activeJob = null;

function postProgress(id, stage, fraction, detail = "") {
  self.postMessage(progressMessage(id, stage, fraction, detail));
}

function transferable(bytes) {
  return bytes instanceof ArrayBuffer ? bytes : bytes?.buffer;
}

/** Channel-major Float64 slice, matching the separation pipeline's input. */
function sliceChannelMajor64(samples, channels, nSamples, start, end) {
  const length = end - start;
  const out = new Float64Array(channels * length);
  for (let channel = 0; channel < channels; channel++) {
    const offset = channel * nSamples;
    out.set(samples.subarray(offset + start, offset + end), channel * length);
  }
  return out;
}

/** Trim channel-major context to the exact excerpt as transferable Float32. */
function trimContext(processed, channels, contextLength, offset, length) {
  const out = new Float32Array(channels * length);
  for (let channel = 0; channel < channels; channel++) {
    const source = channel * contextLength + offset;
    out.set(processed.subarray(source, source + length), channel * length);
  }
  return out;
}

async function runJob(id, payload) {
  const controller = new AbortController();
  activeJob = { id, controller };
  const signal = controller.signal;
  const started = performance.now();
  const timings = {};
  const recorder = createResourceRecorder({ clock: "worker" });
  let firstPlayableMs = null;
  let mark = performance.now();

  const notePlayable = () => {
    if (firstPlayableMs !== null) return;
    firstPlayableMs = performance.now() - started;
    recorder.timing("firstPlayable", firstPlayableMs);
  };

  const {
    separationUrl,
    adtofUrl,
    separationSha256,
    adtofSha256,
    samples,
    channels,
    nSamples,
    monoMixture,
    chunking = {},
    auditionRegion = null,
  } = payload;

  postProgress(id, STAGE.LOAD_SEPARATION, 0.03);
  const separation = await loadSeparationModel(ort, {
    modelUrl: separationUrl,
    signal,
    expectedSha256: separationSha256,
  });
  throwIfAborted(signal);
  timings.separationLoad = performance.now() - mark;
  mark = performance.now();
  // A fresh worker is created per run, so the model is always cold here; a
  // warm load (same session reused) cannot be observed in this design.
  recorder.model({
    role: "drums",
    bytes: separation.modelBytes,
    ...separation.timings,
    cold: true,
  });
  recorder.note("worker-per-run-so-warm-load-not-observable");

  // Focused preview: separate the excerpt together with its surrounding
  // context, then trim back to the exact excerpt. This runs before the full
  // song so a passage is auditionable without waiting for the whole file.
  if (auditionRegion) {
    const { start, end, contextStart, contextEnd } = auditionRegion;
    const length = end - start;
    const contextLength = contextEnd - contextStart;
    if (length > 0 && contextLength > 0 && length < nSamples) {
      postProgress(id, STAGE.AUDITION, 0.05, "excerpt + context");
      const previewInput = sliceChannelMajor64(
        samples,
        channels,
        nSamples,
        contextStart,
        contextEnd,
      );
      const preview = await separateDrumsChunked({
        ort,
        session: separation.session,
        samples: previewInput,
        channels,
        nSamples: contextLength,
        signal,
        chunkSamples: chunking.separationChunkSamples,
        overlapSamples: chunking.separationOverlapSamples,
        onProgress: (done, total) =>
          postProgress(
            id,
            STAGE.AUDITION,
            0.05 + 0.06 * (done / total),
            `${done}/${total} chunks`,
          ),
      });
      throwIfAborted(signal);
      const excerptBacking = trimContext(
        preview.drumless,
        channels,
        contextLength,
        start - contextStart,
        length,
      );
      self.postMessage(
        partialMessage(id, STAGE.AUDITION, {
          audition: {
            samples: excerptBacking,
            channels,
            nSamples: length,
            start,
            end,
            contextStart,
            contextEnd,
          },
        }),
        [excerptBacking.buffer],
      );
      notePlayable();
      timings.audition = performance.now() - mark;
      mark = performance.now();
    }
  }

  const separated = await separateDrumsChunked({
    ort,
    session: separation.session,
    samples,
    channels,
    nSamples,
    signal,
    chunkSamples: chunking.separationChunkSamples,
    overlapSamples: chunking.separationOverlapSamples,
    // The drumless backing is encoded straight from mixture - drums below, so
    // a full-length drumless Float64 copy never has to exist.
    includeDrumless: false,
    onProgress: (done, total) => {
      postProgress(
        id,
        STAGE.SEPARATION,
        within(SEPARATION_FRACTION, done / total),
        `${done}/${total} chunks`,
      );
    },
  });
  throwIfAborted(signal);
  timings.separation = performance.now() - mark;
  timings.separationDsp = separated.timings;
  mark = performance.now();

  postProgress(id, STAGE.DRUMLESS_EXPORT, 0.57);
  // One allocation (the WAV itself): no deinterleaved Float32 copies and no
  // full-length drumless buffer.
  const drumlessWav = encodeDrumlessWav({
    mixture: samples,
    drums: separated.drums,
    channels,
    nSamples,
    sampleRate: SAMPLE_RATE,
  });
  timings.drumlessExport = performance.now() - mark;
  mark = performance.now();
  recorder.set("outputWavBytes", drumlessWav.byteLength);
  recorder.set("inputSamples", nSamples);
  recorder.set("drumlessFloat64BytesAvoided", channels * nSamples * 8);
  recorder.set("deinterleavedFloat32BytesAvoided", channels * nSamples * 4);

  self.postMessage(
    partialMessage(id, STAGE.SEPARATION, {
      frames: separated.frames,
      nSamples,
      chunking: separated.chunking,
      timings: {
        separation: timings.separation,
        separationDsp: timings.separationDsp,
        drumlessExport: timings.drumlessExport,
      },
      drumlessWav,
      resources: recorder.snapshot(),
    }),
    [transferable(drumlessWav)],
  );
  notePlayable();

  let drumsMono = stereoToMono(separated.drums, channels, nSamples);
  // The backing WAV has been posted and the drum stem is mono now, so the
  // separation session can end before the transcription session is created.
  // Both WASM working sets are then never live at the same time.
  separated.drums = null;
  const separationReleased = await releaseSession(separation.session);
  separation.session = null;
  recorder.set("separationSessionReleased", separationReleased ? 1 : 0);
  const extractor = new FeatureExtractor();

  postProgress(id, STAGE.LOAD_ADTOF, 0.6);
  const adtof = await loadAdtofModel(ort, {
    modelUrl: adtofUrl,
    signal,
    expectedSha256: adtofSha256,
  });
  throwIfAborted(signal);
  timings.adtofLoad = performance.now() - mark;
  mark = performance.now();
  recorder.model({ role: "adtof", bytes: adtof.modelBytes, ...adtof.timings, cold: true });

  postProgress(id, STAGE.DRUM_FEATURES, within(ADTOF_FRACTION, 0));
  const drumFeatures = await extractor.extractAsync(drumsMono, {
    signal,
    onProgress: (done, total) =>
      postProgress(id, STAGE.DRUM_FEATURES, within(ADTOF_FRACTION, (done / total) * 0.15)),
  });
  throwIfAborted(signal);
  timings.drumsFeatures = performance.now() - mark;
  mark = performance.now();
  drumsMono = null; // the features are the only drum-stem derivative still needed

  postProgress(id, STAGE.DRUM_INFERENCE, within(ADTOF_FRACTION, 0.2));
  const drumInference = await runInferenceChunked(
    ort,
    adtof.session,
    drumFeatures.features,
    drumFeatures.frames,
    drumFeatures.bands,
    {
      chunkFrames: chunking.adtofChunkFrames,
      overlapFrames: chunking.adtofOverlapFrames,
      signal,
      onProgress: (done, total) =>
        postProgress(id, STAGE.DRUM_INFERENCE, within(ADTOF_FRACTION, 0.2 + (done / total) * 0.25)),
    },
  );
  throwIfAborted(signal);
  timings.drumsInference = performance.now() - mark;
  mark = performance.now();
  drumFeatures.features = null; // activations are the retained output

  postProgress(id, STAGE.MIXTURE_FEATURES, within(ADTOF_FRACTION, 0.5));
  const mixtureFeatures = await extractor.extractAsync(monoMixture, {
    signal,
    onProgress: (done, total) =>
      postProgress(id, STAGE.MIXTURE_FEATURES, within(ADTOF_FRACTION, 0.5 + (done / total) * 0.15)),
  });
  throwIfAborted(signal);
  timings.mixtureFeatures = performance.now() - mark;
  mark = performance.now();

  postProgress(id, STAGE.MIXTURE_INFERENCE, within(ADTOF_FRACTION, 0.7));
  const mixtureInference = await runInferenceChunked(
    ort,
    adtof.session,
    mixtureFeatures.features,
    mixtureFeatures.frames,
    mixtureFeatures.bands,
    {
      chunkFrames: chunking.adtofChunkFrames,
      overlapFrames: chunking.adtofOverlapFrames,
      signal,
      onProgress: (done, total) =>
        postProgress(id, STAGE.MIXTURE_INFERENCE, within(ADTOF_FRACTION, 0.7 + (done / total) * 0.2)),
    },
  );
  throwIfAborted(signal);
  timings.mixtureInference = performance.now() - mark;
  mark = performance.now();
  mixtureFeatures.features = null;

  postProgress(id, STAGE.MIDI_EXPORT, 0.96);
  const drumOnsets = pickOnsets(drumInference.activations, drumFeatures.frames);
  const mixtureOnsets = pickOnsets(mixtureInference.activations, mixtureFeatures.frames);
  const drumsMidi = writeMidi(drumOnsets, { velocity: FIXED_VELOCITY, trackName: "Drum stem" });
  const mixtureMidi = writeMidi(mixtureOnsets, { velocity: FIXED_VELOCITY, trackName: "Mixture" });
  timings.midi = performance.now() - mark;
  mark = performance.now();
  const adtofReleased = await releaseSession(adtof.session);
  adtof.session = null;
  recorder.set("adtofSessionReleased", adtofReleased ? 1 : 0);
  timings.sessionRelease = performance.now() - mark;
  timings.total = performance.now() - started;

  for (const [name, value] of Object.entries(timings)) {
    if (typeof value === "number") recorder.timing(name, value);
  }
  // The chart and the exported WAV are the two user-visible products; keep
  // them explicit even though they are also part of the stage totals.
  recorder.timing("chart", timings.midi);
  recorder.timing("export", timings.drumlessExport);
  recorder.setMemory({
    wasmHighWaterBytes: wasmMemoryBytes(),
    jsHeapBytes: performance.memory?.usedJSHeapSize ?? null,
    gpuBytes: null,
    wasmMemoryCount: wasmMemories.length,
  });
  const resources = recorder.snapshot();

  self.postMessage(
    resultMessage(id, {
      frames: separated.frames,
      nSamples,
      timings,
      resources,
      onsets: {
        drums: drumOnsets,
        mixture: mixtureOnsets,
        drumFrames: drumFeatures.frames,
        mixtureFrames: mixtureFeatures.frames,
      },
      chunking: {
        separation: separated.chunking,
        adtof: drumInference.chunking,
      },
      exports: { drumsMidi, mixtureMidi },
      memory: {
        wasmBytes: wasmMemoryBytes(),
        jsHeapBytes: performance.memory?.usedJSHeapSize ?? null,
        wasmMemoryCount: wasmMemories.length,
      },
    }),
    [transferable(drumsMidi), transferable(mixtureMidi)],
  );
}

self.onmessage = async (event) => {
  const message = event.data;
  if (!isMessage(message)) return;

  if (message.type === MESSAGE.CANCEL) {
    if (activeJob && activeJob.id === message.id) activeJob.controller.abort();
    return;
  }
  if (message.type !== MESSAGE.RUN) return;

  const { id, payload } = message;
  try {
    await runJob(id, payload);
  } catch (error) {
    if (error?.name === "AbortError" || activeJob?.controller.signal.aborted) {
      self.postMessage(cancelledMessage(id));
    } else {
      self.postMessage(errorMessage(id, error));
    }
  } finally {
    activeJob = null;
  }
};
