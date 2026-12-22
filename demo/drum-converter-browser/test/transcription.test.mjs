// One production transcription pass, the explicit comparison path, and a
// chart failure that never discards the already exported backing.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { planConversion, needsMixtureInput } from "../src/conversion-plan.js";
import {
  TRANSCRIPTION_MODE,
  emptyChart,
  runChartStage,
  transcribeSources,
  transcriptionModeFor,
  transcriptionPasses,
} from "../src/transcription.js";

function counters() {
  const extract = [];
  const infer = [];
  return {
    extract,
    infer,
    options: {
      extract: async (_input, source) => {
        extract.push(source);
        return { source, frames: 1, bands: 1, features: new Float32Array(1) };
      },
      infer: async (features, source) => {
        infer.push(source);
        return { source, activations: new Float32Array(1) };
      },
    },
  };
}

test("the default transcription path is exactly one pass over the drum stem", async () => {
  assert.deepEqual(transcriptionPasses(), ["drums"]);
  assert.deepEqual(transcriptionPasses(TRANSCRIPTION_MODE.PRODUCTION), ["drums"]);

  const seen = counters();
  const result = await transcribeSources({
    inputs: { drums: new Float32Array(4) },
    ...seen.options,
  });
  assert.deepEqual(seen.extract, ["drums"]);
  assert.deepEqual(seen.infer, ["drums"]);
  assert.deepEqual(result.passes, ["drums"]);
  assert.equal(result.mixture, null);

  // Mutant check: the pre-fix default (both passes) would need a mixture
  // input and would run twice. The production call has neither.
  assert.notDeepEqual(transcriptionPasses(), ["drums", "mixture"]);
  await assert.rejects(
    transcribeSources({
      inputs: { drums: new Float32Array(4) },
      ...seen.options,
      infer: async () => {
        throw new Error("the production path must not infer the mixture");
      },
    }),
    (error) => /mixture/.test(error.message),
  );
});

test("the comparison path runs both passes only when explicitly requested", async () => {
  assert.equal(transcriptionModeFor(), TRANSCRIPTION_MODE.PRODUCTION);
  assert.equal(transcriptionModeFor({ compareMixture: false }), TRANSCRIPTION_MODE.PRODUCTION);
  assert.equal(transcriptionModeFor({ compareMixture: true }), TRANSCRIPTION_MODE.COMPARISON);
  assert.throws(() => transcriptionModeFor({ compareMixture: "true" }), TypeError);
  assert.deepEqual(transcriptionPasses(TRANSCRIPTION_MODE.COMPARISON), ["drums", "mixture"]);
  assert.throws(() => transcriptionPasses("bogus"), /unknown transcription mode/);

  const seen = counters();
  const result = await transcribeSources({
    mode: TRANSCRIPTION_MODE.COMPARISON,
    inputs: { drums: new Float32Array(4), mixture: new Float32Array(4) },
    ...seen.options,
  });
  assert.deepEqual(seen.extract, ["drums", "mixture"]);
  assert.deepEqual(seen.infer, ["drums", "mixture"]);
  assert.equal(result.mixture.features.source, "mixture");
});

test("a separator alone can start a run and exports backing without a chart", () => {
  const backingOnly = planConversion({
    separationAvailable: true,
    adtofAvailable: false,
  });
  assert.equal(backingOnly.canRun, true);
  assert.equal(backingOnly.chart, false);
  assert.equal(backingOnly.mode, null);
  assert.equal(needsMixtureInput(backingOnly), false);
  assert.match(backingOnly.warning, /backing/);

  const nothing = planConversion({ separationAvailable: false, adtofAvailable: true });
  assert.equal(nothing.canRun, false);
  assert.equal(nothing.chart, false);
});

test("the page plans one pass by default and the comparator only when asked", () => {
  const production = planConversion({ separationAvailable: true, adtofAvailable: true });
  assert.equal(production.mode, TRANSCRIPTION_MODE.PRODUCTION);
  assert.equal(needsMixtureInput(production), false);

  const comparison = planConversion({
    separationAvailable: true,
    adtofAvailable: true,
    compareMixture: true,
  });
  assert.equal(comparison.mode, TRANSCRIPTION_MODE.COMPARISON);
  assert.equal(needsMixtureInput(comparison), true);
});

test("the production page and worker are wired to the plan, not to a second pass", () => {
  const app = readFileSync(new URL("../src/app.js", import.meta.url), "utf8");
  const worker = readFileSync(new URL("../src/pipeline-worker.js", import.meta.url), "utf8");
  assert.match(app, /planConversion\(/);
  assert.match(app, /needsMixtureInput\(/);
  assert.match(worker, /transcribeSources\(/);
  assert.match(worker, /transcriptionModeFor\(/);
  // The pre-fix worker called feature extraction on the mixture unconditionally.
  assert.doesNotMatch(worker, /extractAsync\(monoMixture/);
});

test("ADTOF unavailable before the run is a backing-only outcome, not an error", async () => {
  let loads = 0;
  const unavailable = [];
  const result = await runChartStage({
    adtofAvailable: false,
    load: async () => {
      loads += 1;
      throw new Error("must not load");
    },
    onUnavailable: (reason) => unavailable.push(reason),
  });
  assert.equal(loads, 0);
  assert.deepEqual(result, emptyChart(result.unavailable));
  assert.equal(result.exports.drumsMidi, null);
  assert.match(result.unavailable, /ADTOF is unavailable/);
  assert.equal(unavailable.length, 1);
});

test("a chart failure after the backing is exported returns an empty chart and releases the session", async () => {
  const releases = [];
  const session = { id: "adtof" };
  const failed = await runChartStage({
    adtofAvailable: true,
    load: async () => session,
    transcribe: async () => {
      throw new Error("bad activations");
    },
    build: () => {
      throw new Error("must not build a failed chart");
    },
    release: (value) => releases.push(value),
  });
  assert.equal(failed.exports.drumsMidi, null);
  assert.match(failed.unavailable, /Chart generation failed: bad activations/);
  assert.match(failed.unavailable, /backing is still available/);
  assert.deepEqual(releases, [session]);

  const cancelled = Object.assign(new Error("cancelled"), { name: "AbortError" });
  await assert.rejects(
    runChartStage({
      adtofAvailable: true,
      load: async () => session,
      transcribe: async () => {
        throw cancelled;
      },
      release: (value) => releases.push(value),
    }),
    (error) => error === cancelled,
  );
  assert.deepEqual(releases, [session, session], "the session is released on cancellation too");
});
