// Deterministic eight-bar correction fixture for the draft chart editor.
//
// A generated draft has a repeated wrong backbeat (a snare on beat 3 of every
// bar instead of beats 2 and 4) and a wrong fill (snares where toms belong).
// Correcting it with a fixed script must reproduce the reference chart, and the
// correction effort must beat entering the same chart from blank.
//
// The comparison is a deterministic action-time model, not a human timing
// study: every edit action costs the same injected number of seconds, so the
// same inputs always produce the same numbers. The supervisor measures real
// correction time after merge.

import { createDraftChart } from "./chart-editor.js";

export const FIXTURE_SAMPLE_RATE = 44100;
export const FIXTURE_BPM = 120;
export const FIXTURE_BARS = 8;

function emptyBar(reference, generated, base, beat) {
  // Correct groove: quarter-note hats, kick on 1 and 3, backbeat on 2 and 4.
  for (let quarter = 0; quarter < 4; quarter++) {
    reference.push({ sample: base + quarter * beat, instrument: "hihat", articulation: "generic" });
  }
  reference.push({ sample: base, instrument: "kick", articulation: "generic" });
  reference.push({ sample: base + 2 * beat, instrument: "kick", articulation: "generic" });
  reference.push({ sample: base + beat, instrument: "snare", articulation: "generic" });
  reference.push({ sample: base + 3 * beat, instrument: "snare", articulation: "generic" });

  // The draft copies the hats and kick but repeats the same wrong backbeat.
  for (let quarter = 0; quarter < 4; quarter++) {
    generated.push({
      sample: base + quarter * beat,
      instrument: "hihat",
      articulation: "generic",
      score: 0.9,
    });
  }
  generated.push({ sample: base, instrument: "kick", articulation: "generic", score: 0.9 });
  generated.push({ sample: base + 2 * beat, instrument: "kick", articulation: "generic", score: 0.9 });
  generated.push({
    sample: base + 2 * beat,
    instrument: "snare",
    articulation: "generic",
    // Deliberately low: the wrong hit is also the uncertain one.
    score: 0.34,
  });
}

/**
 * Build the fixture. Every event gets a stable id in source order.
 *
 * @param {object} [options]
 * @param {number} [options.sampleRate]
 * @param {number} [options.bpm]
 * @param {number} [options.bars]
 */
export function buildCorrectionFixture({
  sampleRate = FIXTURE_SAMPLE_RATE,
  bpm = FIXTURE_BPM,
  bars = FIXTURE_BARS,
} = {}) {
  if (!Number.isInteger(bars) || bars < 2) throw new RangeError("bars must be an integer >= 2");
  const beat = (sampleRate * 60) / bpm;
  if (!Number.isInteger(beat)) throw new RangeError("bpm must give a whole number of samples per beat");
  const bar = beat * 4;
  const sampleCount = bar * bars;
  const reference = [];
  const generated = [];
  for (let index = 0; index < bars; index++) {
    emptyBar(reference, generated, index * bar, beat);
  }
  // The fill lands in the last bar: toms on beat 3, 3.5 and 4.
  const fillBase = (bars - 1) * bar;
  for (const offset of [2 * beat, 2.5 * beat, 3 * beat]) {
    reference.push({ sample: fillBase + offset, instrument: "tom", articulation: "generic" });
  }
  // The draft puts snares on two of those positions instead of toms.
  for (const offset of [2.5 * beat, 3 * beat]) {
    generated.push({
      sample: fillBase + offset,
      instrument: "snare",
      articulation: "generic",
      score: 0.8,
    });
  }

  const withIds = (list, prefix) =>
    list.map((event, index) => ({ id: `${prefix}-${index}`, velocity: 100, velocitySource: "detector", ...event }));
  return {
    sampleRate,
    bpm,
    bars,
    beat,
    bar,
    sampleCount,
    reference: withIds(reference, "ref"),
    generated: withIds(generated, "gen"),
  };
}

function activeBy(editor, instrument, sample) {
  return editor
    .events()
    .find((event) => event.instrument === instrument && event.sample === sample);
}

/**
 * Apply the fixed correction script to a draft built from the fixture.
 * Returns the number of edit actions.
 */
export function correctFixture(editor, fixture = buildCorrectionFixture()) {
  const { beat, bar, bars } = fixture;
  let actions = 0;

  // Fill first: the wrong snares on the fill positions become toms.
  const fillBase = (bars - 1) * bar;
  for (const offset of [2.5 * beat, 3 * beat]) {
    const event = activeBy(editor, "snare", fillBase + offset);
    if (!event) throw new Error(`fixture fill hit missing at ${fillBase + offset}`);
    editor.reassignHit(event.id, "tom", "generic");
    actions += 1;
  }
  const missingFill = activeBy(editor, "tom", fillBase + 2 * beat);
  if (!missingFill) {
    editor.addHit({ instrument: "tom", sample: fillBase + 2 * beat });
    actions += 1;
  }

  // Repeated wrong backbeat: move beat 3 to beat 2 and add the missing beat 4.
  for (let index = 0; index < bars; index++) {
    const base = index * bar;
    const wrong = activeBy(editor, "snare", base + 2 * beat);
    if (!wrong) throw new Error(`fixture wrong backbeat missing in bar ${index + 1}`);
    editor.moveHit(wrong.id, base + beat);
    actions += 1;
    if (!activeBy(editor, "snare", base + 3 * beat)) {
      editor.addHit({ instrument: "snare", sample: base + 3 * beat });
      actions += 1;
    }
  }
  return actions;
}

/** Enter the reference chart into an empty editor, one hit at a time. */
export function enterFromBlank(editor, fixture = buildCorrectionFixture()) {
  let actions = 0;
  for (const event of fixture.reference) {
    editor.addHit({
      instrument: event.instrument,
      sample: event.sample,
      articulation: event.articulation,
    });
    actions += 1;
  }
  return actions;
}

function identitySet(editor) {
  return new Set(editor.events().map((event) => `${event.sample}:${event.instrument}:${event.articulation}`));
}

/**
 * Reproducible correction-versus-blank comparison.
 *
 * Both scenarios start from the same deterministic inputs and cost
 * `secondsPerAction` per action, so the result is identical on every run. The
 * corrected chart is checked against the reference before any ratio is
 * reported; a mismatch throws instead of claiming a speed-up.
 */
export function compareCorrectionEffort({
  fixture = buildCorrectionFixture(),
  secondsPerAction = 0.4,
} = {}) {
  const correctionEditor = createDraftChart({
    events: fixture.generated,
    sampleRate: fixture.sampleRate,
    sampleCount: fixture.sampleCount,
  });
  const correctionActions = correctFixture(correctionEditor, fixture);
  const corrected = identitySet(correctionEditor);
  const expected = new Set(
    fixture.reference.map((event) => `${event.sample}:${event.instrument}:${event.articulation}`),
  );
  if (corrected.size !== expected.size || [...expected].some((key) => !corrected.has(key))) {
    throw new Error("the correction script did not reproduce the reference chart");
  }

  const blankEditor = createDraftChart({
    events: [],
    sampleRate: fixture.sampleRate,
    sampleCount: fixture.sampleCount,
  });
  const blankActions = enterFromBlank(blankEditor, fixture);
  const blank = identitySet(blankEditor);
  if (blank.size !== expected.size) throw new Error("entering from blank did not reproduce the reference chart");

  return {
    correctionActions,
    blankActions,
    secondsPerAction,
    correctionSeconds: correctionActions * secondsPerAction,
    blankSeconds: blankActions * secondsPerAction,
    speedup: blankActions / correctionActions,
    correctedMatchesReference: true,
    blankMatchesReference: true,
    // The uncorrected draft is genuinely wrong, so the fixture is not trivial.
    draftWrongHits: [...identitySet(createDraftChart({
      events: fixture.generated,
      sampleRate: fixture.sampleRate,
      sampleCount: fixture.sampleCount,
    }))].filter((key) => !expected.has(key)).length,
  };
}
