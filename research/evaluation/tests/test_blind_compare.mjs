// Offline blinded-comparison contract tests.
//
// Synthetic metadata and signals only: no browser, model, audio file, network
// or dataset is needed. The tests pin the pilot composition, deterministic
// blinding, separation of the private mapping, pause/resume, level matching and
// the frozen scorecard gates.

import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  DEFECT_KEYS,
  REQUIRED_CHARACTERS,
  assertNoIdentifierLeak,
  buildComparisonPlan,
  createBlindPlayback,
  createBlindSession,
  createSeededRandom,
  matchAccompanimentLevels,
  matchVariantToOriginal,
  scoreSession,
  toPilotResults,
} from "../blind_compare.mjs";

function manifest(overrides = {}) {
  const passages = Array.from({ length: 12 }, (_, index) => ({
    id: `p${index + 1}`,
    recording: `rec-${(index % 6) + 1}`,
    character: REQUIRED_CHARACTERS[index % REQUIRED_CHARACTERS.length],
    loop: { start_sample: 1000 + index * 100, end_sample: 2000 + index * 100 },
  }));
  const full_songs = Array.from({ length: 4 }, (_, index) => ({
    id: `song-${index + 1}`,
    recording: `song-rec-${index + 1}`,
  }));
  return {
    baseline: "baseline-v1",
    candidate: "candidate-v1",
    seed: 20261222,
    passages,
    full_songs,
    ...overrides,
  };
}

function responseFor(slots, { preference = "A", usability = "usable", defects = {} } = {}) {
  const solo = {};
  const kit = {};
  for (const slot of slots) {
    solo[slot] = `solo impression ${slot}`;
    kit[slot] = `kit impression ${slot}`;
  }
  const recorded = {};
  for (const key of DEFECT_KEYS) {
    recorded[key] = {};
    for (const slot of slots) recorded[key][slot] = Boolean(defects[key]?.[slot]);
  }
  const response = { solo, kit, usability, defects: recorded };
  if (slots.length > 1) response.preference = preference;
  return response;
}

// Fill passages with counts that sum to 12, then every full song.
function answer(session, {
  candidateWins = 8,
  baselineWins = 3,
  ties = 1,
  usable = 9,
  missing = 0,
  defects = {},
} = {}) {
  const slotsById = new Map(
    session.mapping().trials.map((trial) => [trial.trial_id, trial.slots]),
  );
  const outcomes = [
    ...Array(candidateWins).fill("candidate"),
    ...Array(baselineWins).fill("baseline"),
    ...Array(ties).fill("tie"),
  ];
  const sheet = session.sheet();
  const passages = sheet.trials.filter((trial) => trial.kind === "passage");
  passages.forEach((trial, index) => {
    if (index >= passages.length - missing) return;
    const slots = slotsById.get(trial.trial_id);
    const outcome = outcomes[index] ?? "candidate";
    const preference =
      outcome === "tie"
        ? "tie"
        : Object.keys(slots).find((slot) => slots[slot] === outcome);
    session.record(
      trial.trial_id,
      responseFor(Object.keys(slots), {
        preference,
        usability: index < usable ? "usable" : "distracting",
        defects: defects[trial.trial_id] ?? {},
      }),
    );
  });
  for (const trial of sheet.trials.filter((entry) => entry.kind === "full_song")) {
    const slots = slotsById.get(trial.trial_id);
    session.record(trial.trial_id, responseFor(Object.keys(slots), { preference: "tie" }));
  }
}

function answerBaseline(session, { usable = 9, missing = 0 } = {}) {
  const sheet = session.sheet();
  const passages = sheet.trials.filter((trial) => trial.kind === "passage");
  passages.forEach((trial, index) => {
    if (index >= passages.length - missing) return;
    session.record(
      trial.trial_id,
      responseFor(["A"], { usability: index < usable ? "usable" : "distracting" }),
    );
  });
  for (const trial of sheet.trials.filter((entry) => entry.kind === "full_song")) {
    session.record(trial.trial_id, responseFor(["A"]));
  }
}

function passageIds(session) {
  return session.sheet().trials
    .filter((trial) => trial.kind === "passage")
    .map((trial) => trial.trial_id);
}

// ---------------------------------------------------------------------------
// Composition


test("a plan accepts 12 passages from 6 recordings, 4 full songs and every character", () => {
  const plan = buildComparisonPlan(manifest());
  assert.equal(plan.passages.length, 12);
  assert.equal(plan.full_songs.length, 4);
  assert.equal(new Set(plan.passages.map((entry) => entry.recording)).size, 6);
  assert.deepEqual(
    new Set(plan.passages.map((entry) => entry.character)),
    new Set(REQUIRED_CHARACTERS),
  );
});

test("a plan rejects the wrong passage count, too few recordings or a missing character", () => {
  assert.throws(() => buildComparisonPlan(manifest({ passages: manifest().passages.slice(0, 11) })), /12 passages/);
  const fewRecordings = manifest().passages.map((entry) => ({ ...entry, recording: "rec-1" }));
  assert.throws(() => buildComparisonPlan(manifest({ passages: fewRecordings })), /6 recordings/);
  const oneCharacter = manifest().passages.map((entry) => ({ ...entry, character: "exposed_snare" }));
  assert.throws(() => buildComparisonPlan(manifest({ passages: oneCharacter })), /missing required characters/);
  assert.throws(() => buildComparisonPlan(manifest({ full_songs: manifest().full_songs.slice(0, 3) })), /4 full songs/);
});

test("a plan rejects a bad loop, duplicate ids and a candidate equal to the baseline", () => {
  const badLoop = manifest();
  badLoop.passages[0].loop = { start_sample: 2000, end_sample: 2000 };
  assert.throws(() => buildComparisonPlan(badLoop), /loop must end after it starts/);

  const duplicate = manifest();
  duplicate.passages[1].id = duplicate.passages[0].id;
  assert.throws(() => buildComparisonPlan(duplicate), /duplicate passage id/);

  assert.throws(() => buildComparisonPlan(manifest({ candidate: "baseline-v1" })), /must differ/);
});

// ---------------------------------------------------------------------------
// Blinding


test("the same seed and session id replay the same blinding and a different seed does not", () => {
  const plan = buildComparisonPlan(manifest());
  const sessionId = "blind-pair-replay";
  const first = createBlindSession(plan, { seed: plan.seed, sessionId });
  const replay = createBlindSession(plan, { seed: plan.seed, sessionId });
  const other = createBlindSession(plan, { seed: plan.seed + 1, sessionId });
  assert.deepEqual(first.serialize(), replay.serialize());
  assert.notDeepEqual(first.mapping(), other.mapping());
});

test("the public sheet and filenames do not encode the seed", () => {
  const plan = buildComparisonPlan(manifest());
  const sessionId = "blind-pair-opaque";
  const session = createBlindSession(plan, { seed: plan.seed, sessionId });
  const documents = session.serialize();
  const seedHex = (plan.seed >>> 0).toString(16).padStart(8, "0");

  for (const value of [String(plan.seed), seedHex]) {
    assert.ok(!documents.responses.text.includes(value), `seed ${value} leaked into the sheet`);
    assert.ok(!documents.responses.filename.includes(value), `seed ${value} leaked into the filename`);
  }
  assert.doesNotMatch(documents.responses.text, /"seed"\s*:/);

  // The public id is independent of the seed: changing only the seed keeps it.
  const other = createBlindSession(plan, { seed: plan.seed + 1, sessionId });
  assert.equal(other.sheet().session_id, session.sheet().session_id);
  assert.equal(other.serialize().responses.filename, documents.responses.filename);

  // The seed belongs to the private mapping.
  assert.match(documents.mapping.text, new RegExp(`"seed": ${plan.seed}`));
  assert.match(documents.mapping.text, /"session_id": "blind-pair-opaque"/);
});

test("presentation order is counterbalanced per trial kind", () => {
  const session = createBlindSession(buildComparisonPlan(manifest()), { seed: 7 });
  const trials = session.trials();
  for (const kind of ["passage", "full_song"]) {
    const orders = trials.filter((trial) => trial.kind === kind).map((trial) => trial.order.join(""));
    assert.equal(orders.filter((order) => order === "AB").length, orders.length / 2);
    assert.equal(orders.filter((order) => order === "BA").length, orders.length / 2);
  }
});

test("the public sheet and filenames never contain an identity", () => {
  const plan = buildComparisonPlan(manifest());
  const session = createBlindSession(plan, { seed: plan.seed });
  const documents = session.serialize();
  const identities = [plan.baseline, plan.candidate];

  assertNoIdentifierLeak(documents.responses.text, identities);
  assertNoIdentifierLeak(documents.responses.filename, identities);
  assertNoIdentifierLeak(documents.mapping.filename, identities);
  assert.throws(
    () => assertNoIdentifierLeak("candidate-v1.wav", identities),
    /identifier leak/,
  );
  // The controls are A/B only, never a model name.
  for (const trial of session.sheet().trials) {
    assert.ok(trial.order.every((slot) => slot === "A" || slot === "B"));
  }
  // The private mapping is where the identities live.
  assert.match(documents.mapping.text, /baseline-v1/);
});

test("reveal returns the correct identity only after the sheet is locked", () => {
  const plan = buildComparisonPlan(manifest());
  const session = createBlindSession(plan, { seed: plan.seed });
  assert.throws(() => session.reveal(), /locked before reveal/);
  answer(session, { candidateWins: 8, baselineWins: 3, ties: 1 });
  session.lock();
  const revealed = session.reveal();
  const mapping = session.mapping().trials;
  assert.equal(revealed.length, mapping.length);
  for (const entry of revealed) {
    assert.deepEqual(entry.slots, mapping.find((trial) => trial.trial_id === entry.trial_id).slots);
  }
});

// ---------------------------------------------------------------------------
// Playback and level matching


test("pause/resume continues on one clock and switching A/B does not move it", () => {
  let time = 0;
  const playback = createBlindPlayback({ now: () => time, duration: 10, loop: true });
  assert.equal(playback.play(), true);
  time = 1;
  assert.equal(playback.position(), 1);
  assert.equal(playback.pause(), true);
  time = 5;
  assert.equal(playback.position(), 1, "paused position does not advance");
  assert.equal(playback.play(), true);
  time = 5.5;
  assert.equal(playback.position(), 1.5, "resume continues from the pause point");
  playback.setSlot("B");
  assert.equal(playback.position(), 1.5, "switching variant does not reset the clock");
});

test("accompaniment levels are matched by attenuation and missing audio is not faked", () => {
  const quiet = Float32Array.from({ length: 64 }, (_, i) => 0.1 * Math.sin(i));
  const loud = Float32Array.from({ length: 64 }, (_, i) => 0.4 * Math.sin(i));
  const matched = matchAccompanimentLevels({ A: quiet, B: loud });
  assert.equal(matched.matched, true);
  assert.equal(matched.gains.A, 1);
  assert.ok(Math.abs(matched.gains.B - 0.25) < 1e-6);
  const missing = matchAccompanimentLevels({ A: quiet });
  assert.equal(missing.matched, false);
  assert.deepEqual(missing.gains, { A: 1, B: 1 });
});

test("the audition matched-gain component is reused for a variant", () => {
  const backing = Float32Array.from({ length: 32 }, (_, i) => 0.2 * Math.sin(i));
  const drums = Float32Array.from({ length: 32 }, (_, i) => 0.05 * Math.cos(i));
  const result = matchVariantToOriginal({ backing, drums });
  assert.ok(Number.isFinite(result.gain));
  assert.ok(result.gain >= 0 && result.gain <= 8);
});

test("the harness makes no network request", () => {
  const source = readFileSync(new URL("../blind_compare.mjs", import.meta.url), "utf8");
  for (const pattern of [/\bfetch\s*\(/, /XMLHttpRequest/, /WebSocket/, /sendBeacon/, /https?:\/\//]) {
    assert.doesNotMatch(source, pattern);
  }
  const originals = {
    fetch: globalThis.fetch,
    XMLHttpRequest: globalThis.XMLHttpRequest,
    WebSocket: globalThis.WebSocket,
  };
  const forbid = () => {
    throw new Error("network was used");
  };
  globalThis.fetch = forbid;
  globalThis.XMLHttpRequest = forbid;
  globalThis.WebSocket = forbid;
  try {
    const plan = buildComparisonPlan(manifest());
    const session = createBlindSession(plan, { seed: plan.seed });
    answer(session, { candidateWins: 8, baselineWins: 3, ties: 1 });
    session.lock();
    session.score({ baselineQualifies: true });
    session.serialize();
  } finally {
    globalThis.fetch = originals.fetch;
    globalThis.XMLHttpRequest = originals.XMLHttpRequest;
    globalThis.WebSocket = originals.WebSocket;
  }
});

// ---------------------------------------------------------------------------
// Scorecard


test("the frozen boundary passes: 9 usable, 8 wins, no regression", () => {
  const session = createBlindSession(buildComparisonPlan(manifest()), { seed: 1 });
  answer(session, { candidateWins: 8, baselineWins: 4, ties: 0, usable: 9 });
  session.lock();
  const ids = passageIds(session);
  const scorecard = session.score({ formerlyUsableIds: ids.slice(0, 9), baselineQualifies: true });
  assert.equal(scorecard.usable_count, 9);
  assert.equal(scorecard.candidate_wins, 8);
  assert.equal(scorecard.formerly_usable_lost, 0);
  assert.equal(scorecard.gates.usable.status, "pass");
  assert.equal(scorecard.gates.candidate_wins.status, "pass");
  assert.equal(scorecard.gates.formerly_usable_regression.status, "pass");
  assert.equal(scorecard.gates.accounting.status, "pass");
  assert.deepEqual(toPilotResults(scorecard), {
    usable_ids: scorecard.usable_ids,
    candidate_wins: 8,
    baseline_wins: 4,
    ties: 0,
    formerly_usable_ids: ids.slice(0, 9),
    baseline_qualifies: true,
  });
});

test("8 usable or 7 wins fails its gate", () => {
  const session = createBlindSession(buildComparisonPlan(manifest()), { seed: 2 });
  answer(session, { candidateWins: 7, baselineWins: 4, ties: 1, usable: 8 });
  session.lock();
  const scorecard = session.score({ baselineQualifies: true });
  assert.equal(scorecard.gates.usable.status, "fail");
  assert.equal(scorecard.gates.candidate_wins.status, "fail");
});

test("a tie is not a win and only retains a qualifying baseline", () => {
  const session = createBlindSession(buildComparisonPlan(manifest()), { seed: 3 });
  answer(session, { candidateWins: 7, baselineWins: 4, ties: 1, usable: 9 });
  session.lock();
  const qualifies = session.score({ baselineQualifies: true });
  assert.equal(qualifies.ties, 1);
  assert.equal(qualifies.candidate_wins, 7);
  assert.equal(qualifies.gates.candidate_wins.status, "fail");
  assert.equal(qualifies.gates.tie_policy.status, "pass");
  const unqualified = session.score({ baselineQualifies: false });
  assert.equal(unqualified.gates.tie_policy.status, "fail");
  const unknown = session.score();
  assert.equal(unknown.gates.tie_policy.status, "unknown");
});

test("more than one formerly usable passage lost fails the regression gate", () => {
  const session = createBlindSession(buildComparisonPlan(manifest()), { seed: 4 });
  answer(session, { candidateWins: 8, baselineWins: 4, ties: 0, usable: 9 });
  session.lock();
  const ids = passageIds(session);
  assert.equal(session.score({ formerlyUsableIds: ids.slice(0, 10) }).gates.formerly_usable_regression.status, "pass");
  assert.equal(session.score({ formerlyUsableIds: ids }).gates.formerly_usable_regression.status, "fail");
});

test("missing trials are reported, never imputed, and cannot become a win", () => {
  const session = createBlindSession(buildComparisonPlan(manifest()), { seed: 5 });
  answer(session, { candidateWins: 8, baselineWins: 3, ties: 1, usable: 9, missing: 2 });
  session.lock();
  const scorecard = session.score({ baselineQualifies: true });
  assert.equal(scorecard.complete, false);
  assert.equal(scorecard.missing_ids.length, 2);
  assert.equal(scorecard.gates.accounting.status, "unknown");
  assert.throws(() => toPilotResults(scorecard), /incomplete/);
});

test("baseline-only evaluation scores usability and leaves challenger gates unknown", () => {
  const plan = buildComparisonPlan(manifest({ candidate: null }));
  const session = createBlindSession(plan, { seed: 6 });
  assert.equal(session.baselineOnly, true);
  answerBaseline(session, { usable: 9 });
  session.lock();
  const scorecard = session.score();
  assert.equal(scorecard.baseline_only, true);
  assert.equal(scorecard.candidate_wins, 0);
  assert.equal(scorecard.usable_count, 9);
  assert.equal(scorecard.gates.usable.status, "pass");
  assert.equal(scorecard.gates.candidate_wins.status, "unknown");
  assert.deepEqual(Object.keys(scorecard.defects), ["baseline"]);
  assert.throws(() => toPilotResults(scorecard), /baseline-only/);
});

test("every baseline preference yields zero candidate wins", () => {
  const session = createBlindSession(buildComparisonPlan(manifest()), { seed: 8 });
  answer(session, { candidateWins: 0, baselineWins: 12, ties: 0, usable: 12 });
  session.lock();
  const scorecard = session.score({ baselineQualifies: true });
  assert.equal(scorecard.candidate_wins, 0);
  assert.equal(scorecard.baseline_wins, 12);
});

test("solo/kit impressions and defects are recorded per blinded identity", () => {
  const session = createBlindSession(buildComparisonPlan(manifest()), { seed: 9 });
  const first = passageIds(session)[0];
  const slots = session.mapping().trials.find((trial) => trial.trial_id === first).slots;
  const candidateSlot = Object.keys(slots).find((slot) => slots[slot] === "candidate");
  answer(session, {
    candidateWins: 8,
    baselineWins: 3,
    ties: 1,
    usable: 9,
    defects: {
      [first]: { bleed: { [candidateSlot]: true }, seams: { [candidateSlot]: true } },
    },
  });
  session.lock();
  const response = session.sheet().trials.find((trial) => trial.trial_id === first).response;
  assert.match(response.solo[candidateSlot], /solo impression/);
  assert.match(response.kit[candidateSlot], /kit impression/);
  const scorecard = session.score({ baselineQualifies: true });
  assert.equal(scorecard.defects.candidate.bleed, 1);
  assert.equal(scorecard.defects.candidate.seams, 1);
  assert.equal(scorecard.defects.baseline.bleed, 0);
});

// ---------------------------------------------------------------------------
// Persistence


test("the response sheet and the private mapping persist to separate files", async () => {
  const root = await mkdtemp(join(tmpdir(), "blind-compare-"));
  try {
    const plan = buildComparisonPlan(manifest());
    const session = createBlindSession(plan, { seed: plan.seed });
    const paths = await session.persist({
      responseDir: join(root, "responses"),
      mappingDir: join(root, "private"),
    });
    assert.match(paths.responses, /responses[/\\].*response-sheet\.json$/);
    assert.match(paths.mapping, /private[/\\].*private-mapping\.json$/);
    const responses = await readFile(paths.responses, "utf8");
    const mapping = await readFile(paths.mapping, "utf8");
    assertNoIdentifierLeak(responses, [plan.baseline, plan.candidate]);
    assert.match(mapping, /baseline-v1/);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("the seeded generator is deterministic", () => {
  const first = createSeededRandom(42);
  const second = createSeededRandom(42);
  for (let i = 0; i < 10; i++) assert.equal(first(), second());
});
