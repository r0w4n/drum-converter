// Offline blinded backing comparison and reproducible scorecard.
//
// This is the evaluation-harness half of a listening pilot: it prepares the
// material, blinds it, stores the private mapping away from the response sheet
// and scores the returned responses against the frozen DC02 pilot gates.
//
// It deliberately reuses the DOM-free audition components
// (`demo/drum-converter-browser/src/audition.js`) for level matching and for the
// single-clock pause/resume transport, so the offline harness and the product
// audition view agree on loop points, matched gain and position accounting.
//
// Nothing here touches the network, a model or real audio: passages are
// described by metadata and the contract is exercised with synthetic signals.
//
// Typical use:
//
//   const plan = buildComparisonPlan(manifest);
//   const session = createBlindSession(plan, { seed: plan.seed });
//   await session.persist({ responseDir, mappingDir });
//   // ... a listener fills the response sheet, then:
//   session.record("trial-01", response);
//   session.lock();
//   const scorecard = session.score({ protocol, baselineQualifies: true });

import { randomBytes } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";

import {
  createAuditionTransport,
  matchedAuditionGain,
  peak,
  rms,
} from "../../demo/drum-converter-browser/src/audition.js";

export const SCHEMA_VERSION = 1;

// The musical situations the pilot must cover. They are content labels, not
// model identities, so they may appear on the public response sheet.
export const REQUIRED_CHARACTERS = Object.freeze([
  "exposed_snare",
  "quiet_intro",
  "bass_kick_overlap",
  "guitar",
  "busy_cymbals",
  "swung_ride",
  "ghost_notes",
  "fast_break",
]);

export const USABILITY_VALUES = Object.freeze(["usable", "distracting", "unusable"]);
export const DEFECT_KEYS = Object.freeze([
  "bleed",
  "damaged_accompaniment",
  "pumping",
  "drift",
  "seams",
]);

const DEFAULT_RULES = Object.freeze({
  passages: 12,
  minRecordings: 6,
  fullSongs: 4,
  minUsable: 9,
  minCandidateWins: 8,
  maxFormerlyUsableLost: 1,
});

// ---------------------------------------------------------------------------
// Small helpers


function clone(value) {
  return value === undefined ? undefined : JSON.parse(JSON.stringify(value));
}

function nonEmptyString(value, label) {
  if (typeof value !== "string" || value.trim() === "") {
    throw new TypeError(`${label} must be a non-empty string`);
  }
  return value;
}

function integer(value, label, { min = 0 } = {}) {
  if (!Number.isInteger(value) || value < min) {
    throw new RangeError(`${label} must be an integer >= ${min}`);
  }
  return value;
}

function uniqueIds(items, label) {
  const seen = new Set();
  for (const item of items) {
    if (seen.has(item.id)) throw new Error(`duplicate ${label} id ${JSON.stringify(item.id)}`);
    seen.add(item.id);
  }
  return seen;
}

function slotList(baselineOnly) {
  return baselineOnly ? ["A"] : ["A", "B"];
}

function rulesFromProtocol(protocol) {
  const pilot = protocol?.pilot ?? {};
  return {
    passages: pilot.passages ?? DEFAULT_RULES.passages,
    minRecordings: pilot.min_recordings ?? DEFAULT_RULES.minRecordings,
    fullSongs: pilot.full_songs ?? DEFAULT_RULES.fullSongs,
    minUsable: pilot.min_usable ?? DEFAULT_RULES.minUsable,
    minCandidateWins: pilot.min_candidate_wins ?? DEFAULT_RULES.minCandidateWins,
    maxFormerlyUsableLost:
      pilot.max_formerly_usable_lost ?? DEFAULT_RULES.maxFormerlyUsableLost,
  };
}

// ---------------------------------------------------------------------------
// Plan validation


/**
 * Validate and normalise the pilot material.
 *
 * A valid plan has exactly `passages` paired passages drawn from at least
 * `minRecordings` recordings, `fullSongs` full-song checks, one identical loop
 * per passage, and covers every required musical character. `candidate` may be
 * omitted, which selects baseline-only evaluation.
 *
 * @param {object} manifest
 * @param {object} [options] override the protocol defaults
 */
export function buildComparisonPlan(manifest = {}, options = {}) {
  const rules = { ...DEFAULT_RULES, ...rulesFromProtocol(options.protocol), ...options };
  if (typeof manifest !== "object" || manifest === null) {
    throw new TypeError("manifest must be an object");
  }
  const baseline = nonEmptyString(manifest.baseline, "baseline");
  const candidate =
    manifest.candidate === undefined || manifest.candidate === null
      ? null
      : nonEmptyString(manifest.candidate, "candidate");
  if (candidate !== null && candidate === baseline) {
    throw new Error("candidate must differ from baseline");
  }
  const seed = integer(manifest.seed ?? 0, "seed");

  const rawPassages = manifest.passages;
  if (!Array.isArray(rawPassages)) throw new TypeError("passages must be an array");
  if (rawPassages.length !== rules.passages) {
    throw new Error(`expected exactly ${rules.passages} passages, got ${rawPassages.length}`);
  }
  const passages = rawPassages.map((entry, index) => {
    if (typeof entry !== "object" || entry === null) {
      throw new TypeError(`passages[${index}] must be an object`);
    }
    const id = nonEmptyString(entry.id, `passages[${index}].id`);
    const recording = nonEmptyString(entry.recording, `passages[${index}].recording`);
    const character = nonEmptyString(entry.character, `passages[${index}].character`);
    if (!REQUIRED_CHARACTERS.includes(character)) {
      throw new Error(
        `passages[${index}].character ${JSON.stringify(character)} is not one of ${REQUIRED_CHARACTERS.join(", ")}`,
      );
    }
    const loop = entry.loop ?? {};
    const start = integer(loop.start_sample, `passages[${index}].loop.start_sample`);
    const end = integer(loop.end_sample, `passages[${index}].loop.end_sample`);
    if (end <= start) throw new RangeError(`passages[${index}] loop must end after it starts`);
    return { id, recording, character, loop: { start_sample: start, end_sample: end } };
  });
  uniqueIds(passages, "passage");
  const recordings = new Set(passages.map((entry) => entry.recording));
  if (recordings.size < rules.minRecordings) {
    throw new Error(
      `passages must come from at least ${rules.minRecordings} recordings, got ${recordings.size}`,
    );
  }
  const covered = new Set(passages.map((entry) => entry.character));
  const missingCharacters = REQUIRED_CHARACTERS.filter((name) => !covered.has(name));
  if (missingCharacters.length) {
    throw new Error(`passages are missing required characters: ${missingCharacters.join(", ")}`);
  }

  const rawSongs = manifest.full_songs ?? manifest.fullSongs;
  if (!Array.isArray(rawSongs)) throw new TypeError("full_songs must be an array");
  if (rawSongs.length !== rules.fullSongs) {
    throw new Error(`expected exactly ${rules.fullSongs} full songs, got ${rawSongs.length}`);
  }
  const fullSongs = rawSongs.map((entry, index) => {
    if (typeof entry !== "object" || entry === null) {
      throw new TypeError(`full_songs[${index}] must be an object`);
    }
    return {
      id: nonEmptyString(entry.id, `full_songs[${index}].id`),
      recording: nonEmptyString(entry.recording, `full_songs[${index}].recording`),
    };
  });
  const ids = uniqueIds([...passages, ...fullSongs], "trial fixture");

  return {
    schema_version: SCHEMA_VERSION,
    baseline,
    candidate,
    seed,
    rules: { ...rules },
    passages,
    full_songs: fullSongs,
    fixture_ids: [...ids],
  };
}

// ---------------------------------------------------------------------------
// Level matching


function accompanimentOf(value) {
  if (!value) return null;
  if (ArrayBuffer.isView(value)) return value;
  return value.accompaniment ?? value.backing ?? null;
}

/**
 * Match the accompaniment level of two blinded variants.
 *
 * The louder backing is attenuated to the quieter one, so neither is boosted
 * into clipping. When an accompaniment is unavailable the pair is left
 * untouched and `matched` is false rather than pretending a match happened.
 *
 * @param {{A: Float32Array|{accompaniment?: Float32Array}, B: Float32Array|{accompaniment?: Float32Array}, ceiling?: number}} options
 */
export function matchAccompanimentLevels({ A, B, ceiling = 0.98 } = {}) {
  const samplesA = accompanimentOf(A);
  const samplesB = accompanimentOf(B);
  if (!samplesA?.length || !samplesB?.length) {
    return {
      matched: false,
      reason: "accompaniment unavailable",
      target_rms: null,
      gains: { A: 1, B: 1 },
      peaks: { A: samplesA ? peak(samplesA) : null, B: samplesB ? peak(samplesB) : null },
    };
  }
  const rmsA = rms(samplesA);
  const rmsB = rms(samplesB);
  if (rmsA <= 0 || rmsB <= 0) {
    return {
      matched: false,
      reason: "silent accompaniment",
      target_rms: 0,
      gains: { A: 1, B: 1 },
      peaks: { A: peak(samplesA), B: peak(samplesB) },
    };
  }
  const target = Math.min(rmsA, rmsB);
  const gains = { A: target / rmsA, B: target / rmsB };
  // Attenuation cannot raise the peak, but assert the ceiling rather than
  // silently trusting the arithmetic.
  const peaks = { A: peak(samplesA) * gains.A, B: peak(samplesB) * gains.B };
  const over = Math.max(peaks.A, peaks.B) > ceiling;
  return {
    matched: !over,
    reason: over ? "matched level would clip" : "matched",
    target_rms: target,
    gains,
    peaks,
  };
}

/** Matched audition gain of one separated variant against its original. */
export function matchVariantToOriginal({ backing, drums, ceiling = 0.98, maxBoost = 8 } = {}) {
  return matchedAuditionGain({ backing, drums, ceiling, maxBoost });
}

// ---------------------------------------------------------------------------
// Deterministic randomisation


/** Deterministic 32-bit PRNG (mulberry32). The same seed replays exactly. */
export function createSeededRandom(seed) {
  let state = (Number.isFinite(seed) ? Math.floor(seed) : 0) >>> 0;
  return function next() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t = (t + Math.imul(t ^ (t >>> 7), t | 61)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(items, random) {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

// Exactly half each order when the group is even, so presentation order is
// counterbalanced rather than merely random.
function counterbalancedOrders(count, random) {
  if (count === 1) return [["A", "B"]];
  const orders = [];
  for (let i = 0; i < count; i++) orders.push(i % 2 === 0 ? ["A", "B"] : ["B", "A"]);
  return shuffle(orders, random);
}

function sessionId(baselineOnly, requested) {
  if (requested !== undefined) {
    return nonEmptyString(requested, "sessionId");
  }
  // Opaque and independent of the seed: the seed lives only in the private
  // mapping, so the public id cannot be decoded back into the A/B assignment.
  return `blind-${baselineOnly ? "baseline" : "pair"}-${randomBytes(16).toString("hex")}`;
}

// ---------------------------------------------------------------------------
// Responses


function validateResponse(response, availableSlots, baselineOnly, trialId) {
  if (typeof response !== "object" || response === null) {
    throw new TypeError(`response for ${trialId} must be an object`);
  }
  const out = {};
  for (const field of ["solo", "kit"]) {
    const impressions = response[field];
    if (typeof impressions !== "object" || impressions === null) {
      throw new TypeError(`${trialId}.${field} must be an object of slot impressions`);
    }
    out[field] = {};
    for (const slot of availableSlots) {
      out[field][slot] = nonEmptyString(impressions[slot], `${trialId}.${field}.${slot}`);
    }
  }
  if (!USABILITY_VALUES.includes(response.usability)) {
    throw new Error(`${trialId}.usability must be one of ${USABILITY_VALUES.join(", ")}`);
  }
  out.usability = response.usability;

  if (baselineOnly) {
    if (response.preference !== undefined && response.preference !== null) {
      throw new Error(`${trialId}.preference is not applicable to baseline-only evaluation`);
    }
    out.preference = null;
  } else {
    if (!["A", "B", "tie"].includes(response.preference)) {
      throw new Error(`${trialId}.preference must be A, B or tie`);
    }
    out.preference = response.preference;
  }

  const defects = response.defects;
  if (typeof defects !== "object" || defects === null) {
    throw new TypeError(`${trialId}.defects must be an object`);
  }
  out.defects = {};
  for (const key of DEFECT_KEYS) {
    const perSlot = defects[key];
    if (typeof perSlot !== "object" || perSlot === null) {
      throw new TypeError(`${trialId}.defects.${key} must be an object of slot booleans`);
    }
    out.defects[key] = {};
    for (const slot of availableSlots) {
      if (typeof perSlot[slot] !== "boolean") {
        throw new TypeError(`${trialId}.defects.${key}.${slot} must be a boolean`);
      }
      out.defects[key][slot] = perSlot[slot];
    }
  }
  return out;
}

/** Record one response, returning a new unlocked sheet. */
export function recordResponse(sheet, trialId, response) {
  if (sheet.locked) throw new Error("response sheet is locked");
  const trial = sheet.trials.find((entry) => entry.trial_id === trialId);
  if (!trial) throw new Error(`unknown trial ${trialId}`);
  const validated = validateResponse(
    response,
    sheet.slots,
    sheet.baseline_only,
    trialId,
  );
  const next = clone(sheet);
  const target = next.trials.find((entry) => entry.trial_id === trialId);
  target.response = validated;
  return next;
}

/** Lock the sheet so identities may be revealed and the pilot scored once. */
export function lockResponses(sheet) {
  const next = clone(sheet);
  next.locked = true;
  return next;
}

// ---------------------------------------------------------------------------
// Blinding and persistence


/**
 * Create a blinded session from a validated plan.
 *
 * A/B assignment and presentation order are drawn from one seeded PRNG, so the
 * same plan, seed and session id replay byte for byte. The public session id is
 * an opaque token (random by default, or supplied to replay a saved session)
 * and is never derived from the seed. The public response sheet contains only
 * opaque trial ids and A/B labels; the model identities and the seed live
 * exclusively in the private mapping.
 */
export function createBlindSession(plan, { seed = plan?.seed ?? 0, sessionId: requestedSessionId } = {}) {
  if (!plan || !Array.isArray(plan.passages) || !Array.isArray(plan.full_songs)) {
    throw new TypeError("a plan from buildComparisonPlan is required");
  }
  const baselineOnly = plan.candidate === null || plan.candidate === undefined;
  const random = createSeededRandom(seed);
  const availableSlots = slotList(baselineOnly);

  const specs = [
    ...plan.passages.map((entry) => ({
      kind: "passage",
      id: entry.id,
      character: entry.character,
      loop: clone(entry.loop),
    })),
    ...plan.full_songs.map((entry) => ({ kind: "full_song", id: entry.id })),
  ];

  const assignments = specs.map(() => {
    if (baselineOnly) return { A: "baseline" };
    return random() < 0.5
      ? { A: "baseline", B: "candidate" }
      : { A: "candidate", B: "baseline" };
  });

  // Counterbalance presentation order separately for passages and full songs.
  const orders = new Array(specs.length);
  for (const kind of ["passage", "full_song"]) {
    const indices = specs.map((spec, index) => (spec.kind === kind ? index : -1)).filter((i) => i >= 0);
    if (!indices.length) continue;
    const kindOrders = baselineOnly
      ? indices.map(() => ["A"])
      : counterbalancedOrders(indices.length, random);
    indices.forEach((index, position) => {
      orders[index] = kindOrders[position];
    });
  }

  const trials = specs.map((spec, index) => ({
    trial_id: `trial-${String(index + 1).padStart(2, "0")}`,
    kind: spec.kind,
    ...(spec.character ? { character: spec.character } : {}),
    ...(spec.loop ? { loop: spec.loop } : {}),
    order: orders[index],
  }));

  const id = sessionId(baselineOnly, requestedSessionId);
  const mapping = {
    schema_version: SCHEMA_VERSION,
    kind: "blind-private-mapping",
    session_id: id,
    seed,
    baseline: plan.baseline,
    candidate: plan.candidate ?? null,
    baseline_only: baselineOnly,
    trials: trials.map((trial, index) => ({
      trial_id: trial.trial_id,
      slots: assignments[index],
    })),
  };

  let sheet = {
    schema_version: SCHEMA_VERSION,
    kind: "blind-response-sheet",
    session_id: id,
    baseline_only: baselineOnly,
    slots: availableSlots,
    locked: false,
    trials: trials.map((trial) => ({
      trial_id: trial.trial_id,
      kind: trial.kind,
      ...(trial.character ? { character: trial.character } : {}),
      ...(trial.loop ? { loop: trial.loop } : {}),
      order: [...trial.order],
      response: null,
    })),
  };

  const session = {
    id,
    seed,
    baselineOnly,
    get locked() {
      return sheet.locked;
    },
    sheet: () => clone(sheet),
    mapping: () => clone(mapping),
    trials: () => clone(trials),
    record(trialId, response) {
      sheet = recordResponse(sheet, trialId, response);
      return clone(sheet);
    },
    lock() {
      sheet = lockResponses(sheet);
      return clone(sheet);
    },
    reveal() {
      return revealSession(sheet, mapping);
    },
    score(options = {}) {
      return scoreSession({ sheet, mapping, ...options });
    },
    serialize() {
      return serializeSession(sheet, mapping);
    },
    async persist({ responseDir, mappingDir } = {}) {
      if (!responseDir || !mappingDir) {
        throw new TypeError("responseDir and mappingDir are required");
      }
      const documents = serializeSession(sheet, mapping);
      await mkdir(responseDir, { recursive: true });
      await mkdir(mappingDir, { recursive: true });
      await writeFile(
        join(responseDir, documents.responses.filename),
        documents.responses.text,
        "utf8",
      );
      await writeFile(
        join(mappingDir, documents.mapping.filename),
        documents.mapping.text,
        "utf8",
      );
      return {
        responses: join(responseDir, documents.responses.filename),
        mapping: join(mappingDir, documents.mapping.filename),
      };
    },
  };
  return session;
}

/**
 * Serialise the public response sheet and the private mapping as two separate
 * documents with opaque filenames. Neither filename contains an identity.
 */
export function serializeSession(sheet, mapping) {
  if (sheet.session_id !== mapping.session_id) {
    throw new Error("response sheet and mapping belong to different sessions");
  }
  return {
    responses: {
      filename: `${sheet.session_id}.response-sheet.json`,
      document: clone(sheet),
      text: `${JSON.stringify(sheet, null, 2)}\n`,
    },
    mapping: {
      filename: `${sheet.session_id}.private-mapping.json`,
      document: clone(mapping),
      text: `${JSON.stringify(mapping, null, 2)}\n`,
    },
  };
}

/**
 * Fail if any identity appears in public text (a filename, control label or the
 * response sheet). The private mapping is the only place identities belong.
 */
export function assertNoIdentifierLeak(text, identifiers) {
  const haystack = String(text).toLowerCase();
  const leaked = [...new Set(identifiers.filter(Boolean))].filter((identifier) =>
    haystack.includes(String(identifier).toLowerCase()),
  );
  if (leaked.length) throw new Error(`identifier leak in public material: ${leaked.join(", ")}`);
  return true;
}

/** Reveal slot identities only after the response sheet is locked. */
export function revealSession(sheet, mapping) {
  if (!sheet.locked) throw new Error("responses must be locked before reveal");
  if (sheet.session_id !== mapping.session_id) {
    throw new Error("response sheet and mapping belong to different sessions");
  }
  const mapped = new Map(mapping.trials.map((trial) => [trial.trial_id, trial.slots]));
  if (mapped.size !== sheet.trials.length) {
    throw new Error("response sheet and mapping have different trial counts");
  }
  return sheet.trials.map((trial) => {
    const slots = mapped.get(trial.trial_id);
    if (!slots) throw new Error(`mapping is missing ${trial.trial_id}`);
    return { trial_id: trial.trial_id, slots: clone(slots) };
  });
}

// ---------------------------------------------------------------------------
// Playback


/**
 * Blind playback wrapper over the audition transport: switching A/B never
 * touches the clock, and pause/resume continues from the paused position.
 */
export function createBlindPlayback({ now, duration, loop = true } = {}) {
  const transport = createAuditionTransport({ now, duration, loop });
  let slot = "A";
  return {
    get slot() {
      return slot;
    },
    setSlot(next) {
      if (next !== "A" && next !== "B") throw new Error("slot must be A or B");
      slot = next;
      return slot;
    },
    get playing() {
      return transport.playing;
    },
    play: () => transport.play(),
    pause: () => transport.pause(),
    position: () => transport.position(),
    seek: (seconds) => transport.seek(seconds),
    poll: () => transport.poll(),
  };
}

// ---------------------------------------------------------------------------
// Scorecard


function gate(status, value, expected, reason) {
  return { status, value, expected, reason };
}

function identityDefects(defects, slots, identity) {
  const slot = Object.keys(slots).find((key) => slots[key] === identity);
  if (!slot) return null;
  const counts = {};
  for (const key of DEFECT_KEYS) counts[key] = defects[key][slot] ? 1 : 0;
  return counts;
}

function addDefects(total, counts) {
  if (!counts) return;
  for (const key of DEFECT_KEYS) total[key] += counts[key];
}

/**
 * Score locked responses against the frozen pilot gates.
 *
 * Missing trials are reported and never turned into wins. Ties are counted as
 * ties. In baseline-only mode the challenger gates are `unknown`, not passed.
 */
export function scoreSession({
  sheet,
  mapping,
  protocol,
  baselineQualifies = null,
  formerlyUsableIds = [],
} = {}) {
  if (!sheet?.locked) throw new Error("responses must be locked before scoring");
  if (!mapping) throw new TypeError("mapping is required");
  if (sheet.session_id !== mapping.session_id) {
    throw new Error("response sheet and mapping belong to different sessions");
  }
  const rules = rulesFromProtocol(protocol);
  const mappingById = new Map(mapping.trials.map((trial) => [trial.trial_id, trial.slots]));
  const baselineOnly = Boolean(sheet.baseline_only);

  const passageTrials = sheet.trials.filter((trial) => trial.kind === "passage");
  const songTrials = sheet.trials.filter((trial) => trial.kind === "full_song");

  const usableIds = [];
  const missingIds = [];
  let candidateWins = 0;
  let baselineWins = 0;
  let ties = 0;
  let answered = 0;
  const defects = {
    baseline: Object.fromEntries(DEFECT_KEYS.map((key) => [key, 0])),
    ...(baselineOnly
      ? {}
      : { candidate: Object.fromEntries(DEFECT_KEYS.map((key) => [key, 0])) }),
  };

  for (const trial of passageTrials) {
    if (!trial.response) {
      missingIds.push(trial.trial_id);
      continue;
    }
    answered += 1;
    const response = trial.response;
    if (response.usability === "usable") usableIds.push(trial.trial_id);
    const slots = mappingById.get(trial.trial_id);
    addDefects(defects.baseline, identityDefects(response.defects, slots, "baseline"));
    if (!baselineOnly) {
      addDefects(defects.candidate, identityDefects(response.defects, slots, "candidate"));
      if (response.preference === "tie") {
        ties += 1;
      } else if (slots[response.preference] === "candidate") {
        candidateWins += 1;
      } else {
        baselineWins += 1;
      }
    }
  }

  const previouslyUsable = [];
  const lostIds = [];
  // Only compare against a prior run when the caller supplies its usable set.
  for (const id of formerlyUsableIds) {
    previouslyUsable.push(id);
    if (!usableIds.includes(id)) lostIds.push(id);
  }

  const songUsable = songTrials.filter((trial) => trial.response?.usability === "usable").length;
  const songMissing = songTrials.filter((trial) => !trial.response).map((trial) => trial.trial_id);

  const complete = missingIds.length === 0;
  const usableGate = gate(
    usableIds.length >= rules.minUsable ? "pass" : "fail",
    usableIds.length,
    `>= ${rules.minUsable}`,
    complete
      ? `${usableIds.length} usable of ${passageTrials.length} passages`
      : `${usableIds.length} usable, ${missingIds.length} missing (never imputed)`,
  );
  const winsGate = baselineOnly
    ? gate("unknown", 0, `>= ${rules.minCandidateWins}`, "baseline-only evaluation has no challenger")
    : gate(
        candidateWins >= rules.minCandidateWins ? "pass" : "fail",
        candidateWins,
        `>= ${rules.minCandidateWins}`,
        "ties and missing trials are not wins",
      );
  const regressionGate = gate(
    lostIds.length <= rules.maxFormerlyUsableLost ? "pass" : "fail",
    lostIds.length,
    `<= ${rules.maxFormerlyUsableLost}`,
    previouslyUsable.length
      ? `${lostIds.length} formerly usable passage(s) lost`
      : "no formerly usable set supplied",
  );
  const accountingValue = candidateWins + baselineWins + ties;
  const accountingGate = baselineOnly
    ? gate(
        complete ? "pass" : "unknown",
        answered,
        `${passageTrials.length} answered`,
        complete ? "every baseline trial answered" : `${missingIds.length} missing`,
      )
    : gate(
        complete && accountingValue === passageTrials.length ? "pass" : complete ? "fail" : "unknown",
        accountingValue,
        `== ${passageTrials.length}`,
        complete
          ? "wins, baseline wins and ties must account for every passage"
          : `${missingIds.length} missing trial(s)`,
      );
  const tieGate =
    ties === 0
      ? gate("pass", 0, "tie retains a qualifying baseline", "no ties")
      : baselineQualifies === true
        ? gate("pass", ties, "baseline qualifies", "tie retains the baseline")
        : baselineQualifies === false
          ? gate("fail", ties, "baseline qualifies", "tie retains a non-qualifying baseline")
          : gate("unknown", ties, "baseline qualifies", "baseline qualification was not supplied");

  return {
    schema_version: SCHEMA_VERSION,
    session_id: sheet.session_id,
    baseline_only: baselineOnly,
    passages: passageTrials.length,
    answered: answered,
    complete,
    missing_ids: missingIds,
    usable_ids: usableIds,
    usable_count: usableIds.length,
    candidate_wins: candidateWins,
    baseline_wins: baselineWins,
    ties,
    formerly_usable_ids: previouslyUsable,
    formerly_usable_lost: lostIds.length,
    lost_ids: lostIds,
    baseline_qualifies: baselineQualifies,
    defects,
    full_songs: {
      total: songTrials.length,
      answered: songTrials.length - songMissing.length,
      missing_ids: songMissing,
      usable: songUsable,
    },
    gates: {
      usable: usableGate,
      candidate_wins: winsGate,
      formerly_usable_regression: regressionGate,
      accounting: accountingGate,
      tie_policy: tieGate,
    },
  };
}

/**
 * Project a complete scorecard into the DC02 pilot-results shape so
 * `validate_protocol.py` can consume it. Refuses to fabricate a result from
 * missing trials or a baseline-only run.
 */
export function toPilotResults(scorecard) {
  if (!scorecard || scorecard.baseline_only) {
    throw new Error("a baseline-only run has no challenger pilot results");
  }
  if (!scorecard.complete) throw new Error("pilot is incomplete; missing trials cannot be scored");
  if (typeof scorecard.baseline_qualifies !== "boolean") {
    throw new Error("baseline qualification must be supplied for pilot results");
  }
  return {
    usable_ids: [...scorecard.usable_ids],
    candidate_wins: scorecard.candidate_wins,
    baseline_wins: scorecard.baseline_wins,
    ties: scorecard.ties,
    formerly_usable_ids: [...scorecard.formerly_usable_ids],
    baseline_qualifies: scorecard.baseline_qualifies,
  };
}
