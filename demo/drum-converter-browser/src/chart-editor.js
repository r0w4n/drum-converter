// Editable draft drum chart: lanes, uncertain regions, review gating, undo and
// one-clock event audition.
//
// The package codec already stores generated events, explicit edit overrides and
// a review status. This module is the DOM-free behaviour on top of it:
//
//   - generated events stay untouched; every user change is an explicit override
//     (so events.json + edits.json round-trip through save/reopen);
//   - broad hit lanes carry a text label and a symbol as well as a colour token,
//     and uncertain regions say why they are marked (a detector score is not a
//     calibrated confidence);
//   - adding, moving, deleting and reassigning are undoable, and preserve
//     simultaneous hits and generic cymbal/tom identity;
//   - scoring can never switch itself on: import, edits, undo, low confidence
//     and a failed detection all leave the chart unscored until a reviewer
//     explicitly approves every generated section;
//   - solo/mute and event audition use one injected clock.
//
// No audio is read or written here.

import { ARTICULATIONS, INSTRUMENT_FAMILIES } from "./song-package.js";

export const LANE_ORDER = Object.freeze(["kick", "snare", "hihat", "tom", "cymbal"]);

// Text and symbol are the primary lane identity; colour is only an extra cue.
export const LANE_META = Object.freeze({
  kick: Object.freeze({ label: "Kick", symbol: "K", color: "red" }),
  snare: Object.freeze({ label: "Snare", symbol: "S", color: "orange" }),
  hihat: Object.freeze({ label: "Hi-hat", symbol: "H", color: "blue" }),
  tom: Object.freeze({ label: "Tom", symbol: "T", color: "green" }),
  cymbal: Object.freeze({ label: "Cymbal", symbol: "C", color: "purple" }),
});

export const DEFAULT_LOW_SCORE = 0.5;
export const DEFAULT_CLUSTER_SECONDS = 0.05;
export const DEFAULT_SECTION_SECONDS = 4;
export const DEFAULT_MERGE_SECONDS = 0.5;
const MAX_UNDO = 200;

const SCORE_LABEL = "detector score (not calibrated confidence)";

function copyEvent(event) {
  return {
    id: event.id,
    sample: event.sample,
    instrument: event.instrument,
    articulation: event.articulation ?? "generic",
    score: event.score ?? null,
    velocity: event.velocity,
    velocitySource: event.velocitySource,
  };
}

function copyOverride(override) {
  return override ? { ...override } : null;
}

function copyEdit(edit) {
  return { ...edit };
}

function sortBySample(a, b) {
  return (
    a.sample - b.sample ||
    LANE_ORDER.indexOf(a.instrument) - LANE_ORDER.indexOf(b.instrument) ||
    a.articulation.localeCompare(b.articulation) ||
    a.id.localeCompare(b.id)
  );
}

function identity(event) {
  return `${event.sample}:${event.instrument}:${event.articulation}`;
}

function requireInteger(value, label, { min = 0, max = Number.MAX_SAFE_INTEGER } = {}) {
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new RangeError(`${label} must be an integer in ${min}..${max}, got ${JSON.stringify(value)}`);
  }
  return value;
}

function requireInstrument(instrument) {
  if (!INSTRUMENT_FAMILIES.includes(instrument)) {
    throw new TypeError(`instrument must be one of ${INSTRUMENT_FAMILIES.join(", ")}`);
  }
  return instrument;
}

function requireArticulation(instrument, articulation) {
  requireInstrument(instrument);
  if (!ARTICULATIONS[instrument].includes(articulation)) {
    throw new TypeError(
      `articulation ${JSON.stringify(articulation)} is not supported for ${instrument}`,
    );
  }
  return articulation;
}

function effectiveEvent(event, override) {
  const edit = override ?? null;
  return {
    ...event,
    sample: edit?.sample ?? event.sample,
    instrument: edit?.instrument ?? event.instrument,
    articulation: edit?.articulation ?? event.articulation,
    score: edit?.score !== undefined ? edit.score : event.score,
    velocity: edit?.velocity ?? event.velocity,
    velocitySource: edit?.velocitySource ?? event.velocitySource,
    deleted: Boolean(edit?.deleted),
    edited: Boolean(edit),
    editOverride: copyOverride(edit),
  };
}

function viewEvent(event, generatedIds) {
  return {
    id: event.id,
    sample: event.sample,
    time: event.time,
    instrument: event.instrument,
    articulation: event.articulation,
    detectorScore: event.score,
    scoreLabel: SCORE_LABEL,
    velocity: event.velocity,
    velocitySource: event.velocitySource,
    origin: generatedIds.has(event.id) ? "generated" : "added",
    edited: event.edited,
    deleted: event.deleted,
    uncertain: event.uncertain ?? false,
  };
}

function defaultSections(events, sampleRate, sectionSeconds) {
  if (events.length === 0) return [];
  const width = Math.max(1, Math.round(sectionSeconds * sampleRate));
  const buckets = new Map();
  for (const event of events) {
    const index = Math.floor(event.sample / width);
    const bucket = buckets.get(index);
    if (bucket) {
      bucket.startSample = Math.min(bucket.startSample, event.sample);
      bucket.endSample = Math.max(bucket.endSample, event.sample);
      bucket.count += 1;
    } else {
      buckets.set(index, {
        id: `section-${index}`,
        startSample: event.sample,
        endSample: event.sample,
        count: 1,
      });
    }
  }
  return [...buckets.values()]
    .sort((a, b) => a.startSample - b.startSample)
    .map((bucket) => ({
      ...bucket,
      endSample: bucket.endSample + 1,
      status: "unreviewed",
      generated: true,
    }));
}

/**
 * Create an editable draft chart.
 *
 * Embedded `editOverride` values are normalised into the explicit edits list so
 * the generated event fields stay byte-for-byte intact and there is exactly one
 * override per event. `reviewStatus` always starts unreviewed: a saved approval
 * is reported as `sourceReviewStatus` but never silently re-enables scoring.
 *
 * @param {object} [options]
 * @param {object[]} [options.events] generated/user events, with or without editOverride
 * @param {object[]} [options.edits] external overrides ({eventId, ...fields})
 * @param {number} [options.sampleRate=44100]
 * @param {number} [options.sampleCount]
 * @param {string} [options.reviewStatus] status found in a reopened package
 * @param {number} [options.lowScoreThreshold]
 * @param {number} [options.clusterSeconds]
 * @param {number} [options.sectionSeconds]
 * @param {object[]} [options.sections] explicit generated sections
 */
export function createDraftChart({
  events: sourceEvents = [],
  edits: sourceEdits = [],
  sampleRate = 44100,
  sampleCount = Number.MAX_SAFE_INTEGER,
  reviewStatus: sourceReviewStatus = "unreviewed",
  lowScoreThreshold = DEFAULT_LOW_SCORE,
  clusterSeconds = DEFAULT_CLUSTER_SECONDS,
  sectionSeconds = DEFAULT_SECTION_SECONDS,
  mergeSeconds = DEFAULT_MERGE_SECONDS,
  sections: sourceSections = null,
} = {}) {
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) throw new RangeError("sampleRate must be positive");
  if (!Number.isInteger(sampleCount) || sampleCount < 0) throw new RangeError("sampleCount must be a non-negative integer");

  let events = [];
  let edits = [];
  const generatedIds = new Set();
  const ids = new Set();
  for (const source of sourceEvents) {
    const event = copyEvent(source);
    if (ids.has(event.id)) throw new Error(`duplicate event id ${JSON.stringify(event.id)}`);
    ids.add(event.id);
    generatedIds.add(event.id);
    events.push(event);
    if (source.editOverride) {
      // Keep the base event clean; the override becomes an explicit edit.
      if (!sourceEdits.some((edit) => edit.eventId === event.id)) {
        sourceEdits = [...sourceEdits, { eventId: event.id, ...copyOverride(source.editOverride) }];
      }
    }
  }
  const editIds = new Set();
  for (const edit of sourceEdits) {
    if (!edit || typeof edit !== "object" || typeof edit.eventId !== "string") {
      throw new TypeError("every edit needs an eventId");
    }
    if (editIds.has(edit.eventId)) throw new Error(`duplicate edit for event ${JSON.stringify(edit.eventId)}`);
    editIds.add(edit.eventId);
    edits.push(copyEdit(edit));
  }

  let sections = sourceSections
    ? sourceSections.map((section, index) => ({
        id: section.id ?? `section-${index}`,
        startSample: requireInteger(section.startSample, "section.startSample"),
        endSample: requireInteger(section.endSample, "section.endSample", {
          min: section.startSample + 1,
        }),
        count: section.count ?? 0,
        status: "unreviewed",
        generated: true,
      }))
    : defaultSections(events, sampleRate, sectionSeconds);
  let reviewStatus = "unreviewed";
  let detectionFailed = null;
  let solo = null;
  const muted = new Set();
  const undoStack = [];
  let userCounter = 0;

  const clusterSamples = Math.max(1, Math.round(clusterSeconds * sampleRate));
  const mergeSamples = Math.max(clusterSamples, Math.round(mergeSeconds * sampleRate));
  const threshold = lowScoreThreshold;

  function editMap() {
    return new Map(edits.map((edit) => [edit.eventId, edit]));
  }

  function effectiveList({ includeDeleted = false } = {}) {
    const byId = editMap();
    return events
      .map((event) => {
        const value = effectiveEvent(event, byId.get(event.id));
        value.time = value.sample / sampleRate;
        return value;
      })
      .filter((event) => includeDeleted || !event.deleted)
      .sort(sortBySample);
  }

  function effectiveIdentities({ excludeId = null } = {}) {
    const seen = new Set();
    for (const event of effectiveList()) {
      if (event.id === excludeId) continue;
      seen.add(identity(event));
    }
    return seen;
  }

  function snapshot() {
    undoStack.push({
      events: events.map(copyEvent),
      edits: edits.map(copyEdit),
      sections: sections.map((section) => ({ ...section })),
    });
    if (undoStack.length > MAX_UNDO) undoStack.shift();
  }

  function invalidateReview(samples = []) {
    reviewStatus = "unreviewed";
    if (samples.length === 0) return;
    for (const section of sections) {
      if (samples.some((sample) => sample >= section.startSample && sample < section.endSample)) {
        section.status = "unreviewed";
      }
    }
  }

  function upsertEdit(eventId, patch) {
    const index = edits.findIndex((edit) => edit.eventId === eventId);
    if (index < 0) edits.push({ eventId, ...patch });
    else edits[index] = { ...edits[index], ...patch };
  }

  function generatedEvent(id) {
    const event = events.find((candidate) => candidate.id === id);
    if (!event) throw new Error(`unknown event ${JSON.stringify(id)}`);
    return event;
  }

  function isAudible(instrument) {
    if (muted.has(instrument)) return false;
    if (solo !== null && solo !== instrument) return false;
    return true;
  }

  function isLowScore(event) {
    return event.score !== null && event.score !== undefined && event.score < threshold;
  }

  function chartAvailable() {
    return !detectionFailed && effectiveList().length > 0;
  }

  function allSectionsReviewed() {
    return sections.every((section) => section.status === "reviewed");
  }

  function scoringEnabled() {
    return chartAvailable() && reviewStatus === "approved" && allSectionsReviewed();
  }

  function scoringReason() {
    if (detectionFailed) return `Detection failed (${detectionFailed}); no chart can be scored.`;
    if (effectiveList().length === 0) return "No chart events to score.";
    if (reviewStatus !== "approved") return "Chart is unreviewed; explicit approval is required.";
    if (!allSectionsReviewed()) return "Generated chart sections are still unreviewed.";
    return "Chart is approved for scoring.";
  }

  return {
    sampleRate,
    sampleCount,

    // --- reads -------------------------------------------------------------
    /** All effective events, including deleted ones, with their overrides. */
    events({ includeDeleted = false } = {}) {
      return effectiveList({ includeDeleted }).map((event) =>
        viewEvent({ ...event, uncertain: isLowScore(event) }, generatedIds),
      );
    },
    /** The original generated event records exactly as imported. */
    originalEvents() {
      return events.filter((event) => generatedIds.has(event.id)).map(copyEvent);
    },
    /** Explicit overrides only (never folded into events.json). */
    editOverrides() {
      return edits.map(copyEdit);
    },
    get reviewStatus() {
      return reviewStatus;
    },
    get sourceReviewStatus() {
      return sourceReviewStatus;
    },
    get scoringEnabled() {
      return scoringEnabled();
    },
    get scoringReason() {
      return scoringReason();
    },
    get canUndo() {
      return undoStack.length > 0;
    },
    get soloLane() {
      return solo;
    },
    mutedLanes() {
      return LANE_ORDER.filter((instrument) => muted.has(instrument));
    },

    /**
     * Broad hit lanes. Every lane carries a text label and a symbol as well as
     * a colour token, and its audible state comes from solo/mute.
     */
    lanes() {
      const active = effectiveList();
      return LANE_ORDER.map((instrument) => {
        const laneEvents = active.filter((event) => event.instrument === instrument);
        const meta = LANE_META[instrument];
        return {
          instrument,
          label: meta.label,
          symbol: meta.symbol,
          color: meta.color,
          soloed: solo === instrument,
          muted: muted.has(instrument),
          audible: isAudible(instrument),
          eventCount: laneEvents.length,
          uncertainCount: laneEvents.filter(isLowScore).length,
          events: laneEvents.map((event) =>
            viewEvent({ ...event, uncertain: isLowScore(event) }, generatedIds),
          ),
        };
      });
    },

    /**
     * Marked regions with a textual reason. Low detector score and ambiguous
     * close spacing are never presented as calibrated confidence.
     */
    uncertainRegions() {
      const regions = [];
      for (const instrument of LANE_ORDER) {
        const lane = effectiveList().filter((event) => event.instrument === instrument);
        let current = null;
        for (let index = 0; index < lane.length; index++) {
          const event = lane[index];
          const reasons = new Set();
          if (isLowScore(event)) reasons.add("low-detector-score");
          const previous = lane[index - 1];
          const next = lane[index + 1];
          if (
            (previous && event.sample - previous.sample < clusterSamples) ||
            (next && next.sample - event.sample < clusterSamples)
          ) {
            reasons.add("close-spacing");
          }
          if (reasons.size === 0) {
            current = null;
            continue;
          }
          if (current && event.sample - current.endSample <= mergeSamples) {
            current.endSample = event.sample;
            current.count += 1;
            current.ids.push(event.id);
            for (const reason of reasons) current.reasons.add(reason);
          } else {
            current = {
              instrument,
              startSample: event.sample,
              endSample: event.sample,
              count: 1,
              ids: [event.id],
              reasons,
            };
            regions.push(current);
          }
        }
      }
      return regions.map((region) => {
        const reasons = [...region.reasons];
        const reasonText = reasons
          .map((reason) =>
            reason === "low-detector-score"
              ? `detector score below ${threshold.toFixed(2)} (not calibrated confidence)`
              : `hits closer than ${(clusterSamples / sampleRate * 1000).toFixed(0)} ms`,
          )
          .join("; ");
        const meta = LANE_META[region.instrument];
        return {
          instrument: region.instrument,
          label: meta.label,
          symbol: `${meta.symbol}?`,
          color: meta.color,
          startSample: region.startSample,
          endSample: region.endSample,
          startTime: region.startSample / sampleRate,
          endTime: region.endSample / sampleRate,
          count: region.count,
          ids: [...region.ids],
          reasons,
          text: `${meta.label}: ${region.count} hit(s) at ${(region.startSample / sampleRate).toFixed(2)}–${(region.endSample / sampleRate).toFixed(2)} s; ${reasonText}`,
        };
      });
    },

    /** Generated sections, each with its own unreviewed/reviewed status. */
    reviewSections() {
      return sections.map((section) => ({
        ...section,
        startTime: section.startSample / sampleRate,
        endTime: section.endSample / sampleRate,
      }));
    },

    /** Mark one generated section reviewed. This never approves the chart. */
    markSectionReviewed(id) {
      const section = sections.find((candidate) => candidate.id === id);
      if (!section) throw new Error(`unknown section ${JSON.stringify(id)}`);
      section.status = "reviewed";
      return { ...section };
    },

    /**
     * Explicit approval. Refused while any generated section is unreviewed or
     * the chart is unavailable (for example after failed detection).
     */
    approveChart() {
      if (!chartAvailable() || !allSectionsReviewed()) return false;
      reviewStatus = "approved";
      return true;
    },

    /** A failed detection can never leave a chart scoreable. */
    setDetectionFailed(message = "detection failed") {
      detectionFailed = String(message);
      reviewStatus = "unreviewed";
      return detectionFailed;
    },
    get detectionFailed() {
      return detectionFailed;
    },

    // --- solo / mute -------------------------------------------------------
    soloLane(instrument) {
      requireInstrument(instrument);
      solo = solo === instrument ? null : instrument;
      return solo;
    },
    muteLane(instrument) {
      requireInstrument(instrument);
      if (muted.has(instrument)) muted.delete(instrument);
      else muted.add(instrument);
      return muted.has(instrument);
    },
    isAudible,

    /** Effective non-deleted events that solo/mute currently lets through. */
    audibleEvents() {
      return effectiveList()
        .filter((event) => isAudible(event.instrument))
        .map((event) => ({ ...event, time: event.sample / sampleRate }));
    },

    // --- edits -------------------------------------------------------------
    /**
     * Add a hit. Existing simultaneous hits in other families are preserved;
     * an identical effective hit is refused instead of being silently merged.
     */
    addHit({
      instrument,
      sample,
      articulation = "generic",
      score = null,
      velocity = 100,
      velocitySource = "user",
      id = null,
    }) {
      requireInstrument(instrument);
      requireArticulation(instrument, articulation);
      requireInteger(sample, "sample", { min: 0, max: Math.max(0, sampleCount - 1) });
      if (score !== null && !(Number.isFinite(score) && score >= 0 && score <= 1)) {
        throw new RangeError("score must be null or a number in 0..1");
      }
      const candidateIdentity = `${sample}:${instrument}:${articulation}`;
      if (effectiveIdentities().has(candidateIdentity)) {
        throw new Error(`a hit already exists at ${candidateIdentity}`);
      }
      let eventId = id;
      if (eventId === null) {
        do {
          eventId = `user-${++userCounter}`;
        } while (ids.has(eventId));
      } else if (ids.has(eventId)) {
        throw new Error(`event id ${JSON.stringify(eventId)} already exists`);
      }
      snapshot();
      ids.add(eventId);
      events.push({
        id: eventId,
        sample,
        instrument,
        articulation,
        score: score ?? null,
        velocity: requireInteger(velocity, "velocity", { min: 1, max: 127 }),
        velocitySource,
      });
      invalidateReview([sample]);
      return eventId;
    },

    /** Move one hit in time, keeping every other field and the same event id. */
    moveHit(id, sample) {
      generatedEvent(id);
      requireInteger(sample, "sample", { min: 0, max: Math.max(0, sampleCount - 1) });
      const current = effectiveList({ includeDeleted: true }).find((event) => event.id === id);
      if (!current || current.deleted) throw new Error(`event ${JSON.stringify(id)} is deleted`);
      const candidate = `${sample}:${current.instrument}:${current.articulation}`;
      if (effectiveIdentities({ excludeId: id }).has(candidate)) {
        throw new Error(`moving ${id} would create a duplicate ${candidate}`);
      }
      snapshot();
      upsertEdit(id, { sample });
      invalidateReview([current.sample, sample]);
      return id;
    },

    /** Delete one hit as an explicit override; the generated event is kept. */
    deleteHit(id) {
      generatedEvent(id);
      const current = effectiveList({ includeDeleted: true }).find((event) => event.id === id);
      if (!current || current.deleted) throw new Error(`event ${JSON.stringify(id)} is already deleted`);
      snapshot();
      upsertEdit(id, { deleted: true });
      invalidateReview([current.sample]);
      return id;
    },

    /** Reassign family/articulation, for example generic cymbal to ride. */
    reassignHit(id, instrument, articulation = "generic") {
      generatedEvent(id);
      requireInstrument(instrument);
      requireArticulation(instrument, articulation);
      const current = effectiveList({ includeDeleted: true }).find((event) => event.id === id);
      if (!current || current.deleted) throw new Error(`event ${JSON.stringify(id)} is deleted`);
      const candidate = `${current.sample}:${instrument}:${articulation}`;
      if (effectiveIdentities({ excludeId: id }).has(candidate)) {
        throw new Error(`reassigning ${id} would create a duplicate ${candidate}`);
      }
      snapshot();
      upsertEdit(id, { instrument, articulation });
      invalidateReview([current.sample]);
      return id;
    },

    /** Restore the previous edit state. An undo never re-enables scoring. */
    undo() {
      const previous = undoStack.pop();
      if (!previous) return false;
      events = previous.events.map(copyEvent);
      edits = previous.edits.map(copyEdit);
      sections = previous.sections.map((section) => ({ ...section }));
      ids.clear();
      for (const event of events) ids.add(event.id);
      reviewStatus = "unreviewed";
      for (const section of sections) section.status = "unreviewed";
      return true;
    },

    // --- package round-trip ------------------------------------------------
    /**
     * Documents for writeSongPackage: generated events stay in events.json and
     * every change stays in edits.json. The review status is written to the
     * manifest only after an explicit approval.
     */
    toPackageDocuments() {
      return {
        events: events.map(copyEvent),
        edits: edits.length ? edits.map(copyEdit) : null,
        manifest: { reviewStatus },
      };
    },

    /** Replace the draft from a reopened package (review always restarts). */
    loadChart({ events: nextEvents = [], edits: nextEdits = [], reviewStatus: status = "unreviewed" } = {}) {
      const next = createDraftChart({
        events: nextEvents,
        edits: nextEdits,
        sampleRate,
        sampleCount,
        reviewStatus: status,
        lowScoreThreshold: threshold,
        clusterSeconds,
        sectionSeconds,
        mergeSeconds,
      });
      // `originalEvents` is every stored base event (generated and added);
      // overrides, including moves/deletes, stay in the edits list.
      events = next.originalEvents();
      edits = next.editOverrides();
      sections = next.reviewSections().map((section) => ({
        id: section.id,
        startSample: section.startSample,
        endSample: section.endSample,
        count: section.count,
        status: "unreviewed",
        generated: true,
      }));
      sourceReviewStatus = status;
      reviewStatus = "unreviewed";
      detectionFailed = null;
      undoStack.length = 0;
      ids.clear();
      for (const event of events) ids.add(event.id);
      return this;
    },
  };
}

/**
 * Convert picked ADTOF onsets into editable chart events.
 *
 * Onsets keep their product instrument (generic cymbal and tom stay distinct);
 * simultaneous hits in different families are all kept, while an exact
 * duplicate identity is collapsed to its highest detector score. `score` is
 * copied from the raw activation and is only ever labelled a detector score.
 *
 * @param {Array<{time:number,instrument:string,activation?:number,velocity?:number}>} onsets
 * @param {{sampleRate?:number, idPrefix?:string}} [options]
 */
export function eventsFromOnsets(
  onsets = [],
  { sampleRate = 44100, idPrefix = "adtof", sampleCount = Infinity } = {},
) {
  const maxSample = Number.isFinite(sampleCount) ? Math.max(0, sampleCount - 1) : Infinity;
  const byIdentity = new Map();
  for (const onset of onsets) {
    if (!onset || !Number.isFinite(onset.time) || onset.time < 0) continue;
    const instrument = onset.instrument;
    if (!INSTRUMENT_FAMILIES.includes(instrument)) continue;
    const sample = Math.min(Math.round(onset.time * sampleRate), maxSample);
    const key = `${sample}:${instrument}:generic`;
    const score = Number.isFinite(onset.activation) ? onset.activation : null;
    const previous = byIdentity.get(key);
    if (previous && (previous.score ?? -1) >= (score ?? -1)) continue;
    byIdentity.set(key, {
      sample,
      instrument,
      articulation: "generic",
      score,
      velocity: Number.isInteger(onset.velocity) && onset.velocity >= 1 && onset.velocity <= 127
        ? onset.velocity
        : 100,
      velocitySource: "detector",
    });
  }
  return [...byIdentity.values()]
    .sort(
      (a, b) =>
        a.sample - b.sample ||
        LANE_ORDER.indexOf(a.instrument) - LANE_ORDER.indexOf(b.instrument),
    )
    .map((value, index) => ({ id: `${idPrefix}-${index}`, ...value }));
}

/**
 * One-clock event auditioner.
 *
 * Position is always derived from the injected monotonic clock, never
 * accumulated. `poll` returns every event in the half-open window since the
 * previous poll, so simultaneous hits on different lanes arrive together and
 * solo/mute is applied at read time.
 *
 * @param {object} options
 * @param {ReturnType<typeof createDraftChart>} options.chart
 * @param {() => number} options.now monotonic seconds
 * @param {boolean} [options.loop=false]
 */
export function createChartAuditioner({
  chart,
  now,
  loop = false,
  startSample = 0,
  endSample = chart?.sampleCount,
} = {}) {
  if (!chart) throw new TypeError("a draft chart is required");
  if (typeof now !== "function") throw new TypeError("now must be a function");
  const sampleRate = chart.sampleRate;
  const windowStart = Math.max(0, Math.floor(Number.isFinite(startSample) ? startSample : 0));
  const windowEnd = Math.max(
    windowStart,
    Math.floor(Number.isFinite(endSample) ? endSample : chart.sampleCount),
  );
  const durationSamples = windowEnd - windowStart;
  let playing = false;
  let anchorSample = windowStart;
  let anchorTime = 0;
  let lastPollSample = windowStart - 1;
  let looping = Boolean(loop);

  const wrap = (sample) => {
    if (durationSamples <= 0) return windowStart;
    if (!looping) return Math.min(Math.max(windowStart, sample), windowEnd);
    const offset = (((sample - windowStart) % durationSamples) + durationSamples) % durationSamples;
    return windowStart + offset;
  };

  const positionSample = () => {
    if (!playing) return wrap(anchorSample);
    return wrap(anchorSample + (now() - anchorTime) * sampleRate);
  };

  const inWindow = (event) => event.sample >= windowStart && event.sample < windowEnd;

  return {
    get playing() {
      return playing;
    },
    get loop() {
      return looping;
    },
    get startSample() {
      return windowStart;
    },
    get endSample() {
      return windowEnd;
    },
    setLoop(enabled) {
      looping = Boolean(enabled);
      return looping;
    },
    play() {
      if (playing) return false;
      anchorTime = now();
      playing = true;
      lastPollSample = Math.floor(positionSample()) - 1;
      return true;
    },
    pause() {
      if (!playing) return false;
      anchorSample = positionSample();
      playing = false;
      return true;
    },
    seekSample(sample) {
      anchorSample = wrap(requireInteger(Math.round(sample), "sample", { min: 0 }));
      anchorTime = now();
      lastPollSample = Math.floor(anchorSample) - 1;
      return anchorSample;
    },
    positionSample,
    positionSeconds() {
      return positionSample() / sampleRate;
    },
    /** Events due since the last poll, on the single clock. */
    poll() {
      const position = Math.floor(positionSample());
      if (!playing) {
        return { positionSample: position, positionSeconds: position / sampleRate, events: [] };
      }
      const events = chart.audibleEvents().filter(inWindow);
      let due;
      if (position >= lastPollSample) {
        due = events.filter((event) => event.sample > lastPollSample && event.sample <= position);
      } else {
        // Loop wrapped between polls: the tail and the head both belong to this poll.
        due = events.filter((event) => event.sample > lastPollSample || event.sample <= position);
      }
      lastPollSample = position;
      return {
        positionSample: position,
        positionSeconds: position / sampleRate,
        events: due,
      };
    },
  };
}
