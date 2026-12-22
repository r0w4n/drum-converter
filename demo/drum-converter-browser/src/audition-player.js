// Web Audio playback for the audition view.
//
// One AudioContext clock drives three persistent sources (original, backing,
// drums) for an excerpt. Play/pause/seek reschedule all three together at the
// same offset, and drum-level or A/B changes only move gain nodes, so rapid
// switches cannot introduce an offset between the sources.
//
// The context and nodes are injected, so the scheduling and cancellation
// behaviour is testable with a small fake in Node.

import {
  createAuditionTransport,
  matchedAuditionGain,
  peak,
  protectPeak,
} from "./audition.js";

const LOOKAHEAD = 0;

function channelMajorToBuffer(context, data, channels, nSamples, sampleRate) {
  const buffer = context.createBuffer(channels, nSamples, sampleRate);
  for (let channel = 0; channel < channels; channel++) {
    buffer.copyToChannel(
      data.subarray(channel * nSamples, (channel + 1) * nSamples),
      channel,
    );
  }
  return buffer;
}

function ramp(param, value, now) {
  if (typeof param.cancelScheduledValues === "function") param.cancelScheduledValues(now);
  if (typeof param.linearRampToValueAtTime === "function") {
    param.linearRampToValueAtTime(value, now + 0.01);
  } else {
    param.value = value;
  }
}

/**
 * @param {object} options
 * @param {AudioContext} options.context
 * @param {AudioNode} [options.destination]
 * @param {{backing:Float32Array,drums:Float32Array,original:Float32Array}} [options.data]
 * @param {number} [options.channels=2]
 * @param {number} [options.nSamples]
 * @param {number} [options.sampleRate=44100]
 */
export function createAuditionPlayer({
  context,
  destination = context?.destination,
  data = null,
  channels = 2,
  nSamples,
  sampleRate = 44100,
  ceiling = 0.98,
} = {}) {
  if (!context) throw new TypeError("an AudioContext-like object is required");

  let loaded = null;
  let transport = null;
  let sources = [];
  let gains = null;
  let generation = 0;
  let level = 1;
  let mode = "matched";
  let matchedGain = 1;

  const setParam = (param, value) => ramp(param, value, context.currentTime);

  function applyGains() {
    if (!gains) return;
    const originalMode = mode === "original";
    const protection = originalMode ? loaded.originalProtection : loaded.matchedProtection;
    setParam(gains.original.gain, originalMode ? protection : 0);
    setParam(gains.backing.gain, originalMode ? 0 : protection * matchedGain);
    setParam(gains.drums.gain, originalMode ? 0 : protection * matchedGain * level);
  }

  function stopSources() {
    generation += 1;
    for (const source of sources) {
      try {
        source.onended = null;
        source.stop();
      } catch {
        // A source that already ended throws; ignore it.
      }
      try {
        source.disconnect();
      } catch {}
    }
    sources = [];
    if (gains) {
      for (const gain of Object.values(gains)) {
        try {
          gain.disconnect();
        } catch {}
      }
      gains = null;
    }
  }

  function schedule(position) {
    stopSources();
    if (!loaded) return;
    const token = generation;
    const when = context.currentTime + LOOKAHEAD;
    gains = {
      original: context.createGain(),
      backing: context.createGain(),
      drums: context.createGain(),
    };
    for (const gain of Object.values(gains)) gain.connect(destination);

    const entries = [
      ["original", loaded.original],
      ["backing", loaded.backing],
      ["drums", loaded.drums],
    ];
    for (const [name, buffer] of entries) {
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.loop = transport.loop;
      source.loopStart = 0;
      source.loopEnd = buffer.duration;
      source.connect(gains[name]);
      source.onended = () => {
        if (token === generation && !transport.loop) transport.pause();
      };
      source.start(when, Math.min(position, Math.max(0, buffer.duration - 1e-6)));
      sources.push(source);
    }
    applyGains();
  }

  function load(next = {}) {
    if (!next.backing || !next.drums || !next.original) {
      throw new TypeError("backing, drums and original samples are required");
    }
    stopSources();
    const length = next.backing.length;
    const channelCount = next.channels ?? channels;
    const samples = next.nSamples ?? (length / channelCount);
    if (!Number.isInteger(samples) || samples <= 0) throw new RangeError("invalid excerpt length");
    const rate = next.sampleRate ?? sampleRate;
    const backing = channelMajorToBuffer(context, next.backing, channelCount, samples, rate);
    const drums = channelMajorToBuffer(context, next.drums, channelCount, samples, rate);
    const original = channelMajorToBuffer(context, next.original, channelCount, samples, rate);

    const matching = matchedAuditionGain({ backing: next.backing, drums: next.drums, ceiling });
    matchedGain = matching.gain;
    const worstMatchedPeak = matchedGain * (peak(next.backing) + peak(next.drums));
    const matchedProtection = worstMatchedPeak > ceiling ? ceiling / worstMatchedPeak : 1;
    const originalPeak = protectPeak(next.original, ceiling);
    loaded = {
      backing,
      drums,
      original,
      matchedProtection,
      originalProtection: originalPeak.appliedGain,
      matching,
    };
    level = 1;
    transport = createAuditionTransport({
      now: () => context.currentTime,
      duration: samples / rate,
      loop: true,
      drumLevel: level,
    });
    return loaded.matching;
  }

  return {
    load,
    get ready() {
      return Boolean(loaded);
    },
    get duration() {
      return transport?.duration ?? 0;
    },
    get playing() {
      return Boolean(transport?.playing);
    },
    get level() {
      return level;
    },
    get mode() {
      return mode;
    },
    get matchedGain() {
      return matchedGain;
    },
    position() {
      return transport?.position() ?? 0;
    },
    play() {
      if (!loaded || !transport) return false;
      context.resume?.();
      const started = transport.play();
      if (started) schedule(transport.position());
      return started;
    },
    pause() {
      if (!transport) return false;
      const paused = transport.pause();
      if (paused) stopSources();
      return paused;
    },
    toggle() {
      return this.playing ? this.pause() : this.play();
    },
    seek(seconds) {
      if (!transport) return false;
      transport.seek(seconds);
      if (transport.playing) schedule(transport.position());
      return true;
    },
    setDrumLevel(value) {
      level = transport ? transport.setDrumLevel(value) : value;
      applyGains();
      return level;
    },
    setMode(next) {
      mode = next === "original" ? "original" : "matched";
      applyGains();
      return mode;
    },
    setLoop(enabled) {
      if (!transport) return false;
      const looping = transport.setLoop(enabled);
      for (const source of sources) source.loop = looping;
      return looping;
    },
    /** Cancellation: stop every scheduled source immediately. */
    stop() {
      transport?.pause();
      stopSources();
    },
  };
}
