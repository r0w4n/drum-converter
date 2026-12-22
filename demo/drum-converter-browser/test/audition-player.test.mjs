// Audition player scheduling with a fake Web Audio graph: all three sources
// share one clock and offset, rapid level switches only move gain nodes, seek
// reschedules together, loop toggling is live, and cancellation stops sources.

import assert from "node:assert/strict";
import test from "node:test";

import { createAuditionPlayer } from "../src/audition-player.js";

class FakeParam {
  constructor() {
    this.value = 1;
    this.events = [];
  }
  cancelScheduledValues(time) {
    this.events.push(["cancel", time]);
  }
  linearRampToValueAtTime(value, time) {
    this.value = value;
    this.events.push([value, time]);
  }
}

class FakeNode {
  constructor(kind) {
    this.kind = kind;
    this.connected = [];
    this.disconnected = false;
  }
  connect(node) {
    this.connected.push(node);
  }
  disconnect() {
    this.disconnected = true;
  }
}

class FakeGain extends FakeNode {
  constructor() {
    super("gain");
    this.gain = new FakeParam();
  }
}

class FakeSource extends FakeNode {
  constructor() {
    super("source");
    this.buffer = null;
    this.loop = false;
    this.loopStart = 0;
    this.loopEnd = 0;
    this.started = null;
    this.stopped = 0;
    this.onended = null;
  }
  start(when, offset) {
    this.started = { when, offset };
  }
  stop() {
    this.stopped += 1;
  }
}

class FakeBuffer {
  constructor(channels, length, sampleRate) {
    this.channels = Array.from({ length: channels }, () => new Float32Array(length));
    this.length = length;
    this.sampleRate = sampleRate;
    this.duration = length / sampleRate;
  }
  copyToChannel(data, channel) {
    this.channels[channel].set(data);
  }
}

class FakeContext {
  constructor() {
    this.currentTime = 0;
    this.destination = new FakeNode("destination");
    this.sources = [];
    this.gains = [];
    this.resumed = 0;
  }
  createBuffer(channels, length, sampleRate) {
    return new FakeBuffer(channels, length, sampleRate);
  }
  createGain() {
    const gain = new FakeGain();
    this.gains.push(gain);
    return gain;
  }
  createBufferSource() {
    const source = new FakeSource();
    this.sources.push(source);
    return source;
  }
  resume() {
    this.resumed += 1;
  }
}

function stereoData(length = 100) {
  const backing = new Float32Array(length * 2);
  const drums = new Float32Array(length * 2);
  const original = new Float32Array(length * 2);
  for (let i = 0; i < length; i++) {
    backing[i] = 0.2;
    backing[length + i] = -0.2;
    drums[i] = 0.1;
    drums[length + i] = 0.05;
    original[i] = 0.3;
    original[length + i] = -0.15;
  }
  return { backing, drums, original, channels: 2, nSamples: length, sampleRate: 100 };
}

test("play schedules original, backing and drums together on one clock", () => {
  const context = new FakeContext();
  const player = createAuditionPlayer({ context, sampleRate: 100 });
  player.load(stereoData());

  assert.equal(player.ready, true);
  assert.equal(player.duration, 1);
  assert.equal(player.play(), true);
  assert.equal(context.resumed, 1);
  assert.equal(context.sources.length, 3);
  const offsets = context.sources.map((source) => source.started.offset);
  const whens = context.sources.map((source) => source.started.when);
  assert.deepEqual(offsets, [0, 0, 0]);
  assert.deepEqual(whens, [0, 0, 0]);
  assert.ok(context.sources.every((source) => source.loop === true));

  context.currentTime = 0.5;
  assert.equal(player.position(), 0.5);
});

test("rapid drum-level switches only move gain nodes, never reschedule", () => {
  const context = new FakeContext();
  const player = createAuditionPlayer({ context, sampleRate: 100 });
  player.load(stereoData());
  player.play();
  const scheduled = context.sources.length;
  for (let i = 0; i <= 50; i++) player.setDrumLevel(i / 50);

  assert.equal(player.level, 1);
  assert.equal(context.sources.length, scheduled, "level changes must not restart sources");
  // The drums gain is the matched, protected gain at 100 %.
  const drumsGain = context.gains.at(-1).gain.value;
  const backingGain = context.gains.at(-2).gain.value;
  assert.ok(drumsGain > 0);
  assert.ok(Math.abs(drumsGain - backingGain) < 1e-9);

  player.setDrumLevel(0);
  assert.equal(context.gains.at(-1).gain.value, 0);
  assert.equal(context.gains.at(-2).gain.value, backingGain);
});

test("original-level playback bypasses matched audition gain", () => {
  const context = new FakeContext();
  const player = createAuditionPlayer({ context, sampleRate: 100 });
  player.load(stereoData());
  player.play();
  player.setMode("original");
  // Gains: original, backing, drums.
  assert.ok(context.gains.at(-3).gain.value > 0);
  assert.equal(context.gains.at(-2).gain.value, 0);
  assert.equal(context.gains.at(-1).gain.value, 0);
  player.setMode("matched");
  assert.equal(context.gains.at(-3).gain.value, 0);
  assert.ok(context.gains.at(-2).gain.value > 0);
});

test("seek reschedules all sources at the same offset and stops the old ones", () => {
  const context = new FakeContext();
  const player = createAuditionPlayer({ context, sampleRate: 100 });
  player.load(stereoData());
  player.play();
  const first = context.sources.slice(0, 3);
  context.currentTime = 0.25;
  player.seek(0.4);

  assert.ok(first.every((source) => source.stopped === 1));
  const second = context.sources.slice(3);
  assert.equal(second.length, 3);
  for (const source of second) {
    assert.ok(Math.abs(source.started.offset - 0.4) < 1e-9);
    assert.ok(Math.abs(source.started.when - 0.25) < 1e-9);
  }
});

test("loop toggling is live and cancellation stops every source", () => {
  const context = new FakeContext();
  const player = createAuditionPlayer({ context, sampleRate: 100 });
  player.load(stereoData());
  player.play();
  assert.equal(player.setLoop(false), false);
  assert.ok(context.sources.every((source) => source.loop === false));
  assert.equal(player.setLoop(true), true);
  assert.ok(context.sources.every((source) => source.loop === true));

  player.stop();
  assert.ok(context.sources.every((source) => source.stopped === 1));
  assert.equal(player.playing, false);
});
