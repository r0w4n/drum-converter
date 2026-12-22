// Worker buffer lifetime: session release, streaming export and the
// deterministic allocation ledger (including a deliberately leaking control).

import assert from "node:assert/strict";
import test from "node:test";

import {
  createBufferLedger,
  encodeDrumlessWav,
  releaseSession,
} from "../src/pipeline-memory.js";

test("releaseSession ends a session once and tolerates older runtimes", async () => {
  let releases = 0;
  const session = {
    async release() {
      releases += 1;
    },
  };
  assert.equal(await releaseSession(session), true);
  assert.equal(releases, 1);

  assert.equal(await releaseSession(null), false);
  assert.equal(await releaseSession({}), false);
  assert.equal(await releaseSession({ release: "not a function" }), false);
});

test("a failing release is contained so a completed job is not lost", async () => {
  const errors = [];
  const original = console.error;
  console.error = (...args) => errors.push(args);
  try {
    const released = await releaseSession({
      release() {
        throw new Error("wasm already gone");
      },
    });
    assert.equal(released, false);
  } finally {
    console.error = original;
  }
  assert.deepEqual(errors, []);
});

test("an unmeasured buffer is reported as unknown, never as zero", () => {
  const ledger = createBufferLedger();
  // Nothing has been measured yet: the peak is unknown, not a measured 0.
  assert.equal(ledger.snapshot().peakBytes, null);

  const known = ledger.acquire("mixture", 100);
  assert.equal(ledger.snapshot().peakBytes, 100);

  const unknown = ledger.acquire("opaque-wasm-buffer", null);
  const partial = ledger.snapshot();
  assert.equal(partial.peakBytes, null, "the peak is unknown while a buffer has no size");
  assert.equal(partial.liveBytes, null);
  assert.equal(partial.totalAcquiredBytes, null);
  assert.equal(partial.complete, false);
  assert.equal(partial.unmeasuredAcquisitions, 1);
  assert.equal(partial.measuredPeakBytes, 100, "the measured lower bound stays separate");

  ledger.release(unknown);
  const afterRelease = ledger.snapshot();
  assert.equal(afterRelease.liveBytes, 100, "the measured buffers are still attributed");
  assert.equal(afterRelease.peakBytes, null, "history cannot become measured again");
  ledger.release(known);
  assert.equal(ledger.snapshot().peakBytes, null);

  assert.throws(() => ledger.acquire("negative", -1), RangeError);
});

test("the ledger tracks live buffers, a peak and released totals", () => {
  const ledger = createBufferLedger();
  const a = ledger.acquire("mixture", 100);
  assert.equal(ledger.snapshot().peakBytes, 100);
  const b = ledger.acquire("drums", 60);
  assert.equal(ledger.snapshot().peakBytes, 160);
  assert.equal(ledger.release(a), true);
  assert.equal(ledger.release(a), false, "double release is a no-op");
  assert.equal(ledger.bytesNow(), 60);
  const snapshot = ledger.snapshot();
  assert.equal(snapshot.liveCount, 1);
  assert.equal(snapshot.totalAcquiredBytes, 160);
  assert.equal(snapshot.totalReleasedBytes, 100);
  assert.equal(snapshot.peakBytes, 160);
  ledger.releaseAll();
  assert.equal(ledger.snapshot().liveBytes, 0);
  assert.equal(ledger.snapshot().peakBytes, 160, "the peak survives releases");
});

test("a leaking control is detected while the streaming export is bounded", () => {
  const nSamples = 4096;
  const channels = 2;
  const mixture = new Float64Array(channels * nSamples);
  const drums = new Float64Array(channels * nSamples);

  const good = createBufferLedger();
  good.acquire("mixture", mixture.byteLength);
  good.acquire("drums", drums.byteLength);
  const wavId = [];
  const wav = encodeDrumlessWav({
    mixture,
    drums,
    channels,
    nSamples,
    sampleRate: 44100,
    blockFrames: 128,
    onAllocate: (entry) => wavId.push(good.acquire(entry.label, entry.bytes)),
  });
  const bounded = good.snapshot();
  assert.equal(wavId.length, 1, "one output allocation regardless of block count");
  assert.equal(bounded.totalAcquiredBytes, mixture.byteLength + drums.byteLength + wav.byteLength);
  assert.equal(bounded.liveBytes, bounded.peakBytes);

  // Control: the same duration retained one block at a time (the shape of a
  // per-chunk leak). The ledger must show linear growth, not a plateau.
  const leaking = createBufferLedger();
  const blocks = Math.ceil(nSamples / 128);
  const blockBytes = 128 * channels * 2;
  for (let block = 0; block < blocks; block++) leaking.acquire("block", blockBytes);
  const leak = leaking.snapshot();
  assert.equal(leak.liveCount, blocks);
  assert.equal(leak.liveBytes, blocks * blockBytes);
  assert.ok(leak.liveBytes > 8 * blockBytes, "the leak grows with block count");
  assert.equal(
    leak.totalAcquiredBytes,
    leak.liveBytes,
    "nothing is released in the leaking control",
  );

  // The real path's accounting is independent of the block size.
  const other = createBufferLedger();
  encodeDrumlessWav({
    mixture,
    drums,
    channels,
    nSamples,
    sampleRate: 44100,
    blockFrames: 1024,
    onAllocate: (entry) => other.acquire(entry.label, entry.bytes),
  });
  assert.equal(other.snapshot().totalAcquiredBytes, wav.byteLength);

  leaking.releaseAll();
  assert.equal(leaking.snapshot().liveBytes, 0);
});
