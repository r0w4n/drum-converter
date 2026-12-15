// Retained-memory check for chunked overlap-add.
//
// processChunked must fold each chunk into the output accumulator and release
// it. A WeakRef/FinalizationRegistry-style check needs a forced GC, so this test
// runs a small script in a child Node process started with --expose-gc: it
// processes many large chunks and then asserts that almost all of them are
// collectable and that the heap does not hold the whole chunks array.

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";

const chunkingUrl = new URL("../src/chunking.js", import.meta.url).href;

const script = `
import { processChunked } from ${JSON.stringify(chunkingUrl)};

const CHUNK = 65536;
const CHUNKS = 64;
const nSamples = CHUNK * CHUNKS;
const chunkBytes = CHUNK * Float64Array.BYTES_PER_ELEMENT;
const refs = [];

global.gc();
const baseline = process.memoryUsage().heapUsed;

const { samples } = await processChunked({
  nSamples,
  channels: 1,
  chunkSamples: CHUNK,
  overlapSamples: 0,
  processChunk: async (start, end) => {
    const chunk = new Float64Array(end - start);
    chunk.fill(1);
    refs.push(new WeakRef(chunk));
    return chunk;
  },
});

let alive = refs.length;
for (let round = 0; round < 5 && alive > 1; round++) {
  global.gc();
  await new Promise((resolve) => setImmediate(resolve));
  global.gc();
  await new Promise((resolve) => setImmediate(resolve));
  alive = refs.filter((ref) => ref.deref()).length;
}
global.gc();
const retained = process.memoryUsage().heapUsed - baseline;
console.log(JSON.stringify({
  chunks: CHUNKS,
  alive,
  retainedBytes: retained,
  chunkBytes,
  outputLength: samples.length,
}));
`;

test("processChunked releases each chunk instead of retaining the chunks array", () => {
  const output = execFileSync(
    process.execPath,
    ["--expose-gc", "--input-type=module", "-e", script],
    { encoding: "utf8", timeout: 60000 },
  );
  const result = JSON.parse(output.trim().split("\n").at(-1));

  assert.equal(result.outputLength, 64 * 65536);
  assert.ok(result.alive <= 1, `expected at most one chunk alive, got ${result.alive} of 64`);
  // Retaining all chunks would need at least 64 * 512 KiB = 32 MiB. Allow
  // generous GC/sampling slack while still failing on linear retention.
  const retainedIfChunksKept = result.chunkBytes * result.chunks;
  assert.ok(
    result.retainedBytes < retainedIfChunksKept / 2,
    `retained ${result.retainedBytes} B, expected < ${retainedIfChunksKept / 2} B`,
  );
});
