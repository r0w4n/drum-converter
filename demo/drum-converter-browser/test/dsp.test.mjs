// Focused tests for the Wiener window loop in dsp.mjs.
//
// The 3 s parity clip is 130 frames, i.e. a single 300-frame Wiener window, so
// it cannot detect a chunking bug. These tests use more than one window and
// compare the chunked result against an independently computed reference.
//
// Run: node --test dsp.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { wiener } from "../src/dsp.mjs";

// Deterministic pseudo-random values in [-1, 1) (LCG; no external deps).
function makeRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x80000000 - 1;
  };
}

function makeInputs({ sources, channels, bins, frames, seed }) {
  const rand = makeRandom(seed);
  const targetMagnitudes = new Float64Array(sources * channels * bins * frames);
  for (let i = 0; i < targetMagnitudes.length; i++) {
    targetMagnitudes[i] = Math.abs(rand()) + 0.05;
  }
  const mixStft = new Float64Array(channels * bins * frames * 2);
  for (let i = 0; i < mixStft.length; i++) mixStft[i] = rand();
  return { targetMagnitudes, mixStft };
}

const outIdx = (s, c, b, f, channels, bins, frames) =>
  ((((s * channels + c) * bins + b) * frames + f) * 2);

test("wiener niter=0 writes every frame of a multi-window input", () => {
  const shape = { sources: 2, channels: 2, bins: 4, frames: 700, seed: 42 };
  const { targetMagnitudes, mixStft } = makeInputs(shape);

  const chunked = wiener({
    targetMagnitudes, mixStft, ...shape, niter: 0, wienerWinLen: 300,
  });
  // niter=0 is a per-frame mask, so chunking must not change the result.
  const single = wiener({
    targetMagnitudes, mixStft, ...shape, niter: 0, wienerWinLen: shape.frames,
  });

  assert.equal(chunked.length, single.length);
  for (let i = 0; i < chunked.length; i++) {
    assert.ok(Number.isFinite(chunked[i]));
    assert.ok(Math.abs(chunked[i] - single[i]) < 1e-12, `element ${i} differs`);
  }

  // Explicitly check the frames that the old loop skipped (300-598, 600-699
  // were partly unwritten): every frame must carry the mask, not zeros.
  for (let s = 0; s < shape.sources; s++) {
    for (let c = 0; c < shape.channels; c++) {
      for (let b = 0; b < shape.bins; b++) {
        for (let f = 0; f < shape.frames; f++) {
          const i = outIdx(s, c, b, f, shape.channels, shape.bins, shape.frames);
          assert.ok(chunked[i] !== 0 || chunked[i + 1] !== 0, `frame ${f} unwritten`);
        }
      }
    }
  }
});

test("wiener niter=1 matches independent per-window computation", () => {
  const shape = { sources: 2, channels: 2, bins: 3, frames: 700, seed: 7 };
  const { targetMagnitudes, mixStft } = makeInputs(shape);
  const { sources, channels, bins, frames } = shape;

  const chunked = wiener({
    targetMagnitudes, mixStft, ...shape, niter: 1, wienerWinLen: 300,
  });

  // Recompute each window in isolation and assemble the expected spectrogram.
  const expected = new Float64Array(sources * channels * bins * frames * 2);
  for (let start = 0; start < frames; start += 300) {
    const nf = Math.min(frames, start + 300) - start;
    const tm = new Float64Array(sources * channels * bins * nf);
    for (let s = 0; s < sources; s++) {
      for (let c = 0; c < channels; c++) {
        for (let b = 0; b < bins; b++) {
          for (let f = 0; f < nf; f++) {
            tm[((s * channels + c) * bins + b) * nf + f] =
              targetMagnitudes[((s * channels + c) * bins + b) * frames + start + f];
          }
        }
      }
    }
    const mix = new Float64Array(channels * bins * nf * 2);
    for (let c = 0; c < channels; c++) {
      for (let b = 0; b < bins; b++) {
        for (let f = 0; f < nf; f++) {
          const from = ((c * bins + b) * frames + start + f) * 2;
          const to = ((c * bins + b) * nf + f) * 2;
          mix[to] = mixStft[from];
          mix[to + 1] = mixStft[from + 1];
        }
      }
    }
    const window = wiener({
      targetMagnitudes: tm,
      mixStft: mix,
      sources,
      channels,
      bins,
      frames: nf,
      niter: 1,
      wienerWinLen: 300,
    });
    for (let s = 0; s < sources; s++) {
      for (let c = 0; c < channels; c++) {
        for (let b = 0; b < bins; b++) {
          for (let f = 0; f < nf; f++) {
            const from = outIdx(s, c, b, f, channels, bins, nf);
            const to = outIdx(s, c, b, start + f, channels, bins, frames);
            expected[to] = window[from];
            expected[to + 1] = window[from + 1];
          }
        }
      }
    }
  }

  for (let i = 0; i < chunked.length; i++) {
    assert.ok(Math.abs(chunked[i] - expected[i]) < 1e-12, `element ${i} differs`);
  }
});

test("wiener niter=0 single target is the mix-phase mask", () => {
  const shape = { sources: 1, channels: 2, bins: 5, frames: 431, seed: 99 };
  const { targetMagnitudes, mixStft } = makeInputs(shape);
  const { channels, bins, frames } = shape;

  const out = wiener({
    targetMagnitudes, mixStft, ...shape, niter: 0, wienerWinLen: 300,
  });

  for (let c = 0; c < channels; c++) {
    for (let b = 0; b < bins; b++) {
      for (let f = 0; f < frames; f++) {
        const mi = ((c * bins + b) * frames + f) * 2;
        const mr = mixStft[mi];
        const mii = mixStft[mi + 1];
        const mag = Math.hypot(mr, mii);
        const tm = targetMagnitudes[((0 * channels + c) * bins + b) * frames + f];
        const oi = outIdx(0, c, b, f, channels, bins, frames);
        assert.ok(Math.abs(out[oi] - (tm * mr) / mag) < 1e-12);
        assert.ok(Math.abs(out[oi + 1] - (tm * mii) / mag) < 1e-12);
      }
    }
  }
});
