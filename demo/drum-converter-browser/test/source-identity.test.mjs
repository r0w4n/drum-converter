// The demo reuses the merged Open-Unmix DSP by copying it. Keep the copy
// byte-identical to the source so parity fixes are never silently diverged.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = new URL(
  "../../../research/separation-strategy/js/dsp.mjs",
  import.meta.url,
);
const copy = new URL("../src/dsp.mjs", import.meta.url);

test("src/dsp.mjs is identical to the merged separation DSP", () => {
  assert.equal(
    readFileSync(copy, "utf8"),
    readFileSync(source, "utf8"),
    "re-copy research/separation-strategy/js/dsp.mjs instead of editing the demo copy",
  );
});
