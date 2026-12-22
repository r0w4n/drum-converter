#!/usr/bin/env node
// Validate a DC13 workload report and print separate conversion and playback
// eligibility decisions as JSON.
//
// Usage:
//   node research/device-qualification/validate-results.mjs \
//     research/device-qualification/results/offline-contract.json
//   node research/device-qualification/validate-results.mjs report.json --expect
//   node research/device-qualification/validate-results.mjs report.json --json-out /tmp/validation.json
//
// Exit status: without --expect, 0 when no class is ineligible (eligible or
// unqualified) and 1 when any class is ineligible. With --expect, 1 only when a
// declared fixture expectation differs from the observed decision. A parse or
// usage error exits 2.

import { readFileSync, writeFileSync } from "node:fs";
import { exitCodeFor, expectationExitCodeFor, validateReport } from "./validate.mjs";

const args = process.argv.slice(2);
const path = args.find((arg) => !arg.startsWith("--"));
const jsonOutIndex = args.indexOf("--json-out");
const jsonOut = jsonOutIndex >= 0 ? args[jsonOutIndex + 1] : null;
const useExpectations = args.includes("--expect");

if (!path) {
  console.error("usage: validate-results.mjs <report.json> [--json-out <file>]");
  process.exit(2);
}

let report;
try {
  report = JSON.parse(readFileSync(path, "utf8"));
} catch (error) {
  console.error(`error: cannot read ${path}: ${error.message}`);
  process.exit(2);
}

const validation = validateReport(report);
const text = `${JSON.stringify(validation, null, 2)}\n`;
process.stdout.write(text);
if (jsonOut) writeFileSync(jsonOut, text);
process.exitCode = useExpectations
  ? expectationExitCodeFor(validation)
  : exitCodeFor(validation);
