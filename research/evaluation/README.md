# Evaluation protocol (DC02)

This directory freezes the Drum Converter evaluation contract as a versioned,
machine-readable protocol and validates manifests against it offline.

- [`protocol-v1.json`](protocol-v1.json) - protocol `dc02-v1`: split roles and
  ancestry grouping, rights and pretraining-overlap labels, predeclared
  separation/transcription measures, pilot gates and release thresholds.
- [`validate_protocol.py`](validate_protocol.py) - standard-library validator.
  It reads metadata only: no audio, MIDI, model weights or network.
- [`make_synthetic_manifest.py`](make_synthetic_manifest.py) - deterministic
  generator for the committed synthetic manifest.
- [`manifests/synthetic.manifest.json`](manifests/synthetic.manifest.json) -
  metadata-only fixture: MDB-11 as regression-only material, a MedleyDB
  relative, development/evaluation/reserve material, the fixed pilot and
  release-gate boundary values.
- [`chart_compare.py`](chart_compare.py) - reusable chart-error comparator for
  saved event packages: frozen 50 ms primary matching plus 20/10 ms auxiliary
  views, dropped/duplicate/simultaneous accounting, per-track and pooled
  per-instrument scores, onset bias, correction burden and a class-merge test.
- [`blind_compare.mjs`](blind_compare.mjs) - offline blinded backing
  comparison: validates the 12-passage/6-recording/4-full-song pilot
  composition and the required musical characters, matches accompaniment
  levels, counterbalances randomised A/B order deterministically behind an
  opaque session id that does not encode the seed, keeps the
  private mapping separate from the public response sheet, and scores solo/kit
  impressions, usability, A/B/tie preferences and bleed/damaged-accompaniment/
  pumping/drift/seam defects against the frozen pilot gates. It reuses the
  DOM-free audition components for level matching and pause/resume, supports
  baseline-only evaluation, and never counts a tie or a missing trial as a win.
- [`tests/test_validate_protocol.py`](tests/test_validate_protocol.py) -
  deterministic contract tests.
- [`tests/test_chart_compare.py`](tests/test_chart_compare.py) - stdlib contract
  tests for the chart comparator and its deterministic fixture.
- [`tests/test_blind_compare.mjs`](tests/test_blind_compare.mjs) - Node
  contract tests for the blind comparison: composition, deterministic replay,
  counterbalancing, identity leaks, reveal, pause/resume, level matching, no
  network access, the frozen scorecard boundaries, ties, missing trials,
  baseline-only mode and separate persistence.

## What the protocol fixes

- **Splits**: development, validation, untouched evaluation and reserve material
  stay distinct. MDB-11 is regression-only and never fills a missing
  independent cell. Relatives are grouped by recording, ancestry and shared MIDI
  performance, so an excerpt, alternate mix, MedleyDB relative or shared
  performance cannot cross a split.
- **Rights**: every fixture needs a non-unknown licence and an explicit
  clearance, and must record a known or unknown pretraining overlap.
- **Metrics**: stereo and mono separation measures, class mapping, 50 ms
  primary onset matching with 20/10 ms auxiliary tolerances, matched velocity
  coverage, per-song aggregation, three runs aggregated by median, paired
  comparisons and explicit missing-data treatment.
- **Pilot**: 12 unfamiliar passages from at least six recordings plus four full
  songs; at least 9 usable, at least 8 candidate wins and at most 1 formerly
  usable passage lost. Ties retain a qualifying baseline. Repeated clicks and
  sustained drift are rejected.
- **Release gates**: first-result models at most 50 MB, WASM at most 1 GiB
  desktop or 512 MiB mobile, desktop separation at most 30 s/min, and a full
  180 s conversion strictly under 90 s. Missing proof is `unknown`, never a
  pass. The other ADR-0003 gates are carried unchanged.

## Commands

```bash
# Regenerate the synthetic manifest (deterministic)
python3 research/evaluation/make_synthetic_manifest.py

# Validate it against the protocol
python3 research/evaluation/validate_protocol.py

# Contract tests
python3 -m unittest discover -s research/evaluation/tests -p 'test_validate_protocol.py'

# Chart-error contract fixture and its tests
python3 research/evaluation/chart_compare.py --fixture \
  --view drums --view mixture --merge-test --output /tmp/chart-report.json
python3 -m unittest discover -s research/evaluation/tests -p 'test_chart_compare.py'

# Blinded comparison contract tests (Node 24; no browser, model or network)
node --test research/evaluation/tests/test_blind_compare.mjs
```

`blind_compare.mjs` is an offline harness, not a listening result: it prepares
and scores a pilot, but it reports no listener preference of its own. A real
pilot still needs authorised held-out material, a listener and a supervisor who
retains the private mapping until the responses are locked.

The validator exits `0` for a valid manifest (release gates may be `unknown` or
`fail`), `1` for a contract violation and `2` for a usage or file error. Pass
`--require-release-gates` to exit `1` when any gate fails.

This directory is documentation and tooling only. It does not adopt a dataset or
model, and it reports no accuracy measurement.
