# Beat and downbeat suggestion research

Research-only code for issue #164 / DC19. It asks whether an automatic beat
and downbeat suggestion measurably reduces the editing effort of the manual
anchor workflow that landed with #163 in
[`demo/drum-converter-browser/src/tempo-map.js`](../../demo/drum-converter-browser/src/tempo-map.js).
Nothing here is product code, and production is unchanged.

The experiment is deliberately offline: deterministic synthetic drum-onset
fixtures with known beats and downbeats, one local candidate and a stated cost
model. It runs no model weights, reads no audio and needs no network. A
supported negative result is a valid outcome.

## Pinned inputs

| Input | Value |
| --- | --- |
| Scenario specification | [`fixtures/scenarios.json`](fixtures/scenarios.json), SHA-256 `fdc31d7134d81665f6f4ca5d43bfbb68c035b3a885646368a7aad5bc947a0764` |
| Sample rate | 44100 Hz |
| Analysis hop | 10 ms |
| Onset matching tolerance | 70 ms |
| Onset jitter | 4 ms, seeded per fixture |
| Splits | `development` (3 fixtures) and `held-out` (7 fixtures) |

The specification is the only committed input. Fixtures are generated from it
deterministically, so the results file records the specification SHA-256 and a
changed input is visible.

## Candidate

One local, dependency-free candidate:

1. **Tempo** - a comb-filter score over periods from 40 to 240 BPM with a
   log-normal tempo prior around 120 BPM. The best local maximum is compared
   with the next distinct maximum; if the ratio is below 1.12, or the score is
   near zero, the tempo estimate **abstains**.
2. **Beat tracking** - dynamic programming over the onset envelope with a
   transition penalty and a per-beat cost, allowing local tempo change.
3. **Downbeat phase** - the metre phase whose beats carry the most onset
   accent. If the best phase is not clearly ahead of the second, the downbeat
   estimate **abstains** rather than guessing.

The candidate returns only beat and downbeat sample positions plus confidences.
It never moves an onset: `suggest()` asserts that the input hit samples are
unchanged, and `map_hits_to_beats()` only reports the offset from a hit to its
nearest suggested beat.

## Metrics

- **Beat F1 / downbeat F1** - one-to-one greedy matching at 70 ms, reported
  independently, with precision, recall, false positives, misses and mean
  absolute timing error.
- **Region views** - start, middle, end and each loop boundary (plus or minus one
  beat), so errors are not hidden by a good aggregate.
- **Corrections** - the cheapest downbeat correction plan over grid transforms
  (identity, half, double) and metre-phase rotations, counting transform,
  phase, add and delete operations.
- **Modelled editing time** - manual anchors at 3.0 s each versus candidate
  runtime plus section review plus corrections. The cost model is an
  **assumption**, not a measured user study.
- **Decision gate** - predeclared in the scenario specification: held-out median
  beat F1 at least 0.90, downbeat F1 at least 0.80, modelled time saved at least
  25%, positive saving on at least 70% of held-out fixtures, worst saving no
  worse than -5 s, no catastrophic non-abstained beat F1 below 0.50, and the
  expected half/double and downbeat abstentions. A failed gate is a no-go.

## Run

From the repository root:

```bash
python3 research/beat-suggestions/beat_suggestions.py
```

This regenerates
[`results/beat-suggestion-evaluation.json`](results/beat-suggestion-evaluation.json)
and prints the decision. Use `--output` to write elsewhere.

## Tests

```bash
python3 -m unittest discover -s research/beat-suggestions/tests -v
```

The tests cover scenario coverage, deterministic generation, unchanged hit
samples, expected abstention, hand-computed matching metrics, the correction
model and the machine-readable report contract.

## Decision

The committed run is a **no-go**. The aggregate is favourable on most fixtures,
but the long-intro fixture is half-tempo with beat F1 0.40, and swing and the
abrupt tempo change also need manual correction. Downbeat estimation abstained
on most fixtures, so its accuracy is only measured where an estimate exists.
Manual anchors remain the reliable path. No deployment is proposed, so no
device evidence is claimed.

## Limitations

- The fixtures are synthetic onset patterns, not real drum recordings; they
  omit timbre, bleed, overlapping hits and detector errors.
- The candidate is a small classic algorithm, not a learned or production beat
  tracker. A stronger candidate is unmeasured here.
- The 70 ms matching tolerance and the editing-cost model are choices, not
  user-validated quantities. No human correction-time study was run.
- Downbeat abstention is frequent, so several downbeat cells are `null`
  (unmeasured) rather than zero.
- Runtime is a single wall-clock observation per fixture and varies between
  runs; it is not a device or browser measurement.
- No real audio, browser, GPU, mobile device or listening evidence is part of
  this experiment.
