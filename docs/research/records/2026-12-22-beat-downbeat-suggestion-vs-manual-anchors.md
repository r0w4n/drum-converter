# Beat and downbeat suggestions against manual anchors

- **Status:** complete (offline deterministic fixtures; no real-audio or device evidence)
- **Owner / issue:** r0w4n/drum-converter issue 164 (DC19)
- **Date:** 2026-12-22
- **Primary dependency:** issue 163 (DC18) closed as completed; the manual anchor and tempo-map workflow is present in this checkout.
- **Related decision:** none. This record proposes no deployment, so no ADR is involved.
- **Machine-readable outputs:** [`research/beat-suggestions/results/beat-suggestion-evaluation.json`](../../../research/beat-suggestions/results/beat-suggestion-evaluation.json), generated from the pinned [`scenarios.json`](../../../research/beat-suggestions/fixtures/scenarios.json), with the candidate and evaluator in [`beat_suggestions.py`](../../../research/beat-suggestions/beat_suggestions.py).

> This record tests one local suggestion algorithm on synthetic onset
> fixtures. It reads no audio, runs no model weights and changes no production
> code. It is not evidence about real recordings, browsers or devices.

## Hypothesis

A local beat and downbeat suggestion reduces the editing effort of the manual
anchor workflow by at least 25% on held-out fixtures without a quality
regression, and it abstains when the tempo or the downbeat phase is genuinely
ambiguous.

**Outcome: not supported; no-go.** The aggregate modelled saving is 72.97% on
the held-out fixtures, but the long-intro fixture is half-tempo with beat F1
0.40, and swing and the abrupt tempo change also need manual correction. A
single catastrophic case is enough to reject the suggestion for the reliable
path, because a wrong grid costs more to repair than no grid.

## Baseline

The baseline is the manual anchor workflow delivered by #163: the user marks
known beats and downbeats, and the tempo map derives interval tempos from the
anchor spacing. For this experiment the baseline is defined as one downbeat
anchor per bar plus one extra anchor wherever the beat duration changes by more
than 2%, at an assumed 3.0 s per anchor. It is exact by construction because a
human supplies the truth, so its quality is not the question; its entry cost
is.

The baseline already meets the quality goal (no corrections) but not the time
goal, so one candidate is evaluated rather than stopping at the baseline.
The manual path remains available and unchanged.

## Change

Add `research/beat-suggestions/` with:

- `fixtures/scenarios.json`, the pinned scenario specification;
- `beat_suggestions.py`, the deterministic fixture generator, one local
  candidate, the metrics, the cost model and the decision gate;
- `results/beat-suggestion-evaluation.json`, the machine-readable run;
- `tests/test_beat_suggestions.py`, the contract tests;
- `README.md`, the reproduction commands and limitations.

The single variable is the suggestion candidate. Production code, the
`tempo-map.js` manual path, benchmark definitions and QA tolerances are
unchanged.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Synthetic onset fixtures generated from `scenarios.json` | Spec SHA-256 `fdc31d7134d81665f6f4ca5d43bfbb68c035b3a885646368a7aad5bc947a0764` | Repository documentation; no third-party material | 3 development, 7 held-out fixtures |
| Separation model | None used | N/A - no model was run | N/A - no model is adopted | N/A - no separated audio exists |
| Transcription model | None used | N/A - no model was run; onsets are synthetic | N/A - no model is adopted | N/A - no transcribed audio exists |
| Suggestion candidate | Local comb tempo, DP beat tracker and metre-phase downbeat | Source in `beat_suggestions.py`; no learned weights | Repository documentation | Same algorithm on both splits |

No recording appears in two splits: fixtures are synthetic and each fixture
belongs to exactly one split. Development fixtures were used to sanity-check the
candidate and thresholds; held-out fixtures are reported separately. The
scenarios differ between splits, so this is not an i.i.d. estimate.

## Parameters

| Parameter | Value |
| --- | --- |
| Sample rate | 44100 Hz |
| Analysis hop | 10 ms |
| Onset envelope | Gaussian, sigma 15 ms |
| Onset matching tolerance | 70 ms |
| Onset jitter | 4 ms, seeded per fixture |
| Tempo search | 40 to 240 BPM |
| Tempo prior | Log-normal around 120 BPM, 0.9 octave |
| Tempo abstention | Best-to-second comb ratio below 1.12, or comb score at most 0.05 |
| Beat tracker | Dynamic programming, transition penalty 8.0, per-beat cost 0.35, local lag 0.65x to 1.5x |
| Downbeat abstention | Best-to-second phase margin below 0.15 |
| Cost model | 3.0 s per manual anchor, 2.0 s per correction, 2.0 s per transform, 1.0 s per section review |
| Decision gate | Held-out median beat F1 at least 0.90, downbeat F1 at least 0.80, time saved at least 25%, positive saving on at least 70% of held-out fixtures, worst saving at least -5 s, no non-abstained beat F1 below 0.50, expected ambiguities abstain |

The decision gate is stored in the pinned scenario specification, not chosen
after the run. The cost model is an explicit assumption, not a measured user
quantity.

## Execution environment

- Code commit: `418568fad9f2a3e05b9e902ea64c7f559b382be6` (clean base for issue 164)
- OS / hardware: Central AI Workflow CI runner, Linux x86_64, CPU only
- Browser and version: none; this is an offline Python run
- Runtime: CPython 3.14.4, standard library only
- Dependencies and versions: none beyond the Python standard library
- Exact command(s): see [Exact commands](#exact-commands)

## Exact commands

```bash
python3 research/beat-suggestions/beat_suggestions.py
python3 -m unittest discover -s research/beat-suggestions/tests -v
```

## Reproducibility

- Random seeds: each fixture's `seed` in `scenarios.json`; only the 4 ms onset jitter uses randomness.
- Number of runs and aggregation: one deterministic evaluation of all 10 fixtures; no statistical aggregation across seeds. Editing time is summed per split.
- Raw artifacts and logs location: the results JSON in `research/beat-suggestions/results/`; generated audio does not exist, and no scratch payload is committed.
- Steps for another agent to reproduce: run the two commands above from the repository root, then compare the decision line and the per-fixture entries.
- Known nondeterminism: wall-clock runtime varies between runs; onset generation, beat estimates and metrics are deterministic.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Beat F1 | One-to-one 70 ms matching over all truth beats | 1.0 (manual truth) | Held-out median 1.0 | No median change, but a 0.40 minimum |
| Downbeat F1 | Independent 70 ms matching over downbeats | 1.0 (manual truth) | Median 0.9 where an estimate exists | -0.10 |
| Downbeat abstention | No downbeat phase emitted | 0 of 10 fixtures | 8 of 10 fixtures | More abstention |
| Beat mean absolute error | Timing error of matched beats | 0 ms | 0 to 3.24 ms on matched grids | Small when matched |
| Corrections | Transform, phase, add and delete operations | 0 after manual entry | 0 to 9 per fixture | Nonzero on 4 fixtures |
| Manual anchors | Downbeat anchors plus tempo-change anchors | 78 held-out anchors | N/A - the candidate does not enter anchors | N/A |
| Modelled editing time | Cost model above, not user time | 234.0 s held-out | 63.24 s held-out | 170.76 s saved (72.97%) |
| Runtime | Wall-clock for one suggestion | N/A | 328.3 ms for 220.9 s of fixture time | About 1.5 ms per second of audio |

Beat and downbeat errors are reported independently, and the JSON also carries
start, middle, end and loop-boundary views plus correction counts per fixture.

## Regressions

- **Long intro:** tempo 48 BPM instead of 96, 16 estimated beats for 64 truth beats, beat F1 0.40, no matched beats in the start region, 9 corrections. This is the catastrophic case behind the no-go.
- **Swing:** tempo 55 BPM instead of 110, beat F1 0.6667, loop-boundary beat F1 0.50.
- **Abrupt tempo change:** beat F1 0.7458 overall and 0.5714 in the end region; downbeat F1 0.80 with 3 corrections.
- **Downbeat coverage:** the phase estimate abstained on 8 of 10 fixtures, so downbeat accuracy is unmeasured there rather than perfect.
- No production, benchmark, QA-protocol or research-linter regression is introduced; the change only adds research files and one record.

## Results

- Ten fixtures ran: three development and seven held-out. All hit samples were unchanged after every suggestion (`onsets_unchanged` is true for every fixture).
- The half/double fixture abstained on tempo with comb confidence 1.047, below the 1.12 threshold. The downbeat-ambiguity fixture abstained on the downbeat phase. Both expected abstentions were observed.
- Held-out beat F1 values were: abstained (half/double), 1.0 (syncopation), 0.7458 (tempo change), 0.40 (long intro), 1.0 (missing drums), 1.0 (late drift) and 1.0 (downbeat ambiguity). The median is 1.0, but the spread is not acceptable.
- Held-out downbeat F1 was 1.0 on syncopation and 0.80 on the tempo change; the other five abstained or had no estimate.
- Missing drums did not break the beat grid: 48 of 48 truth beats matched with 0 ms matched error. Late drift also matched 64 of 64 beats, with 2.87 ms mean error and end-region F1 0.857.
- The benchmarked time model saved 170.76 s of 234.0 s on held-out fixtures, with positive saving on 6 of 7. The worst case was -0.012 s for the abstained half/double fixture, which falls back to manual entry.
- Manual anchors won on 4 of 10 fixtures overall (swing, half/double, tempo change and long intro) by the predeclared rule of beat F1 below 0.8, an unusable downbeat, or non-positive saving.
- The decision is **no-go** with the recorded reason: catastrophic beat F1 on `long-intro-96`.

## Limitations

- The fixtures are synthetic onset patterns, not real drum recordings. They omit
  timbre, bleed, overlapping hits, detector errors and expressive timing.
- One small classic candidate was tested. A learned or production beat tracker
  is unmeasured, so the no-go applies to this candidate, not to every possible
  suggestion source.
- The 70 ms tolerance, the abstention thresholds and the editing-cost model are
  choices, not user-validated quantities. No human correction-time study was run.
- Downbeat abstention is frequent, so many downbeat cells are `null`
  (unmeasured), not zero.
- Runtime is one wall-clock observation per fixture on a CI CPU runner. It is
  not a browser latency, memory or device measurement.
- The splits are by fixture, not by artist or recording, because the material is
  synthetic. Generalisation to real music is unmeasured.
- No hosted, physical-device or listening evidence exists, and none is claimed.

## Adoption recommendation

**Reject the suggestion for the product path and keep manual anchors.** The
predeclared gate fails on a catastrophic long-intro case, and swing and tempo
change still need manual repair. This is a supported negative result for this
candidate.

If the direction is revisited, the next experiment should use licensed real
drum recordings with held-out beat and downbeat labels, a stronger candidate,
and a user correction-time study. Deployment would additionally need
reproducible provenance and browser/device evidence, which this task does not
provide.
