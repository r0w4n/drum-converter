# MDB Drums real-data regression baseline

- **Status:** complete; baseline registered as research evidence, CI wiring left to the owner
- **Owner / issue:** r0w4n/drum-converter issue #58
- **Date:** 2026-12-14
- **Source result:** [`research/mdb-drums/output/mdb-baseline.json`](../../../research/mdb-drums/output/mdb-baseline.json) (merged from issue #35)
- **Baseline:** [`benchmark/baselines/mdb-drums-adtof-demucs.json`](../../../benchmark/baselines/mdb-drums-adtof-demucs.json)
- **Conversion script:** [`research/mdb-drums/build_regression_baseline.py`](../../../research/mdb-drums/build_regression_baseline.py)
- **Earlier MDB evidence:** [`2026-12-14-mdb-drums-full-test-split-alignment-production.md`](2026-12-14-mdb-drums-full-test-split-alignment-production.md) and [`2026-12-14-mdb-drums-separation-transcription-baseline.md`](2026-12-14-mdb-drums-separation-transcription-baseline.md)
- **Comparator:** [`benchmark/drum_bench/regression.py`](../../../benchmark/drum_bench/regression.py)

## Objective

Convert the merged 11-track MDB Drums result into the benchmark's
comparator-compatible baseline format, record its provenance and limitations, and
show that the comparator passes unchanged metrics and rejects a deliberate
primary-metric regression. No model inference or dataset download was performed.

## Source provenance

| Item | Value |
| --- | --- |
| Source result | `research/mdb-drums/output/mdb-baseline.json` |
| Source SHA-256 | `1de08035a2a24af5da2e54f95627a91866f7f8756c15a97e64460216c5c89ca3` |
| Code commit at run time (`git_sha`) | `0298a2d7d4bb163cbbeefc5231bac61ef623ccf1` |
| Source `generated_at` | `2026-12-14T11:38:39+00:00` |
| Dataset | MDB Drums (MedleyDB subset), version `github-b29e2d6`, commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135` |
| Dataset licence | CC BY-NC-SA 4.0 (non-commercial research only) |
| Split | MIREX 2017 test split, 11 tracks, recorded as `validation` |
| Separation model | `demucs-htdemucs`, weights `955717e8-8726e21a.th`, SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4` |
| Transcription model | `adtof-Frame_RNN-adtofAll-fold0`, checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`, index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` |
| Baseline key | `model=adtof-Frame_RNN-adtofAll-fold0\|dataset=MDB Drums\|split=validation` |

Per-track dataset checksums are in `mdb-manifest.json`. The full provenance
block (including the alignment protocol and erratum text) is embedded under
`provenance` in the baseline file, which `load_baseline` ignores after checking
`schema_version` and `entries`.

### Alignment protocol and erratum

Raw separation metrics remain primary. Alignment-corrected values are auxiliary,
use one fixed cross-correlation rule for every track, and are never substituted
for raw values. The alignment erratum from the source result is carried forward
verbatim in the baseline provenance: the aligned auxiliary values were computed
with inverted slice pairing, the code is fixed and tested, but the values have
not been regenerated because the MDB audio and model environments are not
available here. Raw values and `_aligned_si_sdr` aligned drums SI-SDR are
unaffected. The baseline contains no aligned auxiliary metric.

## Conversion method

From the repository root, with the benchmark runtime dependencies installed:

```bash
python research/mdb-drums/build_regression_baseline.py
# verify committed outputs without rewriting them
python research/mdb-drums/build_regression_baseline.py --check
```

The script:

1. Loads the source result and derives the key from
   `models.transcription.id`, `dataset.name` and `split`.
2. Calls the benchmark's own `flatten_metrics(metrics)` so the flattened names
   match what `compare_result` produces from a future result.
3. Keeps every non-null leaf whose final name segment is in `METRIC_SPECS`.
4. Writes the baseline with `schema_version: 1`, one entry, an explanatory note
   and a `provenance` block, using sorted keys and two-space indentation.
5. Writes the two comparison demonstrations described below and asserts their
   outcomes before writing.

## Metric inventory

The source `metrics` object has 264 numeric leaves after flattening. 28 are
leaves the comparator gates on, and all 28 are included:

| Prefix | Metrics | Leaves |
| --- | --- | --- |
| `aggregate.separation` | `drums_si_sdr`, `drumless_si_sdr`, `residual_drums_db`, `non_drum_damage_lsd_db` | 4 |
| `aggregate.transcription_drums` | `macro_f1`, `false_positives`, `misses`, `onset_abs_error_median` | 4 |
| `aggregate.transcription_mixture` | `macro_f1`, `false_positives`, `misses`, `onset_abs_error_median` | 4 |
| `aggregate_pooled_transcription.{drums,drums_cymbal_collapsed,mixture,mixture_cymbal_collapsed}` | `macro_f1`, `false_positives`, `misses` | 12 |
| `ride_coverage.{native,cymbal_collapsed}.{drums,mixture}` | `macro_f1` | 4 |

The `ride_coverage` entries duplicate pooled values by construction; they are
kept because the selection rule is uniform and they are real source metrics.

### Omissions

- **236 non-gated numeric leaves** are omitted: timings, track counts,
  per-instrument precision/recall/F1/counts, support, predicted counts, true
  positives, and annotation diagnostics. `compare_metrics` ignores leaves it has
  no `MetricSpec` for, so including them would add noise without adding a gate.
- **12 gated leaves that are null** are omitted: pooled
  `onset_abs_error_median`, `onset_abs_error_p95` and `velocity_mae` for each of
  the four pooled views. `flatten_metrics` drops nulls, so a null cannot be
  represented meaningfully in a baseline. Pooled onset error is not
  reconstructable after merging, and ADTOF predicts no velocity.
- Per-track entries are a JSON list; `flatten_metrics` only descends into
  objects, so no per-track value enters the baseline. Per-track evidence stays
  in the source result and its record.

No value was invented or rounded.

## Demonstration

Both outputs are committed verbatim:

- [pass output](../../../research/mdb-drums/output/mdb-regression-compare-pass.json)
- [fail output](../../../research/mdb-drums/output/mdb-regression-compare-fail.json)

Commands (the `--key` flag is required because `models.transcription` is an
object in the MDB result; automatic key derivation would stringify it):

```bash
cd benchmark
KEY='model=adtof-Frame_RNN-adtofAll-fold0|dataset=MDB Drums|split=validation'
python -m drum_bench compare \
  --baseline baselines/mdb-drums-adtof-demucs.json \
  --result ../research/mdb-drums/output/mdb-baseline.json --key "$KEY"
# exit 0, "passed": true, 28 compared, no findings, no missing

# Worsen aggregate.transcription_drums.macro_f1 by 0.02 in a temporary copy,
# then compare that copy.
python -m drum_bench compare \
  --baseline baselines/mdb-drums-adtof-demucs.json \
  --result /tmp/mdb-worsened.json --key "$KEY"
# exit 1
```

The failing comparison's exact finding:

```json
{
  "baseline": 0.6281282692882811,
  "current": 0.6081282692882811,
  "delta": -0.020000000000000018,
  "kind": "primary",
  "metric": "aggregate.transcription_drums.macro_f1",
  "reason": "primary metric dropped beyond tolerance 0.01"
}
```

## Focused check

```bash
cd benchmark
python -m pytest -q tests/test_mdb_regression_baseline.py tests/test_regression.py
# 10 passed
```

The new test file covers: the baseline loads with provenance and only
non-null gated metrics; an unchanged result passes with all 28 metrics compared;
and a 0.02 drop in `aggregate.transcription_drums.macro_f1` is rejected with the
exact finding above.

## CI wiring (owner)

No CI or `.github/` change is made by this task. The owner could add a job step
using the command template:

```bash
cd benchmark
python -m drum_bench compare \
  --baseline baselines/mdb-drums-adtof-demucs.json \
  --result ../research/mdb-drums/output/mdb-baseline.json \
  --key 'model=adtof-Frame_RNN-adtofAll-fold0|dataset=MDB Drums|split=validation'
```

For a newly generated result, replace `--result` with that result path and keep
the same `--key` (or a key matching its model ID, dataset and split). The command
exits 0 on unchanged/improved metrics and 1 on regression.

## Limitations

- **Eleven tracks from one non-commercial dataset.** MDB Drums is a 23-track
  MedleyDB subset and only its MIREX 2017 test split was run. This is directional
  evidence, not a population estimate of real-world music.
- **Separation SI-SDR partly measures production.** The drum-only stem is
  close-miked and is not the drum component of the mix; residual and
  stem-vs-sum evidence from the source record show this.
- **Alignment erratum.** Aligned auxiliary values are withdrawn and not
  regenerated. The baseline uses raw values only.
- **Non-commercial licences.** MDB Drums and ADTOF are CC BY-NC-SA 4.0; this
  baseline is research evidence, not product adoption.
- **No velocity metric.** MDB has no velocity ground truth and ADTOF predicts
  none.
- **Pooled onset error is unavailable** after merging; only the aggregate
  per-track median is gated.
- **Tolerances are the comparator defaults** (absolute 0.01 for primary and
  guard metrics), not calibrated to MDB run-to-run variance. CPU timings are
  excluded because they vary with hardware.
- **Redundant gates.** `ride_coverage` macro F1 values duplicate pooled values;
  they do not add independent evidence.

## When to regenerate

Regenerate the baseline (and rerun `--check`) when:

- the MDB result is regenerated, especially if the alignment erratum values are
  recomputed or a track/manifest changes;
- the dataset commit, model weights/checkpoints or split changes;
- `METRIC_SPECS` or the default tolerances in `regression.py` change;
- the benchmark's metric definitions change.

Do **not** regenerate it merely to accept a regression. A legitimate model
improvement can also justify a new baseline, but the old and new values should be
compared in the change description. The `--check` mode detects stale committed
outputs.

## Recommendation

Use this as a **directional research regression gate** for MDB Drums pipeline
changes, not as a product-quality gate or a claim about real-world music. It is
the first real-data baseline in the repository, and it makes metric drift
visible, but the 11-track, one-dataset, production-confounded and
alignment-limited caveats above still apply. Compare a new MDB result with the
documented command before drawing any conclusion from a changed score.
