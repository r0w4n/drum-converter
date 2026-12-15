# Velocity-estimation research

Research-only scripts for the velocity baseline described in
[`docs/research/records/`](../../docs/research/records/). Nothing here is product
code, and no audio, dataset archives or model weights are committed. Only small
JSON/Markdown results and the scripts are versioned.

The question: given detected drum onsets and instrument classes, can audio
features estimate MIDI velocity (1-127) well enough to justify a learned model,
or is a constant/calibrated heuristic sufficient?

## Data

| Dataset | Version / source | Licence | Velocity truth |
| --- | --- | --- | --- |
| BabySlakh | `babyslakh_16k.tar.gz`, 882,818,115 B, <https://zenodo.org/records/4603870> | CC BY 4.0 | MIDI-derived (audio is synthesised from the MIDI) |
| Groove MIDI | `groove-v1.0.0-midionly.zip` / `groove-v1.0.0.zip`, <https://magenta.tensorflow.org/datasets/groove> | CC BY 4.0 | MIDI-derived (human performance) |

Both datasets are downloaded to `$RUNNER_TEMP/velocity/data`, outside the
checkout. The Groove audio archive is 5.1 GB, so only a bounded subset of WAV
members is read from it with HTTP range requests; the full archive is never
downloaded.

## Environment

```bash
BASE=$RUNNER_TEMP/velocity
python3 -m venv "$BASE/venv"
"$BASE/venv/bin/pip" install -r research/velocity/requirements.lock.txt
```

## Data preparation

```bash
BASE=$RUNNER_TEMP/velocity
mkdir -p "$BASE/data"

# BabySlakh (883 MB)
curl -L -o "$BASE/data/babyslakh_16k.tar.gz" \
  https://zenodo.org/api/records/4603870/files/babyslakh_16k.tar.gz/content
sha256sum "$BASE/data/babyslakh_16k.tar.gz"   # 6490dc83...
tar xzf "$BASE/data/babyslakh_16k.tar.gz" -C "$BASE/data"

# Groove MIDI metadata (3 MB) and a bounded audio subset (~24 WAVs)
curl -L -o "$BASE/data/groove-v1.0.0-midionly.zip" \
  https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip
unzip -q "$BASE/data/groove-v1.0.0-midionly.zip" -d "$BASE/data/groove-midi"
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset" --count 24
```

## Run

```bash
BASE=$RUNNER_TEMP/velocity
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --babyslakh-root "$BASE/data/babyslakh_16k" \
  --babyslakh-manifest benchmark/manifests/babyslakh.manifest.json \
  --groove-dir "$BASE/data/groove-subset" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features.json" \
  --output research/velocity/results/velocity-baseline.json \
  --markdown research/velocity/results/velocity-baseline.md
```

BabySlakh reuses the committed manifest's development/validation/held-out
assignment. Groove sessions are assigned whole to splits deterministically so no
session leaks across splits.

## Expanded Groove evidence (issue #76)

The expanded run keeps whole sessions in one split and selects at most nine
recordings per session, spread across each session's duration-sorted order. The
audio archive is still read by HTTP range requests; `selection.json` records the
archive URL, content length and a SHA-256 for every selected WAV.

```bash
BASE=$RUNNER_TEMP/velocity
# Bounded, resumable fetch: repeat with --resume until selection.json is written.
"$BASE/venv/bin/python" research/velocity/fetch_groove_subset.py \
  --info-csv "$BASE/data/groove-midi/groove/info.csv" \
  --out-dir "$BASE/data/groove-subset-expanded" \
  --per-session-cap 9 --resume --max-new-files 60

# Stage 1: feature cache (bounded).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" --cache-only \
  --output "$BASE/work/cache-only.json"

# Stage 2a: shared learned model across seeds (bounded).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --seeds 0 1 2 --learned-scope shared --skip-matched \
  --output "$BASE/work/probe-shared3.json"

# Stage 2b: per-instrument learned models across seeds (bounded).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --seeds 0 1 2 --learned-scope per-instrument --per-instrument-learned --skip-matched \
  --output "$BASE/work/probe-per.json"

# Stage 2c: matched-onset secondary view (bounded).
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --seeds 0 --learned-scope per-instrument --per-instrument-learned \
  --output "$BASE/work/probe-matched-per.json"
```

`--learned-scope shared|per-instrument` and `--skip-matched` allow the run to be
split into environment-bounded stages. The committed
`research/velocity/results/velocity-expanded.{json,md}` is the concatenation of the
stage outputs (`learned.shared`, `learned.per_instrument`, `matched_onsets`,
`seeds=[0,1,2]`) with the Markdown rendered by `run_baseline.render_markdown`. The
expanded subset selection with per-file checksums is
`research/velocity/results/groove-subset-expanded-selection.json`.

## Production transcriber and onset-time jitter (issue #83)

`--transcriber-events PATH` replaces the non-production reference detector in the
matched-onset view with pre-computed production onsets. It accepts either the
native `transcribe_adtof.py` output (`runs[].audio` + `runs[].events`) or a compact
`{"transcriber": ..., "recordings": {"<recording id>": [{"onset": ..., "instrument": ...}]}}`
file. Recordings are matched by id, audio filename or filename stem; a missing
recording is an explicit error, never a silent skip.

The events file must declare its transcriber id; there is no implicit ADTOF
default. Production ADTOF events must also carry the pinned provenance
(checkout commit `b3968fb`, checkpoint data/index SHA-256, TensorFlow 2.22.0,
tf-keras 2.22.0 and madmom commit `27f032e`) in a `provenance` object. The native
output does not embed the commit or checkpoint hashes, so it must be augmented
with them before use. Any other id is rejected unless the file sets
`non_production: true`.

`--jitter-ms 10 20 30` re-extracts development onsets at shifted times so the
learned model sees detector-like timing error. Offsets are drawn uniformly from the
symmetric grid `±{magnitudes}` (`--jitter-replicates` per onset, `--jitter-seed`),
and only development recordings are jittered: validation and held-out onsets stay
unchanged. The jitter configuration and a per-row `jitter_ms` value are stored in
the feature cache; reusing a cache with a different configuration fails with an
explicit rebuild message.

The matched-onset result also contains `onset_attribution`: onset-error bias,
mean/median/P90/max absolute error in milliseconds, and detector-vs-ground-truth
instrument agreement with a `detected->truth` confusion summary. It keeps the
transcriber's instrument label so a run can separate timing error from
mislabelling; the reference detector emits no label, so its agreement is `null`
rather than a fabricated perfect score.

```bash
BASE=$RUNNER_TEMP/velocity
# Matched-onset view with pinned production onsets, plus jittered training.
"$BASE/venv/bin/python" research/velocity/run_baseline.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded-jitter.json" \
  --jitter-ms 10 20 30 --jitter-replicates 1 --jitter-seed 0 \
  --seeds 0 --learned-scope per-instrument --per-instrument-learned \
  --transcriber-events "$BASE/work/adtof-events.json" \
  --output "$BASE/work/probe-matched-adtof-jitter.json"
```

The production onsets are produced outside the pinned velocity environment with
`research/baseline/transcribe_adtof.py` in the ADTOF environment (see
[`research/baseline/README.md`](../baseline/README.md)). When the ADTOF checkout,
checkpoint or TensorFlow is unavailable the run is blocked; the exact blocker is
recorded rather than substituting the reference detector silently.

The measured run is committed as `results/adtof-groove-heldout-events.json`
(pinned ADTOF events for the 36 held-out recordings) and
`results/velocity-production-onset-jitter.json` / `.md` (per-seed aggregation).
On held-out Groove MIDI, ADTOF precision/recall was 0.725/0.564; the matched
per-instrument learned MAE was 15.10 ± 0.03 versus 23.57 for the heuristic and
37.87 for the constant, so the learned advantage survives production detection.
Onset-time-jittered training changed matched MAE by at most 0.05 and slightly
worsened the oracle view, so it is not recommended. See
[`docs/research/records/2026-12-15-velocity-production-onset-and-jitter.md`](../../docs/research/records/2026-12-15-velocity-production-onset-and-jitter.md).

## Tests

```bash
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
```
