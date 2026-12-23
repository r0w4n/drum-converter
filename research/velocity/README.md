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

## Production ADTOF matched view (issue #117)

The matched-onset view can use the production ADTOF `Frame_RNN` transcriber
instead of the reference spectral-flux detector. Run the ADTOF event generator
inside the pinned environment from `research/adtof/` and the scoring script in the
velocity environment. The feature cache must include the onset column written by
the current `run_baseline.py`.

```bash
source "${ADTOF_CACHE:-$HOME/.cache/adtof}/env.sh"
python research/velocity/run_adtof_events.py \
  --adtof-root "$ADTOF_ROOT" \
  --selection-json research/velocity/results/groove-subset-expanded-selection.json \
  --audio-dir "$BASE/data/groove-subset-expanded" \
  --output-dir "$BASE/work/adtof-events" --split held-out --resume

"$BASE/venv/bin/python" research/velocity/run_matched.py \
  --groove-dir "$BASE/data/groove-subset-expanded" \
  --groove-midi-root "$BASE/data/groove-midi/groove" \
  --cache "$BASE/work/features-expanded.json" \
  --adtof-events-dir "$BASE/work/adtof-events" --seeds 0 \
  --output research/velocity/results/velocity-adtof-matched.json \
  --markdown research/velocity/results/velocity-adtof-matched.md
```

`run_matched.py` reports per-instrument MAE/RMSE/Pearson with support for the
constant, heuristic, shared learned and per-instrument learned estimators, the
detector precision/recall, onset-time error, instrument agreement, and an
additive attribution of the oracle-versus-matched MAE gap. See
`docs/research/records/2026-12-16-velocity-matched-adtof-production.md`.

## Dynamics comparison and blind trial (issue #165)

`run_dynamics.py` compares fixed 100, the calibrated energy heuristic and the
per-instrument learned estimator on oracle, matched and common-support views,
runs the missing-hit, class-confusion, swapped-dynamics and soft-drop checks, and
renders level-matched blind audition pairs whose notes, samples and timing are
identical while only velocity differs. The default run is a deterministic
fixture that exercises the contract offline; fixture numbers are not dataset
evidence.

```bash
BASE=$RUNNER_TEMP/velocity
"$BASE/venv/bin/python" research/velocity/run_dynamics.py \
  --output research/velocity/results/velocity-dynamics.json \
  --markdown research/velocity/results/velocity-dynamics.md \
  --audition-dir "$BASE/audition" \
  --audition-key research/velocity/results/velocity-dynamics-audition-key.json
```

The audition WAVs go to `$BASE/audition` (never committed); the blinded key is
written separately to `research/velocity/results/velocity-dynamics-audition-key.json`.
When a real feature cache exists, add `--cache <features.json>` (and optionally
`--metadata <recordings.json>` with `performance_id`/`session` for GMD/E-GMD
grouping) to score it. The committed artifact includes a bounded real GMD cache
run with per-class MAE and a GMD session grouping; the matched real view still
needs ADTOF events and lives in `run_matched.py`.

## Tests

```bash
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
```
