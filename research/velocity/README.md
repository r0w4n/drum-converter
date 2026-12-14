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

Besides the oracle-onset comparison, the runner scores a secondary view on
onsets detected by the benchmark's non-production `reference-spectral-flux`
detector. Detected onsets are matched one-to-one per instrument to ground-truth
MIDI events within 50 ms (the benchmark matching protocol); velocity is then
estimated from the detected onset/instrument and compared with the matched
reference MIDI velocity. The detector itself does not output velocity, its
instrument labels are a crude band heuristic, and nothing from the matched set is
used for training or model selection.

ADTOF was not loaded for this view: its optional package and checkpoint are not
installed in this environment (`import adtof` raises `ModuleNotFoundError`) and
its CC BY-NC-SA licence rules it out for the product. The reference detector is
the available transcriber that can be run without extra weights.

## Tests

```bash
"$BASE/venv/bin/python" -m pytest research/velocity/tests -q
```
