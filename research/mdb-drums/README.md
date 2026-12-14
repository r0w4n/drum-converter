# MDB Drums separation + transcription baseline

Research-only scripts for the first real-acoustic baseline in
[`docs/research/records/2026-12-14-mdb-drums-separation-transcription-baseline.md`](../../docs/research/records/2026-12-14-mdb-drums-separation-transcription-baseline.md).
Nothing here is product code, and no MDB audio or annotation payload is
committed.

## Data licence

MDB Drums is a 23-track MedleyDB subset published by Carl Southall at
<https://github.com/CarlSouthall/MDBDrums> under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Use is limited to non-commercial research; derived annotation material would be
share-alike and must carry attribution. Only this repository's own scripts,
manifests and metric tables are committed. See
[`docs/research/decisions/ADR-0001-noncommercial-distribution-policy.md`](../../docs/research/decisions/ADR-0001-noncommercial-distribution-policy.md).

## Split and manifest

The manifest is built from the pinned official commit, never a mirror. The
selection policy is deterministic: MIREX 2017 **test** tracks only, tracks that
have the mix, drum stem and both annotation levels, sorted by full-mix duration
ascending then name. With `--tracks 11` this is the complete 11-track MIREX test
split; the committed manifest records exactly those tracks.

```bash
BASE=$RUNNER_TEMP/mdb
ROOT=$BASE/data/extracted/MDBDrums-b29e2d63c3a023506f4bf353c5b2e8a558eed135

"$BASE/venv-demucs/bin/python" research/mdb-drums/build_manifest.py \
  --root "$ROOT" --tracks 11 --output research/mdb-drums/output/mdb-manifest.json
"$BASE/venv-demucs/bin/python" -m drum_bench validate-manifest \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$ROOT" --verify-files
```

The manifest stores relative paths and SHA-256 checksums only. `--root` points
at the extracted dataset outside the checkout. The official archive is 1.5 GB;
where a runner cannot fetch it in one bounded command, the same pinned commit's
individual files (mix, drum stem, annotations, multi-track metadata and STEMS)
can be fetched directly from `raw.githubusercontent.com` at that commit. Both
paths are the same pinned publication, not a mirror.

## Environment

The two pinned environments are the same as the BabySlakh baseline; see
[`research/baseline/README.md`](../baseline/README.md) for the exact install
commands. This task additionally needs `soundfile` in the Demucs venv and
`soxr`/`pytest` in the ADTOF venv.

## Run

The 11-track run takes ~8 minutes on four CPU threads, longer than one command
budget, so run `--track` groups into separate JSON files and merge them.

```bash
# Model-free alignment and production diagnostics (all tracks)
"$BASE/venv-demucs/bin/python" research/mdb-drums/diagnose_alignment.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$ROOT" \
  --multitrack-root "$ROOT/MDB Drums/audio/multi-tracks" \
  --output research/mdb-drums/output/mdb-alignment-production.json \
  --markdown research/mdb-drums/output/mdb-alignment-production.md

# Baseline chunk (repeat with other --track groups)
"$BASE/venv-demucs/bin/python" research/mdb-drums/run_mdb_baseline.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$ROOT" \
  --track MusicDelta_Hendrix --track MusicDelta_Punk \
  --demucs-python "$BASE/venv-demucs/bin/python" \
  --adtof-python "$BASE/venv-adtof/bin/python" \
  --adtof-root "$BASE/ADTOF" \
  --multitrack-root "$ROOT/MDB Drums/audio/multi-tracks" \
  --work-dir "$BASE/work-mdb" --overlap 0.1 \
  --output "$BASE/chunks/chunk1.json"

# Merge chunks and recompute aggregate/pooled metrics
"$BASE/venv-demucs/bin/python" research/mdb-drums/merge_results.py \
  "$BASE"/chunks/chunk*.json \
  --output research/mdb-drums/output/mdb-baseline.json \
  --markdown research/mdb-drums/output/mdb-baseline.md
```

`--overlap 0.1` is below Demucs' 0.25 default to keep CPU runtime bounded; it is
recorded, not hidden. `--reuse-cache` reuses existing separation/ADTOF outputs in
the work directory for diagnosis only. `--multitrack-root` enables the
production diagnosis against the published STEMS.

## Checks

```bash
# Annotation mapping unit tests (synthetic rows, no dataset content)
cd research/mdb-drums && "$BASE/venv-demucs/bin/python" -m pytest -q tests

# Parse all 23 tracks and check the published onset total
"$BASE/venv-demucs/bin/python" - "$ROOT" <<'PY'
import sys
from pathlib import Path
from mdb_annotations import events_from_annotations, load_mapping
root = Path(sys.argv[1]) / "MDB Drums"
mapping = load_mapping()
rows = emitted = 0
for class_file in sorted((root / "annotations/class").glob("*.txt")):
    name = class_file.name.removesuffix("_class.txt")
    events, diag = events_from_annotations(
        class_file, root / "annotations/subclass" / f"{name}_subclass.txt", mapping
    )
    rows += diag["rows"]; emitted += len(events)
print({"rows": rows, "emitted": emitted})
PY
```

## Files

| Path | Purpose |
| --- | --- |
| `build_manifest.py` | Deterministic MIREX-test manifest with checksums |
| `mdb_annotations.py` | Class/subclass parsing and merged-taxonomy mapping |
| `mdb_adapter.py` | Local benchmark-style adapter for the gated dataset |
| `run_mdb_baseline.py` | Demucs + ADTOF orchestration and `drum_bench` scoring |
| `diagnose_alignment.py` | Model-free stem alignment and production diagnostics |
| `merge_results.py` | Merge chunked runs and recompute aggregate/pooled metrics |
| `tests/` | Synthetic annotation-mapping and alignment unit tests |
| `output/` | Small manifest and JSON/Markdown results only |
