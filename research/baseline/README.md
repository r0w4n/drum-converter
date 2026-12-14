# BabySlakh separation + transcription baseline

Research-only scripts for the first real-model baseline described in
[`docs/research/records/`](../../docs/research/records/). Nothing here is product
code, and no audio, weights or dataset archives are committed.

The baseline runs the merged `drum_bench` harness with:

- **Separation:** Demucs `htdemucs` (pinned by `research/demucs/requirements-cpu.txt`).
- **Transcription:** ADTOF `Frame_RNN` / `adtofAll` / fold 0 at commit
  `b3968fb332f69b65ee07c089fc62f436503755db` (pinned by
  `research/adtof/requirements.lock.txt`).
- **Dataset:** a bounded, deterministic subset of the 16 kHz BabySlakh release
  (Zenodo record 4603870, CC BY 4.0).

## Environment

Heavy environments and data stay outside the checkout, e.g. under
`$RUNNER_TEMP/baseline`.

```bash
BASE=$RUNNER_TEMP/baseline

# Benchmark + Demucs
python3 -m venv "$BASE/venv-demucs"
"$BASE/venv-demucs/bin/pip" install -U pip setuptools wheel
"$BASE/venv-demucs/bin/pip" install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.15.0+cpu torchaudio==2.11.1+cpu
"$BASE/venv-demucs/bin/pip" install -r benchmark/requirements.lock.txt
"$BASE/venv-demucs/bin/pip" install demucs==4.0.1 soundfile==0.14.0
"$BASE/venv-demucs/bin/pip" install -e benchmark

# Benchmark + ADTOF (see research/adtof/README.md for the madmom source build)
git clone https://github.com/MZehren/ADTOF.git "$BASE/ADTOF"
git -C "$BASE/ADTOF" checkout b3968fb332f69b65ee07c089fc62f436503755db
python3 -m venv "$BASE/venv-adtof"
"$BASE/venv-adtof/bin/pip" install -U pip setuptools wheel
"$BASE/venv-adtof/bin/pip" install tensorflow==2.22.0 tf_keras==2.22.0 \
  librosa==1.0.1 numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 \
  matplotlib==3.11.2 pretty_midi==0.2.11.post0 mir_eval==0.8.2 jellyfish==1.3.0 \
  pyunpack==0.3 ffmpeg-python==0.2.0 beautifulsoup4==4.15.0 soundfile==0.14.0
"$BASE/venv-adtof/bin/pip" install "setuptools<81" "cython<4"
"$BASE/venv-adtof/bin/pip" install --no-build-isolation \
  "madmom @ git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"
"$BASE/venv-adtof/bin/pip" install -e benchmark
```

## Dataset and manifest

The BabySlakh archive is 882,818,115 B with SHA-256
`6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` (Zenodo MD5
`311096dc2bde7d61c97e930edbfc7f78`). It is downloaded to the cache, verified and
extracted there; nothing is written into the checkout.

```bash
curl -L -o "$BASE/data/babyslakh_16k.tar.gz" \
  https://zenodo.org/api/records/4603870/files/babyslakh_16k.tar.gz/content
sha256sum "$BASE/data/babyslakh_16k.tar.gz"
tar xzf "$BASE/data/babyslakh_16k.tar.gz" -C "$BASE/data/extracted"

"$BASE/venv-demucs/bin/python" research/baseline/build_manifest.py \
  --root "$BASE/data/extracted/babyslakh_16k" --tracks 3 \
  --output "$BASE/babyslakh-manifest.json"

"$BASE/venv-demucs/bin/python" -m drum_bench validate-manifest \
  --manifest "$BASE/babyslakh-manifest.json" \
  --root "$BASE/data/extracted/babyslakh_16k" --verify-files
```

The 20-track release has no official split, so the manifest policy is recorded
in `selection`: tracks are sorted numerically, only tracks with exactly one drum
source are kept, and the first three are used (`Track00001`–`Track00003`). This
matches the practical subset used by the benchmark-framework record.

## Run

```bash
"$BASE/venv-demucs/bin/python" research/baseline/run_baseline.py \
  --manifest "$BASE/babyslakh-manifest.json" \
  --root "$BASE/data/extracted/babyslakh_16k" \
  --demucs-python "$BASE/venv-demucs/bin/python" \
  --adtof-python "$BASE/venv-adtof/bin/python" \
  --adtof-root "$BASE/ADTOF" \
  --work-dir "$BASE/work" \
  --output research/baseline/output/babyslakh-baseline.json \
  --markdown research/baseline/output/babyslakh-baseline.md
```

Use `--track Track00001` to run one track at a time; each track can take minutes
on CPU, so a bounded single-track invocation is the intended CI-friendly unit.

## Transcription diagnosis

`diagnose_transcription.py` reuses the same models to explain the
mixture-versus-Demucs-stem F1 drop. It applies one **explicit, configurable
loudness normalisation** to every primary input (mixture, Demucs stem, oracle
stem), dumps the full activation matrices, reports crash-band energy and sweeps
one published per-class threshold at a time. It runs in the ADTOF environment
and writes only small JSON/Markdown results.

`--normalization rms` (the default) scales each input to `--target-dbfs`
(default `-20`). `--normalization lufs` uses an ITU-R BS.1770 meter only when
`pyloudnorm` is installed; it never silently falls back to RMS. `none` records
the measured level without scaling. The requested method, applied method,
meter, target, scale factor, input/output level and clipped-sample count are
recorded per variant and per track in the result provenance.

```bash
"$BASE/venv-adtof/bin/python" research/baseline/diagnose_transcription.py \
  --manifest "$BASE/babyslakh-manifest.json" \
  --root "$BASE/data/extracted/babyslakh_16k" \
  --demucs-python "$BASE/venv-demucs/bin/python" \
  --adtof-python "$BASE/venv-adtof/bin/python" \
  --adtof-root "$BASE/ADTOF" --work-dir "$BASE/work-diag" --overlap 0.1 \
  --normalization rms --target-dbfs -20 \
  --output research/baseline/output/babyslakh-transcription-diagnosis.json \
  --markdown research/baseline/output/babyslakh-transcription-diagnosis.md
```

`--roundtrip-hypothesis` adds a controlled cymbal-loss test that changes one
variable at a time: `mixture_roundtrip`/`oracle_roundtrip` resample 16 kHz ->
44.1 kHz -> 16 kHz, and `demucs_44k` keeps the separated stem at Demucs' native
44.1 kHz rate (written by `separate_demucs.py --keep-model-rate`). Crash-band
energy is measured in one common 4-8 kHz band for every input so the comparison
is like-for-like.

Pass `--reuse-cache` to re-aggregate an existing work directory without
re-running Demucs or ADTOF inference (the cache is invalidated when the variant
set changes).

Unit tests for the normalisation, crash-band and classification helpers:

```bash
python -m pytest -q research/baseline/tests
```

## Files

| Path | Purpose |
| --- | --- |
| `build_manifest.py` | Deterministic bounded BabySlakh manifest with checksums |
| `separate_demucs.py` | htdemucs separation with 16 kHz ↔ 44.1 kHz resampling and timing/RSS |
| `transcribe_adtof.py` | Pinned ADTOF inference, peak picking, GM→benchmark mapping and optional activation dump |
| `run_baseline.py` | Orchestrates both models and scores with `drum_bench` metrics |
| `diagnose_transcription.py` | Normalised level, oracle-stem, crash-band, activation, hypothesis and threshold-sweep diagnosis |
| `loudness.py` | Configurable RMS/LUFS normalisation with explicit provenance |
| `crash_band.py` | Fixed-band high-frequency energy proxy for cymbal loss |
| `tests/` | Unit tests for the normalisation and crash-band helpers |
| `output/` | Small JSON/Markdown results only |

## Mapping and metric notes

- ADTOF's five GM classes map to `kick` (35), `snare` (38), `tom` (47),
  `hihat` (42) and `crash` (49). Its CY+RD class merges ride and crash.
- The native comparison keeps the six-class BabySlakh taxonomy. Auxiliary
  `*_cymbal_collapsed` results project reference ride events onto crash to show
  the size of that taxonomy mismatch; they are not the primary metric.
- ADTOF predicts no velocity, so velocity error is not reported.
- Onset tolerance is the benchmark default ±50 ms.
