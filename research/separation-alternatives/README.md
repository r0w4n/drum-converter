# Separation alternatives - browser viability probe

Bounded investigation for issue #39: can a separation model other than Demucs
`htdemucs` deliver usable drum separation in a browser with materially lower
size, latency and memory? This directory holds the scripts and small text logs;
the dated record is
[`docs/research/records/2026-12-14-separation-alternatives-browser-viability.md`](../../docs/research/records/2026-12-14-separation-alternatives-browser-viability.md).

No model is adopted by this work, and Demucs remains the reference candidate.

## Result in one line

Open-Unmix (`umxhq`) is the only shortlisted candidate with a verified,
permissive weight licence and a working ONNX/WASM path: its drums core model is
35.6 MB, loads in ~0.9 s, runs in ~88 ms (single-thread WASM) and needs
~134 MB WASM memory, but its measured drum separation is worse than Demucs on
both the shared synthetic clip (drums SI-SDR 12.06 dB vs 19.08 dB) and the three
MDB Drums tracks (-12.22 dB vs -10.58 dB). Cost figures compare the one-target
Open-Unmix core model with Demucs's four-stem graph.

## Scripts

| Script | Purpose |
| --- | --- |
| `make_test_signal.py` | Mirror of `research/demucs/make_test_signal.py` (same 3 s clip, seed 1234) |
| `separate_openunmix.py` | Run `umxhq`, write stems, record wall time / peak RSS / params |
| `analyze_separation.py` | Same SI-SDR / residual-drum metrics as the Demucs record |
| `export_onnx.py` | Export the drums core model to ONNX, measure CPU parity/time/size, write browser fixtures |
| `evaluate_mdb_openunmix.py` | Run `umxhq` on the licensed MDB Drums tracks and score with the same `drum_bench` metrics as the Demucs MDB baseline |
| `browser/` | `onnxruntime-web` WASM probe (page, runner, pinned `package.json`) |

Logs in `logs/` are the measured JSON outputs. Weights, ONNX models, audio and
`node_modules` stay in `RUNNER_TEMP` and are never committed.

## Reproduce

```bash
python -m venv venv
venv/bin/pip install -r requirements.lock.txt
export TORCH_HOME=/tmp/openunmix-weights       # weights download from Zenodo

venv/bin/python make_test_signal.py --out-dir /tmp/openunmix-signal
venv/bin/python separate_openunmix.py --signal-dir /tmp/openunmix-signal \
  --out-dir /tmp/openunmix-run --json-out logs/openunmix-separation.json
venv/bin/python analyze_separation.py --signal-dir /tmp/openunmix-signal \
  --stems-dir /tmp/openunmix-run --json-out logs/openunmix-separation-metrics.json
venv/bin/python export_onnx.py --signal-dir /tmp/openunmix-signal \
  --work-dir /tmp/openunmix-onnx --json-out logs/openunmix-onnx.json

# browser probe (outside the checkout)
cp -r browser /tmp/openunmix-browser && cd /tmp/openunmix-browser
npm install && cp /tmp/openunmix-onnx/{openunmix-drums.onnx,input.bin,reference.bin,meta.json} .
MODEL=openunmix-drums.onnx THREADS=1 node run_openunmix.mjs
```

The `MODEL` environment variable must be set explicitly because some
environments already export a `MODEL` value.

## MDB Drums evaluation

Real-acoustic comparison on MDB Drums (CC BY-NC-SA 4.0, non-commercial research
under ADR-0001; audio stays outside the checkout). The three tracks are the ones
already used by the Demucs MDB baseline. Fetch the pinned GitHub archive
(`CarlSouthall/MDBDrums` commit `b29e2d6`, SHA-256
`e797b2c8548e62433b8dcc2cecf018c23c441ece238b2ab086a6466e34abc0e3`) and extract
it under `$MDB_ROOT`; `Manifest.load` verifies every file SHA-256 against
`research/mdb-drums/output/mdb-manifest.json`.

```bash
MDB_ROOT=/tmp/mdb/MDBDrums-b29e2d6
TORCH_HOME=/tmp/openunmix-weights venv/bin/python evaluate_mdb_openunmix.py \
  --manifest ../mdb-drums/output/mdb-manifest.json --root "$MDB_ROOT" \
  --track MusicDelta_Hendrix --track MusicDelta_Punk --track MusicDelta_Country1 \
  --work-dir /tmp/openunmix-mdb --json-out logs/openunmix-mdb.json
```

The Demucs comparison values are the three matching tracks in
`research/mdb-drums/output/mdb-baseline.json`; both sides use
`drum_bench.metrics`, so the definitions are identical. Raw metrics keep the
dataset's own stem alignment; the aligned drums view is an auxiliary diagnostic
only.

## Licence summary

- Open-Unmix code: MIT (`sigsep/open-unmix-pytorch` LICENSE).
- `umxhq` weights: MIT per the Zenodo record <https://zenodo.org/records/3370489>.
- `umxl` weights are CC BY-NC-SA 4.0 (not used here).
- Training data: MUSDB18-HQ, non-commercial terms. Any product use still needs
  a legal review; see the record.
