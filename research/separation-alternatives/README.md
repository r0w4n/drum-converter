# Separation alternatives - browser viability probe

Bounded investigation for issue #39: can a separation model other than Demucs
`htdemucs` deliver usable drum separation in a browser with materially lower
size, latency and memory? This directory holds the scripts and small text logs;
the dated record is
[`docs/research/records/2026-12-14-separation-alternatives-browser-viability.md`](../../docs/research/records/2026-12-14-separation-alternatives-browser-viability.md).

No model is adopted by this work, and Demucs remains the reference candidate.

## Result in one line

Open-Unmix (`umxhq`) is the only shortlisted candidate with a verified,
permissive weight licence and a working ONNX/WASM path: its drums model is
35.6 MB, loads in ~0.9 s, runs in ~88 ms (single-thread WASM) and needs
~134 MB WASM memory, but its measured drum separation is worse than Demucs on
both the shared synthetic clip (drums SI-SDR 12.06 dB vs 19.08 dB) and the
three-track MDB Drums subset (-12.22 dB vs -10.58 dB); its residual-drum
suppression is also worse, while drumless SI-SDR is close (2.65 dB vs 2.52 dB).

## Scripts

| Script | Purpose |
| --- | --- |
| `make_test_signal.py` | Mirror of `research/demucs/make_test_signal.py` (same 3 s clip, seed 1234) |
| `separate_openunmix.py` | Run `umxhq`, write stems, record wall time / peak RSS / params |
| `analyze_separation.py` | Same SI-SDR / residual-drum metrics as the Demucs record |
| `export_onnx.py` | Export the drums core model to ONNX, measure CPU parity/time/size, write browser fixtures |
| `evaluate_mdb_openunmix.py` | Score Open-Unmix on the three MDB Drums tracks used by the Demucs baseline with the benchmark metrics |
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

# real-acoustic comparison (MDB Drums material stays outside the checkout)
export MDB_ROOT=/tmp/mdb   # dataset root described in research/mdb-drums/README.md
venv/bin/python evaluate_mdb_openunmix.py \
  --manifest ../mdb-drums/output/mdb-manifest.json --root "$MDB_ROOT" \
  --json-out logs/openunmix-mdb-metrics.json

# browser probe (outside the checkout)
cp -r browser /tmp/openunmix-browser && cd /tmp/openunmix-browser
npm install && cp /tmp/openunmix-onnx/{openunmix-drums.onnx,input.bin,reference.bin,meta.json} .
MODEL=openunmix-drums.onnx THREADS=1 node run_openunmix.mjs
```

The `MODEL` environment variable must be set explicitly because some
environments already export a `MODEL` value.

## Licence summary

- Open-Unmix code: MIT (`sigsep/open-unmix-pytorch` LICENSE).
- `umxhq` weights: MIT per the Zenodo record <https://zenodo.org/records/3370489>.
- `umxl` weights are CC BY-NC-SA 4.0 (not used here).
- Training data: MUSDB18-HQ, non-commercial terms. Any product use still needs
  a legal review; see the record.
