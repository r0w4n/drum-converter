# E-GMD Onsets and Frames drums contract

Research-only contract, mapping and comparison harness for the E-GMD
Onsets and Frames drums ONNX export. Nothing here is product code and no
weights or audio are committed.

The dated record is
[`docs/research/records/2026-12-22-egmd-onsets-frames-vs-adtof.md`](../../docs/research/records/2026-12-22-egmd-onsets-frames-vs-adtof.md).

## Pinned provenance

| Item | Pin | Terms |
| --- | --- | --- |
| Magenta source | `magenta/magenta` commit `c15687ebd1c1cc12658cd468c737d3c24c02b918` (main, 2026-12-22) | Apache-2.0 code, per the ONNX `NOTICE.md` |
| Checkpoint | E-GMD drums `model.ckpt-569400` (`onsets_frames_transcription`), archive 25,658,703 bytes, SHA-256 `09765ae0ff19c7d769a3c20e158eba3b9cd279429b02e498b1e911d16f82e2c0` | The archive states no licence of its own. Apache-2.0 covers the Magenta code, not the weights; the ONNX `NOTICE.md` claim is not upstream evidence |
| Checkpoint members | `model.ckpt-569400.data-00000-of-00001` (27,793,012 B) `6312cd6f8e29ee6f21f4a763822d554f46393e0e336812ba4a8cb324d2e8b0b5`; `.index` (2,713 B) `475ca21993e102d52e2e6c7066b598b9b9e9a097bfb2fa6b770d40eedaa6139a`; `.meta` (3,640,417 B) `e36105b27c17f2367292682df825b8ad16eb887ccad465bbb5ddf955ef75d422` | Verified by `verify_checkpoint.py`; the manifest `checkpoint` file is SHA-256 `c4afc7e992f63a290fc9b061bc36582eb08db5f4c10f8b79971982217f039a2b` |
| ONNX export | `thebluescreen/oaf-drums-onnx`, repo commit `771fd5529062b9f6f0b58f01cc4b9819db046f4a` | Model card declares `apache-2.0`; that is a card claim, not upstream weight evidence. The repository returned HTTP 404 on 2026-12-22, so independent numerical reproduction is unmeasured |
| ONNX file | `oaf_drums.onnx`, 5,966,247 bytes, SHA-256 `23d4b05ce7e9715bdb4396823d68bc886e8a958fa9f6266c0f7132b78098b521` | Same card claim; verified locally before load |
| Export tool | `Sillybit-io/audio-to-midi-app`, `scripts/drums/` | Repository URL returned HTTP 404 on 2026-12-22, so converter terms and source are unverified |
| Training data | Expanded Groove MIDI Dataset (E-GMD), 444 hours | CC BY 4.0 per the ONNX `NOTICE.md`; E-GMD derives from Groove MIDI |

The Magenta commit is `main` and the project publishes no release tag used here.
The checkpoint archive's bytes are pinned and verified, but its permission and
the converter terms are **not** settled by the model card or the code licence.
E-GMD's CC BY 4.0 covers the data, not the weights or the code. The checkpoint
was downloaded to a temporary directory for hashing and is not committed.

## Contract

- Input `waveform`: `[1, samples]` float32, mono, 44.1 kHz, values in `[-1, 1]`,
  at least 2049 samples.
- Outputs `onset_probs` and `velocity`: `[1, samples // 441 + 1, 8]` at 100 fps.
- Column order is `36, 38, 48, 42, 51, 53, 49, 75` (kick, snare, tom, hi-hat,
  ride, ride bell/cowbell, crash, clave). It is **not** ascending pitch order.
- A hit is `onset_prob > 0.5`; velocity is `int(clip(v, 0, 1) * 127)`.
- Frame `i` is `i / 100` s as a package convention. The pinned ONNX graph
  (verified by SHA-256) uses a 1024-sample reflect pad, a 2048-sample periodic
  Hann STFT at hop 441, 250 mel bins, log10 dB and an 80 dB floor. The graph's
  1025x250 mel matrix matches the HTK mel filters implied by the Magenta
  parameters (250 bins, fmin 30, fmax 22050, n_fft 2048) with librosa's default
  Slaney area normalisation to float32 rounding (max absolute difference
  3.4e-9); `check_mel.py` records that comparison. The hop matches the Magenta
  `drums` config's `hop_length=441` but not the `spec_hop_length=512` that
  `data.wav_to_spec` reads, and the converter repository is unreachable, so hop
  provenance remains unconfirmed.

The measured graph emitted raw velocity below 0 and above 1, so clipping is
required. Missing velocity stays `null`; it is never turned into 0.

## Commands

```bash
# Stdlib contract tests (30 tests).
python3 -m unittest discover -s research/oaf-drums/tests -p 'test_oaf_contract.py' -v

# Optional checkpoint provenance check. The archive is ~24.5 MiB and is never
# committed; without it the script prints SKIP and exits 0.
tmp=$(mktemp -d)
curl -fsSL -o "$tmp/e-gmd_checkpoint.zip" \
  https://storage.googleapis.com/magentadata/models/onsets_frames_transcription/e-gmd_checkpoint.zip
python3 research/oaf-drums/verify_checkpoint.py \
  --archive "$tmp/e-gmd_checkpoint.zip" \
  --output research/oaf-drums/output/2026-12-22-oaf-checkpoint-provenance.json
rm -rf "$tmp"

# Deterministic event-fixture comparison (writes the committed JSON).
python3 research/oaf-drums/compare_oaf_adtof.py \
  --output research/oaf-drums/output/2026-12-22-oaf-adtof-fixture-comparison.json

# Optional real-graph probe. Needs numpy + onnxruntime and a cached ONNX file;
# weights are not in the repository. Without them it prints SKIP and exits 0.
python3 research/oaf-drums/run_onnx.py \
  --model /path/to/oaf_drums.onnx \
  --output research/oaf-drums/output/2026-12-22-oaf-drums-onnx-probe.json

# Optional mel filterbank comparison. Needs numpy + onnx and the same cached
# ONNX file; without them it prints SKIP and exits 0.
python3 research/oaf-drums/check_mel.py \
  --model /path/to/oaf_drums.onnx \
  --output research/oaf-drums/output/2026-12-22-oaf-mel-filterbank-check.json
```

Both probes refuse a file whose size or SHA-256 differs from the pin above.

## What the offline evidence shows

- On the deterministic 2 s fixture the graph returned 201 frames for 88,200
  samples (`88200 // 441 + 1`) for both outputs, and two runs were bit-exact.
- Column order is a real hazard: assigning columns in ascending pitch order
  swaps ride and crash, shifts ride bell, and swaps hi-hat and tom. In the event
  fixture the detailed ride/crash macro F1 falls from 0.392857 to 0.2 while the
  common five-class view still looks plausible.
- The graph's mel matrix matches HTK spacing with Slaney area normalisation
  (max absolute difference 3.4e-9); Slaney spacing differs by 0.083 and HTK
  without area normalisation by 0.995, so the match is discriminative. The hop
  (441 in the graph versus `spec_hop_length=512` in `data.wav_to_spec`) is still
  unconfirmed.
- The checkpoint archive, its manifest and all three `model.ckpt-569400`
  members match their pinned size and SHA-256 values. This proves byte identity
  of the payload, not its licence or accuracy.
- Pitch 53 is ambiguous between ride bell and cowbell, so bell truth is
  excluded from scoring rather than guessed.
- Chunked inference is **not** parity-equivalent: at 0.5 s chunks all 204
  compared frames differed by more than 1e-5 (max onset difference 0.3235).
  Single-pass inference is the reference.
- ADTOF emits one merged cymbal class, so it cannot be scored for ride versus
  crash; that detailed row is reported as a merged view, not a model failure.
- On one CPU runner the probe process peaked at 93.223 MiB RSS (19.199 MiB added
  after the session loaded) and took 0.0240 s for a 2 s single pass (real-time
  factor 0.012). These are single-run order-of-magnitude numbers, not a latency
  guarantee, and they exclude audio decode, browser and UI cost.

## Limitations

- The ONNX probe uses synthetic click/noise audio, not drum music, so its
  onset and velocity values are contract evidence only.
- The event comparison uses hand-written deterministic charts, not model
  output. Real identical-stem OAF-versus-ADTOF metrics, disjoint E-GMD/Groove
  evaluation, browser cost and corrected-chart burden are unmeasured here.
- Only one CPU runtime was probed; its memory and timing are single-run values, and no browser, WebGPU or device was exercised. Real corrected-chart burden needs a user study.
- E-GMD derives from Groove MIDI, so overlapping Groove performances cannot
  count as independent evidence.
- The checkpoint archive states no licence. Weight redistribution rights remain
  unverified even though the bytes are pinned. The ONNX source and converter
  repositories both returned HTTP 404 on 2026-12-22, so an independent ONNX
  reproduction is unmeasured rather than attempted with a doomed install.
