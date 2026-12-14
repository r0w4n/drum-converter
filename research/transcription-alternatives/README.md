# Transcription alternatives

Research-only code for comparing permissively licensed drum-transcription
models with the recorded ADTOF baseline. Nothing here is product code. No
weights, audio or dataset annotations are committed.

The measured record is
[`../../docs/research/records/2026-12-14-permissive-drum-transcription-alternative-omnizart.md`](../../docs/research/records/2026-12-14-permissive-drum-transcription-alternative-omnizart.md).

## Files

| File | Purpose |
| --- | --- |
| `evaluate_omnizart.py` | Scores Omnizart MIDI against BabySlakh ground truth with `drum_bench.metrics`, records the taxonomy mapping and pools per-instrument counts and onset errors. |
| `omnizart-metrics.json` | Machine-readable output of the scored run: per-track and pooled metrics, per-instrument P/R/F1, onset errors and the velocity-unavailable reason. |

## Environment

The run used an external Python 3.11 venv under `$BASE` (not the repository's
Python 3.14 benchmark environment) because Omnizart's stable TensorFlow pin
does not support 3.14. Measured versions:

- `omnizart 0.6.3`
- `tensorflow-cpu 2.15.0`, `tf-keras 2.15.0`, `keras 2.15.0`
- `librosa 0.10.1`, `madmom 0.16.1`
- `numpy 1.26.4`, `scipy 1.17.1`, `pretty_midi 0.2.11.post0`, `soundfile 0.14.0`

The Omnizart build imports `pyaudio`; this container has no PortAudio headers
and no root access, so an empty temporary `pyaudio.py` stub was used only for the
build-time import and removed immediately afterwards.

Checkpoint pins (downloaded with `omnizart download-checkpoints`):

| File | SHA-256 |
| --- | --- |
| `drum_keras/saved_model.pb` | `6536f2fd67472cf8fcaea89888410eb6c09b4e3ac72664cb9fffe7441aa6559b` |
| `drum_keras/variables/variables.data-00000-of-00001` | `9e5105215ec8bdee5ebba57c2eef8655a310de99da9f3169b3f857e2185ab464` |
| `drum_keras/variables/variables.index` | `dde6e23dd1a5d2452a8c62cc08ea3e73b8a482d7f285103870587cf0ac958600` |

## Reproduce

```bash
BASE=/home/runner/work/_temp/alt

# Dataset: BabySlakh 16 kHz, Zenodo 4603870, CC BY 4.0
curl -sSL -o "$BASE/data/babyslakh_16k.tar.gz" \
  https://zenodo.org/api/records/4603870/files/babyslakh_16k.tar.gz/content
sha256sum "$BASE/data/babyslakh_16k.tar.gz"   # 6490dc83...
tar xzf "$BASE/data/babyslakh_16k.tar.gz" -C "$BASE/data/extracted"

# Checkpoints into the external venv
"$BASE/venv/bin/omnizart" download-checkpoints

# Official 3-class inference, one MIDI per mixture
for t in Track00001 Track00002 Track00003; do
  TF_CPP_MIN_LOG_LEVEL=2 "$BASE/venv/bin/omnizart" drum transcribe \
    "$BASE/data/extracted/babyslakh_16k/$t/mix.wav" -o "$BASE/out/$t.mid"
done

# Score with the repository benchmark metric code
cd /home/runner/work/drum-converter/drum-converter
PYTHONPATH=benchmark "$BASE/venv/bin/python" \
  research/transcription-alternatives/evaluate_omnizart.py \
  --root "$BASE/data/extracted/babyslakh_16k" \
  --predictions "$BASE/out" \
  --output "$BASE/out/omnizart-metrics.json"
```

## Licence note

Omnizart code is MIT. Its checkpoint has no separate licence or model card, and
its drum training data is the YouTube-derived "Pop" dataset with no documented
licence or public release. Unknown terms are treated as blocking for
distribution, not as permission. BabySlakh is CC BY 4.0 and is only read from
outside the checkout.
