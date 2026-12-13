#!/usr/bin/env python3
"""Run the pinned ADTOF Frame_RNN checkpoint on an audio file.

This is a research harness, not product code. It loads the pretrained model from
the pinned ADTOF checkout, runs frame-wise inference, applies the published
per-class peak-picking thresholds and writes a MIDI file plus a text summary.

Velocity is *not* predicted by ADTOF: the network emits one activation per
instrument class per frame. MIDI notes therefore get a fixed velocity, and any
velocity in the product must be estimated separately.

Usage (from the repository root, with ADTOF on PYTHONPATH):
    TF_USE_LEGACY_KERAS=1 python run_inference.py AUDIO OUT_DIR
"""
import os
import sys

import numpy as np

from adtof.model.model import Model
from adtof.model.peakPicking import PeakPicking
from adtof.model.track import Track

LABELS = [35, 38, 47, 42, 49]  # BD, SD, TT, HH, CY+RD (General MIDI)
LABEL_TEXT = ["BD", "SD", "TT", "HH", "CY+RD"]


def main(audio_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    model, hparams = Model.modelFactory(modelName="Frame_RNN", scenario="adtofAll", fold=0)
    assert model.weightLoadedFlag, "pretrained weights were not loaded"

    track = Track(audio_path, **hparams)
    activations = model.predict(track, **hparams)  # shape (frames, 5)

    pp = PeakPicking()
    pp.setParameters(**hparams)
    onsets = pp.predict([activations], **hparams)[0]

    # Raw activations are kept as text so no binary artifacts enter the repo.
    np.savetxt(os.path.join(out_dir, "activations.csv"), activations, delimiter=",", fmt="%.6f")

    lines = [
        f"audio: {audio_path}",
        f"frames: {activations.shape[0]} (100 fps)",
        f"peak thresholds: {hparams['peakThreshold']}",
        f"activation max per class: {np.round(activations.max(axis=0), 4).tolist()}",
        f"activation mean per class: {np.round(activations.mean(axis=0), 4).tolist()}",
        "",
        "detected onsets (seconds, GM pitch, class):",
    ]
    for pitch, times in onsets.items():
        for t in times:
            lines.append(f"  {t:8.3f}  {pitch:3d}  {LABEL_TEXT[LABELS.index(pitch)]}")
    summary = "\n".join(lines) + "\n"

    # MIDI mapping: GM drum pitches, fixed velocity because ADTOF has no velocity head.
    try:
        import pretty_midi

        midi = pretty_midi.PrettyMIDI()
        drum = pretty_midi.Instrument(program=0, is_drum=True, name="ADTOF")
        for pitch, times in onsets.items():
            for t in times:
                drum.notes.append(pretty_midi.Note(velocity=100, pitch=pitch, start=t, end=t + 0.05))
        midi.instruments.append(drum)
        midi.write(os.path.join(out_dir, "transcription.mid"))
        summary += "\nwrote transcription.mid (velocity=100 fixed)\n"
    except ImportError:
        summary += "\npretty_midi unavailable; skipped MIDI\n"

    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(summary)
    print(summary)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        raise SystemExit(2)
    main(sys.argv[1], sys.argv[2])
