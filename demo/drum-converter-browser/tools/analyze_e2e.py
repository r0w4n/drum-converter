#!/usr/bin/env python3
"""Score an e2e_mdb.mjs run against MDB Drums ground truth.

Reads the report JSON produced by ``tools/e2e_mdb.mjs`` plus the MDB mixture,
drum stem and annotations, then reports:

* separation SI-SDR for the estimated drums and drumless signals (raw primary,
  cross-correlation aligned auxiliary), residual drum energy and non-drum LSD;
* MIDI structural summary and per-instrument precision/recall/F1 at +/-50 ms
  for the drum-stem and mixture MIDI, against the MDB annotations;
* velocity provenance (the demo writes a fixed velocity, MDB has no truth).

Run with a Python that has numpy (the Open-Unmix venv works), from the
repository root, with ``PYTHONPATH=benchmark:research/mdb-drums``:

    python demo/drum-converter-browser/tools/analyze_e2e.py \
      --report /tmp/e2e/report.json \
      --mixture "/tmp/mdb/MDB Drums/audio/full_mix/MusicDelta_Gospel_MIX.wav" \
      --drums "/tmp/mdb/MDB Drums/audio/drum_only/MusicDelta_Gospel_Drum.wav" \
      --class-file "/tmp/mdb/MDB Drums/annotations/class/MusicDelta_Gospel_class.txt" \
      --subclass-file "/tmp/mdb/MDB Drums/annotations/subclass/MusicDelta_Gospel_subclass.txt" \
      --output /tmp/e2e/metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from drum_bench.audio import Audio
from drum_bench.events import GM_DRUM_MAP, DrumEvent
from drum_bench.metrics import evaluate_separation, evaluate_transcription, si_sdr
from mdb_annotations import events_from_annotations, load_mapping


def load_audio(path: str | Path) -> np.ndarray:
    data, rate = sf.read(str(path), always_2d=True, dtype="float32")
    if rate != 44100:
        raise SystemExit(f"expected 44.1 kHz, got {rate} for {path}")
    return data.T  # (channels, frames)


def mono(samples: np.ndarray) -> np.ndarray:
    return samples.mean(axis=0) if samples.shape[0] > 1 else samples[0]


def trim(*arrays: np.ndarray) -> list[np.ndarray]:
    length = min(array.shape[-1] for array in arrays)
    return [array[..., :length] for array in arrays]


def lag_samples(reference: np.ndarray, estimate: np.ndarray, max_seconds: float = 0.05) -> int:
    """Cross-correlation lag (samples) that best aligns estimate to reference.

    Positive means the estimate is delayed relative to the reference.
    """

    limit = int(max_seconds * 44100)
    reference = reference - reference.mean()
    estimate = estimate - estimate.mean()
    size = 1 << int(np.ceil(np.log2(reference.size + estimate.size)))
    cross = np.fft.irfft(np.fft.rfft(reference, size) * np.conj(np.fft.rfft(estimate, size)), size)
    lags = np.arange(-limit, limit + 1)
    values = np.array([cross[lag % size] for lag in lags])
    return int(lags[int(np.argmax(values))])


def align(estimate: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    if lag > 0:  # estimate delayed: drop its head, drop reference tail
        return estimate[lag:], np.arange(estimate.size - lag)
    if lag < 0:
        return estimate[:lag], np.arange(-lag, estimate.size)
    return estimate, np.arange(estimate.size)


def aligned_si_sdr(reference: np.ndarray, estimate: np.ndarray, lag: int) -> tuple[float | None, int]:
    shifted, index = align(estimate, lag)
    return si_sdr(reference[index], shifted), lag


def read_variable_length(buffer: bytes, offset: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = buffer[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, offset


def parse_midi(path: str | Path) -> dict:
    """Minimal Standard MIDI File parser for the demo's format-1 drum track."""

    buffer = Path(path).read_bytes()
    assert buffer[:4] == b"MThd", "not a MIDI file"
    header_length = int.from_bytes(buffer[4:8], "big")
    fmt = int.from_bytes(buffer[8:10], "big")
    tracks = int.from_bytes(buffer[10:12], "big")
    division = int.from_bytes(buffer[12:14], "big")
    offset = 8 + header_length
    notes = []
    tempos = []
    for _ in range(tracks):
        assert buffer[offset : offset + 4] == b"MTrk", "missing MTrk"
        length = int.from_bytes(buffer[offset + 4 : offset + 8], "big")
        end = offset + 8 + length
        cursor = offset + 8
        tick = 0
        running = None
        while cursor < end:
            delta, cursor = read_variable_length(buffer, cursor)
            tick += delta
            status = buffer[cursor]
            if status & 0x80:
                cursor += 1
                if status < 0xF0:
                    running = status
            else:
                status = running
            if status == 0xFF:
                meta = buffer[cursor]
                cursor += 1
                size, cursor = read_variable_length(buffer, cursor)
                payload = buffer[cursor : cursor + size]
                cursor += size
                if meta == 0x51:
                    tempos.append((tick, int.from_bytes(payload, "big")))
                if meta == 0x2F:
                    break
                continue
            kind = status & 0xF0
            data_length = 1 if kind in (0xC0, 0xD0) else 2
            data = buffer[cursor : cursor + data_length]
            cursor += data_length
            if kind == 0x90 and data[1] > 0:
                notes.append({"tick": tick, "pitch": data[0], "velocity": data[1]})
        offset = end
    tempo = tempos[0][1] if tempos else 500000
    seconds_per_tick = tempo / 1e6 / division
    for note in notes:
        note["time"] = note["tick"] * seconds_per_tick
    return {
        "format": fmt,
        "tracks": tracks,
        "division": division,
        "tempo_microseconds": tempo,
        "notes": notes,
    }


def midi_events(notes: list[dict]) -> list[DrumEvent]:
    events = []
    for note in notes:
        instrument = GM_DRUM_MAP.get(note["pitch"])
        if instrument:
            events.append(DrumEvent(onset=note["time"], instrument=instrument, velocity=note["velocity"]))
    return events


def collapse_cymbals(events: list[DrumEvent]) -> list[DrumEvent]:
    """Map ride to crash for the ADTOF-observable auxiliary view.

    ADTOF predicts one merged CY+RD class, so a separate ride reference event
    can never be matched natively. The collapsed view keeps the native scores
    as primary and only removes that taxonomy artefact.
    """

    return [
        DrumEvent(onset=event.onset, instrument="crash" if event.instrument == "ride" else event.instrument)
        for event in events
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--mixture", required=True)
    parser.add_argument("--drums", required=True)
    parser.add_argument("--class-file", required=True)
    parser.add_argument("--subclass-file", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report = json.loads(Path(args.report).read_text())
    run = report["run"]
    if run.get("error"):
        raise SystemExit(f"the browser run failed: {run['error']}")
    downloads = run["downloads"]

    mixture = load_audio(args.mixture)
    drums = load_audio(args.drums)
    drumless = load_audio(downloads["drumless"]["path"])
    mixture, drums, drumless = trim(mixture, drums, drumless)
    mixture_mono, drums_mono, drumless_mono = mono(mixture), mono(drums), mono(drumless)
    estimated_drums = mixture_mono - drumless_mono

    reference_drumless = mixture_mono - drums_mono
    separation = evaluate_separation(
        {"drums": estimated_drums, "drumless": drumless_mono},
        {"drums": drums_mono, "drumless": reference_drumless},
    ).to_dict()

    lag = lag_samples(mixture_mono, drums_mono)
    drums_aligned, _ = aligned_si_sdr(drums_mono, estimated_drums, lag)
    drumless_aligned, _ = aligned_si_sdr(reference_drumless, drumless_mono, lag)
    separation["alignment"] = {
        "mixture_vs_drum_stem_lag_samples": lag,
        "mixture_vs_drum_stem_lag_ms": lag / 44.1,
        "drums_si_sdr_aligned_aux": drums_aligned,
        "drumless_si_sdr_aligned_aux": drumless_aligned,
        "protocol": "cross-correlation over +/-50 ms; positive means the drum stem is delayed; raw values are primary",
    }

    reference_events, annotation_diagnostics = events_from_annotations(
        args.class_file, args.subclass_file, load_mapping()
    )

    transcription = {}
    for view, name in (("drumsMidi", "drum_stem"), ("mixtureMidi", "mixture")):
        midi = parse_midi(downloads[view]["path"])
        events = midi_events(midi["notes"])
        native = evaluate_transcription(events, reference_events)
        collapsed = evaluate_transcription(
            collapse_cymbals(events), collapse_cymbals(reference_events)
        )
        metrics = native.to_dict()
        metrics["collapsed_cymbal_view"] = {
            "note": "auxiliary only: ADTOF merges crash and ride into CY+RD, so ride reference events are mapped to crash",
            "metrics": collapsed.to_dict(),
        }
        velocities = sorted({note["velocity"] for note in midi["notes"]})
        metrics["midi"] = {
            "format": midi["format"],
            "tracks": midi["tracks"],
            "division": midi["division"],
            "notes": len(midi["notes"]),
            "instrument_aware": bool(events) and len({event.instrument for event in events}) > 1,
            "pitches": sorted({note["pitch"] for note in midi["notes"]}),
            "velocities": velocities,
            "velocity_source": "fixed" if len(velocities) == 1 else "estimated",
            "duration_seconds": max((note["time"] for note in midi["notes"]), default=0.0),
        }
        transcription[name] = metrics

    result = {
        "track": Path(args.mixture).stem.removesuffix("_MIX"),
        "audio_seconds": mixture.shape[-1] / 44100,
        "browser": {
            "timing": run["timing"],
            "separation_summary": run["separationSummary"],
            "onset_summary": run["onsetSummary"],
            "heap": run["heap"],
            "downloads": {
                name: {"path": entry["path"], "bytes": entry["bytes"]}
                for name, entry in downloads.items()
            },
        },
        "network": {
            "requests": len(report["network"]["requests"]),
            "external": report["network"]["external"],
            "requests_with_body": report["network"]["withBody"],
            "methods": report["network"]["methods"],
        },
        "separation": separation,
        "transcription": transcription,
        "annotations": annotation_diagnostics,
        "reference_events": len(reference_events),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
