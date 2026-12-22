"""Unit tests for the dependency-free MIDI tempo integration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import midi_timing


def _variable_length(value: int) -> bytes:
    bytes_ = [value & 0x7F]
    value >>= 7
    while value:
        bytes_.insert(0, (value & 0x7F) | 0x80)
        value >>= 7
    return bytes(bytes_)


def _midi_with_two_tempos() -> bytes:
    track = b"".join(
        [
            b"\x00\xff\x51\x03\x07\xa1\x20",  # 500000 us per quarter at tick 0
            b"\x83\x60\xff\x51\x03\x03\xd0\x90",  # 250000 us per quarter at tick 480
            b"\x83\x60\x99\x26\x64",  # note-on at tick 960
            b"\x00\x89\x26\x00",  # note-off
            b"\x00\xff\x2f\x00",
        ]
    )
    header = b"MThd" + (6).to_bytes(4, "big") + b"\x00\x01\x00\x01\x01\xe0"
    return header + b"MTrk" + len(track).to_bytes(4, "big") + track


class TempoIntegrationTest(unittest.TestCase):
    def test_every_tempo_change_is_integrated(self) -> None:
        tempos = [(480, 250000), (0, 500000)]  # deliberately unsorted
        self.assertAlmostEqual(midi_timing.seconds_at_tick(tempos, 480, 0), 0.0)
        self.assertAlmostEqual(midi_timing.seconds_at_tick(tempos, 480, 480), 0.5)
        self.assertAlmostEqual(midi_timing.seconds_at_tick(tempos, 480, 960), 0.75)
        # Reading only the first tempo would give 1.0 s here.
        self.assertNotAlmostEqual(midi_timing.seconds_at_tick(tempos, 480, 960), 1.0)

    def test_default_tempo_before_the_first_event(self) -> None:
        tempos = [(480, 250000)]
        self.assertAlmostEqual(
            midi_timing.seconds_at_tick(tempos, 480, 240),
            240 * 500000 / 1e6 / 480,
        )

    def test_parse_midi_reports_the_full_tempo_map(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "two-tempos.mid"
            path.write_bytes(_midi_with_two_tempos())
            parsed = midi_timing.parse_midi(path)
        self.assertEqual(len(parsed["notes"]), 1)
        self.assertAlmostEqual(parsed["notes"][0]["time"], 0.75)
        self.assertEqual(
            parsed["tempo_map"],
            [
                {"tick": 0, "microsecondsPerQuarter": 500000},
                {"tick": 480, "microsecondsPerQuarter": 250000},
            ],
        )


if __name__ == "__main__":
    unittest.main()
