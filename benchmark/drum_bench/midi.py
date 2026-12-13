"""Minimal Standard MIDI File support for drum note events.

Only what the benchmark needs is implemented: format 0/1 files, running
status, note-on/note-off (including note-on with velocity 0), tempo changes and
the GM percussion map. SysEx and other meta events are skipped safely. This is
intentionally small so the core benchmark has no MIDI dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .events import DrumEvent, GM_DRUM_MAP


class MidiError(ValueError):
    pass


def _read_varlen(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    for _ in range(4):
        if offset >= len(data):
            raise MidiError("truncated variable-length quantity")
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, offset
    raise MidiError("variable-length quantity longer than 4 bytes")


def _parse_track(data: bytes, tempo_map: list[tuple[int, int]], ticks_per_beat: int) -> list[tuple[int, int, int, int]]:
    """Return raw note tuples ``(tick, key, velocity, duration_ticks)``."""

    notes: list[tuple[int, int, int, int]] = []
    offset = 0
    tick = 0
    running_status: int | None = None
    open_notes: dict[tuple[int, int], tuple[int, int]] = {}
    while offset < len(data):
        delta, offset = _read_varlen(data, offset)
        tick += delta
        if offset >= len(data):
            raise MidiError("truncated track event")
        status = data[offset]
        if status & 0x80:
            offset += 1
            if status < 0xF0:
                running_status = status
        elif running_status is not None:
            status = running_status
        else:
            raise MidiError("running status without a previous status byte")

        if status == 0xFF:  # meta
            if offset >= len(data):
                raise MidiError("truncated meta event")
            meta_type = data[offset]
            offset += 1
            length, offset = _read_varlen(data, offset)
            payload = data[offset : offset + length]
            if len(payload) != length:
                raise MidiError("truncated meta payload")
            offset += length
            if meta_type == 0x51 and length == 3:
                micros_per_beat = int.from_bytes(payload, "big")
                tempo_map.append((tick, micros_per_beat))
            continue
        if status in (0xF0, 0xF7):  # sysex
            length, offset = _read_varlen(data, offset)
            offset += length
            continue
        if status in (0xF1, 0xF3):
            offset += 1
            continue
        if status == 0xF2:
            offset += 2
            continue

        event_type = status & 0xF0
        channel = status & 0x0F
        if event_type in (0xC0, 0xD0):
            offset += 1
            continue
        if offset + 1 >= len(data):
            raise MidiError("truncated channel event")
        data1, data2 = data[offset], data[offset + 1]
        offset += 2
        if event_type == 0x90 and data2 > 0:
            open_notes[(channel, data1)] = (tick, data2)
        elif event_type == 0x80 or (event_type == 0x90 and data2 == 0):
            start = open_notes.pop((channel, data1), None)
            if start is not None:
                notes.append((start[0], data1, start[1], tick - start[0]))
    return notes


def _tick_to_seconds(tick: int, tempo_map: list[tuple[int, int]], ticks_per_beat: int) -> float:
    tempo_map = sorted(tempo_map)
    seconds = 0.0
    last_tick = 0
    tempo = 500_000  # 120 BPM default
    for change_tick, micros in tempo_map:
        if change_tick > tick:
            break
        seconds += (change_tick - last_tick) / ticks_per_beat * (tempo / 1_000_000.0)
        last_tick = change_tick
        tempo = micros
    seconds += (tick - last_tick) / ticks_per_beat * (tempo / 1_000_000.0)
    return seconds


@dataclass
class MidiNotes:
    events: list[DrumEvent]
    ignored_keys: dict[int, int]

    def instruments(self) -> set[str]:
        return {event.instrument for event in self.events}


def load_drum_midi(path: str | Path, velocity: bool = True) -> MidiNotes:
    """Parse a MIDI file into canonical drum events.

    ``velocity`` chooses whether MIDI velocities are attached. For MIDI-derived
    datasets they are ground truth ``from_midi``; for models that do not predict
    velocity, callers should keep ``None``.
    """

    data = Path(path).read_bytes()
    if data[:4] != b"MThd":
        raise MidiError("not a Standard MIDI File (missing MThd)")
    header_length = int.from_bytes(data[4:8], "big")
    if header_length < 6 or len(data) < 8 + header_length:
        raise MidiError("truncated MIDI header")
    _, track_count, division = (
        int.from_bytes(data[8:10], "big"),
        int.from_bytes(data[10:12], "big"),
        int.from_bytes(data[12:14], "big"),
    )
    if division & 0x8000:
        raise MidiError("SMPTE time division is not supported")
    ticks_per_beat = division
    offset = 8 + header_length
    tempo_map: list[tuple[int, int]] = [(0, 500_000)]
    raw_notes: list[tuple[int, int, int, int]] = []
    for _ in range(track_count):
        if data[offset : offset + 4] != b"MTrk":
            raise MidiError("expected MTrk chunk")
        length = int.from_bytes(data[offset + 4 : offset + 8], "big")
        track = data[offset + 8 : offset + 8 + length]
        if len(track) != length:
            raise MidiError("truncated MIDI track")
        raw_notes.extend(_parse_track(track, tempo_map, ticks_per_beat))
        offset += 8 + length

    events: list[DrumEvent] = []
    ignored: dict[int, int] = {}
    for tick, key, vel, _duration in raw_notes:
        instrument = GM_DRUM_MAP.get(key)
        if instrument is None:
            ignored[key] = ignored.get(key, 0) + 1
            continue
        events.append(
            DrumEvent(
                onset=_tick_to_seconds(tick, tempo_map, ticks_per_beat),
                instrument=instrument,
                velocity=vel if velocity else None,
            )
        )
    events.sort(key=lambda event: (event.onset, event.instrument))
    return MidiNotes(events=events, ignored_keys=ignored)


def _varlen(value: int) -> bytes:
    if value < 0:
        raise ValueError("negative delta")
    chunks = [value & 0x7F]
    value >>= 7
    while value:
        chunks.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(chunks))


def write_drum_midi(path: str | Path, events: list[DrumEvent], ticks_per_beat: int = 480, bpm: float = 120.0) -> None:
    """Write a minimal format-0 MIDI file (used by fixtures and tests)."""

    reverse: dict[str, int] = {}
    for key, name in GM_DRUM_MAP.items():
        reverse.setdefault(name, key)
    seconds_per_tick = 60.0 / bpm / ticks_per_beat

    body = bytearray()
    last_tick = 0
    for event in sorted(events, key=lambda item: item.onset):
        key = reverse.get(event.instrument)
        if key is None:
            raise ValueError(f"no GM key for {event.instrument}")
        tick = int(round(event.onset / seconds_per_tick))
        velocity = event.velocity if event.velocity is not None else 100
        body += _varlen(max(0, tick - last_tick))
        body += bytes((0x99, key, max(1, min(127, velocity))))
        body += _varlen(1)
        body += bytes((0x89, key, 0))
        last_tick = tick + 1
    body += _varlen(0) + bytes((0xFF, 0x2F, 0x00))
    track = b"MTrk" + len(body).to_bytes(4, "big") + bytes(body)
    header = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") + (1).to_bytes(2, "big") + ticks_per_beat.to_bytes(2, "big")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(header + track)
