"""Dependency-free Standard MIDI timing helpers.

The e2e analyzer used to read only the first tempo event, which silently
mistimed every note after a tempo change. These helpers integrate the whole
tempo map and are importable without numpy, so the timing can be unit tested.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_TEMPO_MICROSECONDS = 500000


def read_variable_length(buffer: bytes, offset: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = buffer[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, offset


def seconds_at_tick(
    tempos: list[tuple[int, int]], division: int, tick: int
) -> float:
    """Elapsed seconds at ``tick`` by integrating every tempo change.

    ``tempos`` is an unsorted list of ``(tick, microseconds_per_quarter)``.
    """

    if tick < 0:
        raise ValueError(f"tick must be >= 0, got {tick}")
    if division <= 0:
        raise ValueError(f"division must be positive, got {division}")
    ordered = sorted(tempos)
    seconds = 0.0
    previous_tick = 0
    tempo = DEFAULT_TEMPO_MICROSECONDS
    for at, value in ordered:
        if at > tick:
            break
        seconds += (at - previous_tick) * tempo / 1e6 / division
        previous_tick = at
        tempo = value
    seconds += (tick - previous_tick) * tempo / 1e6 / division
    return seconds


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
    for note in notes:
        note["time"] = seconds_at_tick(tempos, division, note["tick"])
    return {
        "format": fmt,
        "tracks": tracks,
        "division": division,
        "tempo_microseconds": tempos[0][1] if tempos else DEFAULT_TEMPO_MICROSECONDS,
        "tempo_map": [{"tick": tick, "microsecondsPerQuarter": value} for tick, value in sorted(tempos)],
        "notes": notes,
    }
