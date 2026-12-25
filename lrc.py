"""Enhanced LRC files: reading, writing and turning them into LRCLIB's Lyricsfile."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field

STAMP = r"(\d+):(\d+(?:\.\d+)?)"
LINE_TAG = re.compile(rf"^\[{STAMP}\]")
WORD_TAG = re.compile(rf"<{STAMP}>")
HEADER = re.compile(r"^\[(ar|ti|al|length|re|x-hash):(.*)\]$")
TOOL = "lrclib-word-sync"


@dataclass
class Word:
    text: str  # with the space after it
    start_ms: int
    end_ms: int | None = None


@dataclass
class Line:
    start_ms: int
    text: str
    words: list[Word] = field(default_factory=list)
    end_ms: int | None = None


@dataclass
class Song:
    artist: str
    title: str
    album: str
    duration: float  # seconds


def to_ms(minutes: str, seconds: str) -> int:
    return int(minutes) * 60_000 + round(float(seconds) * 1000)


def stamp(seconds: float) -> str:
    minutes, cs = divmod(round(max(0.0, seconds) * 100), 6000)
    return f"{minutes:02d}:{cs // 100:02d}.{cs % 100:02d}"


def parse_line(start_ms: int, rest: str) -> Line:
    """`<00:01.00>Hold <00:01.40>on<00:02.00>`: a tag with no word after it ends the word before."""
    tags = list(WORD_TAG.finditer(rest))
    if not tags:
        return Line(start_ms, rest.strip())
    line = Line(start_ms, "")
    for tag, following in zip(tags, tags[1:] + [None]):
        at = to_ms(*tag.groups())
        text = rest[tag.end(): following.start() if following else len(rest)]
        if text.strip():
            line.words.append(Word(text, at))
        elif line.words:
            line.words[-1].end_ms = at
            line.words[-1].text += text
    if line.words:
        line.words[-1].text = line.words[-1].text.rstrip()
        line.end_ms = line.words[-1].end_ms
    line.text = "".join(w.text for w in line.words)
    return line


def parse(raw: str) -> list[Line]:
    lines: list[Line] = []
    for row in raw.lstrip("\ufeff").splitlines():
        row = row.strip()
        starts = []
        while (m := LINE_TAG.match(row)) is not None:
            starts.append(to_ms(*m.groups()))
            row = row[m.end():]
        lines += [parse_line(start, row) for start in starts]
    lines.sort(key=lambda line: line.start_ms)
    return lines


def body_hash(text: str) -> str:
    body = "\n".join(row for row in text.splitlines() if not HEADER.match(row))
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:12]


def with_header(song: Song, body: str) -> str:
    minutes, seconds = divmod(round(song.duration), 60)
    return (
        f"[ar:{song.artist}]\n[ti:{song.title}]\n[al:{song.album}]\n[length:{minutes:02d}:{seconds:02d}]\n"
        f"[re:{TOOL}]\n[x-hash:{body_hash(body)}]\n{body}\n"
    )


def header(raw: str) -> dict[str, str]:
    return {m.group(1): m.group(2).strip() for row in raw.splitlines() if (m := HEADER.match(row.strip()))}


def song_of(raw: str) -> Song | None:
    tags = header(raw)
    if not all(tags.get(key) for key in ("ar", "ti", "length")):
        return None
    minutes, _, seconds = tags["length"].partition(":")
    return Song(tags["ar"], tags["ti"], tags.get("al", ""), int(minutes) * 60 + float(seconds or 0))


def edited_by_hand(path: str) -> bool:
    """Files the aligner wrote carry a hash of their body; a different body means hand edits."""
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    return header(text).get("x-hash") != body_hash(text)


def problems(lines: list[Line], duration: float) -> list[str]:
    """What must be fixed before other people see these lyrics."""
    found = []
    sung = [line for line in lines if line.text]
    timed = [line for line in sung if line.words]
    if not sung:
        return ["there are no lyrics in the file"]
    if len(timed) < 0.8 * len(sung):
        found.append(f"only {len(timed)} of {len(sung)} lines have word times (80% are needed)")
    for n, (line, following) in enumerate(zip(lines, lines[1:] + [None]), 1):
        times = [line.start_ms] + [t for w in line.words for t in (w.start_ms, w.end_ms) if t is not None]
        if times != sorted(times):
            found.append(f"line {n} goes back in time: {line.text}")
        if line.words and following and line.words[-1].start_ms > following.start_ms:
            found.append(f"line {n} runs into the next one: {line.text}")
        if times[-1] > duration * 1000 + 2000:
            found.append(f"line {n} is after the end of the song: {line.text}")
    return found


def lyricsfile(song: Song, lines: list[Line]) -> str:
    """The YAML LRCLIB stores. Strings are written as JSON, which YAML reads as they are."""
    text = lambda value: json.dumps(value, ensure_ascii=False)
    out = [
        "version: '1.0'",
        "metadata:",
        f"  title: {text(song.title)}",
        f"  artist: {text(song.artist)}",
        *([f"  album: {text(song.album)}"] if song.album else []),
        f"  duration_ms: {round(song.duration * 1000)}",
        "  instrumental: false",
        "lines:",
    ]
    for line, following in zip(lines, lines[1:] + [None]):
        out += [f"- text: {text(line.text)}", f"  start_ms: {line.start_ms}"]
        end = line.end_ms or (following.start_ms if following else None)
        if end is not None:
            out.append(f"  end_ms: {end}")
        if line.words:
            out.append("  words:")
        for word in line.words:
            out += [f"  - text: {text(word.text)}", f"    start_ms: {word.start_ms}"]
            if word.end_ms is not None:
                out.append(f"    end_ms: {word.end_ms}")
    out.append(f"plain: {text(chr(10).join(line.text for line in lines).strip())}")
    return "\n".join(out) + "\n"
