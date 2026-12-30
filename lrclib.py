"""The parts of the LRCLIB API these tools use: finding lyrics and publishing them."""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from lrc import Song

SERVER = os.environ.get("LRCLIB_SERVER", "https://lrclib.net")
HEADERS = {"User-Agent": "lrclib-word-sync/0.1 (https://github.com/diman9999/lrclib-word-sync)"}
SAME_RECORDING = 2.0  # seconds two recordings of the same length may differ


def ask(path: str, query: dict | None = None, body: dict | None = None, headers: dict | None = None, method: str | None = None):
    url = f"{SERVER}/api/{path}" + ("?" + urllib.parse.urlencode(query) if query else "")
    data = json.dumps(body).encode("utf-8") if body is not None else None
    extra = {"Content-Type": "application/json"} if data else {}
    for attempt in range(4):
        request = urllib.request.Request(url, data=data, headers={**HEADERS, **extra, **(headers or {})}, method=method)
        try:
            with urllib.request.urlopen(request, timeout=30) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            if err.code != 429 or attempt == 3:
                raise
            wait = err.headers.get("Retry-After", "")
            time.sleep(int(wait) if wait.isdigit() else 5 * (attempt + 1))


def same(ours: str, theirs: str | None) -> bool:
    """Same name; what stands in brackets, such as "(2017 Remaster)", does not count."""
    a, b = (re.sub(r"[\W_]+", "", re.sub(r"[(\[].*?[)\]]", "", x or "").lower()) for x in (ours, theirs))
    return bool(a) and a == b


def find(song: Song) -> dict | None:
    """The LRCLIB record of this recording that has line-synced lyrics, as new as LRCLIB tells."""
    record = _find(song)
    if record and not record.get("hasWordSync"):
        # LRCLIB repeats its answers for up to a day. By number a record is asked for less often,
        # so that answer is usually newer, but not always: it can be a repeated one as well.
        newest = ask(f"get/{record['id']}")
        if newest and newest.get("syncedLyrics"):
            return newest
    return record


def _find(song: Song) -> dict | None:
    names = {"artist_name": song.artist, "track_name": song.title}
    exact = ask("get", {**names, "duration": round(song.duration)})
    if exact and exact.get("syncedLyrics"):
        return exact
    near = [
        item for item in ask("search", names) or []
        if item.get("syncedLyrics") and same(song.title, item.get("trackName")) and same(song.artist, item.get("artistName"))
        and abs(float(item.get("duration") or 0) - song.duration) <= SAME_RECORDING
    ]
    return min(near, key=lambda item: abs(item["duration"] - song.duration), default=None)


def synced_lyrics(song: Song, most: int = 6) -> list[str]:
    """The different line-synced lyrics LRCLIB has for this recording, the closest match first."""
    first = find(song)
    near = [
        item for item in ask("search", {"artist_name": song.artist, "track_name": song.title}) or []
        if item.get("syncedLyrics") and same(song.title, item.get("trackName")) and same(song.artist, item.get("artistName"))
        and abs(float(item.get("duration") or 0) - song.duration) <= SAME_RECORDING
    ]
    found: dict[str, str] = {}
    for item in ([first] if first else []) + near:
        words = re.sub(r"[\W_]+", " ", re.sub(r"\[[\d:.]+\]|<[\d:.]+>", "", item["syncedLyrics"])).lower().strip()
        if words:
            found.setdefault(words, item["syncedLyrics"])
    return list(found.values())[:most]


def _search(prefix: str, target: bytes, first: int, step: int, found) -> None:
    base = hashlib.sha256(prefix.encode())
    nonce = first
    while not found.value:
        for nonce in range(nonce, nonce + step * 50_000, step):
            attempt = base.copy()
            attempt.update(b"%d" % nonce)
            if attempt.digest() <= target:
                found.value = nonce + 1  # zero means "not yet"
                return
        nonce += step


def solve(prefix: str, target: str) -> str:
    """LRCLIB asks for some computing instead of an account, so that nobody floods it."""
    goal = bytes.fromhex(target)
    workers = max(1, (os.cpu_count() or 2) // 2)
    found = multiprocessing.Value("Q", 0, lock=False)
    jobs = [multiprocessing.Process(target=_search, args=(prefix, goal, n, workers, found), daemon=True) for n in range(workers)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if not found.value:
        raise RuntimeError("could not solve LRCLIB's challenge")
    return str(found.value - 1)


def publish(song: Song, lyricsfile: str) -> None:
    challenge = ask("request-challenge", method="POST")
    nonce = solve(challenge["prefix"], challenge["target"])
    ask(
        "publish",
        body={
            "trackName": song.title, "artistName": song.artist, "albumName": song.album,
            "duration": song.duration, "lyricsfile": lyricsfile,
        },
        headers={"X-Publish-Token": f"{challenge['prefix']}:{nonce}"},
    )
