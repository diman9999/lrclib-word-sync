"""Times the words of the songs on a Navidrome server (or another one with the Subsonic API).

  python navidrome.py login            asks for address, user and password, once
  python navidrome.py run              works until you stop it: Ctrl+C, or close the window
  python navidrome.py run --limit 5    only five songs, to try it out
  python navidrome.py run --hours 6    stops by itself
  python navidrome.py status           what is done so far

It asks LRCLIB first and downloads only songs whose lyrics have line times but no word times,
one at a time, and deletes each one afterwards. Stopping is safe at any moment: the next run
goes on where this one ended. Nothing is changed on the server and nothing is published.

The results are in server-lyrics/:
  ready/   everything agrees with LRCLIB; still listen before you publish
  check/   something does not: another version of the song, or words that are hard to hear
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import hashlib
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

import lrc
import lrclib

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "server-lyrics")
WORK = os.path.join(tempfile.gettempdir(), "lrclib-word-sync")
CREDENTIAL = "lrclib-word-sync/navidrome"
READABLE = {"flac", "mp3", "ogg", "opus", "wav"}  # others are converted by the server
PAGE = 500
VIA_SOULBEET = "/api/navidrome-proxy"  # where Soulbeet passes requests on to its Navidrome
LONGEST = 15 * 60  # seconds; longer ones are mixes and concerts


class ServerError(Exception):
    pass


# ---------------------------------------------------------------- password


class _Credential(ctypes.Structure):
    _fields_ = [
        ("Flags", ctypes.c_uint32), ("Type", ctypes.c_uint32), ("TargetName", ctypes.c_wchar_p),
        ("Comment", ctypes.c_wchar_p), ("LastWritten", ctypes.c_uint32 * 2), ("BlobSize", ctypes.c_uint32),
        ("Blob", ctypes.POINTER(ctypes.c_char)), ("Persist", ctypes.c_uint32), ("AttributeCount", ctypes.c_uint32),
        ("Attributes", ctypes.c_void_p), ("TargetAlias", ctypes.c_wchar_p), ("UserName", ctypes.c_wchar_p),
    ]


def clipboard() -> str:
    user, kernel = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
    user.GetClipboardData.restype = kernel.GlobalLock.restype = ctypes.c_void_p
    if not user.OpenClipboard(None):
        return ""
    try:
        handle = user.GetClipboardData(13)  # Unicode text
        at = kernel.GlobalLock(ctypes.c_void_p(handle)) if handle else None
        if not at:
            return ""
        try:
            return ctypes.wstring_at(at)
        finally:
            kernel.GlobalUnlock(ctypes.c_void_p(handle))
    finally:
        user.CloseClipboard()


def read_password(prompt: str, key=None, paste=clipboard) -> str:
    """Shows a star for every character. getpass shows nothing and takes Ctrl+V for a character."""
    if key is None:
        import msvcrt

        key = msvcrt.getwch
    print(prompt, end="", flush=True)
    typed = ""
    while True:
        char = key()
        if char in "\r\n":
            print()
            return typed
        if char == "\x03":
            raise KeyboardInterrupt
        if char in "\x00\xe0":  # arrows and the like come as two characters
            key()
        elif char == "\b":
            if typed:
                typed = typed[:-1]
                print("\b \b", end="", flush=True)
        else:
            more = paste().strip("\r\n") if char == "\x16" else char if char.isprintable() else ""
            typed += more
            print("*" * len(more), end="", flush=True)


def save_login(login: dict, name: str = CREDENTIAL) -> None:
    """Keeps the login in the Windows Credential Manager, encrypted for this Windows user."""
    blob = json.dumps(login).encode("utf-8")
    buffer = ctypes.create_string_buffer(blob, len(blob))
    entry = _Credential(Type=1, TargetName=name, BlobSize=len(blob), Persist=2, UserName=login["user"],
                        Blob=ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)))
    api = ctypes.WinDLL("advapi32", use_last_error=True)
    if not api.CredWriteW(ctypes.byref(entry), 0):
        raise ctypes.WinError(ctypes.get_last_error())


def load_login(name: str = CREDENTIAL) -> dict | None:
    keys = ("NAVIDROME_URL", "NAVIDROME_USER", "NAVIDROME_PASSWORD")
    if all(os.environ.get(key) for key in keys):
        return dict(zip(("url", "user", "password"), (os.environ[key] for key in keys)))
    if os.name != "nt":
        return None
    api = ctypes.WinDLL("advapi32", use_last_error=True)
    found = ctypes.POINTER(_Credential)()
    if not api.CredReadW(ctypes.c_wchar_p(name), 1, 0, ctypes.byref(found)):
        return None
    try:
        return json.loads(ctypes.string_at(found.contents.Blob, found.contents.BlobSize))
    finally:
        api.CredFree.argtypes = [ctypes.c_void_p]
        api.CredFree(found)


# ---------------------------------------------------------------- server


def at_home(host: str) -> bool:
    if host == "localhost" or host.endswith((".local", ".lan", ".home.arpa", ".ts.net")) or "." not in host and ":" not in host:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    # 100.64.0.0/10 is what Tailscale uses; it encrypts by itself
    return address.is_private or address.is_loopback or address in ipaddress.ip_network("100.64.0.0/10")


def clean_url(url: str) -> str:
    url = url.strip()
    url = (url if "://" in url else "https://" + url).rstrip("/")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ServerError("That is not the address of a server.")
    if parts.scheme == "http" and not at_home(parts.hostname):
        raise ServerError("Use https:// for a server on the internet: http would send the login unprotected.")
    # The address bar of a browser shows https://server/app/#/album/...
    return re.sub(r"/app$", "", urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", "")))


def refusal(exc: urllib.error.HTTPError) -> str:
    """Who refused, and why, as far as the answer tells. Never repeats what was sent."""
    text = " ".join(re.sub(r"<(script|style).*?</\1>|<[^>]+>", " ", exc.read(20_000).decode("utf-8", "replace"), flags=re.S).split())
    who = exc.headers.get("Server") or "unknown"
    return f"HTTP {exc.code} at {urllib.parse.urlsplit(exc.url).path}, answered by: {who}. It says: {text[:200] or '(nothing)'}"


@dataclass
class Track:
    id: str
    song: lrc.Song
    suffix: str


class Server:
    def __init__(self, login: dict) -> None:
        self.url, self.user, self._password = clean_url(login["url"]), login["user"], login["password"]

    def _open(self, call: str, timeout: float, **params):
        """The login travels in the body, so that it does not end up in the logs of a server.
        Soulbeet takes it only in the address, as its own players send it: the password is hashed there too."""
        salt = secrets.token_hex(8)
        token = hashlib.md5((self._password + salt).encode("utf-8")).hexdigest()  # what Subsonic asks for
        fields = {"u": self.user, "t": token, "s": salt, "v": "1.16.1", "c": "lrclib-word-sync", "f": "json", **params}
        url, data = f"{self.url}/rest/{call}", urllib.parse.urlencode(fields)
        if self.url.endswith(VIA_SOULBEET):
            url, data = f"{url}?{data}", None
        request = urllib.request.Request(url, data=data.encode() if data else None,
                                         headers={**lrclib.HEADERS, "Accept": "*/*"})  # says who is asking
        return urllib.request.urlopen(request, timeout=timeout)

    def ask(self, call: str, **params) -> dict:
        with self._open(call, 60, **params) as resp:
            raw = resp.read()
        try:
            answer = json.loads(raw)["subsonic-response"]
        except (ValueError, KeyError, TypeError):
            raise ServerError("This address does not answer like Navidrome.") from None
        if answer.get("status") != "ok":
            raise ServerError(answer.get("error", {}).get("message", "The server refused."))
        return answer

    def tracks(self):
        """Every song on the server; an empty search finds them all."""
        offset = 0
        while True:
            page = self.ask("search3", query="", artistCount=0, albumCount=0, songCount=PAGE, songOffset=offset)
            songs = page.get("searchResult3", {}).get("song", [])
            for item in songs:
                name = lambda key: " ".join(str(item.get(key) or "").split())
                yield Track(str(item["id"]), lrc.Song(name("artist"), name("title"), name("album"),
                                                      float(item.get("duration") or 0)), name("suffix").lower())
            if len(songs) < PAGE:
                return
            offset += PAGE

    def download(self, track: Track, folder: str) -> str:
        convert = track.suffix not in READABLE
        path = os.path.join(folder, "song." + ("mp3" if convert else track.suffix))
        params = {"format": "mp3", "maxBitRate": 320} if convert else {"format": "raw"}
        with self._open("stream", 120, id=track.id, **params) as resp, open(path, "wb") as fh:
            if "json" in (resp.headers.get("Content-Type") or ""):  # errors come as an answer, not as a song
                raise ServerError("the server does not give out this song")
            shutil.copyfileobj(resp, fh)
        return path


def reach(login: dict) -> dict:
    """The login with the address that answers: that of Navidrome, or of the Soulbeet in front of it."""
    try:
        Server(login).ask("ping")
        return login
    except urllib.error.HTTPError as exc:
        if exc.code != 405 or login["url"].endswith(VIA_SOULBEET):
            raise
    through = {**login, "url": login["url"] + VIA_SOULBEET}  # 405 is how Soulbeet answers here
    Server(through).ask("ping")
    return through


# ---------------------------------------------------------------- journal


class Journal:
    """One line per finished song, written at once, so that stopping never loses more than one."""

    def __init__(self, path: str) -> None:
        self.path, self.done = path, {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for row in fh:
                    try:
                        entry = json.loads(row)
                        self.done[entry["id"]] = entry
                    except (ValueError, KeyError):
                        pass  # the computer went off in the middle of a line

    def add(self, track: Track, result: str, note: str = "", file: str = "") -> None:
        entry = {"id": track.id, "artist": track.song.artist, "title": track.song.title, "result": result,
                 "note": note, "file": file, "at": time.strftime("%Y-%m-%d %H:%M")}
        self.done[track.id] = entry
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        torn = False
        if os.path.exists(self.path) and os.path.getsize(self.path):
            with open(self.path, "rb") as fh:
                fh.seek(-1, os.SEEK_END)
                torn = fh.read(1) != b"\n"
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            if torn:  # do not glue this entry to the rest of a broken one
                fh.write("\n")
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- one song


def _words(lines: list[lrc.Line]) -> list[str]:
    return re.sub(r"[\W_]+", " ", " ".join(line.text for line in lines)).lower().split()


def doubts(body: str, record: dict, duration: float, stats: dict) -> list[str]:
    """Why these lyrics should not be published without a closer look."""
    ours = lrc.parse(body)
    found = lrc.problems(ours, duration)
    a, b = ([line for line in lines if line.text] for lines in (ours, lrc.parse(record["syncedLyrics"])))
    if _words(a) != _words(b):
        found.append("the text differs from the record on LRCLIB")
    elif len(a) == len(b):
        off = [(x.start_ms - y.start_ms) / 1000 for x, y in zip(a, b)]
        if abs(statistics.median(off)) > 0.6:
            found.append(f"the song is {statistics.median(off):+.1f} s away from LRCLIB, maybe another version")
        elif max(map(abs, off)) > 1.5:
            found.append(f"a line is {max(off, key=abs):+.1f} s away from LRCLIB")
    if abs(float(record.get("duration") or 0) - duration) > 1.5:
        found.append("the length differs from the record on LRCLIB")
    if stats["voiced"] < 0.85:
        found.append(f"voice under only {stats['voiced']:.0%} of the words")
    if stats["confirmed"] < 0.5:
        found.append("the timestamps could not be confirmed")
    return found


def target(folder: str, track: Track) -> str:
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", f"{track.song.artist} - {track.song.title}")[:150].rstrip(". ")
    path = os.path.join(folder, name + ".lrc")
    if os.path.exists(path):  # the same song on another album
        path = os.path.join(folder, f"{name} [{re.sub(r'[^0-9A-Za-z]', '', track.id)[:8]}].lrc")
    return path


class Timer:
    """The slow part. Loads the models only when the first song needs them."""

    def __init__(self) -> None:
        self.align = self.aligner = None

    def __call__(self, path: str, song: lrc.Song, raws: list[str]) -> tuple[str, dict]:
        if self.align is None:
            import align

            align.CACHE = os.path.join(WORK, "cache")
            self.align, self.aligner = align, align.Aligner()
        texts = [[self.align.Line(line.start_ms / 1000, line.text) for line in lrc.parse(raw)] for raw in raws]
        chosen = self.align.best_text(path, texts, "htdemucs", self.aligner)
        return self.align.align_track(path, texts[chosen], 0.01, "htdemucs", self.aligner)


def length_of(path: str) -> float:
    import soundfile

    return soundfile.info(path).duration


def do_song(server: Server, track: Track, timer, out: str) -> tuple[str, str, str]:
    """(result, note, file). Raises OSError when a server cannot be reached."""
    song = track.song
    if not (song.artist and song.title):
        return "skipped", "no artist or title", ""
    if not 30 <= song.duration <= LONGEST:
        return "skipped", "too short or too long", ""
    record = lrclib.find(song)
    if not record:
        return "no lyrics", "", ""
    if record.get("hasWordSync"):
        return "has word times", "", ""
    raws = lrclib.synced_lyrics(song)
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    try:
        path = server.download(track, WORK)
        try:
            length = length_of(path)
            if abs(length - song.duration) > 3:
                return "failed", f"the file has {length:.0f} s instead of {song.duration:.0f} s", ""
            body, stats = timer(path, song, raws)
        except (RuntimeError, ValueError) as exc:  # a broken file must not stop the rest
            if "out of memory" in str(exc):  # a game needs the graphics card: not the fault of this song
                raise OSError("the memory of the graphics card is full") from None
            return "failed", str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__, ""
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
    why = doubts(body, record, length, stats)
    result = "check" if why else "ready"
    os.makedirs(os.path.join(out, result), exist_ok=True)
    file = target(os.path.join(out, result), track)
    song = lrc.Song(song.artist, song.title, song.album, length)
    with open(file + ".part", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(lrc.with_header(song, body))
    os.replace(file + ".part", file)
    return result, "; ".join(why[:3]), os.path.relpath(file, out)


# ---------------------------------------------------------------- running


def be_gentle() -> None:
    """Lets every other program go first, and keeps the computer from falling asleep meanwhile."""
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)  # below normal
        kernel.SetThreadExecutionState(ctypes.c_uint32(0x80000001))  # until this program ends
    else:
        os.nice(10)


def only_one() -> socket.socket:
    """Holds a local port while running: two at once would spoil each other's files."""
    lock = socket.socket()
    try:
        lock.bind(("127.0.0.1", 47816))
    except OSError:
        sys.exit("It is running already, in another window.")
    return lock


TIMED = ("ready", "check", "failed")


def work(server: Server, journal: Journal, timer, out: str, limit: int | None, hours: float | None,
         rest: float, again: bool, sleep=time.sleep) -> collections.Counter:
    counts: collections.Counter = collections.Counter()
    ends = time.monotonic() + hours * 3600 if hours else None
    known = {key for key, entry in journal.done.items() if not again or entry["result"] in ("ready", "check")}
    for track in server.tracks():
        if track.id in known:
            continue
        if ends and time.monotonic() >= ends or limit and sum(counts[r] for r in TIMED) >= limit:
            break
        began = time.time()
        for wait in (30, 120, 600, None):
            try:
                result, note, file = do_song(server, track, timer, out)
                break
            except (OSError, ServerError) as exc:  # no network, a restarting server or a busy graphics card
                if isinstance(exc, ServerError) or isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 404):
                    result, note, file = "failed", str(exc), ""
                    break
                if wait is None:
                    raise ServerError(f"It did not work for too long ({exc}). Start it again later.") from None
                print(f"  waiting: {exc}. Trying again in {wait} s", flush=True)
                sleep(wait)
        journal.add(track, result, note, file)
        counts[result] += 1
        if result in TIMED:
            print(f"{time.strftime('%H:%M')}  {result:<7}{track.song.artist} - {track.song.title}"
                  f"  ({time.time() - began:.0f} s{', ' + note if note else ''})", flush=True)
            sleep(rest)
        elif sum(counts.values()) % 50 == 0:
            print(f"{time.strftime('%H:%M')}  looked at {sum(counts.values())} songs", flush=True)
    return counts


def report(counts: collections.Counter) -> str:
    names = {"ready": "ready", "check": "to check", "has word times": "had word times already",
             "no lyrics": "without line times on LRCLIB", "skipped": "skipped", "failed": "failed"}
    return "\n".join(f"  {counts[key]:>6}  {name}" for key, name in names.items() if counts[key]) or "  nothing yet"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("login", help="save address, user and password")
    sub.add_parser("status", help="what is done so far")
    run = sub.add_parser("run", help="work until stopped")
    run.add_argument("--limit", type=int, help="stop after this many downloaded songs")
    run.add_argument("--hours", type=float, help="stop after this many hours")
    run.add_argument("--rest", type=float, default=10, help="seconds of rest after every song (default: 10)")
    run.add_argument("--again", action="store_true", help="look again at songs that had no lyrics or failed")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    journal = Journal(os.path.join(OUT, "journal.jsonl"))

    if args.command == "status":
        print(report(collections.Counter(entry["result"] for entry in journal.done.values())))
        return
    if args.command == "login":
        if os.name != "nt":
            sys.exit("Set NAVIDROME_URL, NAVIDROME_USER and NAVIDROME_PASSWORD instead.")
        try:
            url = clean_url(input("Address of the server: "))
        except ServerError as exc:
            sys.exit(str(exc))
        while True:
            login = {"url": url, "user": input("User: ").strip(),
                     "password": read_password("Password (a star for every character, Ctrl+V works): ")}
            try:
                login = reach(login)
                break
            except ServerError as exc:
                print(f"\n{exc}. That was the user \"{login['user']}\" and a password of "
                      f"{len(login['password'])} characters. Try again, or close the window.\n")
            except OSError as exc:
                sys.exit(f"That did not work: {refusal(exc) if isinstance(exc, urllib.error.HTTPError) else exc}\n"
                         "Nothing was saved.")
        save_login(login)
        through = " through Soulbeet" if login["url"].endswith(VIA_SOULBEET) else ""
        print(f"It works{through}. The login is saved in the Windows Credential Manager.")
        return

    login = load_login()
    if not login:
        sys.exit("First run: python navidrome.py login")
    lock = only_one()
    be_gentle()
    counts: collections.Counter = collections.Counter()
    before = len(journal.done)
    print("Working. Press Ctrl+C or close this window to stop.\n", flush=True)
    try:
        work(Server(login), journal, Timer(), OUT, args.limit, args.hours, args.rest, args.again)
        new = len(journal.done) > before or args.again
        print("\nFinished." if new else "\nNothing new on the server: every song was looked at before. Look again: run --again")
    except KeyboardInterrupt:
        print("\nStopped. The next run goes on from here.")
    except (ServerError, OSError) as exc:
        print(f"\nStopped: {exc}")
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
        lock.close()
    counts.update(entry["result"] for entry in list(journal.done.values()))
    print(f"{len(journal.done) - before} songs looked at now. All together:\n{report(counts)}")


if __name__ == "__main__":
    main()
