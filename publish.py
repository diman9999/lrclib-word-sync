"""Publishes word-synced lyrics on LRCLIB, one song at a time.

  python publish.py "lyrics/Artist - Title.lrc" --check    only looks for problems, sends nothing
  python publish.py "lyrics/Artist - Title.lrc"            checks, asks you, then publishes

Publishing is public and cannot be undone: anyone can publish a newer version, but nobody can
delete one. Listen to the whole song with these lyrics before you answer "yes".
"""
from __future__ import annotations

import argparse
import sys

import lrc
import lrclib


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--check", action="store_true", help="only check the file, send nothing")
    ap.add_argument("--replace", action="store_true", help="publish although LRCLIB has word times for this song")
    ap.add_argument("--artist")
    ap.add_argument("--title")
    ap.add_argument("--album")
    ap.add_argument("--duration", type=float, help="length of the recording in seconds")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")

    with open(args.file, encoding="utf-8") as fh:
        raw = fh.read()
    song = lrc.song_of(raw)
    if song is None:
        if not (args.artist and args.title and args.duration):
            sys.exit("The file does not say which song it is: give --artist, --title, --album and --duration.")
        song = lrc.Song(args.artist, args.title, args.album or "", args.duration)
    song.artist, song.title = args.artist or song.artist, args.title or song.title
    song.album, song.duration = args.album or song.album, args.duration or song.duration

    lines = lrc.parse(raw)
    wrong = lrc.problems(lines, song.duration)
    if wrong:
        sys.exit("Fix these first:\n" + "\n".join(f"  - {text}" for text in wrong))

    record = lrclib.find(song)
    if record:
        # The names of the record the lyrics are for, so that this becomes its newest version.
        song = lrc.Song(record["artistName"], record["trackName"], record.get("albumName") or "", record["duration"])
    timed = sum(bool(line.words) for line in lines)
    print(f"{song.artist} - {song.title}\n  album:  {song.album or '(none)'}\n  length: {song.duration:.0f} s")
    print(f"  lines:  {timed} of {sum(bool(line.text) for line in lines)} with word times")
    print("  LRCLIB: " + ("a new song" if not record else "has word times already" if record.get("hasWordSync") else "has the lines, without word times"))
    if not song.album:
        sys.exit("LRCLIB needs an album: add --album.")
    if args.check:
        print("Nothing is wrong with the file. Nothing was sent.")
        return
    if record and record.get("hasWordSync") and not args.replace:
        sys.exit("Somebody timed these words already. Compare by ear; if yours are better, add --replace.")

    if input("Did you listen to the whole song with these lyrics, and do they fit? [yes/no] ").strip().lower() != "yes":
        sys.exit("Nothing was sent.")
    print("Working on LRCLIB's challenge, this can take a minute...")
    lrclib.publish(song, lrc.lyricsfile(song, lines))
    print("Published. Players can take up to a day to show it: LRCLIB keeps its answers for that long.")


if __name__ == "__main__":
    main()
