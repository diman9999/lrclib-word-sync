"""Measures how close the word times are to times set by hand, on the open JamendoLyrics songs.

  hf download jamendolyrics/jamendolyrics --repo-type dataset --local-dir jamendolyrics
  python benchmark.py jamendolyrics                   all 79 songs
  python benchmark.py jamendolyrics --language en     only English (also de, es, fr)

Every song is timed twice:
  lines   the way align.py works: with the start of every line as a hint. The hints are made as
          inexact as in real files: the whole song is shifted a little, and every line on its own.
  text    with the words alone and no times at all.

A change to align.py is an improvement if the errors get smaller here, and not only for one song.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from dataclasses import dataclass

import numpy as np

import lrc

LANGUAGES = {"en": "English", "de": "German", "es": "Spanish", "fr": "French"}


@dataclass
class Reference:
    lines: list[list[str]]
    starts: list[list[float]]  # seconds, one per word


def read_reference(words_txt: str, words_csv: str) -> Reference:
    with open(words_txt, encoding="utf-8") as fh:
        words = [row.strip() for row in fh if row.strip()]
    with open(words_csv, encoding="utf-8") as fh:
        times = [(float(row["word_start"]), row["line_end"].strip().lower()) for row in csv.DictReader(fh)]
    if len(words) != len(times):
        raise ValueError(f"{len(words)} words, but {len(times)} times")
    ref = Reference([[]], [[]])
    for word, (start, line_end) in zip(words, times):
        ref.lines[-1].append(word)
        ref.starts[-1].append(start)
        if line_end not in ("", "nan"):
            ref.lines.append([])
            ref.starts.append([])
    if not ref.lines[-1]:
        ref.lines.pop()
        ref.starts.pop()
    return ref


def inexact(starts: list[float], song: str, shift: float, jitter: float) -> list[float]:
    """Line starts as somebody pressing a key would set them; the same ones in every run."""
    rng = random.Random(song)
    whole = rng.uniform(-shift, shift)
    out: list[float] = []
    for start in starts:
        out.append(max(out[-1] if out else 0.0, start + whole + rng.gauss(0, jitter)))
    return out


def errors(ref: Reference, found: list[list[float] | None]) -> np.ndarray:
    """Seconds every word is off (later is positive); NaN for words that got no time."""
    out = []
    for truth, ours in zip(ref.starts, found, strict=True):
        if ours is None:
            out += [np.nan] * len(truth)
        else:
            out += [b - a for a, b in zip(truth, ours, strict=True)]
    return np.array(out)


def summary(off: np.ndarray) -> dict[str, float]:
    """A word without a time counts as a miss in the shares, but has no error to average."""
    away = np.abs(off[~np.isnan(off)])
    return {
        "mean": float(away.mean()) if len(away) else float("nan"),
        "median": float(np.median(away)) if len(away) else float("nan"),
        "within_0.1": float((away <= 0.1).sum() / len(off)),
        "within_0.3": float((away <= 0.3).sum() / len(off)),
        "timed": len(away) / len(off),
    }


def average(songs: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.nanmean([song[key] for song in songs])) for key in songs[0]}


def shown(name: str, s: dict[str, float]) -> str:
    return (f"{name:<14}{s['mean']:>7.2f} s{s['median']:>8.3f} s{s['within_0.1']:>9.0%}"
            f"{s['within_0.3']:>9.0%}{s['timed']:>8.0%}")


def with_lines(align, audio: str, ref: Reference, hints: list[float], args, aligner) -> list[list[float] | None]:
    lines = [align.Line(start, " ".join(words)) for start, words in zip(hints, ref.lines)]
    body, _ = align.align_track(audio, lines, args.min_score, args.model, aligner)
    rows = [line for row in body.splitlines() for line in lrc.parse(row) if line.text]
    return [[word.start_ms / 1000 for word in row.words] if row.words else None for row in rows]


def text_only(align, audio: str, ref: Reference, args, aligner) -> list[list[float] | None]:
    vocals = align.separate_vocals(audio, args.model)
    voice, frame = aligner.emission(vocals)
    full, _ = aligner.emission(align.mix_16k(audio))
    both = align.listen_to_both(voice, full)
    silent = align.silent_frames(align.vocal_envelope(vocals), len(both), frame)
    found = aligner.align_song(both, frame, ref.lines, None, silent)
    return [[word.start for word in words] if words else None for words in found]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="folder with the JamendoLyrics dataset")
    ap.add_argument("--language", choices=LANGUAGES)
    ap.add_argument("--shift", type=float, default=0.5, help="hints: the whole song is off by up to this many seconds")
    ap.add_argument("--jitter", type=float, default=0.25, help="hints: typical seconds a single line is off")
    ap.add_argument("--min-score", type=float, default=0.01, help="as in align.py")
    ap.add_argument("--model", default="htdemucs", help="as in align.py")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")

    import align  # slow to load, and not needed for --help

    with open(os.path.join(args.dataset, "JamendoLyrics.csv"), encoding="utf-8") as fh:
        songs = list(csv.DictReader(fh))
    code = {name: short for short, name in LANGUAGES.items()}
    songs = [song for song in songs if not args.language or code[song["Language"]] == args.language]
    head = f"{'':<14}{'mean':>9}{'median':>10}{'<=0.1 s':>9}{'<=0.3 s':>9}{'timed':>8}"
    print(f"{len(songs)} songs\n{head}")

    aligner, began = align.Aligner(), time.time()
    done: dict[str, dict[str, list]] = {"lines": {}, "text": {}}
    late = []
    for song in songs:
        name, short = os.path.splitext(song["Filepath"])[0], code[song["Language"]]
        audio = os.path.join(args.dataset, "subsets", short, "mp3", song["Filepath"])
        ref = read_reference(
            os.path.join(args.dataset, "lyrics", f"{name}.words.txt"),
            os.path.join(args.dataset, "annotations", "words", f"{name}.csv"),
        )
        hints = inexact([line[0] for line in ref.starts], name, args.shift, args.jitter)
        off = errors(ref, with_lines(align, audio, ref, hints, args, aligner))
        late.append(np.nanmedian(off))
        print(f"{short} {name}")
        for mode, result in (("lines", off), ("text", errors(ref, text_only(align, audio, ref, args, aligner)))):
            scores = summary(result)
            done[mode].setdefault(short, []).append(scores)
            print(shown(f"  {mode}", scores), flush=True)

    print(f"\nEvery song counts the same. {time.time() - began:.0f} s\n{head}")
    for mode, by_language in done.items():
        for short, scores in by_language.items():
            print(shown(f"{mode} {short}", average(scores)))
        if len(by_language) > 1:
            print(shown(f"{mode} all", average([s for scores in by_language.values() for s in scores])))
    print(f"\nWith line hints, words are typically {np.mean(late):+.3f} s off (+ is late).")


if __name__ == "__main__":
    main()
