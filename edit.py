"""Hand-editing helper for word-synced (enhanced) LRC files.

  show    print the lines numbered, with each word's time, to find what to fix
  shift   move lines earlier or later, words included
  unsync  drop the word times of lines (players then show the line as a whole)

Examples (from the lyrics folder):
  python edit.py show song.lrc
  python edit.py shift song.lrc -0.15             (whole song 150 ms earlier)
  python edit.py shift song.lrc +0.2 --lines 12-15
  python edit.py unsync song.lrc --lines 30

Line numbers are the ones `show` prints. A file changed here (or in any editor) counts
as edited by hand, and align.py leaves it alone unless run with --redo --force.
"""
from __future__ import annotations

import argparse
import re
import sys

TAG = re.compile(r"([\[<])(\d+):(\d+(?:\.\d+)?)([\]>])")


def seconds(m: re.Match) -> float:
    return int(m.group(2)) * 60 + float(m.group(3))


def fmt(t: float) -> str:
    t = max(0.0, t)
    m = int(t // 60)
    return f"{m:02d}:{t - m * 60:05.2f}"


def lyric_rows(rows: list[str]) -> list[int]:
    """Indexes of rows that are lyric lines (timestamped), in file order."""
    return [i for i, r in enumerate(rows) if re.match(r"^\[\d+:\d+", r)]


def pick(spec: str | None, count: int) -> set[int]:
    if not spec:
        return set(range(1, count + 1))
    chosen: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        chosen.update(range(int(a), int(b or a) + 1))
    bad = [n for n in chosen if not 1 <= n <= count]
    if bad:
        sys.exit(f"No such line(s): {bad}; the file has {count} lyric lines (see `show`).")
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["show", "shift", "unsync"])
    ap.add_argument("file")
    ap.add_argument("seconds", nargs="?", type=float, help="for shift: + later, - earlier (e.g. -0.15)")
    ap.add_argument("--lines", help="line numbers from `show`: 5, 5-9 or 3,7-8 (default: all)")
    args = ap.parse_args()

    with open(args.file, encoding="utf-8") as fh:
        rows = fh.read().splitlines()
    lyric = lyric_rows(rows)

    if args.command == "show":
        for n, i in enumerate(lyric, 1):
            row = rows[i]
            words = re.findall(r"<(\d+:\d+(?:\.\d+)?)>([^<]*)", row)
            line_time = row[1:row.index("]")]
            if not words:
                text = row[row.index("]") + 1:]
                print(f"{n:3d}  [{line_time}]  {text or '(pause)'}   (no word times)")
                continue
            shown = []
            for t, w in words:
                w = w.strip()
                shown.append(f"{w}@{t}" if w else f"|{t}")
            print(f"{n:3d}  [{line_time}]  " + "  ".join(shown))
        print("\nword@time = the word starts there;  |time = the word before it ends there (a pause or the line end).")
        return

    chosen = pick(args.lines, len(lyric))
    for n, i in enumerate(lyric, 1):
        if n not in chosen:
            continue
        if args.command == "shift":
            if args.seconds is None:
                sys.exit("shift needs a number of seconds, e.g. +0.2 or -0.15")
            rows[i] = TAG.sub(lambda m: f"{m.group(1)}{fmt(seconds(m) + args.seconds)}{m.group(4)}", rows[i])
        else:
            head, _, rest = rows[i].partition("]")
            rows[i] = head + "]" + re.sub(r"\s+", " ", re.sub(r"<\d+:\d+(?:\.\d+)?>", " ", rest)).strip()

    with open(args.file, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(rows) + "\n")
    what = f"lines {args.lines}" if args.lines else "all lines"
    print(f"{args.command}: {what} updated in {args.file}.")


if __name__ == "__main__":
    main()
