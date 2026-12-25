"""Finds out when every word of a song is sung, from the recording itself.

For every song it:
  1. takes the line-synced lyrics from LRCLIB (or a given .lrc);
  2. separates the voice from the music with Demucs;
  3. finds every line in the whole song by its words with a multilingual forced aligner. The
     LRC timestamps only hint at the place, so late, early or shifted ones are corrected;
  4. aligns every word inside its line and writes an enhanced LRC
     (`[mm:ss.xx]<mm:ss.xx>word <mm:ss.xx>word<mm:ss.xx>`).

  python align.py song.flac                 one song
  python align.py "D:/Music/Some Album"     every song in a folder and the folders in it
  python align.py song.flac --lrc my.lrc    with your own line-synced lyrics

Nothing is sent anywhere, except the artist, title and length of the song to LRCLIB to find
its lyrics.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch
import torchaudio

import lrc
import lrclib
from lrc import stamp

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, ".cache")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ALIGN_SR = 16_000
AUDIO = (".flac", ".mp3", ".ogg", ".opus", ".wav")


@dataclass
class Line:
    start: float  # seconds, from the line-synced LRC
    text: str


@dataclass
class Word:
    text: str
    start: float
    end: float
    score: float


# ---------------------------------------------------------------- audio


def load_audio(path: str) -> tuple[torch.Tensor, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


def _digest(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha1(fh.read(4 << 20)).hexdigest()[:16]


def mix_16k(path: str) -> torch.Tensor:
    """The full mix at 16 kHz mono: a second opinion where the vocal stem is poor."""
    os.makedirs(CACHE, exist_ok=True)
    cached = os.path.join(CACHE, f"{_digest(path)}.mix16k.flac")
    if os.path.exists(cached):
        return load_audio(cached)[0][0]
    wav, sr = load_audio(path)
    mono = torchaudio.functional.resample(wav.mean(0), sr, ALIGN_SR)
    sf.write(cached, mono.numpy(), ALIGN_SR)
    return mono


def separate_vocals(path: str, model_name: str = "htdemucs") -> torch.Tensor:
    """Vocals stem at 16 kHz mono, cached on disk by file content and model."""
    os.makedirs(CACHE, exist_ok=True)
    suffix = "" if model_name == "htdemucs" else f".{model_name}"
    cached = os.path.join(CACHE, f"{_digest(path)}{suffix}.vocals16k.flac")
    if os.path.exists(cached):
        wav, _ = load_audio(cached)
        return wav[0]

    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model(model_name)
    model.to(DEVICE).eval()
    wav, sr = load_audio(path)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    wav = wav[:2]
    if sr != model.samplerate:
        wav = torchaudio.functional.resample(wav, sr, model.samplerate)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.inference_mode():
        sources = apply_model(model, ((wav - mean) / std)[None], device=DEVICE, split=True, overlap=0.25, progress=False)[0]
    vocals = sources[model.sources.index("vocals")] * std + mean
    mono = torchaudio.functional.resample(vocals.mean(0).cpu(), model.samplerate, ALIGN_SR)
    sf.write(cached, mono.numpy(), ALIGN_SR)
    del model
    torch.cuda.empty_cache()
    return mono


# ---------------------------------------------------------------- alignment


class Aligner:
    def __init__(self) -> None:
        bundle = torchaudio.pipelines.MMS_FA
        # The star token soaks up sound that is not this line (the tail of the previous line,
        # backing vocals), so the first and last words are not stretched over it.
        self.model = bundle.get_model(with_star=True).to(DEVICE).eval()
        self.tokenizer = bundle.get_tokenizer()
        self.align = bundle.get_aligner()
        self.alphabet = set(bundle.get_dict(star=None)) - {"-"}
        self._uroman = None

    def normalize(self, word: str) -> str:
        if not word.isascii():
            if self._uroman is None:
                import uroman

                self._uroman = uroman.Uroman()
            word = self._uroman.romanize_string(word)
        word = word.lower().replace("’", "'")
        return "".join(c for c in word if c in self.alphabet)

    def align_line(self, audio: torch.Tensor, t0: float, t1: float, words: list[str]) -> list[Word] | None:
        norm = [self.normalize(w) for w in words]
        keep = [i for i, n in enumerate(norm) if n]
        if not keep:
            return None
        seg = audio[int(t0 * ALIGN_SR): int(t1 * ALIGN_SR)]
        if seg.numel() < ALIGN_SR // 4:
            return None
        with torch.inference_mode():
            emission, _ = self.model(seg[None].to(DEVICE))
            tokens = self.tokenizer(["*"] + [norm[i] for i in keep] + ["*"])
            if sum(len(t) for t in tokens) * 2 > emission.shape[1]:
                return None  # more letters than the audio can hold: the window is wrong
            spans = self.align(emission[0], tokens)[1:-1]
        frame = seg.numel() / emission.shape[1] / ALIGN_SR
        timed = {}
        for i, word_spans in zip(keep, spans):
            timed[i] = Word(
                words[i],
                t0 + word_spans[0].start * frame,
                t0 + word_spans[-1].end * frame,
                float(np.mean([s.score for s in word_spans])),
            )
        # Words with nothing alignable (numbers, symbols) sit between their neighbours.
        out: list[Word] = []
        for i, text in enumerate(words):
            if i in timed:
                out.append(timed[i])
            else:
                prev = out[-1].end if out else t0
                nxt = next((timed[j].start for j in range(i + 1, len(words)) if j in timed), prev)
                out.append(Word(text, prev, max(prev, nxt), 0.0))
        return out

    def emission(self, audio: torch.Tensor, chunk: float = 24.0, context: float = 3.0) -> tuple[torch.Tensor, float]:
        """Letter probabilities for a whole song, computed in overlapping chunks."""
        hop = 320  # samples per frame of the acoustic model at 16 kHz
        size, pad = int(chunk * ALIGN_SR) // hop * hop, int(context * ALIGN_SR) // hop * hop
        parts = []
        with torch.inference_mode():
            for a in range(0, len(audio), size):
                lo, hi = max(0, a - pad), min(len(audio), a + size + pad)
                seg = audio[lo:hi]
                if len(seg) < ALIGN_SR // 4:
                    break
                em, _ = self.model(seg[None].to(DEVICE))
                skip = (a - lo) // hop
                parts.append(em[0, skip: skip + size // hop])
        return torch.cat(parts), hop / ALIGN_SR

    def align_song(
        self, emission: torch.Tensor, frame: float, lines: list[list[str]],
        expected: list[tuple[float, float]] | None = None,
    ) -> list[tuple[float, float] | None]:
        """Finds every line in the whole song from its words: (start, score) per line.

        Lines keep their order, and a star token between them absorbs instrumental breaks and
        singing that is missing from the lyrics. With `expected` (start, price) pairs, a line
        pays that price per second for beginning away from its place, so a repeated chorus cannot swap with another one.
        """
        words, owner = ["*"], [None]
        for i, line in enumerate(lines):
            norm = [n for n in map(self.normalize, line) if n]
            words += norm + (["*"] if norm else [])
            owner += [i] * len(norm) + ([None] if norm else [])
        spelled = self.tokenizer(words)
        tokens = np.array([c for word in spelled for c in word])
        token_line = [i for i, word in zip(owner, spelled) for _ in word]
        out: list[tuple[float, float] | None] = [None] * len(lines)
        logp = emission.float().cpu().numpy()
        if len(words) < 2 or len(tokens) * 1.5 > len(logp):
            return out
        entry = {}
        for k, i in enumerate(token_line):
            if i is not None and i not in entry:
                entry[i] = k
        cost = None
        if expected is not None:
            firsts = np.array(list(entry.values()))
            centers, prices = np.array([expected[i] for i in entry]).T
            cost = (firsts, centers, prices)
        path = ctc_path(logp, tokens, frame, cost)
        for i, k in entry.items():
            last = max(q for q in range(k, len(tokens)) if token_line[q] == i)
            probs = [np.exp(logp[path[q], tokens[q]]).mean() for q in range(k, last + 1)]
            out[i] = (path[k][0] * frame, float(np.mean(probs)))
        return out


# How much a line pays per second of starting away from its expected place, beyond a free
# zone: little when the timestamps look unreliable, a lot when neighbouring lines confirm them.
PRICE_LOOSE = 3.0
PRICE_TIGHT = 15.0
PLACE_FREE = 0.3
PLACE_MAX = 9.0  # seconds; further than this a line may not start at all


def ctc_path(
    logp: np.ndarray, tokens: np.ndarray, frame: float, places: tuple[np.ndarray, np.ndarray, np.ndarray] | None
) -> list[np.ndarray]:
    """Best CTC path of `tokens` through `logp`: the frames each token occupies.

    `places` holds token indexes that start a line, the seconds they are expected at
    and the price per second of being elsewhere.
    """
    n, blank = len(tokens), 0
    states = np.full(2 * n + 1, blank)
    states[1::2] = tokens
    can_skip = np.zeros(2 * n + 1, bool)  # blank between two different letters is optional
    can_skip[3::2] = tokens[1:] != tokens[:-1]
    score = np.full(2 * n + 1, -np.inf, np.float64)
    score[0], score[1] = logp[0, blank], logp[0, tokens[0]]
    back = np.zeros((len(logp), 2 * n + 1), np.int8)
    enter = None
    if places is not None:
        firsts, centers, prices = places
        enter = 2 * firsts + 1
    for t in range(1, len(logp)):
        one = np.full_like(score, -np.inf)
        one[1:] = score[:-1]
        two = np.full_like(score, -np.inf)
        two[2:] = np.where(can_skip[2:], score[:-2], -np.inf)
        if enter is not None:
            away = np.abs(t * frame - centers)
            fee = np.where(away > PLACE_MAX, np.inf, np.maximum(0.0, away - PLACE_FREE) * prices)
            one[enter] -= fee
            two[enter] -= fee
        step = (one > score).astype(np.int8)
        best = np.where(step == 1, one, score)
        jump = two > best
        step[jump] = 2
        score = np.where(jump, two, best) + logp[t, states]
        back[t] = step
    state = 2 * n if score[-1] >= score[-2] else 2 * n - 1
    if not np.isfinite(score[state]):
        raise ValueError("the lyrics do not fit the song")
    frames: list[list[int]] = [[] for _ in range(n)]
    for t in range(len(logp) - 1, -1, -1):
        if state % 2:
            frames[state // 2].append(t)
        state -= int(back[t, state])
    return [np.array(f[::-1]) for f in frames]


def expected_starts(labels: list[float], by_voice: list, by_mix: list) -> list[tuple[float, float]]:
    """Corrects LRC line starts with the lines found by ear in the whole song.

    Lines that the vocal stem and the full mix place at the same moment are anchors. Where
    neighbouring anchors agree how far the labels are off, the labels move by that much.
    Returns (start, price of leaving it) per line.
    """
    anchors = [
        (i, v[0] - labels[i])
        for i, (v, m) in enumerate(zip(by_voice, by_mix))
        if v and m and abs(v[0] - m[0]) < 0.4
    ]
    if len(anchors) < 4:
        return [(start, PRICE_LOOSE) for start in labels]

    def agreed(near: list[tuple[int, float]]) -> tuple[float, float] | None:
        offsets = np.array([d for _, d in near])
        middle = float(np.median(offsets))
        if np.mean(np.abs(offsets - middle) < 1.5) < 0.6:
            return None
        spread = float(np.percentile(np.abs(offsets - middle), 60))
        return middle, spread

    whole = agreed(anchors)
    out = []
    for i, start in enumerate(labels):
        near = sorted(anchors, key=lambda a: abs(a[0] - i))[:7]
        found = agreed(near)
        if found is None or (whole is not None and abs(found[0] - whole[0]) > 6):
            found = whole
        if found is None:
            out.append((start, PRICE_LOOSE))
            continue
        shift, spread = found
        trust = float(np.clip((0.6 - spread) / 0.4, 0, 1))  # 1 at 0.2 s of spread, 0 at 0.6 s
        out.append((start + shift, PRICE_LOOSE + (PRICE_TIGHT - PRICE_LOOSE) * trust))
    return out


def find_lines(
    aligner: "Aligner", vocals: torch.Tensor, mix: torch.Tensor, lines: list[Line]
) -> list[tuple[float, float, bool]]:
    """(start found by ear, corrected LRC start, whether neighbours confirm the latter) per line."""
    words = [l.text.split() for l in lines]
    labels = [l.start for l in lines]
    voice_em, frame = aligner.emission(vocals)
    mix_em, _ = aligner.emission(mix)
    expected = expected_starts(
        labels, aligner.align_song(voice_em, frame, words), aligner.align_song(mix_em, frame, words)
    )
    try:
        found = aligner.align_song(voice_em, frame, words, expected)
    except ValueError:  # more lyrics than the song can hold
        found = [None] * len(lines)
    out, floor = [], 0.0
    for f, (start, price) in zip(found, expected):
        by_ear = max(floor, f[0] if f else start)
        floor = by_ear
        out.append((by_ear, max(0.0, start), price > PRICE_LOOSE))
    return out


def vocal_envelope(audio: torch.Tensor, hop: float = 0.02) -> np.ndarray:
    n = int(hop * ALIGN_SR)
    frames = audio[: len(audio) // n * n].reshape(-1, n)
    return frames.pow(2).mean(1).sqrt().numpy()


def held_until(env: np.ndarray, start: float, limit: float, hop: float = 0.02) -> float:
    """How long the singer keeps sounding after `start`, up to `limit` (seconds)."""
    a, b = int(start / hop), int(limit / hop)
    if a >= len(env) or a >= b:
        return start
    window = env[max(0, a - 15): min(len(env), b)]
    if not len(window):
        return start
    threshold = max(np.percentile(window, 90) * 0.18, 1e-4)
    i = a
    quiet = 0
    while i < min(b, len(env)):
        quiet = quiet + 1 if env[i] < threshold else 0
        if quiet >= 4:  # 80 ms of silence ends the note
            return (i - quiet + 1) * hop
        i += 1
    return i * hop


def plausible(words: list[Word], line_start: float, next_start: float) -> bool:
    """Does an alignment look like the line being sung, whatever the model's confidence?

    The aligner was trained on speech, so its scores on singing are low even when the
    timing is right. Wrong alignments have a shape instead: the line starts far from its
    LRC timestamp, runs into the next line, or its words are squeezed into a blip.
    """
    first, last = words[0].start, words[-1].start
    if not (line_start - 0.7 <= first <= line_start + 0.9):
        return False
    if last >= next_start:
        return False
    if len(words) > 1 and last - first < 0.09 * (len(words) - 1):
        return False
    return True


def mean_score(words: list[Word]) -> float:
    scored = [w.score for w in words if w.score > 0]
    return float(np.mean(scored)) if scored else 0.0


def align_track(audio_path: str, lines: list[Line], min_score: float, model_name: str, aligner: Aligner) -> tuple[str, dict]:
    vocals = separate_vocals(audio_path, model_name)
    mix = mix_16k(audio_path)
    duration = len(vocals) / ALIGN_SR
    env = vocal_envelope(vocals)
    out_rows: list[tuple[float, str]] = []
    stats = {"lines": 0, "word_synced": 0, "fallback": 0, "retried": 0, "scores": [], "moved": 0, "voiced": 0.0}
    places = find_lines(aligner, vocals, mix, lines)
    loud = env > max(np.percentile(env, 95) * 0.06, 1e-4)
    inside = []
    stats["confirmed"] = float(np.mean([ok for _, _, ok in places])) if places else 0.0
    stats["moved"] = sum(abs(ear - line.start) > 0.5 for (ear, _, _), line in zip(places, lines) if line.text)

    prev_end = 0.0
    for i, line in enumerate(lines):
        ear, label, confirmed = places[i]
        nxt = next((e for (e, _, _), l in zip(places[i + 1:], lines[i + 1:]) if l.text and e > ear), duration)
        words = line.text.split()
        if not words:
            out_rows.append((max(ear, prev_end), ""))
            continue
        stats["lines"] += 1
        # The place found by ear first; the corrected timestamp when the two disagree.
        # The vocal stem first; a wider window and the full mix only when that looks wrong.
        best = None
        tries = 0
        for start in [ear] + ([label] if abs(label - ear) > 0.6 else []):
            after = nxt if nxt > start + 0.3 else min(duration, start + 6.0)
            t0 = max(0.0, start - 0.6, prev_end)
            t1 = min(duration, after + 0.3, start + max(6.0, 0.9 * len(words) + 4.0))
            wide = (max(0.0, start - 1.2, prev_end), min(duration, after + 0.8, t1 + 2.0))
            for n, (audio, a, b) in enumerate([(vocals, t0, t1), (vocals, *wide), (mix, t0, t1)]):
                tries += 1
                try:
                    cand = aligner.align_line(audio, a, b, words) if b > a else None
                except Exception as exc:  # a broken line must not lose the whole song
                    print(f"  ! line {i}: {exc}", file=sys.stderr)
                    cand = None
                if cand and plausible(cand, start, after) and mean_score(cand) >= min_score:
                    if best is None or mean_score(cand) > mean_score(best):
                        best = cand
                    if n == 0:
                        break
        stats["retried"] += tries > 1
        aligned = best
        if not aligned:
            stats["fallback"] += 1
            out_rows.append((max(prev_end, label if confirmed else ear), line.text))
            continue
        stats["word_synced"] += 1
        stats["scores"].append(mean_score(aligned))

        # A word lasts while it is still sounding; a breath before the next word is a pause,
        # so the fill waits there instead of crawling through the silence.
        for a, b in zip(aligned, aligned[1:]):
            b.start = max(b.start, a.start)
            sounding = max(a.end, held_until(env, a.end, b.start))
            a.end = sounding if b.start - sounding > 0.2 else b.start
        last = aligned[-1]
        last.end = min(max(held_until(env, last.end, nxt - 0.05), last.end), max(last.end, nxt - 0.05))
        # Nothing may run into the next line: it lights up at its own start.
        limit = max(nxt - 0.05, aligned[-1].start + 0.2)
        for w in aligned:
            w.start = min(w.start, limit)
            w.end = min(max(w.end, w.start + 0.08), limit)
        prev_end = last.end
        for w in aligned:
            inside.append(loud[int(w.start / 0.02): max(int(w.end / 0.02), int(w.start / 0.02) + 1)])
        parts = []
        for a, b in zip(aligned, aligned[1:] + [None]):
            parts.append(f"<{stamp(a.start)}>{a.text}")
            if b is None:
                parts.append(f"<{stamp(a.end)}>")
            elif a.end < b.start:
                parts.append(f"<{stamp(a.end)}> ")
            else:
                parts.append(" ")
        out_rows.append((aligned[0].start, "".join(parts)))
    stats["voiced"] = float(np.mean(np.concatenate(inside))) if inside else 0.0
    # A pause or a line without word times never lights up after the line that follows it.
    for i in range(len(out_rows) - 2, -1, -1):
        start, text = out_rows[i]
        out_rows[i] = (min(start, max(0.0, out_rows[i + 1][0] - 0.05)) if "<" not in text else start, text)
    body = "\n".join(f"[{stamp(start)}]{text}" for start, text in out_rows)
    return body, stats


# ---------------------------------------------------------------- songs


def song_of(path: str, args: argparse.Namespace) -> lrc.Song:
    with sf.SoundFile(path) as fh:
        tags = fh.copy_metadata()
        duration = fh.frames / fh.samplerate
    artist, title = args.artist or tags.get("artist", ""), args.title or tags.get("title", "")
    return lrc.Song(artist.strip(), title.strip(), (args.album or tags.get("album", "")).strip(), duration)


def audio_files(paths: list[str]) -> list[str]:
    found = []
    for path in paths:
        if os.path.isdir(path):
            found += [os.path.join(root, name) for root, _, names in os.walk(path) for name in sorted(names)
                      if name.lower().endswith(AUDIO)]
        elif os.path.isfile(path):
            found.append(path)
        else:
            sys.exit(f"There is no such file or folder: {path}")
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="+", help="songs, or folders with songs")
    ap.add_argument("--out", default=os.path.join(HERE, "lyrics"), help="folder for the .lrc files (default: lyrics)")
    ap.add_argument("--lrc", help="your own line-synced .lrc instead of the one on LRCLIB (one song only)")
    ap.add_argument("--artist", help="if the file has no tags (one song only)")
    ap.add_argument("--title", help="if the file has no tags (one song only)")
    ap.add_argument("--album", help="if the file has no tags")
    ap.add_argument("--redo", action="store_true", help="also songs that have an .lrc from an earlier run")
    ap.add_argument("--force", action="store_true", help="with --redo: also files you edited by hand")
    ap.add_argument("--min-score", type=float, default=0.02, help="below this a line keeps only its own time")
    ap.add_argument("--model", default="htdemucs", help="htdemucs (fast) or htdemucs_ft (cleaner voice, about 4 times slower)")
    args = ap.parse_args()
    # Not every console can print all characters of song titles.
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")

    files = audio_files(args.audio)
    if len(files) != 1 and (args.lrc or args.artist or args.title):
        ap.error("--lrc, --artist and --title are for one song")
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(files)} songs, working on {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'the processor (slow)'}")
    aligner = None
    for path in files:
        label = os.path.basename(path)
        try:
            song = song_of(path, args)
            if not (song.artist and song.title):
                print(f"- {label}: no artist and title in its tags, skipped")
                continue
            label = f"{song.artist} - {song.title}"
            target = os.path.join(args.out, re.sub(r'[\\/:*?"<>|]', "_", label) + ".lrc")
            if os.path.exists(target):
                if not args.redo:
                    print(f"- {label}: done before (--redo does it again)")
                    continue
                if lrc.edited_by_hand(target) and not args.force:
                    print(f"- {label}: edited by hand, kept (--force does it again)")
                    continue
            if args.lrc:
                with open(args.lrc, encoding="utf-8") as fh:
                    raw = fh.read()
            else:
                record = lrclib.find(song)
                if not record:
                    print(f"- {label}: no line-synced lyrics on LRCLIB, skipped")
                    continue
                raw = record["syncedLyrics"]
            began = time.time()
            aligner = aligner or Aligner()
            lines = [Line(line.start_ms / 1000, line.text) for line in lrc.parse(raw)]
            body, stats = align_track(path, lines, args.min_score, args.model, aligner)
        except Exception as exc:  # one bad file must not stop the rest
            print(f"- {label}: failed ({exc})", flush=True)
            continue
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(lrc.with_header(song, body))
        print(
            f"- {label}: {stats['word_synced']} of {stats['lines']} lines have word times, {stats['moved']} moved, "
            f"voice under {stats['voiced']:.0%} of the words, {time.time() - began:.0f} s"
            + ("" if stats["confirmed"] >= 0.5 else "  <- the timestamps could not be confirmed, check this one carefully"),
            flush=True,
        )


if __name__ == "__main__":
    main()
