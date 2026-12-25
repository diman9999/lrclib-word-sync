"""Finds out when every word of a song is sung, from the recording itself.

For every song it:
  1. takes the line-synced lyrics from LRCLIB (or a given .lrc);
  2. separates the voice from the music with Demucs;
  3. finds every word in the whole song at once with a multilingual forced aligner, which
     listens to the voice and to the full mix together. The LRC timestamps only hint at the
     place, so late, early or shifted ones are corrected;
  4. finds out how long every word is held and writes an enhanced LRC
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
    """The full mix at 16 kHz mono: it still has what the separation took away from the voice."""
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
        # The star token soaks up sound that is not in the lyrics (instrumental breaks, backing
        # vocals), so the words around it are not stretched over it.
        self.model = bundle.get_model(with_star=True).to(DEVICE).eval()
        self.tokenizer = bundle.get_tokenizer()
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

    def emission(self, audio: torch.Tensor, chunk: float = 24.0, context: float = 3.0) -> tuple[np.ndarray, float]:
        """Letter probabilities for a whole song, computed in overlapping chunks."""
        hop = 320  # samples per frame of the acoustic model at 16 kHz
        size, pad = int(chunk * ALIGN_SR) // hop * hop, int(context * ALIGN_SR) // hop * hop
        parts = []
        # Half precision is about 4 times faster on a graphics card and finds the same letters.
        with torch.inference_mode(), torch.autocast("cuda", torch.float16, enabled=DEVICE == "cuda"):
            for a in range(0, len(audio), size):
                lo, hi = max(0, a - pad), min(len(audio), a + size + pad)
                seg = audio[lo:hi]
                if len(seg) < ALIGN_SR // 4:
                    break
                em, _ = self.model(seg[None].to(DEVICE))
                skip = (a - lo) // hop
                parts.append(em[0, skip: skip + size // hop].float().cpu())
        return torch.cat(parts).numpy(), hop / ALIGN_SR

    def align_song(
        self, logp: np.ndarray, frame: float, lines: list[list[str]],
        expected: list[tuple[float, float]] | None = None, silent: np.ndarray | None = None,
    ) -> list[list[Word] | None]:
        """Finds every word of the lyrics in the whole song; None for lines without letters.

        Words keep their order, and a star token between lines absorbs instrumental breaks and
        singing that is missing from the lyrics. A word the model cannot spell, such as a
        number, is a star too: it is sung somewhere between its neighbours. With `expected`
        (start, price) pairs, a line pays that price per second for beginning away from its
        place, so a repeated chorus cannot swap with another one. In `silent` frames nobody
        sings: letters hardly fit there, and a line does not stretch across them either.
        """
        out: list[list[Word] | None] = [None] * len(lines)
        spelled, owner = ["*"], [None]  # owner: (line, word) of every spelled word
        for i, line in enumerate(lines):
            norm = [self.normalize(word) for word in line]
            if not any(norm):
                continue
            out[i] = []
            for j, letters in enumerate(norm):
                if letters or spelled[-1] != "*":  # two stars in a row could not be told apart
                    spelled.append(letters or "*")
                    owner.append((i, j))
            if spelled[-1] != "*":
                spelled.append("*")
                owner.append(None)
        by_word = self.tokenizer(spelled)
        tokens = np.array([c for word in by_word for c in word])
        if len(by_word) < 2 or len(tokens) * 1.5 > len(logp):
            return [None] * len(lines)
        ends = np.cumsum([len(word) for word in by_word])
        begins = ends - [len(word) for word in by_word]
        entry: dict[int, int] = {}
        for place, k in zip(owner, begins):
            if place:
                entry.setdefault(place[0], int(k))
        cost = None
        if expected is not None:
            centers, prices = np.array([expected[i] for i in entry]).T
            cost = (np.array(list(entry.values())), centers, prices)
        inside = np.zeros(2 * len(tokens) + 1)  # the gaps between the letters of one line
        if silent is not None:
            logp = logp.copy()
            logp[silent, :-1] = np.maximum(logp[silent, :-1], UNLIKELY)
            logp[silent, 1:-1] -= SILENT_LETTER
            line_of = np.repeat([place[0] if place else -1 for place in owner], [len(word) for word in by_word])
            inside[2:-1:2] = np.where((line_of[1:] == line_of[:-1]) & (line_of[1:] >= 0), SILENT_GAP, 0)
        path = ctc_path(logp, tokens, frame, cost, silent, inside)
        found = {}
        for place, letters, a, b in zip(owner, spelled, begins, ends):
            if place:
                score = 0.0 if letters == "*" else float(
                    np.mean([np.exp(logp[path[q], tokens[q]]).mean() for q in range(a, b)]))
                found[place] = Word("", path[a][0] * frame, (path[b - 1][-1] + 1) * frame, score)
        for i, line in enumerate(lines):
            if out[i] is None:
                continue
            for j, text in enumerate(line):
                word = found.get((i, j))
                if word is None:  # sits between its neighbours
                    after = next((found[i, k].start for k in range(j + 1, len(line)) if (i, k) in found), None)
                    at = out[i][-1].end if out[i] else after
                    word = Word("", at, max(at, after if after is not None else at), 0.0)
                word.text = text
                out[i].append(word)
        return out


# Singing often sounds nothing like the letters to a model trained on speech. No single moment
# may weigh more than this, or one odd sound pushes a whole line away from its place.
UNLIKELY = -7.0
SILENT_LETTER = 6.0  # price of a letter where the voice is silent
SILENT_GAP = 0.15  # price per frame of a silence in the middle of a line
MIX_SHARE = 0.4  # how much the full mix counts beside the separated voice


def listen_to_both(voice: np.ndarray, mix: np.ndarray) -> np.ndarray:
    n = min(len(voice), len(mix))
    both = np.log(np.maximum((1 - MIX_SHARE) * np.exp(voice[:n]) + MIX_SHARE * np.exp(mix[:n]), 1e-7))
    both = np.maximum(both, UNLIKELY)
    both[:, -1] = 0.0  # the star fits any sound
    return both


# How much a line pays per second of starting away from its expected place, beyond a free
# zone: little when the timestamps look unreliable, a lot when neighbouring lines confirm them.
PRICE_LOOSE = 3.0
PRICE_TIGHT = 15.0
PLACE_FREE = 0.3
PLACE_MAX = 9.0  # seconds; further than this a line may not start at all


def ctc_path(
    logp: np.ndarray, tokens: np.ndarray, frame: float, places: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    silent: np.ndarray | None = None, silent_price: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Best CTC path of `tokens` through `logp`: the frames each token occupies.

    `places` holds token indexes that start a line, the seconds they are expected at
    and the price per second of being elsewhere. `silent_price` is what every state (blank,
    token, blank, ...) pays in each of the `silent` frames.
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
        if silent is not None and silent[t]:
            score -= silent_price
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
        (i, v[0].start - labels[i])
        for i, (v, m) in enumerate(zip(by_voice, by_mix))
        if v and m and abs(v[0].start - m[0].start) < 0.4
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


CLEAR = 0.2  # score of a line that is heard clearly


def pulled_by_clear(
    labels: list[float], found: list[list[Word] | None], expected: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Lines that are heard clearly show how far off the timestamps of the others near them are."""
    clear = [(labels[i], line[0].start - labels[i]) for i, line in enumerate(found) if line and mean_score(line) >= CLEAR]
    if len(clear) < 4:
        return expected
    out = []
    for start in labels:
        shifts = np.array([shift for _, shift in sorted(clear, key=lambda c: abs(c[0] - start))[:6]])
        middle = float(np.median(shifts))
        spread = float(np.median(np.abs(shifts - middle)))
        trust = float(np.clip((1.0 - spread) / 0.7, 0, 1))
        out.append((start + middle, PRICE_LOOSE + (PRICE_TIGHT - PRICE_LOOSE) * trust))
    return out


def find_words(
    aligner: "Aligner", vocals: torch.Tensor, mix: torch.Tensor, lines: list[Line]
) -> tuple[list[list[Word] | None], list[tuple[float, float]]]:
    """The words of every line, and (corrected LRC start, price of leaving it) per line."""
    texts = [line.text.split() for line in lines]
    labels = [line.start for line in lines]
    voice, frame = aligner.emission(vocals)
    full, _ = aligner.emission(mix)
    expected = expected_starts(
        labels, aligner.align_song(voice, frame, texts), aligner.align_song(full, frame, texts)
    )
    both = listen_to_both(voice, full)
    silent = silent_frames(vocal_envelope(vocals), len(both), frame)
    try:
        found = aligner.align_song(both, frame, texts, expected, silent)
        expected = pulled_by_clear(labels, found, expected)
        found = aligner.align_song(both, frame, texts, expected, silent)
    except ValueError:  # more lyrics than the song can hold
        found = [None] * len(lines)
    return found, expected


def vocal_envelope(audio: torch.Tensor, hop: float = 0.02) -> np.ndarray:
    n = int(hop * ALIGN_SR)
    frames = audio[: len(audio) // n * n].reshape(-1, n)
    return frames.pow(2).mean(1).sqrt().numpy()


def silent_frames(env: np.ndarray, count: int, frame: float, hop: float = 0.02) -> np.ndarray:
    """Which of `count` frames of the acoustic model lie in a silence of the voice of 0.3 s or more."""
    quiet = env < np.percentile(env, 95) * 0.04
    edges = np.flatnonzero(np.diff(np.concatenate([[False], quiet, [False]]).astype(np.int8)))
    long = np.zeros(len(env), bool)
    for a, b in zip(edges[::2], edges[1::2]):
        if (b - a) * hop >= 0.3:
            long[a + 3: b - 3] = True  # the edges may still belong to a word
    at = np.minimum((np.arange(count) * frame / hop).astype(int), len(env) - 1)
    return long[at]


def singing_level(vocals: torch.Tensor, mix: torch.Tensor, hop: float = 0.02) -> np.ndarray:
    """How loud the singer is, every 20 ms, with as little of the guitars as possible.

    Instruments leak into the separated voice. Two things tell them apart: a singer is loud
    between 500 Hz and 4 kHz, and what leaked is only a small share of the same sound in the mix.
    """
    n, step = 1024, int(hop * ALIGN_SR)
    size = min(len(vocals), len(mix))
    window = torch.hann_window(n)

    def band(audio: torch.Tensor, low: int, high: int) -> torch.Tensor:
        spectrum = torch.stft(audio[:size], n, step, window=window, return_complex=True).abs()
        return spectrum[low * n // ALIGN_SR: high * n // ALIGN_SR].pow(2).mean(0).sqrt()

    share = band(vocals, 150, 4000) / (band(mix, 150, 4000) + 1e-6)
    return (band(vocals, 500, 4000) * share.clamp(0, 1.2)).numpy()


def held_until(level: np.ndarray, word: Word, limit: float, hop: float = 0.02) -> float:
    """How long the singer holds `word` after its last letter, up to `limit` (seconds).

    The word is over when the voice stays below 40% of what it was in the word for 0.12 s.
    """
    a, letters, b = int(word.start / hop), int(word.end / hop), min(int(limit / hop), len(level))
    if letters >= b:
        return word.end
    smooth = np.convolve(level[a:b], np.ones(3) / 3, "same")
    threshold = max(0.4 * np.percentile(smooth[: max(5, letters - a + 1)], 80), 1e-6)
    quiet = 0
    for i in range(letters - a, len(smooth)):
        quiet = quiet + 1 if smooth[i] < threshold else 0
        if quiet >= 6:
            return max(word.end, (a + i - quiet + 1) * hop)
    return b * hop


BREAK = 3.0  # seconds without singing that are worth showing as a pause


def plausible(words: list[Word], min_score: float) -> bool:
    """Is this the line being sung, or were its words squeezed into a blip or put on noise?

    The model was trained on speech, so its scores on singing are low even when the timing is
    right: only the very lowest mean something.
    """
    if mean_score(words) < min_score:
        return False
    return words[-1].start - words[0].start >= 0.09 * (len(words) - 1)


def mean_score(words: list[Word]) -> float:
    scored = [w.score for w in words if w.score > 0]
    return float(np.mean(scored)) if scored else 0.0


def best_text(audio_path: str, texts: list[list[Line]], model_name: str, aligner: Aligner) -> int:
    """Which of several lyrics is the one sung here. Live and radio versions differ in words.

    Every letter that is heard speaks for a text, every letter that is not speaks against it.
    """
    if len(texts) < 2:
        return 0
    voice, frame = aligner.emission(separate_vocals(audio_path, model_name))
    full, _ = aligner.emission(mix_16k(audio_path))
    both = listen_to_both(voice, full)
    fits = []
    for lines in texts:
        found = aligner.align_song(both, frame, [line.text.split() for line in lines])
        fits.append(sum((w.score - 0.05) * len(aligner.normalize(w.text)) for words in found if words for w in words))
    best = int(np.argmax(fits))
    return best if fits[best] > fits[0] + 0.02 * abs(fits[0]) else 0


def align_track(audio_path: str, lines: list[Line], min_score: float, model_name: str, aligner: Aligner) -> tuple[str, dict]:
    vocals = separate_vocals(audio_path, model_name)
    mix = mix_16k(audio_path)
    duration = len(vocals) / ALIGN_SR
    env = vocal_envelope(vocals)
    level = singing_level(vocals, mix)
    out_rows: list[tuple[float, str]] = []
    stats = {"lines": 0, "word_synced": 0, "moved": 0, "voiced": 0.0, "confirmed": 0.0}
    found, expected = find_words(aligner, vocals, mix, lines)
    starts = [max(0.0, words[0].start if words else label) for words, (label, _) in zip(found, expected)]
    loud = env > max(np.percentile(env, 95) * 0.06, 1e-4)
    inside = []
    if lines:
        stats["confirmed"] = float(np.mean([price > PRICE_LOOSE for _, price in expected]))
    stats["moved"] = sum(abs(start - line.start) > 0.5 for start, line in zip(starts, lines) if line.text)

    prev_end, timed = 0.0, False  # where the line before ends, and whether that was heard
    for i, line in enumerate(lines):
        if not line.text.split():
            # A pause begins when the singer stops, not when somebody pressed a key.
            if not (out_rows and not out_rows[-1][1]):
                out_rows.append((prev_end if timed else max(starts[i], prev_end), ""))
            continue
        stats["lines"] += 1
        nxt = next((s for s, l in zip(starts[i + 1:], lines[i + 1:]) if l.text and s > starts[i]), duration)
        aligned = found[i]
        if not aligned or not plausible(aligned, min_score):
            label, price = expected[i]
            timed = False
            out_rows.append((max(prev_end, label if price > PRICE_LOOSE else starts[i]), line.text))
            continue
        stats["word_synced"] += 1

        # A word lasts while it is still sounding; a breath before the next word is a pause,
        # so the fill waits there instead of crawling through the silence.
        for a, b in zip(aligned, aligned[1:]):
            b.start = max(b.start, a.start)
            sounding = max(a.end, held_until(level, a, b.start))
            a.end = sounding if b.start - sounding > 0.2 else b.start
        last = aligned[-1]
        last.end = min(held_until(level, last, nxt - 0.05), max(last.end, nxt - 0.05))
        # Nothing may run into the next line: it lights up at its own start.
        limit = max(nxt - 0.05, aligned[-1].start + 0.2)
        for w in aligned:
            w.start = min(w.start, limit)
            w.end = min(max(w.end, w.start + 0.08), limit)
        prev_end, timed = last.end, True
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
        # The band plays on alone: players show a pause instead of a line that is already over.
        if nxt - last.end >= BREAK:
            out_rows.append((last.end, ""))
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
    ap.add_argument("--min-score", type=float, default=0.01, help="below this a line keeps only its own time")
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
                    raws = [fh.read()]
            else:
                raws = lrclib.synced_lyrics(song)
                if not raws:
                    print(f"- {label}: no line-synced lyrics on LRCLIB, skipped")
                    continue
            began = time.time()
            aligner = aligner or Aligner()
            texts = [[Line(line.start_ms / 1000, line.text) for line in lrc.parse(raw)] for raw in raws]
            chosen = best_text(path, texts, args.model, aligner)
            lines = texts[chosen]
            body, stats = align_track(path, lines, args.min_score, args.model, aligner)
        except Exception as exc:  # one bad file must not stop the rest
            print(f"- {label}: failed ({exc})", flush=True)
            continue
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(lrc.with_header(song, body))
        print(
            f"- {label}: {stats['word_synced']} of {stats['lines']} lines have word times, {stats['moved']} moved, "
            f"voice under {stats['voiced']:.0%} of the words, {time.time() - began:.0f} s"
            + (f", took text {chosen + 1} of {len(texts)} on LRCLIB: it fits the voice best" if chosen else "")
            + ("" if stats["confirmed"] >= 0.5 else "  <- the timestamps could not be confirmed, check this one carefully"),
            flush=True,
        )


if __name__ == "__main__":
    main()
