# lrclib-word-sync

[Русская версия](README.ru.md)

Finds out **when every word of a song is sung**, from the recording itself, and helps you publish the result on [LRCLIB](https://lrclib.net), the open lyrics library. Players that read word times from LRCLIB can then fill the lyrics word by word, for everyone.

Most songs on LRCLIB are timed line by line, and only some have word times. The more people time their own music, the sooner the gaps close.

## How it works

1. Takes the line-synced lyrics of the song from LRCLIB, or your own `.lrc`.
2. Separates the voice from the music with [Demucs](https://github.com/adefossez/demucs).
3. Finds every word in the whole song at once, listening to the voice and to the full mix together, with the multilingual forced aligner of [torchaudio](https://docs.pytorch.org/audio/stable/tutorials/forced_alignment_for_multilingual_data_tutorial.html) (MMS_FA). The timestamps only hint at the place, so lines that are early, late or shifted are corrected on the way.
4. Times every word inside its line and writes an [enhanced LRC](https://en.wikipedia.org/wiki/LRC_(file_format)#A2_extension:_word_time_tag) file. A held note lasts as long as the voice does, and a breath becomes a pause. When the band plays on alone for 3 seconds or more, the file says so, and players can show a pause there. If LRCLIB has several different lyrics for the recording, the one that fits the voice best is taken.

**How good is it?** We compared 61 songs, mostly rock and metal, with the word times already on LRCLIB, by how often the voice really starts where a line starts: 67% here, 42% there. It was better on 46 songs, worse on 4 and about equal on 11. That is a measurement by sound, not a promise: always listen before you publish.

## Install

You need Python 3.10 to 3.13. An NVIDIA graphics card is much faster, but not required.

```
git clone https://github.com/diman9999/lrclib-word-sync
cd lrclib-word-sync
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on Linux and macOS. On Windows with an NVIDIA card, install PyTorch for it first:

```
pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
```

Then, on every system:

```
pip install -r requirements.txt
```

The first song also downloads the models, a bit over 1 GB.

## 1. Time the words

```
python align.py "song.flac"
python align.py "D:/Music/Some Album"
```

A folder is searched with the folders in it. FLAC, MP3, OGG, Opus and WAV files work; the artist, title and album come from their tags, or from `--artist`, `--title` and `--album` for a single file. The results are in `lyrics/`. A song takes about 15 to 30 seconds on a graphics card such as an RTX 3070, and minutes without one.

Read the line it prints for each song:

| It says | It means |
|---|---|
| `63 of 63 lines have word times` | The other lines keep only their own time |
| `46 moved` | The timestamp of that many lines was more than half a second off |
| `voice under 93% of the words` | Below 60%, check the song carefully |
| `the timestamps could not be confirmed` | Check the song carefully |

Growls, very fast rap, choirs and "oh-oh" are the hardest. `--model htdemucs_ft --redo` separates the voice more cleanly, but takes about 4 times as long.

## A whole Navidrome library

`navidrome.py` works through the songs on a [Navidrome](https://www.navidrome.org) server while you don't need the computer.

```
python navidrome.py login
python navidrome.py run --limit 5
python navidrome.py run
python navidrome.py status
```

It asks LRCLIB first and downloads only songs that have line times but no word times, one at a time, and deletes each one afterwards. **Close the window or press Ctrl+C to stop; the next run goes on from there.** `--hours 6` stops by itself. Other programs go first, and the computer does not fall asleep meanwhile.

The results are in `server-lyrics/`: `ready/` for songs where text, length and line times agree with LRCLIB, and `check/` for the others, with the reason in `journal.jsonl`. Nothing is changed on the server and nothing is published.

Use a separate Navidrome user without admin rights. On Windows the password is kept in the Credential Manager; elsewhere set `NAVIDROME_URL`, `NAVIDROME_USER` and `NAVIDROME_PASSWORD`. The address can be that of Navidrome or of the Soulbeet in front of it; over `http` only at home or through Tailscale.

## 2. Listen and correct

Put the `.lrc` next to the song under the same name and play it in a player that shows word times. Navidrome passes them on to its apps.

```
python edit.py show "lyrics/Artist - Title.lrc"
python edit.py shift "lyrics/Artist - Title.lrc" -0.15
python edit.py shift "lyrics/Artist - Title.lrc" +0.2 --lines 12-15
python edit.py unsync "lyrics/Artist - Title.lrc" --lines 30
```

`shift` moves lines earlier or later, `unsync` takes the word times off a line that came out wrong. You can also edit the file in any text editor. `align.py` never overwrites a file you edited unless you ask for it with `--redo --force`.

## 3. Publish

```
python publish.py "lyrics/Artist - Title.lrc" --check
python publish.py "lyrics/Artist - Title.lrc"
```

No account is needed. LRCLIB asks your computer to solve a small puzzle instead, which takes from a few seconds to a minute.

**Publishing is public and cannot be undone.** Anyone can publish a newer version, but nobody can delete one, and a newer version is what everyone gets. So please:

- **Listen to the whole song first.** That is why there is no way to publish a folder at once.
- **Respect the work of others.** If a song has word times already, `publish.py` stops. Compare both by ear and use `--replace` only when yours are better.

`publish.py` also refuses files where less than 80% of the lines have word times, or where the times go backwards or run into the next line.

## Measure a change

`benchmark.py` compares the word times with times set by hand, on the 79 songs of the open [JamendoLyrics](https://huggingface.co/datasets/jamendolyrics/jamendolyrics) dataset (about 400 MB; every song has its own Creative Commons license).

```
hf download jamendolyrics/jamendolyrics --repo-type dataset --local-dir jamendolyrics
python benchmark.py jamendolyrics
```

It takes about 20 to 40 minutes on an RTX 3070 the first time and is faster after that; `--language en` measures only the English songs. The results now, as an average over the songs:

| | Average error | Median error | Within 0.1 s | Within 0.3 s | Words with a time |
|---|---|---|---|---|---|
| With line times as a hint, like `align.py` | 0.08 s | 0.04 s | 88% | 95% | 98% |
| With the text alone | 0.42 s | 0.04 s | 87% | 94% | 100% |

- The hints are the true line starts, made inexact on purpose: up to 0.5 s for the whole song and about 0.25 s for every line. Real timestamps can be worse.
- Words without a time count as misses in the shares, but not in the errors.
- One song that goes wrong completely makes up more than half of the 0.42 s.
- For comparison, the best system in [the paper that came with the dataset](https://arxiv.org/abs/2306.07744) reports 0.18 s and 94% within 0.3 s, without hints. Compare it with the second row only.
- The dataset has English, German, Spanish and French songs. It says nothing about other languages, and little about metal.

If you improve the timing or know a better model for singing, please open a pull request with the results before and after.

## Privacy

Your music stays on your computer. `navidrome.py` talks to your own server and, like `align.py`, to LRCLIB. `align.py` sends LRCLIB the artist, title and length of a song to find its lyrics. `publish.py` sends the lyrics with their times and the artist, title, album and length of the song, and only after you answer "yes".

## License

The code is under the [MIT license](LICENSE). The models are downloaded separately and have their own licenses; the weights of MMS_FA are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), so for non-commercial use only. Lyrics belong to their authors, and this repository contains none.

Written with the help of Claude Code. Made next to the word-by-word lyrics of [Soulbeet](https://github.com/terry90/soulbeet), but it does not depend on it.
