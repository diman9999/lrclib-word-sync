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

## Privacy

Your music stays on your computer. `align.py` sends LRCLIB the artist, title and length of a song to find its lyrics. `publish.py` sends the lyrics with their times and the artist, title, album and length of the song, and only after you answer "yes".

## License

The code is under the [MIT license](LICENSE). The models are downloaded separately and have their own licenses; the weights of MMS_FA are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), so for non-commercial use only. Lyrics belong to their authors, and this repository contains none.

Written with the help of Claude Code. Made next to the word-by-word lyrics of [Soulbeet](https://github.com/terry90/soulbeet), but it does not depend on it.
