"""The timing itself, on made-up letter probabilities: no model or audio is needed."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import align

FRAME = 0.02


class Speller(align.Aligner):
    def __init__(self):  # everything but the acoustic model
        bundle = align.torchaudio.pipelines.MMS_FA
        self.tokenizer = bundle.get_tokenizer()
        self.letters = bundle.get_dict()
        self.alphabet = set(bundle.get_dict(star=None)) - {"-"}
        self._uroman = None

    def sung(self, seconds, words):
        """Probabilities of a song in which `words` are sung at the given times, a letter every 40 ms."""
        p = np.full((int(seconds / FRAME), len(self.letters)), 1e-6, np.float32)
        p[:, 0] = 1
        for at, word in words:
            for n, letter in enumerate(word):
                t = round(at / FRAME) + 2 * n
                p[t, 0], p[t, self.letters[letter]] = 0.02, 0.98
        logp = np.log(p)
        logp[:, -1] = 0
        return logp


class Timing(unittest.TestCase):
    def setUp(self):
        self.speller = Speller()

    def test_words_are_found_where_they_are_sung(self):
        logp = self.speller.sung(10, [(2, "hold"), (3, "on"), (6, "again")])
        first, pause, second = self.speller.align_song(logp, FRAME, [["Hold", "on"], [], ["Again!"]])
        self.assertIsNone(pause)
        self.assertEqual([w.text for w in first + second], ["Hold", "on", "Again!"])
        for word, at in zip(first + second, (2, 3, 6)):
            self.assertAlmostEqual(word.start, at, delta=0.03)

    def test_a_number_lies_between_its_neighbours(self):
        logp = self.speller.sung(10, [(2, "only"), (4, "hours")])
        for text in (["only", "24", "hours"], ["only", "24", "7", "hours"], ["7", "only", "hours", "24"]):
            line = self.speller.align_song(logp, FRAME, [text])[0]
            self.assertEqual([w.text for w in line], text)
            times = [t for w in line for t in (w.start, w.end)]
            self.assertEqual(times, sorted(times))
            self.assertAlmostEqual(line[text.index("only")].start, 2, delta=0.03)
            self.assertAlmostEqual(line[text.index("hours")].start, 4, delta=0.03)

    def test_a_repeated_line_stays_at_its_own_place(self):
        logp = self.speller.sung(20, [(3, "again"), (12, "again")])
        line = self.speller.align_song(logp, FRAME, [["again"]], [(12.4, align.PRICE_TIGHT)])[0]
        self.assertAlmostEqual(line[0].start, 12, delta=0.03)

    def test_clear_lines_correct_the_places_of_the_others(self):
        labels = [float(10 * n) for n in range(8)]
        found = [[align.Word("la", t + 1.5, t + 2, 0.6)] for t in labels]
        found[3] = [align.Word("la", 36.0, 36.2, 0.01)]
        places = align.pulled_by_clear(labels, found, [(t, align.PRICE_LOOSE) for t in labels])
        self.assertAlmostEqual(places[3][0], 31.5)
        self.assertEqual(places[3][1], align.PRICE_TIGHT)

    def test_no_word_is_put_into_silence(self):
        logp = self.speller.sung(20, [(2, "taking")])
        # "over" is mumbled right after, and something in the quiet part looks more like it.
        for at, sure in ((3, 0.001), (15, 0.02)):
            for n, letter in enumerate("over"):
                logp[round(at / FRAME) + 2 * n, self.speller.letters[letter]] = np.log(sure)
        silent = np.zeros(len(logp), bool)
        silent[round(5 / FRAME):] = True
        self.assertGreater(self.speller.align_song(logp, FRAME, [["taking", "over"]])[0][1].start, 14)
        self.assertLess(self.speller.align_song(logp, FRAME, [["taking", "over"]], None, silent)[0][1].start, 4)

    def test_a_word_is_held_until_the_voice_falls(self):
        level = np.full(500, 0.2)  # guitars leak in all the time
        level[100:250] = 1.0
        self.assertAlmostEqual(align.held_until(level, align.Word("me", 2.0, 2.3, 0.5), 9.0), 5.0, delta=0.05)
        self.assertAlmostEqual(align.held_until(level, align.Word("me", 2.0, 2.3, 0.5), 4.0), 4.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
