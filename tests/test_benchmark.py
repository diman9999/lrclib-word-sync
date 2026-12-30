"""The measuring itself, on made-up songs."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark


class Measuring(unittest.TestCase):
    ref = benchmark.Reference([["hold", "on"], ["again"]], [[1.0, 2.0], [5.0]])

    def test_lines_end_where_the_dataset_says(self):
        with tempfile.TemporaryDirectory() as folder:
            words, times = os.path.join(folder, "a.txt"), os.path.join(folder, "a.csv")
            with open(words, "w", encoding="utf-8") as fh:
                fh.write("hold\non\nagain\n")
            with open(times, "w", encoding="utf-8") as fh:
                fh.write("word_start,word_end,line_end\n1.0,1.5,nan\n2.0,2.5,2.5\n5.0,6.0,6.0\n")
            self.assertEqual(benchmark.read_reference(words, times), self.ref)

    def test_errors_have_a_direction_and_missing_words_count_as_misses(self):
        off = benchmark.errors(self.ref, [[1.05, 1.8], None])
        np.testing.assert_allclose(off, [0.05, -0.2, np.nan])
        scores = benchmark.summary(off)
        self.assertAlmostEqual(scores["mean"], 0.125)
        self.assertAlmostEqual(scores["within_0.1"], 1 / 3)
        self.assertAlmostEqual(scores["within_0.3"], 2 / 3)
        self.assertAlmostEqual(scores["timed"], 2 / 3)

    def test_a_lost_line_is_not_hidden(self):
        with self.assertRaises(ValueError):
            benchmark.errors(self.ref, [[1.0, 2.0]])

    def test_hints_are_inexact_in_order_and_the_same_every_time(self):
        starts = [1.0, 1.1, 5.0, 9.0]
        hints = benchmark.inexact(starts, "song", 0.5, 0.25)
        self.assertEqual(hints, benchmark.inexact(starts, "song", 0.5, 0.25))
        self.assertNotEqual(hints, starts)
        self.assertEqual(hints, sorted(hints))


if __name__ == "__main__":
    unittest.main()
