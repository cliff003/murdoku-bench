"""The Markdown tables print percentages from counts, not from the rounded CSV rates."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import render_results as render  # noqa: E402


class Percentages(unittest.TestCase):
    def test_cell_rounds_once(self):
        # 15/106 = 14.1509%. Its CSV rate, 0.1415, would print as 14.1 if rounded again.
        row = {"solved": "15", "valid": "106", "solve_rate": "0.1415", "ci_low": "0.0879", "ci_high": "0.2196"}
        self.assertEqual(render.cell(row), "15/106 (14.2% [8.8, 22.0])")

    def test_cell_interval_comes_from_counts(self):
        # The lower bound is 18.96%; its CSV value, 0.1895 or 0.1896, must not decide the printed digit.
        row = {"solved": "28", "valid": "106", "solve_rate": "0.2642", "ci_low": "0.1895", "ci_high": "0.3547"}
        self.assertEqual(render.cell(row), "28/106 (26.4% [19.0, 35.5])")

    def test_share_recovers_the_count(self):
        self.assertEqual(render.share({"valid": "106", "x": "0.1415"}, "x"), "14.2")

    def test_missing_run(self):
        self.assertEqual(render.cell(None), "—")


if __name__ == "__main__":
    unittest.main()
