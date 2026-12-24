# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import unittest

import numpy as np
from intervals import mean_interval, percentile_intervals


class MeanIntervalTest(unittest.TestCase):

    def test_interval_of_the_rounds_alone(self) -> None:
        # Round means 1, 2 and 3 without differences between frames: a standard error of
        # 1 / sqrt(3), and the t quantile 4.303 for 2 degrees of freedom.
        interval = mean_interval(np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]))
        self.assertAlmostEqual(interval.value, 2.0)
        self.assertAlmostEqual(interval.high - 2.0, 4.303 / math.sqrt(3), places=3)
        self.assertAlmostEqual(2.0 - interval.low, 4.303 / math.sqrt(3), places=3)

    def test_no_interval_from_one_round(self) -> None:
        self.assertEqual(mean_interval(np.array([[1.0, 3.0]])), (2.0, None, None))

    def test_no_width_without_variation(self) -> None:
        self.assertEqual(mean_interval(np.full((5, 16), 2.0)), (2.0, 2.0, 2.0))

    def test_covers_the_true_mean_in_about_95_percent_of_simulated_experiments(self) -> None:
        generator = np.random.default_rng(1)
        experiments = 4000
        for of_rounds, of_frames in ((0.02, 0.0), (0.02, 0.05), (0.01, 0.1)):
            with self.subTest(of_rounds=of_rounds, of_frames=of_frames):
                covered = 0
                for _ in range(experiments):
                    interval = mean_interval(generator.normal(0, of_rounds, (5, 1))
                                             + generator.normal(0, of_frames, (1, 16))
                                             + generator.normal(0, 0.01, (5, 16)))
                    covered += interval.low <= 0 <= interval.high
                self.assertAlmostEqual(covered / experiments, 0.95, delta=0.015)


class PercentileIntervalsTest(unittest.TestCase):

    def test_percentiles_are_those_of_the_nearest_rank(self) -> None:
        values = np.arange(101.0)
        [median, p99] = percentile_intervals(values[::-1], values // 10, [0.5, 0.99])
        self.assertEqual((median.value, p99.value), (50, 99))

    def test_interval_spans_blocks_that_differ(self) -> None:
        values = np.repeat([1.0, 2.0], 50)
        [median] = percentile_intervals(values, np.repeat([0, 1], 50), [0.5])
        self.assertEqual((median.low, median.high), (1, 2))

    def test_no_interval_from_one_block(self) -> None:
        self.assertEqual(percentile_intervals(np.arange(3.0), np.zeros(3), [0.5]),
                         [(1.0, None, None)])


if __name__ == "__main__":
    unittest.main()
