# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import itertools
import unittest

import run_configuration as rc


class LadderTest(unittest.TestCase):

    def test_quality_falls_along_every_ladder(self) -> None:
        for codec, ladder in rc.LADDERS.items():
            with self.subTest(codec):
                falling = ladder.settings
                if ladder.option == "quality":
                    falling = tuple(-setting for setting in falling)
                self.assertTrue(all(a < b for a, b in itertools.pairwise(falling)))

    def test_only_the_encoders_compared_at_equal_distance_have_a_tenth_setting(self) -> None:
        self.assertEqual({codec: len(ladder.settings) for codec, ladder in rc.LADDERS.items()},
                         {"cujpegxl": 9, "libjxl": 10, "gjxl": 10, "nvjpeg": 9, "nvjpeg2000": 9,
                          "nvenc-hevc": 9, "nvenc-av1": 9})

    def test_settings_are_assigned_to_ascending_distances_of_cujpegxl(self) -> None:
        for codec, ladder in rc.LADDERS.items():
            with self.subTest(codec):
                self.assertEqual(list(ladder.by_distance),
                                 [d for d in rc.DISTANCES if d in ladder.by_distance])

    def test_every_ladder_has_a_setting_for_each_timed_distance(self) -> None:
        for codec, ladder in rc.LADDERS.items():
            with self.subTest(codec):
                self.assertLessEqual(set(rc.TIMED_DISTANCES), set(ladder.by_distance))

    def test_timed_settings_leave_out_the_other_distances_and_the_lowest_setting(self) -> None:
        ladder = rc.Ladder("quality", {0.5: 90, 0.7: 80, 1.0: 70, 2.0: 60, 4.0: 50}, lowest=40)
        self.assertEqual(ladder.settings, (90, 80, 70, 60, 50, 40))
        self.assertEqual(ladder.timed_settings, (90, 70, 60, 50))


class TimedRunTest(unittest.TestCase):

    def test_gjxl_settles_the_clocks_only_where_they_are_not_locked(self) -> None:
        self.assertEqual({machine: rc.timed_run("gjxl", machine).untimed_seconds
                          for machine in (rc.GTX_1080_TI, rc.RTX_5060, rc.ORIN)},
                         {rc.GTX_1080_TI: 10, rc.RTX_5060: 10, rc.ORIN: 0})


if __name__ == "__main__":
    unittest.main()
