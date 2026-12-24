# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import json
import unittest

import compare_machines
import run_configuration as rc
from testing_results import SCORE, ResultsTest


class CompareMachinesTest(ResultsTest):

    def _compare(self, machine: str) -> tuple[int, str]:
        return self.call(compare_machines.main, machine,
                         f"--output={self.root / 'output.json'}",
                         f"--rtx5060-results={self.root / rc.RTX_5060 / 'results'}",
                         f"--rtx5060-scores={self.root / rc.RTX_5060 / 'scores'}")

    def _comparison(self, machine: str) -> dict:
        status, output = self._compare(machine)
        self.assertEqual(status, 0, output)
        return json.loads((self.root / "output.json").read_text())

    def test_only_efforts_with_other_sizes_are_encoded_again(self) -> None:
        # Over 4 distances: a mean of 0, and mean absolute differences of 0.55% and 0.45%.
        self.sizes = {"libjxl_effort=2_heap=kept_distance=0.5_3840x2160": 1.011,
                      "libjxl_effort=2_heap=kept_distance=2.0_3840x2160": 0.989,
                      "libjxl_effort=3_heap=kept_distance=0.5_3840x2160": 1.009,
                      "libjxl_effort=3_heap=kept_distance=2.0_3840x2160": 0.991,
                      # Not part of the comparison.
                      "libjxl_effort=4_heap=kept_distance=0.5_1920x1080": 2,
                      "gjxl_effort=5_heap=kept_distance=0.5_3840x2160": 2}
        self.write_results(rc.RTX_5060, ("uvg_f",))
        self.write_results(rc.GTX_1080_TI, rounds=rc.ROUNDS)
        comparison = self._comparison(rc.GTX_1080_TI)
        self.assertEqual(comparison["stages"], ["libjxl_e2"])
        self.assertEqual([(row["codec"], row["effort"]) for row in comparison["file_size"]],
                         [("libjxl", effort) for effort in rc.TIMED_FRAME_EFFORTS])

    def test_a_file_that_is_encoded_with_both_heaps_counts_once(self) -> None:
        self.write_results(rc.RTX_5060, ("clic", "jpeg_ai", "uvg_f"))
        self.sizes = {f"{codec}_effort=2_heap={heap}_distance=1.0_3840x2160": 1.02
                      for codec in ("libjxl", "gjxl") for heap in rc.HEAPS}
        self.write_results(rc.ORIN, ("clic", "jpeg_ai", "comparison"), rc.ROUNDS)
        # 3 frames at 4 distances.
        self.assertEqual(
            [(row["codec"], row["count"], round(row["mean_absolute"], 4))
             for row in self._comparison(rc.ORIN)["file_size"] if row["effort"] == 2],
            [("gjxl", 12, 0.005), ("libjxl", 12, 0.005)])

    def test_a_file_that_depends_on_the_heap_counts_with_both_sizes(self) -> None:
        self.write_results(rc.RTX_5060, ("uvg_f",))
        self.sizes = {"libjxl_effort=2_heap=default_distance=1.0_3840x2160": 1.05}
        self.write_results(rc.GTX_1080_TI, rounds=rc.ROUNDS)
        [row] = [row for row in self._comparison(rc.GTX_1080_TI)["file_size"]
                 if row["effort"] == 2]
        self.assertEqual((row["count"], round(row["mean_absolute"], 4)), (15, 0.01))

    def test_all_efforts_are_encoded_again_if_the_quality_differs(self) -> None:
        self.scores = {"gjxl_effort=7_distance=1.0_3840x2160": SCORE - 0.2,
                       "libjxl_effort=1_distance=1.0_3840x2160": SCORE + 0.09,
                       "cujpegxl_distance=0.5_8x2": SCORE + 1}
        still_images = ("clic", "jpeg_ai")
        self.write_results(rc.RTX_5060, (*still_images, "uvg_f"))
        self.write_results(rc.ORIN, (*still_images, "comparison"), rc.ROUNDS)
        comparison = self._comparison(rc.ORIN)
        self.assertEqual(comparison["stages"],
                         [f"gjxl_e{effort}" for effort in rc.TIMED_FRAME_EFFORTS])
        self.assertEqual([row["input"] for row in comparison["cujpegxl"]], list(still_images))
        differences = comparison["cujpegxl"][0]["ssimulacra2"]
        # 3 images at 9 distances.
        self.assertEqual(differences["count"], 27)
        self.assertAlmostEqual(differences["mean_absolute"], 1 / 27)
        self.assertAlmostEqual(differences["largest_absolute"], 1)

    def test_incomplete_results_are_refused(self) -> None:
        self.write_results(rc.RTX_5060, ("uvg_f",))
        self.write_results(rc.GTX_1080_TI, rounds=rc.ROUNDS - 1)
        status, output = self._compare(rc.GTX_1080_TI)
        self.assertEqual(status, 1)
        self.assertIn("runs of round_5", output)

    def test_files_of_several_commits_are_refused(self) -> None:
        self.write_results(rc.RTX_5060, ("uvg_f",))
        self.commits = {"libjxl_effort=1_heap=kept_distance=1.0_3840x2160": "other"}
        self.write_results(rc.GTX_1080_TI, rounds=rc.ROUNDS)
        status, output = self._compare(rc.GTX_1080_TI)
        self.assertEqual(status, 1)
        self.assertIn("several commits", output)


if __name__ == "__main__":
    unittest.main()
