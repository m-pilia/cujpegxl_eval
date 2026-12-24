# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import unittest

import run_configuration as rc
import timing_conditions
from run_results import RunDisturbed


class ClockRateTest(unittest.TestCase):

    def _describe(self, adjusted_seconds: float, raw_seconds: float) -> str | None:
        samples = iter([(5.0, 7.0), (5.0 + adjusted_seconds, 7.0 + raw_seconds)])
        return timing_conditions.describe_clock_rate_error(
            timing_conditions.ClockRate(lambda: next(samples)).error())

    def test_only_the_adjustments_of_a_time_server_are_accepted(self) -> None:
        self.assertIsNone(self._describe(20.01, 20.0))
        self.assertIn("+5.86%", self._describe(21.172, 20.0))
        self.assertIn("-0.20%", self._describe(19.96, 20.0))


class OtherProgramsTest(unittest.TestCase):

    def test_share_leaves_out_this_program_and_its_children(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            stat = pathlib.Path(directory) / "stat"
            # 100 ticks are a second; the busy ones include those of the child.
            stat.write_text("cpu 0 0 0 0 0 0 0 0 0 0\n")
            others = timing_conditions.OtherPrograms(stat)
            subprocess.run([sys.executable, "-c",
                            "import time\nwhile time.process_time() < 0.5: pass"], check=True)
            stat.write_text("cpu 40 10 30 920 0 0 0 0 0 0\n")
            self.assertAlmostEqual(others.cpu_share(), 0.03, delta=0.02)


class ReadGpuLogTest(unittest.TestCase):

    def _read(self, text: str, columns: tuple[str, ...]) -> list[dict[str, str]]:
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "log.csv"
            path.write_text(text)
            return timing_conditions.read_gpu_log(path, columns)

    def test_columns_must_be_the_expected_ones(self) -> None:
        log = ("timestamp, temperature.gpu, power.draw [W]\n"
               "2026/12/24 07:10:24.347, 36, 7.28 W\n2026/12/24 07:10:25.414, 37, [N/A]\n")
        columns = ("timestamp", "temperature.gpu", "power.draw")
        self.assertEqual([sample["power.draw"] for sample in self._read(log, columns)],
                         ["7.28 W", "[N/A]"])
        for expected in (columns[:2], (*columns, "memory.used"), columns[::-1]):
            with self.assertRaisesRegex(RunDisturbed, "nvidia-smi logged"):
                self._read(log, expected)
        with self.assertRaisesRegex(RunDisturbed, "incomplete lines"):
            self._read(log + "2026/12/24 07:10:26.4", columns)


class LockedClocksTest(unittest.TestCase):

    LOCK = rc.CLOCK_LOCKS[rc.RTX_5060]
    # The clocks and the use of the video encoder, as logged on the RTX 5060 once per second.
    RISING = ((13687, 14182, 0), (180, 600, 0), (2490, 2340, 61), (2692, 2325, 53),
              (2692, 2325, 59))
    LOCKED = ((2692, 2325, 60),) * 4 + ((2692, 2340, 57),) * 2

    def _check(self, *samples: tuple[object, object, int]) -> dict[str, tuple[float, float]]:
        return timing_conditions.locked_clocks(
            [{"clocks.current.sm": f"{sm} MHz", "clocks.current.video": f"{video} MHz",
              "utilization.encoder": f"{use} %"} for sm, video, use in samples], self.LOCK)

    def test_the_ranges_leave_out_the_start_and_the_time_without_encodes(self) -> None:
        self.assertEqual(
            self._check(*self.RISING, *self.LOCKED, (180, 0, 0), *self.LOCKED),
            {"clocks.current.sm": (2692, 2692), "clocks.current.video": (2325, 2340)})

    def test_clocks_without_the_lock_are_found(self) -> None:
        for clocks in (
                ((1545, 1447), (1560, 1462), (1545, 1455), (1552, 1462), (1432, 1327)),
                # Clocks that NVENC had for some seconds without the lock.
                ((2797, 2407),) * 5,
                # Another lock.
                ((1492, 1410),) * 5):
            with (self.subTest(clocks),
                  self.assertRaisesRegex(timing_conditions.ClockNotLocked, "sm was")):
                self._check(*self.RISING, *((sm, video, 60) for sm, video in clocks))

    def test_one_sample_with_another_clock_is_enough(self) -> None:
        for sample, column in (((2640, 2325, 60), "sm was 2640 to 2692"),
                               ((2692, 2250, 60), "video was 2250 to 2340")):
            for samples in ((*self.LOCKED, sample), (sample, *self.LOCKED)):
                with (self.subTest(samples),
                      self.assertRaisesRegex(timing_conditions.ClockNotLocked, column)):
                    self._check(*self.RISING, *samples)

    def test_too_few_samples_show_nothing(self) -> None:
        for samples in (self.LOCKED, (*self.RISING, *((2692, 2325, 0),) * 9),
                        (*self.RISING, *(("[Unknown Error]", 2325, 60),) * 9)):
            with self.subTest(samples), self.assertRaisesRegex(RunDisturbed, "only [0-9] times"):
                self._check(*samples)
        self._check(*self.RISING, ("[N/A]", "[N/A]", 60), *self.LOCKED)


if __name__ == "__main__":
    unittest.main()
