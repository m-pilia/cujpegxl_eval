# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import unittest

import timing_conditions


class ClockRateTest(unittest.TestCase):

    def _describe(self, adjusted_seconds: float, raw_seconds: float) -> str | None:
        samples = iter([(5.0, 7.0), (5.0 + adjusted_seconds, 7.0 + raw_seconds)])
        return timing_conditions.ClockRate(lambda: next(samples)).describe_error()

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


if __name__ == "__main__":
    unittest.main()
