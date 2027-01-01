# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import unittest

import tables
from intervals import Interval


def _run(depth: int, distance: float = 1.0, input_name: str = "uvg_r", dropped: int = 0,
         p50_ms: float = 5.0, gpu_busy_share: float = 0.5, cpu_share: float = 0.25,
         memory_mb: float = 100.0) -> dict:
    return {"input": input_name, "distance": distance, "pipeline_depth": depth,
            "released_frames": 100, "dropped_frames": dropped, "late_frames": 0,
            "latency_ms": {name: Interval(p50_ms, None, None) for name in ("p50", "p99")},
            "latency_max_ms": 6.0, "energy_mj": {"module": 20.0},
            "energy_above_baseline_mj": {"module": 10.0},
            "gpu_busy_share": gpu_busy_share, "cpu_share": cpu_share,
            "encoder_memory_mb": memory_mb}


def _rows(*runs: dict, chosen_depth: int) -> list[str]:
    table = tables.condensed_real_time([{"resolution": "2160p", "fps": 60, "runs": runs,
                                         "pipeline_depth": chosen_depth}])
    _, rows = table.split("(100 frames per run)} \\\\\n")
    return rows.split("\\bottomrule")[0].splitlines()


class CondensedRealTimeTest(unittest.TestCase):

    def test_depths_up_to_the_chosen_one_are_shown(self) -> None:
        rows = _rows(_run(1, dropped=7), _run(2), _run(3), _run(2, 0.5),
                     _run(2, 0.5, input_name="noise"), chosen_depth=2)
        self.assertEqual([row.split(" & ")[:4] for row in rows], [
            ["UVG", "1", "1", "7"], ["UVG", "1", "2", "0"], ["UVG", "0.5", "2", "0"],
            ["Noise", "0.5", "2", "0"]])

    def test_repeated_runs_share_a_row_with_their_range(self) -> None:
        [row, _] = _rows(_run(1, p50_ms=5), _run(2), _run(3), _run(1, p50_ms=7),
                         _run(1, p50_ms=6), _run(1, 3.0), chosen_depth=1)
        self.assertEqual(row.split(" & ")[3:7], ["0", "0", "5.00--7.00", "5.00--7.00"])

    def test_cpu_and_gpu_use_in_percent(self) -> None:
        [row, _] = _rows(_run(1, gpu_busy_share=0.384, cpu_share=0.171), _run(2), _run(3),
                         _run(1, gpu_busy_share=0.376, cpu_share=0.169),
                         _run(1, gpu_busy_share=0.4, cpu_share=0.168), _run(1, 3.0),
                         chosen_depth=1)
        self.assertEqual(row.split(" & ")[8:10], ["17", "38--40"])

    def test_memory(self) -> None:
        [repeated, single] = _rows(_run(1, memory_mb=97.0), _run(2), _run(3),
                                   _run(1, memory_mb=95.4), _run(1, memory_mb=103.2),
                                   _run(1, 3.0, memory_mb=91.3), chosen_depth=1)
        self.assertEqual([row.split(" & ")[10] for row in (repeated, single)], ["95--103", "91"])


if __name__ == "__main__":
    unittest.main()
