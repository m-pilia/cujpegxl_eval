# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import unittest

import tegrastats


def _sample(*loads: int, gpu_load: int = 50) -> tegrastats.Sample:
    return tegrastats.Sample(loads, (1510,) * 6, gpu_load, {})


class TegrastatsTest(unittest.TestCase):

    def test_parse(self) -> None:
        sample = tegrastats.parse(
            "12-24-2026 01:43:46 RAM 3586/7619MB (lfb 29x4MB) CPU [8%@1510,15%@1510,72%@1510,"
            "15%@1510,7%@1510,0%@729] GR3D_FREQ 55% cpu@57.187C gpu@56.781C VDD_IN 6539mW/5887mW")
        self.assertEqual(sample, tegrastats.Sample(
            (8, 15, 72, 15, 7, 0), (1510,) * 5 + (729,), 55, {"cpu": 57.187, "gpu": 56.781}))

    def test_cluster_of_the_busiest_core(self) -> None:
        in_first, in_second = _sample(9, 0, 0, 0, 5, 0), _sample(1, 0, 0, 0, 0, 7)
        in_both = _sample(9, 0, 0, 0, 9, 0)
        shares = tegrastats.cluster_shares([in_first] * 3 + [in_second])
        self.assertEqual(shares, {"0-3": 0.75, "4-5": 0.25})
        self.assertEqual(tegrastats.cluster_label(shares), "0-3")
        self.assertEqual(tegrastats.cluster_label(tegrastats.cluster_shares(
            [in_first, in_first, in_both])), tegrastats.MIXED)

    def test_samples_with_gpu_use(self) -> None:
        idle, busy = _sample(1, gpu_load=0), _sample(1, gpu_load=3)
        self.assertEqual(tegrastats.with_gpu_use([idle, busy]), [busy])


if __name__ == "__main__":
    unittest.main()
