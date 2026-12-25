# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import unittest

import compression
import rd_curves

CODEC = "libjxl e7"
HIGHER_IS_BETTER = ("ssimulacra2", "ms_ssim", "psnr", "psnr_y")


def _records(codec: str, effort: int | None,
             log_ratios: dict[str, list[float]]) -> list[rd_curves.Record]:
    """Curves with the given log ratios, by metric and image, against one with zeros."""
    group = rd_curves.Group("clic", "native", "rgb")
    curve = rd_curves.Curve(codec, effort, None, None, None, "", None)
    images = range(len(log_ratios["butteraugli"]))
    return [rd_curves.Record(
        group, curve, f"{image}.png", f"d={distance}", math.exp(-distance),
        {metric: rd_curves.METRICS[metric].orient(-distance - values[image])
         for metric, values in log_ratios.items()})
            for image in images for distance in (0.5, 1.0, 1.6, 2.5, 4.0)]


def _compare(log_ratios: list[float], **by_metric: list[float]) -> compression.Comparison:
    """Butteraugli is in favour of cujpegxl unless given."""
    images = len(log_ratios)
    codec = {**dict.fromkeys(HIGHER_IS_BETTER, log_ratios), "butteraugli": [0.2] * images,
             **by_metric}
    return compression.compare({
        "cujpegxl": _records("cujpegxl", None, dict.fromkeys(rd_curves.METRICS, [0.0] * images)),
        CODEC: _records("libjxl", 7, codec)})


class BetterEncoderTest(unittest.TestCase):

    def test_better_by_all_metrics_but_butteraugli(self) -> None:
        for log_ratios, better in (([0.10, 0.11, 0.12], "cujpegxl"),
                                   ([-0.10, -0.11, -0.12], CODEC)):
            comparison = _compare(log_ratios)
            self.assertAlmostEqual(comparison.rate(CODEC).summary.mean,
                                   100 * math.expm1(log_ratios[1]))
            self.assertEqual(comparison.to_json()["better_encoder"], {CODEC: better})

    def test_no_claim_if_one_metric_disagrees(self) -> None:
        for metric in HIGHER_IS_BETTER:
            # The opposite sign, and an interval of 0.1 +- 4.303 * 0.1 / sqrt(3).
            for values in ([-0.10, -0.11, -0.12], [0.0, 0.1, 0.2]):
                for sign in (1, -1):
                    with self.subTest(metric=metric, values=values, sign=sign):
                        comparison = _compare([sign * d for d in (0.10, 0.11, 0.12)],
                                              **{metric: [sign * d for d in values]})
                        self.assertIsNone(comparison.better_encoder(CODEC))

    def test_no_claim_for_equal_files_or_without_an_interval(self) -> None:
        for log_ratios in ([0.0, 0.0, 0.0], [0.1]):
            self.assertIsNone(_compare(log_ratios).better_encoder(CODEC))


if __name__ == "__main__":
    unittest.main()
