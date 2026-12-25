# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""BD-rates of all codecs against cujpegxl, by experiment."""

from __future__ import annotations

import collections
import dataclasses
import io
import json
import pathlib
from statistics import fmean

import compare_machines
import rd_curves
import run_configuration as rc
from evaluation_results import Evaluation, RecordsByCurve, without_units
from PIL import Image, ImageCms

ANCHOR = "cujpegxl"
# The windows of a BD-rate are above and below the quality at this setting of the anchor.
SPLIT = "d=1.6"
# One encoder compresses better, without naming a metric, only if it does by all of these.
_METRICS_OF_CLAIM = ("ssimulacra2", "ms_ssim", "psnr", "psnr_y")

_OPERATIONS = pathlib.Path(__file__).with_name("ablation_operations.json")


@dataclasses.dataclass(frozen=True)
class Comparison:
    """The curves of one input, compared with cujpegxl on the same input."""

    rates: list[rd_curves.BdRate]
    curves: RecordsByCurve

    def rate(self, curve: str, metric: str = rd_curves.TESTED_METRIC,
             window: str = "full") -> rd_curves.BdRate:
        [rate] = [rate for rate in self.rates
                  if (rate.curve, rate.metric, rate.window) == (curve, metric, window)]
        return rate

    def curve_names(self) -> list[str]:
        return list(dict.fromkeys(rate.curve for rate in self.rates))

    def better_encoder(self, curve: str) -> str | None:
        """`curve` or cujpegxl; None if neither can be said to compress better."""
        summaries = [self.rate(curve, metric).summary for metric in _METRICS_OF_CLAIM]
        if any(summary.ci_low is None for summary in summaries):
            return None
        if all(summary.ci_low > 0 for summary in summaries):
            return ANCHOR
        if all(summary.ci_high < 0 for summary in summaries):
            return curve
        return None

    def to_json(self) -> dict:
        return {"bd_rates": [rate.to_json() for rate in self.rates],
                "better_encoder": {curve: self.better_encoder(curve)
                                   for curve in self.curve_names()},
                "points": {name: mean_points(records) for name, records in self.curves.items()}}


def mean_points(records: list[rd_curves.Record]) -> list[dict]:
    """By setting, the means over the images or sequences."""
    by_setting = collections.defaultdict(list)
    for record in records:
        by_setting[record.param_value].append(record)
    return [{"setting": setting, "bpp": fmean(record.bpp for record in same),
             **{metric: fmean(values) if None not in (values := [
                 record.metrics[metric] for record in same]) else None
                for metric in rd_curves.METRICS}}
            for setting, same in sorted(by_setting.items())]


def compare(curves: RecordsByCurve, anchor: list[rd_curves.Record] | None = None) -> Comparison:
    anchor = anchor or curves[ANCHOR]
    labels = {records[0].curve: name for name, records in (*curves.items(), (ANCHOR, anchor))}
    return Comparison([rate for name, records in curves.items() if records is not anchor
                       for rate in rd_curves.bd_rates(records, anchor, labels, SPLIT)], curves)


def _adjust_together(comparisons: dict[str, Comparison]) -> dict[str, Comparison]:
    rd_curves.adjust_p_values(rate for comparison in comparisons.values()
                              for rate in comparison.rates)
    return comparisons


def _has_adobe_rgb_profile(path: pathlib.Path) -> bool:
    with Image.open(path) as image:
        profile = image.info.get("icc_profile")
    return profile is not None and "Adobe RGB" in ImageCms.getProfileDescription(
        ImageCms.ImageCmsProfile(io.BytesIO(profile)))


def still_images(evaluation: Evaluation, datasets: pathlib.Path) -> dict[str, Comparison]:
    """The subset of JPEG AI is descriptive: it has no test, as its images are tested already."""
    jpeg_ai = evaluation.records(rc.RTX_5060, "jpeg_ai")
    comparisons = _adjust_together({
        "clic": compare(evaluation.records(rc.RTX_5060, "clic")),
        "jpeg_ai": compare(jpeg_ai),
        "clic_rgb": compare(evaluation.records(rc.RTX_5060, "clic_rgb"))})
    adobe_rgb = [unit for unit in sorted({record.unit for record in jpeg_ai[ANCHOR]})
                 if _has_adobe_rgb_profile(datasets / "jpeg_ai" / unit)]
    subset = compare(without_units(jpeg_ai, adobe_rgb))
    for rate in subset.rates:
        rate.p_value = None
    return {**comparisons, "jpeg_ai_without_adobe_rgb": subset}


def videos(evaluation: Evaluation) -> Comparison:
    return _adjust_together({"uvg_v": compare(evaluation.records(rc.RTX_5060, "uvg_v"))})["uvg_v"]


def compare_files(evaluation: Evaluation) -> dict[str, dict]:
    """By machine, how much the files of the same encoders differ from those of the RTX 5060."""
    machines = evaluation.machines
    return {name: compare_machines.compare(machines[name], machines[rc.RTX_5060])
            for name in rc.CODECS_WITH_FILES_OF_RTX_5060}


def timed_frames(evaluation: Evaluation, differences: dict[str, dict]) -> dict[str, Comparison]:
    """By machine. Encoders without files of their own on a machine have those of the RTX 5060."""
    reference = evaluation.records(rc.RTX_5060, "uvg_f")
    comparisons = {rc.RTX_5060: compare(reference)}
    for machine, difference in differences.items():
        curves = reference | evaluation.records(machine, "uvg_f")
        for stage in difference["stages"]:
            curves |= evaluation.records(machine, stage)
        comparisons[machine] = compare(curves)
    return _adjust_together({machine: comparisons[machine] for machine in rc.GPU_NAMES})


def ablation(evaluation: Evaluation) -> Comparison:
    """The curves are named by the variant."""
    curves = {variant: records for variant in rc.ABLATION_VARIANTS
              for records in evaluation.records(rc.ORIN, f"ablation_{variant}", variant).values()}
    anchor = evaluation.records(rc.ORIN, "clic")[ANCHOR]
    return _adjust_together({"clic": compare(curves, anchor)})["clic"]


def ablation_operations() -> dict:
    """The operations per pixel that each simplification saves, derived from the code, and the
    image and setting for those that depend on them."""
    return json.loads(_OPERATIONS.read_text())
