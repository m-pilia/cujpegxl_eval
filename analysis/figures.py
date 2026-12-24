# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The figures, as EPS files in the widths of one and two columns."""

from __future__ import annotations

import pathlib
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("ps")

import names
import run_configuration as rc
from compression import ANCHOR, Comparison
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter, NullFormatter

_MILLIMETRE = 1 / 25.4
ONE_COLUMN = 84 * _MILLIMETRE
TWO_COLUMNS = 174 * _MILLIMETRE

_SECONDARY = "#666666"
_GRID = "#dddddd"
_SETTINGS = {
    "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    # Embeds the fonts as text that journals accept.
    "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": _GRID, "grid.linewidth": 0.5,
    "lines.linewidth": 1.2, "lines.markersize": 5, "legend.frameon": False,
}

# Colour, marker and line of the codecs; the markers and lines alone tell them apart in print
# without colour.
_STYLES = {
    ANCHOR: ("#191919", "o", "-"),
    "libjxl": ("#257de0", "s", "-"),
    "libjxl e1": ("#257de0", "s", "--"),
    "libjxl e7": ("#257de0", "s", "-"),
    "gjxl": ("#f47230", "^", "-"),
    "gjxl e1": ("#f47230", "^", "--"),
    "gjxl e7": ("#f47230", "^", "-"),
    "nvjpeg": ("#00b894", "D", ":"),
    "nvjpeg2000": ("#00b894", "v", "-."),
    "nvenc-hevc p7 intra": ("#6a4ce2", "P", "--"),
    "nvenc-hevc p7 inter": ("#6a4ce2", "P", "-"),
    "nvenc-av1 p7 intra": ("#ec4647", "X", "--"),
    "nvenc-av1 p7 inter": ("#ec4647", "X", "-"),
}
_STILL_IMAGE_CURVES = (ANCHOR, "libjxl e1", "libjxl e7", "gjxl e1", "gjxl e7", "nvjpeg",
                       "nvjpeg2000")
_DEPTH_LINES = {1: "-", 2: "--", 3: ":"}


def _style(curve: str) -> dict:
    colour, marker, line = _STYLES[curve]
    # Hollow markers go with the dashed lines.
    return {"color": colour, "marker": marker, "linestyle": line,
            "markerfacecolor": "white" if line == "--" else colour}


def _save(figure: plt.Figure, path: pathlib.Path) -> None:
    figure.savefig(path)
    plt.close(figure)


def _plain_ticks(axis: matplotlib.axis.Axis, ticks: Sequence[float] | None = None) -> None:
    if ticks is not None:
        axis.set_ticks(ticks)
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())


def _legend_below(figure: plt.Figure, axes: Axes, columns: int) -> None:
    figure.legend(*axes.get_legend_handles_labels(), loc="outside lower center", ncols=columns,
                  handlelength=3.2)


def rate_distortion(comparison: Comparison, path: pathlib.Path) -> None:
    """The mean bit rate and quality at each setting."""
    points = comparison.to_json()["points"]
    with plt.rc_context(_SETTINGS):
        figure, panels = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 82 * _MILLIMETRE),
                                      layout="constrained")
        for axes, (metric, label) in zip(panels, (("ssimulacra2", "SSIMULACRA2"),
                                                  ("ms_ssim", "MS-SSIM (dB)"))):
            for curve in [curve for curve in _STYLES if curve in points]:
                axes.plot([point["bpp"] for point in points[curve]],
                          [point[metric] for point in points[curve]],
                          label=names.codec(curve), **_style(curve))
            axes.set_xscale("log", base=2)
            _plain_ticks(axes.xaxis)
            axes.set_xlabel("Bits per pixel")
            axes.set_ylabel(label)
        _legend_below(figure, panels[0], 4)
        _save(figure, path)


def time_against_distance(rows_by_machine: Mapping[str, Sequence[dict]],
                          path: pathlib.Path) -> None:
    """At 2160p. Codecs without a distance are at the one with a similar quality."""
    with plt.rc_context(_SETTINGS):
        figure, panels = plt.subplots(1, len(rows_by_machine), layout="constrained",
                                      figsize=(TWO_COLUMNS, 82 * _MILLIMETRE), squeeze=False)
        for axes, (machine, rows) in zip(panels[0], rows_by_machine.items()):
            shown = {row["codec"]: row["by_distance"] for row in rows
                     if row["resolution"] == rc.RESOLUTIONS[0]
                     and row["heap"] != rc.DEFAULT_HEAP and row["huffman"] != "default"}
            for curve in _STILL_IMAGE_CURVES:
                axes.plot([setting["distance"] for setting in shown[curve]],
                          [setting["time_ms"].value for setting in shown[curve]],
                          label=names.codec(curve), **_style(curve))
            axes.set_xscale("log", base=2)
            axes.set_yscale("log")
            _plain_ticks(axes.xaxis, rc.TIMED_DISTANCES)
            _plain_ticks(axes.yaxis)
            axes.set_title(names.MACHINES[machine])
            axes.set_xlabel("Distance")
        panels[0][0].set_ylabel("Single-frame time (ms)")
        _legend_below(figure, panels[0][0], 4)
        _save(figure, path)


def frontier(rows: Sequence[dict], comparison: Comparison, path: pathlib.Path) -> None:
    """Single-frame speed at 2160p against the BD-rate on the same frames."""
    speeds = {row["codec"]: row["mp_per_s"] for row in rows
              if row["resolution"] == rc.RESOLUTIONS[0] and row["heap"] != rc.DEFAULT_HEAP}
    with plt.rc_context(_SETTINGS):
        figure, axes = plt.subplots(figsize=(ONE_COLUMN, 70 * _MILLIMETRE), layout="constrained")
        axes.plot(speeds[ANCHOR], 0, label=ANCHOR, **_style(ANCHOR))
        for codec, offset in (("libjxl", (0, 5)), ("gjxl", (0, -11))):
            efforts = [(effort, speeds[f"{codec} e{effort}"], rate) for effort
                       in rc.TIMED_FRAME_EFFORTS
                       if (rate := comparison.rate(f"{codec} e{effort}").summary.mean) is not None]
            axes.plot([speed for _, speed, _ in efforts], [rate for _, _, rate in efforts],
                      label=codec, **_style(codec))
            for effort, speed, rate in efforts:
                axes.annotate(f"e{effort}", (speed, rate), offset, textcoords="offset points",
                              ha="center", color=_SECONDARY)
        axes.set_xscale("log")
        _plain_ticks(axes.xaxis)
        axes.margins(0.08, 0.12)
        axes.set_xlabel("Single-frame speed (MP/s)")
        axes.set_ylabel("BD-rate, SSIMULACRA2 (%)")
        _legend_below(figure, axes, 3)
        _save(figure, path)


def real_time_latency(targets: Sequence[dict], path: pathlib.Path) -> None:
    """The share of frames whose latency exceeds a value, by pipeline depth, at distance 1."""
    with plt.rc_context(_SETTINGS):
        figure, panels = plt.subplots(1, len(targets), layout="constrained", sharey=True,
                                      figsize=(TWO_COLUMNS, 70 * _MILLIMETRE), squeeze=False)
        for axes, target in zip(panels[0], targets):
            for (depth, curve), colour in zip(target["exceeded_latency_ms"].items(),
                                              ("#191919", "#257de0", "#f47230")):
                axes.plot(curve["latency_ms"], curve["share_of_frames"], color=colour,
                          linestyle=_DEPTH_LINES[depth], label=f"Pipeline depth {depth}")
            axes.axvline(1000 / target["fps"], color=_SECONDARY, linestyle=(0, (6, 4)),
                         linewidth=1, label="Frame period")
            axes.set_yscale("log")
            axes.set_title(f"{target['resolution']}, {target['fps']} fps")
            axes.set_xlabel("Latency (ms)")
        panels[0][0].set_ylabel("Share of frames above")
        _legend_below(figure, panels[0][0], 4)
        _save(figure, path)
