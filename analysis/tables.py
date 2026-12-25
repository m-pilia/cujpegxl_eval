# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The LaTeX tables, for the package booktabs."""

from __future__ import annotations

from typing import Callable, Collection, Iterable, Sequence

import names
import run_configuration as rc
from bd_rate import ABOVE, BELOW, FULL
from compression import ANCHOR, Comparison
from intervals import Interval

_NONE = "--"
# Better quality is a lower distance.
_WINDOWS = {ABOVE: "$d<1.6$", BELOW: "$d>1.6$"}


def _escape(text: str) -> str:
    return text.replace("%", r"\%").replace("_", r"\_")


def latex(header: Sequence[str], rows: Iterable[Sequence[object]],
          text_columns: Collection[int] = (0,)) -> str:
    """A tabular; all but the `text_columns` are aligned to the right."""
    alignment = "".join("l" if index in text_columns else "r" for index in range(len(header)))
    lines = [f"\\begin{{tabular}}{{{alignment}}}",
             "\\toprule", " & ".join(header) + r" \\", "\\midrule",
             *(" & ".join(map(str, row)) + r" \\" for row in rows),
             "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def _number(value: float | None, digits: int = 1) -> str:
    if value is None:
        return _NONE
    return f"{value:.{digits}f}" if value >= 0 else f"$-${-value:.{digits}f}"


def _time(value: float) -> str:
    return _number(value, 1 if value >= 100 else 2)


def _with_interval(interval: Interval | None, number: Callable[[float], str] = _number) -> str:
    if interval is None:
        return _NONE
    if interval.low is None:
        return number(interval.value)
    return f"{number(interval.value)} [{number(interval.low)}, {number(interval.high)}]"


def _signed(value: float) -> str:
    return f"$+${_number(value)}" if value > 0 else _number(value)


def _p_value(value: float | None) -> str:
    if value is None:
        return _NONE
    return "$<$0.001" if value < 0.001 else f"{value:.3f}"


def _bd_rate(comparison: Comparison, curve: str, metric: str, window: str) -> str:
    summary = comparison.rate(curve, metric, window).summary
    missing = f" ({summary.n})" if summary.missing else ""
    if summary.mean is None:
        return _NONE
    if metric == "ssimulacra2" and window == FULL:
        return _with_interval(Interval(summary.mean, summary.ci_low, summary.ci_high),
                              _signed) + missing
    return _signed(summary.mean) + missing


def _bd_rate_header() -> list[str]:
    tested, *others = names.METRICS.values()
    return [f"BD-rate, {tested} (\\%) [95\\% CI]", *(f"{metric} (\\%)" for metric in others)]


def bd_rates(comparison: Comparison) -> str:
    """In percent; in parentheses the number of images or sequences if some have no value.

    A dagger marks codecs that can be said to compress better or worse than cujpegxl.
    """
    metrics = list(names.METRICS)
    tested, *others = _bd_rate_header()
    return latex(
        ["Codec", tested, "Adjusted $p$", *others,
         *(f"{names.METRICS['ssimulacra2']}, {window} (\\%)" for window in _WINDOWS.values())],
        [[names.codec(curve) + (r"$^\dagger$" if comparison.better_encoder(curve) else ""),
          _bd_rate(comparison, curve, "ssimulacra2", FULL),
          _p_value(comparison.rate(curve).adjusted_p_value),
          *(_bd_rate(comparison, curve, metric, FULL) for metric in metrics[1:]),
          *(_bd_rate(comparison, curve, "ssimulacra2", window) for window in _WINDOWS)]
         for curve in comparison.curve_names()])


def bd_rate_spread(comparisons: dict[str, Comparison]) -> str:
    """Of SSIMULACRA2 over the images or sequences."""
    rows = []
    for name, comparison in comparisons.items():
        for curve in comparison.curve_names():
            rate = comparison.rate(curve)
            summary = rate.summary
            rows.append([name, names.codec(curve), summary.n, summary.missing,
                         *(_NONE if value is None else _signed(value)
                           for value in (summary.median, summary.min, summary.max)),
                         _number(summary.std_log_ratio, 3), rate.removed_points,
                         _number(summary.mean_coverage, 2), _number(summary.min_coverage, 2)])
    return latex(["Input", "Codec", "$n$", "Missing", "Median (\\%)", "Min. (\\%)", "Max. (\\%)",
                  "SD of $D$", "Removed points", "Mean cover", "Min. cover"], rows,
                 text_columns=(0, 1))


def ablation(comparison: Comparison, operations: dict[str, str]) -> str:
    tested, *others = _bd_rate_header()
    return latex(
        ["Variant", tested, "Adjusted $p$", *others, "Saved operations per pixel"],
        [[variant, _bd_rate(comparison, variant, "ssimulacra2", FULL),
          _p_value(comparison.rate(variant).adjusted_p_value),
          *(_bd_rate(comparison, variant, metric, FULL) for metric in list(names.METRICS)[1:]),
          operations[variant]]
         for variant in rc.ABLATION_VARIANTS], text_columns=(0, 7))


def _timed_name(row: dict) -> str:
    details = [row["huffman"] and f"{row['huffman']} Huffman",
               "default heap, $d=1$" if row["heap"] == rc.DEFAULT_HEAP else None]
    return ", ".join([names.codec(row["codec"]), *filter(None, details)])


def speed(rows: Sequence[dict]) -> str:
    """The rows of one machine. The speedup is that of cujpegxl over the codec."""
    by_resolution = {resolution: [row for row in rows if row["resolution"] == resolution]
                     for resolution in rc.RESOLUTIONS}
    header = [f"{column}, {resolution}" for resolution in rc.RESOLUTIONS
              for column in ("Single-frame time (ms) [95\\% CI]", "Single-frame MP/s",
                            "Speedup of cujpegxl [95\\% CI]")]
    return latex(["Codec", "Compared at", *header], [
        [_timed_name(same_codec[0]), same_codec[0]["compared_at"] or _NONE, *(
            cell for row in same_codec
            for cell in (_with_interval(row["time_ms"], _time), _number(row["mp_per_s"]),
                         _with_interval(row["speedup_of_cujpegxl"], _time)))]
        for same_codec in zip(*by_resolution.values(), strict=True)],
                 text_columns=(0, 1))


def timed_settings(rows: Sequence[dict]) -> str:
    """Time, file size and quality at each timed setting, for the rows of one machine at 2160p."""
    header = [f"{column}, $d={distance:g}$" for distance in rc.TIMED_DISTANCES
              for column in ("ms", "bpp", "SSIM2")]

    def cells(row: dict) -> Iterable[str]:
        by_distance = {setting["distance"]: setting for setting in row["by_distance"]}
        for distance in rc.TIMED_DISTANCES:
            setting = by_distance.get(distance)
            yield from ([_NONE] * 3 if setting is None else (
                _time(setting["time_ms"].value), _number(setting["bpp"], 2),
                _number(setting["ssimulacra2"])))

    return latex(["Codec", *header], [[_timed_name(row), *cells(row)] for row in rows
                                      if row["resolution"] == rc.RESOLUTIONS[0]])


def gpu_codecs(rows: Sequence[dict], videos: Comparison) -> str:
    """Single-frame speed at 2160p, and BD-rates in percent on the video sequences."""
    compared = videos.curve_names()

    def rates(row: dict) -> Iterable[str]:
        if row["codec"] == ANCHOR:
            return [_number(0)] * len(names.METRICS)
        # The sequences are encoded with the other tables only, and these files are larger.
        if row["huffman"] == "default":
            return [_NONE] * len(names.METRICS)
        return [_bd_rate(videos, row["codec"], metric, FULL) for metric in names.METRICS]

    return latex(
        ["Codec", "Single-frame MP/s", *_bd_rate_header()],
        [[_timed_name(row), _number(row["mp_per_s"]), *rates(row)]
         for row in rows if row["resolution"] == rc.RESOLUTIONS[0]
         and row["codec"] in (ANCHOR, *compared)])


def pipelining(rows_by_machine: dict[str, list[dict]]) -> str:
    return latex(
        ["Machine", "Resolution", "Pipeline depth", "Period (ms) [95\\% CI]",
         "Latency (ms) [95\\% CI]", "CPU time (ms)"],
        [[names.MACHINES[machine], row["resolution"], row["pipeline_depth"],
          _with_interval(row["period_ms"], _time), _with_interval(row["latency_ms"], _time),
          _time(row["cpu_ms"])]
         for machine, rows in rows_by_machine.items() for row in rows], text_columns=(0, 1))


def file_differences(differences: dict[str, dict]) -> str:
    """Between the files of a machine and of the RTX 5060."""
    rows = []
    for machine, difference in differences.items():
        quality = {(row["codec"], row["effort"]): row for row in difference["ssimulacra2"]}
        encoders = [(f"{row['codec']} e{row['effort']}", "UVG frames", row,
                     quality.get((row["codec"], row["effort"]))) for row in difference["file_size"]]
        encoders += [("cujpegxl", names.INPUTS[row["input"]], row["file_size"], row["ssimulacra2"])
                     for row in difference["cujpegxl"]]
        rows += [[names.MACHINES[machine], encoder, input_name,
                  *(_number(100 * size[field], 3) for field in ("mean_absolute",
                                                                "largest_absolute")),
                  *(_number(score and score[field], 3) for field in ("mean_absolute",
                                                                     "largest_absolute"))]
                 for encoder, input_name, size, score in encoders]
    return latex(["Machine", "Encoder", "Input", "Size, mean (\\%)", "Size, largest (\\%)",
                  "SSIMULACRA2, mean", "SSIMULACRA2, largest"], rows, text_columns=(0, 1, 2))


def real_time(target: dict) -> str:
    def row(run: dict) -> list[str]:
        shares = " / ".join(f"{100 * share:.0f}" for share in run["cpu_cluster_shares"].values())
        return [f"{'UVG' if run['input'] == 'uvg_r' else 'Noise'}", run["pipeline_depth"],
                f"{run['distance']:g}", run["dropped_frames"], run["late_frames"],
                *(_with_interval(interval, _time) for interval in run["latency_ms"].values()),
                _time(run["latency_max_ms"]), _time(run["jitter_ms"]),
                _number(run["energy_mj"]["module"]),
                _number(run["energy_above_baseline_mj"]["module"]),
                _number(100 * run["gpu_busy_share"], 0), _time(run["cpu_ms"]), shares,
                _number(run["encoder_memory_mb"], 0)]

    return latex(["Input", "Depth", "$d$", "Dropped", "Late", *(
                      f"Latency {name} (ms) [95\\% CI]" for name in ("p50", "p99", "p99.9")),
                  "Max. (ms)", "Jitter (ms)", "Energy per frame (mJ)", "Above baseline (mJ)",
                  "GPU busy (\\%)", "CPU (ms)", "Cores 0--3 / 4--5 (\\%)",
                  "Memory (MB)"], map(row, target["runs"]))


def real_time_targets(targets: Sequence[dict]) -> str:
    """The smallest and largest value over the runs at distance 1 with the chosen depth."""
    def spread(values: list[float], number: Callable[[float], str]) -> str:
        return "--".join(dict.fromkeys(map(number, values)))

    return latex(
        ["Target", "Depth", "Runs", "Sustained", "Released per run", "Dropped", "Late",
         *(f"Latency {name} (ms)" for name in ("p50", "p99", "p99.9", "max."))],
        [[f"{target['resolution']}, {target['fps']} fps", target["pipeline_depth"],
          repeated["runs"], "yes" if target["sustained"] else "no",
          target["runs"][0]["released_frames"], spread(repeated["dropped_frames"], str),
          spread(repeated["late_frames"], str),
          *(spread(repeated[f"latency_{name}_ms"], _time)
            for name in ("p50", "p99", "p99.9", "max"))]
         for target in targets for repeated in [target["repeated_runs"]]])


def conditions(ranges_by_machine: dict[str, dict]) -> str:
    def spread(values: list[float] | None) -> str:
        return _NONE if values is None else "--".join(
            dict.fromkeys(f"{value:.0f}" for value in values))

    columns = {"gpu_mhz": "GPU (MHz)", "memory_mhz": "Memory (MHz)", "cpu_mhz": "CPU (MHz)",
               "gpu_celsius": "GPU (\\textdegree C)", "cpu_celsius": "CPU (\\textdegree C)",
               "power_w": "GPU power (W)"}
    return latex(["Machine", "Runs", *columns.values(), "Runs with reduced clocks",
                  "Rejected runs"],
                 [[names.MACHINES[machine], result["runs"],
                   *(spread(result["ranges"].get(name)) for name in columns),
                   len(result["runs_with_reduced_clocks"]),
                   len(result["rejected_runs"])]
                  for machine, result in ranges_by_machine.items()])


def cpu_clusters(rows: Sequence[dict]) -> str:
    return latex(["Encoder", "Resolution", "$d$", "Cores", "Rounds", "Time (ms)"],
                 [[_escape(row["encoder"]), row["resolution"], f"{row['distance']:g}",
                   row["cluster"], row["rounds"], _time(row["time_ms"])] for row in rows],
                 text_columns=(0, 1))
