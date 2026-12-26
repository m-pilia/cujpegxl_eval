# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Write the tables, figures and numbers of the evaluation from the results of all machines.

RESULTS and SCORES are the directories that the stages and score_stages.py wrote for a machine.
OUTPUT gets the tables as LaTeX in tables/, the figures as EPS in figures/, and every number that
they show in results.json. All runs must be present and from one commit of cujpegxl; with
--experiments, only those of the given experiments.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import compression
import conditions
import figures
import names
import real_time
import run_configuration as rc
import tables
from compare_machines import Machine
from evaluation_results import EXPERIMENTS, Evaluation
from run_results import ResultsError, RunRejected
from speed import Timings


class Output:
    def __init__(self, directory: pathlib.Path) -> None:
        self._directory = directory
        self.numbers: dict[str, object] = {}
        for name in ("tables", "figures"):
            (directory / name).mkdir(parents=True, exist_ok=True)

    def table(self, name: str, text: str) -> None:
        (self._directory / "tables" / f"{name}.tex").write_text(text)

    def figure(self, name: str) -> pathlib.Path:
        return self._directory / "figures" / f"{name}.eps"

    def write_numbers(self) -> None:
        (self._directory / "results.json").write_text(
            json.dumps(self.numbers, indent=1, allow_nan=False) + "\n")


def _still_images(evaluation: Evaluation, datasets: pathlib.Path, output: Output) -> None:
    comparisons = compression.still_images(evaluation, datasets)
    output.numbers["still_images"] = {name: comparison.to_json()
                                      for name, comparison in comparisons.items()}
    for name, comparison in comparisons.items():
        output.table(f"bd_rate_{name}", tables.bd_rates(comparison))
    output.table("bd_rate_spread_still_images", tables.bd_rate_spread(
        {names.INPUTS[name]: comparison for name, comparison in comparisons.items()}))
    output.table("condensed_still_images", tables.condensed_still_images(
        {name: comparisons[name] for name in ("clic", "jpeg_ai")}))
    for name in ("clic", "jpeg_ai"):
        figures.rate_distortion(comparisons[name], output.figure(f"rate_distortion_{name}"))


def _videos(evaluation: Evaluation, output: Output) -> compression.Comparison:
    comparison = compression.videos(evaluation)
    output.numbers["videos"] = comparison.to_json()
    output.table("bd_rate_uvg_v", tables.bd_rates(comparison))
    output.table("condensed_videos", tables.condensed_videos(comparison))
    output.table("bd_rate_spread_uvg_v",
                 tables.bd_rate_spread({names.INPUTS["uvg_v"]: comparison}))
    figures.rate_distortion(comparison, output.figure("rate_distortion_uvg_v"))
    return comparison


def _add_quality(rows: list[dict], comparisons: list[compression.Comparison]) -> None:
    """The mean SSIMULACRA2 of the first comparison that has the codec, at the timed settings."""
    points = {codec: compression.mean_points(records) for comparison in reversed(comparisons)
              for codec, records in comparison.curves.items()}
    for row in rows:
        # The files of the 1080p frames are not scored.
        qualities = ({point["setting"]: point["ssimulacra2"] for point in points.get(
            row["codec"], ())} if row["resolution"] == rc.RESOLUTIONS[0] else {})
        for setting in row["by_distance"]:
            setting["ssimulacra2"] = qualities.get(setting["setting"])


def _speed(evaluation: Evaluation, videos: compression.Comparison | None,
           output: Output) -> None:
    differences = compression.compare_files(evaluation)
    comparisons = compression.timed_frames(evaluation, differences)
    speeds, pipelining = {}, {}
    numbers = output.numbers["speed"] = {"file_differences": differences}
    for machine, comparison in comparisons.items():
        timings = Timings(evaluation, machine)
        rows = [timings.summary(encoder, resolution) for resolution in rc.RESOLUTIONS
                for encoder in timings.single_frame_encoders()]
        _add_quality(rows, [comparison] if videos is None else [comparison, videos])
        pipelining[machine] = [row for resolution in rc.RESOLUTIONS
                               for row in timings.pipelining(resolution)]
        clusters = timings.by_cluster()
        numbers[machine] = {"compression": comparison.to_json(), "single_frame": rows,
                            "pipelining": pipelining[machine],
                            "settings_with_different_file_sizes": timings.size_differences(),
                            "times_by_cpu_cluster": clusters}
        speeds[machine] = rows
        output.table(f"bd_rate_uvg_f_{machine}", tables.bd_rates(comparison))
        output.table(f"speed_{machine}", tables.speed(rows))
        output.table(f"timed_settings_{machine}", tables.timed_settings(rows))
        if clusters:
            output.table(f"cpu_clusters_{machine}", tables.cpu_clusters(clusters))
        figures.frontier(rows, comparison, output.figure(f"frontier_{machine}"))
    if videos is not None:
        output.table("gpu_codecs", tables.gpu_codecs(speeds[rc.RTX_5060], videos))
        # The BD-rates on the timed frames are nearly the same on all machines.
        output.table("condensed_speed",
                     tables.condensed_speed(speeds, comparisons[rc.ORIN], videos))
    output.table("bd_rate_spread_uvg_f", tables.bd_rate_spread(
        {names.MACHINES[machine]: comparison for machine, comparison in comparisons.items()}))
    output.table("file_differences", tables.file_differences(differences))
    output.table("pipelining", tables.pipelining(pipelining))
    figures.time_against_distance(speeds, output.figure("time_against_distance"))


def _real_time(evaluation: Evaluation, output: Output) -> None:
    targets = output.numbers["real_time"] = real_time.results(evaluation)
    for target in targets:
        output.table(f"real_time_{target['resolution']}_{target['fps']}fps",
                     tables.real_time(target))
    output.table("real_time_targets", tables.real_time_targets(targets))
    output.table("condensed_real_time", tables.condensed_real_time(targets))
    figures.real_time_latency(targets, output.figure("real_time_latency"))


def _ablation(evaluation: Evaluation, output: Output) -> None:
    comparison = compression.ablation(evaluation)
    operations = compression.ablation_operations()
    output.numbers["ablation"] = {**comparison.to_json(), "operations": operations}
    output.table("ablation", tables.ablation(comparison, operations["operations_per_pixel"]))
    output.table("condensed_ablation", tables.condensed_ablation(
        comparison, operations["operations_per_pixel"]))


def _conditions(evaluation: Evaluation, experiments: list[str], output: Output) -> None:
    ranges = {name: conditions.ranges(machine, experiments)
              for name, machine in evaluation.machines.items()}
    ranges = {name: result for name, result in ranges.items() if result["runs"]}
    if ranges:
        output.numbers["conditions"] = ranges
        output.table("conditions", tables.conditions(ranges))


def analyze(evaluation: Evaluation, experiments: list[str], datasets: pathlib.Path | None,
            directory: pathlib.Path) -> None:
    evaluation.require_complete(experiments)
    output = Output(directory)
    if "still_images" in experiments:
        _still_images(evaluation, datasets, output)
    videos = _videos(evaluation, output) if "videos" in experiments else None
    if "speed" in experiments:
        _speed(evaluation, videos, output)
    if "real_time" in experiments:
        _real_time(evaluation, output)
    if "ablation" in experiments:
        _ablation(evaluation, output)
    _conditions(evaluation, experiments, output)
    output.write_numbers()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=pathlib.Path, required=True,
                        help="Directory written by prepare_inputs.py; only the manifests are "
                        "read.")
    parser.add_argument("--datasets-root", type=pathlib.Path,
                        help="Directory written by fetch_datasets.py; for the colour profiles of "
                        "the still images.")
    for machine, name in names.MACHINES.items():
        parser.add_argument(f"--{machine.replace('_', '-')}", nargs=2, type=pathlib.Path,
                            metavar=("RESULTS", "SCORES"), help=f"Of the {name}.")
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS),
                        default=list(EXPERIMENTS), help="Default: all.")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)
    if "still_images" in args.experiments and args.datasets_root is None:
        parser.error("the still images need --datasets-root")
    machines = {name: Machine(name, args.inputs, *directories) for name in names.MACHINES
                if (directories := getattr(args, name))}
    try:
        analyze(Evaluation(machines), args.experiments, args.datasets_root, args.output)
    except (OSError, ValueError, ResultsError, RunRejected) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
