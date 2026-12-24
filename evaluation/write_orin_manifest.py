# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Write the manifest of the Orin's runs, which run_orin_stages.sh executes there.

The runs are grouped into the stages that experiment_stages.py describes.

STAGE.tsv has one run per line, with tab-separated fields: "timed", "real_time" or "saving",
the name of the run, the build, the environment variable NAME=VALUE that the program gets or
"-", the program and its arguments, with file names relative to the directory of the inputs.
STAGE.sha256 has the checksums of the frames. conditions.txt has the lines that
orin_conditions.sh must print for the timed and the real-time runs, and
tegrastats_interval_ms.txt the interval of the log that is taken next to the timed runs.

Runs with the argument --pipeline-depth=chosen take the first depth in STAGE.pipeline_depths
that dropped no frame, or the last one. That file has the depths in ascending order, each with
the name of the run of the stage that tells whether it drops frames.

This program uses the standard library only, so that it also works without Bazel.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import benchmark_runs
import experiment_stages
import run_configuration as rc


def _environment(encoder: benchmark_runs.Encoder) -> str:
    variables = [f"{name}={value}" for name, value in encoder.environment.items()] or ["-"]
    [variable] = variables
    return variable


def write(inputs_dir: pathlib.Path, out_dir: pathlib.Path) -> None:
    all_stages = {name: load() for name, load
                  in experiment_stages.stages(rc.ORIN, inputs_dir).items()}
    out_dir.mkdir(parents=True)
    for name, stage in all_stages.items():
        lines = ["\t".join([stage.kind.value, run.name, stage.build, _environment(run.encoder),
                            run.program, *run.options, *(file.path for file in run.files)])
                 for run in stage.runs]
        checksums = {file.path: file.sha256 for run in stage.runs for file in run.files}
        (out_dir / f"{name}.tsv").write_text("".join(f"{line}\n" for line in lines))
        (out_dir / f"{name}.sha256").write_text(
            "".join(f"{sha256}  {path}\n" for path, sha256 in checksums.items()))
    for target in rc.REAL_TIME_TARGETS:
        depths = benchmark_runs.depth_selection_runs(inputs_dir, target)
        (out_dir / f"{experiment_stages.real_time_name(target)}.pipeline_depths").write_text(
            "".join(f"{depth}\t{run.name}\n" for depth, run in depths.items()))
    (out_dir / "conditions.txt").write_text(f"power_mode={rc.ORIN_POWER_MODE}\n"
                                            f"cpu_clocks_khz={rc.ORIN_CPU_CLOCK_KHZ}\n"
                                            f"gpu_clocks_hz={rc.ORIN_GPU_CLOCK_HZ}\n"
                                            "throttling=none\n")
    (out_dir / "tegrastats_interval_ms.txt").write_text(f"{rc.TEGRASTATS_INTERVAL_MS}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=pathlib.Path, required=True,
                        help="Directory written by prepare_inputs.py; only the manifests of "
                        "clic, jpeg_ai, uvg_f, uvg_r and noise are read.")
    parser.add_argument("--out-dir", type=pathlib.Path, required=True,
                        help="Directory of the manifest, which must not exist.")
    args = parser.parse_args(argv)
    try:
        write(args.inputs, args.out_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
