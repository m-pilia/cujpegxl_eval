# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Write the manifest of the Orin's runs, which run_orin_stages.sh executes there.

The runs are grouped into stages:

  clic, jpeg_ai        cujpegxl's files of the still images
  uvg_f                cujpegxl's files of the timed frames
  comparison           files of the timed frames that show whether libjxl and gjxl write
                       practically the same files on the Orin as elsewhere
  round_1, round_2...  the timed runs, in shuffled order
  ablation_VARIANT     the files of a modified cujpegxl
  CODEC_eEFFORT        all files of the timed frames of libjxl or gjxl at an effort, needed
                       only for the efforts that fail the comparison

STAGE.tsv has one run per line, with tab-separated fields: "timed" or "saving", the name of
the run, the build, the program and its arguments, with file names relative to the directory
of the inputs. STAGE.sha256 has the checksums of the frames. conditions.txt has the lines that
orin_conditions.sh must print for the timed runs, and tegrastats_interval_ms.txt the interval
of the log that is taken next to them.

This program uses the standard library only, so that it also works without Bazel.
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import sys

import benchmark_runs
import prepared_inputs
import run_configuration as rc
from benchmark_runs import Encoder

PRODUCTION = "production"


@dataclasses.dataclass(frozen=True)
class Stage:
    kind: str
    runs: list[benchmark_runs.Run]
    build: str = PRODUCTION


def stages(inputs_dir: pathlib.Path) -> dict[str, Stage]:
    def saving(encoder: Encoder, input_name: str, build: str = PRODUCTION) -> Stage:
        frames = prepared_inputs.load_frames(inputs_dir, input_name, encoder.frame_format)
        return Stage("saving", benchmark_runs.saving_runs(
            encoder, rc.LADDERS[encoder.codec].settings, frames), build)

    cujpegxl = Encoder("cujpegxl")
    timed_frames = "uvg_f_2160p"
    rgb = prepared_inputs.load_frames(inputs_dir, timed_frames, "rgb")
    comparison = [run for codec in ("libjxl", "gjxl") for effort in rc.SCORED_COMPARISON_EFFORTS
                  for run in benchmark_runs.saving_runs(
                      Encoder(codec, {"effort": effort}), (rc.SCORED_COMPARISON_DISTANCE,), rgb)]
    rounds = benchmark_runs.shuffled_rounds(benchmark_runs.timed_runs(rc.ORIN, inputs_dir))
    return {
        "clic": saving(cujpegxl, "clic"),
        "jpeg_ai": saving(cujpegxl, "jpeg_ai"),
        "uvg_f": saving(cujpegxl, timed_frames),
        "comparison": Stage("saving", comparison),
        **{f"round_{number}": Stage("timed", runs) for number, runs in enumerate(rounds, 1)},
        **{f"ablation_{variant}": saving(cujpegxl, "clic", variant)
           for variant in rc.ABLATION_VARIANTS},
        **{f"{codec}_e{effort}": saving(Encoder(codec, {"effort": effort}), timed_frames)
           for codec in ("libjxl", "gjxl") for effort in rc.TIMED_FRAME_EFFORTS},
    }


def write(inputs_dir: pathlib.Path, out_dir: pathlib.Path) -> None:
    all_stages = stages(inputs_dir)
    out_dir.mkdir(parents=True)
    for name, stage in all_stages.items():
        lines = ["\t".join([stage.kind, run.name, stage.build, run.program, *run.options,
                            *(file.path for file in run.files)]) for run in stage.runs]
        checksums = {file.path: file.sha256 for run in stage.runs for file in run.files}
        (out_dir / f"{name}.tsv").write_text("".join(f"{line}\n" for line in lines))
        (out_dir / f"{name}.sha256").write_text(
            "".join(f"{sha256}  {path}\n" for path, sha256 in checksums.items()))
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
                        "clic, jpeg_ai, uvg_f_2160p and uvg_f_1080p are read.")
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
