# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The stages into which the runs of each machine are grouped.

  clic, jpeg_ai        files of the still images
  clic_rgb             files of the still images, encoded from the original RGB
  uvg_f                files of the timed frames
  uvg_v                files of the video sequences; they are scored curve by curve, and only
                       their sizes, checksums and scores are kept
  comparison           files of the timed frames that show whether libjxl and gjxl write
                       practically the same files on the Orin as elsewhere
  round_1, round_2...  the timed runs, in shuffled order
  real_time_RESOLUTION_FPSfps
                       the replays in real time on the Orin at a resolution and frame rate
  ablation_VARIANT     the files of a modified cujpegxl
  CODEC_eEFFORT        all files of the timed frames of libjxl or gjxl at an effort, needed
                       only for the efforts that fail the comparison between the machines

This module uses the standard library only, so that it also works without Bazel.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import pathlib
from typing import Callable, Iterable

import benchmark_runs
import prepared_inputs
import run_configuration as rc
from benchmark_runs import Encoder

PRODUCTION = "production"
TIMED_FRAMES = "uvg_f_2160p"


class Kind(enum.Enum):
    TIMED = "timed"
    REAL_TIME = "real_time"
    SAVING = "saving"
    # Saved only until they are scored.
    SCORING = "scoring"


@dataclasses.dataclass(frozen=True)
class Stage:
    kind: Kind
    runs: list[benchmark_runs.Run]
    build: str = PRODUCTION


def round_name(number: int) -> str:
    return f"round_{number}"


def effort_stage_name(codec: str, effort: int) -> str:
    return f"{codec}_e{effort}"


def real_time_name(target: rc.RealTimeTarget) -> str:
    return f"real_time_{target.resolution}_{target.fps}fps"


def _efforts(codec: str, efforts: Iterable[int]) -> list[Encoder]:
    return [Encoder(codec, {"effort": effort}) for effort in efforts]


def _saving(inputs_dir: pathlib.Path, input_name: str, encoders: Iterable[Encoder],
            build: str = PRODUCTION) -> Stage:
    return Stage(Kind.SAVING, [
        run for encoder in encoders
        for run in benchmark_runs.saving_runs(
            encoder, encoder.ladder.settings,
            prepared_inputs.load_frames(inputs_dir, input_name, encoder.frame_format))], build)


def _original_rgb(inputs_dir: pathlib.Path) -> Stage:
    frames = prepared_inputs.load_frames(inputs_dir, "clic", "original-rgb")
    encoders = [Encoder("cujpegxl", {"format": "rgb8"}),
                *(encoder for codec, efforts in rc.RGB_INPUT_EFFORTS.items()
                  for encoder in _efforts(codec, efforts))]
    return Stage(Kind.SAVING, [
        run for encoder in encoders
        for run in benchmark_runs.saving_runs(encoder, encoder.ladder.settings, frames)])


def _comparison(inputs_dir: pathlib.Path) -> Stage:
    frames = prepared_inputs.load_frames(inputs_dir, TIMED_FRAMES, "rgb")
    return Stage(Kind.SAVING, [
        run for codec in rc.CODECS_WITH_FILES_OF_RTX_5060[rc.ORIN]
        for encoder in _efforts(codec, rc.SCORED_COMPARISON_EFFORTS)
        for run in benchmark_runs.saving_runs(encoder, (rc.SCORED_COMPARISON_DISTANCE,), frames)])


def _videos(inputs_dir: pathlib.Path) -> Stage:
    frames = prepared_inputs.load_frames(inputs_dir, "uvg_v_2160p", "nv12")
    return Stage(Kind.SCORING, [run for encoder in benchmark_runs.video_encoders()
                                for run in benchmark_runs.video_runs(encoder, frames)])


def _round(machine: str, inputs_dir: pathlib.Path, index: int) -> Stage:
    rounds = benchmark_runs.shuffled_rounds(benchmark_runs.timed_runs(machine, inputs_dir))
    return Stage(Kind.TIMED, rounds[index])


def _real_time(inputs_dir: pathlib.Path, target: rc.RealTimeTarget) -> Stage:
    return Stage(Kind.REAL_TIME, benchmark_runs.real_time_runs(inputs_dir, target))


def stages(machine: str, inputs_dir: pathlib.Path) -> dict[str, Callable[[], Stage]]:
    """The stages of a machine; a stage reads the manifests of its inputs when it is called."""
    cujpegxl = Encoder("cujpegxl")
    rounds = {round_name(index + 1): functools.partial(_round, machine, inputs_dir, index)
              for index in range(rc.ROUNDS)}

    def saving(input_name: str, encoders: list[Encoder],
               build: str = PRODUCTION) -> Callable[[], Stage]:
        return functools.partial(_saving, inputs_dir, input_name, encoders, build)

    repeated = {effort_stage_name(codec, effort): saving(TIMED_FRAMES, _efforts(codec, [effort]))
                for codec in rc.CODECS_WITH_FILES_OF_RTX_5060.get(machine, ())
                for effort in rc.TIMED_FRAME_EFFORTS}

    if machine == rc.ORIN:
        return {
            "clic": saving("clic", [cujpegxl]),
            "jpeg_ai": saving("jpeg_ai", [cujpegxl]),
            "uvg_f": saving(TIMED_FRAMES, [cujpegxl]),
            "comparison": functools.partial(_comparison, inputs_dir),
            **rounds,
            **{real_time_name(target): functools.partial(_real_time, inputs_dir, target)
               for target in rc.REAL_TIME_TARGETS},
            **{f"ablation_{variant}": saving("clic", [cujpegxl], variant)
               for variant in rc.ABLATION_VARIANTS},
            **repeated,
        }
    if machine == rc.GTX_1080_TI:
        return {
            "uvg_f": saving(TIMED_FRAMES, [cujpegxl, *_efforts("gjxl", rc.TIMED_FRAME_EFFORTS)]),
            **rounds,
            **repeated,
        }
    still_image_encoders = [
        cujpegxl, Encoder("nvjpeg", {"huffman": rc.NVJPEG_HUFFMAN}), Encoder("nvjpeg2000"),
        *(encoder for codec in ("gjxl", "libjxl")
          for encoder in _efforts(codec, rc.STILL_IMAGE_EFFORTS))]
    return {
        "clic": saving("clic", still_image_encoders),
        "jpeg_ai": saving("jpeg_ai", still_image_encoders),
        "clic_rgb": functools.partial(_original_rgb, inputs_dir),
        "uvg_f": saving(TIMED_FRAMES, [
            cujpegxl, *(encoder for codec in ("gjxl", "libjxl")
                        for encoder in _efforts(codec, rc.TIMED_FRAME_EFFORTS))]),
        "uvg_v": functools.partial(_videos, inputs_dir),
        **rounds,
    }
