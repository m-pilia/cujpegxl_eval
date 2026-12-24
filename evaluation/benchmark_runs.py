# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The runs of cujpegxl's benchmark programs that the experiments consist of.

A run is one process: one codec with one group of settings, on frames of one size. It either
saves the bitstreams, untimed, or times the encodes. This module uses the standard library
only, so that it also works without Bazel.
"""

from __future__ import annotations

import dataclasses
import pathlib
import random
from typing import Mapping, Sequence

import prepared_inputs
import run_configuration as rc

_RGB_CODECS = ("libjxl", "gjxl")


@dataclasses.dataclass(frozen=True)
class Encoder:
    codec: str
    # Options of the benchmark program, besides that of the rate ladder.
    settings: Mapping[str, object] = dataclasses.field(default_factory=dict)

    @property
    def program(self) -> str:
        return "rgb_bench" if self.codec in _RGB_CODECS else "encode_bench"

    @property
    def frame_format(self) -> str:
        return "rgb" if self.codec in _RGB_CODECS else "nv12"


@dataclasses.dataclass(frozen=True)
class Run:
    # Tells apart the runs on one input.
    name: str
    program: str
    # Without the location of the results.
    options: tuple[str, ...]
    files: tuple[prepared_inputs.FrameFile, ...]


def _run(encoder: Encoder, rate_setting: float, frames: prepared_inputs.Frames,
         length_options: Sequence[str] = ()) -> Run:
    [(width, height)] = {(file.width, file.height) for file in frames.files}
    settings = {**encoder.settings, rc.LADDERS[encoder.codec].option: rate_setting}
    options = [f"--codec={encoder.codec}", f"--dims={width}x{height}",
               f"--dataset={frames.input_name}",
               *(f"--{name}={value}" for name, value in settings.items())]
    if encoder.codec == "cujpegxl":
        options += [f"--{name}={value}"
                    for name, value in dataclasses.asdict(frames.colour).items()]
    name = "_".join([encoder.codec, *(f"{name}={value}" for name, value in settings.items()),
                     f"{width}x{height}"])
    return Run(name, encoder.program, (*options, *length_options), frames.files)


def saving_runs(encoder: Encoder, rate_settings: Sequence[float],
                frames: prepared_inputs.Frames) -> list[Run]:
    """Runs that encode every frame once with each rate setting, to be saved."""
    by_size: dict[tuple[int, int], list[prepared_inputs.FrameFile]] = {}
    for file in frames.files:
        by_size.setdefault((file.width, file.height), []).append(file)
    return [_run(encoder, rate_setting, dataclasses.replace(frames, files=tuple(files)))
            for rate_setting in rate_settings for files in by_size.values()]


def _length_options(length: rc.TimedRun, frame_count: int) -> tuple[str, str]:
    # The programs take no duration of 0; the number of frames is one pass.
    return (f"--min-warmup-seconds={length.untimed_seconds}" if length.untimed_seconds
            else f"--warmup={frame_count}",
            f"--min-seconds={length.timed_seconds}" if length.timed_seconds
            else f"--iterations={frame_count}")


def timed_runs(machine: str, inputs_dir: pathlib.Path) -> list[Run]:
    """The runs of one round: single-frame speed of all codecs but NVENC, and cujpegxl's
    throughput."""
    encoders = [
        *(Encoder("cujpegxl", {"pipeline-depth": depth})
          for depth in (rc.SINGLE_FRAME_PIPELINE_DEPTH, *rc.THROUGHPUT_PIPELINE_DEPTHS)),
        *(Encoder("nvjpeg", {"huffman": huffman}) for huffman in rc.TIMED_NVJPEG_HUFFMAN),
        Encoder("nvjpeg2000"),
        *(Encoder(codec, {"effort": effort})
          for codec in _RGB_CODECS for effort in rc.TIMED_FRAME_EFFORTS),
    ]
    runs = []
    for resolution in rc.RESOLUTIONS:
        for encoder in encoders:
            frames = prepared_inputs.load_frames(inputs_dir, f"uvg_f_{resolution}",
                                                 encoder.frame_format)
            length = _length_options(rc.timed_run(encoder.codec, machine), len(frames.files))
            runs += [_run(encoder, rate_setting, frames, length)
                     for rate_setting in rc.LADDERS[encoder.codec].timed_settings]
    return runs


def shuffled_rounds(runs: Sequence[Run]) -> list[list[Run]]:
    """All rounds of `runs`, each in its own order, the same in every call."""
    # Of the seeded generator, Python keeps only the sequence of random() stable between
    # its versions, not the result of shuffle().
    generator = random.Random(rc.SHUFFLE_SEED)
    return [sorted(runs, key=lambda _: generator.random()) for _ in range(rc.ROUNDS)]
