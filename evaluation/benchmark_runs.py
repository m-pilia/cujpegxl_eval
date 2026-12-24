# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The runs of the benchmark programs that the experiments consist of.

A run is one process: one codec with one group of settings, on frames of one size. It either
saves the bitstreams, untimed, or times the encodes, one after the other or in a replay in
real time. This module uses the standard library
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
_NVENC_CODECS = ("nvenc-hevc", "nvenc-av1")

# Stands for the pipeline depth that follows from the results of `depth_selection_runs`.
CHOSEN_PIPELINE_DEPTH = "chosen"


@dataclasses.dataclass(frozen=True)
class Encoder:
    codec: str
    # Options of the benchmark program, besides that of the rate ladder; True for a flag.
    settings: Mapping[str, object] = dataclasses.field(default_factory=dict)
    # One of rc.HEAPS, for the runs in which it matters.
    heap: str | None = None

    @property
    def program(self) -> str:
        return "rgb_bench" if self.codec in _RGB_CODECS else "encode_bench"

    @property
    def frame_format(self) -> str:
        return "rgb" if self.codec in _RGB_CODECS else "nv12"

    @property
    def ladder(self) -> rc.Ladder:
        return rc.LADDERS[self.codec]

    @property
    def environment(self) -> Mapping[str, str]:
        """The environment variables that the benchmark program is started with."""
        return {} if self.heap is None else rc.HEAPS[self.heap]

    @property
    def name(self) -> str:
        heap = {} if self.heap is None else {"heap": self.heap}
        return _name(self.codec, {**self.settings, **heap})


@dataclasses.dataclass(frozen=True)
class Run:
    # Tells apart the runs on one input.
    name: str
    encoder: Encoder
    rate_setting: float
    # Common to the runs of one encoder with different rate settings, on one sequence if the
    # frames are a video.
    curve: str
    program: str
    # Without the location of the results.
    options: tuple[str, ...]
    frames: prepared_inputs.Frames
    # The number of consecutive frames that are encoded into one bitstream.
    frames_per_bitstream: int = 1

    @property
    def files(self) -> tuple[prepared_inputs.FrameFile, ...]:
        return self.frames.files


def _name(codec: str, settings: Mapping[str, object]) -> str:
    return "_".join([codec, *(name if value is True else f"{name}={value}"
                              for name, value in settings.items())])


def _options(settings: Mapping[str, object]) -> list[str]:
    return [f"--{name}" if value is True else f"--{name}={value}"
            for name, value in settings.items()]


def _run(encoder: Encoder, rate_setting: float, frames: prepared_inputs.Frames,
         length_options: Sequence[str] = ()) -> Run:
    [(width, height)] = {(file.width, file.height) for file in frames.files}
    settings = {**encoder.settings, encoder.ladder.option: rate_setting}
    options = [f"--codec={encoder.codec}", f"--dims={width}x{height}",
               f"--dataset={frames.input_name}", *_options(settings)]
    if encoder.codec == "cujpegxl" and frames.colour is not None:
        options += _options(dataclasses.asdict(frames.colour))
    name = _name(encoder.name, {encoder.ladder.option: rate_setting})
    return Run(name=f"{name}_{width}x{height}", encoder=encoder,
               rate_setting=rate_setting, curve=encoder.name, program=encoder.program,
               options=(*options, *length_options), frames=frames)


def saving_runs(encoder: Encoder, rate_settings: Sequence[float],
                frames: prepared_inputs.Frames) -> list[Run]:
    """Runs that encode every frame once with each rate setting, to be saved."""
    by_size: dict[tuple[int, int], list[prepared_inputs.FrameFile]] = {}
    for file in frames.files:
        by_size.setdefault((file.width, file.height), []).append(file)
    return [_run(encoder, rate_setting, dataclasses.replace(frames, files=tuple(files)))
            for rate_setting in rate_settings for files in by_size.values()]


def video_encoders() -> list[Encoder]:
    """The encoders that are compared on whole sequences."""
    return [Encoder("cujpegxl"), Encoder("nvjpeg", {"huffman": rc.NVJPEG_HUFFMAN}),
            Encoder("nvjpeg2000"),
            *(encoder for mode in rc.NVENC_MODES for encoder in _nvenc_encoders(mode)),
            *(Encoder(codec, {"preset": rc.NVENC_SPATIAL_AQ_PRESET,
                              "mode": rc.NVENC_SPATIAL_AQ_MODE, "spatial-aq": True})
              for codec in _NVENC_CODECS)]


def _nvenc_encoders(mode: str) -> list[Encoder]:
    return [Encoder(codec, {"preset": preset, "mode": mode})
            for codec in _NVENC_CODECS for preset in rc.NVENC_PRESETS]


def video_runs(encoder: Encoder, frames: prepared_inputs.Frames) -> list[Run]:
    """Runs that encode every sequence once with each rate setting, to be saved."""
    is_stream = encoder.settings.get("mode") == "inter"
    runs = []
    for name, sequence in prepared_inputs.video_sequences(frames).items():
        for rate_setting in encoder.ladder.settings:
            run = _run(encoder, rate_setting, sequence)
            runs.append(dataclasses.replace(
                run, name=f"{run.name}_{name}", curve=f"{run.curve}_{name}",
                frames_per_bitstream=len(sequence.files) if is_stream else 1))
    return runs


def _length_options(length: rc.TimedRun, frame_count: int) -> tuple[str, str]:
    # The programs take no duration of 0; the number of frames is one pass.
    return (f"--min-warmup-seconds={length.untimed_seconds}" if length.untimed_seconds
            else f"--warmup={frame_count}",
            f"--min-seconds={length.timed_seconds}" if length.timed_seconds
            else f"--iterations={frame_count}")


def _timed_encoders(machine: str) -> list[Encoder]:
    """The encoders that are timed on single frames."""
    return [
        *(Encoder("cujpegxl", {"pipeline-depth": depth})
          for depth in (rc.SINGLE_FRAME_PIPELINE_DEPTH, *rc.THROUGHPUT_PIPELINE_DEPTHS)),
        *(Encoder("nvjpeg", {"huffman": huffman}) for huffman in rc.TIMED_NVJPEG_HUFFMAN),
        Encoder("nvjpeg2000"),
        *(Encoder(codec, {"effort": effort}, heap)
          for codec in rc.CODECS_TIMED_WITH_BOTH_HEAPS
          for heap in rc.HEAPS for effort in rc.TIMED_FRAME_EFFORTS),
        *(_nvenc_encoders("intra") if machine in rc.NVENC_MACHINES else ()),
    ]


def _repeated(run: Run, count: int) -> list[Run]:
    """`count` runs that differ in their names only."""
    return [run, *(dataclasses.replace(run, name=f"{run.name}_run={number}")
                   for number in range(2, count + 1))]


def timed_runs(machine: str, inputs_dir: pathlib.Path) -> list[Run]:
    """The runs of one round: single-frame speed of all codecs, and cujpegxl's throughput."""
    runs = []
    for resolution in rc.RESOLUTIONS:
        for encoder in _timed_encoders(machine):
            frames = prepared_inputs.load_frames(inputs_dir, f"uvg_f_{resolution}",
                                                 encoder.frame_format)
            length = _length_options(rc.timed_run(encoder.codec, machine), len(frames.files))
            rate_settings = (rc.DEFAULT_HEAP_DISTANCES if encoder.heap == rc.DEFAULT_HEAP
                             else encoder.ladder.timed_settings)
            runs += [_run(encoder, rate_setting, frames, length)
                     for rate_setting in rate_settings]
        if machine in rc.NVENC_MACHINES:
            videos = prepared_inputs.load_frames(inputs_dir, f"uvg_v_{resolution}", "nv12")
            length = (f"--sequence-frames={rc.VIDEO_FRAMES}",
                      f"--sequence-warmup={rc.NVENC_INTER_UNTIMED_SEQUENCE_FRAMES}",
                      f"--min-warmup-seconds={rc.NVENC_INTER_UNTIMED_SECONDS}")
            runs += [_run(encoder, rate_setting, videos, length)
                     for encoder in _nvenc_encoders("inter")
                     for rate_setting in encoder.ladder.timed_settings]
    nvenc_runs_per_round, remainder = divmod(rc.NVENC_ROUNDS, rc.ROUNDS)
    if remainder:
        raise ValueError(f"{rc.NVENC_ROUNDS} runs of NVENC do not fit equally into "
                         f"{rc.ROUNDS} rounds")
    return [repetition for run in runs for repetition in _repeated(
        run, nvenc_runs_per_round if run.encoder.codec in _NVENC_CODECS else 1)]


def _real_time_run(inputs_dir: pathlib.Path, target: rc.RealTimeTarget, video_or_noise: str,
                   distance: float, settings: Mapping[str, object]) -> Run:
    input_name = f"{video_or_noise}_{target.resolution}"
    frames = prepared_inputs.load_frames(inputs_dir, input_name, "nv12")
    [(width, height)] = {(file.width, file.height) for file in frames.files}
    encoder = Encoder("cujpegxl", settings)
    all_settings = {**settings, "distance": distance}
    options = _options({
        "dims": f"{width}x{height}", "dataset": input_name, **all_settings,
        **dataclasses.asdict(frames.colour), "fps": target.fps,
        "warmup-seconds": rc.REAL_TIME_UNTIMED_SECONDS, "seconds": rc.REAL_TIME_TIMED_SECONDS,
        "tegrastats-interval-ms": rc.REAL_TIME_TEGRASTATS_INTERVAL_MS})
    paced_input = _name(input_name, {"fps": target.fps})
    return Run(name=_name(paced_input, all_settings), encoder=encoder, rate_setting=distance,
               curve=_name(paced_input, settings), program="real_time_bench",
               options=tuple(options), frames=frames)


def depth_selection_runs(inputs_dir: pathlib.Path, target: rc.RealTimeTarget) -> dict[int, Run]:
    """The runs that decide on the pipeline depth of the target's others, by their depth."""
    return {depth: _real_time_run(inputs_dir, target, rc.REAL_TIME_INPUT, rc.REAL_TIME_DISTANCE,
                                  {"pipeline-depth": depth})
            for depth in rc.REAL_TIME_PIPELINE_DEPTHS}


def real_time_runs(inputs_dir: pathlib.Path, target: rc.RealTimeTarget) -> list[Run]:
    """The runs of a target, in their order; the last one only copies the frames to the GPU."""
    def run(video_or_noise: str, distance: float, settings: Mapping[str, object]) -> Run:
        return _real_time_run(inputs_dir, target, video_or_noise, distance, settings)

    chosen_depth = {"pipeline-depth": CHOSEN_PIPELINE_DEPTH}
    at_chosen_depth = run(rc.REAL_TIME_INPUT, rc.REAL_TIME_DISTANCE, chosen_depth)
    return [*depth_selection_runs(inputs_dir, target).values(),
            # The run that the depth was chosen from is the first one.
            *_repeated(at_chosen_depth, target.runs_at_chosen_depth)[1:],
            *(run(video_or_noise, distance, chosen_depth)
              for video_or_noise, distance in rc.REAL_TIME_FURTHER_SETTINGS),
            run(rc.REAL_TIME_INPUT, rc.REAL_TIME_DISTANCE,
                {"pipeline-depth": rc.REAL_TIME_PIPELINE_DEPTHS[0], "copies-only": True})]


def shuffled_rounds(runs: Sequence[Run]) -> list[list[Run]]:
    """All rounds of `runs`, each in its own order, the same in every call."""
    # Of the seeded generator, Python keeps only the sequence of random() stable between
    # its versions, not the result of shuffle().
    generator = random.Random(rc.SHUFFLE_SEED)
    return [sorted(runs, key=lambda _: generator.random()) for _ in range(rc.ROUNDS)]
