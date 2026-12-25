# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The settings of the evaluation: data selections, codecs, rate ladders and timing.

They are fixed before any evaluation run; the rate ladders were calibrated on images
outside the test sets. Codecs, options and option values are named as by cujpegxl's
`encode_bench` and `rgb_bench`, machines as the build configurations in .bazelrc.
"""

from __future__ import annotations

import dataclasses
from typing import Mapping

GTX_1080_TI = "gtx1080ti"
RTX_5060 = "rtx5060"
ORIN = "jetson_jp62"

# As the driver of each machine reports it.
GPU_NAMES = {
    GTX_1080_TI: "NVIDIA GeForce GTX 1080 Ti",
    RTX_5060: "NVIDIA GeForce RTX 5060 Laptop GPU",
    ORIN: "Orin",
}


# Data.

@dataclasses.dataclass(frozen=True)
class ColourDescription:
    matrix: str
    range: str
    siting: str


# CLIC, JPEG AI and noise, converted from RGB.
STILL_IMAGE_COLOUR = ColourDescription(matrix="bt709", range="full", siting="center")
# UVG carries no colour description; these are the usual values of UHD video.
VIDEO_COLOUR = ColourDescription(matrix="bt709", range="limited", siting="left")

# A sequence with a larger share of its luma outside this range is treated as full range. One code
# wider than the limited range on each side, as some sequences have their white clipped at 236.
LIMITED_LUMA_RANGE = (15, 236)
MAX_SHARE_OUTSIDE_LIMITED_RANGE = 0.01

# 36 MP and more, which gjxl cannot encode at effort 7 and above in 8 GB of GPU memory.
JPEG_AI_EXCLUDED_IMAGES = ("00032", "00038", "00040")

# Of each UVG sequence: the first frames; the one frame that all codecs are timed on,
# except NVENC in inter mode; and the first frames that are replayed in real time.
VIDEO_FRAMES = 120
TIMED_VIDEO_FRAME = 0
REAL_TIME_VIDEO_FRAMES = 8
NOISE_FRAMES = 8
NOISE_SEED = 0

RESOLUTIONS = ("2160p", "1080p")


# Codecs and rate ladders.

DISTANCES = (0.5, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0)
TIMED_DISTANCES = (0.5, 1.0, 2.0, 4.0)


@dataclasses.dataclass(frozen=True)
class Ladder:
    option: str
    # The setting whose mean SSIMULACRA2 is closest to cujpegxl's at each distance, or the
    # distance itself for the codecs that take one.
    by_distance: Mapping[float, float]
    # A further setting of lower quality than cujpegxl's lowest, for the BD-rate to cover
    # the whole quality range of cujpegxl.
    lowest: float | None

    @property
    def settings(self) -> tuple[float, ...]:
        lowest = () if self.lowest is None else (self.lowest,)
        return (*self.by_distance.values(), *lowest)

    @property
    def timed_settings(self) -> tuple[float, ...]:
        return tuple(self.by_distance[distance] for distance in TIMED_DISTANCES)


_SAME_DISTANCE = {distance: distance for distance in DISTANCES}

LADDERS = {
    "cujpegxl": Ladder("distance", _SAME_DISTANCE, lowest=None),
    "libjxl": Ladder("distance", _SAME_DISTANCE, lowest=8.0),
    "gjxl": Ladder("distance", _SAME_DISTANCE, lowest=8.0),
    "nvjpeg": Ladder(
        "quality",
        {0.5: 94, 0.7: 91, 1.0: 86, 1.6: 77, 2.0: 73, 2.5: 65, 3.0: 57, 4.0: 44},
        lowest=25),
    "nvjpeg2000": Ladder(
        "quality",
        {0.5: 97, 0.7: 95, 1.0: 90, 1.6: 81, 2.0: 75, 2.5: 65, 3.0: 55, 4.0: 38},
        lowest=19),
    "nvenc-hevc": Ladder(
        "qp",
        {0.5: 14, 0.7: 16, 1.0: 19, 1.6: 23, 2.0: 25, 2.5: 27, 3.0: 28, 4.0: 31},
        lowest=36),
    "nvenc-av1": Ladder(
        "qp",
        {0.5: 18, 0.7: 26, 1.0: 39, 1.6: 65, 2.0: 83, 2.5: 100, 3.0: 112, 4.0: 129},
        lowest=163),
}

# Efforts of libjxl and gjxl.
STILL_IMAGE_EFFORTS = tuple(range(1, 10))
TIMED_FRAME_EFFORTS = tuple(range(1, 8))
RGB_INPUT_EFFORTS = {"libjxl": (7,), "gjxl": (1, 7)}

# The Huffman tables change the size and the time of nvJPEG's files, not their quality.
NVJPEG_HUFFMAN = "optimized"
TIMED_NVJPEG_HUFFMAN = ("optimized", "default")

# The GTX 1080 Ti has no AV1 encoder, and the Orin Nano has no NVENC.
NVENC_MACHINES = (RTX_5060,)
NVENC_CODECS = ("nvenc-hevc", "nvenc-av1")
NVENC_PRESETS = (1, 4, 7)
NVENC_MODES = ("intra", "inter")
# Compression only, with the ladder of constant QP without adaptive quantization.
NVENC_SPATIAL_AQ_PRESET = 7
NVENC_SPATIAL_AQ_MODE = "intra"


# Timing.

# Every round runs each configuration once, in a new process and in shuffled order.
ROUNDS = 5
SHUFFLE_SEED = 0

SINGLE_FRAME_PIPELINE_DEPTH = 1
THROUGHPUT_PIPELINE_DEPTHS = (2, 3, 4)


@dataclasses.dataclass(frozen=True)
class RunLength:
    """Least durations of an untimed and then a timed phase.

    Each phase consists of whole passes over the frames, at least one.
    """

    untimed_seconds: float
    timed_seconds: float


_ONE_PASS_EACH = RunLength(untimed_seconds=0, timed_seconds=0)
_LONG_RUN = RunLength(untimed_seconds=10, timed_seconds=20)


def run_length(codec: str, machine: str) -> RunLength:
    """For a codec that encodes single frames, NVENC in intra mode included."""
    if codec == "libjxl":
        return _ONE_PASS_EACH
    if codec == "gjxl":
        # The Orin's GPU clock is always at its locked value; elsewhere it has to rise and settle.
        return (_ONE_PASS_EACH if machine == ORIN
                else RunLength(untimed_seconds=10, timed_seconds=0))
    return _LONG_RUN


# libjxl and gjxl allocate their working memory anew for every image. By default, glibc returns it
# to the system in between, and the page faults of getting it back take much of the encode time at
# low efforts. The environment variables of each heap:
KEPT_HEAP = "kept"
DEFAULT_HEAP = "default"
HEAPS = {
    KEPT_HEAP: {"GLIBC_TUNABLES":
                f"glibc.malloc.trim_threshold={2**64 - 1}:glibc.malloc.mmap_max=0"},
    DEFAULT_HEAP: {},
}
CODECS_TIMED_WITH_BOTH_HEAPS = ("libjxl", "gjxl")
DEFAULT_HEAP_DISTANCES = (1.0,)


# NVENC in inter mode times every sequence once, after this untimed phase and after the
# untimed encodes of the first frames of the sequence.
NVENC_INTER_UNTIMED_SECONDS = 10
NVENC_INTER_UNTIMED_SEQUENCE_FRAMES = 30


# Real-time replay on the Orin. The further settings use the smallest pipeline depth that drops no
# frame at the first distance, or the largest if all do.

@dataclasses.dataclass(frozen=True)
class RealTimeTarget:
    resolution: str
    fps: int
    # At the first distance, with the run that the depth was chosen from.
    runs_at_chosen_depth: int = 1


REAL_TIME_TARGETS = (
    RealTimeTarget("2160p", 30),
    RealTimeTarget("2160p", 60),
    RealTimeTarget("1080p", 60),
    # Repeated, as a latency close to the frame period makes the number of late frames vary.
    RealTimeTarget("1080p", 120, runs_at_chosen_depth=3),
)
REAL_TIME_UNTIMED_SECONDS = 10
REAL_TIME_TIMED_SECONDS = 600
REAL_TIME_INPUT = "uvg_r"
REAL_TIME_DISTANCE = 1.0
REAL_TIME_PIPELINE_DEPTHS = (1, 2, 3)
REAL_TIME_FURTHER_SETTINGS = (("uvg_r", 0.5), ("uvg_r", 3.0), ("noise", 0.5))
REAL_TIME_TEGRASTATS_INTERVAL_MS = 100


# Conditions of the timed runs.

NVIDIA_SMI_INTERVAL_SECONDS = 1
# Columns of the log of nvidia-smi.
_ALWAYS_LOGGED = ("timestamp", "temperature.gpu", "clocks_event_reasons.active")
_LOGGED_ALSO = ("clocks.current.sm", "clocks.current.memory", "clocks.current.video",
                "power.draw",
                # A laptop lowers this limit while the CPU needs the power.
                "enforced.power.limit",
                "utilization.gpu", "memory.used")
NVENC_UTILIZATION = "utilization.encoder"


def nvidia_smi_columns(codec: str, machine: str) -> tuple[str, ...]:
    """What is logged next to the timed runs of a codec."""
    # Reading clocks or power of the laptop's GPU slows down libjxl, which does not use the GPU.
    if codec == "libjxl" and machine == RTX_5060:
        return _ALWAYS_LOGGED
    if codec in NVENC_CODECS:
        return (*_ALWAYS_LOGGED, *_LOGGED_ALSO, NVENC_UTILIZATION)
    return (*_ALWAYS_LOGGED, *_LOGGED_ALSO)


@dataclasses.dataclass(frozen=True)
class ClockLock:
    """A lock of the GPU clock that is set by hand.

    Its value cannot be read back, but shows in the clocks that nvidia-smi logs while NVENC runs.
    """

    set_mhz: int
    # Columns of the log of nvidia-smi, and what they show with the lock.
    logged_mhz: Mapping[str, int]
    # Largest relative difference of any sample that counts.
    max_deviation: float
    # The first samples in which the video encoder is in use, while the clock still rises.
    ignored_samples: int
    min_samples: int
    # Encodes that show the lock before a round.
    check: RunLength


# The GPU runs at the step of its clock table below the lock. Without the lock, it can also stay at
# 2797 MHz, so the deviation must be small.
CLOCK_LOCKS = {
    RTX_5060: ClockLock(
        set_mhz=2700,
        logged_mhz={"clocks.current.sm": 2692, "clocks.current.video": 2332},
        max_deviation=0.01, ignored_samples=3, min_samples=5,
        check=RunLength(untimed_seconds=10, timed_seconds=0)),
}


TEGRASTATS_INTERVAL_MS = 250

# The state of the Orin during timed runs; the clocks are locked.
ORIN_POWER_MODE = "15W"
ORIN_CPU_CLOCK_KHZ = 1510400
ORIN_GPU_CLOCK_HZ = 624750000

# The GTX 1080 Ti and the RTX 5060 count as idle if other programs use at most this share of the CPU
# time of all cores, less than one hardware thread of 16, and this percentage of the GPU. The system
# and the desktop always use some.
MAX_OTHER_PROGRAMS_CPU_SHARE = 0.05
MAX_IDLE_GPU_UTILIZATION = 5

# Of the clock that times the encodes. Following a time server changes its rate by at most 0.05%.
MAX_CLOCK_RATE_ERROR = 0.001


# Ablation: the builds of cujpegxl that doc/ablation.md describes.
ABLATION_VARIANTS = ("A2", "A3", "A4", "A5", "A6", "A6b", "A7", "A9", "A14a", "A14b")


# The codecs whose compression on a machine is taken from the RTX 5060's files, and the largest mean
# absolute differences between the files of both machines for which that is valid.
CODECS_WITH_FILES_OF_RTX_5060 = {ORIN: ("libjxl", "gjxl"), GTX_1080_TI: ("libjxl",)}
MAX_FILE_SIZE_DIFFERENCE = 0.005
MAX_SSIMULACRA2_DIFFERENCE = 0.1
# The files that are also scored for this comparison.
SCORED_COMPARISON_EFFORTS = (1, 7)
SCORED_COMPARISON_DISTANCE = 1.0
