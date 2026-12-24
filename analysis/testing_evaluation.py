# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Results and scores of all machines from simple formulas, in the layout of the evaluation.

At a rung of its ladder, every codec has the quality of cujpegxl at that distance. The logarithm of
the bit rate is linear in every metric, so the BD-rate of a codec is that of its factor in BIT_RATES
exactly. The times of a codec are those of cujpegxl, multiplied by its factor in TIMES. With noise,
rates and times vary between frames and rounds, and also depend on effort and distance.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import math
import pathlib
import random

import experiment_stages
import prepared_inputs
import run_configuration as rc
import timing_conditions
from benchmark_runs import CHOSEN_PIPELINE_DEPTH, Encoder, Run
from experiment_stages import Kind, Stage
from PIL import Image, ImageCms

COMMIT = "ab"
# Of all codecs, relative to cujpegxl.
BIT_RATES = {"cujpegxl": 1.0, "libjxl": 0.8, "gjxl": 0.9, "nvjpeg": 2.0, "nvjpeg2000": 1.5,
             "nvenc-hevc": 1.25, "nvenc-av1": 1.1}
TIMES = {"cujpegxl": 1.0, "libjxl": 40.0, "gjxl": 10.0, "nvjpeg": 0.5, "nvjpeg2000": 2.0,
         "nvenc-hevc": 3.0, "nvenc-av1": 4.0}
CUJPEGXL_MS = 4.0
VARIANT_BIT_RATE = 0.99
REAL_TIME_SECONDS = 20

_LOWEST_DISTANCE = 8.0
# The names of the ladder options in the scores.
_PARAMETERS = {"distance": "d", "quality": "q", "qp": "qp"}
_TEGRASTATS = ("12-24-2026 01:43:46 RAM 3586/7619MB CPU [8%@1510,15%@1510,72%@1510,15%@1510,"
               "7%@1510,0%@1510] GR3D_FREQ 55% cpu@57.5C gpu@56.5C VDD_IN 6539mW/5887mW")
_CONDITIONS = "power_mode=15W\ngpu_clocks_hz=624750000\nthrottling=none\n"
_LOGGED = {"clocks.current.sm": "1800 MHz", "clocks.current.memory": "5000 MHz",
           "clocks.current.video": "1600 MHz", "temperature.gpu": "60", "power.draw": "100.00 W",
           "enforced.power.limit": "250.00 W", "utilization.gpu": "90 %",
           "utilization.encoder": "50 %", "memory.used": "2000 MiB", "timestamp": "0",
           "clocks_event_reasons.active": "0x0000000000000000"}


def _distance(encoder: Encoder, setting: float) -> float:
    return next((distance for distance, of_codec in encoder.ladder.by_distance.items()
                 if of_codec == setting), _LOWEST_DISTANCE)


def write_datasets(datasets: pathlib.Path, adobe_rgb_images: tuple[str, ...]) -> None:
    """The images of JPEG AI, of which some have an Adobe RGB profile."""
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    description = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(srgb))
                                                 ).strip()
    adobe_rgb = srgb.replace(description.encode("utf-16-be"),
                             "Adobe RGB".ljust(len(description)).encode("utf-16-be"))
    (datasets / "jpeg_ai").mkdir(parents=True)
    for name in ("a", "b", "c"):
        Image.new("RGB", (2, 2)).save(datasets / "jpeg_ai" / f"{name}.png",
                                      icc_profile=adobe_rgb if name in adobe_rgb_images else srgb)


class ResultsWriter:
    """Writes stages of a machine to root/MACHINE/results and root/MACHINE/scores."""

    def __init__(self, root: pathlib.Path, machine: str, noise: float = 0.0) -> None:
        self._machine = machine
        self._inputs = root / "inputs"
        self.results = root / machine / "results"
        self.scores = root / machine / "scores"
        self._noise = noise

    def _random(self, *key: object) -> float:
        return 1 + self._noise * random.Random(repr((self._machine, *key))).gauss(0, 1)

    def write(self, *stage_names: str) -> None:
        stages = experiment_stages.stages(self._machine, self._inputs)
        for name in stage_names:
            stage = stages[name]()
            if stage.kind in (Kind.TIMED, Kind.REAL_TIME):
                for run in stage.runs:
                    self._write_timed_run(name, stage, run)
            else:
                self._write_scored_runs(name, stage)

    def _write_document(self, directory: pathlib.Path, run: Run, build: str, rows: list[dict],
                        options: tuple[str, ...] | None = None) -> None:
        directory.mkdir(parents=True)
        variant = ({} if build == experiment_stages.PRODUCTION
                   else {"STABLE_CUJPEGXL_VARIANT": build})
        (directory / "run.json").write_text(json.dumps({"rows": rows, "metadata": {
            "build": {"stamp": {"STABLE_CUJPEGXL_COMMIT": COMMIT,
                                "STABLE_CUJPEGXL_EVAL_COMMIT": "cd", **variant}},
            "environment": dict(run.encoder.environment),
            "command": ["program", *(options or run.options), *(file.path for file in run.files)],
            "host": self._machine, "gpu": {"name": rc.GPU_NAMES[self._machine]},
            "dataset": {"files": [{"sha256": file.sha256} for file in run.files]}}}))

    def _bpp(self, run: Run, unit: str, build: str = experiment_stages.PRODUCTION) -> float:
        quality = _quality(_distance(run.encoder, run.rate_setting))
        factor = BIT_RATES[run.encoder.codec] * (
            1 if build == experiment_stages.PRODUCTION else VARIANT_BIT_RATE)
        content = 1 + random.Random(unit).random()
        effort = 1 - 0.01 * run.encoder.settings.get("effort", 0) if self._noise else 1
        return (content * factor * effort * self._random("bpp", run.curve, unit, build)
                * math.exp(0.03 * (quality - 88)))

    def _write_scored_runs(self, name: str, stage: Stage) -> None:
        by_directory: dict[pathlib.Path, list[Run]] = {}
        for run in stage.runs:
            directory = (self.results / name / run.curve if stage.kind is Kind.SCORING
                         else self.scores / name)
            by_directory.setdefault(directory, []).append(run)
        for directory, runs in by_directory.items():
            scores = [row for run in runs for row in self._write_scored_run(name, stage, run)]
            colour = runs[0].frames.colour or rc.VIDEO_COLOUR
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "scores_1.json").write_text(json.dumps({"rows": scores, "metadata": {
                "build": {"stamp": {"STABLE_CUJPEGXL_COMMIT": COMMIT,
                                    "STABLE_CUJPEGXL_EVAL_COMMIT": "cd"}},
                "dataset": {"sequence": dataclasses.asdict(colour)}}}))

    def _write_scored_run(self, name: str, stage: Stage, run: Run) -> list[dict]:
        rows, scores = [], []
        settings = run.encoder.settings
        quality = _quality(_distance(run.encoder, run.rate_setting))
        for first in range(0, len(run.files), run.frames_per_bitstream):
            checksum = hashlib.sha256(f"{self._machine} {name} {run.name} {first}".encode()
                                      ).hexdigest()
            frames = run.files[first:first + run.frames_per_bitstream]
            size = 0
            for file in frames:
                image = pathlib.PurePath(file.path).stem
                bpp = self._bpp(run, image.partition("_f")[0], stage.build)
                size += round(bpp * file.width * file.height / 8)
                scores.append({
                    "dataset": run.frames.dataset, "resolution": "native", "reference": "rgb",
                    "codec": run.encoder.codec, "effort": settings.get("effort"),
                    "preset": settings.get("preset"), "mode": settings.get("mode"),
                    "spatial_aq": settings.get("spatial-aq"), "platform": self._machine,
                    "param": f"{_PARAMETERS[run.encoder.ladder.option]}={run.rate_setting}",
                    "image": image if run.frames.sequence_frames else f"{image}.png",
                    "sha256": checksum, "bpp": bpp, **_metrics(quality)})
            rows.append({"input": first, "bytes": size, "sha256": checksum,
                         **({"frames": len(frames)} if len(frames) > 1 else {})})
        directory = self.results / name / (run.curve if stage.kind is Kind.SCORING else "")
        self._write_document(directory / run.name, run, stage.build, rows)
        return scores

    def _latency_ms(self, name: str, run: Run, sequence: str) -> float:
        encoder = run.encoder
        slower = 1.5 ** encoder.settings.get("effort", 1) if self._noise else 1
        distance = _distance(encoder, run.rate_setting) if self._noise else 1
        return (CUJPEGXL_MS * TIMES[encoder.codec] * slower * distance ** -0.2
                * (0.8 + 0.4 * random.Random(sequence).random())
                * run.files[0].height / 2160
                * self._random("round", name, run.name)
                * self._random("frame", encoder.name, sequence))

    def _write_timed_run(self, name: str, stage: Stage, run: Run) -> None:
        directory = self.results / name / run.name
        if stage.kind is Kind.REAL_TIME:
            self._write_replay(directory, run)
            return
        sequences = [sequence for sequence, frames in
                     prepared_inputs.video_sequences(run.frames).items() for _ in frames.files]
        encodes = []
        for index, (sequence, file) in enumerate(zip(sequences, run.files)):
            latency = self._latency_ms(name, run, sequence)
            depth = run.encoder.settings.get("pipeline-depth", 1)
            encodes.append({"input": index, "latency_us": latency * 1000,
                            "interval_us": latency * 1000 / min(depth, 2),
                            "bytes": round(self._bpp(run, sequence) * file.width * file.height
                                           / 8)})
        self._write_document(directory, run, stage.build,
                             [{"cpu_us_per_frame": 1000.0, "encodes": encodes}])
        if self._machine == rc.ORIN:
            (directory / "tegrastats.log").write_text(f"{_TEGRASTATS}\n" * 4)
            (directory / "conditions.txt").write_text(_CONDITIONS)
        else:
            columns = rc.nvidia_smi_columns(run.encoder.codec, self._machine)
            lines = [columns, *[[_LOGGED[column] for column in columns]] * 3]
            (directory / timing_conditions.GPU_LOG).write_text(
                "".join(", ".join(line) + "\n" for line in lines))

    def _write_replay(self, directory: pathlib.Path, run: Run) -> None:
        options = dict(option[2:].partition("=")[::2] for option in run.options)
        chosen = options["pipeline-depth"] == CHOSEN_PIPELINE_DEPTH
        depth = 1 if chosen else int(options["pipeline-depth"])
        fps = int(options["fps"])
        released = REAL_TIME_SECONDS * fps
        power = 5000.0 if "copies-only" in options else 9000.0
        generator = random.Random(run.name)
        latencies = [1e6 / fps * (0.8 + self._noise * generator.gauss(0, 1))
                     for _ in range(released)]
        self._write_document(directory, run, experiment_stages.PRODUCTION, [{
            "distance": run.rate_setting, "pipeline_depth": depth, "release_fps": fps,
            "released_frames": released, "encoded_frames": released, "dropped_frames": 0,
            "late_frames": sum(latency > 1e6 / fps for latency in latencies),
            "completion_interval_stddev_us": 400.0, "gpu_busy_share": 0.5,
            "cpu_us_per_frame": 2000.0, "encoder_memory_bytes": 200_000_000,
            "mean_power_mw": {"VDD_IN": power, "VDD_CPU_GPU_CV": power / 2},
            "energy_mj_per_frame": {"VDD_IN": power / fps, "VDD_CPU_GPU_CV": power / 2 / fps},
            "tegrastats": [{"line": _TEGRASTATS}] * 4,
            "frames": [{"frame": index, "latency_us": latency}
                       for index, latency in enumerate(latencies)]}],
            tuple(option.replace(f"={CHOSEN_PIPELINE_DEPTH}", f"={depth}")
                  for option in run.options))
        (directory / "conditions.txt").write_text(_CONDITIONS)


def _quality(distance: float) -> float:
    return 88 - 12 * math.log2(distance / 0.5)


def _metrics(quality: float) -> dict[str, float]:
    decibels = 30 - 0.3 * (88 - quality)
    return {"ssimulacra2": quality, "butteraugli": 1 + 0.1 * (88 - quality),
            "ms_ssim": 1 - 10 ** (-decibels / 10), "psnr": decibels + 10, "psnr_y": decibels + 12}
