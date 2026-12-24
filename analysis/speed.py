# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Single-frame speed of all codecs on one machine, and the throughput of cujpegxl."""

from __future__ import annotations

import collections
import dataclasses

import numpy as np
import prepared_inputs
import rd_curves
import run_configuration as rc
import tegrastats
from benchmark_runs import Encoder
from evaluation_results import ROUNDS, Evaluation, TimedDocument
from intervals import Interval, mean_interval

CUJPEGXL = Encoder("cujpegxl", {"pipeline-depth": rc.SINGLE_FRAME_PIPELINE_DEPTH})

_MILLISECONDS = 1e-3


@dataclasses.dataclass(frozen=True)
class TimedRun:
    """The frames of a run are single ones, or those of a sequence that is encoded as a video."""

    encoder: Encoder
    resolution: str
    # Of cujpegxl, at the rate setting that belongs to it.
    distance: float
    pixels: int
    sequences: tuple[str, ...]
    # Of every encode, by pass, sequence and frame.
    latency_ms: np.ndarray
    # Between completed encodes; only of cujpegxl.
    interval_ms: np.ndarray | None
    cpu_ms: float
    bytes: np.ndarray
    # Of the Orin's CPU, with the most loaded core.
    cluster: str | None

    def mean_by_sequence(self, quantity: str) -> np.ndarray:
        return getattr(self, quantity).mean(axis=(0, 2))


def curve_name(encoder: Encoder) -> str:
    """The name of the curve with the compression of the encoder."""
    settings = encoder.settings
    return rd_curves.Curve(encoder.codec, settings.get("effort"), settings.get("preset"),
                           settings.get("mode"), settings.get("spatial-aq"), "", None).name()


def _cluster(timed: TimedDocument) -> str:
    lines = (timed.directory / "tegrastats.log").read_text().splitlines()
    samples = [tegrastats.parse(line) for line in lines if "CPU [" in line]
    # libjxl does not use the GPU. The second half of its run is the timed pass.
    active = (samples[len(samples) // 2:] if timed.run.encoder.codec == "libjxl"
              else tegrastats.with_gpu_use(samples))
    return tegrastats.cluster_label(tegrastats.cluster_shares(active))


def _timed_run(timed: TimedDocument, machine: str) -> TimedRun:
    run, [row] = timed.run, timed.document.rows
    sequences = tuple(prepared_inputs.video_sequences(run.frames))
    shape = (-1, len(sequences), len(run.files) // len(sequences))

    def by_frame(field: str) -> np.ndarray:
        return np.array([encode[field] for encode in row["encodes"]], dtype=float).reshape(shape)

    distance = next(distance for distance in rc.TIMED_DISTANCES
                    if run.encoder.ladder.by_distance[distance] == run.rate_setting)
    return TimedRun(
        encoder=run.encoder,
        resolution=run.frames.input_name.rpartition("_")[2],
        distance=distance,
        pixels=run.files[0].width * run.files[0].height,
        sequences=sequences,
        latency_ms=by_frame("latency_us") * _MILLISECONDS,
        interval_ms=(by_frame("interval_us") * _MILLISECONDS if run.encoder.codec == "cujpegxl"
                     else None),
        cpu_ms=row["cpu_us_per_frame"] * _MILLISECONDS,
        bytes=by_frame("bytes"),
        cluster=_cluster(timed) if machine == rc.ORIN else None)


class Timings:
    """The timed runs of all rounds on a machine."""

    def __init__(self, evaluation: Evaluation, machine: str) -> None:
        self.machine = machine
        self.encoders: dict[str, Encoder] = {}
        self._rounds: dict[tuple[str, str, float], list[TimedRun]] = collections.defaultdict(list)
        for name in ROUNDS:
            for timed in evaluation.documents(machine, name):
                run = _timed_run(timed, machine)
                self.encoders[run.encoder.name] = run.encoder
                self._rounds[run.encoder.name, run.resolution, run.distance].append(run)

    def rounds(self, encoder: Encoder, resolution: str, distance: float) -> list[TimedRun]:
        return self._rounds[encoder.name, resolution, distance]

    def distances(self, encoder: Encoder) -> tuple[float, ...]:
        return rc.DEFAULT_HEAP_DISTANCES if encoder.heap == rc.DEFAULT_HEAP else rc.TIMED_DISTANCES

    def single_frame_encoders(self) -> list[Encoder]:
        """In the order in which they are listed: by codec, preset or effort, and heap."""
        encoders = [encoder for encoder in self.encoders.values()
                    if encoder.settings.get("pipeline-depth") in (None, CUJPEGXL.settings[
                        "pipeline-depth"])]
        codecs = list(rc.LADDERS)
        return sorted(encoders, key=lambda encoder: (
            codecs.index(encoder.codec), encoder.settings.get("mode") == "inter",
            encoder.heap == rc.DEFAULT_HEAP, encoder.settings.get("huffman") == "default",
            encoder.settings.get("effort", 0), encoder.settings.get("preset", 0)))

    def means(self, encoder: Encoder, resolution: str,
              quantity: str = "latency_ms") -> np.ndarray:
        """By round, sequence and distance."""
        return np.stack([[run.mean_by_sequence(quantity)
                          for run in self.rounds(encoder, resolution, distance)]
                         for distance in self.distances(encoder)], axis=-1)

    def speedup(self, encoder: Encoder, resolution: str) -> Interval:
        """Of cujpegxl over the encoder, paired by sequence, distance and round."""
        distance = rc.TIMED_DISTANCES[0]
        [run, *_] = self.rounds(encoder, resolution, distance)
        [cujpegxl, *_] = self.rounds(CUJPEGXL, resolution, distance)
        frames = [cujpegxl.sequences.index(sequence) for sequence in run.sequences]
        log_ratios = (np.log(self.means(encoder, resolution))
                      - np.log(self.means(CUJPEGXL, resolution)[:, frames]))
        return mean_interval(log_ratios.mean(axis=2)).exp()

    def summary(self, encoder: Encoder, resolution: str) -> dict:
        distances = self.distances(encoder)
        means = self.means(encoder, resolution)
        time = mean_interval(means.mean(axis=2))
        runs = {distance: self.rounds(encoder, resolution, distance) for distance in distances}
        pixels = runs[distances[0]][0].pixels
        is_compared = encoder != CUJPEGXL and encoder.heap != rc.DEFAULT_HEAP
        return {
            "codec": curve_name(encoder), "heap": encoder.heap,
            "huffman": encoder.settings.get("huffman"), "resolution": resolution,
            "distances": distances,
            "time_ms": time,
            "round_means_ms": means.mean(axis=(1, 2)).tolist(),
            "mp_per_s": pixels / 1e3 / time.value,
            "speedup_of_cujpegxl": self.speedup(encoder, resolution) if is_compared else None,
            "compared_at": None if not is_compared else (
                "equal distance" if encoder.ladder.option == "distance" else "similar quality"),
            "by_distance": [{
                "distance": distance,
                "setting": encoder.ladder.by_distance[distance],
                "time_ms": mean_interval(means[:, :, index]),
                **self._percentiles(runs[distance]),
                "cpu_ms": float(np.mean([run.cpu_ms for run in runs[distance]])),
                "bpp": float(np.mean([run.bytes.mean() for run in runs[distance]])) * 8 / pixels,
            } for index, distance in enumerate(distances)]}

    @staticmethod
    def _percentiles(runs: list[TimedRun]) -> dict[str, float]:
        """Of the single encodes in all rounds."""
        latencies = np.concatenate([run.latency_ms.ravel() for run in runs])
        p50, p99 = np.quantile(latencies, [0.5, 0.99], method="nearest")
        return {"p50_ms": float(p50), "p99_ms": float(p99)}

    def pipelining(self, resolution: str) -> list[dict]:
        """Of cujpegxl, by pipeline depth."""
        rows = []
        for depth in (rc.SINGLE_FRAME_PIPELINE_DEPTH, *rc.THROUGHPUT_PIPELINE_DEPTHS):
            encoder = Encoder("cujpegxl", {"pipeline-depth": depth})
            cpu_ms = [run.cpu_ms for distance in rc.TIMED_DISTANCES
                      for run in self.rounds(encoder, resolution, distance)]
            rows.append({"resolution": resolution, "pipeline_depth": depth,
                         "cpu_ms": float(np.mean(cpu_ms)), **{
                             name: mean_interval(self.means(encoder, resolution, quantity)
                                                 .mean(axis=2))
                             for name, quantity in (("period_ms", "interval_ms"),
                                                    ("latency_ms", "latency_ms"))}})
        return rows

    def size_differences(self) -> list[dict]:
        """The settings whose files differ between passes, rounds, heaps or pipeline depths."""
        sizes = collections.defaultdict(list)
        for (_, resolution, distance), runs in self._rounds.items():
            for run in runs:
                settings = {name: value for name, value in run.encoder.settings.items()
                            if name != "pipeline-depth"}
                sizes[Encoder(run.encoder.codec, settings).name, resolution, distance].append(
                    run.bytes)
        differences = []
        for (name, resolution, distance), of_runs in sizes.items():
            passes = np.concatenate(of_runs)
            largest = float((passes.max(axis=0) / passes.min(axis=0) - 1).max())
            if largest > 0:
                differences.append({"encoder": name, "resolution": resolution,
                                    "distance": distance, "largest_difference": largest})
        return differences

    def by_cluster(self) -> list[dict]:
        """The runs of a setting by the CPU cluster in use, where it differs between rounds."""
        rows = []
        for (name, resolution, distance), runs in self._rounds.items():
            times = collections.defaultdict(list)
            for run in runs:
                times[run.cluster].append(float(run.latency_ms.mean()))
            if len(times) > 1:
                rows += [{"encoder": name, "resolution": resolution, "distance": distance,
                          "cluster": cluster, "rounds": len(means),
                          "time_ms": float(np.mean(means))}
                         for cluster, means in sorted(times.items())]
        return rows
