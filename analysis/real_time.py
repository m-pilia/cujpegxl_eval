# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The replays in real time on the Orin."""

from __future__ import annotations

import experiment_stages
import numpy as np
import run_configuration as rc
import tegrastats
from evaluation_results import Evaluation, TimedDocument
from intervals import percentile_intervals

BLOCK_SECONDS = 10
PERCENTILES = {"p50": 0.5, "p99": 0.99, "p99.9": 0.999}
_POWER_RAILS = {"module": "VDD_IN", "cpu_and_gpu": "VDD_CPU_GPU_CV"}


def _latencies(row: dict) -> tuple[np.ndarray, np.ndarray]:
    """In milliseconds and by the number of the frame, without the dropped ones."""
    frames = [(frame["latency_us"] / 1e3, frame["frame"]) for frame in row["frames"]
              if frame["latency_us"] is not None]
    latencies, numbers = zip(*frames)
    return np.array(latencies), np.array(numbers)


def _run(timed: TimedDocument, idle_mw: dict[str, float]) -> dict:
    [row] = timed.document.rows
    latencies, numbers = _latencies(row)
    seconds_per_encoded_frame = row["released_frames"] / row["release_fps"] / row["encoded_frames"]
    samples = [tegrastats.parse(sample["line"]) for sample in row["tegrastats"]]
    return {
        "input": timed.run.frames.input_name.rpartition("_")[0],
        "distance": row["distance"],
        "pipeline_depth": row["pipeline_depth"],
        **{name: row[name] for name in ("released_frames", "dropped_frames", "late_frames")},
        "latency_ms": dict(zip(PERCENTILES, percentile_intervals(
            latencies, numbers // (BLOCK_SECONDS * row["release_fps"]),
            list(PERCENTILES.values())))),
        "latency_max_ms": float(latencies.max()),
        "jitter_ms": row["completion_interval_stddev_us"] / 1e3,
        "energy_mj": {name: row["energy_mj_per_frame"][rail]
                      for name, rail in _POWER_RAILS.items()},
        "energy_above_baseline_mj": {
            name: (row["mean_power_mw"][rail] - idle_mw[rail]) * seconds_per_encoded_frame
            for name, rail in _POWER_RAILS.items()},
        "gpu_busy_share": row["gpu_busy_share"],
        # Of all cores together.
        "cpu_share": (row["cpu_us_per_frame"] / 1e6 / seconds_per_encoded_frame
                      / tegrastats.CPU_CORES),
        "cpu_ms": row["cpu_us_per_frame"] / 1e3,
        "cpu_cluster_shares": tegrastats.cluster_shares(tegrastats.with_gpu_use(samples)),
        "encoder_memory_mb": row["encoder_memory_bytes"] / 1e6,
    }


def _repeated_runs(runs: list[dict], count: int) -> list[dict]:
    """The runs at the first distance with the chosen pipeline depth, which are repeated."""
    selection, others = runs[:len(rc.REAL_TIME_PIPELINE_DEPTHS)], runs[
        len(rc.REAL_TIME_PIPELINE_DEPTHS):]
    chosen = next((run for run in selection if run["dropped_frames"] == 0), selection[-1])
    if any(run["pipeline_depth"] != chosen["pipeline_depth"] for run in others):
        raise ValueError("a replay has another pipeline depth than the one that was chosen")
    return [chosen, *others[:count - 1]]


def _ranges(runs: list[dict]) -> dict:
    values = {name: [run[name] for run in runs]
              for name in ("dropped_frames", "late_frames", "latency_max_ms")}
    values |= {f"latency_{name}_ms": [run["latency_ms"][name].value for run in runs]
               for name in PERCENTILES}
    return {"runs": len(runs), **{name: [min(of_runs), max(of_runs)]
                                  for name, of_runs in values.items()}}


def target_results(evaluation: Evaluation, target: rc.RealTimeTarget) -> dict:
    """The baseline of the energy is the mean power of the run that only copies the frames."""
    *documents, baseline = evaluation.documents(rc.ORIN, experiment_stages.real_time_name(target))
    [baseline_row] = baseline.document.rows
    runs = [_run(timed, baseline_row["mean_power_mw"]) for timed in documents]
    repeated = _repeated_runs(runs, target.runs_at_chosen_depth)
    return {"resolution": target.resolution, "fps": target.fps,
            "pipeline_depth": repeated[0]["pipeline_depth"],
            "sustained": all(run["dropped_frames"] == 0 for run in repeated),
            "baseline_power_mw": {name: baseline_row["mean_power_mw"][rail]
                                  for name, rail in _POWER_RAILS.items()},
            "runs": runs,
            "repeated_runs": _ranges(repeated),
            # By pipeline depth, the latencies that a share of the frames exceeds.
            "exceeded_latency_ms": {
                timed.document.rows[0]["pipeline_depth"]: _exceeded(timed.document.rows[0])
                for timed in documents[:len(rc.REAL_TIME_PIPELINE_DEPTHS)]}}


def _exceeded(row: dict) -> dict[str, list[float]]:
    latencies, _ = _latencies(row)
    shares = np.geomspace(1, 1 / len(latencies), 200)
    return {"share_of_frames": shares.tolist(),
            "latency_ms": np.quantile(latencies, 1 - shares).tolist()}


def results(evaluation: Evaluation) -> list[dict]:
    return [target_results(evaluation, target) for target in rc.REAL_TIME_TARGETS]
