# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Clocks and temperatures during the timed runs, runs with reduced clocks and rejected runs."""

from __future__ import annotations

import collections
import json
import pathlib
import re

import run_configuration as rc
import tegrastats
import timing_conditions
from benchmark_runs import Run
from compare_machines import Machine
from evaluation_results import EXPERIMENTS
from run_results import RUN_DOCUMENT

# The bits of nvidia-smi's clocks_event_reasons.active that stand for heat or power.
_REASONS = {0x4: "power limit", 0x8: "hardware slowdown", 0x20: "temperature (software)",
            0x40: "temperature (hardware)", 0x80: "power brake"}
_LOGGED = {"gpu_mhz": "clocks.current.sm", "memory_mhz": "clocks.current.memory",
           "gpu_celsius": "temperature.gpu", "power_w": "power.draw"}

Values = dict[str, list[float]]


def _nvidia_smi(directory: pathlib.Path, run: Run, machine: str) -> tuple[Values, str]:
    """The values while the run used the GPU, and the reasons for reduced clocks."""
    if run.encoder.codec == "libjxl":
        return {}, ""
    columns = rc.nvidia_smi_columns(run.encoder.codec, machine)
    utilizations = [column for column in columns if column.startswith("utilization")]
    in_use = [sample for sample
              in timing_conditions.read_gpu_log(directory / timing_conditions.GPU_LOG, columns)
              if any(timing_conditions.logged_number(sample[column]) for column in utilizations)]
    active = 0
    for sample in in_use:
        # nvidia-smi sometimes logs "[Unknown Error]" under WSL2.
        if (reasons := sample["clocks_event_reasons.active"]).startswith("0x"):
            active |= int(reasons, 16)
    values = {name: [value for sample in in_use
                     if (value := timing_conditions.logged_number(sample[column])) is not None]
              for name, column in _LOGGED.items()}
    return values, ", ".join(reason for bit, reason in _REASONS.items() if active & bit)


def _orin(directory: pathlib.Path) -> tuple[Values, str]:
    log = directory / "tegrastats.log"
    if log.exists():
        lines = log.read_text().splitlines()
    else:
        [row] = json.loads((directory / RUN_DOCUMENT).read_text())["rows"]
        lines = [sample["line"] for sample in row["tegrastats"]]
    samples = [tegrastats.parse(line) for line in lines if "CPU [" in line]
    conditions = (directory / "conditions.txt").read_text()
    throttling = set(re.findall(r"^throttling=(.*)$", conditions, re.MULTILINE)) - {"none"}
    return {"cpu_mhz": [mhz for sample in samples for mhz in sample.cpu_mhz],
            "gpu_mhz": [int(clock) / 1e6 for clocks
                        in re.findall(r"^gpu_clocks_hz=(.*)$", conditions, re.MULTILINE)
                        for clock in clocks.split()],
            "gpu_celsius": [sample.temperatures["gpu"] for sample in samples],
            "cpu_celsius": [sample.temperatures["cpu"] for sample in samples],
            }, ", ".join(sorted(throttling))


def ranges(machine: Machine, experiments: list[str]) -> dict:
    """The lowest and highest values of all timed and real-time runs of the experiments."""
    ranges_by_name: dict[str, list[float]] = {}
    reduced = []
    rejected = []
    runs = 0
    stages = [stage for experiment in experiments
              for stage in EXPERIMENTS[experiment].get(machine.name, ())
              if stage.startswith(("round_", "real_time_"))]
    for stage in stages:
        rejected += [{"stage": stage, "run": path.parent.name, "reason": path.read_text().strip()}
                     for path in sorted((machine.results / "rejected" / stage).glob(
                         "*/reason.txt"))]
        for run in machine.stage(stage).runs:
            runs += 1
            directory = machine.results / stage / run.name
            values, reasons = (_orin(directory) if machine.name == rc.ORIN
                               else _nvidia_smi(directory, run, machine.name))
            for name, of_run in values.items():
                if of_run:
                    known = ranges_by_name.get(name, of_run)
                    ranges_by_name[name] = [min(*known, *of_run), max(*known, *of_run)]
            if reasons:
                reduced.append({"stage": stage, "run": run.name, "reasons": reasons})
    return {"runs": runs, "ranges": ranges_by_name, "runs_with_reduced_clocks": reduced,
            "rejected_runs": rejected,
            "reasons": dict(collections.Counter(run["reasons"] for run in reduced))}
