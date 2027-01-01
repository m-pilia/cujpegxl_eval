# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The lines that tegrastats logs on a Jetson."""

from __future__ import annotations

import dataclasses
import re
from typing import Iterable, Sequence

# The cores of the two CPU clusters of the Orin Nano.
CPU_CLUSTERS = {"0-3": range(0, 4), "4-5": range(4, 6)}
CPU_CORES = sum(map(len, CPU_CLUSTERS.values()))
MIXED = "mixed"
# Of the samples, for the busiest core of a run to count as in one cluster.
_MIN_CLUSTER_SHARE = 0.75


@dataclasses.dataclass(frozen=True)
class Sample:
    cpu_loads: tuple[int, ...]
    cpu_mhz: tuple[int, ...]
    gpu_load: int
    # In degrees Celsius, by sensor.
    temperatures: dict[str, float]


def parse(line: str) -> Sample:
    cores = re.findall(r"(\d+)%@(\d+)", re.search(r"CPU \[(.*?)\]", line)[1])
    return Sample(tuple(int(load) for load, _ in cores), tuple(int(mhz) for _, mhz in cores),
                  int(re.search(r"GR3D_FREQ (\d+)%", line)[1]),
                  {name: float(value) for name, value in re.findall(r"(\w+)@([\d.]+)C", line)})


def cluster_shares(samples: Sequence[Sample]) -> dict[str, float]:
    """The share of the samples in which only cores of a cluster have the highest load."""
    counts = dict.fromkeys(CPU_CLUSTERS, 0)
    for sample in samples:
        busiest = {name for name, cores in CPU_CLUSTERS.items() for core in cores
                   if core < len(sample.cpu_loads)
                   and sample.cpu_loads[core] == max(sample.cpu_loads)}
        if len(busiest) == 1:
            counts[busiest.pop()] += 1
    return {name: count / max(len(samples), 1) for name, count in counts.items()}


def cluster_label(shares: dict[str, float]) -> str:
    return next((name for name, share in shares.items() if share >= _MIN_CLUSTER_SHARE), MIXED)


def with_gpu_use(samples: Iterable[Sample]) -> list[Sample]:
    return [sample for sample in samples if sample.gpu_load > 0]
