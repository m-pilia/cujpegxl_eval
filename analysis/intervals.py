# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Confidence intervals of speeds and of latency percentiles."""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np
from bd_rate import CONFIDENCE
from scipy.stats import t


_BOOTSTRAP_RESAMPLES = 10_000
_BOOTSTRAP_SEED = 0
# Limits the memory that the bootstrap takes.
_RESAMPLES_AT_ONCE = 100


class Interval(NamedTuple):
    value: float
    # None if the sample is too small.
    low: float | None
    high: float | None

    def exp(self) -> Interval:
        return Interval(*(None if bound is None else math.exp(bound) for bound in self))


def mean_interval(values: np.ndarray) -> Interval:
    """The t interval of the mean of `values`, which has a row per round and a column per frame.

    Rounds and frames both vary; the degrees of freedom are Satterthwaite's approximation.
    """
    mean = float(values.mean())
    if min(values.shape) < 2:
        return Interval(mean, None, None)
    parts = [(means.var(ddof=1) / len(means), len(means) - 1)
             for means in (values.mean(axis=1), values.mean(axis=0))]
    variance = sum(part for part, _ in parts)
    if variance == 0:
        return Interval(mean, mean, mean)
    degrees_of_freedom = variance ** 2 / sum(part ** 2 / dof for part, dof in parts)
    half_width = float(t.ppf((1 + CONFIDENCE) / 2, degrees_of_freedom) * math.sqrt(variance))
    return Interval(mean, mean - half_width, mean + half_width)


def _ranks(shares: Sequence[float], count: int) -> np.ndarray:
    return np.floor((count - 1) * np.asarray(shares) + 0.5).astype(int)


def percentile_intervals(values: np.ndarray, blocks: np.ndarray, shares: Sequence[float]
                         ) -> list[Interval]:
    """Percentiles of `values` with block bootstrap intervals; `blocks` has the block of each."""
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    percentiles = ordered[_ranks(shares, len(values))]
    names, blocks = np.unique(blocks, return_inverse=True)
    if len(names) < 2:
        return [Interval(float(value), None, None) for value in percentiles]
    ordered_blocks = blocks[order]
    # How often each resample contains each block.
    drawn = np.random.default_rng(_BOOTSTRAP_SEED).multinomial(
        len(names), np.full(len(names), 1 / len(names)), size=_BOOTSTRAP_RESAMPLES)
    resampled = []
    for part in np.array_split(drawn, _BOOTSTRAP_RESAMPLES // _RESAMPLES_AT_ONCE):
        up_to = np.cumsum(part[:, ordered_blocks], axis=1, dtype=np.int32)
        resampled += [ordered[np.searchsorted(row, _ranks(shares, row[-1]), side="right")]
                      for row in up_to]
    tail = (1 - CONFIDENCE) / 2
    bounds = np.quantile(resampled, [tail, 1 - tail], axis=0)
    return [Interval(float(value), float(low), float(high))
            for value, low, high in zip(percentiles, *bounds)]
