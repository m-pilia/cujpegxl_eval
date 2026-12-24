# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import datetime
import pathlib
from typing import Sequence

import experiment_stages


def log(message: str) -> None:
    print(f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ} {message}",
          flush=True)


def select_stages(parser: argparse.ArgumentParser, machine: str, inputs: pathlib.Path,
                  names: Sequence[str]) -> dict[str, experiment_stages.Stage]:
    """The stages of a machine with these names; ends the program if it has no such stage."""
    known = experiment_stages.stages(machine, inputs)
    unknown = [name for name in names if name not in known]
    if unknown:
        parser.error(f"{machine} has no stages {', '.join(unknown)}; it has {', '.join(known)}")
    return {name: known[name]() for name in names}
