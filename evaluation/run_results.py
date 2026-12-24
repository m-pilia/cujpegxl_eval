# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The results of runs on disk: which are valid, and how they become complete.

A complete result is a directory that appears under its name only once all its files are
written, checked and flushed to the disk. The machines of the evaluation all use this layout,
RESULTS/STAGE/RUN with a run document.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import fcntl
import json
import os
import pathlib
import shutil
import threading
from typing import Iterator

import benchmark_runs
import experiment_stages
import run_configuration as rc

RUN_DOCUMENT = "run.json"

_LOCATION_OPTIONS = ("--output=", "--save-dir=")


class ResultsError(Exception):
    """The results cannot be used or continued."""


class RunRejected(Exception):
    """A run that must not count as a result."""


class RunDisturbed(RunRejected):
    """The measurement conditions of a run were violated, so it may be repeated."""


@dataclasses.dataclass(frozen=True)
class RunDocument:
    host: str
    build_stamp: dict[str, str]
    # One per bitstream of a saving run; a single one of a timed or real-time run.
    rows: list[dict]

    @property
    def cujpegxl_commit(self) -> str:
        return self.build_stamp["STABLE_CUJPEGXL_COMMIT"]


def read_build_stamp(metadata: dict) -> dict[str, str]:
    """RunRejected if the program that wrote the document has none, or that of another build."""
    stamp = metadata["build"]["stamp"] or {}
    # cujpegxl's own stamp does not have it, nor does it show that the program is optimized.
    if "STABLE_CUJPEGXL_EVAL_COMMIT" not in stamp:
        raise RunRejected("the program has no build stamp of cujpegxl_eval")
    return stamp


def record_environment(directory: pathlib.Path, run: benchmark_runs.Run) -> None:
    """Add the environment variables of the program to its document, which does not show them."""
    path = directory / RUN_DOCUMENT
    document = json.loads(path.read_text())
    document["metadata"]["environment"] = dict(run.encoder.environment)
    path.write_text(json.dumps(document, indent=2) + "\n")


def read_run(directory: pathlib.Path, run: benchmark_runs.Run, stage: experiment_stages.Stage,
             machine: str) -> RunDocument:
    """The document in `directory`; RunRejected unless it is `run`, complete, on `machine`."""
    document = json.loads((directory / RUN_DOCUMENT).read_text())
    metadata = document["metadata"]
    stamp = read_build_stamp(metadata)
    build = stamp.get("STABLE_CUJPEGXL_VARIANT", experiment_stages.PRODUCTION)
    if build != stage.build:
        raise RunRejected(f"the program is a build of {build}, not of {stage.build}")
    if metadata.get("environment") != run.encoder.environment:
        raise RunRejected("the program had other environment variables")
    arguments = [argument for argument in metadata["command"][1:]
                 if not argument.startswith(_LOCATION_OPTIONS)]
    rows = document["rows"]
    options = run.options
    if stage.kind is experiment_stages.Kind.REAL_TIME:
        [row] = rows
        options = [option.replace(f"={benchmark_runs.CHOSEN_PIPELINE_DEPTH}",
                                  f"={row['pipeline_depth']}") for option in options]
    if arguments != [*options, *(file.path for file in run.files)]:
        raise RunRejected("the run document has another command")
    if ([file["sha256"] for file in metadata["dataset"]["files"]]
            != [file.sha256 for file in run.files]):
        raise RunRejected("the frames are not those of the manifest")
    # The CPU encoders have no "gpu".
    gpu = metadata.get("gpu", {}).get("name", rc.GPU_NAMES[machine])
    if gpu != rc.GPU_NAMES[machine]:
        raise RunRejected(f"the run is from a machine with the GPU {gpu}")
    if stage.kind is experiment_stages.Kind.TIMED:
        [row] = rows
        inputs = [encode["input"] for encode in row["encodes"]]
        passes, rest = divmod(len(inputs), len(run.files))
        if not passes or rest or inputs != list(range(len(run.files))) * passes:
            raise RunRejected("the timed encodes are not whole passes over the frames")
    elif (stage.kind is not experiment_stages.Kind.REAL_TIME
          and [row["input"] for row in rows]
          != list(range(0, len(run.files), run.frames_per_bitstream))):
        raise RunRejected("the run document does not list one bitstream for every frame")
    return RunDocument(metadata["host"], stamp, rows)


def missing_runs(results: pathlib.Path, name: str, stage: experiment_stages.Stage) -> list[str]:
    return [run.name for run in stage.runs
            if not (results / name / run.name / RUN_DOCUMENT).exists()]


def read_stage(results: pathlib.Path, name: str, stage: experiment_stages.Stage,
               machine: str) -> dict[str, RunDocument]:
    """The documents of all runs of a stage, by the name of the run.

    ResultsError if runs are missing, RunRejected if one is not as the stage says.
    """
    missing = missing_runs(results, name, stage)
    if missing:
        raise ResultsError(f"{results} lacks {len(missing)} of {len(stage.runs)} runs of {name}, "
                           f"the first is {missing[0]}")
    return {run.name: read_run(results / name / run.name, run, stage, machine)
            for run in stage.runs}


def _flush(*paths: pathlib.Path) -> None:
    for path in paths:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


class ResultsDirectory:
    """A directory of results that one program at a time writes to, within its context."""

    def __init__(self, path: pathlib.Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.path = path.resolve()
        self._lock = (self.path / ".lock").open("w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise ResultsError(f"another program is writing to {self.path}") from None
        self._record_lock = threading.Lock()
        self._running = self.path / "running"
        shutil.rmtree(self._running, ignore_errors=True)

    def __enter__(self) -> ResultsDirectory:
        return self

    def __exit__(self, *_: object) -> None:
        self._lock.close()

    def lock_file(self) -> int:
        """While a program that inherits it runs, no other one can write to the directory."""
        return self._lock.fileno()

    def require_same(self, name: str, value: object) -> None:
        """Keep `value` with the results; it must be the same for all of them."""
        path = self.path / f"{name}.json"
        text = json.dumps(value, indent=2, sort_keys=True) + "\n"
        with self._record_lock:
            if not path.exists():
                partial = path.with_suffix(".part")
                partial.write_text(text)
                _flush(partial)
                partial.replace(path)
                _flush(self.path)
            recorded = path.read_text()
        if recorded != text:
            raise ResultsError(f"{self.path} has results with another {name.replace('_', ' ')}:"
                               f"\n{recorded}now:\n{text}")

    @contextlib.contextmanager
    def new(self, name: str, work_name: str = "run") -> Iterator[pathlib.Path]:
        """An empty directory that becomes the result `name` at the end.

        If a RunRejected ends it, the directory is kept in "rejected" with the reason.
        """
        work = self._running / work_name
        work.mkdir(parents=True)
        try:
            yield work
        except RunRejected as error:
            (work / "reason.txt").write_text(f"{error}\n")
            now = datetime.datetime.now(datetime.timezone.utc)
            rejected = self.path / "rejected" / f"{name}.{now:%Y%m%dT%H%M%S.%fZ}"
            rejected.parent.mkdir(parents=True, exist_ok=True)
            work.rename(rejected)
            raise
        result = self.path / name
        result.parent.mkdir(parents=True, exist_ok=True)
        # After a power failure, no complete result may have empty files.
        _flush(*work.rglob("*"), work)
        work.rename(result)
        _flush(result.parent, self.path)
