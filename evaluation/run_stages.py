# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Run stages of the experiments on the GTX 1080 Ti or the RTX 5060, whichever this machine has.

experiment_stages.py describes the stages of each machine. A complete result is a directory in
RESULTS/STAGE that holds

  RUN    the run document run.json, and
           the bitstreams, for the stages that save files;
           nvidia_smi.csv and conditions.json, for the timed runs;
  CURVE  the run documents of the curve in RUN/run.json, and those of quality_benchmark in
         scores_1.json, scores_2.json..., for the stages whose files are not kept.

It appears there only when it is complete, and is then never repeated: to continue after an
interruption, start the same stages again. A run that failed is kept in RESULTS/rejected with
the reason, and ends the program. A timed run during which other programs used the machine is
kept there too, and repeated. Exit status 3 means that the disk is too full.

The results of a directory all come from the same programs, the same machine in the same state,
and the same inputs and settings; the program refuses to add others. It changes no setting of
the machine. It uses the standard library only, so that it also works without Bazel.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import datetime
import functools
import json
import os
import pathlib
import shutil
import sys
import threading
from typing import Callable, Iterator, Sequence

import benchmark_runs
import experiment_stages
import run_configuration as rc
import run_results
import scoring
import timing_conditions
from experiment_stages import Kind, Stage
from programs import ProgramError, Programs
from run_results import ResultsError, RunDisturbed, RunDocument, RunRejected

_STATUS_DISK_FULL = 3
_RESERVED_BYTES = 5 * 1024**3

# The load that a run caused itself can still be reported for a moment after it.
_IDLE_AFTER_RUN_SECONDS = 10
_ATTEMPTS = 3

# libjxl at effort 8 and 9 keeps few threads busy, and needs about 290 bytes per pixel.
_CPU_ENCODERS = 4
_CPU_ENCODER_PIXELS = 40_000_000

# quality_benchmark waits for the CPU half of the time.
_CURVES_SCORED_AT_ONCE = 2


class DiskFull(Exception):
    pass


def _curves(runs: Sequence[benchmark_runs.Run]) -> dict[str, list[benchmark_runs.Run]]:
    by_curve: dict[str, list[benchmark_runs.Run]] = {}
    for run in runs:
        by_curve.setdefault(run.curve, []).append(run)
    return by_curve


def _log(message: str) -> None:
    print(f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ} {message}",
          flush=True)


class _Budget:
    """An amount that the threads of this program share."""

    def __init__(self, amount: int) -> None:
        self._free = amount
        self._changed = threading.Condition()

    @contextlib.contextmanager
    def reserve(self, amount: int) -> Iterator[None]:
        with self._changed:
            self._changed.wait_for(lambda: self._free >= amount)
            self._free -= amount
        try:
            yield
        finally:
            with self._changed:
                self._free += amount
                self._changed.notify_all()


def _run_in_threads(tasks_by_thread_count: Sequence[tuple[int, Sequence[Callable[[], None]]]]
                    ) -> None:
    """Run all tasks, each group in its own number of threads.

    Once a task fails, no others are started, and its error is raised.
    """
    has_failed = threading.Event()

    def run(task: Callable[[], None]) -> None:
        if has_failed.is_set():
            return
        try:
            task()
        except BaseException:
            has_failed.set()
            raise

    with contextlib.ExitStack() as executors:
        futures = []
        for thread_count, tasks in tasks_by_thread_count:
            executor = executors.enter_context(
                concurrent.futures.ThreadPoolExecutor(thread_count))
            futures += [executor.submit(run, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            future.result()


@dataclasses.dataclass(frozen=True)
class StageRunner:
    machine: str
    inputs: pathlib.Path
    datasets: pathlib.Path | None
    programs: Programs
    results: run_results.ResultsDirectory
    proc_stat: pathlib.Path = pathlib.Path("/proc/stat")
    # Before a run, whoever uses the machine may finish.
    idle_timeout_seconds: float = 15 * 60

    def check(self, name: str, stage: Stage) -> None:
        """ResultsError unless all present results of the stage are among its runs."""
        for program in sorted({run.program for run in stage.runs}
                              | ({"quality_benchmark"} if stage.kind is Kind.SCORING else set())):
            self.results.require_same(f"program_{program}", self.programs.checksum(program))
        expected = (_curves(stage.runs) if stage.kind is Kind.SCORING
                    else {run.name: [run] for run in stage.runs})
        for result in (self.results.path / name).glob("*"):
            if result.name not in expected:
                raise ResultsError(f"{result} is not part of the stage as it is now")
            runs = expected[result.name]
            try:
                if stage.kind is Kind.SCORING:
                    documents = [run_results.read_run(result / run.name, run, stage, self.machine)
                                 for run in runs]
                    scoring.read_scores(result, runs[0].frames, documents, self.inputs)
                else:
                    run_results.read_run(result, runs[0], stage, self.machine)
                if stage.kind is Kind.TIMED:
                    timing_conditions.check_gpu_log(result / timing_conditions.GPU_LOG,
                                                    self._gpu_log_columns(runs[0]))
            except RunRejected as error:
                raise ResultsError(f"{result} is not a result of the stage as it is now: {error}"
                                   ) from error

    def _gpu_log_columns(self, run: benchmark_runs.Run) -> tuple[str, ...]:
        return rc.nvidia_smi_columns(run.encoder.codec, self.machine)

    def _encode(self, run: benchmark_runs.Run, stage: Stage, work: pathlib.Path) -> RunDocument:
        log = work / "program.log"
        arguments = [*run.options, *(file.path for file in run.files),
                     f"--output={work / run_results.RUN_DOCUMENT}"]
        if stage.kind is not Kind.TIMED:
            arguments.append(f"--save-dir={work}")
        status = self.programs.run(run.program, arguments, self.inputs, log,
                                   self.results.lock_file(), run.encoder.environment)
        if status != 0:
            raise RunRejected(f"the program ended with status {status}, see {log.name}")
        run_results.record_environment(work, run)
        document = run_results.read_run(work, run, stage, self.machine)
        self.results.require_same("origin", {"host": document.host,
                                             "build_stamp": document.build_stamp})
        # The run document has the same content.
        log.unlink()
        return document

    def _require_idle_machine(self) -> None:
        clock = timing_conditions.ClockRate()
        if not timing_conditions.wait_until_idle(self.idle_timeout_seconds, self.proc_stat):
            raise ResultsError("another program uses the CPU or the GPU")
        if clock.describe_error():
            raise ResultsError(clock.describe_error())

    def _time(self, run: benchmark_runs.Run, stage: Stage, result: str) -> None:
        state = timing_conditions.machine_state()
        self.results.require_same("machine_state", state)
        # Written data must not reach the disk only during the run.
        os.sync()
        with self.results.new(result) as work:
            clock = timing_conditions.ClockRate()
            others = timing_conditions.OtherPrograms(self.proc_stat)
            with timing_conditions.GpuLog(work / timing_conditions.GPU_LOG,
                                          self._gpu_log_columns(run)):
                self._encode(run, stage, work)
            cpu_share = others.cpu_share()
            (work / "conditions.json").write_text(json.dumps(
                {"other_programs_cpu_share": cpu_share, "clock_rate_error": clock.error()}) + "\n")
            if cpu_share > rc.MAX_OTHER_PROGRAMS_CPU_SHARE:
                raise RunDisturbed(f"other programs used {cpu_share:.1%} of the CPU time")
            if clock.describe_error():
                raise RunDisturbed(clock.describe_error())
            state_after = timing_conditions.machine_state()
            if state_after != state:
                raise RunDisturbed(f"the state of the machine changed from {state} "
                                   f"to {state_after}")
            if not timing_conditions.wait_until_idle(_IDLE_AFTER_RUN_SECONDS, self.proc_stat):
                raise RunDisturbed("another program uses the CPU or the GPU after the run")

    def _time_all(self, stage: Stage, missing: dict[str, benchmark_runs.Run]) -> None:
        # Between two runs, the check after the first one also holds for the second.
        self._require_idle_machine()
        for index, (result, run) in enumerate(missing.items(), 1):
            for attempt in range(1, _ATTEMPTS + 1):
                _log(f"{result}, {index}/{len(missing)} missing runs, attempt {attempt}")
                try:
                    self._time(run, stage, result)
                    break
                except RunDisturbed as error:
                    if attempt == _ATTEMPTS:
                        raise
                    _log(f"disturbed: {error}")
                    self._require_idle_machine()

    def _require_space(self, runs: Sequence[benchmark_runs.Run]) -> None:
        # A bitstream is smaller than its uncompressed frame.
        needed = _RESERVED_BYTES + sum((self.inputs / file.path).stat().st_size
                                       for run in runs for file in run.files)
        available = shutil.disk_usage(self.results.path).free
        if available < needed:
            raise DiskFull(f"the disk is too full: {available} bytes free, {needed} needed")

    def _save_all(self, stage: Stage, missing: dict[str, benchmark_runs.Run]) -> None:
        """Encode on the GPU and on the CPU at the same time, on the GPU one run at a time."""
        pixels = _Budget(_CPU_ENCODER_PIXELS)

        def save(result: str, run: benchmark_runs.Run) -> None:
            _log(result)
            self._require_space([run])
            with self.results.new(result, run.name) as work:
                self._encode(run, stage, work)

        def save_on_cpu(result: str, run: benchmark_runs.Run) -> None:
            with pixels.reserve(run.files[0].width * run.files[0].height):
                save(result, run)

        def is_on_cpu(run: benchmark_runs.Run) -> bool:
            return run.encoder.codec == "libjxl"

        _run_in_threads([
            (1, [functools.partial(save, result, run)
                 for result, run in missing.items() if not is_on_cpu(run)]),
            (_CPU_ENCODERS, [functools.partial(save_on_cpu, result, run)
                             for result, run in missing.items() if is_on_cpu(run)])])

    def _score_all(self, stage: Stage, missing: dict[str, list[benchmark_runs.Run]]) -> None:
        """Encode one curve while the files of others are scored."""
        encoding = threading.Lock()

        def process(result: str, runs: list[benchmark_runs.Run]) -> None:
            with self.results.new(result, result) as work:
                with encoding:
                    _log(result)
                    self._require_space(runs)
                    documents = []
                    for run in runs:
                        (work / run.name).mkdir()
                        documents.append(self._encode(run, stage, work / run.name))
                scoring.score(self.programs, work, runs, documents, self.inputs, self.datasets,
                              work, self.results.lock_file())
                for run, document in zip(runs, documents, strict=True):
                    for row in document.rows:
                        (work / run.name / row["file"]).unlink()

        _run_in_threads([(1 + _CURVES_SCORED_AT_ONCE, [functools.partial(process, result, runs)
                                                       for result, runs in missing.items()])])

    def run(self, name: str, stage: Stage) -> None:
        def is_missing(result: str) -> bool:
            return not (self.results.path / result).exists()

        missing = {f"{name}/{run.name}": run for run in stage.runs
                   if is_missing(f"{name}/{run.name}")}
        if stage.kind is Kind.TIMED:
            if missing:
                with timing_conditions.only_timed_runs():
                    self._time_all(stage, missing)
        else:
            timing_conditions.require_no_timed_runs()
            if stage.kind is Kind.SAVING:
                self._save_all(stage, missing)
            else:
                self._score_all(stage, {
                    f"{name}/{curve}": runs for curve, runs in _curves(stage.runs).items()
                    if is_missing(f"{name}/{curve}")})
        _log(f"{name} is complete")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=pathlib.Path, required=True,
                        help="Directory written by prepare_inputs.py.")
    parser.add_argument("--datasets-root", type=pathlib.Path, default=None,
                        help="Directory written by fetch_datasets.py, for the stages that are "
                        "scored.")
    parser.add_argument("--tools", type=pathlib.Path, required=True,
                        help="cujpegxl's directory of built programs, tools.")
    parser.add_argument("--results", type=pathlib.Path, required=True,
                        help="Directory of the results (created if missing).")
    parser.add_argument("stages", nargs="+", metavar="STAGE")
    args = parser.parse_args(argv)
    try:
        machine = timing_conditions.machine()
        known = experiment_stages.stages(machine, args.inputs)
        unknown = [name for name in args.stages if name not in known]
        if unknown:
            parser.error(f"{machine} has no stages {', '.join(unknown)}; it has "
                         f"{', '.join(known)}")
        selected = {name: known[name]() for name in args.stages}
        if args.datasets_root is None and any(stage.kind is Kind.SCORING
                                              for stage in selected.values()):
            parser.error("the stages that are scored need --datasets-root")
        _log(f"process group {os.getpgrp()} runs {', '.join(selected)}")
        with run_results.ResultsDirectory(args.results) as results:
            runner = StageRunner(machine, args.inputs.resolve(),
                                 args.datasets_root and args.datasets_root.resolve(),
                                 Programs(args.tools), results)
            for name, stage in selected.items():
                runner.check(name, stage)
            for name, stage in selected.items():
                runner.run(name, stage)
    except DiskFull as error:
        _log(f"error: {error}")
        return _STATUS_DISK_FULL
    except (OSError, ValueError, ProgramError, ResultsError, RunRejected) as error:
        _log(f"error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
