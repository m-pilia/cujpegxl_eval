# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import json
import pathlib
import tempfile
import unittest
from typing import Callable

import benchmark_runs
import experiment_stages
import run_configuration as rc
import score_stages
import testing_inputs
import testing_programs
import timing_conditions

SCORE = 80.0


class ResultsTest(unittest.TestCase):
    """Writes results of any machine, and scores them with a stand-in for quality_benchmark."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name).resolve()
        self.inputs = self.root / "inputs"
        self.timing = timing_conditions.Settings(lock_name=f"test_{self.root.name}")
        testing_inputs.write_inputs(self.inputs)
        testing_programs.write_tools(self.root / "tools", rc.RTX_5060)
        # By the name of a run on the compared machine; the sizes relative to those of the other.
        self.sizes: dict[str, float] = {}
        self.scores: dict[str, float] = {}
        self.commits: dict[str, str] = {}

    def _write_run(self, machine: str, stage: str, run: benchmark_runs.Run) -> None:
        directory = self.root / machine / "results" / stage / run.name
        directory.mkdir(parents=True)
        compared = machine != rc.RTX_5060
        # Another one for every setting.
        size = round(10_000 * (run.encoder.settings.get("effort", 0) + 10 * run.rate_setting)
                     * (self.sizes.get(run.name, 1) if compared else 1))
        score = self.scores.get(run.name, SCORE) if compared else SCORE
        if stage.startswith("round"):
            rows = [{"encodes": [{"input": index, "bytes": size}
                                 for index in range(len(run.files))]}]
        else:
            rows = []
            for index in range(len(run.files)):
                content = f"{score} {machine} {run.name} {index}"
                (directory / str(index)).write_text(content)
                rows.append({"input": index, "file": str(index), "bytes": size,
                             "sha256": hashlib.sha256(content.encode()).hexdigest()})
        commit = self.commits.get(run.name, testing_programs.COMMIT)
        (directory / "run.json").write_text(json.dumps({"rows": rows, "metadata": {
            "build": {"stamp": {"STABLE_CUJPEGXL_COMMIT": commit,
                                "STABLE_CUJPEGXL_EVAL_COMMIT": "cd"}},
            "environment": run.encoder.environment,
            "command": ["program", *run.options, *(file.path for file in run.files)],
            "host": machine, "gpu": {"name": rc.GPU_NAMES[machine]},
            "dataset": {"files": [{"sha256": file.sha256} for file in run.files]}}}))

    def write_results(self, machine: str, saving: tuple[str, ...] = (),
                      rounds: int = 0) -> None:
        stages = experiment_stages.stages(machine, self.inputs)
        for name in (*saving, *map(experiment_stages.round_name, range(1, rounds + 1))):
            for run in stages[name]().runs:
                self._write_run(machine, name, run)
        if saving:
            status, output = self.score(machine, *saving)
            self.assertEqual(status, 0, output)

    def score(self, machine: str, *stages: str) -> tuple[int, str]:
        return self.call(functools.partial(score_stages.main, timing=self.timing), machine,
                         f"--tools={self.root / 'tools'}", f"--datasets-root={self.root}", *stages)

    def call(self, main: Callable[[list[str]], int], machine: str,
             *arguments: str) -> tuple[int, str]:
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = main([
                f"--machine={machine}", f"--inputs={self.inputs}",
                f"--results={self.root / machine / 'results'}",
                f"--scores={self.root / machine / 'scores'}", *arguments])
        return status, output.getvalue()
