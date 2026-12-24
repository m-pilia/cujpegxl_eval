# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The results and scores of all machines, checked for completeness and consistency."""

from __future__ import annotations

import collections
import dataclasses
import pathlib
from typing import Iterable, Mapping, Sequence

import experiment_stages
import rd_curves
import run_configuration as rc
import run_results
import scoring
from benchmark_runs import Run
from compare_machines import Machine
from experiment_stages import Kind
from run_results import ResultsError, RunDocument

ROUNDS = tuple(experiment_stages.round_name(index + 1) for index in range(rc.ROUNDS))

# The stages of each machine that an experiment needs.
EXPERIMENTS: Mapping[str, Mapping[str, tuple[str, ...]]] = {
    "still_images": {rc.RTX_5060: ("clic", "jpeg_ai", "clic_rgb")},
    "videos": {rc.RTX_5060: ("uvg_v",)},
    "speed": {
        rc.GTX_1080_TI: ("uvg_f", *ROUNDS),
        rc.RTX_5060: ("clic", "jpeg_ai", "uvg_f", *ROUNDS),
        rc.ORIN: ("clic", "jpeg_ai", "uvg_f", "comparison", *ROUNDS),
    },
    "real_time": {rc.ORIN: tuple(map(experiment_stages.real_time_name, rc.REAL_TIME_TARGETS))},
    "ablation": {rc.ORIN: ("clic", *(f"ablation_{variant}" for variant in rc.ABLATION_VARIANTS))},
}

# By the name of the curve.
RecordsByCurve = dict[str, list[rd_curves.Record]]


@dataclasses.dataclass(frozen=True)
class TimedDocument:
    run: Run
    document: RunDocument
    directory: pathlib.Path


def _missing(machine: Machine, name: str) -> str | None:
    stage = machine.stage(name)
    if stage.kind is Kind.SCORING:
        curves = {run.curve: run for run in stage.runs}
        missing = [curve for curve in curves
                   if not any((machine.results / name / curve).glob("scores_*.json"))]
        of = len(curves)
    else:
        missing, of = run_results.missing_runs(machine.results, name, stage), len(stage.runs)
    if missing:
        return (f"{machine.name}, {name}: {len(missing)} of {of} runs are missing, the first is "
                f"{missing[0]}")
    if stage.kind is Kind.SAVING and not any((machine.scores / name).glob("scores_*.json")):
        return f"{machine.name}, {name}: the scores are missing"
    return None


class Evaluation:
    """Reads the stages of all machines. ResultsError if they are not from one evaluation."""

    def __init__(self, machines: Mapping[str, Machine]) -> None:
        self.machines = machines
        self._commit: str | None = None
        self._hosts: dict[str, str] = {}

    def require_complete(self, experiments: Iterable[str]) -> None:
        needed = {(machine, stage): None for experiment in experiments
                  for machine, stages in EXPERIMENTS[experiment].items() for stage in stages}
        without_results = {machine for machine, _ in needed if machine not in self.machines}
        errors = [f"{machine}: no results and scores are given"
                  for machine in sorted(without_results)]
        errors += [error for machine, stage in needed if machine not in without_results
                   and (error := _missing(self.machines[machine], stage))]
        if errors:
            raise ResultsError("the results are incomplete:\n" + "\n".join(errors))

    def _require_one_evaluation(self, machine: str, stage: str,
                                documents: Iterable[RunDocument]) -> None:
        for document in documents:
            self._commit = self._commit or document.cujpegxl_commit
            if document.cujpegxl_commit != self._commit:
                raise ResultsError(f"{machine}, {stage}: a run is from the commit "
                                   f"{document.cujpegxl_commit} of cujpegxl, others are from "
                                   f"{self._commit}")
            host = self._hosts.setdefault(machine, document.host)
            if document.host != host:
                raise ResultsError(f"{machine}, {stage}: a run is from the computer "
                                   f"{document.host}, others are from {host}")

    def documents(self, machine_name: str, stage_name: str) -> list[TimedDocument]:
        """The timed or real-time runs of a stage."""
        machine = self.machines[machine_name]
        documents = machine.documents(stage_name)
        self._require_one_evaluation(machine_name, stage_name, documents.values())
        return [TimedDocument(run, documents[run.name], machine.results / stage_name / run.name)
                for run in machine.stage(stage_name).runs]

    def records(self, machine_name: str, stage_name: str,
                variant: str | None = None) -> RecordsByCurve:
        """The rate-distortion points of a stage."""
        machine = self.machines[machine_name]
        if error := _missing(machine, stage_name):
            raise ResultsError(error)
        stage = machine.stage(stage_name)
        if stage.kind is Kind.SCORING:
            runs_by_directory: dict[pathlib.Path, list[Run]] = collections.defaultdict(list)
            for run in stage.runs:
                runs_by_directory[machine.results / stage_name / run.curve].append(run)
        else:
            runs_by_directory = {machine.scores / stage_name: stage.runs}
        paths: list[pathlib.Path] = []
        for directory, runs in runs_by_directory.items():
            results = (directory if stage.kind is Kind.SCORING
                       else machine.results / stage_name)
            documents = [run_results.read_run(results / run.name, run, stage, machine_name)
                         for run in runs]
            self._require_one_evaluation(machine_name, stage_name, documents)
            scoring.read_scores(directory, runs[0].frames, documents, machine.inputs)
            paths += sorted(directory.glob("scores_*.json"))
        curves: RecordsByCurve = {}
        for record in rd_curves.load_records((variant, path) for path in paths):
            curves.setdefault(record.curve.name(), []).append(record)
        return curves


def without_units(curves: RecordsByCurve, excluded: Sequence[str]) -> RecordsByCurve:
    return {name: [record for record in records if record.unit not in excluded]
            for name, records in curves.items()}
