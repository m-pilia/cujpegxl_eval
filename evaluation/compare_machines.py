# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Compare the files that the same encoders write on a machine and on the RTX 5060.

The compression of some codecs is measured on the files of the RTX 5060 only. This holds for
another machine if they write practically the same files there. For each of them, the program
compares the sizes of the timed encodes at 2160p with those of the RTX 5060's files at each
effort and, on the Orin, the SSIMULACRA2 of the files of the stage "comparison". On the Orin,
it also compares cujpegxl's files of the still images; that has no limit, as each machine's own
files are used.

OUTPUT holds the differences, and in "stages" the stages in which the machine must encode the
timed frames itself, because a mean absolute difference exceeds its limit in
run_configuration.py. A size counts for its effort, SSIMULACRA2 for all efforts of its codec.
The differences of the sizes are relative. The program uses the standard library only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import statistics
import sys
from typing import Iterable

import benchmark_runs
import experiment_stages
import run_configuration as rc
import run_results
import scoring
from run_results import ResultsError, RunRejected

_TIMED_FRAMES_STAGE = "uvg_f"
_STILL_IMAGES_STAGES = ("clic", "jpeg_ai")


def _summary(differences: Iterable[float]) -> dict:
    magnitudes = [abs(difference) for difference in differences]
    return {"count": len(magnitudes), "mean_absolute": statistics.fmean(magnitudes),
            "largest_absolute": max(magnitudes)}


@dataclasses.dataclass(frozen=True)
class _File:
    size: int
    ssimulacra2: float


@dataclasses.dataclass(frozen=True)
class _Machine:
    name: str
    inputs: pathlib.Path
    results: pathlib.Path
    # Written by score_stages.py.
    scores: pathlib.Path | None

    def stage(self, name: str) -> experiment_stages.Stage:
        return experiment_stages.stages(self.name, self.inputs)[name]()

    def documents(self, stage_name: str) -> dict[str, run_results.RunDocument]:
        return run_results.read_stage(self.results, stage_name, self.stage(stage_name), self.name)

    def scored_files(self, stage_name: str) -> dict[str, list[_File]]:
        """The files of each run of a stage, by the name of the run."""
        directory = self.scores / stage_name
        if not directory.exists():
            raise ResultsError(f"{directory} is missing: score the stage first")
        documents = self.documents(stage_name)
        scores = {row["sha256"]: row["ssimulacra2"] for row in scoring.read_scores(
            directory, self.stage(stage_name).runs[0].frames, list(documents.values()),
            self.inputs)}
        return {name: [_File(row["bytes"], scores[row["sha256"]]) for row in document.rows]
                for name, document in documents.items()}


def _require_same_commit(documents: Iterable[run_results.RunDocument]) -> None:
    commits = sorted({document.cujpegxl_commit for document in documents})
    if len(commits) != 1:
        raise ResultsError(f"the files are from several commits of cujpegxl: {', '.join(commits)}")


def _compare_timed_sizes(machine: _Machine, reference: _Machine) -> list[dict]:
    reference_documents = reference.documents(_TIMED_FRAMES_STAGE)

    def file_setting(run: benchmark_runs.Run) -> tuple:
        return run.encoder.codec, *run.encoder.settings.items(), run.rate_setting

    reference_runs = {file_setting(run): run.name
                      for run in reference.stage(_TIMED_FRAMES_STAGE).runs}
    # A file is encoded again in every round, and with every heap: equal ones count once.
    differences: dict[tuple[str, int], set[tuple[float, int, float]]] = {}
    for index in range(rc.ROUNDS):
        name = experiment_stages.round_name(index + 1)
        documents = machine.documents(name)
        _require_same_commit([*documents.values(), *reference_documents.values()])
        for run in machine.stage(name).runs:
            if (run.encoder.codec in rc.CODECS_WITH_FILES_OF_RTX_5060[machine.name]
                    and run.frames.input_name == experiment_stages.TIMED_FRAMES):
                files = reference_documents[reference_runs[file_setting(run)]].rows
                [row] = documents[run.name].rows
                differences.setdefault((run.encoder.codec, run.encoder.settings["effort"]),
                                       set()).update(
                    (run.rate_setting, encode["input"],
                     encode["bytes"] / files[encode["input"]]["bytes"] - 1)
                    for encode in row["encodes"])
    return [{"codec": codec, "effort": effort,
             **_summary(difference for _, _, difference in files_of_effort)}
            for (codec, effort), files_of_effort in sorted(differences.items())]


def _compare_ssimulacra2(machine: _Machine, reference: _Machine) -> list[dict]:
    files = machine.scored_files("comparison")
    reference_files = reference.scored_files(_TIMED_FRAMES_STAGE)
    return [{"codec": run.encoder.codec, "effort": run.encoder.settings["effort"],
             **_summary(file.ssimulacra2 - other.ssimulacra2 for file, other
                        in zip(files[run.name], reference_files[run.name], strict=True))}
            for run in machine.stage("comparison").runs]


def _compare_cujpegxl(machine: _Machine, reference: _Machine, stage_name: str) -> dict:
    files = machine.scored_files(stage_name)
    reference_files = reference.scored_files(stage_name)
    pairs = [pair for name in files
             for pair in zip(files[name], reference_files[name], strict=True)]
    return {"input": stage_name,
            "file_size": _summary(file.size / other.size - 1 for file, other in pairs),
            "ssimulacra2": _summary(file.ssimulacra2 - other.ssimulacra2
                                    for file, other in pairs)}


def compare(machine: _Machine, reference: _Machine) -> dict:
    sizes = _compare_timed_sizes(machine, reference)
    ssimulacra2 = _compare_ssimulacra2(machine, reference) if machine.name == rc.ORIN else []
    different_codecs = {row["codec"] for row in ssimulacra2
                        if row["mean_absolute"] > rc.MAX_SSIMULACRA2_DIFFERENCE}
    return {
        "machine": machine.name,
        "file_size": sizes,
        "ssimulacra2": ssimulacra2,
        "cujpegxl": [_compare_cujpegxl(machine, reference, stage_name)
                     for stage_name in _STILL_IMAGES_STAGES] if machine.name == rc.ORIN else [],
        "stages": [experiment_stages.effort_stage_name(row["codec"], row["effort"])
                   for row in sizes if row["codec"] in different_codecs
                   or row["mean_absolute"] > rc.MAX_FILE_SIZE_DIFFERENCE],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", choices=list(rc.CODECS_WITH_FILES_OF_RTX_5060),
                        required=True, help="The machine to compare with the RTX 5060.")
    parser.add_argument("--inputs", type=pathlib.Path, required=True,
                        help="Directory written by prepare_inputs.py; only the manifests are "
                        "read.")
    for name, owner in (("", "the machine"), ("rtx5060-", "the RTX 5060")):
        parser.add_argument(f"--{name}results", type=pathlib.Path, required=True,
                            help=f"The results of {owner}; the bitstreams are not read.")
        parser.add_argument(f"--{name}scores", type=pathlib.Path,
                            help=f"The scores of the results of {owner}, by score_stages.py; "
                            "needed for the Orin.")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)
    if args.machine == rc.ORIN and not (args.scores and args.rtx5060_scores):
        parser.error("the comparison of the Orin needs --scores and --rtx5060-scores")
    try:
        differences = compare(
            _Machine(args.machine, args.inputs, args.results, args.scores),
            _Machine(rc.RTX_5060, args.inputs, args.rtx5060_results, args.rtx5060_scores))
    except (OSError, ValueError, ResultsError, RunRejected) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    args.output.write_text(json.dumps(differences, indent=2) + "\n")
    print("stages to encode on this machine: " + (", ".join(differences["stages"]) or "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
