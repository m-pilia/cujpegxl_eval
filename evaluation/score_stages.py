# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Score the bitstreams that stages of any machine saved.

RESULTS is the directory that run_stages.py or, on the Orin, run_orin_stages.sh wrote on that
machine, or a copy of it with the selected stages. Every stage must be complete, and every run
document is checked against the settings and the inputs. The scores are the run document of
quality_benchmark in SCORES/STAGE/scores_1.json. A stage appears there only when it is
complete, and is then never repeated. The program uses the standard library only, so that it
also works without Bazel.
"""

from __future__ import annotations

import argparse
import datetime
import pathlib
import sys

import experiment_stages
import run_configuration as rc
import run_results
import scoring
import timing_conditions
from experiment_stages import Kind
from programs import ProgramError, Programs
from run_results import ResultsError, RunRejected


def score_stage(name: str, stage: experiment_stages.Stage, machine: str, results: pathlib.Path,
                inputs: pathlib.Path, datasets: pathlib.Path, programs: Programs,
                scores: run_results.ResultsDirectory) -> None:
    documents = list(run_results.read_stage(results, name, stage, machine).values())
    scores.require_same("origin", sorted({document.host for document in documents}))
    if (scores.path / name).exists():
        try:
            scoring.read_scores(scores.path / name, stage.runs[0].frames, documents, inputs)
        except RunRejected as error:
            raise ResultsError(f"{scores.path / name} has not the scores of these results: "
                               f"{error}") from error
        return
    print(f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ} {name}, "
          f"{len(documents)} runs", flush=True)
    with scores.new(name) as work:
        scoring.score(programs, results / name, stage.runs, documents, inputs, datasets, work,
                      scores.lock_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", choices=list(rc.GPU_NAMES), required=True,
                        help="The machine that encoded the files.")
    parser.add_argument("--results", type=pathlib.Path, required=True)
    parser.add_argument("--inputs", type=pathlib.Path, required=True,
                        help="Directory written by prepare_inputs.py; only the manifests are "
                        "read.")
    parser.add_argument("--datasets-root", type=pathlib.Path, required=True,
                        help="Directory written by fetch_datasets.py.")
    parser.add_argument("--tools", type=pathlib.Path, required=True,
                        help="cujpegxl's directory of built programs, tools.")
    parser.add_argument("--scores", type=pathlib.Path, required=True,
                        help="Directory of the scores of this machine's files (created if "
                        "missing).")
    parser.add_argument("stages", nargs="+", metavar="STAGE")
    args = parser.parse_args(argv)
    known = experiment_stages.stages(args.machine, args.inputs)
    unknown = [name for name in args.stages if name not in known]
    if unknown:
        parser.error(f"{args.machine} has no stages {', '.join(unknown)}")
    try:
        programs = Programs(args.tools)
        stages = {name: known[name]() for name in args.stages}
        unscored = [name for name, stage in stages.items() if stage.kind is not Kind.SAVING]
        if unscored:
            parser.error(f"{', '.join(unscored)}: no saved files")
        timing_conditions.require_no_timed_runs()
        with run_results.ResultsDirectory(args.scores) as scores:
            scores.require_same("program", programs.checksum("quality_benchmark"))
            for name, stage in stages.items():
                score_stage(name, stage, args.machine, args.results.resolve(),
                            args.inputs.resolve(), args.datasets_root.resolve(), programs, scores)
    except (OSError, ValueError, ProgramError, ResultsError, RunRejected) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
