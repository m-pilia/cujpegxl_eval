# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Scoring of saved bitstreams with cujpegxl's quality_benchmark.

This module uses the standard library only, so that it also works without Bazel.
"""

from __future__ import annotations

import collections
import dataclasses
import itertools
import json
import pathlib
from typing import Sequence

import benchmark_runs
import prepared_inputs
import run_configuration as rc
from programs import Programs
from run_results import RUN_DOCUMENT, RunDocument, RunRejected, read_build_stamp

# Processes that decode and load frames. Each needs up to 2 GB for an image of 21 MP.
_JOBS = 4

# quality_benchmark keeps all decoded frames of the video streams of a call in memory, which
# takes 1.5 GB for 120 frames at 2160p.
_STREAMS_PER_CALL = 3


def _colour(frames: prepared_inputs.Frames, inputs: pathlib.Path) -> rc.ColourDescription:
    return (frames.colour
            or prepared_inputs.load_frames(inputs, frames.input_name, "nv12").colour)


def _dataset_options(frames: prepared_inputs.Frames, inputs: pathlib.Path,
                     datasets: pathlib.Path) -> list[str]:
    """The options with which quality_benchmark reproduces `frames` from the dataset."""
    directory = datasets / frames.dataset
    if frames.sequence_frames is None:
        return [f"--data-dir={directory}", "--resolution=native"]
    [(width, height)] = {(file.width, file.height) for file in frames.files}
    return ["--yuv", *(str(directory / f"{sequence}.yuv")
                       for sequence in prepared_inputs.video_sequences(frames)),
            "--resolution=native", f"--dims={width}x{height}",
            "--frames", *map(str, frames.sequence_frames),
            *(f"--{name}={value}" for name, value
              in dataclasses.asdict(_colour(frames, inputs)).items())]


def read_scores(directory: pathlib.Path, frames: prepared_inputs.Frames,
                documents: Sequence[RunDocument], inputs: pathlib.Path) -> list[dict]:
    """The rows of the scores in `directory`, one for every frame of the files in `documents`.

    The files were encoded from `frames`. RunRejected if these are not their scores.
    """
    encoded_with = {document.cujpegxl_commit for document in documents}
    rows = []
    for path in sorted(directory.glob("scores_*.json")):
        scores = json.loads(path.read_text())
        metadata = scores["metadata"]
        commit = read_build_stamp(metadata)["STABLE_CUJPEGXL_COMMIT"]
        if encoded_with != {commit}:
            raise RunRejected(f"quality_benchmark is from the commit {commit} of cujpegxl, the "
                              f"files are from {', '.join(sorted(encoded_with))}")
        if frames.sequence_frames is not None:
            colour = dataclasses.asdict(_colour(frames, inputs))
            if not colour.items() <= metadata["dataset"]["sequence"].items():
                raise RunRejected("the files were scored with another colour description")
        rows += scores["rows"]
    expected: collections.Counter[str] = collections.Counter()
    for document in documents:
        for row in document.rows:
            expected[row["sha256"]] += row.get("frames", 1)
    if collections.Counter(row["sha256"] for row in rows) != expected:
        raise RunRejected("there is not one score for each frame of each file")
    return rows


def score(programs: Programs, directory: pathlib.Path, runs: Sequence[benchmark_runs.Run],
          documents: Sequence[RunDocument], inputs: pathlib.Path, datasets: pathlib.Path,
          work: pathlib.Path, inherited_file: int) -> None:
    """Write the scores of all files of `runs`, each in `directory`/NAME, into `work`.

    The runs are of the same frames, apart from their format, and `documents` are theirs.
    RunRejected if a score is missing.
    """
    runs_per_call = _STREAMS_PER_CALL if runs[0].frames_per_bitstream > 1 else len(runs)
    log = work / "quality_benchmark.log"
    for number, batch in enumerate(itertools.batched(runs, runs_per_call), 1):
        # Relative paths, as the length of a command line is limited.
        status = programs.run(
            "quality_benchmark",
            [*_dataset_options(runs[0].frames, inputs, datasets),
             "--encoded", *(pathlib.Path(run.name, RUN_DOCUMENT) for run in batch),
             f"--jobs={_JOBS}", f"--output={work / f'scores_{number}.json'}"],
            directory, log, inherited_file, environment={})
        if status != 0:
            raise RunRejected(f"quality_benchmark ended with status {status}, see {log.name}")
    read_scores(work, runs[0].frames, documents, inputs)
    log.unlink()
