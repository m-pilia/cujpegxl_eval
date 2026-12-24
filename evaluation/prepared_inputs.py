# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Reads the manifests of the inputs that prepare_inputs.py writes.

This module uses the standard library only, so that it also works without Bazel.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import run_configuration as rc

MANIFEST = "manifest.json"


@dataclasses.dataclass(frozen=True)
class FrameFile:
    # Relative to the directory of all inputs.
    path: str
    sha256: str
    width: int
    height: int


@dataclasses.dataclass(frozen=True)
class Frames:
    input_name: str
    dataset: str
    files: tuple[FrameFile, ...]
    # None for RGB.
    colour: rc.ColourDescription | None
    # The first frame taken from each video sequence and their number; None for images.
    sequence_frames: tuple[int, int] | None


def load_frames(inputs_dir: pathlib.Path, input_name: str, frame_format: str) -> Frames:
    """The files of one format of an input, in the order in which they are used.

    The benchmark programs take one colour description per run, so all frames must have the
    same one.
    """
    manifest = inputs_dir / input_name / MANIFEST
    document = json.loads(manifest.read_text())
    rows = [row for row in document["rows"] if row["format"] == frame_format]
    if not rows:
        raise ValueError(f"{manifest} lists no {frame_format} files")
    colours = {rc.ColourDescription(row["matrix"], row["range"], row["siting"])
               if frame_format == "nv12" else None for row in rows}
    if len(colours) != 1:
        raise ValueError(f"{manifest} mixes colour descriptions, but a run takes one: "
                         f"{', '.join(sorted(map(str, colours)))}")
    settings = document["metadata"]["settings"]
    return Frames(input_name, settings["dataset"],
                  tuple(FrameFile(f"{input_name}/{row['file']}", row["sha256"], row["width"],
                                  row["height"]) for row in rows),
                  colours.pop(), settings["frames"] and tuple(settings["frames"]))


def video_sequences(frames: Frames) -> dict[str, Frames]:
    """The frames of each sequence, by its name."""
    files: dict[str, list[FrameFile]] = {}
    for file in frames.files:
        # corpus_prep names a frame <sequence>_f<index>_<resolution>.
        sequence, _, _ = pathlib.PurePath(file.path).name.rpartition("_f")
        files.setdefault(sequence, []).append(file)
    return {sequence: dataclasses.replace(frames, files=tuple(sequence_files))
            for sequence, sequence_files in files.items()}
