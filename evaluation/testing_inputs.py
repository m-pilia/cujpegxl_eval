# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Small inputs in the layout of prepare_inputs.py."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
from typing import Mapping, Sequence

import prepared_inputs
import run_configuration as rc

# Two images of one size and one of another.
IMAGE_SIZES = {"a": (6, 4), "b": (8, 2), "c": (6, 4)}
VIDEO_FRAMES = ("x_f0", "y_f0", "z_f0")
SEQUENCES = ("x", "y")
SEQUENCE_FRAMES = 3


def _write_input(directory: pathlib.Path, dataset: str, sizes: Mapping[str, tuple[int, int]],
                 colour: rc.ColourDescription, formats: Sequence[str],
                 sequence_frames: tuple[int, int] | None = None) -> None:
    directory.mkdir(parents=True)
    rows = []
    for stem, (width, height) in sizes.items():
        for frame_format in formats:
            path = directory / f"{stem}.{frame_format}"
            path.write_text(path.name)
            rows.append({"file": path.name, "format": frame_format, "width": width,
                         "height": height, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         **(dataclasses.asdict(colour) if frame_format == "nv12" else {})})
    (directory / prepared_inputs.MANIFEST).write_text(json.dumps(
        {"metadata": {"settings": {"dataset": dataset, "frames": sequence_frames}},
         "rows": rows}))


def write_inputs(inputs: pathlib.Path) -> None:
    """Write all inputs; the files are placeholders without the size of a frame."""
    for name in ("clic", "jpeg_ai"):
        _write_input(inputs / name, name, IMAGE_SIZES, rc.STILL_IMAGE_COLOUR,
                     ("nv12", "rgb", "original-rgb"))
    for resolution, size in (("2160p", (3840, 2160)), ("1080p", (1920, 1080))):
        _write_input(inputs / f"uvg_f_{resolution}", "uvg", dict.fromkeys(VIDEO_FRAMES, size),
                     rc.VIDEO_COLOUR, ("nv12", "rgb"), (0, 1))
        _write_input(inputs / f"uvg_v_{resolution}", "uvg",
                     {f"{sequence}_f{index}": size for sequence in SEQUENCES
                      for index in range(SEQUENCE_FRAMES)},
                     rc.VIDEO_COLOUR, ("nv12",), (0, SEQUENCE_FRAMES))
        _write_input(inputs / f"uvg_r_{resolution}", "uvg",
                     {f"{sequence}_f{index}": size for sequence in SEQUENCES
                      for index in range(2)}, rc.VIDEO_COLOUR, ("nv12",), (0, 2))
        _write_input(inputs / f"noise_{resolution}", "noise", {"noise_0": size},
                     rc.STILL_IMAGE_COLOUR, ("nv12",))
