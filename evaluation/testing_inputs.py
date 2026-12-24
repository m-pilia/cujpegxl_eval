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


def _write_input(directory: pathlib.Path, sizes: Mapping[str, tuple[int, int]],
                 colour: rc.ColourDescription, formats: Sequence[str]) -> None:
    directory.mkdir(parents=True)
    rows = []
    for stem, (width, height) in sizes.items():
        for frame_format in formats:
            path = directory / f"{stem}.{frame_format}"
            path.write_text(path.name)
            rows.append({"file": path.name, "format": frame_format, "width": width,
                         "height": height, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         **(dataclasses.asdict(colour) if frame_format == "nv12" else {})})
    (directory / prepared_inputs.MANIFEST).write_text(json.dumps({"rows": rows}))


def write_inputs(inputs: pathlib.Path) -> None:
    """Write clic, jpeg_ai and uvg_f; the files are placeholders without the size of a frame."""
    for name in ("clic", "jpeg_ai"):
        _write_input(inputs / name, IMAGE_SIZES, rc.STILL_IMAGE_COLOUR, ("nv12",))
    for resolution, size in (("2160p", (3840, 2160)), ("1080p", (1920, 1080))):
        _write_input(inputs / f"uvg_f_{resolution}", dict.fromkeys(VIDEO_FRAMES, size),
                     rc.VIDEO_COLOUR, ("nv12", "rgb"))
