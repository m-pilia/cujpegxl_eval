# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Write the raw input frames of the experiments from the datasets of fetch_datasets.py.

Each input is a directory of frame files, written by cujpegxl's corpus_prep, with a run
document manifest.json. Its rows list the files in the order in which they are used, with
size, format, sha256 and, for 4:2:0 frames, the colour description. The range of a sequence
is the one that fetch_datasets.py found.

  clic                       4:2:0, RGB from the 4:2:0 signal, and original RGB
  jpeg_ai                    4:2:0, and RGB from the 4:2:0 signal
  uvg_f_2160p, uvg_f_1080p   the timed frame of each sequence: 4:2:0, and RGB from it
  uvg_v_2160p, uvg_v_1080p   the first frames of each sequence: 4:2:0
  uvg_r_2160p, uvg_r_1080p   the frames replayed in real time, sequence by sequence: 4:2:0
  noise_2160p, noise_1080p   uniform RGB noise, generated at this resolution: 4:2:0

An input that is present and complete is kept.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import pathlib
import subprocess
import sys
import tempfile

import fetch_datasets
import numpy as np
import prepared_inputs
import run_configuration as rc
import run_document
from PIL import Image
from python.runfiles import runfiles


@dataclasses.dataclass(frozen=True)
class Input:
    name: str
    dataset: str
    resolution: str
    formats: tuple[str, ...]
    # First frame and number of frames of each sequence; None for images.
    frames: tuple[int, int] | None = None


_TIMED_FRAME = (rc.TIMED_VIDEO_FRAME, 1)
INPUTS = (
    Input("clic", "clic", "native", ("nv12", "rgb", "original-rgb")),
    Input("jpeg_ai", "jpeg_ai", "native", ("nv12", "rgb")),
    Input("uvg_f_2160p", "uvg", "native", ("nv12", "rgb"), _TIMED_FRAME),
    Input("uvg_f_1080p", "uvg", "1080p", ("nv12", "rgb"), _TIMED_FRAME),
    Input("uvg_v_2160p", "uvg", "native", ("nv12",), (0, rc.VIDEO_FRAMES)),
    Input("uvg_v_1080p", "uvg", "1080p", ("nv12",), (0, rc.VIDEO_FRAMES)),
    Input("uvg_r_2160p", "uvg", "native", ("nv12",), (0, rc.REAL_TIME_VIDEO_FRAMES)),
    Input("uvg_r_1080p", "uvg", "1080p", ("nv12",), (0, rc.REAL_TIME_VIDEO_FRAMES)),
    Input("noise_2160p", "noise", "native", ("nv12",)),
    Input("noise_1080p", "noise", "native", ("nv12",)),
)
_NOISE_SIZES = {
    "noise_2160p": (fetch_datasets.VIDEO_WIDTH, fetch_datasets.VIDEO_HEIGHT),
    "noise_1080p": (fetch_datasets.VIDEO_WIDTH // 2, fetch_datasets.VIDEO_HEIGHT // 2),
}


def write_noise(directory: pathlib.Path, width: int, height: int) -> dict[str, str]:
    """Write the noise frames as PNG images; the sha256 of each file."""
    generator = np.random.default_rng(rc.NOISE_SEED)
    shape = (height, width, 3)
    checksums = {}
    for index in range(rc.NOISE_FRAMES):
        path = directory / f"noise_{index}.png"
        frame = generator.integers(0, 256, shape, dtype=np.uint8)
        Image.fromarray(frame).save(path, compress_level=0)
        checksums[path.name] = fetch_datasets.file_sha256(path)
    return checksums


def corpus_prep_runs(item: Input, directory: pathlib.Path,
                     ranges: dict[str, str]) -> list[list[str]]:
    """The arguments of the corpus_prep runs that write the frames of `item`, in order.

    `ranges` has the sample range of each sequence file in `directory`. A run takes one
    range, so each run covers consecutive sequences of the same range.
    """
    output = ["--resolution", item.resolution, "--formats", *item.formats]
    if item.frames is None:
        return [["--data-dir", str(directory), *output]]
    return [["--yuv", *(str(directory / name) for name in names),
             "--dims", f"{fetch_datasets.VIDEO_WIDTH}x{fetch_datasets.VIDEO_HEIGHT}",
             "--frames", *map(str, item.frames),
             "--matrix", rc.VIDEO_COLOUR.matrix, "--range", sample_range,
             "--siting", rc.VIDEO_COLOUR.siting, *output]
            for sample_range, names in itertools.groupby(ranges, key=ranges.__getitem__)]


def _is_complete(directory: pathlib.Path, settings: dict) -> bool:
    manifest = directory / prepared_inputs.MANIFEST
    if not manifest.exists():
        return False
    document = json.loads(manifest.read_text())
    return document["metadata"]["settings"] == settings and all(
        fetch_datasets.has_checksum(directory / row["file"], row["sha256"])
        for row in document["rows"])


def _run_corpus_prep(arguments: list[str], out_dir: pathlib.Path) -> dict:
    program = runfiles.Create().Rlocation("cujpegxl/tools/corpus/corpus_prep")
    with tempfile.TemporaryDirectory() as scratch:
        output = pathlib.Path(scratch) / "run.json"
        subprocess.run([program, *arguments, "--out-dir", str(out_dir), "--output", str(output)],
                       check=True)
        return json.loads(output.read_text())


def prepare(item: Input, directory: pathlib.Path, checksums: dict[str, str],
            ranges: dict[str, str], out_dir: pathlib.Path) -> bool:
    """Write `item` into `out_dir`; False if it is already complete there.

    `directory` holds its dataset: the files in `checksums`, of which `ranges` has the
    sample range of the sequences.
    """
    colours = {name: dataclasses.asdict(dataclasses.replace(rc.VIDEO_COLOUR, range=sample_range))
               for name, sample_range in ranges.items()}
    settings = {**dataclasses.asdict(item), "frames": item.frames and list(item.frames),
                "formats": list(item.formats), "checksums": checksums, "colours": colours}
    if _is_complete(out_dir, settings):
        return False
    metadata = run_document.run_metadata("prepare_inputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / prepared_inputs.MANIFEST).unlink(missing_ok=True)
    documents = [_run_corpus_prep(arguments, out_dir)
                 for arguments in corpus_prep_runs(item, directory, ranges)]
    children = [document["metadata"] for document in documents]
    read = {pathlib.Path(file["path"]).name: file["sha256"]
            for child in children for file in child["dataset"]["files"]}
    if read != checksums:
        raise fetch_datasets.DatasetError(
            f"{directory} does not hold exactly the files of the dataset: "
            f"{', '.join(sorted(dict(read.items() ^ checksums.items())))}")
    partial = out_dir / f"{prepared_inputs.MANIFEST}.part"
    run_document.write(
        {"metadata": {**metadata, "settings": settings, "children": children},
         "rows": [row for document in documents for row in document["rows"]]}, partial)
    partial.replace(out_dir / prepared_inputs.MANIFEST)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets-root", type=pathlib.Path, required=True,
                        help="Directory written by fetch_datasets.py.")
    parser.add_argument("--out-dir", type=pathlib.Path, required=True,
                        help="Directory of the inputs (created if missing).")
    names = [item.name for item in INPUTS]
    parser.add_argument("--inputs", nargs="+", choices=names, default=names,
                        help="Inputs to prepare (default: all).")
    args = parser.parse_args(argv)
    root = run_document.resolve_invocation_path(args.datasets_root)
    out_dir = run_document.resolve_invocation_path(args.out_dir)
    selected = [item for item in INPUTS if item.name in args.inputs]

    checksums = {name: {file.name: file.sha256 for download in downloads
                        for file in download.files}
                 for name, downloads in
                 fetch_datasets.load_datasets(fetch_datasets.DATASET_FILES).items()}
    with tempfile.TemporaryDirectory() as noise_dir:
        for item in selected:
            directory = root / item.dataset
            ranges = {}
            if item.name in _NOISE_SIZES:
                directory = pathlib.Path(noise_dir) / item.name
                directory.mkdir()
                checksums["noise"] = write_noise(directory, *_NOISE_SIZES[item.name])
            elif item.frames is not None:
                ranges = fetch_datasets.read_ranges(directory)
            prepared = prepare(item, directory, checksums[item.dataset], ranges,
                               out_dir / item.name)
            print(f"{item.name}:", "prepared" if prepared else "present and complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
