# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Download the third-party datasets of the evaluation and check them.

Writes into <root>:
  clic/     the PNG images of the CLIC 2025 image test set;
  jpeg_ai/  the PNG images of the JPEG AI test set, without the excluded ones;
  uvg/      the first frames of each UVG sequence as raw 8-bit I420, and range.json, the
            range of its samples and the share of luma outside the limited range.

Every file is checked against the sha256 sums in datasets.json. A file that is present and
correct is kept, one that is missing or wrong is downloaded again, and an interrupted
download continues where it stopped. Needs Python 3.11 and nothing else.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import hashlib
import http.client
import json
import pathlib
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from typing import Iterable, Iterator

import run_configuration as rc
import seven_zip

DATASET_FILES = pathlib.Path(__file__).with_name("datasets.json")
VIDEO_WIDTH, VIDEO_HEIGHT = 3840, 2160
LUMA_BYTES = VIDEO_WIDTH * VIDEO_HEIGHT
FRAME_BYTES = LUMA_BYTES * 3 // 2
RANGE_FILE = "range.json"

_TIMEOUT_SECONDS = 60
_COPY_BYTES = 1 << 20


class DatasetError(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class File:
    name: str
    sha256: str


@dataclasses.dataclass(frozen=True)
class Download:
    """A file of a dataset as its source distributes it.

    `contents` are the files taken from an archive, which is then deleted; without them,
    the download itself is a file of the dataset.
    """

    url: str
    bytes: int
    sha256: str
    contents: tuple[File, ...] = ()

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[1]

    @property
    def files(self) -> tuple[File, ...]:
        return self.contents or (File(self.name, self.sha256),)


def load_datasets(path: pathlib.Path) -> dict[str, list[Download]]:
    """The downloads of each dataset, without the excluded images."""
    datasets = {
        name: [Download(**{**entry, "contents": tuple(File(**file) for file
                                                      in entry.get("contents", ()))})
               for entry in entries]
        for name, entries in json.loads(path.read_text()).items()}
    datasets["jpeg_ai"] = [image for image in datasets["jpeg_ai"]
                           if not image.name.startswith(rc.JPEG_AI_EXCLUDED_IMAGES)]
    return datasets


def file_sha256(path: pathlib.Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def has_checksum(path: pathlib.Path, sha256: str) -> bool:
    return path.exists() and file_sha256(path) == sha256


@contextlib.contextmanager
def _written_whole(path: pathlib.Path, sha256: str) -> Iterator[pathlib.Path]:
    """A temporary file that becomes `path` only if its content has the checksum."""
    partial = path.with_name(path.name + ".part")
    yield partial
    found = file_sha256(partial)
    if found != sha256:
        partial.unlink()
        raise DatasetError(f"{path.name} has the sha256 sum {found}, not {sha256}")
    partial.replace(path)


def transfer(url: str, size: int, partial: pathlib.Path) -> None:
    """Download `url`, of `size` bytes, to `partial`, continuing after what it holds."""
    present = partial.stat().st_size if partial.exists() else 0
    if present == size:
        return
    headers = {"User-Agent": "dataset-download/1.0"}
    if 0 < present < size:
        headers["Range"] = f"bytes={present}-"
    print(f"downloading {url} ({size / 1e6:.0f} MB)", flush=True)
    request = urllib.request.Request(url, headers=headers)
    try:
        with (urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response,
              partial.open("ab") as file):
            continued = response.status == http.HTTPStatus.PARTIAL_CONTENT
            expected = size - present if continued else size
            announced = response.headers["Content-Length"]
            if announced not in (None, str(expected)):
                raise DatasetError(f"{url}: the server sends {announced} bytes, not {expected}")
            if not continued:
                file.truncate(0)
            shutil.copyfileobj(response, file, _COPY_BYTES)
    except urllib.error.HTTPError as error:
        wait = error.headers.get("Retry-After")
        raise DatasetError(f"{url}: {error}" + (f"; retry after {wait} s" if wait else "")
                           ) from error
    received = partial.stat().st_size
    if received < size:
        raise DatasetError(f"the connection ended after {received} of {size} bytes of {url}; "
                           "run again to continue")


def _unpack(archive: pathlib.Path, file: File) -> Iterable[bytes]:
    if archive.suffix == ".7z":
        yield from seven_zip.read_first_file(archive, rc.VIDEO_FRAMES * FRAME_BYTES)
        return
    with zipfile.ZipFile(archive) as opened, opened.open(file.name) as member:
        yield from iter(functools.partial(member.read, _COPY_BYTES), b"")


def fetch(item: Download, directory: pathlib.Path, source: pathlib.Path | None) -> bool:
    """Make the files of `item` present in `directory`; whether any was missing or wrong.

    The download is copied from the directory `source` if it holds it.
    """
    wrong = [file for file in item.files
             if not has_checksum(directory / file.name, file.sha256)]
    downloaded = directory / item.name
    if not wrong:
        if item.contents:
            downloaded.unlink(missing_ok=True)
        return False
    if not has_checksum(downloaded, item.sha256):
        with _written_whole(downloaded, item.sha256) as partial:
            if source is not None and (source / item.name).exists():
                shutil.copyfile(source / item.name, partial)
            else:
                transfer(item.url, item.bytes, partial)
    if item.contents:
        for file in wrong:
            with (_written_whole(directory / file.name, file.sha256) as partial,
                  partial.open("wb") as output):
                output.writelines(_unpack(downloaded, file))
        downloaded.unlink()
    return True


def luma_share_outside_limited_range(sequence: pathlib.Path) -> float:
    """The share of the luma samples of a raw 2160p I420 file outside the limited range."""
    low, high = rc.LIMITED_LUMA_RANGE
    inside = bytes(range(low, high + 1))
    outside = 0
    frames = sequence.stat().st_size // FRAME_BYTES
    with sequence.open("rb") as file:
        for frame in range(frames):
            file.seek(frame * FRAME_BYTES)
            outside += len(file.read(LUMA_BYTES).translate(None, delete=inside))
    return outside / (frames * LUMA_BYTES)


def read_ranges(directory: pathlib.Path) -> dict[str, str]:
    """The sample range of each raw sequence file in `directory`, from its RANGE_FILE."""
    return {name: values["range"]
            for name, values in json.loads((directory / RANGE_FILE).read_text()).items()}


def write_ranges(directory: pathlib.Path, sequences: Iterable[str]) -> dict[str, dict]:
    """Write the range of each raw sequence file in `directory` to RANGE_FILE there."""
    ranges = {}
    for name in sequences:
        share = luma_share_outside_limited_range(directory / name)
        ranges[name] = {
            "luma_share_outside_limited_range": share,
            "range": ("full" if share > rc.MAX_SHARE_OUTSIDE_LIMITED_RANGE
                      else rc.VIDEO_COLOUR.range)}
    path = directory / RANGE_FILE
    text = json.dumps(ranges, indent=2) + "\n"
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return ranges


def fetch_dataset(downloads: list[Download], directory: pathlib.Path,
                  source: pathlib.Path | None) -> None:
    """Make `directory` hold the files of a dataset and no others."""
    directory.mkdir(parents=True, exist_ok=True)
    for index, item in enumerate(downloads, 1):
        fetched = fetch(item, directory, source)
        print(f"{directory.name} {index}/{len(downloads)}: {item.name}",
              "fetched and checked" if fetched else "present and correct", flush=True)
    expected = {file.name for item in downloads for file in item.files} | {RANGE_FILE}
    unexpected = sorted(path.name for path in directory.iterdir() if path.name not in expected)
    if unexpected:
        raise DatasetError(f"{directory} holds files that are not part of the dataset: "
                           f"{', '.join(unexpected)}")


def main(argv: list[str] | None = None) -> int:
    datasets = load_datasets(DATASET_FILES)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=pathlib.Path, required=True,
                        help="Directory of the datasets (created if missing).")
    parser.add_argument("--source", type=pathlib.Path, default=None,
                        help="Directory that already holds files as their sources distribute "
                        "them, archives not unpacked. They are copied and checked in place of "
                        "a download; files it lacks are downloaded.")
    parser.add_argument("--datasets", nargs="+", choices=list(datasets), default=list(datasets),
                        help="Datasets to fetch (default: all).")
    args = parser.parse_args(argv)
    try:
        for name in args.datasets:
            fetch_dataset(datasets[name], args.root / name, args.source)
        if "uvg" in args.datasets:
            sequences = [file.name for item in datasets["uvg"] for file in item.files]
            for sequence, values in write_ranges(args.root / "uvg", sequences).items():
                print(f"{sequence}: {values['range']} range, "
                      f"{values['luma_share_outside_limited_range']:.4%} of luma outside limited")
    except (DatasetError, OSError, http.client.HTTPException) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
