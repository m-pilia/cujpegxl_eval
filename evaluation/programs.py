# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""cujpegxl's programs as Bazel builds them for x86_64.

This module uses the standard library only, so that it also works without Bazel.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import subprocess
from typing import Iterator, Mapping, Sequence

_PATHS = {
    "encode_bench": "benchmark/encode_bench",
    "rgb_bench": "benchmark/rgb_bench",
    "quality_benchmark": "quality_benchmark/quality_benchmark",
}

# The speed of a program must not depend on the shell that the driver was started from.
_KEPT_VARIABLES = ("CUDA_CACHE_PATH", "HOME", "PATH", "TMPDIR")


class ProgramError(Exception):
    pass


def _environment() -> dict[str, str]:
    return {name: os.environ[name] for name in _KEPT_VARIABLES if name in os.environ}


def _runfiles(program: pathlib.Path) -> Iterator[pathlib.Path]:
    # os.walk, as the runfiles of a program in Bazel's output directory are symbolic links.
    for directory, subdirectories, names in os.walk(f"{program}.runfiles", followlinks=True):
        if "__pycache__" in subdirectories:
            subdirectories.remove("__pycache__")
        subdirectories.sort()
        yield from (pathlib.Path(directory) / name for name in sorted(names))


class Programs:
    """The programs in cujpegxl's directory "tools", built or copied from a build."""

    def __init__(self, tools: pathlib.Path) -> None:
        self._tools = tools.resolve()

    def path(self, name: str) -> pathlib.Path:
        return self._tools / _PATHS[name]

    def checksum(self, name: str) -> str:
        """The sha256 over the program and all its runfiles, once it is sure to use them.

        ProgramError if a library that is in the runfiles would be loaded from elsewhere.
        """
        program = self.path(name)
        runfiles = list(_runfiles(program))
        if not program.is_file() or not runfiles:
            raise ProgramError(
                f"there is no {program} with its directory {program.name}.runfiles")
        self._check_libraries(program, runfiles)
        digest = hashlib.sha256()
        for path in (program, *runfiles):
            with path.open("rb") as file:
                content = hashlib.file_digest(file, "sha256").hexdigest()
            digest.update(f"{content}  {path.relative_to(program.parent)}\n".encode())
        return digest.hexdigest()

    @staticmethod
    def _check_libraries(program: pathlib.Path, runfiles: Sequence[pathlib.Path]) -> None:
        with program.open("rb") as file:
            if file.read(4) != b"\x7fELF":
                return
        listing = subprocess.run(["ldd", program], env=_environment(), stdout=subprocess.PIPE,
                                 text=True, check=True).stdout
        bundled = {path.name for path in runfiles}
        bundled_files = {path.resolve() for path in runfiles}
        for line in listing.splitlines():
            library, arrow, target = line.strip().partition(" => ")
            if not arrow:
                continue
            if target == "not found":
                raise ProgramError(f"{program} does not find {library}")
            loaded = pathlib.Path(target.rsplit(" (", 1)[0])
            if library in bundled and loaded.resolve() not in bundled_files:
                raise ProgramError(f"{program} would load {loaded}, not the {library} of its build")

    def run(self, name: str, arguments: Sequence[str | os.PathLike], directory: pathlib.Path,
            log: pathlib.Path, inherited_file: int, environment: Mapping[str, str]) -> int:
        """Run a program in `directory` with its output in `log`; its exit status.

        `environment` adds to the few variables that the program gets from this one.
        """
        with log.open("wb") as output:
            return subprocess.run([self.path(name), *arguments], cwd=directory,
                                  env={**_environment(), **environment},
                                  stdin=subprocess.DEVNULL, stdout=output,
                                  stderr=subprocess.STDOUT, pass_fds=(inherited_file,),
                                  check=False).returncode
