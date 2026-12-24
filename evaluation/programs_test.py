# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pathlib
import shutil
import tempfile
import unittest

from programs import ProgramError, Programs


class ProgramsTest(unittest.TestCase):

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tools = pathlib.Path(temporary.name)
        self.program = self.tools / "benchmark" / "encode_bench"
        self.runfiles = self.tools / "benchmark" / "encode_bench.runfiles"
        self.runfiles.mkdir(parents=True)
        # Any program that loads a library of the system.
        shutil.copy(shutil.which("true"), self.program)
        (self.runfiles / "data").write_text("data")

    def _checksum(self) -> str:
        return Programs(self.tools).checksum("encode_bench")

    def test_checksum_covers_program_and_runfiles(self) -> None:
        checksums = [self._checksum(), self._checksum()]
        (self.runfiles / "data").write_text("other")
        checksums.append(self._checksum())
        with self.program.open("ab") as file:
            file.write(b"other")
        checksums.append(self._checksum())
        self.assertEqual(checksums[0], checksums[1])
        self.assertEqual(len(set(checksums)), 3)

    def test_caches_of_python_do_not_change_the_checksum(self) -> None:
        before = self._checksum()
        (self.runfiles / "__pycache__").mkdir()
        (self.runfiles / "__pycache__" / "module.pyc").write_text("compiled")
        self.assertEqual(self._checksum(), before)

    def test_a_program_that_would_load_the_library_of_the_system_is_refused(self) -> None:
        (self.runfiles / "libc.so.6").write_text("the library of the build")
        with self.assertRaisesRegex(ProgramError, "not the libc.so.6 of its build"):
            self._checksum()

    def test_a_copy_without_runfiles_is_refused(self) -> None:
        shutil.rmtree(self.runfiles)
        with self.assertRaisesRegex(ProgramError, "encode_bench.runfiles"):
            self._checksum()


if __name__ == "__main__":
    unittest.main()
