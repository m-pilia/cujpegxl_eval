# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(sys.argv.pop(1)).resolve()
PINNED = "0123456789abcdef0123456789abcdef01234567"
GIT_ENVIRONMENT = {
    "PATH": "/usr/bin:/bin",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_AUTHOR_NAME": "author",
    "GIT_AUTHOR_EMAIL": "author@example.com",
    "GIT_COMMITTER_NAME": "committer",
    "GIT_COMMITTER_EMAIL": "committer@example.com",
}


class WorkspaceStatusTest(unittest.TestCase):

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = pathlib.Path(directory.name)
        (self.workspace / "MODULE.bazel").write_text(f'CUJPEGXL_COMMIT = "{PINNED}"\n')

    def _run(self, *command: str, **variables: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(command, cwd=self.workspace, env={**GIT_ENVIRONMENT, **variables},
                              check=False, capture_output=True, text=True)

    def _git(self, *args: str) -> str:
        completed = self._run("git", *args)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return completed.stdout.strip()

    def _commit(self) -> str:
        self._git("init", "--quiet")
        self._git("add", "--all")
        self._git("commit", "--quiet", "--message=commit")
        return self._git("rev-parse", "HEAD")

    def _stamp(self, **variables: str) -> dict[str, str]:
        completed = self._run(str(SCRIPT), **variables)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return dict(line.split(" ", 1) for line in completed.stdout.splitlines())

    def test_clean_commit(self) -> None:
        commit = self._commit()
        self.assertEqual(self._stamp(), {
            "STABLE_CUJPEGXL_COMMIT": PINNED,
            "STABLE_CUJPEGXL_EVAL_COMMIT": commit,
            "STABLE_CUJPEGXL_EVAL_TREE": self._git("rev-parse", "HEAD^{tree}"),
        })

    def test_untracked_file_makes_the_commit_dirty_and_stays_unstaged(self) -> None:
        commit = self._commit()
        (self.workspace / "new").write_text("content")
        stamp = self._stamp()
        self.assertEqual(stamp["STABLE_CUJPEGXL_EVAL_COMMIT"], f"{commit}-dirty")
        self.assertNotEqual(stamp["STABLE_CUJPEGXL_EVAL_TREE"],
                            self._git("rev-parse", "HEAD^{tree}"))
        self.assertEqual(self._git("status", "--porcelain"), "?? new")

    def test_repository_without_commits(self) -> None:
        self._git("init", "--quiet")
        stamp = self._stamp()
        self.assertEqual(stamp["STABLE_CUJPEGXL_EVAL_COMMIT"], "none")
        self._git("add", "--all")
        self.assertEqual(stamp["STABLE_CUJPEGXL_EVAL_TREE"], self._git("write-tree"))

    def test_variant(self) -> None:
        self._commit()
        self.assertEqual(self._stamp(CUJPEGXL_VARIANT="name")["STABLE_CUJPEGXL_VARIANT"], "name")

    def test_source_version_replaces_git(self) -> None:
        (self.workspace / "SOURCE_VERSION").write_text(
            "STABLE_CUJPEGXL_EVAL_COMMIT commit\nSTABLE_CUJPEGXL_EVAL_TREE tree\n")
        self.assertEqual(self._stamp(), {
            "STABLE_CUJPEGXL_COMMIT": PINNED,
            "STABLE_CUJPEGXL_EVAL_COMMIT": "commit",
            "STABLE_CUJPEGXL_EVAL_TREE": "tree",
        })

    def test_fails_without_a_known_source(self) -> None:
        self.assertNotEqual(self._run(str(SCRIPT)).returncode, 0)

    def test_fails_without_a_pinned_commit(self) -> None:
        self._commit()
        (self.workspace / "MODULE.bazel").write_text('CUJPEGXL_COMMIT = "main"\n')
        self.assertNotEqual(self._run(str(SCRIPT)).returncode, 0)


if __name__ == "__main__":
    unittest.main()
