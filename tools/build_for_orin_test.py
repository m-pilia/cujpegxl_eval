# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import run_configuration as rc

SCRIPT, WORKSPACE_STATUS, *PATCHES = [pathlib.Path(arg).resolve() for arg in sys.argv[1:]]

# Builds programs that hold the sources and the stamp, as Bazel does with the real ones. Like
# Bazel, it takes the sources from the directory that --override_module names. $IGNORED_OVERRIDE
# and $STALE_VARIANT make it build other sources, or leave programs of another variant.
BAZELISK = r"""#!/usr/bin/env bash
set -euo pipefail
target_path() { local path=${1#//}; echo "${path/://}"; }
for argument in "$@"; do
    case $argument in
        --override_module=cujpegxl=*) sources=${argument#*=*=} ;;
        @cujpegxl//*:*) programs+=("external/cujpegxl+/$(target_path "${argument#@cujpegxl}")") ;;
        //*:*) programs+=("$(target_path "$argument")") ;;
    esac
done
mkdir -p execroot/bazel-out/bin execroot/external
ln -sfn execroot/bazel-out bazel-out
ln -sfn execroot/bazel-out/bin bazel-bin
ln -sfn "${IGNORED_OVERRIDE:-$sources}" execroot/external/cujpegxl+
export CUJPEGXL_VARIANT=${STALE_VARIANT:-${CUJPEGXL_VARIANT:-}}
for program in "${programs[@]}"; do
    mkdir -p "$(dirname "bazel-bin/$program")"
    { cat "$sources"/{module,stage} && printf '\0' && tools/workspace_status.sh && printf '\0'; } \
        > "bazel-bin/$program"
done
"""

PATCH = """--- a/{file}
+++ b/{file}
@@ -1 +1 @@
-{old}
+{new}
"""


class BuildForOrinTest(unittest.TestCase):

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = pathlib.Path(directory.name)
        self.builds = self.root / "builds"

        cujpegxl = self.root / "cujpegxl"
        cujpegxl.mkdir()
        self._git(cujpegxl, "init", "--quiet")
        pinned = self._commit(cujpegxl, "pinned")
        self._commit(cujpegxl, "later")

        self.workspace = self.root / "workspace"
        tools = self.workspace / "tools"
        ablation = self.workspace / "patches" / "ablation"
        tools.mkdir(parents=True)
        ablation.mkdir(parents=True)
        shutil.copy(SCRIPT, tools)
        shutil.copy(WORKSPACE_STATUS, tools)
        (self.workspace / "SOURCE_VERSION").write_text("STABLE_CUJPEGXL_EVAL_COMMIT commit\n")
        (self.workspace / "MODULE.bazel").write_text(
            f'CUJPEGXL_COMMIT = "{pinned}"\n'
            'git_override(\n    module_name = "other",\n    remote = "file:///other",\n)\n'
            f'git_override(\n    module_name = "cujpegxl",\n    remote = "file://{cujpegxl}",\n)\n')
        (self.workspace / "patches" / "cujpegxl_module.patch").write_text(
            PATCH.format(file="module", old="pinned module", new="patched module"))
        for variant in ("X1", "X2"):
            (ablation / f"{variant}.patch").write_text(
                PATCH.format(file="stage", old="pinned stage", new=f"stage of {variant}"))

        programs = self.root / "bin"
        programs.mkdir()
        (programs / "bazelisk").write_text(BAZELISK)
        (programs / "bazelisk").chmod(0o755)

    def _run(self, *command: str, cwd: pathlib.Path,
             **variables: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command, cwd=cwd, check=False, capture_output=True, text=True,
            env={"PATH": f"{self.root / 'bin'}:/usr/bin:/bin", "HOME": str(self.root / "home"),
                 "GIT_CONFIG_GLOBAL": os.devnull, "GIT_AUTHOR_NAME": "author",
                 "GIT_AUTHOR_EMAIL": "author@example.com", "GIT_COMMITTER_NAME": "committer",
                 "GIT_COMMITTER_EMAIL": "committer@example.com", **variables})

    def _git(self, repository: pathlib.Path, *args: str) -> str:
        completed = self._run("git", *args, cwd=repository)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return completed.stdout.strip()

    def _commit(self, repository: pathlib.Path, content: str) -> str:
        for file in ("module", "stage"):
            (repository / file).write_text(f"{content} {file}\n")
        self._git(repository, "add", "--all")
        self._git(repository, "commit", "--quiet", "--message=commit")
        return self._git(repository, "rev-parse", "HEAD")

    def _build(self, *builds: str, **variables: str) -> subprocess.CompletedProcess[str]:
        return self._run(str(self.workspace / "tools" / SCRIPT.name), "builds", *builds,
                         cwd=self.root, **variables)

    def _assert_fails_without_programs(self, message: str,
                                       completed: subprocess.CompletedProcess[str]) -> None:
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn(message, completed.stderr)
        self.assertEqual(list(self.builds.iterdir()), [])

    def test_builds_the_pinned_commit_with_the_patches_and_the_stamp_of_each_build(self) -> None:
        # A variant in the caller's environment must not reach the stamp.
        completed = self._build("X1", "production", "X2", CUJPEGXL_VARIANT="X2")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for build, stage in (("X1", "stage of X1"), ("production", "pinned stage"),
                             ("X2", "stage of X2")):
            for program in ("encode_bench", "rgb_bench", "real_time_bench"):
                with self.subTest(build=build, program=program):
                    content = (self.builds / build / program).read_text()
                    self.assertTrue(content.startswith(f"patched module\n{stage}\n"))
                    if build == "production":
                        self.assertNotIn("STABLE_CUJPEGXL_VARIANT", content)
                    else:
                        self.assertIn(f"STABLE_CUJPEGXL_VARIANT {build}\n", content)

    def test_refuses_an_unknown_build_before_it_builds_any(self) -> None:
        self._assert_fails_without_programs("unknown build X3", self._build("X1", "X3"))

    def test_refuses_to_replace_programs(self) -> None:
        (self.builds / "X1").mkdir(parents=True)
        completed = self._build("X1")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("already exists", completed.stderr)

    def test_fails_if_bazel_builds_other_sources(self) -> None:
        self._assert_fails_without_programs(
            "Bazel did not build", self._build("X1", IGNORED_OVERRIDE=str(self.root / "cujpegxl")))

    def test_fails_if_the_programs_have_the_stamp_of_another_variant(self) -> None:
        self._assert_fails_without_programs(
            "encode_bench does not have the stamp of X1", self._build("X1", STALE_VARIANT="X2"))

    def test_fails_if_the_patch_does_not_apply(self) -> None:
        (self.workspace / "patches" / "ablation" / "X1.patch").write_text(
            PATCH.format(file="stage", old="later stage", new="stage of X1"))
        self._assert_fails_without_programs("patch does not apply", self._build("X1"))


class AblationPatchesTest(unittest.TestCase):

    def test_every_variant_of_the_ablation_has_a_patch(self) -> None:
        self.assertEqual({patch.stem for patch in PATCHES}, set(rc.ABLATION_VARIANTS))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
