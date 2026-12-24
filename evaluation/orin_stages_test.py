# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Runs manifests of write_orin_manifest.py with run_orin_stages.sh and stand-ins for the
benchmark programs, tegrastats, df and the state of the machine."""

from __future__ import annotations

import fcntl
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import experiment_stages
import run_configuration as rc
import testing_inputs
import write_orin_manifest

# Records its command and writes its results like the benchmark programs, with the stamp of
# the build that its directory is named after, or that in "stamp". A timed run lasts until
# tegrastats has logged a sample. The hook runs before the results are written.
PROGRAM = """#!/usr/bin/env bash
set -eu
for argument in "$@"; do
    case $argument in
        --output=*) output=${argument#*=} ;;
        --save-dir=*) save_dir=${argument#*=} ;;
    esac
done
echo "$0 $*" >> "$STATE/commands"
if [[ -f $STATE/hook ]]; then . "$STATE/hook"; fi
if [[ -n ${save_dir:-} ]]; then
    echo bitstream > "$save_dir/frame.jxl"
else
    until [[ -s ${output%/*}/tegrastats.log ]]; do sleep 0.01; done
fi
build=$(basename "$(dirname "$0")")
if [[ -f $STATE/stamp ]]; then
    cat "$STATE/stamp"
else
    echo '"STABLE_CUJPEGXL_EVAL_COMMIT": "ab"'
    [[ $build == production ]] || echo "\\"STABLE_CUJPEGXL_VARIANT\\": \\"$build\\""
fi > "$output"
"""

TEGRASTATS = """#!/usr/bin/env bash
while [[ ! -e $STATE/tegrastats_ends ]]; do
    echo "CPU [1%@1510,$(<"$STATE/cpu_load")%@1510] GR3D_FREQ $(<"$STATE/gpu_load")% cpu@50C"
    sleep 0.01
done
"""

CONDITIONS = """#!/usr/bin/env bash
cat "$STATE/conditions"
"""

DF = """#!/usr/bin/env bash
echo Avail
cat "$STATE/free_bytes"
"""

RUN_ORIN_STAGES = pathlib.Path(sys.argv.pop(1)).resolve()


class OrinStagesTest(unittest.TestCase):

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name)
        self.state = self.root / "state"
        self.results = self.root / "results"
        testing_inputs.write_inputs(self.root / "inputs")
        write_orin_manifest.write(self.root / "inputs", self.root / "manifest")

        (self.root / "scripts").mkdir()
        shutil.copy(RUN_ORIN_STAGES, self.root / "scripts" / "run_orin_stages.sh")
        self._write_program("scripts/orin_conditions.sh", CONDITIONS)
        self._write_program("bin/tegrastats", TEGRASTATS)
        self._write_program("bin/df", DF)
        for build in (experiment_stages.PRODUCTION, "A6b"):
            for name in ("encode_bench", "rgb_bench"):
                self._write_program(f"builds/{build}/{name}", PROGRAM)

        self.state.mkdir()
        self._set_state("cpu_load", "0")
        self._set_state("gpu_load", "0")
        self._set_state("free_bytes", str(10**12))
        self._set_conditions()

    def _write_program(self, path: str, text: str) -> None:
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
        file.chmod(0o755)

    def _set_state(self, name: str, text: str) -> None:
        (self.state / name).write_text(f"{text}\n")

    def _set_conditions(self, power_mode: str = rc.ORIN_POWER_MODE) -> None:
        self._set_state("conditions", f"power_mode={power_mode}\n"
                        f"cpu_clocks_khz={rc.ORIN_CPU_CLOCK_KHZ}\n"
                        f"gpu_clocks_hz={rc.ORIN_GPU_CLOCK_HZ}\n"
                        "throttling=none\ncpu_clock_changes=8 44")

    def _keep_runs(self, stage: str, count: int) -> list[str]:
        """Shorten a stage to its first runs; returns their names."""
        path = self.root / "manifest" / f"{stage}.tsv"
        lines = path.read_text().splitlines(keepends=True)[:count]
        path.write_text("".join(lines))
        return [line.split("\t")[1] for line in lines]

    def _run(self, *stages: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [self.root / "scripts" / "run_orin_stages.sh",
             *(self.root / name for name in ("manifest", "builds", "inputs", "results")), *stages],
            env={**os.environ, "STATE": str(self.state),
                 "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}"},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False, timeout=60)

    def _commands(self) -> list[str]:
        path = self.state / "commands"
        return path.read_text().splitlines() if path.exists() else []

    def _complete(self, stage: str) -> set[str]:
        return {path.name for path in (self.results / stage).glob("*")}

    def _rejected_reasons(self) -> list[str]:
        return [path.read_text() for path in self.results.glob("rejected/*/*/reason.txt")]

    def test_timed_stage_leaves_document_conditions_and_log_of_every_run(self) -> None:
        names = self._keep_runs("round_1", 3)
        result = self._run("round_1")
        self.assertEqual(result.returncode, 0, result.stdout)
        for name in names:
            self.assertEqual({path.name for path in (self.results / "round_1" / name).iterdir()},
                             {"run.json", "program.log", "conditions.txt", "tegrastats.log"})
        first = (self.root / "manifest" / "round_1.tsv").read_text().splitlines()[0].split("\t")
        self.assertEqual(self._commands()[0], " ".join(
            [str(self.root / "builds" / first[2] / first[3]), *first[4:],
             f"--output={self.results / 'running' / 'run.json'}"]))

    def test_saving_stage_uses_the_build_of_the_variant(self) -> None:
        names = self._keep_runs("ablation_A6b", 2)
        result = self._run("ablation_A6b")
        self.assertEqual(result.returncode, 0, result.stdout)
        for name in names:
            self.assertEqual(
                {path.name for path in (self.results / "ablation_A6b" / name).iterdir()},
                {"run.json", "program.log", "frame.jxl"})
        self.assertTrue(all(command.startswith(str(self.root / "builds" / "A6b"))
                            for command in self._commands()))

    def test_keeps_the_messages_of_a_successful_run(self) -> None:
        [name] = self._keep_runs("ablation_A6b", 1)
        self._set_state("hook", "echo did not converge >&2")
        self.assertEqual(self._run("ablation_A6b").returncode, 0)
        log = self.results / "ablation_A6b" / name / "program.log"
        self.assertIn("did not converge", log.read_text())

    def test_continues_after_an_interruption_at_the_run_that_was_cut(self) -> None:
        names = self._keep_runs("round_1", 3)
        self._set_state("hook", '[[ $(wc -l < "$STATE/commands") != 2 ]] || kill -KILL $PPID $$')
        self.assertNotEqual(self._run("round_1").returncode, 0)
        self.assertEqual(self._complete("round_1"), {names[0]})
        self.assertEqual(self._run("round_1").returncode, 0)
        self.assertEqual(self._complete("round_1"), set(names))
        commands = self._commands()
        self.assertEqual(commands[1], commands[2])
        self.assertEqual(len(commands), 4)
        self.assertEqual(self._run("round_1").returncode, 0)
        self.assertEqual(len(self._commands()), 4)

    def test_keeps_a_failed_run_apart_and_stops(self) -> None:
        self._keep_runs("round_1", 3)
        self._set_state("hook", "echo out of memory; exit 7")
        result = self._run("round_1")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self._complete("round_1"), set())
        [reason] = self._rejected_reasons()
        self.assertIn("status 7", reason)
        [log] = self.results.glob("rejected/round_1/*/program.log")
        self.assertIn("out of memory", log.read_text())
        self.assertEqual(len(self._commands()), 1)

    def test_times_nothing_if_the_conditions_are_violated(self) -> None:
        self._set_conditions(power_mode="7W")
        result = self._run("round_1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("power_mode=15W", result.stdout)
        self.assertIn("power_mode=7W", result.stdout)
        self.assertEqual(self._commands(), [])

    def test_times_nothing_while_the_machine_is_in_use(self) -> None:
        for processor, load in (("gpu", "1"), ("cpu", "40")):
            with self.subTest(processor):
                self._set_state(f"{processor}_load", load)
                result = self._run("round_1")
                self.assertEqual(result.returncode, 1)
                self.assertIn("another program uses the CPU or the GPU", result.stdout)
                self.assertEqual(self._commands(), [])
                self._set_state(f"{processor}_load", "0")

    def test_rejects_a_run_during_which_the_clocks_changed(self) -> None:
        self._set_state("hook", 'sed -i "s/^cpu_clock_changes.*/cpu_clock_changes=9 44/" '
                        '"$STATE/conditions"')
        self.assertEqual(self._run("round_1").returncode, 1)
        self.assertEqual(self._complete("round_1"), set())
        [reason] = self._rejected_reasons()
        self.assertIn("conditions changed", reason)

    def test_rejects_a_run_after_which_the_machine_is_in_use(self) -> None:
        self._set_state("hook", 'echo 30 > "$STATE/gpu_load"')
        self.assertEqual(self._run("round_1").returncode, 1)
        self.assertEqual(self._complete("round_1"), set())
        [reason] = self._rejected_reasons()
        self.assertIn("another program used", reason)

    def test_rejects_a_run_whose_log_of_tegrastats_ends_early(self) -> None:
        self._set_state("hook", 'until [[ -s ${output%/*}/tegrastats.log ]]; do sleep 0.01; done; '
                        'touch "$STATE/tegrastats_ends"; sleep 0.5')
        self.assertEqual(self._run("round_1").returncode, 1)
        [reason] = self._rejected_reasons()
        self.assertIn("tegrastats ended", reason)

    def test_rejects_a_program_with_the_stamp_of_another_build_or_none(self) -> None:
        for stage, stamp, message in (
                ("ablation_A6b", '"STABLE_CUJPEGXL_EVAL_COMMIT": "ab"', "production, not of A6b"),
                ("clic", '"STABLE_CUJPEGXL_EVAL_COMMIT": "ab"\n"STABLE_CUJPEGXL_VARIANT": "A6b"',
                 "A6b, not of production"),
                ("uvg_f", '"STABLE_CUJPEGXL_COMMIT": "ab"', "no build stamp of cujpegxl_eval")):
            with self.subTest(stage):
                self._set_state("stamp", stamp)
                self.assertEqual(self._run(stage).returncode, 1)
                self.assertEqual(self._complete(stage), set())
                self.assertTrue(any(message in reason for reason in self._rejected_reasons()))

    def test_refuses_to_continue_with_another_program(self) -> None:
        self._keep_runs("clic", 1)
        self.assertEqual(self._run("clic").returncode, 0)
        self._write_program("builds/production/encode_bench", f"{PROGRAM}# Built again.\n")
        result = self._run("uvg_f")
        self.assertEqual(result.returncode, 1)
        self.assertIn("runs of another production/encode_bench", result.stdout)
        self.assertEqual(len(self._commands()), 1)

    def test_saves_in_batches_if_the_disk_is_full(self) -> None:
        names = self._keep_runs("clic", 2)
        self._set_state("hook", 'echo 1000 > "$STATE/free_bytes"')
        result = self._run("clic")
        self.assertEqual(result.returncode, 3)
        self.assertEqual(self._complete("clic"), {names[0]})
        (self.results / "clic" / names[0] / "frame.jxl").unlink()
        self._set_state("free_bytes", str(10**12))
        self.assertEqual(self._run("clic").returncode, 0)
        self.assertEqual(self._complete("clic"), set(names))
        self.assertEqual(len(self._commands()), 2)

    def test_refuses_frames_that_differ_from_the_manifest(self) -> None:
        (self.root / "inputs" / "clic" / "b.nv12").write_text("damaged")
        result = self._run("uvg_f", "clic")
        self.assertEqual(result.returncode, 1)
        self.assertIn("clic/b.nv12", result.stdout)
        self.assertEqual(self._commands(), [])

    def test_refuses_the_results_of_another_manifest(self) -> None:
        self._keep_runs("clic", 1)
        self.assertEqual(self._run("clic").returncode, 0)
        path = self.root / "manifest" / "clic.tsv"
        path.write_text(path.read_text().replace("--range=full", "--range=limited"))
        self.assertEqual(self._run("clic").returncode, 1)

    def test_refuses_to_run_twice_at_the_same_time(self) -> None:
        self.results.mkdir()
        with (self.results / ".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = self._run("clic")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self._commands(), [])


if __name__ == "__main__":
    unittest.main()
