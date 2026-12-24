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
from unittest import mock

import experiment_stages
import run_configuration as rc
import testing_inputs
import write_orin_manifest

# Records its command and the settings of its heap, and writes its results like the benchmark
# programs, with the stamp of the build that its directory is named after, or that in "stamp". A
# timed run lasts until tegrastats has logged a sample. A real-time run drops the frames that
# "dropped_at_FPS_DEPTH" says, or none. The hook runs before the results are written.
PROGRAM = """#!/usr/bin/env bash
set -eu
for argument in "$@"; do
    case $argument in
        --output=*) output=${argument#*=} ;;
        --save-dir=*) save_dir=${argument#*=} ;;
        --pipeline-depth=*) depth=${argument#*=} ;;
        --fps=*) fps=${argument#*=} ;;
    esac
done
echo "$0 $*" >> "$STATE/commands"
env | grep -E '^(GLIBC_TUNABLES|MALLOC_)' > "$STATE/heap" || true
if [[ -f $STATE/hook ]]; then . "$STATE/hook"; fi
if [[ -n ${save_dir:-} ]]; then
    echo bitstream > "$save_dir/frame.jxl"
elif [[ $0 != */real_time_bench ]]; then
    until [[ -s ${output%/*}/tegrastats.log ]]; do sleep 0.01; done
fi
build=$(basename "$(dirname "$0")")
{
    printf '{\\n  "metadata": {\\n'
    if [[ -f $STATE/stamp ]]; then
        cat "$STATE/stamp"
    else
        echo '"STABLE_CUJPEGXL_EVAL_COMMIT": "ab"'
        [[ $build == production ]] || echo "\\"STABLE_CUJPEGXL_VARIANT\\": \\"$build\\""
    fi
    if [[ $0 == */real_time_bench ]]; then
        dropped=$(cat "$STATE/dropped_at_${fps}_$depth" 2> /dev/null || echo 0)
        echo "      \\"dropped_frames\\": $dropped,"
    fi
} > "$output"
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

# Of the options that the script uses, only those that drop a file from the page cache.
DD = """#!/usr/bin/env bash
[[ $* == "if="*" iflag=nocache count=0 status=none" && -e ${1#if=} ]]
echo "${1#if=}" >> "$STATE/dropped_from_page_cache"
"""

DF = """#!/usr/bin/env bash
echo Avail
cat "$STATE/free_bytes"
"""

REAL_TIME = "real_time_2160p_30fps"

RUN_ORIN_STAGES = pathlib.Path(sys.argv.pop(1)).resolve()


class OrinStagesTest(unittest.TestCase):

    def setUp(self) -> None:
        self._start_afresh()

    def _start_afresh(self) -> None:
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
        self._write_program("bin/dd", DD)
        for build in (experiment_stages.PRODUCTION, "A6b"):
            for name in ("encode_bench", "rgb_bench", "real_time_bench"):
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

    def _set_dropped_frames(self, pipeline_depth: int, frames: object, fps: int = 30) -> None:
        self._set_state(f"dropped_at_{fps}_{pipeline_depth}", str(frames))

    def _set_conditions(self, power_mode: str = rc.ORIN_POWER_MODE) -> None:
        self._set_state("conditions", f"power_mode={power_mode}\n"
                        f"cpu_clocks_khz={rc.ORIN_CPU_CLOCK_KHZ}\n"
                        f"gpu_clocks_hz={rc.ORIN_GPU_CLOCK_HZ}\n"
                        "throttling=none\ncpu_clock_changes=8 44")

    def _keep_runs(self, stage: str, count: int, name: str = "") -> list[str]:
        """Shorten a stage to its first runs with `name` in their names; returns these."""
        path = self.root / "manifest" / f"{stage}.tsv"
        lines = [line for line in path.read_text().splitlines(keepends=True)
                 if name in line.split("\t")[1]][:count]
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

    def _replayed_depths(self) -> list[str]:
        return [option.partition("=")[2] for command in self._commands()
                for option in command.split() if option.startswith("--pipeline-depth=")]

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
            [str(self.root / "builds" / first[2] / first[4]), *first[5:],
             f"--output={self.results / 'running' / 'run.json'}"]))

    def test_only_the_runs_with_a_kept_heap_get_and_record_its_setting(self) -> None:
        inherited = {"MALLOC_TOP_PAD_": "1", "GLIBC_TUNABLES": "glibc.malloc.arena_max=1"}
        [(name, value)] = rc.HEAPS["kept"].items()
        for run, variables, record in (
                ("libjxl_effort=2_heap=kept", f"{name}={value}\n", f'{{"{name}": "{value}"}}'),
                ("libjxl_effort=2_heap=default", "", "{}"),
                ("gjxl_effort=2_heap=kept", f"{name}={value}\n", f'{{"{name}": "{value}"}}'),
                ("gjxl_effort=2_heap=default", "", "{}"), ("cujpegxl", "", "{}")):
            with self.subTest(run), mock.patch.dict(os.environ, inherited):
                self._start_afresh()
                [run_name] = self._keep_runs("round_1", 1, run)
                self.assertEqual(self._run("round_1").returncode, 0)
                self.assertEqual((self.state / "heap").read_text(), variables)
                document = (self.results / "round_1" / run_name / "run.json").read_text()
                self.assertIn(f'{{\n  "metadata": {{\n    "environment": {record},\n', document)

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

    def test_real_time_stage_leaves_document_and_conditions_of_every_run(self) -> None:
        result = self._run(REAL_TIME)
        self.assertEqual(result.returncode, 0, result.stdout)
        lines = (self.root / "manifest" / f"{REAL_TIME}.tsv").read_text().splitlines()
        self.assertEqual(self._complete(REAL_TIME), {line.split("\t")[1] for line in lines})
        for run in (self.results / REAL_TIME).iterdir():
            self.assertEqual({path.name for path in run.iterdir()},
                             {"run.json", "program.log", "conditions.txt"})
        self.assertEqual(self._commands()[0], " ".join(
            [str(self.root / "builds" / "production" / "real_time_bench"),
             *lines[0].split("\t")[5:], f"--output={self.results / 'running' / 'run.json'}"]))

    def test_further_replays_use_the_smallest_depth_that_drops_no_frame_or_the_largest(
            self) -> None:
        for dropped, chosen in (((0, 0, 0), "1"), ((5, 0, 0), "2"), ((10, 20, 0), "3"),
                                ((18000, 9, 1), "3"), ((3, 0, 7), "2")):
            with self.subTest(dropped=dropped):
                for depth, frames in enumerate(dropped, start=1):
                    self._set_dropped_frames(depth, frames)
                self.assertEqual(self._run(REAL_TIME).returncode, 0)
                self.assertEqual(self._replayed_depths(),
                                 ["1", "2", "3", chosen, chosen, chosen, "1"])
                shutil.rmtree(self.results)
                (self.state / "commands").unlink()

    def test_every_target_has_its_own_depth_from_its_first_runs(self) -> None:
        self._set_dropped_frames(1, 5, fps=60)
        # In the second run at the depth that was chosen.
        self._set_state("hook", '[[ $(wc -l < "$STATE/commands") != 4 ]] || '
                        'echo 5 > "$STATE/dropped_at_120_1"')
        result = self._run("real_time_1080p_120fps", "real_time_1080p_60fps")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self._replayed_depths(), ["1", "2", "3", "1", "1", "1", "1", "1", "1",
                                                   "1", "2", "3", "2", "2", "2", "1"])

    def test_the_chosen_depth_is_the_same_after_an_interruption(self) -> None:
        self._set_dropped_frames(1, 5)
        self._set_state("hook", '[[ $(wc -l < "$STATE/commands") != 5 ]] || kill -KILL $PPID $$')
        self.assertNotEqual(self._run(REAL_TIME).returncode, 0)
        self.assertEqual(self._run(REAL_TIME).returncode, 0)
        self.assertEqual(self._replayed_depths(), ["1", "2", "3", "2", "2", "2", "2", "1"])

    def test_chooses_no_depth_without_the_number_of_dropped_frames(self) -> None:
        self._set_dropped_frames(1, 1)
        self._set_dropped_frames(2, "unknown")
        result = self._run(REAL_TIME)
        self.assertEqual(result.returncode, 1)
        self.assertIn("has no number of dropped frames", result.stdout)
        self.assertEqual(self._replayed_depths(), ["1", "2", "3"])

    def test_a_real_time_run_obeys_the_rules_of_the_timed_runs(self) -> None:
        for name, value, message in (("gpu_load", "5", "another program uses"),
                                     ("conditions", "power_mode=7W", "conditions are violated")):
            with self.subTest(name):
                before = (self.state / name).read_text()
                self._set_state(name, value)
                result = self._run(REAL_TIME)
                self.assertEqual(result.returncode, 1)
                self.assertIn(message, result.stdout)
                self.assertEqual(self._commands(), [])
                (self.state / name).write_text(before)
        self._set_state("hook", 'echo 30 > "$STATE/gpu_load"')
        self.assertEqual(self._run(REAL_TIME).returncode, 1)
        self.assertEqual(self._complete(REAL_TIME), set())
        [reason] = self._rejected_reasons()
        self.assertIn("another program used", reason)

    def test_leaves_neither_frames_nor_results_in_the_page_cache(self) -> None:
        [name] = self._keep_runs("clic", 1)
        self.assertEqual(self._run("clic").returncode, 0)
        dropped = (self.state / "dropped_from_page_cache").read_text().splitlines()
        self.assertIn("clic/a.nv12", dropped)
        self.assertIn(str(self.results / "clic" / name / "frame.jxl"), dropped)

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
