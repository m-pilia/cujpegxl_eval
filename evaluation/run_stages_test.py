# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Runs stages with stand-ins for the benchmark programs, nvidia-smi and the CPU load."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import itertools
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from typing import Iterator
from unittest import mock

import experiment_stages
import run_configuration as rc
import run_results
import run_stages
import testing_inputs
import testing_programs
import timing_conditions
from programs import Programs
from run_results import ResultsError, RunDisturbed, RunRejected


class StagesTest(unittest.TestCase):

    # Few rate settings, as every encode starts a program.
    LADDER_DISTANCES = rc.TIMED_DISTANCES

    def setUp(self) -> None:
        self._start_afresh()

    def _start_afresh(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name).resolve()
        self.inputs = self.root / "inputs"
        self.tools = self.root / "tools"
        self.results = self.root / "results"
        proc_stat = self.root / "stat"
        proc_stat.write_text("cpu 0 0 0 1000 0 0 0 0 0 0\n")
        self.timing = timing_conditions.Settings(
            proc_stat=proc_stat, lock_name=f"test_{self.root.name}",
            idle_sample_interval_seconds=0.01, idle_timeout_seconds=0, idle_after_run_seconds=0.1,
            largest_log_gap_seconds=1)
        ladders = mock.patch.dict(rc.LADDERS, {
            codec: dataclasses.replace(ladder, by_distance={
                distance: ladder.by_distance[distance] for distance in self.LADDER_DISTANCES})
            for codec, ladder in rc.LADDERS.items()})
        ladders.start()
        self.addCleanup(ladders.stop)
        testing_inputs.write_inputs(self.inputs)
        self._use_machine(rc.RTX_5060)
        path = mock.patch.dict(os.environ, PATH=f"{self.root / 'bin'}:{os.environ['PATH']}")
        path.start()
        self.addCleanup(path.stop)

    def _use_machine(self, machine: str) -> None:
        testing_programs.write_tools(self.tools, machine)
        testing_programs.write_nvidia_smi(self.root / "bin", machine)

    def _set_hook(self, code: str) -> None:
        (self.tools / "hook.py").write_text(code)

    def _arguments(self, *stages: str) -> list[str]:
        return [f"--inputs={self.inputs}", f"--tools={self.tools}", f"--results={self.results}",
                f"--datasets-root={self.root / 'datasets'}", *stages]

    def _run(self, *stages: str) -> tuple[int, str]:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = run_stages.main(self._arguments(*stages), self.timing)
        return status, output.getvalue()

    def _complete(self, stage: str) -> set[str]:
        return {path.name for path in (self.results / stage).glob("*")}

    def _names(self, stage: str, machine: str = rc.RTX_5060) -> set[str]:
        return {run.name for run in experiment_stages.stages(machine, self.inputs)[stage]().runs}

    def _rejected_reasons(self) -> list[str]:
        return [path.read_text() for path in self.results.glob("rejected/**/reason.txt")]


class SavingStagesTest(StagesTest):

    LADDER_DISTANCES = (1.0,)

    def test_a_stage_leaves_document_and_bitstreams_of_every_run(self) -> None:
        self._use_machine(rc.GTX_1080_TI)
        status, output = self._run("libjxl_e1")
        self.assertEqual(status, 0, output)
        self.assertEqual(self._complete("libjxl_e1"), self._names("libjxl_e1", rc.GTX_1080_TI))
        self.assertEqual({path.name for path in
                          (self.results / "libjxl_e1/libjxl_effort=1_distance=1.0_3840x2160"
                           ).iterdir()}, {"run.json", "0.bitstream", "1.bitstream", "2.bitstream"})

    def test_complete_runs_are_not_repeated(self) -> None:
        self._run("clic_rgb")
        [missing, *kept] = sorted((self.results / "clic_rgb").iterdir())
        times = {path: path.stat().st_mtime_ns for path in kept}
        missing.rename(self.root / "elsewhere")
        self.assertEqual(self._run("clic_rgb")[0], 0)
        self.assertTrue(missing.exists())
        self.assertEqual({path: path.stat().st_mtime_ns for path in kept}, times)

    def test_a_failed_program_ends_the_stage_and_is_kept_with_its_output(self) -> None:
        self._set_hook("if options['codec'] == 'gjxl': sys.exit('no memory')")
        status, output = self._run("clic_rgb")
        self.assertEqual(status, 1)
        self.assertIn("status 1", output)
        [log] = self.results.glob("rejected/clic_rgb/*/program.log")
        self.assertEqual(log.read_text(), "no memory\n")
        self.assertFalse([name for name in self._complete("clic_rgb") if name.startswith("gjxl")])

    def test_runs_that_are_not_as_expected_are_rejected(self) -> None:
        for reason, hook in (
                ("has no build stamp", "stamp = None"),
                ("has no build stamp of cujpegxl_eval",
                 "del stamp['STABLE_CUJPEGXL_EVAL_COMMIT']"),
                ("is a build of A6b", "stamp['STABLE_CUJPEGXL_VARIANT'] = 'A6b'"),
                ("a machine with the GPU", "gpu = 'Orin'"),
                ("has another command", "sys.argv.insert(1, '--distance=9.0')"),
                ("the frames are not those",
                 "pathlib.Path(inputs[0]).write_text('changed')"),
                ("one bitstream for every frame", "options['mode'] = 'inter'")):
            with self.subTest(reason):
                self._start_afresh()
                self._set_hook(hook)
                status, output = self._run("clic_rgb")
                self.assertEqual(status, 1)
                self.assertIn(reason, output)
                self.assertIn(reason, self._rejected_reasons()[0])

    def test_another_program_input_or_setting_is_refused_on_resume(self) -> None:
        def change_program() -> None:
            (self.tools / "benchmark/rgb_bench.runfiles/library.so").write_text("other")

        def change_input() -> None:
            for name in ("a", "b", "c"):
                (self.inputs / "clic" / f"{name}.original-rgb").write_text("other")
            manifest = self.inputs / "clic" / "manifest.json"
            manifest.write_text(manifest.read_text().replace('"sha256": "', '"sha256": "0'))

        def remove_setting() -> None:
            ladder = dataclasses.replace(rc.LADDERS["gjxl"], lowest=9.0)
            patch = mock.patch.dict(rc.LADDERS, gjxl=ladder)
            patch.start()
            self.addCleanup(patch.stop)

        for reason, change in (("another program rgb bench", change_program),
                               ("the frames are not those", change_input),
                               ("is not part of the stage", remove_setting)):
            with self.subTest(reason):
                self._start_afresh()
                self.assertEqual(self._run("clic_rgb")[0], 0)
                change()
                status, output = self._run("clic_rgb")
                self.assertEqual(status, 1)
                self.assertIn(reason, output)

    def test_a_full_disk_has_its_own_status(self) -> None:
        with mock.patch("shutil.disk_usage", return_value=mock.Mock(free=10**9)):
            self.assertEqual(self._run("clic_rgb")[0], 3)
        self.assertFalse(self._complete("clic_rgb"))
        self.assertEqual(self._run("clic_rgb")[0], 0)

    def test_a_killed_driver_leaves_no_incomplete_result_and_can_continue(self) -> None:
        started = self.root / "started"
        self._set_hook(f"import os, time\npathlib.Path({str(started)!r}).write_text(str("
                       "os.getpid()))\ntime.sleep(60)")
        driver = subprocess.Popen(
            [sys.executable, "-c", f"import sys; sys.path[:] = {sys.path!r}; import run_stages; "
             "import timing_conditions; run_stages.main(sys.argv[1:], timing_conditions.Settings("
             f"lock_name={self.timing.lock_name!r}))", *self._arguments("clic_rgb")],
            stdout=subprocess.DEVNULL)
        while not started.exists() or not started.read_text():
            self.assertIsNone(driver.poll())
            time.sleep(0.01)
        driver.kill()
        driver.wait()
        self.assertFalse(self._complete("clic_rgb"))

        # The program goes on without the driver, and could disturb the runs of another one.
        self.assertIn("another program is writing", self._run("clic_rgb")[1])

        for process in pathlib.Path("/proc").glob("[0-9]*"):
            with contextlib.suppress(OSError):
                if str(self.tools).encode() in (process / "cmdline").read_bytes():
                    os.kill(int(process.name), signal.SIGKILL)
        self._set_hook("")
        deadline = time.monotonic() + 10
        while self._run("clic_rgb")[0] != 0:
            self.assertLess(time.monotonic(), deadline)
        self.assertEqual(self._complete("clic_rgb"), self._names("clic_rgb"))

    def test_an_unknown_machine_or_stage_is_refused(self) -> None:
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self._run("libjxl_e1")
        testing_programs.write_nvidia_smi(self.root / "bin", rc.ORIN)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self._run("clic_rgb")


class ScoringStageTest(StagesTest):

    def _start_afresh(self) -> None:
        super()._start_afresh()
        presets = mock.patch.object(rc, "NVENC_PRESETS", (1,))
        presets.start()
        self.addCleanup(presets.stop)

    def test_a_curve_keeps_documents_and_scores_but_no_bitstreams(self) -> None:
        status, output = self._run("uvg_v")
        self.assertEqual(status, 0, output)
        self.assertEqual(self._complete("uvg_v"), {
            run.curve
            for run in experiment_stages.stages(rc.RTX_5060, self.inputs)["uvg_v"]().runs})
        files = {str(path.relative_to(self.results / "uvg_v"))
                 for path in (self.results / "uvg_v").glob("nvenc-av1_preset=1_mode=inter_x/**/*")
                 if path.is_file()}
        self.assertEqual(files, {
            *(f"nvenc-av1_preset=1_mode=inter_x/scores_{number}.json" for number in (1, 2)),
            *(f"nvenc-av1_preset=1_mode=inter_x/nvenc-av1_preset=1_mode=inter_qp={qp}"
              "_3840x2160_x/run.json" for qp in rc.LADDERS["nvenc-av1"].settings)})
        self.assertEqual(self._run("uvg_v")[0], 0)

    def test_scores_that_are_not_as_expected_are_rejected(self) -> None:
        for hook, reason in (
                ("rows.pop()", "not one score for each frame"),
                ("import atexit, os; atexit.register(os._exit, 1)", "ended with status 1"),
                ('settings["stamp"]["STABLE_CUJPEGXL_COMMIT"] = "other"', "from the commit other"),
                ('args.matrix = "other"', "another colour description")):
            with self.subTest(reason):
                (self.tools / "scoring_hook.py").write_text(hook)
                status, output = self._run("uvg_v")
                self.assertEqual(status, 1)
                self.assertIn(reason, output)
                self.assertFalse(self._complete("uvg_v"))


class RoundsTest(StagesTest):

    def _time(self, count: int = 1, machine: str = rc.GTX_1080_TI,
              encoders: tuple[str, ...] = ("",), name: str = "round_1") -> list[str]:
        """Run the first runs of a round of each encoder, by their names; returns the names."""
        stage = experiment_stages.stages(machine, self.inputs)[name]()
        stage = dataclasses.replace(
            stage, runs=[run for encoder in encoders
                         for run in [run for run in stage.runs
                                     if run.name.startswith(encoder)][:count]])
        with (run_results.ResultsDirectory(self.results) as results,
              contextlib.redirect_stdout(io.StringIO())):
            runner = run_stages.StageRunner(machine, self.inputs, None, Programs(self.tools),
                                            results, self.timing)
            runner.check(name, stage)
            runner.run(name, stage)
        return [run.name for run in stage.runs]


class TimedStagesTest(RoundsTest):

    def _start_afresh(self) -> None:
        super()._start_afresh()
        self._use_machine(rc.GTX_1080_TI)

    def _disturb_once(self, code: str) -> None:
        marker = self.root / "disturbed"
        self._set_hook(f"if not pathlib.Path({str(marker)!r}).exists():\n"
                       f"    pathlib.Path({str(marker)!r}).touch()\n    {code}")

    def test_a_run_leaves_document_conditions_and_log(self) -> None:
        for name in self._time(3):
            self.assertEqual({path.name for path in (self.results / "round_1" / name).iterdir()},
                             {"run.json", "conditions.json", "nvidia_smi.csv"})

    def test_what_is_logged_depends_on_the_encoder_and_the_machine(self) -> None:
        light = {"timestamp", "temperature.gpu", "clocks_event_reasons.active"}
        encoders = ("libjxl", "gjxl", "cujpegxl", "nvjpeg")
        for machine, encoders in ((rc.RTX_5060, (*encoders, "nvenc")), (rc.GTX_1080_TI, encoders)):
            with self.subTest(machine):
                self._start_afresh()
                self._use_machine(machine)
                for name in self._time(1, machine, encoders):
                    log = self.results / "round_1" / name / "nvidia_smi.csv"
                    columns = set(log.read_text().splitlines()[0].split(", "))
                    if machine == rc.RTX_5060 and name.startswith("libjxl"):
                        self.assertEqual(columns, light)
                    else:
                        self.assertLess(light | {"clocks.current.sm", "clocks.current.video",
                                                 "power.draw"}, columns)
                    self.assertEqual("utilization.encoder" in columns, name.startswith("nvenc"))

    def test_a_log_with_other_columns_is_refused_on_resume(self) -> None:
        [name] = self._time(1)
        log = self.results / "round_1" / name / "nvidia_smi.csv"
        log.write_text(log.read_text().replace("temperature.gpu", "temperature.memory"))
        with self.assertRaisesRegex(ResultsError, "nvidia-smi logged .*temperature.memory"):
            self._time(1)

    def test_only_the_runs_with_a_kept_heap_get_and_record_its_setting(self) -> None:
        self._set_hook("import os\npathlib.Path(options['output']).with_name('heap.json')"
                       ".write_text(json.dumps({name: value for name, value in os.environ.items()"
                       " if name.startswith(('MALLOC_', 'GLIBC_'))}))")
        inherited = {"MALLOC_TOP_PAD_": "1", "GLIBC_TUNABLES": "glibc.malloc.arena_max=1"}
        encoders = {"libjxl_effort=2_heap=kept": rc.HEAPS["kept"],
                    "libjxl_effort=2_heap=default": {},
                    "gjxl_effort=2_heap=kept": rc.HEAPS["kept"],
                    "gjxl_effort=2_heap=default": {}, "cujpegxl": {}}
        with mock.patch.dict(os.environ, inherited):
            names = self._time(encoders=tuple(encoders))
        for name, expected in zip(names, encoders.values(), strict=True):
            with self.subTest(name):
                directory = self.results / "round_1" / name
                self.assertEqual(json.loads((directory / "heap.json").read_text()), expected)
                document = json.loads((directory / "run.json").read_text())
                self.assertEqual(document["metadata"]["environment"], expected)

    def test_a_run_with_another_heap_than_its_name_says_is_refused_on_resume(self) -> None:
        [name] = self._time(encoders=("libjxl_effort=2_heap=kept",))
        path = self.results / "round_1" / name / "run.json"
        document = json.loads(path.read_text())
        document["metadata"]["environment"] = {}
        path.write_text(json.dumps(document))
        with self.assertRaisesRegex(ResultsError, "other environment variables"):
            self._time(encoders=("libjxl_effort=2_heap=kept",))

    def test_a_run_that_is_always_disturbed_ends_the_stage(self) -> None:
        for reason, state in (("ended before the program", {"log_samples": 1, "log_ends": True}),
                              ("logs nothing", {"log_samples": 0, "log_ends": True}),
                              ("nvidia-smi logged", {"not_logged": "temperature.gpu"})):
            with self.subTest(reason):
                self._start_afresh()
                testing_programs.write_nvidia_smi(self.root / "bin", rc.GTX_1080_TI, **state)
                self._set_hook("import time; time.sleep(0.3)")
                with self.assertRaisesRegex(RunDisturbed, reason):
                    self._time()
                self.assertFalse(self._complete("round_1"))
                self.assertEqual(len(self._rejected_reasons()), 3)

    def test_a_run_with_a_silent_log_is_kept_apart_and_repeated(self) -> None:
        testing_programs.write_nvidia_smi(self.root / "bin", rc.GTX_1080_TI, log_samples=1)
        self._disturb_once("import time; time.sleep(1.2)")
        [name] = self._time()
        self.assertEqual(self._complete("round_1"), {name})
        [reason] = self._rejected_reasons()
        self.assertIn("logged nothing for", reason)

    def test_a_busy_or_unreadable_gpu_prevents_a_run(self) -> None:
        for utilization in ("50", "[Unknown Error]"):
            with self.subTest(utilization):
                testing_programs.write_nvidia_smi(self.root / "bin", rc.GTX_1080_TI, utilization)
                with self.assertRaisesRegex(ResultsError, "another program uses"):
                    self._time()
        self.assertFalse(self._complete("round_1"))

    @contextlib.contextmanager
    def _other_programs(self, cpu_percent: int) -> Iterator[None]:
        ended = threading.Event()

        def use_cpu() -> None:
            # So many ticks that the CPU time of this program does not matter.
            for step in itertools.count(1):
                partial = self.timing.proc_stat.with_suffix(".part")
                partial.write_text(f"cpu {step * cpu_percent * 1000} 0 0 "
                                   f"{step * (100 - cpu_percent) * 1000} 0 0 0 0 0 0\n")
                partial.replace(self.timing.proc_stat)
                if ended.wait(0.01):
                    return

        thread = threading.Thread(target=use_cpu)
        thread.start()
        try:
            yield
        finally:
            ended.set()
            thread.join()

    def test_a_busy_cpu_prevents_a_run(self) -> None:
        with (self._other_programs(cpu_percent=8),
              self.assertRaisesRegex(ResultsError, "another program uses")):
            self._time()
        self.assertFalse(self._complete("round_1"))
        with self._other_programs(cpu_percent=2):
            [name] = self._time()
        self.assertEqual(self._complete("round_1"), {name})

    def test_a_run_that_leaves_the_machine_in_use_is_rejected(self) -> None:
        self._set_hook(testing_programs.set_gpu_value(self.root / "bin", "utilization.gpu", "50"))
        with self.assertRaisesRegex(ResultsError, "another program uses"):
            self._time()
        self.assertFalse(self._complete("round_1"))
        [reason] = self._rejected_reasons()
        self.assertIn("after the run", reason)

    def test_two_drivers_do_not_time_at_once(self) -> None:
        with timing_conditions.only_timed_runs(self.timing.lock_name):
            with self.assertRaisesRegex(ResultsError, "another program does timed runs"):
                self._time()
        self._time()

    def test_files_are_not_saved_next_to_timed_runs(self) -> None:
        with timing_conditions.only_timed_runs(self.timing.lock_name):
            status, output = self._run("uvg_f")
        self.assertEqual(status, 1)
        self.assertIn("another program does timed runs", output)
        self.assertFalse(self._complete("uvg_f"))

    def test_a_failing_query_of_the_gpu_after_a_run_disturbs_it(self) -> None:
        gpu = self.root / "bin" / "gpu"
        self._disturb_once(f"import shutil; shutil.rmtree({str(gpu)!r})")
        with self.assertRaisesRegex(RunDisturbed, "nvidia-smi ended with status 1"):
            self._time()
        [reason] = self._rejected_reasons()
        self.assertIn("nvidia-smi ended with status 1", reason)

    def test_a_changed_machine_is_refused(self) -> None:
        self._time(1)
        with mock.patch("platform.release", return_value="another kernel"):
            with self.assertRaisesRegex(ResultsError, "another machine state"):
                self._time(2)

    def test_a_machine_that_changes_during_a_run_disturbs_it(self) -> None:
        self._set_hook(testing_programs.set_gpu_value(self.root / "bin", "driver_version", "2"))
        with self.assertRaisesRegex(ResultsError, "another machine state"):
            self._time()
        [reason] = self._rejected_reasons()
        self.assertIn("the state of the machine changed", reason)

    def test_incomplete_passes_are_rejected(self) -> None:
        self._set_hook("encodes.pop()")
        with self.assertRaisesRegex(RunRejected, "whole passes"):
            self._time()


class LockedClockTest(RoundsTest):

    def _set_sm_clock(self, clock: str, machine: str = rc.RTX_5060) -> None:
        testing_programs.write_nvidia_smi(self.root / "bin", machine, sm_clock=clock)

    def _time_rtx_5060(self, *encoders: str, count: int = 1, name: str = "round_1") -> list[str]:
        return self._time(count, rc.RTX_5060, encoders, name)

    def _clock_checks(self) -> list[str]:
        return sorted(path.name.partition(".")[0]
                      for path in (self.results / "clock_checks").glob("*"))

    def test_without_the_lock_no_run_starts_and_the_user_is_told_what_to_do(self) -> None:
        self._set_sm_clock("1500 MHz")
        status, output = self._run("round_1")
        self.assertEqual(status, 1)
        for text in ("not locked at 2700 MHz", "1500", "administrator",
                     "nvidia-smi -lgc 2700,2700", "same arguments"):
            self.assertIn(text, output)
        self.assertFalse(self._complete("round_1"))
        self.assertFalse(self._clock_checks())
        [reason] = self._rejected_reasons()
        self.assertIn("not locked", reason)

    def test_the_lock_is_checked_at_every_start_and_in_every_round(self) -> None:
        for count, name, checks in (
                (1, "round_1", ["round_1"]),
                # Nothing is missing.
                (1, "round_1", ["round_1"]),
                (2, "round_1", ["round_1", "round_1"]),
                (1, "round_2", ["round_1", "round_1", "round_2"])):
            self._time_rtx_5060("cujpegxl", count=count, name=name)
            self.assertEqual(self._clock_checks(), checks)

    def test_the_lock_and_the_clocks_are_recorded(self) -> None:
        nvenc, other = self._time_rtx_5060("nvenc", "cujpegxl")
        self.assertEqual(json.loads((self.results / "locked_clock.json").read_text()),
                         {"set_mhz": 2700})
        [check] = (self.results / "clock_checks").iterdir()
        clocks = {"clocks.current.sm": [2692, 2692], "clocks.current.video": [2332, 2332]}
        for directory, expected in ((check, clocks), (self.results / "round_1" / nvenc, clocks),
                                    (self.results / "round_1" / other, None)):
            with self.subTest(directory.name):
                conditions = json.loads((directory / "conditions.json").read_text())
                self.assertEqual(conditions.get("locked_clocks_mhz"), expected)

    def test_a_lost_lock_ends_the_round_at_the_next_run_of_nvenc(self) -> None:
        # The log next to the encodes of the check has already started then.
        self._set_hook(testing_programs.set_gpu_value(self.root / "bin", "clocks.current.sm",
                                                      "1500 MHz"))
        encoders = ("cujpegxl", "nvenc-hevc_preset=4_mode=inter", "nvenc-av1")
        with self.assertRaisesRegex(timing_conditions.ClockNotLocked, "2700 MHz"):
            self._time_rtx_5060(*encoders)
        [complete] = self._complete("round_1")
        self.assertTrue(complete.startswith("cujpegxl"))
        [reason] = self._rejected_reasons()
        self.assertIn("1500 to 1500 MHz", reason)

        self._set_hook("")
        self._set_sm_clock("2692 MHz")
        names = self._time_rtx_5060(*encoders)
        self.assertEqual(self._complete("round_1"), set(names))

    def test_a_present_run_of_nvenc_without_the_lock_is_refused(self) -> None:
        [name] = self._time_rtx_5060("nvenc")
        log = self.results / "round_1" / name / "nvidia_smi.csv"
        log.write_text(log.read_text().replace("2692 MHz", "1500 MHz"))
        with self.assertRaisesRegex(ResultsError, "not a result of the stage.*not locked"):
            self._time_rtx_5060("nvenc")

    def test_only_timed_runs_on_the_rtx_5060_need_the_lock(self) -> None:
        self._set_sm_clock("1500 MHz")
        self.assertEqual(self._run("clic_rgb")[0], 0)

        self._use_machine(rc.GTX_1080_TI)
        self._set_sm_clock("1500 MHz", rc.GTX_1080_TI)
        self.results = self.root / "other_results"
        [name] = self._time()
        self.assertEqual(self._complete("round_1"), {name})
        self.assertFalse(self._clock_checks())
        self.assertFalse((self.results / "locked_clock.json").exists())


if __name__ == "__main__":
    unittest.main()
