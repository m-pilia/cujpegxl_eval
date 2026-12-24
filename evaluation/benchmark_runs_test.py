# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest
from unittest import mock

import benchmark_runs
import prepared_inputs
import run_configuration as rc
import testing_inputs
from benchmark_runs import Encoder


class BenchmarkRunsTest(unittest.TestCase):

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.inputs = pathlib.Path(temporary.name) / "inputs"
        testing_inputs.write_inputs(self.inputs)

    def _timed(self, machine: str) -> dict[str, benchmark_runs.Run]:
        runs = benchmark_runs.timed_runs(machine, self.inputs)
        by_name = {run.name: run for run in runs}
        self.assertEqual(len(by_name), len(runs))
        return by_name

    def test_saving_runs_encode_every_frame_once_per_setting_grouped_by_size(self) -> None:
        frames = prepared_inputs.load_frames(self.inputs, "clic", "nv12")
        runs = benchmark_runs.saving_runs(Encoder("cujpegxl"), (0.5, 4.0), frames)
        self.assertEqual([(run.name, [file.path for file in run.files]) for run in runs],
                         [("cujpegxl_distance=0.5_6x4", ["clic/a.nv12", "clic/c.nv12"]),
                          ("cujpegxl_distance=0.5_8x2", ["clic/b.nv12"]),
                          ("cujpegxl_distance=4.0_6x4", ["clic/a.nv12", "clic/c.nv12"]),
                          ("cujpegxl_distance=4.0_8x2", ["clic/b.nv12"])])
        self.assertEqual(runs[1].options,
                         ("--codec=cujpegxl", "--dims=8x2", "--dataset=clic", "--distance=0.5",
                          "--matrix=bt709", "--range=full", "--siting=center"))

    def test_a_round_times_all_codecs_at_all_settings_and_resolutions(self) -> None:
        # cujpegxl at 4 depths, nvJPEG with 2 kinds of tables, nvJPEG2000, and 7 efforts each
        # of libjxl and gjxl; 4 rate settings; 2 resolutions. 7 efforts each of libjxl and gjxl
        # with the default heap; 2 resolutions.
        self.assertEqual(len(self._timed(rc.ORIN)), (4 + 2 + 1 + 7 + 7) * 4 * 2 + 2 * 7 * 2)
        # NVENC with 2 codecs, 3 presets and 2 modes, in several runs.
        nvenc_runs = rc.NVENC_ROUNDS // rc.ROUNDS
        self.assertEqual(len(self._timed(rc.RTX_5060)),
                         (4 + 2 + 1 + 7 + 7 + nvenc_runs * 2 * 3 * 2) * 4 * 2 + 2 * 7 * 2)

    def test_timed_options_of_each_codec(self) -> None:
        runs = self._timed(rc.GTX_1080_TI)
        long_run = ("--min-warmup-seconds=10", "--min-seconds=20")
        for name, program, options in (
                ("cujpegxl_pipeline-depth=2_distance=1.0_1920x1080", "encode_bench",
                 ("--pipeline-depth=2", "--distance=1.0", "--matrix=bt709", "--range=limited",
                  "--siting=left", *long_run)),
                ("nvjpeg_huffman=default_quality=44_3840x2160", "encode_bench",
                 ("--huffman=default", "--quality=44", *long_run)),
                ("libjxl_effort=7_heap=kept_distance=0.5_3840x2160", "rgb_bench",
                 ("--effort=7", "--distance=0.5", "--warmup=3", "--iterations=3")),
                ("gjxl_effort=1_heap=kept_distance=4.0_3840x2160", "rgb_bench",
                 ("--effort=1", "--distance=4.0", "--min-warmup-seconds=10", "--iterations=3"))):
            with self.subTest(name):
                self.assertEqual(runs[name].program, program)
                self.assertEqual(runs[name].options[3:], options)

    def test_only_timed_runs_of_libjxl_and_gjxl_change_the_heap(self) -> None:
        for machine in rc.GPU_NAMES:
            runs = self._timed(machine)
            changed = {name for name, run in runs.items() if run.encoder.environment}
            self.assertEqual(changed, {
                f"{codec}_effort={effort}_heap=kept_distance={distance}_{size}"
                for codec in ("libjxl", "gjxl")
                for effort in range(1, 8) for distance in (0.5, 1.0, 2.0, 4.0)
                for size in ("3840x2160", "1920x1080")})
            self.assertEqual({name for name in runs if "heap" in name} - changed, {
                f"{codec}_effort={effort}_heap=default_distance=1.0_{size}"
                for codec in ("libjxl", "gjxl")
                for effort in range(1, 8) for size in ("3840x2160", "1920x1080")})
        frames = prepared_inputs.load_frames(self.inputs, "clic", "rgb")
        for codec in ("libjxl", "gjxl"):
            [run, _] = benchmark_runs.saving_runs(Encoder(codec, {"effort": 1}), (1.0,), frames)
            self.assertEqual((run.name, run.encoder.environment),
                             (f"{codec}_effort=1_distance=1.0_6x4", {}))

    def test_runs_with_either_heap_differ_in_nothing_else(self) -> None:
        runs = self._timed(rc.ORIN)
        for codec in ("libjxl", "gjxl"):
            kept, default = (runs[f"{codec}_effort=3_heap={heap}_distance=1.0_1920x1080"]
                             for heap in ("kept", "default"))
            self.assertEqual((kept.program, kept.options, kept.frames),
                             (default.program, default.options, default.frames))
            self.assertNotEqual(kept.curve, default.curve)

    def test_gjxl_has_one_untimed_pass_on_the_orin(self) -> None:
        run = self._timed(rc.ORIN)["gjxl_effort=1_heap=kept_distance=4.0_3840x2160"]
        self.assertEqual(run.options[-2:], ("--warmup=3", "--iterations=3"))

    def test_timed_options_of_nvenc(self) -> None:
        runs = self._timed(rc.RTX_5060)
        intra = runs["nvenc-hevc_preset=4_mode=intra_qp=19_1920x1080"]
        self.assertEqual(intra.options[3:], ("--preset=4", "--mode=intra", "--qp=19",
                                             "--min-warmup-seconds=10", "--min-seconds=20"))
        self.assertEqual(intra.frames.input_name, "uvg_f_1080p")
        inter = runs["nvenc-av1_preset=1_mode=inter_qp=39_3840x2160"]
        self.assertEqual(inter.options[3:], ("--preset=1", "--mode=inter", "--qp=39",
                                             "--sequence-frames=120", "--sequence-warmup=30",
                                             "--min-warmup-seconds=10"))
        self.assertEqual(inter.frames.input_name, "uvg_v_2160p")

    def test_the_rounds_repeat_only_nvenc_equally_often(self) -> None:
        for further_runs in (0, 1, 2):
            with mock.patch.object(rc, "NVENC_ROUNDS", (1 + further_runs) * rc.ROUNDS):
                runs = self._timed(rc.RTX_5060)
            first_runs = {name: run for name, run in runs.items() if "_run=" not in name}
            self.assertEqual({name: run for name, run in runs.items() if name not in first_runs}, {
                f"{name}_run={number}": dataclasses.replace(run, name=f"{name}_run={number}")
                for name, run in first_runs.items() if name.startswith("nvenc")
                for number in range(2, 2 + further_runs)})

    def test_unequal_numbers_of_nvenc_runs_in_the_rounds_are_refused(self) -> None:
        for count in (rc.ROUNDS - 1, 2 * rc.ROUNDS + 2):
            with (mock.patch.object(rc, "NVENC_ROUNDS", count),
                  self.assertRaisesRegex(ValueError, f"{count} runs of NVENC")):
                self._timed(rc.RTX_5060)

    def test_videos_have_one_curve_per_encoder_and_sequence(self) -> None:
        frames = prepared_inputs.load_frames(self.inputs, "uvg_v_2160p", "nv12")
        encoder = Encoder("nvenc-av1", {"preset": 7, "mode": "intra", "spatial-aq": True})
        runs = benchmark_runs.video_runs(encoder, frames)
        self.assertEqual({run.curve for run in runs},
                         {"nvenc-av1_preset=7_mode=intra_spatial-aq_x",
                          "nvenc-av1_preset=7_mode=intra_spatial-aq_y"})
        self.assertEqual(len(runs), 2 * len(rc.LADDERS["nvenc-av1"].settings))
        self.assertIn("--spatial-aq", runs[0].options)
        self.assertEqual([file.path for file in runs[0].files],
                         ["uvg_v_2160p/x_f0.nv12", "uvg_v_2160p/x_f1.nv12",
                          "uvg_v_2160p/x_f2.nv12"])

    def test_an_inter_run_writes_one_bitstream_per_sequence(self) -> None:
        frames = prepared_inputs.load_frames(self.inputs, "uvg_v_2160p", "nv12")
        bitstream_frames = {
            mode: benchmark_runs.video_runs(Encoder("nvenc-hevc", {"preset": 1, "mode": mode}),
                                            frames)[0].frames_per_bitstream
            for mode in ("intra", "inter")}
        self.assertEqual(bitstream_frames, {"intra": 1, "inter": 3})

    def test_options_of_the_real_time_runs(self) -> None:
        for resolution, dims, fps in (("2160p", "3840x2160", 30), ("1080p", "1920x1080", 60)):
            target = rc.RealTimeTarget(resolution, fps)
            runs = benchmark_runs.real_time_runs(self.inputs, target)
            video, noise = f"uvg_r_{resolution}", f"noise_{resolution}"
            self.assertEqual([run.name for run in runs], [
                f"{video}_fps={fps}_pipeline-depth=1_distance=1.0",
                f"{video}_fps={fps}_pipeline-depth=2_distance=1.0",
                f"{video}_fps={fps}_pipeline-depth=3_distance=1.0",
                f"{video}_fps={fps}_pipeline-depth=chosen_distance=0.5",
                f"{video}_fps={fps}_pipeline-depth=chosen_distance=3.0",
                f"{noise}_fps={fps}_pipeline-depth=chosen_distance=0.5",
                f"{video}_fps={fps}_pipeline-depth=1_copies-only_distance=1.0"])
            pace = (f"--fps={fps}", "--warmup-seconds=10", "--seconds=600",
                    "--tegrastats-interval-ms=100")
            self.assertEqual(runs[4].options,
                             (f"--dims={dims}", f"--dataset={video}", "--pipeline-depth=chosen",
                              "--distance=3.0", "--matrix=bt709", "--range=limited",
                              "--siting=left", *pace))
            self.assertEqual(runs[5].options,
                             (f"--dims={dims}", f"--dataset={noise}", "--pipeline-depth=chosen",
                              "--distance=0.5", "--matrix=bt709", "--range=full",
                              "--siting=center", *pace))
            self.assertIn("--copies-only", runs[-1].options)
            self.assertEqual({run.program for run in runs}, {"real_time_bench"})

    def test_the_chosen_depth_can_run_several_times_with_the_same_options(self) -> None:
        target = rc.RealTimeTarget("1080p", 120, runs_at_chosen_depth=3)
        runs = {run.name: run for run in benchmark_runs.real_time_runs(self.inputs, target)}
        self.assertEqual(len(runs), 9)
        name = "uvg_r_1080p_fps=120_pipeline-depth={}_distance=1.0"
        second, third = (runs[f"{name.format('chosen')}_run={number}"] for number in (2, 3))
        self.assertEqual(second.options, third.options)
        self.assertEqual([option.replace("=chosen", "=2") for option in second.options],
                         list(runs[name.format(2)].options))

    def test_rounds_have_the_same_runs_in_different_but_fixed_orders(self) -> None:
        runs = list(self._timed(rc.ORIN).values())
        rounds = benchmark_runs.shuffled_rounds(runs)
        self.assertEqual(len(rounds), rc.ROUNDS)
        orders = {tuple(run.name for run in shuffled) for shuffled in (runs, *rounds)}
        self.assertEqual(len(orders), rc.ROUNDS + 1)
        self.assertEqual({tuple(sorted(order)) for order in orders},
                         {tuple(sorted(run.name for run in runs))})
        self.assertEqual(rounds, benchmark_runs.shuffled_rounds(runs))


if __name__ == "__main__":
    unittest.main()
