# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pathlib
import tempfile
import unittest

import experiment_stages
import run_configuration as rc
import testing_inputs


class ExperimentStagesTest(unittest.TestCase):

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        inputs = pathlib.Path(temporary.name)
        testing_inputs.write_inputs(inputs)
        self.stages = {
            machine: {name: stage() for name, stage
                      in experiment_stages.stages(machine, inputs).items()}
            for machine in rc.GPU_NAMES}

    def test_runs_of_a_stage_have_different_names(self) -> None:
        for machine, stages in self.stages.items():
            for name, stage in stages.items():
                with self.subTest(machine=machine, stage=name):
                    self.assertEqual(len({run.name for run in stage.runs}), len(stage.runs))

    def test_encoders_and_number_of_rate_settings_of_the_saved_files(self) -> None:
        def curves(machine: str, stage: str) -> dict[str, int]:
            """The number of rate settings of each encoder."""
            settings: dict[str, set[str]] = {}
            for run in self.stages[machine][stage].runs:
                option = f"--{run.encoder.ladder.option}="
                settings.setdefault(run.curve, set()).update(
                    argument for argument in run.options if argument.startswith(option))
            return {curve: len(values) for curve, values in settings.items()}

        def jpeg_xl(codecs: tuple[str, ...], efforts: range) -> dict[str, int]:
            return {f"{codec}_effort={effort}": 10 for codec in codecs for effort in efforts}

        other_codecs = {"cujpegxl": 9, "nvjpeg_huffman=optimized": 9, "nvjpeg2000": 9}
        for stage in ("clic", "jpeg_ai"):
            self.assertEqual(curves(rc.RTX_5060, stage),
                             {**other_codecs, **jpeg_xl(("libjxl", "gjxl"), range(1, 10))})
            self.assertEqual(curves(rc.ORIN, stage), {"cujpegxl": 9})
        self.assertEqual(curves(rc.RTX_5060, "clic_rgb"), {
            "cujpegxl_format=rgb8": 9, "libjxl_effort=7": 10, "gjxl_effort=1": 10,
            "gjxl_effort=7": 10})
        self.assertEqual(curves(rc.RTX_5060, "uvg_f"),
                         {"cujpegxl": 9, **jpeg_xl(("libjxl", "gjxl"), range(1, 8))})
        self.assertEqual(curves(rc.GTX_1080_TI, "uvg_f"),
                         {"cujpegxl": 9, **jpeg_xl(("gjxl",), range(1, 8))})
        self.assertEqual(curves(rc.ORIN, "uvg_f"), {"cujpegxl": 9})
        self.assertEqual(curves(rc.ORIN, "comparison"),
                         {f"{codec}_effort={effort}": 1 for codec in ("libjxl", "gjxl")
                          for effort in (1, 7)})
        nvenc = [f"{codec}_preset={preset}_mode={mode}" for codec in ("nvenc-hevc", "nvenc-av1")
                 for preset, mode in (*((preset, mode) for preset in (1, 4, 7)
                                        for mode in ("intra", "inter")), (7, "intra_spatial-aq"))]
        self.assertEqual(curves(rc.RTX_5060, "uvg_v"), {
            f"{encoder}_{sequence}": 9 for encoder in (*other_codecs, *nvenc)
            for sequence in testing_inputs.SEQUENCES})

    def test_every_round_has_its_own_order(self) -> None:
        for machine, stages in self.stages.items():
            orders = {tuple(run.name for run in stage.runs) for stage in stages.values()
                      if stage.kind is experiment_stages.Kind.TIMED}
            self.assertEqual(len(orders), rc.ROUNDS, machine)

    def test_only_the_orin_replays_in_real_time(self) -> None:
        self.assertEqual({(machine, name): len(stage.runs)
                          for machine, stages in self.stages.items()
                          for name, stage in stages.items()
                          if stage.kind is experiment_stages.Kind.REAL_TIME},
                         {(rc.ORIN, "real_time_2160p_30fps"): 7,
                          (rc.ORIN, "real_time_2160p_60fps"): 7,
                          (rc.ORIN, "real_time_1080p_60fps"): 7,
                          (rc.ORIN, "real_time_1080p_120fps"): 9})

    def test_a_machine_can_repeat_the_efforts_whose_files_come_from_the_rtx_5060(self) -> None:
        for machine, codecs in ((rc.ORIN, ("libjxl", "gjxl")), (rc.GTX_1080_TI, ("libjxl",)),
                                (rc.RTX_5060, ())):
            self.assertEqual({name for name in self.stages[machine] if "_e" in name},
                             {f"{codec}_e{effort}" for codec in codecs for effort in range(1, 8)})


if __name__ == "__main__":
    unittest.main()
