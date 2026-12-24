# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Compares written results, whose files are scored with a stand-in for quality_benchmark."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pathlib
import tempfile
import unittest

import benchmark_runs
import compare_machines
import experiment_stages
import run_configuration as rc
import score_stages
import testing_inputs
import testing_programs
import timing_conditions

_SCORE = 80.0


class CompareMachinesTest(unittest.TestCase):

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name).resolve()
        self.inputs = self.root / "inputs"
        testing_inputs.write_inputs(self.inputs)
        testing_programs.write_tools(self.root / "tools", rc.RTX_5060)
        # By the name of a run on the compared machine; the sizes relative to those of the other.
        self.sizes: dict[str, float] = {}
        self.scores: dict[str, float] = {}
        self.commits: dict[str, str] = {}

    def _write_run(self, machine: str, stage: str, run: benchmark_runs.Run) -> None:
        directory = self.root / machine / "results" / stage / run.name
        directory.mkdir(parents=True)
        compared = machine != rc.RTX_5060
        # Another one for every setting.
        size = round(10_000 * (run.encoder.settings.get("effort", 0) + 10 * run.rate_setting)
                     * (self.sizes.get(run.name, 1) if compared else 1))
        score = self.scores.get(run.name, _SCORE) if compared else _SCORE
        if stage.startswith("round"):
            rows = [{"encodes": [{"input": index, "bytes": size}
                                 for index in range(len(run.files))]}]
        else:
            rows = []
            for index in range(len(run.files)):
                content = f"{score} {machine} {run.name} {index}"
                (directory / str(index)).write_text(content)
                rows.append({"input": index, "file": str(index), "bytes": size,
                             "sha256": hashlib.sha256(content.encode()).hexdigest()})
        commit = self.commits.get(run.name, testing_programs.COMMIT)
        (directory / "run.json").write_text(json.dumps({"rows": rows, "metadata": {
            "build": {"stamp": {"STABLE_CUJPEGXL_COMMIT": commit,
                                "STABLE_CUJPEGXL_EVAL_COMMIT": "cd"}},
            "environment": run.encoder.environment,
            "command": ["program", *run.options, *(file.path for file in run.files)],
            "host": machine, "gpu": {"name": rc.GPU_NAMES[machine]},
            "dataset": {"files": [{"sha256": file.sha256} for file in run.files]}}}))

    def _write_results(self, machine: str, saving: tuple[str, ...] = (),
                       rounds: int = 0) -> None:
        stages = experiment_stages.stages(machine, self.inputs)
        for name in (*saving, *map(experiment_stages.round_name, range(1, rounds + 1))):
            for run in stages[name]().runs:
                self._write_run(machine, name, run)
        if saving:
            status = self._call(score_stages, machine, f"--tools={self.root / 'tools'}",
                                f"--datasets-root={self.root}", *saving)
            self.assertEqual(status[0], 0, status[1])

    def _call(self, program, machine: str, *arguments: str) -> tuple[int, str]:
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = program.main([
                f"--machine={machine}", f"--inputs={self.inputs}",
                f"--results={self.root / machine / 'results'}",
                f"--scores={self.root / machine / 'scores'}", *arguments])
        return status, output.getvalue()

    def _compare(self, machine: str) -> tuple[int, str]:
        return self._call(compare_machines, machine, f"--output={self.root / 'output.json'}",
                          f"--rtx5060-results={self.root / rc.RTX_5060 / 'results'}",
                          f"--rtx5060-scores={self.root / rc.RTX_5060 / 'scores'}")

    def _comparison(self, machine: str) -> dict:
        status, output = self._compare(machine)
        self.assertEqual(status, 0, output)
        return json.loads((self.root / "output.json").read_text())

    def test_only_efforts_with_other_sizes_are_encoded_again(self) -> None:
        # Over 4 distances: a mean of 0, and mean absolute differences of 0.55% and 0.45%.
        self.sizes = {"libjxl_effort=2_heap=kept_distance=0.5_3840x2160": 1.011,
                      "libjxl_effort=2_heap=kept_distance=2.0_3840x2160": 0.989,
                      "libjxl_effort=3_heap=kept_distance=0.5_3840x2160": 1.009,
                      "libjxl_effort=3_heap=kept_distance=2.0_3840x2160": 0.991,
                      # Not part of the comparison.
                      "libjxl_effort=4_heap=kept_distance=0.5_1920x1080": 2,
                      "gjxl_effort=5_heap=kept_distance=0.5_3840x2160": 2}
        self._write_results(rc.RTX_5060, ("uvg_f",))
        self._write_results(rc.GTX_1080_TI, rounds=rc.ROUNDS)
        comparison = self._comparison(rc.GTX_1080_TI)
        self.assertEqual(comparison["stages"], ["libjxl_e2"])
        self.assertEqual([(row["codec"], row["effort"]) for row in comparison["file_size"]],
                         [("libjxl", effort) for effort in rc.TIMED_FRAME_EFFORTS])

    def test_a_file_that_is_encoded_with_both_heaps_counts_once(self) -> None:
        self._write_results(rc.RTX_5060, ("clic", "jpeg_ai", "uvg_f"))
        self.sizes = {f"{codec}_effort=2_heap={heap}_distance=1.0_3840x2160": 1.02
                      for codec in ("libjxl", "gjxl") for heap in rc.HEAPS}
        self._write_results(rc.ORIN, ("clic", "jpeg_ai", "comparison"), rc.ROUNDS)
        # 3 frames at 4 distances.
        self.assertEqual(
            [(row["codec"], row["count"], round(row["mean_absolute"], 4))
             for row in self._comparison(rc.ORIN)["file_size"] if row["effort"] == 2],
            [("gjxl", 12, 0.005), ("libjxl", 12, 0.005)])

    def test_a_file_that_depends_on_the_heap_counts_with_both_sizes(self) -> None:
        self._write_results(rc.RTX_5060, ("uvg_f",))
        self.sizes = {"libjxl_effort=2_heap=default_distance=1.0_3840x2160": 1.05}
        self._write_results(rc.GTX_1080_TI, rounds=rc.ROUNDS)
        [row] = [row for row in self._comparison(rc.GTX_1080_TI)["file_size"]
                 if row["effort"] == 2]
        self.assertEqual((row["count"], round(row["mean_absolute"], 4)), (15, 0.01))

    def test_all_efforts_are_encoded_again_if_the_quality_differs(self) -> None:
        self.scores = {"gjxl_effort=7_distance=1.0_3840x2160": _SCORE - 0.2,
                       "libjxl_effort=1_distance=1.0_3840x2160": _SCORE + 0.09,
                       "cujpegxl_distance=0.5_8x2": _SCORE + 1}
        still_images = ("clic", "jpeg_ai")
        self._write_results(rc.RTX_5060, (*still_images, "uvg_f"))
        self._write_results(rc.ORIN, (*still_images, "comparison"), rc.ROUNDS)
        comparison = self._comparison(rc.ORIN)
        self.assertEqual(comparison["stages"],
                         [f"gjxl_e{effort}" for effort in rc.TIMED_FRAME_EFFORTS])
        self.assertEqual([row["input"] for row in comparison["cujpegxl"]], list(still_images))
        differences = comparison["cujpegxl"][0]["ssimulacra2"]
        # 3 images at 9 distances.
        self.assertEqual(differences["count"], 27)
        self.assertAlmostEqual(differences["mean_absolute"], 1 / 27)
        self.assertAlmostEqual(differences["largest_absolute"], 1)

    def test_incomplete_results_are_refused(self) -> None:
        self._write_results(rc.RTX_5060, ("uvg_f",))
        self._write_results(rc.GTX_1080_TI, rounds=rc.ROUNDS - 1)
        status, output = self._compare(rc.GTX_1080_TI)
        self.assertEqual(status, 1)
        self.assertIn("runs of round_5", output)

    def test_files_of_several_commits_are_refused(self) -> None:
        self._write_results(rc.RTX_5060, ("uvg_f",))
        self.commits = {"libjxl_effort=1_heap=kept_distance=1.0_3840x2160": "other"}
        self._write_results(rc.GTX_1080_TI, rounds=rc.ROUNDS)
        status, output = self._compare(rc.GTX_1080_TI)
        self.assertEqual(status, 1)
        self.assertIn("several commits", output)

    def test_files_are_not_scored_next_to_timed_runs(self) -> None:
        self._write_results(rc.GTX_1080_TI, ("uvg_f",))
        with timing_conditions.only_timed_runs():
            status, output = self._call(score_stages, rc.GTX_1080_TI,
                                        f"--tools={self.root / 'tools'}",
                                        f"--datasets-root={self.root}", "uvg_f")
        self.assertEqual(status, 1)
        self.assertIn("another program does timed runs", output)

    def test_scores_of_other_files_are_refused(self) -> None:
        self._write_results(rc.RTX_5060, ("uvg_f",))
        path = next((self.root / rc.RTX_5060 / "results" / "uvg_f").glob("*/run.json"))
        original = path.read_text()

        def change_checksum(document: dict) -> None:
            document["rows"][0]["sha256"] = "other"

        def change_host(document: dict) -> None:
            document["metadata"]["host"] = "other"

        for change, reason in ((change_checksum, "has not the scores of these results"),
                               (change_host, "results with another origin")):
            with self.subTest(reason):
                document = json.loads(original)
                change(document)
                path.write_text(json.dumps(document))
                status, output = self._call(
                    score_stages, rc.RTX_5060, f"--tools={self.root / 'tools'}",
                    f"--datasets-root={self.root}", "uvg_f")
                self.assertEqual(status, 1)
                self.assertIn(reason, output)


if __name__ == "__main__":
    unittest.main()
