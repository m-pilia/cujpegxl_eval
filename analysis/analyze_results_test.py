# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import tempfile
import unittest

import analyze_results
import run_configuration as rc
import testing_evaluation
import testing_inputs
from evaluation_results import EXPERIMENTS


class AnalyzeResultsTest(unittest.TestCase):

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name)
        testing_inputs.write_inputs(self.root / "inputs")
        self.writers = {machine: testing_evaluation.ResultsWriter(self.root, machine)
                        for machine in rc.GPU_NAMES}

    def write(self, *experiments: str) -> None:
        for machine, writer in self.writers.items():
            writer.write(*{stage: None for experiment in experiments
                           for stage in EXPERIMENTS[experiment].get(machine, ())})

    def analyze(self, *experiments: str) -> tuple[int, str]:
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            status = analyze_results.main([
                f"--inputs={self.root / 'inputs'}", f"--datasets-root={self.root / 'datasets'}",
                f"--output={self.root / 'output'}", "--experiments", *experiments,
                *(argument for machine, writer in self.writers.items() for argument in (
                    f"--{machine.replace('_', '-')}", str(writer.results), str(writer.scores)))])
        return status, errors.getvalue()

    def numbers(self, *experiments: str) -> dict:
        status, errors = self.analyze(*experiments)
        self.assertEqual(status, 0, errors)
        return json.loads((self.root / "output" / "results.json").read_text())

    def scale_first_size(self, document: pathlib.Path, factor: float) -> None:
        content = json.loads(document.read_text())
        content["rows"][0]["encodes"][0]["bytes"] *= factor
        document.write_text(json.dumps(content))

    def rate(self, comparison: dict, curve: str) -> dict:
        [rate] = [rate for rate in comparison["bd_rates"] if (
            rate["curve"], rate["metric"], rate["window"]) == (curve, "ssimulacra2", "full")]
        return rate

    def test_still_images(self) -> None:
        self.write("still_images")
        testing_evaluation.write_datasets(self.root / "datasets", adobe_rgb_images=("b",))
        numbers = self.numbers("still_images")["still_images"]
        jpeg_ai = self.rate(numbers["jpeg_ai"], "libjxl e3")
        self.assertAlmostEqual(jpeg_ai["summary"]["mean"], -20)
        self.assertEqual(jpeg_ai["units"].keys(), {"a.png", "b.png", "c.png"})
        without_adobe_rgb = self.rate(numbers["jpeg_ai_without_adobe_rgb"], "libjxl e3")
        self.assertEqual(without_adobe_rgb["units"].keys(), {"a.png", "c.png"})
        # The smallest p-value of 3 images is 0.25; there are 20 + 20 + 3 tests.
        self.assertEqual((jpeg_ai["p_value"], jpeg_ai["adjusted_p_value"]), (0.25, 1.0))
        self.assertIsNone(without_adobe_rgb["adjusted_p_value"])
        for name in ("rate_distortion_clic", "rate_distortion_jpeg_ai"):
            self.assertTrue((self.root / "output" / "figures" / f"{name}.eps").exists())
        self.assertEqual((numbers["clic"]["better_encoder"]["libjxl e3"],
                          numbers["clic"]["better_encoder"]["nvjpeg"]), ("libjxl e3", "cujpegxl"))
        self.assertIn(r"libjxl e3$^\dagger$ & $-$20.0", (
            self.root / "output" / "tables" / "bd_rate_jpeg_ai.tex").read_text())
        condensed = (self.root / "output" / "tables" / "condensed_still_images.tex").read_text()
        clic, jpeg_ai_rows = condensed.split(r"\multicolumn{6}{l}{JPEG AI}")
        for rows in (clic, jpeg_ai_rows):
            self.assertIn(r"libjxl e3$^\dagger$ & $-$20.0", rows)
            self.assertNotIn("libjxl e2", rows)

    def test_speed_and_videos(self) -> None:
        self.write("videos", "speed")
        hot = "nvjpeg2000_quality=90_3840x2160"
        log = self.writers[rc.GTX_1080_TI].results / "round_2" / hot / "nvidia_smi.csv"
        header, sample, *_ = log.read_text().splitlines()
        log.write_text("\n".join([
            header, sample.replace("1800 MHz", "1500 MHz").replace("0x0000000000000000",
                                                                   "0x0000000000000020"),
            sample.replace("1800 MHz", "300 MHz").replace("90 %", "0 %")]))
        self.scale_first_size(self.writers[rc.RTX_5060].results / "round_3" /
                              "gjxl_effort=4_heap=kept_distance=2.0_1920x1080" / "run.json", 2)
        rejected = self.writers[rc.GTX_1080_TI].results / "rejected" / "round_2" / f"{hot}.1"
        rejected.mkdir(parents=True)
        (rejected / "reason.txt").write_text("disturbed\n")
        other_cores = self.writers[rc.ORIN].results / "round_1" / hot / "tegrastats.log"
        other_cores.write_text(other_cores.read_text().replace("7%@1510", "99%@1510"))
        numbers = self.numbers("videos", "speed")
        self.assertAlmostEqual(
            self.rate(numbers["videos"], "nvenc-hevc p1 inter")["summary"]["mean"], 25)
        for machine in rc.GPU_NAMES:
            speed = numbers["speed"][machine]
            rows = {(row["codec"], row["heap"], row["huffman"], row["resolution"]): row
                    for row in speed["single_frame"]}
            gjxl = rows["gjxl e2", "kept", None, "2160p"]
            cujpegxl = rows["cujpegxl", None, None, "2160p"]
            for value in gjxl["speedup_of_cujpegxl"]:
                self.assertAlmostEqual(value, 10)
            self.assertEqual(gjxl["compared_at"], "equal distance")
            self.assertEqual(rows["nvjpeg2000", None, None, "2160p"]["compared_at"],
                             "similar quality")
            self.assertAlmostEqual(gjxl["time_ms"][0], 10 * cujpegxl["time_ms"][0])
            self.assertAlmostEqual(cujpegxl["mp_per_s"] * cujpegxl["time_ms"][0], 3.84 * 2160)
            self.assertAlmostEqual(gjxl["by_distance"][1]["ssimulacra2"], 76)
            self.assertAlmostEqual(
                rows["nvjpeg", None, "default", "2160p"]["by_distance"][1]["ssimulacra2"], 76)
            self.assertIsNone(rows["gjxl e2", "default", None, "2160p"]["speedup_of_cujpegxl"])
            [_, depth_2, *_] = speed["pipelining"]
            self.assertAlmostEqual(depth_2["period_ms"][0], depth_2["latency_ms"][0] / 2)
        self.assertEqual(numbers["speed"][rc.RTX_5060]["settings_with_different_file_sizes"], [
            {"encoder": "gjxl_effort=4", "resolution": "1080p", "distance": 2.0,
             "largest_difference": 1.0}])
        self.assertEqual([(row["encoder"], row["cluster"], row["rounds"])
                          for row in numbers["speed"][rc.ORIN]["times_by_cpu_cluster"]],
                         [("nvjpeg2000", "0-3", 4), ("nvjpeg2000", "4-5", 1)])
        gpu_codecs = (self.root / "output" / "tables" / "gpu_codecs.tex").read_text()
        self.assertRegex(gpu_codecs, r"nvJPEG, optimized Huffman & [\d.]+ & \$\+\$100\.0 ")
        self.assertRegex(gpu_codecs, r"nvJPEG, default Huffman & [\d.]+ & -- ")
        condensed = (self.root / "output" / "tables" / "condensed_speed.tex").read_text()
        self.assertRegex(condensed, r"gjxl e1 & \$-\$[\d.]+( & [\d.]+ & 10\.00){3} ")
        self.assertRegex(condensed, r"nvJPEG & \$\+\$100\.0\$\^\\ast\$ & [\d.]+ & ")
        self.assertRegex(condensed, r"NVENC HEVC p1 inter & \$\+\$25\.0\$\^\\ast\$ & -- & -- "
                         r"& [\d.]+ & 3\.00 & -- & -- ")
        self.assertEqual(condensed.count("gjxl e1"), 1)
        self.assertIn(r"NVENC HEVC p1 inter$^\dagger$ & $+$25.0", (
            self.root / "output" / "tables" / "condensed_videos.tex").read_text())
        conditions = numbers["conditions"][rc.GTX_1080_TI]
        self.assertEqual(conditions["ranges"]["gpu_mhz"], [1500, 1800])
        self.assertEqual(conditions["runs_with_reduced_clocks"], [
            {"stage": "round_2", "run": hot, "reasons": "temperature (software)"}])
        self.assertEqual(conditions["rejected_runs"], [
            {"stage": "round_2", "run": f"{hot}.1", "reason": "disturbed"}])
        for name in ("runs_with_reduced_clocks", "rejected_runs"):
            self.assertEqual(numbers["conditions"][rc.ORIN][name], [])
        [hevc] = [row for row in numbers["speed"][rc.RTX_5060]["single_frame"]
                  if (row["codec"], row["resolution"]) == ("nvenc-hevc p1 inter", "1080p")]
        self.assertAlmostEqual(hevc["speedup_of_cujpegxl"][0], 3)

    def test_files_that_differ_between_machines_need_their_own_scores(self) -> None:
        self.write("speed")
        for document in self.writers[rc.GTX_1080_TI].results.glob(
                "round_*/libjxl_effort=3_heap=*_3840x2160/run.json"):
            self.scale_first_size(document, 1.1)
        status, errors = self.analyze("speed")
        self.assertEqual(status, 1)
        self.assertIn("gtx1080ti, libjxl_e3: 10 of 10 runs are missing", errors)

    def test_real_time_and_ablation(self) -> None:
        self.write("real_time", "ablation")
        numbers = self.numbers("real_time", "ablation")
        self.assertAlmostEqual(
            self.rate(numbers["ablation"], "A8")["summary"]["mean"], -1)
        target = numbers["real_time"][3]
        self.assertEqual((target["fps"], target["pipeline_depth"], target["sustained"],
                          target["repeated_runs"]["runs"]), (120, 1, True, 3))
        [run, *_] = target["runs"]
        self.assertAlmostEqual(run["energy_above_baseline_mj"]["module"], 4000 / 120)
        self.assertAlmostEqual(run["latency_ms"]["p99"][0], 0.8 * 1000 / 120)
        self.assertEqual(run["cpu_cluster_shares"], {"0-3": 1, "4-5": 0})
        self.assertAlmostEqual(run["cpu_share"], 0.002 * 120 / 6)
        self.assertIn("A8 & $-$1.00 [", (
            self.root / "output" / "tables" / "condensed_ablation.tex").read_text())
        self.assertIn("1080p, 120 fps", (
            self.root / "output" / "tables" / "condensed_real_time.tex").read_text())

    def test_dropped_frames_use_no_cpu_time(self) -> None:
        self.write("real_time")
        [path] = (self.writers[rc.ORIN].results / "real_time_1080p_120fps").glob("noise_*/run.json")
        document = json.loads(path.read_text())
        [row] = document["rows"]
        row["encoded_frames"] = row["dropped_frames"] = row["released_frames"] // 2
        path.write_text(json.dumps(document))
        [run] = [run for run in self.numbers("real_time")["real_time"][3]["runs"]
                 if run["dropped_frames"]]
        self.assertAlmostEqual(run["cpu_share"], 0.002 * 60 / 6)

    def test_missing_results_are_named(self) -> None:
        self.write("ablation")
        status, errors = self.analyze("ablation", "real_time")
        self.assertEqual(status, 1)
        self.assertIn("jetson_jp62, real_time_2160p_30fps: 7 of 7 runs are missing", errors)
        self.assertNotIn("ablation", errors)
        self.assertEqual(self.analyze("ablation")[0], 0)

    def test_results_of_two_commits_are_rejected(self) -> None:
        self.write("real_time")
        document = next((self.writers[rc.ORIN].results / "real_time_1080p_60fps").rglob("run.json"))
        document.write_text(document.read_text().replace(
            f'"STABLE_CUJPEGXL_COMMIT": "{testing_evaluation.COMMIT}"',
            '"STABLE_CUJPEGXL_COMMIT": "other"'))
        status, errors = self.analyze("real_time")
        self.assertEqual(status, 1)
        self.assertIn("real_time_1080p_60fps: a run is from the commit", errors)


if __name__ == "__main__":
    unittest.main()
