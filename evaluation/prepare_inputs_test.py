# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import subprocess
import tempfile
import unittest

import fetch_datasets as fd
import numpy as np
import prepare_inputs
import prepared_inputs
import run_configuration as rc
from PIL import Image


class PrepareTest(unittest.TestCase):

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.dataset = pathlib.Path(temporary.name) / "dataset"
        self.out = pathlib.Path(temporary.name) / "out"
        self.dataset.mkdir()

    def _checksums(self) -> dict[str, str]:
        return {path.name: fd.file_sha256(path) for path in self.dataset.iterdir()}

    def _write_image(self, name: str) -> np.ndarray:
        rgb = np.random.default_rng(0).integers(0, 256, (3, 5, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(self.dataset / name)
        return rgb

    def _rows(self) -> list[dict]:
        return json.loads((self.out / prepared_inputs.MANIFEST).read_text())["rows"]

    def test_sequences_keep_their_order_and_have_their_own_range(self) -> None:
        ranges = {"a.yuv": "limited", "b.yuv": "full", "c.yuv": "limited"}
        frames = {}
        for value, name in enumerate(ranges):
            samples = np.full((3, fd.FRAME_BYTES), 100 + 10 * value, dtype=np.uint8)
            samples += np.arange(3, dtype=np.uint8)[:, np.newaxis]
            samples[:, -fd.LUMA_BYTES // 4:] += 100
            (self.dataset / name).write_bytes(samples.tobytes())
            frames[name] = samples
        item = prepare_inputs.Input("item", "uvg", "native", ("nv12",), frames=(1, 2))
        self.assertTrue(prepare_inputs.prepare(item, self.dataset, self._checksums(), ranges,
                                               self.out))
        rows = self._rows()
        self.assertEqual([(row["source"], row["range"]) for row in rows],
                         [("a_f1", "limited"), ("a_f2", "limited"), ("b_f1", "full"),
                          ("b_f2", "full"), ("c_f1", "limited"), ("c_f2", "limited")])
        self.assertEqual({(row["matrix"], row["siting"]) for row in rows},
                         {(rc.VIDEO_COLOUR.matrix, rc.VIDEO_COLOUR.siting)})
        for row in rows:
            name, _, index = row["source"].partition("_f")
            luma, chroma = np.split(frames[f"{name}.yuv"][int(index)], [fd.LUMA_BYTES])
            self.assertEqual((self.out / row["file"]).read_bytes(),
                             luma.tobytes() + chroma.reshape(2, -1).T.tobytes())

    def test_images_have_the_colour_of_still_images(self) -> None:
        rgb = self._write_image("a.png")
        item = prepare_inputs.Input("item", "clic", "native", ("nv12", "original-rgb"))
        prepare_inputs.prepare(item, self.dataset, self._checksums(), {}, self.out)
        nv12, original = self._rows()
        self.assertEqual(rc.ColourDescription(nv12["matrix"], nv12["range"], nv12["siting"]),
                         rc.STILL_IMAGE_COLOUR)
        self.assertEqual((self.out / original["file"]).read_bytes(), rgb.tobytes())

    def test_prepares_again_only_what_changed(self) -> None:
        self._write_image("a.png")
        checksums = self._checksums()
        item = prepare_inputs.Input("item", "clic", "native", ("nv12",))
        self.assertTrue(prepare_inputs.prepare(item, self.dataset, checksums, {}, self.out))
        self.assertFalse(prepare_inputs.prepare(item, self.dataset, checksums, {}, self.out))
        frame = self.out / self._rows()[0]["file"]
        content = frame.read_bytes()
        frame.write_bytes(b"damaged")
        self.assertTrue(prepare_inputs.prepare(item, self.dataset, checksums, {}, self.out))
        self.assertEqual(frame.read_bytes(), content)
        other_formats = prepare_inputs.Input("item", "clic", "native", ("nv12", "rgb"))
        self.assertTrue(prepare_inputs.prepare(other_formats, self.dataset, checksums, {},
                                               self.out))

    def test_leaves_no_manifest_if_it_cannot_prepare_again(self) -> None:
        self._write_image("a.png")
        checksums = self._checksums()
        item = prepare_inputs.Input("item", "clic", "native", ("nv12",))
        prepare_inputs.prepare(item, self.dataset, checksums, {}, self.out)
        (self.out / self._rows()[0]["file"]).write_bytes(b"damaged")
        (self.dataset / "a.png").unlink()
        with self.assertRaises(subprocess.CalledProcessError):
            prepare_inputs.prepare(item, self.dataset, checksums, {}, self.out)
        self.assertFalse((self.out / prepared_inputs.MANIFEST).exists())

    def test_rejects_a_dataset_with_other_files(self) -> None:
        self._write_image("a.png")
        checksums = self._checksums()
        self._write_image("excluded.png")
        item = prepare_inputs.Input("item", "clic", "native", ("nv12",))
        with self.assertRaisesRegex(fd.DatasetError, "excluded.png"):
            prepare_inputs.prepare(item, self.dataset, checksums, {}, self.out)
        self.assertFalse((self.out / prepared_inputs.MANIFEST).exists())


class NoiseTest(unittest.TestCase):

    def test_frames_differ_and_are_uniform(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            checksums = prepare_inputs.write_noise(directory, 1920, 1080)
            self.assertEqual(len(set(checksums.values())), rc.NOISE_FRAMES)
            for name in checksums:
                with Image.open(directory / name) as image:
                    self.assertEqual((image.mode, image.size), ("RGB", (1920, 1080)))
                    counts = np.bincount(np.asarray(image).ravel(), minlength=256)
                # 10 standard deviations of a binomial count.
                self.assertLess(abs(counts - counts.mean()).max(), 10 * counts.mean() ** 0.5)

    def test_each_noise_input_is_generated_at_its_own_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            out = pathlib.Path(temporary)
            with contextlib.redirect_stdout(io.StringIO()):
                prepare_inputs.main([f"--datasets-root={out}", f"--out-dir={out}", "--inputs",
                                     "noise_2160p", "noise_1080p"])
            for name, size in (("noise_2160p", (3840, 2160)), ("noise_1080p", (1920, 1080))):
                rows = json.loads((out / name / prepared_inputs.MANIFEST).read_text())["rows"]
                self.assertEqual(len({row["sha256"] for row in rows}), rc.NOISE_FRAMES)
                self.assertEqual({(row["width"], row["height"]) for row in rows}, {size})
                luma = np.fromfile(out / name / rows[0]["file"], dtype=np.uint8,
                                   count=size[0] * size[1])
                # The luma of uniform RGB noise; an average over 2x2 pixels would halve it.
                self.assertAlmostEqual(luma.std(), 73.9 * (0.2126**2 + 0.7152**2 + 0.0722**2)**0.5,
                                       delta=0.5)


if __name__ == "__main__":
    unittest.main()
