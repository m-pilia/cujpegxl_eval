# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import prepared_inputs
import run_configuration as rc


class LoadFramesTest(unittest.TestCase):

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.inputs = pathlib.Path(temporary.name)

    def _write(self, *rows: dict) -> None:
        (self.inputs / "item").mkdir()
        (self.inputs / "item" / prepared_inputs.MANIFEST).write_text(json.dumps(
            {"metadata": {"settings": {"dataset": "videos", "frames": [0, 2]}}, "rows": rows}))

    @staticmethod
    def _nv12_row(name: str, sample_range: str) -> dict:
        return {"file": name, "format": "nv12", "sha256": "ab", "width": 6, "height": 4,
                "matrix": "bt709", "range": sample_range, "siting": "left"}

    def test_reads_the_files_of_one_format_in_their_order(self) -> None:
        self._write(self._nv12_row("b.nv12", "limited"),
                    {"file": "b.rgb", "format": "rgb", "sha256": "cd", "width": 6, "height": 4},
                    self._nv12_row("a.nv12", "limited"))
        frames = prepared_inputs.load_frames(self.inputs, "item", "nv12")
        self.assertEqual([file.path for file in frames.files], ["item/b.nv12", "item/a.nv12"])
        self.assertEqual(frames.colour, rc.ColourDescription("bt709", "limited", "left"))
        rgb = prepared_inputs.load_frames(self.inputs, "item", "rgb")
        self.assertEqual(rgb.files, (prepared_inputs.FrameFile("item/b.rgb", "cd", 6, 4),))
        self.assertIsNone(rgb.colour)

    def test_rejects_frames_of_different_ranges(self) -> None:
        self._write(self._nv12_row("a.nv12", "limited"), self._nv12_row("b.nv12", "full"))
        with self.assertRaisesRegex(ValueError, "full.*limited"):
            prepared_inputs.load_frames(self.inputs, "item", "nv12")

    def test_rejects_an_input_without_the_format(self) -> None:
        self._write(self._nv12_row("a.nv12", "limited"))
        with self.assertRaisesRegex(ValueError, "no rgb files"):
            prepared_inputs.load_frames(self.inputs, "item", "rgb")

    def test_splits_videos_into_their_sequences(self) -> None:
        names = ["b_f1_f0_native.nv12", "b_f1_f1_native.nv12", "a_f0_native.nv12",
                 "a_f1_native.nv12"]
        self._write(*(self._nv12_row(name, "limited") for name in names))
        frames = prepared_inputs.load_frames(self.inputs, "item", "nv12")
        self.assertEqual((frames.dataset, frames.sequence_frames), ("videos", (0, 2)))
        sequences = prepared_inputs.video_sequences(frames)
        self.assertEqual({name: [file.path for file in sequence.files]
                          for name, sequence in sequences.items()},
                         {"b_f1": [f"item/{name}" for name in names[:2]],
                          "a": [f"item/{name}" for name in names[2:]]})
        self.assertEqual(sequences["a"].colour, frames.colour)


if __name__ == "__main__":
    unittest.main()
