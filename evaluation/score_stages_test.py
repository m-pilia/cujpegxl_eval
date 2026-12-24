# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import json
import unittest

import run_configuration as rc
import timing_conditions
from testing_results import ResultsTest


class ScoreStagesTest(ResultsTest):

    def test_files_are_not_scored_next_to_timed_runs(self) -> None:
        self.write_results(rc.GTX_1080_TI, ("uvg_f",))
        with timing_conditions.only_timed_runs(self.timing.lock_name):
            status, output = self.score(rc.GTX_1080_TI, "uvg_f")
        self.assertEqual(status, 1)
        self.assertIn("another program does timed runs", output)

    def test_scores_of_other_files_are_refused(self) -> None:
        self.write_results(rc.RTX_5060, ("uvg_f",))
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
                status, output = self.score(rc.RTX_5060, "uvg_f")
                self.assertEqual(status, 1)
                self.assertIn(reason, output)


if __name__ == "__main__":
    unittest.main()
