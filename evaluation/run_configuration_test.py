# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import itertools
import subprocess
import sys
import unittest

import run_configuration as rc


# Prints the page faults of using 100 MB of the heap ten times, after a first time.
_USE_HEAP = """
import ctypes, resource
libc = ctypes.CDLL(None)
libc.malloc.argtypes, libc.malloc.restype = [ctypes.c_size_t], ctypes.c_void_p
libc.free.argtypes = [ctypes.c_void_p]
def use_heap():
    block = libc.malloc(100_000_000)
    ctypes.memset(block, 1, 100_000_000)
    libc.free(block)
use_heap()
before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
for _ in range(10):
    use_heap()
print(resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before)
"""


class LadderTest(unittest.TestCase):

    def test_quality_falls_along_every_ladder(self) -> None:
        for codec, ladder in rc.LADDERS.items():
            with self.subTest(codec):
                falling = ladder.settings
                if ladder.option == "quality":
                    falling = tuple(-setting for setting in falling)
                self.assertTrue(all(a < b for a, b in itertools.pairwise(falling)))

    def test_settings_are_assigned_to_ascending_distances_of_cujpegxl(self) -> None:
        for codec, ladder in rc.LADDERS.items():
            with self.subTest(codec):
                self.assertEqual(list(ladder.by_distance),
                                 [d for d in rc.DISTANCES if d in ladder.by_distance])

    def test_every_ladder_has_a_setting_for_each_timed_distance(self) -> None:
        for codec, ladder in rc.LADDERS.items():
            with self.subTest(codec):
                self.assertLessEqual(set(rc.TIMED_DISTANCES), set(ladder.by_distance))

    def test_timed_settings_leave_out_the_other_distances_and_the_lowest_setting(self) -> None:
        ladder = rc.Ladder("quality", {0.5: 90, 0.7: 80, 1.0: 70, 2.0: 60, 4.0: 50}, lowest=40)
        self.assertEqual(ladder.settings, (90, 80, 70, 60, 50, 40))
        self.assertEqual(ladder.timed_settings, (90, 70, 60, 50))


class HeapTest(unittest.TestCase):

    # glibc ignores settings that it does not know, without a message.
    def test_only_the_kept_heap_keeps_its_memory(self) -> None:
        faults = {heap: int(subprocess.run([sys.executable, "-c", _USE_HEAP], env=environment,
                                           stdout=subprocess.PIPE, check=True).stdout)
                  for heap, environment in rc.HEAPS.items()}
        # Huge pages, if the system uses them, have 2 MB.
        self.assertGreater(faults[rc.DEFAULT_HEAP], 10 * 100_000_000 / 2**21 / 2)
        self.assertLess(faults[rc.KEPT_HEAP], 10)


if __name__ == "__main__":
    unittest.main()
