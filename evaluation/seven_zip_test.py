# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import base64
import pathlib
import tempfile
import unittest

import seven_zip

FIRST_FILE = b"start" + bytes(3 << 20) + b"end"
# Archives of FIRST_FILE and a second file, written by libarchive 3.8.11:
#   bsdtar --format 7zip --options compression=<name> -cf <name>.7z first.bin second.bin
ARCHIVES = {
    "bzip2": base64.b64decode(
        "N3q8ryccAAPg8cE6ywAAAAAAAAAiAAAAAAAAAEq1T4BCWmg2MUFZJlNZL4JwngBgatGAwABABC8lnAAACCAA"
        "UKYACaBUqaBoZpNBIBNWkIQId7Wvhq+fMZq9VnfX1BIBPxdyRThQkC+CcJ4AAIEzB64P0oDrvUDAkM7ly3b2"
        "Ywtl3zwakt3WRr1AeRblL7iW11TDHqzJoRTJjkISstUdt3xK43nBI3pH5jbHaaQifE9ZcXAMm1aRG8xmgKuv"
        "crNIzT2X9nvr0bQnA1u2nRPvYY2ryYcI/S7DQX8xMDGtN5dTlbmhCP//MK3AABcGSwEJgIAABwsBAAEjAwEB"
        "BV0AAIAADICkCgEq2rwzAAA="),
    "lzma2": base64.b64decode(
        "N3q8ryccAAPt1C9IpQIAAAAAAAAcAAAAAAAAALuwr6///xYBcV0AOZ0IRuU+J4sAHWrbKnemfaRLMoODLj92"
        "OgnJqicKe3XWa+h0vnOCqAEUSPh1/pPljL2MOObSYI3OVXRM4cW1+fIM4r3x1XB8hdMqeN+nQgfkqH6DVnPJ"
        "+WDnS92wU8cupO1nckBSWL7pdqxZ5OVbBQj5x9qt/PtSK3TNHlsgQvndUz34KWQJO4DLKmzftTvwxL0uX6oP"
        "PktmQpATDv8Qk/hxeFn4C83/lShGD6n8fN77mjAuVsCPhfODgcBlxCVT+PWRNjEFpbDub8FwTUcM0ZERqq1g"
        "HbrOsScYXFmG6WZSWL7pdqxZ5OVbBQj5x9qt/PtSK3TNHlsgQvndUz34KWQJO4DLKmzftTvwxL0uX6oPPktm"
        "QpATDv8Qk/hxeFn4C83/lShGD6n8fN77mjAuVsCPhfODgcBlxCVT+PWRNjEFpbDub8FwTUcM0ZERqq1gHbrO"
        "sScYXFmG6WZSWL7pdqxZ5OVbBQj5x9qt/PtEMr7ekAD7AKgA7HNTp/2+rnwxGp+3jTFucJ6nI1/sKMuF0ZWY"
        "in4qkfIndfcZwAaYTZj92K/VkA/EJVP49ZE2MQWlsO5vwXBNRwzRkRGqrWAdus6xJxhcWYbpZlJYvul2rFnk"
        "5VsFCPnH2q38+1IrdM0eWyBC+d1TPfgpZAk7gMsqbN+1O/DEvS5fqg8+S2ZCkBMO/xCT+HF4WfgLzLDjG3iH"
        "uGLwCG4/DAGFz1LzHQAAAOAApAB2XQAAgTMHrg/VQ6+O1yTT/rNwIgkCJkxEEj5W2b8KV/CHJr2rrmH8KKig"
        "mFGOiAXZL0Xxw1uBWDcLrTD1j2DKLwWnUZJRIzOM1TvcvVX7sJwmIVu/12L/BwKN3weQW94DiMnJkCB2TuZS"
        "QJLYJh3VCxfVdcxQAAAAABcGgicBCX4ABwsBAAEhIQEWDIClCgFNjEswAAA="),
}


class ReadFirstFileTest(unittest.TestCase):

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.archive = pathlib.Path(directory.name) / "archive.7z"

    def _read(self, archive: bytes, count: int) -> bytes:
        self.archive.write_bytes(archive)
        return b"".join(seven_zip.read_first_file(self.archive, count))

    def test_whole_file_and_beginning(self) -> None:
        for method, archive in ARCHIVES.items():
            for count in (len(FIRST_FILE), 2 << 20, 7):
                with self.subTest(method, count=count):
                    self.assertEqual(self._read(archive, count), FIRST_FILE[:count])

    def test_self_extracting_archive(self) -> None:
        # The program itself contains the signature of an archive, but no valid header.
        program = b"MZ" + bytes(500) + ARCHIVES["lzma2"][:6] + bytes(500)
        self.assertEqual(self._read(program + ARCHIVES["lzma2"], 7), FIRST_FILE[:7])

    def test_rejects_what_it_cannot_read(self) -> None:
        archive = ARCHIVES["lzma2"]
        damaged_header = bytearray(archive)
        damaged_header[-1] ^= 1
        for name, data, count in (("no archive", bytes(100), 7),
                                  ("cut archive", archive[:-1], 7),
                                  ("damaged header", bytes(damaged_header), 7),
                                  ("too short a file", archive, len(FIRST_FILE) + 100)):
            with self.subTest(name), self.assertRaises(ValueError):
                self._read(data, count)


if __name__ == "__main__":
    unittest.main()
