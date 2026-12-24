# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import hashlib
import http.server
import io
import pathlib
import tempfile
import threading
import unittest
import zipfile

import fetch_datasets as fd
import run_configuration as rc


class _Server(http.server.ThreadingHTTPServer):
    """Serves `files`, at most `limit` bytes of each answer, and logs the requested ranges."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.files: dict[str, bytes] = {}
        self.requests: list[tuple[str, str | None]] = []
        self.supports_ranges = True
        self.limit: int | None = None

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.server_port}/{name}"


class _Handler(http.server.BaseHTTPRequestHandler):
    server: _Server

    def do_GET(self) -> None:
        name = self.path.removeprefix("/")
        requested = self.headers["Range"]
        self.server.requests.append((name, requested))
        if name not in self.server.files:
            self.send_error(429)
            return
        content = self.server.files[name]
        first = 0
        if requested and self.server.supports_ranges:
            first = int(requested.removeprefix("bytes=").removesuffix("-"))
        self.send_response(206 if first else 200)
        self.send_header("Content-Length", str(len(content) - first))
        self.end_headers()
        self.wfile.write(content[first:][:self.server.limit])

    def log_message(self, *_: object) -> None:
        pass


def _checksum(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class FetchDatasetTest(unittest.TestCase):

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name) / "root"
        self.source = pathlib.Path(temporary.name) / "source"
        self.root.mkdir()
        self.source.mkdir()
        self.server = _Server()
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def _serve(self, name: str, content: bytes,
               contents: dict[str, bytes] | None = None) -> fd.Download:
        self.server.files[name] = content
        return fd.Download(self.server.url(name), len(content), _checksum(content),
                           tuple(fd.File(member, _checksum(data))
                                 for member, data in (contents or {}).items()))

    def _serve_zip(self, contents: dict[str, bytes]) -> fd.Download:
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as opened:
            for name, content in contents.items():
                opened.writestr(name, content)
        return self._serve("images.zip", archive.getvalue(), contents)

    def _fetch(self, *downloads: fd.Download, source: pathlib.Path | None = None) -> None:
        fd.fetch_dataset(list(downloads), self.root, source)

    def _files(self) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in self.root.iterdir()}

    def test_downloads_once_and_leaves_no_archive(self) -> None:
        contents = {"a.png": b"image a", "b.png": b"image b"}
        archive = self._serve_zip(contents)
        image = self._serve("c.png", b"image c")
        self._fetch(archive, image)
        self.assertEqual(self._files(), {**contents, "c.png": b"image c"})
        (self.root / archive.name).write_bytes(self.server.files[archive.name])
        self._fetch(archive, image)
        self.assertEqual(self._files(), {**contents, "c.png": b"image c"})
        self.assertEqual(self.server.requests, [("images.zip", None), ("c.png", None)])

    def test_continues_after_a_lost_connection(self) -> None:
        image = self._serve("a.png", b"0123456789")
        self.server.limit = 4
        with self.assertRaises(fd.DatasetError):
            self._fetch(image)
        self.assertNotIn("a.png", self._files())
        self.server.limit = None
        self._fetch(image)
        self.assertEqual(self._files(), {"a.png": b"0123456789"})
        self.assertEqual(self.server.requests, [("a.png", None), ("a.png", "bytes=4-")])

    def test_starts_again_if_it_cannot_continue(self) -> None:
        image = self._serve("a.png", b"0123456789")
        for partial, supports_ranges in ((b"0123", False), (b"longer than the file", True)):
            with self.subTest(partial=partial):
                (self.root / "a.png.part").write_bytes(partial)
                self.server.supports_ranges = supports_ranges
                self._fetch(image)
                self.assertEqual(self._files(), {"a.png": b"0123456789"})
                (self.root / "a.png").unlink()

    def test_rejects_a_damaged_download_and_then_starts_again(self) -> None:
        image = self._serve("a.png", b"0123456789")
        for partial in (b"xxxx", b"xxxxxxxxxx"):
            with self.subTest(partial=partial):
                (self.root / "a.png.part").write_bytes(partial)
                with self.assertRaises(fd.DatasetError):
                    self._fetch(image)
                self.assertEqual(self._files(), {})
                self._fetch(image)
                self.assertEqual(self._files(), {"a.png": b"0123456789"})
                (self.root / "a.png").unlink()

    def test_keeps_a_partial_download_if_the_server_sends_something_else(self) -> None:
        image = self._serve("a.png", b"0123456789")
        (self.root / "a.png.part").write_bytes(b"0123")
        self.server.supports_ranges = False
        self.server.files["a.png"] = b"<html>busy</html>"
        with self.assertRaisesRegex(fd.DatasetError, "17 bytes, not 10"):
            self._fetch(image)
        self.assertEqual(self._files(), {"a.png.part": b"0123"})

    def test_replaces_damaged_files(self) -> None:
        contents = {"a.png": b"image a", "b.png": b"image b"}
        archive = self._serve_zip(contents)
        image = self._serve("c.png", b"image c")
        self._fetch(archive, image)
        (self.root / "a.png").write_bytes(b"damaged")
        (self.root / "c.png").write_bytes(b"image")
        self._fetch(archive, image)
        self.assertEqual(self._files(), {**contents, "c.png": b"image c"})

    def test_takes_a_downloaded_archive_and_files_of_the_source_directory(self) -> None:
        archive = self._serve_zip({"a.png": b"image a"})
        image = self._serve("c.png", b"image c")
        (self.root / archive.name).write_bytes(self.server.files[archive.name])
        (self.source / "c.png").write_bytes(b"image c")
        self._fetch(archive, image, source=self.source)
        self.assertEqual(self._files(), {"a.png": b"image a", "c.png": b"image c"})
        self.assertEqual(self.server.requests, [])
        self.assertTrue((self.source / "c.png").exists())

    def test_rejects_a_damaged_file_of_the_source_directory(self) -> None:
        image = self._serve("c.png", b"image c")
        (self.source / "c.png").write_bytes(b"damaged")
        with self.assertRaises(fd.DatasetError):
            self._fetch(image, source=self.source)
        self.assertEqual(self._files(), {})

    def test_reports_a_refused_request(self) -> None:
        image = self._serve("a.png", b"image a")
        self.server.files.clear()
        with self.assertRaisesRegex(fd.DatasetError, "429"):
            self._fetch(image)

    def test_rejects_files_that_are_not_part_of_the_dataset(self) -> None:
        image = self._serve("a.png", b"image a")
        (self.root / "excluded.png").write_bytes(b"image")
        with self.assertRaisesRegex(fd.DatasetError, "excluded.png"):
            self._fetch(image)


class RangeTest(unittest.TestCase):

    def test_share_of_luma_decides_the_range(self) -> None:
        low, high = rc.LIMITED_LUMA_RANGE
        allowed = int(2 * fd.LUMA_BYTES * rc.MAX_SHARE_OUTSIDE_LIMITED_RANGE)
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            for name, outside in (("limited.yuv", allowed), ("full.yuv", allowed + 1)):
                # Two frames, with samples outside in the luma of the second and in all chroma.
                below = outside // 2
                luma = bytes([low - 1]) * below + bytes([high + 1]) * (outside - below)
                chroma = bytes(fd.FRAME_BYTES - fd.LUMA_BYTES)
                (directory / name).write_bytes(
                    bytes([low]) * fd.LUMA_BYTES + chroma
                    + luma.ljust(fd.LUMA_BYTES, bytes([high])) + chroma)
            shares = fd.write_ranges(directory, ["limited.yuv", "full.yuv"])
            self.assertEqual(fd.read_ranges(directory),
                             {"limited.yuv": "limited", "full.yuv": "full"})
        self.assertEqual(shares["full.yuv"]["luma_share_outside_limited_range"],
                         (allowed + 1) / (2 * fd.LUMA_BYTES))


class DatasetFilesTest(unittest.TestCase):

    def test_sizes_of_the_datasets(self) -> None:
        datasets = fd.load_datasets(fd.DATASET_FILES)
        self.assertEqual({name: sum(len(download.files) for download in downloads)
                          for name, downloads in datasets.items()},
                         {"clic": 30, "jpeg_ai": 47, "uvg": 16})
        self.assertFalse([image.name for image in datasets["jpeg_ai"]
                          if image.name.startswith(rc.JPEG_AI_EXCLUDED_IMAGES)])


if __name__ == "__main__":
    unittest.main()
