# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Reads the beginning of the first file in a 7z archive, with the standard library only.

Covers the archives whose first file is compressed with BZip2 or LZMA2 alone, plain or
behind the program of a self-extracting archive, which is skipped and never run. The
format is described in DOC/7zFormat.txt of the LZMA SDK.
"""

from __future__ import annotations

import bz2
import io
import lzma
import pathlib
import struct
import zlib
from typing import BinaryIO, Iterator

_SIGNATURE = b"7z\xbc\xaf\x27\x1c"
_SIGNATURE_HEADER_BYTES = 32
_MAX_PROGRAM_BYTES = 1 << 20
_CHUNK_BYTES = 1 << 20

_END = 0x00
_HEADER = 0x01
_MAIN_STREAMS_INFO = 0x04
_PACK_INFO = 0x06
_UNPACK_INFO = 0x07
_SIZE = 0x09
_FOLDER = 0x0B
_UNPACK_SIZE = 0x0C
_ENCODED_HEADER = 0x17

_LZMA2 = b"\x21"
_LZMA = b"\x03\x01\x01"
_BZIP2 = b"\x04\x02\x02"

_Decompressor = bz2.BZ2Decompressor | lzma.LZMADecompressor


class _Fields(io.BytesIO):
    """The fields of an archive header, in the order in which they are read."""

    def take(self, count: int) -> bytes:
        data = self.read(count)
        if len(data) != count:
            raise ValueError("truncated 7z header")
        return data

    def byte(self) -> int:
        return self.take(1)[0]

    def number(self) -> int:
        # The leading ones of the first byte count the bytes that follow, least
        # significant first; the rest of the first byte holds the highest bits.
        first = self.byte()
        extra = 8 - (first ^ 0xFF).bit_length()
        high = first & (0x7F >> extra)
        return int.from_bytes(self.take(extra), "little") | high << (8 * extra)

    def expect(self, value: int) -> None:
        found = self.byte()
        if found != value:
            raise ValueError(f"unsupported 7z header: {found:#x} in place of {value:#x}")


def _lzma2_dictionary_bytes(properties: bytes) -> int:
    return (2 | properties[0] & 1) << (properties[0] // 2 + 11)


def _decompressor(method: bytes, properties: bytes) -> _Decompressor:
    if method == _BZIP2:
        return bz2.BZ2Decompressor()
    if method == _LZMA2:
        filters = {"id": lzma.FILTER_LZMA2, "dict_size": _lzma2_dictionary_bytes(properties)}
    elif method == _LZMA:
        literal_and_position_bits, dictionary_bytes = struct.unpack("<BI", properties)
        position_bits, literal_bits = divmod(literal_and_position_bits, 9)
        pb, lp = divmod(position_bits, 5)
        filters = {"id": lzma.FILTER_LZMA1, "dict_size": dictionary_bytes,
                   "lc": literal_bits, "lp": lp, "pb": pb}
    else:
        raise ValueError(f"unsupported 7z compression method {method.hex()}")
    return lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[filters])


def _first_stream(fields: _Fields) -> tuple[int, int, _Decompressor]:
    """The offset, unpacked size and decompressor of the first stream of a StreamsInfo."""
    fields.expect(_PACK_INFO)
    offset = fields.number()
    streams = fields.number()
    fields.expect(_SIZE)
    for _ in range(streams):
        fields.number()
    fields.expect(_END)

    fields.expect(_UNPACK_INFO)
    fields.expect(_FOLDER)
    folders = fields.number()
    fields.expect(0)  # The folders follow here.
    decompressors = []
    for _ in range(folders):
        fields.expect(1)  # One coder.
        flags = fields.byte()
        if flags & 0xD0:
            raise ValueError("unsupported 7z coder")
        method = fields.take(flags & 0x0F)
        properties = fields.take(fields.number()) if flags & 0x20 else b""
        decompressors.append(_decompressor(method, properties))
    fields.expect(_UNPACK_SIZE)
    return offset, fields.number(), decompressors[0]


def _decompress(packed: BinaryIO, decompressor: _Decompressor, count: int) -> Iterator[bytes]:
    while count > 0:
        data = packed.read(_CHUNK_BYTES) if decompressor.needs_input else b""
        chunk = decompressor.decompress(data, max_length=min(count, _CHUNK_BYTES))
        if not chunk and (decompressor.eof or decompressor.needs_input and not data):
            raise ValueError("truncated 7z stream")
        count -= len(chunk)
        yield chunk


def _find_archive(file: BinaryIO) -> int:
    """The position of the archive, which follows the program if it is self-extracting."""
    start = file.read(_MAX_PROGRAM_BYTES)
    position = start.find(_SIGNATURE)
    while position >= 0:
        header = start[position:position + _SIGNATURE_HEADER_BYTES]
        if (len(header) == _SIGNATURE_HEADER_BYTES
                and zlib.crc32(header[12:]) == int.from_bytes(header[8:12], "little")):
            return position
        position = start.find(_SIGNATURE, position + 1)
    raise ValueError("not a 7z archive")


def read_first_file(path: pathlib.Path, count: int) -> Iterator[bytes]:
    """The first `count` bytes of the first file.

    ValueError if its compressed stream, which the next files can share, is shorter.
    """
    with path.open("rb") as file:
        base = _find_archive(file)
        file.seek(base + 12)
        header_offset, header_bytes, header_crc = struct.unpack("<QQI", file.read(20))
        base += _SIGNATURE_HEADER_BYTES
        file.seek(base + header_offset)
        header = file.read(header_bytes)
        if zlib.crc32(header) != header_crc:
            raise ValueError("damaged 7z header")
        fields = _Fields(header)
        kind = fields.byte()
        if kind == _ENCODED_HEADER:
            offset, unpacked_bytes, decompressor = _first_stream(fields)
            file.seek(base + offset)
            fields = _Fields(b"".join(_decompress(file, decompressor, unpacked_bytes)))
            kind = fields.byte()
        if kind != _HEADER:
            raise ValueError(f"unsupported 7z header: {kind:#x}")
        fields.expect(_MAIN_STREAMS_INFO)
        offset, unpacked_bytes, decompressor = _first_stream(fields)
        if unpacked_bytes < count:
            raise ValueError(f"the first stream has {unpacked_bytes} bytes, not {count}")
        file.seek(base + offset)
        yield from _decompress(file, decompressor, count)
