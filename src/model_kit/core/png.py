"""Read an 8-bit PNG without a picture library."""

from __future__ import annotations

import struct
import zlib

import numpy as np

from model_kit.core.errors import ManifestError


def _unfilter(raw: bytes, height: int, width: int, channels: int) -> np.ndarray:
    """The inflated scanlines (a filter byte, then `width * channels` bytes, per row) with each
    row's filter undone: a (height, width * channels) int64 array of byte values 0 to 255.

    A byte depends on the byte `channels` to its left, the one above it and the one above that
    (filters 1 to 4). So the bytes of one anti-diagonal of the (row, pixel) grid, where row + pixel
    is constant, depend only on earlier diagonals; each diagonal is undone at once. The sums and
    comparisons per byte are the PNG specification's, in integers."""
    stride = width * channels
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride + 1)
    kinds = rows[:, 0].astype(np.int64)
    bad = np.flatnonzero(kinds > 4)
    if len(bad):
        raise ManifestError(f"PNG filter {int(kinds[bad[0]])} unknown")
    lines = rows[:, 1:].astype(np.int64).reshape(height, width, channels)
    if not kinds.any():
        return lines.reshape(height, stride)
    # row 0 and column 0 of `pad` are the zeros the specification reads outside the picture
    pad = np.zeros((height + 1, width + 1, channels), dtype=np.int64)
    for d in range(width + height - 1):
        ys = np.arange(max(0, d - width + 1), min(d, height - 1) + 1)
        xs = d - ys
        left, up, corner = pad[ys + 1, xs], pad[ys, xs + 1], pad[ys, xs]
        kind = kinds[ys][:, None]
        p = left + up - corner
        pa, pb, pc = np.abs(p - left), np.abs(p - up), np.abs(p - corner)
        paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, corner))
        guess = np.select([kind == 1, kind == 2, kind == 3, kind == 4],
                          [left, up, (left + up) // 2, paeth], 0)
        pad[ys + 1, xs + 1] = (lines[ys, xs] + guess) & 255
    return pad[1:, 1:].reshape(height, stride)


def read_png_bytes(data: bytes) -> np.ndarray:
    """An 8-bit RGB or RGBA PNG (not interlaced) as the bytes it stores: (height, width, 3 or 4)
    uint8. A file that is not one, or is damaged so it cannot be read, raises `ManifestError`."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ManifestError("not a PNG")
    at, chunks, head = 8, [], False
    width = height = channels = 0
    while at < len(data):
        if at + 8 > len(data):
            raise ManifestError("the PNG ends inside a chunk header")
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        if at + 12 + size > len(data):
            raise ManifestError(f"the PNG ends inside its {kind.decode('latin-1')} chunk")
        body = data[at + 8:at + 8 + size]
        at += 12 + size
        if kind == b"IHDR":
            if size != 13:
                raise ManifestError(f"the PNG's IHDR chunk holds {size} bytes, not 13")
            width, height, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or color not in (2, 6) or interlace:
                raise ManifestError("only 8-bit RGB or RGBA PNG pictures without interlace")
            if not width or not height:
                raise ManifestError("the PNG's IHDR gives a width or a height of 0")
            channels = 3 if color == 2 else 4
            head = True
        elif kind == b"IDAT":
            chunks.append(body)
    if not head:
        raise ManifestError("the PNG has no IHDR chunk")
    if not chunks:
        raise ManifestError("the PNG has no IDAT chunk")
    try:
        raw = zlib.decompress(b"".join(chunks))
    except zlib.error as exc:
        raise ManifestError(f"the PNG does not inflate: {exc}") from exc
    stride = width * channels
    if len(raw) != height * (stride + 1):
        raise ManifestError(f"the PNG holds {len(raw)} bytes after inflating, not "
                            f"{height * (stride + 1)}")
    return _unfilter(raw, height, width, channels).reshape(height, width, channels).astype(np.uint8)


def read_png(data: bytes) -> np.ndarray:
    """An 8-bit RGB or RGBA PNG (`read_png_bytes`) as a (height, width, 4) float array, 0 to 1:
    red, green, blue and alpha. An RGB picture reads as alpha 1 everywhere."""
    pixels = read_png_bytes(data) / 255.0
    if pixels.shape[2] == 3:
        pixels = np.concatenate([pixels, np.ones(pixels.shape[:2] + (1,))], axis=2)
    return pixels
