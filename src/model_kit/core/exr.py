"""A small OpenEXR reader for the pictures the bake writes, with numpy and zlib only.

It reads one kind of file: a single-part scanline image, half-float channels, ZIP compression
(16 scanlines a block). That is what `model-kit bake` writes. Any other file (tiled, deep,
multi-part, another compression or pixel type, a sub-sampled channel) raises a `ManifestError`
naming the file, so a picture the reader does not know is never read as garbage. So does a file
damaged so that it cannot be read, or one whose header claims more pixels than its bytes can hold.

A ZIP block holds, for each scanline, each channel's row one after another (channels in name
order). The block's bytes are split into two halves (the even bytes, then the odd bytes), then
delta-coded: each byte is stored as its difference from the one before, plus 128. `read_exr`
undoes both and returns the image as (height, width, 3) float32 in R, G, B order, top row first.
A block that did not shrink under compression is stored raw; that is read too.

Format: https://openexr.com/en/latest/OpenEXRFileLayout.html
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from model_kit.core.errors import ManifestError

_MAGIC = b"\x76\x2f\x31\x01"
_ZIP = 3
_HALF = 1
_BLOCK_ROWS = 16
_DEFLATE_MOST = 1032  # the most bytes one compressed byte can give (https://zlib.net/zlib_tech.html)
_NOT_PLAIN = 0x200 | 0x800 | 0x1000  # version flags: tiled, deep data, multi-part


def _header(path: Path, data: bytes) -> tuple[dict[str, bytes], int]:
    """The header's attributes by name, and where the offset table starts."""
    if data[:4] != _MAGIC or len(data) < 9:
        raise ManifestError(f"{path}: not an OpenEXR file")
    flags = int.from_bytes(data[4:8], "little")
    if flags & _NOT_PLAIN:
        raise ManifestError(f"{path}: a tiled, deep or multi-part EXR; the reader takes a "
                            "single-part scanline file")
    at, attrs = 8, {}
    try:
        while data[at] != 0:
            end = data.index(b"\0", at)
            name = data[at:end].decode()
            at = data.index(b"\0", end + 1) + 1
            size = int.from_bytes(data[at:at + 4], "little")
            attrs[name] = data[at + 4:at + 4 + size]
            at += 4 + size
    except (ValueError, IndexError):
        raise ManifestError(f"{path}: the EXR header is cut short") from None
    return attrs, at + 1


def _channels(path: Path, raw: bytes) -> list[str]:
    names, i = [], 0
    try:
        while raw[i] != 0:
            end = raw.index(b"\0", i)
            names.append(raw[i:end].decode())
            kind = int.from_bytes(raw[end + 1:end + 5], "little")
            x_sampling = int.from_bytes(raw[end + 9:end + 13], "little")
            y_sampling = int.from_bytes(raw[end + 13:end + 17], "little")
            if kind != _HALF:
                raise ManifestError(f"{path}: channel {names[-1]!r} is not half-float; the "
                                    "reader takes half-float only")
            if (x_sampling, y_sampling) != (1, 1):
                raise ManifestError(f"{path}: channel {names[-1]!r} is sub-sampled")
            i = end + 17
    except (ValueError, IndexError):
        raise ManifestError(f"{path}: the EXR channel list is cut short") from None
    return names


def _undo_zip(packed: bytes) -> np.ndarray:
    """One block's bytes with the delta coding and the even/odd split undone."""
    raw = np.frombuffer(zlib.decompress(packed), dtype=np.uint8)
    deltas = raw - np.uint8(128)  # uint8 arithmetic wraps mod 256, as the sum below must
    deltas[0] = raw[0]
    flat = np.cumsum(deltas, dtype=np.uint8)
    half = (len(flat) + 1) // 2
    joined = np.empty(len(flat), dtype=np.uint8)
    joined[0::2], joined[1::2] = flat[:half], flat[half:]
    return joined


def read_exr(path) -> np.ndarray:
    """The picture in `path` as (height, width, 3) float32, R, G, B, top row first."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"{path}: cannot read the EXR: {exc}") from exc
    attrs, at = _header(path, data)
    for need in ("channels", "compression", "dataWindow"):
        if need not in attrs:
            raise ManifestError(f"{path}: the EXR header has no {need}")
    try:
        (compression,) = struct.unpack("<B", attrs["compression"])
        left, top, right, bottom = struct.unpack("<4i", attrs["dataWindow"])
    except struct.error as exc:
        raise ManifestError(f"{path}: the EXR header's compression or dataWindow is not the size "
                            f"it must be: {exc}") from exc
    if compression != _ZIP:
        raise ManifestError(f"{path}: compression {compression} is not ZIP (3); "
                            "the reader takes ZIP only")
    if "tiles" in attrs:
        raise ManifestError(f"{path}: a tiled EXR; the reader takes scanlines only")
    names = _channels(path, attrs["channels"])
    missing = [c for c in "RGB" if c not in names]
    if missing:
        raise ManifestError(f"{path}: no channel {missing} (it has {names})")
    width, height = right - left + 1, bottom - top + 1
    if width < 1 or height < 1:
        raise ManifestError(f"{path}: the EXR header gives {width} x {height} px")
    # before any memory is set aside for the size the header claims
    if width * height * len(names) * 2 > len(data) * _DEFLATE_MOST:
        raise ManifestError(f"{path}: the EXR header gives {width} x {height} px, more than a "
                            f"file of {len(data)} bytes can hold")
    blocks = -(-height // _BLOCK_ROWS)
    offsets = data[at:at + 8 * blocks]
    if len(offsets) != 8 * blocks:
        raise ManifestError(f"{path}: the EXR offset table is cut short")
    out = np.zeros((height, width, len(names)), dtype=np.float32)
    for i, off in enumerate(struct.unpack(f"<{blocks}Q", offsets)):
        y = int.from_bytes(data[off:off + 4], "little", signed=True) - top
        length = int.from_bytes(data[off + 4:off + 8], "little")
        body = data[off + 8:off + 8 + length]
        if len(body) != length:
            raise ManifestError(f"{path}: an EXR block is cut short")
        if y != i * _BLOCK_ROWS:  # the table lists the blocks by row, whatever their file order
            raise ManifestError(f"{path}: EXR block {i} says it starts at row {y}, not "
                                f"{i * _BLOCK_ROWS}")
        rows = min(_BLOCK_ROWS, height - y)
        expect = rows * len(names) * width * 2
        try:
            joined = (np.frombuffer(body, dtype=np.uint8)
                      if length == expect else _undo_zip(body))
        except (zlib.error, IndexError) as exc:  # IndexError: it inflates to nothing
            raise ManifestError(f"{path}: an EXR block does not inflate: {exc}") from exc
        if len(joined) != expect:
            raise ManifestError(f"{path}: an EXR block holds {len(joined)} bytes, not {expect}")
        pixels = joined.view("<f2").astype(np.float32).reshape(rows, len(names), width)
        out[y:y + rows] = pixels.transpose(0, 2, 1)
    return out[:, :, [names.index(c) for c in "RGB"]]
