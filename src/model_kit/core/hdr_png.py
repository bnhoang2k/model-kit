"""Light pictures a web host can serve: a float picture packed into an 8-bit PNG.

A host that serves only common web types will not serve an `.exr`. `write_hdr_png` packs an
(H, W, 3) float picture into an RGBA PNG a page can fetch, and `read_hdr_png` unpacks it. The
page's own unpacker is `decodeHdrPng` in `js/bake-mixer.js`.

Packing ("RGBE", Greg Ward's shared exponent): a pixel's largest channel is `f * 2**e` with f in
[0.5, 1). R, G and B are stored as `round(value * 256 / 2**e)` (255 at most) and alpha holds
`e + 128`. Black is four zeros. Unpacking is `byte * 2**(alpha - 136)`. The largest channel keeps
7 to 8 bits, so a pixel is off by at most 1/256 of its largest channel (the half-float `.exr` it
replaces keeps 10 bits). Negative values and values under 2**-127 store as black.

The PNG is written plainly so a page can read it without a picture decoder that would change the
bytes (a canvas multiplies colour by alpha): 8 bits, colour type 6, every row's filter 0, one
zlib stream. The page reads that kind of PNG only. `read_hdr_png` reads the file through
`core/png.py`, which undoes any filter, and raises a `ManifestError` on a PNG that is not 8-bit
RGBA.

Uses numpy and zlib only.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from model_kit.core.errors import ManifestError
from model_kit.core.png import read_png_bytes

_MAGIC = b"\x89PNG\r\n\x1a\n"
BIAS = 128  # alpha = exponent + BIAS
WORST = 1 / 256  # a pixel's largest error, as a share of its largest channel


def pack_rgbe(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) float -> (H, W, 4) uint8."""
    rgb = np.maximum(np.asarray(rgb, dtype=np.float64), 0.0)
    peak = rgb.max(axis=2)
    _, e = np.frexp(peak)
    live = (peak > 0) & (e + BIAS >= 1)
    e = np.clip(e, 1 - BIAS, 255 - BIAS)
    out = np.zeros(rgb.shape[:2] + (4,), dtype=np.uint8)
    scaled = np.rint(rgb * np.ldexp(256.0, -e)[..., None])
    out[..., :3] = np.where(live[..., None], np.minimum(scaled, 255), 0).astype(np.uint8)
    out[..., 3] = np.where(live, e + BIAS, 0).astype(np.uint8)
    return out


def unpack_rgbe(rgba: np.ndarray) -> np.ndarray:
    """(H, W, 4) uint8 -> (H, W, 3) float32."""
    e = rgba[..., 3].astype(np.int32)
    scale = np.where(e > 0, np.ldexp(1.0, e - BIAS - 8), 0.0)
    return (rgba[..., :3].astype(np.float64) * scale[..., None]).astype(np.float32)


def _chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(
        ">I", zlib.crc32(kind + body) & 0xFFFFFFFF)


def write_hdr_png(path, rgb: np.ndarray) -> int:
    """Write `rgb` (H, W, 3) float, top row first, to `path`. Returns the file's bytes."""
    rgba = pack_rgbe(rgb)
    height, width = rgba.shape[:2]
    rows = np.zeros((height, 1 + width * 4), dtype=np.uint8)  # each row: filter 0, then pixels
    rows[:, 1:] = rgba.reshape(height, width * 4)
    data = (_MAGIC + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 9)) + _chunk(b"IEND", b""))
    Path(path).write_bytes(data)
    return len(data)


def read_hdr_png(path) -> np.ndarray:
    """The picture `write_hdr_png` wrote, as (H, W, 3) float32, top row first."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"{path}: cannot read the PNG: {exc}") from exc
    try:
        rgba = read_png_bytes(data)
    except ManifestError as exc:
        raise ManifestError(f"{path}: {exc}") from exc
    if rgba.shape[2] != 4:
        raise ManifestError(f"{path}: not an 8-bit RGBA PNG; the reader takes the PNG "
                            "write_hdr_png writes")
    return unpack_rgbe(rgba)
