"""A damaged picture gives a picture or a `ManifestError`, from every picture reader the kit has.

Small good files of each kind are damaged at random (bytes changed, a piece cut out, the end cut
off, bytes put in), with a fixed seed, so a run is the same every time. Damage to a pixel's own
bytes can still read as a picture; no other error may come out.
"""

import numpy as np
import pytest

from model_kit.core import exr, hdr_png, png
from model_kit.core.errors import ManifestError

from .test_bake_speedups import png_of, raw_with_kinds
from .test_exr import encode

ROUNDS = 800


def _png_files(rng) -> list[bytes]:
    return [png_of(raw_with_kinds(rng, [0, 1, 2, 3, 4, 0], 5, channels), 5, 6, color)
            for channels, color in ((3, 2), (4, 6))]


def _exr_files(rng) -> list[bytes]:
    picture = (rng.random((20, 5, 3)) * 8).astype(np.float16)
    return [encode(picture), encode(picture, store_raw=True)]


def _hdr_files(rng, tmp_path) -> list[bytes]:
    path = tmp_path / "good.png"
    hdr_png.write_hdr_png(path, rng.random((6, 5, 3)) * 8)
    return [path.read_bytes()]


def damaged(rng, good: bytes) -> bytes:
    """`good` with one to three hurts. Half of them land in the first 300 bytes, where the header
    is, and a changed byte is often 0 or 255, which make sizes empty or vast."""
    data = bytearray(good)
    for _ in range(rng.integers(1, 4)):
        end = len(data) if rng.random() < 0.5 else min(300, len(data))
        at = int(rng.integers(0, max(end, 1)))
        kind = rng.integers(0, 8)
        if kind == 0:
            del data[at:]
        elif kind == 1:
            del data[at:at + int(rng.integers(1, 9))]
        elif kind == 2:
            data[at:at] = rng.bytes(int(rng.integers(1, 9)))
        else:
            fill = rng.choice([0, 255, int(rng.integers(0, 256))])
            data[at:at + int(rng.integers(1, 5))] = bytes([fill]) * int(rng.integers(1, 5))
    return bytes(data)


@pytest.mark.parametrize("reader", ["read_png", "read_hdr_png", "read_exr"])
def test_damage_gives_a_picture_or_a_manifest_error(tmp_path, reader):
    rng = np.random.default_rng(20)
    path = tmp_path / "hurt.bin"

    def from_file(read):
        def run(data):
            path.write_bytes(data)
            return read(path)
        return run

    files, read = {
        "read_png": (_png_files(rng), png.read_png),
        "read_hdr_png": (_hdr_files(rng, tmp_path), from_file(hdr_png.read_hdr_png)),
        "read_exr": (_exr_files(rng), from_file(exr.read_exr)),
    }[reader]
    for good in files:
        assert read(good).ndim == 3
    refused = 0
    for i in range(ROUNDS):
        try:
            read(damaged(rng, files[i % len(files)]))
        except ManifestError as exc:  # any other error is the fault this test looks for
            refused += 1
            assert reader == "read_png" or str(path) in str(exc), exc
    assert refused > ROUNDS / 2  # the damage is real, not lost on bytes nothing reads
