"""`core/hdr_png.py`: the packed PNG keeps a light picture within 1/256 of each pixel's peak."""

import numpy as np
import pytest

from model_kit.core import hdr_png
from model_kit.core.errors import ManifestError

from .test_glb import rgb_png


def _picture():
    rng = np.random.default_rng(7)
    # five decades of light, as a bake holds: a dim lamp layer up to a sunlit floor
    rgb = (10.0 ** rng.uniform(-4, 1.5, (33, 21, 3))).astype(np.float32)
    rgb[0, 0] = 0.0  # an empty texel
    rgb[1, 1] = [0.0, 0.0, 3.0]  # one channel only
    return rgb


def test_round_trip_is_within_the_stated_error(tmp_path):
    rgb = _picture()
    size = hdr_png.write_hdr_png(tmp_path / "a.png", rgb)
    back = hdr_png.read_hdr_png(tmp_path / "a.png")
    assert size == (tmp_path / "a.png").stat().st_size
    assert back.shape == rgb.shape and back.dtype == np.float32
    peak = rgb.max(axis=2, keepdims=True)
    assert np.all(np.abs(back - rgb) <= peak * hdr_png.WORST + 1e-12)
    assert np.all(back[0, 0] == 0.0)


def test_a_coarser_packing_would_fail_the_bound():
    """The planted fault: drop one bit of the stored bytes and the bound no longer holds."""
    rgb = _picture()
    packed = hdr_png.pack_rgbe(rgb)
    packed[..., :3] &= 0xFC
    peak = rgb.max(axis=2, keepdims=True)
    assert not np.all(np.abs(hdr_png.unpack_rgbe(packed) - rgb) <= peak * hdr_png.WORST + 1e-12)


def test_negative_and_tiny_values_store_as_black():
    rgb = np.array([[[-1.0, -2.0, -3.0], [1e-45, 0.0, 0.0]]], dtype=np.float32)
    assert not hdr_png.pack_rgbe(rgb).any()


def test_another_png_is_refused(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(rgb_png(np.zeros((2, 3, 3), dtype=np.uint8)))  # a whole PNG with no alpha
    with pytest.raises(ManifestError, match=r"a\.png: not an 8-bit RGBA PNG"):
        hdr_png.read_hdr_png(path)
    (tmp_path / "b.png").write_bytes(b"not a picture")
    with pytest.raises(ManifestError, match=r"b\.png: not a PNG"):
        hdr_png.read_hdr_png(tmp_path / "b.png")
