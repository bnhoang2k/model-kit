"""Picture statistics: what a blank-picture check reads off a baked pattern."""

import numpy as np
import pytest

from model_kit.core.pictures import CHANNELS, blank, picture_stats
from model_kit.core.tolerances import PICTURE_STEP_CODES


def flat(rgb, size=(4, 6)) -> np.ndarray:
    """A (height, width, 3) picture of one colour in every pixel, in 8-bit codes."""
    return np.broadcast_to(np.asarray(rgb, dtype=np.int64), (*size, 3)).copy()


def test_a_constant_picture_is_blank():
    stats = picture_stats("normal", flat((128, 128, 255)), 8)
    assert stats.size == (6, 4) and stats.bits == 8
    assert stats.lo == stats.hi == (128, 128, 255)
    assert blank(stats)


def test_two_neighbouring_codes_are_still_blank():
    codes = flat((128, 128, 255))
    codes[::2, :, 0:2] = 129  # rounding one constant can land on two codes
    assert PICTURE_STEP_CODES == 1
    assert blank(picture_stats("normal", codes, 8))


def test_a_picture_two_codes_apart_is_not_blank():
    codes = flat((128, 128, 255))
    codes[0, 0, 1] = 130
    assert not blank(picture_stats("normal", codes, 8))


def test_roughness_reads_only_its_green_channel():
    rng = np.random.default_rng(3)
    codes = flat((0, 90, 0))
    codes[..., 0] = rng.integers(0, 256, codes.shape[:2])
    codes[..., 2] = rng.integers(0, 256, codes.shape[:2])
    stats = picture_stats("roughness", codes, 8)
    assert stats.hi[0] - stats.lo[0] > PICTURE_STEP_CODES  # red does vary
    assert CHANNELS["roughness"] == (1,)
    assert blank(stats)
    codes[0, 0, 1] = 200
    assert not blank(picture_stats("roughness", codes, 8))


def test_the_base_mean_is_decoded_from_srgb():
    stats = picture_stats("base", flat((188, 188, 188)), 8)
    assert stats.mean_linear == pytest.approx((0.503,) * 3, abs=1e-3)


def test_other_roles_keep_their_codes_as_they_are():
    stats = picture_stats("normal", flat((128, 128, 255)), 8)
    assert stats.mean_linear == pytest.approx((128 / 255, 128 / 255, 1.0))
