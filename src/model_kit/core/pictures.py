"""What a baked pattern picture holds, read off its stored codes.

A pattern is baked to three pictures: `base` (colour), `roughness` and `normal`. glTF keeps
roughness in a picture's green channel, so `CHANNELS` names the channels each role carries.
`picture_stats` reads the lowest and highest code per channel and the mean colour; `blank` says
whether a picture carries no pattern at all. Pure numpy: no Blender.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model_kit.core.tolerances import PICTURE_STEP_CODES

# The channels a role's picture carries (red 0, green 1, blue 2). glTF keeps roughness in green.
CHANNELS = {"base": (0, 1, 2), "roughness": (1,), "normal": (0, 1)}


@dataclass(frozen=True)
class PictureStats:
    """`size` is (width, height). `lo` and `hi` are the lowest and highest stored code in each
    channel of the picture. `mean_linear` is the mean red, green and blue as 0 to 1 values,
    decoded from sRGB for `base` and kept as stored for the other roles."""

    role: str
    size: tuple[int, int]
    bits: int
    lo: tuple[int, ...]
    hi: tuple[int, ...]
    mean_linear: tuple[float, float, float]


def _decode_srgb(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def picture_stats(role: str, codes: np.ndarray, bits: int) -> PictureStats:
    """The statistics of a picture of integer `codes`, shaped (height, width, channels) with at
    least three channels. A role outside `CHANNELS` raises."""
    if role not in CHANNELS:
        raise ValueError(f"no picture role {role!r}; the roles are {sorted(CHANNELS)}")
    codes = np.asarray(codes)
    if codes.ndim != 3 or codes.shape[2] < 3:
        raise ValueError(f"a picture is (height, width, 3 or more channels), got {codes.shape}")
    flat = codes.reshape(-1, codes.shape[2])
    unit = flat[:, :3] / float(2 ** bits - 1)
    if role == "base":
        unit = _decode_srgb(unit)
    mean = unit.mean(axis=0)
    return PictureStats(
        role=role, size=(codes.shape[1], codes.shape[0]), bits=bits,
        lo=tuple(int(v) for v in flat.min(axis=0)), hi=tuple(int(v) for v in flat.max(axis=0)),
        mean_linear=(float(mean[0]), float(mean[1]), float(mean[2])))


def blank(stats: PictureStats) -> bool:
    """True when every channel the role carries spans no more than `PICTURE_STEP_CODES` codes."""
    return all(stats.hi[c] - stats.lo[c] <= PICTURE_STEP_CODES for c in CHANNELS[stats.role])
