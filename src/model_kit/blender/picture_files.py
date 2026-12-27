"""Writes a picture from Blender as the .exr a bake ships: the light pictures (`bake_render.py`) and
the reflection pictures (`bake_reflect.py`).

The file holds the pixels and nothing of the run that made them. A picture that Blender's render
writes itself carries the date, the camera and the render's times, and no setting leaves all of
them out, so two bakes of one scene would never give the same file.
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

EXR = {"file_format": "OPEN_EXR", "color_depth": "16", "exr_codec": "ZIP", "color_mode": "RGB"}


def write_exr(path: Path, pic: np.ndarray) -> int:
    """Write a (height, width, 3) picture, bottom row first, as half-float ZIP EXR with no tone
    mapping. Returns the bytes. The scene's file settings are put back."""
    height, width, _ = pic.shape
    img = bpy.data.images.new("out", width, height, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[:, :, :3] = pic
    img.pixels.foreach_set(rgba.reshape(-1))
    settings = bpy.context.scene.render.image_settings
    kept = {key: getattr(settings, key) for key in EXR}
    try:
        for key, value in EXR.items():
            setattr(settings, key, value)
        img.save_render(str(path), scene=bpy.context.scene)
    finally:
        for key, value in kept.items():
            setattr(settings, key, value)
        bpy.data.images.remove(img)
    return path.stat().st_size
