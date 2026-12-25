"""Upholstered chair parts and hung cloth in Blender: a rolled arm, a wing back and a curtain's
cloth from sizes.

Each is cut in `core.upholstery` and becomes one part here, as a sewn cushion does in
`blender.cloth`: its cover and its piping cord, each a closed shell, with a material for each
region (face, band, piping) and a UV layer in real metres on the cloth's grain.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import bpy
import numpy as np

from model_kit.blender.cloth import _part, _sewn
from model_kit.core import upholstery


def rolled_arm(name: str, root, mats: Mapping[str, bpy.types.Material], *, pose=None,
               listed: str, group: str | None = None, on: str | None = None,
               rests_on: Sequence[str] = (), **sizes) -> bpy.types.Object:
    """A rolled arm as one part of the piece under `root` (see `core.upholstery.rolled_arm` for
    `sizes` and the arm's frame: y 0 is its foot, the inside panel's foot at x 0, the back end at
    z 0). `pose` (a 4x4 glTF matrix, `core.cloth.pose`) places that frame in the piece. `mats`
    maps the regions `face` (the panels, the back end and the foot), `band` (the roll) and
    `piping` to materials. The cord is a shell of the same part, a hair clear of the notch it is
    sewn into."""
    sewn = upholstery.rolled_arm(**sizes).posed(np.eye(4) if pose is None else pose)
    return _part(name, sewn.whole(), mats, root, listed=listed, group=group or listed,
                 shape="box", on=on, rests_on=rests_on)


def wing_back(name: str, root, mats: Mapping[str, bpy.types.Material], *, pose=None,
              listed: str, group: str | None = None, on: str | None = None,
              rests_on: Sequence[str] = (), **sizes) -> bpy.types.Object:
    """A wing back as one part of the piece under `root` (see `core.upholstery.wing_back` for
    `sizes` and the back's frame: y 0 is its foot, the origin at the middle of the rear face,
    the sitter toward +z). `pose` (a 4x4 glTF matrix, `core.cloth.pose`) places that frame in the
    piece. `mats` maps the regions `face` (the front and rear panels), `band` (the strip round the
    edge) and `piping` to materials. The cord is a shell of the same part, a hair clear of the
    front seam it is sewn along."""
    return _sewn(name, upholstery.wing_back(**sizes), root, mats, pose, listed=listed,
                 group=group, on=on, rests_on=rests_on)


def hung_cloth(name: str, root, mat: bpy.types.Material, *, pose=None, listed: str,
               group: str | None = None, on: str | None = None, rests_on: Sequence[str] = (),
               **sizes) -> bpy.types.Object:
    """Hung cloth as one part of the piece under `root` (see `core.upholstery.hung_cloth` for
    `sizes` and its frame: x along the rod, y 0 at the hem, z toward the room). `pose` (a 4x4
    glTF matrix, `core.cloth.pose`) places that frame in the piece. `mat` dresses both faces and
    the edges. Prints the longest and the shortest thread: a thread that moves sideways down the
    drop is longer than it."""
    mesh = upholstery.hung_cloth(**sizes)
    top = [v for f, uvs, r in zip(mesh.faces, mesh.uvs, mesh.regions, strict=True) if r == "face"
           for i, (_, v) in zip(f, uvs, strict=True) if mesh.verts[i][1] == sizes["drop"]]
    scale = sizes.get("units_per_metre", 1.0)
    print(f"THREADS {root.name}/{name}: longest {max(top):.5f} m, shortest {min(top):.5f} m, "
          f"drop {sizes['drop'] / scale:.5f} m", flush=True)
    return _part(name, mesh.posed(np.eye(4) if pose is None else pose),
                 {"face": mat, "band": mat}, root, listed=listed, group=group or listed,
                 shape="box", on=on, rests_on=rests_on)
