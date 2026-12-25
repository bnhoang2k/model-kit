"""One list of lights for a bake: the stage's own, each placed piece's, each work area's.

`resolve_lights` turns a stage file, its layout and the packs into world-space `StageLight`s in
the layout's frame. In a version 2 stage each carries `scale` (its strength factor for the
style's units), `glow` (the objects its light shines through) and `live` (False on one of the
stage's `full_layers`, whose direct light is in the bake). `lights_spec` flattens them
into the dicts the bake hands to Blender.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from model_kit.core.errors import ManifestError
from model_kit.core.manifest import Layout, Pack, Placement, Stage, StageLight, WorkArea


def resolve_lights(stage: Stage, layout: Layout, packs: Mapping[str, Pack], *,
                   units_per_metre: float) -> dict[str, StageLight]:
    """Every light the stage lights its layout with, in the layout's frame: the stage's own
    lights, then one per piece light of each placement, then one per work area."""
    carried = [(p, light) for p in layout.placements.values()
               for light in packs[p.pack].pieces[p.piece].lights]
    if stage.version == 1:
        if carried:
            p = carried[0][0]
            raise ManifestError(
                f"stage: piece {p.piece!r} (placement {p.id!r}) declares a light, which a "
                "version 1 stage file would drop; move the stage file to version 2 and name "
                "the light in piece_lights")
        return dict(stage.lights)
    derived: dict[str, StageLight] = {}
    for p, light in carried:
        lid = f"{p.id}.{light.id}"
        placed = Placement(p.id, p.piece, p.pack, p.position, p.quaternion)
        spot = light.kind == "spot"
        axis = tuple(float(v) for v in placed._turn() @ np.asarray(light.axis)) if spot else None
        derived[lid] = StageLight(
            id=lid, kind=light.kind,
            position=tuple(float(v) for v in placed.to_world(light.point)),
            direction=axis, size=None, cone_deg=light.cone_deg if spot else None,
            blend=light.blend if spot else None, radius_m=light.radius, sky_ground=None,
            layer=stage.piece_lights.get(lid, ""),
            glow=tuple(f"{p.id}/{part}" for part in light.glow),
            scale=_scale(light.kind, units_per_metre))
    for key in stage.piece_lights:
        if key not in derived:
            raise ManifestError(f"stage: piece_lights names {key!r}, which no placed piece "
                                f"declares (the lights are {sorted(derived)})")
    for lid in derived:
        pid = lid.split(".")[0]
        if pid in stage.live:
            raise ManifestError(
                f"stage: placement {pid!r} is live and its piece declares light {lid!r}: a "
                "light that moves cannot be baked in this version")
    for lid, light in derived.items():
        if not light.layer:
            raise ManifestError(f"stage: piece light {lid!r} has no layer: name it in "
                                "piece_lights")
    out = {lid: dataclasses.replace(light, scale=_scale(light.kind, units_per_metre))
           for lid, light in stage.lights.items()}
    out.update(derived)
    for area in stage.work_areas.values():
        work = _work_light(area, layout)
        out[area.id] = dataclasses.replace(work, scale=_scale(work.kind, units_per_metre))
    return {lid: dataclasses.replace(light, live=light.layer not in stage.full_layers)
            for lid, light in out.items()}


def _scale(kind: str, units_per_metre: float) -> float:
    """units_per_metre ** 2 for a point, spot or area light; 1 for a sun or a hemisphere.
    Called only for a version 2 stage. A look's strength is per real metre, and the light's
    falloff is measured in layout units."""
    return units_per_metre ** 2 if kind in ("point", "spot", "area") else 1.0


def _work_light(area: WorkArea, layout: Layout) -> StageLight:
    """A spot above the area's subjects and points, aimed along the area's direction."""
    pts = []
    for sid in area.subjects:
        if sid not in layout.placements:
            raise ManifestError(
                f"stage: work area {area.id!r} names subject {sid!r}, which layout "
                f"{layout.name!r} lacks (it has {sorted(layout.placements)})")
        pts.append(layout.placements[sid].position)
    pts = np.array(pts + list(area.points), dtype=float)
    centre = np.array([(pts[:, 0].min() + pts[:, 0].max()) / 2, pts[:, 1].mean(),
                       (pts[:, 2].min() + pts[:, 2].max()) / 2])
    reach = float(np.hypot(pts[:, 0] - centre[0], pts[:, 2] - centre[2]).max()) + area.margin
    if reach == 0:
        raise ManifestError(f"stage: work area {area.id!r} has no reach: its subjects stand on "
                            "one spot and margin is 0")
    d = np.asarray(area.direction, dtype=float)
    d = d / np.linalg.norm(d)
    distance = area.height / -d[1]
    return StageLight(
        id=area.id, kind="spot", position=tuple(float(v) for v in centre - d * distance),
        direction=tuple(float(v) for v in d), size=None,
        cone_deg=math.degrees(math.atan(reach / distance)), blend=area.blend,
        radius_m=area.radius_m, sky_ground=None, layer=area.layer)


def lights_spec(lights: Mapping[str, StageLight]) -> list[dict[str, Any]]:
    """The list `plan_bake` and `compare` hand to Blender: one dict per light with the keys
    id, kind, position, direction, size, cone_deg, blend, radius_m, sky_ground, layer,
    glow (a list of object names), scale (the strength factor) and live (false when the bake
    holds the light's direct light, so a page makes no live light for it)."""
    return [{"id": light.id, "kind": light.kind, "position": list(light.position),
             "direction": None if light.direction is None else list(light.direction),
             "size": None if light.size is None else list(light.size),
             "cone_deg": light.cone_deg, "blend": light.blend, "radius_m": light.radius_m,
             "sky_ground": light.sky_ground, "layer": light.layer,
             "glow": list(light.glow), "scale": light.scale, "live": light.live}
            for light in lights.values()]
