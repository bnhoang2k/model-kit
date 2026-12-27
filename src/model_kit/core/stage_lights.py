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
from model_kit.core.manifest import Layout, Pack, Stage, StageLight, WorkArea

# CHOICE: 1e-9, relative and in layout units. Float64 arithmetic on a few numbers of a light's
# size rounds near 1e-16 of them, and nobody moves a light by a millionth of a millimetre.
STAGE_ROUNDING = 1e-9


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
        placed = p.placement()
        spot = light.kind == "spot"
        axis = tuple(float(v) for v in placed.turn() @ np.asarray(light.axis)) if spot else None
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


# How a light of each kind grows with the scene's scale: the power of units_per_metre.
_SCALE_POWER = {"sun": 0, "point": 2, "spot": 2, "area": 2, "hemisphere": 0}


def _scale(kind: str, units_per_metre: float) -> float:
    """units_per_metre ** 2 for a point, spot or area light; 1 for a sun or a hemisphere.
    Called only for a version 2 stage. A look's strength is per real metre, and the light's
    falloff is measured in layout units."""
    if kind not in _SCALE_POWER:
        raise ManifestError(f"a light of kind {kind!r} has no known scale; known: "
                            f"{tuple(_SCALE_POWER)}")
    return units_per_metre ** _SCALE_POWER[kind]


def _work_light(area: WorkArea, layout: Layout) -> StageLight:
    """A spot above the area's subjects and points, aimed along the area's direction. Its cone
    holds a level circle of radius `margin` round each of them."""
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
    light = centre - d * (area.height / -d[1])
    names = [*area.subjects, *(f"point {i}" for i in range(len(area.points)))]
    above = [name for name, p in zip(names, pts, strict=True) if p[1] >= light[1]]
    if above:
        raise ManifestError(f"stage: work area {area.id!r} hangs its light at {light[1]:g}, not "
                            f"above {', '.join(above)}: raise its height")
    cone = max(_half_angle(p - light, d, area.margin) for p in pts)
    if cone >= 90:
        raise ManifestError(f"stage: work area {area.id!r} needs a cone of {cone:.1f} degrees to "
                            "each side to reach every subject, and a spot opens less than 90: "
                            "raise its height, or aim it nearer to straight down")
    return StageLight(
        id=area.id, kind="spot", position=tuple(float(v) for v in light),
        direction=tuple(float(v) for v in d), size=None,
        cone_deg=cone, blend=area.blend,
        radius_m=area.radius_m, sky_ground=None, layer=area.layer)


def _half_angle(to: np.ndarray, aim: np.ndarray, margin: float) -> float:
    """The largest angle, in degrees, between the unit vector `aim` and a line from the light to a
    point of the level circle of radius `margin` round the place `to` (from the light).

    A point of the circle is `to + margin (cos t, 0, sin t)`. Its angle to `aim` is largest or
    smallest where the derivative of the cosine by `t` is 0. Written in `z = cos t + i sin t`,
    that is a polynomial of degree 4, so every such `t` is one of its roots."""
    aim_xz, to_xz = complex(aim[0], aim[2]), complex(to[0], to[2])
    along, square = float(to @ aim), float(to @ to) + margin ** 2
    half = margin / 2
    turning = np.polysub(
        np.polymul([aim_xz.conjugate(), 0, -aim_xz],
                   [margin * to_xz.conjugate(), square, margin * to_xz]),
        np.polymul([half * aim_xz.conjugate(), along, half * aim_xz],
                   [to_xz.conjugate(), 0, -to_xz]))
    turns = [1 + 0j, *(z / abs(z) for z in np.roots(turning) if z != 0)]
    lines = [to + margin * np.array([z.real, 0.0, z.imag]) for z in turns]
    return max(math.degrees(math.atan2(float(np.linalg.norm(np.cross(line, aim))),
                                       float(line @ aim))) for line in lines)


def record_differences(record: Mapping[str, Any], stage: Stage,
                       lights: list[dict[str, Any]]) -> list[str]:
    """How the bake that `record` (`bake.json`) describes differs from what `stage` asks for now,
    one line each; empty when it is the bake of this stage. `lights` is the stage's
    `lights_spec`. It compares the lights, the layers, the mode, the layers with baked direct
    light and the live placements. The cameras are left out: a bake may be looked at from
    anywhere. So are the density, the samples and the seed: they change how fine the picture is,
    not what light it holds. So is what lights nothing: the place of a sun or a sky, which shine
    from everywhere, the order of a glow list, and the name of a light that is otherwise the same."""
    if "lights" not in record:
        return ["it does not say which lights it holds"]
    out = []
    baked = {light["id"]: light for light in record["lights"]}
    now = {light["id"]: light for light in lights}
    for name in sorted(now.keys() - baked.keys()):  # the same light under another name
        old = next((b for b in sorted(baked.keys() - now.keys())
                    if not _changes(now[name], baked[b])), None)
        if old is not None:
            del now[name], baked[old]
    for name in sorted(baked.keys() | now.keys()):
        if name not in now:
            out.append(f"the bake holds light {name!r}, which the stage lacks")
        elif name not in baked:
            out.append(f"the stage has light {name!r}, which the bake lacks")
        else:
            keys = _changes(now[name], baked[name])
            if keys:
                out.append(f"light {name!r} has another {', '.join(keys)}")
    for what, was, asked in (
            ("layers", record["layers"], stage.layers),
            ("full_layers", record.get("full_layers", ()), stage.full_layers),
            ("live placements", record.get("live", ()), stage.live)):
        if set(was) != set(asked):
            out.append(f"the bake's {what} are {sorted(was)}, the stage's {sorted(asked)}")
    if record["mode"] != stage.mode:
        out.append(f"the bake's mode is {record['mode']!r}, the stage's {stage.mode!r}")
    return out


def _changes(now: Mapping[str, Any], baked: Mapping[str, Any]) -> list[str]:
    """The keys of light `now` that change its light and differ from `baked`'s."""
    placeless = now["kind"] in ("sun", "hemisphere")

    def held(light: Mapping[str, Any], key: str) -> Any:
        value = light.get(key)
        return sorted(value) if key == "glow" and value is not None else value

    return [k for k in now if k != "id" and not (k == "position" and placeless)
            and not _same(held(now, k), held(baked, k))]


def _same(a: Any, b: Any) -> bool:
    """Equal, with numbers compared to `STAGE_ROUNDING`: a light a piece carries is turned and
    placed by arithmetic, whose last bits differ between machines."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    numbers = [isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)]
    if all(numbers):
        return math.isclose(a, b, rel_tol=STAGE_ROUNDING, abs_tol=STAGE_ROUNDING)
    return a == b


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
