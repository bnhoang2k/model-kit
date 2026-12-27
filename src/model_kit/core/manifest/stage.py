"""The stage file: the light bake's stage record, and `load_stage` with `check_stage`.

One file per stage, of any name (`model-kit bake --stage FILE`; bar 05 keeps `stage.json`
beside its scene folder). Snake_case keys, ids as object keys, the glTF frame. Positions, `size`
and `radius` are in the layout's units, as the layout's own positions are; only the densities
(`texels_per_m`, `placement_texels_per_m`) are per real metre.

    {
      "stage": 2,                        the file version, 1 or 2; the keys marked (v2)
                                         need version 2
      "layout": "room",                  the layout the bake lights
      "mode": "indirect" | "full",
      "texels_per_m": 256, "samples": 256, "seed": 1,
      "placement_texels_per_m": {"<placement id>": 512},
                                         optional: a still placement's own density, in place
                                         of `texels_per_m`, for a piece whose light needs more
                                         pixels than the rest (as an engine's lightmap scale
                                         per object)
      "layers": ["window", "lamp"],      one bake layer per name; each holds at least one light,
                                         piece light or work area
      "live": ["<placement id>", ...],   placements that move, so the bake leaves them out
      "full_layers": ["sky"],            (v2) layers of an `indirect` stage whose direct light is
                                         baked as well, so the scene blocks it (a sky under a
                                         roof); a page makes no live light for them, so a live
                                         placement gets none of their direct light
      "piece_lights": {                  (v2) a fixture's light, written on its piece, not in
        "<placement id>.<light id>": {"layer": "<layer name>"}    `lights`
      },
      "looks": {                         (v2) each look names every layer
        "<look>": {"<layer name>": {"color": [r, g, b],   linear RGB, each 0 or above
                                    "strength": 18,       0 or above, per real metre
                                    "glow": 2.0}}         optional, 0 or above
      },
      "work_areas": {                    (v2) a region lit for the figures in it
        "<work area id>": {              an id that no light uses
          "subjects": ["<placement id>", ...], "points": [[x, y, z], ...],
                                         at least one subject or point; points are fixed
          "height": 2.4, "margin": 0.5,  layout units; height above 0, margin 0 or above
          "blend": 0.6, "layer": "<layer name>",   blend is 0..1
          "direction": [0, -1, 0],       optional; y below 0
          "radius": 0.05                 optional, above 0, layout units; `radius_m` is refused
        }
      },
      "reflections": {                   (v2) a reflection picture: a 360 degree picture baked at a
                                         named point; `full` mode only (an `indirect` stage's
                                         page keeps live direct lights, and a reflection of the
                                         lit scene would count that light twice)
        "<point id>": {"position": [x, y, z],   layout units and axes, as a light's
                       "why": "...",
                       "size": 512,      optional; an even whole number of at least 2 (the
                                         picture is twice as wide as high)
                       "samples": 64}    optional; 1 or above; else the stage's `samples`
      },
      "placement_reflection": {          (v2) a still placement's reflection point; needs
        "<placement id>": "<point id>"   `reflections`
      },
      "lights": {
        "<light id>": {
          "kind": "sun" | "point" | "spot" | "area" | "hemisphere",
          "position": [x, y, z], "layer": "<layer name>",
          "direction": [x, y, z],        sun, spot, area: required; the other kinds refuse it
          "size": [w, h],                area: required; the other kinds refuse it
          "cone_deg": 40, "blend": 0.2,  spot: both required; the other kinds refuse them
                                         (cone_deg is the half angle, 0 to 90 exclusive, from
                                         the direction to the cone edge, as glTF outerConeAngle
                                         and three.js SpotLight.angle; blend is the 0..1 soft-edge
                                         fraction, Blender spot_blend, three.js penumbra)
          "radius": 0.05,                point, spot: optional, layout units; the other kinds
                                         refuse it, and `radius_m` is refused
          "sky_ground": "sky" | "ground" hemisphere: required; the other kinds refuse it
        }
      },
      "cameras": {
        "<camera id>": {"position": [x, y, z], "target": [x, y, z],
                        "fov_deg": 50, "aspect": 1.5}
      }
    }

A hemisphere light is two layers in effect: `sky` lights the upper half and `ground` the lower,
as the two colours of a three.js `HemisphereLight`.

A layer bakes at white and strength 1. The colour and strength it shows live in a look, per real
metre; a look names every layer, so none is lit by a default. A fixture's light is written on its
piece, and `piece_lights` only says which layer that light bakes on.

`load_stage(path)` checks what the file shows: fields, kinds, ranges, that each light, piece light
and work area names a layer of `layers`, that each layer holds something, that a look names every
layer, and that a version 1 file has none of the keys marked (v2). It cannot see the layout or
the packs. `check_stage(stage, layouts)` checks the stage against the scene: the layout exists,
every live id is a placement of it, at least one placement stays still, and each
`placement_texels_per_m` id is a still placement of it. A refusal raises `ManifestError` naming
the file or layout and the item.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from model_kit.core.bake_record import MODES, reflection_file
from model_kit.core.errors import ManifestError

from .fields import (
    _At,
    _blend,
    _choice,
    _cone_deg,
    _count,
    _fields,
    _list,
    _name,
    _names,
    _num,
    _obj,
    _positive,
    _read_json,
    _unique,
    _vec,
    _why,
)
from .records import Layout, Vec3

LIGHT_KINDS = ("sun", "point", "spot", "area", "hemisphere")
STAGE_MODES = MODES  # the modes a bake record may name
SKY_GROUND = ("sky", "ground")
_V2_KEYS = ("piece_lights", "looks", "work_areas", "full_layers", "reflections",
            "placement_reflection")

# What each kind takes beyond `kind`, `position` and `layer`: (required, optional).
_KIND_FIELDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "sun": (("direction",), ()),
    "point": ((), ("radius",)),
    "spot": (("direction", "cone_deg", "blend"), ("radius",)),
    "area": (("direction", "size"), ()),
    "hemisphere": (("sky_ground",), ()),
}


@dataclass(frozen=True)
class StageLight:
    id: str
    kind: Literal["sun", "point", "spot", "area", "hemisphere"]
    position: tuple[float, float, float]
    direction: tuple[float, float, float] | None
    size: tuple[float, float] | None
    cone_deg: float | None
    blend: float | None
    # In layout units: the stage file's `radius`. The name is the key `bake.json` holds.
    radius_m: float | None
    sky_ground: Literal["sky", "ground"] | None
    layer: str
    # The stage file never sets these three; `resolve_lights` fills them.
    # Blender object names "<placement id>/<part>" the light shines through
    glow: tuple[str, ...] = ()
    scale: float = 1.0  # the strength factor for the style's units
    # False for a light on one of the stage's `full_layers`: its direct light is in the bake, so
    # a page makes no live light for it
    live: bool = True


@dataclass(frozen=True)
class StageCamera:
    id: str
    position: tuple[float, float, float]
    target: tuple[float, float, float]
    fov_deg: float
    aspect: float


@dataclass(frozen=True)
class LayerLook:
    """What one layer shows in one look: linear RGB, strength per real metre, optional glow.

    `glow` is the display strength of the layer's glow parts (the parts a piece light lists in
    its `glow`). `model-kit bake --compare --look NAME` reads a look (`compare.look_values`).
    """

    color: tuple[float, float, float]
    strength: float
    glow: float | None


@dataclass(frozen=True)
class WorkArea:
    """A region lit for the figures in it: subjects (placement ids) and fixed points, in the
    layout's units, lit from `direction` onto a layer."""

    id: str
    subjects: tuple[str, ...]
    points: tuple[Vec3, ...]
    height: float
    margin: float
    blend: float
    layer: str
    direction: Vec3 = (0.0, -1.0, 0.0)
    radius_m: float | None = None


@dataclass(frozen=True)
class ReflectionPoint:
    """A point a reflection picture is baked at: `position` in the layout's units, the `why` of
    its place, `size` (the picture's width in pixels, its long side: the picture is twice as wide as
    high) and `samples` (`None`: the stage's)."""

    id: str
    position: tuple[float, float, float]
    why: str
    size: int = 512
    samples: int | None = None


@dataclass(frozen=True)
class Stage:
    layout: str
    mode: Literal["indirect", "full"]
    lights: dict[str, StageLight]
    layers: tuple[str, ...]
    live: frozenset[str]
    cameras: dict[str, StageCamera]
    texels_per_m: float
    samples: int
    seed: int
    placement_texels_per_m: Mapping[str, float] = field(default_factory=dict)
    version: int = 1
    piece_lights: Mapping[str, str] = field(default_factory=dict)
    looks: Mapping[str, Mapping[str, LayerLook]] = field(default_factory=dict)
    work_areas: Mapping[str, WorkArea] = field(default_factory=dict)
    full_layers: frozenset[str] = frozenset()
    reflections: Mapping[str, ReflectionPoint] = field(default_factory=dict)
    placement_reflection: Mapping[str, str] = field(default_factory=dict)

    def texels_per_m_of(self, placement: str) -> float:
        """The density a still placement bakes at: its own, else the stage's."""
        return self.placement_texels_per_m.get(placement, self.texels_per_m)


def load_stage(path: Path) -> Stage:
    """Read one stage file. Cross-checks against layouts are `check_stage`'s job."""
    path = Path(path)
    at = _At(path)
    raw = _fields(at, _read_json(path, "stage"),
                  ("stage", "layout", "mode", "texels_per_m", "samples", "seed", "layers",
                   "live", "lights", "cameras"),
                  ("placement_texels_per_m",) + _V2_KEYS)
    if type(raw["stage"]) is not int or raw["stage"] not in (1, 2):
        at.key("stage").fail(f"the file version must be 1 or 2, got {raw['stage']!r}")
    version = raw["stage"]
    for key in _V2_KEYS:
        if version == 1 and key in raw:
            at.key(key).fail('needs a version 2 stage file ("stage": 2)')
    layers = _names(at.key("layers"), raw["layers"])
    live_at = at.key("live")
    live = tuple(_name(live_at.index(i), v) for i, v in enumerate(_list(live_at, raw["live"])))
    _unique(live_at, list(live), "live ids")
    lights_at, cams_at = at.key("lights"), at.key("cameras")
    lights = {
        _name(lights_at, key): _light(lights_at.key(key), key, value, layers)
        for key, value in _obj(lights_at, raw["lights"]).items()
    }
    halves: dict[tuple[str, str], str] = {}  # (layer, sky or ground): the light that has it
    for name, light in lights.items():
        if light.kind != "hemisphere":
            continue
        first = halves.setdefault((light.layer, light.sky_ground), name)
        if first != name:
            lights_at.key(name).fail(
                f"is a second {light.sky_ground!r} hemisphere light on layer {light.layer!r}, "
                f"beside {first!r}: a layer bakes one {light.sky_ground} at strength 1. Put it on "
                "another layer, or drop it")
    piece_lights = _piece_lights(at.key("piece_lights"), raw.get("piece_lights", {}), layers)
    areas_at = at.key("work_areas")
    work_areas = {
        _name(areas_at, key): _work_area(areas_at.key(key), key, value, layers, lights)
        for key, value in _obj(areas_at, raw.get("work_areas", {})).items()
    }
    for layer in layers:
        held = (any(light.layer == layer for light in lights.values())
                or layer in piece_lights.values()
                or any(area.layer == layer for area in work_areas.values()))
        if not held:
            at.key("layers").fail(f"layer {layer!r} has no light, piece light or work area "
                                  "on it")
    looks_at = at.key("looks")
    looks = {
        _name(looks_at, key): _look(looks_at.key(key), value, layers)
        for key, value in _obj(looks_at, raw.get("looks", {})).items()
    }
    cameras = {
        _name(cams_at, key): _camera(cams_at.key(key), key, value)
        for key, value in _obj(cams_at, raw["cameras"]).items()
    }
    if not cameras:
        cams_at.fail("must name at least one camera: a stage with none sees no face to unwrap")
    mode = _choice(at.key("mode"), raw["mode"], STAGE_MODES)
    full_at = at.key("full_layers")
    full = tuple(_name(full_at.index(i), v)
                 for i, v in enumerate(_list(full_at, raw.get("full_layers", []))))
    _unique(full_at, list(full), "layer names")
    for layer in full:
        if layer not in layers:
            full_at.fail(f"names layer {layer!r}, which `layers` lacks (it has {list(layers)})")
    if full and mode == "full":
        full_at.fail("is for an `indirect` stage: a `full` stage bakes every layer's direct "
                     "light already")
    own_at = at.key("placement_texels_per_m")
    own = {_name(own_at, key): _positive(own_at.key(key), value)
           for key, value in _obj(own_at, raw.get("placement_texels_per_m", {})).items()}
    reflections_at = at.key("reflections")
    reflections = {
        _name(reflections_at, key): _reflection(reflections_at.key(key), key, value)
        for key, value in _obj(reflections_at, raw.get("reflections", {})).items()
    }
    if "reflections" in raw and mode == "indirect":
        reflections_at.fail("is for a `full` stage: an `indirect` stage's page keeps live "
                            "direct lights, so a baked reflection of the lit scene would count "
                            "that light twice")
    written: dict[str, tuple[str, str]] = {}  # file name, case-folded: the point and layer
    for point in reflections:
        for layer in layers:
            name = reflection_file(point, layer)
            if name.casefold() in written:
                first = written[name.casefold()]
                reflections_at.fail(
                    f"point {first[0]!r} on layer {first[1]!r} and point {point!r} on layer "
                    f"{layer!r} both write the file {name} (compared without case): the second "
                    "picture would overwrite the first")
            written[name.casefold()] = (point, layer)
    on_at = at.key("placement_reflection")
    on = {_name(on_at, key): _name(on_at.key(key), value)
          for key, value in _obj(on_at, raw.get("placement_reflection", {})).items()}
    if on and not reflections:
        on_at.fail("needs `reflections`: there is no point for a placement to name")
    for key, point in on.items():
        if point not in reflections:
            on_at.key(key).fail(f"names point {point!r}, which `reflections` lacks (it has "
                                f"{sorted(reflections)})")
    return Stage(layout=_name(at.key("layout"), raw["layout"]),
                 mode=mode,
                 lights=lights, layers=layers, live=frozenset(live), cameras=cameras,
                 texels_per_m=_positive(at.key("texels_per_m"), raw["texels_per_m"]),
                 samples=_count(at.key("samples"), raw["samples"], minimum=1),
                 seed=_count(at.key("seed"), raw["seed"], minimum=0),
                 placement_texels_per_m=own, version=version, piece_lights=piece_lights,
                 looks=looks, work_areas=work_areas, full_layers=frozenset(full),
                 reflections=reflections, placement_reflection=on)


def _piece_lights(at: _At, raw: Any, layers: tuple[str, ...]) -> dict[str, str]:
    """`"<placement>.<light>"` to the layer that light bakes on."""
    out: dict[str, str] = {}
    for key, value in _obj(at, raw).items():
        here = at.key(key)
        parts = key.split(".")
        if len(parts) != 2:
            here.fail("must be two names joined by one dot, `<placement id>.<light id>`")
        for part in parts:
            _name(here, part)
        _fields(here, value, ("layer",))
        layer = _name(here.key("layer"), value["layer"])
        if layer not in layers:
            here.key("layer").fail(f"names layer {layer!r}, which `layers` lacks (it has "
                                   f"{list(layers)})")
        out[key] = layer
    return out


def _nonneg(at: _At, raw: Any) -> float:
    value = _num(at, raw)
    if value < 0:
        at.fail(f"must be 0 or above, got {raw!r}")
    return value


def _look(at: _At, raw: Any, layers: tuple[str, ...]) -> dict[str, LayerLook]:
    """One look: every layer's colour, strength and optional glow."""
    out: dict[str, LayerLook] = {}
    for layer, value in _obj(at, raw).items():
        here = at.key(layer)
        if layer not in layers:
            here.fail(f"names layer {layer!r}, which `layers` lacks (it has {list(layers)})")
        _fields(here, value, ("color", "strength"), ("glow",))
        color_at = here.key("color")
        color = tuple(_nonneg(color_at.index(i), c)
                      for i, c in enumerate(_vec(color_at, value["color"], 3)))
        glow = _nonneg(here.key("glow"), value["glow"]) if "glow" in value else None
        out[layer] = LayerLook(color, _nonneg(here.key("strength"), value["strength"]), glow)
    missing = [layer for layer in layers if layer not in out]
    if missing:
        at.fail(f"must name every layer, so none is lit by default; lacks {missing}")
    return out


def _no_radius_m(at: _At, raw: Any) -> None:
    """Refuse the old name of `radius`: it said metres, and the number is in layout units."""
    if "radius_m" in _obj(at, raw):
        at.key("radius_m").fail(
            "is now called `radius`: write the same number under that name. It is in the "
            "layout's units, not in metres (a radius in metres times the style's "
            "`units_per_metre`)")


def _work_area(at: _At, id: str, raw: Any, layers: tuple[str, ...],
               lights: Mapping[str, StageLight]) -> WorkArea:
    _no_radius_m(at, raw)
    _fields(at, raw, ("height", "margin", "blend", "layer"),
            ("subjects", "points", "direction", "radius"))
    if id in lights:
        at.fail(f"id {id!r} is also a light id: a work area and a light must differ")
    subjects_at, points_at = at.key("subjects"), at.key("points")
    subjects = tuple(_name(subjects_at.index(i), v)
                     for i, v in enumerate(_list(subjects_at, raw.get("subjects", []))))
    _unique(subjects_at, list(subjects), "subject ids")
    points = tuple(_vec(points_at.index(i), v, 3)
                   for i, v in enumerate(_list(points_at, raw.get("points", []))))
    if not subjects and not points:
        at.fail("needs at least one subject or one point to light")
    layer = _name(at.key("layer"), raw["layer"])
    if layer not in layers:
        at.key("layer").fail(f"names layer {layer!r}, which `layers` lacks (it has "
                             f"{list(layers)})")
    direction = (0.0, -1.0, 0.0)
    if "direction" in raw:
        direction = _vec(at.key("direction"), raw["direction"], 3, nonzero=True)
        if direction[1] >= 0:
            at.key("direction").fail(f"must point down (y below 0), got {raw['direction']!r}")
    radius = _positive(at.key("radius"), raw["radius"]) if "radius" in raw else None
    return WorkArea(id=id, subjects=subjects, points=points,
                    height=_positive(at.key("height"), raw["height"]),
                    margin=_nonneg(at.key("margin"), raw["margin"]),
                    blend=_blend(at.key("blend"), raw["blend"]), layer=layer,
                    direction=direction, radius_m=radius)


def _reflection(at: _At, id: str, raw: Any) -> ReflectionPoint:
    """One reflection point. `size` is the picture's width in pixels, its long side (the height
    is half of it)."""
    _fields(at, raw, ("position", "why"), ("size", "samples"))
    position = _vec(at.key("position"), raw["position"], 3)
    why = _why(at, raw)
    size = 512
    if "size" in raw:
        size = raw["size"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 2 or size % 2:
            at.key("size").fail(f"must be an even whole number of at least 2 (the picture is "
                                f"twice as wide as high), got {size!r}")
    samples = _count(at.key("samples"), raw["samples"], minimum=1) if "samples" in raw else None
    return ReflectionPoint(id=id, position=position, why=why, size=size, samples=samples)


def _light(at: _At, id: str, raw: Any, layers: tuple[str, ...]) -> StageLight:
    base = ("kind", "position", "layer")
    # Read `kind` first, so the field list can follow it.
    kind_raw = _obj(at, raw).get("kind")
    if "kind" not in raw:
        at.fail("missing field 'kind'")
    kind = _choice(at.key("kind"), kind_raw, LIGHT_KINDS)
    required, optional = _KIND_FIELDS[kind]
    if "radius" in optional:
        _no_radius_m(at, raw)
    _fields(at, raw, base + required, optional)
    layer = _name(at.key("layer"), raw["layer"])
    if layer not in layers:
        at.key("layer").fail(f"names layer {layer!r}, which `layers` lacks (it has "
                             f"{list(layers)})")
    direction = None
    if "direction" in raw:
        direction = _vec(at.key("direction"), raw["direction"], 3, nonzero=True)
    size = None
    if "size" in raw:
        size = _vec(at.key("size"), raw["size"], 2)
        if min(size) <= 0:
            at.key("size").fail(f"must be above 0 on both sides, got {list(size)}")
    cone_deg = _cone_deg(at.key("cone_deg"), raw["cone_deg"]) if "cone_deg" in raw else None
    blend = _blend(at.key("blend"), raw["blend"]) if "blend" in raw else None
    radius = _positive(at.key("radius"), raw["radius"]) if "radius" in raw else None
    sky_ground = None
    if "sky_ground" in raw:
        sky_ground = _choice(at.key("sky_ground"), raw["sky_ground"], SKY_GROUND)
    return StageLight(id=id, kind=kind, position=_vec(at.key("position"), raw["position"], 3),
                      direction=direction, size=size, cone_deg=cone_deg, blend=blend,
                      radius_m=radius, sky_ground=sky_ground, layer=layer)


def _camera(at: _At, id: str, raw: Any) -> StageCamera:
    _fields(at, raw, ("position", "target", "fov_deg", "aspect"))
    position = _vec(at.key("position"), raw["position"], 3)
    target = _vec(at.key("target"), raw["target"], 3)
    if position == target:
        at.key("target").fail("must differ from `position`")
    fov = _positive(at.key("fov_deg"), raw["fov_deg"])
    if fov >= 180:
        at.key("fov_deg").fail(f"must be below 180, got {raw['fov_deg']!r}")
    aspect = _positive(at.key("aspect"), raw["aspect"])
    return StageCamera(id=id, position=position, target=target, fov_deg=fov, aspect=aspect)


def check_stage(stage: Stage, layouts: Mapping[str, Layout]) -> None:
    """The stage's layout exists, every live id is a placement of it, one placement is still,
    and every `placement_texels_per_m` and `placement_reflection` id is a still placement of it."""
    layout = layouts.get(stage.layout)
    if layout is None:
        raise ManifestError(f"stage: names layout {stage.layout!r}, which is not loaded "
                            f"(loaded: {sorted(layouts)})")
    for pid in sorted(stage.live):
        if pid not in layout.placements:
            raise ManifestError(f"stage: live names placement {pid!r}, which layout "
                                f"{layout.name!r} lacks (it has {sorted(layout.placements)})")
    if not set(layout.placements) - stage.live:
        raise ManifestError(f"stage: layout {layout.name!r} would have no still piece: every "
                            f"placement is live, so there is nothing to bake")
    for pid in sorted(stage.placement_texels_per_m):
        if pid not in layout.placements:
            raise ManifestError(f"stage: placement_texels_per_m names placement {pid!r}, which "
                                f"layout {layout.name!r} lacks (it has {sorted(layout.placements)})")
        if pid in stage.live:
            raise ManifestError(f"stage: placement_texels_per_m names placement {pid!r}, which is "
                                "live: the bake leaves it out, so it has no lightmap to size")
    for pid in sorted(stage.placement_reflection):
        if pid not in layout.placements:
            raise ManifestError(f"stage: placement_reflection names placement {pid!r}, which "
                                f"layout {layout.name!r} lacks (it has {sorted(layout.placements)})")
        if pid in stage.live:
            raise ManifestError(f"stage: placement_reflection names placement {pid!r}, which is "
                                "live: the bake leaves it out, so it has no reflection to draw")
