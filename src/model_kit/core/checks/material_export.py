"""Check material-export: a pack's materials and the files that carry them agree.

A pack names its materials (`Pack.materials`) and each part names the ones it is made of
(`Part.materials`). The packed `.glb` and the baked layout `.glb` each carry materials too, read
into a table (`core.glb.glb_materials`): node name to one entry per primitive. Eight rules on six
items. `<where>` is `<pack>:<piece> <part>` for the pack's file and `bake <placement>/<part>` for
the baked file:

- **missing** `material <where> <name> missing`. The part names `<name>` and no primitive of its
  node carries that key (`extras["material"]`).
- **extra** `material <where> <key> extra`. A primitive of the part's node carries a key that the part
  does not name. The file then draws a surface the pack does not declare: a file older than the pack,
  or a wrong slot on a few faces. A primitive with no key is a plain style slot and is quiet.
- **dropped** `material <where> <name> <field> dropped`. The pack sets the field to a value that is
  not glTF's default and the file does not carry it. The file leaves a default out, so a field the
  pack sets to a default is never dropped (an `ior` of 1.5 is not in the file).
- **differs** `material <where> <name> <field> differs`. Both hold the field and the two values do
  not round to the same 32-bit float, per component for a colour. There is no tolerance: the
  exporter stores float32, so two values that agree to float32 are the same value. The one field
  in another unit is `anisotropy.rotation_deg`: the file holds radians, and the pack's degrees are
  taken the route the maker takes them (`anisotropy_exported_radians`), never converted back.
- **undeclared** `material <where> <name> <field> undeclared`. The file carries a field the pack's
  material does not set (a sub-record it lacks, or no `ior`, `transmission`).
- **moved** `material <where> <name> <role> moved`. A patterned material's picture (`base`,
  `roughness` or `normal`) is absent, reads another UV set than 0, or has a scale that is not
  `1 / tile_m` per axis (float32, as `differs`). The texture transform's offset is not read. These
  are three rules on one item (`picture missing`, `picture UV set`, `picture scale`), each with its
  own finding.

A part's materials are found by key among the primitives of its node; two primitives that carry one
key are each compared. The number of primitives is never compared (the baked file merges them),
and a file's own material name never is (Blender renames a copy `Oak.001`). The fields compared
are the pack's `base`, `metal`, `roughness`, `clear_coat`, `sheen`, `anisotropy`, `transmission`,
`ior` and `specular`; a patterned material's `base`, `metal` and `roughness` are factors that
multiply its pictures and are compared like any other.

A baked placement's piece is the one its layout names for the placement id. An id that two layouts
give to different pieces cannot be read, so it is `Unmeasured`. A pack with no materials has no
finding, no plant and no coverage line. A pack with materials whose scene has no table for a file
is `Unmeasured`, so the run reads `partial`; a scene with no bake has no baked file to read.

The plants are built from the manifest and the tables alone, never from a rule's own function:
one unit per rule and file, at the first part where the fault applies: the key's primitives taken
out, a primitive added with a key the part does not name, the field taken out of the file, the field's value moved one float32 step, a field the pack
does not set added one float32 step off its default, a picture taken out, its UV set changed, and
its scale moved one float32 step. A rule with nothing to plant on is not applicable to that file.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection
from typing import Any

import numpy as np

from model_kit.core.checks.entries import unit
from model_kit.core.checks.material_spots import (
    Node,
    Spot,
    material_nodes,
    material_spots,
    put_entries,
    remade,
)
from model_kit.core.checks.pieces import free_name
from model_kit.core.glb import GLTF_DEFAULTS, PICTURE_ROLES, GlbMaterial, GlbPicture
from model_kit.core.manifest import Material
from model_kit.core.manifest.records import anisotropy_exported_radians
from model_kit.core.metagate import Finding, PlantUnit
from model_kit.core.scene import SceneCtx

NAME = "material-export"
PRINCIPLE = ("A record and the file it describes must agree, or a page draws a surface the pack "
             "does not describe.")
SOURCE = ("glTF 2.0 specification, 'Materials': "
          "https://github.com/KhronosGroup/glTF/blob/main/specification/2.0/README.md ; "
          "KHR_materials_clearcoat: "
          "https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/"
          "KHR_materials_clearcoat/README.md ; KHR_materials_sheen: "
          "https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/"
          "KHR_materials_sheen/README.md ; KHR_materials_anisotropy: "
          "https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/"
          "KHR_materials_anisotropy/README.md ; KHR_materials_transmission: "
          "https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/"
          "KHR_materials_transmission/README.md ; KHR_materials_ior: "
          "https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/"
          "KHR_materials_ior/README.md ; KHR_materials_specular: "
          "https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/"
          "KHR_materials_specular/README.md ; KHR_texture_transform: "
          "https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/"
          "KHR_texture_transform/README.md ; what Blender's glTF exporter writes: the Blender 5.2 "
          "glTF add-on's export code (`io_scene_gltf2/blender/exp/material/`)")

MISSING, DROPPED, DIFFERS, UNDECLARED = "missing", "dropped", "differs", "undeclared"
EXTRA = "extra"
NO_PICTURE, UV_SET, SCALE = "picture missing", "picture UV set", "picture scale"

FILES = ("pack", "bake")  # the two files a part's materials are read in


def _colour(value: Any) -> tuple[float, ...]:
    return tuple(float(c) for c in value)


def _sub(attr: str, field: str) -> Callable[[Material], Any]:
    def get(record: Material) -> Any:
        inner = getattr(record, attr)
        return None if inner is None else getattr(inner, field)
    return get


def _rotation(record: Material) -> Any:
    """The radians the file holds for the pack's degrees: the maker's own route, not a conversion
    of the file."""
    a = record.anisotropy
    return None if a is None else anisotropy_exported_radians(a.rotation_deg)


def _top(attr: str) -> Callable[[Material], Any]:
    return lambda record: getattr(record, attr)


# (the pack's field name, the file's key in `GlbMaterial.values`, what the record says the file
# holds, or None when the record does not set the field). The names differ only for the rotation.
_FIELDS: tuple[tuple[str, str, Callable[[Material], Any]], ...] = (
    ("base", "base", lambda r: _colour(r.base)),
    ("metal", "metal", _top("metal")),
    ("roughness", "roughness", _top("roughness")),
    ("clear_coat.amount", "clear_coat.amount", _sub("clear_coat", "amount")),
    ("clear_coat.roughness", "clear_coat.roughness", _sub("clear_coat", "roughness")),
    ("sheen.color", "sheen.color", lambda r: None if r.sheen is None else _colour(r.sheen.color)),
    ("sheen.roughness", "sheen.roughness", _sub("sheen", "roughness")),
    ("anisotropy.strength", "anisotropy.strength", _sub("anisotropy", "strength")),
    ("anisotropy.rotation_deg", "anisotropy.rotation_rad", _rotation),
    ("transmission", "transmission", _top("transmission")),
    ("ior", "ior", _top("ior")),
    ("specular.amount", "specular.amount", _sub("specular", "amount")),
    ("specular.color", "specular.color",
     lambda r: None if r.specular is None else _colour(r.specular.color)),
)
PACK_NAME = {file: pack for pack, file, _get in _FIELDS}  # the file's key -> the pack's name


def _same(a: Any, b: Any) -> bool:
    """Both round to the same 32-bit float, per component for a colour. No tolerance."""
    return bool(np.array_equal(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)))


def _held(record: Material) -> dict[str, tuple[str, Any]]:
    """The fields the pack sets: its name for each, with the file's key and the value the file
    holds for it."""
    out = {}
    for pack, file, get in _FIELDS:
        value = get(record)
        if value is not None:
            out[pack] = (file, value)
    return out


def _flat(values: Any, prefix: str = "") -> dict[str, Any]:
    """A file's `values` under dotted keys (`clear_coat.amount`)."""
    out: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def _item(spot: Spot, *tail: str) -> str:
    return " ".join(("material", spot.where, spot.name, *tail))


def _once(found: list[Finding]) -> list[Finding]:
    """One finding per item and rule, the first found."""
    seen: dict[tuple[str, str], Finding] = {}
    for f in found:
        seen.setdefault((f.item, f.rule), f)
    return list(seen.values())


def _missing(spots: list[Spot]) -> list[Finding]:
    return [Finding(NAME, _item(s, "missing"),
                    f"{s.where} names material {s.name!r}; no primitive of node {s.node!r} in the "
                    f"{_file(s)} carries that key", MISSING)
            for s in spots if not s.carried]


def _extra(nodes: list[Node]) -> list[Finding]:
    return [Finding(NAME, f"material {n.where} {key} extra",
                    f"a primitive of node {n.node!r} in the {_file(n)} carries material {key!r}; "
                    f"{n.where} names {sorted(n.names) or 'none'}", EXTRA)
            for n in nodes
            for key in sorted({m.key for m in n.entries if m is not None and m.key} - set(n.names))]


def _file(spot: Spot | Node) -> str:
    return "baked layout file" if spot.file == "bake" else "packed file"


def _dropped(spots: list[Spot]) -> list[Finding]:
    found = []
    for s in spots:
        held = _held(s.record)
        for m in s.carried:
            have = _flat(m.values)
            for pack, (file, value) in held.items():
                if file not in have and not _same(value, GLTF_DEFAULTS[file]):
                    found.append(Finding(NAME, _item(s, pack, "dropped"),
                                         f"the pack sets {pack} to {value!r}, which is not glTF's "
                                         f"default {GLTF_DEFAULTS[file]!r}; the {_file(s)} carries "
                                         "none", DROPPED))
    return _once(found)


def _differs(spots: list[Spot]) -> list[Finding]:
    found = []
    for s in spots:
        held = _held(s.record)
        for m in s.carried:
            have = _flat(m.values)
            for pack, (file, value) in held.items():
                if file in have and not _same(value, have[file]):
                    found.append(Finding(NAME, _item(s, pack, "differs"),
                                         f"the pack gives {value!r} and the {_file(s)} carries "
                                         f"{have[file]!r} ({file})", DIFFERS))
    return _once(found)


def _undeclared(spots: list[Spot]) -> list[Finding]:
    found = []
    for s in spots:
        held = {file for file, _value in _held(s.record).values()}
        for m in s.carried:
            for file, value in _flat(m.values).items():
                if file not in held:
                    pack = PACK_NAME.get(file, file)
                    found.append(Finding(NAME, _item(s, pack, "undeclared"),
                                         f"the {_file(s)} carries {file} {value!r}; the pack's "
                                         "material does not set it", UNDECLARED))
    return _once(found)


def _moved(spots: list[Spot]) -> list[Finding]:
    found = []
    for s in spots:
        pattern = s.record.pattern
        if pattern is None:
            continue
        want = tuple(1 / side for side in pattern.tile_m)
        for m in s.carried:
            for role in PICTURE_ROLES:
                got = m.picture(role)
                item = _item(s, role, "moved")
                if got is None:
                    found.append(Finding(NAME, item, f"the {_file(s)} carries no {role} picture",
                                         NO_PICTURE))
                    continue
                if got.tex_coord != 0:
                    found.append(Finding(NAME, item, f"its {role} picture reads UV set "
                                                     f"{got.tex_coord}, not 0", UV_SET))
                if not _same(got.scale, want):
                    found.append(Finding(NAME, item, f"its {role} picture has scale {got.scale!r}, "
                                                     f"not 1 / tile_m = {want!r}", SCALE))
    return _once(found)


# --- the plants --------------------------------------------------------------------------------


def _values(m: GlbMaterial, put: Callable[[dict[str, Any]], None]) -> GlbMaterial:
    values: dict[str, Any] = {k: dict(v) if isinstance(v, dict) else v
                              for k, v in m.values.items()}
    put(values)
    return dataclasses.replace(m, values=values)


def _taken(file: str) -> Callable[[GlbMaterial], GlbMaterial]:
    head, _, rest = file.partition(".")

    def drop(values: dict[str, Any]) -> None:
        if rest:
            del values[head][rest]
            if not values[head]:
                del values[head]
        else:
            del values[head]
    return lambda m: _values(m, drop)


def _given(file: str, value: Any) -> Callable[[GlbMaterial], GlbMaterial]:
    head, _, rest = file.partition(".")

    def add(values: dict[str, Any]) -> None:
        if rest:
            values.setdefault(head, {})[rest] = value
        else:
            values[head] = value
    return lambda m: _values(m, add)


def _off(value: Any) -> Any:
    """`value` one float32 step up (the first component of a colour): a value that differs."""
    if isinstance(value, tuple):
        return (_off(value[0]), *value[1:])
    return float(np.nextafter(np.float32(value), np.float32(np.inf)))


def _plant_missing(ctx: SceneCtx, spots: list[Spot]) -> PlantUnit | None:
    for s in spots:
        if s.carried:
            kept = [m for m in s.entries if m is None or m.key != s.name]
            return unit(_item(s, "missing"), [("no primitive carries its key", put_entries(ctx, s, kept))],
                        rule=MISSING)
    return None


def _plant_extra(ctx: SceneCtx, nodes: list[Node]) -> PlantUnit | None:
    """A primitive added to the first part in the file, with a material of the pack that the part does
    not name, or one that the pack has not either."""
    for n in nodes:
        if not n.entries:
            continue
        known = set(ctx.packs[n.pack].materials)
        held = {m.key for m in n.entries if m is not None}
        key = next(iter(sorted(known - set(n.names) - held)), None) or free_name(known | held, "Stray")
        more = GlbMaterial(name=key, key=key, law="", values={}, pictures=())
        return unit(f"material {n.where} {key} extra", [
            ("a primitive carries a material the part does not name",
             put_entries(ctx, n, (*n.entries, more)))], rule=EXTRA)
    return None


def _plant_field(ctx: SceneCtx, spots: list[Spot], rule: str) -> PlantUnit | None:
    for s in spots:
        held = _held(s.record)
        for m in s.carried:
            have = _flat(m.values)
            for pack, (file, value) in held.items():
                if file not in have:
                    continue
                if rule == DROPPED:
                    if _same(value, GLTF_DEFAULTS[file]):
                        continue
                    change, label = _taken(file), f"the file leaves {pack} out"
                else:
                    change, label = _given(file, _off(have[file])), f"the file's {pack} is a step off"
                return unit(_item(s, pack, rule), [(label, put_entries(ctx, s, remade(s, change)))],
                            rule=rule)
    return None


def _plant_undeclared(ctx: SceneCtx, spots: list[Spot]) -> PlantUnit | None:
    for s in spots:
        held = {file for file, _value in _held(s.record).values()}
        for m in s.carried:
            have = _flat(m.values)
            for _pack, file, _get in _FIELDS:
                if file in held or file in have:
                    continue
                change = _given(file, _off(GLTF_DEFAULTS[file]))
                return unit(_item(s, PACK_NAME[file], "undeclared"),
                            [(f"the file carries {file}", put_entries(ctx, s, remade(s, change)))],
                            rule=UNDECLARED)
    return None


def _picture(role: str, how: Callable[[GlbPicture], GlbPicture | None]
             ) -> Callable[[GlbMaterial], GlbMaterial]:
    return lambda m: m.with_picture(role, how(m.picture(role)))


# How a picture is changed for each rule of a moved one: the plant's label and the change.
_MOVES: dict[str, tuple[str, Callable[[GlbPicture], GlbPicture | None]]] = {
    NO_PICTURE: ("the picture is not in the file", lambda q: None),
    UV_SET: ("it reads UV set 1", lambda q: dataclasses.replace(q, tex_coord=1)),
    SCALE: ("its scale is a step off",
            lambda q: dataclasses.replace(q, scale=(_off(q.scale[0]), q.scale[1]))),
}


def _plant_moved(ctx: SceneCtx, spots: list[Spot], rule: str) -> PlantUnit | None:
    label, how = _MOVES[rule]
    for s in spots:
        if s.record.pattern is None:
            continue
        for m in s.carried:
            for role in PICTURE_ROLES:
                if m.picture(role) is not None:
                    return unit(_item(s, role, "moved"), [
                        (label, put_entries(ctx, s, remade(s, _picture(role, how))))], rule=rule)
    return None


_NO_PATTERN = "no material of the file is patterned and carries its pictures"
_NOT_APPLICABLE = {
    MISSING: "no part of the file has a material to take out",
    EXTRA: "no part of the pack has a node in the file",
    DROPPED: "no part of the file carries a field the pack sets off glTF's default",
    DIFFERS: "no part of the file carries a field the pack sets",
    UNDECLARED: "no part's material leaves a field unset that the file could carry",
    NO_PICTURE: _NO_PATTERN,
    UV_SET: _NO_PATTERN,
    SCALE: _NO_PATTERN,
}


class MaterialExport:
    name = NAME
    kinds: frozenset[str] = frozenset()  # a scene check: it measures no piece's recipe
    reads = "materials"
    rules = tuple(_NOT_APPLICABLE)
    principle = PRINCIPLE
    source = SOURCE

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        spots, _notes = material_spots(ctx, NAME)
        nodes, _notes = material_nodes(ctx, NAME)
        units = []
        for file in FILES:
            here = [s for s in spots if s.file == file]
            parts = [n for n in nodes if n.file == file]
            if not parts:
                continue
            for rule in self.rules:
                if rule == MISSING:
                    planted = _plant_missing(ctx, here)
                elif rule == EXTRA:
                    planted = _plant_extra(ctx, parts)
                elif rule == UNDECLARED:
                    planted = _plant_undeclared(ctx, here)
                elif rule in _MOVES:
                    planted = _plant_moved(ctx, here, rule)
                else:
                    planted = _plant_field(ctx, here, rule)
                units.append(planted if planted is not None else PlantUnit(
                    f"material {file} {rule}", (),
                    not_applicable=f"{_NOT_APPLICABLE[rule]} ({_file(parts[0])})", rules=(rule,)))
        return units

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        spots, _notes = material_spots(ctx, NAME)
        nodes, _notes = material_nodes(ctx, NAME)
        found = [f for find in (_missing, _dropped, _differs, _undeclared, _moved) for f in find(spots)]
        return [f for f in (*found, *_extra(nodes)) if only is None or f.item in only]

    def coverage(self, ctx: SceneCtx) -> list[str]:
        _, notes = material_spots(ctx, NAME)
        return list(notes)

