"""A light bake read for the gate: `<scene>/bake/` as plain data.

`model-kit bake` writes `<scene>/bake/` holding `<layout>.glb` (the placed layout; each part is a
node `<placement>/<part>`, and a part a camera sees carries a lightmap UV on the TEXCOORD index
`bake.json` records), one half-float EXR per layer and `bake.json`. `load_bake` reads that folder
into a `BakeData`; the checks do no file I/O.

- `uv[node]` is the lightmap UV of each seen part, (n_tris, 3, 2), per triangle corner. The .glb
  stores v from the top, as the picture's rows run, so a texel is `(u * size, v * size)` with no
  flip. A triangle of an unseen face has its three corners at one point (zero area).
- `positions[node]` is the same triangles' corners in the world, (n_tris, 3, 3), in glTF axes:
  each node's own transform and every parent's applied.
- `normals[node]` is the same triangles' vertex normals in the world, (n_tris, 3, 3): the .glb's
  NORMAL with each node's world matrix applied (unit length). A .glb with no NORMAL gets each
  triangle's flat face normal at all three corners.
- `stored[node]` is the same corners as the .glb stores them, (n_tris, 3, 3) float32 in the
  mesh's own frame, before any node transform: what float32 rounding acts on.
- `files` is the picture files the folder holds (every `*.exr`), whether or not `bake.json`
  lists them; `layers[name].pixels` is the picture as (H, W, 3) float32, or None when the file is
  not on disk.
- `reflections[point]` is the reflection picture of each stage reflection point (empty when the
  record has none): its `position`, `size` (the long side; the picture is `size` wide and `size //
  2` high), the `placements` that mirror it, and per layer the picture's file and its pixels
  ((H, W, 3) float32, top row first, or None when the file is not on disk). Its units are
  radiance; a record that lists reflections without `"reflection_units": "radiance"` is refused.
- `lights[id]` is each record of `bake.json`'s `lights` (the stage lights as placed, in the
  layout's glTF frame), `layers[name].lights` the ids a layer bakes and `layers[name].baked_lights`
  the kind, colour and strength Blender was given for each. `full_layers` and `mode` say which
  layers hold direct light (`has_direct`). A record with no `lights` has none: empty.
- `materials[node]` is what each primitive of that node carries (`core.glb.glb_materials`), read
  from the same .glb, for every mesh node, seen or not.
- `gltf_materials[node]` is the same primitives' materials as the .glb's JSON holds them (a
  `materials` object, or None for a primitive with none), every key kept: `no_light_map` reads
  what `materials` leaves out (an unlit material, a texture on any slot, any extension).

Parts that show no light map. A page draws the light map as the diffuse light of its surface, so a
surface whose diffuse share is exactly 0 never shows it (`no_light_map`, `diffuse_free`). The
glTF model gives that share as `(1 - metallic) x (1 - transmission)` of the dielectric's diffuse
lobe: glTF 2.0, Appendix B.3.5 "Metal BRDF and Dielectric BRDF", `material = mix(dielectric_brdf,
metal_brdf, metallic)` with `c_diff = lerp(baseColor.rgb, black, metallic)`
(https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#metal-brdf-and-dielectric-brdf), and
`KHR_materials_transmission`, section "Transmission BTDF": `base = mix(diffuse_brdf(baseColor),
specular_btdf(...), transmission)`
(https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_transmission).
The page's three.js does the same (the vendored
r170, `js/vendor/three.module.min.js`): `lights_fragment_maps` adds the light map to `irradiance`
and nothing else, `lights_fragment_end` passes `irradiance` to `RE_IndirectDiffuse` alone,
`RE_IndirectDiffuse_Physical` adds `irradiance x BRDF_Lambert(material.diffuseColor)`,
`lights_physical_fragment` sets `material.diffuseColor = diffuseColor.rgb x (1.0 -
metalnessFactor)`, and `transmission_fragment` ends `totalDiffuse = mix(totalDiffuse,
transmitted.rgb, material.transmission)`. Sheen and the environment's diffuse term read
`iblIrradiance` (the environment), never the light map. `js/bake-mixer.js` sets `lightMap` in both
modes, and in `full` mode zeroes the live terms before the light map is added; its reflections set
`envMap` and drop the environment's diffuse line; its glow sets `emissive`. None of them reads the
light map another way, so this holds in an `indirect` bake as in a `full` one.

`diffuse_free` is deliberately narrow: it proves the share is 0 only from factors it reads. A
material is diffuse-free when it is lit (no `KHR_materials_unlit`: GLTFLoader makes that a
`MeshBasicMaterial`, which adds the light map times the base colour whatever the metalness),
carries no texture on any slot (a pattern on metalness or transmission can bring the share above 0
anywhere), uses no extension but `KHR_materials_transmission` and `KHR_materials_ior` (a clear
coat, a sheen or any other is judged as before), and has `metallicFactor` exactly 1 (the glTF
default when left out) or `transmissionFactor` exactly 1. No threshold: 0.99 is judged. A
primitive with no material is judged: GLTFLoader draws it with a default of metal 1, but the
file states no finish for it, so nothing is proven.

One rule, read on both sides of the bake. `hidden_reason` decides, from a part's primitives'
materials as glTF JSON, that no pixel of it shows its light map. The checks feed it the baked
.glb's JSON (`no_light_map`). The bake (`blender/bake_render.py`) feeds it the JSON of the pack
.glb it imports each piece from, leaves those parts' texels out of the texels a placement's
`noise` and `error` are measured over (`bake_grid.judged_masks`), and records them in
`bake.json` as `left_out` ({"<placement>/<part>": why}). `left_out` is None for a record
written before the bake did so: its noise and error count every seen texel of a placement.

A scene with no `bake/` folder has no bake: `load_bake` returns None.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from model_kit.core.bake_record import BOX_OFF, MANIFEST, read_record
from model_kit.core.errors import ManifestError
from model_kit.core.exr import read_exr
from model_kit.core.geom import face_normals
from model_kit.core.glb import (
    GlbFile,
    GlbMaterial,
    glb_materials,
    glb_mesh_attributes,
    glb_nodes,
    glb_parents,
    glb_skin,
    node_index,
    read_glb_json,
)
from model_kit.core.tolerances import FLOAT32_EPS, NODE_FLOAT32_ULPS

BAKE_DIR = "bake"


@dataclass(frozen=True, eq=False)
class BakeLayer:
    """One layer of the bake: its picture file, the noise and error `bake.json` records per
    placement, the picture's pixels (None when the file is not on disk), and its lights: their
    ids and, per id, the kind, colour and strength Blender baked it at."""

    picture: str
    noise: dict[str, float] = field(default_factory=dict)
    error: dict[str, float] = field(default_factory=dict)
    pixels: np.ndarray | None = None  # (H, W, 3) float32, top row first
    lights: tuple[str, ...] = ()
    baked_lights: dict[str, dict] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class BakeReflection:
    """One reflection point: where it is, the long side of its pictures, the placements that mirror
    it, and per layer the picture's file and its pixels (None when the file is not on disk)."""

    position: tuple[float, float, float]
    size: int
    placements: tuple[str, ...]
    pictures: dict[str, str]  # layer -> file
    pixels: dict[str, np.ndarray | None]  # layer -> (H, W, 3) float32, top row first


@dataclass(frozen=True, eq=False)
class BakeData:
    mode: str
    layers: dict[str, BakeLayer]
    uv: dict[str, np.ndarray]  # "<placement>/<part>" -> (n_tris, 3, 2) lightmap UV per corner
    positions: dict[str, np.ndarray]  # "<placement>/<part>" -> (n_tris, 3, 3) world corners
    normals: dict[str, np.ndarray]  # (n_tris, 3, 3) world-frame vertex normals, unit length
    size: int  # the shipped picture's side, in pixels
    unseen: frozenset[str]  # placements' parts no camera sees (no lightmap)
    files: frozenset[str]  # the pictures on disk
    # (n_tris, 3, 3) the same corners as the .glb stores them: float32, the mesh's own frame. The
    # seam check reads how far float32 can tilt each face's normal from them. Empty: no record.
    stored: dict[str, np.ndarray] = field(default_factory=dict)
    # "<placement>/<part>" -> what each primitive's material carries, from `<layout>.glb`
    materials: dict[str, tuple[GlbMaterial | None, ...]] = field(default_factory=dict)
    # "<placement>/<part>" -> each primitive's material as the .glb's JSON holds it (None: none)
    gltf_materials: dict[str, tuple[Mapping[str, Any] | None, ...]] = field(default_factory=dict)
    # point id -> its reflection pictures. Empty: the record has no reflections.
    reflections: dict[str, BakeReflection] = field(default_factory=dict)
    # light id -> its `bake.json` record, as placed. Empty: the record has no lights.
    lights: dict[str, dict] = field(default_factory=dict)
    full_layers: tuple[str, ...] = ()  # an `indirect` bake's layers that hold direct light
    # "<placement>/<part>" -> why: the parts whose texels the bake left out of its placement's
    # noise and error (`hidden_reason` on the pack's materials). None: a record from before the
    # bake did so, whose noise and error count every seen texel of a placement.
    left_out: dict[str, str] | None = None
    layout: str = ""  # the layout that was baked. "": not recorded
    live: frozenset[str] = frozenset()  # its placements that move, so the bake leaves them out
    # placement -> how far its baked parts' boxes stood from the scene's when it was baked, where that
    # was more than a rounding; None for a record that does not say
    box_off: Mapping[str, float] | None = None

    def has_direct(self, layer: str) -> bool:
        """Whether `layer`'s picture holds its lamps' direct light: every layer of a `full`
        bake, and an `indirect` bake's `full_layers`."""
        return self.mode == "full" or layer in self.full_layers


# The extensions `diffuse_free` reads: a material with any other is judged, never proven free.
DIFFUSE_FREE_EXTENSIONS = frozenset({"KHR_materials_transmission", "KHR_materials_ior"})


def placement_of(node: str) -> str:
    """The placement a baked part stands in: `<placement>/<part>` names each of them."""
    return node.rsplit("/", 1)[0]


def _has_texture(value: Any) -> bool:
    """Whether a glTF JSON value holds a texture reference anywhere: a key ending in `Texture`."""
    if isinstance(value, Mapping):
        return any(str(k).endswith("Texture") or _has_texture(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_has_texture(v) for v in value)
    return False


def diffuse_free(material: Mapping[str, Any] | None) -> str | None:
    """Why `material` (one glTF `materials` object) has a diffuse share of exactly 0, so no pixel
    drawn with it shows its light map: "metal 1" or "transmission 1". None when that is not proven
    (see the module docstring): no material, an unlit one, a texture on any slot, an extension
    other than `DIFFUSE_FREE_EXTENSIONS`, or a metalness and a transmission both under 1."""
    if not isinstance(material, Mapping):
        return None
    extensions = material.get("extensions", {}) or {}
    if not isinstance(extensions, Mapping) or set(extensions) - DIFFUSE_FREE_EXTENSIONS:
        return None
    if _has_texture(material):
        return None
    pbr = material.get("pbrMetallicRoughness", {}) or {}
    transmission = extensions.get("KHR_materials_transmission", {}) or {}
    metal = pbr.get("metallicFactor", 1.0) if isinstance(pbr, Mapping) else None
    clear = (transmission.get("transmissionFactor", 0.0)
             if isinstance(transmission, Mapping) else None)
    if metal == 1.0 and not isinstance(metal, bool):
        return "metal 1"
    if clear == 1.0 and not isinstance(clear, bool):
        return "transmission 1"
    return None


def hidden_reason(materials: tuple[Mapping[str, Any] | None, ...] | None) -> str | None:
    """Why no pixel of a part shows its light map, given its primitives' materials as glTF JSON:
    every one is `diffuse_free`, each named with its reason (`Glass.001 transmission 1`). None
    when that is not proven: no primitive, no record, or one material that is not diffuse-free.
    The checks (`no_light_map`) and the bake (`blender/bake_render.py`) both read this rule."""
    entries = tuple(materials or ())
    reasons = [diffuse_free(m) for m in entries]
    if not entries or not all(reasons):
        return None
    return ", ".join(dict.fromkeys(f"{m.get('name', '')} {r}".strip()
                                   for m, r in zip(entries, reasons, strict=True)))


def no_light_map(bake: BakeData) -> dict[str, str]:
    """Each seen part (a node of `bake.uv`) on which no pixel shows its light map, with why
    (`hidden_reason` on the baked .glb's materials). A part with no record in `gltf_materials`,
    or no primitive, is judged."""
    out = {}
    for node in sorted(bake.uv):
        why = hidden_reason(bake.gltf_materials.get(node))
        if why is not None:
            out[node] = why
    return out


def counted_hidden(bake: BakeData) -> dict[str, dict[str, str]]:
    """{placement: {part: why}} for each placement that holds a part showing its light map and a
    part that shows none (`no_light_map`) whose texels the record's `noise` and `error` still
    count: every such part when `bake.json` has no `left_out` (a record from before the bake left
    them out), else each the bake did not leave out. Both checks that read those numbers name
    these placements: there a hidden part's texels widen or narrow the others' verdict."""
    hidden = no_light_map(bake)
    left = bake.left_out or {}
    out: dict[str, dict[str, str]] = {}
    for node in sorted(bake.uv):
        placement = placement_of(node)
        if node in hidden and node not in left:
            out.setdefault(placement, {})[node] = hidden[node]
    shown = {placement_of(n) for n in bake.uv if n not in hidden}
    return {p: parts for p, parts in out.items() if p in shown}


def by_reason(parts: Mapping[str, str]) -> dict[str, list[str]]:
    """{why: [part, ...]}: parts grouped by their reason, in first-seen order, so a line can name
    every part that one material keeps dark."""
    out: dict[str, list[str]] = {}
    for part, why in parts.items():
        out.setdefault(why, []).append(part)
    return out


def gltf_node_materials(js: dict) -> dict[str, tuple[Mapping[str, Any] | None, ...]]:
    """Each mesh node's primitives' materials as the JSON holds them, keyed and ordered as
    `glb_materials` keys them (the first of two nodes that share a name). An index the file lacks
    reads as None (no material); `glb_materials` raises on it first."""
    raw = js.get("materials", [])
    out: dict[str, tuple[Mapping[str, Any] | None, ...]] = {}
    for node in js.get("nodes", []):
        name, mesh = node.get("name"), node.get("mesh")
        if mesh is None or name in out:
            continue
        prims = js["meshes"][mesh]["primitives"]
        out[name] = tuple(raw[p["material"]] if isinstance(p.get("material"), int)
                          and 0 <= p["material"] < len(raw) else None for p in prims)
    return out


def _rotation(q: tuple[float, float, float, float]) -> np.ndarray:
    """The 3x3 matrix of a glTF `[x, y, z, w]` rotation."""
    x, y, z, w = (float(c) for c in q)
    n = x * x + y * y + z * z + w * w
    s = 0.0 if n == 0 else 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def node_worlds(glb) -> dict[int, np.ndarray]:
    """The 4x4 world matrix of each node of a .glb, by its index in the file: its own scale, rotation
    and translation, then each parent's."""
    nodes, parents = glb_nodes(glb), glb_parents(glb)
    out: dict[int, np.ndarray] = {}
    for start in range(len(nodes)):
        chain: list[int] = []
        at: int | None = start
        while at is not None and at not in out:
            if at in chain:
                raise ManifestError(f"node {nodes[at].name!r} is its own ancestor")
            chain.append(at)
            at = parents[at]
        for i in reversed(chain):
            local = np.eye(4)
            local[:3, :3] = _rotation(nodes[i].rotation) * np.asarray(nodes[i].scale, dtype=float)
            local[:3, 3] = nodes[i].translation
            up = parents[i]
            out[i] = local if up is None else out[up] @ local
    return out


def vertex_worlds(glb, worlds: dict[int, np.ndarray], node: str, attrs: dict) -> np.ndarray:
    """What puts the vertices of `node`'s mesh in the world, as the file's nodes stand
    (`worlds`, from `node_worlds`): its world
    matrix (4, 4), or, for a skinned mesh, one matrix a vertex (V, 4, 4), its joints' by their
    weights. glTF ignores a skinned mesh's own node."""
    skin = glb_skin(glb, node)
    if skin is None:
        return worlds[node_index(glb, node)]
    joints, unbind = skin
    moves = np.stack([worlds[joint] for joint in joints]) @ unbind
    out = np.zeros((len(attrs["POSITION"]), 4, 4))
    total = np.zeros(len(out))
    for k in itertools.count():
        if f"JOINTS_{k}" not in attrs:
            break
        weights = attrs[f"WEIGHTS_{k}"].astype(np.float64)
        out += np.einsum("vj,vjab->vab", weights, moves[attrs[f"JOINTS_{k}"].astype(np.int64)])
        total += weights.sum(axis=1)
    if not (total > 0.0).all():
        raise ManifestError(f"{glb.path}: node {node!r} is skinned, and a vertex has no weight")
    return out / total[:, None, None]


def in_world(moves: np.ndarray, points: np.ndarray) -> np.ndarray:
    """`points` (V, 3) moved by `vertex_worlds`' answer."""
    points = points.astype(np.float64)
    if moves.ndim == 2:
        return points @ moves[:3, :3].T + moves[:3, 3]
    return np.einsum("vab,vb->va", moves[:, :3, :3], points) + moves[:, :3, 3]


def box_of(tris: np.ndarray) -> np.ndarray:
    points = np.asarray(tris, dtype=float).reshape(-1, 3)
    return np.stack([points.min(axis=0), points.max(axis=0)])


def box_rounding(tris: np.ndarray, position) -> float:
    """How far float32 can move a part placed at `position`: a corner is a sum of the piece's own
    coordinates, each times a turn, and the position, and the .glb and Blender hold each of them as
    float32. So it is a few roundings of the largest of them (`NODE_FLOAT32_ULPS`)."""
    reach = np.abs(box_of(tris)).max(axis=0).sum() + np.abs(position).max()
    return NODE_FLOAT32_ULPS * FLOAT32_EPS * float(reach)


def baked_boxes(glb, parts: Iterable[str]) -> dict[str, np.ndarray]:
    """The box in the world of each of `parts` of a baked .glb."""
    worlds = node_worlds(glb)
    out = {}
    for node in parts:
        attrs = glb_mesh_attributes(glb, node)
        at = in_world(vertex_worlds(glb, worlds, node, attrs), attrs["POSITION"])
        if len(attrs["indices"]):
            out[node] = box_of(at[attrs["indices"]])
    return out


def area2(tri: np.ndarray) -> np.ndarray:
    """Twice the signed area of each triangle in (n, 3, 2)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])


def _covered_cells(uv: np.ndarray, size: int, edges: bool):
    """For each triangle of `uv` (n, 3, 2) that owns a texel on a `size` px picture, in order:
    the (row, column) of its first candidate texel and the boolean block `inside` of the
    candidates whose centres lie inside it. A triangle with zero area, or one whose box holds no
    centre, yields nothing."""
    px = uv * size
    for tri, area in zip(px, area2(px), strict=True):
        if area == 0.0:
            continue
        lo = np.maximum(np.ceil(tri.min(axis=0) - 0.5), 0).astype(int)
        hi = np.minimum(np.floor(tri.max(axis=0) - 0.5), size - 1).astype(int)
        if (hi < lo).any():
            continue
        xs = np.arange(lo[0], hi[0] + 1) + 0.5
        ys = np.arange(lo[1], hi[1] + 1) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        inside = np.ones(gx.shape, dtype=bool)
        for i in range(3):
            p, q = tri[i], tri[(i + 1) % 3]
            edge = (q[0] - p[0]) * (gy - p[1]) - (q[1] - p[1]) * (gx - p[0])
            inside &= edge * area >= 0.0 if edges else edge * area > 0.0
        yield lo, inside


def texels(uv: np.ndarray, size: int, *, edges: bool = False) -> np.ndarray:
    """The flat ids (`row * size + column`, unique, ascending) of the texels whose centres lie
    strictly inside a triangle of `uv` (n, 3, 2), on a `size` px picture. A triangle with zero
    area owns none. With `edges`, a centre on a triangle's edge counts as inside too, as the
    bake's own mask counts it: then the triangles of one island cover their shared edges with no
    gap."""
    taken = np.zeros(size * size, dtype=bool)  # one flag per texel, set by any triangle
    for lo, inside in _covered_cells(uv, size, edges):
        rows, cols = np.nonzero(inside)
        taken[(rows + lo[1]) * size + cols + lo[0]] = True
    return np.flatnonzero(taken).astype(np.int64, copy=False)


def texel_claims(uv: np.ndarray, size: int) -> np.ndarray:
    """(size * size,) how many triangles of `uv` each texel's centre lies strictly inside, by the
    flat ids `texels` gives."""
    claims = np.zeros((size, size), dtype=np.int32)
    for lo, inside in _covered_cells(uv, size, False):
        claims[lo[1]:lo[1] + inside.shape[0], lo[0]:lo[0] + inside.shape[1]] += inside
    return claims.ravel()


def any_texel(uv: np.ndarray, size: int) -> bool:
    """Whether `texels(uv, size)` holds any id, found without building the set: it stops at the
    first triangle that owns a texel."""
    return any(inside.any() for _, inside in _covered_cells(uv, size, False))


def _read_layers(folder: Path, record: dict, files: frozenset[str]) -> dict[str, BakeLayer]:
    layers = {}
    for name, entry in record["layers"].items():
        picture = entry["picture"]
        pixels = read_exr(folder / picture) if picture in files else None
        layers[name] = BakeLayer(
            picture=picture,
            noise={k: float(v) for k, v in entry.get("noise", {}).items()},
            error={k: float(v) for k, v in entry.get("error", {}).items()},
            pixels=pixels, lights=tuple(entry.get("lights", ())),
            baked_lights=dict(entry.get("baked_lights", {})))
    return layers


def _read_reflections(folder: Path, record: dict,
                      files: frozenset[str]) -> dict[str, BakeReflection]:
    """The record's `reflections`, each listed picture read when it is on disk."""
    return {point: BakeReflection(
        position=tuple(float(c) for c in entry["position"]), size=entry["size"],
        placements=tuple(entry["placements"]), pictures=dict(entry["pictures"]),
        pixels={layer: read_exr(folder / name) if name in files else None
                for layer, name in entry["pictures"].items()})
            for point, entry in record.get("reflections", {}).items()}


def _world_normals(attrs: dict, tri: np.ndarray, moves: np.ndarray,
                   corners: np.ndarray) -> np.ndarray:
    """Unit vertex normals (n_tris, 3, 3) in the world: the NORMAL attribute through the inverse
    transpose of the matrix that moves it (`vertex_worlds`; right under a non-uniform scale), or,
    with no NORMAL, each triangle's face normal from its world `corners`."""
    if "NORMAL" in attrs:
        back = np.linalg.inv(moves[..., :3, :3])
        normal = attrs["NORMAL"].astype(np.float64)
        out = (normal[tri] @ back if back.ndim == 2
               else np.einsum("va,vab->vb", normal, back)[tri])
    else:
        face = face_normals(corners)
        out = np.repeat(face[:, None, :], 3, axis=1)
    length = np.linalg.norm(out, axis=2, keepdims=True)
    return out / np.where(length == 0.0, 1.0, length)


def load_bake(scene: Path) -> BakeData | None:
    """The bake of scene folder `scene`, or None when it has no `bake/` folder. A `bake/` with
    no `bake.json` or no .glb, a part the record names that the .glb lacks, a still part of the
    .glb that the record does not name (`_check_recorded`), or a picture the reader cannot read
    raises `ManifestError`; so does a record `read_record` refuses."""
    folder = Path(scene) / BAKE_DIR
    if not folder.is_dir():
        return None
    manifest = folder / MANIFEST
    if not manifest.is_file():
        raise ManifestError(f"{folder}: no {MANIFEST}")
    record = read_record(manifest)
    layout, size = record["layout"], record["size"]
    try:
        channel, mode = record["uv_channel"], record["mode"]
        unseen = frozenset(record.get("unseen", ()))
    except (KeyError, TypeError) as exc:
        raise ManifestError(f"{manifest}: not a bake record: {exc!r}") from exc
    glb = folder / f"{layout}.glb"
    if not glb.is_file():
        raise ManifestError(f"{folder}: {MANIFEST} names layout {layout!r}, but {glb.name} "
                            "is not there")
    layout_file = GlbFile(glb)
    materials = glb_materials(layout_file)
    files = frozenset(p.name for p in folder.glob("*.exr") if not p.name.startswith("."))
    names = {n.name for n in glb_nodes(layout_file)}
    worlds = node_worlds(layout_file)
    uv: dict[str, np.ndarray] = {}
    positions: dict[str, np.ndarray] = {}
    normals: dict[str, np.ndarray] = {}
    stored: dict[str, np.ndarray] = {}
    for node, index in sorted(channel.items()):
        if node not in names:
            raise ManifestError(f"{manifest}: uv_channel names {node!r}, which {glb.name} lacks")
        attrs = glb_mesh_attributes(layout_file, node)
        key = f"TEXCOORD_{index}"
        if key not in attrs:
            raise ManifestError(f"{glb}: node {node!r} has no {key}, as {MANIFEST} records")
        tri = attrs["indices"].reshape(-1, 3)
        uv[node] = attrs[key][tri].astype(np.float64)
        moves = vertex_worlds(layout_file, worlds, node, attrs)
        stored[node] = attrs["POSITION"][tri]
        positions[node] = in_world(moves, attrs["POSITION"])[tri]
        normals[node] = _world_normals(attrs, tri, moves, positions[node])
    _check_recorded(manifest, glb, materials, channel, unseen, record.get("live", ()))
    if not record["layers"]:
        raise ManifestError(f"{manifest}: the record lists no layer, so there is no light to check; "
                            "bake again")
    lights = {light["id"]: light for light in record.get("lights", ())}
    return BakeData(mode=mode, layers=_read_layers(folder, record, files), uv=uv,
                    positions=positions, normals=normals, size=size, unseen=unseen, files=files,
                    stored=stored, materials=materials,
                    gltf_materials=gltf_node_materials(read_glb_json(layout_file)),
                    reflections=_read_reflections(folder, record, files),
                    lights=lights, full_layers=tuple(record.get("full_layers", ())),
                    left_out=_read_left_out(manifest, record), layout=layout,
                    live=frozenset(record.get("live", ())), box_off=record.get(BOX_OFF))


def _check_recorded(manifest: Path, glb: Path, parts: Iterable[str], channel: Mapping[str, int],
                    unseen: frozenset[str], live: Iterable[str]) -> None:
    """The record says of each still part of the .glb whether a camera sees it: it stands in
    `uv_channel` or in `unseen`. The checks go through `uv_channel`, so a part in neither would be
    measured by none, and a record with no seen part would leave them nothing."""
    if not channel:
        raise ManifestError(f"{manifest}: uv_channel names no part, so no light map would be "
                            "checked; bake again")
    lost = sorted(p for p in parts
                  if p not in channel and p not in unseen and placement_of(p) not in set(live))
    if lost:
        raise ManifestError(f"{manifest}: {glb.name} holds {lost}, which the record names neither "
                            "in uv_channel nor in unseen; bake again")


def _read_left_out(manifest: Path, record: dict) -> dict[str, str] | None:
    """`bake.json`'s `left_out` ({part: why}), or None for a record that has none."""
    if "left_out" not in record:
        return None
    raw = record["left_out"]
    if not isinstance(raw, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                            for k, v in raw.items()):
        raise ManifestError(f"{manifest}: left_out is not a map of part names to reasons")
    return dict(raw)
