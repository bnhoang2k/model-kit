"""A .glb's JSON chunk and its node table, read with `struct` and `strict_json` only.

`read_glb_json` returns the glTF JSON. `glb_nodes` turns its `nodes` into `GlbNode` records in
file order: a node's name, its parent's name, its local transform (glTF order, `[x, y, z, w]`
rotation) and the name of its mesh. A node without a name, a node with two parents, a mesh
without a name, or a node that carries a `matrix` instead of a transform raises, because the
checks that read the table compare names. Two nodes may share a name (a real glTF can give a
bone and an object one name): the table keeps both, parents are resolved by index, and the
export-hygiene check reports the duplicate.

`glb_mesh_attributes` reads one node's mesh into numpy arrays: each vertex attribute under its
glTF name (`POSITION`, `TEXCOORD_0`, ...) and the triangle `indices`. `glb_node_primitives`
gives the same, one triangle primitive at a time with its material index.

`glb_materials` reads what each primitive's material really carries (`GlbMaterial`): its name,
the `extras` the maker writes (`material` is the key, `law` the rule), the surface values under
the pack record's own field names, and its pictures (`GlbPicture`). `values` holds the file's
numbers as stored, with no rounding and no unit change, and leaves out a value equal to the glTF
default, so an absent key reads as the default. The one unit that differs from the record is the
anisotropy rotation: the file stores radians, so it is `anisotropy.rotation_rad`. The defaults
are glTF 2.0's (`pbrMetallicRoughness`) and each `KHR_materials_*` extension's. A picture's role
is its glTF slot: `baseColorTexture` is `base`, `metallicRoughnessTexture` is `roughness` and
`normalTexture` is `normal` (the names of a pattern's pictures). A texture on another slot is not
read. `materials_to_json` and `materials_from_json` write and read the table a scene folder keeps
under `materials/`.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property, partial
from pathlib import Path
from typing import Any

import numpy as np

from model_kit.core import strict_json
from model_kit.core.errors import ManifestError
from model_kit.core.pictures import PictureStats, picture_stats
from model_kit.core.png import read_png

_MAGIC = b"glTF"
_JSON_CHUNK = b"JSON"
_BIN_CHUNK = b"BIN\x00"
_HEADER = 12
_CHUNK_HEAD = 8
# glTF accessor component types, and the number of components of each accessor type.
_COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
              5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


@dataclass(frozen=True)
class GlbNode:
    """One node of a .glb. `parent` and `mesh` are names, or None."""

    name: str
    parent: str | None = None
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    mesh: str | None = None


def node_name(piece: str, part: str) -> str:
    """The name of the node that carries a piece's part: `<piece>/<part>`. A Blender object
    name is global, so the build names each part object this way (`blender.build.object_name`),
    and the exporter keeps the name as the node's."""
    return f"{piece}/{part}"


class GlbFile:
    """A .glb read from disk once, for a caller that asks several questions of one file. Every
    reader here takes one in place of a path. The JSON is read when first asked for, and so is the
    binary chunk, which a file may lack. Do not change what `json` returns: every reader shares it."""

    def __init__(self, path) -> None:
        self.path = Path(path)

    @cached_property
    def data(self) -> bytes:
        try:
            return self.path.read_bytes()
        except OSError as exc:
            raise ManifestError(f"{self.path}: cannot read the .glb: {exc}") from exc

    @cached_property
    def json(self) -> dict:
        return _json_chunk(self.path, self.data)

    @cached_property
    def binary(self) -> bytes:
        return _bin_chunk(self.path, self.data)


def _opened(glb) -> GlbFile:
    return glb if isinstance(glb, GlbFile) else GlbFile(glb)


def read_glb_json(glb) -> dict:
    """The JSON chunk of a .glb (a path or a `GlbFile`). A file that is not a .glb, or lacks the
    chunk, raises."""
    return _opened(glb).json


def _json_chunk(path: Path, data: bytes) -> dict:
    if len(data) < _HEADER + _CHUNK_HEAD or data[:4] != _MAGIC:
        raise ManifestError(f"{path}: not a .glb file (no 'glTF' header)")
    length, kind = struct.unpack_from("<I4s", data, _HEADER)
    start = _HEADER + _CHUNK_HEAD
    if kind != _JSON_CHUNK or start + length > len(data):
        raise ManifestError(f"{path}: the .glb's first chunk is not a whole JSON chunk")
    try:
        return strict_json.loads(data[start:start + length])
    except ValueError as exc:
        raise ManifestError(f"{path}: the .glb's JSON chunk is not valid JSON: {exc}") from exc


def glb_nodes(glb) -> list[GlbNode]:
    """The node table of a .glb (a path or a `GlbFile`), in file order."""
    glb = _opened(glb)
    path, js = glb.path, glb.json
    raw_nodes = js.get("nodes", [])
    meshes = js.get("meshes", [])
    names: list[str] = []
    for i, node in enumerate(raw_nodes):
        name = node.get("name")
        if not isinstance(name, str) or not name:
            raise ManifestError(f"{path}: nodes[{i}] has no name")
        names.append(name)
    parent: dict[int, str] = {}
    for i, node in enumerate(raw_nodes):
        for child in node.get("children", []):
            if not isinstance(child, int) or not 0 <= child < len(names):
                raise ManifestError(f"{path}: node {names[i]!r} lists child {child!r}, "
                                    "which is no node")
            if child in parent:
                raise ManifestError(f"{path}: node {names[child]!r} has two parents: "
                                    f"{parent[child]!r} and {names[i]!r}")
            parent[child] = names[i]
    out = []
    for i, node in enumerate(raw_nodes):
        if "matrix" in node:
            raise ManifestError(f"{path}: node {names[i]!r} carries a matrix; the exporter "
                                "writes translation, rotation and scale")
        mesh = node.get("mesh")
        mesh_name = None
        if mesh is not None:
            if not isinstance(mesh, int) or not 0 <= mesh < len(meshes):
                raise ManifestError(f"{path}: node {names[i]!r} names mesh {mesh!r}, "
                                    "which is not in the file")
            mesh_name = meshes[mesh].get("name")
            if not isinstance(mesh_name, str) or not mesh_name:
                raise ManifestError(f"{path}: the mesh of node {names[i]!r} has no name")
        out.append(GlbNode(
            name=names[i], parent=parent.get(i),
            translation=_numbers(path, names[i], node, "translation", 3, (0.0, 0.0, 0.0)),
            rotation=_numbers(path, names[i], node, "rotation", 4, (0.0, 0.0, 0.0, 1.0)),
            scale=_numbers(path, names[i], node, "scale", 3, (1.0, 1.0, 1.0)),
            mesh=mesh_name,
        ))
    return out


def _numbers(path: Path, node: str, raw: dict, key: str, n: int, default: tuple) -> tuple:
    """A node's transform part; glTF's own default when the file leaves it out."""
    if key not in raw:
        return default
    value = raw[key]
    if (not isinstance(value, list) or len(value) != n
            or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)):
        raise ManifestError(f"{path}: node {node!r}: {key} must be {n} numbers, got {value!r}")
    return tuple(float(v) for v in value)


def nodes_to_json(nodes: list[GlbNode]) -> list[dict[str, Any]]:
    """A node table as the JSON list `nodes_from_json` reads."""
    return [{"name": n.name, "parent": n.parent, "translation": list(n.translation),
             "rotation": list(n.rotation), "scale": list(n.scale), "mesh": n.mesh}
            for n in nodes]


def nodes_from_json(path: Path, raw: Any) -> list[GlbNode]:
    """Read a node table written by `nodes_to_json`. Each failure names `path` and the node."""
    if not isinstance(raw, list):
        raise ManifestError(f"{path}: the node table must be a list, got {type(raw).__name__}")
    out = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or set(item) != {"name", "parent", "translation",
                                                       "rotation", "scale", "mesh"}:
            raise ManifestError(f"{path}: nodes[{i}] must hold exactly name, parent, translation, "
                                f"rotation, scale and mesh, got {item!r}")
        name = item["name"]
        for key in ("name", "parent", "mesh"):
            if item[key] is not None and not isinstance(item[key], str):
                raise ManifestError(f"{path}: nodes[{i}].{key} must be a string or null")
        if not name:
            raise ManifestError(f"{path}: nodes[{i}] has no name")
        out.append(GlbNode(
            name=name, parent=item["parent"],
            translation=_numbers(path, name, item, "translation", 3, ()),
            rotation=_numbers(path, name, item, "rotation", 4, ()),
            scale=_numbers(path, name, item, "scale", 3, ()), mesh=item["mesh"],
        ))
    names = [n.name for n in out]
    for n in out:
        if n.parent is not None and n.parent not in names:
            raise ManifestError(f"{path}: node {n.name!r} has parent {n.parent!r}, "
                                "which is no node of the table")
    return out


def _bin_chunk(path: Path, data: bytes) -> bytes:
    start = _HEADER
    while start + _CHUNK_HEAD <= len(data):
        length, kind = struct.unpack_from("<I4s", data, start)
        body = start + _CHUNK_HEAD
        if kind == _BIN_CHUNK:
            return data[body:body + length]
        start = body + length
    raise ManifestError(f"{path}: the .glb has no binary chunk")


def _accessor(path: Path, js: dict, blob: bytes, index: int) -> np.ndarray:
    """One accessor as an array of shape (count,) for a scalar, else (count, width). A sparse
    accessor, a component type this reader does not know, or a value that is not a number raises
    (glTF 2.0, "Vertex Attributes": the data must not contain infinite or NaN values)."""
    accessors = js.get("accessors", [])
    if not isinstance(index, int) or not 0 <= index < len(accessors):
        raise ManifestError(f"{path}: accessor {index!r} is not in the file")
    acc = accessors[index]
    if "sparse" in acc or "bufferView" not in acc:
        raise ManifestError(f"{path}: accessor {index} is sparse or has no buffer view; this "
                            "reader does not take it")
    dtype = _COMPONENT.get(acc.get("componentType"))
    width = _WIDTH.get(acc.get("type"))
    if dtype is None or width is None:
        raise ManifestError(f"{path}: accessor {index} has component type "
                            f"{acc.get('componentType')!r} and type {acc.get('type')!r}, which "
                            "this reader does not know")
    views = js.get("bufferViews", [])
    if not isinstance(acc["bufferView"], int) or not 0 <= acc["bufferView"] < len(views):
        raise ManifestError(f"{path}: accessor {index} names buffer view {acc['bufferView']!r}, "
                            "which is not in the file")
    view = views[acc["bufferView"]]
    count = acc["count"]
    size = np.dtype(dtype).itemsize
    stride = view.get("byteStride") or size * width
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    # `as_strided` reads wherever it is told: a short or malformed file would read memory past
    # the buffer, so the accessor must end inside its view, and the view inside the BIN chunk.
    counted = isinstance(count, int) and count >= 0
    end = (acc.get("byteOffset", 0) + (count - 1) * stride + size * width
           if counted and count > 0 else 0)
    view_end = view.get("byteOffset", 0) + view.get("byteLength", 0)
    if (not counted or min(start, stride) < 0 or end > view.get("byteLength", 0)
            or view_end > len(blob)):
        raise ManifestError(f"{path}: accessor {index} ({count!r} x {stride} bytes from byte "
                            f"{start}) runs past its buffer view or the file's {len(blob)} "
                            "binary bytes")
    flat = np.frombuffer(blob, dtype=np.uint8)
    rows = np.lib.stride_tricks.as_strided(
        flat[start:], shape=(count, size * width), strides=(stride, 1), writeable=False)
    out = np.ascontiguousarray(rows).view(dtype).reshape(count, width)
    if not np.isfinite(out).all():
        raise ManifestError(f"{path}: accessor {index} holds a value that is not a finite number, "
                            f"in element {int(np.argwhere(~np.isfinite(out))[0, 0])}")
    return out[:, 0].copy() if width == 1 else out.copy()


def glb_node_primitives(glb, node: str) -> list[tuple[int | None, dict[str, np.ndarray]]]:
    """Each triangle primitive of the mesh of the node named `node` of a .glb (a path or a
    `GlbFile`): its material index (None
    when it has none) and its attributes under their glTF names, with its own `indices` (a flat
    array into that primitive's vertices). The name must belong to exactly one node, which holds
    a mesh of triangle primitives. A miss raises."""
    glb = _opened(glb)
    path, js = glb.path, glb.json
    named = [n for n in js.get("nodes", []) if n.get("name") == node]
    if len(named) != 1 or "mesh" not in named[0]:
        raise ManifestError(f"{path}: {len(named)} nodes named {node!r} (need exactly one), or "
                            "it holds no mesh")
    blob = glb.binary
    out: list[tuple[int | None, dict[str, np.ndarray]]] = []
    for prim in js["meshes"][named[0]["mesh"]]["primitives"]:
        if prim.get("mode", 4) != 4:
            raise ManifestError(f"{path}: node {node!r} has a primitive that is not triangles")
        attrs = {k: _accessor(path, js, blob, v) for k, v in prim["attributes"].items()}
        if "indices" in prim:
            attrs["indices"] = _accessor(path, js, blob, prim["indices"]).astype(np.int64)
        else:
            attrs["indices"] = np.arange(len(attrs["POSITION"]), dtype=np.int64)
        out.append((prim.get("material"), attrs))
    return out


def glb_mesh_attributes(glb, node: str) -> dict[str, np.ndarray]:
    """The mesh of the node named `node` of a .glb (a path or a `GlbFile`): each vertex attribute under its glTF name, and the
    triangle `indices` (a flat array into the vertices; the vertices of every primitive are
    joined, and each primitive's indices shifted to match). The name must belong to exactly one
    node, which holds a mesh of triangle primitives that carry the same attributes. A miss
    raises."""
    glb = _opened(glb)
    path = glb.path
    joined: dict[str, list[np.ndarray]] = {}
    indices: list[np.ndarray] = []
    base = 0
    for _material, attrs in glb_node_primitives(glb, node):
        local = attrs.pop("indices")
        if joined and set(attrs) != set(joined):
            raise ManifestError(f"{path}: node {node!r}: its primitives carry different "
                                f"attributes ({sorted(joined)} and {sorted(attrs)})")
        indices.append(local + base)
        for key, value in attrs.items():
            joined.setdefault(key, []).append(value)
        base += len(attrs["POSITION"])
    out = {key: np.concatenate(value) for key, value in joined.items()}
    out["indices"] = np.concatenate(indices)
    return out


def node_index(glb, name: str) -> int:
    """The index of the node named `name`. No such node, or more than one, raises."""
    glb = _opened(glb)
    found = [i for i, n in enumerate(glb.json.get("nodes", [])) if n.get("name") == name]
    if len(found) != 1:
        raise ManifestError(f"{glb.path}: {len(found)} nodes named {name!r} (need exactly one)")
    return found[0]


def glb_parents(glb) -> list[int | None]:
    """The index of each node's parent, in file order. Two copies of one rig in a file have bones of
    the same names, so a chain of parents is followed by index, not by name."""
    nodes = _opened(glb).json.get("nodes", [])
    out: list[int | None] = [None] * len(nodes)
    for i, node in enumerate(nodes):
        for child in node.get("children", []):
            out[child] = i
    return out


def glb_skin(glb, node: str) -> tuple[list[int], np.ndarray] | None:
    """The joints of the skin that the node named `node` wears, as indices of the file's nodes, and
    each one's inverse bind matrix (J, 4, 4), or None for a node with no skin."""
    glb = _opened(glb)
    js = glb.json
    worn = next((n.get("skin") for n in js.get("nodes", []) if n.get("name") == node), None)
    if worn is None:
        return None
    skins = js.get("skins", [])
    if not isinstance(worn, int) or not 0 <= worn < len(skins):
        raise ManifestError(f"{glb.path}: node {node!r} names skin {worn!r}, which is not in the file")
    skin = skins[worn]
    joints = list(skin["joints"])
    if "inverseBindMatrices" not in skin:  # glTF: each is the identity then
        return joints, np.tile(np.eye(4), (len(joints), 1, 1))
    held = _accessor(glb.path, js, glb.binary, skin["inverseBindMatrices"])
    return joints, held.astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)  # column-major


class _WhenRead:
    """A dataclass field that may be given a function in place of its value: the first read calls it
    and keeps the answer. The class itself has no value for it, so the field has no default."""

    def __set_name__(self, owner: type, name: str) -> None:
        self.slot = f"_{name}"

    def __get__(self, record: Any, owner: type) -> Any:
        if record is None:
            raise AttributeError(self.slot)
        value = record.__dict__[self.slot]
        if callable(value):
            value = record.__dict__[self.slot] = value()
        return value

    def __set__(self, record: Any, value: Any) -> None:
        record.__dict__[self.slot] = value


@dataclass(frozen=True)
class GlbPicture:
    """One picture of a material. `role` is `base`, `roughness` or `normal`. `scale` is the
    `KHR_texture_transform` scale as stored, `(1.0, 1.0)` when the picture has no transform.
    `stats` is None for a picture that is not an 8-bit PNG. A picture of a .glb is decoded when its
    `stats` are first read: that is most of the time a baked scene takes to load, and few checks
    ask."""

    role: str
    tex_coord: int
    scale: tuple[float, float]
    stats: PictureStats | None = _WhenRead()


@dataclass(frozen=True)
class GlbMaterial:
    """What one material of a .glb carries. `name` is the file's own name (`Oak.001`), `key` is
    `extras["material"]` (None when the extras hold none) and `law` is `extras["law"]` (empty
    when none). `values` and `pictures` are described in the module doc."""

    name: str
    key: str | None
    law: str
    values: Mapping[str, Any]
    pictures: tuple[GlbPicture, ...]

    def picture(self, role: str) -> GlbPicture | None:
        """The first picture of this role, or None."""
        return next((p for p in self.pictures if p.role == role), None)

    def with_picture(self, role: str, picture: GlbPicture | None) -> GlbMaterial:
        """A new material whose first picture of `role` is `picture`, or is taken out when
        `picture` is None. This material is not changed."""
        first = self.picture(role)
        kept = tuple(picture if p is first else p for p in self.pictures)
        return replace(self, pictures=tuple(p for p in kept if p is not None))


# For each glTF property: (its default, its name in `values`). A nested name is
# `(record field, key)`. Defaults: glTF 2.0 `pbrMetallicRoughness` (baseColorFactor [1,1,1,1],
# metallicFactor 1, roughnessFactor 1) and each extension's own schema: KHR_materials_clearcoat
# (factor 0, roughness 0), _sheen (colour [0,0,0], roughness 0), _anisotropy (strength 0,
# rotation 0), _transmission (factor 0), _ior (1.5), _specular (factor 1, colour [1,1,1]).
_WHITE = (1.0, 1.0, 1.0)
_PBR = {"baseColorFactor": (_WHITE + (1.0,), "base"), "metallicFactor": (1.0, "metal"),
        "roughnessFactor": (1.0, "roughness")}
_EXTENSIONS = {
    "KHR_materials_clearcoat": {"clearcoatFactor": (0.0, ("clear_coat", "amount")),
                                "clearcoatRoughnessFactor": (0.0, ("clear_coat", "roughness"))},
    "KHR_materials_sheen": {"sheenColorFactor": ((0.0, 0.0, 0.0), ("sheen", "color")),
                            "sheenRoughnessFactor": (0.0, ("sheen", "roughness"))},
    "KHR_materials_anisotropy": {"anisotropyStrength": (0.0, ("anisotropy", "strength")),
                                 "anisotropyRotation": (0.0, ("anisotropy", "rotation_rad"))},
    "KHR_materials_transmission": {"transmissionFactor": (0.0, "transmission")},
    "KHR_materials_ior": {"ior": (1.5, "ior")},
    "KHR_materials_specular": {"specularFactor": (1.0, ("specular", "amount")),
                               "specularColorFactor": (_WHITE, ("specular", "color"))},
}
_SLOTS = (("baseColorTexture", "base"), ("metallicRoughnessTexture", "roughness"),
          ("normalTexture", "normal"))

PICTURE_ROLES = tuple(role for _slot, role in _SLOTS)
"""The roles a `GlbPicture` can take, in slot order: the names of a pattern's pictures."""


def _dotted(name: str | tuple[str, str]) -> str:
    return name if isinstance(name, str) else ".".join(name)


GLTF_DEFAULTS: Mapping[str, Any] = {
    **{_dotted(name): default
       for table in (_PBR, *_EXTENSIONS.values()) for default, name in table.values()},
    "base": _WHITE,  # `values["base"]` is the colour, without the alpha
}
"""Each field a `GlbMaterial.values` can hold, under its dotted name (`clear_coat.amount`,
`anisotropy.rotation_rad`), with the glTF default that the file leaves out. One table with the
reader above, so a check that asks what the file leaves out reads the numbers the reader used."""


def _stored(value: Any) -> Any:
    """A JSON value as stored: a list becomes a tuple, a number stays as it is."""
    return tuple(value) if isinstance(value, list) else value


def _carry(values: dict, props: Mapping, table: Mapping) -> None:
    """Put each property of `props` that `table` names and that is not at its default into
    `values`."""
    for prop, (default, name) in table.items():
        if prop not in props:
            continue
        value = _stored(props[prop])
        if value == default:
            continue
        if isinstance(name, tuple):
            values.setdefault(name[0], {})[name[1]] = value
        else:
            values[name] = value


def _values(material: Mapping) -> dict[str, Any]:
    values: dict[str, Any] = {}
    _carry(values, material.get("pbrMetallicRoughness", {}), _PBR)
    if "base" in values:  # the record's `base` is the colour, without the alpha
        values["base"] = values["base"][:3]
        if values["base"] == _WHITE:
            del values["base"]
    for extension, table in _EXTENSIONS.items():
        _carry(values, material.get("extensions", {}).get(extension, {}), table)
    return values


def _image(js: dict, blob: Callable[[], bytes], index: Any) -> bytes | None:
    """The bytes of the PNG that texture `index` shows, or None when the picture is not one this
    reader gets bytes of: a texture or image the file lacks, an image stored as a uri, or one that
    is not a PNG. The picture then has no stats."""
    textures, images = js.get("textures", []), js.get("images", [])
    views = js.get("bufferViews", [])
    if not isinstance(index, int) or not 0 <= index < len(textures):
        return None
    source = textures[index].get("source")
    if not isinstance(source, int) or not 0 <= source < len(images):
        return None
    image = images[source]
    view = image.get("bufferView")
    if (image.get("mimeType") != "image/png" or not isinstance(view, int)
            or not 0 <= view < len(views)):
        return None
    start = views[view].get("byteOffset", 0)
    return blob()[start:start + views[view]["byteLength"]]


def _png_stats(role: str, data: bytes) -> PictureStats | None:
    try:
        codes = np.rint(read_png(data)[..., :3] * 255).astype(np.int64)
    except ManifestError:  # a PNG that is not 8-bit RGB or RGBA
        return None
    return picture_stats(role, codes, 8)


def _picture(js: dict, blob: Callable[[], bytes], role: str, info: Mapping) -> GlbPicture:
    transform = info.get("extensions", {}).get("KHR_texture_transform", {})
    scale = tuple(transform.get("scale", (1.0, 1.0)))
    data = _image(js, blob, info.get("index"))
    stats = None if data is None else partial(_png_stats, role, data)
    return GlbPicture(role=role, tex_coord=transform.get("texCoord", info.get("texCoord", 0)),
                      scale=scale, stats=stats)


def _glb_material(js: dict, blob: Callable[[], bytes], raw: Mapping) -> GlbMaterial:
    extras = raw.get("extras", {})
    pbr = raw.get("pbrMetallicRoughness", {})
    infos = {"base": pbr.get("baseColorTexture"), "roughness": pbr.get("metallicRoughnessTexture"),
             "normal": raw.get("normalTexture")}
    key, law = extras.get("material"), extras.get("law")
    return GlbMaterial(
        name=raw.get("name", ""), key=key if isinstance(key, str) else None,
        law=law if isinstance(law, str) else "", values=_values(raw),
        pictures=tuple(_picture(js, blob, role, infos[role])
                       for _slot, role in _SLOTS if infos[role] is not None))


def glb_materials(glb) -> dict[str, tuple[GlbMaterial | None, ...]]:
    """The materials of each mesh node of a .glb (a path or a `GlbFile`): node name to one entry per primitive, in the
    file's order (None for a primitive with no material). The count is the file's own; find a
    material by its `key`, never by its place. Of two nodes that share a name, the first is
    read."""
    glb = _opened(glb)
    path, js = glb.path, glb.json
    raw_materials = js.get("materials", [])
    cache: dict[int, GlbMaterial] = {}
    out: dict[str, tuple[GlbMaterial | None, ...]] = {}
    for node in js.get("nodes", []):
        name, mesh = node.get("name"), node.get("mesh")
        if mesh is None or name in out:
            continue
        if not isinstance(mesh, int) or not 0 <= mesh < len(js.get("meshes", [])):
            raise ManifestError(f"{path}: node {name!r} names mesh {mesh!r}, which is not in "
                                "the file")
        entries: list[GlbMaterial | None] = []
        for prim in js["meshes"][mesh]["primitives"]:
            index = prim.get("material")
            if index is None:
                entries.append(None)
                continue
            if not isinstance(index, int) or not 0 <= index < len(raw_materials):
                raise ManifestError(f"{path}: node {name!r} has material {index!r}, which is "
                                    "not in the file")
            if index not in cache:
                cache[index] = _glb_material(js, lambda: glb.binary, raw_materials[index])
            entries.append(cache[index])
        out[name] = tuple(entries)
    return out


def _plain(value: Any) -> Any:
    """A `values` entry as JSON: a tuple becomes a list, a nested mapping stays one."""
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    return list(value) if isinstance(value, tuple) else value


def _picture_json(p: GlbPicture) -> dict[str, Any]:
    stats = None if p.stats is None else {
        "role": p.stats.role, "size": list(p.stats.size), "bits": p.stats.bits,
        "lo": list(p.stats.lo), "hi": list(p.stats.hi), "mean_linear": list(p.stats.mean_linear)}
    return {"role": p.role, "tex_coord": p.tex_coord, "scale": list(p.scale), "stats": stats}


def materials_to_json(table: Mapping[str, tuple[GlbMaterial | None, ...]]) -> dict[str, Any]:
    """A node-to-materials table as the JSON object `materials_from_json` reads."""
    return {node: [None if m is None else {
        "name": m.name, "key": m.key, "law": m.law, "values": _plain(m.values),
        "pictures": [_picture_json(p) for p in m.pictures]} for m in entries]
        for node, entries in table.items()}


def _unplain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _unplain(v) for k, v in value.items()}
    return tuple(value) if isinstance(value, list) else value


def _all_numbers(value: Any) -> bool:
    """Whether every value in a list, a mapping or their nests is a number. (`true` is none.)"""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return all(_all_numbers(v) for v in value)
    return isinstance(value, int | float) and not isinstance(value, bool)


def _stats_from_json(path: Path, where: str, raw: Any) -> PictureStats | None:
    if raw is None:
        return None
    try:
        for key in ("size", "bits", "lo", "hi", "mean_linear"):
            if not _all_numbers(raw[key]):
                raise ManifestError(f"{path}: {where}: a picture's {key} must hold numbers, got "
                                    f"{raw[key]!r}")
        return PictureStats(role=raw["role"], size=tuple(raw["size"]), bits=raw["bits"],
                            lo=tuple(raw["lo"]), hi=tuple(raw["hi"]),
                            mean_linear=tuple(raw["mean_linear"]))
    except (KeyError, TypeError) as exc:
        raise ManifestError(f"{path}: {where}: the picture stats are not a record: "
                            f"{exc!r}") from exc


def materials_from_json(path: Path, raw: Any) -> dict[str, tuple[GlbMaterial | None, ...]]:
    """Read a table written by `materials_to_json`. Each failure names `path` and the node."""
    if not isinstance(raw, dict):
        raise ManifestError(f"{path}: the materials table must be an object, got "
                            f"{type(raw).__name__}")
    out: dict[str, tuple[GlbMaterial | None, ...]] = {}
    for node, entries in raw.items():
        if not isinstance(entries, list):
            raise ManifestError(f"{path}: materials[{node!r}] must be a list")
        built: list[GlbMaterial | None] = []
        for i, item in enumerate(entries):
            where = f"materials[{node!r}][{i}]"
            if item is None:
                built.append(None)
                continue
            if not isinstance(item, dict) or set(item) != {"name", "key", "law", "values",
                                                           "pictures"}:
                raise ManifestError(f"{path}: {where} must be null or hold exactly name, key, "
                                    f"law, values and pictures, got {item!r}")
            if not isinstance(item["values"], dict):
                raise ManifestError(f"{path}: {where}.values must be an object")
            for key, value in item["values"].items():
                if not _all_numbers(value):
                    raise ManifestError(f"{path}: {where}.values.{key} must hold numbers, got "
                                        f"{value!r}")
            try:
                for p in item["pictures"]:
                    if not _all_numbers([p["tex_coord"], p["scale"]]):
                        raise ManifestError(f"{path}: {where}: a picture's tex_coord and scale "
                                            f"must be numbers, got {p!r}")
                pictures = tuple(GlbPicture(
                    role=p["role"], tex_coord=p["tex_coord"], scale=tuple(p["scale"]),
                    stats=_stats_from_json(path, where, p["stats"])) for p in item["pictures"])
            except (KeyError, TypeError) as exc:
                raise ManifestError(f"{path}: {where}: a picture is not a record: "
                                    f"{exc!r}") from exc
            built.append(GlbMaterial(name=item["name"], key=item["key"], law=item["law"],
                                     values=_unplain(item["values"]), pictures=pictures))
        out[node] = tuple(built)
    return out
