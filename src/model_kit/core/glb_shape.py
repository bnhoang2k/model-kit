"""Whether a pack's .glb holds the shape its scene folder holds.

A build writes both from one model. The checks read the scene's triangles (`pieces/`), a game and
the bake read the .glb, so a .glb exported again, edited or left from another build ships, or is
lit, with a shape no check measured. `shape_changes` names the parts that differ.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from model_kit.core.bake_data import in_world, node_worlds, vertex_worlds
from model_kit.core.errors import ManifestError
from model_kit.core.glb import GlbFile, GlbNode, glb_mesh_attributes, glb_nodes, node_index
from model_kit.core.tolerances import FLOAT32_EPS, NODE_FLOAT32_ULPS

# What moves a mesh's corners in the file, each by up to a step of its own, and how to say so.
MOVED_BY = {"KHR_draco_mesh_compression": "is Draco-compressed",
            "EXT_meshopt_compression": "is meshopt-compressed",
            "KHR_mesh_quantization": "holds rounded corners (KHR_mesh_quantization)"}


def _nodes(glb: GlbFile) -> dict[str, GlbNode] | str:
    """The file's nodes by name, or why this reader cannot place them (a node with a matrix, or
    with no name), though Blender may."""
    try:
        return {n.name: n for n in glb_nodes(glb)}
    except ManifestError as exc:
        return f"has a node that this reader does not take: {exc}"


def not_compared(glb: GlbFile) -> str | None:
    """Why the corners of the file's meshes cannot be compared with a scene's, in words that
    follow the file's name; None when they can."""
    used = glb.json.get("extensionsUsed", [])
    for extension, why in MOVED_BY.items():
        if extension in used:
            return why
    nodes = _nodes(glb)
    return nodes if isinstance(nodes, str) else None


def _count(glb: GlbFile, node: str) -> int:
    """How many triangles the mesh of `node` has by the file's own count, which a compressed mesh
    states too."""
    js = glb.json
    mesh = next(n["mesh"] for n in js["nodes"] if n.get("name") == node)
    return sum(js["accessors"][prim.get("indices", prim["attributes"]["POSITION"])]["count"]
               for prim in js["meshes"][mesh]["primitives"]) // 3


def shape_changes(glb: GlbFile, piece: str, parts: Mapping[str, np.ndarray]) -> list[str]:
    """One line for each part of `piece` whose triangles in the .glb are not `parts`' (each
    (n, 3, 3), in the piece's own frame), for each part the .glb lacks, and for each part it holds
    that `parts` does not. The order of the triangles does not count: an exporter groups them by
    material. Of a file whose corners cannot be compared (`not_compared`), only the names and the
    numbers of triangles are, and nothing where its nodes cannot be read."""
    nodes = _nodes(glb)
    if isinstance(nodes, str):
        return []
    if piece not in nodes:
        return [f"{piece}: the .glb has no such node"]
    out = []
    by_count = not_compared(glb) is not None
    worlds = node_worlds(glb)
    root = worlds[node_index(glb, piece)]
    to_piece = np.linalg.inv(root)
    for part, want in parts.items():
        name = f"{piece}/{part}"
        if name not in nodes or nodes[name].mesh is None:
            out.append(f"{name}: the .glb has no such mesh")
            continue
        count = _count(glb, name)
        if count != len(want):
            out.append(f"{name}: the .glb has {count} triangles, the scene {len(want)}")
        elif len(want) and not by_count:
            mesh = glb_mesh_attributes(glb, name)
            moves = to_piece @ vertex_worlds(glb, worlds, name, mesh)
            got = in_world(moves, mesh["POSITION"])[mesh["indices"]].reshape(-1, 3, 3)
            # Blender places a corner in the world as float32 and takes it back into the piece's
            # frame, so the root's own distance from the origin counts as the piece's size does.
            reach = max(float(np.abs(want).max()), float(np.abs(root[:3, 3]).max()),
                        float(np.abs(moves[..., :3, 3]).max()))
            if not same_triangles(got, want, NODE_FLOAT32_ULPS * FLOAT32_EPS * reach):
                out.append(f"{name}: its triangles are not where the scene has them")
    known = {f"{piece}/{part}" for part in parts}
    out += [f"{name}: the scene has no such part" for name in _parts_of(nodes, piece)
            if name not in known]
    return out


def _parts_of(nodes: Mapping[str, GlbNode], piece: str) -> list[str]:
    return [n.name for n in nodes.values() if n.mesh is not None
            and n.name.startswith(f"{piece}/")]


def same_triangles(got: np.ndarray, want: np.ndarray, tol: float) -> bool:
    """Whether each triangle of `got` has a partner of its own among `want` (as many), with every
    corner within `tol` on each axis. A triangle may start at any of its corners, but keeps its
    winding."""
    a, b = _in_order(got), _in_order(want)
    far = np.abs(a - b).max(axis=(1, 2)) > tol
    # Where a rounding changed the sorted order, a triangle's partner stands elsewhere in the
    # list: look for it among those left over. Partners' corner sums along one line differ by at
    # most `reach`, so only those in that window are looked at. The line is no axis, or a flat
    # panel's triangles would share one sum.
    line = np.array([1.0, math.sqrt(2.0), math.sqrt(3.0)])
    rest = b[far]
    at = rest.sum(axis=1) @ line
    order = np.argsort(at)
    rest, at = rest[order], at[order]
    reach = 3.0 * tol * float(line.sum()) + tol  # and the sums round too
    left = a[far]
    where = left.sum(axis=1) @ line
    low, high = np.searchsorted(at, where - reach), np.searchsorted(at, where + reach, side="right")
    free = np.ones(len(rest), dtype=bool)
    for tri, i, j in zip(left, low.tolist(), high.tolist(), strict=True):
        near = i + np.nonzero(free[i:j])[0]
        if not len(near):
            return False
        turns = np.stack([np.roll(tri, k, axis=0) for k in range(3)])
        off = np.abs(rest[near][:, None] - turns).max(axis=(2, 3)).min(axis=1)
        best = int(off.argmin())
        if off[best] > tol:
            return False
        free[near[best]] = False
    return True


def _in_order(tris: np.ndarray) -> np.ndarray:
    """The triangles as float32, each from its least corner on, sorted: one order for one set."""
    tris = np.asarray(tris, dtype=np.float32)
    first = np.lexsort((tris[..., 2], tris[..., 1], tris[..., 0]), axis=1)[:, 0]
    turned = tris[np.arange(len(tris))[:, None], (first[:, None] + np.arange(3)) % 3]
    return turned[np.lexsort(turned.reshape(len(tris), 9).T[::-1])].astype(np.float64)
