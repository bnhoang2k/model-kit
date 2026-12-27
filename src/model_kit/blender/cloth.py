"""Cloth goods in Blender: sewn cushions and pillows from sizes, and a throw draped by simulation.

A cushion or pillow is cut in `core.cloth` and becomes one part here: its cover and its piping
cords, each a closed shell, with a material for each region (face, band, piping). A throw is
dropped onto its supports by Blender's cloth simulation and frozen, as a photograph freezes a
moment: `drape` lays a flat sheet on its hold, pins the hold (where friction keeps it), lets the
rest fall for a fixed number of frames, smooths the frozen sheet until no facet shows at the eye
limit, and gives it its thickness as one closed part that touches its supports and does not cross
them. `fringe` hangs knotted tassels from named edges of a draped throw, as one part `on` it.

Every part carries a UV layer in real metres on the cloth's grain (see `core.cloth`; the throw's is
the flat sheet's coordinates before the simulation), so a tiling cloth picture of known real size
maps at its size. The pictures themselves come from elsewhere.

The simulation runs in world space with the scene's frame counter; the colliders get a Collision
modifier for the run, which is taken off again. A run is the same on every call with the same
inputs (two runs gave one vertex hash), and it is the slow step: about 27 s for 6,600 vertices and
90 frames on the one machine it was timed on.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from model_kit.blender.build import G3, B, object_name, tag
from model_kit.core import cloth
from model_kit.core.edges import interior_edges, sagittas
from model_kit.core.errors import ManifestError
from model_kit.core.geom import inside
from model_kit.core.sight import Sight
from model_kit.core.tolerances import WELD_OF_PIECE_SIZE

UV_LAYER = "UVMap"  # the layer glTF exports as TEXCOORD_0; a lightmap goes after it
SETTLE_PASSES = 4  # CHOICE: a point near two supports (a corner) is moved off each in turn
SMOOTH_LEVELS = 3  # CHOICE: the most Catmull-Clark levels tried before `drape` gives up
# --- parts from a cloth mesh -------------------------------------------------------------


def _part(name: str, mesh: cloth.ClothMesh, mats: Mapping[str, bpy.types.Material], root, *,
          listed: str, group: str, shape: str, on: str | None = None,
          rests_on: Sequence[str] = ()) -> bpy.types.Object:
    """A part from `mesh` (glTF, in `root`'s frame): one material per region it uses, a UV layer in
    metres, smooth faces (the build's crease angle marks the drawn edges)."""
    used = [r for r in cloth.REGIONS if r in set(mesh.regions)]
    missing = [r for r in used if r not in mats]
    if missing:
        raise ManifestError(f"cloth part {name!r}: no material for region(s) {missing}")
    full = object_name(root.name, name)
    bm = bmesh.new()
    made = [bm.verts.new(B(*map(float, v))) for v in mesh.verts]
    uv = bm.loops.layers.uv.new(UV_LAYER)
    for f, uvs, region in zip(mesh.faces, mesh.uvs, mesh.regions, strict=True):
        face = bm.faces.new([made[i] for i in f])
        face.material_index = used.index(region)
        face.smooth = True
        for loop, (u, v) in zip(face.loops, uvs, strict=True):
            loop[uv].uv = (u, v)
    me = bpy.data.meshes.new(full)
    bm.to_mesh(me)
    bm.free()
    for r in used:
        me.materials.append(mats[r])
    ob = bpy.data.objects.new(full, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = root
    ob.matrix_parent_inverse = Matrix.Identity(4)
    tag(ob, root.name, name, listed=listed, group=group, shape=shape, on=on,
        rests_on=tuple(rests_on))
    return ob


def _sewn(name: str, sewn: cloth.Sewn, root, mats, pose_m4, *, listed: str, group: str | None,
          on: str | None, rests_on: Sequence[str]) -> bpy.types.Object:
    """One part for a sewn cushion or pillow: its cover and its cords (`Sewn.whole`). A cord is
    sewn into the cover's seam, so the two are one object that rests, touches and is taken apart
    as one."""
    sewn = sewn.posed(np.eye(4) if pose_m4 is None else pose_m4)
    return _part(name, sewn.whole(), mats, root, listed=listed, group=group or listed,
                 shape="box", on=on, rests_on=rests_on)


def box_cushion(name: str, root, mats: Mapping[str, bpy.types.Material], *, width: float,
                depth: float, height: float, corner: float, crown: float, pinch: float,
                sight: Sight, crown_bottom: float | None = None, piping: float | None = None,
                plump: float = 2.0, flat_bottom: float = 0.0, pose=None, listed: str,
                group: str | None = None, on: str | None = None,
                rests_on: Sequence[str] = (), units_per_metre: float = 1.0) -> bpy.types.Object:
    """A box cushion as one part of the piece under `root` (see `core.cloth.box_cushion` for the
    sizes and the cushion's frame: y 0 is its bottom face's lowest point). `pose` (a 4x4 glTF
    matrix, `core.cloth.pose`) places that frame in the piece. `mats` maps the regions `face`,
    `band` and `piping` to materials. The cords are shells of the same part, a hair clear of the
    seams (`core.cloth.PIPING_CLEAR_OF_EYE`)."""
    sewn = cloth.box_cushion(width, depth, height, corner=corner, crown=crown, pinch=pinch,
                             sight=sight, crown_bottom=crown_bottom, piping=piping,
                             plump=plump, flat_bottom=flat_bottom,
                             units_per_metre=units_per_metre)
    return _sewn(name, sewn, root, mats, pose, listed=listed, group=group, on=on,
                 rests_on=rests_on)


def knife_pillow(name: str, root, mats: Mapping[str, bpy.types.Material], *, width: float,
                 height: float, thick: float, waist: float, corner: float, sight: Sight,
                 piping: float | None = None, plump: float = 2.0, pose=None, listed: str,
                 group: str | None = None, on: str | None = None, rests_on: Sequence[str] = (),
                 units_per_metre: float = 1.0) -> bpy.types.Object:
    """A knife-edge pillow as parts (see `core.cloth.knife_pillow`: it lies flat in its own frame,
    its seam in y 0, centred). `mats` maps `face` and `piping`."""
    sewn = cloth.knife_pillow(width, height, thick, waist=waist, corner=corner, sight=sight,
                              piping=piping, plump=plump, units_per_metre=units_per_metre)
    return _sewn(name, sewn, root, mats, pose, listed=listed, group=group, on=on,
                 rests_on=rests_on)


# --- the drape ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClothSim:
    """The cloth simulation's fixed settings, in Blender's own units (its cloth `mass` is per
    vertex, its stiffnesses are relative). Every default was tuned on one sheet (1.1 m by
    0.6 m in 1 cm cells over a 0.14 m block in Blender 5.2.2, 90 frames): it hung in natural
    folds and two runs gave one vertex hash. They are CHOICEs tuned by eye on that sheet, not
    measured cloth: change them per cloth, and keep the cell size they were tuned at (1 cm), since
    the per-vertex mass and the stiffnesses act per cell. The distances off the colliders are not
    here: `drape` takes them from the cloth's thickness."""

    quality: int = 8            # solver steps per frame
    mass: float = 0.4           # per vertex, kg
    tension: float = 20.0
    compression: float = 20.0
    shear: float = 8.0
    bending: float = 1.5        # (raise it for a stiffer, thicker cloth)
    tension_damping: float = 8.0
    bending_damping: float = 0.8
    air_damping: float = 2.0
    friction: float = 12.0      # the colliders' cloth friction
    collision_quality: int = 3
    self_collision: bool = True
    self_distance: float = 0.004  # m; under half a cell, or neighbouring points repel


@dataclass(frozen=True)
class Hold:
    """Where friction keeps the sheet in place: the rectangle `s` (from, to) along the sheet's
    length and `t` (from, to) across it, in metres from the sheet's centre. Its vertices are
    pinned in the simulation, where the start pose lays them."""

    s: tuple[float, float]
    t: tuple[float, float]


@dataclass
class Drape:
    """A draped throw: its part `ob`, and what `fringe` reads. `mid` (V, 3) is the smoothed
    midsurface in the piece frame (glTF) and `mid_uv` (V, 2) its flat-sheet coordinates in metres
    from the sheet's corner; `grid` (nx + 1, nz + 1, 3) the frozen simulation grid in the piece
    frame; `under` and `over` how far the part's two sides stand from the midsurface (along its
    normal toward and away from the supports); `size` the sheet's (length, width) in the pack's units, of which
    a metre has `units_per_metre`."""

    ob: bpy.types.Object
    name: str
    mid: np.ndarray
    mid_normals: np.ndarray
    mid_uv: np.ndarray
    grid: np.ndarray
    under: float
    over: float
    size: tuple[float, float]
    seconds: float
    levels: int
    colliders: list = field(default_factory=list)
    units_per_metre: float = 1.0


def _world_tris(ob) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    mw = ev.matrix_world
    co = np.array([tuple(mw @ v.co) for v in me.vertices]).reshape(-1, 3)
    tris = np.array([co[list(t.vertices)] for t in me.loop_triangles]).reshape(-1, 3, 3)
    ev.to_mesh_clear()
    return tris


def _tree(tris: np.ndarray) -> BVHTree:
    pts = tris.reshape(-1, 3)
    return BVHTree.FromPolygons([tuple(p) for p in pts],
                                [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(tris))])


def _worst_sagitta(tris: np.ndarray, crease: float) -> float:
    """The largest gap between two faces and the curve they stand for, over the edges that shade
    smooth (as `detail` reads it), in the units of `tris`."""
    size = float(np.linalg.norm(np.ptp(tris.reshape(-1, 3), axis=0)))
    es = interior_edges(tris, WELD_OF_PIECE_SIZE * size)
    keep = es.turn_deg < crease
    return float(sagittas(tris, es)[keep].max()) if keep.any() else 0.0


def _self_crossing(tris: np.ndarray) -> int:
    """How many pairs of triangles cross each other without sharing a corner."""
    tree = _tree(tris)
    pts = np.round(tris, 9)
    count = 0
    for i, j in tree.overlap(tree):
        if i >= j:
            continue
        a = {tuple(p) for p in pts[i]}
        if not a & {tuple(p) for p in pts[j]}:
            count += 1
    return count


def _sunk(points: np.ndarray, tris: np.ndarray, other: np.ndarray) -> int:
    """How many corners of one closed mesh lie inside the other, either way: a support's corner
    poking through the cloth, or the cloth sunk into a support. A face grazing a curved support
    between corners (a chord, under the eye limit at the smoothing `drape` picks) is not one."""
    return int(inside(other, points).sum() + inside(tris, other.reshape(-1, 3)).sum())


def _settle(mid: np.ndarray, trees, solids, target: float) -> tuple[np.ndarray, float]:
    """The midsurface with every point nearer a collider than `target` moved out along the
    collider's normal to `target`, and the nearest signed distance before the move. The solver
    holds cloth off a collider by a soft spring, so a point pulled round a corner comes in under
    its distance; this puts it where the solver aims, so the thickened cloth touches every
    support it rests on and crosses none.

    `solids` are the colliders' triangles, in the order of `trees`. A distance is negative only
    for a point inside its collider, by the ray count of `geom.inside`. The nearest face's normal
    cannot say: at a sharp seam (a knife-edge pillow) or a hollow side, a point far outside has
    its nearest point on an edge whose face may look away from it."""
    out = mid.copy()
    sunk = [inside(tris, mid) for tris in solids]
    near = math.inf
    for k in range(len(out)):
        for _ in range(SETTLE_PASSES):
            moved = False
            for tree, deep in zip(trees, sunk, strict=True):
                loc, _, _, _ = tree.find_nearest(tuple(out[k]))
                if loc is None:
                    continue
                vec = out[k] - np.asarray(loc)
                d = float(np.linalg.norm(vec))
                if deep[k]:
                    d = -d
                near = min(near, d)
                if 0.0 < d < target:
                    out[k] = np.asarray(loc) + vec * (target / d)
                    moved = True
            if not moved:
                break
    return out, near


@contextmanager
def _in_metres(colliders, metre: float) -> Iterator[tuple[list, bpy.types.Collection]]:
    """The colliders as the solver meets them, in a collection of their own so that the sheet meets
    nothing else: themselves where a world unit is a metre, else copies of a metre's size. Blender cuts the solver's distances to its own limits (a millimetre at the least), so a
    scene of another size cannot be simulated as it stands."""
    group = bpy.data.collections.new("model_kit_drape_tmp")
    bpy.context.scene.collection.children.link(group)
    made = []
    try:
        if metre == 1.0:
            for ob in colliders:
                group.objects.link(ob)
            yield list(colliders), group
            return
        dg = bpy.context.evaluated_depsgraph_get()
        for ob in colliders:
            me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
            me.transform(Matrix.Scale(1.0 / metre, 4) @ ob.matrix_world)
            made.append(bpy.data.objects.new("model_kit_drape_tmp", me))
            group.objects.link(made[-1])
        yield made, group
    finally:
        for ob in made:
            me = ob.data
            bpy.data.objects.remove(ob)
            bpy.data.meshes.remove(me)
        bpy.data.collections.remove(group)


def _run_sim(grid_world: np.ndarray, faces, pinned: list[int], colliders, sim: ClothSim,
             frames: int, reach: float, only) -> tuple[np.ndarray, float]:
    """Simulate the sheet (points in metres) and return its frozen points and the seconds the
    run took. `reach` is how far the solver holds the sheet off a collider, split evenly between
    the cloth's collision distance and the collider's outer thickness. The sheet
    meets only the collection `only`. The colliders' Collision modifiers and the temporary object
    are removed after."""
    import time

    scene = bpy.context.scene
    me = bpy.data.meshes.new("model_kit_drape_tmp")
    me.from_pydata([tuple(p) for p in grid_world], [], faces)
    tmp = bpy.data.objects.new("model_kit_drape_tmp", me)
    scene.collection.objects.link(tmp)
    group = tmp.vertex_groups.new(name="hold")
    group.add(pinned, 1.0, "REPLACE")
    added = []
    for ob in colliders:
        if not any(m.type == "COLLISION" for m in ob.modifiers):
            added.append((ob, ob.modifiers.new("model_kit_collision", "COLLISION")))
        ob.collision.thickness_outer = reach / 2.0
        ob.collision.cloth_friction = sim.friction
    mod = tmp.modifiers.new("Cloth", "CLOTH")
    s = mod.settings
    s.vertex_group_mass = "hold"
    s.quality, s.mass = sim.quality, sim.mass
    s.tension_stiffness, s.compression_stiffness = sim.tension, sim.compression
    s.shear_stiffness, s.bending_stiffness = sim.shear, sim.bending
    s.tension_damping, s.bending_damping, s.air_damping = (sim.tension_damping,
                                                          sim.bending_damping, sim.air_damping)
    cs = mod.collision_settings
    cs.use_collision, cs.distance_min = True, reach / 2.0
    cs.collision_quality = sim.collision_quality
    cs.use_self_collision, cs.self_distance_min = sim.self_collision, sim.self_distance
    cs.collection = only
    mod.point_cache.frame_start, mod.point_cache.frame_end = 1, frames
    keep = (scene.frame_start, scene.frame_end, scene.frame_current)
    scene.frame_start, scene.frame_end = 1, frames
    started = time.monotonic()
    try:
        for f in range(1, frames + 1):
            scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = tmp.evaluated_get(dg)
        em = ev.to_mesh()
        out = np.array([tuple(ev.matrix_world @ v.co) for v in em.vertices])
        ev.to_mesh_clear()
    finally:
        seconds = time.monotonic() - started
        bpy.data.objects.remove(tmp)
        bpy.data.meshes.remove(me)
        for ob, m in added:
            ob.modifiers.remove(m)
        scene.frame_start, scene.frame_end = keep[0], keep[1]
        scene.frame_set(keep[2])
    return out, seconds


def _evaluated(points: np.ndarray, faces, uv: np.ndarray, levels: int, solid=None):
    """Smooth the sheet `levels` Catmull-Clark levels and, with `solid` (thickness, offset), give
    it thickness. Returns (points, polygons, per-loop UVs, per-vertex normals) in world space."""
    me = bpy.data.meshes.new("model_kit_drape_eval")
    me.from_pydata([tuple(p) for p in points], [], faces)
    layer = me.uv_layers.new(name=UV_LAYER)
    for poly in me.polygons:
        for li in poly.loop_indices:
            layer.data[li].uv = tuple(uv[me.loops[li].vertex_index])
    ob = bpy.data.objects.new("model_kit_drape_eval", me)
    bpy.context.scene.collection.objects.link(ob)
    try:
        if levels:
            sub = ob.modifiers.new("smooth", "SUBSURF")
            sub.levels = sub.render_levels = levels
            sub.boundary_smooth = "PRESERVE_CORNERS"
            sub.uv_smooth = "PRESERVE_BOUNDARIES"
        if solid is not None:
            so = ob.modifiers.new("thick", "SOLIDIFY")
            so.thickness, so.offset = solid
            so.use_even_offset = False  # even offset pushes the inside of a bend into a support
            so.use_quality_normals = True
            so.use_rim = True
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        em = ev.to_mesh()
        pts = np.array([tuple(v.co) for v in em.vertices]).reshape(-1, 3)
        nrm = np.array([tuple(v.normal) for v in em.vertices]).reshape(-1, 3)
        polys = [tuple(p.vertices) for p in em.polygons]
        lay = em.uv_layers[UV_LAYER]
        uvs = [tuple(tuple(lay.data[li].uv) for li in p.loop_indices) for p in em.polygons]
        ev.to_mesh_clear()
    finally:
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
    return pts, polys, uvs, nrm


def _thicken(mid: np.ndarray, polys, uv: np.ndarray, thickness: float):
    """The closed cloth round the midsurface `mid`: half of `thickness` to each side of it. A
    bend's inner side closes in on itself at the bend's own radius, so the cloth's depth on each
    side is the tightest bend it can take; all of it on one side would cross itself at any bend
    tighter than the whole thickness. Returns what `_evaluated` returns."""
    return _evaluated(mid, polys, uv, 0, solid=(thickness, 0.0))


def _tris_of(points: np.ndarray, polys) -> np.ndarray:
    return np.array([points[[p[0], p[k], p[k + 1]]] for p in polys
                     for k in range(1, len(p) - 1)]).reshape(-1, 3, 3)


def drape(name: str, root, mat: bpy.types.Material, *, size: tuple[float, float],
          thickness: float, cell: float, pose, colliders: Sequence, hold: Hold, sight: Sight,
          frames: int, sim: ClothSim | None = None, listed: str, group: str | None = None,
          on: str | None = None, rests_on: Sequence[str] = (),
          units_per_metre: float = 1.0) -> Drape:
    """A throw dropped onto its supports and frozen, as one closed part of the piece under `root`.

    The flat sheet is `size` (length along its x, width along its z) in the pack's units, cut in
    square cells about `cell` across. `pose` (a 4x4 glTF matrix in the piece frame) lays it: its
    centre at the matrix's origin, its underside (local -y) on the supports. Lay it so `hold`
    lies on its support; the hold is pinned there and the rest falls for `frames` frames onto
    `colliders` (the parts it may touch). The frozen sheet is smoothed by the fewest Catmull-Clark
    levels that bring every smooth facet's gap under `sight.gap`, then thickened by half of
    `thickness` to each side. The solver holds the sheet half the thickness and half the eye
    limit off its colliders, so the cloth's underside stands half the eye limit off the nearest:
    it touches its supports within the contact length and crosses none, which the build checks
    and raises on. It also raises when the cloth crosses itself: a bend tighter than half the
    thickness. `mat` is the face material. Lengths are in the pack's units, but `hold` and the
    settings of `sim` are in metres, and so is the UV, from the sheet's corner."""
    sim = sim or ClothSim()
    length, width = size
    if not (length > 0 and width > 0 and thickness > 0 and 0 < cell < min(length, width)
            and frames > 0 and colliders):
        raise ManifestError(f"drape {name!r}: size, thickness, cell and frames must be above 0, "
                            "the cell smaller than the sheet, and there must be colliders")
    nx, nz = max(1, round(length / cell)), max(1, round(width / cell))
    s = np.linspace(-length / 2, length / 2, nx + 1)
    t = np.linspace(-width / 2, width / 2, nz + 1)
    ss, tt = np.meshgrid(s, t, indexing="ij")
    reach = (thickness + sight.gap) / 2.0  # the sheet's middle off a collider: see `_thicken`
    lift = reach  # the sheet starts in contact with its hold's support
    local = np.stack([ss, np.full_like(ss, lift), tt], axis=-1).reshape(-1, 3)
    m = np.asarray(pose, dtype=float)
    piece_pts = local @ m[:3, :3].T + m[:3, 3]
    to_world = root.matrix_world
    world = np.array([tuple(to_world @ Vector(B(*p))) for p in piece_pts])
    idx = np.arange((nx + 1) * (nz + 1)).reshape(nx + 1, nz + 1)
    # wound so the face normal is the sheet's local +y (away from the supports)
    faces = [(idx[i, j], idx[i, j + 1], idx[i + 1, j + 1], idx[i + 1, j])
             for i in range(nx) for j in range(nz)]
    in_metres = zip(ss.ravel() / units_per_metre, tt.ravel() / units_per_metre, strict=True)
    pinned = [int(k) for k, (a, b) in enumerate(in_metres)
              if hold.s[0] <= a <= hold.s[1] and hold.t[0] <= b <= hold.t[1]]
    if not pinned:
        raise ManifestError(f"drape {name!r}: the hold {hold} holds no vertex of the sheet")
    scale = float(to_world.to_scale()[0])
    metre = units_per_metre * scale
    with _in_metres(colliders, metre) as (met, only):
        frozen, seconds = _run_sim(world / metre, faces, pinned, met, sim, frames,
                                   reach / units_per_metre, only)
    frozen = frozen * metre
    print(f"DRAPE simulated {len(frozen)} points, {frames} frames in {seconds:.1f} s", flush=True)
    uv = np.stack([ss + length / 2, tt + width / 2], axis=-1).reshape(-1, 2) / units_per_metre

    col_tris = [_world_tris(c) for c in colliders]
    col_trees = [_tree(tr) for tr in col_tris]
    gap_world = sight.gap * scale
    target = reach * scale  # where the solver holds the sheet off a collider
    for levels in range(SMOOTH_LEVELS + 1):
        mid, mid_polys, mid_uvs, mid_n = _evaluated(frozen, faces, uv, levels)
        mid, near = _settle(mid, col_trees, col_tris, target)
        print(f"DRAPE level {levels}: {len(mid)} points, nearest before settling {near:.5f}",
              flush=True)
        if not near > 0.0:
            raise ManifestError(f"drape {name!r}: the sheet sank {-near:.4f} into a collider; "
                                "raise the simulation's quality or collision quality")
        mid_uv = np.zeros((len(mid), 2))
        for poly, uvs in zip(mid_polys, mid_uvs, strict=True):
            for vi, u in zip(poly, uvs, strict=True):
                mid_uv[vi] = u
        shell, spolys, suvs, _ = _thicken(mid, mid_polys, mid_uv, thickness * scale)
        tris = _tris_of(shell, spolys)
        worst = _worst_sagitta(tris, sight.crease_deg)
        print(f"DRAPE level {levels}: worst smooth facet {worst / scale * 1000:.3f} mm against the "
              f"eye's {sight.gap * 1000:.3f} mm", flush=True)
        if worst <= gap_world:
            break
    else:
        raise ManifestError(f"drape {name!r}: {SMOOTH_LEVELS} smoothing levels still leave a "
                            "facet the eye sees; use a finer cell")
    for c, ctris in zip(colliders, col_tris, strict=True):
        inside = _sunk(shell, tris, ctris)
        if inside:
            raise ManifestError(f"drape {name!r}: the thickened cloth crosses {c.name!r} "
                                f"({inside} corners inside the other)")
    crossing = _self_crossing(tris)
    if crossing:
        raise ManifestError(f"drape {name!r}: the thickened cloth crosses itself in {crossing} "
                            "triangle pairs (a fold tighter than half its thickness)")

    inv = root.matrix_world.inverted()
    rot = inv.to_3x3()

    def to_piece(pts) -> np.ndarray:
        return np.array([G3(inv @ Vector(tuple(map(float, p)))) for p in pts]).reshape(-1, 3)

    mesh = cloth.ClothMesh(to_piece(shell), [tuple(p) for p in spolys], suvs,
                           ["face"] * len(spolys))
    ob = _part(name, mesh, {"face": mat}, root, listed=listed, group=group or listed,
               shape="box", on=on, rests_on=rests_on)
    normals = np.array([G3((rot @ Vector(tuple(map(float, n)))).normalized()) for n in mid_n])
    return Drape(ob, name, to_piece(mid), normals, mid_uv, to_piece(frozen).reshape(nx + 1, nz + 1, 3),
                 thickness / 2.0, thickness / 2.0, (length, width), seconds, levels,
                 list(colliders), units_per_metre)


# --- the fringe --------------------------------------------------------------------------


EDGES = ("s0", "s1", "t0", "t1")
"""A sheet's edges: `s0` and `s1` its two ends (the start and end of its length), `t0` and `t1`
its two sides."""


def fringe(name: str, d: Drape, mat: bpy.types.Material, *, edges: Sequence[str],
           length: float, thick: float, knot: float, pitch: float, sight: Sight,
           listed: str | None = None, group: str | None = None,
           units_per_metre: float = 1.0) -> tuple[bpy.types.Object, int]:
    """Knotted tassels `pitch` apart along the named `edges` of the draped throw `d`, as one part
    `on` the throw (one closed tassel per spot; region `fringe`). Each tassel is `length` long past
    the hem, `thick` across, with a knot `knot` across just under the hem, and continues the
    cloth's own line where the edge leaves it (so on a hanging end it hangs). Its yarn runs half
    the eye limit into the hem: it touches the hem, as the kit's contact length defines touching,
    and stays shallow enough that a tassel lifted off its hem reads as floating. Returns the part and
    the tassel count. Raises when a knot is too wide for the pitch or a tassel crosses one of the
    throw's colliders."""
    bad = [e for e in edges if e not in EDGES]
    if bad or not edges:
        raise ManifestError(f"fringe {name!r}: edges must be some of {EDGES}, got {list(edges)}")
    if units_per_metre != d.units_per_metre:
        raise ManifestError(f"fringe {name!r}: units_per_metre is {units_per_metre:g}, and its throw "
                            f"{d.name!r} was draped at {d.units_per_metre:g}")
    if not knot < pitch:
        raise ManifestError(f"fringe {name!r}: a knot {knot} across does not fit a pitch {pitch}")
    L, W = d.size
    uv = d.mid_uv * units_per_metre  # flat sheet coordinates in pack units from the corner
    nx, nz = d.grid.shape[0] - 1, d.grid.shape[1] - 1
    bld = cloth._Builder()
    count = 0
    for e in edges:
        along_s = e in ("t0", "t1")  # a side runs along the length
        run = L if along_s else W
        if e == "s0":
            on_edge, cross_i = np.isclose(uv[:, 0], 0.0, atol=1e-9 + 1e-6 * L), (0, 1)
        elif e == "s1":
            on_edge, cross_i = np.isclose(uv[:, 0], L, atol=1e-9 + 1e-6 * L), (nx, nx - 1)
        elif e == "t0":
            on_edge, cross_i = np.isclose(uv[:, 1], 0.0, atol=1e-9 + 1e-6 * W), (0, 1)
        else:
            on_edge, cross_i = np.isclose(uv[:, 1], W, atol=1e-9 + 1e-6 * W), (nz, nz - 1)
        ids = np.flatnonzero(on_edge)
        key = uv[ids, 0] if along_s else uv[ids, 1]
        order = np.argsort(key)
        ids, key = ids[order], key[order]
        if len(ids) < 2:
            raise ManifestError(f"fringe {name!r}: edge {e} not found on the sheet")
        if along_s:
            edge_row, inner_row = d.grid[:, cross_i[0]], d.grid[:, cross_i[1]]
        else:
            edge_row, inner_row = d.grid[cross_i[0]], d.grid[cross_i[1]]
        grid_key = np.linspace(0.0, run, len(edge_row))
        for spot in cloth.fringe_spots(run, pitch):
            hem = np.array([np.interp(spot, key, d.mid[ids, k]) for k in range(3)])
            nrm = np.array([np.interp(spot, key, d.mid_normals[ids, k]) for k in range(3)])
            nrm /= np.linalg.norm(nrm)
            outer = np.array([np.interp(spot, grid_key, edge_row[:, k]) for k in range(3)])
            inner = np.array([np.interp(spot, grid_key, inner_row[:, k]) for k in range(3)])
            axis = outer - inner
            axis -= np.dot(axis, nrm) * nrm  # along the sheet, square to its thickness
            axis /= np.linalg.norm(axis)
            root_pt = hem + nrm * ((d.over - d.under) / 2.0)  # the middle of the hem's thickness
            cloth.tassel(root_pt, axis, nrm, length=length, thick=thick, knot=knot,
                         sink=sight.gap / 2.0, sight=sight,
                         units_per_metre=units_per_metre, bld=bld)
            count += 1
    mesh = bld.done()
    ob = _part(name, mesh, {"fringe": mat}, d.ob.parent, listed=listed or d.ob["listed"],
               group=group or d.ob["group"], shape="lathe", on=d.name)
    tree = _tree(_world_tris(ob))
    for c in d.colliders:
        if tree.overlap(_tree(_world_tris(c))):
            raise ManifestError(f"fringe {name!r}: a tassel crosses {c.name!r}")
    return ob, count
