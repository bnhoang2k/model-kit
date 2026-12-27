"""The light bake's Blender half. `model_kit.bake` runs this script.

It reads one JSON argument (`BakePlan.spec()`):

    layout, mode, placements, live, cameras, lights, layers, full_layers, texels_per_m,
    samples, seed, out, reflections, placement_reflection

and works in six steps, each a function (`cut` is in `bake_cut.py`). Before them, a reflection
point that lies inside a still part stops the bake with a message naming both
(`bake_reflect.inside`).

    place   import each placement's piece from its pack .glb, name its mesh objects
            `<placement>/<part>` (other objects, a rig's armature, `<placement>/<name>`), give
            each instanced part its own mesh, and stand it where the layout says. Live
            placements are hidden at once: a piece that moves must not occlude a still piece's
            face.
    see     ray-cast every stage camera over a pixel grid (256 rays on the long side) and mark
            the polygons a ray hits first; then one ray at the centroid of each polygon the grid
            missed, from each camera that has the centroid in view.
    cut     (`bake_cut.cut_and_see`, which runs `see`) cut a polygon a camera sees only in part,
            along the outline of the piece that stands on it, so the hidden part is its own
            unseen polygons; a cut that parts nothing a camera misses is undone, and a triangle
            the cut would leave with no area beyond float noise is turned into its neighbour or
            dropped. See that module's docstring.
    ring    (`add_ring`, after the cut) mark seen every polygon that shares a mesh edge with a
            seen polygon of its part, except one that lies against another still part. Rays are
            samples: a polygon seen only in part, between rays, with its centroid hidden (the far
            half of a quad beside a slot) reads unseen, and a collapsed polygon draws black. From
            there it walks on to every polygon an aimed ray meets. The bake prints `SEE ring
            added <n> polygons`. See `add_ring`.
    unwrap  give every still object with a seen polygon a lightmap UV, one smooth region at a
            time (faces joined where they share a position and a normal, so a hard edge bounds
            a region). A disk-like region is unwrapped whole; a tube (an annulus) gets one
            lengthwise cut first, where the stage's cameras see it least (`Shows`: each face's
            picture share; `cut_tube`), and unrolls into one strip as wide as its circumference;
            a torus (a closed ring, such as a piping cord) gets two cuts first, one round it and
            one along it, each where the cameras see it least (`cut_torus`), and unrolls into one
            strip as long as the ring and as wide as its circumference; any other region, or an
            unwrap that folds, crosses itself or stretches more than Smart UV Project may, takes
            Smart UV Project of its seen polygons; but first, when it holds a needle the solver
            cannot hold, it is laid polygon by polygon and judged again (`laid_by_hand`). Each
            region's islands are scaled so its object gets its density; a tube that is a turned
            band (a lathe's cone or cylinder face) is then laid straight, each of its rings on one
            texel row (`lay_rows`), and the bake prints a `ROWS` line
            for each tube; then every thin island is laid as a straight strip
            (`bake_strips.lay_strips`; see that module), so `seam-jump` can read its seams,
            and the bake prints `STRIPS <placement>: <n> bands, <n> stretched, <n> widened`, a
            `flat specks` line when a speck with no width beyond float noise was laid as one
            point, and a `not laid` line for each island it could not lay; each unseen
            polygon's UV is collapsed to one point (so it takes no area, and no room: the
            packer keeps clear of UVs it is not packing), then one Pack Islands over all
            objects at twice the shipped size with a 4 pixel margin (2 shipped texels), turning
            islands by quarter turns only (`pack_at`). The atlas grows until the islands fit;
            the density never shrinks to fit. Islands that still share a texel
            stop the bake here, before any light (`refuse_overlaps`).
    bake    per layer, switch on only that layer's lights (white, strength 1 times the light's
            `scale`; a hemisphere light is the world, 1 in its half and 0 in the other; the
            world is black otherwise), bake
            DIFFUSE twice at the doubled size with two seeds and half the samples each, shrink the
            mean by 2 counting only covered texels (`shrink_covered`), fill 2 rings of margin
            round every island at the shipped size (`dilate`), and write it as
            `<out>/<layer>.exr`, half-float, ZIP.
            A light's glow parts (the parts it shines through) take no part in its light: Cycles
            light linking keeps each out of that light's light and shadows. Linking is per
            object, so objects join by the set of lights they glow for, one joined object per
            set, and all are baked in one operator call per seed.
            `indirect` mode drops the direct pass, except on the layers in `full_layers`.
            Colour is off: it is light, not paint. The
            spec may carry `light_values` ({light id: {color, strength}}), a hook for tests that
            bake a layer at other values (the value is still multiplied by the light's `scale`);
            a stage never produces it, and `bake.json` records the values each light was baked
            at, with its kind (`baked_lights`).
            Light is held on the mesh's own normal: for the bake, every link into a shader's
            `Normal` or `Coat Normal` input is cut (`unlink_normals`) and put back afterwards,
            also when the bake raises (`relink_normals`), because the light map is far too coarse
            to hold a pattern's bumps. A still material that glows by itself (the .glb's
            emission) has its glow switched off for every layer and every reflection picture and
            put back before the export (`mute_glow`, `restore_glow`), and the bake prints
            `GLOW <placement>: <parts>: ...`. The spec may carry `skip`, a list of steps to leave out,
            a hook for tests: `"normals"` keeps the links, `"contact_cut"` leaves out the cut
            before the unwrap, `"strips"` leaves out the strip layout, `"shows"` weighs every
            seen face of a tube or a torus as one in place of its picture share. A stage never
            produces it.
            After each layer's light bake, with its lights as the bake set them, each reflection
            point gets one all-round picture, `<out>/reflect-<point>-<layer>.exr`
            (`bake_reflect.render`; see that module), with the layer's lights visible to the
            camera and the normal links put back for the render and cut again after it. The bake
            prints `REFLECT <point> <layer>: mean radiance <x>, <w>x<h>, <n> bytes`: a line that
            says where to look, never a pass.
    export  write `<out>/<layout>.glb`, whose NORMAL data is the normals the unwrap compared
            (`ship_file_normals`), and `<out>/bake.json`. With reflection points, bake.json
            also holds `"reflection_units": "radiance"` and `reflections`: per point its
            `position` as the stage gives it (the layout's units and axes), its `size`, its
            `placements` (each still placement takes the point `placement_reflection` names, else
            the point nearest the middle of its world box; a tie takes the point listed first)
            and its `pictures`, {layer: file}.

The lightmap goes after any UV set a part already has, so a part with one keeps it as set 0 and
its lightmap is set 1; a part with none has its lightmap as set 0. `bake.json` records which.
Polygons, not triangles, are marked: a quad is seen when a ray hits it, and its triangles are all
seen. "Seen" past the ring means "baked": a ring polygon gets its own light from Cycles, as any
seen polygon does; no light is copied from a neighbour.
"""

import collections
import heapq
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from io_scene_gltf2.io.com.constants import ROUNDING_DIGIT as GLTF_NORMAL_DIGITS
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

from model_kit.blender import build, runner
from model_kit.blender.bake_cut import Surfaces, cut_and_see, part_geometry
from model_kit.blender.bake_reflect import centre_of, inside, nearest_point, render
from model_kit.blender.bake_strips import lay_strips
from model_kit.blender.picture_files import write_exr
from model_kit.blender.stage_scene import (
    camera_frame,
    glow_object,
    link_glow,
    make_light,
    own_glow,
    to_blender,
)
from model_kit.core.bake_data import (
    BakeData,
    gltf_node_materials,
    hidden_reason,
    placement_of,
    texels,
)
from model_kit.core.bake_grid import judged_texels, layer_record, shrink_covered
from model_kit.core.bake_record import MANIFEST, REFLECTION_UNITS, UNITS, VERSION, layer_file
from model_kit.core.checks.lightmap_overlap import overlap_findings
from model_kit.core.errors import ManifestError
from model_kit.core.glb import glb_mesh_attributes, read_glb_json
from model_kit.core.islands import NORMAL_DIGITS, WELD, normal_noise, same_normal
from model_kit.core.joined import root_of
from model_kit.core.strips import strip_texels, unroll
from model_kit.core.tolerances import FLOAT32_EPS, UNWRAP_ANGLE_DEG

if GLTF_NORMAL_DIGITS != NORMAL_DIGITS:  # the check's rule rests on the exporter's rounding
    raise RuntimeError(f"the glTF exporter rounds normals to {GLTF_NORMAL_DIGITS} decimals, but "
                       f"islands.NORMAL_DIGITS is {NORMAL_DIGITS}; set it to match")

LIGHTMAP = "lightmap"
STAGE = "@@"  # on a name while placements are imported
FILE_NORMAL = "file_normal"  # the corner attribute `store_file_normals` writes
RAYS_LONG_SIDE = 256
# How far outside a camera's view a point is still tried, as a share of its distance: far over
# float32's 1.2e-7, so rounding never leaves a point out. The exact test decides.
VIEW_SLACK = 1e-4
# CHOICE: how near a second polygon must lie to a ray's hit to be a tie (`FirstHit`), in float32
# roundings of the scene's reach. A ray and its hit take a handful of roundings; a wider value only
# asks Blender's scene, the slower judge, about more rays.
TIE_FLOAT32_ULPS = 16
# The points inside a triangle at which `Shows` casts its rays, barycentric: (2/3, 1/6, 1/6) and
# its turns, each standing for a third of the triangle's area.
SHOW_POINTS = ((2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3))
# CHOICE: the points `add_ring` aims rays at past the first ring: the centres of the 36 small
# triangles a 6-step grid makes of a triangle, so a seen part is missed only when it is narrower
# than about a sixth of its triangle. More points cost time in proportion and lower the misses.
AIM_STEPS = 6
AIM_POINTS = tuple(
    ((i + k / 3) / AIM_STEPS, (j + k / 3) / AIM_STEPS, 1 - (i + j + 2 * k / 3) / AIM_STEPS)
    for i in range(AIM_STEPS) for j in range(AIM_STEPS - i) for k in (1, 2)
    if i + j + k <= AIM_STEPS)
# Pack Islands' margin at the doubled size. With `margin_method="ADD"` Blender pads EACH island by
# the margin, so two islands sit at least 2 x 4 = 8 px apart (a bar-05 bake measured no gap under
# 8 doubled px, none under 3 shipped texels). 4 px alone would not be enough: texel-centre coverage
# and the 2 x 2 block grid can each take a texel from the gap. A bilinear read at an island's edge
# touches only the first texel outside it; with 3 or more shipped texels between two islands, each
# island's first ring is its own, so a read never takes the other island's light.
MARGIN_PX = 4
SMART_ANGLE = math.radians(UNWRAP_ANGLE_DEG)
# The most Smart UV Project lets one object's faces differ in UV length per world length: a face
# at its angle limit to the projection keeps cos(angle) of its length across the tilt and all of
# it along the tilt's axis (and so cos(angle) of its area: the same number). A region's own unwrap
# is kept only when it is no less even (`unfold_fault`).
SMART_STRETCH = 1.0 / math.cos(SMART_ANGLE)
# Region shapes. A closed ring is a `torus`: `bake_strips` already calls a two-loop band a ring.
DISK, TUBE, TORUS = "disk", "tube", "torus"
FALLBACK, UNSEEN = "fallback", "unseen"
OWN_UNWRAP = (DISK, TUBE, TORUS)  # the shapes unwrapped whole, each after its cut
# The triangle angles Blender's unwrap can hold (radians). Before it solves, its
# `uv_parametrizer.cc` turns an angle over 179 degrees into 179 and one under 0.001 into 0.001, so
# a thinner triangle is laid fatter than it is and its neighbours stretch, fold or cross round it
# (the stretch of a made sheet starts at these two angles, measured in Blender 5.2.2).
SOLVER_ANGLES = (0.001, math.radians(179.0))
FILL = 0.5  # the share of the first atlas guess the islands are expected to fill
MAX_ATLAS = 16384
FIT_TOL = 1e-6
DENSITY_TOL = 1e-3  # packing may not change an island's area by more than this share
COLLAPSE_AT = (0.0, 0.0)
# Blender's own edge fill, at the doubled size. The shipped picture never reads it
# (`shrink_covered` takes only the texels of the seen mask); it only keeps a texel the mask counts
# and Blender's rasteriser does not (a centre on an edge) from reading black.
BAKE_MARGIN_PX = 1
# Rings of margin filled at the shipped size, diagonals included. A bilinear read takes one texel
# either side of its sample, so a sample anywhere on an island reads at most the first ring; the
# second fills the rest of the 2-texel gap between islands, so no read meets black.
DILATE_PX = 2
# Cycles' GPU backends, tried in this order; the first with a device of its own is used. Timed on
# an M2 Max at test quality: the joined bake's light step took 3.3 s on Metal against 262 s for
# the per-object bake on 12 CPU threads, with the same picture (mean ratio 1.0, RMS 0.06 %).
GPU_BACKENDS = ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI")


def clear() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def meshes_of(root) -> list:
    return [ob for ob in root.children_recursive if ob.type == "MESH"]


# --- place ----------------------------------------------------------------------------------


def place(spec: dict) -> dict[str, list]:
    """Import and stand every placement. Returns each placement's mesh objects, by id.

    A mesh object under the piece is named `<piece>/<part>` in the .glb and becomes
    `<placement>/<part>`; any other object under it (a rig's armature, an empty) becomes
    `<placement>/<its name>`. A mesh two objects share (an instanced part) is copied, so each
    object has its own data and its own lightmap. While placing, names carry a `@@` stage prefix,
    so a placement named like its piece cannot clash with the next import; the prefix comes off
    at the end."""
    objects: dict[str, list] = {}
    live = set(spec["live"])
    not_kept: list[tuple] = []  # (object, why) for each mesh that keeps no file normals
    for p in spec["placements"]:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=p["glb"])
        new = [ob for ob in bpy.data.objects if ob not in before]
        root = next((ob for ob in new if ob.name == p["piece"] and ob.parent is None), None)
        if root is None:
            raise ManifestError(f"{p['glb']}: no top-level node {p['piece']!r} for placement "
                                f"{p['id']!r}")
        keep = {root, *root.children_recursive}
        for ob in new:
            if ob not in keep:
                data = ob.data if ob.type == "MESH" else None
                bpy.data.objects.remove(ob, do_unlink=True)
                if data is not None and data.users == 0:
                    bpy.data.meshes.remove(data)
        prefix = p["piece"] + "/"
        for ob in root.children_recursive:
            part = ob.name[len(prefix):] if ob.name.startswith(prefix) else None
            if ob.type == "MESH":
                if part is None:
                    raise ManifestError(f"{p['glb']}: mesh object {ob.name!r} under "
                                        f"{p['piece']!r} is not named {prefix}<part>")
                if ob.data.users > 1:
                    ob.data = ob.data.copy()
                reason = store_file_normals(ob, p["glb"])
                if reason is not None:
                    not_kept.append((ob, reason))
            ob.name = f"{STAGE}{p['id']}/{part if part is not None else ob.name}"
            if ob.type == "MESH":
                ob.data.name = ob.name
        root.name = STAGE + p["id"]
        x, y, z = p["position"]
        qx, qy, qz, qw = p["quaternion"]
        root.location = to_blender((x, y, z))
        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = Quaternion((qw, qx, -qz, qy)).normalized()
        objects[p["id"]] = meshes_of(root)
        for ob in root.children_recursive:
            if ob.type == "ARMATURE" and p["id"] not in live:
                # A still piece is lit as it rests: the import leaves a rig in its clip's first
                # pose, and the scene folder, the camera rays and the baked .glb all hold it at rest.
                ob.data.pose_position = "REST"
        if p["id"] in live:
            for ob in [root, *root.children_recursive]:
                ob.hide_render = True
                ob.hide_set(True)
    for ob in bpy.data.objects:
        if ob.name.startswith(STAGE):
            ob.name = ob.name[len(STAGE):]
            if ob.type == "MESH":
                ob.data.name = ob.name
    for ob, reason in not_kept:  # named as the REGIONS, CUT and STRIPS lines name it
        runner.report(f"NORMALS {ob.name}: file normals not kept ({reason})")
    bpy.context.view_layer.update()
    return objects


def store_file_normals(ob, glb: str) -> str | None:
    """Keep the normal the pack's .glb stores at each corner of `ob`'s mesh as the corner
    attribute `FILE_NORMAL` (Blender axes), for `smooth_corners`; return None. Blender holds an
    imported normal as an encoded custom normal (a pair of 16-bit numbers per corner), and reading
    it back (`corner_normals`) does not give the stored value: on the swatch bar's panels it moves
    by up to 2.7e-4 on a flat cap triangle 0.28 mm high whose stored normal is exactly its face's,
    and by up to 2.8e-4 on bar 05's lamp, while fat flat faces move by under 1e-7 (measured,
    importing each pack's .glb; Blender's reason was not traced).

    The stored normal reaches each loop by the importer's own order: it makes one triangle polygon
    per glTF triangle, primitives in file order, so loop `3 t + c` is corner `c` of triangle `t`
    (`io_scene_gltf2`, `blender/imp/mesh.py`). The order is checked, not assumed: every loop's
    position, in glTF axes, must equal the file's corner bit for bit. The contact cut carries the
    attribute as it carries every corner attribute: a new corner takes its polygon's
    interpolation, so a flat polygon's stays its normal.

    A mesh that cannot keep them keeps no attribute, `smooth_corners` reads its
    `corner_normals`, and this returns why, for `place` to print: shape keys, no single node of its
    name in the file, a Draco-compressed mesh, no stored NORMAL, a rigged mesh the importer moved
    into its bind pose, loops that are not the file's corners, or the .glb reader's own refusal
    (its message)."""
    me = ob.data
    if FILE_NORMAL in me.attributes:  # a copy of a mesh that already keeps them
        return None
    if me.shape_keys is not None:  # `ship_file_normals` could not ship them
        return ("it has shape keys, and Blender's glTF exporter does not write a free normal for "
                "such a mesh")
    js = read_glb_json(Path(glb))
    named = [n for n in js.get("nodes", []) if n.get("name") == ob.name]
    if len(named) != 1 or "mesh" not in named[0]:
        return (f"the file has {len(named)} mesh nodes named {ob.name!r}, not one: the import "
                "shortened or changed the name")
    prims = js["meshes"][named[0]["mesh"]].get("primitives", [])
    if any("KHR_draco_mesh_compression" in pr.get("extensions", {}) for pr in prims):
        return "the mesh is compressed with Draco, which the kit's .glb reader does not decode"
    if any("NORMAL" not in pr.get("attributes", {}) for pr in prims):
        return "the file stores no NORMAL for it"
    try:
        attrs = glb_mesh_attributes(Path(glb), ob.name)
    except ManifestError as err:
        return f"the .glb reader refused it: {err}"
    corners = attrs["indices"]
    if len(corners) != len(me.loops):
        return f"the import made {len(me.loops)} corners where the file has {len(corners)}"
    verts = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", verts)
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)[verts]
    moved = ~(np.stack([co[:, 0], co[:, 2], -co[:, 1]], axis=1)
              == attrs["POSITION"][corners]).all(axis=1)
    if moved.any():
        if "skin" in named[0]:
            return ("a rigged mesh: the import moved its corners into the bind pose, so its "
                    "loops cannot be matched to the file's corners")
        return (f"{int(moved.sum())} of {len(moved)} corners are not where the file puts them, "
                "so its loops cannot be matched to the file's corners")
    stored = attrs["NORMAL"][corners].astype(np.float32)
    att = me.attributes.new(FILE_NORMAL, "FLOAT_VECTOR", "CORNER")
    att.data.foreach_set("vector", np.stack([stored[:, 0], -stored[:, 2], stored[:, 1]],
                                            axis=1).ravel())
    return None


# --- see ------------------------------------------------------------------------------------


def camera_rays(cam: dict):
    """The origin and the unit directions (N, 3) of a camera's pixel grid, in Blender axes.
    `aspect` is width over height."""
    origin, forward, right, up, half = camera_frame(cam)
    aspect = cam["aspect"]
    nx = RAYS_LONG_SIDE if aspect >= 1 else max(1, round(RAYS_LONG_SIDE * aspect))
    ny = RAYS_LONG_SIDE if aspect < 1 else max(1, round(RAYS_LONG_SIDE / aspect))
    xs = ((np.arange(nx) + 0.5) / nx * 2 - 1) * half * aspect
    ys = (1 - (np.arange(ny) + 0.5) / ny * 2) * half
    gx, gy = np.meshgrid(xs, ys)
    f, r, u = (np.array(v) for v in (forward, right, up))
    dirs = f + gx.reshape(-1, 1) * r + gy.reshape(-1, 1) * u
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return origin, dirs


def in_frustum(cam: dict, frame: tuple, point: Vector) -> bool:
    """Whether `point` is in the view of `cam`, whose `camera_frame` is `frame`."""
    origin, forward, right, up, half = frame
    v = point - origin
    depth = v.dot(forward)
    if depth <= 0:
        return False
    return (abs(v.dot(right)) <= depth * half * cam["aspect"]
            and abs(v.dot(up)) <= depth * half)


def near_frustum(cam: dict, frame: tuple, points: np.ndarray) -> np.ndarray:
    """Which `points` (n, 3) can be in the view of `cam`: `in_frustum` over an array, a little
    wide (`VIEW_SLACK`), so the float32 sums of `in_frustum` never find one this leaves out."""
    origin, forward, right, up = (np.array(x) for x in frame[:4])
    v = points - origin
    depth, wide = v @ forward, VIEW_SLACK * np.linalg.norm(v, axis=1)
    reach = depth * frame[4] + wide
    return ((depth > -wide) & (np.abs(v @ right) <= reach * cam["aspect"] + wide)
            & (np.abs(v @ up) <= reach))


def ray_tree(objs: list) -> tuple[BVHTree, np.ndarray, dict[str, int]]:
    """The world triangles of `objs` in one tree, the polygon of each triangle counted through all
    the objects, and each object's first polygon in that count. The triangles are the ones Blender
    draws a polygon as, so a ray meets here the polygon it meets in the scene."""
    verts, tris, owner, first = [], [], [], {}
    corners = polygons = 0
    for ob in objs:
        me = ob.data
        me.calc_loop_triangles()
        tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", tri)
        poly = np.empty(len(me.loop_triangles), dtype=np.int64)
        me.loop_triangles.foreach_get("polygon_index", poly)
        world = part_geometry(ob)["w"]
        verts.extend(world.tolist())
        tris.extend((tri.reshape(-1, 3) + corners).tolist())
        owner.append(poly + polygons)
        first[ob.name] = polygons
        corners += len(world)
        polygons += len(me.polygons)
    tree = BVHTree.FromPolygons(verts, tris, all_triangles=True)
    return tree, np.concatenate(owner) if owner else np.zeros(0, dtype=np.int64), first


class FirstHit:
    """Which still polygon a ray meets first, counted through all the still objects (None for no
    hit). The tree of `ray_tree` answers, in world coordinates. Where the ray meets an edge, two
    polygons lie at one distance to within float32, and which of them is first is a rounding. Then
    Blender's scene answers, which casts in each object's own frame: it is slower, and it is what
    has always decided such a ray, so a scene baked again keeps its islands."""

    def __init__(self, objs: list, origins: list[Vector]):
        self.tree, self.owner, self.first = ray_tree(objs)
        self.scene, self.graph = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
        points = [part_geometry(ob)["w"] for ob in objs if len(ob.data.vertices)] + [
            np.array([origin]) for origin in origins]
        reach = max((float(np.abs(p).max()) for p in points), default=0.0)
        self.near = TIE_FLOAT32_ULPS * FLOAT32_EPS * reach

    def __call__(self, origin: Vector, direction: Vector) -> int | None:
        at, _normal, hit, _distance = self.tree.ray_cast(origin, direction)
        if hit is None:
            return None
        polygon = self.owner[hit]
        close = self.tree.find_nearest_range(at, self.near)
        if all(self.owner[tri] == polygon for _at, _normal, tri, _distance in close):
            return int(polygon)
        found, _at, _normal, index, ob, _matrix = self.scene.ray_cast(self.graph, origin, direction)
        return self.first[ob.name] + index if found and ob.name in self.first else None


def see(spec: dict, still: dict[str, list]) -> dict[str, np.ndarray]:
    """For each still object, a bool array over its polygons: true where some stage camera sees
    that polygon first. Two passes. The grid: each camera casts 256 rays on its long side. The
    centroids: a polygon the grid missed (one smaller than the ray spacing) gets one ray from
    each camera at its centroid, when the centroid is inside that camera's view. The rays are cast
    at the still objects alone, so a live one never blocks a ray. The meshes change between two
    calls (a cut), so each call builds its own tree."""
    objs = [ob for obs in still.values() for ob in obs]
    meets = FirstHit(objs, [to_blender(cam["position"]) for cam in spec["cameras"]])
    first = meets.first
    flags = np.zeros(sum(len(ob.data.polygons) for ob in objs), dtype=bool)
    frames = [camera_frame(cam) for cam in spec["cameras"]]
    for cam in spec["cameras"]:
        origin, dirs = camera_rays(cam)
        hits = [meets(origin, Vector(d)) for d in dirs.tolist()]
        flags[[h for h in hits if h is not None]] = True
    grid = int(flags.sum())
    for ob in objs:
        start, polygons = first[ob.name], ob.data.polygons
        missed = np.nonzero(~flags[start:start + len(polygons)])[0]
        centres = np.empty(len(polygons) * 3)
        polygons.foreach_get("center", centres)
        m = np.array(ob.matrix_world)
        around = centres.reshape(-1, 3)[missed] @ m[:3, :3].T + m[:3, 3]
        for cam, frame in zip(spec["cameras"], frames, strict=True):
            origin = to_blender(cam["position"])
            for index in missed[near_frustum(cam, frame, around)].tolist():
                if flags[start + index]:
                    continue
                centre = ob.matrix_world @ polygons[index].center
                if not in_frustum(cam, frame, centre):
                    continue
                if meets(origin, (centre - origin).normalized()) == start + index:
                    flags[start + index] = True
    both, total = int(flags.sum()), len(flags)
    runner.report(f"SEE grid-marked {grid}, centroid-marked {both - grid}, unseen {total - both} "
                  f"of {total} polygons")
    return {ob.name: flags[first[ob.name]:first[ob.name] + len(ob.data.polygons)].copy()
            for ob in objs}


def add_ring(spec: dict, still: dict[str, list], seen: dict[str, np.ndarray]
             ) -> dict[str, np.ndarray]:
    """The flags `see` gave, plus every unseen polygon that shares a mesh edge with a seen polygon
    of its own object, except one that lies against another still part (`bake_cut.Surfaces.held`,
    the contact cut's own enclosure test). Then it walks on: an unseen polygon beside one of
    those is taken in when a ray from a stage camera, aimed at one of its `AIM_POINTS`, meets it
    first (`Shows`), and so on from polygon to polygon until none is. Prints
    `SEE ring added <n> polygons beside seen ones, <a> more by aimed rays, <k> held against another
    part kept out; unseen <u> of <t> polygons`: counts, never a pass or a fail.

    Why: `see` samples. A polygon a camera sees only in part, with its seen part between the
    grid's rays and its centroid hidden, reads unseen; it is then collapsed, and a collapsed
    polygon draws black. On a quad split into two triangles beside a slot, a ray hits the near
    half and the far half's seen corner falls between rays: a row of black teeth along the slot.
    More rays lower how often that happens and never end it, because a seen part can be narrower
    than any spacing. A seen part between rays borders, in the picture, what the rays round it
    hit; when that is a seen polygon across one of its edges, the ring takes it in. A ring
    polygon is baked like any seen one: Cycles lights its own texels, and none is copied from a
    neighbour. One the camera does not see at all costs only its room in the atlas. A gap that
    runs on past the first ring (the foot of a slot between a chair's arm and its seat) shows
    slivers two or more polygons from anything a grid ray hit; the walk follows it. Past the
    first ring a polygon must be met by a ray, so the walk ends where the view does.

    Kept out: a polygon lying against another part is hidden by contact (the cloth under a tape,
    a table under a lamp's foot, whether the contact cut parted it off or the mesh already had an
    edge there). Baked, its dark texels would join the seen side in one island, the loss the cut
    is there to remove. The ring runs after the cut, so the cut's own passes of `see`, which
    decide which cuts stay, see no ring.

    Missed: a polygon seen in part past the first ring in a part narrower than the aimed points'
    spacing; one none of whose mesh-edge neighbours is seen or in the ring (a sliver of
    a surface seen through a gap no ray crossed there); one whose seen neighbour lies across a
    hard edge or a split of the first UV set, where the mesh shares no edge; and one seen in part
    that also lies in part against another part, which the ring takes whole, hidden part too."""
    objs = [ob for obs in still.values() for ob in obs]
    surfaces = None
    shows = Shows(spec, still)
    out = {}
    added = aimed = kept_out = 0
    for ob in objs:
        me = ob.data
        flags = seen[ob.name].copy()
        edge = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("edge_index", edge)
        loop_poly = poly_loops(me)
        asked = flags.copy()  # polygons seen, or already judged here
        first = True
        while True:
            seen_edge = np.zeros(len(me.edges), dtype=bool)
            seen_edge[edge[flags[loop_poly]]] = True
            beside = np.zeros(len(flags), dtype=bool)
            np.logical_or.at(beside, loop_poly, seen_edge[edge])
            which = np.nonzero(beside & ~asked)[0]
            if not len(which):
                break
            asked[which] = True
            surfaces = surfaces or Surfaces(objs)
            held = surfaces.held(ob.name, surfaces.geo[ob.name], which)
            take = which[~held]
            kept_out += int(held.sum())
            if first:
                added += len(take)
            else:
                take = take[shows(ob, take, AIM_POINTS) > 0]
                aimed += len(take)
            first = False
            flags[take] = True
        out[ob.name] = flags
    total = sum(len(flags) for flags in out.values())
    unseen = total - sum(int(flags.sum()) for flags in out.values())
    runner.report(f"SEE ring added {added} polygons beside seen ones, {aimed} more by aimed rays, "
                  f"{kept_out} held against another part kept out; unseen {unseen} of {total} polygons")
    return out


class Shows:
    """How much each polygon shows to the stage's cameras: its picture share. Called with an
    object and some of its polygon indices, it returns one number per polygon.

    A polygon's picture share is, summed over the stage cameras, the area its visible part covers
    in that camera's picture, over the picture's height squared, per square metre of the
    polygon (so it is a density: a large polygon's edge costs no more than a small one's at the
    same place). A small patch of area dA, normal n, at v from the camera (depth d along the
    camera's axis), covers |n . v| / d^3 dA on the picture plane at focal length 1, exactly; the
    picture is 2 tan(fov / 2) high. Seen from in front it is dA cos / distance^2 (the patch's
    solid angle), divided by the off-axis cos^3 the plane adds and by the picture's size, so a
    zoomed far camera counts as much as the picture a person sees through it.

    Visible part: each loop triangle is sampled at `points` (`SHOW_POINTS`: three points inside
    it, each standing for a third of its area); a point counts for a camera when it is in that camera's
    view and the camera's ray to it meets this polygon first. So a polygon seen in part counts
    in part, and one no ray from any camera reaches (a polygon only the ring took in, the hidden
    back of a cord) shows nothing. A polygon the flags call unseen is not measured: it shows
    nothing. The rays are cast against every still part in a BVH of their polygons, the scene the
    cameras see, so the unwrap's stand-ins do not get in the way.

    Cost: three rays a triangle a camera in whose view the point lies, cast only for the faces
    a cut is sought on (tubes and tori). Each mesh is read once (`triangles`), however many of
    its regions ask. Unlike the grid of `see`, the area and angle are exact,
    so two thin faces side by side never rank by which one a grid ray happened to hit."""

    def __init__(self, spec: dict, still: dict[str, list]):
        self.cameras = spec["cameras"]
        self.objs = [ob for obs in still.values() for ob in obs]
        self.tree: BVHTree | None = None
        self.first: dict[str, int] = {}  # each object's first polygon in the tree
        self.read: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def triangles(self, ob) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """An object's triangles, read once: their world corners (n, 3, 3) in order of their
        polygon, and each polygon's first triangle and triangle count."""
        if ob.name not in self.read:
            me = ob.data
            me.calc_loop_triangles()
            verts = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
            me.loop_triangles.foreach_get("vertices", verts)
            poly = np.empty(len(me.loop_triangles), dtype=np.int64)
            me.loop_triangles.foreach_get("polygon_index", poly)
            order = np.argsort(poly, kind="stable")
            many = np.bincount(poly, minlength=len(me.polygons))
            self.read[ob.name] = (part_geometry(ob)["w"][verts.reshape(-1, 3)[order]],
                                  np.cumsum(many) - many, many)
        return self.read[ob.name]

    def build(self) -> BVHTree:
        verts, polys = [], []
        for ob in self.objs:
            g = part_geometry(ob)
            self.first[ob.name] = len(polys)
            base = len(verts)
            verts.extend(g["w"].tolist())
            polys.extend((g["lv"][a:a + n] + base).tolist()
                         for a, n in zip(g["ls"], g["lt"], strict=True))
        return BVHTree.FromPolygons(verts, polys)

    def __call__(self, ob, faces, points=SHOW_POINTS) -> np.ndarray:
        faces = np.asarray(faces, dtype=np.int64)
        out = np.zeros(len(faces))
        if not len(faces) or not self.cameras:
            return out
        if self.tree is None:
            self.tree = self.build()
        corners, start, many = self.triangles(ob)
        at = np.repeat(np.arange(len(faces)), many[faces])  # each triangle's place in `faces`
        pick = np.concatenate([np.arange(start[f], start[f] + many[f]) for f in faces])
        a, b, c = (corners[pick, i] for i in range(3))
        cross = np.cross(b - a, c - a)
        area = 0.5 * np.linalg.norm(cross, axis=1)
        normal = cross / np.maximum(2 * area, np.finfo(float).tiny)[:, None]
        face_area = np.bincount(at, area, minlength=len(faces))
        first = self.first[ob.name]
        for cam in self.cameras:
            origin, forward, right, up, half = camera_frame(cam)
            o, f, r, u = (np.array(x) for x in (origin, forward, right, up))
            scale = 1.0 / (2.0 * half) ** 2
            for bary in points:
                p = bary[0] * a + bary[1] * b + bary[2] * c
                v = p - o
                depth = v @ f
                ahead = depth > 0
                safe = np.where(ahead, depth, 1.0)
                inside = (ahead & (np.abs(v @ r) <= safe * half * cam["aspect"])
                          & (np.abs(v @ u) <= safe * half))
                for t in np.nonzero(inside)[0]:
                    _loc, _nrm, index, _dist = self.tree.ray_cast(
                        origin, Vector(v[t]).normalized())
                    if index == first + int(faces[at[t]]):
                        share = abs(float(normal[t] @ v[t])) / float(depth[t]) ** 3 * scale
                        out[at[t]] += share * area[t] / len(points)
        return out / np.maximum(face_area, np.finfo(float).tiny)


# --- unwrap ---------------------------------------------------------------------------------


def select_polygons(ob, flags: np.ndarray) -> None:
    """In edit mode, select exactly the polygons flagged."""
    bm = bmesh.from_edit_mesh(ob.data)
    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        f.select_set(False)
    for f in bm.faces:
        if flags[f.index]:
            f.select_set(True)
    bmesh.update_edit_mesh(ob.data)


def enter_edit(objs: list) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT")


def read_uv(ob) -> np.ndarray:
    layer = ob.data.uv_layers[LIGHTMAP]
    out = np.empty(len(ob.data.loops) * 2, dtype=np.float32)
    layer.uv.foreach_get("vector", out)
    return out.reshape(-1, 2).astype(np.float64)


def write_uv(ob, uv: np.ndarray) -> None:
    ob.data.uv_layers[LIGHTMAP].uv.foreach_set("vector", uv.astype(np.float32).reshape(-1))
    ob.data.update()


def poly_loops(me) -> np.ndarray:
    """For each loop, the index of its polygon."""
    starts = np.empty(len(me.polygons), dtype=np.int32)
    totals = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_start", starts)
    me.polygons.foreach_get("loop_total", totals)
    return np.repeat(np.arange(len(me.polygons)), totals)


def uv_area(uv: np.ndarray, loop_poly: np.ndarray, keep: np.ndarray) -> float:
    """The summed area of the polygons flagged in `keep`, by the shoelace formula."""
    idx = np.nonzero(keep[loop_poly])[0]
    if len(idx) == 0:
        return 0.0
    polys = loop_poly[idx]
    cut = np.nonzero(np.diff(polys, prepend=-1))[0]
    total = 0.0
    for a, b in zip(cut, [*cut[1:], len(idx)], strict=True):
        pts = uv[idx[a:b]]
        x, y = pts[:, 0], pts[:, 1]
        total += abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2
    return total


def world_areas(ob) -> np.ndarray:
    """Each polygon's area, in project units squared (uniform scale)."""
    areas = np.empty(len(ob.data.polygons), dtype=np.float64)
    ob.data.polygons.foreach_get("area", areas)
    scale = ob.matrix_world.to_scale()
    if max(scale) - min(scale) > 1e-6 * max(scale):
        raise ManifestError(f"{ob.name}: world scale {tuple(scale)} is not uniform, so its "
                            "texel density has no one area scale")
    return areas * scale[0] ** 2


def collapse_unseen(ob, seen: np.ndarray, loop_poly: np.ndarray) -> None:
    """Put every loop of an unseen polygon at one point, so the polygon has no area in the
    atlas. It must come before the packing: Blender's packer keeps clear of UVs it is not
    packing, so an unseen polygon left as it was (a square, or the first set's copy) takes room."""
    uv = read_uv(ob)
    uv[~seen[loop_poly]] = COLLAPSE_AT
    write_uv(ob, uv)


def pack_at(objs: list, size2: int) -> None:
    """Pack every polygon of `objs` (their UVs written as pixels / `size2`) in one go. Pack
    Islands moves only selected polygons and does not keep clear of unselected UVs, so every
    polygon is selected here, whatever an earlier step left selected.

    Islands turn by quarter turns only (`CARDINAL`). A quarter turn maps texel rows onto texel
    columns, so an edge laid along a row (a turned band's rings, `lay_rows`; a strip's sides,
    `bake_strips`) stays on one row or one column. A free turn tilts it across the rows: a light
    change sharper than a texel along such an edge (a contact shadow under a tape) then steps
    from row to row, and the bilinear lookup draws it as a row of beads. On a table lamp's shade
    a free turn of 13 degrees drew beads 9 mm apart; with the rings on rows the line is even."""
    enter_edit(objs)
    for ob in objs:
        select_polygons(ob, np.ones(len(ob.data.polygons), dtype=bool))
    bpy.context.tool_settings.use_uv_select_sync = True
    bpy.ops.uv.pack_islands(rotate=True, rotate_method="CARDINAL", scale=False,
                            margin_method="ADD", margin=MARGIN_PX / size2)
    bpy.ops.object.mode_set(mode="OBJECT")


# --- smooth regions -------------------------------------------------------------------------


def next_loops(me) -> np.ndarray:
    """For each loop, the next loop round its polygon."""
    starts = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("loop_start", starts)
    nxt = np.arange(len(me.loops)) + 1
    nxt[np.append(starts[1:], len(me.loops)) - 1] = starts
    return nxt


def polygon_noise(me, co: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """(n_polygons,) how far float32 corners can tilt each polygon's normal
    (`islands.normal_noise`), from its corners `co[verts]` as Blender holds them (float32, the
    mesh's own frame, as the .glb stores them)."""
    starts = np.empty(len(me.polygons), dtype=np.int64)
    totals = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("loop_start", starts)
    me.polygons.foreach_get("loop_total", totals)
    out = np.zeros(len(me.polygons))
    for k in np.unique(totals):  # polygons of k corners at a time
        which = np.nonzero(totals == k)[0]
        corners = co[verts[starts[which][:, None] + np.arange(k)]]  # (n_k, k, 3)
        out[which] = normal_noise(corners)
    return out


def compared_normals(me) -> np.ndarray:
    """(n_loops, 3) float32: each corner's normal as the glTF exporter writes it (rounded to its
    `ROUNDING_DIGIT` decimals, then normalised), Blender axes: the kept file normal
    (`FILE_NORMAL`), or Blender's own for a mesh that keeps none."""
    nrm = np.empty(len(me.loops) * 3, dtype=np.float32)
    if FILE_NORMAL in me.attributes:
        me.attributes[FILE_NORMAL].data.foreach_get("vector", nrm)
    else:
        me.corner_normals.foreach_get("vector", nrm)
    nrm = np.round(nrm.reshape(-1, 3), GLTF_NORMAL_DIGITS)
    length = np.linalg.norm(nrm, axis=1, keepdims=True)
    np.divide(nrm, length, out=nrm, where=length != 0)
    return nrm


def smooth_corners(ob) -> np.ndarray:
    """For each loop, the id of its smooth corner: the seam-jump check's own rule for a smooth
    edge, applied to the mesh the export will write. Corners at one place (world positions in
    float32, rounded to `WELD` of the extent) are one place. An edge two polygons share is smooth
    when, at both its ends, the two polygons' corner normals (as the glTF exporter writes them,
    `compared_normals`) are one surface within the
    file's own precision (`islands.same_normal`, the check's rule: the exporter's rounding plus
    how far each polygon's float32 corners can tilt its normal, `islands.normal_noise`); then the
    two corners at each end are one smooth corner. Joined corner by corner through smooth edges,
    faces form smooth regions. A bend the normals show, beyond that precision, parts them; a
    split that only the first UV set made does not, nor a near-flat edge whose normals differ
    only by rounding or float32 noise.

    The normals compared are the ones the pack's .glb stores (`FILE_NORMAL`, kept by
    `store_file_normals` and carried through the contact cut), so the regions follow the pack
    file's normals. They are not Blender's `corner_normals`, which come back from the import
    moved by up to about 3e-4, more than the precision the rule allows: a flat sliver read through
    them was parted from its own face and made an island of its own. The bake's output .glb, which
    the seam-jump check reads, carries these same numbers (`ship_file_normals`). A mesh that keeps
    no stored normals (`store_file_normals` says why, and `place` prints it) reads
    `corner_normals`, which are then also what the export writes."""
    me = ob.data
    n = len(me.loops)
    verts = np.empty(n, dtype=np.int64)
    me.loops.foreach_get("vertex_index", verts)
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    noise = polygon_noise(me, co.reshape(-1, 3), verts)[poly_loops(me)]  # per loop
    m = np.array(ob.matrix_world, dtype=np.float64)
    world = co.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3]
    nrm = compared_normals(me).astype(np.float64)
    extent = float(np.ptp(world, axis=0).max()) if len(world) else 0.0
    keys = np.round(world[verts] / (WELD * extent if extent > 0.0 else 1.0)).astype(np.int64)
    _, place = np.unique(keys, axis=0, return_inverse=True)
    place = place.reshape(-1)
    nxt = next_loops(me)
    lo, hi = np.minimum(place, place[nxt]), np.maximum(place, place[nxt])
    order = np.lexsort((hi, lo))
    same = (lo[order][1:] == lo[order][:-1]) & (hi[order][1:] == hi[order][:-1])
    parent = np.arange(n)

    starts = np.nonzero(np.append(True, ~same))[0]
    sizes = np.diff(np.append(starts, n))
    for s in starts[sizes == 2]:  # an edge exactly two polygons share
        i, j = int(order[s]), int(order[s + 1])
        # (corner at one end, corner at the other) on each side, in the same end order
        ends_i = (i, int(nxt[i]))
        ends_j = (j, int(nxt[j])) if place[j] == place[i] else (int(nxt[j]), j)
        if all(same_normal(nrm[a], nrm[b], noise[a], noise[b])
               for a, b in zip(ends_i, ends_j, strict=True)):
            for a, b in zip(ends_i, ends_j, strict=True):
                parent[root_of(parent, a)] = root_of(parent, b)
    roots = np.array([root_of(parent, i) for i in range(n)], dtype=np.int64)
    return np.unique(roots, return_inverse=True)[1].reshape(-1)


def smooth_proxy(ob):
    """A stand-in object for `ob` whose mesh joins faces only at smooth corners: the same
    polygons, in the same order, with the same loops, each loop on its smooth corner's vertex.
    It carries an empty `lightmap` set. A polygon two of whose corners weld into one keeps
    corners of its own, so no polygon repeats a vertex."""
    me = ob.data
    corner = smooth_corners(ob)
    verts = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", verts)
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    starts = np.empty(len(me.polygons), dtype=np.int64)
    totals = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("loop_start", starts)
    me.polygons.foreach_get("loop_total", totals)
    made = int(corner.max()) + 1 if len(corner) else 0
    for start, total in zip(starts, totals, strict=True):
        ids = corner[start:start + total]
        if len(np.unique(ids)) < total:
            corner[start:start + total] = np.arange(made, made + total)
            made += total
    points = np.zeros((made, 3))
    points[corner] = co[verts]
    faces = [corner[a:a + t].tolist() for a, t in zip(starts, totals, strict=True)]
    pm = bpy.data.meshes.new(f"{ob.name}.smooth")
    pm.from_pydata(points.tolist(), [], faces)
    check = np.empty(len(pm.loops), dtype=np.int64)
    pm.loops.foreach_get("vertex_index", check)
    if len(check) != len(corner) or not np.array_equal(check, corner):
        raise RuntimeError(f"{ob.name}: the smooth stand-in's loops do not follow the mesh's")
    pm.uv_layers.new(name=LIGHTMAP, do_init=False)
    proxy = bpy.data.objects.new(pm.name, pm)
    bpy.context.scene.collection.objects.link(proxy)
    proxy.matrix_world = ob.matrix_world.copy()
    return proxy


def border_loops(border: list) -> list[set[int]]:
    """The vertex sets of the loops the border edges form (connected through shared vertices)."""
    parent: dict[int, int] = {}

    def find(v: int) -> int:
        parent.setdefault(v, v)
        return root_of(parent, v)

    for e in border:
        a, b = (find(v.index) for v in e.verts)
        parent[a] = b
    loops: dict[int, set[int]] = {}
    for v in list(parent):
        loops.setdefault(find(v), set()).add(v)
    return list(loops.values())


def vertex_shows(faces: list, shows: np.ndarray) -> dict[int, float]:
    """The picture share of each vertex of one region (`faces`, all its faces), by vertex index:
    the area-weighted mean of `shows` (`Shows`, per face of the mesh) over the faces round it, so
    the share runs on between faces as the surface does. It reads the region alone, so a mesh of
    many cords costs its size once, not once a cord."""
    weight: dict[int, float] = {}
    total: dict[int, float] = {}
    for f in faces:
        area = f.calc_area()
        for v in f.verts:
            weight[v.index] = weight.get(v.index, 0.0) + area
            total[v.index] = total.get(v.index, 0.0) + area * float(shows[f.index])
    return {v: total[v] / w if w > 0.0 else 0.0 for v, w in weight.items()}


def edge_cost(e, at: dict[int, float]) -> tuple[float, float]:
    """What a cut along edge `e` shows, then its length: the picture share along the edge (`at`,
    per vertex, `vertex_shows`), taken as running straight between its ends, times its length. A
    long edge in view shows more than a short one. Both parts are non-negative and add along a
    path, so a path's cost is the sum of its edges' costs, compared part by part: of the paths
    that show least, the shortest. An edge among faces no camera sees costs its length alone.

    Per vertex, not per face beside the edge: weighed by the faces either side, an edge inside the
    one band of faces that shows least costs less than an edge on the band's border, so the cut
    zigzags across that band (a diagonal, then a short edge back) and leaves the island a row of
    teeth too thin for the light map. Along the vertices, a zigzag between two lines costs at least
    the mean of the two lines over a longer way, never less than the straight run along the line
    that shows less."""
    length = e.calc_length()
    return length * (at[e.verts[0].index] + at[e.verts[1].index]) / 2, length


def cut_tube(edges: set, border: set, ends: list[set[int]], at: dict[int, float]
             ) -> list[int] | None:
    """The edges of one cut along a tube, from border loop `ends[0]` to `ends[1]` through the
    tube's inner edges: the path that shows least to the cameras (`edge_cost`, with `at` each
    vertex's picture share, `vertex_shows`), the shortest of those. A cut through faces no camera
    sees makes a seam no one sees; one that must cross seen faces keeps to those a person sees
    least (Sheffer and Hart, "Seamster: Inconspicuous Low-Distortion Texture Seam Layout", IEEE
    Visualization 2002: seams go where they are least visible). None when no path joins the loops."""
    start, goal = ends
    by_vert: dict[int, list] = {}
    for e in edges:
        if e not in border:
            for v in e.verts:
                by_vert.setdefault(v.index, []).append(e)
    dist = {v: (0.0, 0.0) for v in start}
    back: dict[int, tuple[int, int]] = {}
    heap = [(0.0, 0.0, v) for v in start]
    heapq.heapify(heap)
    end = None
    while heap:
        shown, length, v = heapq.heappop(heap)
        if (shown, length) > dist[v]:
            continue
        if v in goal:
            end = v
            break
        for e in by_vert.get(v, ()):
            w = e.verts[0].index if e.verts[1].index == v else e.verts[1].index
            add = edge_cost(e, at)
            step = (shown + add[0], length + add[1])
            if w not in dist or step < dist[w]:
                dist[w] = step
                back[w] = (v, e.index)
                heapq.heappush(heap, (*step, w))
    if end is None:
        return None
    path = []
    while end in back:
        end, edge = back[end]
        path.append(edge)
    return path


def cut_torus(edges: set, at: dict[int, float]) -> list[int] | None:
    """The edges of two loops from one vertex that cut a torus (`edges`, every one shared by two
    faces) open into one disk: the loop round the cord and the loop along it that show least to
    the cameras (`edge_cost`, with `at` each vertex's picture share), the shortest of those. None
    when the faces do not close into a torus.

    The greedy loop rule (Erickson and Whittlesey, "Greedy Optimal Homotopy and Homology
    Generators", SODA 2005): a tree of shortest paths from the start vertex; a spanning tree of
    the faces over the edges the first tree leaves, taking the edges whose loops are longest
    first; the two edges left over each close one loop through the first tree. The paper proves
    the pair the shortest pair of loops from that vertex whose cut leaves one disk (its greedy
    system of loops): on a cord, one loop round it and one along it. The proof needs only edge
    weights that are non-negative and add along a path; a path's cost here is what its edges show,
    then its length (`edge_cost`, compared part by part), and both parts are. A cord's loop round
    it must cross its front somewhere, as any cut that opens it does; the loop along it, the long
    one, runs where the cord shows least, on a cord against a cushion along the crease. The start
    vertex is the one that shows least (the lowest index of those). A tree path the
    two loops share and no loop needs is a slit: it is pruned, so the cut is the two loops alone."""
    by_vert: dict[int, list] = {}
    for e in edges:
        for v in e.verts:
            by_vert.setdefault(v.index, []).append(e)
    around = {v.index: at[v.index] for v in {v for e in edges for v in e.verts}}
    cost = {e: edge_cost(e, at) for e in edges}
    start = min(around, key=lambda v: (around[v], v))
    dist = {start: (0.0, 0.0)}
    back: dict[int, tuple[int, Any]] = {}
    heap = [(0.0, 0.0, start)]
    while heap:
        shown, length, v = heapq.heappop(heap)
        if (shown, length) > dist[v]:
            continue
        for e in by_vert[v]:
            w = e.verts[0].index if e.verts[1].index == v else e.verts[1].index
            step = (shown + cost[e][0], length + cost[e][1])
            if w not in dist or step < dist[w]:
                dist[w] = step
                back[w] = (v, e)
                heapq.heappush(heap, (*step, w))
    tree = {e for _, e in back.values()}

    def loop_cost(e) -> tuple[float, float]:
        a, b = (dist[v.index] for v in e.verts)
        return a[0] + cost[e][0] + b[0], a[1] + cost[e][1] + b[1]

    parent: dict[int, int] = {}

    def find(f: int) -> int:
        parent.setdefault(f, f)
        return root_of(parent, f)

    left = []
    for e in sorted(edges - tree, key=lambda e: (loop_cost(e), e.index), reverse=True):
        f, g = (find(x.index) for x in e.link_faces)
        if f == g:
            left.append(e)
        else:
            parent[f] = g
    if len(left) != 2:
        return None
    cut = set(left)
    for e in left:
        for v in e.verts:
            at = v.index
            while at in back:
                at, step = back[at]
                cut.add(step)
    degree = collections.Counter(v.index for e in cut for v in e.verts)
    ends = [v for v, n in degree.items() if n == 1]
    while ends:  # prune the slits: tree paths that end at a vertex no loop passes on through
        v = ends.pop()
        for e in by_vert[v]:
            if e in cut:
                cut.discard(e)
                for w in e.verts:
                    degree[w.index] -= 1
                    if degree[w.index] == 1:
                        ends.append(w.index)
    return sorted(e.index for e in cut)


def smooth_regions(bm, seen: np.ndarray, weigh) -> tuple[np.ndarray, list[str], list[list[int]]]:
    """Split a smooth stand-in's faces into regions (faces joined through shared edges) and name
    each region's shape from its topology: a disk (one border loop, Euler characteristic 1), a
    tube (two border loops, Euler characteristic 0: an annulus), a torus (no border loop, Euler
    characteristic 0: a closed ring, such as a piping cord), `UNSEEN` (no seen face), or a
    fallback whose reason says why (a closed ball, more holes or handles). A region with an edge
    of three faces or more, or a vertex where two sheets touch, falls back. Returns each face's
    region, each region's shape, and each tube's or torus's cut (edge indices). `weigh(faces)`
    gives the picture share (`Shows`) of the given face indices; it is asked only for the seen
    faces of a tube or a torus, and every other face shows nothing."""
    bm.faces.ensure_lookup_table()
    region = np.full(len(bm.faces), -1, dtype=np.int64)
    shows = np.zeros(len(bm.faces))
    shapes: list[str] = []
    cuts: list[list[int]] = []
    for first in bm.faces:
        if region[first.index] >= 0:
            continue
        r = len(shapes)
        region[first.index] = r
        faces, stack = [], [first]
        while stack:
            f = stack.pop()
            faces.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if region[g.index] < 0:
                        region[g.index] = r
                        stack.append(g)
        cuts.append([])
        if not seen[[f.index for f in faces]].any():
            shapes.append(UNSEEN)
            continue
        verts = {v for f in faces for v in f.verts}
        edges = {e for f in faces for e in f.edges}
        border = {e for e in edges if len(e.link_faces) == 1}
        on_border: dict[int, int] = {}
        for e in border:
            for v in e.verts:
                on_border[v.index] = on_border.get(v.index, 0) + 1
        if any(len(e.link_faces) > 2 for e in edges):
            shapes.append(FALLBACK + ": an edge of three faces or more")
            continue
        if any(n != 2 for n in on_border.values()) or not all(v.is_manifold for v in verts):
            shapes.append(FALLBACK + ": two sheets touch at a vertex")
            continue
        loops = border_loops(list(border))
        euler = len(verts) - len(edges) + len(faces)
        if euler == 0 and len(loops) in (0, 2):
            lit = np.array([f.index for f in faces if seen[f.index]], dtype=np.int64)
            shows[lit] = weigh(lit)
        if euler == 1 and len(loops) == 1:
            shapes.append(DISK)
        elif euler == 0 and len(loops) == 2:
            cut = cut_tube(edges, border, loops, vertex_shows(faces, shows))
            shapes.append(TUBE if cut else FALLBACK + ": no path joins the tube's ends")
            cuts[-1] = cut or []
        elif euler == 0 and not loops:
            cut = cut_torus(edges, vertex_shows(faces, shows))
            shapes.append(TORUS if cut else FALLBACK + ": the torus's faces do not close")
            cuts[-1] = cut or []
        else:
            shapes.append(f"{FALLBACK}: {len(loops)} border loops, Euler characteristic {euler}")
    return region, shapes, cuts


def segments_cross(p: np.ndarray, q: np.ndarray, block: int = 512) -> bool:
    """Whether two of the segments `p[i]`-`q[i]` (n, 2) cross properly: each one's ends lie
    strictly on the two sides of the other. Segments that share an end never do."""

    def orient(a, b, c):
        return ((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
                - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))

    lo, hi = np.minimum(p, q), np.maximum(p, q)
    for i in range(0, len(p), block):
        a, b = p[i:i + block, None], q[i:i + block, None]
        near = ((lo[i:i + block, None] <= hi[None]) & (lo[None] <= hi[i:i + block, None])).all(-1)
        if not near.any():
            continue
        c, d = p[None], q[None]
        hit = ((orient(a, b, c) * orient(a, b, d) < 0) & (orient(c, d, a) * orient(c, d, b) < 0)
               & near)
        if hit.any():
            return True
    return False


def members(groups: np.ndarray) -> list[np.ndarray]:
    """For each group id in `groups` (0 to its largest), the ascending indices that hold it. One
    sort serves every group, so a mesh of many small regions costs no more than one of few."""
    return np.split(np.argsort(groups, kind="stable"), np.cumsum(np.bincount(groups))[:-1])


def signed_uv_areas(uv: np.ndarray, nxt: np.ndarray, loop_poly: np.ndarray) -> np.ndarray:
    """Each polygon's signed area in `uv`, by the shoelace formula."""
    cross = uv[:, 0] * uv[nxt, 1] - uv[:, 1] * uv[nxt, 0]
    return np.bincount(loop_poly, weights=cross, minlength=int(loop_poly.max()) + 1) / 2


def stretch_scales(co: np.ndarray, uv: np.ndarray, verts: np.ndarray, tris: np.ndarray,
                   tri_poly: np.ndarray, n_polygons: int, texels_per_unit: float) -> np.ndarray:
    """(n_polygons, 2): for each polygon, the least its largest UV length per world length can
    be, then the most its smallest can be, over its loop triangles (`tris`, (n, 3) loop indices,
    and `tri_poly`, each one's polygon). `co` holds the vertex positions as stored (float32, the
    mesh's own frame; the object's scale is uniform, so it scales every length alike and leaves
    a ratio as it is), `uv` each loop's UV, and `texels_per_unit` the shipped texels in one unit
    of the mesh's own frame.

    Every triangle counts its three edges' ratios, so a polygon of more than three corners counts
    its diagonals. A triangle at least one shipped texel wide at its least height (twice its
    area over its longest edge) also counts its largest and smallest ratio in any direction: the
    singular values of its map from its plane to UV. A thinner one counts by its edges only: the
    light map cannot show a stretch across a width under one texel, and Blender's solver can map
    such a sliver with a large stretch across its width while its edges stay true. So a squeeze
    between the edge directions of triangles under a texel wide stays unseen, or is read too low.
    On a dense mesh such a squeeze can run across many sub-texel triangles, a span the light map
    does show, and it is still missed.

    Float32 cannot decide. Each corner is within `e_co = sqrt(3) / 2 x FLOAT32_EPS x m` of its true
    place and each UV within `e_uv = sqrt(2) / 2 x FLOAT32_EPS x m` (`m` the largest coordinate
    magnitude, as in `islands.normal_noise`). An edge's world length `w` is then within `dw`,
    the sum of its ends' `e_co`, and its UV length `u` within `du`, so it gives
    `(u - du) / (w + dw)` and `(u + du) / (w - dw)`, the least and the most its ratio can be; an
    edge no longer than `dw`, which float32 cannot place, gives neither (-inf and inf). A
    triangle's map `A = pinv(P) U`, `P` its corners centred in its plane and `U` its UVs
    centred, moves to first order by at most `d = sqrt(3) x (e_uv + e_co x s1) / p2` (`s1` its
    largest singular value, `p2` the smaller singular value of `P`), and each singular value by
    no more than `d` (Weyl), so it gives `s1 - d` and `s2 + d`."""
    ends = np.stack([tris, np.roll(tris, -1, axis=1)], axis=-1).reshape(-1, 2)  # loop pairs
    pos = co[verts[ends]].astype(np.float64)  # (n_edges, 2, 3)
    flat = uv[ends]  # (n_edges, 2, 2)
    w = np.linalg.norm(pos[:, 1] - pos[:, 0], axis=1)
    u = np.linalg.norm(flat[:, 1] - flat[:, 0], axis=1)
    dw = math.sqrt(3.0) / 2.0 * FLOAT32_EPS * np.abs(pos).max(axis=2).sum(axis=1)
    du = math.sqrt(2.0) / 2.0 * FLOAT32_EPS * np.abs(flat).max(axis=2).sum(axis=1)
    placed = w > dw
    low = np.full(len(w), -np.inf)
    high = np.full(len(w), np.inf)
    low[placed] = (u[placed] - du[placed]) / (w[placed] + dw[placed])
    high[placed] = (u[placed] + du[placed]) / (w[placed] - dw[placed])
    low, high = low.reshape(-1, 3).max(axis=1), high.reshape(-1, 3).min(axis=1)  # per triangle

    corners = co[verts[tris]].astype(np.float64)  # (n_tris, 3, 3)
    double_area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0],
                                          corners[:, 2] - corners[:, 0]), axis=1)
    longest = w.reshape(-1, 3).max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        wide = np.nonzero(double_area / np.where(longest > 0.0, longest, np.inf)
                          * texels_per_unit >= 1.0)[0]
    if len(wide):
        c, t = corners[wide], uv[tris[wide]]
        centred = c - c.mean(axis=1, keepdims=True)
        _, width, frame = np.linalg.svd(centred, full_matrices=False)
        plane = centred @ frame[:, :2].transpose(0, 2, 1)  # (n, 3, 2) in the triangle's plane
        s = np.linalg.svd(np.linalg.pinv(plane) @ (t - t.mean(axis=1, keepdims=True)),
                          compute_uv=False)  # (n, 2), largest first
        e_co = math.sqrt(3.0) / 2.0 * FLOAT32_EPS * np.abs(c).max(axis=(1, 2))
        e_uv = math.sqrt(2.0) / 2.0 * FLOAT32_EPS * np.abs(t).max(axis=(1, 2))
        d = math.sqrt(3.0) * (e_uv + e_co * s[:, 0]) / width[:, 1]  # wide, so width > 0
        low[wide] = np.maximum(low[wide], s[:, 0] - d)
        high[wide] = np.minimum(high[wide], s[:, 1] + d)

    out = np.empty((n_polygons, 2))
    out[:, 0], out[:, 1] = -np.inf, np.inf
    np.maximum.at(out[:, 0], tri_poly, low)
    np.minimum.at(out[:, 1], tri_poly, high)
    return out


def needle_polygons(co: np.ndarray, verts: np.ndarray, tris: np.ndarray, tri_poly: np.ndarray,
                    n_polygons: int) -> np.ndarray:
    """(n_polygons,): whether each polygon holds a loop triangle (`tris`, (n, 3) loop indices,
    and `tri_poly`, each one's polygon) with an angle outside `SOLVER_ANGLES`."""
    corners = co[verts[tris]].astype(np.float64)
    a, b = np.roll(corners, -1, axis=1) - corners, np.roll(corners, 1, axis=1) - corners
    angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=2), (a * b).sum(axis=2))
    low, high = SOLVER_ANGLES
    out = np.zeros(n_polygons, dtype=bool)
    out[tri_poly[((angle < low) | (angle > high)).any(axis=1)]] = True
    return out


def unfold_fault(uv: np.ndarray, verts: np.ndarray, nxt: np.ndarray, signed: np.ndarray,
                 faces: np.ndarray, loops: np.ndarray, seen: np.ndarray, areas: np.ndarray,
                 scales: np.ndarray, cut: set[tuple[int, int]]) -> str | None:
    """Why the unwrap of one region (its polygons `faces` and their `loops`, as indices) is not
    fit for a lightmap, or None. `verts`, `nxt`, `signed` and `scales` (`stretch_scales`) describe
    the whole mesh and are read once per mesh by the caller, so this costs only the region's own
    size. Three tests, none with a chosen limit:

    - a fold: a polygon whose UV winds against the region's (it lies over its neighbours), or a
      seen polygon with no UV area (its light has nowhere to go);
    - a crossing: two edges of the region's UV outline cross. With no fold and an outline that
      does not cross itself, the map is one to one, so no two points share a texel;
    - stretch: over its seen polygons, the largest UV length per world length over the
      smallest (`stretch_scales`: each loop triangle's edges, and every direction inside a
      triangle at least one shipped texel wide) exceeds `SMART_STRETCH`, the most Smart UV
      Project allows. A texel grid is fine enough or not along a direction, so evenness is a
      matter of length, not area. The region's own unwrap is kept only when it is no less even
      than the fallback. An angle-keeping unwrap scales both directions of a polygon alike, so
      its area spread is the square of its length spread: judged by area, it would be held to
      the square root of the limit.
    """
    mine = signed[faces]
    wind = np.sign(mine.sum())
    lit = faces[seen[faces] & (areas[faces] > 0)]
    if wind == 0 or (mine * wind < 0).any() or (signed[lit] == 0).any():
        return "a fold"
    if scales[lit, 0].max() > SMART_STRETCH * scales[lit, 1].min():
        return "stretch"
    a, b = verts[loops], verts[nxt[loops]]
    keys = np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    outline = counts[inverse.reshape(-1)] == 1
    if cut:
        outline |= np.array([(int(x), int(y)) in cut for x, y in keys])
    if segments_cross(uv[loops[outline]], uv[nxt[loops[outline]]]):
        return "a crossing"
    return None


def laid_by_hand(co: np.ndarray, verts: np.ndarray, tris: np.ndarray, seen: np.ndarray,
                 areas: np.ndarray, texels_per_unit: float, cut: set[tuple[int, int]]
                 ) -> np.ndarray | None:
    """One region laid polygon by polygon (`strips.unroll`) and judged by `unfold_fault`: each
    loop's UV, or None when it cannot be laid or is not fit for a lightmap either. Every array is
    the region's own, so the cost follows the region and not the mesh: `verts` holds each of its
    loops' vertex, polygon by polygon; `tris` its polygons' loop triangles, one (n, 3) array of
    places in `verts` for each; `seen` and `areas` are per polygon, and `co` the mesh's vertices
    (only those `verts` names are read)."""
    per_poly = np.array([len(t) for t in tris])
    ends = np.cumsum(per_poly + 2)  # a polygon of k corners has k - 2 loop triangles
    starts = ends - per_poly - 2
    uv = unroll(co, verts, [np.arange(a, b) for a, b in zip(starts, ends, strict=True)], cut)
    if uv is None:
        return None
    loops, polygons = np.arange(len(verts)), np.arange(len(tris))
    nxt = loops + 1
    nxt[ends - 1] = starts
    scales = stretch_scales(co, uv, verts, np.concatenate(tris),
                            np.repeat(polygons, per_poly), len(tris), texels_per_unit)
    signed = signed_uv_areas(uv, nxt, np.repeat(polygons, per_poly + 2))
    fault = unfold_fault(uv, verts, nxt, signed, polygons, loops, seen, areas, scales, cut)
    return None if fault else uv


def unwrap_regions(targets: list, shows: Callable[[Any, np.ndarray], np.ndarray]
                   ) -> dict[str, tuple[bpy.types.Object, np.ndarray]]:
    """Unwrap each target's smooth stand-in (`smooth_proxy`) region by region. Returns, per
    object name, its stand-in (lightmap UV written), its polygons' regions and each region's
    shape. The stand-ins stay
    for the packing: Pack Islands finds islands through shared vertices, and only the stand-in
    shares a vertex across a split the first UV set or the import made inside a smooth region.
    `smooth_regions` names its regions' shapes, with `shows(object, faces)` (a `Shows`) weighing
    each face of a tube or a torus. Disks are unwrapped whole, angle based. A tube
    first gets its one lengthwise cut marked as a seam, so it unrolls into one strip as wide as
    its circumference, as a label peels off a can. A torus first gets its two cuts, round it and
    along it, marked as seams: cut round, it is a tube, and cut along, that tube unrolls. A region
    whose unwrap `unfold_fault` refuses and that holds a needle (`needle_polygons`), which
    Blender's solver cannot hold, is laid polygon by polygon instead (`strips.unroll`) and judged
    by the same test (`laid_by_hand`). A region of another shape, and an unwrap refused still,
    falls back to Smart UV Project of its seen polygons, as every object had before. Regions no
    camera sees are left for `collapse_unseen`."""
    work = []  # (object, seen, proxy, region, shapes, cut edges as vertex pairs, px per unit)
    for ob, flags, ppu in targets:
        proxy = smooth_proxy(ob)
        bm = bmesh.new()
        bm.from_mesh(proxy.data)
        region, shapes, cuts = smooth_regions(bm, flags, lambda faces, ob=ob: shows(ob, faces))
        bm.edges.ensure_lookup_table()
        seam = np.zeros(len(proxy.data.edges), dtype=bool)
        pairs = set()
        for cut in cuts:
            for ei in cut:
                seam[ei] = True
                a, b = (v.index for v in bm.edges[ei].verts)
                pairs.add((min(a, b), max(a, b)))
        bm.free()
        proxy.data.edges.foreach_set("use_seam", seam)
        work.append((ob, flags, proxy, region, shapes, pairs, ppu))
    proxies = [w[2] for w in work]

    def unwrap_selected(select: list[np.ndarray], op) -> None:
        if not any(s.any() for s in select):
            return
        enter_edit(proxies)
        for proxy, flags in zip(proxies, select, strict=True):
            select_polygons(proxy, flags)
        bpy.context.tool_settings.use_uv_select_sync = True
        op()
        bpy.ops.object.mode_set(mode="OBJECT")

    def having(region: np.ndarray, shapes: list[str], keep) -> np.ndarray:
        return np.isin(region, [r for r, s in enumerate(shapes) if keep(s)])

    unwrap_selected([having(w[3], w[4], lambda s: s in OWN_UNWRAP) for w in work],
                    lambda: bpy.ops.uv.unwrap(method="ANGLE_BASED", fill_holes=True,
                                              correct_aspect=True, margin=0.0))
    for _ob, flags, proxy, region, shapes, pairs, ppu in work:
        uv = read_uv(proxy)
        areas = world_areas(proxy)
        me = proxy.data
        loop_poly = poly_loops(me)
        verts = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", verts)
        nxt = next_loops(me)
        signed = signed_uv_areas(uv, nxt, loop_poly)
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("loops", tris)
        tri_poly = np.empty(len(me.loop_triangles), dtype=np.int64)
        me.loop_triangles.foreach_get("polygon_index", tri_poly)
        # `ppu` is pixels a project unit at the doubled size: half that is shipped texels
        texels = ppu / 2.0 * proxy.matrix_world.to_scale()[0]
        scales = stretch_scales(co.reshape(-1, 3), uv, verts, tris.reshape(-1, 3), tri_poly,
                                len(me.polygons), texels)
        faces_of, loops_of = members(region), members(region[loop_poly])
        needles = needle_polygons(co.reshape(-1, 3), verts, tris.reshape(-1, 3), tri_poly,
                                  len(me.polygons))
        tris_of = members(tri_poly)  # each polygon's loop triangles
        relaid = False
        for r, shape in enumerate(shapes):
            if shape in OWN_UNWRAP:
                fault = unfold_fault(uv, verts, nxt, signed, faces_of[r], loops_of[r], flags,
                                     areas, scales, pairs)
                if fault and needles[faces_of[r]].any():
                    faces, loops = faces_of[r], loops_of[r]  # ascending: polygon by polygon
                    # each polygon's loop triangles, its corners as places in `loops`
                    own = [np.searchsorted(loops, tris.reshape(-1, 3)[tris_of[f]]) for f in faces]
                    laid = laid_by_hand(co.reshape(-1, 3), verts[loops], own, flags[faces],
                                        areas[faces], texels, pairs)
                    if laid is not None:
                        uv[loops] = laid
                        fault, relaid = None, True
                if fault:
                    shapes[r] = f"{FALLBACK}: the {shape} unwrap has {fault}"
        if relaid:
            write_uv(proxy, uv)
    unwrap_selected([w[1] & having(w[3], w[4], lambda s: s.startswith(FALLBACK)) for w in work],
                    lambda: bpy.ops.uv.smart_project(
                        angle_limit=SMART_ANGLE, island_margin=0.0, area_weight=0.0,
                        correct_aspect=True, scale_to_bounds=False))
    out = {}
    for ob, _flags, proxy, region, shapes, _, _ in work:
        out[ob.name] = (proxy, region, shapes)
        counts: dict[str, int] = {}
        for shape in shapes:
            counts[shape] = counts.get(shape, 0) + 1
        runner.report(f"REGIONS {ob.name}: "
                      + "; ".join(f"{s} {n}" for s, n in sorted(counts.items())))
    return out


# A ring's points lie within this many pixels (at the doubled size) of one circle for its tube to
# count as a turned band. Half a pixel: putting each point on its ring's row then moves it by less
# than half the spacing of the pixels the bake renders, so the light map cannot tell the band from
# the one laid before. A faceted lathe's own rings pass with room to spare: a facet's chord falls
# inside its circle by r (1 - cos(pi / n)), 46 um on a 0.14 m shade of 120 facets, 0.02 px at
# 512 px a metre.
ROW_PX = 0.5


def region_rings(points: np.ndarray, border: list[np.ndarray], reach: float):
    """A tube region's axis and rings, from its two border loops (`border`, vertex indices into
    `points`, world positions). The axis is normal to both loops' planes, through their centres.
    Returns (centre, axis, each point's height along the axis, its distance from the axis, its
    ring) or a reason it is no turned band. Two points are on one ring when their heights differ
    by less than what float32 storage can move two points `reach` from the origin, each coordinate
    by half a unit in its last place: `FLOAT32_EPS x reach x sqrt(3)`."""
    if len(border) != 2 or min(len(b) for b in border) < 3:
        return "its border is not two loops"
    normals, centres = [], []
    for loop in border:
        q = points[loop]
        mid = q.mean(axis=0)
        _, _, vt = np.linalg.svd(q - mid)
        n = vt[2]
        e1 = vt[0]
        e2 = np.cross(n, e1)
        x, y = (q - mid) @ e1, (q - mid) @ e2
        a = np.c_[2 * x, 2 * y, np.ones(len(q))]
        cx, cy, _ = np.linalg.lstsq(a, x * x + y * y, rcond=None)[0]
        normals.append(n)
        centres.append(mid + cx * e1 + cy * e2)
    if normals[0] @ normals[1] < 0:
        normals[1] = -normals[1]
    axis = normals[0] + normals[1]
    axis /= np.linalg.norm(axis)
    centre = centres[0]
    rel = points - centre
    height = rel @ axis
    radius = np.linalg.norm(rel - np.outer(height, axis), axis=1)
    tol = FLOAT32_EPS * reach * math.sqrt(3.0)
    order = np.argsort(height)
    ring = np.empty(len(points), dtype=np.int64)
    ring[order] = np.concatenate([[0], np.cumsum(np.diff(height[order]) > tol)])
    for loop in border:
        if len(np.unique(ring[loop])) != 1:
            return "a border loop does not lie square to one axis"
    if ring[border[0][0]] == ring[border[1][0]]:
        return "its two border loops lie at one height (a flat ring)"
    return centre, axis, height, radius, ring


def lay_rows(name: str, proxy, region: np.ndarray, shapes: list[str], px: np.ndarray,
             ppu: float, seen: np.ndarray) -> None:
    """Lay each tube region of `proxy` that is a turned band straight, in place in `px` (each
    loop's pixel UV): a ring round the axis becomes one texel row. Prints, per tube, `ROWS
    <object> region <r>: laid straight, <n> rings, area x<a>, inner ring x<g>` or `ROWS <object>
    region <r>: left as unrolled: <reason>`.

    Why: the angle-based unwrap unrolls a cone's face into an annular sector, so a ring (a level
    edge, such as the line where a tape sits on a lampshade) is an arc that crosses the texel rows
    at every slant but one. A light change sharper than a texel along that line (a contact shadow)
    then steps from row to row, and the bilinear lookup draws it as a row of beads. Laid straight,
    the ring lies on one row and the line is even.

    A turned band: a tube whose two border loops lie square to one axis, and whose every ring
    (points at one height along that axis, `region_rings`) lies within `ROW_PX` of one circle
    round it. Laid straight: v is the length along the profile (ring to ring, in order of
    height), so lengths along the profile keep their density; u is the angle round the axis
    times the radius of the largest ring a `seen` polygon touches, so no seen ring gets fewer
    texels than its density asks, and a smaller one gets more, by the radii's ratio (`inner ring
    x`). A larger ring no camera sees does not count: its polygons take no room, and it would
    widen the seen ones for nothing. Both printed numbers are of the seen polygons. A plain cone
    that runs close to its apex grows toward twice the sector's area; a band with a narrow neck
    can grow more. `SMART_STRETCH` does not bound this: that limit keeps a texel grid from being
    too coarse along one direction, and here every seen direction has at least the density asked.
    A cylinder's face is a rectangle either way, and only the packer's turn can change it. The angle is counted from the tube's lengthwise cut
    without crossing it (polygons are walked through edges that are not seams), so the strip
    opens where the unwrap opened it. The old layout is kept when any polygon would flip.

    Left as the unwrap made it: a band whose rings are too far from round (a contact edge that
    cuts across the flat facets of a coarse lathe lies on their chords, not on the circle), which
    prints its reason; and a band open along its length (half a cylinder), whose region is a disk
    and not a tube, which prints nothing."""
    me = proxy.data
    mw = np.array(proxy.matrix_world)
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    world = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    loop_vert = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", loop_vert)
    loop_edge = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("edge_index", loop_edge)
    loop_poly = poly_loops(me)
    nxt = next_loops(me)
    seam = np.empty(len(me.edges), dtype=bool)
    me.edges.foreach_get("use_seam", seam)
    edge_verts = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", edge_verts)
    edge_verts = edge_verts.reshape(-1, 2)
    for r, shape in enumerate(shapes):
        if shape != TUBE:
            continue
        polys = np.nonzero(region == r)[0]
        loops = np.nonzero(region[loop_poly] == r)[0]
        verts = np.unique(loop_vert[loops])
        # the region's border: edges one of its polygons uses (a seam edge is used twice)
        uses = np.bincount(loop_edge[loops], minlength=len(me.edges))
        border_edges = np.nonzero(uses == 1)[0]
        border = []
        links: dict[int, list[int]] = {}
        for a, b in edge_verts[border_edges]:
            links.setdefault(int(a), []).append(int(b))
            links.setdefault(int(b), []).append(int(a))
        left = set(links)
        while left:
            start = left.pop()
            chain, stack = [start], [start]
            while stack:
                for nb in links[stack.pop()]:
                    if nb in left:
                        left.discard(nb)
                        chain.append(nb)
                        stack.append(nb)
            border.append(np.array(chain))
        reach = float(np.abs(world[verts]).max())
        found = region_rings(world, border, reach)
        if isinstance(found, str):
            runner.report(f"ROWS {name} region {r}: left as unrolled: {found}")
            continue
        centre, axis, height, radius, ring = found
        rings = np.unique(ring[verts])
        spread = max(float(np.ptp(radius[verts][ring[verts] == k])) for k in rings) * ppu
        if spread > ROW_PX:
            runner.report(f"ROWS {name} region {r}: left as unrolled: a ring lies {spread:.2f} px off "
                          f"one circle (over {ROW_PX})")
            continue
        # angle round the axis, walked from polygon to polygon through edges that are not seams
        e1 = np.cross(axis, [1.0, 0.0, 0.0])
        if np.linalg.norm(e1) < 0.5:
            e1 = np.cross(axis, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        rel = world - centre
        angle = np.arctan2(rel @ e2, rel @ e1)
        total = np.zeros((len(me.polygons), 3))
        np.add.at(total, loop_poly[loops], world[loop_vert[loops]])
        count = np.bincount(loop_poly[loops], minlength=len(me.polygons))
        c_rel = total[polys] / count[polys][:, None] - centre
        c_angle = dict(zip(polys.tolist(), np.arctan2(c_rel @ e2, c_rel @ e1).tolist(),
                           strict=True))
        by_edge: dict[int, list[int]] = {}
        for lp in loops:
            if not seam[loop_edge[lp]]:
                by_edge.setdefault(int(loop_edge[lp]), []).append(int(loop_poly[lp]))
        nbrs: dict[int, list[int]] = {}
        for pair in by_edge.values():
            for p in pair:
                nbrs.setdefault(p, []).extend(q for q in pair if q != p)
        walked = {int(polys[0]): c_angle[int(polys[0])]}
        stack = [int(polys[0])]
        while stack:
            p = stack.pop()
            for q in nbrs.get(p, []):
                if q not in walked:
                    walked[q] = c_angle[q] + 2 * math.pi * round((walked[p] - c_angle[q])
                                                                 / (2 * math.pi))
                    stack.append(q)
        if len(walked) != len(polys):
            runner.report(f"ROWS {name} region {r}: left as unrolled: its polygons do not join "
                          "without crossing its cut")
            continue
        own = np.array([walked[int(p)] for p in loop_poly[loops]])
        theta = angle[loop_vert[loops]]
        theta = theta + 2 * math.pi * np.round((own - theta) / (2 * math.pi))
        # length along the profile, ring to ring in order of height
        profile = np.array([[radius[verts][ring[verts] == k].mean(),
                             height[verts][ring[verts] == k].mean()] for k in rings])
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(profile, axis=0),
                                                                axis=1))])
        at = dict(zip(rings.tolist(), along.tolist(), strict=True))
        v = np.array([at[int(k)] for k in ring[loop_vert[loops]]])
        lit = np.isin(rings, ring[loop_vert[loops[seen[loop_poly[loops]]]]])
        big, small = float(profile[lit, 0].max()), float(profile[lit, 0].min())
        old = px[loops].copy()
        before = signed_uv_areas(px, nxt, loop_poly)[polys]
        laid = None
        for sign in (1.0, -1.0):
            px[loops] = np.c_[sign * theta * big, v] * ppu
            after = signed_uv_areas(px, nxt, loop_poly)[polys]
            if (np.sign(after) == np.sign(before)).all():
                laid = after
                break
        if laid is None:
            px[loops] = old
            runner.report(f"ROWS {name} region {r}: left as unrolled: a polygon would flip")
            continue
        grow = np.abs(laid[seen[polys]]).sum() / np.abs(before[seen[polys]]).sum()
        runner.report(f"ROWS {name} region {r}: laid straight, {len(rings)} rings, area x{grow:.3f}, "
                      f"inner ring x{big / max(small, 1e-12):.3f}")


def print_strips(report: dict[str, dict]) -> None:
    """Print what the strip layout did, per placement: `STRIPS <placement>: <n> bands, <n>
    stretched, <n> widened`; `STRIPS <placement>: <n> flat specks laid as one point (...)` when it
    laid any (`bake_strips.stretch_island`); then one `STRIPS <placement>: not laid: <what>` for
    each island it could not lay."""
    total: dict[str, collections.Counter] = {}
    for name, one in report.items():
        placement = placement_of(name)
        count = total.setdefault(placement, collections.Counter())
        for kind in ("bands", "stretched", "widened", "flat"):
            count[kind] += one[kind]
    for placement, count in total.items():
        runner.report(f"STRIPS {placement}: {count['bands']} bands, "
                      f"{count['stretched']} stretched, {count['widened']} widened")
        if count["flat"]:
            runner.report(f"STRIPS {placement}: {count['flat']} flat specks laid as one point (no "
                          "width beyond float noise; no light)")
    for name, one in report.items():
        for what in one["not_laid"]:
            runner.report(f"STRIPS {name.rsplit('/', 1)[0]}: not laid: {what}")


def unwrap(spec: dict, still: dict[str, list], seen: dict[str, np.ndarray]) -> tuple[int, dict]:
    """Give each still object with a seen polygon a lightmap UV. Returns the shipped atlas side
    in pixels and the `uv_channel` record."""
    density = {p["id"]: p["px_per_unit"] for p in spec["placements"]}
    targets = []  # (object, seen flags, pixels per unit)
    for pid, obs in still.items():
        for ob in obs:
            if seen[ob.name].any():
                targets.append((ob, seen[ob.name], density[pid]))
    if not targets:
        raise ManifestError("no stage camera sees any still piece, so there is nothing to bake")
    channel = {}
    for ob, _, _ in targets:
        channel[ob.name] = len(ob.data.uv_layers)  # the lightmap goes after any set it has
        # Blender fills the new set (from the first set, else a square a face). Unseen
        # polygons keep that until the last step collapses them.
        layer = ob.data.uv_layers.new(name=LIGHTMAP, do_init=True)
        ob.data.uv_layers.active = layer
    if "shows" in spec.get("skip", []):  # a test hook: every seen face shows one, as flags
        work = unwrap_regions(targets, lambda ob, faces: np.ones(len(faces)))
    else:
        work = unwrap_regions(targets, Shows(spec, still))
    stand = {name: proxy for name, (proxy, _, _) in work.items()}
    regions = {name: region for name, (_, region, _) in work.items()}
    proxies = list(stand.values())

    # Scale each smooth region's islands to its object's density, in pixels at the doubled size.
    # The stand-ins carry the UV until the packing is done.
    pixels, loop_polys = {}, {}
    for ob, flags, ppu in targets:
        loop_poly = poly_loops(ob.data)
        uv = read_uv(stand[ob.name])
        region = regions[ob.name][loop_poly]
        areas = world_areas(ob)
        seen_in = regions[ob.name][flags]  # each seen polygon's region
        count = int(regions[ob.name].max()) + 1
        raw = np.bincount(seen_in, np.abs(signed_uv_areas(uv, next_loops(ob.data), loop_poly))[flags],
                          minlength=count)
        world = np.bincount(seen_in, areas[flags], minlength=count)
        lit = np.unique(seen_in)
        if (raw[lit] <= 0).any():
            raise ManifestError(f"{ob.name}: the unwrap left its seen polygons no area")
        factor = np.zeros(count)
        factor[lit] = ppu * np.sqrt(world[lit] / raw[lit])
        pixels[ob.name] = uv * factor[region][:, None]
        loop_polys[ob.name] = loop_poly
    for ob, flags, ppu in targets:
        _, region, shapes = work[ob.name]
        lay_rows(ob.name, stand[ob.name], region, shapes, pixels[ob.name], ppu, flags)
    if "strips" not in spec.get("skip", []):
        print_strips(lay_strips(targets, stand, pixels, loop_polys, strip_texels()))
    wanted = sum(uv_area(pixels[ob.name], loop_polys[ob.name], flags) for ob, flags, _ in targets)
    for ob, flags, _ in targets:
        collapse_unseen(stand[ob.name], flags, loop_polys[ob.name])

    size2 = max(4, 4 * math.ceil(math.sqrt(wanted / FILL) / 4))
    while True:
        if size2 > MAX_ATLAS:
            raise ManifestError(f"the islands need an atlas over {MAX_ATLAS} px at the doubled "
                                "size; lower texels_per_m or the stage's reach")
        for ob, flags, _ in targets:
            uv = read_uv(stand[ob.name])
            sel = flags[loop_polys[ob.name]]
            uv[sel] = pixels[ob.name][sel] / size2
            write_uv(stand[ob.name], uv)
        pack_at(proxies, size2)
        fits = True
        packed_area = 0.0
        for ob, flags, _ in targets:
            uv = read_uv(stand[ob.name])
            sel = flags[loop_polys[ob.name]]
            packed_area += uv_area(uv, loop_polys[ob.name], flags) * size2 ** 2
            # `phase_error` refuses a covered texel in the doubled picture's first or last row or
            # column, and a texel is covered when its centre lies in a seen triangle. Those
            # texels' centres are half a pixel in from the edge (at 0.5 / size2 and 1 - 0.5 / size2
            # of the side, in doubled pixels), so every seen UV must keep clear of them, by
            # `FIT_TOL`. The packer's margin is not relied on: it is between islands, and an island
            # that fills the atlas (a long strip) ends flush with the far edge.
            edge = 0.5 / size2
            if sel.any() and (uv[sel].min() < edge + FIT_TOL or uv[sel].max() > 1 - edge - FIT_TOL):
                fits = False
        if abs(packed_area - wanted) > DENSITY_TOL * wanted:
            raise ManifestError(f"packing changed the islands' area from {wanted:.1f} to "
                                f"{packed_area:.1f} px squared; the density rule would break")
        if fits:
            break
        size2 += 4 * max(1, size2 // 40)
    for ob, _, _ in targets:  # the stand-in's loops are the object's loops, in order
        write_uv(ob, read_uv(stand[ob.name]))
        pm = stand[ob.name].data
        bpy.data.objects.remove(stand[ob.name], do_unlink=True)
        bpy.data.meshes.remove(pm)
    size = size2 // 2
    print(f"UNWRAP atlas {size} px square, packed at {size2} px; {len(targets)} objects, "
          f"{wanted:.0f} px squared of islands", flush=True)
    return size, channel


def refuse_overlaps(channel: dict, seen: dict[str, np.ndarray], size: int) -> None:
    """Stop the bake before any light when the packed islands share a texel of the shipped
    picture, by the gate's own check (`lightmap_overlap`), which would fail the finished bake."""
    uv, positions, normals = {}, {}, {}
    for name in channel:
        me = bpy.data.objects[name].data
        me.calc_loop_triangles()
        tris = np.array([t.loops for t in me.loop_triangles if seen[name][t.polygon_index]])
        verts = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", verts)
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        at = read_uv(bpy.data.objects[name])
        uv[name] = np.stack([at[:, 0], 1.0 - at[:, 1]], axis=1)[tris]  # v from the top, as shipped
        positions[name] = co.reshape(-1, 3).astype(np.float64)[verts[tris]]
        normals[name] = compared_normals(me)[tris].astype(np.float64)
    packed = BakeData(mode="", layers={}, uv=uv, positions=positions, normals=normals, size=size,
                      unseen=frozenset(), files=frozenset())
    found = overlap_findings(packed)
    if found:
        raise ManifestError("the unwrap laid lightmap islands over each other, so no light was "
                            "baked: " + "; ".join(f"{f.item}: {f.detail}" for f in found))


# --- bake -----------------------------------------------------------------------------------


def set_world(halves: set) -> None:
    """The world for one layer. `halves` holds "sky" and/or "ground" for the layer's hemisphere
    lights: white strength 1 in the named half, 0 elsewhere. No hemisphere light: black."""
    world = bpy.data.worlds.new("bake")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    bg = nodes["Background"]
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0 if halves else 0.0
    if len(halves) == 1:
        coord = nodes.new("ShaderNodeTexCoord")
        split = nodes.new("ShaderNodeSeparateXYZ")
        step = nodes.new("ShaderNodeMath")
        step.operation = "GREATER_THAN" if "sky" in halves else "LESS_THAN"
        step.inputs[1].default_value = 0.0
        links.new(coord.outputs["Generated"], split.inputs["Vector"])
        links.new(split.outputs["Z"], step.inputs[0])
        links.new(step.outputs["Value"], bg.inputs["Strength"])


def seen_texels(still: dict[str, list], seen: dict[str, np.ndarray], size2: int
                ) -> dict[str, np.ndarray]:
    """For each seen part (`<placement>/<part>`), the flat ids, ascending, of the texels of the
    (size2, size2) atlas (row 0 at the bottom, as Blender's pixels) whose centre lies in a seen
    lightmap triangle of that part or on its edge (`bake_data.texels`, as the checks count them).
    The collapsed unseen triangles and the empty atlas are outside it."""
    out = {}
    for obs in still.values():
        for ob in obs:
            if LIGHTMAP not in ob.data.uv_layers or not seen[ob.name].any():
                continue
            me = ob.data
            me.calc_loop_triangles()
            loops = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
            me.loop_triangles.foreach_get("loops", loops)
            poly = np.empty(len(me.loop_triangles), dtype=np.int64)
            me.loop_triangles.foreach_get("polygon_index", poly)
            out[ob.name] = texels(read_uv(ob)[loops.reshape(-1, 3)[seen[ob.name][poly]]], size2,
                                  edges=True)
    return out


def left_out_parts(spec: dict, still: dict[str, list], seen: dict[str, np.ndarray]) -> dict:
    """{part: why} for each seen still part on which no pixel shows its light map: the checks'
    own rule (`bake_data.hidden_reason`), fed the materials of the part's node in the pack .glb
    the piece was imported from (`<piece>/<part>`), as glTF JSON. Their texels are left out of
    their placement's `noise` and `error` (`bake_grid.judged_texels`)."""
    packs: dict[str, dict] = {}
    out = {}
    for p in spec["placements"]:
        if p["id"] not in still:
            continue
        if p["glb"] not in packs:
            packs[p["glb"]] = gltf_node_materials(read_glb_json(Path(p["glb"])))
        nodes = packs[p["glb"]]
        for ob in still[p["id"]]:
            if not seen[ob.name].any():
                continue
            part = ob.name[len(p["id"]) + 1:]
            why = hidden_reason(nodes.get(f"{p['piece']}/{part}"))
            if why is not None:
                out[ob.name] = why
    return out


def prepare_materials(objs: list, image) -> tuple[list, list]:
    """Give every material of the bake targets an active image node holding `image`, the bake's
    target. An object with no material gets a temporary one. Returns the nodes added and the
    (object, material) pairs added, for `restore_materials`."""
    nodes, temps, done = [], [], set()
    for ob in objs:
        if not any(slot.material for slot in ob.material_slots):
            mat = bpy.data.materials.new(f"{ob.name}.bake")
            ob.data.materials.append(mat)
            temps.append((ob, mat))
        for slot in ob.material_slots:
            mat = slot.material
            if mat is None or mat.name in done:
                continue
            done.add(mat.name)
            node = mat.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = image
            mat.node_tree.nodes.active = node
            nodes.append((mat, node))
    return nodes, temps


def restore_materials(nodes: list, temps: list) -> None:
    for mat, node in nodes:
        mat.node_tree.nodes.remove(node)
    for ob, mat in temps:
        ob.data.materials.clear()
        bpy.data.materials.remove(mat)


NORMAL_INPUTS = ("Normal", "Coat Normal")  # a shader's inputs that take the surface normal


def unlink_normals(objs: list) -> list[tuple]:
    """Cut every link into a shader node's `Normal` and `Coat Normal` input, on each material of
    `objs` once, so the bake holds light on the mesh's own normal: the light map is far too
    coarse to hold a pattern's bumps. Returns `(node_tree, from_socket, to_socket)` for each cut
    link, for `relink_normals`."""
    cut, done = [], set()
    for ob in objs:
        for slot in ob.material_slots:
            mat = slot.material
            if mat is None or mat.name in done or not mat.use_nodes:
                continue
            done.add(mat.name)
            tree = mat.node_tree
            for link in list(tree.links):
                if link.to_socket.name in NORMAL_INPUTS and link.to_node.type not in (
                        "NORMAL_MAP", "BUMP"):
                    cut.append((tree, link.from_socket, link.to_socket))
                    tree.links.remove(link)
    return cut


def relink_normals(cut: list) -> None:
    """Put back the links `unlink_normals` cut."""
    for tree, source, target in cut:
        tree.links.new(source, target)


def mute_glow(still: dict[str, list]) -> list[tuple]:
    """Switch off the glow of every still material that glows by itself, so a layer holds the
    light of its own lights alone: left on, the glow would be in every layer and the page would
    add it once per layer. Prints one `GLOW` line per placement, naming its glowing parts.
    Returns `(node_tree, strength, value, source)` for each input it set to 0, `source` the socket
    that was linked into it or None, for `restore_glow`."""
    glowing = own_glow(slot.material for obs in still.values() for ob in obs
                       for slot in ob.material_slots)
    for pid, obs in still.items():
        parts = sorted(ob.name for ob in obs
                       if any(slot.material in glowing for slot in ob.material_slots))
        if parts:
            runner.report(f"GLOW {pid}: {', '.join(parts)}: the material glows by itself; the page "
                          f"shows the glow, and the bake holds no light from it")
    muted = []
    for mat, inputs in glowing.items():
        tree = mat.node_tree
        for strength in inputs:
            source = strength.links[0].from_socket if strength.is_linked else None
            if source is not None:
                tree.links.remove(strength.links[0])
            muted.append((tree, strength, strength.default_value, source))
            strength.default_value = 0.0
    return muted


def restore_glow(muted: list) -> None:
    """Put back the glow `mute_glow` switched off."""
    for tree, strength, value, source in muted:
        strength.default_value = value
        if source is not None:
            tree.links.new(source, strength)


def select_only(objs: list) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def use_device(want: str) -> str:
    """Point Cycles at `want`, "GPU" or "CPU". "GPU" enables every device of the first backend in
    `GPU_BACKENDS` that Blender finds; with none, the bake runs on the CPU. The CPU uses all its
    cores: the thread count does not change the picture (4 and 12 threads gave the same pixels).
    Returns what is used: a backend's name or "CPU"."""
    scene = bpy.context.scene
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "AUTO"
    if want != "GPU":
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in GPU_BACKENDS:
        try:
            prefs.compute_device_type = backend
        except TypeError:  # this Blender was built without the backend
            continue
        prefs.get_devices()
        if any(d.type == backend for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            return backend
    prefs.compute_device_type = "NONE"
    return "CPU"


def glow_groups(lights: list[dict]) -> dict[str, frozenset[str]]:
    """Each object name some light lists in `glow`, to the ids of those lights."""
    groups: dict[str, set[str]] = {}
    for li in lights:
        for name in li["glow"]:
            groups.setdefault(name, set()).add(li["id"])
    return {name: frozenset(ids) for name, ids in groups.items()}


def join_targets(objs: list, groups: Mapping[str, frozenset[str]]
                 ) -> tuple[dict[frozenset[str], Any], dict[str, bool]]:
    """One joined object per distinct set of light ids (an object no light names is in the
    empty set), each a new mesh object holding copies of its `objs`, in world space, with their
    evaluated meshes, materials and `LIGHTMAP` UV; the originals are hidden from render. Returns
    the joined objects by set and the originals' `hide_render`, for `drop_joined`.

    Blender's bake operator calls Cycles once per selected object, and each call syncs the whole
    scene and works over every pixel of the image, the other objects' pixels too. Baking one
    joined object makes that one call. Timed at test quality (729 objects, a 1672 px image, 32
    samples, Metal): 783 s per object, 3.3 s joined, with the same picture. Each further joined
    object costs one more call per seed, so objects join apart only where they must: Cycles light
    linking is per object, and a glow part has to be linked out of its own light alone, so it
    cannot share an object with a part that light must shadow."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    copies: dict[frozenset[str], list] = {}
    for ob in objs:
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(depsgraph),
                                             preserve_all_data_layers=True, depsgraph=depsgraph)
        me.materials.clear()  # the materials the object shows, object-linked ones included
        for slot in ob.material_slots:
            me.materials.append(slot.material)
        copy = bpy.data.objects.new(f"{ob.name}.bake", me)
        copy.matrix_world = ob.matrix_world
        bpy.context.scene.collection.objects.link(copy)
        copies.setdefault(groups.get(ob.name, frozenset()), []).append(copy)
    hidden = {ob.name: ob.hide_render for ob in objs}
    for ob in objs:
        ob.hide_render = True
    joined = {}
    for ids, group in copies.items():
        select_only(group)
        meshes = [copy.data for copy in group]
        if len(group) > 1:
            bpy.ops.object.join()
        one = bpy.context.view_layer.objects.active
        for me in meshes:  # the join keeps one; the others no longer belong to any object
            if me.users == 0:
                bpy.data.meshes.remove(me)
        one.data.uv_layers.active = one.data.uv_layers[LIGHTMAP]
        joined[ids] = one
    return joined, hidden


def drop_joined(joined: Mapping[frozenset[str], Any], hidden: dict) -> None:
    for ob in joined.values():
        me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.meshes.remove(me)
    for name, value in hidden.items():
        bpy.data.objects[name].hide_render = value


def glow_targets(light: dict, joined: Mapping[frozenset[str], Any]) -> list:
    """The objects a light shines through: each joined object whose set holds the light's id,
    and each object named in its `glow` that still renders (no camera saw it, so it was not
    joined). A name that is no object raises `ManifestError`."""
    targets = [ob for ids, ob in joined.items() if light["id"] in ids]
    for name in light["glow"]:
        ob = glow_object(light, name)
        if not ob.hide_render:
            targets.append(ob)
    return targets


def bake_once(image, seed: int, samples: int) -> np.ndarray:
    """One DIFFUSE bake of the selected objects into `image`; returns its RGB, (n, n, 3)."""
    cycles = bpy.context.scene.cycles
    cycles.seed = seed
    cycles.samples = samples
    bpy.ops.object.bake(type="DIFFUSE")
    n = image.size[0]
    buf = np.empty(n * n * 4, dtype=np.float32)
    image.pixels.foreach_get(buf)
    return buf.reshape(n, n, 4)[:, :, :3].copy()


def dilate(pic: np.ndarray, filled: np.ndarray, rings: int) -> np.ndarray:
    """`pic` (n, n, 3) with `rings` rings of margin filled round its `filled` texels: each pass,
    every empty texel with a filled one among its 8 neighbours takes the mean of those."""
    pic, filled = pic.copy(), filled.copy()
    n = pic.shape[0]
    for _ in range(rings):
        value = np.pad(pic * filled[:, :, None], ((1, 1), (1, 1), (0, 0)))
        count = np.pad(filled.astype(np.float64), 1)
        total = np.zeros_like(pic)
        many = np.zeros((n, n))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    total += value[1 + dy:1 + dy + n, 1 + dx:1 + dx + n]
                    many += count[1 + dy:1 + dy + n, 1 + dx:1 + dx + n]
        grow = ~filled & (many > 0)
        pic[grow] = total[grow] / many[grow, None]
        filled |= grow
    return pic


def bake_layers(spec: dict, still: dict[str, list], seen: dict[str, np.ndarray],
                size: int, left_out: dict | None = None) -> tuple[dict, dict]:
    """Bake every layer and write its picture; after each layer's bake, while its lights stand as
    the bake set them, render each reflection point's picture (`bake_reflect.render`) with the
    normal links put back, then cut them again. Returns the `layers` record for bake.json and
    each point's pictures, {point: {layer: file}} (empty with no `reflections` in the spec).
    `noise` is the RMS of (A - B) / 2 over a placement's seen (covered) texels, less those of the
    parts in `left_out` (they show no pixel of their light map), `error` the RMS
    over the same texels and over the 4 phases of the 2 x 2 block grid of the picture shrunk at
    that phase and grown back by 2, minus the mean of A and B (`core.bake_grid.phase_error`);
    both at the doubled size. The shrink is covered-only, so `error` measures the picture's
    resolution and not the black outside an island; it takes every phase, so it does not depend
    on where the packer put the island. The shipped picture is phase (0, 0)."""
    scene = bpy.context.scene
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    size2 = 2 * size
    objs = [ob for obs in still.values() for ob in obs if seen[ob.name].any()]
    parts = seen_texels(still, seen, size2)
    covered = np.zeros((size2, size2), dtype=bool)  # every seen texel of the atlas
    for ids in parts.values():
        covered.flat[ids] = True
    # noise and error leave out the texels of a part that shows no light map; the picture is
    # shrunk over `covered`, so its bytes do not change
    judged = judged_texels(parts, left_out or {})
    values = spec.get("light_values", {})
    half = max(1, spec["samples"] // 2)
    if 2 * half != spec["samples"]:
        runner.report(f"BAKE samples: {2 * half} baked (two bakes of {half}); the stage asked "
                      f"for {spec['samples']}")

    scene.render.engine = "CYCLES"
    device = use_device(spec["device"])
    runner.report(f"BAKE device {device}")
    scene.cycles.use_denoising = False
    scene.cycles.sample_clamp_direct = 0.0  # no clamp: a clamp would make light non-linear
    scene.cycles.sample_clamp_indirect = 0.0
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_animated_seed = False
    bake = scene.render.bake
    bake.use_selected_to_active = False
    bake.use_clear = True
    bake.margin_type = "EXTEND"
    bake.margin = BAKE_MARGIN_PX
    bake.use_pass_color = False  # light, not paint
    bake.use_pass_indirect = True

    image = bpy.data.images.new("bake", size2, size2, float_buffer=True, alpha=False)
    image.colorspace_settings.name = "Non-Color"
    nodes, temps = prepare_materials(objs, image)
    cutting = "normals" not in spec.get("skip", [])
    cut = unlink_normals(objs) if cutting else []
    muted = mute_glow(still)
    points = spec.get("reflections", [])
    pictures: dict[str, dict[str, str]] = {p["id"]: {} for p in points}
    try:
        joined, hidden = join_targets(objs, glow_groups(spec["lights"]))
        select_only(list(joined.values()))
        record = {}
        for i, layer in enumerate(spec["layers"]):
            # the direct pass: every layer of a `full` stage, and an `indirect` stage's `full_layers`
            bake.use_pass_direct = spec["mode"] == "full" or layer in spec["full_layers"]
            lights = [li for li in spec["lights"] if li["layer"] == layer]
            made = {li["id"]: make_light(li, values) for li in lights if li["kind"] != "hemisphere"}
            linked = []
            for li in lights:
                if li["id"] in made:
                    linked += link_glow(made[li["id"]], glow_targets(li, joined))
            set_world({li["sky_ground"] for li in lights if li["kind"] == "hemisphere"})
            kind = {li["id"]: li["kind"] for li in lights}
            used = {lid: {"kind": kind[lid], "color": [round(float(c), 6) for c in ob.data.color],
                          "strength": float(ob.data.energy)} for lid, ob in made.items()}
            bg = scene.world.node_tree.nodes["Background"]
            for li in lights:
                if li["kind"] == "hemisphere":  # the world, at full value in its own half
                    used[li["id"]] = {
                        "kind": li["kind"],
                        "color": [round(float(c), 6) for c in bg.inputs["Color"].default_value[:3]],
                        "strength": float(bg.inputs["Strength"].default_value),
                        "half": li["sky_ground"]}
            seeds = [spec["seed"] + 2 * i, spec["seed"] + 2 * i + 1]
            a = bake_once(image, seeds[0], half)
            b = bake_once(image, seeds[1], half)
            mean = (a + b) / 2
            small, filled = shrink_covered(mean, covered)
            shipped = dilate(small, filled, DILATE_PX).astype(np.float16).astype(np.float32)
            # the 4 grid phases' RMS over each placement's judged texels (core/bake_grid.py)
            noise, error = layer_record(a, b, covered, judged)
            picture = layer_file(layer)
            nbytes = write_exr(out / picture, shipped)
            runner.report(f"PICTURE {picture} {nbytes} bytes ({size} px square)")
            record[layer] = {"lights": [li["id"] for li in lights], "picture": picture,
                             "seed": seeds[0], "noise": noise, "error": error,
                             "baked_lights": used}
            for point in points:  # the picture shows the pattern's bumps: links back, then cut
                relink_normals(cut)
                cut = []
                try:
                    shot = render(point, layer, list(made.values()), out)
                finally:
                    if cutting:
                        cut = unlink_normals(objs)
                pictures[point["id"]][layer] = shot["file"]
                h = point["size"] // 2
                runner.report(f"REFLECT {point['id']} {layer}: mean radiance {shot['mean']:.6g}, "
                              f"{point['size']}x{h}, {shot['bytes']} bytes")
            for ob in made.values():
                data = ob.data
                bpy.data.objects.remove(ob)
                bpy.data.lights.remove(data)
            for collection in linked:
                bpy.data.collections.remove(collection)
            bpy.data.worlds.remove(scene.world)
            scene.world = None
        drop_joined(joined, hidden)
    finally:
        relink_normals(cut)
        restore_glow(muted)
    restore_materials(nodes, temps)
    bpy.data.images.remove(image)
    return record, pictures


# --- export ---------------------------------------------------------------------------------


def ship_file_normals(ob) -> None:
    """Make the normals `smooth_corners` compared (`FILE_NORMAL`) the mesh's own, so the exported
    .glb carries the numbers the unwrap decided on and the seam-jump check reads the same ones.
    A `custom_normal` attribute of plain vectors, one per corner, is a free normal in Blender: it
    reads back as stored, with no encoding, and the exporter then rounds and normalises it as
    `smooth_corners` does. Only for the export: joining objects does not turn free normals with
    them, and the bake joins its targets (`join_targets`). A mesh that keeps no file normals is
    left as it is."""
    me = ob.data
    if FILE_NORMAL not in me.attributes:
        return
    kept = np.empty(len(me.loops) * 3, dtype=np.float32)
    me.attributes[FILE_NORMAL].data.foreach_get("vector", kept)
    if "custom_normal" in me.attributes:
        me.attributes.remove(me.attributes["custom_normal"])
    me.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", kept)
    me.update()
    held = np.empty(len(me.loops) * 3, dtype=np.float32)
    me.corner_normals.foreach_get("vector", held)
    if not np.array_equal(held, kept):
        raise RuntimeError(f"{ob.name}: Blender does not hold the pack file's normals as given, so "
                           "the baked .glb would not carry the normals the unwrap compared")


def point_placements(spec: dict, still: dict[str, list]) -> dict[str, list[str]]:
    """Each reflection point's still placements: the point `placement_reflection` names, else
    the point nearest the placement's centre (the middle of the box round its meshes in the world,
    as placed; a piece's origin is often its floor, not its middle). Empty with no points."""
    points = spec.get("reflections", [])
    out: dict[str, list[str]] = {p["id"]: [] for p in points}
    if not points:
        return out
    chosen = spec.get("placement_reflection", {})
    for pid, obs in still.items():
        if pid in chosen:
            out[chosen[pid]].append(pid)
        elif obs:
            out[nearest_point(points, centre_of(obs))].append(pid)
    return out


def refuse_buried_points(spec: dict, still: dict[str, list]) -> None:
    """Stop the bake when a reflection point lies inside a still part (`bake_reflect.inside`):
    its picture would show the part's inside faces, not the scene."""
    objs = [ob for obs in still.values() for ob in obs]
    for point in spec.get("reflections", []):
        part = inside(point["position"], objs)
        if part is not None:
            raise ManifestError(f"reflection point {point['id']!r} at {point['position']} lies "
                                f"inside still part {part!r}; move the point into open space")


def reflections_record(spec: dict, pictures: dict, placements: dict) -> dict:
    """The record's reflection keys: none when the stage has no points."""
    points = spec.get("reflections", [])
    if not points:
        return {}
    return {
        # a pixel is the radiance Cycles renders at the point, each light at strength 1 times its
        # `scale`; the mixer uses it as it is (no UNITS factor)
        "reflection_units": REFLECTION_UNITS,
        "reflections": {p["id"]: {"position": list(p["position"]), "size": p["size"],
                                  "placements": placements[p["id"]],
                                  "pictures": pictures[p["id"]]} for p in points},
    }


def export(spec: dict, size: int, channel: dict, unseen: list, layers: dict,
           reflections: dict | None = None, left_out: dict | None = None) -> None:
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    for ob in bpy.data.objects:  # hidden objects still ship; hide_render stays set
        ob.hide_set(False)
        if ob.type == "ARMATURE":
            ob.data.pose_position = "POSE"  # or the exporter writes every clip as the rest pose
        if ob.type == "MESH":
            ship_file_normals(ob)
    build.export_glb(out / f"{spec['layout']}.glb")
    (out / MANIFEST).write_text(json.dumps({
        "bake": VERSION, "layout": spec["layout"], "mode": spec["mode"],
        "full_layers": spec["full_layers"], "size": size,
        "uv_channel": channel, "unseen": unseen, "live": spec["live"],
        # the parts whose texels the layers' noise and error leave out, with why
        "left_out": dict(sorted((left_out or {}).items())),
        # a texel is its layer's irradiance at strength 1 times the light's `scale`, over pi (the
        # mixer's UNITS undoes the pi); a sun and a hemisphere take no factor
        "format": "exr-half-zip", "units": UNITS,
        "samples": 2 * max(1, spec["samples"] // 2),
        "seed": spec["seed"], "blender": bpy.app.version_string, "layers": layers,
        # the lights as placed (a piece light at its placement, a work area as its spot), so a
        # page builds its live lights from the bake: the mixer's `liveLights` reads this list
        "lights": spec["lights"],
        **(reflections or {}),
    }, indent=1))


def main() -> None:
    (arg,) = runner.script_args()
    spec = json.loads(arg)
    clear()
    objects = place(spec)
    live = set(spec["live"])
    still = {pid: obs for pid, obs in objects.items() if pid not in live}
    refuse_buried_points(spec, still)
    placements = point_placements(spec, still)
    seen, _cuts = cut_and_see(spec, still, see)
    seen = add_ring(spec, still, seen)
    size, channel = unwrap(spec, still, seen)
    refuse_overlaps(channel, seen, size)
    unseen = sorted(name for name, flags in seen.items() if not flags.any())
    left_out = left_out_parts(spec, still, seen)
    layers, pictures = bake_layers(spec, still, seen, size, left_out)
    export(spec, size, channel, unseen, layers, reflections_record(spec, pictures, placements),
           left_out)
    runner.done()


main()
