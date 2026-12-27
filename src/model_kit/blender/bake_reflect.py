"""The bake's reflection pictures: one all-round picture of the lit scene per reflection point and
light layer, which a shiny surface in the browser mirrors.

`bake_render.py` imports this module (it imports nothing from `bake_render`, which runs `main`
when imported) and uses three functions:

    inside        before the unwrap, `main` refuses a point that lies inside a still part: from
                  there the picture would show the part's inside faces, not the room.
    nearest_point a still placement that `placement_reflection` does not name mirrors the point
                  nearest its centre.
    render        in `bake_layers`, after each layer's light bake, while that layer's lights are
                  exactly as the light bake set them, one picture per point.

A picture is equirectangular, `size` wide and `size // 2` high, and holds scene-linear radiance,
as Cycles renders it: no view transform (an EXR keeps the render's linear values), no clamp (the
bake sets none) and no denoiser. The middle column looks along the layout's +x, a column further
right turns toward +z, and the top row looks up (+y): the layout of three.js's equirectangular
map, so a page reads the picture as it is.
"""

from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from model_kit.blender.picture_files import write_exr
from model_kit.blender.stage_scene import to_blender
from model_kit.core import geom
from model_kit.core.bake_data import placement_of
from model_kit.core.bake_record import reflection_file
from model_kit.core.exr import read_exr
from model_kit.core.tolerances import WELD_OF_PIECE_SIZE


def to_layout(v) -> tuple[float, float, float]:
    """A Blender point in the layout's axes (glTF: y up, z front): the inverse of `to_blender`."""
    return (float(v[0]), float(v[2]), -float(v[1]))


def world_triangles(ob) -> np.ndarray:
    """The triangles of a mesh object, (n, 3, 3), in the world, in the layout's axes."""
    me = ob.data
    me.calc_loop_triangles()
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", tri)
    m = np.array(ob.matrix_world)
    world = co @ m[:3, :3].T + m[:3, 3]
    layout = np.stack([world[:, 0], world[:, 2], -world[:, 1]], axis=1)
    return layout[tri.reshape(-1, 3)]


def inside(point, objs: list) -> str | None:
    """The name of the first object of `objs` (mesh objects) that `point` (the layout's units and
    axes) lies in, or None.

    The kit's own test, as the bearing check uses it: an object counts only when it is closed
    (`geom.is_closed`: every edge shared by exactly two triangles, corners matched by exact
    coordinates, so a mesh whose vertices the importer split at its seams still closes), once
    copies of a corner that lie a rounding apart are joined, as the scene joins them
    (`geom.seams_joined`; within the weld's share of the size of its whole placement). An object
    that is not closed (a ceiling plane, a sheet, an open shade) has no inside and never stops
    the bake. A closed object holds the point when `geom.inside` says so: an odd crossing count
    on at least 2 of 3 fixed off-axis rays. A ray that grazes an edge or a vertex can miscount
    (its edge test takes rounding slack, so a crossing there may count twice); the vote of 3
    rays outweighs one such ray, and a wrong answer needs two rays to graze at once."""
    origin = np.array([point], dtype=float)
    placed: dict[str, list] = {}
    for ob in objs:
        placed.setdefault(placement_of(ob.name), []).append((ob, world_triangles(ob)))
    for held in placed.values():
        weld = WELD_OF_PIECE_SIZE * _size([tris for _, tris in held])
        for ob, tris in held:
            whole = geom.seams_joined(tris, weld)
            if geom.is_closed(whole) and geom.inside(whole, origin)[0]:
                return ob.name
    return None


def _size(parts: list[np.ndarray]) -> float:
    """The diagonal of the box round the corners of `parts`."""
    corners = np.concatenate([t.reshape(-1, 3) for t in parts])
    return float(np.linalg.norm(np.ptp(corners, axis=0))) if len(corners) else 0.0


def centre_of(objs: list) -> tuple[float, float, float]:
    """The middle of the box round `objs`' world bounds, in the layout's axes."""
    corners = np.array([ob.matrix_world @ Vector(c) for ob in objs for c in ob.bound_box])
    return to_layout((corners.min(axis=0) + corners.max(axis=0)) / 2)


def nearest_point(points: list[dict], centre) -> str:
    """The id of the point of `points` (each with `id` and `position`) nearest `centre`, both in
    the layout's units and axes. On a tie, the point listed first (the stage file's order)."""
    best, best_d = None, math.inf
    for p in points:
        d = sum((a - b) ** 2 for a, b in zip(p["position"], centre, strict=True))
        if d < best_d:
            best, best_d = p["id"], d
    if best is None:
        raise ValueError("nearest_point needs at least one point")
    return best


def panorama_camera(point: dict):
    """An equirectangular camera at the point, its middle column along the layout's +x (Blender
    +x) and its up along +y (Blender +z). A Blender camera looks down its own -z with its own +y
    up: a quarter turn about x stands it up, a quarter turn back about z swings it to +x."""
    data = bpy.data.cameras.new(f"reflect.{point['id']}")
    data.type = "PANO"
    data.panorama_type = "EQUIRECTANGULAR"
    rna = bpy.types.Camera.bl_rna.properties
    # the nearest and farthest Blender allows: the picture sees everything round the point
    data.clip_start = rna["clip_start"].hard_min
    data.clip_end = rna["clip_end"].hard_max
    ob = bpy.data.objects.new(data.name, data)
    bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = (Matrix.Translation(to_blender(point["position"]))
                       @ Matrix.Rotation(-math.pi / 2, 4, "Z")
                       @ Matrix.Rotation(math.pi / 2, 4, "X"))
    return ob


def render(point: dict, layer: str, lights: list, out: Path) -> dict:
    """Render one picture of the scene as it stands, from `point` (`id`, `position`, `size`,
    `samples`), and write it as `<out>/reflect-<point>-<layer>.exr`: `size` wide, `size // 2`
    high, half-float, ZIP, RGB, linear. Each light of `lights` (Blender light objects) is made
    visible to the camera for the render (Blender hides an area light from the camera by default)
    and put back after. The render runs with no denoiser, no clamp and no adaptive sampling,
    whatever the caller set; those, the camera, the render size, samples, output path and file
    settings are put back too, so the next layer's light bake finds the scene as it left it. Returns `{"file",
    "mean", "bytes"}`: the file's name, the mean over its pixels and channels, and its size."""
    scene = bpy.context.scene
    render_ = scene.render
    settings = render_.image_settings
    kept = {
        "camera": scene.camera, "x": render_.resolution_x, "y": render_.resolution_y,
        "percentage": render_.resolution_percentage, "filepath": render_.filepath,
        "transparent": render_.film_transparent, "samples": scene.cycles.samples,
        "format": settings.file_format, "depth": settings.color_depth,
        "codec": settings.exr_codec, "mode": settings.color_mode,
    }
    # linear, as the light bake: no denoiser, no clamp (0 is off), every pixel takes every sample
    exact = {"use_denoising": False, "sample_clamp_direct": 0.0, "sample_clamp_indirect": 0.0,
             "use_adaptive_sampling": False}
    cycles_kept = {key: getattr(scene.cycles, key) for key in exact}
    seen = {ob.name: ob.visible_camera for ob in lights}
    name = reflection_file(point["id"], layer)
    path = Path(out) / name
    cam = panorama_camera(point)
    try:
        for ob in lights:
            ob.visible_camera = True
        scene.camera = cam
        render_.resolution_x, render_.resolution_y = point["size"], point["size"] // 2
        render_.resolution_percentage = 100
        render_.film_transparent = False
        scene.cycles.samples = point["samples"]
        for key, value in exact.items():
            setattr(scene.cycles, key, value)
        settings.file_format = "OPEN_EXR"
        settings.color_depth = "16"
        settings.exr_codec = "ZIP"
        settings.color_mode = "RGB"
        render_.filepath = str(path)
        bpy.ops.render.render(write_still=True)
    finally:
        for ob in lights:
            ob.visible_camera = seen[ob.name]
        scene.camera = kept["camera"]
        render_.resolution_x, render_.resolution_y = kept["x"], kept["y"]
        render_.resolution_percentage = kept["percentage"]
        render_.filepath = kept["filepath"]
        render_.film_transparent = kept["transparent"]
        scene.cycles.samples = kept["samples"]
        settings.file_format = kept["format"]
        settings.color_depth = kept["depth"]
        settings.exr_codec = kept["codec"]
        settings.color_mode = kept["mode"]
        for key, value in cycles_kept.items():
            setattr(scene.cycles, key, value)
        data = cam.data
        bpy.data.objects.remove(cam)
        bpy.data.cameras.remove(data)
    pixels = read_exr(path)
    write_exr(path, pixels[::-1])  # the same pixels, without the stamps Blender's render writes
    return {"file": name, "mean": float(pixels.mean()), "bytes": path.stat().st_size}
