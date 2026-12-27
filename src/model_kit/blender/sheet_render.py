"""Render the cells of a sheet in Blender (Workbench). `model_kit.sheet` runs this script.

It reads one JSON argument:

    rows         [{glb, root, metres_per_unit, height_m, low_m, bounds_m, posts, targets}], one per
                 piece: bounds_m is X0, X1, Z0, Z1 in metres (glTF); posts and targets hold
                 one glTF (x, z) in metres per view, planned by `model_kit.sheet`. The post
                 stands beside the piece as each view's camera sees it, so it moves per view.
    views        [[name, turn_deg, tilt_deg]]    turn is a compass bearing (0 looks from the
                                                 glTF front, +Z); tilt is the elevation
    width        the span every cell shares, in metres, across the cell's width
    centre_height  the height in metres every cell centres on, so the ground lines agree
    post_m       the height of the scale post in metres
    cell         [width_px, height_px]
    (a row's `cards` true draws that row with EEVEE; see below)
    out_dir      the folder for the cells, written as r<row>_v<view>.png

Each row gets a fresh empty scene: the glb is imported, everything outside the named root is
deleted, the root is scaled to metres, and a post of `post_m` stands at each view's planned spot. The mesh
is checked against the pack's measured bounds. The look is STUDIO light, material
colour and an object outline.

A card piece (`cards: true` in its row) has leaves that are an image with a clear background, and
Workbench cannot cut an image by its alpha. Its row renders with EEVEE instead: the paper-coloured
world is the only light (even, no shadows) and the .glb's alpha mask clips each card. It has no
outline: Freestyle would draw each card's whole rectangle, not its leaf. Every other row stays
Workbench.
"""

import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from model_kit.blender import runner
from model_kit.core.errors import ManifestError
from model_kit.sheet import POST_FOOT_RADIUS, eevee_engine

POST_COLOUR = (0.35, 0.37, 0.42, 1.0)
POST_RADIUS = 0.04
CAMERA_DISTANCE = 40.0


def _linear(srgb) -> np.ndarray:
    """sRGB 0..1 to linear: world colour is linear, and the view transform is Standard."""
    srgb = np.asarray(srgb, dtype=float)
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


PAPER = tuple(_linear(np.array((246, 245, 241)) / 255).tolist())  # the montage's paper colour


def clear() -> None:
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)


def meshes_under(root):
    return [ob for ob in [root, *root.children_recursive] if ob.type == "MESH"]


def corners(obs):
    for ob in obs:
        for c in ob.bound_box:
            yield ob.matrix_world @ Vector(c)


def _shown(mat, socket, obs) -> np.ndarray:
    """The linear colour a base colour input shows, as the glTF importer builds it: a plain value, a
    picture (its mean over the pixels), the colours painted on the corners of the meshes in `obs`
    that wear it (their mean), or a product of those (a picture times the material's colour). Any other link raises, for the sheet cannot say what it shows."""
    if not socket.is_linked:
        return np.array(socket.default_value[:3])
    link = socket.links[0]
    node = link.from_node
    if node.type == "TEX_IMAGE" and link.from_socket == node.outputs["Color"] and node.image:
        return _mean_colour(node.image)
    if node.type == "VERTEX_COLOR" and link.from_socket == node.outputs["Color"]:
        return _mean_painted(mat, node.layer_name, obs)
    if node.type == "MIX" and node.data_type == "RGBA" and node.blend_type == "MULTIPLY":
        a, b = (i for i in node.inputs if i.enabled and i.type == "RGBA")
        (factor,) = (i for i in node.inputs if i.enabled and i.type == "VALUE")
        if not factor.is_linked and factor.default_value == 1.0:
            return _shown(mat, a, obs) * _shown(mat, b, obs)
    raise ManifestError(f"material {mat.name!r}: its base colour comes from the node {node.name!r} "
                        f"({node.type}), and the sheet reads a colour, a picture, painted corners or "
                        "a product of them")


def _mean_painted(mat, layer: str, obs) -> np.ndarray:
    """The mean linear colour painted in `layer` (empty: the mesh's own render layer) on the
    faces of `mat`, each face's own mean weighed by its area in the world."""
    found, areas = [], []
    for ob in obs:
        slots = [i for i, slot in enumerate(ob.material_slots) if slot.material == mat]
        held = ob.data.color_attributes
        paint = held.get(layer) if layer else (held[held.render_color_index] if len(held) else None)
        if not slots or paint is None:
            continue
        for poly in ob.data.polygons:
            if poly.material_index in slots:
                at = poly.loop_indices if paint.domain == "CORNER" else poly.vertices
                found.append(np.mean([tuple(paint.data[i].color)[:3] for i in at], axis=0))
                areas.append(_world_area(ob, poly))
    if not found:
        raise ManifestError(f"material {mat.name!r}: its base colour reads the painted colours "
                            f"{layer!r}, and no mesh that wears it has them")
    if not sum(areas) > 0.0:
        return np.mean(found, axis=0)  # faces of no area: nothing of them shows
    return np.average(found, axis=0, weights=areas)


def _world_area(ob, poly) -> float:
    corners = np.array([tuple(ob.matrix_world @ ob.data.vertices[i].co) for i in poly.vertices])
    fan = np.cross(corners[1:-1] - corners[0], corners[2:] - corners[0])
    return float(np.linalg.norm(fan.sum(axis=0))) / 2.0


def _mean_colour(image) -> np.ndarray:
    pixels = np.empty(len(image.pixels), dtype=np.float32)
    image.pixels.foreach_get(pixels)
    colour = pixels.reshape(-1, image.channels)[:, :3]
    if image.colorspace_settings.name == "sRGB" and not image.is_float:  # a byte picture's own values
        colour = _linear(colour)
    return colour.mean(axis=0, dtype=float)


def paint_viewport_colours(obs) -> None:
    """Workbench's material colour is the material's viewport colour. The glTF importer leaves
    it grey, so copy each material's base colour there: of a picture or painted corners, the mean
    colour."""
    for mat in {slot.material for ob in obs for slot in ob.material_slots if slot.material}:
        if mat.node_tree is None:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            mat.diffuse_color = (*_shown(mat, bsdf.inputs["Base Color"], obs), 1.0)


def add_post(name: str, x: float, y: float, height: float):
    mat = bpy.data.materials.get("sheet_post") or bpy.data.materials.new("sheet_post")
    mat.diffuse_color = POST_COLOUR
    parts = []
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=POST_RADIUS, depth=height,
                                        location=(x, y, height / 2))
    parts.append(bpy.context.object)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=POST_FOOT_RADIUS, depth=0.02,
                                        location=(x, y, 0.01))
    parts.append(bpy.context.object)
    for ob in parts:
        ob.data.materials.append(mat)
        ob.name = f"{name}_{ob.name}"
    return parts


def matte_for_eevee() -> None:
    """EEVEE shades a material from its node tree: make every material matte, and give the post
    (which has only a viewport colour) a node tree of its own."""
    for mat in bpy.data.materials:
        if mat.node_tree is None:
            mat.use_nodes = True
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        if mat.name == "sheet_post":
            bsdf.inputs["Base Color"].default_value = POST_COLOUR
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 1.0
        bsdf.inputs["Specular IOR Level"].default_value = 0.0


def setup_eevee(scene) -> None:
    """Flat even light for a card row: the paper-coloured world lights every face alike."""
    scene.render.engine = eevee_engine(scene.render.bl_rna.properties["engine"].enum_items.keys())
    world = scene.world
    world.use_nodes = True
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs["Color"].default_value = (*PAPER, 1.0)  # the sky, so it is also the light
    background.inputs["Strength"].default_value = 1.0
    for name, value in (("taa_render_samples", 16), ("use_raytracing", False)):
        if hasattr(scene.eevee, name):  # not every Blender version has every EEVEE setting
            setattr(scene.eevee, name, value)
    scene.render.use_freestyle = False  # it would outline each card's whole rectangle


def setup_render(size, eevee: bool = False) -> tuple:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.use_freestyle = False
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "MATERIAL"
    shading.show_object_outline = True
    shading.object_outline_color = (0.02, 0.02, 0.03)
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.dither_intensity = 0.0
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    world.color = PAPER
    scene.world = world
    if eevee:
        setup_eevee(scene)
    cam_data = bpy.data.cameras.new("SheetCam")
    cam_data.type = "ORTHO"
    cam_data.clip_end = 200
    cam = bpy.data.objects.new("SheetCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return scene, cam


def look(cam, target: Vector, turn: float, tilt: float, width: float) -> None:
    a, e = math.radians(turn), math.radians(tilt)
    # glTF (x, y up, z front) is Blender (x, -z, y).
    direction = Vector((math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)))
    cam.data.ortho_scale = width  # Blender's ortho scale spans the cell's longer side
    cam.location = target + direction * CAMERA_DISTANCE
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()


def check_against_pack(row: dict, lo: Vector, hi: Vector) -> None:
    """The planned camera and post come from the pack's measured bounds. If the imported mesh
    disagrees, the units are mixed up or the glb is not the pack's, so stop."""
    x0, x1, z0, z1 = row["bounds_m"]
    want = (x0, x1, -z1, -z0, row["height_m"], row["low_m"])
    got = (lo.x, hi.x, lo.y, hi.y, hi.z, min(0.0, lo.z))
    tol = max(0.01, 0.01 * row["height_m"])
    if any(abs(g - w) > tol for g, w in zip(got, want, strict=True)):
        raise ManifestError(
            f"{row['glb']}: the {row['root']!r} mesh spans x {got[0]:.3f}..{got[1]:.3f}, y "
            f"{got[2]:.3f}..{got[3]:.3f}, z {got[5]:.3f}..{got[4]:.3f} (Blender axes, metres), "
            f"but its pack measured x {want[0]:.3f}..{want[1]:.3f}, y {want[2]:.3f}.."
            f"{want[3]:.3f}, z {want[5]:.3f}..{want[4]:.3f}")


def render_row(index: int, row: dict, spec: dict) -> None:
    clear()
    bpy.ops.import_scene.gltf(filepath=row["glb"])
    root = bpy.data.objects.get(row["root"])
    if root is None:
        raise ManifestError(f"{row['glb']}: no node named {row['root']!r} to render")
    if root.parent is not None:
        raise ManifestError(
            f"{row['glb']}: {row['root']!r} sits under {root.parent.name!r}; a piece must be a "
            "top-level node, or its parent's scale would be dropped")
    keep = {root, *root.children_recursive}
    for ob in list(bpy.data.objects):
        if ob not in keep:
            bpy.data.objects.remove(ob, do_unlink=True)
    root.location = (0.0, 0.0, 0.0)  # a placed pack stands where its stage put it
    root.scale = tuple(s * row["metres_per_unit"] for s in root.scale)
    bpy.context.view_layer.update()
    if not meshes_under(root):
        raise ManifestError(f"{row['glb']}: {row['root']!r} holds no mesh")
    if not row.get("cards"):  # EEVEE draws a card row from its node trees
        paint_viewport_colours(meshes_under(root))

    pts = list(corners(meshes_under(root)))
    check_against_pack(row, Vector((min(p.x for p in pts), min(p.y for p in pts),
                                    min(p.z for p in pts))),
                       Vector((max(p.x for p in pts), max(p.y for p in pts),
                               max(p.z for p in pts))))
    if not len(row["posts"]) == len(row["targets"]) == len(spec["views"]):
        raise ManifestError(
            f"{row['glb']}: {len(row['posts'])} posts and {len(row['targets'])} targets for "
            f"{len(spec['views'])} views")

    scene, cam = setup_render(tuple(spec["cell"]), eevee=bool(row.get("cards")))
    for j, (name, turn, tilt) in enumerate(spec["views"]):
        post_x, post_z = row["posts"][j]
        post = add_post(f"Post{index}_{j}", post_x, -post_z, spec["post_m"])
        if row.get("cards"):
            matte_for_eevee()
        tx, tz = row["targets"][j]
        look(cam, Vector((tx, -tz, spec["centre_height"])), turn, tilt, spec["width"])
        scene.render.filepath = str(Path(spec["out_dir"]) / f"r{index}_v{j}.png")
        bpy.ops.render.render(write_still=True)
        for ob in post:
            bpy.data.objects.remove(ob, do_unlink=True)
        print(f"CELL row {index} view {name} {scene.render.filepath}", flush=True)


def main() -> None:
    (arg,) = runner.script_args()
    spec = json.loads(arg)
    Path(spec["out_dir"]).mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(spec["rows"]):
        render_row(i, row, spec)
    runner.done()


main()
