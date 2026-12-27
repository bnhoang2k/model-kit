"""The comparison's Blender half. `model_kit.compare` runs this script.

It reads one JSON argument:

    glb, cameras, lights, values, out, samples, near, far

imports the baked layout (`<scene>/bake/<layout>.glb`, the placed layout in the glTF frame),
lights it with the stage's lights at each layer's colour and strength, times each light's `scale`
(`values`: layer name -> {color, strength, glow}; a layer it lacks is white at 1 with no glow),
draws each light's glow parts (`set_glow`) and each material that glows by itself
(`hide_own_glow`) as display-only light, and renders every
camera with Cycles to `<out>/blender-<camera>.png`: black world but for the hemisphere lights,
the Standard view transform (no tone map), as the browser draws. `cameras` carry their pixel
`width` and `height`; `near` and `far` are their clip distances, in the layout's units.
The film is transparent and the PNG is RGBA: the world still lights the scene, but the camera
does not see it, so a pixel the scene does not cover has alpha 0, as in the browser's picture.
"""

import json
import math
from pathlib import Path

import bpy
from mathutils import Matrix

from model_kit.blender import runner
from model_kit.blender.stage_scene import (
    UNIT,
    WHITE,
    camera_frame,
    glow_object,
    link_glow,
    make_light,
    own_glow,
)


def import_layout(path: str) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)


def value_of(values: dict, layer: str) -> dict:
    given = values.get(layer, {})
    return {"color": tuple(given.get("color", WHITE)), "strength": given.get("strength", UNIT),
            "glow": given.get("glow", 0.0)}


def glow_colours(lights: list, values: dict) -> dict:
    """Glow part name -> the light that reaches it, linear RGB: the sum, over each layer whose
    light lists the part in its `glow`, of that layer's `color` times its `glow`. `set_glow`
    multiplies it by the part's own base colour."""
    layers: dict = {}
    for light in lights:
        for name in light["glow"]:
            layers.setdefault(name, set()).add(light["layer"])
    shown = {}
    for name, names in layers.items():
        total = [0.0, 0.0, 0.0]
        for layer in names:
            v = value_of(values, layer)
            for i in range(3):
                total[i] += v["color"][i] * v["glow"]
        shown[name] = total
    return shown


def shown_only(mat):
    """The strength of a glow that is seen and lights nothing, as a socket of `mat`'s nodes: 1 on
    a ray that comes from the camera, straight or through glass, and 0 once it has met a surface
    that scatters or mirrors it. The material is no longer sampled as a light either: such a sample
    would find 0, so leaving it out saves time and changes no picture. The browser draws
    `emissive` so: glass shows what stands behind it, its glow too."""
    mat.cycles.emission_sampling = "NONE"
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    path = nodes.new("ShaderNodeLightPath")
    met, none = nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeMath")
    met.operation, none.operation = "ADD", "LESS_THAN"
    links.new(path.outputs["Diffuse Depth"], met.inputs[0])
    links.new(path.outputs["Glossy Depth"], met.inputs[1])
    links.new(met.outputs["Value"], none.inputs[0])
    none.inputs[1].default_value = 0.5  # a count: 0 or at least 1
    return none.outputs["Value"]


def set_glow(lights: list, values: dict) -> None:
    """Draw each glow part (a light's `glow` object) as display-only light: its own copy of its
    materials, with Emission Color the light that reaches it (`glow_colours`) times its own Base
    Color (light that comes through a cloth takes the cloth's colour; a linked Base Color, such
    as a picture, is multiplied in a node), and Emission Strength `shown_only`, so the camera sees
    the glow and no ray of light takes it from the part. The browser's `glowParts`
    draws the same product. The look's glow takes the place of a glow the material has itself, and a
    part whose glow is black and whose material has none is left as it is."""
    owner = {name: light for light in lights for name in light["glow"]}
    for name, colour in glow_colours(lights, values).items():
        ob = glow_object(owner[name], name)
        if not any(colour) and not own_glow(slot.material for slot in ob.material_slots):
            continue
        for slot in ob.material_slots:
            own = slot.material.copy()
            slot.link = "OBJECT"  # the mesh may be shared; the copy belongs to this object
            slot.material = own
            nodes, links = own.node_tree.nodes, own.node_tree.links
            bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
            base = bsdf.inputs["Base Color"]
            for link in bsdf.inputs["Emission Color"].links:
                links.remove(link)
            if base.is_linked:
                times = nodes.new("ShaderNodeVectorMath")
                times.operation = "MULTIPLY"
                links.new(base.links[0].from_socket, times.inputs[0])
                times.inputs[1].default_value = colour
                links.new(times.outputs["Vector"], bsdf.inputs["Emission Color"])
            else:
                own_base = base.default_value
                bsdf.inputs["Emission Color"].default_value = (
                    *(c * own_base[i] for i, c in enumerate(colour)), 1.0)
            links.new(shown_only(own), bsdf.inputs["Emission Strength"])


def hide_own_glow() -> None:
    """Let a material that glows by itself (the .glb's emission) show its glow to the camera and
    light nothing: its Emission Strength is multiplied by `shown_only`."""
    for mat, inputs in own_glow(bpy.data.materials).items():
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        shown = shown_only(mat)
        for strength in inputs:
            times = nodes.new("ShaderNodeMath")
            times.operation = "MULTIPLY"
            links.new(shown, times.inputs[0])
            if strength.is_linked:
                links.new(strength.links[0].from_socket, times.inputs[1])
            else:
                times.inputs[1].default_value = strength.default_value
            links.new(times.outputs["Value"], strength)


def set_world(lights: list, values: dict) -> None:
    """The world: the sky hemisphere lights' sum above the horizon, the ground ones' below."""
    total = {"sky": [0.0, 0.0, 0.0], "ground": [0.0, 0.0, 0.0]}
    for light in lights:
        if light["kind"] == "hemisphere":
            v = value_of(values, light["layer"])
            for i in range(3):
                total[light["sky_ground"]][i] += v["color"][i] * v["strength"]
    world = bpy.data.worlds.new("compare")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    bg = nodes["Background"]
    coord = nodes.new("ShaderNodeTexCoord")
    split = nodes.new("ShaderNodeSeparateXYZ")
    step = nodes.new("ShaderNodeMath")
    step.operation = "GREATER_THAN"
    step.inputs[1].default_value = 0.0
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs[6].default_value = (*total["ground"], 1.0)
    mix.inputs[7].default_value = (*total["sky"], 1.0)
    links.new(coord.outputs["Generated"], split.inputs["Vector"])
    links.new(split.outputs["Z"], step.inputs[0])
    links.new(step.outputs["Value"], mix.inputs[0])
    links.new(mix.outputs[2], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0


def make_camera(cam: dict, near: float, far: float):
    origin, forward, right, up, _half = camera_frame(cam)
    data = bpy.data.cameras.new(cam["id"])
    data.sensor_fit = "VERTICAL"
    data.sensor_height = 24.0
    data.lens = 12.0 / math.tan(math.radians(cam["fov_deg"]) / 2)
    data.clip_start, data.clip_end = near, far
    ob = bpy.data.objects.new(cam["id"], data)
    bpy.context.scene.collection.objects.link(ob)
    basis = Matrix(((right.x, up.x, -forward.x), (right.y, up.y, -forward.y),
                    (right.z, up.z, -forward.z)))
    ob.matrix_world = Matrix.Translation(origin) @ basis.to_4x4()
    return ob


def main() -> None:
    (arg,) = runner.script_args()
    spec = json.loads(arg)
    import_layout(spec["glb"])
    scene = bpy.context.scene
    values = spec["values"]
    given = {li["id"]: value_of(values, li["layer"]) for li in spec["lights"]}
    for light in spec["lights"]:
        if light["kind"] != "hemisphere":
            ob = make_light(light, given)
            link_glow(ob, [glow_object(light, name) for name in light["glow"]])
    set_world(spec["lights"], values)
    hide_own_glow()
    set_glow(spec["lights"], values)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = spec["samples"]
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.display_settings.display_device = "sRGB"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = True
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    for cam in spec["cameras"]:
        scene.camera = make_camera(cam, spec["near"], spec["far"])
        scene.render.resolution_x, scene.render.resolution_y = cam["width"], cam["height"]
        scene.render.resolution_percentage = 100
        scene.render.filepath = str(out / f"blender-{cam['id']}.png")
        bpy.ops.render.render(write_still=True)
        print(f"RENDER blender-{cam['id']}.png", flush=True)
    runner.done()


main()
