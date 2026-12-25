"""Patterns: a named generator that the build bakes once to three pictures, inside Blender.

`bake_pattern(name, pattern)` runs the pattern's generator on a scratch plane of `tile_m` metres
and bakes `base` (colour), `roughness` and `normal` at `round(tile_m * px_per_m)` pixels. The
generator reads the tile as UV 0 to 1 and every length it uses is in real metres, so a surface
that maps UV set 0 in metres through a Mapping scale of `1 / tile_m` shows the tile at its stated
size. Each picture is saved as an 8-bit RGB PNG and the file's bytes are packed into the image:
the exporter writes a packed picture's bytes as they are, and `core.png.read_png` reads only
8-bit RGB or RGBA. A picture with no pattern in it is refused (`core.pictures.blank`). The `Pattern`
record checks its own name, size and params when it is built; this module only draws.

The first generator is wood grain. A tile of `tile_m[1] / plank_m` planks lies along U; the grain
is 4D noise sampled on two circles (one for U, one for V), so the tile wraps on both sides. Its
height is in metres, so the Bump node's Distance is one.

The second is a plain weave: threads one `thread_m` apart run along U and along V, each passing
over and under the next. Each thread's shade and thickness wander along it, as a linen's do, on the
same wrapped noise.

The third is a brushed pile, a velvet's: no thread shows, but a hand has left the nap leaning one
way here and another there, so soft patches read lighter and darker, over a fine nap.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import bpy
import numpy as np

from model_kit.core.errors import ManifestError
from model_kit.core.manifest.records import NAP_M, Pattern
from model_kit.core.pictures import blank, picture_stats
from model_kit.core.png import read_png

ROLES = ("base", "roughness", "normal")
SAMPLES = 4  # Cycles samples per baked pixel: emission and normals have no light to average

# The wood generator's look, in real metres unless a name says otherwise. Not a check's limit.
GRAIN_LENGTH_M = 0.25  # how far a grain line runs before the noise changes
GRAIN_SPACING_M = 0.003  # the distance between grain lines across the grain
GRAIN_DETAIL = 2.0  # noise octaves beyond the first
NOISE_LOW = 0.35  # the noise value that maps to the light wood
NOISE_HIGH = 0.65  # the noise value that maps to the dark wood
PLANK_SLICE = 17.0  # how far each plank's noise slice lies from the next one's
PLANK_TONE_SPREAD = 0.3  # how much a whole plank's tone moves, in share of the light-dark range
GRAIN_RELIEF_M = 0.0001  # the height of a grain line above its valley
SEAM_DEPTH_M = 0.0005  # the depth of the groove between two planks
SEAM_WIDTH_M = 0.001  # how far the groove reaches into each plank
ROUGH_LINE = 0.4  # roughness on a dark grain line
ROUGH_PORE = 0.65  # roughness between the lines
ROUGH_SEAM = 0.9  # roughness at the bottom of the groove between planks, which no sanding reached
# The weave generator's look, in real metres unless a name says otherwise. Not a check's limit.
SLUB_LENGTH_M = 0.012  # how far a thread runs before its shade and thickness change
SLUB_TONE = 0.9  # how far a thread's shade wanders, in share of the light-dark range
SLUB_WIDTH = 0.25  # how far a thread's half width wanders, in share of itself
THREAD_FILL = 0.92  # a mean thread's width, in share of the distance between two threads
THREAD_RELIEF = 0.15  # the height of a thread's crown, in share of the distance between threads
UNDER_SHADE = 0.5  # how far a thread darkens where it dives under the next, in share of the range
ROUGH_THREAD = 0.85  # roughness on a thread's crown
ROUGH_GAP = 1.0  # roughness in the gap between threads

# The pile generator's look, in real metres unless a name says otherwise. Not a check's limit.
NAP_SHARE = 0.7  # the nap's part of the light-dark range; the patches take the rest
NAP_RELIEF_M = 0.0001  # the height of a clump above its valley
PATCH_DETAIL = 2.0  # noise octaves beyond the first, so a patch has no round outline
ROUGH_PILE = 0.85  # roughness where the nap leans toward the eye
ROUGH_PILE_DARK = 1.0  # roughness where it leans away

WOOD_BUMP_DISTANCE = 1.0  # the generator's height is in metres, so one metre of height is one


class _Nodes:
    """A node tree under construction: `value(socket_or_number)` helpers keep a generator short."""

    def __init__(self, tree):
        self.tree = tree

    def node(self, kind: str, **props):
        node = self.tree.nodes.new(kind)
        for key, value in props.items():
            setattr(node, key, value)
        return node

    def put(self, socket, value) -> None:
        """Link an output socket to `socket`, or set a plain number or colour on it."""
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, op: str, a, b=None, c=None):
        node = self.node("ShaderNodeMath", operation=op)
        for socket, value in zip(node.inputs, (a, b, c), strict=False):
            if value is not None:
                self.put(socket, value)
        return node.outputs[0]

    def mix(self, factor, a, b):
        """A colour Mix node (blend `MIX`) as `a` to `b` by `factor`; returns its colour output."""
        node = self.node("ShaderNodeMix", data_type="RGBA", blend_type="MIX")
        for ident, value in (("Factor_Float", factor), ("A_Color", a), ("B_Color", b)):
            self.put(next(i for i in node.inputs if i.identifier == ident), value)
        return next(o for o in node.outputs if o.identifier == "Result_Color")

    def map_range(self, value, lo: float, hi: float, to_lo: float, to_hi: float,
                  smooth: bool = False):
        node = self.node("ShaderNodeMapRange", clamp=True,
                         interpolation_type="SMOOTHSTEP" if smooth else "LINEAR")
        self.put(node.inputs["Value"], value)
        for key, number in (("From Min", lo), ("From Max", hi), ("To Min", to_lo),
                            ("To Max", to_hi)):
            node.inputs[key].default_value = number
        return node.outputs["Result"]


def _wrapped_noise(nodes: _Nodes, u, v, radius_u: float, radius_v: float, detail: float,
                   slice_=0.0):
    """4D noise on a circle for U and a circle for V, so it wraps on both sides of the tile. A
    circle of radius r has a circumference of 2 pi r noise units, about as many features as units.
    `slice_` (a number or a socket) moves the sample to another part of the noise."""
    turn_u = nodes.math("MULTIPLY", u, 2 * math.pi)
    turn_v = nodes.math("MULTIPLY", v, 2 * math.pi)
    pos = nodes.node("ShaderNodeCombineXYZ")
    nodes.put(pos.inputs["X"], nodes.math("MULTIPLY", nodes.math("COSINE", turn_u), radius_u))
    nodes.put(pos.inputs["Y"], nodes.math("MULTIPLY", nodes.math("SINE", turn_u), radius_u))
    nodes.put(pos.inputs["Z"], nodes.math("MULTIPLY", nodes.math("COSINE", turn_v), radius_v))
    slice_w = nodes.math("ADD", slice_,
                         nodes.math("MULTIPLY", nodes.math("SINE", turn_v), radius_v))
    noise = nodes.node("ShaderNodeTexNoise", noise_dimensions="4D", noise_type="FBM",
                       normalize=True)
    nodes.put(noise.inputs["Vector"], pos.outputs["Vector"])
    nodes.put(noise.inputs["W"], slice_w)
    noise.inputs["Scale"].default_value = 1.0
    noise.inputs["Detail"].default_value = detail
    return noise.outputs["Fac"]


def _wood(nodes: _Nodes, tile: tuple[float, float], *, light, dark, plank_m: float):
    """The wood generator's outputs `(colour, roughness, height)` for the tile (UV 0 to 1)."""
    tx, ty = tile
    planks = round(ty / plank_m)
    uv = nodes.node("ShaderNodeTexCoord").outputs["UV"]
    sep = nodes.node("ShaderNodeSeparateXYZ")
    nodes.put(sep.inputs[0], uv)
    u, v = sep.outputs["X"], sep.outputs["Y"]
    # Which plank, and where across it.
    across = nodes.math("MULTIPLY", v, float(planks))
    index = nodes.math("FLOOR", across)
    inside = nodes.math("SUBTRACT", across, index)
    edge_m = nodes.math("MULTIPLY", nodes.math("MINIMUM", inside, nodes.math("SUBTRACT", 1.0,
                                                                                inside)), plank_m)
    seam = nodes.map_range(edge_m, 0.0, SEAM_WIDTH_M, 1.0, 0.0, smooth=True)
    white = nodes.node("ShaderNodeTexWhiteNoise", noise_dimensions="1D")
    nodes.put(white.inputs["W"], index)
    plank_tone = white.outputs["Value"]
    noise = _wrapped_noise(nodes, u, v, tx / (2 * math.pi * GRAIN_LENGTH_M),
                           ty / (2 * math.pi * GRAIN_SPACING_M), GRAIN_DETAIL,
                           nodes.math("MULTIPLY", plank_tone, PLANK_SLICE))
    grain = nodes.map_range(noise, NOISE_LOW, NOISE_HIGH, 0.0, 1.0)
    # Colour: light to dark along the grain, a tone per plank, and the seam as dark as the dark.
    tone = nodes.math("ADD", grain, nodes.math("MULTIPLY", nodes.math("SUBTRACT", plank_tone,
                                                                    0.5), PLANK_TONE_SPREAD))
    shade = nodes.mix(nodes.math("MAXIMUM", nodes.math("MINIMUM", tone, 1.0), 0.0),
                      (*light, 1.0), (*dark, 1.0))
    colour = nodes.mix(seam, shade, (*dark, 1.0))
    open_rough = nodes.map_range(grain, 0.0, 1.0, ROUGH_PORE, ROUGH_LINE)
    rough = nodes.math("MULTIPLY_ADD", seam, ROUGH_SEAM,
                       nodes.math("MULTIPLY", open_rough, nodes.math("SUBTRACT", 1.0, seam)))
    height = nodes.math("SUBTRACT", nodes.math("MULTIPLY", grain, GRAIN_RELIEF_M),
                        nodes.math("MULTIPLY", seam, SEAM_DEPTH_M))
    return colour, rough, height


def _weave(nodes: _Nodes, tile: tuple[float, float], *, light, dark,
           thread_m: float):
    """The weave generator's outputs `(colour, roughness, height)` for the tile (UV 0 to 1)."""
    counts = [round(side / thread_m) for side in tile]
    uv = nodes.node("ShaderNodeTexCoord").outputs["UV"]
    sep = nodes.node("ShaderNodeSeparateXYZ")
    nodes.put(sep.inputs[0], uv)
    along = (sep.outputs["X"], sep.outputs["Y"])
    index, inside = [], []
    for coord, count in zip(along, counts, strict=True):
        at = nodes.math("MULTIPLY", coord, float(count))
        index.append(nodes.math("FLOOR", at))
        inside.append(nodes.math("SUBTRACT", at, index[-1]))

    def threads(across: int):
        """The threads told apart by coordinate `across`, running along the other one: their
        crown (1 on the middle line, 0 at the edge and beyond) and shade (0 light, 1 dark)."""
        ends = 1 - across
        # One noise sample per thread across, so neighbours differ; smooth along its run.
        middle = nodes.math("DIVIDE", nodes.math("ADD", index[across], 0.5),
                            float(counts[across]))
        noise = _wrapped_noise(nodes, middle, along[ends], counts[across] / (2 * math.pi),
                               tile[ends] / (2 * math.pi * SLUB_LENGTH_M), 0.0,
                               PLANK_SLICE * across)
        wander = nodes.map_range(noise, NOISE_LOW, NOISE_HIGH, -1.0, 1.0)
        half = nodes.math("MULTIPLY", THREAD_FILL / 2,
                          nodes.math("MULTIPLY_ADD", wander, SLUB_WIDTH, 1.0))
        off = nodes.math("DIVIDE", nodes.math("ABSOLUTE",
                                              nodes.math("SUBTRACT", inside[across], 0.5)), half)
        crown = nodes.math("SQRT", nodes.math("MAXIMUM", 0.0, nodes.math(
            "SUBTRACT", 1.0, nodes.math("MULTIPLY", off, off))))
        return crown, nodes.math("MULTIPLY_ADD", wander, -SLUB_TONE / 2, 0.5 - UNDER_SHADE / 2)

    # A thread rises to its middle over a crossing and dives to the next: half a sine wave that
    # changes sign from one crossing to the next, so it is smooth along the whole thread.
    odd = nodes.math("MODULO", nodes.math("ADD", index[0], index[1]), 2.0)
    sign = nodes.math("MULTIPLY_ADD", odd, -2.0, 1.0)
    tops, shades = [], []
    for across, turn in ((0, 1.0), (1, -1.0)):
        crown, shade = threads(across)
        wave = nodes.math("MULTIPLY", nodes.math("MULTIPLY", sign, turn), nodes.math(
            "SINE", nodes.math("MULTIPLY", inside[1 - across], math.pi)))
        lift = nodes.math("MULTIPLY_ADD", wave, 0.5, 0.5)  # 1 on top of a crossing, 0 under it
        tops.append(nodes.math("MULTIPLY", crown, lift))
        dive = nodes.math("MULTIPLY", nodes.math("SUBTRACT", 1.0, tops[-1]), UNDER_SHADE)
        shades.append(nodes.math("ADD", shade, dive))
    second = nodes.math("GREATER_THAN", tops[1], tops[0])  # which thread is seen here
    top = nodes.math("MAXIMUM", tops[0], tops[1])
    tone = nodes.math("ADD", nodes.math("MULTIPLY", shades[1], second),
                      nodes.math("MULTIPLY", shades[0], nodes.math("SUBTRACT", 1.0, second)))
    colour = nodes.mix(nodes.math("MAXIMUM", nodes.math("MINIMUM", tone, 1.0), 0.0),
                       (*light, 1.0), (*dark, 1.0))
    rough = nodes.map_range(top, 0.0, 1.0, ROUGH_GAP, ROUGH_THREAD)
    return colour, rough, nodes.math("MULTIPLY", top, THREAD_RELIEF * thread_m)


def _pile(nodes: _Nodes, tile: tuple[float, float], *, light, dark,
          patch_m: float):
    """The pile generator's outputs `(colour, roughness, height)` for the tile (UV 0 to 1)."""
    uv = nodes.node("ShaderNodeTexCoord").outputs["UV"]
    sep = nodes.node("ShaderNodeSeparateXYZ")
    nodes.put(sep.inputs[0], uv)

    def clumps(size: float, detail: float):
        """Noise with features `size` metres across, 0 (light) to 1 (dark)."""
        noise = _wrapped_noise(nodes, sep.outputs["X"], sep.outputs["Y"],
                               *(side / (2 * math.pi * size) for side in tile), detail)
        return nodes.map_range(noise, NOISE_LOW, NOISE_HIGH, 0.0, 1.0)

    nap = clumps(NAP_M, 1.0)
    tone = nodes.math("ADD", nodes.math("MULTIPLY", clumps(patch_m, PATCH_DETAIL), 1 - NAP_SHARE),
                      nodes.math("MULTIPLY", nap, NAP_SHARE))
    colour = nodes.mix(tone, (*light, 1.0), (*dark, 1.0))
    rough = nodes.map_range(tone, 0.0, 1.0, ROUGH_PILE, ROUGH_PILE_DARK)
    return colour, rough, nodes.math("MULTIPLY", nap, -NAP_RELIEF_M)


# One generator for each name in `manifest.records.PATTERN_PARAMS`; it takes that pattern's params by
# name.
GENERATORS = {"wood_grain": _wood, "plain_weave": _weave, "brushed_pile": _pile}


def _scratch_plane(tile: tuple[float, float]):
    """A plane of `tile` metres with UV 0 to 1 across it."""
    tx, ty = tile
    mesh = bpy.data.meshes.new("model_kit_pattern_plane")
    mesh.from_pydata([(0, 0, 0), (tx, 0, 0), (tx, ty, 0), (0, ty, 0)], [], [(0, 1, 2, 3)])
    layer = mesh.uv_layers.new(name="UVMap")
    for loop, uv in zip(mesh.loops, ((0, 0), (1, 0), (1, 1), (0, 1)), strict=True):
        layer.data[loop.index].uv = uv
    ob = bpy.data.objects.new("model_kit_pattern_plane", mesh)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _packed_png(image: bpy.types.Image, role: str, label: str):
    """Save a baked image as an 8-bit RGB PNG, load that file and pack its bytes. Returns the
    packed image."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"{label}.png"
        scene = bpy.context.scene
        settings = scene.render.image_settings
        keep = (settings.file_format, settings.color_mode, settings.color_depth,
                scene.view_settings.view_transform)
        settings.file_format, settings.color_mode, settings.color_depth = "PNG", "RGB", "8"
        # A view transform (AgX is the factory one) tone-maps a float image on save; Standard
        # does not, so the codes never depend on the buffer type (measured in Blender 5.2: a
        # float buffer of 0.5 saved as 170 under AgX where sRGB gives 188).
        scene.view_settings.view_transform = "Standard"
        try:
            image.save_render(str(path), scene=scene)
        finally:
            settings.file_format, settings.color_mode, settings.color_depth = keep[:3]
            scene.view_settings.view_transform = keep[3]
        packed = bpy.data.images.load(str(path))
        try:
            packed.name = label
            packed.colorspace_settings.name = "sRGB" if role == "base" else "Non-Color"
            packed.pack()
        except BaseException:
            bpy.data.images.remove(packed)
            raise
    return packed


def bake_pattern(name: str, pattern: Pattern) -> dict[str, bpy.types.Image]:
    """The pattern's three pictures `{"base", "roughness", "normal"}`, each an image of
    `round(tile_m * px_per_m)` pixels whose packed bytes are an 8-bit RGB PNG, named
    `<name>.<role>`. A picture with no pattern in it raises, naming its role and its codes."""
    generate = GENERATORS[pattern.name]
    size = pattern.size_px
    scene = bpy.context.scene
    keep = (scene.render.engine, scene.cycles.samples, scene.cycles.use_denoising,
            scene.cycles.device, scene.render.bake.use_selected_to_active)
    view = bpy.context.view_layer
    view.update()  # an object made since the last update is not in the view layer yet
    selected, active = [o for o in view.objects if o.select_get()], view.objects.active
    for other in selected:  # the bake takes every selected object: only the plane may be
        other.select_set(False)
    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = "CPU", SAMPLES, False
    scene.render.bake.use_selected_to_active = False
    ob = _scratch_plane(pattern.tile_m)
    material = bpy.data.materials.new("model_kit_pattern")
    ob.data.materials.append(material)
    targets: dict[str, bpy.types.Image] = {}
    pictures: dict[str, bpy.types.Image] = {}
    try:
        nodes = _Nodes(material.node_tree)
        tree = material.node_tree
        for node in list(tree.nodes):
            tree.nodes.remove(node)
        colour, rough, height = generate(nodes, tuple(pattern.tile_m), **pattern.params)
        out = nodes.node("ShaderNodeOutputMaterial")
        emit = nodes.node("ShaderNodeEmission")
        surface = nodes.node("ShaderNodeBsdfPrincipled")
        bump = nodes.node("ShaderNodeBump")
        nodes.put(bump.inputs["Height"], height)
        bump.inputs["Distance"].default_value = WOOD_BUMP_DISTANCE
        nodes.put(surface.inputs["Normal"], bump.outputs["Normal"])
        sources = {"base": colour, "roughness": rough}
        target = nodes.node("ShaderNodeTexImage")
        bpy.context.view_layer.objects.active = ob
        ob.select_set(True)
        for role in ROLES:
            image = bpy.data.images.new(f"{name}.{role}.bake", *size, alpha=False,
                                        is_data=role != "base")
            targets[role] = image
            target.image = image
            tree.nodes.active = target
            if role == "normal":
                tree.links.new(surface.outputs["BSDF"], out.inputs["Surface"])
                bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", margin=0)
            else:
                nodes.put(emit.inputs["Color"], sources[role])
                tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
                bpy.ops.object.bake(type="EMIT", margin=0)
        for role in ROLES:
            pictures[role] = _packed_png(targets[role], role, f"{name}.{role}")
        for role, image in pictures.items():
            codes = np.rint(read_png(bytes(image.packed_file.data))[..., :3] * 255).astype(np.int64)
            stats = picture_stats(role, codes, 8)
            if blank(stats):
                raise ManifestError(
                    f"pattern {pattern.name!r}: the {role} picture of {name!r} has no pattern in "
                    f"it (per channel, lowest codes {stats.lo}, highest {stats.hi})")
    except BaseException:  # no picture of a refused pattern stays behind
        for image in pictures.values():
            bpy.data.images.remove(image)
        raise
    finally:
        for image in targets.values():
            bpy.data.images.remove(image)
        mesh = ob.data
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(mesh)
        bpy.data.materials.remove(material)
        scene.render.engine = keep[0]
        (scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.device,
         scene.render.bake.use_selected_to_active) = keep[1:]
        for each in selected:  # the plane is gone; the objects that were selected are again
            each.select_set(True)
        view.objects.active = active
    return pictures

