"""Two scenes in code with materials, for the `material-export` tests. A helper module.

`panel_row` (pack `kit`) has two pieces, `Panel` placed twice and `Window` once, and five
materials: a clear coat, an anisotropy, a sheen, a transmission with a specular, and a patterned
one. `plank_shelf` (pack `shop`) has `Shelf` and `Jar`, `Jar` placed twice, and four materials:
a pattern, a specular with a clear coat, a transmission with a declared default ior, and a plain
one. In `plank_shelf` the second jar's materials carry Blender's `.001` names in the baked file.

Each scene holds the pack file's table (`ctx.materials`) and the baked layout file's table
(`ctx.bake.materials`) as the exporter writes them: every value is the pack's value rounded to
float32, with a value equal to glTF's default left out. The tables are written out here by hand,
material by material, so a test reads two independent statements of one material. No `.glb` file
is read.
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
from pathlib import Path

import numpy as np

from model_kit.core.bake_data import BakeData
from model_kit.core.glb import GlbMaterial, GlbPicture, node_name
from model_kit.core.manifest import Layout, LayoutPlacement, load_pack
from model_kit.core.manifest.records import anisotropy_exported_radians
from model_kit.core.pictures import PictureStats
from model_kit.core.scene import SceneCtx

from .bake_scenes import MARGIN, _bake, island
from .piece_scenes import STYLE, piece_json

Q_ID = (0.0, 0.0, 0.0, 1.0)


def f32(value):
    """A number, or each number of a tuple, as the exporter stores it: rounded to float32."""
    if isinstance(value, tuple):
        return tuple(f32(v) for v in value)
    return float(np.float32(value))


def glb(key, values=None, pictures=(), name=None) -> GlbMaterial:
    """What one material of a file carries. `name` is the file's own name (default: the key)."""
    return GlbMaterial(name=name or key, key=key, law="", values=values or {},
                       pictures=tuple(pictures))


def varied(role) -> PictureStats:
    """The statistics of a picture that draws something: every channel spans many codes."""
    return PictureStats(role, (64, 64), 8, (30, 40, 50), (220, 200, 210), (0.5, 0.4, 0.3))


def pictures(tile_m) -> tuple[GlbPicture, ...]:
    """The three pictures of a pattern with one tile of `tile_m`, on UV set 0, scaled by the
    reciprocal of the tile. Each holds the statistics of a picture that draws something."""
    scale = (f32(1 / tile_m[0]), f32(1 / tile_m[1]))
    return tuple(GlbPicture(role, 0, scale, varied(role))
                 for role in ("base", "roughness", "normal"))


def renamed(entries, suffix):
    """The same primitives with `suffix` after each file name (`Oak` becomes `Oak.001`)."""
    return tuple(dataclasses.replace(m, name=m.name + suffix) for m in entries)


def _pack(pack, materials, pieces):
    """The pack of a pieces table `{piece: {part: [material names]}}`, loaded through the loader
    so the records are the ones a pack file makes."""
    rows = {}
    for piece, parts in pieces.items():
        row = piece_json(list(parts), {part: ({"materials": names} if names else {})
                                  for part, names in parts.items()},
                         None)
        rows[piece] = row
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{pack}.pack.json"
        path.write_text(json.dumps({"pack": pack, "units_per_metre": 1.0, "materials": materials,
                                    "pieces": rows}))
        return load_pack(path, STYLE)


def _scene(pack, tables, layout, bake_tables) -> SceneCtx:
    """The scene: the pack, the pack file's table, a layout and a bake whose table is
    `bake_tables`."""
    nodes = list(bake_tables)
    uv = {node: island(MARGIN + (i % 8) * 7, MARGIN + (i // 8) * 7, 5, 5)
          for i, node in enumerate(nodes)}
    bake: BakeData = dataclasses.replace(_bake(uv), materials=dict(bake_tables))
    return SceneCtx(style=STYLE, packs={pack.name: pack}, clips={}, pieces={}, samples={},
                    rigs={}, rig_of_clip={}, layouts={layout.name: layout}, bake=bake,
                    materials={pack.name: dict(tables)})


def _layout(name, pack, placed) -> Layout:
    return Layout(name=name, frame="gltf", stands={}, placements={
        id: LayoutPlacement(id, pack, piece, (float(i), 0.0, 0.0), Q_ID)
        for i, (id, piece) in enumerate(placed.items())})


def _baked(placed, tables, rename=None):
    """The baked layout's table: each placement's nodes `<placement>/<part>`, holding the
    primitives of its piece's part. `rename` maps a placement to a suffix for its file names."""
    out = {}
    for id, piece in placed.items():
        for node, entries in tables.items():
            here, _, part = node.partition("/")
            if here == piece:
                suffix = (rename or {}).get(id)
                out[f"{id}/{part}"] = entries if suffix is None else renamed(entries, suffix)
    return out


# --- panel_row ---------------------------------------------------------------------------------

PLANK_COLOURS = {"light": [0.8, 0.65, 0.4], "dark": [0.5, 0.35, 0.2]}
PANEL_MATERIALS = {
    "Oak": {"base": [0.55, 0.35, 0.15], "metal": 0.0, "roughness": 0.6,
            "clear_coat": {"amount": 0.4, "roughness": 0.2}, "why": "a test material"},
    "Steel": {"base": [0.7, 0.7, 0.72], "metal": 1.0, "roughness": 0.35,
              "anisotropy": {"strength": 0.5, "rotation_deg": 30.0}, "why": "a test material"},
    "Felt": {"base": [0.2, 0.25, 0.5], "metal": 0.0, "roughness": 0.9,
             "sheen": {"color": [0.3, 0.35, 0.7], "roughness": 0.5}, "why": "a test material"},
    "Glass": {"base": [0.9, 0.95, 1.0], "metal": 0.0, "roughness": 0.05, "transmission": 0.9,
              "ior": 1.45, "specular": {"amount": 0.8, "color": [1.0, 0.9, 0.9]},
              "why": "a test material"},
    "Planks": {"base": [0.9, 0.8, 0.7], "metal": 0.0, "roughness": 0.7, "why": "a test material",
               "pattern": {"name": "wood_grain", "tile_m": [0.5, 0.25], "px_per_m": 64,
                           "params": PLANK_COLOURS | {"plank_m": 0.125}}},
}
PANEL_PIECES = {"Panel": {"face": ["Oak", "Steel"], "frame": ["Steel"], "pad": ["Felt"]},
                "Window": {"pane": ["Glass"], "sill": ["Planks"]}}
PANEL_PLACED = {"left": "Panel", "right": "Panel", "win": "Window"}


def _panel_table() -> dict[str, tuple[GlbMaterial, ...]]:
    oak = glb("Oak", {"base": f32((0.55, 0.35, 0.15)), "metal": 0.0, "roughness": f32(0.6),
                      "clear_coat": {"amount": f32(0.4), "roughness": f32(0.2)}})
    steel = glb("Steel", {"base": f32((0.7, 0.7, 0.72)), "roughness": f32(0.35),
                          "anisotropy": {"strength": f32(0.5),
                                         "rotation_rad": anisotropy_exported_radians(30.0)}})
    felt = glb("Felt", {"base": f32((0.2, 0.25, 0.5)), "metal": 0.0, "roughness": f32(0.9),
                        "sheen": {"color": f32((0.3, 0.35, 0.7)), "roughness": f32(0.5)}})
    glass = glb("Glass", {"base": f32((0.9, 0.95, 1.0)), "metal": 0.0, "roughness": f32(0.05),
                          "transmission": f32(0.9), "ior": f32(1.45),
                          "specular": {"amount": f32(0.8), "color": f32((1.0, 0.9, 0.9))}})
    planks = glb("Planks", {"base": f32((0.9, 0.8, 0.7)), "metal": 0.0, "roughness": f32(0.7)},
                 pictures((0.5, 0.25)))
    return {node_name("Panel", "face"): (oak, steel), node_name("Panel", "frame"): (steel,),
            node_name("Panel", "pad"): (felt,), node_name("Window", "pane"): (glass,),
            node_name("Window", "sill"): (planks,)}


def panel_row() -> SceneCtx:
    """A row of two panels and a window; the baked file holds every placement's parts."""
    table = _panel_table()
    return _scene(_pack("kit", PANEL_MATERIALS, PANEL_PIECES), table,
                  _layout("row", "kit", PANEL_PLACED), _baked(PANEL_PLACED, table))


# --- plank_shelf -------------------------------------------------------------------------------

SHELF_MATERIALS = {
    "Pine": {"base": [0.8, 0.65, 0.4], "metal": 0.0, "roughness": 0.75, "why": "a test material"},
    "Plank": {"base": [0.85, 0.7, 0.5], "metal": 0.0, "roughness": 0.8, "why": "a test material",
              "pattern": {"name": "wood_grain", "tile_m": [1.0, 0.2], "px_per_m": 128,
                          "params": PLANK_COLOURS | {"plank_m": 0.1}}},
    "Brass": {"base": [0.8, 0.6, 0.2], "metal": 1.0, "roughness": 0.3, "why": "a test material",
              "specular": {"amount": 0.6, "color": [1.0, 1.0, 0.8]},
              "clear_coat": {"amount": 0.2, "roughness": 0.15}},
    "Dye": {"base": [0.4, 0.1, 0.1], "metal": 0.0, "roughness": 0.5, "transmission": 0.5,
            "ior": 1.5, "why": "a test material"},
}
SHELF_PIECES = {"Shelf": {"board": ["Plank"], "bracket": ["Brass"]},
                "Jar": {"body": ["Dye"], "lid": ["Pine"]}}
SHELF_PLACED = {"shelf": "Shelf", "jar_a": "Jar", "jar_b": "Jar"}


def _shelf_table() -> dict[str, tuple[GlbMaterial, ...]]:
    pine = glb("Pine", {"base": f32((0.8, 0.65, 0.4)), "metal": 0.0, "roughness": f32(0.75)})
    plank = glb("Plank", {"base": f32((0.85, 0.7, 0.5)), "metal": 0.0, "roughness": f32(0.8)},
                pictures((1.0, 0.2)))
    brass = glb("Brass", {"base": f32((0.8, 0.6, 0.2)), "roughness": f32(0.3),
                          "specular": {"amount": f32(0.6), "color": f32((1.0, 1.0, 0.8))},
                          "clear_coat": {"amount": f32(0.2), "roughness": f32(0.15)}})
    dye = glb("Dye", {"base": f32((0.4, 0.1, 0.1)), "metal": 0.0, "roughness": f32(0.5),
                      "transmission": f32(0.5)})
    return {node_name("Shelf", "board"): (plank,), node_name("Shelf", "bracket"): (brass,),
            node_name("Jar", "body"): (dye,), node_name("Jar", "lid"): (pine,)}


def plank_shelf() -> SceneCtx:
    """A shelf and two jars. The second jar is one piece placed twice, so Blender names its
    materials `Dye.001` and `Pine.001` in the baked file."""
    table = _shelf_table()
    return _scene(_pack("shop", SHELF_MATERIALS, SHELF_PIECES), table,
                  _layout("shop", "shop", SHELF_PLACED),
                  _baked(SHELF_PLACED, table, rename={"jar_b": ".001"}))


SCENES = {"panel_row": panel_row, "plank_shelf": plank_shelf}

# For each scene and rule, where the fault goes: the pack file's node and the baked file's node,
# the material, and the field (or, for `moved`, the picture role) it touches.
TARGETS = {
    "panel_row": {
        "missing": ("Panel/face", "left/face", "Oak", None),
        "dropped": ("Panel/face", "left/face", "Oak", "clear_coat.amount"),
        "differs": ("Panel/face", "left/face", "Oak", "roughness"),
        "undeclared": ("Panel/face", "left/face", "Oak", "sheen.roughness"),
        "moved": ("Window/sill", "win/sill", "Planks", "base"),
    },
    "plank_shelf": {
        "missing": ("Jar/lid", "jar_a/lid", "Pine", None),
        "dropped": ("Shelf/bracket", "shelf/bracket", "Brass", "specular.amount"),
        "differs": ("Jar/body", "jar_a/body", "Dye", "transmission"),
        "undeclared": ("Jar/lid", "jar_a/lid", "Pine", "ior"),
        "moved": ("Shelf/board", "shelf/board", "Plank", "roughness"),
    },
}
PACK_OF = {"panel_row": "kit", "plank_shelf": "shop"}
