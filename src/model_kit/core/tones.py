"""The base colour of each still surface of a bake, as a printed number.

A near-white room cannot show lamp light: a surface that already reflects almost everything has
no room to get brighter. `surface_tones` reads the placed `.glb` that a bake wrote and gives each
still surface's base colour, so the person sees where to look. The `TONE` lines are a number,
never a check: no source for a good range is known, so nothing here
compares a tone with a limit, and nothing here passes or fails.

A surface is one triangle primitive of a mesh node of a placement that is not in `bake.json`'s
`live`. Its colour is the material's `baseColorFactor` (glTF 2.0, material.pbrMetallicRoughness;
default `[1, 1, 1, 1]`, linear), times the mean of `COLOR_0` over the primitive when it has one,
each triangle weighted by its area. A base-colour picture is read when it is an 8-bit PNG
(`core.glb.glb_materials`): its mean linear colour (decoded from sRGB, as `core.pictures` says)
multiplies the colour, and the source says `x picture mean`. Any other base-colour texture is not
read: the line says so.
Luminance is the relative luminance of ITU-R BT.709, `0.2126 R + 0.7152 G + 0.0722 B`
(https://www.itu.int/rec/R-REC-BT.709), applied to the linear colour.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from model_kit.core.bake_record import MANIFEST, read_record
from model_kit.core.errors import ManifestError
from model_kit.core.glb import (
    GlbFile,
    glb_materials,
    glb_node_primitives,
    glb_nodes,
    read_glb_json,
)

NO_MATERIAL = "(no material)"


@dataclass(frozen=True)
class Tone:
    node: str  # "<placement id>/<part>"
    material: str  # the material's name, or "(no material)"
    rgb: tuple[float, float, float]  # linear base colour
    luminance: float  # 0.2126 R + 0.7152 G + 0.0722 B (ITU-R BT.709)
    # "factor", "factor x vertex colours", each with " x picture mean" when the base colour is an
    # 8-bit PNG, or "; texture not read" when it is any other picture
    source: str


def _vertex_colour_mean(attrs: dict[str, np.ndarray]) -> np.ndarray:
    """The mean `COLOR_0` of a primitive (r, g, b as 0 to 1), each triangle weighted by its area.
    A normalized integer colour is divided by its type's largest value."""
    colour = attrs["COLOR_0"][:, :3]
    if np.issubdtype(colour.dtype, np.integer):
        colour = colour / float(np.iinfo(colour.dtype).max)
    colour = colour.astype(np.float64)
    tris = attrs["indices"].reshape(-1, 3)
    pos = attrs["POSITION"].astype(np.float64)
    edge_a, edge_b = pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]
    area = np.linalg.norm(np.cross(edge_a, edge_b), axis=1) / 2.0
    per_triangle = colour[tris].mean(axis=1)
    if area.sum() <= 0.0:
        return per_triangle.mean(axis=0)
    return (per_triangle * area[:, None]).sum(axis=0) / area.sum()


def surface_tones(bake_dir: Path) -> list[Tone]:
    """One tone per primitive of each mesh node of a still placement in the placed .glb
    (`<bake_dir>/<layout>.glb`; the still placements are those not in bake.json's `live`),
    brightest first, then by node and material."""
    bake_dir = Path(bake_dir)
    manifest = bake_dir / MANIFEST
    info = read_record(manifest)
    glb = bake_dir / f"{info['layout']}.glb"
    try:
        live = set(info.get("live", []))
    except TypeError as exc:
        raise ManifestError(f"{manifest}: cannot read the live placements: {exc!r}") from exc
    placed = GlbFile(glb)
    materials = read_glb_json(placed).get("materials", [])
    carried = glb_materials(placed)
    tones = []
    for node in glb_nodes(placed):
        if node.mesh is None or node.name.split("/", 1)[0] in live:
            continue
        for place, (index, attrs) in enumerate(glb_node_primitives(placed, node.name)):
            rgb = np.ones(3)
            name, source = NO_MATERIAL, "factor"
            picture = None  # the base-colour picture of the primitive's material, when it has one
            if index is not None:
                material = materials[index]
                name = material.get("name") or f"(material {index})"
                pbr = material.get("pbrMetallicRoughness", {})
                rgb = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3], dtype=np.float64)
                texture = "baseColorTexture" in pbr
                entry = carried[node.name][place]
                picture = next((p for p in entry.pictures if p.role == "base"), None)
            else:
                texture = False
            if "COLOR_0" in attrs:
                rgb = rgb * _vertex_colour_mean(attrs)
                source = "factor x vertex colours"
            if picture is not None and picture.stats is not None:
                rgb = rgb * np.array(picture.stats.mean_linear)
                source += " x picture mean"
            elif texture:
                source += "; texture not read"
            luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            tones.append(Tone(node.name, name, (float(rgb[0]), float(rgb[1]), float(rgb[2])),
                              float(luminance), source))
    return sorted(tones, key=lambda tone: (-tone.luminance, tone.node, tone.material))


def tone_lines(tones: list[Tone]) -> list[str]:
    """`TONE <node> <material> base [r, g, b] luminance Y (<source>)`, three decimals."""
    return [f"TONE {t.node} {t.material} base [{t.rgb[0]:.3f}, {t.rgb[1]:.3f}, {t.rgb[2]:.3f}] "
            f"luminance {t.luminance:.3f} ({t.source})" for t in tones]
