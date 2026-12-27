"""The walk two material checks share: where a part's materials are read in a scene's files.

A pack names its materials and each part the ones it is made of. `spots` finds, for each such
material, the primitives that carry its key (`extras["material"]`) in the node of the packed file
and in the node of the baked layout file. `<where>` is `<pack>:<piece> <part>` for the pack's
file and `bake <placement>/<part>` for the baked file. A baked placement's piece is the one its
layout names for the placement id; an id that two layouts give to different pieces cannot be
read, so it is an `Unmeasured` line, never a guess. A pack with no materials is not walked. A
pack with materials whose scene has no table for a file is `Unmeasured`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection
from dataclasses import dataclass

from model_kit.core.glb import GlbMaterial
from model_kit.core.manifest import Material
from model_kit.core.metagate import Unmeasured
from model_kit.core.scene import SceneCtx, part_key


@dataclass(frozen=True, eq=False)
class Spot:
    """One material a part names, in one file: where it is read and what the file holds there.
    `entries` is every primitive of the node, `carried` the ones that carry the key."""

    file: str  # "pack" or "bake"
    pack: str
    node: str  # the file's node key
    where: str
    name: str
    record: Material
    entries: tuple[GlbMaterial | None, ...]
    carried: tuple[GlbMaterial, ...]


@dataclasses.dataclass(frozen=True)
class Node:
    """One part's node in one file: the materials the pack says it is made of (`names`, which may be
    none) and what the file's primitives carry."""

    file: str  # "pack" or "bake"
    pack: str
    node: str  # the file's node key
    where: str
    names: tuple[str, ...]
    entries: tuple[GlbMaterial | None, ...]


def material_nodes(ctx: SceneCtx, name: str) -> tuple[list[Node], list[Unmeasured]]:
    """Every part of a pack with materials in each file's table that can be read, and a coverage line
    for each file that has no table."""
    found: list[Node] = []
    notes: list[Unmeasured] = []
    for pack in ctx.packs.values():
        if not pack.materials:
            continue
        table = ctx.materials.get(pack.name)
        if table is None:
            notes.append(Unmeasured(f"{name}: skipped (the scene has no materials table for the "
                                    f"packed file of pack {pack.name!r})"))
            continue
        for piece_name, piece in pack.pieces.items():
            for part in piece.parts:
                node = f"{piece_name}/{part.name}"
                found.append(Node("pack", pack.name, node, part_key(pack.name, piece_name, part.name),
                                  tuple(part.materials), tuple(table.get(node, ()))))
    baked, baked_notes = _baked(ctx, name)
    return found + baked, notes + baked_notes


def material_spots(ctx: SceneCtx, name: str) -> tuple[list[Spot], list[Unmeasured]]:
    """Every material a part names in each file (`material_nodes`), and the same coverage lines."""
    nodes, notes = material_nodes(ctx, name)
    return [Spot(n.file, n.pack, n.node, n.where, one, ctx.packs[n.pack].materials[one], n.entries,
                 tuple(m for m in n.entries if m is not None and m.key == one))
            for n in nodes for one in n.names], notes


def _baked(ctx: SceneCtx, name: str) -> tuple[list[Node], list[Unmeasured]]:
    """The nodes of the baked layout file. A placement is read as the piece the baked layout names. A
    bake that records no layout of the scene is read by every layout, and one id that two of them
    give to different pieces is then not read."""
    bake = ctx.bake
    if bake is None:
        return [], []
    baked = ctx.layouts.get(bake.layout)
    who: dict[str, set[tuple[str, str]]] = {}
    for layout in ctx.layouts.values() if baked is None else [baked]:
        for pid, placed in layout.placements.items():
            who.setdefault(pid, set()).add((placed.pack, placed.piece))
    found: list[Node] = []
    notes: list[Unmeasured] = []

    def made_of_materials(pack_name: str, piece_name: str) -> bool:
        pack = ctx.packs.get(pack_name)
        return pack is not None and bool(pack.materials) and piece_name in pack.pieces

    # Every placement counts for the ambiguity test, a bare pack's too: a bare piece that shares
    # its id with a piece of materials would otherwise be read as that piece.
    if not bake.materials:
        if any(made_of_materials(*one) for ones in who.values() for one in ones):
            notes.append(Unmeasured(
                f"{name}: skipped (the baked layout file has no materials table)"))
        return [], notes
    for pid in sorted(who):
        if not any(node.startswith(f"{pid}/") for node in bake.materials):
            continue  # left live, or lost: `bake-files` says which
        if len(who[pid]) > 1:
            if any(made_of_materials(*one) for one in who[pid]):
                notes.append(Unmeasured(f"{name}: skipped (placement {pid!r} names different "
                                        "pieces in different layouts)"))
            continue
        pack_name, piece_name = next(iter(who[pid]))
        if not made_of_materials(pack_name, piece_name):
            continue
        pack = ctx.packs[pack_name]
        for part in pack.pieces[piece_name].parts:
            node = f"{pid}/{part.name}"
            found.append(Node("bake", pack_name, node, f"bake {node}", tuple(part.materials),
                              tuple(bake.materials.get(node, ()))))
    return found, notes


def put_entries(ctx: SceneCtx, spot: Spot | Node, entries: Collection[GlbMaterial | None]) -> SceneCtx:
    """The scene with `spot`'s node holding `entries`; every other table is the scene's own."""
    if spot.file == "bake":
        table = {**ctx.bake.materials, spot.node: tuple(entries)}
        return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, materials=table))
    table = {**ctx.materials[spot.pack], spot.node: tuple(entries)}
    return dataclasses.replace(ctx, materials={**ctx.materials, spot.pack: table})


def remade(spot: Spot, change: Callable[[GlbMaterial], GlbMaterial]) -> list[GlbMaterial | None]:
    """The node's primitives with `change` applied to each that carries the key. `change` builds
    a new `GlbMaterial`; the scene's own is never edited."""
    return [change(m) if m is not None and m.key == spot.name else m for m in spot.entries]
