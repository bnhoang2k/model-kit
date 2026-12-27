"""Check export-hygiene: the packed .glb's node table agrees with the pack that made it.

A scene holds the node table of each pack's .glb (`ctx.nodes`, from `nodes/<pack>.json`). For
each pack that has one:

- **duplicate-name.** No two nodes share a name (`<pack> <node> duplicate-name`). The page finds
  props by node name, so a second node of a name hides the first.
- **root-offset.** Each piece's root node (the parentless node named for the piece) stands where
  the pack says: on the pack's `spacing` grid (`x` a whole number of spacings, `y` and `z` zero),
  or, when `spacing` is null, at the position of a layout placement of that piece. A piece that
  any clip carries as a prop has its root at the origin. A piece with no root node fails too.
  The tolerance is `NODE_OF_PIECE_SIZE` times the piece's size (the diagonal of the box of its
  parts): a position is exact up to float32 noise, so the pack's wall thickness is the wrong
  scale. Each root adds `NODE_FLOAT32_ULPS` float32 epsilons of its distance from the origin,
  the rounding a far-out root carries. A piece with no geometry has no size, and its root is
  `Unmeasured`. Three rules share the item `<pack>:<piece> root-offset`, each with its own
  finding: `no root node`, `place` (the grid, or the layout's position) and `carried`.
- **root-turn, root-scale.** A root is not turned and not scaled. The pack measures a piece in its
  root's own frame, so a turn or a scale on the root shows in the .glb and in no measured part. In a
  pack with no `spacing` a root may also carry the turn of the layout placement it stands at. The
  tolerance is the one on a root's place, read at the piece's far end: a turn of
  `NODE_OF_PIECE_SIZE` radians, or a scale that far from 1, moves no point of the piece by more than
  that share of its size (a layout's quaternion typed to 6 decimals is inside it), plus float32
  rounding. A part's node may have a transform of its own, because the pack's measures hold it.
- **no-node, not-a-part.** Every part of the pack has a mesh node named `<piece>/<part>`
  (`glb.node_name`), and every mesh node is a part of the pack. A part with no node is
  `<pack>:<piece> <part> no-node`; a mesh node no part owns is `<pack> <node> not-a-part`. A
  rename after the pack was written shows as both. A node with no mesh (a pivot, a bone) need not
  be a part.

Nodes are read by their place in the table, never by name, so two nodes of one name are both
looked at: a duplicate root is checked at each of its places. A pack in `ctx.packs` with no node
table is `Unmeasured` ("no node table"), and so is a piece with no geometry ("no geometry"),
and a piece of a pack with no spacing that no layout places and no clip carries ("no layout
places it and no clip carries it").

The plants are one unit per rule and pack, built from the node table and the pack alone, never
from the findings: a second node copied from the first node; the first root taken out; the root of
the first piece that has a size and a grid or a placement moved `CALIBRATION_FAIL` times the
tolerance, along x, then y, then z; the first root turned a quarter turn about x, and made
`CALIBRATION_FAIL` times as big; the root of the first carried piece moved the same way (when no
clip carries a piece, a clip of the copy is given one); the first part's mesh node taken out; the
first part's mesh node renamed (or, when no part owns one, the first mesh node). The gate skips a
unit whose rule already fails on its item, and stops the run when a unit's plant is not caught. A
rule with nothing in the scene to plant on (no clip, no piece with a root and a size) is not
applicable, and a line says why.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Collection

import numpy as np

from model_kit.core.checks.entries import unit
from model_kit.core.checks.pieces import free_name
from model_kit.core.glb import GlbNode, node_name
from model_kit.core.manifest import LayoutPlacement, Pack, Prop
from model_kit.core.metagate import Finding, PlantUnit, Unmeasured
from model_kit.core.scene import SceneCtx, part_key, piece_key
from model_kit.core.tolerances import (
    CALIBRATION_FAIL,
    FLOAT32_EPS,
    NODE_FLOAT32_ULPS,
    NODE_OF_PIECE_SIZE,
    ROOT_SCALE,
    ROOT_TURN,
)

NAME = "export-hygiene"
DUPLICATE = "duplicate-name"
NO_ROOT = "no root node"
PLACE = "place"
CARRIED = "carried"
NO_NODE = "no-node"
TURN, SCALE = "root-turn", "root-scale"
NOT_A_PART = "not-a-part"


# A quarter turn about x, as a glTF quaternion [x, y, z, w]: the plant of the turn rule.
QUARTER_TURN = (0.5**0.5, 0.0, 0.0, 0.5**0.5)


def _limit(ctx: SceneCtx, pack: str, piece: str) -> float | None:
    """How far a root of this piece may sit from its place, or None when the scene holds no
    triangles for the piece (it has no size)."""
    geom = ctx.pieces.get(piece_key(pack, piece))
    drawn = [np.asarray(t, dtype=float).reshape(-1, 3) for t in (geom.parts.values() if geom
                                                                  else ()) if len(t)]
    if not drawn:
        return None
    every = np.concatenate(drawn)
    return NODE_OF_PIECE_SIZE * float(np.linalg.norm(every.max(axis=0) - every.min(axis=0)))


def _at(limit: float, translation) -> float:
    """The limit for one root: the piece's limit plus the float32 rounding its distance from the
    origin carries."""
    return limit + NODE_FLOAT32_ULPS * FLOAT32_EPS * float(np.linalg.norm(translation))


def _carried(ctx: SceneCtx, pack: str, piece: str) -> bool:
    return any((p.pack, p.piece) == (pack, piece) for clip in ctx.clips.values()
               for p in clip.props.values())


def _placements(ctx: SceneCtx, pack: str, piece: str) -> list[LayoutPlacement]:
    return [p for layout in ctx.layouts.values() for p in layout.placements.values()
            if (p.pack, p.piece) == (pack, piece)]


def _placed(ctx: SceneCtx, pack: str, piece: str) -> list[tuple[float, float, float]]:
    return [p.position for p in _placements(ctx, pack, piece)]


def _off_grid(at: np.ndarray, spacing: float) -> float:
    """How far a root is from the nearest point of the grid: x on a multiple of the spacing,
    y and z zero."""
    slot = spacing * round(float(at[0]) / spacing)
    return float(np.linalg.norm(at - np.array([slot, 0.0, 0.0])))


def _root_problems(ctx: SceneCtx, pack: Pack, name: str, at: np.ndarray, limit: float
                   ) -> list[tuple[str, str]]:
    """(rule, why) for each rule this root breaks."""
    out = []
    if pack.spacing is not None:
        gap = _off_grid(at, pack.spacing)
        if gap > limit:
            out.append((PLACE, (f"root at {np.round(at, 4).tolist()} is {gap:.4f} off the "
                               f"{pack.spacing:g} grid (limit {limit:.4f})")))
    else:
        places = _placed(ctx, pack.name, name)
        if places:
            gap = min(float(np.linalg.norm(at - np.asarray(p))) for p in places)
            if gap > limit:
                out.append((PLACE, (f"root at {np.round(at, 4).tolist()} is {gap:.4f} from where "
                                   f"the layout places the piece (limit {limit:.4f})")))
    if _carried(ctx, pack.name, name):
        gap = float(np.linalg.norm(at))
        if gap > limit:
            out.append((CARRIED, (f"a clip carries the piece, so its root belongs at the origin, "
                                 f"but it stands {gap:.4f} from it (limit {limit:.4f})")))
    return out


def _shape_problems(ctx: SceneCtx, pack: Pack, name: str, root: GlbNode) -> list[Finding]:
    """The findings of a root that is turned or scaled."""
    out = []
    key = piece_key(pack.name, name)
    turn, still = np.asarray(root.rotation, dtype=float), np.array([0.0, 0.0, 0.0, 1.0])
    allowed, unless = [still], ""
    if pack.spacing is None and (places := _placements(ctx, pack.name, name)):
        near = min(places, key=lambda p: float(np.linalg.norm(
            np.subtract(p.position, root.translation))))
        q = np.asarray(near.quaternion, dtype=float)
        allowed.append(q / np.linalg.norm(q))
        unless = f", nor as the layout turns {near.id!r}"
    # a quaternion and its negative are one turn
    if min(float(np.abs(turn - sign * q).max()) for q in allowed for sign in (1, -1)) > ROOT_TURN:
        out.append(Finding(NAME, f"{key} root-turn", f"the root is turned (quaternion "
                           f"{np.round(turn, 6).tolist()}), and no measured part shows it{unless}",
                           TURN))
    if float(np.abs(np.asarray(root.scale, dtype=float) - 1.0).max()) > ROOT_SCALE:
        out.append(Finding(NAME, f"{key} root-scale", f"the root is scaled by "
                           f"{np.round(root.scale, 7).tolist()}, and no measured part shows it",
                           SCALE))
    return out


def _pack_findings(ctx: SceneCtx, pack: Pack, nodes: list[GlbNode]) -> list[Finding]:
    out: list[Finding] = []
    counts = Counter(n.name for n in nodes)
    for name in sorted(n for n, c in counts.items() if c > 1):
        out.append(Finding(NAME, f"{pack.name} {name} duplicate-name",
                           f"{counts[name]} nodes are named {name!r}", DUPLICATE))
    for name in pack.pieces:
        item = f"{piece_key(pack.name, name)} root-offset"
        limit = _limit(ctx, pack.name, name)
        roots = [i for i, n in enumerate(nodes) if n.name == name and n.parent is None]
        if not roots:
            out.append(Finding(NAME, item, f"the table has no root node (a parentless node "
                                           f"named {name!r})", NO_ROOT))
            continue
        # two roots of one name are one item
        shapes = [f for i in roots for f in _shape_problems(ctx, pack, name, nodes[i])]
        out += {(f.item, f.detail): f for f in shapes}.values()
        if limit is None:
            continue  # no size to judge a position by: unmeasured, and coverage says so
        problems = [why for i in roots for why in _root_problems(
            ctx, pack, name, np.asarray(nodes[i].translation, dtype=float),
            _at(limit, nodes[i].translation))]
        out += [Finding(NAME, item, why, rule) for rule, why in dict.fromkeys(problems)]
    meshes = {n.name for n in nodes if n.mesh is not None}
    owned = {node_name(name, part.name): part_key(pack.name, name, part.name)
             for name, piece in pack.pieces.items() for part in piece.parts}
    for node, key in owned.items():
        if node not in meshes:
            out.append(Finding(NAME, f"{key} no-node", f"no mesh node named {node!r}", NO_NODE))
    for name in sorted(meshes - set(owned)):
        out.append(Finding(NAME, f"{pack.name} {name} not-a-part",
                           f"the mesh node {name!r} is no part of pack {pack.name!r}",
                           NOT_A_PART))
    return out


def _all_findings(ctx: SceneCtx, only: Collection[str] | None) -> list[Finding]:
    out = []
    for pack_name, nodes in ctx.nodes.items():
        pack = ctx.packs.get(pack_name)
        if pack is None:
            continue
        out += [f for f in _pack_findings(ctx, pack, nodes)
                if only is None or f.item in only]
    return out


# --- plants -------------------------------------------------------------------------------------


def _with_nodes(ctx: SceneCtx, pack: str, nodes: list[GlbNode]) -> SceneCtx:
    return dataclasses.replace(ctx, nodes={**ctx.nodes, pack: nodes})


def _off_place(nodes: list[GlbNode], root: int, limit: float) -> list[list[GlbNode]]:
    """The table with one root moved off its place, along x, then y, then z."""
    out = []
    for axis in range(3):
        at = list(nodes[root].translation)
        at[axis] += CALIBRATION_FAIL * _at(limit, nodes[root].translation)
        out.append([*nodes[:root], dataclasses.replace(nodes[root], translation=tuple(at)),
                    *nodes[root + 1:]])
    return out


def _made_carried(ctx: SceneCtx, pack: str, piece: str) -> SceneCtx | None:
    """The scene with its first clip carrying the piece as a prop, or None with no clip."""
    for clip in ctx.clips.values():
        id = free_name({*clip.props, *clip.floor_gear.pieces}, "planted")
        # only the piece is read here, so the prop sits on no bone
        prop = Prop(id, piece, pack, "", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (clip.frames,))
        carrying = dataclasses.replace(clip, props={**clip.props, id: prop})
        return dataclasses.replace(ctx, clips={**ctx.clips, clip.name: carrying})
    return None


def _plant_units(ctx: SceneCtx, pack: Pack, nodes: list[GlbNode]) -> list[PlantUnit]:
    """One unit per rule of the check: its fault, or why the pack has nothing to plant it on."""
    out: list[PlantUnit] = []

    def plant(rule: str, item: str, *planted: list[GlbNode], on: SceneCtx = ctx) -> None:
        out.append(unit(item, [(rule, _with_nodes(on, pack.name, table)) for table in planted],
                        rule=rule))

    def none(rule: str, why: str) -> None:
        out.append(PlantUnit(f"{pack.name} {rule}", (), not_applicable=why, rules=(rule,)))

    def offset(piece: str) -> str:
        return f"{piece_key(pack.name, piece)} root-offset"

    if nodes:
        plant(DUPLICATE, f"{pack.name} {nodes[0].name} duplicate-name", [*nodes, nodes[0]])
    else:
        none(DUPLICATE, "the node table is empty")
    # the root's index and the limit of each piece that has them, in the pack's order
    roots = {name: i for name in pack.pieces for i in reversed(range(len(nodes)))
             if nodes[i].name == name and nodes[i].parent is None}
    sized = [(name, roots[name], limit) for name in roots
             if (limit := _limit(ctx, pack.name, name)) is not None]
    if roots:
        name = next(iter(roots))
        plant(NO_ROOT, offset(name), [n for n in nodes if n.name != name or n.parent is not None])
        root = roots[name]
        for rule, change in ((TURN, {"rotation": QUARTER_TURN}),
                             (SCALE, {"scale": (CALIBRATION_FAIL,) * 3})):
            plant(rule, f"{piece_key(pack.name, name)} {rule}",
                  [*nodes[:root], dataclasses.replace(nodes[root], **change), *nodes[root + 1:]])
    else:
        none(NO_ROOT, "no piece of the pack has a root node to take out")
        for rule in (TURN, SCALE):
            none(rule, "no piece of the pack has a root node")
    judged = [s for s in sized if pack.spacing is not None or _placed(ctx, pack.name, s[0])]
    if judged:
        name, root, limit = judged[0]
        plant(PLACE, offset(name), *_off_place(nodes, root, limit))
    else:
        none(PLACE, "no piece with a root and a size has a grid or a layout position")
    carried = [s for s in sized if _carried(ctx, pack.name, s[0])]
    if carried:
        name, root, limit = carried[0]
        plant(CARRIED, offset(name), *_off_place(nodes, root, limit))
    elif sized and (on := _made_carried(ctx, pack.name, sized[0][0])) is not None:
        name, root, limit = sized[0]
        plant(CARRIED, offset(name), *_off_place(nodes, root, limit), on=on)
    else:
        none(CARRIED, "no clip to carry a piece" if sized else
             "no piece of the pack has a root and a size")
    parts = [(name, part.name) for name, piece in pack.pieces.items() for part in piece.parts]
    if parts:
        name, part = parts[0]
        full = node_name(name, part)
        plant(NO_NODE, f"{part_key(pack.name, name, part)} no-node",
              [n for n in nodes if not (n.name == full and n.mesh is not None)])
    else:
        none(NO_NODE, "the pack has no part")
    owned = {node_name(name, part) for name, part in parts}
    first = next((i for i, n in enumerate(nodes) if n.mesh is not None and n.name in owned),
                 next((i for i, n in enumerate(nodes) if n.mesh is not None), None))
    if first is not None:
        renamed = f"{nodes[first].name}_renamed"
        plant(NOT_A_PART, f"{pack.name} {renamed} not-a-part",
              [*nodes[:first], dataclasses.replace(nodes[first], name=renamed), *nodes[first + 1:]])
    else:
        none(NOT_A_PART, "the node table has no mesh node")
    return out


class ExportHygiene:
    name = NAME
    kinds: frozenset[str] = frozenset()  # a pack check: the packed file, not a recipe
    rules = (DUPLICATE, NO_ROOT, PLACE, CARRIED, TURN, SCALE, NO_NODE, NOT_A_PART)

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        return [u for pack_name, nodes in ctx.nodes.items() if (pack := ctx.packs.get(pack_name))
                for u in _plant_units(ctx, pack, nodes)]

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        return _all_findings(ctx, only)

    def coverage(self, ctx: SceneCtx) -> list[str]:
        lines: list[str] = []
        for pack_name, pack in ctx.packs.items():
            if pack_name not in ctx.nodes:
                lines.append(Unmeasured(f"{NAME}: skipped (no node table): {pack_name}"))
                continue
            lines += [Unmeasured(f"{NAME}: skipped (no geometry): {piece_key(pack_name, name)}")
                      for name in pack.pieces if _limit(ctx, pack_name, name) is None]
            if pack.spacing is None:
                lines += [Unmeasured(f"{NAME}: skipped (no layout places it and no clip carries "
                                     f"it): {piece_key(pack_name, name)}")
                          for name in pack.pieces
                          if not _placed(ctx, pack_name, name) and not _carried(ctx, pack_name,
                                                                                name)]
        return lines
