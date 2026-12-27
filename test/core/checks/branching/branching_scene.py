"""Grown scenes for the branching check tests: a small hand-made tree, the sweep of redbuds, and
a scene that holds any skeleton as a branching piece beside one assembly piece."""

from __future__ import annotations

import dataclasses
from functools import cache
from pathlib import Path

import numpy as np

from model_kit.core.checks.branching._pairs import placements
from model_kit.core.grow.buds import grow_buds
from model_kit.core.grow.cards import card_dials, card_parts
from model_kit.core.grow.mesh import grown_parts, leaf_lean, leaf_part_name, needs_sight
from model_kit.core.grow.rules import KIT_RULES, load_rules
from model_kit.core.grow.skeleton import (
    CONE,
    DOME,
    MESH_VERSION,
    Skeleton,
    check_skeleton,
    limb_at,
    unit,
)
from model_kit.core.manifest import Frame, Listed, Pack, Part, Piece, Recipe, View
from model_kit.core.scene import PieceGeom, SceneCtx, piece_key
from model_kit.core.sight import Sight, sight_for
from model_kit.core.units import Style

from ...shapes import block
from ..piece_scenes import caught

REPO = Path(__file__).resolve().parents[4]
UPM = 0.5
# The style's dial: the thinnest tube measured on a built tree, 9 mm radius, in metres.
MIN_THICKNESS_M = 0.018
STYLE = Style(units_per_metre=UPM, page_camera={}, dials={"min_thickness": MIN_THICKNESS_M})
PACK, PIECE, BOX = "grove", "Tree", "Crate"
UP = np.array([0.0, 1.0, 0.0])

SWEEP_SEEDS = range(1, 9)


# --- the bud grower's sweep --------------------------------------------------------------------

GROW_FIXTURES = REPO / "test" / "core" / "grow" / "fixtures"
BUD_SPECIES = ("tiny-buds", "tiny-spiral")  # two-ranked with no terminal bud; spiral with one
# The tiny species cite heights 0.5 to 1.5 m (`age.height_points`): both ends and the middle.
BUD_SWEEP_M = (0.5, 1.0, 1.5)
BUD_SWEEP_LITE_M = 1.5


@cache
def bud_rules(species: str):
    return load_rules(GROW_FIXTURES / f"{species}.rules.json", kit=KIT_RULES)


# The shipped species at their bars' lite heights and nearest lite views, at seeds the bars do not
# use. Redbud 5 and 12 are trees whose axes all clear the soil while a low limb's wood, once
# thick, would not.
SHIPPED = {"redbud": (REPO / "bars" / "02-redbud" / "redbud.rules.json", 5.0, View(20.0, "lite")),
           "sweetgum": (REPO / "bars" / "04-sweetgum" / "sweetgum.rules.json", 3.17,
                        View(15.0, "lite"))}
SHIPPED_SEEDS = (5, 12)


@cache
def shipped_lite(species: str, seed: int) -> Skeleton:
    path, height_m, _ = SHIPPED[species]
    return grow_buds(load_rules(path, kit=KIT_RULES), piece=PIECE, height_m=height_m, seed=seed,
                     lite=True, units_per_metre=UPM)


@cache
def bud_tree(species: str, seed: int, height_m: float, lite: bool = False) -> Skeleton:
    return grow_buds(bud_rules(species), piece=PIECE, height_m=height_m, seed=seed, lite=lite,
                     units_per_metre=UPM)


def bud_sweep_cases() -> list[tuple[str, int, float, bool]]:
    """(species, seed, height in metres, lite) for the bud grower's sweep: each tiny species,
    seeds 1 to 8, at each sweep height full and at the tallest lite."""
    full = [(sp, s, h, False) for sp in BUD_SPECIES for h in BUD_SWEEP_M for s in SWEEP_SEEDS]
    return full + [(sp, s, BUD_SWEEP_LITE_M, True) for sp in BUD_SPECIES for s in SWEEP_SEEDS]


def bud_case_label(species: str, seed: int, height_m: float, lite: bool) -> str:
    return f"{species} seed {seed} {height_m} m{' lite' if lite else ''}"


def bud_sweep_trees() -> list[tuple[str, Skeleton]]:
    return [(bud_case_label(*case), bud_tree(*case)) for case in bud_sweep_cases()]


@cache
def bud_ctx(species: str, seed: int, height_m: float, lite: bool = False) -> SceneCtx:
    return grown_ctx(bud_tree(species, seed, height_m, lite))


# --- a small hand-made tree --------------------------------------------------------------------

LEVELS = ("Trunk", "Leaders", "Branches", "Twigs")
SHADES = ("Leaf",)
HEART = np.array([[0.0, 0.07], [0.44, 0.08], [0.42, 0.52], [0.0, 1.0], [-0.42, 0.52],
                  [-0.44, 0.08]])


@dataclasses.dataclass
class Limb:
    id: str
    level: int
    parent: int
    t: float
    pts: np.ndarray
    radii: np.ndarray
    tip: int = CONE
    rooted: bool = False
    buried: bool = False


def line(p0, d, length: float, n: int = 4) -> np.ndarray:
    """n + 1 points from p0 along d."""
    return np.asarray(p0, float) + unit(np.asarray(d, float))[None] * np.linspace(0, length,
                                                                                  n + 1)[:, None]


def seat(limbs: list[Limb], parent: int, t: float) -> np.ndarray:
    return limb_at(limbs[parent].pts, limbs[parent].radii, t)[0]


def small_limbs() -> list[Limb]:
    """A trunk with one root, two leaders from one seat, a branch and a twig."""
    s30, c30 = np.sin(np.radians(30)), np.cos(np.radians(30))
    limbs = [Limb("trunk", 0, -1, 0.0, line((0, -0.03, 0), UP, 1.03), np.linspace(0.04, 0.03, 5),
                  tip=DOME, rooted=True)]
    limbs.append(Limb("root.0", 0, 0, 0.12, line(seat(limbs, 0, 0.12), (1, -0.4, 0), 0.3),
                      np.linspace(0.024, 0.009, 5), buried=True))
    top = seat(limbs, 0, 0.97)
    limbs.append(Limb("leader.0", 1, 0, 0.97, line(top, (-s30, c30, 0), 0.8, 6),
                      np.linspace(0.022, 0.008, 7)))
    limbs.append(Limb("leader.1", 1, 0, 0.97, line(top, (s30, c30, 0), 0.8, 6),
                      np.linspace(0.022, 0.008, 7)))
    limbs.append(Limb("branch.0", 2, 2, 0.5, line(seat(limbs, 2, 0.5), (-1, 0.3, 0.2), 0.4, 5),
                      np.linspace(0.012, 0.006, 6)))
    limbs.append(Limb("twig.0", 3, 4, 0.6, line(seat(limbs, 4, 0.6), (-0.3, 0.6, 0.8), 0.15),
                      np.linspace(0.0055, 0.0045, 5)))
    return limbs


def _across(d: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """A unit vector across d: across ref, or across X when d runs along ref."""
    side = np.cross(ref, d)
    if np.linalg.norm(side) < 1e-6:
        side = np.cross([1.0, 0.0, 0.0], d)
    return unit(side)


def small_leaves(limbs: list[Limb]) -> list[dict]:
    """Three leaves: two on the twig, one on the second leader."""
    out = []
    for n, (host, t) in enumerate(((5, 0.5), (5, 0.9), (3, 0.8))):
        q, r, d = limb_at(limbs[host].pts, limbs[host].radii, t)
        side = _across(d, UP) * (1 if n % 2 == 0 else -1)
        length = 0.06
        petiole = 0.5 * r + 0.2 * length
        pet = unit(side + 0.35 * d - 0.2 * UP)
        mid = unit(side + 0.45 * d - 0.3 * UP)
        across = _across(mid, UP)
        out.append({"host": host, "leaf_t": t, "node": q, "base": q + pet * petiole, "mid": mid,
                    "across": across, "normal": unit(np.cross(across, mid)), "length": length,
                    "petiole": petiole, "shade": 0})
    return out


def make_skeleton(limbs: list[Limb], leaves: list[dict], *, lite: bool = False,
                  levels=LEVELS) -> Skeleton:
    sizes = [len(limb.pts) for limb in limbs]

    def col(key, shape=(-1,), dtype=float):
        return np.array([leaf[key] for leaf in leaves], dtype=dtype).reshape(shape)

    sk = Skeleton(
        level_names=tuple(levels),
        limb_id=np.array([limb.id for limb in limbs], dtype=str),
        level=np.array([limb.level for limb in limbs], dtype=int),
        parent=np.array([limb.parent for limb in limbs], dtype=int),
        t=np.array([limb.t for limb in limbs], dtype=float),
        tip=np.array([limb.tip for limb in limbs], dtype=int),
        rooted=np.array([limb.rooted for limb in limbs], dtype=bool),
        buried=np.array([limb.buried for limb in limbs], dtype=bool),
        start=np.concatenate([[0], np.cumsum(sizes)]).astype(int),
        pts=np.concatenate([limb.pts for limb in limbs]).astype(float),
        radii=np.concatenate([limb.radii for limb in limbs]).astype(float),
        host=col("host", dtype=int), leaf_t=col("leaf_t"), node=col("node", (-1, 3)),
        base=col("base", (-1, 3)), mid=col("mid", (-1, 3)), across=col("across", (-1, 3)),
        normal=col("normal", (-1, 3)), length=col("length"), petiole=col("petiole"),
        shade=col("shade", dtype=int),
        shades=SHADES, sides=np.array([8, 6, 5, 4, 3][:len(levels)], dtype=int), outline=HEART,
        fold=0.1, blade_centre=np.array([0.0, 0.45, 0.02]), petiole_width=0.002,
        petiole_tip=0.07, lite=lite,
        info={"piece": PIECE},
    )
    check_skeleton(sk, "test skeleton")
    return sk


def small_tree() -> Skeleton:
    limbs = small_limbs()
    return make_skeleton(limbs, small_leaves(limbs))


def v2_skeleton(limbs: list[Limb], leaves: list[dict] | None = None) -> Skeleton:
    """A buds-v2 skeleton made by hand: it takes its tube sides from the piece's view when meshed,
    and `Skeleton.sides` is 0 as the grower leaves it."""
    sk = make_skeleton(limbs, leaves or [])
    return dataclasses.replace(sk, sides=np.zeros(len(sk.level_names), dtype=int),
                               info={**sk.info, "mesh": MESH_VERSION})


def tube_skeleton(radius: float, length: float = 0.5) -> Skeleton:
    """A buds-v2 skeleton of one straight, untapered tube of `radius` standing on the ground."""
    return v2_skeleton([Limb("trunk", 0, -1, 0.0, line((0, 0, 0), UP, length, 4),
                             np.full(5, radius), tip=CONE, rooted=True)])


def with_pts(sk: Skeleton, pts: np.ndarray, **changes) -> Skeleton:
    """A copy of sk with new limb points (and any other field changes)."""
    return dataclasses.replace(sk, pts=np.asarray(pts, float), **changes)


# --- the scene ---------------------------------------------------------------------------------


def _listed_and_parts(sk: Skeleton, parts: dict[str, np.ndarray]):
    listed, part_rows = [], []
    for li, name in enumerate(sk.level_names):
        if name not in parts:
            continue
        idx = np.flatnonzero(sk.level == li)
        smallest = min(float(sk.limb_radii(int(i)).min()) for i in idx)
        listed.append(Listed(name.lower(), f"{name} of the test tree", "test", 2 * smallest / UPM,
                             None))
        part_rows.append(Part(name, name.lower(), "tube", None, name, "solid", (), None))
    for shade in sk.shades:
        name = leaf_part_name(shade)
        if name not in parts:
            continue
        listed.append(Listed(name.lower(), f"{shade} leaves", "test", 0.0, None))
        part_rows.append(Part(name, name.lower(), "leaf", None, name, "skip_outline", (), None))
    return tuple(listed), tuple(part_rows)


def _piece(name: str, kind: str, listed, parts) -> Piece:
    return Piece(name=name, frame=Frame("gltf", "centre of the base"), recipe=Recipe(kind, "test"),
                 listed=listed, parts=parts, uses=(), holds=(), seats=(), mounts=(),
                 done="A test piece.", size_class="piece", measured={}, rig=None)


def grown_ctx(sk: Skeleton | None, *, parts: dict[str, np.ndarray] | None = None,
              listed_from: Skeleton | None = None, sight: Sight | None = None) -> SceneCtx:
    """A scene: pack `grove` with the branching piece `Tree` (the skeleton's parts, or `parts`)
    and the assembly piece `Crate`. `sk` None leaves the skeleton out. A grown skeleton takes its
    tube sides from `sight`; with none given, `Tree` declares `TREE_VIEW`, the style a crease
    angle, and the sight is that view's. A skeleton of the original mesh needs none."""
    source = listed_from or sk
    seen = sight is None and needs_sight(source)
    style, view = (VIEWED_STYLE, TREE_VIEW) if seen else (STYLE, None)
    if seen:
        sight = tree_sight()
    grown = grown_parts(source, sight)
    shipped = grown if parts is None else parts
    listed, part_rows = _listed_and_parts(source, grown)
    crate_rows = (Listed("board", "Board", "test", 0.01, None),)
    crate_parts = (Part("box", "board", "box", None, "box", "solid", (), None),)
    tree = dataclasses.replace(_piece(PIECE, "branching", listed, part_rows), view=view)
    pack = Pack(PACK, UPM, {PIECE: tree,
                            BOX: _piece(BOX, "assembly", crate_rows, crate_parts)})
    return SceneCtx(
        style=style, packs={PACK: pack}, clips={},
        pieces={piece_key(PACK, PIECE): PieceGeom(PIECE, dict(shipped)),
                piece_key(PACK, BOX): PieceGeom(BOX, {"box": block(0.1, 0.1)})},
        samples={}, rigs={}, rig_of_clip={},
        skeletons={} if sk is None else {piece_key(PACK, PIECE): sk},
    )


VIEWED_STYLE = dataclasses.replace(STYLE, dials={**STYLE.dials, "edges": {
    "outline": None, "crease_deg": 35.0, "crease_why": "the test style's shading angle"}})
VIEW = View(1.0, "a test tree, seen from a metre")
TREE_VIEW = View(5.0, "a test tree, seen from the path beside it")


def tree_sight() -> Sight:
    """The sight `grown_ctx` meshes a grown skeleton with."""
    piece = dataclasses.replace(_piece(PIECE, "branching", (), ()), view=TREE_VIEW)
    return sight_for(piece, VIEWED_STYLE, UPM)


def viewed_ctx(sk: Skeleton, *, meshed_with: Sight | None = None, view: View | None = VIEW
               ) -> SceneCtx:
    """The scene of `grown_ctx` for a skeleton that needs a sight: the piece declares `view` (none
    leaves it unseen), the style a crease angle, and the shipped parts are meshed with the sight
    that view gives, or with `meshed_with`."""
    piece = dataclasses.replace(_piece(PIECE, "branching", (), ()), view=view)
    sight = meshed_with or sight_for(piece, VIEWED_STYLE, UPM)
    ctx = grown_ctx(sk, sight=sight)
    pack = ctx.packs[PACK]
    seen = dataclasses.replace(pack.pieces[PIECE], view=view)
    return dataclasses.replace(ctx, style=VIEWED_STYLE, packs={
        PACK: dataclasses.replace(pack, pieces={**pack.pieces, PIECE: seen})})


# --- a card copy of a grown tree ---------------------------------------------------------------

CARD = "Tree_Cards"
CARDS_PART = "Cards_Leaf"
CARD_VIEW = View(10.0, "a test tree, seen from the path ten metres away")
CARD_STYLE = dataclasses.replace(VIEWED_STYLE, dials={**VIEWED_STYLE.dials, "leaves": {
    "normal_lean": 0.8, "centre_drop": 0.35, "why": "a test lean"}, "cards": {
    "ball_m": 0.5, "normal_mix": 0.5, "sky": 3.0, "why": "a test budget, not measured"}})


def card_ctx(sk: Skeleton, *, style: Style = CARD_STYLE) -> SceneCtx:
    """The scene of `grown_ctx` plus `Tree_Cards`, a card copy of `Tree`: it shares the tree's
    skeleton (`cards_of`), declares a view, is not outlined, and ships `card_parts`' output."""
    base = grown_ctx(sk)
    pack = base.packs[PACK]
    probe = dataclasses.replace(_piece(CARD, "branching", (), ()), view=CARD_VIEW, outlined=False)
    parts, _ = card_parts(sk, sight_for(probe, style, UPM), card_dials(style), UPM,
                          leaf_lean(style))
    wood = {name: tris for name, tris in parts.items() if name != CARDS_PART}
    listed, rows = _listed_and_parts(sk, wood)
    listed += (Listed("cards_leaf", "Leaf cards", "test", 0.0, None),)
    rows += (Part(CARDS_PART, "cards_leaf", "leaf", None, CARDS_PART, "skip_outline", (), None),)
    card = dataclasses.replace(_piece(CARD, "branching", listed, rows), view=CARD_VIEW,
                               outlined=False, outlined_why="cards draw no lines", cards_of=PIECE)
    key = piece_key(PACK, CARD)
    return dataclasses.replace(
        base, style=style, packs={PACK: dataclasses.replace(pack, pieces={**pack.pieces,
                                                                         CARD: card})},
        pieces={**base.pieces, key: PieceGeom(CARD, dict(parts))},
        skeletons={**base.skeletons, key: sk})


def card_item(rest: str) -> str:
    return f"{piece_key(PACK, CARD)} {rest}"


def item(rest: str) -> str:
    return f"{piece_key(PACK, PIECE)} {rest}"


# --- check helpers -----------------------------------------------------------------------------


def findings(check, ctx, only=None):
    return check.run(ctx) if only is None else check.run(ctx, only=only)


def plants_caught(check, ctx) -> list[tuple[str, bool]]:
    """(label, caught) for each plant unit that applies: the label of its first plant, caught when
    some plant is (the run on its scope names its item and rule). A unit with no plant reads
    ("no plant: <item>", False), as it stops the gate."""
    out = []
    for planted in check.plants(ctx):
        if not planted.not_applicable:
            plants = planted.candidates if planted.dummy is None else (*planted.candidates, planted.dummy)
            out.append((plants[0].label if plants else f"no plant: {planted.item}",
                        any(caught(check, p) for p in plants)))
    return out


def place_pair(sk: Skeleton, x: int, y: int, share: float) -> Skeleton | None:
    """The best of `_pairs.placements`, or None when there is none."""
    return next(placements(sk, x, y, share), None)


def limb_index(sk: Skeleton, name: str) -> int:
    return int(np.flatnonzero(sk.limb_id == name)[0])


def moved_limb(sk: Skeleton, name: str, pts: np.ndarray) -> Skeleton:
    """A copy of sk with one limb's points replaced (same count)."""
    i = limb_index(sk, name)
    new = np.array(sk.pts, dtype=float)
    new[sk.start[i]:sk.start[i + 1]] = pts
    return with_pts(sk, new)


def tiny_ctx() -> SceneCtx:
    """A bud-grown scene for a check's clean-pass and plants tests: tiny spiral, seed 1, 1.5 m."""
    return bud_ctx("tiny-spiral", 1, 1.5)
