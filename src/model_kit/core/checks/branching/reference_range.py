"""Branching check: reference-range. A grown tree's size and form lie inside its species' cited
ranges.

A result check, and the fit target: it is the one plant check that may be fixed by refitting a
fitted input of the species file. It judges two quantities, each as a share of the tree's height
(the highest limb point, as the grower scales the tree to `height_m`), against the range of the
same key in the species' rules file (`GrowthRules.ranges`, copied into the scene's `rules/`
folder):
- `spread_of_height`: the spread is the forest-inventory crown diameter, the mean of the widest
  width of the crown in plan view (glTF axes: x-z) and its width at right angles to it
  (Schomaker et al. 2007, USDA FS GTR SRS-102, sec 2.3.8.1). The crown is every limb point that
  is not buried (roots), at or above the crown base, and every vertex of every leaf. The
  inventory's rule that leaves out abnormally long one-sided branches is not applied.
- `crown_base_of_height`: the crown base is the height of the lowest live leaf (FIA sec 2.3.2.2:
  "the lowest live foliage of the obvious live crown"). A limb's seat is not used: a second stem
  seated at the soil with leaves only high up would read a crown base of 0. A tree with no leaves has no crown base: that range is not applicable, and the
  spread is then measured on its wood.
- `fork_of_height` is taste-only: no cited numeric definition of a codominant fork exists (Gilman
  2003 gives none). A species file with that range gets a coverage line, no finding.

The rules file is found by the name in the skeleton's `info["rules"]`. The skeleton records the
hashes of the species file and of the kit file it was grown from (`rules_sha256`, `kit_sha256`);
a copy in the scene that differs fails, naming both hashes (items `<pack>:<piece> rules` and
`<pack>:<piece> kit`), and the ranges are then not judged, because they belong to another file.
A skeleton with no hashes (a tree from the first grower or a measured tree) is not applicable; a rules file missing
from the scene is `Unmeasured`. Items are `<pack>:<piece> <range key>`.

Six rules: each end of the spread and of the crown base, the species file and the kit file. The two
ends of a range share its item. Plants, one unit for each rule on each judged piece (never
`_share_findings`, `spread`, `crown_base` or `height`), at `RANGE_PLANT_OVER` past the end of the
range:
- spread over: the crown scaled across x and z about the trunk, by a factor read from the crown
  wood's widest width alone (a lower bound on the spread; height unchanged).
- spread under: every leaf taken off, and the bare wood scaled until its widest width (an upper
  bound on its spread) is under the lower end.
- crown base over: every leaf below the line removed, or, when no leaf sits above it, every leaf
  lifted until the lowest sits on it.
- crown base under: the lowest leaf moved down to the line.
- species file, kit file: the skeleton's hash of that file changed.
A range the species file does not have, a tree with no leaves and a range that starts at 0 are not
applicable, each with a line.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from model_kit.core.checks.branching._pieces import KINDS, Grown, coverage, grown
from model_kit.core.checks.entries import unit
from model_kit.core.grow.mesh import all_leaf_tris
from model_kit.core.grow.rules import GrowthRules, Range
from model_kit.core.grow.skeleton import Skeleton
from model_kit.core.metagate import Finding, PlantUnit, Unmeasured
from model_kit.core.scene import SceneCtx
from model_kit.core.tolerances import RANGE_PLANT_OVER

NAME = "reference-range"
SPREAD, CROWN_BASE, FORK = "spread_of_height", "crown_base_of_height", "fork_of_height"
SPREAD_OVER, SPREAD_UNDER = "spread over", "spread under"
BASE_OVER, BASE_UNDER = "crown base over", "crown base under"
SPECIES_FILE, KIT_FILE = "species file", "kit file"
# What a finding on a file is named: the skeleton's key for its hash, and the rule.
_FILES = {"rules": ("rules_sha256", SPECIES_FILE), "kit": ("kit_sha256", KIT_FILE)}
NO_LEAVES = "no leaves, so no crown base"
FROM_ZERO = "the range starts at 0, and nothing is below it"

# What a piece's rules and hashes say about whether it can be judged.
APPLICABLE, NOT_APPLICABLE, MISSING, STALE = "applicable", "not applicable", "missing", "stale"


# --- the measures ------------------------------------------------------------------------------


def height(sk: Skeleton) -> float:
    """The tree's height: the highest limb point, as the grower scales the tree to `height_m`."""
    return float(sk.pts[:, 1].max())


def crown_base(sk: Skeleton) -> float | None:
    """The height of the lowest live leaf (the inventory's "lowest live foliage of the obvious live
    crown"). None when the tree has no leaves."""
    if not len(sk.host):
        return None
    return float(sk.node[:, 1].min())


# CHOICE: how far inside a polygon of hull points, as a share of the crown's span, a point must lie
# to be dropped: far over the rounding of the test (about 1e-15) and far under a leaf. It decides
# only the speed.
INSIDE_HULL_OF_SPAN = 1e-9


def _leaf_vertices(sk: Skeleton) -> np.ndarray:
    if not len(sk.host):
        return np.zeros((0, 3))
    return all_leaf_tris(sk).reshape(-1, 3)


def _outer(xy: np.ndarray) -> np.ndarray:
    """The (N, 2) points left once those well inside the polygon of the 8 furthest points (along
    the axes and the diagonals) are dropped: none of them is a corner of the hull. A crown has
    hundreds of thousands of leaf corners and about a thousand of these."""
    if len(xy) < 3:
        return xy
    ways = np.array([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]])
    ends = xy[np.argmax(xy @ ways.T, axis=0)]  # counter-clockwise, as the ways are
    margin = INSIDE_HULL_OF_SPAN * float(np.ptp(xy, axis=0).max())
    inside = np.full(len(xy), not np.array_equal(xy.min(axis=0), xy.max(axis=0)))
    for a, b in zip(ends, np.roll(ends, -1, axis=0), strict=True):
        side = b - a
        length = float(np.hypot(*side))
        if length > 0.0:  # one point may be the furthest along two ways
            inside &= (side[0] * (xy[:, 1] - a[1]) - side[1] * (xy[:, 0] - a[0])
                       > margin * length)
    return xy[~inside]


def _hull(xy: np.ndarray) -> np.ndarray:
    """The convex hull of (N, 2) points (Andrew's monotone chain), counter-clockwise."""
    pts = np.unique(_outer(xy), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(order) -> list[int]:
        out: list[int] = []
        for i in order:
            while len(out) >= 2:
                a, b = pts[out[-2]], pts[out[-1]]
                if (b[0] - a[0]) * (pts[i, 1] - a[1]) - (b[1] - a[1]) * (pts[i, 0] - a[0]) > 0.0:
                    break
                out.pop()
            out.append(i)
        return out

    lower, upper = half(range(len(pts))), half(range(len(pts) - 1, -1, -1))
    return pts[lower[:-1] + upper[:-1]]


def crown_wood(sk: Skeleton) -> np.ndarray:
    """(N, 3) the limb points that count toward the crown: not buried (roots), at or above the
    crown base (the soil, for a tree with no leaves)."""
    base = crown_base(sk)
    free = ~np.repeat(sk.buried, np.diff(sk.start))
    return sk.pts[free & (sk.pts[:, 1] >= (0.0 if base is None else base))]


def widest(xy: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(width, a, b): the widest distance between two of the (N, 2) points and its two ends. Width
    0 for fewer than two distinct points."""
    return _widest(_hull(xy))


def _widest(hull: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """`widest`, of the corners of a hull."""
    if len(hull) < 2:
        return 0.0, hull[0] if len(hull) else np.zeros(2), np.zeros(2)
    gaps = hull[:, None, :] - hull[None, :, :]
    d2 = (gaps * gaps).sum(axis=2)
    a, b = np.unravel_index(int(np.argmax(d2)), d2.shape)
    return float(np.sqrt(d2[a, b])), hull[a], hull[b]


def spread(sk: Skeleton) -> float:
    """The crown diameter: the mean of the crown's widest plan-view width and its width at right
    angles to it. 0 when the crown is a point."""
    xy = np.concatenate([crown_wood(sk), _leaf_vertices(sk)])[:, [0, 2]]
    hull = _hull(xy)
    wide, a, b = _widest(hull)
    if not wide > 0.0:
        return 0.0
    along = (b - a) / wide
    across = hull @ np.array([-along[1], along[0]])
    return 0.5 * (wide + float(across.max() - across.min()))


# --- which rules judge a piece -----------------------------------------------------------------


@dataclass(frozen=True)
class Standing:
    """Whether a grown piece can be judged: `kind`, the rules when found, and for a stale piece
    the (what, hash in the skeleton, hash in the scene) of each file that differs."""

    kind: str
    rules: GrowthRules | None = None
    stale: tuple[tuple[str, str, str], ...] = ()


def standing(ctx: SceneCtx, g: Grown) -> Standing:
    info = g.skeleton.info
    if "rules_sha256" not in info or "kit_sha256" not in info:
        return Standing(NOT_APPLICABLE)
    rules = ctx.rules.get(str(info.get("rules")))
    if rules is None:
        return Standing(MISSING)
    stale = tuple((what, str(grown_from), str(now)) for what, grown_from, now in (
        ("rules", info["rules_sha256"], rules.sha256), ("kit", info["kit_sha256"], rules.kit_sha256)
    ) if grown_from != now)
    return Standing(STALE if stale else APPLICABLE, rules, stale)


def _judged(ctx: SceneCtx) -> list[tuple[Grown, GrowthRules]]:
    return [(g, s.rules) for g in grown(ctx) if (s := standing(ctx, g)).kind == APPLICABLE]


# --- the findings ------------------------------------------------------------------------------


def _share_findings(g: Grown, rules: GrowthRules, only) -> list[Finding]:
    sk, found = g.skeleton, []
    top = height(sk)
    for key, value, over, under in ((SPREAD, spread(sk), SPREAD_OVER, SPREAD_UNDER),
                                    (CROWN_BASE, crown_base(sk), BASE_OVER, BASE_UNDER)):
        item, rng = g.item(key), rules.ranges.get(key)
        if rng is None or value is None or not g.wants(only, item):
            continue
        share = value / top
        if not rng.lo <= share <= rng.hi:
            found.append(Finding(NAME, item, f"{share:.4f} of the height ({value:.4f} over "
                                             f"{top:.4f}), outside the cited range {rng.lo} to "
                                             f"{rng.hi} (rows {', '.join(rng.rows)} of "
                                             f"{rules.path.name})",
                                 over if share > rng.hi else under))
    return found


def _stale_findings(g: Grown, stand: Standing, only) -> list[Finding]:
    found = []
    for what, grown_from, now in stand.stale:
        item = g.item(what)
        if g.wants(only, item):
            rule = _FILES[what][1]
            found.append(Finding(NAME, item, f"the {rule} changed since the tree was grown: the "
                                             f"skeleton holds sha256 {grown_from}, the scene's "
                                             f"copy is {now}", rule))
    return found


# --- the plants --------------------------------------------------------------------------------


def _trunk_xz(sk: Skeleton) -> np.ndarray:
    """The x-z of the trunk's base: the thickest rooted limb that does not grow into the soil."""
    trunks = np.flatnonzero(sk.rooted & ~sk.buried)
    if not len(trunks):
        return sk.pts[0, [0, 2]]
    thickest = max(trunks, key=lambda i: float(sk.radii[sk.start[i]]))
    return sk.pts[sk.start[thickest], [0, 2]]


def _scaled(sk: Skeleton, factor: float, centre: np.ndarray) -> Skeleton:
    """The crown scaled across x and z about `centre`; y, the radii and the blades' frames keep."""
    def across(a: np.ndarray) -> np.ndarray:
        out = np.array(a)
        out[:, [0, 2]] = centre + (a[:, [0, 2]] - centre) * factor
        return out
    return dataclasses.replace(sk, pts=across(sk.pts), node=across(sk.node), base=across(sk.base))


def _no_range(rules: GrowthRules, key: str) -> str:
    """Why a range that the species file does not have is not judged."""
    return f"{rules.path.name} has no {key} range"


def _spread_units(g: Grown, rules: GrowthRules, ctx: SceneCtx) -> list[PlantUnit]:
    """The crown widened across x and z about the trunk. The spread is the mean of the widest width
    and the width across it, so at least half the widest width of the crown wood (the hull of
    the wood and the blades only widens it); scaling the wood by `f` scales that width by `f`. So
    `f` = 2 x `RANGE_PLANT_OVER` x the range's upper end of the height over the wood's width puts the
    spread over the range, whatever the blades add. A crown of one spot cannot be widened by
    scaling: the unit holds no candidate, and the gate stops unless the real run already
    reports it."""
    sk, rng = g.skeleton, rules.ranges.get(SPREAD)
    if rng is None:
        return [PlantUnit(g.item(SPREAD), (), not_applicable=_no_range(rules, SPREAD),
                          rules=(SPREAD_OVER, SPREAD_UNDER))]
    # The tree's top below is a deliberate copy of `height` (here and in `_bare_units`), so a
    # blinded `height` cannot move the plant (the guard refuses the original).
    item = g.item(SPREAD)
    wide, _, _ = widest(crown_wood(sk)[:, [0, 2]])
    if not wide > 0.0:
        return [unit(item, [], rule=SPREAD_OVER), _narrow_unit(g, rules, ctx)]
    factor = 2.0 * RANGE_PLANT_OVER * rng.hi * float(sk.pts[:, 1].max()) / wide
    moved = _scaled(sk, factor, _trunk_xz(sk))
    return [unit(item, [("too wide", g.with_skeleton(ctx, moved))], rule=SPREAD_OVER),
            _narrow_unit(g, rules, ctx)]


def _narrow_unit(g: Grown, rules: GrowthRules, ctx: SceneCtx) -> PlantUnit:
    """The bare wood drawn in about the trunk. The spread is a mean of two widths of the crown and
    neither is over its widest, so the wood is scaled until that is under the range's lower end.
    The leaves go: blades keep their size and could hold the spread up."""
    sk, rng, item = g.skeleton, rules.ranges[SPREAD], g.item(SPREAD)
    if not rng.lo > 0.0:
        return PlantUnit(item, (), not_applicable=FROM_ZERO, rules=(SPREAD_UNDER,))
    bare = _with_leaves(sk, np.zeros(len(sk.host), dtype=bool))
    wide, _, _ = widest(crown_wood(bare)[:, [0, 2]])
    goal = rng.lo / RANGE_PLANT_OVER * float(sk.pts[:, 1].max())
    moved = _scaled(bare, min(1.0, goal / wide) if wide > 0.0 else 1.0, _trunk_xz(sk))
    return unit(item, [("too narrow", g.with_skeleton(ctx, moved))], rule=SPREAD_UNDER)


def _with_leaves(sk: Skeleton, keep: np.ndarray) -> Skeleton:
    """The skeleton with only the leaves of the mask."""
    return dataclasses.replace(
        sk, host=sk.host[keep], leaf_t=sk.leaf_t[keep], node=sk.node[keep], base=sk.base[keep],
        mid=sk.mid[keep], across=sk.across[keep], normal=sk.normal[keep], length=sk.length[keep],
        petiole=sk.petiole[keep], shade=sk.shade[keep])


def _bare_units(g: Grown, rules: GrowthRules, ctx: SceneCtx) -> list[PlantUnit]:
    """The crown base past each end of its range. Over: no leaf below the line, the leaves below it
    removed; or, if every leaf is below it, all leaves lifted until the lowest sits on it. Under:
    the lowest leaf moved down to the line."""
    sk, rng, item = g.skeleton, rules.ranges.get(CROWN_BASE), g.item(CROWN_BASE)
    if rng is None:
        return [PlantUnit(item, (), not_applicable=_no_range(rules, CROWN_BASE),
                          rules=(BASE_OVER, BASE_UNDER))]
    if not len(sk.host):
        return [PlantUnit(item, (), not_applicable=NO_LEAVES, rules=(BASE_OVER, BASE_UNDER))]
    top, heights = float(sk.pts[:, 1].max()), sk.node[:, 1]
    line = RANGE_PLANT_OVER * rng.hi * top
    over = []
    keep = heights >= line  # the crown base is the lowest leaf: strip every leaf below
    if keep.any():
        over.append(("bare below", g.with_skeleton(ctx, _with_leaves(sk, keep))))
    if (up := line - float(heights.min())) > 0.0:
        over.append(("lifted", g.with_skeleton(ctx, _raised(sk, np.full(len(heights), up)))))
    units = [unit(item, over, rule=BASE_OVER)]
    if not rng.lo > 0.0:
        return [*units, PlantUnit(item, (), not_applicable=FROM_ZERO,
                                  rules=(BASE_UNDER,))]
    down = np.zeros(len(heights))
    lowest = int(np.argmin(heights))
    down[lowest] = min(0.0, rng.lo / RANGE_PLANT_OVER * top - float(heights[lowest]))
    return [*units, unit(item, [("a leaf too low", g.with_skeleton(ctx, _raised(sk, down)))],
                         rule=BASE_UNDER)]


def _raised(sk: Skeleton, by: np.ndarray) -> Skeleton:
    """The skeleton with each leaf moved up by its entry of `by`."""
    up = np.column_stack([np.zeros(len(by)), by, np.zeros(len(by))])
    return dataclasses.replace(sk, node=sk.node + up, base=sk.base + up)


def _file_units(g: Grown, ctx: SceneCtx) -> list[PlantUnit]:
    """The hash the skeleton holds of each file, changed: a tree grown from another copy of it."""
    info = g.skeleton.info
    return [unit(g.item(what), [("grown from another file", g.with_skeleton(
        ctx, dataclasses.replace(g.skeleton, info={**info, key: f"not {info[key]}"})))], rule=rule)
        for what, (key, rule) in _FILES.items()]


class ReferenceRange:
    name = NAME
    kinds: frozenset[str] = KINDS
    scope = "piece"
    rules = (SPREAD_OVER, SPREAD_UNDER, BASE_OVER, BASE_UNDER, SPECIES_FILE, KIT_FILE)

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        return [u for g, rules in _judged(ctx)
                for u in (*_spread_units(g, rules, ctx), *_bare_units(g, rules, ctx),
                          *_file_units(g, ctx))]

    def measured(self, ctx: SceneCtx) -> set[str]:
        """The tube and leaf parts of each judged piece: its limbs and leaves are read."""
        return {part for g, _ in _judged(ctx) for part in g.limb_parts() | g.leaf_parts()}

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        found = []
        for g in grown(ctx, only):
            stand = standing(ctx, g)
            if stand.kind == APPLICABLE and stand.rules is not None:
                found += _share_findings(g, stand.rules, only)
            elif stand.kind == STALE:
                found += _stale_findings(g, stand, only)
        return found

    def coverage(self, ctx: SceneCtx) -> list[str]:
        lines = coverage(ctx, NAME)
        for g in grown(ctx):
            stand = standing(ctx, g)
            if stand.kind == NOT_APPLICABLE:
                lines.append(f"{NAME}: not applicable (no rules hashes in the skeleton, so it "
                             f"was not grown by the bud grower): {g.key}")
            elif stand.kind == MISSING:
                lines.append(Unmeasured(f"{NAME}: skipped (rules file "
                                        f"{g.skeleton.info.get('rules')!r} is not in the scene's "
                                        f"rules/ folder): {g.key}"))
            elif stand.rules is not None:
                lines += _range_lines(g, stand.rules)
        return lines


def _range_lines(g: Grown, rules: GrowthRules) -> list[str]:
    lines = []
    if FORK in rules.ranges:
        lines.append(f"{NAME}: not judged (taste-only, no cited codominant definition): "
                     f"{g.item(FORK)}")
    for key in (SPREAD, CROWN_BASE):
        rng: Range | None = rules.ranges.get(key)
        if rng is None:
            lines.append(f"{NAME}: not judged ({_no_range(rules, key)}): "
                         f"{g.item(key)}")
        elif key == CROWN_BASE and crown_base(g.skeleton) is None:
            lines.append(f"{NAME}: not applicable ({NO_LEAVES}): {g.item(key)}")
    return lines
