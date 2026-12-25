"""Check seam-jump: the baked light does not step across a lightmap seam by more than the bend explains.

Principle: the irradiance on a surface follows its normal through Lambert's cosine law. Light of
radiance `L(w)` arriving from directions `w` gives a surface of normal `n` the irradiance
`E(n) = integral of L(w) max(0, n . w) dw`. So where the normal has no step the light has none,
and where the normal bends the light can step only as far as the bend allows. A larger step at a
lightmap seam, where the unwrap cuts the surface into islands, is the unwrap's fault (an island
the bake lit differently, a margin read the wrong way), not the light's.

The allowance, from Lambert's law. `max(0, x)` changes by no more than `x` does, and
`|n_a . w - n_b . w| <= |n_a - n_b|` for a unit direction `w` (Cauchy-Schwarz), so
`|E_a - E_b| <= |n_a - n_b| x integral of L(w) dw` over the directions either side faces. For
light that arrives near the normal that integral is about the irradiance itself, so the step is at
most about `|n_a - n_b| x E`: the **allowance** is `bend x max(|v_a|, |v_b|)`, per channel, where
`bend` is `|n_a - n_b|` and `v` is each side's light at the edge (below). A seam on a flat surface
gets almost none; a seam at a real corner gets about the full light. Two consequences:

- A seam whose `bend` is 1 or more (its sides 60 degrees or more apart) cannot step past its
  allowance whatever the light, because light is never negative, so `|v_a - v_b| <= max(|v_a|,
  |v_b|)`. It needs no read, and an unreadable one is not counted as unread. Where only the
  picture's bend (below) reaches 1, `coverage` counts the seam as too coarse to judge.
- The bound is exact for light along the normal. For one light `theta` off the normal the step can
  reach `tan(theta)` times the allowance, so a bent seam under grazing light (more than 45 degrees
  off) could step past it by a real light change. The bake records its lamps, so their part of
  the step is computed (below); what is left of that caveat is the bounced light's.

The lamps' allowance. A layer whose picture holds its lamps' direct light (every layer of a
`full` bake, and an `indirect` bake's `full_layers`) and whose record lists them adds what they
can explain. `core.lamp_light.samples` splits each lamp, seen from the edge's middle, into
pieces `i` with direction `w_i` and light `L_i` (in the picture's unit, Cycles' own light law;
`test/blender/test_lamp_light.py` checks it against bakes). On a side of normal `n_s` a piece
gives `L_i c_s,i`, `c_s,i = max(0, n_s . w_i)`, if it reaches the edge. With `m_i` in [0, 1] how
much of piece `i` reaches the edge (the same on both sides: they meet there), and `r_s` the rest
(bounced light, and light no lamp record holds), each side's light is

    v_s = sum_i m_i L_i c_s,i + r_s

and the step is at most `sum_i m_i L_i |c_a,i - c_b,i| + bend x r_s`, taking today's bound for the
rest. Written with `r_s = v_s - sum_i m_i L_i c_s,i`, that is

    bend x v_s + sum_i m_i L_i (|c_a,i - c_b,i| - bend x c_s,i)

The rest is light, so it is never negative: `r_k >= 0` on each side `k`, so the lamps give a side
no more than it holds, `sum_i m_i L_i c_k,i <= v_k`. The limit takes the edge's noise and error
threshold on top (`v_k + threshold`), so the picture's noise cannot trim a wholly seen lamp. For
each `s` the lamp sum is then the most that `0 <= m_i <= 1` can give under that limit: a
fractional knapsack (Dantzig 1957), filled in order of gain `L_i max(0, |c_a,i - c_b,i| - bend x
c_s,i)` per cost `L_i c_k,i`, a piece of no cost taken whole (`_knapsack`). Both sides' limits
hold at once; each alone gives a true bound, so the smaller of the two is one too (it can be
over the most both together allow, never under it). So, per channel, with `K_s` that smaller
sum, the allowance is the larger of today's and

    max over s of [ bend x v_s + K_s ]

Each channel is bounded alone, though a piece reaches the edge alike in all three: that too can
only raise the bound. At a bend of 0 the allowance stays 0: two normals one rounding apart are
one surface, and no lamp steps across it. A seam with a bend of 1 or more needs no lamp term,
since today's allowance is already at least the brighter side's light. `n_a` and `n_b` are the
normals the bend was taken from (`Reads.normals`: the corner pair at the end whose gap is the
corner bend, or the picture's extrapolated normals, made unit length, where the picture's bend
is the larger), and the lamp is seen from the edge's middle (an edge is far shorter than its
distance to a lamp). A lamp whose `glow` names the part does not light it. A layer with no lamp
record keeps today's allowance, and so does a sky (hemisphere) light: `lamp_light` gives it no
pieces, so its direct light counts in the rest. The one approximation left is today's: the
rest steps by at most `bend x r_s`, exact for light along the normal, so bounced light, or a
sky's direct light, that grazes a bent seam can still step it past the line.

What the lamps can hide, at a real crease: an island lit wrong by less than what some share of
the lamps, with no side given more lamp light than it holds, and the bend's share of the rest
could make. Where part of a lamp lies behind one side's horizon, that part lights the other side
alone, so any step up to its light there is real light. Where a lamp stands wholly behind one
side, the lit side may be the brighter by any amount up to all the lamp gives it: a lit island
too bright is found only once it holds more than the whole unblocked lamp gives it and the bend
allows of the rest. A flat seam hides nothing new.

A **seam edge** is a mesh edge that lies inside one part, whose two triangles map to different
lightmap UV. The check welds a part's corners by position (to one millionth of the part's extent),
so two triangles share an edge when two corners match. The edge is a seam when the UV of either
shared corner differs between the two triangles. Every seam edge is judged. Its `bend` is the
larger, over its two shared corners, of the distance between the two sides' unit vertex normals
(world frame), and 0 when at both corners the two normals are one surface within the file's
own precision (`same_normal`): the **corner bend**, the least a seam's bend can be. The bend the
check uses also counts the picture's (below). Two sources of error count, and nothing else:

- The exporter rounds each normal component to `NORMAL_DIGITS` decimals and normalises, so an
  exported normal lies within `sqrt(3) / 2 x 10^-NORMAL_DIGITS` of the normal it was given
  (normalising moves it no farther), and two exported normals of one normal differ by up to
  `SAME_NORMAL = sqrt(3) x 10^-NORMAL_DIGITS`.
- Blender computes a face's normal from its corners, which it holds in float32, as the .glb
  does. A corner is off by up to `sqrt(3) / 2 x eps x m` (`eps` = 2^-23, `m` the face's largest
  coordinate magnitude in its mesh's frame), and that tilts the normal by up to `k x` that over
  the smallest distance between two of the face's `k` corners (`normal_noise`). A tiny face far from its mesh's
  origin, like a decal 0.2 mm across 0.8 m out, tilts by about 1e-3: a flat surface whose
  facets' normals differ by that much is still flat.

Rotation keeps these distances; a non-uniform scale on a node does not, and the rule ignores it.
The bake's unwrap (`blender/bake_render.py`, `smooth_corners`) joins faces into one region by this
same function. It reads polygons where the check reads their triangles: a triangle has no more
corners, no larger coordinate and no shorter corner distance than its polygon, so the check's
bound is never looser than the unwrap's, and the unwrap cuts no seam that the check calls flat
except where it must (a tube's one cut, a fallback unwrap's own islands). Edges between different parts are never compared, and a triangle with zero lightmap
area (a face no camera sees) takes no part: a seam touching one is not sampled.

An **island** is a connected lightmap region of one part: the triangles of area joined through
shared edges whose UV agree on both sides. A texel is **covered** by an island when its centre lies
inside, or on the edge of, one of the island's triangles (the bake's own coverage rule, rasterised
by `bake_data.texels`). A texel two islands of the part both cover belongs to neither.

For each seam edge and each layer whose picture is loaded, each side's light AT the edge is
estimated from the picture at 5 points along the edge (at 1/10, 3/10, 5/10, 7/10 and 9/10 of its
length). Each point is read inside its own side, at depth `d` and `2 d` texels along the inward
perpendicular (bilinear), and extrapolated to the edge: `v_edge = 2 v(d) - v(2 d)`. A light that
changes linearly across the seam gives the same `v_edge` as a read on the edge, so a smooth gradient
is not mistaken for a step. Light is never negative (irradiance is an integral of radiance, which is
at least 0), so `v_edge` is held at 0 or above, channel by channel. Where the light climbs ever
faster away from the edge, as it does out of a dark crease, the straight line through the two reads
passes below 0 at the edge. The true value there is at least 0, so at each point 0 is nearer to it
than the negative number. The hold does not know the true value: it lies between 0 and the near read
`v(d)`, as the light climbs away from the edge. So a seam that passes with the hold, but would not if
a held side had the most light of that range (`_most_sides`), is not judged, and `coverage` counts it
as `Unmeasured`: a wrongly black island beside light that climbs steeply from a low level is never
passed in silence.

A read counts only when all 4 of its bilinear taps are covered by its side's own island: the margin
outside an island is the bake's fill, not the surface's light, and a read that crosses into the next
triangle of the same island is still the same surface. For each side and point, `d` is the first of `INSETS`
(0.5 to 1.5 texels, nearest first) whose two reads both count. A point counts when both sides have
one; the two sides' `v_edge` are subtracted and averaged over the points that count; the edge's step
is the RMS over the three channels of that mean difference, the same RMS the bake records its noise
in. Each side's `v` is the mean, over the same points, of its own `v_edge`, and the allowance is the
channel RMS of `bend x max(|v_a|, |v_b|)` (or the lamps' allowance above). An edge with no point
that counts cannot be read: its island is too thin there for two reads inside it. It is not judged,
and `coverage` names the part and how many of its seam edges with a bend under 1 could not be read,
as an `Unmeasured` line, so the run is partial: an unreadable seam is an unwrap problem the gate
must not hide.

The picture's bend. The light is not read at the edge but at depth `d` and `2 d` and extrapolated
to it, so the normal must be taken the same way, or the allowance answers a question the reads did
not ask. On a smooth-shaded bevel narrower than a texel the unwrap may cut inside the bevel: both
sides share one vertex normal there (corner bend 0), yet the reads land on the two faces the bevel
joins, whose normals can be 80 degrees apart, and the corner's own light change reads as an unwrap
fault. So each seam also gets a **picture bend**:

1. `n(p)`, the shading normal at a lightmap point `p` (texels) of one side, is taken from the
   triangles of that side's own island. A point inside one of them (edges count; the first such
   triangle when two hold it) takes the barycentric mix of its three vertex normals, not
   normalised. A point outside takes `n` at the nearest point of the island, so a read beyond a
   thin island clamps to its rim.
2. Each side's normal at the edge is `2 n(p_d) - n(p_2d)` at the same two read points the light
   uses, averaged over the points that count (the same points `_sides` averages).
3. The picture bend is the distance between the two sides' normals, and counts as 0 when it is no
   more than `3 x (SAME_NORMAL + noise_a + noise_b)`: a `2 a - b` mix of exported normals is off by
   at most `|2| + |-1| = 3` times one normal's error, so a gap inside that is no bend. `noise`
   is each side's triangle's `normal_noise`, as the corner bend takes it.
4. A seam's bend is the larger of its corner bend and its picture bend, so no bend goes down and
   the check is never stricter than before. Where the normal turns linearly into the edge (a flat
   face, a smooth curve wider than the reads) the extrapolated normal is the edge's normal and the
   picture bend is 0. Where it turns inside the reads' reach (a bevel the picture cannot draw) it
   is the normal of what was read.
5. An edge that cannot be read has no chosen depth. Its picture bend is the least, over the
   `INSETS` depths, of the bend with both sides read at that depth at all 5 points along
   (positions clamped as in 1). It needs no read when its bend is 1 or more.

What this picture is too coarse to judge. Where the corner bend is under 1 and the picture's is 1 or
more, the surface could be judged and this picture cannot judge it: at a bend of 1 or more no step
of light passes the allowance, so an island lit wrong there is no finding. The turn's own light
change and an unwrap fault look the same to reads that far apart on it. It happens at a cut inside a
smooth-shaded bevel only a few texels wide, and along a thin cord. On a right-angle bevel cut at its
middle, with each side's island landing on the grid on its own, it happens at every landing tried at
1 texel wide, at some up to 2.5 texels wide, and at none tried from 3 (islands square to the grid
and turned by 20 and 45 degrees), where the mesh edges along the bevel are about 3 texels or longer.
Shorter edges need a wider bevel: at 3 texels wide, 16 by 16 landings and islands turned by 15, 30
and 45 degrees, it happens at 41, 39 and 88 of 3072 edges 1 texel long, at 3, 8 and 41 of 2048 of
1.5 texels, at 0, 1 and 0 of 1536 of 2 texels and at none from 3; at 4 texels wide, at none of 972
edges 1 texel long. Where three bevels meet at a corner it takes more: a baked box
still had such seams in its corner patches at 3 texels, and none at 4. On a round cord `W` texels
round, reads at depth `d` on each side of the cut stand `x = 2 pi d / W` round from it, and the
picture bend is `2 (2 sin x - sin 2x) = 4 sin x (1 - cos x)`: at the nearest depth (0.5 texel) it is
1 at 3.7 texels round, at depth 1 at 7.5. So a thinner cord is never judged, and one in between is
judged where the cut lands well on the grid. `coverage` counts these seams per part as an
`Unmeasured` line, so the run is partial; more texels a metre bring the picture bend down to the
corner bend. A seam whose corner bend is 1 or more is a real corner: no picture could judge it, and
it is not counted.

Threshold. The bake records `noise` per doubled texel; a shipped texel inside an island is the mean
of the 4 doubled texels of its 2 x 2 block, so its noise is `ns = noise / 2`. A texel at an island's
edge averages only its block's 1 to 3 covered texels, so its noise is `noise / sqrt(k)`, up to
`noise`; the check takes `noise / 2` for every texel, which makes the line stricter at an edge.
One side's `v_edge` is `2 a - b` for two reads of noise `ns`; treating the two reads as independent
(the conservative choice: neighbours of one texel share nothing, but a bilinear read mixes four),
its noise is `sqrt(2^2 + 1^2) x ns = sqrt(5) x ns`, at any depth `d`. The picture also cannot
resolve a step finer than its own resolution: the bake records `error`, the RMS over the 4
block-grid phases of the picture shrunk and grown back to the doubled size against the doubled
bake (phase 0 is the shipped picture), and a light that curves inside a
texel shows at the edge as a step of about that size. Light the picture under-resolves is
`lightmap-density`'s finding, not this check's. Each side carries its placement's `error` `e`,
independent of the other side. So an edge is reported when its step exceeds

    SEAM_JUMP_SIGMAS x sqrt(5 (ns_a^2 + ns_b^2) + e_a^2 + e_b^2) + allowance

with `ns` and `e` taken from each side's placement for the layer (one placement on both sides, as
a seam lies inside one part). A placement with no recorded `error` takes 0, the stricter line. The
average over the points along the edge is not credited (a lenient choice).

A layer whose picture is not loaded, or is not `size` x `size` (bake-files reports both), or whose
`noise` has no entry for the part's placement (bake-files reports that too), is skipped for that
layer, with no finding and no coverage line. One item per part: `seam <part> jump`, and the detail
names the layer, the count of read edges over the line and the worst one.

Parts that show no light map. A page multiplies the light map by its surface's diffuse share, and
a part whose every material has a share of exactly 0 (a pure metal, `metallicFactor` 1, or clear
glass, `transmissionFactor` 1, with no texture and no other extension: `bake_data.diffuse_free`,
whose docstring cites glTF 2.0 Appendix B.3.5, `KHR_materials_transmission` and the vendored
three.js) shows no pixel of it, in a `full` bake and an `indirect` one alike. Lambert's law there
judges light no one can see, so such a part is not judged: no finding, no unreadable count, no
plant. When a layer is loaded, one informational coverage line per placement and material names
such parts and the reason; it does not make the run partial. A part with one material whose share
is above 0, even 0.01, is judged as before.

A seam lies inside one part, but its line is widened by its placement's recorded `noise` and
`error` (`_threshold`). The bake measures those without the texels of a part that shows no light
map (it reads the same rule, `bake_data.hidden_reason`, and records the parts in `bake.json` as
`left_out`), so such a part never changes another part's verdict. A `bake.json` without
`left_out` counted them: a large error on a glass part could widen the line of a matt part beside
it and hide a step there. Such a record reads as before, and one line per placement
(`bake_data.counted_hidden`) says that its line still counts those texels.

A scene with no bake has no finding, no plant and no coverage line. With a bake the plant is one
unit: of the seam edges with a bend under 1 that can be read, with a texel to change, the one with
the least bend (parts sorted, then edge order; a part that shows no light map is never one), the
picture brightened at the texels the check reads on side two (the bilinear taps of its counted
reads, less side one's own taps). Candidate one multiplies them by 1.5; candidate two first adds
what lifts side two's deepest edge value to 0, then `4 x line / (1 - bend)`, `line` being the edge's
own threshold: the allowance grows with the brightened side by `bend` of what is added, so what is
added beyond it is `(1 - bend)` of it, and no light level can hide that. A thin side can
cancel both: its two reads share texels, and `2 a - b` of one change can be about 0. So the unit
carries a dummy, tried when neither is caught: a part of two flat triangles, each its own island, on
a small picture of its own, side two brighter by 1 plus 4 thresholds, with the noise and error the bake
records for the same placement in the same layers.
A bake with no such edge to plant on, or no layer judged, has one not-applicable unit that says so
(an informational coverage line, not an unmeasured one).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import re
from collections.abc import Collection

import numpy as np

from model_kit.core import lamp_light
from model_kit.core.bake_data import (
    BakeData,
    area2,
    by_reason,
    counted_hidden,
    no_light_map,
    texels,
)
from model_kit.core.checks import pieces
from model_kit.core.checks.entries import unit
from model_kit.core.metagate import Finding, Plant, PlantUnit, Unmeasured
from model_kit.core.scene import SceneCtx
from model_kit.core.tolerances import FLOAT32_EPS, SEAM_JUMP_SIGMAS

NAME = "seam-jump"
PRINCIPLE = ("Light changes across a surface only as its normal does, by Lambert's law, so a "
             "step in the baked light at a lightmap seam beyond what the bend explains is the "
             "unwrap's, not the light's.")
SOURCE = ("Lambert's cosine law, E(n) = integral of L(w) max(0, n . w) dw, so |E_a - E_b| <= "
          "|n_a - n_b| x the light arriving, about |n_a - n_b| x E for light near the normal "
          "(https://en.wikipedia.org/wiki/Lambert%27s_cosine_law), and for a baked lamp its own "
          "light, piece by piece, as Cycles makes it (Blender 5.2, intern/cycles/kernel/light; "
          "core/lamp_light.py), with each side given no more lamp light than it holds, the most "
          "a share of the lamps can step the seam by the fractional knapsack (G. B. Dantzig, "
          "'Discrete-variable extremum problems', Operations Research 5(2), 1957); the glTF "
          "exporter's normal "
          "rounding, io_scene_gltf2 constants.ROUNDING_DIGIT = 4, applied in "
          "blender/exp/primitive_extract.py. A part with a diffuse share of 0 "
          "shows no light map: glTF 2.0 Appendix B.3.5 and KHR_materials_transmission "
          "(core/bake_data.py, diffuse_free).")
_ITEM = re.compile(r"seam (.+) jump")
ALONG = (0.1, 0.3, 0.5, 0.7, 0.9)  # where on the edge each side is sampled: 5 points
# Texels: the nearer read's depths, tried nearest first; the other read is at twice the depth. A
# bilinear read's taps lie within one texel of its point on each axis, so a read sqrt(2) = 1.41
# texels inside a straight edge at any angle has all 4 taps on the edge's inner side: 1.5 is the
# first step past it. Quarter-texel steps keep the extrapolation short where the island allows.
INSETS = (0.5, 0.75, 1.0, 1.25, 1.5)
WELD = 1e-6  # corners within this fraction of the part's extent are one corner
SAME_UV = 1e-3  # texels: a shared corner's UV that differs by less is the same place
# The decimals the glTF exporter rounds each normal component to (io_scene_gltf2's
# ROUNDING_DIGIT); test/blender/test_bake_unwrap.py checks the installed exporter agrees.
NORMAL_DIGITS = 4
# Two exported normals of one true normal differ by up to this (unit vectors, Euclidean): each is
# within sqrt(3) / 2 x 10^-NORMAL_DIGITS of the true normal (see the module docstring).
SAME_NORMAL = math.sqrt(3.0) * 10.0 ** -NORMAL_DIGITS
# float32's machine epsilon, 2^-23: a stored coordinate x is within F32_EPS / 2 x |x| of the value
# it stands for (IEEE 754 round to nearest). The .glb and Blender both hold positions in float32.
F32_EPS = FLOAT32_EPS
LANDINGS = 24  # `least_readable_width`: landings of an edge's start per axis, within one texel
WIDTH_STEP = 0.01  # texels: `least_readable_width` is given to this
NEAR_CHUNK = 256  # points `_near_normals` works at a time: bounds memory, decides no result
BRIGHTEN = 1.5  # the plant's candidate one: brighten by 50%
DUMMY_CELL = 16  # texels: the side of each island's cell in the plant's dummy, room for every read
STEP_SIGMAS = 4.0  # the plant's candidate two: add this many thresholds, over (1 - bend)


def normal_noise(corners: np.ndarray) -> np.ndarray:
    """(n,) for faces (n, k, 3), given by their k corners as stored (float32, the mesh's own
    frame): the most each face's unit normal can tilt because its corners are float32.

    Each coordinate is within `F32_EPS / 2 x |x|` of its true value, so a corner is within
    `e = sqrt(3) / 2 x F32_EPS x m` of its true place, `m` the face's largest coordinate magnitude.
    Moving one corner by `e` across the face tilts its normal by about `e / L` (radians, and the
    unit normal moves by as much), `L` the smallest distance between two of the face's corners
    (a triangle's shortest edge; a polygon's diagonals count too); the k corners at worst add, so
    the bound is `k x e / L`. A face far from its mesh's origin, or a tiny one, gets a large bound:
    the same float32 step is a larger share of a short edge. A triangle cut from a polygon has no
    more corners, no larger coordinate and no shorter `L` than the polygon (its edges are distances
    between the polygon's corners), so its bound is never larger than its polygon's."""
    corners = np.asarray(corners, dtype=np.float64)
    k = corners.shape[1]
    gaps = [np.linalg.norm(corners[:, i] - corners[:, j], axis=1)
            for i in range(k) for j in range(i + 1, k)]
    shortest = np.min(gaps, axis=0)
    m = np.abs(corners).max(axis=(1, 2))
    e = math.sqrt(3.0) / 2.0 * F32_EPS * m
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(shortest > 0.0, k * e / shortest, np.inf)


def same_normal(a: np.ndarray, b: np.ndarray, noise_a: float = 0.0, noise_b: float = 0.0) -> bool:
    """Whether unit normals `a` and `b`, as the glTF exporter writes them, are one surface: they
    differ by no more than the exporter's own rounding (`SAME_NORMAL`) plus how far float32
    corners can tilt each face's normal (`noise_a`, `noise_b`, from `normal_noise`). The bake's
    unwrap joins its smooth regions by this same rule."""
    gap = float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))
    return gap <= SAME_NORMAL + noise_a + noise_b


@dataclasses.dataclass(frozen=True)
class Seam:
    """One seam edge of a part. `tri` are the two triangles' indices; `uv` is each side's three
    corners as (a, b, third) in texels, a and b being the edge's ends; `at` the edge's two ends in
    the world; `island` each side's island; `bend` the larger distance between the two sides'
    unit normals at the edge's two ends, 0 where they are one normal (`same_normal`): the corner
    bend, the least bend the seam has (`Reads.bends` takes the picture's too)."""

    tri: tuple[int, int]
    uv: np.ndarray  # (2, 3, 2) texels
    at: np.ndarray  # (2, 3) world
    island: tuple[int, int] = (0, 0)
    bend: float = 0.0
    noise: float = 0.0  # the two sides' triangles' `normal_noise`, summed
    # (2, 3) the two sides' unit normals at the end the corner bend was taken from
    normals: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((2, 3)))

    @property
    def flat(self) -> bool:
        """Whether the two sides carry one normal at both ends (`same_normal`)."""
        return self.bend == 0.0


@dataclasses.dataclass(frozen=True)
class Reads:
    """Where the check reads one part's seams. `points` (E, 2, 2, 5, 2) texels, indexed (seam,
    side, near/far, along, x/y), at each side's chosen depth; `counts` (E, 5) which points along
    each seam count on both sides. A seam with no point that counts cannot be read. `picture`
    (E,) each seam's bend as the picture sees it (`_picture_bends`)."""

    seams: list[Seam]
    points: np.ndarray
    counts: np.ndarray
    picture: np.ndarray
    # (E, 2, 3) each read seam's two sides' unit normals at the edge, as the picture sees them
    # (`_picture_bends`); zero for a seam that cannot be read
    picture_normals: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0, 2, 3)))

    @property
    def read(self) -> np.ndarray:
        """(E,) bool: the seams with at least one point that counts."""
        return self.counts.any(axis=1)

    @property
    def bends(self) -> np.ndarray:
        """(E,) each seam's bend: the larger of its corner bend and its picture bend. This is the
        one place that owns a seam's final bend."""
        corner = np.array([s.bend for s in self.seams], dtype=float)
        return np.maximum(corner, self.picture)

    @property
    def normals(self) -> np.ndarray:
        """(E, 2, 3) the two sides' unit normals each seam's bend was taken from: the corner
        pair (`Seam.normals`) where the corner bend is the larger, else the picture's."""
        corner = np.array([s.normals for s in self.seams]).reshape(-1, 2, 3)
        picture = self.picture_normals
        length = np.linalg.norm(picture, axis=-1, keepdims=True)
        picture = np.divide(picture, length, out=np.zeros_like(picture), where=length > 0.0)
        use = (self.picture > np.array([s.bend for s in self.seams]))[:, None, None]
        return np.where(use, picture, corner)

    @property
    def too_coarse(self) -> np.ndarray:
        """(E,) bool: the seams whose surface bends by less than 1 (the corner bend) and whose
        picture bends by 1 or more. The surface could be judged and this picture cannot judge it:
        at that bend no step of light is a finding."""
        corner = np.array([s.bend for s in self.seams], dtype=float)
        return (corner < 1.0) & (self.bends >= 1.0)

    @property
    def need_read(self) -> np.ndarray:
        """(E,) bool: the seams whose bend is under 1, so their light could step past the
        allowance and only a read can tell. At a bend of 1 or more the allowance is at least the
        brighter side's light, which no step of light (never negative) can pass."""
        return self.bends < 1.0


def _placement(node: str) -> str:
    return node.rsplit("/", 1)[0]


def _find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _seams(bake: BakeData, part: str) -> tuple[list[Seam], np.ndarray]:
    """The seam edges of `part`, triangle by triangle, and each triangle's island (-1 for a
    triangle with no lightmap area)."""
    pos, nrm, uv = bake.positions[part], bake.normals[part], bake.uv[part] * bake.size
    stored = bake.stored.get(part)  # the corners as the .glb holds them (float32, own frame)
    noise = normal_noise(stored) if stored is not None else np.zeros(len(uv))
    live = area2(uv) != 0.0
    extent = float(np.ptp(pos.reshape(-1, 3), axis=0).max()) if len(pos) else 0.0
    keys = np.round(pos / (WELD * extent if extent > 0.0 else 1.0)).astype(np.int64)
    edges: dict[tuple, list[tuple[int, int, int]]] = {}
    for t in np.nonzero(live)[0]:
        for a in range(3):
            b = (a + 1) % 3
            ka, kb = tuple(keys[t, a]), tuple(keys[t, b])
            edges.setdefault((min(ka, kb), max(ka, kb)), []).append((int(t), a, b))
    parent = list(range(len(uv)))
    found = []
    for (low, _high), sides in edges.items():
        if len(sides) != 2:
            continue
        (t1, a1, b1), (t2, a2, b2) = sides
        # side 2's corners, in side 1's order (a is the corner at `low` on both sides)
        if tuple(keys[t1, a1]) != low:
            a1, b1 = b1, a1
        if tuple(keys[t2, a2]) != low:
            a2, b2 = b2, a2
        gap = max(np.abs(uv[t1, a1] - uv[t2, a2]).max(), np.abs(uv[t1, b1] - uv[t2, b2]).max())
        if gap <= SAME_UV:  # one island: the UV runs on across the edge
            parent[_find(parent, t1)] = _find(parent, t2)
            continue
        ends = ((nrm[t1, a1], nrm[t2, a2]), (nrm[t1, b1], nrm[t2, b2]))
        gaps = [float(np.linalg.norm(n1 - n2)) for n1, n2 in ends]
        pair = np.array(ends[int(np.argmax(gaps))])
        bend = 0.0 if all(same_normal(n1, n2, noise[t1], noise[t2]) for n1, n2 in ends) else max(
            gaps)
        sides_uv = np.array([[uv[t1, a1], uv[t1, b1], uv[t1, 3 - a1 - b1]],
                             [uv[t2, a2], uv[t2, b2], uv[t2, 3 - a2 - b2]]])
        found.append(((t1, t2), sides_uv, np.array([pos[t1, a1], pos[t1, b1]]), bend,
                      float(noise[t1] + noise[t2]), pair))
    roots = np.array([_find(parent, t) for t in range(len(uv))], dtype=np.int64)
    _, island = np.unique(roots, return_inverse=True)
    island = np.where(live, island, -1)
    out = [Seam(tri, sides_uv, at, (int(island[tri[0]]), int(island[tri[1]])), bend, both, pair)
           for tri, sides_uv, at, bend, both, pair in found]
    return out, island


def _owners(bake: BakeData, part: str, island: np.ndarray) -> np.ndarray:
    """(size * size,) the island of `part` covering each texel (flat id), -1 for none, -2 for a
    texel two of its islands cover."""
    owner = np.full(bake.size * bake.size, -1, dtype=np.int64)
    uv = bake.uv[part]
    for one in np.unique(island[island >= 0]):
        ids = texels(uv[island == one], bake.size, edges=True)
        owner[ids] = np.where(owner[ids] == -1, one, -2)
    return owner


def _bilinear(pixels: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The picture (H, W, 3) at points `at` (n, 2) given as (x, y) in texels (a texel's centre is
    at +0.5; y counts from the top row), bilinear, edges clamped: (n, 3)."""
    h, w = pixels.shape[:2]
    x, y = at[:, 0] - 0.5, at[:, 1] - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    xi = np.clip(np.stack([x0, x0 + 1]).astype(int), 0, w - 1)
    yi = np.clip(np.stack([y0, y0 + 1]).astype(int), 0, h - 1)
    px = pixels.astype(np.float64)
    return ((1 - fx) * (1 - fy) * px[yi[0], xi[0]] + fx * (1 - fy) * px[yi[0], xi[1]]
            + (1 - fx) * fy * px[yi[1], xi[0]] + fx * fy * px[yi[1], xi[1]])


def _tap_ids(points: np.ndarray, size: int) -> np.ndarray:
    """(..., 4) the flat ids of the 4 texels a bilinear read of each point (..., 2) takes; -1 for a
    tap outside the picture."""
    x0 = np.floor(points[..., 0] - 0.5).astype(np.int64)
    y0 = np.floor(points[..., 1] - 0.5).astype(np.int64)
    out = []
    for dy in (0, 1):
        for dx in (0, 1):
            x, y = x0 + dx, y0 + dy
            inside = (x >= 0) & (x < size) & (y >= 0) & (y < size)
            out.append(np.where(inside, y * size + x, -1))
    return np.stack(out, axis=-1)


def _candidates(seam: Seam) -> np.ndarray:
    """Every read point the check may take on both sides: (2, D, 2, 5, 2) texels, indexed (side,
    depth in INSETS, near/far, along, x/y); near is at the depth inside the triangle, far at twice
    it."""
    t = np.array(ALONG)[:, None]
    out = []
    for a, b, third in seam.uv:
        edge = b - a
        perp = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        if perp @ (third - a) < 0.0:
            perp = -perp
        out.append([[a + edge * t + k * d * perp for k in (1.0, 2.0)] for d in INSETS])
    return np.array(out)


@functools.lru_cache(maxsize=1)
def least_readable_width() -> float:
    """The least width in texels, to `WIDTH_STEP` (rounded up), of a straight axis-aligned island
    in which the check can read a long-side edge at every landing of a `LANDINGS` x `LANDINGS`
    grid of landings (the edge's start, at each fraction of a texel on both axes).

    It replays the check's own read rule: the seam is built as one edge along x with its island
    on the +y side, `_candidates` gives the read points and `_tap_ids` the texels each read takes,
    so a change to `INSETS` or `ALONG` changes the answer. The island is the band 0 <= y - edge
    <= W, unbounded along x; a tap counts when its texel centre lies in the band (the edge
    counts). A point counts at the first depth whose near and far reads both count; the edge is
    readable when any point counts. So at one landing the least W is the smallest, over the
    (point, depth) pairs whose taps all lie on the island's side of the edge, of the farthest tap
    from the edge; the answer is the worst landing's. The edge is 1 texel long: along x the band
    has no limit, so the length does not change the answer for an axis-aligned edge (measured by
    running this search with edges 0.5, 1, 3 and 25 texels long: 2.96 each time). Cached: one call takes about a tenth of a second.
    """
    pad = math.ceil(2.0 * max(INSETS)) + 1  # whole texels of room, so no tap leaves the picture
    size = 2 * pad + 4
    worst = 0.0
    for gx in range(LANDINGS):
        for gy in range(LANDINGS):
            a = np.array([pad + gx / LANDINGS, pad + gy / LANDINGS])
            b, third = a + (1.0, 0.0), a + (0.0, 1.0)
            seam = Seam((0, 0), np.array([[a, b, third]] * 2), np.zeros((2, 3)))
            taps = _tap_ids(_candidates(seam)[0], size)  # (D, 2, 5, 4)
            across = (taps // size + 0.5) - a[1]  # each tap texel's centre, across from the edge
            reach = across.max(axis=(1, 3))  # (D, 5): the farthest tap of either read
            inside = (across >= 0.0).all(axis=(1, 3))  # (D, 5): every tap on the island's side
            worst = max(worst, float(np.where(inside, reach, np.inf).min()))
    return math.ceil(round(worst / WIDTH_STEP, 9)) * WIDTH_STEP


def _near_normals(tris_uv: np.ndarray, tris_nrm: np.ndarray, at: np.ndarray) -> np.ndarray:
    """(n, 3) the shading normal, not normalised, at each lightmap point `at` (n, 2) texels of one
    island, whose triangles are `tris_uv` (K, 3, 2) texels with vertex normals `tris_nrm` (K, 3,
    3). A point inside a triangle (edges count; the first such triangle when two hold it) takes
    the barycentric mix of that triangle's three vertex normals. A point outside every triangle
    takes the mix at the nearest point of the island (on a triangle's edge, so a mix of two
    corners), so a read beyond a thin island clamps to its rim. The points are worked
    `NEAR_CHUNK` at a time: each point's answer is its own, so the chunk size bounds memory
    (the arrays grow with points x triangles) and changes no result."""
    if len(at) <= NEAR_CHUNK:
        return _near_block(tris_uv, tris_nrm, at)
    return np.concatenate([_near_block(tris_uv, tris_nrm, at[i:i + NEAR_CHUNK])
                           for i in range(0, len(at), NEAR_CHUNK)])


def _near_block(tris_uv: np.ndarray, tris_nrm: np.ndarray, at: np.ndarray) -> np.ndarray:
    """`_near_normals` for one chunk of points."""
    a, b, c = tris_uv[:, 0], tris_uv[:, 1], tris_uv[:, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    rel = at[:, None, :] - a[None]  # (n, K, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (rel[..., 0] * (c - a)[None, :, 1] - rel[..., 1] * (c - a)[None, :, 0]) / det
        t = ((b - a)[None, :, 0] * rel[..., 1] - (b - a)[None, :, 1] * rel[..., 0]) / det
    inside = (det != 0.0) & (s >= 0.0) & (t >= 0.0) & (s + t <= 1.0)  # (n, K)
    first = inside.argmax(axis=1)
    rows = np.arange(len(at))
    mix = ((1.0 - s - t)[rows, first][:, None] * tris_nrm[first, 0]
           + s[rows, first][:, None] * tris_nrm[first, 1]
           + t[rows, first][:, None] * tris_nrm[first, 2])
    held = inside.any(axis=1)
    if held.all():
        return mix
    # the nearest point over the three edges of every triangle
    start = tris_uv.reshape(-1, 2)  # (3K, 2)
    end = tris_uv[:, [1, 2, 0]].reshape(-1, 2)
    n_start = tris_nrm[:, [0, 1, 2]].reshape(-1, 3)
    n_end = tris_nrm[:, [1, 2, 0]].reshape(-1, 3)
    along = end - start
    length2 = (along ** 2).sum(axis=1)
    off = at[:, None, :] - start[None]  # (n, 3K, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(length2 > 0.0, (off * along[None]).sum(axis=-1) / length2, 0.0)
    u = np.clip(u, 0.0, 1.0)
    gap = ((off - u[..., None] * along[None]) ** 2).sum(axis=-1)  # (n, 3K)
    best = gap.argmin(axis=1)
    ub = u[rows, best][:, None]
    edge = (1.0 - ub) * n_start[best] + ub * n_end[best]
    return np.where(held[:, None], mix, edge)


def _side_normals(bake: BakeData, part: str, island: np.ndarray, sides: np.ndarray,
                  at: np.ndarray) -> np.ndarray:
    """(E, 2, ..., 3) the normal `_near_normals` gives at each point `at` (E, 2, ..., 2) texels,
    each side `sides` (E, 2) taken in its own island."""
    uv = bake.uv[part] * bake.size
    out = np.zeros((*at.shape[:-1], 3))
    for one in np.unique(sides):
        mine = sides == one
        tris = island == one
        got = _near_normals(uv[tris], bake.normals[part][tris], at[mine].reshape(-1, 2))
        out[mine] = got.reshape(*at[mine].shape[:-1], 3)
    return out


def _picture_bends(bake: BakeData, part: str, seams: list[Seam], island: np.ndarray,
                   every: np.ndarray, points: np.ndarray, counts: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
    """(E,) each seam's bend as the picture sees it (see the module docstring): the light is
    extrapolated to the edge as `2 v(d) - v(2 d)`, so each side's normal is too, from the normal
    at the same two read points. `points` (E, 2, 2, 5, 2) are the read points the light uses,
    `counts` (E, 5) the points that count, and `every` (E, 2, D, 2, 5, 2) `_candidates` of each
    seam. A seam with no point that counts takes the least over the depths of the bend with both
    sides at that depth, all 5 points along."""
    sides = np.array([s.island for s in seams])  # (E, 2)
    # A `2 a - b` mix of exported normals is off by at most (|2| + |-1|) x one normal's error, so
    # a bend within three times the corner rule's slack is no bend.
    slack = (2.0 + 1.0) * (SAME_NORMAL + np.array([s.noise for s in seams]))
    out = np.zeros(len(seams))
    pairs = np.zeros((len(seams), 2, 3))
    read = counts.any(axis=1)
    if read.any():
        nrm = _side_normals(bake, part, island, sides[read], points[read])  # (R, 2, 2, 5, 3)
        edge = 2.0 * nrm[:, :, 0] - nrm[:, :, 1]  # (R, 2, 5, 3): each side's normal at the edge
        mine = counts[read]
        mean = (edge * mine[:, None, :, None]).sum(axis=2) / mine.sum(axis=1)[:, None, None]
        pairs[read] = mean
        out[read] = np.linalg.norm(mean[:, 0] - mean[:, 1], axis=-1)
        out[read] = np.where(out[read] <= slack[read], 0.0, out[read])
    if (~read).any():
        nrm = _side_normals(bake, part, island, sides[~read], every[~read])  # (U, 2, D, 2, 5, 3)
        edge = 2.0 * nrm[:, :, :, 0] - nrm[:, :, :, 1]  # (U, 2, D, 5, 3)
        each = edge.mean(axis=3)  # (U, 2, D, 3): every depth, all 5 points along
        gap = np.linalg.norm(each[:, 0] - each[:, 1], axis=-1)  # (U, D)
        gap = np.where(gap <= slack[~read][:, None], 0.0, gap)
        out[~read] = gap.min(axis=1)
    return out, pairs


def _reads(bake: BakeData, part: str) -> Reads:
    """Where the check reads each seam of `part` (see the module's docstring)."""
    seams, island = _seams(bake, part)
    if not seams:
        return Reads([], np.zeros((0, 2, 2, len(ALONG), 2)), np.zeros((0, len(ALONG)), bool),
                     np.zeros(0))
    owner = _owners(bake, part, island)
    every = np.array([_candidates(s) for s in seams])  # (E, 2, D, 2, 5, 2)
    taps = _tap_ids(every, bake.size)  # (E, 2, D, 2, 5, 4)
    own = np.array([s.island for s in seams])[:, :, None, None, None, None]  # (E, 2, 1, 1, 1, 1)
    good = ((taps >= 0) & (owner[np.maximum(taps, 0)] == own)).all(axis=-1)  # (E, 2, D, 2, 5)
    pair = good.all(axis=3)  # (E, 2, D, 5): both reads of one depth count
    depth = pair.argmax(axis=2)  # the first depth that counts
    has = pair.any(axis=2)  # (E, 2, 5)
    pick = depth[:, :, None, None, :, None]  # (E, 2, 1, 1, 5, 1)
    points = np.take_along_axis(every, np.broadcast_to(
        pick, (*every.shape[:2], 1, *every.shape[3:])), axis=2)[:, :, 0]  # (E, 2, 2, 5, 2)
    counts = has[:, 0] & has[:, 1]
    picture, pairs = _picture_bends(bake, part, seams, island, every, points, counts)
    return Reads(seams, points, counts, picture, pairs)


def _judged(bake: BakeData, placement: str) -> list[str]:
    """The layers a part of `placement` is judged in: the picture loaded at `size` x `size`, and a
    noise recorded for the placement."""
    return [name for name, one in bake.layers.items()
            if one.pixels is not None and one.pixels.shape[:2] == (bake.size, bake.size)
            and placement in one.noise]


def _dummy(bake: BakeData, layers: list[str], placement: str) -> tuple[str, BakeData]:
    """(part, bake) a bake that holds one part alone: a flat unit square in two triangles, each in
    its own cell of a `2 x DUMMY_CELL` px picture, so their shared edge is a seam with no bend and
    room for every read. Side one is black and side two is lit by 1 plus `STEP_SIGMAS` of the seam's
    own line, which is the threshold of `placement` in that layer (its recorded noise and error): over
    the line by construction, a line of 0 included."""
    name = pieces.free_name({_placement(n) for n in bake.uv}, "dummy")
    part, size = f"{name}/body", 2 * DUMMY_CELL
    a, b, c, d = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)
    near, far = 1.0, DUMMY_CELL - 1.0
    island = np.array([(near, near), (far, near), (far, far)])
    uv = np.array([island, island + (DUMMY_CELL, 0.0)]) / size
    lit = {}
    for layer in layers:
        one = bake.layers[layer]
        pixels = np.zeros((size, size, 3), np.float32)
        pixels[:, DUMMY_CELL:] = 1.0 + STEP_SIGMAS * _threshold(bake, layer, placement)
        lit[layer] = dataclasses.replace(one, pixels=pixels, noise={name: one.noise[placement]},
                                         error={name: one.error.get(placement, 0.0)})
    return part, dataclasses.replace(
        bake, layers=lit, uv={part: uv}, positions={part: np.array([(a, b, c), (a, d, c)])},
        normals={part: np.tile([0.0, 0.0, 1.0], (2, 3, 1))}, size=size, stored={})


def _threshold(bake: BakeData, layer: str, placement: str) -> float:
    """The step an edge may show: SEAM_JUMP_SIGMAS x sqrt(5 (ns_a^2 + ns_b^2) + e_a^2 + e_b^2),
    `ns` the shipped noise of a texel inside an island (noise / 2; an edge texel's is up to
    noise, see the module docstring) and `e` the recorded error of each side's placement; a seam
    lies inside one part, so both sides are `placement`. The bake measures both numbers without
    the texels of the parts it leaves out (`left_out`); an older record counts them, and
    `coverage` says so (`bake_data.counted_hidden`)."""
    one = bake.layers[layer]
    ns = one.noise[placement] / 2.0
    e = one.error.get(placement, 0.0)
    return SEAM_JUMP_SIGMAS * math.sqrt(5.0 * (ns * ns + ns * ns) + e * e + e * e)


def _wanted(only: Collection[str] | None) -> set[str] | None:
    if only is None:
        return None
    return {m.group(1) for item in only if (m := _ITEM.fullmatch(item))}


def _edge_reads(pixels: np.ndarray, reads: Reads) -> tuple[np.ndarray, np.ndarray]:
    """(E, 2, 5, 3) twice: each side's light at the edge on the straight line through its two
    reads, `2 v(d) - v(2 d)`, as it comes (it can be negative), and its near read `v(d)`."""
    shape = reads.points.shape  # (E, 2, 2, 5, 2)
    got = _bilinear(pixels, reads.points.reshape(-1, 2)).reshape(*shape[:-1], 3)
    return 2.0 * got[:, :, 0] - got[:, :, 1], got[:, :, 0]


def _mean_along(values: np.ndarray, reads: Reads) -> np.ndarray:
    """(E, 2, 3) the mean of `values` (E, 2, 5, 3) over the points that count; nan for none."""
    many = reads.counts.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (values * reads.counts[:, None, :, None]).sum(axis=2) / many[:, None, None]


def _sides(pixels: np.ndarray, reads: Reads) -> np.ndarray:
    """(E, 2, 3) each seam's two sides' light at the edge: the mean, over the points that count,
    of each side's extrapolated edge value `2 v(d) - v(2 d)`, held at 0 or above because light is
    never negative. A seam with no point that counts gets nan."""
    return _mean_along(np.maximum(0.0, _edge_reads(pixels, reads)[0]), reads)


def _most_sides(pixels: np.ndarray, reads: Reads) -> np.ndarray:
    """(E, 2, 3) the most light each side can hold at the edge: as `_sides`, but a point whose
    line fell below 0 takes its near read. Light that climbs away from the edge is, at the edge,
    between 0 and what the near read holds."""
    edge, near = _edge_reads(pixels, reads)
    return _mean_along(np.where(edge < 0.0, np.maximum(0.0, near), edge), reads)


def _worst_steps(least: np.ndarray, most: np.ndarray) -> np.ndarray:
    """(E,) the largest step (channel RMS) two sides can make when each holds between `least`
    and `most` (E, 2, 3) light at the edge."""
    gap = np.maximum(np.abs(most[:, 0] - least[:, 1]), np.abs(most[:, 1] - least[:, 0]))
    return np.sqrt(np.mean(gap ** 2, axis=-1))


def _steps(sides: np.ndarray) -> np.ndarray:
    """(E,) each seam's step: the channel RMS of the two sides' difference (`_sides`). The mean of
    the differences is the difference of the means, as both sides count at the same points."""
    return np.sqrt(np.mean((sides[:, 0] - sides[:, 1]) ** 2, axis=-1))


@dataclasses.dataclass(frozen=True)
class _Pieces:
    """One seam's lamp pieces that can add to its step: `c` (k, 2) each piece's `max(0, n_s . w)`
    on the two sides, `light` (k, 3) its light per channel (`lamp_light.samples`). A piece with
    `|c_a - c_b| <= bend x min(c_a, c_b)` adds to neither side's bound and is left out. `gains`
    (2, k) each piece's gain for side s, `max(0, |c_a - c_b| - bend x c_s)`, and `fills` the
    knapsack's order for each (s, k): the pieces of gain and of no cost, then the rest by gain per
    cost, most first. Gain per cost is `L x gain / (L x c_k)` in every channel, so one order
    serves all three. A seam's pieces are made, used and dropped in one call (`_seam_bound`):
    they hold about 90 bytes a lamp piece, and a near lamp has hundreds of thousands."""

    c: np.ndarray
    light: np.ndarray
    gains: np.ndarray
    fills: dict

    @classmethod
    def of(cls, c: np.ndarray, light: np.ndarray, bend: float) -> _Pieces:
        gains = np.maximum(0.0, np.abs(c[:, 0] - c[:, 1])[None, :] - bend * c.T)  # (2, k)
        fills = {}
        for s in (0, 1):
            for k in (0, 1):
                use = gains[s] > 0.0
                free = np.nonzero(use & (c[:, k] <= 0.0))[0]
                paid = np.nonzero(use & (c[:, k] > 0.0))[0]
                ratio = gains[s, paid] / c[paid, k]
                fills[s, k] = (free, paid[np.argsort(-ratio, kind="stable")])
        return cls(c, light, gains, fills)


def _lamps(bake: BakeData, layer: str, part: str) -> list[tuple[dict, dict]] | None:
    """The layer's lamps that light `part`, each as (its `bake.json` record, its baked entry).
    None when the layer's picture holds no lamp's direct light: the record lists no lights for
    it, or the bake is `indirect` and the layer is not one of its `full_layers`, or every lamp's
    `glow` names the part (it does not light it)."""
    one = bake.layers[layer]
    if not bake.has_direct(layer):
        return None
    lamps = [(bake.lights[lid], one.baked_lights[lid]) for lid in one.lights
             if lid in bake.lights and lid in one.baked_lights]
    lamps = [(light, baked) for light, baked in lamps if part not in light.get("glow", ())]
    return lamps or None


def _seam_pieces(lamps: list[tuple[dict, dict]], reads: Reads, e: int) -> _Pieces:
    """Seam `e`'s `_Pieces` under `lamps`, at the edge's middle, with `n` the normals its bend
    was taken from (`Reads.normals`)."""
    middle = reads.seams[e].at.mean(axis=0)
    normals = reads.normals[e]
    bend = float(reads.bends[e])
    cs, lights = [], []
    for light, baked in lamps:
        dirs, light_i = lamp_light.samples(light, baked, middle)
        c = np.maximum(0.0, dirs @ normals.T)  # (k, 2)
        adds = np.abs(c[:, 0] - c[:, 1]) > bend * c.min(axis=1)
        cs.append(c[adds])
        lights.append(light_i[adds])
    return _Pieces.of(np.concatenate(cs), np.concatenate(lights), bend)


def _seam_bound(lamps: list[tuple[dict, dict]], reads: Reads, e: int, sides: np.ndarray,
                threshold: float) -> np.ndarray:
    """(3,) seam `e`'s `_lamp_bound`. Its pieces live only inside this call, so no more than one
    seam's pieces are ever held."""
    return _lamp_bound(_seam_pieces(lamps, reads, e), float(reads.bends[e]), sides[e], threshold)


def _fill(free_gain: float, gain: np.ndarray, cost: np.ndarray, limit: float) -> float:
    """The fractional knapsack's most for pieces already in its order (`gain` and `cost`, costs
    over 0), with `free_gain` from the pieces of no cost: whole pieces while the limit lasts, then
    the share of the next one that fits."""
    spent = np.concatenate(([0.0], np.cumsum(cost)))
    got = np.concatenate(([0.0], np.cumsum(gain)))
    return free_gain + float(np.interp(max(0.0, limit), spent, got))


def _knapsack(gain: np.ndarray, cost: np.ndarray, limit: float) -> float:
    """The most of `sum_i m_i gain_i` over `0 <= m_i <= 1` with `sum_i m_i cost_i <= limit`
    (gains and costs never negative): the fractional knapsack, filled in order of gain per cost,
    a piece of no cost taken whole (Dantzig, Operations Research 5(2), 1957)."""
    use = gain > 0.0
    gain, cost = gain[use], cost[use]
    free = cost <= 0.0
    gain_paid, cost_paid = gain[~free], cost[~free]
    order = np.argsort(-(gain_paid / cost_paid), kind="stable")
    return _fill(float(gain[free].sum()), gain_paid[order], cost_paid[order], limit)


def _lamp_bound(pieces: _Pieces, bend: float, sides: np.ndarray, threshold: float) -> np.ndarray:
    """(3,) per channel, `max over sides s of (bend x v_s + K_s)`: `K_s` the most the lamp pieces
    can add, `sum_i m_i L_i max(0, |c_a,i - c_b,i| - bend x c_s,i)` over `0 <= m_i <= 1`, under
    the limit that the lamps give a side no more than its light (`sum_i m_i L_i c_k,i <= v_k +
    threshold`). Worked out under side a's limit and under side b's, the smaller kept (see the
    module docstring). `bend` is the one `pieces` was made for."""
    c, light, gains = pieces.c, pieces.light, pieces.gains
    out = np.zeros(3)
    for ch in range(3):
        best = -np.inf
        for s in (0, 1):
            gain = light[:, ch] * gains[s]
            most = np.inf
            for k in (0, 1):
                free, order = pieces.fills[s, k]
                most = min(most, _fill(float(gain[free].sum()), gain[order],
                                       light[order, ch] * c[order, k],
                                       float(sides[k, ch]) + threshold))
            best = max(best, bend * float(sides[s, ch]) + most)
        out[ch] = best
    return out


def _allowances(sides: np.ndarray, bends: np.ndarray, lamps: list | None = None,
                reads: Reads | None = None, threshold: float = 0.0,
                only: Collection[int] | None = None) -> np.ndarray:
    """(E,) the step each seam's bend explains, by Lambert's law: the channel RMS, per channel,
    of `bend x max(|v_a|, |v_b|)`, or, with the layer's `lamps` (`_lamps`), of the larger of that
    and `_seam_bound` (see the module docstring). A seam with no bend gets none. The lamp term is
    worked out for each read seam with a bend under 1 (at 1 or more today's allowance is already
    the brighter side's light), or for the seams `only` names: a seam it leaves out keeps today's
    allowance. `reads` are the seams' reads, needed with `lamps`."""
    allow = bends[:, None] * np.abs(sides).max(axis=1)  # (E, 3)
    if lamps is not None and reads is not None:
        wanted = reads.read & (bends > 0.0) & (bends < 1.0)
        for e in np.nonzero(wanted)[0] if only is None else (i for i in only if wanted[i]):
            allow[e] = np.maximum(allow[e], _seam_bound(lamps, reads, int(e), sides, threshold))
    allow = np.where(bends[:, None] > 0.0, allow, 0.0)
    return np.sqrt(np.mean(allow ** 2, axis=-1))


def _lines(bake: BakeData, layer: str, placement: str, reads: Reads, sides: np.ndarray,
           lamps: list | None = None, only: Collection[int] | None = None) -> np.ndarray:
    """(E,) each seam's line: the noise and error threshold plus its Lambert allowance (`only` as
    in `_allowances`)."""
    threshold = _threshold(bake, layer, placement)
    return threshold + _allowances(sides, reads.bends, lamps, reads, threshold, only)


def _jumps(bake: BakeData, only: Collection[str] | None = None) -> list[tuple]:
    """(part, layer, over, of, worst step, its line, its bend, where) for each part and layer
    with a read seam edge over its line: `over` edges of the `of` read, the one furthest over its
    line, with its step, line, bend and the world position of its first end."""
    wanted = _wanted(only)
    hidden = no_light_map(bake)
    out = []
    for part in sorted(bake.uv):
        if (wanted is not None and part not in wanted) or part in hidden:
            continue
        placement = _placement(part)
        layers = _judged(bake, placement)
        if not layers:
            continue
        reads = _reads(bake, part)
        read = reads.read
        if not read.any():
            continue
        for layer in layers:
            sides = _sides(bake.layers[layer].pixels, reads)
            step = np.where(read, _steps(sides), -np.inf)
            lamps = _lamps(bake, layer, part)
            line = np.where(read, _lines(bake, layer, placement, reads, sides, lamps), np.inf)
            over = step > line
            if over.any():
                worst = int(np.where(over, step - line, -np.inf).argmax())
                out.append((part, layer, int(over.sum()), int(read.sum()), float(step[worst]),
                            float(line[worst]), float(reads.bends[worst]),
                            reads.seams[worst].at[0]))
    return out


def _not_judged(bake: BakeData) -> list[tuple[str, int, int, int, int]]:
    """(part, unread, need, coarse, surface) for each part judged in some layer with a seam edge
    no layer can judge: `unread` of its `need` edges that need a read (`Reads.need_read`) have
    none, and the picture is too coarse (`Reads.too_coarse`) for `coarse` of its `surface` edges
    with a corner bend under 1."""
    hidden = no_light_map(bake)
    out = []
    for part in sorted(bake.uv):
        if part in hidden or not _judged(bake, _placement(part)):
            continue
        reads = _reads(bake, part)
        need = reads.need_read
        unread, coarse = need & ~reads.read, reads.too_coarse
        if unread.any() or coarse.any():
            out.append((part, int(unread.sum()), int(need.sum()), int(coarse.sum()),
                        sum(s.bend < 1.0 for s in reads.seams)))
    return out


def _unread(bake: BakeData) -> list[tuple[str, int, int]]:
    """(part, unread, of) for each part of `_not_judged` with an edge that has no read."""
    return [(part, unread, need) for part, unread, need, _, _ in _not_judged(bake) if unread]


def _unsure(bake: BakeData) -> list[tuple[str, str, int, int]]:
    """(part, layer, unsure, of) for each part and layer with a read seam that is no finding with
    its sides held at 0, but would be one if a held side had the most light it can have
    (`_most_sides`): `unsure` of its `of` read seams."""
    hidden = no_light_map(bake)
    out = []
    for part in sorted(bake.uv):
        placement = _placement(part)
        layers = [] if part in hidden else _judged(bake, placement)
        if not layers:
            continue
        reads = _reads(bake, part)
        read = reads.read
        for layer in layers if read.any() else ():
            pixels = bake.layers[layer].pixels
            sides = _sides(pixels, reads)
            most = np.where(read, _worst_steps(sides, _most_sides(pixels, reads)), -np.inf)
            simple = _lines(bake, layer, placement, reads, sides)
            maybe = np.nonzero(read & (most > simple))[0]
            if not len(maybe):
                continue
            line = _lines(bake, layer, placement, reads, sides, _lamps(bake, layer, part),
                          only=tuple(int(e) for e in maybe))
            unsure = (most[maybe] > line[maybe]) & (_steps(sides)[maybe] <= line[maybe])
            if unsure.any():
                out.append((part, layer, int(unsure.sum()), int(read.sum())))
    return out


def _side_two_taps(bake: BakeData, reads: Reads, index: int) -> np.ndarray:
    """The texels the check reads on side two of seam `index`, less the ones it reads on side
    one: the taps of its counted points only."""
    counts = reads.counts[index]
    taps = _tap_ids(reads.points[index], bake.size)  # (2, 2, 5, 4)
    one = taps[0][:, counts].ravel()
    two = taps[1][:, counts].ravel()
    return np.setdiff1d(two[two >= 0], one)


def _plant(ctx: SceneCtx, layers: list[str], ids: np.ndarray, part: str, bright: bool,
           reads: Reads, index: int) -> SceneCtx:
    new = dict(ctx.bake.layers)
    bend = float(reads.bends[index])
    for name in layers:
        one = ctx.bake.layers[name]
        flat = one.pixels.reshape(-1, 3).copy()
        if bright:
            flat[ids] *= BRIGHTEN
        else:
            sides = _sides(one.pixels, reads)
            lamps = _lamps(ctx.bake, name, part)
            line = float(_lines(ctx.bake, name, _placement(part), reads, sides, lamps,
                                only=(index,))[index])
            # side two may read below 0, where the hold would swallow part of what is added
            raw = _edge_reads(one.pixels, reads)[0][index, 1, reads.counts[index]]
            short = max(0.0, -float(raw.min()))
            flat[ids] += short + STEP_SIGMAS * line / (1.0 - bend)
        new[name] = dataclasses.replace(one, pixels=flat.reshape(one.pixels.shape))
    return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers=new))


class SeamJump:
    name = NAME
    kinds: frozenset[str] = frozenset()  # a scene check: it measures no piece's recipe
    reads = "bake"
    principle = PRINCIPLE
    source = SOURCE

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        bake = ctx.bake
        if bake is None:
            return []
        best = None  # (bend, part, layers, reads, index, ids)
        hidden = no_light_map(bake)
        for part in sorted(bake.uv):
            layers = _judged(bake, _placement(part))
            if not layers or part in hidden:
                continue
            reads = _reads(bake, part)
            for index in np.nonzero(reads.read & reads.need_read)[0]:
                bend = float(reads.bends[int(index)])
                if best is not None and bend >= best[0]:
                    continue
                ids = _side_two_taps(bake, reads, int(index))
                if len(ids):
                    best = (bend, part, layers, reads, int(index), ids)
        if best is not None:
            _, part, layers, reads, index, ids = best
            return [unit(f"seam {part} jump", [
                ("one island's light is 50% brighter",
                 _plant(ctx, layers, ids, part, True, reads, index)),
                ("one island's light is a step above",
                 _plant(ctx, layers, ids, part, False, reads, index))],
                dummy=self._dummy_plant(ctx, layers, _placement(part)))]
        left_out = " on a part that shows its light map" if hidden else ""
        return [PlantUnit("seam jump", (), not_applicable=(
            "no seam edge with a bend under 1 that can be read, with a loaded picture and a "
            f"recorded noise{left_out}, to plant on"))]

    @staticmethod
    def _dummy_plant(ctx: SceneCtx, layers: list[str], placement: str) -> Plant:
        part, bake = _dummy(ctx.bake, layers, placement)
        item = f"seam {part} jump"
        return Plant(f"dummy, one of two flat islands a step above: {item}", item,
                     dataclasses.replace(ctx, bake=bake))

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        if ctx.bake is None:
            return []
        rows: dict[str, list[str]] = {}
        for part, layer, over, of, step, line, bend, at in _jumps(ctx.bake, only):
            where = ", ".join(f"{v:.4g}" for v in at)
            rows.setdefault(part, []).append(
                f"layer {layer!r}: {over} of {of} read seam edges step past their line; the "
                f"worst steps by {step:.4g} over a line of {line:.4g} (bend {bend:.3g}) at "
                f"({where})")
        return [Finding(NAME, f"seam {part} jump", f"light steps across a lightmap seam of "
                                                   f"{part}: " + "; ".join(lines))
                for part, lines in sorted(rows.items())
                if only is None or f"seam {part} jump" in only]

    def coverage(self, ctx: SceneCtx) -> list[str]:
        if ctx.bake is None:
            return []
        rows = _not_judged(ctx.bake)
        return _hidden_lines(ctx.bake) + [Unmeasured(
            f"{NAME}: {unread} of {need} seam edges of {part} with a bend under 1 cannot be read: "
            "a side's island holds no bilinear read inside it at both depths (the unwrap is too "
            "thin there), so the light across them is not judged")
            for part, unread, need, _, _ in rows if unread] + [Unmeasured(
                f"{NAME}: {coarse} of {of} seam edges of {part} whose surface bends by less than "
                "1 cannot be judged: the picture has too few texels there for how fast the "
                "surface turns (a thin cord, or a bevel only a few texels wide), so its normal "
                "turns by 1 or more between the reads and no step of light could be a finding; "
                "more texels a metre bring that turn down to the surface's own")
                for part, _, _, coarse, of in rows if coarse] + [Unmeasured(
                f"{NAME}: layer {layer!r}: {unsure} of {of} read seam edges of {part} cannot be "
                "judged: the light climbs so steeply away from the edge that a side may hold "
                "anything from 0 to its near read there, and the step is past its line for some "
                "of that range")
                for part, layer, unsure, of in _unsure(ctx.bake)]


def _hidden_lines(bake: BakeData) -> list[str]:
    """Informational lines for the parts that show no light map, when a layer's picture is loaded:
    one not-applicable line per placement and material naming them, and one line per placement
    whose record still counts their texels in the noise and error that widen its line."""
    if not any(one.pixels is not None and one.pixels.shape[:2] == (bake.size, bake.size)
               for one in bake.layers.values()):
        return []
    groups: dict[str, dict[str, str]] = {}
    for part, why in no_light_map(bake).items():
        groups.setdefault(_placement(part), {})[part] = why
    out = [f"{NAME}: not applicable (no pixel shows the light map: {why}, so their seams are not "
           f"judged): {', '.join(names)}"
           for _, parts in sorted(groups.items()) for why, names in by_reason(parts).items()]
    for placement, parts in sorted(counted_hidden(bake).items()):
        if not _judged(bake, placement):
            continue
        older = ("this bake.json has no left_out (an older bake)" if bake.left_out is None
                 else "the bake did not leave them out")
        out.append(f"{NAME}: placement {placement!r}: its line still counts the texels of "
                   f"{', '.join(parts)}, which show no light map: {older}, so a large error "
                   "there widens the line of its other parts; bake again to measure them apart")
    return out
