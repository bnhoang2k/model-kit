"""Two parts turned about one axis, judged as the rounds they stand for.

Not a check. `_contact.fit_of` is the way in.

A mesh cannot say whether a wall of 24 facets is a round or a prism. A part's record can: a part
declared turned (`PartKind.turned`) has a true shape, its profile spun about its axis, and the
corners of its facets lie on that shape. For two such parts on one axis the question whether they
share space, or whether one lies over the other's edge, is a question about two profiles in
(radius, height), and it has an exact answer.

The answer is only ever yes or no. A check that has a finding, read from the facets as they are
drawn, drops it when the exact answer is zero, and else keeps it as it was read: no smaller depth
is worked out here, and no part of an overlap is let go.

The declaration is not trusted alone. `fit_of` finds one axis for both meshes together and then
requires of each, to weld precision:

- every corner lies on that axis or on a ring about it, at equal angles;
- a ring's edge turns by less than the style's crease angle (a six-sided nut is a prism, however
  it was made);
- every face runs between two rings within one step of the ring, once for each step all the way
  round, or closes one ring (a flat end), and the surface is closed;
- each shell's profile is one outline that nowhere crosses, touches or retraces itself.

A part that is cut, bent, dented, scaled unevenly, off the other's axis or tilted fails one of
these, and there is no `Fit`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from model_kit.core import geom
from model_kit.core.geom import face_normals

# One shell's profile: the ends of its lines, (N, 2, 2), each end (radius, height). Flat lines
# are left out: they bound no height.
Profile = np.ndarray
# Where in a slice between two heights its ends are read, as a share of it: beside the end, since a
# flat line may lie at the height itself.
_END = 1e-6


@dataclass(frozen=True, eq=False)
class Turned:
    """A mesh that is a round about a known axis."""
    shells: list[Profile]
    band: np.ndarray  # (T,) which line of the profile each triangle belongs to
    span: np.ndarray  # (T, 2) the least and greatest radius of that line's round


@dataclass(frozen=True, eq=False)
class Fit:
    """Two turned parts on one axis."""
    axis: np.ndarray
    a: Turned
    b: Turned
    noise: float

    def apart(self) -> bool:
        """True when the two rounds share no space: their profiles share no area wider and higher
        than float noise. Each shell counts as filled, so a hollow or an overlap of shells never
        hides any."""
        return not any(_share(p, q, self.noise) for p in self.a.shells for q in self.b.shells)

    def seated(self, seat: np.ndarray, bears: np.ndarray, n: np.ndarray) -> bool:
        """True when the rounds of `a`'s faces `seat` lie wholly over the rounds of `b`'s faces
        `bears` (row numbers), seen along the axis. False when the contact direction `n` is not
        the axis. A round of `b` counts only when every face of it is in `bears`, and a hole in `b`
        is not covered."""
        reach = max(float(self.a.span.max()), float(self.b.span.max()))
        if np.linalg.norm(np.cross(n, self.axis)) * reach > self.noise:
            return False
        lit = np.isin(np.arange(len(self.b.band)), bears)
        whole = ~np.isin(self.b.band, self.b.band[~lit])
        joined: list[list[float]] = []
        for lo, hi in np.unique(self.b.span[whole], axis=0):  # sorted by the inner radius
            if joined and lo <= joined[-1][1] + self.noise:
                joined[-1][1] = max(joined[-1][1], hi)
            else:
                joined.append([lo, hi])
        return all(any(lo >= x - self.noise and hi <= y + self.noise for x, y in joined)
                   for lo, hi in np.unique(self.a.span[seat], axis=0))


def fit(a: np.ndarray, b: np.ndarray, crease_deg: float, noise: float) -> Fit | None:
    """The `Fit` of two meshes, or None when they are not both rounds about one axis."""
    corners = [geom.weld(tris, noise)[0] for tris in (a, b)]
    both = np.concatenate(corners)
    centre = both.mean(axis=0)  # the middle of a full ring lies on its axis
    faces = np.concatenate([a, b])
    for spread in (both - centre, face_normals(faces)):
        # Full rings spread alike across the axis, so the axis is the direction that stands apart.
        # Either spread can be a tie (a post as high as it is wide), and the two seldom are at once.
        value, vector = np.linalg.eigh(spread.T @ spread)
        axis = vector[:, 0 if value[1] - value[0] > value[2] - value[1] else 2]
        made = [_turned(tris, centre, axis, crease_deg, noise) for tris in (a, b)]
        if made[0] is not None and made[1] is not None:
            return Fit(axis, made[0], made[1], noise)
    return None


def _turned(tris: np.ndarray, centre: np.ndarray, axis: np.ndarray, crease_deg: float,
            noise: float) -> Turned | None:
    """The mesh as a round about the axis, or None when it is not one (the module's docstring)."""
    u = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
    u /= np.linalg.norm(u)
    x, y, height = np.moveaxis((tris - centre) @ np.stack([u, np.cross(axis, u), axis]).T, -1, 0)
    radius = np.hypot(x, y)
    radius[radius <= noise] = 0.0
    rings, ring = geom.weld(np.stack([radius, height, np.zeros_like(radius)], axis=-1), noise)
    on_axis = rings[ring, 0] == 0.0
    angle = np.arctan2(y, x)
    shells = []
    band, span = np.zeros(len(tris), dtype=np.intp), np.zeros((len(tris), 2))
    for _, rows in geom.shells(ring, np.zeros(len(rings), dtype=np.intp)):
        at, pole = ring[rows], on_axis[rows]
        start = angle[rows].flat[np.argmax(radius[rows])]  # the corner whose place is surest
        turn = np.where(pole, 0.0, angle[rows] - start)
        across = np.abs(np.angle(np.exp(1j * (turn - np.roll(turn, 1, axis=1)))))
        steps = across[~pole & ~np.roll(pole, 1, axis=1) & (across * radius[rows] > noise)]
        sides = round(2 * np.pi / steps.min()) if len(steps) else 0
        if not sides or not 360.0 / sides < crease_deg:
            return None
        place = np.round(turn * sides / (2 * np.pi))
        if (np.abs(turn - place * 2 * np.pi / sides) * radius[rows] > noise).any():
            return None  # a corner off its place on the ring
        place = place.astype(np.intp) % sides
        if not geom.is_closed(np.stack([at, place, np.zeros_like(at)], axis=-1).astype(float)):
            return None
        # Each face with its corner on the other ring last: two corners of one ring, then that one.
        last = np.argmax(np.roll(at, -1, axis=1) == np.roll(at, 1, axis=1), axis=1)
        order = (last[:, None] + [1, 2, 0]) % 3
        at, place, pole = (np.take_along_axis(v, order, axis=1) for v in (at, place, pole))
        end = (at == at[:, :1]).all(axis=1)  # a face of a flat end that closes one ring
        step = (place[:, 1] - place[:, 0]) % sides
        first = np.where(step == 1, place[:, 0], place[:, 1])
        within = pole[:, 2] | (place[:, 2] == place[:, 0]) | (place[:, 2] == place[:, 1])
        one_step = (step == 1) | (step == sides - 1)
        between = (at[:, 0] == at[:, 1]) & ~pole[:, 0] & within & one_step
        if not (end | between).all():
            return None
        lines, count = np.unique(at[~end][:, [0, 2]], axis=0, return_counts=True)
        placed = np.unique(np.column_stack([at[~end][:, [0, 2]], first[~end]]), axis=0)
        if (count != sides).any() or len(placed) != count.sum():
            return None  # a line of the profile that does not go once all the way round
        profile = rings[np.unique(np.sort(lines, axis=1), axis=0), :2]
        ends, count = np.unique(at[end][:, 0], return_counts=True)
        rims = rings[ends, :2]
        if (count != sides - 2).any() or (rims[:, 0] == 0.0).any():
            return None  # two flat ends on one ring, or one of no width
        if not _simple(np.concatenate([profile, np.stack([rims, rims * [0.0, 1.0]], axis=1)]), noise):
            return None
        profile = profile[profile[:, 0, 1] != profile[:, 1, 1]]
        shells.append(profile)
        pair = np.sort(at[:, [0, 2]], axis=1)
        band[rows] = pair[:, 0] * len(rings) + pair[:, 1]
        span[rows] = np.sort(rings[pair, 0], axis=1)
        span[rows[end], 0] = 0.0
    return Turned(shells, band, span)


def _simple(lines: Profile, noise: float) -> bool:
    """True when the lines, flat ends included, are one outline that nowhere meets itself: from the
    axis to the axis, or a closed loop off it. Only then is "inside" one thing. Where an outline
    crosses, touches or retraces itself, or two solids meet on the axis, a zone can be covered
    twice, and `_filled` would take the metal there for a hollow."""
    flat = np.pad(lines[:, [0, 1, 1]], ((0, 0), (0, 0), (0, 1)))  # as triangles, for the weld
    corners, name = geom.weld(flat, noise)
    ways = np.bincount(name[:, :2].ravel(), minlength=len(corners))
    if (ways != np.where(corners[:, 0] == 0.0, 1, 2)).any():
        return False
    start, along = lines[:, 0], lines[:, 1] - lines[:, 0]
    away = corners[:, None, :2] - start
    share = np.clip((away * along).sum(axis=2) / (along * along).sum(axis=1), 0.0, 1.0)
    near = np.linalg.norm(away - share[..., None] * along, axis=2) <= noise
    for own in name[:, :2].T:
        near[own, np.arange(len(lines))] = False
    return not near.any() and not any(True for _ in _crossings(lines, lines, inside=True))


def _crossings(p: Profile, q: Profile, inside: bool = False) -> Iterator[float]:
    """The heights at which a line of `p` crosses a line of `q`; with `inside`, only where they
    cross between their ends."""
    margin = geom.TIE_DISTANCE if inside else -geom.TIE_DISTANCE
    for start, end in p:
        d, e = end - start, q[:, 1] - q[:, 0]
        w, across = q[:, 0] - start, d[0] * e[:, 1] - d[1] * e[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):  # parallel lines give no number
            t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / across
            s = (w[:, 0] * d[1] - w[:, 1] * d[0]) / across
        ok = (t > margin) & (t < 1 - margin) & (s > margin) & (s < 1 - margin)
        yield from start[1] + t[ok] * d[1]


def _filled(p: Profile, height: float) -> np.ndarray:
    """The (inner, outer) radii of the solid at a height that no corner lies at, (N, 2). Read from
    outside in, so where the count is odd the last run reaches the axis."""
    p = p[(p[:, :, 1].min(axis=1) < height) & (p[:, :, 1].max(axis=1) > height)]
    share = (height - p[:, 0, 1]) / (p[:, 1, 1] - p[:, 0, 1])
    radii = np.sort(p[:, 0, 0] + share * (p[:, 1, 0] - p[:, 0, 0]))[::-1]
    return np.append(radii, [0.0] * (len(radii) % 2)).reshape(-1, 2)[:, ::-1]


def _share(p: Profile, q: Profile, noise: float) -> bool:
    """True when two profiles share area. Between two neighbouring heights of all their corners and
    crossings no lines cross, so the width they share there is linear, and it is widest at one end.
    The heights of neighbouring slices that share more than float noise in width add up."""
    levels = np.unique(np.concatenate([p[:, :, 1].ravel(), q[:, :, 1].ravel(),
                                       list(_crossings(p, q))]))
    run = 0.0
    for lo, hi in pairwise(levels):
        run += hi - lo
        if not any(_width(p, q, lo + at * (hi - lo)) > noise for at in (_END, 1.0 - _END)):
            run = 0.0
        if run > noise:
            return True
    return False


def _width(p: Profile, q: Profile, height: float) -> float:
    """The widest run of radii that both solids fill at a height."""
    x, y = _filled(p, height)[:, None], _filled(q, height)[None]
    both = np.minimum(x[..., 1], y[..., 1]) - np.maximum(x[..., 0], y[..., 0])
    return float(both.max(initial=0.0))
