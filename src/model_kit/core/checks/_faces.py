"""Two parts' faces where they touch, read as plane polygons: the pieces of one part's surface that
lie on the other's, how large they are, and whether a wall rings a point.

Several checks read a contact this way (`bearing`, `clearance`, the joints of `connectors`), so a
change here changes each of them.
"""

from __future__ import annotations

import math

import numpy as np

from model_kit.core import geom
from model_kit.core.geom import face_normals
from model_kit.core.tolerances import ENGAGE_RAYS


def normals(tris: np.ndarray) -> np.ndarray:
    """Unit face normals by winding, (N, 3); a zero-area face has none (zeros)."""
    n = face_normals(tris)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(length > 0.0, n / np.where(length > 0.0, length, 1.0), 0.0)


def faces_overlap(part: np.ndarray, host: np.ndarray, touch: float, sunk: float, noise: float
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`bearing.contact_overlap`, which says what a piece is, and the normal of the part face each
    piece is of, (K, 3)."""
    width = 8  # a triangle cut by the five planes has at most 3 + 5 corners
    area, normal, corners = [np.zeros(0)], [np.zeros((0, 3))], [np.zeros((0, width, 3))]
    own = [np.zeros((0, 3))]
    pn, hn = normals(part), normals(host)
    plo, phi = part.min(axis=1), part.max(axis=1)
    hlo, hhi = host.min(axis=1) - touch, host.max(axis=1) + touch
    if len(part) * len(host) <= geom.PAIR_BLOCK:
        near = np.nonzero((pn @ hn.T < -geom.NO_DIRECTION) & (plo[:, None] <= hhi[None]).all(axis=2)
                          & (hlo[None] <= phi[:, None]).all(axis=2))
    else:  # the same pairs in the same order, without testing every face against every other
        i, j = geom.near_pairs(part, host, touch + noise)
        keep = ((np.einsum("kj,kj->k", pn[i], hn[j]) < -geom.NO_DIRECTION)
                & (plo[i] <= hhi[j]).all(axis=1) & (hlo[j] <= phi[i]).all(axis=1))
        near = i[keep], j[keep]
    step = geom.PAIR_BLOCK // width
    for lo in range(0, len(near[0]), step):
        i, j = near[0][lo : lo + step], near[1][lo : lo + step]
        n, face = hn[j], host[j]
        base = np.einsum("kj,kj->k", face[:, 0], n)
        poly, count = part[i], np.full(len(i), 3)
        # no further off than `touch`
        poly, count = geom.clip_convex(poly, count, -n, -(base + touch))
        poly, count = geom.clip_convex(poly, count, n, base - sunk)  # no deeper than `sunk`
        for e in range(3):  # inside the host face's prism, to float noise
            inward = np.cross(n, face[:, (e + 1) % 3] - face[:, e])
            inward /= np.linalg.norm(inward, axis=1, keepdims=True)
            poly, count = geom.clip_convex(
                poly, count, inward, np.einsum("kj,kj->k", face[:, e], inward) - noise)
        # each corner's foot on the host plane, moved to the nearest point of the host face (the
        # corners within noise past an edge go back onto it), and raised again to its own height
        rise = (np.einsum("kmj,kj->km", poly, n) - base[:, None])[..., None] * n[:, None]
        k = poly.shape[1]
        flat = geom.closest_on_triangles(
            (poly - rise).reshape(-1, 3), *(np.repeat(face[:, c], k, axis=0) for c in range(3))
        ).reshape(poly.shape)
        poly = flat + rise
        used = np.arange(width)[None, :] < count[:, None]
        fan = np.cross(poly[:, 1:-1] - poly[:, :1], poly[:, 2:] - poly[:, :1])
        size = 0.5 * np.linalg.norm((fan * used[:, 2:, None]).sum(axis=1), axis=1)
        live = count > 0  # a line or a point is contact too, of no area
        area.append(size[live])
        normal.append(n[live])
        corners.append(np.where(used[live, :, None], flat[live], np.nan))
        own.append(pn[i][live])
    return tuple(np.concatenate(g) for g in (area, normal, corners, own))


def area_on_host(corners: np.ndarray) -> np.ndarray:
    """The area of each piece of a patch as it lies on its host face, from `faces_overlap`'s
    corners. A piece's own area also counts its height over that face, so the edge of an eased
    corner, within float noise past a host's side face, has an area and lies on a line."""
    at = np.where(np.isnan(corners), corners[:, :1], corners)  # an unused corner adds nothing
    fan = np.cross(at[:, 1:-1] - at[:, :1], at[:, 2:] - at[:, :1])
    return 0.5 * np.linalg.norm(fan.sum(axis=1), axis=1)


def patch_extent(corners: np.ndarray) -> float:
    """The diagonal of the box of a patch's corners."""
    every = corners.reshape(-1, 3)
    every = every[~np.isnan(every).any(axis=1)]
    return float(np.linalg.norm(np.ptp(every, axis=0))) if len(every) else 0.0


def wide(corners: np.ndarray, noise: float) -> np.ndarray:
    """Which pieces of a patch each cover more of their host than float `noise` times their own
    extent: the rest are lines and points."""
    own = np.linalg.norm(np.nanmax(corners, axis=1) - np.nanmin(corners, axis=1), axis=1)
    return area_on_host(corners) > noise * own


def has_face(corners: np.ndarray, noise: float) -> bool:
    """Whether a piece of the patch, or a run of joined pieces (corners within float `noise`),
    covers more of its host than `noise` times its own extent. A run, for a round foot's cap is
    cut into slivers; a piece too, so that a long edge joined to a small face does not hide it;
    never the whole patch, whose extent spans the two feet of a long rail."""
    if not len(corners):
        return False
    if wide(corners, noise).any():
        return True
    area = area_on_host(corners)
    per = corners.shape[1] - 2
    verts, faces = geom.weld(fans(corners), noise)
    for _, rows in geom.shells(faces, np.zeros(len(verts), dtype=int)):
        run = np.unique(rows // per)
        if area[run].sum() > noise * patch_extent(corners[run]):
            return True
    return False


def fans(corners: np.ndarray) -> np.ndarray:
    """The triangles of a patch's pieces, `per` to a piece in the pieces' order, all on its first
    corner: (K * per, 3, 3), those past a piece's last corner of no size."""
    at = np.where(np.isnan(corners), corners[:, :1], corners)
    per = at.shape[1] - 2
    return np.stack([np.repeat(at[:, :1], per, axis=1), at[:, 1:-1], at[:, 2:]],
                    axis=2).reshape(-1, 3, 3)


def ringed(host: np.ndarray, points: np.ndarray, axis: np.ndarray, reach: float) -> np.ndarray:
    """Which points the host's wall rings: every one of `ENGAGE_RAYS` rays, spread round the axis
    at right angles to it, meets the host within `reach`. That counts a bore the host closes
    all round, which `geom.inside` misses, and not a cavity wider than the shank's reach."""
    u, v = geom.plane_basis(axis)
    angle = 2.0 * math.pi * np.arange(ENGAGE_RAYS) / ENGAGE_RAYS
    rays = np.outer(np.cos(angle), u) + np.outer(np.sin(angle), v)
    return (geom.ray_counts(host, points, rays, reach) > 0).all(axis=1)
