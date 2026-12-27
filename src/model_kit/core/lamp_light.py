"""The direct light one baked lamp gives a point, as Cycles makes it, in the picture's unit.

`samples(light, baked, at)` splits a lamp, as seen from the world point `at`, into small pieces:
for each, the unit direction `w` from `at` toward it and the light it brings, per channel, in
the bake's picture unit (irradiance / pi). So `sum(light x max(0, n . w))` is the light the
bake holds on a surface of unit normal `n` at `at` when nothing blocks the lamp (Lambert's
cosine law, one piece at a time). A blocked piece brings nothing, so the sum is the most a lamp
can give.

`light` is one record of `bake.json`'s `lights` (the stage light as placed, in the layout's glTF
frame: y up, `direction` the way the light travels), and `baked` is its entry in the layer's
`baked_lights`: the `kind`, `color` and `strength` Blender was given. The strength already holds
the light's `scale` (`blender/stage_scene.make_light` gives Blender `strength x scale`), so the
falloff is measured in the layout's own units, as the bake measured it.

Each kind follows Cycles' own light code (Blender 5.2, `intern/cycles/scene/light.cpp` and
`kernel/light/*.h`), with Blender's defaults for what `make_light` does not set:

- `sun`: radiance `S / (pi sin^2 a)` over a disc of half angle `a = SUN_ANGLE / 2` round
  `-direction` (`SunLight::area`, `eval_fac = 1 / area`): its irradiance at normal incidence is
  `S`, the sun's strength in W/m^2.
- `point`: power `P` watts. With `radius_m` 0 it is an intensity of `P / (4 pi)` per steradian
  (`PointLight::area` is 4, `eval_fac = invarea / pi`), so it gives `P / (4 pi d^2)` at normal
  incidence. With a radius `r` it is Blender's soft-falloff lamp (`use_soft_falloff`, on by
  default): a disc of radius `r` that faces the point, of radiance `P / (4 pi^2 r^2)`
  (`invarea = 1 / (4 pi r^2)`), sampled by its area with the disc's own cosine in the pdf
  (`kernel/light/point.h`, the oriented disc; `light_pdf_area_to_solid_angle`). So it is an even
  cone of half angle `atan(r / d)`, and gives `P / (4 pi (d^2 + r^2))` at normal incidence: the
  bare point far from the lamp, softer near it.
- `spot`: the point's light, times Cycles' cone `smoothstep((cos x - cos h) / ((1 - cos h) b))`
  (`spot_light_attenuation`), `x` the angle of a piece's ray off the spot's axis, `h` the cone's
  half angle (`cone_deg`) and `b` its `blend`; with `blend` 0 the cone is a hard edge.
- `area`: a rectangle `size[0]` by `size[1]` (its local x and y, laid by Blender's
  `to_track_quat("-Z", "Y")`, `blender_frame`) that sends power `P` from its front face, as a
  Lambertian emitter of radiance `P / (pi A)` (`eval_fac = invarea / pi`; the default spread of
  180 degrees changes nothing). A point behind its plane gets none.
- `hemisphere`: none. Its light is the world's, not a lamp's.

How finely. A disc or rectangle is cut into pieces that each span at most `ANGLE_STEP` radians
as seen from the point, each piece weighed by its exact solid angle and aimed at its middle. The
sum's error is the midpoint rule's: second order in the piece's angle where the lamp lies wholly
above a normal's horizon, first order where the horizon cuts it (`max(0, n . w)` bends there).
The error is stated as a share of the lamp's whole light at the point (the sum of its pieces'
light, the most any normal there gets), which stays meaningful where the light itself goes to 0
at the horizon. `ANGLE_STEP` is chosen so that share is within `2^-11`, the relative rounding of
the half float the picture is stored in (IEEE 754 binary16 keeps 11 significant bits): a finer
model is finer than the picture holds. Measured over 3000 random rectangles, points and normals
against Lambert's exact polygon formula: the worst share is 1.2e-4 at 0.0025 rad, against 2.2e-4
at 0.003 and 5.0e-4 at 0.004 (the error does not fall evenly, so the step keeps a margin of four).
`test/core/test_lamp_light.py` repeats the check on its own random set; `test/blender/
test_lamp_light.py` checks each kind against a bake.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from model_kit.core.errors import ManifestError
from model_kit.core.manifest.stage import LIGHT_KINDS

# Radians: the most one piece of a lamp may span, as seen from the lit point. Chosen from the
# sampling's own error (the module docstring): within 2^-11 (half-float rounding) of the lamp's
# whole light, with a margin of four over the worst measured case.
ANGLE_STEP = 0.0025
# Radians: the angle Blender gives a new sun lamp's disc (its default `angle`, 0.526 degrees).
# `make_light` does not set it; test/blender/test_lamp_light.py checks the installed Blender.
SUN_ANGLE = 0.009180432185530663
TRACK_EPS = 1e-4  # Blender's `vec_to_quat` eps: a track direction this close to its axis


def blender_frame(direction) -> np.ndarray:
    """(3, 3) rows: the lamp's local x, y and z axes in the glTF frame, as Blender lays a lamp
    whose `direction` (glTF) is given by `to_track_quat("-Z", "Y")`: local -z along `direction`,
    local x level (Blender's `vec_to_quat`, ported line for line, eps included)."""
    g = np.asarray(direction, float)
    vec = np.array([g[0], -g[2], g[1]])  # glTF to Blender: (x, -z, y)
    length = float(np.linalg.norm(vec))
    if length == 0.0:
        raise ManifestError(f"a lamp's direction {list(direction)} has no length")
    t = -vec  # track -z: the z axis is turned onto -vec
    nor = np.array([-t[1], t[0], 0.0])
    if abs(t[0]) + abs(t[1]) < TRACK_EPS:
        nor[0] = 1.0
    nor /= np.linalg.norm(nor)
    angle = math.acos(max(-1.0, min(1.0, t[2] / length)))
    q = np.array([math.cos(angle / 2), *(nor * math.sin(angle / 2))])
    z_axis = _quat_matrix(q)[:, 2]
    twist = -0.5 * math.atan2(-z_axis[0], -z_axis[1])
    q2 = np.array([math.cos(twist), *(t * math.sin(twist) / length)])
    m = _quat_matrix(_quat_mul(q2, q))
    # Blender to glTF: (x, y, z) -> (x, z, -y), per axis column
    return np.array([[c[0], c[2], -c[1]] for c in m.T])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3],
        a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1]])


def _quat_matrix(q: np.ndarray) -> np.ndarray:
    """The rotation matrix (columns are the turned axes) of a unit quaternion (w, x, y, z)."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors at right angles to `axis` (unit) and to each other."""
    other = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, other)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def _rings(axis: np.ndarray, top: float, measure) -> tuple[np.ndarray, np.ndarray]:
    """Directions round `axis` (unit) out to `top` radians, cut into rings of equal angle no wider
    than `ANGLE_STEP` and each ring into equal arcs no longer than it (3 at least, so a ring's
    pieces balance about the axis); the first ring is one piece, aimed along the axis.
    `measure(a, b)` is the weight of the whole ring from angle `a` to `b`. Returns (k, 3) unit
    directions and (k,) weights."""
    count = max(1, math.ceil(top / ANGLE_STEP))
    edges = np.linspace(0.0, top, count + 1)
    u, v = _basis(axis)
    dirs, weights = [axis], [measure(0.0, edges[1])]
    for a, b in itertools.pairwise(edges[1:]):
        mid = (a + b) / 2
        arcs = max(3, math.ceil(2 * math.pi * math.sin(mid) / ANGLE_STEP))
        phi = (np.arange(arcs) + 0.5) * 2 * math.pi / arcs
        ring = (math.cos(mid) * axis + math.sin(mid) * (np.cos(phi)[:, None] * u
                                                         + np.sin(phi)[:, None] * v))
        dirs.extend(ring)
        weights.extend([measure(a, b) / arcs] * arcs)
    return np.array(dirs), np.array(weights)


def _cone(axis: np.ndarray, half: float) -> tuple[np.ndarray, np.ndarray]:
    """A disc of even radiance seen within `half` radians round `axis`: directions and each
    piece's exact solid angle."""
    return _rings(axis, half, lambda a, b: 2 * math.pi * (math.cos(a) - math.cos(b)))


def _smoothstep(f: np.ndarray) -> np.ndarray:
    f = np.clip(f, 0.0, 1.0)
    return f * f * (3.0 - 2.0 * f)


def _spot(light: dict, dirs: np.ndarray) -> np.ndarray:
    """(k,) Cycles' spot cone for rays that leave the lamp along `-dirs`."""
    axis = np.asarray(light["direction"], float)
    axis /= np.linalg.norm(axis)
    cos_h = math.cos(math.radians(light["cone_deg"]))
    off = -dirs @ axis - cos_h
    blend = float(light["blend"] or 0.0)
    if blend == 0.0:
        return (off > 0.0).astype(float)
    return _smoothstep(off / ((1.0 - cos_h) * blend))


def _rectangle(light: dict, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """An area lamp's pieces as seen from `at`: (k, 3) directions and (k,) exact solid angles.
    Each axis of the rectangle is cut at equal angles from the point (its gnomonic grid), so no
    piece spans more than `ANGLE_STEP` that way. None when `at` is not in front of it."""
    frame = blender_frame(light["direction"])
    ex, ey, ez = frame  # local x, y, z; the light leaves along -z
    rel = at - np.asarray(light["position"], float)
    h = float(-rel @ ez)
    if h <= 0.0:
        return np.zeros((0, 3)), np.zeros(0)
    sx, sy = (float(s) for s in light["size"])
    fx, fy = float(rel @ ex), float(rel @ ey)  # the point's foot on the lamp's plane

    x_lo, x_hi, y_lo, y_hi = -sx / 2 - fx, sx / 2 - fx, -sy / 2 - fy, sy / 2 - fy

    def gap(lo: float, hi: float) -> float:
        return 0.0 if lo <= 0.0 <= hi else min(abs(lo), abs(hi))

    def cuts(lo: float, hi: float, depth: float) -> tuple[np.ndarray, np.ndarray]:
        """Cuts of [lo, hi] at equal angles seen from `depth` away (the nearest the point comes
        to a line along this axis on the rectangle, where the axis looks widest), and each
        piece's middle."""
        a, b = math.atan2(lo, depth), math.atan2(hi, depth)
        angles = np.linspace(a, b, max(1, math.ceil((b - a) / ANGLE_STEP)) + 1)
        return depth * np.tan(angles), depth * np.tan((angles[:-1] + angles[1:]) / 2)
    xs, mid_x = cuts(x_lo, x_hi, math.hypot(h, gap(y_lo, y_hi)))
    ys, mid_y = cuts(y_lo, y_hi, math.hypot(h, gap(x_lo, x_hi)))

    def corner(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The solid angle of the rectangle from the foot to (x, y): summed with signs, any
        rectangle of the plane (Van Oosterom and Strackee's form for a right-angled corner)."""
        return np.arctan(x * y / (h * np.sqrt(x * x + y * y + h * h)))
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    f = corner(gx, gy)
    omega = (f[1:, 1:] - f[:-1, 1:] - f[1:, :-1] + f[:-1, :-1]).ravel()
    mx, my = np.meshgrid(mid_x, mid_y, indexing="ij")
    toward = mx.ravel()[:, None] * ex + my.ravel()[:, None] * ey + h * ez
    return toward / np.linalg.norm(toward, axis=1, keepdims=True), omega


def samples(light: dict, baked: dict, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For one lamp seen from world point `at` (3,): (k, 3) unit directions toward its pieces and
    (k, 3) the light each brings per channel in the picture's unit (irradiance / pi), so
    `sum(light x max(0, n . w))` is its unblocked light on unit normal `n` (see the module
    docstring). A hemisphere, or a point behind an area lamp, gives none (k = 0)."""
    kind = baked["kind"]
    if kind not in LIGHT_KINDS:
        raise ManifestError(f"light {light.get('id')!r} has kind {kind!r}; known: {LIGHT_KINDS}")
    colour = np.asarray(baked["color"], float) * float(baked["strength"])
    at = np.asarray(at, float)
    if kind == "hemisphere":
        return np.zeros((0, 3)), np.zeros((0, 3))
    if kind == "sun":
        axis = -np.asarray(light["direction"], float)
        axis /= np.linalg.norm(axis)
        half = SUN_ANGLE / 2
        dirs, omega = _cone(axis, half)
        radiance = 1.0 / (math.pi * math.sin(half) ** 2)
        return dirs, (radiance * omega / math.pi)[:, None] * colour
    if kind == "area":
        dirs, omega = _rectangle(light, at)
        sx, sy = (float(s) for s in light["size"])
        radiance = 1.0 / (math.pi * sx * sy)
        return dirs, (radiance * omega / math.pi)[:, None] * colour
    # point and spot
    rel = np.asarray(light["position"], float) - at
    d = float(np.linalg.norm(rel))
    if d == 0.0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    r = float(light.get("radius_m") or 0.0)
    if r == 0.0:
        dirs, weight = (rel / d)[None], np.array([1.0 / (4 * math.pi * d * d)])
    else:
        dirs, omega = _cone(rel / d, math.atan2(r, d))
        weight = omega / (4 * math.pi * math.pi * r * r)
    if kind == "spot":
        weight = weight * _spot(light, dirs)
    return dirs, (weight / math.pi)[:, None] * colour
