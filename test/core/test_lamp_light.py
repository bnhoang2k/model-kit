"""`core.lamp_light`: each lamp's pieces sum to the light Lambert's law gives, within the stated
error. The bake itself is the reference in `test/blender/test_lamp_light.py`; here the reference is
the exact integral where one is known.

The stated error: the sampled light on any normal is within 2^-11 (half-float rounding) of the
exact light, as a share of the lamp's whole light at the point (the sum of its pieces' light, the
most any normal there can get). That share is the right scale near the horizon, where the exact
light goes to 0 and a share of it would mean nothing.
"""

import math

import numpy as np
import pytest

from model_kit.core import lamp_light
from model_kit.core.errors import ManifestError

HALF_FLOAT = 2.0 ** -11  # the half float's relative rounding (11 significant bits)
WHITE = {"color": [1.0, 1.0, 1.0], "strength": 1.0}


def lit(light: dict, kind: str, at, n) -> tuple[float, float]:
    """The sampled light on unit normal `n` at `at`, and the lamp's whole light there."""
    dirs, light_i = lamp_light.samples(light, {"kind": kind, **WHITE}, np.asarray(at, float))
    return (float((light_i[:, 0] * np.clip(dirs @ n, 0.0, None)).sum()),
            float(light_i[:, 0].sum()))


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _clip(poly: list, p: np.ndarray, n: np.ndarray) -> list:
    """The part of a polygon on the side of the plane through `p` that `n` faces."""
    out = []
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        da, db = n @ (a - p), n @ (b - p)
        if da >= 0.0:
            out.append(a)
        if (da >= 0.0) != (db >= 0.0):
            out.append(a + da / (da - db) * (b - a))
    return out


def exact_rectangle(light: dict, p: np.ndarray, n: np.ndarray) -> float:
    """An area lamp's light on normal `n` at `p`, exactly: Lambert's polygon formula, E = L / 2
    sum over the edges of (the edge's angle) x (n . the unit normal of the edge's plane through
    p), on the lamp clipped to the half space `n` faces (Lambert, Photometria, 1760; Arvo,
    'Applications of irradiance tensors', SIGGRAPH 1995). In the picture's unit (over pi)."""
    ex, ey, ez = lamp_light.blender_frame(light["direction"])
    c = np.asarray(light["position"], float)
    sx, sy = light["size"]
    if -(p - c) @ ez <= 0.0:
        return 0.0
    poly = _clip([c + a * sx / 2 * ex + b * sy / 2 * ey
                  for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], p, n)
    total = 0.0
    for i, a in enumerate(poly):
        r1, r2 = a - p, poly[(i + 1) % len(poly)] - p
        cross = np.cross(r1, r2)
        size = np.linalg.norm(cross)
        if size > 0.0:
            total += math.atan2(size, r1 @ r2) * (n @ cross) / size
    radiance = 1.0 / (math.pi * sx * sy)
    return abs(total) / 2.0 * radiance / math.pi


def test_an_area_lamp_sums_to_lamberts_polygon_formula():
    """300 rectangles of random size, turn and distance (from 5% of their long side to 5 times
    it), each lighting a random normal at a random point in front, horizon crossings included:
    the sampled light is within 2^-11 of the lamp's whole light of the exact value."""
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(300):
        size = list(rng.uniform(0.1, 3.0, 2))
        light = {"position": [0.0, 0.0, 0.0], "direction": list(rng.normal(size=3)),
                 "size": size}
        p = unit(rng.normal(size=3)) * rng.uniform(0.05, 5.0) * max(size)
        n = unit(rng.normal(size=3))
        got, whole = lit(light, "area", p, n)
        if whole == 0.0:
            assert exact_rectangle(light, p, n) == 0.0
            continue
        worst = max(worst, abs(got - exact_rectangle(light, p, n)) / whole)
    assert worst <= HALF_FLOAT, worst


def test_an_area_lamp_lights_its_front_only():
    light = {"position": [0.0, 1.0, 0.0], "direction": [0.0, -1.0, 0.0], "size": [1.0, 1.0]}
    assert lit(light, "area", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])[0] > 0.0
    dirs, light_i = lamp_light.samples(light, {"kind": "area", **WHITE}, np.array([0, 2.0, 0]))
    assert dirs.shape == (0, 3) and light_i.shape == (0, 3)


@pytest.mark.parametrize("r", [0.0, 0.05, 0.3, 1.0])
def test_a_point_lamp_gives_p_over_4_pi_d2_plus_r2(r):
    """A point lamp of power 1 at distance 2, straight above: `1 / (4 pi (d^2 + r^2))` (the
    bare point at radius 0; an even cone of half angle atan(r / d) otherwise), over pi. Tilted
    by 40 degrees, with the cone wholly above the horizon, it is that times cos 40."""
    light = {"position": [0.0, 2.0, 0.0], "radius_m": r}
    want = 1.0 / (4 * math.pi * (4.0 + r * r)) / math.pi
    straight, whole = lit(light, "point", [0, 0, 0], [0.0, 1.0, 0.0])
    assert abs(straight - want) <= HALF_FLOAT * whole
    tilted, _ = lit(light, "point", [0, 0, 0], unit([math.sin(0.7), math.cos(0.7), 0.0]))
    assert abs(tilted - want * math.cos(0.7)) <= HALF_FLOAT * whole


def test_a_cone_across_the_horizon_matches_a_finer_cut(monkeypatch):
    """A point lamp of radius 0.5 at distance 1.5 (a cone 37 degrees wide) on normals whose
    horizon cuts it: the disc has no simpler exact value there, so the reference is the same sum
    at a step 4 times finer. The horizon makes the midpoint rule's error first order in the step,
    so the finer sum's own error is about a quarter of the coarse one's, and the coarse error is
    at most 4/3 of the gap between them: that must be within 2^-11 of the lamp's whole light."""
    light = {"position": [0.0, 1.5, 0.0], "radius_m": 0.5}
    rng = np.random.default_rng(3)
    normals = [unit([math.sin(a), math.cos(a), 0.0]) for a in np.radians([75, 85, 90, 100])]
    normals += [unit(rng.normal(size=3)) for _ in range(2)]
    coarse = [lit(light, "point", [0, 0, 0], n) for n in normals]
    monkeypatch.setattr(lamp_light, "ANGLE_STEP", lamp_light.ANGLE_STEP / 4)
    fine = [lit(light, "point", [0, 0, 0], n)[0] for n in normals]
    for (got, whole), want in zip(coarse, fine, strict=True):
        assert 4 / 3 * abs(got - want) <= HALF_FLOAT * whole


def test_a_sun_gives_its_strength_at_normal_incidence():
    """A sun of strength 1 lights a surface facing it with irradiance 1, so 1 / pi in the
    picture, and `cos x` of that at `x` off; it is the same everywhere."""
    light = {"direction": [0.0, -1.0, 0.0]}
    for at in ([0, 0, 0], [5.0, -3.0, 2.0]):
        got, whole = lit(light, "sun", at, [0.0, 1.0, 0.0])
        assert abs(got - 1 / math.pi) <= HALF_FLOAT * whole
        got, _ = lit(light, "sun", at, unit([math.sin(1.0), math.cos(1.0), 0.0]))
        assert abs(got - math.cos(1.0) / math.pi) <= HALF_FLOAT * whole


def test_a_spot_follows_cycles_smoothstep():
    """A bare spot (radius 0) straight down, cone 30 degrees, blend 0.5: on the axis it is the
    point's light; at an angle `x` off it is that times `smoothstep((cos x - cos 30) / ((1 - cos
    30) 0.5))`; outside the cone it is dark. With blend 0 the edge is hard."""
    spot = {"position": [0.0, 1.0, 0.0], "direction": [0.0, -1.0, 0.0], "cone_deg": 30.0,
            "blend": 0.5}
    point = {"position": [0.0, 1.0, 0.0]}
    for x_deg in (0.0, 20.0, 26.0, 29.0, 31.0):
        x = math.radians(x_deg)
        at = [math.tan(x), 0.0, 0.0]
        n = unit(np.array([0.0, 1.0, 0.0]) - at)  # facing the lamp
        f = (math.cos(x) - math.cos(math.radians(30))) / ((1 - math.cos(math.radians(30))) * 0.5)
        f = min(max(f, 0.0), 1.0)
        want = lit(point, "point", at, n)[0] * f * f * (3 - 2 * f)
        assert lit(spot, "spot", at, n)[0] == pytest.approx(want, rel=1e-12, abs=1e-15)
    hard = {**spot, "blend": 0.0}
    assert lit(hard, "spot", [math.tan(math.radians(29.9)), 0, 0], [0, 1, 0])[0] > 0.0
    assert lit(hard, "spot", [math.tan(math.radians(30.1)), 0, 0], [0, 1, 0])[0] == 0.0


def test_colour_and_strength_scale_the_light():
    light = {"position": [0.0, 2.0, 0.0]}
    _, one = lamp_light.samples(light, {"kind": "point", **WHITE}, np.zeros(3))
    _, more = lamp_light.samples(light, {"kind": "point", "color": [1.0, 0.5, 0.25],
                                         "strength": 3.0}, np.zeros(3))
    assert np.allclose(more, one * [3.0, 1.5, 0.75])


def test_a_hemisphere_gives_no_lamp_light_and_an_unknown_kind_is_refused():
    dirs, light_i = lamp_light.samples({}, {"kind": "hemisphere", **WHITE}, np.zeros(3))
    assert dirs.shape == (0, 3) and light_i.shape == (0, 3)
    with pytest.raises(ManifestError, match="kind 'laser'"):
        lamp_light.samples({"id": "x"}, {"kind": "laser", **WHITE}, np.zeros(3))


@pytest.mark.parametrize("direction", [[0.0, -1.2, -1.0], [1.2, -1.1, -0.9], [0.3, -0.2, 0.9],
                                       [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
def test_the_lamp_frame_tracks_its_direction_with_x_level(direction):
    """Local -z runs along the direction, the frame is right-handed and orthonormal, and local x
    is level (no glTF y), as Blender's `to_track_quat("-Z", "Y")` lays it. Straight down or up,
    Blender keeps x along +x. Blender's own answer is checked in test/blender/test_lamp_light.py."""
    x, y, z = lamp_light.blender_frame(direction)
    assert np.allclose(-z, unit(direction))
    assert np.allclose(np.cross(x, y), z) and np.allclose([x @ x, y @ y, x @ y], [1, 1, 0])
    assert abs(x[1]) < 1e-12
    if abs(direction[0]) + abs(direction[2]) == 0.0:
        assert np.allclose(x, [1.0, 0.0, 0.0])
