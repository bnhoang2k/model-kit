import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from model_kit.core import stage_lights
from model_kit.core.errors import ManifestError
from model_kit.core.manifest import Layout, LayoutPlacement, PieceLight, load_stage
from model_kit.core.manifest.stage import LIGHT_KINDS
from model_kit.core.stage_lights import lights_spec, record_differences, resolve_lights

Q = (0.0, 0.0, 0.0, 1.0)
TURN_Y90 = (0.0, 0.70710678, 0.0, 0.70710678)  # a quarter turn about y: +x goes to -z

BULB = PieceLight("bulb", "point", (0.5, 1.0, 0.0), "shade", ("shade",), "why", radius=0.02)
BEAM = PieceLight("beam", "spot", (0.0, 1.0, 0.0), "head", (), "why", axis=(1.0, 0.0, 0.0),
                  cone_deg=30.0, blend=0.2)
PACKS = {"shop": SimpleNamespace(pieces={
    "Lamp": SimpleNamespace(lights=(BULB, BEAM)),
    "Box": SimpleNamespace(lights=()),
})}
BULB_ONLY = {"shop": SimpleNamespace(pieces={
    "Lamp": SimpleNamespace(lights=(BULB,)),
    "Box": SimpleNamespace(lights=()),
})}

LAMP_LAYER = {"layer": "lamp"}
U = 0.747
LIGHTS = {
    "sun": {"kind": "sun", "position": [0, 5, 0], "direction": [0, -1, 0], "layer": "window"},
    "point": {"kind": "point", "position": [1, 2, 0], "layer": "window"},
    "spot": {"kind": "spot", "position": [0, 3, 0], "direction": [0, -1, 0], "cone_deg": 30,
             "blend": 0.2, "layer": "window"},
    "area": {"kind": "area", "position": [0, 3, 1], "direction": [0, -1, 0], "size": [1, 2],
             "layer": "window"},
    "hemi": {"kind": "hemisphere", "sky_ground": "sky", "position": [0, 0, 0],
             "layer": "window"},
}
AREA = {"subjects": ["host", "guest"], "height": 2.0, "margin": 0.5, "blend": 0.6,
        "layer": "work"}


def layout(*placed: tuple[str, str, tuple, tuple]) -> Layout:
    return Layout("room", "gltf", {
        pid: LayoutPlacement(pid, "shop", piece, pos, quat) for pid, piece, pos, quat in placed
    }, {})


def lamp(pid="lamp", pos=(2.0, 0.0, 3.0), quat=Q):
    return (pid, "Lamp", pos, quat)


def hosts():
    return layout(("host", "Box", (0.0, 0.0, 0.0), Q), ("guest", "Box", (2.0, 0.0, 0.0), Q))


def stage_of(tmp_path, **over):
    data = {
        "stage": 2, "layout": "room", "mode": "indirect", "texels_per_m": 256,
        "samples": 256, "seed": 1, "layers": ["window", "lamp"], "live": [],
        "lights": {"sun": {"kind": "sun", "position": [0, 5, 0], "direction": [0, -1, 0],
                           "layer": "window"}},
        "piece_lights": {"lamp.bulb": LAMP_LAYER, "lamp.beam": LAMP_LAYER},
        "cameras": {"main": {"position": [0, 1, 3], "target": [0, 1, 0], "fov_deg": 50,
                             "aspect": 1.5}},
    } | over
    data = {k: v for k, v in data.items() if v is not None}
    path = tmp_path / "room.stage.json"
    path.write_text(json.dumps(data))
    return load_stage(path)


def v1_stage(tmp_path):
    return stage_of(tmp_path, stage=1, layers=["window"], piece_lights=None)


def work_stage(tmp_path, **area):
    return stage_of(tmp_path, layers=["window", "work"], piece_lights={},
                    work_areas={"talk": AREA | area})


def lit(stage, lay, packs=PACKS, units_per_metre=1.0):
    return resolve_lights(stage, lay, packs, units_per_metre=units_per_metre)


def test_version_1_gives_the_stage_lights_unchanged(tmp_path):
    stage = v1_stage(tmp_path)
    assert lit(stage, hosts()) == stage.lights


def test_a_version_1_stage_over_a_piece_with_a_light_is_refused(tmp_path):
    with pytest.raises(ManifestError, match="version 2"):
        lit(v1_stage(tmp_path), layout(lamp()))


def test_point_spot_and_area_lights_take_the_square_of_the_scale(tmp_path):
    stage = stage_of(tmp_path, lights=LIGHTS, layers=["window", "lamp", "work"],
                     work_areas={"talk": AREA})
    lay = layout(lamp(), ("host", "Box", (0.0, 0.0, 0.0), Q), ("guest", "Box", (2.0, 0.0, 0.0), Q))
    out = lit(stage, lay, units_per_metre=U)
    for lid in ("point", "spot", "area", "lamp.bulb", "lamp.beam", "talk"):
        assert out[lid].scale == pytest.approx(U ** 2)
    assert out["sun"].scale == 1.0 and out["hemi"].scale == 1.0


def test_every_kind_of_light_has_a_scale_and_no_other_word_has_one():
    """A kind missing here would be baked at the wrong strength in a scene at another scale."""
    assert all(stage_lights._scale(kind, U) in (1.0, U ** 2) for kind in LIGHT_KINDS)
    with pytest.raises(ManifestError, match="'disk' has no known scale"):
        stage_lights._scale("disk", U)


def test_a_version_2_stage_at_scale_1_has_factor_1(tmp_path):
    stage = stage_of(tmp_path, lights=LIGHTS)
    assert all(light.scale == 1.0 for light in
               lit(stage, layout(lamp()), units_per_metre=1.0).values())


def test_a_version_1_stage_takes_no_factor(tmp_path):
    stage = v1_stage(tmp_path)
    out = lit(stage, hosts(), units_per_metre=2.0)
    assert out == stage.lights
    assert all(light.scale == 1.0 and light.glow == () for light in out.values())


def test_a_piece_light_names_its_glow_objects(tmp_path):
    out = lit(stage_of(tmp_path), layout(lamp()))
    assert out["lamp.bulb"].glow == ("lamp/shade",)
    assert out["lamp.beam"].glow == () and out["sun"].glow == ()


def test_a_lamp_placed_twice_names_each_placements_glow(tmp_path):
    stage = stage_of(tmp_path, piece_lights={"lamp_a.bulb": LAMP_LAYER,
                                             "lamp_b.bulb": LAMP_LAYER})
    out = lit(stage, layout(lamp("lamp_a"), lamp("lamp_b", (5.0, 0.0, 0.0))), BULB_ONLY)
    assert out["lamp_a.bulb"].glow == ("lamp_a/shade",)
    assert out["lamp_b.bulb"].glow == ("lamp_b/shade",)


def test_a_version_1_stage_at_another_scale_is_allowed(tmp_path):
    stage = v1_stage(tmp_path)
    assert lit(stage, hosts(), units_per_metre=2.0) == stage.lights


def test_a_piece_light_takes_its_placements_place(tmp_path):
    out = lit(stage_of(tmp_path), layout(lamp()))
    light = out["lamp.bulb"]
    assert light.kind == "point" and light.layer == "lamp" and light.radius_m == 0.02
    assert light.position == pytest.approx((2.5, 1.0, 3.0))


def test_a_moved_and_turned_lamp_moves_its_light(tmp_path):
    out = lit(stage_of(tmp_path), layout(lamp(quat=TURN_Y90)))
    assert out["lamp.bulb"].position == pytest.approx((2.0, 1.0, 2.5))
    assert out["lamp.beam"].direction == pytest.approx((0.0, 0.0, -1.0))
    assert out["lamp.beam"].cone_deg == 30.0 and out["lamp.beam"].blend == 0.2


def test_a_lamp_placed_twice_gives_two_lights(tmp_path):
    stage = stage_of(tmp_path, piece_lights={"lamp_a.bulb": LAMP_LAYER,
                                             "lamp_b.bulb": LAMP_LAYER})
    out = lit(stage, layout(lamp("lamp_a"), lamp("lamp_b", (5.0, 0.0, 0.0))), BULB_ONLY)
    assert {"lamp_a.bulb", "lamp_b.bulb"} <= set(out)
    # BULB sits (0.5, 1.0, 0.0) in the lamp's frame; each placement has no turn.
    assert out["lamp_a.bulb"].position == pytest.approx((2.5, 1.0, 3.0))
    assert out["lamp_b.bulb"].position == pytest.approx((5.5, 1.0, 0.0))


def test_a_derived_light_with_no_layer_is_named(tmp_path):
    stage = stage_of(tmp_path, piece_lights={"lamp_a.bulb": LAMP_LAYER})
    with pytest.raises(ManifestError, match=r"lamp_b\.bulb.*no layer"):
        lit(stage, layout(lamp("lamp_a"), lamp("lamp_b")), BULB_ONLY)


def test_a_piece_lights_key_that_matches_nothing_lists_the_real_ids(tmp_path):
    stage = stage_of(tmp_path, piece_lights={"lamp.blub": LAMP_LAYER})
    with pytest.raises(ManifestError, match=r"lamp\.blub.*lamp\.bulb"):
        lit(stage, layout(lamp()), BULB_ONLY)


def test_a_light_on_a_live_placement_is_refused(tmp_path):
    stage = stage_of(tmp_path, live=["lamp"], piece_lights={"lamp.bulb": LAMP_LAYER})
    with pytest.raises(ManifestError, match=r"live.*lamp\.bulb"):
        lit(stage, layout(lamp(), ("box", "Box", (0.0, 0.0, 0.0), Q)), BULB_ONLY)


def test_order_is_stage_then_pieces_then_work_areas(tmp_path):
    stage = stage_of(tmp_path, layers=["window", "lamp", "work"],
                     piece_lights={"lamp.bulb": LAMP_LAYER},
                     work_areas={"talk": AREA | {"subjects": ["lamp"]}})
    out = lit(stage, layout(lamp(), ("box", "Box", (0.0, 0.0, 0.0), Q)), BULB_ONLY)
    assert list(out) == ["sun", "lamp.bulb", "talk"]


def test_a_work_area_makes_a_spot_over_its_subjects(tmp_path):
    light = lit(work_stage(tmp_path), hosts())["talk"]
    assert light.kind == "spot" and light.blend == 0.6 and light.layer == "work"
    assert light.position == pytest.approx((1.0, 2.0, 0.0))
    assert light.direction == pytest.approx((0.0, -1.0, 0.0))
    assert light.cone_deg == pytest.approx(math.degrees(math.atan(1.5 / 2.0)))  # 36.87


def test_a_work_area_counts_fixed_points(tmp_path):
    stage = work_stage(tmp_path, subjects=["host"], points=[[4, 0, 0]])
    assert lit(stage, hosts())["talk"].position == pytest.approx((2.0, 2.0, 0.0))


def test_a_tilted_work_light_still_sits_height_above_the_centre(tmp_path):
    stage = work_stage(tmp_path, direction=[0, -1, -1])
    assert lit(stage, hosts())["talk"].position == pytest.approx((1.0, 2.0, 2.0))


def test_a_work_area_with_no_reach_is_refused(tmp_path):
    stage = work_stage(tmp_path, subjects=["host"], margin=0)
    with pytest.raises(ManifestError, match=r"talk.*no reach"):
        lit(stage, hosts())


def risers(low: float, high: float) -> Layout:
    return layout(("host", "Box", (-2.0, low, 0.0), Q), ("guest", "Box", (2.0, high, 0.5), Q))


@pytest.mark.parametrize("direction", [[0, -1, 0], [1, -1, 0], [-0.4, -1, 0.7], [0, -1, 1e-9]])
@pytest.mark.parametrize("heights", [(0.0, 0.0), (0.0, 1.2), (0.6, -0.3)])
@pytest.mark.parametrize("margin", [0.0, 0.3])
def test_a_work_areas_cone_holds_every_subject_and_its_margin(tmp_path, direction, heights,
                                                              margin):
    """Every subject, and every point `margin` away from one on its own level, lies inside the
    cone, whatever their heights and the light's tilt; and the cone is no wider than that."""
    stage = work_stage(tmp_path, direction=direction, height=3.0, margin=margin)
    light = lit(stage, risers(*heights))["talk"]
    turn = np.linspace(0, 2 * np.pi, 7201)
    ring = margin * np.stack([np.cos(turn), 0 * turn, np.sin(turn)], axis=1)
    lines = np.concatenate([np.array(p.position) + ring for p in risers(*heights).placements.values()])
    lines -= light.position
    along = lines @ np.array(light.direction) / np.linalg.norm(lines, axis=1)
    widest = math.degrees(math.acos(along.min()))
    assert widest - 1e-6 <= light.cone_deg <= widest + 1e-4


@pytest.mark.parametrize("area, says", [
    ({"height": 0.5}, r"talk.*not above guest"),
    ({"height": 0.7, "direction": [-1, -1, 0]}, r"talk.*needs a cone of"),
])
def test_a_work_area_no_spot_can_light_is_refused(tmp_path, area, says):
    with pytest.raises(ManifestError, match=says):
        lit(work_stage(tmp_path, **area), risers(0.0, 1.2))


def test_a_work_area_subject_must_be_a_placement(tmp_path):
    stage = work_stage(tmp_path, subjects=["nobody"])
    with pytest.raises(ManifestError, match="nobody"):
        lit(stage, hosts())


def test_lights_spec_has_the_bakes_keys(tmp_path):
    spec = lights_spec(lit(stage_of(tmp_path), layout(lamp())))
    assert set(spec[0]) == {"id", "kind", "position", "direction", "size", "cone_deg",
                            "blend", "radius_m", "sky_ground", "layer", "glow", "scale",
                            "live"}
    assert spec[0]["position"] == [0.0, 5.0, 0.0] and spec[0]["size"] is None


def test_a_light_on_a_full_layer_is_not_live(tmp_path):
    """The bake holds the direct light of a layer in `full_layers`, so its lights are recorded
    as not live and a page makes no live light for them. Every other light stays live."""
    plain = {li["id"]: li["live"] for li in lights_spec(lit(stage_of(tmp_path), layout(lamp())))}
    assert set(plain.values()) == {True}
    full = stage_of(tmp_path, full_layers=["window"])
    assert {li["id"]: li["live"] for li in lights_spec(lit(full, layout(lamp())))} == (
        plain | {"sun": False})


def test_lights_spec_carries_glow_and_scale(tmp_path):
    spec = {li["id"]: li for li in lights_spec(lit(stage_of(tmp_path), layout(lamp()),
                                                   units_per_metre=U))}
    assert spec["lamp.bulb"]["glow"] == ["lamp/shade"]
    assert spec["lamp.bulb"]["scale"] == pytest.approx(U ** 2) and spec["sun"]["scale"] == 1.0


def recorded(stage, lights) -> dict:
    """What `bake.json` keeps of a stage, as it reads back from the file."""
    return json.loads(json.dumps({
        "mode": stage.mode, "live": sorted(stage.live), "full_layers": sorted(stage.full_layers),
        "layers": {name: {} for name in stage.layers}, "lights": lights}))


def test_a_bakes_own_stage_has_no_differences(tmp_path):
    """Its last bits may differ: another machine turned the piece light. So may its camera."""
    stage = stage_of(tmp_path)
    lights = lights_spec(lit(stage, layout(lamp())))
    record = recorded(stage, lights)
    record["lights"][1]["position"][0] *= 1 + 1e-15
    assert record_differences(record, stage, lights) == []


@pytest.mark.parametrize("change, says", [
    ({"lights": {"sun": LIGHTS["sun"] | {"direction": [1, -1, 0]}}},
     "light 'sun' has another direction"),
    ({"mode": "full"}, "the bake's mode is 'indirect', the stage's 'full'"),
    ({"full_layers": ["lamp"]}, "the bake's full_layers are [], the stage's ['lamp']"),
    ({"layers": ["window", "lamp", "more"], "lights": {
        "sun": LIGHTS["sun"], "extra": LIGHTS["sun"] | {"layer": "more"}}},
     "the stage has light 'extra', which the bake lacks"),
    ({"live": ["chair"]}, "the bake's live placements are [], the stage's ['chair']"),
])
def test_a_stage_edited_after_the_bake_is_named(tmp_path, change, says):
    was = stage_of(tmp_path)
    record = recorded(was, lights_spec(lit(was, layout(lamp()))))
    now = stage_of(tmp_path, **change)
    assert says in record_differences(record, now, lights_spec(lit(now, layout(lamp()))))


@pytest.mark.parametrize("kind", ["sun", "hemisphere", "point"])
def test_only_what_changes_the_light_is_a_difference(tmp_path, kind):
    """A sun or a sky shines from everywhere, whatever its place; a glow list has no order; and a
    light under another name is the same light. A lamp's place is another matter."""
    stage = stage_of(tmp_path)
    light = {"id": "a", "kind": kind, "position": [0, 5, 0], "layer": "window", "glow": ["x", "y"]}
    record = recorded(stage, [light])
    assert record_differences(record, stage, [light | {"id": "b", "glow": ["y", "x"]}]) == []
    assert record_differences(record, stage, [light | {"position": [1, 5, 0]}]) == (
        ["light 'a' has another position"] if kind == "point" else [])


def test_a_record_with_no_lights_says_so(tmp_path):
    stage = stage_of(tmp_path)
    record = recorded(stage, [])
    del record["lights"]
    assert record_differences(record, stage, []) == ["it does not say which lights it holds"]
