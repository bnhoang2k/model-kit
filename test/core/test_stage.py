import json
from pathlib import Path

import pytest

from model_kit.core.errors import ManifestError
from model_kit.core.manifest import (
    LayerLook,
    Layout,
    LayoutPlacement,
    ReflectionPoint,
    Stage,
    StageCamera,
    StageLight,
    check_stage,
    load_stage,
)

Q = (0.0, 0.0, 0.0, 1.0)


def layouts(*ids: str) -> dict[str, Layout]:
    placements = {i: LayoutPlacement(i, "shop", "Box", (0.0, 0.0, 0.0), Q) for i in ids}
    return {"room": Layout("room", "gltf", placements, {})}


def stage_data() -> dict:
    return {
        "stage": 1, "layout": "room", "mode": "indirect", "texels_per_m": 256,
        "samples": 256, "seed": 1, "layers": ["window", "lamp"], "live": ["Lamp_1"],
        "lights": {
            "sun": {"kind": "sun", "position": [0, 5, 0], "direction": [0, -1, 0],
                    "layer": "window"},
            "bulb": {"kind": "point", "position": [1, 1, 0], "radius": 0.05,
                     "layer": "lamp"},
        },
        "cameras": {"main": {"position": [0, 1, 3], "target": [0, 1, 0], "fov_deg": 50,
                             "aspect": 1.5}},
    }


def write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "room.stage.json"
    path.write_text(json.dumps(data))
    return path


def test_round_trip(tmp_path):
    stage = load_stage(write(tmp_path, stage_data()))
    assert stage == Stage(
        layout="room", mode="indirect",
        lights={
            "sun": StageLight("sun", "sun", (0.0, 5.0, 0.0), (0.0, -1.0, 0.0), None, None,
                              None, None, None, "window"),
            "bulb": StageLight("bulb", "point", (1.0, 1.0, 0.0), None, None, None, None,
                               0.05, None, "lamp"),
        },
        layers=("window", "lamp"), live=frozenset({"Lamp_1"}),
        cameras={"main": StageCamera("main", (0.0, 1.0, 3.0), (0.0, 1.0, 0.0), 50.0, 1.5)},
        texels_per_m=256.0, samples=256, seed=1)
    check_stage(stage, layouts("Box_1", "Lamp_1"))


def test_unknown_live_piece_named(tmp_path):
    data = stage_data() | {"live": ["nope"]}
    stage = load_stage(write(tmp_path, data))
    with pytest.raises(ManifestError, match=r"'nope'.*'room'"):
        check_stage(stage, layouts("Box_1", "Lamp_1"))


def test_unknown_layout_named(tmp_path):
    stage = load_stage(write(tmp_path, stage_data() | {"layout": "attic"}))
    with pytest.raises(ManifestError, match="'attic'"):
        check_stage(stage, layouts("Box_1", "Lamp_1"))


def test_light_on_unknown_layer_named(tmp_path):
    data = stage_data()
    data["lights"]["bulb"]["layer"] = "ghost"
    with pytest.raises(ManifestError, match="'ghost'"):
        load_stage(write(tmp_path, data))


def test_layer_with_no_lights_refused(tmp_path):
    data = stage_data() | {"layers": ["window", "lamp", "spare"]}
    with pytest.raises(ManifestError, match="'spare'"):
        load_stage(write(tmp_path, data))


def test_all_live_refused(tmp_path):
    stage = load_stage(write(tmp_path, stage_data()))
    with pytest.raises(ManifestError, match="no still piece"):
        check_stage(stage, layouts("Lamp_1"))


def test_bad_mode_refused(tmp_path):
    with pytest.raises(ManifestError, match="mode"):
        load_stage(write(tmp_path, stage_data() | {"mode": "baked"}))


def test_spot_needs_cone(tmp_path):
    data = stage_data()
    data["lights"]["bulb"] = {"kind": "spot", "position": [1, 1, 0], "direction": [0, -1, 0],
                              "blend": 0.2, "layer": "lamp"}
    with pytest.raises(ManifestError, match="cone_deg"):
        load_stage(write(tmp_path, data))


def test_kind_specific_fields_refused_elsewhere(tmp_path):
    data = stage_data()
    data["lights"]["bulb"]["size"] = [1, 1]
    with pytest.raises(ManifestError, match="size"):
        load_stage(write(tmp_path, data))


def test_the_old_name_of_a_radius_is_refused_and_says_its_unit(tmp_path):
    """`radius_m` said metres and held layout units. The number stays, the name goes."""
    data = stage2()
    data["lights"] = {**data["lights"], "bulb": {
        "kind": "point", "position": [1, 1, 0], "radius_m": 0.05, "layer": "lamp"}}
    refused(tmp_path, data, r"bulb.*radius_m.*`radius`.*layout's units")
    area = V2["work_areas"]["talk"]
    refused(tmp_path, stage2(work_areas={"talk": area | {"radius_m": 0.05}}),
            r"talk.*radius_m.*`radius`.*layout's units")
    # A sun takes no radius under either name, so it is not told to rename one.
    data = stage2()
    data["lights"] = {**data["lights"], "sun": {**data["lights"]["sun"], "radius_m": 0.05}}
    with pytest.raises(ManifestError, match="radius_m") as err:
        load_stage(write(tmp_path, data))
    assert "`radius`" not in str(err.value)


def test_a_work_area_keeps_its_radius(tmp_path):
    area = V2["work_areas"]["talk"] | {"radius": 0.05}
    assert load_stage(write(tmp_path, stage2(work_areas={"talk": area}))
                      ).work_areas["talk"].radius_m == 0.05


def test_repeated_live_id_named(tmp_path):
    with pytest.raises(ManifestError, match="'Lamp_1'"):
        load_stage(write(tmp_path, stage_data() | {"live": ["Lamp_1", "Lamp_1"]}))


@pytest.mark.parametrize("version", [1.0, True, 3, "2", 0])
def test_bad_file_version_refused(tmp_path, version):
    with pytest.raises(ManifestError, match="stage"):
        load_stage(write(tmp_path, stage_data() | {"stage": version}))


def test_no_camera_refused(tmp_path):
    with pytest.raises(ManifestError, match="at least one camera"):
        load_stage(write(tmp_path, stage_data() | {"cameras": {}}))


def test_hemisphere_needs_sky_ground(tmp_path):
    data = stage_data()
    data["lights"]["bulb"] = {"kind": "hemisphere", "position": [0, 3, 0], "layer": "lamp"}
    with pytest.raises(ManifestError, match="sky_ground"):
        load_stage(write(tmp_path, data))


HALF = {"kind": "hemisphere", "position": [0, 3, 0], "sky_ground": "sky", "layer": "lamp"}


def test_two_skies_on_one_layer_are_refused(tmp_path):
    """The bake lights a layer with one sky at strength 1, so it would drop the second."""
    data = stage_data()
    data["lights"] |= {"dawn": HALF, "dusk": HALF}
    with pytest.raises(ManifestError, match=r"dusk.*second 'sky'.*'lamp'.*'dawn'"):
        load_stage(write(tmp_path, data))


@pytest.mark.parametrize("other", [{"sky_ground": "ground"}, {"layer": "window"}])
def test_a_sky_beside_a_ground_or_on_two_layers_loads(tmp_path, other):
    data = stage_data()
    data["lights"] |= {"dawn": HALF, "dusk": HALF | other}
    assert {"dawn", "dusk"} <= set(load_stage(write(tmp_path, data)).lights)


def test_spot_cone_is_a_half_angle_below_90(tmp_path):
    for bad in (0, 90, 120):
        data = stage_data()
        data["lights"]["bulb"] = {"kind": "spot", "position": [1, 1, 0], "direction": [0, -1, 0],
                                  "cone_deg": bad, "blend": 0.2, "layer": "lamp"}
        with pytest.raises(ManifestError, match="below 90"):
            load_stage(write(tmp_path, data))


def test_placement_density_round_trip(tmp_path):
    data = stage_data() | {"placement_texels_per_m": {"Box_1": 512}}
    stage = load_stage(write(tmp_path, data))
    assert stage.placement_texels_per_m == {"Box_1": 512.0}
    assert stage.texels_per_m_of("Box_1") == 512.0
    assert stage.texels_per_m_of("Box_2") == 256.0
    check_stage(stage, layouts("Box_1", "Box_2", "Lamp_1"))


def test_placement_density_absent_is_empty(tmp_path):
    stage = load_stage(write(tmp_path, stage_data()))
    assert stage.placement_texels_per_m == {}
    assert stage.texels_per_m_of("Box_1") == 256.0


@pytest.mark.parametrize("value", [0, -1, "big", True])
def test_placement_density_must_be_positive(tmp_path, value):
    data = stage_data() | {"placement_texels_per_m": {"Box_1": value}}
    with pytest.raises(ManifestError, match="placement_texels_per_m"):
        load_stage(write(tmp_path, data))


def test_placement_density_unknown_placement_named(tmp_path):
    data = stage_data() | {"placement_texels_per_m": {"nope": 512}}
    stage = load_stage(write(tmp_path, data))
    with pytest.raises(ManifestError, match=r"'nope'.*'room'"):
        check_stage(stage, layouts("Box_1", "Lamp_1"))


def test_placement_density_on_a_live_placement_refused(tmp_path):
    data = stage_data() | {"placement_texels_per_m": {"Lamp_1": 512}}
    stage = load_stage(write(tmp_path, data))
    with pytest.raises(ManifestError, match="'Lamp_1'.*live"):
        check_stage(stage, layouts("Box_1", "Lamp_1"))


V2 = {
    "piece_lights": {"sofa.bulb": {"layer": "lamp"}},
    "looks": {"night": {"window": {"color": [0.3, 0.35, 0.7], "strength": 0.15},
                        "lamp": {"color": [1, 0.8, 0.6], "strength": 18, "glow": 2.0},
                        "work": {"color": [1, 1, 1], "strength": 40}}},
    "work_areas": {"talk": {"subjects": ["host", "guest"], "height": 2.4, "margin": 0.5,
                            "blend": 0.6, "layer": "work"}},
}


def stage2(**changes) -> dict:
    data = stage_data() | {"stage": 2, "layers": ["window", "lamp", "work"]} | V2
    return data | changes


def refused(tmp_path, data: dict, match: str) -> None:
    with pytest.raises(ManifestError, match=match):
        load_stage(write(tmp_path, data))


def test_version_2_round_trip(tmp_path):
    stage = load_stage(write(tmp_path, stage2()))
    assert stage.version == 2
    assert stage.piece_lights == {"sofa.bulb": "lamp"}
    assert stage.looks["night"]["lamp"] == LayerLook((1.0, 0.8, 0.6), 18.0, 2.0)
    assert stage.looks["night"]["window"].glow is None
    area = stage.work_areas["talk"]
    assert (area.subjects, area.height, area.margin, area.blend, area.layer) == (
        ("host", "guest"), 2.4, 0.5, 0.6, "work")
    assert area.direction == (0.0, -1.0, 0.0) and area.points == ()
    check_stage(stage, layouts("Lamp_1", "sofa", "host", "guest"))


def test_version_1_still_loads(tmp_path):
    stage = load_stage(write(tmp_path, stage_data()))
    assert stage.version == 1
    assert stage.piece_lights == {} and stage.looks == {} and stage.work_areas == {}


@pytest.mark.parametrize("key", ["piece_lights", "looks", "work_areas", "full_layers"])
def test_version_1_refuses_version_2_keys(tmp_path, key):
    refused(tmp_path, stage_data() | {key: (V2 | {"full_layers": ["window"]})[key]}, "version 2")


def test_full_layers_round_trip(tmp_path):
    """An `indirect` stage names the layers whose direct light it bakes as well."""
    stage = load_stage(write(tmp_path, stage2(full_layers=["window"])))
    assert stage.full_layers == frozenset({"window"})
    check_stage(stage, layouts("Box_1", "Lamp_1"))


def test_full_layers_absent_is_empty(tmp_path):
    assert load_stage(write(tmp_path, stage2())).full_layers == frozenset()


@pytest.mark.parametrize(("changes", "match"), [
    ({"full_layers": ["attic"]}, "attic"),
    ({"full_layers": ["window", "window"]}, "layer names"),
    ({"full_layers": ["window"], "mode": "full"}, "`indirect` stage"),
    ({"full_layers": "window"}, "full_layers"),
])
def test_bad_full_layers_refused(tmp_path, changes, match):
    refused(tmp_path, stage2(**changes), match)


def test_a_layer_may_hold_only_a_piece_light_or_a_work_area(tmp_path):
    stage = load_stage(write(tmp_path, stage2()))
    assert stage.layers == ("window", "lamp", "work")
    assert not any(light.layer == "work" for light in stage.lights.values())


def test_a_layer_with_nothing_on_it_is_refused(tmp_path):
    refused(tmp_path, stage2(layers=["window", "lamp", "work", "empty"]), "empty")


def test_piece_light_key_needs_placement_dot_light(tmp_path):
    refused(tmp_path, stage2(piece_lights={"sofa": {"layer": "lamp"}}), "sofa")


def test_piece_light_on_unknown_layer_named(tmp_path):
    refused(tmp_path, stage2(piece_lights={"sofa.bulb": {"layer": "nope"}}), "nope")


def test_look_must_name_every_layer(tmp_path):
    night = {k: v for k, v in V2["looks"]["night"].items() if k != "work"}
    refused(tmp_path, stage2(looks={"night": night}), "work")


def test_look_on_unknown_layer_named(tmp_path):
    night = V2["looks"]["night"] | {"nope": {"color": [1, 1, 1], "strength": 1}}
    refused(tmp_path, stage2(looks={"night": night}), "nope")


@pytest.mark.parametrize("bad", [{"strength": -1}, {"color": [1, 1]}, {"color": [1, -0.1, 1]},
                                 {"glow": -0.5}])
def test_look_values_checked(tmp_path, bad):
    night = V2["looks"]["night"] | {"lamp": V2["looks"]["night"]["lamp"] | bad}
    refused(tmp_path, stage2(looks={"night": night}), "lamp")


def test_work_area_needs_a_subject_or_a_point(tmp_path):
    area = {k: v for k, v in V2["work_areas"]["talk"].items() if k != "subjects"}
    refused(tmp_path, stage2(work_areas={"talk": area}), "talk")


def test_work_area_direction_must_point_down(tmp_path):
    area = V2["work_areas"]["talk"] | {"direction": [0, 1, 0]}
    refused(tmp_path, stage2(work_areas={"talk": area}), "direction")


def test_work_area_id_must_differ_from_light_ids(tmp_path):
    refused(tmp_path, stage2(work_areas={"sun": V2["work_areas"]["talk"]}), "sun")


POINT = {"position": [0, 1, 0.5], "why": "the middle of the room, where the shiny piece is seen"}


def stage_r(**changes) -> dict:
    """A `full` version 2 stage with one reflection point `mid`, a placement on it."""
    return stage2(mode="full", reflections={"mid": POINT},
                  placement_reflection={"Box_1": "mid"}) | changes


def test_reflections_round_trip(tmp_path):
    point = POINT | {"size": 256, "samples": 32}
    stage = load_stage(write(tmp_path, stage_r(reflections={"mid": point, "far": POINT})))
    assert stage.reflections["mid"] == ReflectionPoint("mid", (0.0, 1.0, 0.5), POINT["why"], 256, 32)
    assert stage.reflections["far"].size == 512 and stage.reflections["far"].samples is None
    assert stage.placement_reflection == {"Box_1": "mid"}
    check_stage(stage, layouts("Box_1", "Lamp_1"))


def test_no_reflection_block_is_empty(tmp_path):
    stage = load_stage(write(tmp_path, stage2()))
    assert stage.reflections == {} and stage.placement_reflection == {}


@pytest.mark.parametrize("key", ["reflections", "placement_reflection"])
def test_version_1_refuses_the_reflection_keys(tmp_path, key):
    block = {"reflections": {"mid": POINT}, "placement_reflection": {"Box_1": "mid"}}
    refused(tmp_path, stage_data() | {"mode": "full", key: block[key]}, f"{key}.*version 2")


def test_reflections_in_an_indirect_stage_refused(tmp_path):
    """An `indirect` page keeps live direct lights, so a baked reflection counts them twice."""
    refused(tmp_path, stage_r(mode="indirect"), "reflections.*`full`.*twice")


@pytest.mark.parametrize("why", [None, "", "  "])
def test_reflection_point_needs_a_why(tmp_path, why):
    point = {k: v for k, v in POINT.items() if k != "why"}
    if why is not None:
        point["why"] = why
    refused(tmp_path, stage_r(reflections={"mid": point}), "reflections.mid.*why")


@pytest.mark.parametrize("position", [[0, 1], [0, 1, 2, 3], "mid", [0, "a", 1], None])
def test_reflection_position_must_be_three_numbers(tmp_path, position):
    refused(tmp_path, stage_r(reflections={"mid": POINT | {"position": position}}),
            "reflections.mid.position")


@pytest.mark.parametrize("size", [0, 1, 3, 511, -2, 2.0, 512.5, "512", True, None])
def test_reflection_size_must_be_an_even_whole_number_of_at_least_2(tmp_path, size):
    refused(tmp_path, stage_r(reflections={"mid": POINT | {"size": size}}),
            "reflections.mid.size")


@pytest.mark.parametrize("size", [2, 4, 100, 512])
def test_reflection_size_even_whole_numbers_load(tmp_path, size):
    stage = load_stage(write(tmp_path, stage_r(reflections={"mid": POINT | {"size": size}})))
    assert stage.reflections["mid"].size == size


@pytest.mark.parametrize("samples", [0, 1.5, True, "64"])
def test_reflection_samples_must_be_a_whole_number_of_at_least_1(tmp_path, samples):
    refused(tmp_path, stage_r(reflections={"mid": POINT | {"samples": samples}}),
            "reflections.mid.samples")


def test_placement_reflection_needs_reflections(tmp_path):
    data = stage2(mode="full", placement_reflection={"Box_1": "mid"})
    refused(tmp_path, data, "placement_reflection: needs")


def test_placement_reflection_names_a_known_point(tmp_path):
    refused(tmp_path, stage_r(placement_reflection={"Box_1": "nope"}),
            "placement_reflection.Box_1.*'nope'")


def _renamed(data: dict, old: str, new: str) -> dict:
    """`data` with the layer called `old` called `new` everywhere."""
    return json.loads(json.dumps(data).replace(f'"{old}"', f'"{new}"'))


def test_two_points_and_layers_that_write_one_file_are_refused(tmp_path):
    """Point `a-w` on layer `lamp` and point `a` on layer `w-lamp` both write
    `reflect-a-w-lamp.exr`: the second picture would overwrite the first."""
    data = _renamed(stage_r(reflections={"a-w": POINT, "a": POINT},
                            placement_reflection={"Box_1": "a"}), "window", "w-lamp")
    refused(tmp_path, data, r"reflections.*'a-w'.*'lamp'.*'a'.*'w-lamp'.*reflect-a-w-lamp\.exr")


def test_points_that_differ_only_in_case_are_refused(tmp_path):
    """On a disk that ignores case `reflect-A-window.exr` and `reflect-a-window.exr` are one
    file."""
    data = stage_r(reflections={"A": POINT, "a": POINT}, placement_reflection={"Box_1": "a"})
    refused(tmp_path, data, r"reflections.*point 'A'.*point 'a'.*reflect-a-window\.exr")


def test_points_with_distinct_file_names_load(tmp_path):
    data = stage_r(reflections={"a-w": POINT, "b": POINT}, placement_reflection={"Box_1": "b"})
    assert set(load_stage(write(tmp_path, data)).reflections) == {"a-w", "b"}


def test_placement_reflection_on_an_unknown_placement_named(tmp_path):
    stage = load_stage(write(tmp_path, stage_r(placement_reflection={"nope": "mid"})))
    with pytest.raises(ManifestError, match=r"placement_reflection.*'nope'.*'room'"):
        check_stage(stage, layouts("Box_1", "Lamp_1"))


def test_placement_reflection_on_a_live_placement_refused(tmp_path):
    stage = load_stage(write(tmp_path, stage_r(placement_reflection={"Lamp_1": "mid"})))
    with pytest.raises(ManifestError, match="placement_reflection.*'Lamp_1'.*live"):
        check_stage(stage, layouts("Box_1", "Lamp_1"))
