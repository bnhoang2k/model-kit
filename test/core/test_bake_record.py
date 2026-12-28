"""`read_record`: the one place that decides whether a `bake.json` is one the kit reads.

The records of `fixtures/bad_bake_records.json` (version and units) are also run through the page's
mixer, in `test/test_bake_mixer.py`. The rules for a reflection point's shape are tested through
`load_bake` in `test_bake_data.py`.
"""

import json
from pathlib import Path

import pytest

from model_kit import bake, compare
from model_kit.core.bake_data import load_bake
from model_kit.core.bake_record import read_record
from model_kit.core.errors import ManifestError
from model_kit.core.tones import surface_tones

TEST = Path(__file__).resolve().parents[1]
BARS = TEST.parent / "bars"


def bad_records() -> tuple[dict, list[tuple[dict, str]]]:
    """The fixture's good record, and each bad one with the words its refusal must hold."""
    held = json.loads((TEST / "fixtures" / "bad_bake_records.json").read_text())
    good = held["good"]
    return good, [({k: v for k, v in (good | one.get("set", {})).items()
                    if k not in one.get("drop", ())}, one["says"]) for one in held["bad"]]


GOOD, BAD = bad_records()


def write(folder: Path, record) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "bake.json"
    path.write_text(record if isinstance(record, str) else json.dumps(record))
    return path


def test_the_good_record_reads_as_written(tmp_path):
    assert read_record(write(tmp_path, GOOD)) == GOOD


@pytest.mark.parametrize("record, says", BAD, ids=[says for _, says in BAD])
def test_another_version_or_unit_is_refused_by_every_reader(tmp_path, record, says):
    """The record's own reader and each of its users: the gate's, the tone lines', the PNG
    writer's and the comparison's."""
    folder = tmp_path / "bake"
    path = write(folder, record)
    for read in (lambda: read_record(path), lambda: load_bake(tmp_path),
                 lambda: surface_tones(folder), lambda: bake.write_web_pictures(folder),
                 lambda: compare.compare(tmp_path, tmp_path / "stage.json", tmp_path / "out")):
        with pytest.raises(ManifestError) as refused:
            read()
        assert str(path) in str(refused.value) and says in str(refused.value)


@pytest.mark.parametrize("change, says", [
    ({"layers": None}, "layers must be an object"),
    ({"layers": ["x"]}, "layers must be an object"),
    ({"layers": {"x": "x.exr"}}, r"layers\.x must be an object"),
    ({"layers": {"x": {}}}, r"layers\.x\.picture must be a file name, got None"),
    ({"layers": {"x": {"picture": 3}}}, r"layers\.x\.picture must be a file name, got 3"),
    ({"layers": {"x": {"picture": "x.exr", "noise": [1]}}}, r"layers\.x\.noise must map"),
    ({"layers": {"x": {"picture": "x.exr", "error": {"p": "0"}}}}, r"layers\.x\.error must map"),
    ({"layout": None}, "layout must be a string"),
    ({"size": "4"}, "size must be a whole number"),
    ({"size": 0}, "size must be a whole number"),
    ({"size": True}, "size must be a whole number"),
    ({"live": "figure"}, "live must be a list of names"),
    ({"full_layers": "x"}, "full_layers must be a list of names"),
    ({"full_layers": ["z"]}, "full_layers names layer 'z'"),
    ({"lights": {}}, "lights must be a list"),
    ({"lights": [{}]}, r"lights\[0\]\.id must be a name"),
    ({"lights": [{"id": "a", "kind": "sun", "layer": "z"}]}, r"lights\[0\]\.layer names 'z'"),
    ({"lights": [{"id": "a", "kind": "hemisphere", "layer": "x"}] * 2}, r"lights\[1\]\.id 'a' is another"),
])
def test_a_record_out_of_shape_is_refused(tmp_path, change, says):
    path = write(tmp_path, GOOD | change)
    with pytest.raises(ManifestError, match=f"bake.json: {says}"):
        read_record(path)


@pytest.mark.parametrize("text", ["", "{", "[]", "null", "3"])
def test_a_file_that_is_not_a_record_is_refused(tmp_path, text):
    with pytest.raises(ManifestError, match=r"bake\.json"):
        read_record(write(tmp_path, text))


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(ManifestError, match=r"bake\.json: cannot read"):
        read_record(tmp_path / "bake.json")


@pytest.mark.parametrize("bar", ["05-lamp", "07-room", "08-swatches"])
def test_a_committed_bake_s_record_reads(bar):
    path = BARS / bar / "scene" / "bake" / "bake.json"
    assert read_record(path) == json.loads(path.read_text())
