"""`bake.json`, the record of a light bake: its version, its units, its shape and its file names.

The Blender script writes the record (`blender/bake_render.py`, `export`). Every Python reader
gets it from `read_record`, which refuses a record it does not know: another `bake` version, a
picture in another unit, a `mode` that is not one of `MODES`, or an entry out of shape. So no reader checks these
again. The page's mixer checks the version, the mode and the units itself (`checkRecord` in
`js/bake-mixer.js`); `test/fixtures/bad_bake_records.json` holds bad records both must refuse.

Uses the standard library only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from model_kit.core.errors import ManifestError

MANIFEST = "bake.json"
VERSION = 1  # the record's `bake` key
MODES = ("indirect", "full")  # what a layer picture holds: bounced light, or all light
UNITS = "irradiance/pi"  # a layer picture's texel; the mixer's UNITS undoes the pi
BOX_OFF = "box_off"  # how far a placement's baked parts stood from the scene's when it was baked
REFLECTION_UNITS = "radiance"  # a reflection picture's pixel


def layer_file(layer: str) -> str:
    """The picture file of light layer `layer`."""
    return f"{layer}.exr"


def reflection_file(point: str, layer: str) -> str:
    """The picture file of reflection point `point` under light layer `layer`."""
    return f"reflect-{point}-{layer}.exr"


def read_record(path: Path) -> dict[str, Any]:
    """The bake record in the file `path`, as the JSON holds it. Raises `ManifestError`, naming
    the file, when it cannot be read or is not a JSON object, when `bake` is not `VERSION`,
    `units` not `UNITS`, `mode` not in `MODES`, `layout` not a string or `size` not a whole number
    above 0, when `BOX_OFF` holds no distances, and when a layer (`_check_layers`), a light or a list of names (`_check_stage`) or a
    reflection point (`_check_reflections`) is out of shape."""
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"{path}: cannot read the bake record: {exc}") from exc
    if not isinstance(record, dict):
        raise ManifestError(f"{path}: not a bake record: the JSON is not an object")
    version = record.get("bake")
    if isinstance(version, bool) or version != VERSION:
        raise ManifestError(f"{path}: bake (the record's version) is {version!r}; only {VERSION} "
                            "is read. Bake the scene again")
    if record.get("units") != UNITS:
        raise ManifestError(f"{path}: units is {record.get('units')!r}; only {UNITS!r} is read. "
                            "Bake the scene again")
    if record.get("mode") not in MODES:
        raise ManifestError(f"{path}: mode is {record.get('mode')!r}; only 'full' and 'indirect' "
                            "are read. Bake the scene again")
    if not isinstance(record.get("layout"), str):
        raise ManifestError(f"{path}: layout must be a string, got {record.get('layout')!r}")
    size = record.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ManifestError(f"{path}: size must be a whole number above 0, got {size!r}")
    _check_layers(path, record)
    _check_stage(path, record)
    _check_reflections(path, record)
    off = record.get(BOX_OFF, {})
    if not isinstance(off, dict) or not all(_number(v) and math.isfinite(v) and v >= 0
                                            for v in off.values()):
        raise ManifestError(f"{path}: {BOX_OFF} must map each placement to a distance, got {off!r}")
    return record


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_layers(path: Path, record: dict[str, Any]) -> None:
    """`layers` maps each layer to an object with its `picture`, a file name, and, when it has
    them, its `noise` and `error`, each a number per placement."""
    layers = record.get("layers")
    if not isinstance(layers, dict):
        raise ManifestError(f"{path}: layers must be an object, got {layers!r}")
    for name, entry in layers.items():
        at = f"{path}: layers.{name}"
        if not isinstance(entry, dict):
            raise ManifestError(f"{at} must be an object, got {entry!r}")
        if not isinstance(entry.get("picture"), str):
            raise ManifestError(f"{at}.picture must be a file name, got {entry.get('picture')!r}")
        for key in ("noise", "error"):
            table = entry.get(key, {})
            if not isinstance(table, dict) or not all(_number(v) for v in table.values()):
                raise ManifestError(f"{at}.{key} must map each placement to a number, "
                                    f"got {table!r}")


def _check_stage(path: Path, record: dict[str, Any]) -> None:
    """What the record repeats of its stage, each checked only when the record has it (an older
    bake has none): `live` is a list of placements, `full_layers` a list of the record's layers,
    and `lights` a list of objects, each with its own `id`, its `kind` and its `layer`."""
    for key in ("live", "full_layers"):
        names = record.get(key, [])
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ManifestError(f"{path}: {key} must be a list of names, got {names!r}")
    for layer in record.get("full_layers", []):
        if layer not in record["layers"]:
            raise ManifestError(f"{path}: full_layers names layer {layer!r}, which the record "
                                "lacks")
    lights = record.get("lights", [])
    if not isinstance(lights, list):
        raise ManifestError(f"{path}: lights must be a list, got {lights!r}")
    taken = set()
    for i, light in enumerate(lights):
        at = f"{path}: lights[{i}]"
        if not isinstance(light, dict):
            raise ManifestError(f"{at} must be an object, got {light!r}")
        for key in ("id", "kind", "layer"):
            if not isinstance(light.get(key), str):
                raise ManifestError(f"{at}.{key} must be a name, got {light.get(key)!r}")
        if light["layer"] not in record["layers"]:
            raise ManifestError(f"{at}.layer names {light['layer']!r}, which the record lacks")
        if light["id"] in taken:
            raise ManifestError(f"{at}.id {light['id']!r} is another light's id too")
        taken.add(light["id"])


def _check_reflections(path: Path, record: dict[str, Any]) -> None:
    """A record with `reflections` says `"reflection_units": "radiance"` (another unit, or none,
    is never read as radiance), and maps each point to its `position`, its even `size`, its
    `placements` and one picture per layer, named by `reflection_file`, no name twice."""
    units = record.get("reflection_units")
    if units is not None and units != REFLECTION_UNITS:
        raise ManifestError(f"{path}: reflection_units is {units!r}; only {REFLECTION_UNITS!r} "
                            "is read")
    if "reflections" not in record:
        return
    if units is None:
        raise ManifestError(f"{path}: lists reflections but no reflection_units; "
                            f"expected {REFLECTION_UNITS!r}")
    layers = record["layers"]
    block = record["reflections"]
    if not isinstance(block, dict):
        raise ManifestError(f"{path}: reflections must be an object, got {block!r}")
    taken: dict[str, str] = {}
    for point, entry in block.items():
        at = f"{path}: reflections.{point}"
        if not isinstance(entry, dict):
            raise ManifestError(f"{at} must be an object, got {entry!r}")
        for key in ("position", "size", "placements", "pictures"):
            if key not in entry:
                raise ManifestError(f"{at} has no {key!r}")
        position = entry["position"]
        if (not isinstance(position, list) or len(position) != 3
                or not all(_number(c) and math.isfinite(c) for c in position)):
            raise ManifestError(f"{at}.position must be a list of 3 finite numbers, "
                                f"got {position!r}")
        size = entry["size"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 2 or size % 2:
            raise ManifestError(f"{at}.size must be an even whole number of at least 2 (the "
                                f"picture is twice as wide as high), got {size!r}")
        placements = entry["placements"]
        if not isinstance(placements, list) or not all(isinstance(p, str) for p in placements):
            raise ManifestError(f"{at}.placements must be a list of strings, got {placements!r}")
        pictures = entry["pictures"]
        if not isinstance(pictures, dict) or not all(isinstance(v, str) for v in pictures.values()):
            raise ManifestError(f"{at}.pictures must map each layer to a file name, "
                                f"got {pictures!r}")
        for layer in pictures:
            if layer not in layers:
                raise ManifestError(f"{at}.pictures has a picture for layer {layer!r}, which the "
                                    f"record lacks")
        if set(pictures) != set(layers):
            raise ManifestError(f"{at}.pictures must hold one picture for each layer "
                                f"{sorted(layers)}, got layers {sorted(pictures)}")
        for layer, name in pictures.items():
            want = reflection_file(point, layer)
            if name != want:
                raise ManifestError(f"{at}.pictures.{layer} must be {want!r}, got {name!r}")
            if name in taken:
                raise ManifestError(f"{at}.pictures.{layer} names {name!r}, which {taken[name]} "
                                    f"names too")
            taken[name] = f"reflections.{point}.pictures.{layer}"
