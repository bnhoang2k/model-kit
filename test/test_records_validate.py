"""Every manifest record checks its own rules, or is listed here with the reason it does not.

A record's rules live on the record (`__post_init__` calls `validate`), so a record built in code
and one read from a file meet the same rules. A rule that lives only in a JSON reader is one a
record built in code escapes. A new dataclass in `core/manifest/` must check itself or be added to
`NO_VALIDATOR` on purpose.
"""

import dataclasses
import importlib
import pkgutil

from model_kit.core import manifest

NO_CHECK_YET = "its fields are checked by its JSON reader only"
CROSS = "its rules are about other records of the piece or the pack, which its reader holds"
NO_RULE = "it only holds records and names that are checked where they are read"
JUDGED = "a check judges it, so an odd one must stay buildable"

NO_VALIDATOR = {
    "records.Anchor": "built by `anchor` from checked records, never read from a file",
    "records.Avoid": NO_CHECK_YET,
    "records.Bind": CROSS,
    "records.Bone": CROSS,
    "records.BoneRest": NO_CHECK_YET,
    "records.Chain": CROSS,
    "records.ClipHold": "its windows need the clip's frames, so `Clip.validate` judges them; "
                        + NO_CHECK_YET,
    "records.Connector": CROSS,
    "records.Cross": NO_CHECK_YET,
    "records.Dangle": NO_CHECK_YET,
    "records.End": CROSS,
    "records.FloorGear": NO_RULE,
    "records.Frame": JUDGED,
    "records.Hold": CROSS,
    "records.Joint": NO_CHECK_YET,
    "records.Layout": CROSS,
    "records.Lift": "its windows need the clip's frames, so `Clip.validate` judges them; "
                    + NO_CHECK_YET,
    "records.Listed": NO_CHECK_YET,
    "records.MirrorSpec": CROSS,
    "records.Mount": CROSS,
    "records.Pack": CROSS,
    "records.Piece": "its rules join many records, and a check judges some of its facts (`done`)",
    "records.Prop": "its windows need the clip's frames, which the clip reader holds",
    "records.Recipe": NO_CHECK_YET,
    "records.Ref": "`Ref.parse` is its reader, and `self` and `rig` refs differ in shape",
    "records.RigSpec": CROSS,
    "records.Seat": CROSS,
    "records.SitSpec": NO_CHECK_YET,
    "records.Stand": NO_CHECK_YET,
    "records.Target": "its key needs the clip's frames, which the clip reader holds",
    "records.Use": NO_CHECK_YET,
    "forms.BlobForm": NO_CHECK_YET,
    "forms.Bump": NO_CHECK_YET,
    "forms.Cap": NO_CHECK_YET,
    "forms.DecalForm": NO_CHECK_YET,
    "forms.Element": NO_CHECK_YET,
    "forms.Falloff": NO_CHECK_YET,
    "forms.Flatten": NO_CHECK_YET,
    "forms.MetaForm": NO_CHECK_YET,
    "forms.Push": NO_CHECK_YET,
    "forms.RingForm": NO_CHECK_YET,
    "forms.SeatOn": CROSS,
    "forms.Smooth": NO_CHECK_YET,
    "forms.SoftForm": CROSS,
    "forms.Station": NO_CHECK_YET,
    "stage.LayerLook": NO_CHECK_YET,
    "stage.ReflectionPoint": NO_CHECK_YET,
    "stage.Stage": "its reader checks its fields, and `check_stage` checks it against the scene",
    "stage.StageCamera": NO_CHECK_YET,
    "stage.StageLight": NO_CHECK_YET,
    "stage.WorkArea": NO_CHECK_YET,
}


def records() -> dict[str, type]:
    """Every dataclass defined in `core/manifest/`, as `<module>.<class>`."""
    found = {}
    for info in pkgutil.iter_modules(manifest.__path__):
        module = importlib.import_module(f"{manifest.__name__}.{info.name}")
        for name, value in vars(module).items():
            if (isinstance(value, type) and dataclasses.is_dataclass(value)
                    and value.__module__ == module.__name__):
                found[f"{info.name}.{name}"] = value
    return found


def unchecked(classes: dict[str, type]) -> set[str]:
    """The names of the records that do not check themselves when built."""
    return {name for name, cls in classes.items() if "__post_init__" not in vars(cls)}


def test_every_record_checks_itself_or_is_listed():
    missing = unchecked(records()) - set(NO_VALIDATOR)
    assert not missing, (f"{sorted(missing)} have no validator: give each a `validate` that "
                         "`__post_init__` calls, or list it in NO_VALIDATOR with the reason")


def test_no_listed_record_is_gone_or_checks_itself():
    assert set(NO_VALIDATOR) - unchecked(records()) == set()


def test_every_reason_says_something():
    assert all(why.strip() for why in NO_VALIDATOR.values())


def test_a_record_with_validate_runs_it_when_built():
    idle = [name for name, cls in records().items()
            if "validate" in vars(cls) and "__post_init__" not in vars(cls)]
    assert idle == []


def test_the_guard_sees_a_new_record_with_no_validator():
    @dataclasses.dataclass(frozen=True)
    class Bare:
        width: float

    @dataclasses.dataclass(frozen=True)
    class Checked:
        width: float

        def __post_init__(self) -> None: ...

    assert unchecked({"records.Bare": Bare, "records.Checked": Checked}) == {"records.Bare"}
