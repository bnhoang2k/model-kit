import dataclasses
import re
from pathlib import Path

import pytest

from model_kit.core import gate
from model_kit.core.errors import ManifestError
from model_kit.core.kinds import RECIPES, piece_class, pieces_of_kind, skipped_kinds
from model_kit.core.manifest import records

from .test_scene import branching_ctx, shop_ctx

KINDS_DIR = Path(__file__).resolve().parents[2] / "src" / "model_kit" / "kinds"


def test_piece_class():
    pieces = shop_ctx().packs["shop"].pieces
    assert piece_class(pieces["Bench"]) == "assembly"
    assert piece_class(pieces["Doll"]) == "rigged"
    assert piece_class(branching_ctx().packs["shop"].pieces["Lamp"]) == "branching"


def test_pieces_of_kind_filters():
    ctx = branching_ctx()
    assert [(p, n) for p, n, _ in pieces_of_kind(ctx, ["branching"])] == [("shop", "Lamp")]
    assembly = pieces_of_kind(ctx, {"assembly"})
    assert [(p, n) for p, n, _ in assembly] == [("shop", "Bench"), ("shop", "Doll")]
    assert all(piece is ctx.packs[p].pieces[n] for p, n, piece in assembly)
    both = pieces_of_kind(ctx, RECIPES)
    assert [(p, n) for p, n, _ in both] == [("shop", "Bench"), ("shop", "Lamp"), ("shop", "Doll")]
    assert pieces_of_kind(ctx, []) == []


def test_pieces_of_kind_unknown_kind_raises():
    with pytest.raises(ManifestError, match="sculpture"):
        pieces_of_kind(shop_ctx(), ["sculpture"])


def test_skipped_kinds_lines():
    ctx = branching_ctx()
    assert skipped_kinds(ctx, "limb-seat", ["branching"]) == [
        "limb-seat: not applicable (assembly piece): shop:Bench",
        "limb-seat: not applicable (assembly piece): shop:Doll",
    ]
    assert skipped_kinds(ctx, "wall-gap", ["assembly"]) == [
        "wall-gap: not applicable (branching piece): shop:Lamp"]
    assert skipped_kinds(ctx, "any", RECIPES) == []


def test_every_check_declares_kinds():
    for name, check in gate.CHECKS.items():
        kinds = getattr(check, "kinds", None)
        assert isinstance(kinds, frozenset), name
        assert kinds <= set(RECIPES), name


def _headings(kind: str) -> list[str]:
    text = (KINDS_DIR / kind / "rules.md").read_text()
    found = re.findall(r"^## (\S+)\s*$", text, flags=re.MULTILINE)
    return found


@pytest.mark.parametrize("kind", RECIPES)
def test_rules_md_names_every_kind_check(kind):
    registered = sorted(n for n, c in gate.CHECKS.items() if kind in c.kinds)
    assert sorted(_headings(kind)) == registered
    assert len(set(_headings(kind))) == len(_headings(kind))


def test_assembly_rules_md_intro_names_every_kindless_check():
    """The intro lists the checks that declare no kind and so have no heading in any rules.md."""
    text = (KINDS_DIR / "assembly" / "rules.md").read_text()
    intro = text.split("\n## ", 1)[0]
    named = {n for n in re.findall(r"`([^`]+)`", intro) if n in gate.CHECKS}
    kindless = {n for n, c in gate.CHECKS.items() if not c.kinds}
    assert sorted(named) == sorted(kindless)


def test_reference_table_names_every_check():
    """REFERENCE.md's table gives each registered check one row, and names no other check."""
    text = (KINDS_DIR.parents[2] / "REFERENCE.md").read_text()
    table = text.split("\n## Checks\n", 1)[1].split("\n## ", 1)[0]
    cells = [line.split("|")[2] for line in table.splitlines() if line.startswith("|")]
    assert sorted(n for cell in cells for n in re.findall(r"`([^`]+)`", cell)) == sorted(gate.CHECKS)


PACK, PIECE, ROW, PART, RIG = ("In `pack.json`, on the pack:", "In `pack.json`, on a piece.",
                               "On a listed row,", "On a part:", "In a piece's `rig`:")
CLIP, LAYOUT, PLACED = "In `clips.json`, on a clip:", "In a layout file:", "On a placement:"

# Where REFERENCE.md describes each record: the list, and the bullets of it that open with one of
# these names. None is the whole list.
DESCRIBED = {
    "Pack": (PACK, None), "Material": (PACK, ("materials",)), "ClearCoat": (PACK, ("clear_coat",)),
    "Sheen": (PACK, ("sheen",)), "Anisotropy": (PACK, ("anisotropy",)),
    "Specular": (PACK, ("specular",)), "Pattern": (PACK, ("pattern",)),
    "Piece": (PIECE, None), "Frame": (PIECE, ("frame",)), "Recipe": (PIECE, ("recipe",)),
    "Use": (PIECE, ("uses",)), "Hold": (PIECE, ("holds",)), "Seat": (PIECE, ("seats",)),
    "Mount": (PIECE, ("mounts",)), "Connector": (PIECE, ("connectors",)),
    "End": (PIECE, ("connectors",)), "KeepOff": (PIECE, ("keep_off",)),
    "View": (PIECE, ("view",)), "PieceLight": (PIECE, ("lights",)),
    "Listed": (ROW, None), "Part": (PART, None),
    "RigSpec": (RIG, None), "Bone": (RIG, ("armature",)), "BoneRest": (RIG, ("armature",)),
    "Bind": (RIG, ("bind",)), "SitSpec": (RIG, ("sit",)), "MirrorSpec": (RIG, ("mirror",)),
    "Joint": (RIG, ("joints",)), "Chain": (RIG, ("chains",)), "Avoid": (RIG, ("avoid",)),
    "Clip": (CLIP, None), "ClipHold": (CLIP, ("holds",)), "Dangle": (CLIP, ("holds",)),
    "Cross": (CLIP, ("holds",)), "Target": (CLIP, ("targets",)), "Lift": (CLIP, ("lifts",)),
    "OnTheSpot": (CLIP, ("on_the_spot",)),
    "Placement": (CLIP, ("floor_gear",)), "Prop": (CLIP, ("floor_gear",)),
    "Layout": (LAYOUT, None), "Stand": (LAYOUT, ("stands",)), "LayoutPlacement": (PLACED, None),
}
NOT_IN_A_FILE = {"Ref", "Anchor", "FloorGear"}  # a string, what `anchor()` returns, a plain table
# Fields whose value is the key the record stands under, or that a file writes in another place.
KEYS = {("Material", "name"), ("Piece", "name"), ("Clip", "name"), ("Placement", "id"),
        ("Prop", "id"), ("LayoutPlacement", "id"), ("Stand", "id"),
        ("Pack", "name"), ("Layout", "name"),  # `pack` and `layout` in the file
        ("Part", "bones"), ("Part", "bind")}   # in the rig's `bind`


def _names(text: str) -> list[str]:
    """The words in backticks, in order. `text` holds no code block: its fence is backticks too."""
    return [word for code in re.findall(r"`([^`]+)`", " ".join(text.split()))
            for word in re.findall(r"\w+", code)]


def _bullets(reference: str, intro: str) -> list[str]:
    """The bullets, nested ones too and each with those under it, of the list after the line that
    starts with `intro`."""
    text = re.sub(r"^```.*?^```$", "", reference, flags=re.MULTILINE | re.DOTALL)
    _, found, rest = text.partition(f"\n{intro}")
    assert found, f"REFERENCE.md has no list {intro!r}"
    rest = rest[rest.index("\n- ") + 1:]
    lines = re.split(r"\n(?=\S)(?!- )", rest, maxsplit=1)[0].splitlines()
    out = []
    for i, line in enumerate(lines):
        if start := re.match(r" *- ", line):
            deep = len(start[0]) - 2
            end = next((j for j in range(i + 1, len(lines)) if lines[j].strip()
                        and len(lines[j]) - len(lines[j].lstrip()) <= deep), len(lines))
            out.append("\n".join(lines[i:end]))
    return out


def _records() -> dict[str, type]:
    return {name: cls for name, cls in vars(records).items()
            if isinstance(cls, type) and dataclasses.is_dataclass(cls)
            and cls.__module__ == records.__name__}


def undescribed(reference: str) -> list[tuple[str, str]]:
    """Each (record, field) that a file holds and that REFERENCE.md leaves out where it describes
    the record. A field named elsewhere does not count: many records have an `id` or a `why`."""
    out = []
    for name, (intro, leads) in DESCRIBED.items():
        bullets = [b for b in _bullets(reference, intro)
                   if leads is None or _names(b)[0] in leads]
        named = {word for b in bullets for word in _names(b)}
        out += [(name, f.name) for f in dataclasses.fields(_records()[name])
                if f.name not in named and (name, f.name) not in KEYS]
    return out


REFERENCE = KINDS_DIR.parents[2] / "REFERENCE.md"


def test_reference_names_every_field_of_a_manifest_record():
    """A user can write a pack, a clip set or a layout from REFERENCE.md without the loader."""
    assert set(DESCRIBED) == set(_records()) - NOT_IN_A_FILE
    assert undescribed(REFERENCE.read_text()) == []


def test_reference_puts_no_field_on_a_part_that_the_loader_refuses():
    """A rigged part's bones stand in the rig's `bind`, and `load_pack` refuses them on the part."""
    leads = {_names(b)[0] for b in _bullets(REFERENCE.read_text(), PART)}
    fields = {f.name for f in dataclasses.fields(records.Part)} - {"bones", "bind"}
    assert leads <= fields


@pytest.mark.parametrize("record, bullet, field", [
    ("Connector", "connectors", "why"), ("KeepOff", "keep_off", "id"), ("Avoid", "avoid", "id"),
    ("Avoid", "avoid", "why"), ("End", "connectors", "layout")])
def test_a_field_left_out_of_its_own_bullet_is_found(record, bullet, field):
    text = REFERENCE.read_text()
    own = next(b for b in _bullets(text, DESCRIBED[record][0]) if _names(b)[0] == bullet)
    assert (record, field) in undescribed(text.replace(own, own.replace(f"`{field}`", "a word")))


def test_a_code_block_does_not_shift_what_counts_as_named():
    text = "\n```\none `\n```\n\nOn a part:\n\n- `on`: not `x`.\n  - `deep`: y.\n- `zz`: z.\n\nEnd `no`."
    assert [_names(b) for b in _bullets(text, PART)] == [["on", "x", "deep"], ["deep"], ["zz"]]


def test_branching_rules_md_names_its_checks():
    """even-cover and leonardo are taste-only: their headings carry the word, so not a check."""
    assert _headings("branching") == [
        "limb-seat", "floor-organic", "crossing-organic", "near-miss-organic", "skeleton-match",
        "near-crease", "detail", "reference-range", "taper", "leaf-angle"]
