"""Which way the kit's modules may lean on each other."""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "model_kit"
CHECKS = "model_kit.core.checks"
# The bake runs one check before it lights anything, so that it never bakes a bad atlas.
MAY_RUN_A_CHECK = {"core/gate.py": None,
                   "blender/bake_render.py": {f"{CHECKS}.lightmap_overlap.overlap_findings"}}


def imported(path: str, source: str) -> set[str]:
    """Every dotted name the module at `path` imports, at its top or inside a function. A relative
    import is read from the module's own package."""
    package = ["model_kit", *Path(path).parent.parts]
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) + 1 - node.level] if node.level else []
            base = ".".join([*base, *([node.module] if node.module else [])])
            out |= {f"{base}.{a.name}" for a in node.names}
    return out


def from_a_check(path: str, source: str) -> list[str]:
    """What the module at `path` takes from a check and may not."""
    if path.startswith("core/checks/") or MAY_RUN_A_CHECK.get(path, ()) is None:
        return []
    return sorted(n for n in imported(path, source) if n.startswith(CHECKS)
                  and n not in MAY_RUN_A_CHECK.get(path, ()))


def test_no_module_takes_a_rule_from_inside_a_check():
    """A check reads the kit's rules. When a maker or the bake reads one out of a check, an edit
    to the check changes what is built, and the check then agrees with whatever it was given."""
    found = {path: names for file in sorted(SRC.rglob("*.py"))
             if (names := from_a_check(path := file.relative_to(SRC).as_posix(),
                                       file.read_text()))}
    assert found == {}


def test_a_planted_import_is_found():
    plant = "def f():\n    from model_kit.core.checks.seam_jump import SeamJump\n"
    assert from_a_check("core/strips.py", plant) == [f"{CHECKS}.seam_jump.SeamJump"]
    assert from_a_check("blender/bake_render.py", plant) == [f"{CHECKS}.seam_jump.SeamJump"]
    for relative in ("from .checks.seam_jump import SeamJump", "from .checks import seam_jump",
                     "from . import checks"):
        assert from_a_check("core/strips.py", relative), relative
    assert from_a_check("blender/bake_uv.py", "from ..core.checks.seam_jump import SeamJump") == [
        f"{CHECKS}.seam_jump.SeamJump"]
    assert from_a_check("blender/bake_uv.py", "from .build import checks") == []
    assert from_a_check("core/gate.py", plant) == from_a_check("core/checks/x.py", plant) == []
