"""How deep two parts share space is read in one place, `checks/_contact.py`: no check works it out
from the depth primitives itself, so a rule about what counts as touching reaches every check."""

import ast
from pathlib import Path

CHECKS = Path(__file__).resolve().parents[3] / "src" / "model_kit" / "core" / "checks"
PRIMITIVES = {"shortest_exit", "Exit", "exits", "overlap_depth"}


def used(source: str) -> set[str]:
    """The depth primitives a module imports or names."""
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            out |= {alias.name for alias in node.names}
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
    return out & PRIMITIVES


def test_only_the_contact_reading_uses_the_depth_primitives():
    users = {path.name for path in CHECKS.rglob("*.py") if used(path.read_text())}
    assert users == {"_contact.py"}


def test_only_the_contact_reading_asks_for_an_exact_fit():
    """Bearing and clearance ask one way (`_contact.fit_of`), so both need the declaration."""
    users = {path.name for path in CHECKS.rglob("*.py") for node in ast.walk(ast.parse(path.read_text()))
             if isinstance(node, (ast.Import, ast.ImportFrom)) and "_turned" in ast.unparse(node)}
    assert users == {"_contact.py"}


def test_the_guard_sees_an_import_and_an_attribute():
    assert used("from model_kit.core.geom import shortest_exit as out") == {"shortest_exit"}
    assert used("geom.shortest_exit([geom.Exit(t, p, d)], 1.0)") == {"shortest_exit", "Exit"}
