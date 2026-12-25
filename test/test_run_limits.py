"""No Blender test limits a run by a number of seconds of its own (`run_limits.py`)."""

import ast
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
# Its subject is the limits themselves, so it gives short ones of its own.
OWN_NUMBERS = {"blender/test_runner.py"}


def starts_blender(path: Path, tree: ast.Module) -> bool:
    """A test file that carries the `blender` mark, or a file that is not a test file: a helper
    or a fixture's build, which starts Blender for the tests that do."""
    return not path.name.startswith("test_") or any(
        isinstance(n, ast.Attribute) and n.attr == "blender"
        and isinstance(n.value, ast.Attribute) and n.value.attr == "mark" for n in ast.walk(tree))


def refused(source: str) -> list[str]:
    """`line: what` for each limit in `source` that a Blender run may not have: a `timeout` other
    than the shared `HANG`, a `cpu_timeout` that is not a name with its source written above it,
    or a parameter of either name with a default of its own."""
    tree, lines = ast.parse(source), source.splitlines()
    nodes = list(ast.walk(tree))
    shared = (any(isinstance(n, ast.ImportFrom) and n.module == "run_limits"
                  and any(a.name == "HANG" and a.asname is None for a in n.names) for n in nodes)
              and not any(isinstance(n, ast.Name) and n.id == "HANG"
                          and isinstance(n.ctx, ast.Store) for n in nodes))
    sourced = {t.id for n in tree.body if isinstance(n, ast.Assign) and n.lineno > 1
               and lines[n.lineno - 2].startswith("#")
               for t in n.targets if isinstance(t, ast.Name)}
    allowed = {"timeout": {"HANG"} if shared else set(), "cpu_timeout": sourced}
    out = []
    for node in nodes:
        if isinstance(node, ast.keyword) and node.arg in allowed:
            if not (isinstance(node.value, ast.Name) and node.value.id in allowed[node.arg]):
                out.append(f"{node.value.lineno}: {node.arg}={ast.unparse(node.value)}")
        elif isinstance(node, ast.arguments):
            params = node.posonlyargs + node.args
            defaults = [*zip(params[len(params) - len(node.defaults):], node.defaults, strict=True),
                        *zip(node.kwonlyargs, node.kw_defaults, strict=True)]
            out += [f"{d.lineno}: default {a.arg}={ast.unparse(d)}" for a, d in defaults
                    if a.arg in allowed and d is not None and ast.unparse(d) != "None"]
    return out


def test_no_blender_test_gives_a_run_seconds_of_its_own():
    found = []
    for path in sorted(TESTS.rglob("*.py")):
        name, source = path.relative_to(TESTS).as_posix(), path.read_text()
        if name not in OWN_NUMBERS and starts_blender(path, ast.parse(source)):
            found += [f"test/{name}:{what}" for what in refused(source)]
    assert not found, (
        "a busy machine stops a healthy run at a bare number of seconds. Give the run "
        "`timeout=HANG` from `run_limits`; to guard its cost, add `cpu_timeout=` a name with the "
        "measured processor time written above it:\n" + "\n".join(found))


@pytest.mark.parametrize("planted", [
    "run_blender(script, [], timeout=120)",
    "TIMEOUT = 280\nrun_bake(plan, replace=True, timeout=TIMEOUT)",
    "HANG = 60\nrun_blender(script, [], timeout=HANG)",
    "run_blender(script, [], timeout=HANG, cpu_timeout=140)",
    "CPU = 140\nrun_bake(plan, replace=True, timeout=HANG, cpu_timeout=CPU)",
    "def bake_to(folder, *, timeout=300):\n    pass",
])
def test_each_planted_limit_is_refused(planted):
    assert refused("from run_limits import HANG\n" + planted)


def test_the_shared_limit_and_a_measured_one_pass():
    assert refused("from run_limits import HANG\n# The bake takes 90 s of CPU time.\nCPU = 140\n"
                   "run_bake(plan, replace=True, timeout=HANG, cpu_timeout=CPU)\n") == []
    assert refused("run_blender(script, [], timeout=HANG)")  # `HANG` from nowhere shared
