"""How `--dist loadgroup` shares the tests among workers (`test/conftest.py`)."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
LIST = """
import sys, pytest
class Groups:
    @pytest.hookimpl(tryfirst=True)  # after the groups are given, before they are taken off
    def pytest_collection_modifyitems(self, items):
        for item in items:
            print("GROUP", item.nodeid, *(m.args[0] for m in item.iter_markers("xdist_group")),
                  sep="|")
pytest.main(["--collect-only", "-q", "-p", "no:randomly", *sys.argv[1:]], plugins=[Groups()])
"""


@pytest.fixture(scope="module")
def groups() -> dict[str, str]:
    """The group of every test of three files, by its id."""
    files = ["test/bars/test_bars.py", "test/core/checks/branching/test_sweep.py",
             "test/blender/test_build.py"]
    out = subprocess.run([sys.executable, "-c", LIST, *files], cwd=REPO, capture_output=True,
                         text=True, check=True).stdout
    rows = [line.split("|") for line in out.splitlines() if line.startswith("GROUP|")]
    assert rows and all(len(row) == 3 for row in rows), out  # one group each
    return {node: group for _, node, group in rows}


def test_a_file_stays_on_one_worker(groups):
    """What its tests share (a module fixture, a cached build) is then made once."""
    assert {g for n, g in groups.items() if "test_build" in n} == {"blender/test_build"}


def _pytest(*args: str, cwd: Path = REPO) -> str:
    return subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
                           "--color=no", *args],
                          cwd=cwd, capture_output=True, text=True, check=False).stdout


def test_xdist_shares_the_tests_by_these_groups():
    """A real run on two workers: xdist read each test's group, and one file ran on one worker."""
    files = ["test/test_held.py", "test/core/test_units.py"]
    out = _pytest("-v", "-n", "2", "--dist", "loadgroup", *files)
    ran = re.findall(r"^\[(gw\d+)\] \[ *\d+%\] \w+ (\S+?)::.*@(\S+)", out, re.MULTILINE)
    assert len(ran) == int(re.search(r"\[(\d+) items\]", out)[1]), out
    assert {file: group for _, file, group in ran} == {
        "test/test_held.py": "test_held", "test/core/test_units.py": "core/test_units"}, out
    for file in files:
        assert len({worker for worker, at, _ in ran if at == file}) == 1, out


@pytest.mark.parametrize("spread", [(), ("-n", "2", "--dist", "loadgroup")])
def test_a_group_is_no_word_for_dash_k(spread):
    """`-k` reads marker names too, so a group marker on every test would answer to `group`."""
    out = _pytest("-q", *spread, "-k", "group", "test/test_held.py")
    assert re.search(r"no tests ran|2 deselected", out), out


def test_a_spread_by_name_that_no_test_takes_is_refused(tmp_path):
    """A mistyped name would otherwise keep the whole file on one worker, and say nothing."""
    (tmp_path / "conftest.py").write_text((REPO / "test" / "conftest.py").read_text())
    for name, words in (("folder", "2 passed"), ("foldr", "spread_by names ['foldr']")):
        (tmp_path / "test_spread.py").write_text(
            f"import pytest\npytestmark = pytest.mark.spread_by({name!r})\n"
            "@pytest.mark.parametrize('folder', ['a', 'b'])\ndef test_it(folder): pass\n")
        run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                              "--color=no", str(tmp_path)], cwd=tmp_path, capture_output=True,
                             text=True, check=False)
        assert words in run.stdout + run.stderr, run.stdout + run.stderr


@pytest.mark.parametrize("tests", [
    # through another fixture
    ("@pytest.fixture(params=['a', 'b'])\ndef folder(request): return request.param\n"
    "@pytest.fixture\ndef scene(folder): return folder\ndef test_it(scene): pass\n"),
    # in a class
    ("class TestIt:\n    @pytest.mark.parametrize('folder', ['a', 'b'])\n"
    "    def test_it(self, folder): pass\n")], ids=["fixture", "class"])
def test_a_spread_by_name_from_a_fixture_or_a_class_gives_each_case_a_group(tmp_path, tests):
    (tmp_path / "conftest.py").write_text((REPO / "test" / "conftest.py").read_text())
    (tmp_path / "test_spread.py").write_text(
        f"import pytest\npytestmark = pytest.mark.spread_by('folder')\n{tests}")
    out = _pytest("-v", "-n", "2", "--dist", "loadgroup", str(tmp_path), cwd=tmp_path)
    assert "2 passed" in out, out
    assert set(re.findall(r"@(\S+)", out)) == {"test_spread/a", "test_spread/b"}, out


def test_a_path_through_a_link_is_collected(tmp_path):
    (tmp_path / "link").symlink_to(REPO, target_is_directory=True)
    held = tmp_path / "link" / "test" / "test_held.py"
    out = _pytest("-q", str(held), cwd=tmp_path)
    assert "1 passed, 1 skipped" in out, out


def test_each_bar_and_each_tree_is_its_own_group(groups):
    names = {p.parent.name for p in (REPO / "bars").glob("*/bar.json")}
    bars = {n: g for n, g in groups.items()
            if "test_bars.py" in n and n.partition("[")[2].rstrip("]") in names}
    assert set(bars.values()) == {f"bars/test_bars/{name}" for name in names}
    assert len(names) > 1
    for node, group in bars.items():
        assert group.endswith("/" + node.split("[")[1].rstrip("]")), (node, group)
    sweep = {n: g for n, g in groups.items() if "test_sweep.py" in n}
    by_tree: dict[str, set[str]] = {}
    for node, group in sweep.items():
        by_tree.setdefault(node.split("[")[1], set()).add(group)
    assert len(by_tree) > 1 and all(len(g) == 1 for g in by_tree.values())
    assert len(set(sweep.values())) == len(by_tree)
