"""The limits on what a test and a group of tests may cost (`TimeLimits` in `test/conftest.py`)."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

CONFTEST = Path(__file__).resolve().parent / "conftest.py"
BURN = """
import subprocess, sys, time
import pytest

def burn(seconds):
    end = time.process_time() + seconds
    while time.process_time() < end:
        pass

"""


def run(folder: Path, tests: str, *args: str, test: float, group: float,
        swap: tuple[str, str] = ("", "")) -> tuple[int, str]:
    """(exit code, output) of pytest on one file of `tests`, with limits of `test` and `group`
    seconds, and with the first of `swap` in the conftest replaced by the second."""
    text = CONFTEST.read_text()
    assert swap[0] in text
    text = text.replace(*swap, 1)
    for name, seconds in (("TEST_SECONDS", test), ("GROUP_SECONDS", group)):
        text, n = re.subn(rf"^{name} = \d+$", f"{name} = {seconds}", text, flags=re.MULTILINE)
        assert n == 1, name
    (folder / "conftest.py").write_text(text)
    (folder / "test_it.py").write_text(BURN + tests)
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "--color=no", *args, str(folder)], cwd=folder, capture_output=True,
                          text=True, check=False, env={**os.environ, "COLUMNS": "400"})
    return done.returncode, done.stdout + done.stderr


@pytest.mark.parametrize("tests", [
    "def test_slow(): burn(0.6)\n",
    # a child process, as a Blender run is
    """def test_slow():
    code = "import time\\nwhile time.process_time() < 0.6: pass"
    subprocess.run([sys.executable, "-c", code], check=True)
""",
    "@pytest.fixture\ndef made(): burn(0.6)\ndef test_slow(made): pass\n",
    "@pytest.fixture\ndef made():\n    yield\n    burn(0.6)\ndef test_slow(made): pass\n",
], ids=["itself", "a child process", "its fixture", "its fixture's end"])
def test_a_slow_test_fails_the_run_by_name(tmp_path, tests):
    code, out = run(tmp_path, tests + "def test_quick(): pass\n", test=0.4, group=100)
    assert code == 1, out
    slow = r"^ERROR test_it.py::test_slow - .*over the 0.4 s a test may take"
    assert re.search(slow, out, re.MULTILINE), out
    assert "test_quick -" not in out, out


def test_waiting_costs_nothing(tmp_path):
    """A busy machine makes a test wait. That is not the test's own cost."""
    code, out = run(tmp_path, "def test_waits(): time.sleep(0.8)\n", test=0.4, group=0.4)
    assert code == 0, out


def test_a_bake_on_many_cores_costs_what_the_clock_says(tmp_path):
    many = ("return sum(os.times()[:4])", "return 100 * time.monotonic()")
    code, out = run(tmp_path, "def test_bakes(): time.sleep(0.1)\n", test=2, group=2, swap=many)
    assert code == 0, out


@pytest.mark.parametrize("spread", [(), ("-n", "2", "--dist", "loadgroup")], ids=["one", "xdist"])
def test_many_cheap_tests_of_one_file_fail_once_by_the_files_name(tmp_path, spread):
    tests = "@pytest.mark.parametrize('n', range(5))\ndef test_part(n): burn(0.3)\n"
    code, out = run(tmp_path, tests, *spread, test=100, group=0.8)
    assert code == 1, out
    assert len(re.findall(r"^ERROR .*the tests of \S*test_it took", out, re.MULTILINE)) == 1, out
    code, out = run(tmp_path, tests, *spread, test=100, group=100)
    assert code == 0, out


def test_the_cases_of_a_spread_file_are_counted_apart(tmp_path):
    """So a bar has a price of its own, and another bar beside it costs it nothing."""
    tests = ("pytestmark = pytest.mark.spread_by('bar')\n"
             "@pytest.mark.parametrize('bar', ['a', 'b', 'c'])\n"
             "def test_bar(bar): burn(0.9 if bar == 'b' else 0.3)\n")
    code, out = run(tmp_path, tests, test=100, group=0.7)
    assert code == 1, out
    slow = re.findall(r"^ERROR .*the tests of (\S+) took", out, re.MULTILINE)
    assert len(slow) == 1 and slow[0].endswith("test_it/b"), out
