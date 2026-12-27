import os
import signal
import stat
import sys
import time
from pathlib import Path

import pytest

from model_kit.blender import runner
from model_kit.blender.runner import (
    DONE_LINE,
    _ok,
    blender_path,
    frozen_copy,
    report,
    reported,
    run_blender,
)
from model_kit.core.errors import ManifestError


def _script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "script.py"
    path.write_text(body)
    return path


@pytest.mark.blender
def test_traceback_fails_even_on_exit_0(tmp_path):
    script = _script(tmp_path, (
        "import traceback\n"
        "try:\n"
        "    1 / 0\n"
        "except ZeroDivisionError:\n"
        "    traceback.print_exc()\n"
        f"print({DONE_LINE!r})\n"
    ))
    result = run_blender(script, [], timeout=120)
    assert result.code == 0
    assert "Traceback" in result.log
    assert DONE_LINE in result.log
    assert result.ok is False


@pytest.mark.blender
def test_missing_done_line_fails(tmp_path):
    script = _script(tmp_path, "print('the script ran but never said it finished')\n")
    result = run_blender(script, [], timeout=120)
    assert result.code == 0
    assert "Traceback" not in result.log
    assert result.ok is False


@pytest.mark.blender
def test_kit_importable_inside_blender(tmp_path):
    script = _script(tmp_path, (
        "import sys\n"
        "import model_kit.core.rig\n"
        "from model_kit.blender import export, runner\n"
        "print('ARGS', runner.script_args())\n"
        "runner.done()\n"
    ))
    result = run_blender(script, ["a b", "c"], timeout=120)
    assert result.ok, result.log
    assert "ARGS ['a b', 'c']" in result.log


@pytest.mark.blender
def test_blender_keeps_its_own_numpy_where_the_kits_folder_holds_another(tmp_path, monkeypatch):
    """An installed kit sits in site-packages beside a numpy built for the user's Python."""
    site = tmp_path / "site-packages"
    (site / "numpy").mkdir(parents=True)
    (site / "numpy" / "__init__.py").write_text("raise ImportError('the numpy beside the kit')\n")
    (site / "model_kit").symlink_to(runner.KIT_SRC / "model_kit", target_is_directory=True)
    monkeypatch.setattr(runner, "KIT_SRC", site)
    script = _script(tmp_path, (
        "import numpy\n"
        "import model_kit.core.rig\n"
        "from model_kit.blender import runner\n"
        "print('KIT', model_kit.__path__[0])\n"
        "runner.done()\n"
    ))
    result = run_blender(script, [], timeout=120)
    assert result.ok, result.log
    assert f"KIT {site}" in result.log


@pytest.mark.blender
def test_python_error_fails(tmp_path):
    script = _script(tmp_path, "raise RuntimeError('boom')\n")
    result = run_blender(script, [], timeout=120)
    assert result.ok is False
    assert "boom" in result.log


@pytest.mark.blender
def test_nonzero_exit_fails_even_with_the_done_line(tmp_path):
    script = _script(tmp_path, f"import sys\nprint({DONE_LINE!r}, flush=True)\nsys.exit(3)\n")
    result = run_blender(script, [], timeout=120)
    assert result.code != 0
    assert "Traceback" not in result.log
    assert DONE_LINE in result.log.splitlines()
    assert result.ok is False


@pytest.mark.blender
def test_timeout_fails(tmp_path):
    script = _script(tmp_path, f"import time\ntime.sleep(60)\nprint({DONE_LINE!r})\n")
    result = run_blender(script, [], timeout=5)
    assert result.ok is False
    assert result.code == -1
    assert "timed out after 5 s" in result.log


@pytest.mark.blender
def test_a_cpu_limit_stops_a_run_that_keeps_computing(tmp_path):
    script = _script(tmp_path, f"while True:\n    pass\nprint({DONE_LINE!r})\n")
    result = run_blender(script, [], timeout=120, cpu_timeout=3)
    assert result.ok is False
    assert result.code == -signal.SIGXCPU
    assert "timed out after 3 s of CPU time" in result.log


@pytest.mark.blender
def test_a_cpu_limit_leaves_the_clock_limit_for_a_run_that_waits(tmp_path):
    script = _script(tmp_path, f"import time\ntime.sleep(60)\nprint({DONE_LINE!r})\n")
    result = run_blender(script, [], timeout=5, cpu_timeout=30)
    assert result.ok is False
    assert result.code == -1
    assert "timed out after 5 s" in result.log


@pytest.mark.blender
def test_a_run_under_its_cpu_limit_is_ok(tmp_path):
    script = _script(tmp_path, f"print({DONE_LINE!r})\n")
    assert run_blender(script, [], timeout=120, cpu_timeout=30).ok


@pytest.mark.parametrize("code, log, ok", [
    (0, f"start\n{DONE_LINE}\n", True),
    (0, f"start\n  {DONE_LINE}  \n", True),
    (3, f"start\n{DONE_LINE}\n", False),
    (0, f"Traceback (most recent call last):\n{DONE_LINE}\n", False),
    (0, "start\n", False),
    (0, f"not {DONE_LINE} alone\n", False),
])
def test_ok_needs_code_0_no_traceback_and_the_done_line(code, log, ok):
    assert _ok(code, log) is ok


def test_every_reported_line_comes_back_unmarked_and_a_plain_print_does_not(capsys):
    """Whatever word a report starts with, `reported` gives it back; a print that only quotes one
    stays private. A report of two lines is two marked lines."""
    print("noise")
    report("CUT slab: 2 polygons cut")
    print("BAKE device CPU")
    report("NEVER-SEEN-BEFORE first\nsecond")
    log = capsys.readouterr().out
    assert reported(log) == ["CUT slab: 2 polygons cut", "NEVER-SEEN-BEFORE first", "second"]


def test_blender_path_unset_raises(monkeypatch):
    monkeypatch.delenv("MODEL_KIT_BLENDER", raising=False)
    with pytest.raises(ManifestError, match="MODEL_KIT_BLENDER"):
        blender_path()


def test_blender_path_missing_file_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_KIT_BLENDER", str(tmp_path / "no-blender"))
    with pytest.raises(ManifestError, match="no-blender"):
        blender_path()


def test_frozen_copy_is_a_read_only_copy(tmp_path):
    src = tmp_path / "src" / "scene.blend"
    src.parent.mkdir()
    src.write_bytes(b"BLENDER-fake")
    copy = frozen_copy(src, tmp_path / "frozen")
    assert copy == tmp_path / "frozen" / "scene.blend"
    assert copy.read_bytes() == b"BLENDER-fake"
    assert not os.stat(copy).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    assert os.stat(src).st_mode & stat.S_IWUSR  # the source is untouched


def test_frozen_copy_refuses_a_missing_source_or_an_existing_copy(tmp_path):
    with pytest.raises(ManifestError, match="no file"):
        frozen_copy(tmp_path / "missing.blend", tmp_path / "frozen")
    src = tmp_path / "scene.blend"
    src.write_bytes(b"x")
    frozen_copy(src, tmp_path / "frozen")
    with pytest.raises(ManifestError, match="already"):
        frozen_copy(src, tmp_path / "frozen")
    with pytest.raises(ManifestError, match="itself"):
        frozen_copy(src, tmp_path)


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """`make(body)` puts a small Python program in Blender's place: it gets Blender's arguments."""
    def make(body: str) -> None:
        program = tmp_path / "stand-in"
        program.write_text(f"#!{sys.executable}\nimport sys, time\n{body}")
        program.chmod(0o755)
        monkeypatch.setenv(runner.BLENDER_ENV, str(program))
    return make


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in starts by its #! line")
def test_on_line_sees_a_line_before_the_program_ends(stand_in, tmp_path):
    """The program writes a line, then waits for the file that `on_line` makes when it sees it."""
    seen = tmp_path / "seen"
    stand_in(f"""
import pathlib
print("first", flush=True)
end = time.monotonic() + 20
while not pathlib.Path({str(seen)!r}).exists():
    if time.monotonic() > end:
        sys.exit("nobody saw the line")
    time.sleep(0.01)
print({DONE_LINE!r})
""")
    lines = []

    def on_line(line):
        lines.append(line)
        seen.touch()

    result = run_blender(tmp_path / "script.py", [], timeout=30, on_line=on_line)
    assert result.ok, result.log
    assert lines == ["first\n", f"{DONE_LINE}\n"] and result.log == "".join(lines)


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in starts by its #! line")
def test_on_line_keeps_the_time_limit(stand_in, tmp_path):
    """A program that says one line and then nothing stops at the limit, and its line is kept."""
    stand_in('print("first", flush=True)\ntime.sleep(60)\n')
    began = time.monotonic()
    result = run_blender(tmp_path / "script.py", [], timeout=1, on_line=lambda line: None)
    assert time.monotonic() - began < 30
    assert not result.ok and result.code == -1
    assert result.log.startswith("first\n") and "timed out after 1 s" in result.log


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in starts by its #! line")
def test_an_error_in_on_line_is_raised(stand_in, tmp_path):
    stand_in('print("first")\nprint("x" * 1000000)\n')

    def on_line(line):
        raise ValueError(line.strip()[:5])

    with pytest.raises(ValueError, match="first"):
        run_blender(tmp_path / "script.py", [], timeout=30, on_line=on_line)
