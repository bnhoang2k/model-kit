"""`install_bar` and the bars' own build scripts, with no Blender."""

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from model_kit import bars_build
from model_kit.bars_build import BuildFailed, install_bar
from model_kit.blender.runner import RunResult

REPO = Path(__file__).resolve().parents[1]
BARS = REPO / "bars"
LAMP = BARS / "05-lamp"
# The bars whose build.py starts Blender. The rigged bar's runs inside it.
DRIVERS = sorted(p.parent.name for p in BARS.glob("*/build.py")
                 if "install_bar(" in p.read_text())
# A tree grows for minutes before its build looks for Blender.
GROWN = {p.parent.name for p in BARS.glob("*/bar.json")
         if json.loads(p.read_text())["class"] == "branching"}


def _install(bar: Path, tmp: Path) -> None:
    """Install the shipped lamp into `bar`; the run of Blender is a stand-in (`fake_blender`)."""
    install_bar(bar, "lamp", tmp=tmp, script=LAMP / "lamp_build.py", style=LAMP / "style.json",
                args=lambda out, scene: [str(out), str(scene)], sources=[LAMP / "build.py"],
                timeout=1, add_to_scene=lambda scene: shutil.copytree(
                    LAMP / "scene" / "layouts", scene / "layouts"))


@pytest.fixture
def fake_blender(monkeypatch):
    def run(script, args, *, timeout):  # what the Blender script writes, copied from the bar
        out, scene = map(Path, args)
        out.mkdir(parents=True)
        for name in ("lamp.pack.json", "lamp.glb"):
            shutil.copyfile(LAMP / name, out / name)
        shutil.copytree(LAMP / "scene" / "pieces", scene / "pieces")
        return RunResult(True, 0, "")

    monkeypatch.setattr(bars_build, "run_blender", run)


def _tree(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_a_bake_that_goes_with_the_old_scene_is_said(tmp_path, fake_blender, capsys):
    bar, tmp = tmp_path / "bar", tmp_path / "tmp"
    (bar / "scene" / "bake").mkdir(parents=True)
    (bar / "scene" / "bake" / "bake.json").write_text("{}")
    tmp.mkdir()
    _install(bar, tmp)
    assert not (bar / "scene" / "bake").exists()
    said = capsys.readouterr().err
    assert "model-kit bake" in said and str(bar / "scene") in said
    again = tmp_path / "again"
    again.mkdir()
    _install(bar, again)
    assert capsys.readouterr().err == ""  # the new scene holds no bake to lose


def test_a_build_that_starts_blender_refuses_to_run_inside_it(tmp_path, fake_blender, monkeypatch):
    """`profile` runs a script inside Blender, where this one would start a second Blender."""
    monkeypatch.setitem(sys.modules, "bpy", ModuleType("bpy"))
    bar = tmp_path / "bar"
    bar.mkdir()
    (bar / "note.txt").write_text("old")
    before = _tree(bar)
    with pytest.raises(BuildFailed, match="not inside Blender"):
        _install(bar, tmp_path)
    assert _tree(bar) == before


@pytest.mark.parametrize("name", [n for n in DRIVERS if n not in GROWN])
def test_a_build_with_no_blender_set_ends_in_one_plain_line(tmp_path, name):
    folder = tmp_path / name
    shutil.copytree(BARS / name, folder, ignore=shutil.ignore_patterns("scene", "*.glb", "*.png"))
    env = {k: v for k, v in os.environ.items() if k != "MODEL_KIT_BLENDER"}
    done = subprocess.run([sys.executable, str(folder / "build.py")], capture_output=True, text=True,
                          env={**env, "PYTHONPATH": str(REPO / "src")}, check=False)
    assert done.returncode == 1 and "Traceback" not in done.stderr
    assert done.stderr.strip().splitlines() == ["set MODEL_KIT_BLENDER to the Blender executable"]


@pytest.mark.parametrize("name", DRIVERS)
def test_a_build_catches_both_errors_install_bar_raises(name):
    caught = {n.id for h in ast.walk(ast.parse((BARS / name / "build.py").read_text()))
              if isinstance(h, ast.ExceptHandler) and h.type is not None
              for n in ast.walk(h.type) if isinstance(n, ast.Name)}
    assert {"BuildFailed", "ManifestError"} <= caught
