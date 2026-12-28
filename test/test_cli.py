"""The `model-kit` command: build, gate, sheet, profile and bars. Profile's Blender run is tested in
test/blender/test_profile.py."""

import builtins
import importlib
import os
import pkgutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from core.scenes import make_ctx, whole
from test_bars_format import make_bar as make_bar_folder
from test_sheet import make_pack

import model_kit
from model_kit import cli
from model_kit.bars import INDEX_HEADER
from model_kit.core import gate
from model_kit.core.scene import save_scene


def test_gate_runs_all_checks_by_default(tmp_path, capsys):
    # the scene has no build source, no body shells and no node table: the checks that read them
    # list each as unmeasured, so the run is partial, not passed.
    save_scene(whole(make_ctx()), tmp_path / "scene")
    assert cli.main(["gate", str(tmp_path / "scene")]) == 1
    default = capsys.readouterr()
    assert default.out == "partial\n"
    assert cli.main(["gate", str(tmp_path / "scene"), "--checks",
                     ",".join(gate.CHECKS)]) == 1
    again = capsys.readouterr()
    assert again.out == default.out

    def without_times(err):
        return [line for line in err.splitlines() if not line.startswith("time: ")]

    assert without_times(again.err) == without_times(default.err)


def test_gate_unknown_check_exits_2(tmp_path, capsys):
    save_scene(whole(make_ctx()), tmp_path / "scene")
    assert cli.main(["gate", str(tmp_path / "scene"), "--checks", "no-such-check"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "no-such-check" in err


def test_gate_keeps_its_exit_codes(tmp_path, capsys):
    save_scene(whole(make_ctx(at=(1.2, 0.0, 0.0))), tmp_path / "far")
    assert cli.main(["gate", str(tmp_path / "far"), "--checks", "reach"]) == 1
    assert capsys.readouterr().out == "failed: 1\n"
    assert cli.main(["gate", str(tmp_path / "far"), "--checks", ""]) == 1
    assert capsys.readouterr().out == "partial\n"


def test_bars_writes_the_index(tmp_path, capsys):
    root = tmp_path / "bars"
    make_bar_folder(root)
    assert cli.main(["bars", "--root", str(root)]) == 0
    text = (root / "INDEX.md").read_text()
    assert text.startswith(INDEX_HEADER)
    assert "02-redbud" in text
    assert str(root / "INDEX.md") in capsys.readouterr().out


def test_bars_check_fresh_exits_0(tmp_path):
    root = tmp_path / "bars"
    make_bar_folder(root)
    cli.main(["bars", "--root", str(root)])
    assert cli.main(["bars", "--root", str(root), "--check"]) == 0


def test_bars_check_stale_exits_1(tmp_path, capsys):
    root = tmp_path / "bars"
    make_bar_folder(root)
    cli.main(["bars", "--root", str(root)])
    (root / "INDEX.md").write_text("old\n")
    assert cli.main(["bars", "--root", str(root), "--check"]) == 1
    assert (root / "INDEX.md").read_text() == "old\n"  # --check writes nothing
    assert "stale" in capsys.readouterr().err


def test_bars_check_missing_index_exits_1(tmp_path):
    root = tmp_path / "bars"
    make_bar_folder(root)
    assert cli.main(["bars", "--root", str(root), "--check"]) == 1
    assert not (root / "INDEX.md").exists()


def test_bars_bad_root_exits_2(tmp_path, capsys):
    assert cli.main(["bars", "--root", str(tmp_path / "nothing")]) == 2
    assert "cannot start" in capsys.readouterr().err


def test_the_bars_error_names_the_flag_the_user_passed(tmp_path, capsys):
    missing = tmp_path / "nothing"
    assert cli.main(["bars", "--root", str(missing)]) == 2
    err = capsys.readouterr().err
    assert f"--root names {missing}, which is not a folder" in err
    assert "--bars" not in err
    pack = make_pack(tmp_path / "new", "shop", "Bench", "assembly", 0.92, 0.5)
    assert cli.main(["sheet", str(pack), "--piece", "Bench", "--style",
                     str(pack.parent / "style.json"), "--bars", str(missing)]) == 2
    err = capsys.readouterr().err
    assert f"--bars names {missing}, which is not a folder" in err
    assert "--root" not in err


def test_sheet_bars_help_names_the_whole_chain(capsys):
    assert cli.main(["sheet", "--help"]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "MODEL_KIT_BARS" in text and "shipped with the package" in text
    assert "source tree" in text


def test_usage_error_exits_2(capsys):
    assert cli.main([]) == 2
    assert cli.main(["no-such-command"]) == 2
    assert cli.main(["gate"]) == 2
    assert cli.main(["sheet", "x.pack.json"]) == 2
    assert "usage" in capsys.readouterr().err


def test_help_exits_0_and_lists_the_commands(capsys):
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    for name in ("build", "gate", "sheet", "profile", "bars"):
        assert name in out


def test_sheet_missing_extra_exits_2(tmp_path, monkeypatch, capsys):
    pack = make_pack(tmp_path / "new", "shop", "Bench", "assembly", 0.92, 0.5)
    real_import = builtins.__import__

    def no_pillow(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("no Pillow here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pillow)
    code = cli.main(["sheet", str(pack), "--piece", "Bench", "--style",
                     str(pack.parent / "style.json"), "--bar", "none",
                     "--out", str(tmp_path / "s.png")])
    assert code == 2
    assert "model-kit[sheet]" in capsys.readouterr().err


def test_sheet_unknown_view_exits_2(tmp_path, capsys):
    pack = make_pack(tmp_path / "new", "shop", "Bench", "assembly", 0.92, 0.5)
    code = cli.main(["sheet", str(pack), "--piece", "Bench", "--style",
                     str(pack.parent / "style.json"), "--views", "page,sideways"])
    assert code == 2
    assert "sideways" in capsys.readouterr().err


def test_sheet_prints_the_rows_and_views(tmp_path, monkeypatch, capsys):
    calls = {}

    def fake_make_sheet(pack, piece, style, *, bar, bars, out, views):
        calls.update(bar=bar, views=[v[0] for v in views], out=out)
        return out

    monkeypatch.setattr(cli.sheet, "make_sheet", fake_make_sheet)
    out = tmp_path / "s.png"
    assert cli.main(["sheet", "p.pack.json", "--piece", "Bench", "--style", "s.json",
                     "--bar", "none", "--views", "page,top", "--out", str(out)]) == 0
    assert capsys.readouterr().out == f"wrote {out}: 1 rows x 2 views\n"
    assert calls == {"bar": "none", "views": ["page", "top"], "out": out}
    assert cli.main(["sheet", "p.pack.json", "--piece", "Bench", "--style", "s.json",
                     "--out", str(out)]) == 0
    assert capsys.readouterr().out == f"wrote {out}: 2 rows x 5 views\n"


def test_bake_plans_then_runs(tmp_path, monkeypatch, capsys):
    calls = {}
    monkeypatch.setattr(cli.bake_module, "plan_bake",
                        lambda scene, stage: calls.update(scene=scene, stage=stage) or "plan")
    monkeypatch.setattr(cli.bake_module, "run_bake",
                        lambda plan, *, replace, timeout: calls.update(plan=plan, replace=replace)
                        or tmp_path / "bake")
    monkeypatch.setattr(cli.tones_module, "surface_tones", lambda out: [])  # "plan" has no .out
    assert cli.main(["bake", "scene", "--stage", "s.json", "--replace"]) == 0
    assert calls == {"scene": Path("scene"), "stage": Path("s.json"), "plan": "plan",
                     "replace": True}
    assert capsys.readouterr().out == f"wrote {tmp_path / 'bake'}\n"
    cli.main(["bake", "scene", "--stage", "s.json"])
    assert calls["replace"] is False


def test_bake_needs_a_stage_and_names_a_bad_scene(tmp_path, capsys):
    assert cli.main(["bake", "scene"]) == 2
    assert "--stage" in capsys.readouterr().err
    assert cli.main(["bake", str(tmp_path / "nothing"), "--stage", str(tmp_path / "s.json")]) == 2
    assert "cannot start" in capsys.readouterr().err


def test_build_runs_the_script_with_the_kits_python_and_passes_its_code_on(
        tmp_path, monkeypatch, capfd):
    script = tmp_path / "piece" / "build.py"
    script.parent.mkdir()
    script.write_text("import sys\nfrom pathlib import Path\n"
                      "Path('ran').write_text(f'{sys.executable} {sys.argv[1:]}')\n"
                      "import model_kit.bars_build\nsys.exit(5)\n")
    # An installed kit is on its own Python's path. Here the source tree must be put there.
    monkeypatch.setenv("PYTHONPATH", str(Path(cli.__file__).resolve().parents[1]))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["build", "piece/build.py", "--", "--fast", "a b"]) == 5, capfd.readouterr().err
    assert (tmp_path / "ran").read_text() == f"{sys.executable} ['--fast', 'a b']"


def test_build_missing_script_exits_2(tmp_path, capsys):
    assert cli.main(["build", str(tmp_path / "nothing.py")]) == 2
    assert "no build script there" in capsys.readouterr().err


def test_the_command_starts_where_python_has_no_resource_module():
    """Windows has no `resource` module. The commands that need no Blender must start there."""
    code = ("import sys\nsys.modules['resource'] = None\n"
            "from model_kit import cli\nsys.exit(cli.main(['guide', '--where']))\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False,
                          env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).resolve().parents[1])})
    assert done.returncode == 0, done.stderr


def test_every_listed_public_name_exists():
    """Each name in a module's `__all__` resolves, or `from module import *` raises. The blender
    package is left out: its scripts import bpy."""
    listed = [m.name for m in pkgutil.walk_packages(model_kit.__path__, "model_kit.")
              if not m.name.startswith("model_kit.blender")
              and hasattr(importlib.import_module(m.name), "__all__")]
    assert "model_kit.core.grow" in listed
    missing = [f"{name}.{public}" for name in listed for public in sys.modules[name].__all__
               if not hasattr(sys.modules[name], public)]
    assert missing == []


def test_profile_without_blender_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("MODEL_KIT_BLENDER", raising=False)
    build = tmp_path / "build.py"
    build.write_text("pass\n")
    assert cli.main(["profile", str(build)]) == 2
    assert "MODEL_KIT_BLENDER" in capsys.readouterr().err


def test_profile_missing_script_exits_2(tmp_path, capsys):
    assert cli.main(["profile", str(tmp_path / "nothing.py")]) == 2
    assert "cannot start" in capsys.readouterr().err


def test_args_after_dashes_are_for_build_and_profile_only(tmp_path, capsys):
    save_scene(whole(make_ctx()), tmp_path / "scene")
    assert cli.main(["gate", str(tmp_path / "scene"), "--", "extra"]) == 2
    assert "after `--`" in capsys.readouterr().err


def test_sheet_for_a_rigged_piece_with_no_rigged_bar_exits_2(tmp_path, capsys):
    pack = make_pack(tmp_path / "doll", "shop", "Doll", "assembly", 1.0, 0.5, rigged=True)
    bars = tmp_path / "bars"
    make_bar_folder(bars)  # a branching bar only
    code = cli.main(["sheet", str(pack), "--piece", "Doll", "--style",
                     str(pack.parent / "style.json"), "--bars", str(bars),
                     "--out", str(tmp_path / "s.png")])
    assert code == 2
    assert "no bar for rigged pieces; pass --bar none" in capsys.readouterr().err


def test_bake_refuses_a_look_without_compare(capsys):
    assert cli.main(["bake", "scene", "--stage", "s.json", "--look", "evening"]) == 2
    assert "--compare" in capsys.readouterr().err


def test_bake_refuses_a_look_with_a_lights_file(capsys):
    assert cli.main(["bake", "scene", "--stage", "s.json", "--compare", "--look", "evening",
                     "--lights", "l.json"]) == 2
    assert "--look" in capsys.readouterr().err


def test_bake_refuses_a_compare_size_or_samples_of_zero(capsys):
    for flag in ("--compare-size", "--compare-samples"):
        assert cli.main(["bake", "scene", "--stage", "s.json", "--compare", flag, "0"]) == 2
        assert flag in capsys.readouterr().err


def test_bake_refuses_compare_size_without_compare(capsys):
    assert cli.main(["bake", "scene", "--stage", "s.json", "--compare-size", "100"]) == 2
    assert "--compare" in capsys.readouterr().err


def test_bake_passes_the_look_size_and_samples_to_compare(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli.compare_module, "load_stage",
                        lambda path: SimpleNamespace(looks={"evening": {}}))
    monkeypatch.setattr(cli.bake_module, "plan_bake", lambda scene, stage: SimpleNamespace(out=tmp_path / "none"))
    monkeypatch.setattr(cli.tones_module, "surface_tones", lambda out: [])
    monkeypatch.setattr(cli.bake_module, "run_bake", lambda p, *, replace, timeout: tmp_path)
    monkeypatch.setattr(cli.compare_module, "compare",
                        lambda *a, **k: seen.update(args=a, **k) or [])
    assert cli.main(["bake", "scene", "--stage", "s.json", "--compare", "--look", "evening",
                     "--compare-size", "100", "--compare-samples", "8"]) == 0
    assert (seen["look"], seen["long_side"], seen["samples"]) == ("evening", 100, 8)
    assert seen["gpu"] is False


def test_bake_passes_the_graphics_card_to_compare(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cli.compare_module, "check_gpu", lambda: seen.append("checked"))
    monkeypatch.setattr(cli.bake_module, "plan_bake", lambda scene, stage: SimpleNamespace(out=tmp_path / "none"))
    monkeypatch.setattr(cli.tones_module, "surface_tones", lambda out: [])
    monkeypatch.setattr(cli.bake_module, "run_bake", lambda p, *, replace, timeout: tmp_path)
    monkeypatch.setattr(cli.compare_module, "compare", lambda *a, **k: seen.append(k["gpu"]) or [])
    assert cli.main(["bake", "scene", "--stage", "s.json", "--compare", "--compare-gpu"]) == 0
    assert seen == ["checked", True]


def test_bake_refuses_an_unknown_look_before_baking(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.compare_module, "load_stage",
                        lambda path: SimpleNamespace(looks={"evening": {}}))
    monkeypatch.setattr(cli.bake_module, "plan_bake", lambda *a: 1 / 0)
    monkeypatch.setattr(cli.bake_module, "run_bake", lambda *a, **k: 1 / 0)
    assert cli.main(["bake", "scene", "--stage", "s.json", "--compare", "--look", "dusk"]) == 2
    err = capsys.readouterr().err
    assert "'dusk'" in err and "['evening']" in err
