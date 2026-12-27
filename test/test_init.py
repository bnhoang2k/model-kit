"""`model-kit init` installs the kit and points the project's agent at `model-kit guide`;
`model-kit guide` prints the agent steps."""

from pathlib import Path

import pytest

from model_kit import cli
from model_kit import init as init_module

SPEC = f"model-kit[sheet] @ git+{init_module.REPO}@v{init_module.kit_version()}"


class FakeUv:
    """Records each uv command. `tools` is what `uv tool list` prints."""

    def __init__(self, tools: str = ""):
        self.calls: list[list[str]] = []
        self.folders: list[Path] = []
        self.tools = tools

    def __call__(self, cmd: list[str], folder: Path) -> str:
        self.calls.append(cmd)
        self.folders.append(folder)
        return self.tools if cmd[:3] == ["uv", "tool", "list"] else ""


@pytest.fixture
def uv(monkeypatch):
    fake = FakeUv()
    monkeypatch.setattr(init_module, "_run", fake)
    monkeypatch.setattr(init_module.shutil, "which", lambda name: f"/bin/{name}")
    return fake


def test_init_writes_the_line_to_a_new_claude_md(tmp_path, uv, capsys):
    assert init_module.init(tmp_path) == 0
    assert (tmp_path / "CLAUDE.md").read_text() == f"{init_module.INIT_LINE}\n"
    assert not (tmp_path / "AGENTS.md").exists()


def test_init_appends_to_claude_md_and_an_existing_agents_md_once(tmp_path, uv):
    (tmp_path / "CLAUDE.md").write_text("# Project\n\nRules.\n")
    (tmp_path / "AGENTS.md").write_text("# Agents\n")
    assert init_module.init(tmp_path) == 0
    assert init_module.init(tmp_path) == 0  # a second run changes nothing
    assert (tmp_path / "CLAUDE.md").read_text() == f"# Project\n\nRules.\n\n{init_module.INIT_LINE}\n"
    assert (tmp_path / "AGENTS.md").read_text() == f"# Agents\n\n{init_module.INIT_LINE}\n"


def test_init_beside_an_agents_md_makes_a_claude_md_that_imports_it(tmp_path, uv):
    # Claude Code reads AGENTS.md by itself only where there is no CLAUDE.md.
    (tmp_path / "AGENTS.md").write_text("# Agents\n")
    init_module.init(tmp_path)
    init_module.init(tmp_path)  # a second run changes nothing
    assert (tmp_path / "CLAUDE.md").read_text() == f"@AGENTS.md\n\n{init_module.INIT_LINE}\n"


def test_init_installs_a_tool_outside_a_python_project(tmp_path, uv):
    init_module.init(tmp_path)
    assert ["uv", "tool", "install", SPEC] in uv.calls


def test_init_adds_a_dependency_inside_a_python_project(tmp_path, uv):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "game"\ndependencies = []\n')
    init_module.init(tmp_path)
    assert ["uv", "add", SPEC] in uv.calls
    assert not [c for c in uv.calls if c[:2] == ["uv", "tool"]]


def test_init_changes_the_project_it_is_given_not_the_current_folder(tmp_path, monkeypatch, capsys):
    """A stand-in `uv` that writes the folder it runs in: `uv add` changes that folder's project."""
    game, other, tools = (tmp_path / name for name in ("game", "other", "bin"))
    for folder in (game, other, tools):
        folder.mkdir()
    (game / "pyproject.toml").write_text('[project]\nname = "game"\ndependencies = []\n')
    fake = tools / "uv"
    fake.write_text(f'#!/bin/sh\npwd -P > "{tmp_path}/ran_in"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tools), prepend=":")
    monkeypatch.chdir(other)
    assert cli.main(["init", "--dir", str(game)]) == 0
    assert Path((tmp_path / "ran_in").read_text().strip()) == game.resolve()


def test_init_names_the_folder_where_its_printed_command_must_run(tmp_path, uv, monkeypatch, capsys):
    game = tmp_path / "game"
    game.mkdir()
    (game / "pyproject.toml").write_text(BARE.replace("[sheet]", "==0.1.0"))
    monkeypatch.chdir(tmp_path)
    init_module.init(game)
    assert f"run in {game.resolve()}:\n  uv add" in capsys.readouterr().out
    monkeypatch.chdir(game)
    init_module.init(game)
    assert "To use it, run:\n  uv add" in capsys.readouterr().out


def test_init_skips_an_install_already_done(tmp_path, uv, capsys):
    uv.tools = f"model-kit v{init_module.kit_version()}\n- model-kit\n"
    init_module.init(tmp_path)
    assert uv.calls == [["uv", "tool", "list"]]
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "game"\ndependencies = ["model-kit @ git+https://x"]\n')
    uv.calls.clear()
    init_module.init(tmp_path)
    assert uv.calls == []
    assert "already" in capsys.readouterr().out


def test_init_names_an_older_tool_and_the_command_that_changes_it(tmp_path, uv, capsys):
    uv.tools = "other v1.0\n- other\nmodel-kit v0.1.0\n- model-kit\n"
    init_module.init(tmp_path)
    assert uv.calls == [["uv", "tool", "list"]]  # it changes nothing by itself
    out = capsys.readouterr().out
    assert "model-kit 0.1.0 is installed" in out and "already" not in out.splitlines()[0]
    assert f"uv tool install --force '{SPEC}'" in out


KIT = "https://github.com/bnhoang2k/model-kit"
BARE = '[project]\nname = "game"\ndependencies = ["model-kit[sheet]"]\n'


@pytest.mark.parametrize("text", [
    BARE + f'[tool.uv.sources]\nmodel-kit = {{ git = "{KIT}", rev = "v0.1.0" }}\n',
    BARE + f'[tool.uv.sources]\nmodel-kit = {{ tag = "v0.1.0", git = "{KIT}.git" }}\n',
    BARE + f'[tool.uv.sources.model-kit]\ngit = "{KIT}/"\ntag = "v0.1.0"\n',
    BARE.replace("[sheet]", f"[sheet] @ git+{KIT}@v0.1.0"),
    BARE.replace("[sheet]", "==0.1.0"),
    BARE.replace("model-kit[sheet]", f"Model_Kit @ git+{KIT}@v0.1.0"),
    f'[dependency-groups]\ndev = ["model-kit @ git+{KIT}.git@v0.1.0"]\n'])
def test_init_names_an_older_dependency_and_the_command_that_changes_it(tmp_path, uv, capsys, text):
    (tmp_path / "pyproject.toml").write_text(text)
    init_module.init(tmp_path)
    assert uv.calls == []
    out = capsys.readouterr().out
    assert "depends on model-kit 0.1.0" in out and f"uv add '{SPEC}'" in out


def test_init_says_nothing_of_a_change_where_the_dependency_is_this_release(tmp_path, uv, capsys):
    (tmp_path / "pyproject.toml").write_text(
        f'# was model-kit @ git+{KIT}@v0.1.0\n{BARE}[tool.uv.sources]\n'
        f'model-kit = {{ git = "{KIT}", rev = "v{init_module.kit_version()}" }}\n')
    init_module.init(tmp_path)
    out = capsys.readouterr().out
    assert "already a dependency" in out and "uv add" not in out


@pytest.mark.parametrize("pin", ['branch = "main"', 'rev = "a42c7ce"'])
def test_init_gives_the_command_where_the_dependency_names_no_release(tmp_path, uv, capsys, pin):
    (tmp_path / "pyproject.toml").write_text(
        f'{BARE}[tool.uv.sources]\nmodel-kit = {{ git = "{KIT}", {pin} }}\n')
    init_module.init(tmp_path)
    assert uv.calls == [] and f"uv add '{SPEC}'" in capsys.readouterr().out


def test_init_does_not_take_another_package_for_the_kit(tmp_path, uv):
    (tmp_path / "pyproject.toml").write_text(BARE.replace("[sheet]", "-extras"))
    init_module.init(tmp_path)
    assert uv.calls == [["uv", "add", SPEC]]


def test_init_says_where_a_project_file_is_broken(tmp_path, uv, capsys):
    (tmp_path / "pyproject.toml").write_text("[project\n")
    assert cli.main(["init", "--dir", str(tmp_path)]) == 2
    assert "pyproject.toml cannot be read" in capsys.readouterr().err
    assert not (tmp_path / "CLAUDE.md").exists()


def test_init_prints_what_uv_said_when_it_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(init_module.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(init_module.subprocess, "run", lambda cmd, **_: init_module.subprocess.CompletedProcess(
        cmd, 0 if "list" in cmd else 1, "", "" if "list" in cmd else "error: no such tag"))
    assert cli.main(["init", "--dir", str(tmp_path)]) == 2
    assert "no such tag" in capsys.readouterr().err


def test_init_says_when_blender_is_not_set(tmp_path, uv, monkeypatch, capsys):
    monkeypatch.delenv("MODEL_KIT_BLENDER", raising=False)
    init_module.init(tmp_path)
    assert "MODEL_KIT_BLENDER" in capsys.readouterr().out


def test_init_without_uv_cannot_start(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(init_module.shutil, "which", lambda name: None)
    assert cli.main(["init", "--dir", str(tmp_path)]) == 2
    assert "uv" in capsys.readouterr().err
    assert not (tmp_path / "CLAUDE.md").exists()


def test_guide_prints_the_agent_steps(capsys):
    assert cli.main(["guide"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# model-kit")
    assert "model-kit gate" in out


def test_guide_says_how_to_iterate_and_where_the_times_go(capsys):
    assert cli.main(["guide"]) == 0
    out = capsys.readouterr().out
    assert "Only a gate run on the whole scene is a pass." in out
    assert "--timing" in out


def test_the_guides_sheet_command_names_the_bar(capsys):
    """Without `--bar` the sheet draws the class's default bar, not the bar the piece copied."""
    assert cli.main(["guide"]) == 0
    commands = [line for line in capsys.readouterr().out.splitlines()
                if line.startswith("model-kit sheet ")]
    assert commands and all(" --bar " in line for line in commands)


def test_guide_where_prints_the_bars_kinds_js_and_reference(capsys):
    assert cli.main(["guide", "--where"]) == 0
    lines = dict(line.split(": ", 1) for line in capsys.readouterr().out.splitlines())
    assert sorted(lines) == ["bars", "js", "kinds", "reference"]
    assert (Path(lines["bars"]) / "INDEX.md").is_file()
    assert (Path(lines["kinds"]) / "assembly" / "rules.md").is_file()
    assert (Path(lines["js"]) / "bake-mixer.js").is_file()
    assert (Path(lines["js"]) / "vendor" / "loaders" / "EXRLoader.js").is_file()
    assert Path(lines["reference"]).name == "REFERENCE.md" and Path(lines["reference"]).is_file()
