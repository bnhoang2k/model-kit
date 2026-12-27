"""`model-kit init` and `model-kit guide`.

init installs this release of the kit for a project and adds one line to the project's CLAUDE.md
(made if missing) and to its AGENTS.md when it has one. The line sends a coding agent to
`model-kit guide`, which prints the kit's AGENTS.md. A step already done is skipped, so a second
run changes nothing. Where another version is installed, it says so and prints the command to change it.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

from model_kit import bars as bars_module
from model_kit.blender.runner import BLENDER_ENV
from model_kit.core.errors import ManifestError

REPO = "https://github.com/bnhoang2k/model-kit"
INIT_LINE = ("For any 3D model you build or check with Blender, run `model-kit guide` "
             "(`uv run model-kit guide` if the kit is a dependency of this project) and follow "
             "the steps it prints.")
MARK = "model-kit guide"
IMPORT_LINE = "@AGENTS.md"
# A dependency line that names the kit, and the release it is pinned to.
DEPENDS = re.compile(r"model[-_.]kit\s*(?:$|[\[@=<>~!;(])", re.IGNORECASE)
PINNED = re.compile(r"(?:@v?|==\s*)(\d+\.\d+\.\d+)(?=$|[\s;#])")


def kit_version() -> str:
    return metadata.version("model-kit")


def _run(cmd: list[str], folder: Path) -> str:
    """Run `cmd` in `folder`: `uv add` changes the project of the folder it runs in."""
    done = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, check=False)
    if done.returncode:
        raise ManifestError(f"`{shlex.join(cmd)}` failed:\n{done.stderr.strip()}")
    return done.stdout


def _doc(name: str) -> Path:
    """One of the kit's own documents: shipped in the wheel, or read from the source tree."""
    package = Path(__file__).resolve().parent
    for path in (package / name, package.parents[1] / name):
        if path.is_file():
            return path
    raise ManifestError(f"{name} is missing from this install of model-kit")


def guide_text() -> str:
    """The kit's AGENTS.md."""
    return _doc("AGENTS.md").read_text()


def _change(command: list[str], folder: Path | None = None) -> str:
    """Another version is a choice someone made, so init names the command and does not run it.
    `folder` is where it must run, when that is not the current folder."""
    where = "" if folder is None or folder.resolve() == Path.cwd() else f" in {folder.resolve()}"
    return f"This is {kit_version()}. To use it, run{where}:\n  {shlex.join(command)}"


def _dependency(project: Path) -> tuple[bool, str | None]:
    """Whether pyproject.toml depends on the kit, and the release it names, if it names one."""
    try:
        doc = tomllib.loads(project.read_text())
    except tomllib.TOMLDecodeError as error:
        raise ManifestError(f"{project} cannot be read: {error}") from error
    table, uv = doc.get("project", {}), doc.get("tool", {}).get("uv", {})
    groups = [table.get("dependencies", []), uv.get("dev-dependencies", []),
              *table.get("optional-dependencies", {}).values(),
              *doc.get("dependency-groups", {}).values()]
    lines = [line for group in groups for line in group
             if isinstance(line, str) and DEPENDS.match(line)]
    source = uv.get("sources", {}).get("model-kit", {})
    named = [f"@{source[key]}" for key in ("tag", "rev") if key in source] \
        if isinstance(source, dict) else []
    found = [match[1] for line in named + lines if (match := PINNED.search(line))]
    return bool(lines), found[0] if found else None


def _install(root: Path) -> str:
    # The sheet extra (Pillow) is not optional for an agent: step 5 of the guide draws a sheet.
    spec = f"model-kit[sheet] @ git+{REPO}@v{kit_version()}"
    project = root / "pyproject.toml"
    if project.is_file():
        depends, now = _dependency(project)
        if depends and now is None:
            return ("model-kit is already a dependency of this project, with no release named. "
                    + _change(["uv", "add", spec], root))
        if depends and now != kit_version():
            return f"this project depends on model-kit {now}. " + _change(
                ["uv", "add", spec], root)
        if depends:
            return "model-kit is already a dependency of this project"
        _run(["uv", "add", spec], root)
        return f"added model-kit {kit_version()} to pyproject.toml"
    for line in _run(["uv", "tool", "list"], root).splitlines():
        name, *rest = line.split() or [""]
        if name == "model-kit":
            now = rest[0].removeprefix("v") if rest else kit_version()
            if now != kit_version():
                return f"model-kit {now} is installed as a uv tool. " + _change(
                    ["uv", "tool", "install", "--force", spec])
            return "model-kit is already installed as a uv tool"
    _run(["uv", "tool", "install", spec], root)
    return f"installed model-kit {kit_version()} as a uv tool"


def _point(path: Path, start: str = "") -> str | None:
    now = path.read_text() if path.is_file() else start
    if MARK in now:
        return None
    body = now.rstrip()
    path.write_text(f"{body}\n\n{INIT_LINE}\n" if body else f"{INIT_LINE}\n")
    return f"added the guide line to {path.name}"


def init(root: Path) -> int:
    if shutil.which("uv") is None:
        raise ManifestError("init needs uv: https://docs.astral.sh/uv/getting-started/installation/")
    print(_install(root))
    # Claude Code reads AGENTS.md by itself only where there is no CLAUDE.md. A CLAUDE.md made here
    # beside an AGENTS.md must import it, or Claude Code stops reading the project's own rules.
    has_agents = (root / "AGENTS.md").is_file()
    print(_point(root / "CLAUDE.md", IMPORT_LINE if has_agents else "")
          or "CLAUDE.md already has the guide line")
    if has_agents:
        print(_point(root / "AGENTS.md") or "AGENTS.md already has the guide line")
    if not os.environ.get(BLENDER_ENV):
        print(f"set {BLENDER_ENV} to your Blender executable to build, render and profile")
    return 0


def run_init(args) -> int:
    return init(args.dir)


def run_guide(args) -> int:
    if args.where:
        print(f"bars: {bars_module.bars_root()}")
        package = Path(__file__).resolve().parent
        print(f"kinds: {package / 'kinds'}")
        print(f"js: {package / 'js'}")
        print(f"reference: {_doc('REFERENCE.md')}")
        return 0
    sys.stdout.write(guide_text())
    return 0
