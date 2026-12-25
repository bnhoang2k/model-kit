"""Run a script in headless Blender and read its log honestly.

Blender `--background` exits 0 even when a Python script prints a traceback and carries on, so
the exit code alone cannot be trusted. A run is `ok` only when the code is 0, the log holds no
`Traceback`, and the script printed the line `MODEL_KIT_DONE` (call `done()` as its last step).

A line a script means for the person goes through `report()`, which marks it; `reported(log)` gives
those lines back unmarked. A plain `print` stays in the log and reaches the person only in the log
tail of a failed run.

This module uses the standard library only, so a script inside Blender can import it too (for
`script_args()`, `report()` and `done()`). The exporters need Blender 4.4 or later (action slots); the kit
is tested with 5.2. A log byte that is not UTF-8 is replaced, never fatal.
"""

from __future__ import annotations

import os
import resource
import shutil
import signal
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from model_kit.core.errors import ManifestError

DONE_LINE = "MODEL_KIT_DONE"
REPORT_MARK = "MODEL_KIT_REPORT "  # starts each line a script means for the person
BLENDER_ENV = "MODEL_KIT_BLENDER"

# The folder that holds the `model_kit` package. Blender ignores PYTHONPATH, so the runner
# puts this folder on Blender's `sys.path` before the script runs.
KIT_SRC = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RunResult:
    ok: bool
    code: int
    log: str  # stdout and stderr, interleaved as Blender wrote them


def blender_path() -> Path:
    """The Blender executable, from `MODEL_KIT_BLENDER`. Unset or missing raises."""
    value = os.environ.get(BLENDER_ENV)
    if not value:
        raise ManifestError(f"set {BLENDER_ENV} to the Blender executable")
    path = Path(value)
    if not path.is_file():
        raise ManifestError(f"{BLENDER_ENV}={value}: no file there")
    return path


def _ok(code: int, log: str) -> bool:
    return (code == 0 and "Traceback" not in log
            and any(line.strip() == DONE_LINE for line in log.splitlines()))


def run_blender(script: Path, args: list[str], *, blend: Path | None = None,
                timeout: float, cpu_timeout: float | None = None) -> RunResult:
    """Run `script` in headless Blender with `args` after `--`.

    Blender starts from factory settings, opens `blend` when given (pass a `frozen_copy`, never
    a source file), and exits 1 on an uncaught Python error. A timeout is a failed run whose
    log ends with a note saying so.

    `timeout` limits the clock time. `cpu_timeout`, when given, limits the CPU time Blender
    spends, all its threads counted: the kernel stops it past that (RLIMIT_CPU). CPU time is
    about the same on a quiet machine and a busy one, while clock time grows with the load, so a
    caller that runs beside other work limits the work with `cpu_timeout` and keeps `timeout`
    only as a backstop for a run that hangs without computing.
    """
    cmd = [str(blender_path()), "--background", "--factory-startup", "--python-exit-code", "1"]
    if blend is not None:
        cmd.append(str(blend))
    cmd += ["--python-expr", f"import sys; sys.path.insert(0, {str(KIT_SRC)!r})",
            "--python", str(script), "--", *args]
    try:
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace", timeout=timeout, check=False,
                              preexec_fn=None if cpu_timeout is None else _cpu_limit(cpu_timeout))
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
        return RunResult(ok=False, code=-1,
                         log=f"{out}\nmodel_kit: Blender timed out after {timeout} s\n")
    if cpu_timeout is not None and done.returncode == -signal.SIGXCPU:
        return RunResult(ok=False, code=done.returncode, log=f"{done.stdout}\nmodel_kit: Blender "
                         f"timed out after {cpu_timeout} s of CPU time\n")
    return RunResult(ok=_ok(done.returncode, done.stdout), code=done.returncode, log=done.stdout)


def reported(log: str) -> list[str]:
    """The lines a script gave to `report()`, in order, without the mark."""
    return [line.removeprefix(REPORT_MARK) for line in log.splitlines()
            if line.startswith(REPORT_MARK)]


def _cpu_limit(seconds: float):
    """A `preexec_fn` that limits the child to `seconds` of CPU time, rounded up to whole
    seconds as RLIMIT_CPU counts them. Past the soft limit the kernel sends SIGXCPU."""
    whole = max(1, int(-(-seconds // 1)))

    def limit() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (whole, whole + 1))
    return limit


def frozen_copy(src: Path, dest_dir: Path) -> Path:
    """Copy a `.blend` into `dest_dir` and make the copy read-only. Returns the copy's path.

    Blender runs read the copy, so a run never writes into a source file and two runs never
    race on one. A missing source, a copy that already exists, or a copy onto the source
    itself raises.
    """
    src, dest_dir = Path(src), Path(dest_dir)
    if not src.is_file():
        raise ManifestError(f"{src}: no file to copy")
    dest = dest_dir / src.name
    if dest.resolve() == src.resolve():
        raise ManifestError(f"{src}: a frozen copy cannot be the source itself")
    if dest.exists():
        raise ManifestError(f"{dest}: a frozen copy is already there")
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    mode = os.stat(dest).st_mode
    os.chmod(dest, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return dest


# --- for scripts running inside Blender -----------------------------------------------------


def script_args() -> list[str]:
    """The arguments after `--` on Blender's command line."""
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def report(text: str) -> None:
    """Print `text` for the person: the mark goes on each of its lines, and the driver prints
    every marked line (`reported`)."""
    for line in text.splitlines():
        print(f"{REPORT_MARK}{line}", flush=True)


def done() -> None:
    """Print the line that tells `run_blender` the script reached its end."""
    print(DONE_LINE, flush=True)
