"""Which device the bake asks for, and what happens when the GPU run crashes."""

import json
from pathlib import Path

import pytest

from model_kit import bake
from model_kit.blender import runner
from model_kit.core.errors import ManifestError


def plan(tmp_path: Path) -> bake.BakePlan:
    return bake.BakePlan(scene=tmp_path, layout="l", mode="full", placements=(), live=(),
                         cameras=(), lights=(), layers=("a",), texels_per_m=1.0, samples=2,
                         seed=1, out=tmp_path / "bake")


def fake_blender(monkeypatch, *results: runner.RunResult) -> list[str]:
    """`run_blender` returning `results` in turn; a run that is ok writes its bake.json. Returns
    the list that collects each run's device."""
    devices, left = [], list(results)

    def run(_script, args, *, timeout, cpu_timeout=None):
        spec = json.loads(args[0])
        devices.append(spec["device"])
        result = left.pop(0)
        if result.ok:
            Path(spec["out"]).mkdir(parents=True)
            (Path(spec["out"]) / "bake.json").write_text(json.dumps({
                "bake": 1, "layout": "room", "size": 8, "units": "irradiance/pi", "layers": {}}))
        return result

    monkeypatch.setattr(bake.runner, "run_blender", run)
    return devices


OK = runner.RunResult(ok=True, code=0, log="")
ABORT = runner.RunResult(ok=False, code=-6, log="Metal compile failed")
PYTHON_ERROR = runner.RunResult(ok=False, code=1, log="Traceback")
TIMEOUT = runner.RunResult(ok=False, code=-1, log="model_kit: Blender timed out after 9 s\n")
CPU_TIMEOUT = runner.RunResult(ok=False, code=-24,
                               log="model_kit: Blender timed out after 9 s of CPU time\n")


def test_the_gpu_is_the_default(monkeypatch):
    monkeypatch.delenv(bake.DEVICE_ENV, raising=False)
    assert bake.bake_device() == "GPU"


def test_the_cpu_can_be_chosen(monkeypatch):
    monkeypatch.setenv(bake.DEVICE_ENV, "cpu")
    assert bake.bake_device() == "CPU"


def test_a_bad_device_is_refused(monkeypatch):
    monkeypatch.setenv(bake.DEVICE_ENV, "TPU")
    with pytest.raises(ManifestError, match="use GPU or CPU"):
        bake.bake_device()


def test_a_gpu_crash_bakes_again_on_the_cpu(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv(bake.DEVICE_ENV, raising=False)
    devices = fake_blender(monkeypatch, ABORT, OK)
    assert bake.run_bake(plan(tmp_path), replace=False, timeout=9) == tmp_path / "bake"
    assert devices == ["GPU", "CPU"]
    assert "baking again on the CPU" in capsys.readouterr().out


@pytest.mark.parametrize("failure", [PYTHON_ERROR, TIMEOUT, CPU_TIMEOUT],
                         ids=["python-error", "timeout", "cpu-timeout"])
def test_other_failures_do_not_retry(monkeypatch, tmp_path, failure):
    monkeypatch.delenv(bake.DEVICE_ENV, raising=False)
    devices = fake_blender(monkeypatch, failure)
    with pytest.raises(ManifestError, match="the bake run failed"):
        bake.run_bake(plan(tmp_path), replace=False, timeout=9)
    assert devices == ["GPU"]


def test_a_cpu_crash_does_not_retry(monkeypatch, tmp_path):
    monkeypatch.setenv(bake.DEVICE_ENV, "CPU")
    devices = fake_blender(monkeypatch, ABORT)
    with pytest.raises(ManifestError, match="the bake run failed"):
        bake.run_bake(plan(tmp_path), replace=False, timeout=9)
    assert devices == ["CPU"]
