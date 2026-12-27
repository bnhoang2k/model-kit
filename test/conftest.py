import collections
import functools
import inspect
import os
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers():
    """The workers of `-n auto`: two of every three cores, so the machine stays usable and each
    worker's Blender has room. `PYTEST_XDIST_AUTO_NUM_WORKERS` still wins."""
    if os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS"):
        return None
    cores = os.cpu_count() or 1
    return max(1, cores - cores // 3)


@functools.cache
def _arguments(module) -> frozenset[str]:
    """The argument names of a file's tests, in its classes too, whichever were selected."""
    homes = [module, *(c for key, c in vars(module).items()
                       if key.startswith("Test") and inspect.isclass(c))]
    return frozenset(name for home in homes for key in dir(home)
                     if key.startswith("test") and callable(test := getattr(home, key))
                     for name in inspect.signature(test).parameters)


def _names_a_case(item, name: str) -> bool:
    """Whether a test of the item's file can have a parameter `name`: an argument of one, or a
    parametrized fixture, which a test may take through another fixture."""
    fixtures = item.session._fixturemanager.getfixturedefs(name, item) or ()
    return name in _arguments(item.module) or any(f.params for f in fixtures)


def worker_group(item) -> str:
    """What `--dist loadgroup` keeps on one worker: the test's file, so a module fixture (a
    Blender build or bake) is made once. A file whose cases share nothing says which of its
    parameters name a case, `pytest.mark.spread_by("folder")`, and then each case is a group."""
    file = item.nodeid.split("::")[0].removeprefix("test/").removesuffix(".py")
    mark = item.get_closest_marker("spread_by")
    unknown = [name for name in (mark.args if mark else ()) if not _names_a_case(item, name)]
    if unknown:
        raise pytest.UsageError(f"{item.nodeid}: spread_by names {unknown}, which no test "
                                "of the file takes as an argument")
    params = getattr(getattr(item, "callspec", None), "params", {})
    case = [params[name] for name in (mark.args if mark else ()) if name in params]
    return "/".join([file, *(v.name if isinstance(v, Path) else str(v) for v in case)])


class WorkerGroups:
    """Gives each test its group, before xdist reads the groups in the same hook."""

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items):
        for item in items:
            item.add_marker(pytest.mark.xdist_group(worker_group(item)))


# What a test may cost, and what the tests that stay on one worker may cost together (`TimeLimits`), in
# seconds. Measured on a 4-core Linux machine with no graphics card, where the whole suite takes 36
# minutes: the slowest test there takes 387 s and the slowest group about as long. A Mac needs less
# than half of that. The limits leave a quarter more for a slower machine.
TEST_SECONDS = 480
GROUP_SECONDS = 600


def _spent() -> float:
    """The processor time of this process and of the child processes it waited for, a Blender run
    included, in seconds."""
    return sum(os.times()[:4])


class TimeLimits:
    """Fails a test that costs more than `TEST_SECONDS`, with what it set up and took down, and the
    test that brings its group (`worker_group`) over `GROUP_SECONDS`. A group stays on one worker, so
    the worker's own sum is the whole of it.

    A cost is the shorter of the time by the clock and the processor time. The clock alone would count
    the wait for other work on a busy machine, and processor time alone would count a bake once for
    every core it runs on. A bake still costs more while other work holds the cores, so the limits
    leave room for that."""

    def __init__(self):
        self.groups = collections.Counter()

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item):
        self.start = time.monotonic(), _spent()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_teardown(self, item):
        result = yield
        cost = min(time.monotonic() - self.start[0], _spent() - self.start[1])
        group = worker_group(item)
        before = self.groups[group]
        self.groups[group] += cost
        slow = []
        if cost > TEST_SECONDS:
            slow.append(f"this test took {cost:.0f} s, over the {TEST_SECONDS} s a test may take")
        if before <= GROUP_SECONDS < self.groups[group]:
            slow.append(f"the tests of {group} took {self.groups[group]:.0f} s so far, over the "
                        f"{GROUP_SECONDS} s they may take together")
        if slow:
            pytest.fail(f"too slow: {'; '.join(slow)}. Make it cheaper, or split it. The limits are in "
                        "test/conftest.py", pytrace=False)
        return result


def _unmarked_browser():
    pytest.fail("this test starts a browser: mark it `browser`, so that it skips where there is none")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item):
    """A test without the `browser` mark cannot start one, its fixtures included. So a missing mark
    fails here, and not first on a machine that has no browser."""
    if item.get_closest_marker("browser") is not None:
        return (yield)
    from model_kit import compare

    real, compare._playwright = compare._playwright, _unmarked_browser
    try:
        return (yield)
    finally:
        compare._playwright = real


def pytest_configure(config):
    config.pluginmanager.register(WorkerGroups())
    config.pluginmanager.register(TimeLimits())


def pytest_collection_modifyitems(config, items):
    # xdist has put the groups in the ids by now. `-k` runs after this hook and also reads marker
    # names, so with the marker still on, `-k group` would pick every test.
    for item in items:
        item.own_markers = [m for m in item.own_markers if m.name != "xdist_group"]
    # Some inputs are not in every copy of this repository. A test marked `held(path)` skips
    # where one is missing, saying which input, and runs everywhere else.
    for item in items:
        for mark in item.iter_markers("held"):
            missing = [p for p in mark.args if not (REPO / p).exists()]
            if missing:
                item.add_marker(pytest.mark.skip(
                    reason=f"input not in this copy of the repository: {', '.join(missing)}"))
    # A test marked `browser` needs Playwright and a Chromium that starts here.
    browser = [item for item in items if item.get_closest_marker("browser") is not None]
    if browser:
        from model_kit.compare import chromium_problem

        if (why := chromium_problem()) is not None:
            skip = pytest.mark.skip(reason=f"no browser: {why}")
            for item in browser:
                item.add_marker(skip)
    if os.environ.get("MODEL_KIT_BLENDER"):
        return
    skip = pytest.mark.skip(reason="set MODEL_KIT_BLENDER to run Blender tests")
    for item in items:
        # The marker, not the keywords: a folder named `blender` is a keyword of every test
        # in it, and the tests there that need no Blender must still run.
        if item.get_closest_marker("blender") is not None:
            item.add_marker(skip)
