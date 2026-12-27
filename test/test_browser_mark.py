"""The `browser` mark: a test without it cannot start a browser (`test/conftest.py`), so a missing
mark fails on every machine and not only on one that has no browser."""

import pytest

from model_kit import compare


def test_a_test_without_the_mark_cannot_start_one():
    with pytest.raises(pytest.fail.Exception, match="mark it `browser`"), compare.browser_page():
        pass


@pytest.mark.browser
def test_a_test_with_the_mark_starts_one():
    with compare.browser_page() as page:
        assert page.evaluate("1 + 1") == 2
