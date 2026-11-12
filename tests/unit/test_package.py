"""Smoke test: the package imports and exposes a version."""

import specrt


def test_version() -> None:
    assert isinstance(specrt.__version__, str)
