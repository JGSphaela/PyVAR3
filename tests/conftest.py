"""Shared hermetic test fixtures for PyVAR3 v2 tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _isolate_pyvar3_state_dir(tmp_path_factory) -> Iterator[None]:
    """Isolate persisted SafetyLatch files even if a test calls monkeypatch.undo()."""
    state_dir = tmp_path_factory.mktemp("pyvar3_state")
    mp = pytest.MonkeyPatch()
    mp.setenv("PYVAR3_STATE_DIR", str(state_dir))
    try:
        yield
    finally:
        mp.undo()
