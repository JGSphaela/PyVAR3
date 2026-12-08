"""Shared hermetic test fixtures for PyVAR3 v2 tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_pyvar3_state_dir(tmp_path_factory, monkeypatch) -> None:
    """Isolate persisted SafetyLatch files in a dedicated dir outside each test's tmp_path."""
    state_dir = tmp_path_factory.mktemp("pyvar3_state")
    monkeypatch.setenv("PYVAR3_STATE_DIR", str(state_dir))
