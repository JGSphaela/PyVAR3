"""Filesystem and reporting checks; none of these tests opens an instrument session."""

import errno
import json
import os
from pathlib import Path

import pytest

import pyvar3.instruments.safety as safety
from pyvar3.cli import _format_unconfirmed_shutdown_warning
from pyvar3.cli import main as cli_main
from pyvar3.exceptions import SafetyLatchError
from pyvar3.instruments.safety import SafetyLatch, SafetyState, ShutdownReport


def test_unused_latch_root_need_not_be_created(tmp_path):
    root = tmp_path / "unused"
    latch = SafetyLatch("MOCK::unused", state_dir=root)
    latch.record_shutdown(ShutdownReport(True, "verified OFF", disconnect_verified=True))
    assert latch.state is SafetyState.SAFE
    assert not root.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX read-only directory semantics")
def test_unused_read_only_root_does_not_block_clean_shutdown(tmp_path, monkeypatch):
    root = tmp_path / "readonly"
    root.mkdir(mode=0o555)
    latch = SafetyLatch("MOCK::unused", state_dir=root)
    good = ShutdownReport(True, "verified OFF", disconnect_verified=True)
    latch.record_shutdown(good)
    assert latch.state is SafetyState.SAFE

    def read_only(_fd):
        raise OSError(errno.EROFS, "Read-only file system")

    # Some platforms reject directory fsync itself on read-only filesystems.
    monkeypatch.setattr(os, "fsync", read_only)
    latch.record_shutdown(good)
    assert latch.state is SafetyState.SAFE
    assert not list(root.iterdir())


def test_retry_must_sync_already_absent_marker(tmp_path, monkeypatch):
    latch = SafetyLatch("MOCK::storage", state_dir=tmp_path)
    latch.record_shutdown(ShutdownReport(False, "prior fault"))
    marker = latch._latch_file
    assert marker is not None and marker.is_file()
    good = ShutdownReport(True, "verified OFF", disconnect_verified=True)
    real_sync = safety._fsync_directory
    calls = []

    def sync(directory):
        assert directory == marker.parent
        calls.append(marker.exists())
        if len(calls) <= 2:
            raise OSError(errno.EIO, "directory sync failed")
        real_sync(directory)

    monkeypatch.setattr(safety, "_fsync_directory", sync)
    for _ in range(2):
        with pytest.raises(SafetyLatchError, match="directory sync failed") as failed:
            latch.record_shutdown(good)
        assert not marker.exists()
        report = failed.value.shutdown_report
        assert report.confirmed_safe is False
        assert report.disconnect_verified is True
        assert "directory sync failed" in report.latch_error
        assert latch.snapshot().last_report == report
        assert latch.state is SafetyState.UNKNOWN_OUTPUT_STATE
    latch.record_shutdown(good)
    assert calls == [False, False, False]
    assert latch.state is SafetyState.SAFE


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory fsync failure semantics")
@pytest.mark.parametrize("missing_root", [False, True])
def test_unflushed_removal_cannot_recover_on_missing_or_read_only_storage(
    tmp_path, monkeypatch, missing_root
):
    root = tmp_path / "latches"
    latch = SafetyLatch("MOCK::storage", state_dir=root)
    latch.record_shutdown(ShutdownReport(False, "prior fault"))
    good = ShutdownReport(True, "verified OFF", disconnect_verified=True)

    def fail_fd(_fd):
        raise OSError(errno.EIO, "first sync failed")

    with monkeypatch.context() as mp:
        mp.setattr(os, "fsync", fail_fd)
        with pytest.raises(SafetyLatchError, match="first sync failed"):
            latch.record_shutdown(good)
    assert not list(root.iterdir())

    def read_only_fd(_fd):
        raise OSError(errno.EROFS, "Read-only file system")

    with monkeypatch.context() as mp:
        if missing_root:
            root.rmdir()
        else:
            mp.setattr(os, "fsync", read_only_fd)
        with pytest.raises(SafetyLatchError, match="pending marker removal") as failed:
            latch.record_shutdown(good)
        assert failed.value.shutdown_report.disconnect_verified is True
        assert latch.state is SafetyState.UNKNOWN_OUTPUT_STATE

    root.mkdir(exist_ok=True)
    latch.record_shutdown(good)
    assert latch.state is SafetyState.SAFE


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory sync confirmation")
@pytest.mark.parametrize(
    "sync_error", (None, errno.EROFS, errno.EOPNOTSUPP), ids=("missing", "readonly", "unsupported")
)
def test_cli_fresh_offline_retry_requires_directory_sync(monkeypatch, capsys, sync_error):
    resource = "sim://e5270b"
    latch = SafetyLatch(resource)
    latch.record_shutdown(ShutdownReport(False, "prior fault"))
    directory = safety.default_latch_dir()

    def fail_clear_sync(path):
        assert path == directory
        raise OSError(errno.EIO, "initial clear sync failed")

    with monkeypatch.context() as mp:
        mp.setattr(safety, "_fsync_directory", fail_clear_sync)
        with pytest.raises(SafetyLatchError, match="initial clear sync failed"):
            latch.acknowledge_recovery("inspected outputs")
    assert not list(directory.iterdir())
    assert latch.state is SafetyState.UNKNOWN_OUTPUT_STATE

    args = ["safe-shutdown", "--resource", resource, "--acknowledge-offline-note", "inspected"]
    with monkeypatch.context() as mp:
        if sync_error is None:
            directory.rmdir()
        else:
            real_fsync = os.fsync
            root_stat = directory.stat()

            def replace_directory_sync(fd):
                handle_stat = os.fstat(fd)
                if (handle_stat.st_dev, handle_stat.st_ino) == (root_stat.st_dev, root_stat.st_ino):
                    raise OSError(sync_error, os.strerror(sync_error))
                real_fsync(fd)

            mp.setattr(os, "fsync", replace_directory_sync)
        # Each invocation constructs its own SafetyLatch with no pending state.
        assert cli_main(args) == 2
    failed = capsys.readouterr()
    assert not failed.out
    assert "Offline recovery durability unconfirmed" in failed.err

    directory.mkdir(exist_ok=True)
    assert cli_main(args) == 0
    recovered = json.loads(capsys.readouterr().out)
    assert recovered["recovered_offline"] is True
    assert recovered["latch_state"] == "SAFE"


def test_offline_retry_after_partial_marker_cleanup(tmp_path, monkeypatch):
    # Both metadata files describe the same identity. The first clear can remove
    # the canonical name and then fail on the other name before any flush.
    resource = "GPIB0::17::INSTR"
    latch = SafetyLatch(resource, state_dir=tmp_path)
    latch.record_shutdown(ShutdownReport(False, "prior fault"))
    marker = latch._latch_file
    assert marker is not None
    second = tmp_path / "other-spelling.json"
    second.write_bytes(marker.read_bytes())
    unlink = Path.unlink

    def fail_second(path, *args, **kwargs):
        if path == second:
            raise PermissionError(errno.EACCES, "cannot unlink second marker")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "unlink", fail_second)
        with pytest.raises(SafetyLatchError, match="second marker"):
            latch.acknowledge_recovery("inspection")
    assert not marker.exists() and second.exists()
    assert latch.state is SafetyState.UNKNOWN_OUTPUT_STATE

    def fail_sync(directory):
        assert directory == tmp_path
        raise OSError(errno.EIO, "cannot sync markers")

    with monkeypatch.context() as mp:
        mp.setattr(safety, "_fsync_directory", fail_sync)
        with pytest.raises(SafetyLatchError, match="cannot sync markers"):
            latch.acknowledge_recovery("inspection")
        assert not second.exists()
        assert latch.state is SafetyState.UNKNOWN_OUTPUT_STATE
        # No prior in-memory attempted-unlink list is needed for a fresh retry.
        fresh = SafetyLatch(resource, state_dir=tmp_path)
        with pytest.raises(SafetyLatchError, match="cannot sync markers"):
            fresh.acknowledge_recovery("inspection")
        assert fresh.state is SafetyState.UNKNOWN_OUTPUT_STATE
    fresh.acknowledge_recovery("inspection")
    assert fresh.state is SafetyState.SAFE


def test_provisional_clear_retries_flush_after_unlink(tmp_path, monkeypatch):
    latch = SafetyLatch("MOCK::provisional", state_dir=tmp_path)
    latch.mark_energized()  # Only creates a provisional on-disk marker.
    marker = latch._latch_file
    assert marker is not None and marker.is_file()
    calls = []

    def fail_sync(directory):
        calls.append(directory)
        raise OSError(errno.EIO, "not flushed")

    with monkeypatch.context() as mp:
        mp.setattr(safety, "_fsync_directory", fail_sync)
        for _ in range(2):
            with pytest.raises(SafetyLatchError, match="not flushed"):
                latch.clear_provisional_marker()
            assert not marker.exists()
            assert latch.state is not SafetyState.SAFE
    assert calls == [tmp_path, tmp_path]
    latch.clear_provisional_marker()
    assert latch.state is SafetyState.SAFE


def test_cli_shutdown_report_takes_precedence_over_exception_shape():
    outer = RuntimeError("setup failed")
    nested = SafetyLatchError("cleanup error")
    outer.shutdown_error = nested
    assert "may still be energized" in _format_unconfirmed_shutdown_warning(outer)

    report = ShutdownReport(
        False, "verified OFF", disconnect_verified=True, latch_error="failed directory sync"
    )
    nested.shutdown_report = report
    for exc in (nested, outer):
        warning = _format_unconfirmed_shutdown_warning(exc)
        assert "electrical disconnect WAS verified" in warning
        assert "UNKNOWN_OUTPUT_STATE" in warning
        assert "failed directory sync" in warning
        assert "may still be energized" not in warning

    outer.shutdown_report = ShutdownReport(
        False, "transition", disconnect_verified=True, transition_errors=("transition failed",)
    )
    warning = _format_unconfirmed_shutdown_warning(outer)
    assert "transition failed" in warning
    assert "storage" not in warning
    outer.shutdown_report = ShutdownReport(True, "final retry", disconnect_verified=True)
    assert _format_unconfirmed_shutdown_warning(outer) is None
