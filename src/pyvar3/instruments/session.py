"""Exclusive VISA session ownership, bounded timeouts, and safe close (Issue #5)."""

from __future__ import annotations

import errno
import hashlib
import logging
import math
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import pyvisa

from pyvar3.exceptions import (
    CommunicationLostError,
    DeviceNotConnectedError,
    InstrumentTimeoutError,
    ResourceBusyError,
    TransportError,
)
from pyvar3.instruments.safety import default_state_root
from pyvar3.sim.flex_emulator import create_sim_transport
from pyvar3.sim.transport import VisaTransport

if os.name == "nt":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)


def default_lock_dir() -> Path:
    """Return directory for cross-process advisory VISA resource lock files."""
    return default_state_root() / "resource_locks"


class CrossProcessResourceLock:
    """OS-level non-blocking exclusive lock preventing concurrent process access.

    Lock files are intentionally kept on disk after release to avoid POSIX inode
    races on ``flock()``. The OS releases the lock automatically on process exit/crash.
    """

    def __init__(self, resource: str, *, lock_dir: str | Path | None = None) -> None:
        self.resource = resource.strip()
        self.normalized_resource = normalize_resource_name(self.resource)
        root = Path(lock_dir) if lock_dir is not None else default_lock_dir()
        digest = hashlib.sha256(self.normalized_resource.encode("utf-8")).hexdigest()[:24]
        self.lock_path = root / f"{digest}.lock"
        self._fd: int | None = None

    def acquire(self) -> None:
        if self._fd is not None:
            raise ResourceBusyError(
                f"Process lock for {self.resource!r} is already held by this handle"
            )
        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        except OSError as exc:
            raise TransportError(
                f"Failed opening resource lock file {self.lock_path}: {exc}"
            ) from exc

        try:
            if os.name == "nt":
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
                except OSError as exc:
                    raise ResourceBusyError(
                        f"VISA resource {self.resource!r} is exclusively locked by another process"
                    ) from exc
            else:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                        raise ResourceBusyError(
                            f"VISA resource {self.resource!r} is exclusively locked "
                            "by another process"
                        ) from exc
                    raise TransportError(
                        f"Failed acquiring resource lock for {self.resource!r}: {exc}"
                    ) from exc
            self._fd = fd
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    def release(self) -> None:
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            if os.name == "nt":
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
                except OSError:
                    pass
            else:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> CrossProcessResourceLock:
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


@contextmanager
def exclusive_resource_guard(
    resource: str, *, lock_dir: str | Path | None = None
) -> Iterator[None]:
    """Acquire both in-process and cross-process exclusive ownership for ``resource``."""
    norm = normalize_resource_name(resource)
    with VisaSessionOwner._registry_lock:
        if norm in VisaSessionOwner._active_resources:
            raise ResourceBusyError(
                f"VISA resource {resource!r} is already owned by an active session"
            )
        VisaSessionOwner._active_resources.add(norm)
    proc_lock = CrossProcessResourceLock(resource, lock_dir=lock_dir)
    try:
        proc_lock.acquire()
        yield
    finally:
        try:
            proc_lock.release()
        finally:
            with VisaSessionOwner._registry_lock:
                VisaSessionOwner._active_resources.discard(norm)


def normalize_resource_name(resource: str) -> str:
    stripped = resource.strip()
    if not stripped:
        raise ValueError("VISA resource string must be non-empty")
    return stripped.upper() if not stripped.lower().startswith("sim://") else stripped.lower()


@dataclass(frozen=True)
class TimeoutPolicy:
    """Finite operation-specific deadlines (in seconds). Infinite waits are prohibited."""

    connect_s: float = 5.0
    command_s: float = 5.0
    poll_interval_s: float = 0.025
    sweep_s: float = 120.0
    abort_s: float = 3.0
    shutdown_s: float = 5.0

    def __post_init__(self) -> None:
        for field_name in (
            "connect_s",
            "command_s",
            "poll_interval_s",
            "sweep_s",
            "abort_s",
            "shutdown_s",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"{field_name} must be finite numeric, got {val!r}")
            if val <= 0.0:
                raise ValueError(f"{field_name} must be > 0, got {val!r}")


class PyVisaTransport:
    """Real PyVISA transport wrapper enforcing finite timeouts and safe termination."""

    def __init__(self, device: pyvisa.resources.MessageBasedResource, timeout_ms: float) -> None:
        self._device = device
        self.timeout_ms = timeout_ms
        self._device.read_termination = "\n"
        self._device.write_termination = "\n"

    @property
    def timeout_ms(self) -> float:
        val = self._device.timeout
        return float(val) if val is not None else 5000.0

    @timeout_ms.setter
    def timeout_ms(self, value: float) -> None:
        if value is None or not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"VISA timeout must be finite > 0 ms, got {value!r}")
        self._device.timeout = float(value)

    def _map_visa_error(self, exc: pyvisa.VisaIOError, action: str) -> TransportError:
        err_code = getattr(exc, "error_code", None)
        if err_code == pyvisa.constants.VI_ERROR_RSRC_LOCKED:
            return ResourceBusyError(f"VISA resource locked during {action}: {exc}")
        if err_code == pyvisa.constants.VI_ERROR_TMO:
            return InstrumentTimeoutError(f"VISA timeout during {action}: {exc}")
        if err_code in (
            pyvisa.constants.VI_ERROR_CONN_LOST,
            pyvisa.constants.VI_ERROR_NLISTENERS,
            pyvisa.constants.VI_ERROR_IO,
        ):
            return CommunicationLostError(f"VISA connection lost during {action}: {exc}")
        return TransportError(f"VISA error during {action}: {exc}")

    def write(self, command: str) -> None:
        try:
            self._device.write(command)
        except pyvisa.VisaIOError as exc:
            raise self._map_visa_error(exc, f"write({command!r})") from exc

    def read(self) -> str:
        try:
            return str(self._device.read())
        except pyvisa.VisaIOError as exc:
            raise self._map_visa_error(exc, "read()") from exc

    def query(self, command: str) -> str:
        try:
            return str(self._device.query(command))
        except pyvisa.VisaIOError as exc:
            raise self._map_visa_error(exc, f"query({command!r})") from exc

    def read_stb(self) -> int:
        try:
            return int(self._device.read_stb())
        except pyvisa.VisaIOError as exc:
            raise self._map_visa_error(exc, "read_stb()") from exc

    def clear(self) -> None:
        try:
            self._device.clear()
        except pyvisa.VisaIOError as exc:
            raise self._map_visa_error(exc, "clear()") from exc

    def close(self) -> None:
        self._device.close()


class VisaSessionOwner:
    """Exclusive owner of one VISA resource handle and optional ResourceManager."""

    _registry_lock = threading.Lock()
    _active_resources: set[str] = set()

    def __init__(
        self,
        resource: str,
        *,
        timeouts: TimeoutPolicy | None = None,
        transport_factory: Callable[[str, TimeoutPolicy], VisaTransport] | None = None,
        resource_manager: pyvisa.ResourceManager | None = None,
        lock_dir: str | Path | None = None,
    ) -> None:
        self.resource = resource.strip()
        self.normalized_resource = normalize_resource_name(self.resource)
        self.timeouts = timeouts or TimeoutPolicy()
        self._transport_factory = transport_factory
        self._external_rm = resource_manager
        self._lock_dir = lock_dir
        self._owned_rm: pyvisa.ResourceManager | None = None
        self._transport: VisaTransport | None = None
        self._lock_held: bool = False
        self._process_lock: CrossProcessResourceLock | None = None

    @property
    def is_open(self) -> bool:
        return self._transport is not None

    @property
    def transport(self) -> VisaTransport:
        if self._transport is None:
            raise DeviceNotConnectedError(
                f"Instrument session for {self.resource!r} is not open"
            )
        return self._transport

    def open(self) -> VisaTransport:
        if self._transport is not None:
            raise ResourceBusyError(f"Session for {self.resource!r} is already open")

        with self._registry_lock:
            if self.normalized_resource in self._active_resources:
                raise ResourceBusyError(
                    f"VISA resource {self.resource!r} is already owned by an active session"
                )
            self._active_resources.add(self.normalized_resource)
            self._lock_held = True

        try:
            proc_lock = CrossProcessResourceLock(self.resource, lock_dir=self._lock_dir)
            proc_lock.acquire()
            self._process_lock = proc_lock

            if self._transport_factory is not None:
                transport = self._transport_factory(self.resource, self.timeouts)
                transport.timeout_ms = self.timeouts.command_s * 1000.0
                self._transport = transport
                return transport

            if self.normalized_resource.startswith("sim://"):
                transport = create_sim_transport(self.normalized_resource)
                transport.timeout_ms = self.timeouts.command_s * 1000.0
                self._transport = transport
                return transport

            rm = self._external_rm
            if rm is None:
                rm = pyvisa.ResourceManager()
                self._owned_rm = rm

            open_timeout_ms = int(self.timeouts.connect_s * 1000)
            try:
                raw_res = rm.open_resource(
                    self.resource,
                    access_mode=pyvisa.constants.AccessModes.exclusive_lock,
                    open_timeout=open_timeout_ms,
                )
            except pyvisa.VisaIOError as exc:
                err_code = getattr(exc, "error_code", None)
                if err_code == pyvisa.constants.VI_ERROR_RSRC_LOCKED:
                    raise ResourceBusyError(
                        f"VISA resource {self.resource!r} is exclusively locked "
                        f"by another session: {exc}"
                    ) from exc
                if err_code in (
                    pyvisa.constants.VI_ERROR_NSUP_OPER,
                    pyvisa.constants.VI_ERROR_INV_ACC_MODE,
                ):
                    logger.warning(
                        "VISA backend for %s rejected AccessModes.exclusive_lock (%s); "
                        "relying on OS resource lock",
                        self.resource,
                        exc,
                    )
                    try:
                        raw_res = rm.open_resource(self.resource, open_timeout=open_timeout_ms)
                    except pyvisa.VisaIOError as exc2:
                        err2 = getattr(exc2, "error_code", None)
                        if err2 == pyvisa.constants.VI_ERROR_RSRC_LOCKED:
                            raise ResourceBusyError(
                                f"VISA resource {self.resource!r} is locked by another session: "
                                f"{exc2}"
                            ) from exc2
                        raise TransportError(
                            f"VISA error opening {self.resource!r}: {exc2}"
                        ) from exc2
                else:
                    raise TransportError(f"VISA error opening {self.resource!r}: {exc}") from exc

            if not isinstance(raw_res, pyvisa.resources.MessageBasedResource):
                raw_res.close()
                raise TransportError(f"Resource {self.resource!r} is not message-based")
            self._transport = PyVisaTransport(raw_res, timeout_ms=self.timeouts.command_s * 1000.0)
            return self._transport
        except Exception:
            self.close()
            raise

    def set_deadline_s(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds <= 0.0:
            raise ValueError(f"Deadline must be finite > 0 s, got {seconds!r}")
        self.transport.timeout_ms = seconds * 1000.0

    def close(self) -> list[str]:
        """Close transport and owned ResourceManager, always releasing resource ownership locks."""
        errors: list[str] = []
        transport = self._transport
        self._transport = None

        if transport is not None:
            try:
                transport.close()
            except Exception as exc:
                errors.append(f"transport close error: {exc}")
                logger.exception("Error closing transport for %s", self.resource)

        owned_rm = self._owned_rm
        self._owned_rm = None
        if owned_rm is not None:
            try:
                owned_rm.close()
            except Exception as exc:
                errors.append(f"ResourceManager close error: {exc}")
                logger.exception("Error closing ResourceManager for %s", self.resource)

        proc_lock = self._process_lock
        self._process_lock = None
        if proc_lock is not None:
            try:
                proc_lock.release()
            except Exception as exc:
                errors.append(f"Process lock release error: {exc}")
                logger.exception("Error releasing process lock for %s", self.resource)

        if self._lock_held:
            with self._registry_lock:
                self._active_resources.discard(self.normalized_resource)
            self._lock_held = False

        return errors

    def __enter__(self) -> VisaSessionOwner:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        errors = self.close()
        if errors and exc_type is None:
            raise TransportError("; ".join(errors))
