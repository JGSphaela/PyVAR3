"""Exclusive VISA session ownership, bounded timeouts, and safe close (Issue #5)."""

from __future__ import annotations

import atexit
import errno
import logging
import math
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import pyvisa

from pyvar3.exceptions import (
    CommunicationLostError,
    DeviceNotConnectedError,
    IncompleteVisaWriteError,
    InstrumentTimeoutError,
    ResourceBusyError,
    TransportError,
)
from pyvar3.instruments.resource_id import (
    canonicalize_resource_name,
    close_shared_resource_manager,
    get_shared_resource_manager,
    raw_legacy_resource_key,
    resolve_visa_identity,
    resource_digest,
)
from pyvar3.instruments.safety import (
    _defer_sigint_during_shutdown,
    _mkdir_durable,
    attach_exception_note,
    default_state_root,
)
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
        digest = resource_digest(self.normalized_resource)
        self.lock_path = root / f"{digest}.lock"
        self._fd: int | None = None

    def acquire(self) -> None:
        if self._fd is not None:
            raise ResourceBusyError(
                f"Process lock for {self.resource!r} is already held by this handle"
            )
        try:
            _mkdir_durable(self.lock_path.parent, exist_ok=True)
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


def _lock_keys_for_identity(canonical: str, aliases: frozenset[str]) -> list[str]:
    return sorted(
        {canonical} | {a for a in aliases if canonicalize_resource_name(a) != canonical}
    )


@contextmanager
def exclusive_resource_guard(
    resource: str,
    *,
    lock_dir: str | Path | None = None,
    resource_manager: pyvisa.ResourceManager | None = None,
    allow_open_rm: bool = False,
) -> Iterator[tuple[str, frozenset[str]]]:
    """Acquire both in-process and cross-process exclusive ownership for ``resource``."""
    canon, aliases = resolve_visa_identity(
        resource,
        resource_manager=resource_manager,
        allow_open_rm=allow_open_rm,
    )
    lock_keys = _lock_keys_for_identity(canon, aliases)
    acquired_keys: list[str] = []
    proc_locks: list[CrossProcessResourceLock] = []
    try:
        for key in lock_keys:
            with VisaSessionOwner._registry_lock:
                if key in VisaSessionOwner._active_resources:
                    raise ResourceBusyError(
                        f"VISA resource {resource!r} ({key}) is already owned by an active session"
                    )
                VisaSessionOwner._active_resources.add(key)
                acquired_keys.append(key)
            plock = CrossProcessResourceLock(key, lock_dir=lock_dir)
            plock.acquire()
            proc_locks.append(plock)
        yield (canon, aliases)
    finally:
        for plock in reversed(proc_locks):
            try:
                plock.release()
            except Exception:
                pass
        with VisaSessionOwner._registry_lock:
            for key in acquired_keys:
                VisaSessionOwner._active_resources.discard(key)


def normalize_resource_name(resource: str) -> str:
    return canonicalize_resource_name(resource)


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

    is_simulated: bool = False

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
        raw_term = getattr(self._device, "write_termination", "\n")
        if raw_term is None:
            term = ""
        elif isinstance(raw_term, str):
            term = raw_term
        else:
            raise TransportError(
                f"Invalid VISA write_termination type for write({command!r}): "
                f"{type(raw_term).__name__}"
            )
        raw_enc = getattr(self._device, "encoding", None)
        encoding = raw_enc if isinstance(raw_enc, str) and raw_enc.strip() else "ascii"
        try:
            expected_bytes = len((command + term).encode(encoding))
        except (LookupError, UnicodeEncodeError) as exc:
            raise TransportError(f"Failed encoding VISA command {command!r}: {exc}") from exc
        try:
            written = self._device.write(command)
        except pyvisa.VisaIOError as exc:
            raise self._map_visa_error(exc, f"write({command!r})") from exc
        if (
            isinstance(written, bool)
            or not isinstance(written, int)
            or written != expected_bytes
        ):
            raise IncompleteVisaWriteError(
                f"Incomplete VISA write({command!r}): wrote {written!r} of "
                f"{expected_bytes} byte(s)"
            )

    def read(self) -> str:
        try:
            return str(self._device.read())
        except pyvisa.VisaIOError as exc:
            raise self._map_visa_error(exc, "read()") from exc

    def read_raw(self) -> bytes:
        try:
            return bytes(self._device.read_raw())
        except pyvisa.VisaIOError as exc:
            raise self._map_visa_error(exc, "read_raw()") from exc

    def read_bytes(self, count: int, *, break_on_termchar: bool = False) -> bytes:
        if count <= 0:
            raise ValueError(f"count must be > 0, got {count}")
        try:
            return bytes(self._device.read_bytes(count, break_on_termchar=break_on_termchar))
        except pyvisa.VisaIOError as exc:
            raise self._map_visa_error(exc, f"read_bytes({count})") from exc

    def query(self, command: str) -> str:
        self.write(command)
        query_delay = getattr(self._device, "query_delay", 0.0)
        if (
            not isinstance(query_delay, bool)
            and isinstance(query_delay, (int, float))
            and math.isfinite(float(query_delay))
            and float(query_delay) > 0.0
        ):
            time.sleep(float(query_delay))
        return self.read()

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


class _GuardedTransportProxy:
    """Session-bound VisaTransport view enforcing active run ownership and external-I/O tracking."""

    def __init__(
        self,
        session: VisaSessionOwner,
        raw: VisaTransport,
        generation: int,
    ) -> None:
        self._session = session
        self._raw = raw
        self._generation = generation

    def _ensure_live_and_owned(self, op_name: str) -> VisaTransport:
        self._session._check_owner(f"transport.{op_name}")
        with self._session._op_lock:
            if (
                self._session._transport is not self._raw
                or self._session._generation != self._generation
            ):
                raise DeviceNotConnectedError(
                    f"Instrument session for {self._session.resource!r} is no longer active "
                    "on this transport handle"
                )
        return self._raw

    @property
    def timeout_ms(self) -> float:
        raw = self._ensure_live_and_owned("timeout_ms")
        return raw.timeout_ms

    @timeout_ms.setter
    def timeout_ms(self, value: float) -> None:
        raw = self._ensure_live_and_owned("timeout_ms")
        raw.timeout_ms = value

    def write(self, command: str) -> None:
        raw = self._ensure_live_and_owned("write")
        self._session._notify_external_io("write", is_mutating=True)
        raw.write(command)

    def read(self) -> str:
        raw = self._ensure_live_and_owned("read")
        self._session._notify_external_io("read", is_mutating=False)
        return raw.read()

    def read_bytes(self, count: int, *, break_on_termchar: bool = False) -> bytes:
        raw = self._ensure_live_and_owned("read_bytes")
        self._session._notify_external_io("read_bytes", is_mutating=False)
        return raw.read_bytes(count, break_on_termchar=break_on_termchar)

    def query(self, command: str) -> str:
        raw = self._ensure_live_and_owned("query")
        self._session._notify_external_io("query", is_mutating=True)
        return raw.query(command)

    def read_stb(self) -> int:
        raw = self._ensure_live_and_owned("read_stb")
        self._session._notify_external_io("read_stb", is_mutating=False)
        return raw.read_stb()

    def clear(self) -> None:
        raw = self._ensure_live_and_owned("clear")
        self._session._notify_external_io("clear", is_mutating=True)
        raw.clear()

    def close(self) -> list[str]:
        self._ensure_live_and_owned("close")
        self._session._notify_external_io("close", is_mutating=True)
        return self._session.close(expected_generation=self._generation)

    def __getattr__(self, name: str) -> Any:
        if name == "read_raw" and hasattr(self._raw, "read_raw"):
            def _guarded_read_raw() -> bytes:
                raw = self._ensure_live_and_owned("read_raw")
                self._session._notify_external_io("read_raw", is_mutating=False)
                return raw.read_raw()  # type: ignore[attr-defined]

            return _guarded_read_raw
        return getattr(self._raw, name)


class VisaSessionOwner:
    """Exclusive owner of one VISA resource handle and its process/in-process locks.

    Shared and external PyVISA ``ResourceManager`` instances live longer than an individual
    instrument handle and are never closed by ``close()``.
    """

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
        sim_asu_slots: frozenset[int] = frozenset(),
        on_before_close: Callable[[int | None], list[str]] | None = None,
        on_check_owner: Callable[[str], None] | None = None,
        on_external_io: Callable[[str, bool], None] | None = None,
        on_after_open: Callable[[], None] | None = None,
        on_configure_device: Callable[[Any], None] | None = None,
    ) -> None:
        self.resource = resource.strip()
        self.normalized_resource = normalize_resource_name(self.resource)
        raw_key = raw_legacy_resource_key(self.resource)
        self.aliases: frozenset[str] = (
            frozenset({raw_key}) if raw_key != self.normalized_resource else frozenset()
        )
        self.timeouts = timeouts or TimeoutPolicy()
        self._transport_factory = transport_factory
        self._external_rm = resource_manager
        self._lock_dir = lock_dir
        self._sim_asu_slots: frozenset[int] = frozenset(sim_asu_slots)
        self._on_before_close = on_before_close
        self._on_check_owner = on_check_owner
        self._on_external_io = on_external_io
        self._on_after_open = on_after_open
        self._on_configure_device = on_configure_device
        self._transport: VisaTransport | None = None
        self._generation: int = 0
        self._held_registry_keys: list[str] = []
        self._process_locks: list[CrossProcessResourceLock] = []
        self._op_lock = threading.RLock()

    def _check_owner(self, op_name: str) -> None:
        if self._on_check_owner is not None:
            self._on_check_owner(op_name)

    def _notify_external_io(self, op_name: str, *, is_mutating: bool) -> None:
        if self._on_external_io is not None:
            self._on_external_io(op_name, is_mutating)

    def _raw_transport(self) -> VisaTransport:
        self._check_owner("transport")
        if self._transport is None:
            raise DeviceNotConnectedError(
                f"Instrument session for {self.resource!r} is not open"
            )
        return self._transport

    @property
    def session_generation(self) -> int:
        with self._op_lock:
            return self._generation

    @property
    def is_open(self) -> bool:
        return self._transport is not None

    @property
    def transport(self) -> VisaTransport:
        self._check_owner("transport")
        if self._transport is None:
            raise DeviceNotConnectedError(
                f"Instrument session for {self.resource!r} is not open"
            )
        return _GuardedTransportProxy(self, self._transport, self._generation)  # type: ignore[return-value]

    def _acquire_key_locks(self, key: str) -> None:
        if key in self._held_registry_keys:
            return
        with self._registry_lock:
            if key in self._active_resources:
                raise ResourceBusyError(
                    f"VISA resource {self.resource!r} ({key}) is already owned "
                    "by an active session"
                )
            self._active_resources.add(key)
            self._held_registry_keys.append(key)
        proc_lock = CrossProcessResourceLock(key, lock_dir=self._lock_dir)
        proc_lock.acquire()
        self._process_locks.append(proc_lock)

    def _refresh_identity(self, rm: pyvisa.ResourceManager | None) -> None:
        canon, extra_aliases = resolve_visa_identity(
            self.resource,
            resource_manager=rm,
            allow_open_rm=False,
        )
        merged = set(self.aliases) | set(extra_aliases)
        if canon != self.normalized_resource:
            merged.add(self.normalized_resource)
            self.normalized_resource = canon
        merged.discard(self.normalized_resource)
        self.aliases = frozenset(merged)

    def open(self, *, sim_asu_slots: frozenset[int] | None = None) -> VisaTransport:
        self._check_owner("open")
        with self._op_lock:
            if self._transport is not None:
                raise ResourceBusyError(f"Session for {self.resource!r} is already open")

            def _finish_open(transport: VisaTransport) -> VisaTransport:
                self._transport = transport
                self._generation += 1
                if self._on_after_open is not None:
                    self._on_after_open()
                return _GuardedTransportProxy(  # type: ignore[return-value]
                    self, transport, self._generation
                )

            try:
                rm = self._external_rm
                if (
                    rm is None
                    and self._transport_factory is None
                    and not self.normalized_resource.startswith("sim://")
                ):
                    rm = get_shared_resource_manager()

                if rm is not None:
                    self._refresh_identity(rm)

                for key in _lock_keys_for_identity(self.normalized_resource, self.aliases):
                    self._acquire_key_locks(key)

                if self._transport_factory is not None:
                    transport = self._transport_factory(self.resource, self.timeouts)
                    try:
                        transport.timeout_ms = self.timeouts.command_s * 1000.0
                    except BaseException:
                        try:
                            transport.close()
                        except Exception:
                            logger.exception("Error closing transport for %s", self.resource)
                        raise
                    return _finish_open(transport)

                if self.normalized_resource.startswith("sim://"):
                    eff_asu = (
                        self._sim_asu_slots
                        if sim_asu_slots is None
                        else frozenset(sim_asu_slots)
                    )
                    transport = create_sim_transport(
                        self.normalized_resource, asu_slots=eff_asu
                    )
                    try:
                        transport.timeout_ms = self.timeouts.command_s * 1000.0
                    except BaseException:
                        try:
                            transport.close()
                        except Exception:
                            logger.exception("Error closing transport for %s", self.resource)
                        raise
                    return _finish_open(transport)

                if rm is None:
                    rm = get_shared_resource_manager()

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
                            raw_res = rm.open_resource(
                                self.resource, open_timeout=open_timeout_ms
                            )
                        except pyvisa.VisaIOError as exc2:
                            err2 = getattr(exc2, "error_code", None)
                            if err2 == pyvisa.constants.VI_ERROR_RSRC_LOCKED:
                                raise ResourceBusyError(
                                    f"VISA resource {self.resource!r} is locked by another "
                                    f"session: {exc2}"
                                ) from exc2
                            raise TransportError(
                                f"VISA error opening {self.resource!r}: {exc2}"
                            ) from exc2
                    else:
                        raise TransportError(
                            f"VISA error opening {self.resource!r}: {exc}"
                        ) from exc

                try:
                    if not isinstance(raw_res, pyvisa.resources.MessageBasedResource):
                        raise TransportError(f"Resource {self.resource!r} is not message-based")

                    # Lock resolved canonical resource post-open if resource_info() missed it.
                    post_rname = getattr(raw_res, "resource_name", None)
                    if isinstance(post_rname, str) and post_rname.strip():
                        resolved_post = canonicalize_resource_name(post_rname)
                        if resolved_post != self.normalized_resource:
                            self._acquire_key_locks(resolved_post)
                            new_aliases = set(self.aliases) | {self.normalized_resource}
                            new_aliases.discard(resolved_post)
                            self.normalized_resource = resolved_post
                            self.aliases = frozenset(new_aliases)

                    transport_pyvisa = PyVisaTransport(
                        raw_res, timeout_ms=self.timeouts.command_s * 1000.0
                    )
                    if self._on_configure_device is not None:
                        self._on_configure_device(raw_res)
                except BaseException:
                    if self._transport is None:
                        try:
                            raw_res.close()
                        except Exception:
                            logger.exception(
                                "Error closing raw VISA resource for %s", self.resource
                            )
                    raise
                return _finish_open(transport_pyvisa)
            except BaseException as exc:
                try:
                    with _defer_sigint_during_shutdown() as close_sigint:
                        close_errs = self.close()
                    if close_errs:
                        attach_exception_note(
                            exc,
                            "VISA session release failed while unwinding open(): "
                            + "; ".join(close_errs),
                        )
                    if close_sigint.received and not isinstance(exc, KeyboardInterrupt):
                        attach_exception_note(
                            exc,
                            "SIGINT received while unwinding open() session cleanup",
                        )
                except BaseException as close_exc:
                    attach_exception_note(
                        exc,
                        f"Session cleanup raised while unwinding open(): {close_exc}",
                    )
                raise

    def set_deadline_s(self, seconds: float) -> None:
        self._check_owner("set_deadline_s")
        if not math.isfinite(seconds) or seconds <= 0.0:
            raise ValueError(f"Deadline must be finite > 0 s, got {seconds!r}")
        self._raw_transport().timeout_ms = seconds * 1000.0

    def close(self, *, expected_generation: int | None = None) -> list[str]:
        """Close per-resource transport handle and always release ownership locks."""
        self._check_owner("close")
        with self._op_lock:
            if expected_generation is not None and self._generation != expected_generation:
                return []
            errors: list[str] = []
            if self._on_before_close is not None:
                try:
                    errors.extend(self._on_before_close(expected_generation))
                except ResourceBusyError:
                    raise
                except Exception as exc:
                    errors.append(f"session before-close error: {exc}")
            transport = self._transport
            self._transport = None

            if transport is not None:
                try:
                    transport.close()
                except Exception as exc:
                    errors.append(f"transport close error: {exc}")
                    logger.exception("Error closing transport for %s", self.resource)

            process_locks = list(self._process_locks)
            self._process_locks.clear()
            for proc_lock in reversed(process_locks):
                try:
                    proc_lock.release()
                except Exception as exc:
                    errors.append(f"Process lock release error: {exc}")
                    logger.exception("Error releasing process lock for %s", self.resource)

            held_keys = list(self._held_registry_keys)
            self._held_registry_keys.clear()
            if held_keys:
                with self._registry_lock:
                    for key in held_keys:
                        self._active_resources.discard(key)

            return errors

    def __enter__(self) -> VisaSessionOwner:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        errors = self.close()
        if errors:
            close_tuple = tuple(errors)
            if exc_type is None:
                err = TransportError("; ".join(close_tuple))
                try:
                    setattr(err, "close_errors", close_tuple)
                except Exception:
                    pass
                raise err
            if exc_val is not None:
                from pyvar3.instruments.safety import attach_exception_note

                attach_exception_note(
                    exc_val,
                    f"VISA session release failed: {'; '.join(close_tuple)}",
                )
                try:
                    setattr(exc_val, "close_errors", close_tuple)
                except Exception:
                    pass


def _atexit_close_shared_rm() -> None:
    with VisaSessionOwner._registry_lock:
        if VisaSessionOwner._active_resources:
            return
    close_shared_resource_manager(only_real_pyvisa=True)


atexit.register(_atexit_close_shared_rm)
