"""Safety latch, shutdown reporting, and acquisition cancellation primitives (Issue #5)."""

from __future__ import annotations

import contextvars
import errno
import json
import logging
import math
import os
import queue
import signal
import socket
import stat
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

from pyvar3.exceptions import SafetyLatchError
from pyvar3.instruments.resource_id import (
    canonicalize_resource_name,
    is_concrete_visa_resource,
    is_sim_resource,
    raw_legacy_resource_key,
    resource_digest,
)

logger = logging.getLogger(__name__)


class CancelMode(str, Enum):
    """Distinct cancellation modes separating curve boundary stop vs active abort."""

    NONE = "NONE"
    STOP_AFTER_CURVE = "STOP_AFTER_CURVE"
    ACTIVE_ABORT = "ACTIVE_ABORT"


class SafetyState(str, Enum):
    """Tracked electrical output safety state for an instrument resource."""

    SAFE = "SAFE"
    ENERGIZED = "ENERGIZED"
    UNKNOWN_OUTPUT_STATE = "UNKNOWN_OUTPUT_STATE"


class CancellationToken:
    """Thread-safe cancellation coordinator shared between runner and backend."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._mode = CancelMode.NONE
        self._reason: str | None = None
        self._listeners: list[Callable[[], None]] = []
        self._internal_wake_events: list[tuple[threading.Event, bool]] = []
        self._child_tokens: list[CancellationToken] = []
        self._parent_token: CancellationToken | None = None

    @property
    def mode(self) -> CancelMode:
        with self._lock:
            return self._mode

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    @property
    def is_cancelled(self) -> bool:
        return self.mode != CancelMode.NONE

    @property
    def is_active_abort(self) -> bool:
        return self.mode == CancelMode.ACTIVE_ABORT

    def _register_wake_event(
        self,
        event: threading.Event,
        *,
        active_abort_only: bool = False,
    ) -> Callable[[], None]:
        """Register an internal Event signaled ahead of any user listeners."""
        with self._lock:
            entry = (event, active_abort_only)
            self._internal_wake_events.append(entry)
            already = (
                self._mode == CancelMode.ACTIVE_ABORT
                if active_abort_only
                else self._mode != CancelMode.NONE
            )
        if already:
            event.set()

        def _unregister() -> None:
            with self._lock:
                try:
                    self._internal_wake_events.remove(entry)
                except ValueError:
                    pass

        return _unregister

    def _link_child_token(self, child: CancellationToken) -> Callable[[], None]:
        """Propagate parent cancellation transitions into a run-local child token."""
        cur_mode = CancelMode.NONE
        cur_reason: str | None = None
        with self._lock:
            self._child_tokens.append(child)
            child._parent_token = self
            cur_mode = self._mode
            cur_reason = self._reason
        if cur_mode == CancelMode.ACTIVE_ABORT:
            child._transition_active_abort(cur_reason or "Parent token active abort")
        elif cur_mode == CancelMode.STOP_AFTER_CURVE:
            child._transition_stop_after_curve(cur_reason or "Parent token stop after curve")

        def _unlink() -> None:
            with self._lock:
                try:
                    self._child_tokens.remove(child)
                except ValueError:
                    pass
                if child._parent_token is self:
                    child._parent_token = None

        return _unlink

    def add_listener(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register a listener invoked outside internal locks on cancellation transitions."""
        with self._lock:
            self._listeners.append(callback)
            already_cancelled = self._mode != CancelMode.NONE
        if already_cancelled:
            try:
                callback()
            except Exception:
                logger.exception("CancellationToken listener failed")

        def _unsubscribe() -> None:
            with self._lock:
                try:
                    self._listeners.remove(callback)
                except ValueError:
                    pass

        return _unsubscribe

    @staticmethod
    def _invoke_listeners(listeners: tuple[Callable[[], None], ...]) -> None:
        for listener in listeners:
            try:
                listener()
            except Exception:
                logger.exception("CancellationToken listener failed")

    def _transition_stop_after_curve(
        self, reason: str = "Operator requested stop after curve"
    ) -> tuple[bool, tuple[Callable[[], None], ...]]:
        internal_events: tuple[threading.Event, ...] = ()
        listeners: tuple[Callable[[], None], ...] = ()
        children: tuple[CancellationToken, ...] = ()
        changed = False
        with self._lock:
            if self._mode == CancelMode.NONE:
                self._mode = CancelMode.STOP_AFTER_CURVE
                self._reason = reason
                self._event.set()
                internal_events = tuple(
                    ev for ev, abort_only in self._internal_wake_events if not abort_only
                )
                listeners = tuple(self._listeners)
                children = tuple(self._child_tokens)
                changed = True
        for ev in internal_events:
            ev.set()
        for child in children:
            child._transition_stop_after_curve(reason)
        return changed, listeners

    def _transition_active_abort(
        self, reason: str = "Operator requested active abort"
    ) -> tuple[bool, tuple[Callable[[], None], ...]]:
        with self._lock:
            was_abort = self._mode == CancelMode.ACTIVE_ABORT
            self._mode = CancelMode.ACTIVE_ABORT
            self._reason = reason
            self._event.set()
            internal_events = tuple(ev for ev, _ in self._internal_wake_events)
            listeners = tuple(self._listeners)
            children = tuple(self._child_tokens)
        for ev in internal_events:
            ev.set()
        for child in children:
            child._transition_active_abort(reason)
        return (not was_abort), listeners

    def request_stop_after_curve(self, reason: str = "Operator requested stop after curve") -> None:
        _changed, listeners = self._transition_stop_after_curve(reason)
        self._invoke_listeners(listeners)

    def request_active_abort(self, reason: str = "Operator requested active abort") -> None:
        _changed, listeners = self._transition_active_abort(reason)
        self._invoke_listeners(listeners)

    def wait(self, timeout_s: float) -> bool:
        return self._event.wait(timeout=timeout_s)


@dataclass
class _SigintDeferState:
    """Tracks whether an outer shutdown defer-SIGINT scope captured a signal."""

    active: bool = False
    nested: bool = False
    received: bool = False
    prev_handler: Any = None
    ownership_transferred: bool = False

    @property
    def is_default_handler(self) -> bool:
        """Return True if the deferred handler is Python's default SIGINT handler."""
        return self.prev_handler is signal.default_int_handler

    @property
    def is_native_default(self) -> bool:
        """Return True if the deferred handler is the OS native SIG_DFL action."""
        return self.prev_handler == signal.SIG_DFL

    def poll_received(self) -> bool:
        """Return True if a deferred SIGINT has been captured for this scope."""
        return bool(self.received or (self.active and _SIGINT_DEFER_RECEIVED))

    def replay_deferred(self) -> None:
        """Replay a captured SIGINT after the deferred boundary restores prev_handler."""
        if not self.received or self.nested:
            return
        _replay_sigint_handler(
            self.prev_handler, "SIGINT received during deferred shutdown scope"
        )


def _replay_sigint_handler(handler: Any, default_msg: str) -> None:
    """Invoke a restored SIGINT handler after a deferred scope unwinds."""
    if handler is None or handler == signal.SIG_IGN:
        return
    if handler is signal.default_int_handler:
        raise KeyboardInterrupt(default_msg)
    if handler == signal.SIG_DFL:
        signal.raise_signal(signal.SIGINT)
        return
    if callable(handler):
        frame = sys._getframe() if hasattr(sys, "_getframe") else None
        handler(signal.SIGINT, frame)


_SIGINT_DEFER_DEPTH = 0
_SIGINT_DEFER_RECEIVED = False
_SIGINT_DEFER_PREV_HANDLER: Any = None
_PY_SIGINT_FALLBACK_BYTE = 253
_PY_BEFORE_C_PAIR_WINDOW_S = 2.0


@contextmanager
def _defer_sigint_during_shutdown(
    *,
    on_received_before_restore: Callable[[], None] | None = None,
) -> Iterator[_SigintDeferState]:
    """Defer SIGINT delivery on the main thread during bounded safe shutdown."""
    global _SIGINT_DEFER_DEPTH, _SIGINT_DEFER_RECEIVED, _SIGINT_DEFER_PREV_HANDLER

    state = _SigintDeferState()
    if threading.current_thread() is not threading.main_thread():
        yield state
        return

    if _SIGINT_DEFER_DEPTH > 0:
        _SIGINT_DEFER_DEPTH += 1
        state.active = True
        state.nested = True
        state.prev_handler = _SIGINT_DEFER_PREV_HANDLER
        try:
            yield state
        finally:
            _SIGINT_DEFER_DEPTH = max(0, _SIGINT_DEFER_DEPTH - 1)
        return

    try:
        prev_handler = signal.getsignal(signal.SIGINT)
    except Exception:
        yield state
        return

    if (
        prev_handler is None
        or prev_handler == signal.SIG_IGN
        or getattr(prev_handler, "_pyvar3_sigint_bridge", False)
    ):
        yield state
        return
    if prev_handler != signal.SIG_DFL and not callable(prev_handler):
        yield state
        return

    def _on_deferred_sigint(_signum: int, _frame: Any) -> None:
        global _SIGINT_DEFER_RECEIVED
        # Signal context: strictly lock-free bool assignments only.
        state.received = True
        _SIGINT_DEFER_RECEIVED = True

    signal_installed = False
    try:
        _SIGINT_DEFER_RECEIVED = False
        signal.signal(signal.SIGINT, _on_deferred_sigint)
        signal_installed = True
        _SIGINT_DEFER_DEPTH = 1
        _SIGINT_DEFER_PREV_HANDLER = prev_handler
        state.active = True
        state.prev_handler = prev_handler
    except Exception:
        if signal_installed:
            try:
                signal.signal(signal.SIGINT, prev_handler)
            except Exception:
                pass
        _SIGINT_DEFER_RECEIVED = False
        _SIGINT_DEFER_DEPTH = 0
        _SIGINT_DEFER_PREV_HANDLER = None
        state.active = False
        yield state
        return
    except BaseException:
        if signal_installed:
            try:
                signal.signal(signal.SIGINT, prev_handler)
            except Exception:
                pass
        _SIGINT_DEFER_RECEIVED = False
        _SIGINT_DEFER_DEPTH = 0
        _SIGINT_DEFER_PREV_HANDLER = None
        state.active = False
        raise

    try:
        yield state
    finally:
        if not state.ownership_transferred:
            try:
                if _SIGINT_DEFER_RECEIVED:
                    state.received = True
                if state.received and on_received_before_restore is not None:
                    on_received_before_restore()
            finally:
                _SIGINT_DEFER_DEPTH = 0
                _SIGINT_DEFER_PREV_HANDLER = None
                _SIGINT_DEFER_RECEIVED = False
                try:
                    if signal.getsignal(signal.SIGINT) is _on_deferred_sigint:
                        signal.signal(signal.SIGINT, prev_handler)
                except Exception:
                    pass
                finally:
                    _SIGINT_DEFER_RECEIVED = False


class _SigintWakeupHub:
    """Process-wide C-level SIGINT wakeup hub via signal.set_wakeup_fd()."""

    def __init__(self) -> None:
        self._lifecycle_lock = threading.Lock()
        self._sub_lock = threading.Lock()
        self._refcount = 0
        self._next_sub_id = 1
        self._subscribers: list[tuple[int, Callable[[], None]]] = []
        self._flush_waiters: deque[threading.Event] = deque()
        self._sigint_wakeup_count = 0
        self._wakeup_state: Literal["inactive", "live", "restoring"] = "inactive"
        self._stopping = False
        self._watcher_failed = False
        self._wakeup_fd_displaced = False
        self._hub_epoch = 0
        self._registered_wakeup_fd: int | None = None
        self._prev_wakeup_fd = -1
        self._r_fd: int | None = None
        self._w_fd: int | None = None
        self._r_sock: socket.socket | None = None
        self._w_sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._fallback_writer: Callable[[], None] = lambda: None
        self._py_fallback_writer: Callable[[], None] = lambda: None
        self._log_queue: queue.SimpleQueue[tuple[int, str, tuple[Any, ...], Any]] = (
            queue.SimpleQueue()
        )
        self._log_lock = threading.Lock()
        self._log_thread: threading.Thread | None = None

    def _log_worker_loop(
        self,
        log_q: queue.SimpleQueue[tuple[int, str, tuple[Any, ...], Any]],
    ) -> None:
        while True:
            level, msg, args, exc_info = log_q.get()
            try:
                logger.log(level, msg, *args, exc_info=exc_info)
            except Exception:
                pass

    def _enqueue_log(
        self,
        level: int,
        msg: str,
        *args: Any,
        exc_info: Any = None,
    ) -> None:
        self._log_queue.put_nowait((level, msg, args, exc_info))
        with self._log_lock:
            if self._log_thread is None or not self._log_thread.is_alive():
                th = threading.Thread(
                    target=self._log_worker_loop,
                    args=(self._log_queue,),
                    name="pyvar3-sigint-hub-log",
                    daemon=True,
                )
                th.start()
                self._log_thread = th

    @property
    def hub_epoch(self) -> int:
        return self._hub_epoch

    @property
    def _c_wakeup_live(self) -> bool:
        return self._wakeup_state == "live"

    @_c_wakeup_live.setter
    def _c_wakeup_live(self, value: bool) -> None:
        self._wakeup_state = "live" if value else "inactive"

    @property
    def _restoring_wakeup_fd(self) -> bool:
        return self._wakeup_state == "restoring"

    def _check_wakeup_fd_owned(self) -> bool:
        expected_fd = self._registered_wakeup_fd
        if self._wakeup_state != "live" or self._wakeup_fd_displaced:
            return False
        if expected_fd is None or expected_fd < 0:
            return False
        if threading.current_thread() is threading.main_thread():
            try:
                cur_fd = signal.set_wakeup_fd(expected_fd, warn_on_full_buffer=False)
            except (ValueError, OSError):
                self._wakeup_fd_displaced = True
                return False
            if cur_fd != expected_fd:
                try:
                    signal.set_wakeup_fd(cur_fd, warn_on_full_buffer=False)
                except (ValueError, OSError):
                    pass
                self._wakeup_fd_displaced = True
                return False
        return True

    @property
    def c_wakeup_live(self) -> bool:
        """Return True while the C signal trampoline writes to a healthy live wakeup hub."""
        return bool(
            self._wakeup_state == "live"
            and not self._watcher_failed
            and not self._wakeup_fd_displaced
            and self._thread is not None
            and self._thread.is_alive()
            and self._check_wakeup_fd_owned()
        )

    def _own_transport_fds_locked(self) -> frozenset[int]:
        own_fds: set[int] = set()
        if self._registered_wakeup_fd is not None and self._registered_wakeup_fd >= 0:
            own_fds.add(self._registered_wakeup_fd)
        for fd in (self._r_fd, self._w_fd):
            if fd is not None and fd >= 0:
                own_fds.add(fd)
        for sock_obj in (self._r_sock, self._w_sock):
            if sock_obj is not None:
                try:
                    sfd = sock_obj.fileno()
                except OSError:
                    sfd = -1
                if sfd >= 0:
                    own_fds.add(sfd)
        return frozenset(own_fds)

    def _forward_prev_wakeup(
        self,
        byte_val: int,
        prev_fd: int,
        own_fds: frozenset[int] = frozenset(),
    ) -> None:
        if prev_fd < 0 or prev_fd in own_fds:
            return
        data = bytes((byte_val,))
        if os.name != "nt":
            try:
                os.write(prev_fd, data)
            except OSError:
                pass
            return
        sock_dup: socket.socket | None = None
        try:
            sock_dup = socket.socket(fileno=prev_fd)
            sock_dup.send(data)
        except OSError:
            pass
        finally:
            if sock_dup is not None:
                try:
                    sock_dup.detach()
                except Exception:
                    pass

    def _watcher_loop(
        self,
        *,
        r_fd: int | None,
        r_sock: socket.socket | None,
        prev_fd: int,
        own_fds: frozenset[int] = frozenset(),
    ) -> None:
        sigint_num = int(signal.SIGINT)
        clean_stop = False
        fail_reason: str | None = None
        try:
            while True:
                try:
                    if r_sock is not None:
                        chunk = r_sock.recv(64)
                    elif r_fd is not None:
                        chunk = os.read(r_fd, 64)
                    else:
                        clean_stop = True
                        return
                except InterruptedError:
                    continue
                except OSError as exc:
                    fail_reason = f"SIGINT wakeup reader I/O error: {exc}"
                    return
                if not chunk:
                    fail_reason = "SIGINT wakeup reader hit unexpected EOF"
                    return
                for byte_val in chunk:
                    if byte_val == 0:
                        clean_stop = True
                        return
                    if byte_val == 255:
                        with self._sub_lock:
                            if self._flush_waiters:
                                self._flush_waiters.popleft().set()
                        continue
                    if byte_val == _PY_SIGINT_FALLBACK_BYTE:
                        with self._sub_lock:
                            py_callbacks = tuple(
                                py_cb
                                for _sid, cb in reversed(self._subscribers)
                                if callable(py_cb := getattr(cb, "_pyvar3_on_py_sigint", None))
                            )
                        py_errors: list[tuple[Any, Any, Any]] = []
                        for py_cb in py_callbacks:
                            try:
                                py_cb()
                            except Exception:
                                py_errors.append(sys.exc_info())
                        for err_info in py_errors:
                            self._enqueue_log(
                                logging.ERROR,
                                "SIGINT Python fallback subscriber callback failed",
                                exc_info=err_info,
                            )
                        continue
                    if prev_fd >= 0 and prev_fd not in own_fds:
                        self._forward_prev_wakeup(byte_val, prev_fd, own_fds=own_fds)
                    if byte_val == sigint_num:
                        with self._sub_lock:
                            self._sigint_wakeup_count += 1
                            callbacks = tuple(cb for _sid, cb in reversed(self._subscribers))
                        cb_errors: list[tuple[Any, Any, Any]] = []
                        for cb in callbacks:
                            try:
                                cb()
                            except Exception:
                                cb_errors.append(sys.exc_info())
                        for err_info in cb_errors:
                            self._enqueue_log(
                                logging.ERROR,
                                "SIGINT wakeup subscriber callback failed",
                                exc_info=err_info,
                            )
        except BaseException as exc:
            fail_reason = f"SIGINT wakeup reader exited unexpectedly: {exc}"
            return
        finally:
            failure_callbacks: tuple[Callable[[str], None], ...] = ()
            unexpected_exit = False
            with self._sub_lock:
                while self._flush_waiters:
                    self._flush_waiters.popleft().set()
                if not clean_stop and not self._stopping:
                    unexpected_exit = True
                    self._watcher_failed = True
                    if self._wakeup_state == "live":
                        self._wakeup_state = "inactive"
                    failure_callbacks = tuple(
                        fail_cb
                        for _sid, cb in reversed(self._subscribers)
                        if callable(fail_cb := getattr(cb, "_pyvar3_on_reader_failure", None))
                    )
            reason = fail_reason or "SIGINT wakeup reader exited unexpectedly"
            fail_errors: list[tuple[Any, Any, Any]] = []
            for fail_cb in failure_callbacks:
                try:
                    fail_cb(reason)
                except Exception:
                    fail_errors.append(sys.exc_info())
            if unexpected_exit:
                if failure_callbacks:
                    self._enqueue_log(
                        logging.ERROR,
                        "%s; aborting active protected runs",
                        reason,
                    )
                else:
                    self._enqueue_log(logging.ERROR, "%s", reason)
            for err_info in fail_errors:
                self._enqueue_log(
                    logging.ERROR,
                    "SIGINT wakeup reader failure callback failed",
                    exc_info=err_info,
                )

    def _flush_watcher_locked(self, *, timeout: float = 2.0) -> None:
        if self._thread is None or not self._thread.is_alive():
            return
        ev = threading.Event()
        with self._sub_lock:
            self._flush_waiters.append(ev)
        sent = False
        try:
            if self._w_sock is not None:
                self._w_sock.send(b"\xff")
                sent = True
            elif self._w_fd is not None:
                os.write(self._w_fd, b"\xff")
                sent = True
        except OSError:
            sent = False
        if not sent:
            with self._sub_lock:
                try:
                    self._flush_waiters.remove(ev)
                except ValueError:
                    pass
            return
        if not ev.wait(timeout=timeout):
            with self._sub_lock:
                try:
                    self._flush_waiters.remove(ev)
                except ValueError:
                    pass

    def _close_transport_locked(self) -> None:
        still_registered = self._registered_wakeup_fd
        for sock_attr in ("_w_sock", "_r_sock"):
            sock_obj = getattr(self, sock_attr)
            if sock_obj is not None:
                setattr(self, sock_attr, None)
                try:
                    sock_fd = sock_obj.fileno()
                except OSError:
                    sock_fd = -1
                if (
                    sock_attr == "_w_sock"
                    and still_registered is not None
                    and sock_fd == still_registered
                ):
                    logger.warning(
                        "Skipping close of wakeup writer socket fd %s while still registered",
                        sock_fd,
                    )
                    try:
                        sock_obj.detach()
                    except Exception:
                        pass
                    continue
                try:
                    sock_obj.close()
                except OSError:
                    pass
        for fd_attr in ("_w_fd", "_r_fd"):
            fd = getattr(self, fd_attr)
            if fd is not None:
                setattr(self, fd_attr, None)
                if fd_attr == "_w_fd" and still_registered is not None and fd == still_registered:
                    logger.warning(
                        "Skipping close of wakeup writer fd %s while still registered",
                        fd,
                    )
                    continue
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._thread = None
        self._prev_wakeup_fd = -1
        self._wakeup_state = "inactive"
        self._wakeup_fd_displaced = False
        self._fallback_writer = lambda: None
        self._py_fallback_writer = lambda: None

    def flush(self, *, timeout: float = 2.0) -> None:
        """Barrier-flush queued wakeup bytes through the running watcher thread."""
        with self._lifecycle_lock:
            self._flush_watcher_locked(timeout=timeout)

    def _teardown_hub_locked(
        self,
        *,
        thread: threading.Thread | None = None,
    ) -> int:
        restore_hub_wakeups = 0
        with _defer_sigint_during_shutdown():
            target_thread = thread if thread is not None else self._thread
            self._stopping = True
            try:
                c_was_live = (
                    self._wakeup_state == "live" or self._registered_wakeup_fd is not None
                )
                pre_restore_wakeups: int | None = None
                if c_was_live:
                    if self._thread is not None and self._thread.is_alive():
                        self._flush_watcher_locked(timeout=2.0)
                    expected_fd = self._registered_wakeup_fd
                    still_owned = True
                    foreign_fd: int | None = None
                    probe_failed = False
                    if (
                        expected_fd is not None
                        and expected_fd >= 0
                        and threading.current_thread() is threading.main_thread()
                    ):
                        try:
                            cur_fd = signal.set_wakeup_fd(expected_fd, warn_on_full_buffer=False)
                        except (ValueError, OSError):
                            still_owned = False
                            probe_failed = True
                        else:
                            if cur_fd != expected_fd:
                                still_owned = False
                                foreign_fd = cur_fd
                                self._wakeup_fd_displaced = True
                    restored = False
                    if still_owned:
                        with self._sub_lock:
                            self._wakeup_state = "restoring"
                            pre_restore_wakeups = self._sigint_wakeup_count
                        try:
                            signal.set_wakeup_fd(self._prev_wakeup_fd)
                            restored = True
                        except (ValueError, OSError):
                            try:
                                signal.set_wakeup_fd(-1)
                                restored = True
                            except (ValueError, OSError):
                                restored = False
                        finally:
                            if restored:
                                self._registered_wakeup_fd = None
                                self._wakeup_state = "inactive"
                    elif not probe_failed:
                        if foreign_fd is not None:
                            try:
                                signal.set_wakeup_fd(foreign_fd, warn_on_full_buffer=False)
                                restored = True
                            except (ValueError, OSError):
                                try:
                                    signal.set_wakeup_fd(-1)
                                    restored = True
                                except (ValueError, OSError):
                                    restored = False
                        else:
                            restored = True
                        if restored:
                            self._registered_wakeup_fd = None
                            self._wakeup_state = "inactive"
                if self._w_sock is not None:
                    try:
                        self._w_sock.send(b"\x00")
                    except OSError:
                        try:
                            self._w_sock.shutdown(socket.SHUT_WR)
                        except OSError:
                            pass
                elif self._w_fd is not None:
                    try:
                        os.write(self._w_fd, b"\x00")
                    except OSError:
                        pass
                if target_thread is not None and (
                    target_thread.ident is not None or target_thread.is_alive()
                ):
                    try:
                        target_thread.join(timeout=2.0)
                    except RuntimeError:
                        pass
                if pre_restore_wakeups is not None:
                    with self._sub_lock:
                        restore_hub_wakeups = max(
                            0, self._sigint_wakeup_count - pre_restore_wakeups
                        )
            finally:
                self._wakeup_state = "inactive"
                self._watcher_failed = False
                self._wakeup_fd_displaced = False
                self._stopping = False
                self._thread = None
                self._close_transport_locked()
                self._hub_epoch += 1
        return restore_hub_wakeups

    def _start_locked(self) -> None:
        sig_byte = bytes((int(signal.SIGINT),))
        py_sig_byte = bytes((_PY_SIGINT_FALLBACK_BYTE,))
        r_fd: int | None = None
        w_fd: int | None = None
        r_sock: socket.socket | None = None
        w_sock: socket.socket | None = None
        thread: threading.Thread | None = None
        with _defer_sigint_during_shutdown() as start_sigint:
            self._stopping = False
            self._watcher_failed = False
            self._wakeup_fd_displaced = False
            try:
                if os.name == "nt":
                    r_sock, w_sock = socket.socketpair()
                    self._r_sock = r_sock
                    self._w_sock = w_sock
                    try:
                        w_sock.setblocking(False)
                    except OSError as exc:
                        raise RuntimeError(
                            "Failed setting non-blocking mode on SIGINT wakeup socket: "
                            f"{exc}"
                        ) from exc
                    wakeup_fd = w_sock.fileno()

                    def _fallback_sock_write() -> None:
                        try:
                            w_sock.send(sig_byte)
                        except OSError:
                            pass

                    def _py_fallback_sock_write() -> None:
                        try:
                            w_sock.send(py_sig_byte)
                        except OSError:
                            pass

                    fallback_writer = _fallback_sock_write
                    py_fallback_writer = _py_fallback_sock_write
                else:
                    r_fd, w_fd = os.pipe()
                    self._r_fd = r_fd
                    self._w_fd = w_fd
                    try:
                        os.set_blocking(w_fd, False)
                    except OSError as exc:
                        raise RuntimeError(
                            "Failed setting non-blocking mode on SIGINT wakeup pipe: "
                            f"{exc}"
                        ) from exc
                    wakeup_fd = w_fd

                    def _fallback_pipe_write() -> None:
                        try:
                            os.write(w_fd, sig_byte)
                        except OSError:
                            pass

                    def _py_fallback_pipe_write() -> None:
                        try:
                            os.write(w_fd, py_sig_byte)
                        except OSError:
                            pass

                    fallback_writer = _fallback_pipe_write
                    py_fallback_writer = _py_fallback_pipe_write

                self._fallback_writer = fallback_writer
                self._py_fallback_writer = py_fallback_writer
                own_fds = self._own_transport_fds_locked()

                prev_fd = -1
                c_live = False
                registered_fd: int | None = None
                try:
                    prev_fd = signal.set_wakeup_fd(wakeup_fd, warn_on_full_buffer=False)
                    registered_fd = wakeup_fd
                    c_live = True
                except (ValueError, OSError) as exc:
                    prev_fd = -1
                    registered_fd = None
                    c_live = False
                    raise RuntimeError(
                        f"Failed arming C-level SIGINT wakeup fd: {exc}"
                    ) from exc
                finally:
                    if prev_fd in own_fds:
                        logger.warning(
                            "Ignoring self-referential previous SIGINT wakeup fd %s",
                            prev_fd,
                        )
                        prev_fd = -1
                    self._registered_wakeup_fd = registered_fd
                    self._prev_wakeup_fd = prev_fd
                    self._wakeup_state = "live" if c_live else "inactive"
                    if c_live:
                        self._hub_epoch += 1

                thread = threading.Thread(
                    target=self._watcher_loop,
                    kwargs={
                        "r_fd": r_fd,
                        "r_sock": r_sock,
                        "prev_fd": prev_fd,
                        "own_fds": own_fds,
                    },
                    name="pyvar3-sigint-wakeup-hub",
                    daemon=True,
                )
                thread.start()
                self._thread = thread
            except BaseException:
                self._teardown_hub_locked(thread=thread)
                raise
            if not start_sigint.nested and start_sigint.poll_received():
                self._teardown_hub_locked(thread=thread)
        if not start_sigint.nested and start_sigint.received:
            start_sigint.replay_deferred()

    def subscribe(
        self,
        callback: Callable[[], None],
        *,
        on_subscribed: Callable[[int | None], None] | None = None,
    ) -> tuple[int, Callable[[], None]]:
        while True:
            deferred_sigint: _SigintDeferState | None = None
            with self._lifecycle_lock:
                started_here = self._refcount == 0
                sub_id: int | None = None
                ref_incremented = False
                published = False
                rolled_back = False

                def _rollback_locked() -> None:
                    nonlocal sub_id, ref_incremented, published, rolled_back
                    if rolled_back:
                        return
                    rolled_back = True
                    if sub_id is not None:
                        drop_id = sub_id
                        sub_id = None
                        with self._sub_lock:
                            self._subscribers = [
                                (sid, cb) for sid, cb in self._subscribers if sid != drop_id
                            ]
                    if ref_incremented:
                        self._refcount = max(0, self._refcount - 1)
                        ref_incremented = False
                    if published and on_subscribed is not None:
                        published = False
                        try:
                            on_subscribed(None)
                        except Exception:
                            pass
                    if started_here:
                        self._teardown_hub_locked()
                        self._refcount = 0

                try:
                    with _defer_sigint_during_shutdown(
                        on_received_before_restore=_rollback_locked
                    ) as tx_sigint:
                        try:
                            if started_here:
                                self._start_locked()
                            elif not self.c_wakeup_live:
                                raise RuntimeError(
                                    "SIGINT wakeup hub is running without healthy C-level wakeup"
                                )
                            if not tx_sigint.nested and tx_sigint.poll_received():
                                _rollback_locked()
                            else:
                                sub_id = self._next_sub_id
                                self._next_sub_id += 1
                                with self._sub_lock:
                                    if not self.c_wakeup_live:
                                        raise RuntimeError(
                                            "SIGINT wakeup hub reader is not healthy"
                                        )
                                    self._subscribers.append((sub_id, callback))
                                self._refcount += 1
                                ref_incremented = True
                                if on_subscribed is not None:
                                    on_subscribed(sub_id)
                                    published = True
                                if not tx_sigint.nested and tx_sigint.poll_received():
                                    _rollback_locked()
                        except BaseException:
                            _rollback_locked()
                            raise
                except BaseException:
                    with _defer_sigint_during_shutdown():
                        _rollback_locked()
                    raise

                if not tx_sigint.nested and tx_sigint.received:
                    if not rolled_back:
                        with _defer_sigint_during_shutdown():
                            _rollback_locked()
                    deferred_sigint = tx_sigint
                else:
                    assert sub_id is not None
                    return sub_id, self._fallback_writer
            assert deferred_sigint is not None
            deferred_sigint.replay_deferred()

    def unsubscribe(
        self,
        sub_id: int | None,
        *,
        drain: bool = False,
        on_nested_before_remove: Callable[[], None] | None = None,
    ) -> int:
        if sub_id is None:
            return 0
        restore_hub_wakeups = 0
        with _defer_sigint_during_shutdown() as unsub_sigint:
            with self._lifecycle_lock:
                with self._sub_lock:
                    is_registered = any(sid == sub_id for sid, _cb in self._subscribers)
                if not is_registered:
                    pass
                elif self._refcount <= 1:
                    try:
                        restore_hub_wakeups = self._teardown_hub_locked()
                    finally:
                        with self._sub_lock:
                            self._subscribers = [
                                (sid, cb) for sid, cb in self._subscribers if sid != sub_id
                            ]
                        self._refcount = 0
                else:
                    if drain:
                        self._flush_watcher_locked(timeout=2.0)
                    if on_nested_before_remove is not None:
                        on_nested_before_remove()
                        if drain:
                            self._flush_watcher_locked(timeout=2.0)
                    with self._sub_lock:
                        self._subscribers = [
                            (sid, cb) for sid, cb in self._subscribers if sid != sub_id
                        ]
                    self._refcount -= 1
        if not unsub_sigint.nested and unsub_sigint.received:
            unsub_sigint.replay_deferred()
        return restore_hub_wakeups


_SIGINT_WAKEUP_HUB = _SigintWakeupHub()
_ACTIVE_BRIDGE_TOKENS_LOCK = threading.Lock()
_ACTIVE_BRIDGE_TOKENS: list[tuple[Any, CancellationToken]] = []


@dataclass(frozen=True)
class _MainThreadWakeupAttestation:
    token: CancellationToken
    hub_epoch: int
    bridge_ids: frozenset[int]
    attested_monotonic: float


_MAIN_THREAD_WAKEUP_ATTESTATION: contextvars.ContextVar[
    _MainThreadWakeupAttestation | None
] = contextvars.ContextVar("pyvar3_main_thread_wakeup_attestation", default=None)


def _is_token_covered_by_bridge(token: CancellationToken | None) -> bool:
    if token is None:
        return False
    with _ACTIVE_BRIDGE_TOKENS_LOCK:
        return any(t is token for _bridge, t in _ACTIVE_BRIDGE_TOKENS)


@contextmanager
def attest_bridge_wakeup_ownership(token: CancellationToken | None) -> Iterator[None]:
    """Attest live main-thread SIGINT wakeup ownership for worker inheritance."""
    if token is None:
        yield
        return
    with _ACTIVE_BRIDGE_TOKENS_LOCK:
        covering_ids = frozenset(
            id(bridge) for bridge, t in _ACTIVE_BRIDGE_TOKENS if t is token
        )
    if not covering_ids:
        yield
        return
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError(
            "Worker thread cannot attest SIGINT wakeup FD ownership without the main thread"
        )
    assert_bridge_cancellation_healthy(token)
    with _ACTIVE_BRIDGE_TOKENS_LOCK:
        covering_ids = frozenset(
            id(bridge) for bridge, t in _ACTIVE_BRIDGE_TOKENS if t is token
        )
    att = _MainThreadWakeupAttestation(
        token=token,
        hub_epoch=_SIGINT_WAKEUP_HUB.hub_epoch,
        bridge_ids=covering_ids,
        attested_monotonic=time.monotonic(),
    )
    ctx_tok = _MAIN_THREAD_WAKEUP_ATTESTATION.set(att)
    try:
        yield
    finally:
        _MAIN_THREAD_WAKEUP_ATTESTATION.reset(ctx_tok)


def assert_bridge_cancellation_healthy(token: CancellationToken | None) -> None:
    """Fail closed if a bridged CancellationToken lost SIGINT handler ownership."""
    if token is None:
        return
    with _ACTIVE_BRIDGE_TOKENS_LOCK:
        covering = [bridge for bridge, t in _ACTIVE_BRIDGE_TOKENS if t is token]
    if not covering:
        return
    cur_handler = signal.getsignal(signal.SIGINT)
    if not getattr(cur_handler, "_pyvar3_sigint_bridge", False):
        raise RuntimeError(
            "Inherited SigintCancellationBridge lacks active SIGINT handler ownership"
        )
    if not _SIGINT_WAKEUP_HUB.c_wakeup_live or any(
        not getattr(bridge, "_armed", False)
        or getattr(bridge, "_reader_failed_reason", None) is not None
        for bridge in covering
    ):
        raise RuntimeError(
            "Inherited SigintCancellationBridge lacks healthy C-level SIGINT wakeup"
        )
    if threading.current_thread() is not threading.main_thread():
        att = _MAIN_THREAD_WAKEUP_ATTESTATION.get()
        expected_ids = frozenset(id(bridge) for bridge in covering)
        if (
            att is None
            or att.token is not token
            or att.hub_epoch != _SIGINT_WAKEUP_HUB.hub_epoch
            or att.bridge_ids != expected_ids
        ):
            raise RuntimeError(
                "Worker thread cannot verify SIGINT wakeup FD ownership without a current "
                "main-thread attestation"
            )


class _WorkerSigintGuard:
    """Continuous C-level wakeup & SIGINT guard for SweepCallbackQueue (supports nesting)."""

    def __init__(
        self,
        on_abort: Callable[[str], None],
        *,
        token: CancellationToken | None = None,
    ) -> None:
        self.active = False
        self.protection_required = False
        self.nested = False
        self.wakeup_only = False
        self.received = False
        self.prev_handler: Any = None
        self._on_abort = on_abort
        self._token = token
        self._abort_disarmed = False
        self._abort_triggered = False
        self._reader_failed_reason: str | None = None
        self._sub_id: int | None = None
        self._installed_handler: Any = None

    @property
    def is_native_default(self) -> bool:
        """Return True if the guarded handler is the OS native SIG_DFL action."""
        return self.prev_handler == signal.SIG_DFL

    def poll_received(self) -> bool:
        """Return True if a deferred SIGINT was captured while guarding this worker."""
        if self.wakeup_only:
            return False
        return bool(self.received or (self.active and _SIGINT_DEFER_RECEIVED))

    def disarm_abort(self) -> None:
        """Prevent late SIGINTs from mutating CancellationToken after clean worker exit."""
        self._abort_disarmed = True

    def _on_wakeup_sigint(self) -> None:
        global _SIGINT_DEFER_RECEIVED
        if not self.active:
            return
        if not self.wakeup_only:
            _SIGINT_DEFER_RECEIVED = True
            self.received = True
        if not self._abort_disarmed and not self._abort_triggered:
            self._abort_triggered = True
            try:
                self._on_abort("SIGINT")
            except Exception:
                _SIGINT_WAKEUP_HUB._enqueue_log(
                    logging.ERROR,
                    "Worker SIGINT abort dispatch failed",
                    exc_info=sys.exc_info(),
                )

    def _on_wakeup_reader_failure(self, reason: str) -> None:
        self._reader_failed_reason = reason
        if not self.active:
            return
        if not self._abort_disarmed and not self._abort_triggered:
            self._abort_triggered = True
            try:
                self._on_abort(reason)
            except Exception:
                _SIGINT_WAKEUP_HUB._enqueue_log(
                    logging.ERROR,
                    "Worker SIGINT reader failure abort dispatch failed",
                    exc_info=sys.exc_info(),
                )

    def replay_deferred(self) -> None:
        """Replay captured SIGINT after prev_handler is restored outside the worker scope."""
        if not self.received or self.nested or self.wakeup_only:
            return
        _replay_sigint_handler(
            self.prev_handler, "SIGINT received during deferred worker scope"
        )

    def _safe_unsubscribe_with_retry(self) -> None:
        for _attempt in range(16):
            try:
                with _defer_sigint_during_shutdown():
                    sub_to_drop = self._sub_id
                    if sub_to_drop is not None:
                        _SIGINT_WAKEUP_HUB.unsubscribe(sub_to_drop, drain=False)
                        self._sub_id = None
                return
            except KeyboardInterrupt:
                if self._sub_id is None:
                    return
                continue

    def _subscribe_wakeup_hub(self) -> Callable[[], None]:
        def _publish_sub_id(sid: int | None) -> None:
            self._sub_id = sid

        def _guard_wakeup_cb() -> None:
            self._on_wakeup_sigint()

        _guard_wakeup_cb._pyvar3_on_reader_failure = self._on_wakeup_reader_failure  # type: ignore[attr-defined]
        _guard_wakeup_cb._pyvar3_on_py_sigint = self._on_wakeup_sigint  # type: ignore[attr-defined]

        try:
            _sub_id, fallback_writer = _SIGINT_WAKEUP_HUB.subscribe(
                _guard_wakeup_cb,
                on_subscribed=_publish_sub_id,
            )
            return fallback_writer
        except BaseException:
            self._safe_unsubscribe_with_retry()
            raise

    def _rollback_entry(
        self,
        *,
        dec_defer_depth: bool = False,
        reset_defer_globals: bool = False,
        restore_handler: Any = None,
    ) -> None:
        global _SIGINT_DEFER_DEPTH, _SIGINT_DEFER_RECEIVED, _SIGINT_DEFER_PREV_HANDLER

        for _attempt in range(16):
            try:
                with _defer_sigint_during_shutdown():
                    sub_to_drop = self._sub_id
                    if sub_to_drop is not None:
                        _SIGINT_WAKEUP_HUB.unsubscribe(sub_to_drop, drain=False)
                        self._sub_id = None
                    if reset_defer_globals:
                        _SIGINT_DEFER_RECEIVED = False
                        _SIGINT_DEFER_DEPTH = 0
                        _SIGINT_DEFER_PREV_HANDLER = None
                    elif dec_defer_depth:
                        _SIGINT_DEFER_DEPTH = max(0, _SIGINT_DEFER_DEPTH - 1)
                    self.active = False
                    self.protection_required = False
                    self.nested = False
                    self.wakeup_only = False
                    self.prev_handler = None
                    installed = self._installed_handler
                    self._installed_handler = None
                    if restore_handler is not None:
                        try:
                            if installed is None or signal.getsignal(signal.SIGINT) is installed:
                                signal.signal(signal.SIGINT, restore_handler)
                        except Exception:
                            pass
                        finally:
                            if reset_defer_globals:
                                _SIGINT_DEFER_RECEIVED = False
                return
            except KeyboardInterrupt:
                if self._sub_id is None and not self.active and not self.protection_required:
                    return
                continue

    def __enter__(self) -> _WorkerSigintGuard:
        global _SIGINT_DEFER_DEPTH, _SIGINT_DEFER_RECEIVED, _SIGINT_DEFER_PREV_HANDLER
        if threading.current_thread() is not threading.main_thread():
            if _is_token_covered_by_bridge(self._token):
                assert_bridge_cancellation_healthy(self._token)
            return self

        self._reader_failed_reason = None
        prev_handler = signal.getsignal(signal.SIGINT)

        dec_defer_depth = False
        reset_defer_globals = False
        signal_installed = False
        try:
            if _is_token_covered_by_bridge(self._token) and _SIGINT_DEFER_DEPTH == 0:
                if (
                    not getattr(prev_handler, "_pyvar3_sigint_bridge", False)
                    or not _SIGINT_WAKEUP_HUB.c_wakeup_live
                ):
                    self.protection_required = True
                    raise RuntimeError(
                        "Inherited SigintCancellationBridge lacks healthy C-level SIGINT wakeup"
                    )
                return self
            if getattr(prev_handler, "_pyvar3_sigint_bridge", False):
                if _is_token_covered_by_bridge(self._token):
                    if not _SIGINT_WAKEUP_HUB.c_wakeup_live:
                        self.protection_required = True
                        raise RuntimeError(
                            "Inherited SigintCancellationBridge lacks healthy C-level SIGINT "
                            "wakeup"
                        )
                    return self
                self.protection_required = True
                self._subscribe_wakeup_hub()
                self.active = True
                self.wakeup_only = True
                self.prev_handler = prev_handler
                if self._reader_failed_reason is not None or not _SIGINT_WAKEUP_HUB.c_wakeup_live:
                    raise RuntimeError(
                        self._reader_failed_reason
                        or "Worker SIGINT guard requires healthy C-level wakeup"
                    )
                return self

            if _SIGINT_DEFER_DEPTH > 0:
                self.protection_required = True
                self._subscribe_wakeup_hub()
                _SIGINT_DEFER_DEPTH += 1
                dec_defer_depth = True
                self.active = True
                self.nested = True
                self.prev_handler = _SIGINT_DEFER_PREV_HANDLER
                if self._reader_failed_reason is not None or not _SIGINT_WAKEUP_HUB.c_wakeup_live:
                    raise RuntimeError(
                        self._reader_failed_reason
                        or "Worker SIGINT guard requires healthy C-level wakeup"
                    )
                if _SIGINT_DEFER_RECEIVED:
                    self.received = True
                return self

            if prev_handler is None or prev_handler == signal.SIG_IGN:
                return self

            if prev_handler is signal.default_int_handler:
                self.protection_required = True
                self._subscribe_wakeup_hub()
                self.active = True
                self.wakeup_only = True
                self.prev_handler = prev_handler
                if self._reader_failed_reason is not None or not _SIGINT_WAKEUP_HUB.c_wakeup_live:
                    raise RuntimeError(
                        self._reader_failed_reason
                        or "Worker SIGINT guard requires healthy C-level wakeup"
                    )
                return self

            if prev_handler != signal.SIG_DFL and not callable(prev_handler):
                return self

            self.protection_required = True

            def _on_sigint(_signum: int, _frame: Any) -> None:
                global _SIGINT_DEFER_RECEIVED
                # Signal context: strictly ZERO Python locks, ZERO token access, ZERO stdio writes.
                _SIGINT_DEFER_RECEIVED = True
                self.received = True
                if _SIGINT_WAKEUP_HUB._wakeup_state == "live":
                    _SIGINT_WAKEUP_HUB._py_fallback_writer()
                else:
                    _SIGINT_WAKEUP_HUB._fallback_writer()

            _SIGINT_DEFER_RECEIVED = False
            signal.signal(signal.SIGINT, _on_sigint)
            self._installed_handler = _on_sigint
            signal_installed = True
            _SIGINT_DEFER_DEPTH = 1
            _SIGINT_DEFER_PREV_HANDLER = prev_handler
            reset_defer_globals = True
            self.prev_handler = prev_handler

            self._subscribe_wakeup_hub()
            self.active = True
            if self._reader_failed_reason is not None or not _SIGINT_WAKEUP_HUB.c_wakeup_live:
                raise RuntimeError(
                    self._reader_failed_reason
                    or "Worker SIGINT guard requires healthy C-level wakeup"
                )
            if self.received:
                self._on_wakeup_sigint()
            return self
        except BaseException:
            self._rollback_entry(
                dec_defer_depth=dec_defer_depth,
                reset_defer_globals=reset_defer_globals,
                restore_handler=prev_handler if signal_installed else None,
            )
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        global _SIGINT_DEFER_DEPTH, _SIGINT_DEFER_RECEIVED, _SIGINT_DEFER_PREV_HANDLER
        if not self.active or self.wakeup_only:
            pending_ki: KeyboardInterrupt | None = None
            exit_sigint: _SigintDeferState | None = None
            was_wakeup_only = self.wakeup_only
            for _attempt in range(16):
                try:
                    if was_wakeup_only:
                        self.disarm_abort()
                    with _defer_sigint_during_shutdown() as cur_sigint:
                        if cur_sigint.received:
                            exit_sigint = cur_sigint
                        try:
                            sub_to_drop = self._sub_id
                            if sub_to_drop is not None:
                                _SIGINT_WAKEUP_HUB.unsubscribe(sub_to_drop, drain=False)
                                self._sub_id = None
                        finally:
                            if self._sub_id is None:
                                self.active = False
                                self.protection_required = False
                                self.wakeup_only = False
                    if cur_sigint.received:
                        exit_sigint = cur_sigint
                    break
                except KeyboardInterrupt as ki:
                    if pending_ki is None:
                        pending_ki = ki
                    if (
                        self._sub_id is None
                        and not self.active
                        and not self.protection_required
                    ):
                        break
                    continue
            if self._sub_id is not None:
                self._safe_unsubscribe_with_retry()
                self.active = False
                self.protection_required = False
                self.wakeup_only = False
            if pending_ki is not None:
                raise pending_ki
            if (
                was_wakeup_only
                and exit_sigint is not None
                and not exit_sigint.nested
                and exit_sigint.received
            ):
                exit_sigint.replay_deferred()
            return
        self.disarm_abort()

        if self.nested:
            try:
                sub_to_drop = self._sub_id
                if sub_to_drop is not None:
                    _SIGINT_WAKEUP_HUB.unsubscribe(sub_to_drop, drain=False)
                    self._sub_id = None
            finally:
                if _SIGINT_DEFER_RECEIVED:
                    self.received = True
                _SIGINT_DEFER_DEPTH = max(0, _SIGINT_DEFER_DEPTH - 1)
                self.active = False
                self.protection_required = False
            return

        try:
            sub_to_drop = self._sub_id
            if sub_to_drop is not None:
                _SIGINT_WAKEUP_HUB.unsubscribe(sub_to_drop, drain=False)
                self._sub_id = None
        finally:
            try:
                if _SIGINT_DEFER_RECEIVED:
                    self.received = True
                _SIGINT_DEFER_DEPTH = 0
                _SIGINT_DEFER_PREV_HANDLER = None
                self.active = False
                self.protection_required = False
                installed = self._installed_handler
                self._installed_handler = None
                try:
                    if installed is None or signal.getsignal(signal.SIGINT) is installed:
                        signal.signal(signal.SIGINT, self.prev_handler)
                except Exception:
                    pass
            finally:
                _SIGINT_DEFER_RECEIVED = False


class SigintCancellationBridge:
    """Lock-free C-wakeup SIGINT bridge translating Ctrl-C into CancellationToken calls.

    Uses ``signal.set_wakeup_fd()`` via :class:`_SigintWakeupHub` so SIGINT wakes
    acquisition immediately even while user callbacks run GIL-releasing native C code,
    and updates token state BEFORE dispatching diagnostics or public listeners on
    dedicated daemon workers so stalled streams or listeners never block Ctrl-C escalation.
    """

    def __init__(self, token: CancellationToken, *, stream: Any = None) -> None:
        self._token = token
        self._stream = sys.stderr if stream is None else stream
        self._sub_id: int | None = None
        self._prev_handler: Any = None
        self._installed_handler: Any = None
        self._delegated_to_outer = False
        self._arm_lock = threading.Lock()
        self._phase: Literal["arming", "armed", "exiting", "closed"] = "closed"
        self._armed = False
        self._pending_arming_wakeups = 0
        self._exit_pending_wakeups = 0
        self._unacked_c_wakeups = 0
        self._unacked_py_wakeups: deque[float] = deque()
        self._exit_restore_handler_hits = 0
        self._reader_failed_reason: str | None = None
        self._in_exit = False
        self._exit_defer_new = False
        self._exit_deferred_sigint = False
        self._diag_queue: queue.Queue[str | None] | None = None
        self._diag_thread: threading.Thread | None = None
        self._listener_queue: queue.Queue[tuple[Callable[[], None], ...] | None] | None = None
        self._listener_thread: threading.Thread | None = None

    @property
    def _token_registered(self) -> bool:
        with _ACTIVE_BRIDGE_TOKENS_LOCK:
            return any(bridge is self for bridge, _tok in _ACTIVE_BRIDGE_TOKENS)

    def _emit_line(self, message: str) -> None:
        if self._stream is None:
            return
        try:
            self._stream.write(message)
            flush = getattr(self._stream, "flush", None)
            if callable(flush):
                flush()
        except Exception:
            pass

    def _diag_worker_loop(self, q: queue.Queue[str | None]) -> None:
        while True:
            msg = q.get()
            if msg is None:
                return
            self._emit_line(msg)

    def _listener_worker_loop(
        self, q: queue.Queue[tuple[Callable[[], None], ...] | None]
    ) -> None:
        while True:
            listeners = q.get()
            if listeners is None:
                return
            CancellationToken._invoke_listeners(listeners)

    def _deliver_token_wakeup(self) -> None:
        if not self._token.is_cancelled:
            changed, listeners = self._token._transition_stop_after_curve("SIGINT")
            if changed:
                if self._diag_queue is not None:
                    self._diag_queue.put_nowait(
                        "\nSIGINT received: stopping gracefully after current curve "
                        "(press Ctrl-C again for active abort)\n"
                    )
                if listeners and self._listener_queue is not None:
                    self._listener_queue.put_nowait(listeners)
        elif not self._token.is_active_abort:
            changed, listeners = self._token._transition_active_abort("Second SIGINT")
            if changed:
                if self._diag_queue is not None:
                    self._diag_queue.put_nowait(
                        "\nSecond SIGINT received: triggering immediate active abort!\n"
                    )
                if listeners and self._listener_queue is not None:
                    self._listener_queue.put_nowait(listeners)
        else:
            self._token._transition_active_abort("Second SIGINT")

    def _deliver_reader_failure_abort(self, reason: str) -> None:
        changed, listeners = self._token._transition_active_abort(reason)
        if changed:
            if self._diag_queue is not None:
                self._diag_queue.put_nowait(
                    f"\n{reason}: triggering immediate active abort!\n"
                )
            if listeners and self._listener_queue is not None:
                self._listener_queue.put_nowait(listeners)

    def _handle_reader_failure(self, reason: str) -> None:
        with self._arm_lock:
            self._reader_failed_reason = reason
            if self._phase == "armed" and self._armed:
                self._deliver_reader_failure_abort(reason)

    def _handle_sigint_wakeup(self, *, source: Literal["c", "py"] = "c") -> None:
        with self._arm_lock:
            if self._phase == "closed":
                return
            now = time.monotonic()
            while (
                self._unacked_py_wakeups
                and (now - self._unacked_py_wakeups[0]) > _PY_BEFORE_C_PAIR_WINDOW_S
            ):
                self._unacked_py_wakeups.popleft()
            if source == "py":
                if self._unacked_c_wakeups > 0:
                    self._unacked_c_wakeups -= 1
                    return
                self._unacked_py_wakeups.append(now)
            else:
                if self._unacked_py_wakeups:
                    self._unacked_py_wakeups.popleft()
                    return
                self._unacked_c_wakeups += 1
            if self._phase == "arming":
                self._pending_arming_wakeups += 1
                return
            if self._phase == "exiting":
                self._exit_pending_wakeups += 1
                return
            if self._phase != "armed" or not self._armed:
                return
            self._deliver_token_wakeup()

    def _cleanup_resources(
        self,
        *,
        is_rollback: bool = False,
        restore_signal: bool = True,
        restore_handler_override: Any = None,
    ) -> None:
        if is_rollback:
            with self._arm_lock:
                self._phase = "closed"
                self._armed = False
                self._pending_arming_wakeups = 0
                self._exit_pending_wakeups = 0
                self._unacked_c_wakeups = 0
                self._unacked_py_wakeups.clear()
            self._reader_failed_reason = None
            self._in_exit = True
            self._exit_defer_new = True
            prev_handler = self._prev_handler
            self._prev_handler = None
            installed_handler = self._installed_handler
            self._installed_handler = None
            diag_queue = self._diag_queue
            self._diag_queue = None
            listener_queue = self._listener_queue
            self._listener_queue = None
            diag_thread = self._diag_thread
            self._diag_thread = None
            listener_thread = self._listener_thread
            self._listener_thread = None
            with _defer_sigint_during_shutdown():
                try:
                    sub_to_drop = self._sub_id
                    if sub_to_drop is not None:
                        _SIGINT_WAKEUP_HUB.unsubscribe(sub_to_drop, drain=False)
                        self._sub_id = None
                finally:
                    with _ACTIVE_BRIDGE_TOKENS_LOCK:
                        _ACTIVE_BRIDGE_TOKENS[:] = [
                            (bridge, tok)
                            for bridge, tok in _ACTIVE_BRIDGE_TOKENS
                            if bridge is not self
                        ]
                    if diag_queue is not None:
                        diag_queue.put_nowait(None)
                    if listener_queue is not None:
                        listener_queue.put_nowait(None)
                    for th in (diag_thread, listener_thread):
                        if th is not None and (th.ident is not None or th.is_alive()):
                            try:
                                th.join(timeout=0.15)
                            except RuntimeError:
                                pass
                    target_restore = (
                        restore_handler_override
                        if restore_handler_override is not None
                        else prev_handler
                    )
                    if restore_signal and target_restore is not None:
                        try:
                            if (
                                installed_handler is None
                                or signal.getsignal(signal.SIGINT) is installed_handler
                            ):
                                signal.signal(signal.SIGINT, target_restore)
                        except Exception:
                            pass
                    self._in_exit = False
                    self._exit_defer_new = False
                    self._exit_deferred_sigint = False
                    self._exit_restore_handler_hits = 0
            return

        # Normal exit: keep _armed, queues, and non-raising _on_sigint alive while
        # draining accepted wakeup bytes, then claim any boundary signal on both sides
        # of hub restoration and handler restore before replaying prev_handler once.
        self._in_exit = True
        self._exit_defer_new = False
        self._exit_deferred_sigint = False
        self._exit_restore_handler_hits = 0
        restore_hub_wakeups = 0
        exit_pending_wakeups = 0
        post_exit_sigint = False
        prev_handler: Any = None

        def _begin_nested_exit() -> None:
            with self._arm_lock:
                self._phase = "exiting"
                self._armed = False
                self._exit_pending_wakeups = 0
            self._exit_defer_new = True

        try:
            sub_to_drop = self._sub_id
            if sub_to_drop is not None:
                restore_hub_wakeups = _SIGINT_WAKEUP_HUB.unsubscribe(
                    sub_to_drop,
                    drain=True,
                    on_nested_before_remove=_begin_nested_exit,
                )
                self._sub_id = None
        finally:
            try:
                with self._arm_lock:
                    self._phase = "closed"
                    self._armed = False
                    exit_pending_wakeups = self._exit_pending_wakeups
                    self._exit_pending_wakeups = 0
                    self._pending_arming_wakeups = 0
                    self._unacked_c_wakeups = 0
                    self._unacked_py_wakeups.clear()
                self._exit_defer_new = True
                with _ACTIVE_BRIDGE_TOKENS_LOCK:
                    _ACTIVE_BRIDGE_TOKENS[:] = [
                        (bridge, tok)
                        for bridge, tok in _ACTIVE_BRIDGE_TOKENS
                        if bridge is not self
                    ]
                diag_queue = self._diag_queue
                self._diag_queue = None
                listener_queue = self._listener_queue
                self._listener_queue = None
                diag_thread = self._diag_thread
                self._diag_thread = None
                listener_thread = self._listener_thread
                self._listener_thread = None
                if diag_queue is not None:
                    diag_queue.put_nowait(None)
                if listener_queue is not None:
                    listener_queue.put_nowait(None)
                for th in (diag_thread, listener_thread):
                    if th is not None and (th.ident is not None or th.is_alive()):
                        try:
                            th.join(timeout=0.15)
                        except RuntimeError:
                            pass
                prev_handler = self._prev_handler
                self._prev_handler = None
                installed_handler = self._installed_handler
                self._installed_handler = None
                handler_still_ours = (
                    installed_handler is None
                    or signal.getsignal(signal.SIGINT) is installed_handler
                )
                if restore_signal and prev_handler is not None and handler_still_ours:
                    try:
                        signal.signal(signal.SIGINT, prev_handler)
                    except Exception:
                        pass
            finally:
                post_exit_sigint = bool(
                    self._exit_deferred_sigint
                    or exit_pending_wakeups > 0
                    or self._exit_restore_handler_hits > restore_hub_wakeups
                )
                self._in_exit = False
                self._exit_defer_new = False
                self._exit_deferred_sigint = False
                self._exit_restore_handler_hits = 0

        if (
            post_exit_sigint
            and prev_handler is not None
            and handler_still_ours
            and not (
                getattr(prev_handler, "_pyvar3_sigint_bridge", False)
                and _SIGINT_WAKEUP_HUB.c_wakeup_live
            )
        ):
            _replay_sigint_handler(
                prev_handler, "SIGINT received during SigintCancellationBridge exit"
            )

    def __enter__(self) -> SigintCancellationBridge:
        global _SIGINT_DEFER_DEPTH, _SIGINT_DEFER_RECEIVED, _SIGINT_DEFER_PREV_HANDLER
        if threading.current_thread() is not threading.main_thread():
            raise ValueError("SigintCancellationBridge can only be entered on the main thread")
        if self._sub_id is not None or self._delegated_to_outer or self._token_registered:
            raise RuntimeError("SigintCancellationBridge instance is already active")
        if _is_token_covered_by_bridge(self._token):
            cur_handler = signal.getsignal(signal.SIGINT)
            if (
                not _SIGINT_WAKEUP_HUB.c_wakeup_live
                or not getattr(cur_handler, "_pyvar3_sigint_bridge", False)
            ):
                raise RuntimeError(
                    "Outer SigintCancellationBridge lacks healthy C-level SIGINT wakeup"
                )
            self._delegated_to_outer = True
            return self

        while True:
            replay_sigint: _SigintDeferState | None = None
            with self._arm_lock:
                self._phase = "arming"
                self._armed = False
                self._pending_arming_wakeups = 0
                self._exit_pending_wakeups = 0
                self._unacked_c_wakeups = 0
                self._unacked_py_wakeups.clear()
                self._reader_failed_reason = None
            self._in_exit = False
            self._exit_defer_new = False
            self._exit_deferred_sigint = False
            self._exit_restore_handler_hits = 0
            with _defer_sigint_during_shutdown() as enter_sigint:
                installed_bridge_handler = False
                orig_handler = (
                    enter_sigint.prev_handler
                    if (enter_sigint.active and not enter_sigint.nested)
                    else signal.getsignal(signal.SIGINT)
                )
                defer_handler_during_entry = (
                    signal.getsignal(signal.SIGINT)
                    if (enter_sigint.active and not enter_sigint.nested)
                    else None
                )
                try:
                    diag_q: queue.Queue[str | None] = queue.Queue()
                    listener_q: queue.Queue[tuple[Callable[[], None], ...] | None] = queue.Queue()
                    self._diag_queue = diag_q
                    self._listener_queue = listener_q
                    self._diag_thread = threading.Thread(
                        target=self._diag_worker_loop,
                        args=(diag_q,),
                        name="pyvar3-sigint-stderr",
                        daemon=True,
                    )
                    self._diag_thread.start()
                    self._listener_thread = threading.Thread(
                        target=self._listener_worker_loop,
                        args=(listener_q,),
                        name="pyvar3-sigint-listeners",
                        daemon=True,
                    )
                    self._listener_thread.start()

                    def _publish_bridge_sub_id(sid: int | None) -> None:
                        self._sub_id = sid

                    def _bridge_wakeup_cb() -> None:
                        self._handle_sigint_wakeup(source="c")

                    def _bridge_py_wakeup_cb() -> None:
                        self._handle_sigint_wakeup(source="py")

                    _bridge_wakeup_cb._pyvar3_on_reader_failure = self._handle_reader_failure  # type: ignore[attr-defined]
                    _bridge_wakeup_cb._pyvar3_on_py_sigint = _bridge_py_wakeup_cb  # type: ignore[attr-defined]

                    _sub_id, fallback_writer = _SIGINT_WAKEUP_HUB.subscribe(
                        _bridge_wakeup_cb,
                        on_subscribed=_publish_bridge_sub_id,
                    )
                    py_fallback_writer = _SIGINT_WAKEUP_HUB._py_fallback_writer

                    def _on_sigint(signum: int, frame: Any) -> None:
                        del signum, frame
                        # Signal context: strictly ZERO Python locks, ZERO token access,
                        # ZERO stderr writes.
                        if self._in_exit:
                            hub_state = _SIGINT_WAKEUP_HUB._wakeup_state
                            if self._exit_defer_new or hub_state == "inactive":
                                self._exit_deferred_sigint = True
                            elif hub_state == "restoring":
                                self._exit_restore_handler_hits += 1
                            elif hub_state == "live":
                                py_fallback_writer()
                            return
                        if not enter_sigint.received:
                            if _SIGINT_WAKEUP_HUB._wakeup_state == "live":
                                py_fallback_writer()
                            else:
                                fallback_writer()

                    _on_sigint._pyvar3_sigint_bridge = True  # type: ignore[attr-defined]
                    if not enter_sigint.nested and enter_sigint.poll_received():
                        self._cleanup_resources(is_rollback=True, restore_signal=False)
                        replay_sigint = enter_sigint
                    else:
                        self._prev_handler = orig_handler
                        with _ACTIVE_BRIDGE_TOKENS_LOCK:
                            _ACTIVE_BRIDGE_TOKENS.append((self, self._token))
                        signal.signal(signal.SIGINT, _on_sigint)
                        self._installed_handler = _on_sigint
                        installed_bridge_handler = True
                        if not enter_sigint.nested and enter_sigint.poll_received():
                            self._cleanup_resources(
                                is_rollback=True,
                                restore_signal=True,
                                restore_handler_override=defer_handler_during_entry,
                            )
                            replay_sigint = enter_sigint
                        else:
                            with self._arm_lock:
                                if (
                                    self._reader_failed_reason is not None
                                    or not _SIGINT_WAKEUP_HUB.c_wakeup_live
                                ):
                                    raise RuntimeError(
                                        self._reader_failed_reason
                                        or "SIGINT wakeup reader stopped during bridge arming"
                                    )
                                self._phase = "armed"
                                self._armed = True
                                pending = min(self._pending_arming_wakeups, 2)
                                self._pending_arming_wakeups = 0
                                for _ in range(pending):
                                    self._deliver_token_wakeup()
                            if enter_sigint.active and not enter_sigint.nested:
                                _SIGINT_DEFER_DEPTH = 0
                                _SIGINT_DEFER_PREV_HANDLER = None
                                _SIGINT_DEFER_RECEIVED = False
                                enter_sigint.ownership_transferred = True
                            return self
                except BaseException:
                    self._cleanup_resources(
                        is_rollback=True,
                        restore_signal=installed_bridge_handler,
                        restore_handler_override=(
                            defer_handler_during_entry
                            if (
                                enter_sigint.active
                                and not enter_sigint.nested
                                and not enter_sigint.ownership_transferred
                            )
                            else None
                        ),
                    )
                    raise
            assert replay_sigint is not None
            replay_sigint.replay_deferred()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        if self._delegated_to_outer:
            self._delegated_to_outer = False
            return
        self._cleanup_resources()


@dataclass(frozen=True)
class ShutdownReport:
    """Auditable verification result from verified_safe_shutdown()."""

    confirmed_safe: bool
    reason: str
    steps_executed: tuple[str, ...] = field(default_factory=tuple)
    lop_response: str | None = None
    wz_response: str | None = None
    err_response: str | None = None
    errors: tuple[str, ...] = field(default_factory=tuple)
    abort_escalated_to_device_clear: bool = False
    abort_latency_s: float | None = None
    disconnect_verified: bool | None = None
    transition_errors: tuple[str, ...] = field(default_factory=tuple)
    failed_attempts: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    latch_error: str | None = None
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "confirmed_safe": self.confirmed_safe,
            "reason": self.reason,
            "steps_executed": list(self.steps_executed),
            "lop_response": self.lop_response,
            "wz_response": self.wz_response,
            "err_response": self.err_response,
            "errors": list(self.errors),
            "abort_escalated_to_device_clear": self.abort_escalated_to_device_clear,
            "abort_latency_s": self.abort_latency_s,
            "disconnect_verified": self.disconnect_verified,
            "transition_errors": list(self.transition_errors),
            "failed_attempts": [dict(a) for a in self.failed_attempts],
            "latch_error": self.latch_error,
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShutdownReport:
        if not isinstance(data, dict):
            raise ValueError(f"last_report must be an object, got {type(data).__name__}")
        steps_raw = data.get("steps_executed")
        if steps_raw is None:
            steps_executed: tuple[str, ...] = ()
        elif isinstance(steps_raw, (list, tuple)):
            steps_executed = tuple(str(s) for s in steps_raw)
        else:
            raise ValueError(
                f"last_report.steps_executed must be a list or null, got {type(steps_raw).__name__}"
            )
        errors_raw = data.get("errors")
        if errors_raw is None:
            errors: tuple[str, ...] = ()
        elif isinstance(errors_raw, (list, tuple)):
            errors = tuple(str(e) for e in errors_raw)
        else:
            raise ValueError(
                f"last_report.errors must be a list or null, got {type(errors_raw).__name__}"
            )
        lat = data.get("abort_latency_s")
        if lat is None:
            abort_latency_s: float | None = None
        elif (
            isinstance(lat, bool)
            or not isinstance(lat, (int, float))
            or not math.isfinite(float(lat))
        ):
            raise ValueError(
                f"last_report.abort_latency_s must be finite or null, got {lat!r}"
            )
        else:
            abort_latency_s = float(lat)
        disc_raw = data.get("disconnect_verified")
        if disc_raw is None:
            disconnect_verified: bool | None = None
        elif isinstance(disc_raw, bool):
            disconnect_verified = disc_raw
        else:
            raise ValueError(
                f"last_report.disconnect_verified must be a bool or null, got "
                f"{type(disc_raw).__name__}"
            )
        trans_raw = data.get("transition_errors")
        if trans_raw is None:
            transition_errors: tuple[str, ...] = ()
        elif isinstance(trans_raw, (list, tuple)):
            transition_errors = tuple(str(e) for e in trans_raw)
        else:
            raise ValueError(
                f"last_report.transition_errors must be a list or null, got "
                f"{type(trans_raw).__name__}"
            )
        attempts_raw = data.get("failed_attempts")
        if attempts_raw is None:
            failed_attempts: tuple[dict[str, Any], ...] = ()
        elif isinstance(attempts_raw, (list, tuple)):
            parsed_attempts: list[dict[str, Any]] = []
            for item in attempts_raw:
                if not isinstance(item, dict):
                    raise ValueError(
                        f"last_report.failed_attempts entries must be objects, got "
                        f"{type(item).__name__}"
                    )
                parsed_attempts.append(dict(item))
            failed_attempts = tuple(parsed_attempts)
        else:
            raise ValueError(
                f"last_report.failed_attempts must be a list or null, got "
                f"{type(attempts_raw).__name__}"
            )
        latch_err_raw = data.get("latch_error")
        if latch_err_raw is not None and not isinstance(latch_err_raw, str):
            raise ValueError(
                f"last_report.latch_error must be a string or null, got "
                f"{type(latch_err_raw).__name__}"
            )
        return cls(
            confirmed_safe=bool(data.get("confirmed_safe", False)),
            reason=str(data.get("reason", "")),
            steps_executed=steps_executed,
            lop_response=data.get("lop_response"),
            wz_response=data.get("wz_response"),
            err_response=data.get("err_response"),
            errors=errors,
            abort_escalated_to_device_clear=bool(
                data.get("abort_escalated_to_device_clear", False)
            ),
            abort_latency_s=abort_latency_s,
            disconnect_verified=disconnect_verified,
            transition_errors=transition_errors,
            failed_attempts=failed_attempts,
            latch_error=latch_err_raw,
            timestamp_utc=str(data.get("timestamp_utc") or datetime.now(timezone.utc).isoformat()),
        )


def format_latch_persistence_error(exc: BaseException | str) -> str:
    """Format a safety latch storage/cleanup failure without duplicate prefixes."""
    raw = str(exc)
    if "safety latch persistence" in raw.lower():
        return raw
    return f"Safety latch persistence failed: {raw}"


def annotate_shutdown_report_latch_error(
    report: ShutdownReport,
    exc: BaseException | str,
    *,
    raw_latch_error: str | None = None,
) -> ShutdownReport:
    """Return a non-safe copy of ``report`` recording a latch storage/cleanup error."""
    detail = str(exc) if raw_latch_error is None else raw_latch_error
    latch_msg = format_latch_persistence_error(detail if raw_latch_error is None else exc)
    prev_latch = report.latch_error
    if prev_latch and detail and detail not in prev_latch:
        combined_latch_error: str | None = f"{prev_latch}; {detail}"
    else:
        combined_latch_error = prev_latch or (detail or None)
    return replace(
        report,
        confirmed_safe=False,
        latch_error=combined_latch_error,
        errors=tuple(dict.fromkeys((*report.errors, latch_msg))),
    )


@dataclass(frozen=True)
class SafetyLatchSnapshot:
    """Atomic point-in-time view of SafetyLatch state from a single disk sync."""

    state: SafetyState
    last_report: ShutdownReport | None
    fault_reason: str | None


def attach_exception_note(exc: BaseException, note: str) -> None:
    """Attach a diagnostic note without altering exception type or message."""
    if hasattr(exc, "add_note"):
        exc.add_note(note)  # type: ignore[attr-defined]
        return
    existing = list(getattr(exc, "__notes__", ()))
    existing.append(note)
    try:
        setattr(exc, "__notes__", existing)
    except Exception:
        pass


def _normalize_latch_resource(resource: str) -> str:
    return canonicalize_resource_name(resource.strip() or "default")


def _extract_marker_identity(raw: dict[str, Any]) -> tuple[tuple[str, ...], set[str]]:
    """Extract authoritative concrete VISA address(es) and non-concrete aliases from marker JSON."""
    concrete_values: list[str] = []
    nonconcrete: set[str] = set()
    for key_field in ("normalized_resource", "resource"):
        val = raw.get(key_field)
        if isinstance(val, str) and val.strip():
            if is_concrete_visa_resource(val):
                canon = canonicalize_resource_name(val)
                if canon not in concrete_values:
                    concrete_values.append(canon)
            else:
                nonconcrete.add(raw_legacy_resource_key(val))
    raw_aliases = raw.get("aliases")
    if isinstance(raw_aliases, list):
        for entry in raw_aliases:
            if isinstance(entry, str) and entry.strip() and not is_concrete_visa_resource(entry):
                nonconcrete.add(raw_legacy_resource_key(entry))
    return tuple(concrete_values), nonconcrete


def _describe_marker(path: Path, raw: dict[str, Any] | None) -> str:
    """Return human-readable description of a persisted latch marker file."""
    if raw is None:
        return f"{path.name} (unreadable)"
    concrete_values, _ = _extract_marker_identity(raw)
    if concrete_values:
        label = ", ".join(concrete_values)
    else:
        label = str(raw.get("normalized_resource") or raw.get("resource") or path.name)
    return f"{label} ({path.name})"


def default_state_root() -> Path:
    """Return base directory for persisted PyVAR3 safety latches and resource locks."""
    override = os.environ.get("PYVAR3_STATE_DIR", "").strip()
    if override:
        return Path(override)
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state"))
    return base / "pyvar3"


def default_latch_dir() -> Path:
    """Return directory for persisted per-resource safety latch fault files."""
    return default_state_root() / "safety_latches"


def _fsync_directory(directory: Path) -> bool | None:
    """Flush directory metadata. False means missing/read-only; None means unsupported."""
    if os.name == "nt":
        return None
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(directory, flags)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.EROFS):
            return False
        if exc.errno in (errno.EINVAL, errno.EBADF, errno.EOPNOTSUPP):
            return None
        raise
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno == errno.EROFS:
            return False
        if exc.errno in (errno.EINVAL, errno.EBADF, errno.EOPNOTSUPP):
            return None
        raise
    finally:
        os.close(fd)
    return True


_CONFIRMED_DURABLE_DIRS_LOCK = threading.Lock()
_CONFIRMED_DURABLE_DIRS: set[tuple[str, int, int]] = set()
_CONFIRMED_DURABLE_LINKS: set[tuple[tuple[str, int, int], tuple[str, int, int]]] = set()
_INACCESSIBLE_ANCESTOR_DIRS: set[tuple[str, int, int]] = set()


def _dir_sync_key(directory: Path) -> str:
    return os.path.realpath(str(directory))


def _dir_identity(directory: Path) -> tuple[str, int, int] | None:
    key = _dir_sync_key(directory)
    try:
        st = os.stat(key)
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode):
        return None
    return (key, int(st.st_dev), int(st.st_ino))


def _invalidate_dir_confirmed(directory: Path) -> None:
    key = _dir_sync_key(directory)
    with _CONFIRMED_DURABLE_DIRS_LOCK:
        for entry in [e for e in _CONFIRMED_DURABLE_DIRS if e[0] == key]:
            _CONFIRMED_DURABLE_DIRS.discard(entry)


def _invalidate_dir_link_confirmed(parent: Path, child: Path | None = None) -> None:
    p_key = _dir_sync_key(parent)
    c_key = _dir_sync_key(child) if child is not None else None
    with _CONFIRMED_DURABLE_DIRS_LOCK:
        for link in [
            lk
            for lk in _CONFIRMED_DURABLE_LINKS
            if lk[0][0] == p_key and (c_key is None or lk[1][0] == c_key)
        ]:
            _CONFIRMED_DURABLE_LINKS.discard(link)


def _mark_dir_confirmed(directory: Path) -> None:
    ident = _dir_identity(directory)
    if ident is None:
        return
    with _CONFIRMED_DURABLE_DIRS_LOCK:
        _CONFIRMED_DURABLE_DIRS.add(ident)


def _mark_dir_link_confirmed(parent: Path, child: Path) -> None:
    p_ident = _dir_identity(parent)
    c_ident = _dir_identity(child)
    if p_ident is None or c_ident is None:
        return
    with _CONFIRMED_DURABLE_DIRS_LOCK:
        _CONFIRMED_DURABLE_LINKS.add((p_ident, c_ident))


def _has_unconfirmed_ancestor_dir_sync(directory: Path) -> bool:
    if os.name == "nt":
        return False
    cur = Path(directory)
    if not cur.is_absolute():
        cur = Path(os.path.abspath(str(cur)))
    with _CONFIRMED_DURABLE_DIRS_LOCK:
        confirmed_dirs = _CONFIRMED_DURABLE_DIRS
        confirmed_links = _CONFIRMED_DURABLE_LINKS
        inaccessible = _INACCESSIBLE_ANCESTOR_DIRS
        cur_ident = _dir_identity(cur)
        if cur_ident is None or (
            cur_ident not in confirmed_dirs and cur_ident not in inaccessible
        ):
            return True
        child = cur
        while True:
            parent = child.parent
            if parent == child:
                return False
            p_ident = _dir_identity(parent)
            c_ident = _dir_identity(child)
            if p_ident is None or c_ident is None:
                return True
            if (p_ident, c_ident) not in confirmed_links and p_ident not in inaccessible:
                return True
            child = parent


def _mkdir_durable(
    directory: Path,
    *,
    exist_ok: bool = True,
    fsync_dir: Callable[[Path], None] | None = None,
) -> None:
    """Create a directory and fsync unconfirmed parent->child directory links top-down."""
    sync = _fsync_directory if fsync_dir is None else fsync_dir
    target = Path(directory)
    abs_target = target if target.is_absolute() else Path(os.path.abspath(str(target)))
    missing: list[Path] = []
    cur = abs_target
    while not cur.exists():
        missing.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    try:
        target.mkdir(parents=True, exist_ok=exist_ok)
    except BaseException:
        for created in reversed(missing):
            if created.exists():
                parent = created.parent
                if parent != created:
                    _invalidate_dir_confirmed(parent)
                    _invalidate_dir_link_confirmed(parent, created)
        raise

    required_parents: set[str] = set()
    for created in reversed(missing):
        parent = created.parent
        if parent != created:
            _invalidate_dir_confirmed(parent)
            _invalidate_dir_link_confirmed(parent, created)
            required_parents.add(_dir_sync_key(parent))

    if os.name == "nt" and fsync_dir is None:
        return

    top_sync_dir = abs_target.parent if abs_target.parent != abs_target else abs_target
    required_parents.add(_dir_sync_key(top_sync_dir))

    chain: list[Path] = []
    cur = abs_target
    while True:
        chain.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    chain.reverse()

    if len(chain) == 1:
        root_dir = chain[0]
        r_ident = _dir_identity(root_dir)
        with _CONFIRMED_DURABLE_DIRS_LOCK:
            confirmed = r_ident is not None and r_ident in _CONFIRMED_DURABLE_DIRS
        if not confirmed:
            sync(root_dir)
            _mark_dir_confirmed(root_dir)
        return

    seen_links: set[tuple[str, str]] = set()
    for anc, child in zip(chain[:-1], chain[1:]):
        p_key = _dir_sync_key(anc)
        c_key = _dir_sync_key(child)
        link_key = (p_key, c_key)
        if link_key in seen_links:
            continue
        seen_links.add(link_key)
        p_ident = _dir_identity(anc)
        c_ident = _dir_identity(child)
        with _CONFIRMED_DURABLE_DIRS_LOCK:
            already_confirmed = (
                p_ident is not None
                and c_ident is not None
                and (
                    (p_ident, c_ident) in _CONFIRMED_DURABLE_LINKS
                    or (
                        p_key not in required_parents
                        and p_ident in _INACCESSIBLE_ANCESTOR_DIRS
                    )
                )
            )
        if already_confirmed:
            continue
        try:
            sync(anc)
        except OSError as exc:
            if (
                exc.errno in (errno.EACCES, errno.EPERM)
                and p_key not in required_parents
                and p_ident is not None
            ):
                with _CONFIRMED_DURABLE_DIRS_LOCK:
                    _INACCESSIBLE_ANCESTOR_DIRS.add(p_ident)
                continue
            raise
        _mark_dir_link_confirmed(anc, child)


class SafetyLatch:
    """Persistent per-resource safety latch blocking runs after an unconfirmed shutdown.

    A durable marker is written to disk BEFORE enabling any SMU output (`CN`/`DV`) so
    abrupt termination (`SIGKILL`, crash, power loss) forces the next process into
    `UNKNOWN_OUTPUT_STATE` until verified shutdown or explicit operator recovery.

    Note: A software latch and software abort are NOT substitutes for a physical
    hardware interlock or emergency power cutoff.
    """

    def __init__(
        self,
        resource: str = "default",
        *,
        state_dir: str | Path | None = None,
        persist: bool = True,
    ) -> None:
        self.resource = resource
        res_nonempty = resource.strip() or "default"
        self._normalized_resource = _normalize_latch_resource(res_nonempty)
        self._legacy_raw_key = raw_legacy_resource_key(res_nonempty)
        self._aliases: frozenset[str] = (
            frozenset({self._legacy_raw_key})
            if self._legacy_raw_key != self._normalized_resource
            else frozenset()
        )
        self._persist = persist
        self._owner_id = uuid.uuid4().hex
        self._latch_root: Path | None = None
        self._latch_file: Path | None = None
        if persist:
            root = Path(state_dir) if state_dir is not None else default_latch_dir()
            self._latch_root = root
            self._latch_file = root / f"{resource_digest(self._normalized_resource)}.json"

        self._lock = threading.Lock()
        self._state = SafetyState.SAFE
        self._last_report: ShutdownReport | None = None
        self._fault_reason: str | None = None
        self._unpersisted_fault_reason: str | None = None
        self._unpersisted_report: ShutdownReport | None = None
        self._energized_marker_durable = False
        self._energized_marker_stat: tuple[int, int] | None = None
        self._has_unconfirmed_energized_marker = False
        self._marker_clear_pending = False
        self._audit_log: list[str] = []
        self._sync_from_disk_locked()

    @property
    def normalized_resource(self) -> str:
        with self._lock:
            return self._normalized_resource

    @property
    def has_concrete_identity(self) -> bool:
        with self._lock:
            return is_concrete_visa_resource(self._normalized_resource)

    def _self_concrete_locked(self) -> str | None:
        if is_concrete_visa_resource(self._normalized_resource):
            return self._normalized_resource
        return None

    def _self_nonconcrete_aliases_locked(self) -> set[str]:
        return {
            k
            for k in (self._normalized_resource, self._legacy_raw_key, *self._aliases)
            if k and not is_concrete_visa_resource(k)
        }

    def bind_canonical_resource(
        self,
        canonical_resource: str,
        *,
        aliases: frozenset[str] = frozenset(),
    ) -> None:
        """Bind latch to resolved canonical resource identity (e.g. after VISA alias lookup)."""
        with self._lock:
            canon = canonicalize_resource_name(canonical_resource)
            canon_is_concrete = is_concrete_visa_resource(canon)
            raw_candidates = set(self._aliases) | set(aliases)
            if self._normalized_resource != canon and not is_concrete_visa_resource(
                self._normalized_resource
            ):
                raw_candidates.add(self._normalized_resource)

            # Never retain a conflicting concrete VISA address inside self._aliases.
            filtered: set[str] = set()
            for entry in raw_candidates:
                stripped_entry = entry.strip()
                if not stripped_entry:
                    continue
                if not is_concrete_visa_resource(stripped_entry):
                    filtered.add(raw_legacy_resource_key(stripped_entry))
                elif canon_is_concrete and canonicalize_resource_name(stripped_entry) == canon:
                    legacy_key = raw_legacy_resource_key(stripped_entry)
                    if legacy_key != canon:
                        filtered.add(legacy_key)
            filtered.discard(canon)

            if self._normalized_resource != canon and self._unpersisted_report is None:
                self._last_report = None
            self._normalized_resource = canon
            self._aliases = frozenset(filtered)
            if self._persist and self._latch_root is not None:
                new_latch_file = self._latch_root / f"{resource_digest(canon)}.json"
                if new_latch_file != self._latch_file:
                    self._energized_marker_durable = False
                    self._energized_marker_stat = None
                    self._has_unconfirmed_energized_marker = False
                self._latch_file = new_latch_file
            self._sync_from_disk_locked()

    def _matches_for_blocking_locked(
        self,
        path: Path,
        raw: dict[str, Any] | None,
        parse_err: str | None,
    ) -> bool:
        """Return True if a persisted marker should block energization for this latch."""
        self_is_sim = is_sim_resource(self._normalized_resource)
        if parse_err is not None or raw is None:
            return (path == self._latch_file) if self_is_sim else True

        concrete_values, marker_nonconcrete = _extract_marker_identity(raw)
        if len(concrete_values) > 1:
            return (path == self._latch_file) if self_is_sim else True

        marker_concrete = concrete_values[0] if len(concrete_values) == 1 else None
        if marker_concrete is None:
            return (path == self._latch_file) if self_is_sim else True

        self_concrete = self._self_concrete_locked()
        if self_concrete is not None:
            return marker_concrete == self_concrete or path == self._latch_file

        self_nonconcrete = self._self_nonconcrete_aliases_locked()
        return path == self._latch_file or bool(self_nonconcrete & marker_nonconcrete)

    def _can_clear_marker_locked(
        self,
        path: Path,
        raw: dict[str, Any] | None,
        parse_err: str | None,
        *,
        explicit_offline: bool,
    ) -> bool:
        """Return True only when recovery is unambiguously scoped to clear this marker."""
        self_concrete = self._self_concrete_locked()
        explicit_raw_key = self._legacy_raw_key
        explicit_raw_is_concrete = is_concrete_visa_resource(explicit_raw_key)
        concrete_spelling_digests = {
            f"{resource_digest(k)}.json"
            for k in (self._normalized_resource, self._legacy_raw_key, *self._aliases)
            if (
                self_concrete is not None
                and is_concrete_visa_resource(k)
                and canonicalize_resource_name(k) == self_concrete
            )
        }

        if parse_err is not None or raw is None:
            if path == self._latch_file or path.name in concrete_spelling_digests:
                return True
            return explicit_offline and path.name == f"{resource_digest(explicit_raw_key)}.json"

        concrete_values, marker_nonconcrete = _extract_marker_identity(raw)
        if len(concrete_values) > 1:
            return bool(explicit_offline and path == self._latch_file)

        marker_concrete = concrete_values[0] if len(concrete_values) == 1 else None

        # Cases 1 & 2: both sides carry concrete VISA addresses -> must match identically.
        if self_concrete is not None and marker_concrete is not None:
            return marker_concrete == self_concrete

        # Case 3: concrete latch vs unresolved alias marker -> preserve during live shutdown;
        # clear offline only if caller explicitly named that unresolved non-concrete alias.
        if self_concrete is not None and marker_concrete is None:
            if not explicit_offline:
                return False
            return (not explicit_raw_is_concrete) and (explicit_raw_key in marker_nonconcrete)

        # Case 4: unresolved latch vs concrete marker -> never clear a concrete instrument's
        # marker from an unresolved alias.
        if self_concrete is None and marker_concrete is not None:
            return False

        # Case 5: neither side has a concrete VISA address.
        if path == self._latch_file:
            return True
        return (
            explicit_offline
            and (not explicit_raw_is_concrete)
            and (explicit_raw_key in marker_nonconcrete)
        )

    def _matching_disk_markers_locked(
        self,
    ) -> list[tuple[Path, dict[str, Any] | None, str | None]]:
        if not self._persist or self._latch_file is None or self._latch_root is None:
            return []
        has_self_latch = False
        other_entries: list[Path] = []
        try:
            with os.scandir(self._latch_root) as it:
                for entry in it:
                    if not entry.name.endswith(".json"):
                        continue
                    entry_path = self._latch_root / entry.name
                    if entry_path == self._latch_file:
                        has_self_latch = True
                    else:
                        other_entries.append(entry_path)
        except FileNotFoundError as scan_exc:
            try:
                os.lstat(self._latch_root)
            except FileNotFoundError:
                return []
            raise scan_exc

        candidates: list[Path] = []
        if has_self_latch:
            candidates.append(self._latch_file)
        candidates.extend(sorted(other_entries))

        matched: list[tuple[Path, dict[str, Any] | None, str | None]] = []
        for path in candidates:
            raw: dict[str, Any] | None = None
            parse_err: str | None = None
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise ValueError("Latch file JSON root is not an object")
                raw = loaded
            except Exception as exc:
                parse_err = str(exc)

            if self._matches_for_blocking_locked(path, raw, parse_err):
                matched.append((path, raw, parse_err))
        return matched

    def _restore_unpersisted_fault_locked(self) -> bool:
        if self._unpersisted_fault_reason is None:
            return False
        self._state = SafetyState.UNKNOWN_OUTPUT_STATE
        self._fault_reason = self._unpersisted_fault_reason
        if self._unpersisted_report is not None or self._last_report is not None:
            self._last_report = self._unpersisted_report
        return True

    def _sync_from_disk_locked(self) -> None:
        if not self._persist or self._latch_file is None:
            return
        try:
            markers = self._matching_disk_markers_locked()
        except OSError as exc:
            self._state = SafetyState.UNKNOWN_OUTPUT_STATE
            if self._restore_unpersisted_fault_locked():
                return
            self._last_report = None
            self._fault_reason = (
                f"Failed reading safety latch state for {self.resource!r} "
                f"({self._latch_root}): {exc}"
            )
            return
        if not markers:
            self._energized_marker_durable = False
            self._energized_marker_stat = None
            self._has_unconfirmed_energized_marker = False
            if self._restore_unpersisted_fault_locked():
                return
            if self._state == SafetyState.UNKNOWN_OUTPUT_STATE:
                self._state = SafetyState.SAFE
                self._fault_reason = None
            return

        active_owner_only = True
        for path, raw, parse_err in markers:
            if parse_err is not None or raw is None:
                self._state = SafetyState.UNKNOWN_OUTPUT_STATE
                if self._restore_unpersisted_fault_locked():
                    return
                self._last_report = None
                self._fault_reason = f"Corrupt safety latch file {path}: {parse_err}"
                return
            concrete_values, _ = _extract_marker_identity(raw)
            if len(concrete_values) > 1:
                self._state = SafetyState.UNKNOWN_OUTPUT_STATE
                if self._restore_unpersisted_fault_locked():
                    return
                self._last_report = None
                self._fault_reason = (
                    f"Corrupt safety latch file {path}: conflicting concrete addresses "
                    f"{', '.join(concrete_values)}"
                )
                return
            marker_concrete = concrete_values[0] if len(concrete_values) == 1 else None
            disk_state = str(raw.get("state") or "")
            disk_owner = raw.get("owner_id")
            disk_pid = raw.get("pid")
            is_this_owner = (
                path == self._latch_file
                and disk_state == SafetyState.ENERGIZED.value
                and disk_owner == self._owner_id
                and disk_pid == os.getpid()
            )
            if not is_this_owner:
                active_owner_only = False
                self._state = SafetyState.UNKNOWN_OUTPUT_STATE
                if self._restore_unpersisted_fault_locked():
                    return
                if marker_concrete is None and path != self._latch_file:
                    alias_label = str(
                        raw.get("normalized_resource") or raw.get("resource") or path.name
                    )
                    orig_reason = str(raw.get("fault_reason") or "Unverified previous shutdown")
                    self._last_report = None
                    self._fault_reason = (
                        f"Unresolved safety latch marker {alias_label} ({path.name}): "
                        f"{orig_reason}. Verify hardware is OFF and reconcile via "
                        f'`pyvar3 safe-shutdown --resource {alias_label} '
                        f'--acknowledge-offline-note "<note>"`'
                    )
                    return
                if disk_state == SafetyState.ENERGIZED.value:
                    self._fault_reason = str(
                        raw.get("fault_reason")
                        or (
                            f"Previous session (pid={disk_pid}) left outputs energized "
                            "without verified safe shutdown"
                        )
                    )
                else:
                    self._fault_reason = str(
                        raw.get("fault_reason") or "Unverified previous shutdown"
                    )
                if isinstance(raw.get("last_report"), dict):
                    try:
                        self._last_report = ShutdownReport.from_dict(raw["last_report"])
                    except Exception as exc:
                        self._last_report = None
                        self._fault_reason = (
                            f"Corrupt safety latch file {path} (invalid last_report): {exc}"
                        )
                else:
                    self._last_report = None
                return

        if active_owner_only:
            if self._restore_unpersisted_fault_locked():
                return
            if self._energized_marker_durable:
                self._state = SafetyState.ENERGIZED
                self._fault_reason = None
            else:
                self._has_unconfirmed_energized_marker = True
                if self._state == SafetyState.ENERGIZED:
                    self._state = SafetyState.SAFE
                self._fault_reason = None

    def _persist_state_locked(self, state: SafetyState, reason: str | None) -> None:
        if not self._persist or self._latch_file is None:
            return
        tmp: Path | None = None
        if state == SafetyState.ENERGIZED:
            self._energized_marker_durable = False
            self._energized_marker_stat = None
        else:
            self._energized_marker_durable = False
            self._energized_marker_stat = None
            self._has_unconfirmed_energized_marker = False
        try:
            _mkdir_durable(self._latch_file.parent, exist_ok=True)
            payload = {
                "resource": self.resource,
                "normalized_resource": self._normalized_resource,
                "canonical_resolved": is_concrete_visa_resource(self._normalized_resource),
                "aliases": sorted(self._aliases),
                "state": state.value,
                "owner_id": self._owner_id,
                "pid": os.getpid(),
                "fault_reason": reason,
                "last_report": self._last_report.to_dict() if self._last_report else None,
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            }
            tmp = self._latch_file.with_name(f".{self._latch_file.name}.{uuid.uuid4().hex[:8]}.tmp")
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                f.write(json.dumps(payload, indent=2, ensure_ascii=False))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._latch_file)
            tmp = None
            if state == SafetyState.ENERGIZED:
                self._has_unconfirmed_energized_marker = True
            _invalidate_dir_confirmed(self._latch_file.parent)
            _fsync_directory(self._latch_file.parent)
            _mark_dir_confirmed(self._latch_file.parent)
            if state == SafetyState.ENERGIZED:
                st = os.stat(self._latch_file)
                self._energized_marker_durable = True
                self._energized_marker_stat = (st.st_dev, st.st_ino)
                self._has_unconfirmed_energized_marker = False
        except OSError as exc:
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise SafetyLatchError(
                f"Failed persisting safety marker ({state.value}) for {self.resource!r}: {exc}"
            ) from exc

    def _sync_marker_clear_locked(self, *, explicit_offline: bool = False) -> None:
        # All matching markers live directly in this directory. A previous attempt
        # may have unlinked some or all of them before failing to sync the removal.
        # An empty scan on retry is therefore not evidence of a durable clear.
        assert self._latch_file is not None
        directory = self._latch_file.parent
        try:
            _invalidate_dir_confirmed(directory)
            synced = _fsync_directory(directory)
            # A fresh offline caller has no history and cannot distinguish an
            # unused directory from one with an unflushed unlink. Windows keeps
            # its existing behavior because it does not support this POSIX sync.
            if explicit_offline and os.name != "nt" and synced is not True:
                raise SafetyLatchError(
                    f"Offline recovery durability unconfirmed for {directory}: directory "
                    "sync unavailable. Restore the original latch storage and retry."
                )
            if synced is False:
                if self._marker_clear_pending:
                    raise SafetyLatchError(
                        f"Failed syncing safety latch directory {directory}: "
                        "pending marker removal, but directory is missing or read-only"
                    )
                return  # Never-written latch storage need not exist or be writable.
            _mark_dir_confirmed(directory)
            self._marker_clear_pending = False
        except OSError as exc:
            raise SafetyLatchError(
                f"Failed syncing safety latch directory {directory}: {exc}"
            ) from exc

    def _clear_persisted_fault_locked(
        self,
        *,
        explicit_offline: bool = False,
    ) -> list[tuple[Path, dict[str, Any] | None, str | None]]:
        if not self._persist or self._latch_file is None:
            return []
        try:
            markers = self._matching_disk_markers_locked()
            clearable: list[Path] = []
            preserved: list[tuple[Path, dict[str, Any] | None, str | None]] = []
            for path, raw, parse_err in markers:
                if self._can_clear_marker_locked(
                    path, raw, parse_err, explicit_offline=explicit_offline
                ):
                    clearable.append(path)
                else:
                    preserved.append((path, raw, parse_err))

            if not markers:
                try:
                    os.lstat(self._latch_file)
                except FileNotFoundError:
                    pass
                else:
                    clearable.append(self._latch_file)
        except OSError as exc:
            raise SafetyLatchError(
                f"Failed scanning safety latch directory {self._latch_root}: {exc}"
            ) from exc

        for path in clearable:
            self._marker_clear_pending = True
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                raise SafetyLatchError(
                    f"Failed clearing safety latch file {path}: {exc}"
                ) from exc
        self._sync_marker_clear_locked(explicit_offline=explicit_offline)
        if not preserved:
            self._energized_marker_durable = False
            self._energized_marker_stat = None
            self._has_unconfirmed_energized_marker = False
        return preserved

    def snapshot(self) -> SafetyLatchSnapshot:
        """Synchronize once from disk and return an atomic view of latch state."""
        with self._lock:
            self._sync_from_disk_locked()
            return SafetyLatchSnapshot(
                state=self._state,
                last_report=self._last_report,
                fault_reason=self._fault_reason,
            )

    @property
    def state(self) -> SafetyState:
        with self._lock:
            self._sync_from_disk_locked()
            return self._state

    @property
    def in_memory_state(self) -> SafetyState:
        with self._lock:
            return self._state

    def has_in_memory_energized_state(self) -> bool:
        with self._lock:
            return (
                self._state == SafetyState.ENERGIZED
                or self._energized_marker_durable
                or self._has_unconfirmed_energized_marker
            )

    @property
    def last_report(self) -> ShutdownReport | None:
        with self._lock:
            self._sync_from_disk_locked()
            return self._last_report

    @property
    def fault_reason(self) -> str | None:
        with self._lock:
            self._sync_from_disk_locked()
            return self._fault_reason

    def assert_can_energize(self) -> None:
        with self._lock:
            self._sync_from_disk_locked()
            if self._state == SafetyState.UNKNOWN_OUTPUT_STATE:
                raise SafetyLatchError(
                    f"Safety latch for {self.resource!r} is in UNKNOWN_OUTPUT_STATE "
                    f"({self._fault_reason or 'unverified shutdown'}). "
                    f"Run `pyvar3 safe-shutdown --resource {self.resource}` or inspect hardware "
                    "outputs physically before retrying."
                )

    def mark_energized(self) -> None:
        with self._lock:
            self._sync_from_disk_locked()
            if self._state == SafetyState.UNKNOWN_OUTPUT_STATE:
                raise SafetyLatchError(
                    f"Cannot energize {self.resource!r} while latched in UNKNOWN_OUTPUT_STATE"
                )
            marker_missing = False
            marker_durable_ok = (
                self._energized_marker_durable
                and not self._has_unconfirmed_energized_marker
            )
            if self._persist and self._latch_file is not None:
                if _has_unconfirmed_ancestor_dir_sync(self._latch_file.parent):
                    marker_durable_ok = False
                try:
                    st = os.stat(self._latch_file)
                    if not stat.S_ISREG(st.st_mode):
                        raise SafetyLatchError(
                            f"Safety latch path {self._latch_file} is not a regular file"
                        )
                    if (st.st_dev, st.st_ino) != self._energized_marker_stat:
                        marker_durable_ok = False
                except FileNotFoundError:
                    marker_missing = True
                    marker_durable_ok = False
                except OSError as exc:
                    raise SafetyLatchError(
                        f"Failed inspecting safety marker {self._latch_file}: {exc}"
                    ) from exc
            needs_write = (
                self._state != SafetyState.ENERGIZED
                or marker_missing
                or not marker_durable_ok
            )
            if needs_write:
                self._persist_state_locked(
                    SafetyState.ENERGIZED,
                    "Outputs energized; verified safe shutdown pending",
                )
            self._state = SafetyState.ENERGIZED

    def clear_provisional_marker(self) -> None:
        """Remove a provisional current-owner ENERGIZED marker without altering last_report."""
        with self._lock:
            if (
                self._state != SafetyState.ENERGIZED
                and not self._has_unconfirmed_energized_marker
                and not self._marker_clear_pending
            ):
                return
            if self._persist and self._latch_file is not None:
                raw_text: str | None = None
                try:
                    raw_text = self._latch_file.read_text(encoding="utf-8")
                except FileNotFoundError:
                    raw_text = None
                except OSError as exc:
                    raise SafetyLatchError(
                        f"Failed reading provisional safety marker {self._latch_file}: {exc}"
                    ) from exc
                if raw_text is not None:
                    try:
                        loaded = json.loads(raw_text)
                    except Exception:
                        loaded = None
                    if (
                        isinstance(loaded, dict)
                        and loaded.get("state") == SafetyState.ENERGIZED.value
                        and loaded.get("owner_id") == self._owner_id
                        and loaded.get("pid") == os.getpid()
                    ):
                        self._marker_clear_pending = True
                        try:
                            self._latch_file.unlink()
                        except FileNotFoundError:
                            pass
                        except OSError as exc:
                            raise SafetyLatchError(
                                f"Failed clearing provisional safety marker "
                                f"{self._latch_file}: {exc}"
                            ) from exc
                self._sync_marker_clear_locked()
            self._energized_marker_durable = False
            self._energized_marker_stat = None
            self._has_unconfirmed_energized_marker = False
            self._state = SafetyState.SAFE
            self._fault_reason = None
            self._sync_from_disk_locked()

    def record_unpersisted_shutdown_failure(
        self,
        report: ShutdownReport,
        *,
        reason: str | None = None,
    ) -> None:
        """Keep in-memory UNKNOWN_OUTPUT_STATE and report consistent without disk persistence."""
        with self._lock:
            effective = (
                report if not report.confirmed_safe else replace(report, confirmed_safe=False)
            )
            detail = (
                reason
                or effective.latch_error
                or "; ".join(effective.errors)
                or f"Unverified shutdown ({effective.reason})"
            )
            self._last_report = effective
            self._unpersisted_report = effective
            self._state = SafetyState.UNKNOWN_OUTPUT_STATE
            self._fault_reason = detail
            self._unpersisted_fault_reason = detail
            self._audit_log.append(
                f"LATCHED UNKNOWN_OUTPUT_STATE: {detail} @ {effective.timestamp_utc}"
            )

    def invalidate_owner_session(
        self,
        *,
        mark_unknown_reason: str | None = None,
        report: ShutdownReport | None = None,
    ) -> None:
        """Retire current owner_id authority and latch UNKNOWN if outputs may be energized."""
        with self._lock:
            self._owner_id = uuid.uuid4().hex
            was_energized = (
                self._state == SafetyState.ENERGIZED
                or self._energized_marker_durable
                or self._has_unconfirmed_energized_marker
            )
            if mark_unknown_reason is None and not was_energized:
                self._energized_marker_durable = False
                self._energized_marker_stat = None
                self._has_unconfirmed_energized_marker = False
                return
            reason = (
                mark_unknown_reason
                or self._fault_reason
                or (
                    "Instrument session closed while outputs may be energized "
                    "without verified safe shutdown"
                )
            )
            self._energized_marker_durable = False
            self._energized_marker_stat = None
            self._has_unconfirmed_energized_marker = False
            self._state = SafetyState.UNKNOWN_OUTPUT_STATE
            self._fault_reason = reason
            self._unpersisted_fault_reason = reason
            if report is not None:
                effective_rep = (
                    report
                    if not report.confirmed_safe
                    else replace(
                        report,
                        confirmed_safe=False,
                        errors=tuple(dict.fromkeys((*report.errors, reason))),
                    )
                )
                self._last_report = effective_rep
                self._unpersisted_report = effective_rep
            else:
                if self._last_report is not None and self._last_report.confirmed_safe:
                    self._last_report = None
                self._unpersisted_report = self._last_report
            ts = datetime.now(timezone.utc).isoformat()
            self._audit_log.append(f"SESSION_CLOSED_UNVERIFIED ({reason}) @ {ts}")
            try:
                self._persist_state_locked(SafetyState.UNKNOWN_OUTPUT_STATE, reason)
            except SafetyLatchError as exc:
                if (
                    self._last_report is not None
                    and getattr(exc, "shutdown_report", None) is None
                ):
                    try:
                        setattr(exc, "shutdown_report", self._last_report)
                    except Exception:
                        pass
                raise
            self._unpersisted_fault_reason = None
            self._unpersisted_report = None

    def record_shutdown(
        self,
        report: ShutdownReport,
        *,
        defer_log: list[tuple[int, str, tuple[Any, ...]]] | None = None,
    ) -> None:
        pending_logs: list[tuple[int, str, tuple[Any, ...]]] = []
        try:
            with self._lock:
                self._last_report = report
                if report.confirmed_safe:
                    try:
                        preserved = self._clear_persisted_fault_locked(explicit_offline=False)
                    except SafetyLatchError as exc:
                        detail = str(exc)
                        corrected = annotate_shutdown_report_latch_error(report, exc)
                        self._last_report = corrected
                        self._unpersisted_report = corrected
                        self._state = SafetyState.UNKNOWN_OUTPUT_STATE
                        self._fault_reason = detail
                        self._unpersisted_fault_reason = detail
                        self._audit_log.append(
                            f"LATCHED UNKNOWN_OUTPUT_STATE: {detail} @ {report.timestamp_utc}"
                        )
                        try:
                            setattr(exc, "shutdown_report", corrected)
                        except Exception:
                            pass
                        raise
                    self._unpersisted_fault_reason = None
                    self._unpersisted_report = None
                    self._state = SafetyState.SAFE
                    self._fault_reason = None
                    self._sync_from_disk_locked()
                    if preserved or self._state == SafetyState.UNKNOWN_OUTPUT_STATE:
                        preserved_desc = ", ".join(_describe_marker(p, r) for p, r, _ in preserved)
                        target = preserved_desc or self._latch_file
                        detail = (
                            f"Shutdown verified for {self._normalized_resource}, but preserved "
                            f"ambiguous/unresolved safety marker(s): {target}"
                        )
                        self._state = SafetyState.UNKNOWN_OUTPUT_STATE
                        self._fault_reason = detail
                        self._audit_log.append(
                            f"PRESERVED AMBIGUOUS LATCH ({detail}) @ {report.timestamp_utc}"
                        )
                        pending_logs.append(
                            (logging.WARNING, "SafetyLatch for %s: %s", (self.resource, detail))
                        )
                    else:
                        self._state = SafetyState.SAFE
                        self._fault_reason = None
                        self._audit_log.append(f"SAFE: {report.reason} @ {report.timestamp_utc}")
                else:
                    reason = "; ".join(report.errors) or f"Unverified shutdown ({report.reason})"
                    # Latch in memory FIRST so failed writes keep same-backend retries blocked.
                    self._fault_reason = reason
                    self._state = SafetyState.UNKNOWN_OUTPUT_STATE
                    self._unpersisted_fault_reason = reason
                    self._unpersisted_report = report
                    self._audit_log.append(
                        f"LATCHED UNKNOWN_OUTPUT_STATE: {reason} @ {report.timestamp_utc}"
                    )
                    pending_logs.append(
                        (
                            logging.CRITICAL,
                            "SafetyLatch for %s latched in UNKNOWN_OUTPUT_STATE: %s",
                            (self.resource, reason),
                        )
                    )
                    try:
                        self._persist_state_locked(SafetyState.UNKNOWN_OUTPUT_STATE, reason)
                    except SafetyLatchError as exc:
                        corrected = annotate_shutdown_report_latch_error(report, exc)
                        self._last_report = corrected
                        self._unpersisted_report = corrected
                        combined_reason = "; ".join(corrected.errors)
                        self._fault_reason = combined_reason
                        self._unpersisted_fault_reason = combined_reason
                        self._audit_log.append(
                            f"LATCH_PERSIST_ERROR: {exc} @ {report.timestamp_utc}"
                        )
                        try:
                            setattr(exc, "shutdown_report", corrected)
                        except Exception:
                            pass
                        raise
                    self._unpersisted_fault_reason = None
                    self._unpersisted_report = None
        finally:
            if pending_logs:
                if defer_log is not None:
                    defer_log.extend(pending_logs)
                else:
                    for level, msg, args in pending_logs:
                        logger.log(level, msg, *args)

    def acknowledge_recovery(self, operator_note: str) -> None:
        """Acknowledge inspected outputs and confirm persistent latch removal on POSIX."""
        note = operator_note.strip()
        if not note:
            raise ValueError("Operator recovery note must be non-empty")
        with self._lock:
            try:
                preserved = self._clear_persisted_fault_locked(explicit_offline=True)
            except SafetyLatchError as exc:
                detail = str(exc)
                self._state = SafetyState.UNKNOWN_OUTPUT_STATE
                self._fault_reason = detail
                self._unpersisted_fault_reason = detail
                if self._last_report is not None and self._last_report.confirmed_safe:
                    self._last_report = None
                self._unpersisted_report = self._last_report
                raise
            self._unpersisted_fault_reason = None
            self._unpersisted_report = None
            self._state = SafetyState.SAFE
            self._fault_reason = None
            self._sync_from_disk_locked()
            if preserved or self._state == SafetyState.UNKNOWN_OUTPUT_STATE:
                preserved_desc = ", ".join(_describe_marker(p, r) for p, r, _ in preserved)
                detail = (
                    f"Cannot auto-clear preserved safety marker(s) for {self.resource!r}: "
                    f"{preserved_desc or self._latch_file}. Target the concrete canonical VISA "
                    "address or explicit alias directly to acknowledge recovery."
                )
                self._state = SafetyState.UNKNOWN_OUTPUT_STATE
                self._fault_reason = detail
                raise SafetyLatchError(detail)
            self._state = SafetyState.SAFE
            self._fault_reason = None
            ts = datetime.now(timezone.utc).isoformat()
            self._audit_log.append(f"OPERATOR_RECOVERY ({note}) @ {ts}")
            logger.warning(
                "SafetyLatch for %s manually cleared by operator: %s", self.resource, note
            )
