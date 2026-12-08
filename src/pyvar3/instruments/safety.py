"""Safety latch, shutdown reporting, and acquisition cancellation primitives (Issue #5)."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from pyvar3.exceptions import SafetyLatchError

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

    def request_stop_after_curve(self, reason: str = "Operator requested stop after curve") -> None:
        with self._lock:
            if self._mode == CancelMode.NONE:
                self._mode = CancelMode.STOP_AFTER_CURVE
                self._reason = reason
                self._event.set()

    def request_active_abort(self, reason: str = "Operator requested active abort") -> None:
        with self._lock:
            self._mode = CancelMode.ACTIVE_ABORT
            self._reason = reason
            self._event.set()

    def wait(self, timeout_s: float) -> bool:
        return self._event.wait(timeout=timeout_s)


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
            "timestamp_utc": self.timestamp_utc,
        }


class SafetyLatch:
    """Process-local safety latch blocking runs after an unconfirmed shutdown.

    Note: A software latch and software abort are NOT substitutes for a physical
    hardware interlock or emergency power cutoff.
    """

    def __init__(self, resource: str = "default") -> None:
        self.resource = resource
        self._lock = threading.Lock()
        self._state = SafetyState.SAFE
        self._last_report: ShutdownReport | None = None
        self._fault_reason: str | None = None
        self._audit_log: list[str] = []

    @property
    def state(self) -> SafetyState:
        with self._lock:
            return self._state

    @property
    def last_report(self) -> ShutdownReport | None:
        with self._lock:
            return self._last_report

    @property
    def fault_reason(self) -> str | None:
        with self._lock:
            return self._fault_reason

    def assert_can_energize(self) -> None:
        with self._lock:
            if self._state == SafetyState.UNKNOWN_OUTPUT_STATE:
                raise SafetyLatchError(
                    f"Safety latch for {self.resource!r} is in UNKNOWN_OUTPUT_STATE "
                    f"({self._fault_reason or 'unverified shutdown'}). "
                    "Inspect hardware outputs physically and call acknowledge_recovery() "
                    "before retrying."
                )

    def mark_energized(self) -> None:
        with self._lock:
            if self._state == SafetyState.UNKNOWN_OUTPUT_STATE:
                raise SafetyLatchError(
                    f"Cannot energize {self.resource!r} while latched in UNKNOWN_OUTPUT_STATE"
                )
            self._state = SafetyState.ENERGIZED

    def record_shutdown(self, report: ShutdownReport) -> None:
        with self._lock:
            self._last_report = report
            if report.confirmed_safe:
                self._state = SafetyState.SAFE
                self._fault_reason = None
                self._audit_log.append(f"SAFE: {report.reason} @ {report.timestamp_utc}")
            else:
                self._state = SafetyState.UNKNOWN_OUTPUT_STATE
                self._fault_reason = (
                    "; ".join(report.errors) or f"Unverified shutdown ({report.reason})"
                )
                self._audit_log.append(
                    f"LATCHED UNKNOWN_OUTPUT_STATE: {self._fault_reason} @ {report.timestamp_utc}"
                )
                logger.critical(
                    "SafetyLatch for %s latched in UNKNOWN_OUTPUT_STATE: %s",
                    self.resource,
                    self._fault_reason,
                )

    def acknowledge_recovery(self, operator_note: str) -> None:
        note = operator_note.strip()
        if not note:
            raise ValueError("Operator recovery note must be non-empty")
        with self._lock:
            self._state = SafetyState.SAFE
            self._fault_reason = None
            ts = datetime.now(timezone.utc).isoformat()
            self._audit_log.append(f"OPERATOR_RECOVERY ({note}) @ {ts}")
            logger.warning(
                "SafetyLatch for %s manually cleared by operator: %s", self.resource, note
            )
