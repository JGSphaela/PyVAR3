"""Safety latch, shutdown reporting, and acquisition cancellation primitives (Issue #5)."""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pyvar3.exceptions import SafetyLatchError
from pyvar3.instruments.resource_id import (
    canonicalize_resource_name,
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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShutdownReport:
        lat = data.get("abort_latency_s")
        return cls(
            confirmed_safe=bool(data.get("confirmed_safe", False)),
            reason=str(data.get("reason", "")),
            steps_executed=tuple(str(s) for s in data.get("steps_executed", ())),
            lop_response=data.get("lop_response"),
            wz_response=data.get("wz_response"),
            err_response=data.get("err_response"),
            errors=tuple(str(e) for e in data.get("errors", ())),
            abort_escalated_to_device_clear=bool(
                data.get("abort_escalated_to_device_clear", False)
            ),
            abort_latency_s=float(lat) if lat is not None else None,
            timestamp_utc=str(data.get("timestamp_utc") or datetime.now(timezone.utc).isoformat()),
        )


def _normalize_latch_resource(resource: str) -> str:
    return canonicalize_resource_name(resource.strip() or "default")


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
        self._audit_log: list[str] = []
        self._sync_from_disk_locked()

    def bind_canonical_resource(
        self,
        canonical_resource: str,
        *,
        aliases: frozenset[str] = frozenset(),
    ) -> None:
        """Bind latch to resolved canonical resource identity (e.g. after VISA alias lookup)."""
        with self._lock:
            canon = canonicalize_resource_name(canonical_resource)
            merged = set(self._aliases) | set(aliases)
            if self._normalized_resource != canon:
                merged.add(self._normalized_resource)
            merged.discard(canon)
            self._normalized_resource = canon
            self._aliases = frozenset(merged)
            if self._persist and self._latch_root is not None:
                self._latch_file = self._latch_root / f"{resource_digest(canon)}.json"
            self._sync_from_disk_locked()

    def _matches_marker_json(self, raw: dict[str, Any]) -> bool:
        known = {self._normalized_resource, self._legacy_raw_key, *self._aliases}
        candidates: set[str] = set()
        for key_field in ("resource", "normalized_resource"):
            val = raw.get(key_field)
            if isinstance(val, str) and val.strip():
                candidates.add(raw_legacy_resource_key(val))
                candidates.add(canonicalize_resource_name(val))
        raw_aliases = raw.get("aliases")
        if isinstance(raw_aliases, list):
            for entry in raw_aliases:
                if isinstance(entry, str) and entry.strip():
                    candidates.add(raw_legacy_resource_key(entry))
                    candidates.add(canonicalize_resource_name(entry))
        return not known.isdisjoint(candidates)

    def _matching_disk_markers_locked(
        self,
    ) -> list[tuple[Path, dict[str, Any] | None, str | None]]:
        if not self._persist or self._latch_file is None or self._latch_root is None:
            return []
        known_digests = {
            f"{resource_digest(k)}.json"
            for k in (self._normalized_resource, self._legacy_raw_key, *self._aliases)
        }
        candidates: list[Path] = []
        if self._latch_file.is_file():
            candidates.append(self._latch_file)
        if self._latch_root.is_dir():
            for entry in sorted(self._latch_root.glob("*.json")):
                if entry != self._latch_file:
                    candidates.append(entry)

        matched: list[tuple[Path, dict[str, Any] | None, str | None]] = []
        for path in candidates:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("Latch file JSON root is not an object")
                if path == self._latch_file or self._matches_marker_json(raw):
                    matched.append((path, raw, None))
            except Exception as exc:
                if path == self._latch_file or path.name in known_digests:
                    matched.append((path, None, str(exc)))
        return matched

    def _sync_from_disk_locked(self) -> None:
        if not self._persist or self._latch_file is None:
            return
        markers = self._matching_disk_markers_locked()
        if not markers:
            if self._state == SafetyState.UNKNOWN_OUTPUT_STATE:
                self._state = SafetyState.SAFE
                self._fault_reason = None
            return

        active_owner_only = True
        for path, raw, parse_err in markers:
            if parse_err is not None or raw is None:
                self._state = SafetyState.UNKNOWN_OUTPUT_STATE
                self._fault_reason = f"Corrupt safety latch file {path}: {parse_err}"
                return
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
                    self._last_report = ShutdownReport.from_dict(raw["last_report"])
                return

        if active_owner_only:
            self._state = SafetyState.ENERGIZED
            self._fault_reason = None

    def _persist_state_locked(self, state: SafetyState, reason: str | None) -> None:
        if not self._persist or self._latch_file is None:
            return
        tmp: Path | None = None
        try:
            self._latch_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "resource": self.resource,
                "normalized_resource": self._normalized_resource,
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
        except OSError as exc:
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise SafetyLatchError(
                f"Failed persisting safety marker ({state.value}) for {self.resource!r}: {exc}"
            ) from exc

    def _clear_persisted_fault_locked(self) -> None:
        if not self._persist or self._latch_file is None:
            return
        to_remove = [path for path, _, _ in self._matching_disk_markers_locked()]
        if self._latch_file.exists() and self._latch_file not in to_remove:
            to_remove.append(self._latch_file)
        for path in to_remove:
            try:
                if path.exists():
                    path.unlink()
            except OSError as exc:
                raise SafetyLatchError(
                    f"Failed clearing safety latch file {path}: {exc}"
                ) from exc

    @property
    def state(self) -> SafetyState:
        with self._lock:
            self._sync_from_disk_locked()
            return self._state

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
            needs_write = self._state != SafetyState.ENERGIZED or (
                self._persist and self._latch_file is not None and not self._latch_file.is_file()
            )
            if needs_write:
                self._persist_state_locked(
                    SafetyState.ENERGIZED,
                    "Outputs energized; verified safe shutdown pending",
                )
            self._state = SafetyState.ENERGIZED

    def record_shutdown(self, report: ShutdownReport) -> None:
        with self._lock:
            self._last_report = report
            if report.confirmed_safe:
                self._clear_persisted_fault_locked()
                self._state = SafetyState.SAFE
                self._fault_reason = None
                self._audit_log.append(f"SAFE: {report.reason} @ {report.timestamp_utc}")
            else:
                self._fault_reason = (
                    "; ".join(report.errors) or f"Unverified shutdown ({report.reason})"
                )
                self._persist_state_locked(SafetyState.UNKNOWN_OUTPUT_STATE, self._fault_reason)
                self._state = SafetyState.UNKNOWN_OUTPUT_STATE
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
            self._clear_persisted_fault_locked()
            self._state = SafetyState.SAFE
            self._fault_reason = None
            ts = datetime.now(timezone.utc).isoformat()
            self._audit_log.append(f"OPERATOR_RECOVERY ({note}) @ {ts}")
            logger.warning(
                "SafetyLatch for %s manually cleared by operator: %s", self.resource, note
            )
