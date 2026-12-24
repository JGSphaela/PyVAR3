"""Qt-free hardware safety state machine keeping fault status visible and Start gated."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pyvar3.instruments.safety import (
    SafetyLatch,
    SafetyLatchSnapshot,
    SafetyState,
    ShutdownReport,
)

UiSafetyLevel = Literal["idle_safe", "energized", "stopping", "fault_unknown"]


@dataclass(frozen=True)
class SafetyUiSnapshot:
    """Immutable view rendered directly by the persistent top-edge Safety Rail."""

    level: UiSafetyLevel
    headline: str
    detail: str
    resource: str
    can_start: bool
    can_stop_graceful: bool
    can_estop: bool
    can_recover: bool
    smu_fault_active: bool
    thermal_fault_active: bool
    thermal_detail: str
    save_error_banner: str
    active_run_id: str | None
    dropped_render_frames: int


class SafetyUiState:
    """Tracks independent hardware safety, thermal fault, run, and save-error states.

    Save/profile failures never mask or clear a latched hardware or thermal fault.
    """

    def __init__(self, resource: str = "sim://e5270b") -> None:
        self._resource = resource.strip() or "sim://e5270b"
        self._latch_state: SafetyState = SafetyState.SAFE
        self._latch_reason: str | None = None
        self._thermal_fault_active = False
        self._thermal_detail = ""
        self._running = False
        self._stopping = False
        self._active_run_id: str | None = None
        self._plan_valid = False
        self._save_error_banner = ""
        self._dropped_render_frames = 0

    def set_resource(self, resource: str) -> None:
        self._resource = resource.strip() or "sim://e5270b"

    def set_plan_valid(self, is_valid: bool) -> None:
        self._plan_valid = bool(is_valid)

    def set_dropped_render_frames(self, count: int) -> None:
        self._dropped_render_frames = max(0, int(count))

    def set_save_error(self, message: str) -> None:
        """Record a non-blocking save/export failure without altering safety latch state."""
        self._save_error_banner = message.strip()

    def clear_save_error(self) -> None:
        self._save_error_banner = ""

    def sync_from_latch(self, latch_or_snap: SafetyLatch | SafetyLatchSnapshot) -> None:
        snap = latch_or_snap.snapshot() if isinstance(latch_or_snap, SafetyLatch) else (
            latch_or_snap
        )
        self._latch_state = snap.state
        if snap.state == SafetyState.UNKNOWN_OUTPUT_STATE:
            self._latch_reason = snap.fault_reason or (
                snap.last_report.reason if snap.last_report else "Output state unconfirmed"
            )
        elif snap.state == SafetyState.SAFE:
            self._latch_reason = None

    def mark_run_started(self, run_id: str | None = None) -> None:
        self._running = True
        self._stopping = False
        self._active_run_id = run_id

    def mark_stopping(self, *, active_abort: bool = False) -> None:
        self._stopping = True
        if active_abort and self._running:
            self._latch_reason = "Active abort requested"

    def apply_shutdown_report(self, report: ShutdownReport | None) -> None:
        self._running = False
        self._stopping = False
        if report is None:
            self._latch_state = SafetyState.UNKNOWN_OUTPUT_STATE
            self._latch_reason = "Run ended without a verified safe shutdown report"
            return
        if report.confirmed_safe:
            self._latch_state = SafetyState.SAFE
            self._latch_reason = None
        else:
            self._latch_state = SafetyState.UNKNOWN_OUTPUT_STATE
            err_txt = "; ".join(report.errors) if report.errors else report.reason
            self._latch_reason = err_txt or "Safe shutdown unconfirmed"

    def mark_unconfirmed_fault(self, reason: str) -> None:
        self._running = False
        self._stopping = False
        self._latch_state = SafetyState.UNKNOWN_OUTPUT_STATE
        self._latch_reason = reason.strip() or "UNKNOWN_OUTPUT_STATE"

    def mark_run_finished_without_energize(self) -> None:
        self._running = False
        self._stopping = False

    def set_thermal_fault(self, detail: str) -> None:
        self._thermal_fault_active = True
        self._thermal_detail = detail.strip() or "Thermal abort unconfirmed"

    def clear_thermal_fault(self) -> None:
        self._thermal_fault_active = False
        self._thermal_detail = ""

    def snapshot(self) -> SafetyUiSnapshot:
        smu_fault = self._latch_state == SafetyState.UNKNOWN_OUTPUT_STATE
        fault = smu_fault or self._thermal_fault_active
        if fault:
            level: UiSafetyLevel = "fault_unknown"
            if smu_fault and self._thermal_fault_active:
                headline = "UNKNOWN_OUTPUT_STATE + Thermal fault"
                detail = (
                    f"{self._latch_reason or 'Outputs unconfirmed'}; "
                    f"Thermal: {self._thermal_detail}"
                )
            elif smu_fault:
                headline = "UNKNOWN_OUTPUT_STATE"
                detail = (
                    self._latch_reason
                    or "Outputs may still be energized; run Safe Shutdown"
                )
            else:
                headline = "Thermal fault"
                detail = self._thermal_detail
        elif self._stopping:
            level = "stopping"
            headline = "Stopping"
            detail = self._latch_reason or "Waiting for verified safe shutdown"
        elif self._running or self._latch_state == SafetyState.ENERGIZED:
            level = "energized"
            headline = "Energized"
            detail = "Sweep active"
        else:
            level = "idle_safe"
            headline = "Safe OFF"
            detail = "Idle"

        can_start = (
            level == "idle_safe"
            and self._plan_valid
            and not self._running
            and not self._thermal_fault_active
        )
        return SafetyUiSnapshot(
            level=level,
            headline=headline,
            detail=detail,
            resource=self._resource,
            can_start=can_start,
            can_stop_graceful=self._running and not self._stopping,
            can_estop=self._running,
            can_recover=not self._running and fault,
            smu_fault_active=smu_fault,
            thermal_fault_active=self._thermal_fault_active,
            thermal_detail=self._thermal_detail,
            save_error_banner=self._save_error_banner,
            active_run_id=self._active_run_id,
            dropped_render_frames=self._dropped_render_frames,
        )
