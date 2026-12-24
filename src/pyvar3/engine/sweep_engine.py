"""Unified streaming SweepEngine over narrow instrument backends (Issues #5, #6, #7, #12)."""

from __future__ import annotations

import contextlib
import contextvars
import inspect
import json
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from pyvar3.exceptions import (
    MeasurementAbortedError,
    ProtocolError,
    SafetyLatchError,
    SafetyViolationError,
    ShutdownError,
    StorageError,
    ThermalConfigurationError,
    ThermalFaultError,
    ThermalStaleReadingError,
    TransportError,
)
from pyvar3.experiment.compiler import CurvePointSet, PlanCompiler
from pyvar3.experiment.plan import ExperimentPlan, ThermalPlanConfig
from pyvar3.instruments.base import SMUInstrumentBackend
from pyvar3.instruments.capabilities import (
    MainframeInventory,
    SMUSlotCapability,
    build_slot_capability,
    validate_inventory_slots,
)
from pyvar3.instruments.model335 import (
    Model335Backend,
    Model335Inventory,
    ThermalMonitor,
    ThermalReading,
    ThermalShutdownReport,
    ThermalSnapshot,
)
from pyvar3.instruments.model335_commands import (
    HeaterStatus,
    OutputControlMode,
    ThermalReadingStatusFlag,
)
from pyvar3.instruments.resource_id import is_sim_resource
from pyvar3.instruments.safety import (
    CancellationToken,
    CancelMode,
    SafetyLatchSnapshot,
    SafetyState,
    ShutdownReport,
    _defer_sigint_during_shutdown,
    _SigintDeferState,
    _WorkerSigintGuard,
    annotate_shutdown_report_latch_error,
    assert_bridge_cancellation_healthy,
    attach_exception_note,
    attest_bridge_wakeup_ownership,
)
from pyvar3.storage.dataframe import build_chunk_dataframe
from pyvar3.storage.run_store import RunStore, SweepChunk
from pyvar3.thermal.stabilization import StabilizationReport, wait_for_stabilization

logger = logging.getLogger(__name__)


def _attach_teardown_evidence(
    target_exc: BaseException,
    *,
    run_dir: Path | None,
    shutdown_report: ShutdownReport | None,
    close_errors: tuple[str, ...],
    thermal_shutdown_report: ThermalShutdownReport | None = None,
) -> None:
    """Attach structured teardown provenance and warnings onto an unwinding exception."""
    if thermal_shutdown_report is not None:
        try:
            setattr(target_exc, "thermal_shutdown_report", thermal_shutdown_report)
        except Exception:
            pass
    if run_dir is not None:
        try:
            setattr(target_exc, "run_dir", run_dir)
        except Exception:
            pass
    if shutdown_report is not None:
        try:
            setattr(target_exc, "shutdown_report", shutdown_report)
        except Exception:
            pass
        if not shutdown_report.confirmed_safe and not isinstance(target_exc, ShutdownError):
            detail = "; ".join(shutdown_report.errors) or shutdown_report.reason
            existing_notes = getattr(target_exc, "__notes__", ()) or ()
            if not any(detail in str(n) for n in existing_notes):
                attach_exception_note(
                    target_exc,
                    "Hardware safe shutdown was not confirmed during run cleanup: " + detail,
                )
    if close_errors:
        close_detail = "; ".join(close_errors)
        existing_notes = getattr(target_exc, "__notes__", ()) or ()
        if not any(close_detail in str(n) for n in existing_notes):
            attach_exception_note(
                target_exc,
                "VISA session release failed during run teardown: " + close_detail,
            )
        try:
            setattr(target_exc, "close_errors", close_errors)
        except Exception:
            pass


@dataclass(frozen=True)
class SweepTimingSummary:
    """Per-stage wall-clock timing breakdown recorded for every SweepEngine run (#8)."""

    config_s: float = 0.0
    outer_bias_s: float = 0.0
    acquisition_s: float = 0.0
    readback_parse_s: float = 0.0
    persistence_s: float = 0.0
    thermal_wait_s: float = 0.0
    shutdown_s: float = 0.0
    total_wall_s: float = 0.0
    dv_commands_elided: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_s": self.config_s,
            "outer_bias_s": self.outer_bias_s,
            "acquisition_s": self.acquisition_s,
            "readback_parse_s": self.readback_parse_s,
            "persistence_s": self.persistence_s,
            "thermal_wait_s": self.thermal_wait_s,
            "shutdown_s": self.shutdown_s,
            "total_wall_s": self.total_wall_s,
            "dv_commands_elided": self.dv_commands_elided,
        }


def _snapshot_to_thermal_context(
    snap: ThermalSnapshot | None,
    *,
    th: ThermalPlanConfig,
    setpoint_k: float | None,
    stabilized: bool,
    drift_ok: bool,
    now_s: float,
) -> dict[str, Any]:
    """Serialize an immutable ThermalSnapshot into a deterministic chunk thermal context."""
    readings_out: dict[str, dict[str, Any]] = {}
    for ch in th.monitor_channels:
        if snap is not None and ch in snap.readings:
            r = snap.readings[ch]
            age_s = max(0.0, now_s - r.monotonic_s)
            fresh = age_s <= th.max_chunk_sample_age_s
            eff_valid = bool(r.is_valid and r.raw_status_code == 0 and fresh)
            temp_val = r.temperature_k if eff_valid else None
            if r.alarm_known:
                al_hi: bool | None = bool(r.alarm_high)
                al_lo: bool | None = bool(r.alarm_low)
                al_act: bool | None = bool(r.alarm_active)
            else:
                al_hi = None
                al_lo = None
                al_act = None
            readings_out[ch] = {
                "temperature_k": temp_val,
                "status_code": f"{r.raw_status_code:03d}",
                "is_valid": eff_valid,
                "alarm_high": al_hi,
                "alarm_low": al_lo,
                "alarm_active": al_act,
                "age_s": round(age_s, 6),
                "timestamp_utc": r.timestamp_utc,
                "monotonic_s": r.monotonic_s,
            }
        else:
            obs_al = (
                snap.observed_alarms.get(ch)
                if snap is not None and snap.observed_alarms
                else None
            )
            if obs_al is not None:
                hi_al, lo_al = bool(obs_al[0]), bool(obs_al[1])
                act_al: bool | None = bool(hi_al or lo_al)
            else:
                hi_al = None
                lo_al = None
                act_al = None
            readings_out[ch] = {
                "temperature_k": None,
                "status_code": "MISSING",
                "is_valid": False,
                "alarm_high": hi_al,
                "alarm_low": lo_al,
                "alarm_active": act_al,
                "age_s": None,
                "timestamp_utc": "",
                "monotonic_s": None,
            }
    htr_pct: float | None = None
    if snap is not None and snap.comm_ok and snap.heater_output_pct is not None:
        htr_mono = snap.heater_output_started_monotonic_s
        if htr_mono is None or max(0.0, now_s - htr_mono) <= th.max_chunk_sample_age_s:
            htr_pct = snap.heater_output_pct
    return {
        "channels": list(th.monitor_channels),
        "set_temperature_k": setpoint_k,
        "readings": readings_out,
        "heater_output_pct": htr_pct,
        "thermal_stabilized": bool(stabilized),
        "thermal_drift_ok": bool(drift_ok),
    }


@dataclass(frozen=True)
class _ThermalCheckResult:
    """Structured outcome of checking one or more thermal snapshots."""

    heater_fault: str | None
    fresh_and_valid: bool
    drift_ok: bool
    reason: str | None
    is_stale: bool
    alarm_fault: str | None = None
    control_fault: str | None = None
    drift_fault: str | None = None


def _check_thermal_snapshot(
    snap: ThermalSnapshot | None,
    th: ThermalPlanConfig,
    *,
    setpoint_k: float | None,
    now_s: float,
) -> _ThermalCheckResult:
    """Evaluate one snapshot; heater faults and alarms stay distinct from RDGST? validity."""
    if snap is None:
        return _ThermalCheckResult(
            heater_fault=None,
            fresh_and_valid=False,
            drift_ok=(setpoint_k is None),
            reason="No thermal reading available yet",
            is_stale=True,
        )
    if snap.heater_status != HeaterStatus.NO_ERROR:
        msg = (
            f"Model 335 loop {snap.control_loop} latched heater fault "
            f"{snap.heater_status.name}"
        )
        return _ThermalCheckResult(
            heater_fault=msg,
            fresh_and_valid=False,
            drift_ok=False,
            reason=msg,
            is_stale=False,
        )
    if th.mode == "controlled_sweep":
        obs_map = snap.live_control_mapping()
        if obs_map is not None:
            obs_mode, obs_ch = obs_map
            if obs_ch != th.control_channel:
                ctrl_msg = (
                    f"Model 335 loop {snap.control_loop} control input changed to "
                    f"{obs_ch or 'NONE'}, expected {th.control_channel}"
                )
                return _ThermalCheckResult(
                    heater_fault=None,
                    fresh_and_valid=False,
                    drift_ok=False,
                    reason=ctrl_msg,
                    is_stale=False,
                    control_fault=ctrl_msg,
                )
            if obs_mode is not None and obs_mode != OutputControlMode.CLOSED_LOOP_PID:
                ctrl_msg = (
                    f"Model 335 loop {snap.control_loop} control mode changed to "
                    f"{obs_mode.name}, expected CLOSED_LOOP_PID"
                )
                return _ThermalCheckResult(
                    heater_fault=None,
                    fresh_and_valid=False,
                    drift_ok=False,
                    reason=ctrl_msg,
                    is_stale=False,
                    control_fault=ctrl_msg,
                )
    obs_drift_msg: str | None = None
    if setpoint_k is not None:
        ctrl_r = snap.readings.get(th.control_channel)
        if (
            ctrl_r is not None
            and ctrl_r.is_valid
            and ctrl_r.raw_status_code == 0
            and math.isfinite(ctrl_r.temperature_k)
            and abs(ctrl_r.temperature_k - setpoint_k) > th.stabilization.tolerance_k
        ):
            obs_drift_msg = (
                f"Control sensor {th.control_channel}={ctrl_r.temperature_k:.3f} K drifted "
                f"from setpoint {setpoint_k:.3f} K "
                f"(tolerance ±{th.stabilization.tolerance_k:.3f} K)"
            )
    if not snap.comm_ok:
        obs_alarm_msg: str | None = None
        for ch in th.monitor_channels:
            mr = snap.readings.get(ch)
            if mr is not None and mr.alarm_active:
                obs_alarm_msg = (
                    f"Model 335 sensor {ch} active temperature alarm "
                    f"(high={int(mr.alarm_high)}, low={int(mr.alarm_low)})"
                )
                break
            obs_al = snap.observed_alarms.get(ch)
            if obs_al is not None and (obs_al[0] or obs_al[1]):
                obs_alarm_msg = (
                    f"Model 335 sensor {ch} active temperature alarm "
                    f"(high={int(obs_al[0])}, low={int(obs_al[1])})"
                )
                break
        return _ThermalCheckResult(
            heater_fault=None,
            fresh_and_valid=False,
            drift_ok=(setpoint_k is None and obs_alarm_msg is None and obs_drift_msg is None),
            reason=obs_alarm_msg or f"Model 335 comm error: {snap.last_error}",
            is_stale=False,
            alarm_fault=obs_alarm_msg,
            drift_fault=obs_drift_msg,
        )
    alarm_msg: str | None = None
    unknown_alarm_msg: str | None = None
    invalid_reason: str | None = None
    invalid_is_stale = False
    for ch in th.monitor_channels:
        r = snap.readings.get(ch)
        obs_al = snap.observed_alarms.get(ch)
        if r is None:
            if invalid_reason is None:
                invalid_reason = f"Missing thermal reading for sensor {ch}"
                invalid_is_stale = True
            if obs_al is not None and (obs_al[0] or obs_al[1]) and alarm_msg is None:
                alarm_msg = (
                    f"Model 335 sensor {ch} active temperature alarm "
                    f"(high={int(obs_al[0])}, low={int(obs_al[1])})"
                )
            continue
        if r.alarm_active:
            if alarm_msg is None:
                alarm_msg = (
                    f"Model 335 sensor {ch} active temperature alarm "
                    f"(high={int(r.alarm_high)}, low={int(r.alarm_low)})"
                )
        elif obs_al is not None and (obs_al[0] or obs_al[1]):
            if alarm_msg is None:
                alarm_msg = (
                    f"Model 335 sensor {ch} active temperature alarm "
                    f"(high={int(obs_al[0])}, low={int(obs_al[1])})"
                )
        elif not r.alarm_known and unknown_alarm_msg is None:
            unknown_alarm_msg = f"Sensor {ch} alarm status unknown"
        if not r.is_valid or r.raw_status_code != 0:
            if invalid_reason is None:
                invalid_reason = f"Sensor {ch} invalid status {r.raw_status_code:03d}"
                invalid_is_stale = False
            continue
        age_s = max(0.0, now_s - r.monotonic_s)
        if age_s > th.max_chunk_sample_age_s:
            if invalid_reason is None:
                invalid_reason = (
                    f"Sensor {ch} reading age {age_s:.2f}s exceeds max_chunk_sample_age_s "
                    f"({th.max_chunk_sample_age_s:.2f}s)"
                )
                invalid_is_stale = True
            continue
    if invalid_reason is not None:
        return _ThermalCheckResult(
            heater_fault=None,
            fresh_and_valid=False,
            drift_ok=False,
            reason=alarm_msg or invalid_reason,
            is_stale=(invalid_is_stale if alarm_msg is None else False),
            alarm_fault=alarm_msg,
            drift_fault=obs_drift_msg,
        )
    if unknown_alarm_msg is not None:
        return _ThermalCheckResult(
            heater_fault=None,
            fresh_and_valid=False,
            drift_ok=False,
            reason=alarm_msg or unknown_alarm_msg,
            is_stale=False,
            alarm_fault=alarm_msg,
            drift_fault=obs_drift_msg,
        )
    if alarm_msg is not None:
        return _ThermalCheckResult(
            heater_fault=None,
            fresh_and_valid=True,
            drift_ok=False,
            reason=alarm_msg,
            is_stale=False,
            alarm_fault=alarm_msg,
            drift_fault=obs_drift_msg,
        )
    if setpoint_k is not None:
        ctrl_r = snap.readings.get(th.control_channel)
        if ctrl_r is None:
            return _ThermalCheckResult(
                heater_fault=None,
                fresh_and_valid=False,
                drift_ok=False,
                reason=f"Missing control sensor {th.control_channel}",
                is_stale=True,
            )
    if setpoint_k is not None and obs_drift_msg is not None:
        return _ThermalCheckResult(
            heater_fault=None,
            fresh_and_valid=True,
            drift_ok=False,
            reason=obs_drift_msg,
            is_stale=False,
            drift_fault=obs_drift_msg,
        )
    return _ThermalCheckResult(
        heater_fault=None,
        fresh_and_valid=True,
        drift_ok=True,
        reason=None,
        is_stale=False,
    )


def _ts_le_boundary(
    sample_mono_s: float,
    sample_perf_ns: int | None,
    *,
    boundary_mono_s: float,
    boundary_perf_ns: int | None,
) -> bool:
    if sample_perf_ns is not None and boundary_perf_ns is not None:
        return sample_perf_ns <= boundary_perf_ns
    return sample_mono_s <= boundary_mono_s


def _interval_relation_to_boundary(
    start_mono_s: float,
    start_perf_ns: int | None,
    done_mono_s: float | None,
    done_perf_ns: int | None,
    *,
    boundary_mono_s: float,
    boundary_perf_ns: int | None,
) -> str:
    """Classify a query interval against ``boundary`` as in_curve, spanning, or post_curve."""
    if not _ts_le_boundary(
        start_mono_s,
        start_perf_ns,
        boundary_mono_s=boundary_mono_s,
        boundary_perf_ns=boundary_perf_ns,
    ):
        return "post_curve"
    if done_mono_s is None and done_perf_ns is None:
        return "in_curve"
    eff_done_mono = done_mono_s if done_mono_s is not None else start_mono_s
    if _ts_le_boundary(
        eff_done_mono,
        done_perf_ns,
        boundary_mono_s=boundary_mono_s,
        boundary_perf_ns=boundary_perf_ns,
    ):
        return "in_curve"
    return "spanning"


def _reading_field_in_curve(
    r: ThermalReading,
    *,
    acq_end_s: float,
    acq_end_perf_ns: int | None,
) -> tuple[bool, bool, bool]:
    """Return ``(krdg_in, rdgst_in, alarmst_in)`` against ``acq_end``."""
    intervals = (
        (
            r.monotonic_s,
            r.started_perf_ns,
            r.completed_monotonic_s,
            r.completed_perf_ns,
        ),
        (
            r.status_started_monotonic_s,
            r.status_started_perf_ns,
            r.status_completed_monotonic_s,
            r.status_completed_perf_ns,
        ),
        (
            r.alarm_started_monotonic_s,
            r.alarm_started_perf_ns,
            r.alarm_completed_monotonic_s,
            r.alarm_completed_perf_ns,
        ),
    )
    results: list[bool] = []
    for idx, (s_mono, s_perf, d_mono, d_perf) in enumerate(intervals):
        if idx == 2 and not r.alarm_known:
            results.append(False)
            continue
        if s_mono is None and s_perf is None and d_mono is None and d_perf is None:
            results.append(idx != 0)
            continue
        eff_s_mono = s_mono if s_mono is not None else r.monotonic_s
        rel = _interval_relation_to_boundary(
            eff_s_mono,
            s_perf,
            d_mono,
            d_perf,
            boundary_mono_s=acq_end_s,
            boundary_perf_ns=acq_end_perf_ns,
        )
        results.append(rel == "in_curve")
    return (results[0], results[1], results[2])


def _reading_is_in_curve(
    r: ThermalReading,
    *,
    acq_end_s: float,
    acq_end_perf_ns: int | None,
) -> bool:
    """Return True only when KRDG?, RDGST?, and ALARMST? all completed <= acq_end."""
    return all(
        _reading_field_in_curve(r, acq_end_s=acq_end_s, acq_end_perf_ns=acq_end_perf_ns)
    )


def _heater_output_is_in_curve(
    snap: ThermalSnapshot | None,
    *,
    acq_end_s: float,
    acq_end_perf_ns: int | None,
) -> tuple[bool, float | None]:
    """Return ``(is_definitely_in_curve, start_mono_s)`` for ``snap.heater_output_pct``."""
    if snap is None or not snap.comm_ok or snap.heater_output_pct is None:
        return (False, None)
    if (
        snap.heater_output_started_monotonic_s is not None
        or snap.heater_output_started_perf_ns is not None
    ):
        start_mono = (
            snap.heater_output_started_monotonic_s
            if snap.heater_output_started_monotonic_s is not None
            else snap.captured_monotonic_s
        )
        rel = _interval_relation_to_boundary(
            start_mono,
            snap.heater_output_started_perf_ns,
            snap.heater_output_completed_monotonic_s,
            snap.heater_output_completed_perf_ns,
            boundary_mono_s=acq_end_s,
            boundary_perf_ns=acq_end_perf_ns,
        )
        return (rel == "in_curve", start_mono)
    return (snap.captured_monotonic_s <= acq_end_s, snap.captured_monotonic_s)


def _project_partial_reading(
    r: ThermalReading,
    *,
    k_in: bool,
    s_in: bool,
    a_in: bool,
) -> ThermalReading:
    """Clear out-of-curve fields from ``r`` while keeping definite in-curve evidence."""
    r_kwargs: dict[str, Any] = {}
    if not k_in:
        r_kwargs["temperature_k"] = math.nan
        r_kwargs["is_valid"] = False
        r_kwargs["completed_monotonic_s"] = None
        r_kwargs["started_perf_ns"] = None
        r_kwargs["completed_perf_ns"] = None
    if not s_in:
        r_kwargs["raw_status_code"] = 0
        r_kwargs["status_flags"] = ThermalReadingStatusFlag(0)
        r_kwargs["is_valid"] = False
        r_kwargs["status_started_monotonic_s"] = None
        r_kwargs["status_completed_monotonic_s"] = None
        r_kwargs["status_started_perf_ns"] = None
        r_kwargs["status_completed_perf_ns"] = None
    if not a_in:
        r_kwargs["alarm_high"] = False
        r_kwargs["alarm_low"] = False
        r_kwargs["alarm_known"] = False
        r_kwargs["alarm_started_monotonic_s"] = None
        r_kwargs["alarm_completed_monotonic_s"] = None
        r_kwargs["alarm_started_perf_ns"] = None
        r_kwargs["alarm_completed_perf_ns"] = None
    return replace(r, **r_kwargs)


def _reading_has_definite_in_curve_issue(
    r: ThermalReading,
    ch: str,
    *,
    k_in: bool,
    s_in: bool,
    a_in: bool,
    th: ThermalPlanConfig,
    setpoint_k: float | None,
) -> bool:
    """Return True when in-curve fields already prove invalid status, alarm, or drift."""
    has_in_curve_bad_status = (s_in and r.raw_status_code != 0) or (
        k_in and s_in and not r.is_valid
    )
    has_in_curve_alarm = a_in and r.alarm_active
    has_in_curve_drift = (
        k_in
        and s_in
        and r.is_valid
        and r.raw_status_code == 0
        and setpoint_k is not None
        and ch == th.control_channel
        and math.isfinite(r.temperature_k)
        and abs(r.temperature_k - setpoint_k) > th.stabilization.tolerance_k
    )
    return has_in_curve_bad_status or has_in_curve_alarm or has_in_curve_drift


def _partition_curve_thermal_snapshots(
    snaps: Sequence[ThermalSnapshot],
    *,
    pre_snap: ThermalSnapshot | None,
    th: ThermalPlanConfig,
    acq_end_s: float,
    acq_end_perf_ns: int | None = None,
    setpoint_k: float | None = None,
) -> tuple[tuple[ThermalSnapshot, ...], tuple[ThermalSnapshot, ...]]:
    """Split snapshots into (in_curve_snaps, post_curve_safety_snaps) by acquisition interval."""
    latest_in_curve_readings: dict[str, ThermalReading] = {}
    if pre_snap is not None and pre_snap.comm_ok:
        for ch in th.monitor_channels:
            pre_r = pre_snap.readings.get(ch)
            if pre_r is not None:
                latest_in_curve_readings[ch] = pre_r

    latest_htr_pct: float | None = None
    latest_htr_start_mono: float | None = None
    latest_htr_done_mono: float | None = None
    latest_htr_start_perf_ns: int | None = None
    latest_htr_done_perf_ns: int | None = None
    pre_htr_in_curve, pre_htr_mono = _heater_output_is_in_curve(
        pre_snap, acq_end_s=acq_end_s, acq_end_perf_ns=acq_end_perf_ns
    )
    if (
        pre_snap is not None
        and pre_htr_in_curve
        and pre_htr_mono is not None
        and max(0.0, acq_end_s - pre_htr_mono) <= th.max_chunk_sample_age_s
    ):
        latest_htr_pct = pre_snap.heater_output_pct
        latest_htr_start_mono = pre_snap.heater_output_started_monotonic_s
        latest_htr_done_mono = pre_snap.heater_output_completed_monotonic_s
        latest_htr_start_perf_ns = pre_snap.heater_output_started_perf_ns
        latest_htr_done_perf_ns = pre_snap.heater_output_completed_perf_ns

    in_curve: list[ThermalSnapshot] = []
    post_safety: list[ThermalSnapshot] = []
    for snap in snaps:
        s_start = (
            snap.poll_started_monotonic_s
            if snap.poll_started_monotonic_s is not None
            else snap.captured_monotonic_s
        )
        snap_in_curve = _ts_le_boundary(
            s_start,
            snap.poll_started_perf_ns,
            boundary_mono_s=acq_end_s,
            boundary_perf_ns=acq_end_perf_ns,
        )
        if not snap.comm_ok:
            if snap_in_curve:
                dropped_alarms: set[str] = set()
                for ch in snap.observed_alarms:
                    iv = snap.observed_alarm_intervals.get(ch)
                    if iv is None or all(v is None for v in iv):
                        continue
                    al_s_mono, al_s_perf, al_d_mono, al_d_perf = iv
                    eff_al_s_mono = al_s_mono if al_s_mono is not None else s_start
                    if (
                        _interval_relation_to_boundary(
                            eff_al_s_mono,
                            al_s_perf,
                            al_d_mono,
                            al_d_perf,
                            boundary_mono_s=acq_end_s,
                            boundary_perf_ns=acq_end_perf_ns,
                        )
                        != "in_curve"
                    ):
                        dropped_alarms.add(ch)
                projected_err_snap_readings: dict[str, ThermalReading] = {}
                err_readings_changed = False
                for ch in th.monitor_channels:
                    if ch not in snap.readings:
                        continue
                    r = snap.readings[ch]
                    k_in, s_in, a_in = _reading_field_in_curve(
                        r, acq_end_s=acq_end_s, acq_end_perf_ns=acq_end_perf_ns
                    )
                    if k_in and s_in and a_in:
                        projected_err_snap_readings[ch] = r
                        continue
                    err_readings_changed = True
                    if not a_in:
                        dropped_alarms.add(ch)
                    if _reading_has_definite_in_curve_issue(
                        r,
                        ch,
                        k_in=k_in,
                        s_in=s_in,
                        a_in=a_in,
                        th=th,
                        setpoint_k=setpoint_k,
                    ):
                        projected_err_snap_readings[ch] = _project_partial_reading(
                            r, k_in=k_in, s_in=s_in, a_in=a_in
                        )
                if projected_err_snap_readings:
                    latest_in_curve_readings.update(projected_err_snap_readings)
                err_repl_kwargs: dict[str, Any] = {}
                if err_readings_changed:
                    err_repl_kwargs["readings"] = projected_err_snap_readings
                if dropped_alarms:
                    if snap.observed_alarms and any(
                        ch in snap.observed_alarms for ch in dropped_alarms
                    ):
                        err_repl_kwargs["observed_alarms"] = {
                            ch: al
                            for ch, al in snap.observed_alarms.items()
                            if ch not in dropped_alarms
                        }
                    if snap.observed_alarm_intervals and any(
                        ch in snap.observed_alarm_intervals for ch in dropped_alarms
                    ):
                        err_repl_kwargs["observed_alarm_intervals"] = {
                            ch: iv
                            for ch, iv in snap.observed_alarm_intervals.items()
                            if ch not in dropped_alarms
                        }
                if err_repl_kwargs:
                    in_curve.append(replace(snap, **err_repl_kwargs))
                else:
                    in_curve.append(snap)
                post_safety.append(snap)
            else:
                post_safety.append(snap)
            continue

        in_ch_readings: dict[str, ThermalReading] = {}
        projected_err_readings: dict[str, ThermalReading] = {}
        not_in_ch_readings: dict[str, ThermalReading] = {}
        strip_obs_alarm_channels: set[str] = set()
        for ch in th.monitor_channels:
            if ch not in snap.readings:
                continue
            r = snap.readings[ch]
            k_in, s_in, a_in = _reading_field_in_curve(
                r, acq_end_s=acq_end_s, acq_end_perf_ns=acq_end_perf_ns
            )
            if k_in and s_in and a_in:
                in_ch_readings[ch] = r
                continue
            if _reading_has_definite_in_curve_issue(
                r,
                ch,
                k_in=k_in,
                s_in=s_in,
                a_in=a_in,
                th=th,
                setpoint_k=setpoint_k,
            ):
                if not a_in:
                    strip_obs_alarm_channels.add(ch)
                projected_err_readings[ch] = _project_partial_reading(
                    r, k_in=k_in, s_in=s_in, a_in=a_in
                )
            else:
                not_in_ch_readings[ch] = r

        htr_in_curve, htr_mono = _heater_output_is_in_curve(
            snap, acq_end_s=acq_end_s, acq_end_perf_ns=acq_end_perf_ns
        )
        if (
            htr_in_curve
            and htr_mono is not None
            and max(0.0, acq_end_s - htr_mono) <= th.max_chunk_sample_age_s
        ):
            latest_htr_pct = snap.heater_output_pct
            latest_htr_start_mono = snap.heater_output_started_monotonic_s
            latest_htr_done_mono = snap.heater_output_completed_monotonic_s
            latest_htr_start_perf_ns = snap.heater_output_started_perf_ns
            latest_htr_done_perf_ns = snap.heater_output_completed_perf_ns

        missing_in_curve = (
            any(ch not in snap.readings for ch in th.monitor_channels) and snap_in_curve
        )
        if not in_ch_readings and not projected_err_readings and not missing_in_curve:
            post_safety.append(snap)
        else:
            latest_in_curve_readings.update(in_ch_readings)
            latest_in_curve_readings.update(projected_err_readings)
            needs_reading_proj = bool(not_in_ch_readings or projected_err_readings)
            needs_htr_proj = snap.heater_output_pct is not None and not htr_in_curve
            if not needs_reading_proj and not needs_htr_proj:
                in_curve.append(snap)
            else:
                repl_kwargs: dict[str, Any] = {}
                if needs_reading_proj:
                    projected_readings: dict[str, ThermalReading] = dict(in_ch_readings)
                    projected_readings.update(projected_err_readings)
                    for ch in not_in_ch_readings:
                        if ch in latest_in_curve_readings:
                            projected_readings[ch] = latest_in_curve_readings[ch]
                    repl_kwargs["readings"] = projected_readings
                    dropped_obs_chs = set(not_in_ch_readings) | strip_obs_alarm_channels
                    if snap.observed_alarms and any(
                        ch in snap.observed_alarms for ch in dropped_obs_chs
                    ):
                        repl_kwargs["observed_alarms"] = {
                            ch: al
                            for ch, al in snap.observed_alarms.items()
                            if ch not in dropped_obs_chs
                        }
                    if snap.observed_alarm_intervals and any(
                        ch in snap.observed_alarm_intervals for ch in dropped_obs_chs
                    ):
                        repl_kwargs["observed_alarm_intervals"] = {
                            ch: iv
                            for ch, iv in snap.observed_alarm_intervals.items()
                            if ch not in dropped_obs_chs
                        }
                if needs_htr_proj:
                    repl_kwargs["heater_output_pct"] = latest_htr_pct
                    repl_kwargs["heater_output_started_monotonic_s"] = latest_htr_start_mono
                    repl_kwargs["heater_output_completed_monotonic_s"] = latest_htr_done_mono
                    repl_kwargs["heater_output_started_perf_ns"] = latest_htr_start_perf_ns
                    repl_kwargs["heater_output_completed_perf_ns"] = latest_htr_done_perf_ns
                in_curve.append(replace(snap, **repl_kwargs))
                post_safety.append(snap)

    return tuple(in_curve), tuple(post_safety)


def _evaluate_thermal_window(
    snaps: Sequence[ThermalSnapshot],
    *,
    pre_snap: ThermalSnapshot | None,
    overflowed: bool,
    th: ThermalPlanConfig,
    setpoint_k: float | None,
    post_now_s: float,
) -> _ThermalCheckResult:
    """Retain and evaluate every snapshot collected between pre- and post-sweep checkpoints."""
    if not snaps:
        if overflowed:
            return _ThermalCheckResult(
                heater_fault=None,
                fresh_and_valid=False,
                drift_ok=False,
                reason="Thermal snapshot ring buffer overflowed during sweep",
                is_stale=True,
            )
        return _check_thermal_snapshot(
            pre_snap, th, setpoint_k=setpoint_k, now_s=post_now_s
        )

    any_invalid = False
    invalid_reason: str | None = None
    invalid_is_stale = False
    alarm_reason: str | None = None
    any_drift = False
    drift_reason: str | None = None
    drift_fault_reason: str | None = None

    prev_s: ThermalSnapshot | None = pre_snap
    prev_ch_ts: dict[str, float] = {}
    if pre_snap is not None and pre_snap.comm_ok:
        for ch in th.monitor_channels:
            pre_r = pre_snap.readings.get(ch)
            if pre_r is not None and pre_r.is_valid and pre_r.raw_status_code == 0:
                prev_ch_ts[ch] = pre_r.monotonic_s

    for idx, snap in enumerate(snaps):
        if prev_s is None or snap.sequence_id != prev_s.sequence_id:
            if snap.comm_ok:
                for ch in th.monitor_channels:
                    curr_r = snap.readings.get(ch)
                    if curr_r is None or not curr_r.is_valid or curr_r.raw_status_code != 0:
                        continue
                    curr_ts = curr_r.monotonic_s
                    if ch in prev_ch_ts:
                        ch_gap_s = curr_ts - prev_ch_ts[ch]
                        if ch_gap_s < 0.0:
                            any_invalid = True
                            if invalid_reason is None:
                                invalid_reason = (
                                    f"Sensor {ch} timestamp moved backwards ({ch_gap_s:.2f}s)"
                                )
                                invalid_is_stale = False
                        elif ch_gap_s > th.max_chunk_sample_age_s:
                            any_invalid = True
                            if invalid_reason is None:
                                invalid_reason = (
                                    f"Sensor {ch} sampling gap {ch_gap_s:.2f}s exceeds "
                                    f"max_chunk_sample_age_s ({th.max_chunk_sample_age_s:.2f}s)"
                                )
                                invalid_is_stale = True
                    prev_ch_ts[ch] = curr_ts
            elif prev_s is not None:
                gap_s = snap.captured_monotonic_s - prev_s.captured_monotonic_s
                if gap_s > th.max_chunk_sample_age_s:
                    any_invalid = True
                    if invalid_reason is None:
                        invalid_reason = (
                            f"Thermal sampling gap {gap_s:.2f}s exceeds max_chunk_sample_age_s "
                            f"({th.max_chunk_sample_age_s:.2f}s)"
                        )
                        invalid_is_stale = True
            if prev_s is not None and not prev_s.comm_ok and snap.comm_ok:
                gap_s = snap.captured_monotonic_s - prev_s.captured_monotonic_s
                if gap_s > th.max_chunk_sample_age_s:
                    any_invalid = True
                    if invalid_reason is None:
                        invalid_reason = (
                            f"Thermal sampling gap {gap_s:.2f}s exceeds max_chunk_sample_age_s "
                            f"({th.max_chunk_sample_age_s:.2f}s)"
                        )
                        invalid_is_stale = True
        eval_t = (
            post_now_s
            if idx == len(snaps) - 1
            else min(snap.captured_monotonic_s, post_now_s)
        )
        chk = _check_thermal_snapshot(snap, th, setpoint_k=setpoint_k, now_s=eval_t)
        if chk.heater_fault is not None or chk.control_fault is not None:
            return chk
        if chk.alarm_fault is not None and alarm_reason is None:
            alarm_reason = chk.alarm_fault
        if chk.drift_fault is not None:
            any_drift = True
            if drift_fault_reason is None:
                drift_fault_reason = chk.drift_fault
            if drift_reason is None:
                drift_reason = chk.drift_fault
        if not chk.fresh_and_valid:
            any_invalid = True
            if invalid_reason is None:
                invalid_reason = chk.reason
                invalid_is_stale = chk.is_stale
        elif not chk.drift_ok and chk.alarm_fault is None:
            any_drift = True
            if drift_reason is None:
                drift_reason = chk.reason
        prev_s = snap

    if overflowed:
        any_invalid = True
        if invalid_reason is None:
            invalid_reason = "Thermal snapshot ring buffer overflowed during sweep"
            invalid_is_stale = True

    return _ThermalCheckResult(
        heater_fault=None,
        fresh_and_valid=(not any_invalid),
        drift_ok=(not any_drift and not any_invalid and alarm_reason is None),
        reason=(
            invalid_reason
            if any_invalid
            else (alarm_reason if alarm_reason is not None else drift_reason)
        ),
        is_stale=invalid_is_stale,
        alarm_fault=alarm_reason,
        drift_fault=drift_fault_reason,
    )


@dataclass(frozen=True)
class RunResult:
    """Final auditable summary returned by SweepEngine.run()."""

    run_id: str
    run_dir: Path
    final_state: str
    completed_chunks: int
    incomplete_chunks: int
    total_expected_chunks: int
    shutdown_report: ShutdownReport
    observer_errors: tuple[str, ...] = ()
    close_errors: tuple[str, ...] = ()
    error: str | None = None
    timing_summary: SweepTimingSummary | None = None
    thermal_shutdown_report: ThermalShutdownReport | None = None
    stabilization_reports: tuple[StabilizationReport, ...] = ()


def _validate_inventory_match(
    live: MainframeInventory, expected: MainframeInventory
) -> None:
    """Verify connected live hardware matches an explicit --inventory expectation."""
    mismatches: list[str] = []
    if live.family != expected.family:
        mismatches.append(f"family live={live.family.value} != expected={expected.family.value}")
    if expected.model and live.model.upper() != expected.model.upper():
        mismatches.append(f"model live={live.model!r} != expected={expected.model!r}")
    if (
        expected.raw_idn.strip()
        and live.raw_idn.strip()
        and live.raw_idn.strip() != expected.raw_idn.strip()
    ):
        mismatches.append(f"*IDN? live={live.raw_idn!r} != expected={expected.raw_idn!r}")

    live_slots = {s: c.module_type.value for s, c in live.slots.items()}
    exp_slots = {s: c.module_type.value for s, c in expected.slots.items()}
    if live_slots != exp_slots:
        mismatches.append(f"slots live={live_slots} != expected={exp_slots}")

    if mismatches:
        raise ProtocolError(
            "Connected instrument failed --inventory identity verification: "
            + "; ".join(mismatches)
        )


def _apply_narrowed_inventory_constraints(
    live: MainframeInventory, expected: MainframeInventory
) -> MainframeInventory:
    """Intersect narrowed per-slot limits/ranges/features from validated ``expected`` inventory."""
    narrowed_slots: dict[int, SMUSlotCapability] = {}
    for slot, live_cap in live.slots.items():
        exp_cap = expected.slots.get(slot)
        if exp_cap is None:
            narrowed_slots[slot] = live_cap
            continue
        canon_exp = build_slot_capability(
            slot,
            exp_cap.module_type,
            revision=exp_cap.revision,
            has_verified_asu=exp_cap.has_verified_asu,
        )
        updated_ranges: dict[str, frozenset[int]] = {}
        for attr in (
            "valid_v_source_ranges",
            "valid_v_meas_ranges",
            "valid_i_source_ranges",
            "valid_i_meas_ranges",
        ):
            excluded = getattr(canon_exp, attr) - getattr(exp_cap, attr)
            updated_ranges[attr] = getattr(live_cap, attr) - excluded
        narrowed_slots[slot] = replace(
            live_cap,
            max_voltage_v=min(live_cap.max_voltage_v, exp_cap.max_voltage_v),
            max_power_w=min(live_cap.max_power_w, exp_cap.max_power_w),
            supports_hsadc=live_cap.supports_hsadc and exp_cap.supports_hsadc,
            supports_hradc=live_cap.supports_hradc and exp_cap.supports_hradc,
            valid_v_source_ranges=updated_ranges["valid_v_source_ranges"],
            valid_v_meas_ranges=updated_ranges["valid_v_meas_ranges"],
            valid_i_source_ranges=updated_ranges["valid_i_source_ranges"],
            valid_i_meas_ranges=updated_ranges["valid_i_meas_ranges"],
        )
    return replace(live, slots=narrowed_slots)


class _SerialTaskRunner:
    """Single-worker serial executor keeping the VISA thread responsive to cancellation."""

    def __init__(
        self,
        name: str,
        *,
        base_ctx: contextvars.Context | None = None,
    ) -> None:
        self._name = name
        self._base_ctx = base_ctx
        self._queue: queue.Queue[Callable[[], None] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop_sent = False

    @property
    def has_active_worker(self) -> bool:
        """Return True if the worker thread was started and has not yet been closed."""
        return self._thread is not None and (
            self._thread.ident is not None or self._thread.is_alive()
        )

    def _ensure_started(self) -> None:
        if self._thread is not None:
            return
        thread = threading.Thread(
            target=self._worker_loop,
            name=self._name,
            daemon=True,
        )
        started = False
        try:
            thread.start()
            started = True
        finally:
            if started or thread.is_alive() or thread.ident is not None:
                self._thread = thread

    def _worker_loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            job()

    def _submit(self, fn: Callable[[], Any]) -> tuple[threading.Event, list[Any]]:
        self._ensure_started()
        done = threading.Event()
        outcome: list[Any] = [None, None]
        ctx = self._base_ctx

        def _job() -> None:
            try:
                outcome[0] = ctx.run(fn) if ctx is not None else fn()
            except BaseException as exc:
                outcome[1] = exc
            finally:
                done.set()

        self._queue.put(_job)
        return done, outcome

    def run_sync(self, fn: Callable[[], Any]) -> Any:
        """Run ``fn`` on the serial worker and return its result on completion."""
        done, outcome = self._submit(fn)
        while not done.wait(timeout=0.025):
            pass
        if outcome[1] is not None:
            raise outcome[1]
        return outcome[0]

    def run_cancellable(
        self,
        fn: Callable[[], Any],
        token: CancellationToken,
        *,
        on_cancel: Callable[[], None],
        extra_cancel: Callable[[], bool] | None = None,
    ) -> Any:
        """Run ``fn`` on worker while letting the calling VISA thread run ``on_cancel``."""
        self._ensure_started()
        wake = threading.Event()
        done = threading.Event()
        outcome: list[Any] = [None, None]
        ctx = self._base_ctx

        def _job() -> None:
            try:
                outcome[0] = ctx.run(fn) if ctx is not None else fn()
            except BaseException as exc:
                outcome[1] = exc
            finally:
                done.set()
                wake.set()

        self._queue.put(_job)
        unsubscribe = token._register_wake_event(wake)
        cancel_handled = False
        try:
            while True:
                wake.clear()
                cancel_triggered = token.mode != CancelMode.NONE or (
                    extra_cancel is not None and extra_cancel()
                )
                if not cancel_handled and cancel_triggered:
                    cancel_handled = True
                    on_cancel()
                    while not done.wait(timeout=0.025):
                        pass
                    break
                if done.is_set():
                    break
                wake.wait(timeout=0.025)
        finally:
            unsubscribe()

        if outcome[1] is not None:
            raise outcome[1]
        return outcome[0]

    def close(self) -> None:
        th = self._thread
        if th is not None and (th.ident is not None or th.is_alive()):
            if not self._stop_sent:
                self._stop_sent = True
                self._queue.put(None)
            th.join()
        if th is None or not th.is_alive():
            self._thread = None


def _wait_event_cancellable(
    done: threading.Event,
    wake: threading.Event,
    token: CancellationToken,
    *,
    on_cancel: Callable[[], None],
) -> None:
    """Wait reactively on ``done`` while running ``on_cancel`` before waiting on abort."""
    if done.is_set():
        return
    unsubscribe = token._register_wake_event(wake)
    cancel_handled = False
    try:
        while True:
            wake.clear()
            if not cancel_handled and token.mode != CancelMode.NONE:
                cancel_handled = True
                on_cancel()
                while not done.wait(timeout=0.025):
                    pass
                break
            if done.is_set():
                break
            wake.wait(timeout=0.025)
    finally:
        unsubscribe()


class SweepCallbackQueue:
    """Thread-safe queue marshaling SweepEngine callbacks back to an affine consumer thread.

    ``SweepEngine.run()`` invokes ``on_chunk`` and ``on_progress`` serially on a dedicated
    worker thread (preserving caller ``contextvars``) so a slow or blocked observer never
    stalls electrical abort or verified shutdown. Thread-affine clients (such as SQLite
    connections or UI event loops) can pass ``emit_chunk`` / ``emit_progress`` directly or
    run the sweep via ``run_on_worker()`` to process every notification on the owning thread.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._run_lock = threading.Lock()
        self._active_run = False

    def emit_chunk(self, chunk: SweepChunk) -> None:
        """Enqueue a ``SweepChunk`` notification without blocking the caller."""
        self._queue.put(("chunk", chunk))

    def emit_progress(self, completed: int, total: int, elapsed_s: float) -> None:
        """Enqueue a progress update without blocking the caller."""
        self._queue.put(("progress", (completed, total, elapsed_s)))

    def emit_xe_in_flight(self) -> None:
        """Enqueue an ``XE`` in-flight notification without blocking the caller."""
        self._queue.put(("xe_in_flight", None))

    @staticmethod
    def _dispatch_item(
        kind: str,
        payload: Any,
        *,
        on_chunk: Callable[[SweepChunk], None] | None,
        on_progress: Callable[[int, int, float], None] | None,
        on_xe_in_flight: Callable[[], None] | None,
        observer_errors: list[str] | None,
    ) -> None:
        try:
            if kind == "chunk" and on_chunk is not None:
                on_chunk(payload)
            elif kind == "progress" and on_progress is not None:
                completed, total, elapsed_s = payload
                on_progress(completed, total, elapsed_s)
            elif kind == "xe_in_flight" and on_xe_in_flight is not None:
                on_xe_in_flight()
        except Exception as exc:
            if kind == "chunk":
                c_id = getattr(payload, "chunk_id", "?")
                msg = f"on_chunk error (chunk {c_id}): {exc}"
            else:
                msg = f"on_{kind} error: {exc}"
            if observer_errors is not None:
                observer_errors.append(msg)
            logger.exception("Queued callback observer on_%s failed", kind)

    def drain(
        self,
        *,
        on_chunk: Callable[[SweepChunk], None] | None = None,
        on_progress: Callable[[int, int, float], None] | None = None,
        on_xe_in_flight: Callable[[], None] | None = None,
        observer_errors: list[str] | None = None,
    ) -> int:
        """Dispatch all currently queued notifications synchronously on the calling thread."""
        processed = 0
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                break
            processed += 1
            self._dispatch_item(
                kind,
                payload,
                on_chunk=on_chunk,
                on_progress=on_progress,
                on_xe_in_flight=on_xe_in_flight,
                observer_errors=observer_errors,
            )
        return processed

    def run_on_worker(
        self,
        engine: SweepEngine,
        plan: ExperimentPlan,
        out_dir: str | Path,
        *,
        cancel_token: CancellationToken | None = None,
        on_chunk: Callable[[SweepChunk], None] | None = None,
        on_progress: Callable[[int, int, float], None] | None = None,
        on_xe_in_flight: Callable[[], None] | None = None,
        **run_kwargs: Any,
    ) -> RunResult:
        """Execute ``engine.run()`` on a dedicated VISA worker and run callbacks here."""
        with self._run_lock:
            if self._active_run:
                raise RuntimeError(
                    "SweepCallbackQueue.run_on_worker() does not allow concurrent active runs"
                )
            self._active_run = True

        done_box: list[tuple[RunResult | None, BaseException | None] | None] = [None]
        local_observer_errors: list[str] = []
        join_sigint_received = False
        cleanup_interrupt_exc: BaseException | None = None
        run_result: RunResult | None = None

        try:
            if engine.backend.session.is_open:
                raise ValueError(
                    "SweepCallbackQueue.run_on_worker requires an unconnected backend so "
                    "the VISA worker exclusively owns the session"
                )
            token = cancel_token or CancellationToken()

            def _abort_worker_nonblocking(reason_str: str) -> None:
                changed, listeners = token._transition_active_abort(reason_str)
                if changed and listeners:
                    try:
                        threading.Thread(
                            target=CancellationToken._invoke_listeners,
                            args=(listeners,),
                            name="pyvar3-abort-listeners",
                            daemon=True,
                        ).start()
                    except Exception:
                        pass

            with _WorkerSigintGuard(
                _abort_worker_nonblocking, token=token
            ) as worker_sigint_guard:
                if worker_sigint_guard.protection_required and not worker_sigint_guard.active:
                    raise RuntimeError(
                        "Worker SIGINT guard failed to arm before VISA worker launch"
                    )
                try:
                    with attest_bridge_wakeup_ownership(token):
                        caller_ctx = contextvars.copy_context()
                    run_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
                    worker_entered = threading.Event()
                    worker_started = False
                    worker_done_received = False

                    def _emit_local_chunk(ch: SweepChunk) -> None:
                        run_queue.put(("chunk", ch))

                    def _emit_local_progress(
                        completed: int, total: int, elapsed_s: float
                    ) -> None:
                        run_queue.put(("progress", (completed, total, elapsed_s)))

                    def _emit_local_xe() -> None:
                        run_queue.put(("xe_in_flight", None))

                    def _visa_worker() -> None:
                        worker_entered.set()
                        res: RunResult | None = None
                        exc: BaseException | None = None
                        try:
                            res = engine.run(
                                plan,
                                out_dir,
                                cancel_token=token,
                                on_chunk=(_emit_local_chunk if on_chunk is not None else None),
                                on_progress=(
                                    _emit_local_progress if on_progress is not None else None
                                ),
                                on_xe_in_flight=(
                                    _emit_local_xe if on_xe_in_flight is not None else None
                                ),
                                **run_kwargs,
                            )
                        except BaseException as worker_exc:
                            exc = worker_exc
                        finally:
                            done_box[0] = (res, exc)
                            run_queue.put(("_done", None))

                    worker = threading.Thread(
                        target=lambda: caller_ctx.run(_visa_worker),
                        name="pyvar3-visa-worker",
                        daemon=True,
                    )

                    coordinator_exc: BaseException | None = None
                    join_sigint_state: _SigintDeferState | None = None
                    cleanup_retry_count = 0
                    abort_issued = False
                    try:
                        if not worker_sigint_guard.poll_received():
                            with _defer_sigint_during_shutdown() as start_sigint:
                                worker.start()
                                worker_started = True
                            if start_sigint.received:
                                raise KeyboardInterrupt(
                                    "SIGINT received while starting VISA worker"
                                )

                        while not worker_sigint_guard.poll_received():
                            while True:
                                if worker_sigint_guard.poll_received():
                                    kind = "_sigint"
                                    payload = None
                                    break
                                try:
                                    kind, payload = run_queue.get(timeout=0.025)
                                    break
                                except queue.Empty:
                                    if worker_sigint_guard.poll_received():
                                        kind = "_sigint"
                                        payload = None
                                        break
                                    if not worker.is_alive():
                                        try:
                                            kind, payload = run_queue.get_nowait()
                                            break
                                        except queue.Empty as empty_exc:
                                            raise RuntimeError(
                                                "VISA worker exited unexpectedly before "
                                                "publishing completion"
                                            ) from empty_exc
                                    continue
                            if worker_sigint_guard.poll_received() or kind == "_sigint":
                                break
                            if kind == "_done":
                                worker_done_received = True
                                worker_sigint_guard.disarm_abort()
                                break
                            self._dispatch_item(
                                kind,
                                payload,
                                on_chunk=on_chunk,
                                on_progress=on_progress,
                                on_xe_in_flight=on_xe_in_flight,
                                observer_errors=local_observer_errors,
                            )
                    except BaseException as exc:
                        coordinator_exc = exc
                        raise
                    finally:
                        while True:
                            try:
                                with _defer_sigint_during_shutdown() as join_sigint:
                                    worker_launched = (
                                        worker_started
                                        or worker.is_alive()
                                        or worker.ident is not None
                                        or worker_entered.is_set()
                                    )
                                    if (
                                        worker_launched
                                        and not worker_done_received
                                        and (worker.is_alive() or done_box[0] is None)
                                        and not abort_issued
                                    ):
                                        _abort_worker_nonblocking(
                                            type(coordinator_exc).__name__
                                            if coordinator_exc is not None
                                            else (
                                                "SIGINT"
                                                if worker_sigint_guard.poll_received()
                                                else "Coordinator exited"
                                            )
                                        )
                                        abort_issued = True
                                    if worker_launched:
                                        while worker.is_alive() or (
                                            worker_entered.is_set() and done_box[0] is None
                                        ):
                                            try:
                                                worker.join(timeout=0.05)
                                            except RuntimeError:
                                                if (
                                                    not worker.is_alive()
                                                    and done_box[0] is not None
                                                ):
                                                    break
                                                time.sleep(0.005)
                                            except BaseException as join_exc:
                                                if isinstance(join_exc, KeyboardInterrupt):
                                                    join_sigint_received = True
                                                else:
                                                    if cleanup_interrupt_exc is None:
                                                        cleanup_interrupt_exc = join_exc
                                                    cleanup_retry_count += 1
                                                    if cleanup_retry_count > 16:
                                                        raise
                                                if (
                                                    not worker_done_received
                                                    and (worker.is_alive() or done_box[0] is None)
                                                    and not abort_issued
                                                ):
                                                    _abort_worker_nonblocking(
                                                        type(join_exc).__name__
                                                    )
                                                    abort_issued = True
                                if join_sigint.received:
                                    join_sigint_received = True
                                    if join_sigint_state is None:
                                        join_sigint_state = join_sigint
                                break
                            except BaseException as outer_join_exc:
                                if isinstance(outer_join_exc, KeyboardInterrupt):
                                    join_sigint_received = True
                                else:
                                    if cleanup_interrupt_exc is None:
                                        cleanup_interrupt_exc = outer_join_exc
                                    cleanup_retry_count += 1
                                    if cleanup_retry_count > 16:
                                        raise
                                continue

                        if coordinator_exc is not None:
                            if done_box[0] is not None:
                                _w_res, w_exc = done_box[0]
                            else:
                                _w_res, w_exc = None, None
                            w_run_dir = (
                                getattr(w_exc, "run_dir", None)
                                if w_exc is not None
                                else (
                                    getattr(_w_res, "run_dir", None)
                                    if _w_res is not None
                                    else None
                                )
                            )
                            w_sd_rep = (
                                getattr(w_exc, "shutdown_report", None)
                                if w_exc is not None
                                else (
                                    getattr(_w_res, "shutdown_report", None)
                                    if _w_res is not None
                                    else None
                                )
                            )
                            if (
                                w_sd_rep is None
                                and engine.backend.session_unconfirmed_shutdown is not None
                            ):
                                w_sd_rep = engine.backend.session_unconfirmed_shutdown
                            w_close_raw = (
                                getattr(w_exc, "close_errors", ())
                                if w_exc is not None
                                else (
                                    getattr(_w_res, "close_errors", ())
                                    if _w_res is not None
                                    else ()
                                )
                            )
                            w_close_errs = tuple(w_close_raw) if w_close_raw else ()
                            w_th_sd_rep = (
                                getattr(w_exc, "thermal_shutdown_report", None)
                                if w_exc is not None
                                else (
                                    getattr(_w_res, "thermal_shutdown_report", None)
                                    if _w_res is not None
                                    else None
                                )
                            )
                            _attach_teardown_evidence(
                                coordinator_exc,
                                run_dir=w_run_dir,
                                shutdown_report=w_sd_rep,
                                close_errors=w_close_errs,
                                thermal_shutdown_report=w_th_sd_rep,
                            )
                            if w_exc is not None and not isinstance(
                                w_exc, MeasurementAbortedError
                            ):
                                attach_exception_note(
                                    coordinator_exc,
                                    f"VISA worker error during abort cleanup: {w_exc}",
                                )
                            if join_sigint_received or (
                                worker_sigint_guard.active
                                and worker_sigint_guard.poll_received()
                            ):
                                attach_exception_note(
                                    coordinator_exc,
                                    "SIGINT received while awaiting VISA worker safe shutdown",
                                )
                            if cleanup_interrupt_exc is not None:
                                attach_exception_note(
                                    coordinator_exc,
                                    f"{type(cleanup_interrupt_exc).__name__} received while "
                                    f"awaiting VISA worker safe shutdown: {cleanup_interrupt_exc}",
                                )

                    if not worker_sigint_guard.poll_received():
                        assert done_box[0] is not None
                        res, exc = done_box[0]
                        if exc is not None:
                            if join_sigint_received:
                                attach_exception_note(
                                    exc,
                                    "SIGINT received while awaiting VISA worker safe shutdown",
                                )
                            if cleanup_interrupt_exc is not None:
                                attach_exception_note(
                                    exc,
                                    f"{type(cleanup_interrupt_exc).__name__} received while "
                                    f"awaiting VISA worker safe shutdown: {cleanup_interrupt_exc}",
                                )
                            raise exc
                        if join_sigint_received:
                            if (
                                join_sigint_state is not None
                                and not join_sigint_state.is_default_handler
                            ):
                                try:
                                    join_sigint_state.replay_deferred()
                                except BaseException as sig_exc:
                                    if res is not None:
                                        attach_exception_note(
                                            sig_exc,
                                            f"Measurement run finished in {res.run_dir} "
                                            "with confirmed safe shutdown",
                                        )
                                        _attach_teardown_evidence(
                                            sig_exc,
                                            run_dir=res.run_dir,
                                            shutdown_report=res.shutdown_report,
                                            close_errors=res.close_errors,
                                            thermal_shutdown_report=res.thermal_shutdown_report,
                                        )
                                    raise
                            else:
                                inter_exc = KeyboardInterrupt(
                                    "SIGINT received while awaiting VISA worker safe shutdown"
                                )
                                if res is not None:
                                    attach_exception_note(
                                        inter_exc,
                                        f"Measurement run finished in {res.run_dir} "
                                        "with confirmed safe shutdown",
                                    )
                                    _attach_teardown_evidence(
                                        inter_exc,
                                        run_dir=res.run_dir,
                                        shutdown_report=res.shutdown_report,
                                        close_errors=res.close_errors,
                                        thermal_shutdown_report=res.thermal_shutdown_report,
                                    )
                                raise inter_exc
                        if cleanup_interrupt_exc is not None:
                            if res is not None:
                                attach_exception_note(
                                    cleanup_interrupt_exc,
                                    f"Measurement run finished in {res.run_dir} "
                                    "with confirmed safe shutdown",
                                )
                                _attach_teardown_evidence(
                                    cleanup_interrupt_exc,
                                    run_dir=res.run_dir,
                                    shutdown_report=res.shutdown_report,
                                    close_errors=res.close_errors,
                                    thermal_shutdown_report=res.thermal_shutdown_report,
                                )
                            raise cleanup_interrupt_exc
                        assert res is not None
                        if local_observer_errors:
                            run_result = replace(
                                res,
                                observer_errors=res.observer_errors + tuple(local_observer_errors),
                            )
                        else:
                            run_result = res
                finally:
                    with self._run_lock:
                        self._active_run = False
        except BaseException as early_exc:
            with self._run_lock:
                self._active_run = False
            if run_result is not None and isinstance(early_exc, KeyboardInterrupt):
                attach_exception_note(
                    early_exc,
                    f"Measurement run finished in {run_result.run_dir} "
                    "with confirmed safe shutdown",
                )
                _attach_teardown_evidence(
                    early_exc,
                    run_dir=run_result.run_dir,
                    shutdown_report=run_result.shutdown_report,
                    close_errors=run_result.close_errors,
                    thermal_shutdown_report=run_result.thermal_shutdown_report,
                )
            elif done_box[0] is not None and isinstance(early_exc, KeyboardInterrupt):
                w_res, w_exc = done_box[0]
                w_run_dir = (
                    getattr(w_exc, "run_dir", None)
                    if w_exc is not None
                    else (getattr(w_res, "run_dir", None) if w_res is not None else None)
                )
                w_sd_rep = (
                    getattr(w_exc, "shutdown_report", None)
                    if w_exc is not None
                    else (
                        getattr(w_res, "shutdown_report", None)
                        if w_res is not None
                        else None
                    )
                )
                if w_sd_rep is None and engine.backend.session_unconfirmed_shutdown is not None:
                    w_sd_rep = engine.backend.session_unconfirmed_shutdown
                w_close_raw = (
                    getattr(w_exc, "close_errors", ())
                    if w_exc is not None
                    else (getattr(w_res, "close_errors", ()) if w_res is not None else ())
                )
                w_th_sd_rep = (
                    getattr(w_exc, "thermal_shutdown_report", None)
                    if w_exc is not None
                    else (
                        getattr(w_res, "thermal_shutdown_report", None)
                        if w_res is not None
                        else None
                    )
                )
                _attach_teardown_evidence(
                    early_exc,
                    run_dir=w_run_dir,
                    shutdown_report=w_sd_rep,
                    close_errors=tuple(w_close_raw) if w_close_raw else (),
                    thermal_shutdown_report=w_th_sd_rep,
                )
            raise early_exc

        if worker_sigint_guard.received:
            if done_box[0] is not None:
                _w_res, w_exc = done_box[0]
            else:
                _w_res, w_exc = None, None
            w_run_dir = (
                getattr(w_exc, "run_dir", None)
                if w_exc is not None
                else (getattr(_w_res, "run_dir", None) if _w_res is not None else None)
            )
            w_sd_rep = (
                getattr(w_exc, "shutdown_report", None)
                if w_exc is not None
                else (getattr(_w_res, "shutdown_report", None) if _w_res is not None else None)
            )
            if w_sd_rep is None and engine.backend.session_unconfirmed_shutdown is not None:
                w_sd_rep = engine.backend.session_unconfirmed_shutdown
            w_close_raw = (
                getattr(w_exc, "close_errors", ())
                if w_exc is not None
                else (getattr(_w_res, "close_errors", ()) if _w_res is not None else ())
            )
            w_close_errs = tuple(w_close_raw) if w_close_raw else ()
            w_th_sd_rep = (
                getattr(w_exc, "thermal_shutdown_report", None)
                if w_exc is not None
                else (
                    getattr(_w_res, "thermal_shutdown_report", None)
                    if _w_res is not None
                    else None
                )
            )
            try:
                worker_sigint_guard.replay_deferred()
            except BaseException as sig_exc:
                _attach_teardown_evidence(
                    sig_exc,
                    run_dir=w_run_dir,
                    shutdown_report=w_sd_rep,
                    close_errors=w_close_errs,
                    thermal_shutdown_report=w_th_sd_rep,
                )
                if w_exc is not None and not isinstance(w_exc, MeasurementAbortedError):
                    attach_exception_note(
                        sig_exc,
                        f"VISA worker error during abort cleanup: {w_exc}",
                    )
                if join_sigint_received:
                    attach_exception_note(
                        sig_exc,
                        "SIGINT received while awaiting VISA worker safe shutdown",
                    )
                if cleanup_interrupt_exc is not None:
                    attach_exception_note(
                        sig_exc,
                        f"{type(cleanup_interrupt_exc).__name__} received while awaiting "
                        f"VISA worker safe shutdown: {cleanup_interrupt_exc}",
                    )
                raise
            if w_exc is not None:
                if join_sigint_received:
                    attach_exception_note(
                        w_exc,
                        "SIGINT received while awaiting VISA worker safe shutdown",
                    )
                if cleanup_interrupt_exc is not None:
                    attach_exception_note(
                        w_exc,
                        f"{type(cleanup_interrupt_exc).__name__} received while awaiting "
                        f"VISA worker safe shutdown: {cleanup_interrupt_exc}",
                    )
                raise w_exc
            if cleanup_interrupt_exc is not None:
                if _w_res is not None:
                    attach_exception_note(
                        cleanup_interrupt_exc,
                        f"Measurement run finished in {_w_res.run_dir} "
                        "with confirmed safe shutdown",
                    )
                    _attach_teardown_evidence(
                        cleanup_interrupt_exc,
                        run_dir=_w_res.run_dir,
                        shutdown_report=_w_res.shutdown_report,
                        close_errors=_w_res.close_errors,
                    )
                raise cleanup_interrupt_exc
            if _w_res is not None:
                if local_observer_errors:
                    return replace(
                        _w_res,
                        observer_errors=_w_res.observer_errors + tuple(local_observer_errors),
                    )
                return _w_res
            raise KeyboardInterrupt("SIGINT received during queued measurement run")
        assert run_result is not None
        return run_result


class SweepEngine:
    """Unified N-dimensional streaming measurement engine over SMUInstrumentBackend."""

    def __init__(
        self,
        backend: SMUInstrumentBackend,
        *,
        thermal_backend: Model335Backend | None = None,
    ) -> None:
        self.backend = backend
        self.thermal_backend = thermal_backend
        self._latest_thermal_snapshot: ThermalSnapshot | None = None

    @property
    def latest_thermal_snapshot(self) -> ThermalSnapshot | None:
        """Return the latest immutable cached Model 335 snapshot (zero VISA I/O)."""
        return self._latest_thermal_snapshot

    def run(
        self,
        plan: ExperimentPlan,
        out_dir: str | Path,
        *,
        inventory: MainframeInventory | None = None,
        manual_slots: dict[int, SMUSlotCapability] | None = None,
        asu_slots: frozenset[int] = frozenset(),
        cancel_token: CancellationToken | None = None,
        on_chunk: Callable[[SweepChunk], None] | None = None,
        on_progress: Callable[[int, int, float], None] | None = None,
        on_xe_in_flight: Callable[[], None] | None = None,
        reset_instrument: bool = True,
        thermal_backend: Model335Backend | None = None,
        allow_mixed_sim_live: bool = False,
    ) -> RunResult:
        """Compile, validate, execute, stream to RunStore, and verify safe shutdown.

        Note: ``on_chunk`` and ``on_progress`` callbacks are always dispatched serially on a
        single dedicated worker thread (preserving caller ``contextvars`` across all curves),
        and ``on_xe_in_flight`` runs on a background thread so a blocked callback never stalls
        electrical abort or shutdown. Thread-affine clients (SQLite, UI event loops) should use
        :class:`SweepCallbackQueue` to marshal notifications to their owning thread.
        """
        if not isinstance(reset_instrument, bool):
            raise ValueError(
                f"reset_instrument must be a bool, got {reset_instrument!r}"
            )
        if not isinstance(allow_mixed_sim_live, bool):
            raise ValueError(
                f"allow_mixed_sim_live must be a bool, got {allow_mixed_sim_live!r}"
            )
        self._latest_thermal_snapshot = None
        with contextlib.ExitStack() as stack:
            stack.enter_context(self.backend._acquire_run_lease())
            active_th = thermal_backend or self.thermal_backend
            if plan.thermal is not None and active_th is not None:
                stack.enter_context(active_th._acquire_run_lease())
            return self._run_with_lease(
                plan,
                out_dir,
                inventory=inventory,
                manual_slots=manual_slots,
                asu_slots=asu_slots,
                cancel_token=cancel_token,
                on_chunk=on_chunk,
                on_progress=on_progress,
                on_xe_in_flight=on_xe_in_flight,
                reset_instrument=reset_instrument,
                thermal_backend=thermal_backend,
                allow_mixed_sim_live=allow_mixed_sim_live,
            )

    def _run_with_lease(
        self,
        plan: ExperimentPlan,
        out_dir: str | Path,
        *,
        inventory: MainframeInventory | None = None,
        manual_slots: dict[int, SMUSlotCapability] | None = None,
        asu_slots: frozenset[int] = frozenset(),
        cancel_token: CancellationToken | None = None,
        on_chunk: Callable[[SweepChunk], None] | None = None,
        on_progress: Callable[[int, int, float], None] | None = None,
        on_xe_in_flight: Callable[[], None] | None = None,
        reset_instrument: bool = True,
        thermal_backend: Model335Backend | None = None,
        allow_mixed_sim_live: bool = False,
    ) -> RunResult:
        if not isinstance(reset_instrument, bool):
            raise ValueError(
                f"reset_instrument must be a bool, got {reset_instrument!r}"
            )
        if not isinstance(allow_mixed_sim_live, bool):
            raise ValueError(
                f"allow_mixed_sim_live must be a bool, got {allow_mixed_sim_live!r}"
            )
        self.backend.safety_latch.assert_can_energize()
        token = cancel_token or CancellationToken()
        assert_bridge_cancellation_healthy(token)
        if plan.thermal is not None:
            run_token = CancellationToken()
            unlink_run_token = token._link_child_token(run_token)
        else:
            run_token = token

            def unlink_run_token() -> None:
                return None
        in_flight_thermal_fault_lock = threading.Lock()
        in_flight_thermal_faults: list[str] = []

        def _record_in_flight_thermal_fault(msg: str) -> None:
            with in_flight_thermal_fault_lock:
                if msg not in in_flight_thermal_faults:
                    in_flight_thermal_faults.append(msg)

        def _get_in_flight_thermal_fault() -> str | None:
            with in_flight_thermal_fault_lock:
                return in_flight_thermal_faults[0] if in_flight_thermal_faults else None

        th_cfg = plan.thermal
        active_thermal_backend: Model335Backend | None = None
        thermal_monitor: ThermalMonitor | None = None
        thermal_inventory: Model335Inventory | None = None
        thermal_shutdown_report: ThermalShutdownReport | None = None
        thermal_teardown_state: str = "not_started"
        stabilization_reports: list[StabilizationReport] = []
        smu_uri_sim = is_sim_resource(self.backend.resource)
        if th_cfg is not None:
            active_thermal_backend = thermal_backend or self.thermal_backend
            if active_thermal_backend is None:
                raise ThermalConfigurationError(
                    "ExperimentPlan requires a Lake Shore Model 335 thermal backend "
                    "(pass thermal_backend=... or --thermal-resource)"
                )
            th_uri_sim = is_sim_resource(active_thermal_backend.resource)
            if smu_uri_sim != th_uri_sim and not allow_mixed_sim_live:
                raise SafetyViolationError(
                    [
                        "Refusing mixed live and simulated instruments "
                        f"(smu={self.backend.resource!r} sim={smu_uri_sim}, "
                        f"thermal={active_thermal_backend.resource!r} sim={th_uri_sim}); "
                        "pass allow_mixed_sim_live=True (--allow-mixed-sim-live) to override."
                    ]
                )

        for s in asu_slots:
            if isinstance(s, bool) or not isinstance(s, int):
                raise ValueError(f"ASU slot id must be an integer, got {s!r}")
        merged_asu = frozenset(asu_slots)
        if inventory is not None:
            validate_inventory_slots(inventory)
            merged_asu = merged_asu | frozenset(
                s for s, cap in inventory.slots.items() if cap.has_verified_asu
            )

        self.backend.connect(sim_asu_slots=merged_asu)
        run_session_gen = self.backend.session_generation
        run_session_closed = False
        outer_exc: BaseException | None = None
        completed_run_dir: Path | None = None
        completed_shutdown_report: ShutdownReport | None = None
        thermal_connected_here = False
        thermal_connected_gen: int | None = None
        try:
            # Re-verify latch AFTER connect() resolves any VISA alias to its canonical resource.
            self.backend.safety_latch.assert_can_energize()

            # ALWAYS perform read-only identity & slot verification before compiling/energizing,
            # even when an explicit --inventory expectation file is supplied.
            active_inventory = self.backend.discover_inventory(
                asu_slots=merged_asu,
                manual_slots=manual_slots,
            )
            if inventory is not None:
                _validate_inventory_match(active_inventory, inventory)
                active_inventory = _apply_narrowed_inventory_constraints(
                    active_inventory, inventory
                )

            # Validate & compile BEFORE sending any output-enabling commands!
            compiled = PlanCompiler.compile(plan, active_inventory)

            # Pre-energize thermal discovery, unit/loop/standby validation & read-only monitor.
            # Heating (RAMP/SETP/RANGE) is NEVER enabled until RunStore cleanup is active,
            # cancellation is rechecked, and SMU outputs are verified OFF inside the try block.
            smu_tr_sim = bool(
                getattr(self.backend.session._raw_transport(), "is_simulated", smu_uri_sim)
            )
            th_tr_sim: bool | None = None
            if th_cfg is not None and active_thermal_backend is not None:
                if not active_thermal_backend.session.is_open:
                    active_thermal_backend.connect()
                    thermal_connected_here = True
                    thermal_connected_gen = active_thermal_backend.session.session_generation
                th_tr_sim = active_thermal_backend.is_simulated_transport
                if smu_tr_sim != th_tr_sim and not allow_mixed_sim_live:
                    raise SafetyViolationError(
                        [
                            "Refusing mixed live and simulated transports "
                            f"(smu={self.backend.resource!r} sim={smu_tr_sim}, "
                            f"thermal={active_thermal_backend.resource!r} sim={th_tr_sim}); "
                            "pass allow_mixed_sim_live=True (--allow-mixed-sim-live) to override."
                        ]
                    )
                thermal_inventory = active_thermal_backend.discover_inventory(
                    query_heater_status=True
                )
                if th_cfg.mode == "controlled_sweep":
                    active_thermal_backend.validate_control_mapping(
                        th_cfg.control_loop,
                        th_cfg.control_channel,
                        setpoints_k=compiled.temperature_setpoints_k,
                        safe_standby_setpoint_k=th_cfg.safe_standby_setpoint_k,
                        min_temp_k=th_cfg.min_temp_k,
                        max_temp_k=th_cfg.max_temp_k,
                        require_closed_loop=True,
                        require_heater_output=True,
                        check_channel_mapping=True,
                    )
                elif th_cfg.abort_thermal_policy == "restore_safe_setpoint":
                    active_thermal_backend.validate_control_mapping(
                        th_cfg.control_loop,
                        th_cfg.control_channel,
                        setpoints_k=(),
                        safe_standby_setpoint_k=th_cfg.safe_standby_setpoint_k,
                        min_temp_k=th_cfg.min_temp_k,
                        max_temp_k=th_cfg.max_temp_k,
                        require_closed_loop=True,
                        require_heater_output=True,
                        check_channel_mapping=True,
                    )
                elif th_cfg.abort_thermal_policy == "disable_heater":
                    active_thermal_backend.validate_control_mapping(
                        th_cfg.control_loop,
                        th_cfg.control_channel,
                        setpoints_k=(),
                        safe_standby_setpoint_k=None,
                        min_temp_k=th_cfg.min_temp_k,
                        max_temp_k=th_cfg.max_temp_k,
                        require_closed_loop=False,
                        require_heater_output=True,
                        check_channel_mapping=False,
                    )

                def _on_monitor_snapshot(
                    snap: ThermalSnapshot,
                    _cfg: ThermalPlanConfig = th_cfg,
                ) -> None:
                    self._latest_thermal_snapshot = snap
                    if snap.heater_status != HeaterStatus.NO_ERROR:
                        fault_msg = (
                            f"Model 335 loop {snap.control_loop} latched heater fault "
                            f"{snap.heater_status.name}"
                        )
                        _record_in_flight_thermal_fault(fault_msg)
                        run_token.request_active_abort(f"Thermal fault: {fault_msg}")
                        return
                    if (
                        _cfg.mode == "controlled_sweep"
                        or _cfg.missing_data_policy == "fail"
                        or _cfg.drift_during_sweep_policy == "fail"
                    ):
                        if _cfg.mode == "controlled_sweep":
                            obs_map = snap.live_control_mapping()
                            if obs_map is not None:
                                obs_mode, obs_ch = obs_map
                                if obs_ch != _cfg.control_channel:
                                    fault_msg = (
                                        f"Model 335 loop {snap.control_loop} control input "
                                        f"changed to {obs_ch or 'NONE'}, "
                                        f"expected {_cfg.control_channel}"
                                    )
                                    _record_in_flight_thermal_fault(fault_msg)
                                    run_token.request_active_abort(f"Thermal fault: {fault_msg}")
                                    return
                                if (
                                    obs_mode is not None
                                    and obs_mode != OutputControlMode.CLOSED_LOOP_PID
                                ):
                                    fault_msg = (
                                        f"Model 335 loop {snap.control_loop} control mode "
                                        f"changed to {obs_mode.name}, expected CLOSED_LOOP_PID"
                                    )
                                    _record_in_flight_thermal_fault(fault_msg)
                                    run_token.request_active_abort(f"Thermal fault: {fault_msg}")
                                    return
                        for mon_ch in _cfg.monitor_channels:
                            r = snap.readings.get(mon_ch)
                            if r is not None and r.alarm_active:
                                fault_msg = (
                                    f"Model 335 sensor {mon_ch} active temperature alarm "
                                    f"(high={int(r.alarm_high)}, low={int(r.alarm_low)})"
                                )
                                _record_in_flight_thermal_fault(fault_msg)
                                run_token.request_active_abort(
                                    f"Thermal fault: {fault_msg}"
                                )
                                return
                            obs_al = snap.observed_alarms.get(mon_ch)
                            if obs_al is not None and (obs_al[0] or obs_al[1]):
                                fault_msg = (
                                    f"Model 335 sensor {mon_ch} active temperature alarm "
                                    f"(high={int(obs_al[0])}, low={int(obs_al[1])})"
                                )
                                _record_in_flight_thermal_fault(fault_msg)
                                run_token.request_active_abort(
                                    f"Thermal fault: {fault_msg}"
                                )
                                return

                def _validate_control_feedback_snapshot(
                    snap: ThermalSnapshot | None,
                    action_label: str,
                    *,
                    _cfg: ThermalPlanConfig = th_cfg,
                ) -> ThermalSnapshot:
                    if snap is None:
                        raise ThermalFaultError(
                            f"No fresh Model 335 snapshot available before {action_label}"
                        )
                    if snap.heater_status != HeaterStatus.NO_ERROR:
                        raise ThermalFaultError(
                            f"Model 335 loop {snap.control_loop} latched heater fault "
                            f"{snap.heater_status.name} before {action_label}"
                        )
                    for mon_ch in _cfg.monitor_channels:
                        obs_al = snap.observed_alarms.get(mon_ch)
                        if obs_al is not None and (obs_al[0] or obs_al[1]):
                            raise ThermalFaultError(
                                f"Model 335 sensor {mon_ch} active temperature alarm "
                                f"(high={int(obs_al[0])}, low={int(obs_al[1])}) "
                                f"before {action_label}"
                            )
                        mr = snap.readings.get(mon_ch)
                        if mr is not None and mr.alarm_active:
                            raise ThermalFaultError(
                                f"Model 335 sensor {mon_ch} active temperature alarm "
                                f"(high={int(mr.alarm_high)}, low={int(mr.alarm_low)}) "
                                f"before {action_label}"
                            )
                    obs_map = snap.live_control_mapping()
                    if obs_map is not None:
                        obs_mode, obs_ch = obs_map
                        if obs_ch != _cfg.control_channel:
                            raise ThermalFaultError(
                                f"Model 335 loop {snap.control_loop} control input changed to "
                                f"{obs_ch or 'NONE'}, expected {_cfg.control_channel} "
                                f"before {action_label}"
                            )
                        if (
                            obs_mode is not None
                            and obs_mode != OutputControlMode.CLOSED_LOOP_PID
                        ):
                            raise ThermalFaultError(
                                f"Model 335 loop {snap.control_loop} control mode changed to "
                                f"{obs_mode.name}, expected CLOSED_LOOP_PID "
                                f"before {action_label}"
                            )
                    if not snap.comm_ok:
                        raise ThermalFaultError(
                            f"Model 335 communication error before {action_label}: "
                            f"{snap.last_error}"
                        )
                    ctrl_r = snap.readings.get(_cfg.control_channel)
                    if ctrl_r is None:
                        raise ThermalFaultError(
                            f"Missing control sensor {_cfg.control_channel} reading "
                            f"before {action_label}"
                        )
                    if (
                        not ctrl_r.is_valid
                        or ctrl_r.raw_status_code != 0
                        or not math.isfinite(ctrl_r.temperature_k)
                        or ctrl_r.temperature_k <= 0.0
                    ):
                        raise ThermalFaultError(
                            f"Control sensor {_cfg.control_channel} reading is invalid "
                            f"(RDGST={ctrl_r.raw_status_code:03d}) before {action_label}"
                        )
                    if ctrl_r.alarm_active:
                        raise ThermalFaultError(
                            f"Control sensor {_cfg.control_channel} active temperature alarm "
                            f"(high={int(ctrl_r.alarm_high)}, low={int(ctrl_r.alarm_low)}) "
                            f"before {action_label}"
                        )
                    age_s = max(0.0, time.monotonic() - ctrl_r.monotonic_s)
                    if age_s > _cfg.stabilization.max_sample_age_s:
                        raise ThermalFaultError(
                            f"Control sensor {_cfg.control_channel} reading age {age_s:.2f}s "
                            "exceeds max_sample_age_s "
                            f"({_cfg.stabilization.max_sample_age_s:.2f}s) "
                            f"before {action_label}"
                        )
                    return snap

                thermal_monitor = ThermalMonitor(
                    active_thermal_backend,
                    monitor_channels=th_cfg.monitor_channels,
                    control_loop=th_cfg.control_loop,
                    sensor_labels=th_cfg.sensor_labels,
                    poll_interval_s=th_cfg.poll_interval_s,
                    on_snapshot=_on_monitor_snapshot,
                )
                thermal_monitor.start()
                first_snap = thermal_monitor.wait_for_fresh_snapshot(
                    after_sequence_id=0,
                    timeout_s=max(2.0, th_cfg.poll_interval_s * 6.0),
                )
                if th_cfg.mode == "controlled_sweep":
                    _validate_control_feedback_snapshot(
                        first_snap, "starting controlled thermal sweep"
                    )

            execution_provenance: dict[str, Any] = {
                "smu_resource": self.backend.resource,
                "smu_is_simulated": smu_tr_sim,
                "thermal_resource": (
                    active_thermal_backend.resource
                    if th_cfg is not None and active_thermal_backend is not None
                    else None
                ),
                "thermal_is_simulated": th_tr_sim,
                "mixed_sim_live": (
                    bool(smu_tr_sim != th_tr_sim) if th_tr_sim is not None else False
                ),
                "mixed_sim_live_allowed": bool(allow_mixed_sim_live),
            }

            prev_shutdown_report = self.backend.safety_latch.snapshot().last_report
            store = RunStore.create_run(
                out_dir,
                compiled,
                active_inventory,
                plan,
                thermal_inventory=thermal_inventory,
                execution_provenance=execution_provenance,
            )

            completed_chunks = 0
            incomplete_chunks = 0
            observer_errors: list[str] = []
            primary_exc: BaseException | None = None
            aborted_flag = False
            abort_mode = "NONE"
            last_sweep_interrupted = False
            last_salvaged_points: int | None = None
            last_expected_points: int | None = None
            last_abort_readback_ok = True
            last_abort_readback_error: str | None = None
            last_auto_aborted_by_instrument = False
            last_instrument_errors: tuple[int, ...] = ()
            shutdown_report: ShutdownReport | None = None
            shutdown_report_gen: tuple[int, int] | None = None
            run_t0 = time.monotonic()
            t_config_s = 0.0
            t_outer_bias_s = 0.0
            t_acquisition_s = 0.0
            t_readback_parse_s = 0.0
            t_persistence_s = 0.0
            t_thermal_wait_s = 0.0
            t_shutdown_s = 0.0
            dv_commands_elided = 0
            _max_shutdown_attempts = 2
            shutdown_attempts = 0
            caller_ctx = contextvars.copy_context()
            store_runner = _SerialTaskRunner("pyvar3-store-worker")
            callback_runner = _SerialTaskRunner(
                "pyvar3-callback-worker", base_ctx=caller_ctx
            )
            in_flight_hooks: list[
                tuple[
                    threading.Thread,
                    threading.Event,
                    threading.Event,
                    list[Exception],
                    list[BaseException],
                ]
            ] = []
            deferred_logs: list[tuple[int, str, tuple[Any, ...]]] = []
            teardown_interrupt: BaseException | None = None
            teardown_sigint_state: _SigintDeferState | None = None
            provisional_checkpoint_failed = False
            terminal_finalize_failed = False
            provisional_checkpoint: tuple[Any, ...] | None = None
            provisional_final_state = "FAILED"

            def _flush_all_logs() -> None:
                for level, msg, args in deferred_logs:
                    try:
                        logger.log(level, msg, *args)
                    except Exception:
                        pass
                deferred_logs.clear()
                self.backend._flush_deferred_logs()

            def _attempt_verified_shutdown(
                sd_reason: str,
            ) -> tuple[ShutdownReport, Exception | None]:
                nonlocal shutdown_attempts, teardown_interrupt, teardown_sigint_state
                shutdown_attempts += 1
                prev_unconfirmed = self.backend.session_unconfirmed_shutdown
                prev_latch_rep = getattr(self.backend.safety_latch, "_last_report", None)
                try:
                    try:
                        with self.backend._deferred_shutdown_scope():
                            sd_res = self.backend.verified_safe_shutdown(sd_reason)
                    finally:
                        sd_inter, sd_sig = self.backend._consume_last_shutdown_interrupt()
                        if sd_inter is not None and teardown_interrupt is None:
                            teardown_interrupt = sd_inter
                        if (
                            sd_sig is not None
                            and sd_sig.received
                            and teardown_sigint_state is None
                        ):
                            teardown_sigint_state = sd_sig
                    return sd_res, None
                except Exception as sd_exc:
                    deferred_logs.append(
                        (logging.CRITICAL, "Safe shutdown raised unexpectedly: %s", (sd_exc,))
                    )
                    candidate = self.backend.session_unconfirmed_shutdown
                    if candidate is not None and candidate is not prev_unconfirmed:
                        if not candidate.confirmed_safe:
                            return candidate, sd_exc
                        return (
                            annotate_shutdown_report_latch_error(candidate, sd_exc),
                            sd_exc,
                        )
                    raw_prev = getattr(self.backend.safety_latch, "_last_report", None)
                    if (
                        isinstance(raw_prev, ShutdownReport)
                        and raw_prev is not prev_shutdown_report
                        and raw_prev is not prev_latch_rep
                    ):
                        if isinstance(sd_exc, SafetyLatchError):
                            return (
                                annotate_shutdown_report_latch_error(raw_prev, sd_exc),
                                sd_exc,
                            )
                        fail_msg = f"Safe shutdown failed: {sd_exc}"
                        return (
                            replace(
                                raw_prev,
                                confirmed_safe=False,
                                errors=tuple(dict.fromkeys((*raw_prev.errors, fail_msg))),
                            ),
                            sd_exc,
                        )
                    seed_cand = candidate if candidate is not None else None
                    prev_steps = seed_cand.steps_executed if seed_cand is not None else ()
                    prev_lop = seed_cand.lop_response if seed_cand is not None else None
                    prev_wz = seed_cand.wz_response if seed_cand is not None else None
                    prev_err = seed_cand.err_response if seed_cand is not None else None
                    prev_errors = seed_cand.errors if seed_cand is not None else ()
                    prev_trans = seed_cand.transition_errors if seed_cand is not None else ()
                    prev_attempts = seed_cand.failed_attempts if seed_cand is not None else ()
                    prev_dcl = (
                        seed_cand.abort_escalated_to_device_clear
                        if seed_cand is not None
                        else False
                    )
                    prev_lat = seed_cand.abort_latency_s if seed_cand is not None else None
                    all_errs = tuple(
                        dict.fromkeys((*prev_errors, f"Safe shutdown failed: {sd_exc}"))
                    )
                    return (
                        ShutdownReport(
                            confirmed_safe=False,
                            reason=sd_reason,
                            steps_executed=prev_steps,
                            lop_response=prev_lop,
                            wz_response=prev_wz,
                            err_response=prev_err,
                            errors=all_errs,
                            abort_escalated_to_device_clear=prev_dcl,
                            abort_latency_s=prev_lat,
                            disconnect_verified=False,
                            transition_errors=prev_trans,
                            failed_attempts=prev_attempts,
                        ),
                        sd_exc,
                    )

            def _persist_unconfirmed_report(rep: ShutdownReport) -> None:
                self.backend._session_unconfirmed_shutdown = rep
                self.backend._session_unconfirmed_latch_persisted = False
                try:
                    self.backend.safety_latch.record_shutdown(
                        rep, defer_log=deferred_logs
                    )
                except Exception:
                    self.backend._session_unconfirmed_latch_persisted = False
                else:
                    self.backend._session_unconfirmed_latch_persisted = True

            def _is_disconnect_persisted(rep: ShutdownReport | None) -> bool:
                return (
                    rep is not None
                    and self.backend.is_disconnect_verified_report(rep)
                    and getattr(self.backend, "_session_unconfirmed_latch_persisted", True)
                )

            run_transition_errors: list[str] = []
            run_saw_pre_zero_failed = False
            run_failed_attempts: list[dict[str, Any]] = []
            run_failed_attempt_keys: set[tuple[Any, ...]] = set()

            def _attempt_key(item: dict[str, Any]) -> tuple[Any, ...]:
                return (
                    item.get("timestamp_utc"),
                    item.get("reason"),
                    tuple(item.get("steps_executed") or ()),
                    tuple(item.get("errors") or ()),
                )

            def _append_failed_attempt(item: dict[str, Any]) -> None:
                key = _attempt_key(item)
                if key not in run_failed_attempt_keys:
                    run_failed_attempt_keys.add(key)
                    run_failed_attempts.append(dict(item))

            def _ensure_verified_shutdown(
                sd_reason: str,
                *,
                max_attempts: int = _max_shutdown_attempts,
                seed_transition_errors: Sequence[str] = (),
                seed_steps: Sequence[str] = (),
            ) -> ShutdownReport:
                nonlocal primary_exc, shutdown_report_gen, run_saw_pre_zero_failed
                nonlocal t_shutdown_s
                sd_t0 = time.monotonic()
                attempts_here = 0
                report: ShutdownReport | None = None
                last_exc: Exception | None = None
                for err_item in (
                    *getattr(self.backend, "_op_abort_failures", ()),
                    *getattr(self.backend, "_op_transition_errors", ()),
                    *seed_transition_errors,
                ):
                    if err_item not in run_transition_errors:
                        run_transition_errors.append(err_item)
                if (
                    "PRE_ZERO_FAILED" in seed_steps
                    or getattr(self.backend, "_op_saw_pre_zero_failed", False)
                ):
                    run_saw_pre_zero_failed = True
                for prev_att in getattr(self.backend, "_op_failed_shutdown_attempts", ()):
                    _append_failed_attempt(prev_att)
                while True:
                    attempts_here += 1
                    report, last_exc = _attempt_verified_shutdown(sd_reason)
                    for prev_att in getattr(report, "failed_attempts", ()):
                        _append_failed_attempt(prev_att)
                    for err_item in self.backend.extract_transition_faults(report):
                        if err_item not in run_transition_errors:
                            run_transition_errors.append(err_item)
                    if "PRE_ZERO_FAILED" in report.steps_executed:
                        run_saw_pre_zero_failed = True
                    disconnect_ok = self.backend.is_disconnect_verified_report(report)
                    if disconnect_ok and report.confirmed_safe:
                        merged_attempts = tuple(dict(a) for a in run_failed_attempts)
                        if run_transition_errors:
                            merged_trans = tuple(
                                dict.fromkeys(
                                    (*run_transition_errors, *report.transition_errors)
                                )
                            )
                            merged_errs = tuple(
                                dict.fromkeys((*merged_trans, *report.errors))
                            )
                            merged_steps = tuple(report.steps_executed)
                            if run_saw_pre_zero_failed and "PRE_ZERO_FAILED" not in merged_steps:
                                merged_steps = (*merged_steps, "PRE_ZERO_FAILED")
                            report = replace(
                                report,
                                confirmed_safe=False,
                                disconnect_verified=True,
                                steps_executed=merged_steps,
                                transition_errors=merged_trans,
                                errors=merged_errs,
                                failed_attempts=merged_attempts,
                            )
                            _persist_unconfirmed_report(report)
                            shutdown_report_gen = None
                            t_shutdown_s += max(0.0, time.monotonic() - sd_t0)
                            return report
                        if merged_attempts != report.failed_attempts:
                            report = replace(report, failed_attempts=merged_attempts)
                            try:
                                self.backend.safety_latch.record_shutdown(
                                    report, defer_log=deferred_logs
                                )
                            except Exception:
                                pass
                        shutdown_report_gen = (
                            self.backend.session_generation,
                            self.backend.energization_generation,
                        )
                        t_shutdown_s += max(0.0, time.monotonic() - sd_t0)
                        return report
                    shutdown_report_gen = None
                    this_att = self.backend._failed_attempt_from_report(report)
                    prior_attempts = tuple(
                        dict(a)
                        for a in run_failed_attempts
                        if _attempt_key(a) != _attempt_key(this_att)
                    )
                    _append_failed_attempt(this_att)
                    if prior_attempts != report.failed_attempts:
                        report = replace(report, failed_attempts=prior_attempts)
                        if last_exc is None:
                            _persist_unconfirmed_report(report)
                        else:
                            self.backend._session_unconfirmed_shutdown = report
                            self.backend._session_unconfirmed_latch_persisted = False
                    if disconnect_ok and getattr(
                        self.backend, "_session_unconfirmed_latch_persisted", True
                    ):
                        break
                    if (
                        not self.backend.session.is_open
                        or attempts_here >= max_attempts
                        or shutdown_attempts >= _max_shutdown_attempts
                    ):
                        break
                    deferred_logs.append(
                        (
                            logging.WARNING,
                            "Verified safe shutdown unconfirmed (%s); retrying (%d/%d): %s",
                            (
                                sd_reason,
                                shutdown_attempts + 1,
                                _max_shutdown_attempts,
                                "; ".join(report.errors) or report.reason,
                            ),
                        )
                    )
                if last_exc is not None and primary_exc is None:
                    primary_exc = last_exc
                assert report is not None
                if run_transition_errors:
                    merged_trans = tuple(
                        dict.fromkeys(
                            (*run_transition_errors, *report.transition_errors)
                        )
                    )
                    merged_errs = tuple(dict.fromkeys((*merged_trans, *report.errors)))
                    merged_steps = tuple(report.steps_executed)
                    if run_saw_pre_zero_failed and "PRE_ZERO_FAILED" not in merged_steps:
                        merged_steps = (*merged_steps, "PRE_ZERO_FAILED")
                    self_key = _attempt_key(self.backend._failed_attempt_from_report(report))
                    prior_attempts = tuple(
                        dict(a) for a in run_failed_attempts if _attempt_key(a) != self_key
                    )
                    if (
                        merged_trans != report.transition_errors
                        or merged_errs != report.errors
                        or merged_steps != report.steps_executed
                        or prior_attempts != report.failed_attempts
                        or report.confirmed_safe
                    ):
                        report = replace(
                            report,
                            confirmed_safe=False,
                            steps_executed=merged_steps,
                            transition_errors=merged_trans,
                            errors=merged_errs,
                            failed_attempts=prior_attempts,
                        )
                        if last_exc is None:
                            _persist_unconfirmed_report(report)
                        else:
                            self.backend._session_unconfirmed_shutdown = report
                            self.backend._session_unconfirmed_latch_persisted = False
                t_shutdown_s += max(0.0, time.monotonic() - sd_t0)
                return report

            def _build_timing_summary() -> SweepTimingSummary:
                return SweepTimingSummary(
                    config_s=t_config_s,
                    outer_bias_s=t_outer_bias_s,
                    acquisition_s=t_acquisition_s,
                    readback_parse_s=t_readback_parse_s,
                    persistence_s=t_persistence_s,
                    thermal_wait_s=t_thermal_wait_s,
                    shutdown_s=t_shutdown_s,
                    total_wall_s=max(0.0, time.monotonic() - run_t0),
                    dv_commands_elided=dv_commands_elided,
                )

            def _run_thermal_teardown(
                *,
                is_abort_or_fail: bool,
                stop_monitor: bool = False,
            ) -> None:
                nonlocal thermal_monitor, thermal_shutdown_report, thermal_teardown_state
                if th_cfg is None or active_thermal_backend is None:
                    return
                if thermal_teardown_state == "verified_abort":
                    if stop_monitor and thermal_monitor is not None:
                        try:
                            thermal_monitor.stop()
                        except Exception:
                            pass
                        if not thermal_monitor.is_running:
                            thermal_monitor = None
                    return
                if not is_abort_or_fail and thermal_teardown_state == "verified_completed":
                    if stop_monitor and thermal_monitor is not None:
                        try:
                            thermal_monitor.stop()
                        except Exception:
                            pass
                        if not thermal_monitor.is_running:
                            thermal_monitor = None
                    return

                indet_msgs: tuple[str, ...] = ()
                if thermal_monitor is not None:
                    indet_msgs = thermal_monitor.indeterminate_writes

                if is_abort_or_fail:
                    thermal_teardown_state = "in_progress"
                    try:
                        if (
                            thermal_monitor is not None
                            and thermal_monitor.is_running
                            and not thermal_monitor.is_stopping
                        ):
                            rep = thermal_monitor.apply_abort_policy(
                                th_cfg.abort_thermal_policy,
                                th_cfg.control_loop,
                                safe_standby_setpoint_k=th_cfg.safe_standby_setpoint_k,
                                expected_channel=th_cfg.control_channel,
                            )
                        elif active_thermal_backend.session.is_open:
                            direct_kwargs: dict[str, Any] = {
                                "safe_standby_setpoint_k": th_cfg.safe_standby_setpoint_k,
                                "expected_channel": th_cfg.control_channel,
                            }
                            if thermal_monitor is not None and thermal_monitor.is_running:
                                direct_kwargs["lock_timeout_s"] = min(
                                    max(0.05, float(active_thermal_backend.timeouts.command_s)),
                                    1.0,
                                )
                            rep = active_thermal_backend.apply_abort_policy(
                                th_cfg.abort_thermal_policy,
                                th_cfg.control_loop,
                                **direct_kwargs,
                            )
                        else:
                            rep = ThermalShutdownReport(
                                policy=th_cfg.abort_thermal_policy,
                                action_taken="failed",
                                confirmed=False,
                                errors=(
                                    "Model 335 session is not open for thermal abort policy",
                                ),
                            )
                    except KeyboardInterrupt as th_ki:
                        thermal_teardown_state = "indeterminate"
                        extra = (
                            thermal_monitor.indeterminate_writes
                            if thermal_monitor is not None
                            else ()
                        )
                        thermal_shutdown_report = ThermalShutdownReport(
                            policy=th_cfg.abort_thermal_policy,
                            action_taken="interrupted_indeterminate",
                            confirmed=False,
                            errors=tuple(
                                dict.fromkeys(
                                    (
                                        f"Thermal abort policy interrupted by "
                                        f"KeyboardInterrupt: {th_ki}",
                                        *indet_msgs,
                                        *extra,
                                    )
                                )
                            ),
                        )
                        raise
                    except Exception as th_sd_exc:
                        rep = ThermalShutdownReport(
                            policy=th_cfg.abort_thermal_policy,
                            action_taken="failed",
                            confirmed=False,
                            errors=(str(th_sd_exc),),
                        )
                    except BaseException as th_base_exc:
                        thermal_teardown_state = "indeterminate"
                        extra = (
                            thermal_monitor.indeterminate_writes
                            if thermal_monitor is not None
                            else ()
                        )
                        thermal_shutdown_report = ThermalShutdownReport(
                            policy=th_cfg.abort_thermal_policy,
                            action_taken="interrupted_indeterminate",
                            confirmed=False,
                            errors=tuple(
                                dict.fromkeys(
                                    (
                                        f"Thermal abort policy interrupted by "
                                        f"{type(th_base_exc).__name__}: {th_base_exc}",
                                        *indet_msgs,
                                        *extra,
                                    )
                                )
                            ),
                        )
                        raise
                    post_indet = (
                        thermal_monitor.indeterminate_writes
                        if thermal_monitor is not None
                        else indet_msgs
                    )
                    if post_indet and rep.policy == "hold_current" and rep.confirmed:
                        rep = replace(
                            rep,
                            confirmed=False,
                            errors=tuple(dict.fromkeys((*rep.errors, *post_indet))),
                        )
                    thermal_shutdown_report = rep
                    thermal_teardown_state = (
                        "verified_abort" if rep.confirmed else "indeterminate"
                    )
                else:
                    if indet_msgs:
                        thermal_shutdown_report = ThermalShutdownReport(
                            policy=th_cfg.abort_thermal_policy,
                            action_taken="completed_with_indeterminate_write",
                            confirmed=False,
                            errors=indet_msgs,
                        )
                        thermal_teardown_state = "indeterminate"
                    else:
                        thermal_shutdown_report = ThermalShutdownReport(
                            policy=th_cfg.abort_thermal_policy,
                            action_taken="completed_hold_current",
                            confirmed=True,
                        )
                        thermal_teardown_state = "verified_completed"

                if stop_monitor and thermal_monitor is not None:
                    try:
                        if thermal_monitor.is_stopping and thermal_monitor.is_running:
                            thermal_monitor.stop(timeout_s=0.05)
                        else:
                            thermal_monitor.stop()
                    except Exception:
                        pass
                    if not thermal_monitor.is_running:
                        thermal_monitor = None

            def _thermal_sd_key() -> tuple[str | None, int]:
                th_key = (
                    json.dumps(thermal_shutdown_report.to_dict(), sort_keys=True)
                    if thermal_shutdown_report is not None
                    else None
                )
                return (th_key, len(stabilization_reports))

            def _persist_checkpoint(
                ck_state: str,
                ck_err: str | None,
                ck_close_errors: tuple[str, ...],
                *,
                non_terminal: bool = False,
                pre_observer: bool = False,
                cancellable_runner: _SerialTaskRunner | None = None,
                on_cancel: Callable[[], None] | None = None,
                extra_cancel: Callable[[], bool] | None = None,
            ) -> None:
                nonlocal primary_exc, provisional_checkpoint_failed, terminal_finalize_failed
                nonlocal provisional_checkpoint, provisional_final_state
                is_provisional = pre_observer or non_terminal
                if shutdown_report is None or terminal_finalize_failed:
                    return
                if is_provisional and provisional_checkpoint_failed:
                    return
                th_sd_dict = (
                    thermal_shutdown_report.to_dict()
                    if thermal_shutdown_report is not None
                    else None
                )
                stab_list = (
                    [r.to_dict() for r in stabilization_reports]
                    if stabilization_reports
                    else None
                )
                th_key, stab_cnt = _thermal_sd_key()
                ck_key = (
                    ("FINALIZING", None, ck_close_errors, th_key, stab_cnt)
                    if non_terminal
                    else (ck_state, ck_err, ck_close_errors, th_key, stab_cnt)
                )
                if provisional_checkpoint == ck_key:
                    return
                try:
                    timing_dict = _build_timing_summary().to_dict()
                    sd_snap = shutdown_report

                    def _do_checkpoint() -> Any:
                        if non_terminal:
                            return store.checkpoint_shutdown(
                                shutdown_report=sd_snap,
                                close_errors=ck_close_errors,
                                timing_summary=timing_dict,
                                thermal_shutdown_report=th_sd_dict,
                                stabilization_reports=stab_list,
                            )
                        return store.checkpoint_provisional_status(
                            ck_state,
                            shutdown_report=sd_snap,
                            error=ck_err,
                            close_errors=ck_close_errors,
                            timing_summary=timing_dict,
                            thermal_shutdown_report=th_sd_dict,
                            stabilization_reports=stab_list,
                        )

                    if cancellable_runner is not None and on_cancel is not None:
                        provisional_final_state = cancellable_runner.run_cancellable(
                            _do_checkpoint,
                            run_token,
                            on_cancel=on_cancel,
                            extra_cancel=extra_cancel,
                        )
                    else:
                        provisional_final_state = _do_checkpoint()
                    provisional_checkpoint = ck_key
                except Exception as fin_exc:
                    deferred_logs.append(
                        (
                            logging.ERROR,
                            "Failed finalizing RunStore checkpoint %s: %s",
                            (store.run_dir, fin_exc),
                        )
                    )
                    if primary_exc is None:
                        primary_exc = fin_exc
                    elif fin_exc is not primary_exc:
                        attach_exception_note(
                            primary_exc,
                            f"RunStore checkpoint finalization also failed: {fin_exc}",
                        )
                    if is_provisional:
                        provisional_checkpoint_failed = True
                    else:
                        terminal_finalize_failed = True

            def _has_pending_custom_sigint(active_defer: _SigintDeferState | None) -> bool:
                if teardown_interrupt is not None:
                    return False
                sig_state = teardown_sigint_state
                if sig_state is None and active_defer is not None and active_defer.poll_received():
                    sig_state = active_defer
                if sig_state is None:
                    return False
                return (
                    not sig_state.is_default_handler
                    and not sig_state.is_native_default
                    and callable(sig_state.prev_handler)
                )

            def _persist_pre_observer_checkpoint(
                *,
                on_cancel: Callable[[], None] | None = None,
            ) -> None:
                nonlocal teardown_sigint_state
                if shutdown_report is None:
                    return
                thermal_abort_pending = bool(
                    th_cfg is not None
                    and active_thermal_backend is not None
                    and thermal_teardown_state == "not_started"
                )
                with _defer_sigint_during_shutdown() as ckpt_sigint:
                    def _on_ckpt_cancel() -> None:
                        if on_cancel is not None:
                            on_cancel()
                        if (
                            ckpt_sigint.poll_received()
                            and th_cfg is not None
                            and active_thermal_backend is not None
                            and thermal_teardown_state == "not_started"
                        ):
                            _run_thermal_teardown(
                                is_abort_or_fail=True,
                                stop_monitor=True,
                            )

                    ckpt_runner = store_runner if thermal_abort_pending else None
                    ckpt_on_cancel = _on_ckpt_cancel if thermal_abort_pending else None
                    ckpt_extra_cancel = (
                        ckpt_sigint.poll_received if thermal_abort_pending else None
                    )
                    interrupted_now = bool(
                        teardown_interrupt is not None
                        or teardown_sigint_state is not None
                        or ckpt_sigint.poll_received()
                    )
                    if primary_exc is not None:
                        _persist_checkpoint(
                            "FAILED",
                            str(primary_exc) or type(primary_exc).__name__,
                            (),
                            pre_observer=True,
                            cancellable_runner=ckpt_runner,
                            on_cancel=ckpt_on_cancel,
                            extra_cancel=ckpt_extra_cancel,
                        )
                    elif aborted_flag:
                        _persist_checkpoint(
                            "ABORTED",
                            f"Aborted ({abort_mode})",
                            (),
                            pre_observer=True,
                            cancellable_runner=ckpt_runner,
                            on_cancel=ckpt_on_cancel,
                            extra_cancel=ckpt_extra_cancel,
                        )
                    elif not shutdown_report.confirmed_safe:
                        _persist_checkpoint(
                            "FAILED",
                            "; ".join(shutdown_report.errors) or shutdown_report.reason,
                            (),
                            pre_observer=True,
                            cancellable_runner=ckpt_runner,
                            on_cancel=ckpt_on_cancel,
                            extra_cancel=ckpt_extra_cancel,
                        )
                    elif interrupted_now:
                        if _has_pending_custom_sigint(ckpt_sigint):
                            _persist_checkpoint(
                                "FINALIZING",
                                None,
                                (),
                                non_terminal=True,
                                pre_observer=True,
                                cancellable_runner=ckpt_runner,
                                on_cancel=ckpt_on_cancel,
                                extra_cancel=ckpt_extra_cancel,
                            )
                        else:
                            _persist_checkpoint(
                                "FAILED",
                                "Interrupted during safe shutdown teardown",
                                (),
                                pre_observer=True,
                                cancellable_runner=ckpt_runner,
                                on_cancel=ckpt_on_cancel,
                                extra_cancel=ckpt_extra_cancel,
                            )
                    else:
                        _persist_checkpoint(
                            "FINALIZING",
                            None,
                            (),
                            non_terminal=True,
                            pre_observer=True,
                            cancellable_runner=ckpt_runner,
                            on_cancel=ckpt_on_cancel,
                            extra_cancel=ckpt_extra_cancel,
                        )
                if ckpt_sigint.received and teardown_sigint_state is None:
                    teardown_sigint_state = ckpt_sigint

            try:
                try:
                    init_th_fault = _get_in_flight_thermal_fault()
                    if init_th_fault is not None:
                        raise ThermalFaultError(init_th_fault)
                    if run_token.mode != CancelMode.NONE:
                        aborted_flag = True
                        abort_mode = run_token.mode.value
                    else:
                        total_curves = len(compiled.curves)
                        is_controlled_thermal = (
                            th_cfg is not None and th_cfg.mode == "controlled_sweep"
                        )
                        temp_groups: list[tuple[int | None, float | None, list[CurvePointSet]]] = []
                        if is_controlled_thermal:
                            grp_map: dict[tuple[int | None, float | None], list[CurvePointSet]] = {}
                            for c_item in compiled.curves:
                                key = (c_item.temperature_index, c_item.temperature_setpoint_k)
                                grp_map.setdefault(key, []).append(c_item)
                            for (t_idx_k, sp_val), c_list in grp_map.items():
                                temp_groups.append((t_idx_k, sp_val, c_list))
                        else:
                            temp_groups.append((None, None, list(compiled.curves)))

                        def _arm_smu_for_group(*, do_reset: bool) -> bool:
                            nonlocal t_config_s, aborted_flag, abort_mode
                            cfg_t0 = time.monotonic()
                            self.backend.initialize_session(
                                fmt=compiled.execution_config.fmt,
                                fmt_mode=compiled.execution_config.fmt_mode,
                                reset_instrument=do_reset,
                                disable_auto_cal=True,
                            )
                            th_f = _get_in_flight_thermal_fault()
                            if th_f is not None:
                                t_config_s += max(0.0, time.monotonic() - cfg_t0)
                                raise ThermalFaultError(th_f)
                            if run_token.mode != CancelMode.NONE:
                                t_config_s += max(0.0, time.monotonic() - cfg_t0)
                                aborted_flag = True
                                abort_mode = run_token.mode.value
                                return False
                            self.backend.configure_sweep(
                                compiled.execution_config, cancel_token=run_token
                            )
                            t_config_s += max(0.0, time.monotonic() - cfg_t0)
                            th_f = _get_in_flight_thermal_fault()
                            if th_f is not None:
                                raise ThermalFaultError(th_f)
                            if run_token.mode != CancelMode.NONE:
                                aborted_flag = True
                                abort_mode = run_token.mode.value
                                return False
                            return True

                        for g_pos, (t_idx_val, sp_k, group_curves) in enumerate(temp_groups):
                            th_f = _get_in_flight_thermal_fault()
                            if th_f is not None:
                                raise ThermalFaultError(th_f)
                            if run_token.mode != CancelMode.NONE or aborted_flag:
                                if run_token.mode != CancelMode.NONE and not aborted_flag:
                                    aborted_flag = True
                                    abort_mode = run_token.mode.value
                                break

                            group_stabilized = False
                            if (
                                is_controlled_thermal
                                and th_cfg is not None
                                and thermal_monitor is not None
                                and sp_k is not None
                            ):
                                def _require_usable_control_feedback(
                                    action_label: str,
                                    *,
                                    allow_wait: bool = False,
                                    _mon: ThermalMonitor = thermal_monitor,
                                    _cfg: ThermalPlanConfig = th_cfg,
                                ) -> ThermalSnapshot:
                                    snap_now = _mon.get_latest_snapshot()
                                    if snap_now is None and allow_wait:
                                        snap_now = _mon.wait_for_fresh_snapshot(
                                            after_sequence_id=0,
                                            timeout_s=max(2.0, _cfg.poll_interval_s * 6.0),
                                        )
                                    return _validate_control_feedback_snapshot(
                                        snap_now, action_label, _cfg=_cfg
                                    )

                                def _make_energizing_guard(
                                    action_label: str,
                                ) -> Callable[[], None]:
                                    def _guard() -> None:
                                        th_f_g = _get_in_flight_thermal_fault()
                                        if th_f_g is not None:
                                            raise ThermalFaultError(th_f_g)
                                        if run_token.mode != CancelMode.NONE:
                                            raise MeasurementAbortedError(
                                                f"Run cancelled before {action_label}",
                                                mode=run_token.mode.value,
                                            )
                                        _require_usable_control_feedback(
                                            action_label, allow_wait=False
                                        )

                                    return _guard

                                try:
                                    if g_pos == 0:
                                        if run_token.mode != CancelMode.NONE:
                                            aborted_flag = True
                                            abort_mode = run_token.mode.value
                                            break
                                        if reset_instrument:
                                            pre_sd = _ensure_verified_shutdown(
                                                "pre_thermal_ramp_interlock"
                                            )
                                            if not pre_sd.confirmed_safe:
                                                shutdown_report = pre_sd
                                                break
                                            shutdown_report = None
                                            shutdown_report_gen = None
                                            shutdown_attempts = 0
                                        else:
                                            self.backend._verify_outputs_off_readonly()
                                        th_f = _get_in_flight_thermal_fault()
                                        if th_f is not None:
                                            raise ThermalFaultError(th_f)
                                        if run_token.mode != CancelMode.NONE:
                                            aborted_flag = True
                                            abort_mode = run_token.mode.value
                                            break
                                        _require_usable_control_feedback(
                                            "enabling controlled heating", allow_wait=True
                                        )
                                        if th_cfg.ramp_rate_k_per_min is not None:
                                            thermal_monitor.configure_ramp(
                                                th_cfg.control_loop,
                                                True,
                                                th_cfg.ramp_rate_k_per_min,
                                                pre_exec_check=_make_energizing_guard(
                                                    "configuring ramp"
                                                ),
                                            )
                                            th_f = _get_in_flight_thermal_fault()
                                            if th_f is not None:
                                                raise ThermalFaultError(th_f)
                                            if run_token.mode != CancelMode.NONE:
                                                aborted_flag = True
                                                abort_mode = run_token.mode.value
                                                break
                                        thermal_monitor.set_setpoint(
                                            th_cfg.control_loop,
                                            sp_k,
                                            expected_channel=th_cfg.control_channel,
                                            pre_exec_check=_make_energizing_guard(
                                                "setting setpoint"
                                            ),
                                        )
                                        th_f = _get_in_flight_thermal_fault()
                                        if th_f is not None:
                                            raise ThermalFaultError(th_f)
                                        if run_token.mode != CancelMode.NONE:
                                            aborted_flag = True
                                            abort_mode = run_token.mode.value
                                            break
                                        if th_cfg.heater_range is not None:
                                            range_kwargs: dict[str, Any] = {}
                                            if th_cfg.heater_range > 0:
                                                range_kwargs["expected_channel"] = (
                                                    th_cfg.control_channel
                                                )
                                                range_kwargs["expected_setpoint_k"] = sp_k
                                                range_kwargs["pre_exec_check"] = (
                                                    _make_energizing_guard(
                                                        "enabling heater range"
                                                    )
                                                )
                                            thermal_monitor.set_heater_range(
                                                th_cfg.control_loop,
                                                th_cfg.heater_range,
                                                **range_kwargs,
                                            )
                                    else:
                                        th_f = _get_in_flight_thermal_fault()
                                        if th_f is not None:
                                            raise ThermalFaultError(th_f)
                                        if run_token.mode != CancelMode.NONE:
                                            aborted_flag = True
                                            abort_mode = run_token.mode.value
                                            break
                                        _require_usable_control_feedback(
                                            "updating controlled setpoint", allow_wait=False
                                        )
                                        thermal_monitor.set_setpoint(
                                            th_cfg.control_loop,
                                            sp_k,
                                            expected_channel=th_cfg.control_channel,
                                            pre_exec_check=_make_energizing_guard(
                                                "setting setpoint"
                                            ),
                                        )
                                except MeasurementAbortedError as pre_ab_exc:
                                    th_f = _get_in_flight_thermal_fault()
                                    if th_f is not None:
                                        raise ThermalFaultError(th_f) from pre_ab_exc
                                    aborted_flag = True
                                    abort_mode = pre_ab_exc.mode
                                    break
                                tw0 = time.monotonic()
                                try:
                                    stab_rep = wait_for_stabilization(
                                        thermal_monitor,
                                        sp_k,
                                        th_cfg.stabilization,
                                        control_channel=th_cfg.control_channel,
                                        cancel_token=run_token,
                                    )
                                except MeasurementAbortedError as th_ab_exc:
                                    t_thermal_wait_s += max(0.0, time.monotonic() - tw0)
                                    th_f = _get_in_flight_thermal_fault()
                                    if th_f is not None:
                                        raise ThermalFaultError(th_f) from th_ab_exc
                                    aborted_flag = True
                                    abort_mode = th_ab_exc.mode
                                    break
                                t_thermal_wait_s += max(0.0, time.monotonic() - tw0)
                                stabilization_reports.append(stab_rep)
                                group_stabilized = stab_rep.stabilized

                            if not _arm_smu_for_group(
                                do_reset=(reset_instrument if g_pos == 0 else False)
                            ):
                                break

                            smu_needs_full_dv = True
                            is_last_group = g_pos == len(temp_groups) - 1
                            group_failed_or_aborted = False

                            for pos_in_group, curve in enumerate(group_curves):
                                th_f = _get_in_flight_thermal_fault()
                                if th_f is not None:
                                    raise ThermalFaultError(th_f)
                                if run_token.mode != CancelMode.NONE:
                                    aborted_flag = True
                                    abort_mode = run_token.mode.value
                                    group_failed_or_aborted = True
                                    break

                                retries_left = 3
                                while True:
                                    th_f = _get_in_flight_thermal_fault()
                                    if th_f is not None:
                                        raise ThermalFaultError(th_f)
                                    if run_token.mode != CancelMode.NONE:
                                        aborted_flag = True
                                        abort_mode = run_token.mode.value
                                        group_failed_or_aborted = True
                                        break

                                    chunk_drift_ok = False
                                    chunk_stabilized = group_stabilized
                                    pre_drift_ok = True
                                    pre_snap: ThermalSnapshot | None = None
                                    pre_seq = 0
                                    if th_cfg is not None and thermal_monitor is not None:
                                        pre_now = time.monotonic()
                                        pre_snap = thermal_monitor.get_latest_snapshot()
                                        pre_seq = (
                                            pre_snap.sequence_id if pre_snap is not None else 0
                                        )
                                        pre_chk = _check_thermal_snapshot(
                                            pre_snap,
                                            th_cfg,
                                            setpoint_k=sp_k,
                                            now_s=pre_now,
                                        )
                                        if pre_chk.heater_fault is not None:
                                            raise ThermalFaultError(pre_chk.heater_fault)
                                        if pre_chk.control_fault is not None:
                                            raise ThermalFaultError(pre_chk.control_fault)
                                        if not pre_chk.fresh_and_valid:
                                            if th_cfg.missing_data_policy == "fail":
                                                if pre_chk.is_stale:
                                                    raise ThermalStaleReadingError(
                                                        pre_chk.reason or "Stale thermal reading"
                                                    )
                                                raise ThermalFaultError(
                                                    pre_chk.reason or "Invalid thermal reading"
                                                )
                                            pre_drift_ok = False
                                        if pre_chk.alarm_fault is not None:
                                            if (
                                                is_controlled_thermal
                                                or th_cfg.missing_data_policy == "fail"
                                                or th_cfg.drift_during_sweep_policy == "fail"
                                            ):
                                                raise ThermalFaultError(pre_chk.alarm_fault)
                                            pre_drift_ok = False
                                        pre_has_confirmed_drift = (
                                            pre_chk.drift_fault is not None
                                            or (
                                                pre_chk.fresh_and_valid
                                                and not pre_chk.drift_ok
                                            )
                                        )
                                        pre_drift_exc_msg = (
                                            pre_chk.drift_fault
                                            if pre_chk.drift_fault is not None
                                            else pre_chk.reason
                                        )
                                        if (
                                            pre_chk.alarm_fault is None
                                            and pre_has_confirmed_drift
                                        ):
                                            if th_cfg.drift_during_sweep_policy == "fail":
                                                raise ThermalFaultError(
                                                    pre_drift_exc_msg
                                                    or "Thermal drift exceeded tolerance"
                                                )
                                            if (
                                                th_cfg.drift_during_sweep_policy
                                                == "pause_and_restabilize"
                                                and is_controlled_thermal
                                                and sp_k is not None
                                                and retries_left > 0
                                            ):
                                                retries_left -= 1
                                                pause_sd = _ensure_verified_shutdown(
                                                    "thermal_drift_pause"
                                                )
                                                if not pause_sd.confirmed_safe:
                                                    shutdown_report = pause_sd
                                                    group_failed_or_aborted = True
                                                    break
                                                shutdown_report = None
                                                shutdown_report_gen = None
                                                shutdown_attempts = 0
                                                tw0 = time.monotonic()
                                                try:
                                                    stab_rep = wait_for_stabilization(
                                                        thermal_monitor,
                                                        sp_k,
                                                        th_cfg.stabilization,
                                                        control_channel=th_cfg.control_channel,
                                                        cancel_token=run_token,
                                                    )
                                                except MeasurementAbortedError as th_ab_exc:
                                                    t_thermal_wait_s += max(
                                                        0.0, time.monotonic() - tw0
                                                    )
                                                    th_f = _get_in_flight_thermal_fault()
                                                    if th_f is not None:
                                                        raise ThermalFaultError(
                                                            th_f
                                                        ) from th_ab_exc
                                                    aborted_flag = True
                                                    abort_mode = th_ab_exc.mode
                                                    group_failed_or_aborted = True
                                                    break
                                                t_thermal_wait_s += max(
                                                    0.0, time.monotonic() - tw0
                                                )
                                                stabilization_reports.append(stab_rep)
                                                group_stabilized = stab_rep.stabilized
                                                if not _arm_smu_for_group(do_reset=False):
                                                    group_failed_or_aborted = True
                                                    break
                                                smu_needs_full_dv = True
                                                continue
                                            if (
                                                th_cfg.drift_during_sweep_policy
                                                == "pause_and_restabilize"
                                                and retries_left <= 0
                                            ):
                                                raise ThermalFaultError(
                                                    pre_drift_exc_msg
                                                    or "Thermal drift persisted after max retries"
                                                )
                                            pre_drift_ok = False
                                        chunk_drift_ok = pre_drift_ok

                                    curve_start_utc = datetime.now(timezone.utc).isoformat()
                                    dv_t0 = time.monotonic()
                                    self.backend.set_constant_biases(
                                        curve.bias_commands,
                                        cancel_token=run_token,
                                        skip_unchanged=(not smu_needs_full_dv),
                                    )
                                    t_outer_bias_s += max(0.0, time.monotonic() - dv_t0)
                                    dv_commands_elided += getattr(
                                        self.backend, "_last_dv_elided_count", 0
                                    )
                                    smu_needs_full_dv = False
                                    th_f = _get_in_flight_thermal_fault()
                                    if th_f is not None:
                                        raise ThermalFaultError(th_f)
                                    if run_token.mode != CancelMode.NONE:
                                        aborted_flag = True
                                        abort_mode = run_token.mode.value
                                        group_failed_or_aborted = True
                                        break

                                    curve_call_start_s = time.monotonic()
                                    outcome = self.backend.execute_inner_sweep(
                                        compiled.execution_config.expected_schema,
                                        cancel_token=run_token,
                                        on_xe_in_flight=on_xe_in_flight,
                                    )
                                    curve_call_end_s = time.monotonic()
                                    curve_call_end_perf_ns = time.perf_counter_ns()
                                    acq_start_s = (
                                        outcome.acquisition_start_monotonic_s
                                        if outcome.acquisition_start_monotonic_s is not None
                                        else curve_call_start_s
                                    )
                                    acq_end_s = (
                                        outcome.acquisition_end_monotonic_s
                                        if outcome.acquisition_end_monotonic_s is not None
                                        else curve_call_end_s
                                    )
                                    acq_end_perf_ns = (
                                        outcome.acquisition_end_perf_ns
                                        if outcome.acquisition_end_perf_ns is not None
                                        else curve_call_end_perf_ns
                                    )
                                    _ = acq_start_s
                                    t_acquisition_s += outcome.acquisition_s
                                    t_readback_parse_s += outcome.readback_parse_s
                                    curve_hooks = self.backend.consume_pending_in_flight_hooks()
                                    in_flight_hooks.extend(curve_hooks)
                                    curve_post_now = acq_end_s
                                    done_monotonic = curve_call_end_s - run_t0
                                    done_utc = datetime.now(timezone.utc).isoformat()

                                    post_snap: ThermalSnapshot | None = None
                                    post_now = acq_end_s
                                    post_th_exc: Exception | None = None
                                    verify_aborted = False
                                    post_curve_safety_fault: str | None = None
                                    post_curve_control_fault = False
                                    th_fault_now = _get_in_flight_thermal_fault()
                                    if th_cfg is not None and thermal_monitor is not None:
                                        # Safety FIRST on terminal curves: de-energize SMU outputs
                                        # BEFORE running post-curve thermal verification readback.
                                        early_user_abort = outcome.aborted_by_user
                                        early_auto_or_incomplete = (
                                            outcome.auto_aborted_by_instrument
                                            or not outcome.parsed.is_complete
                                        )
                                        early_final_curve = curve.curve_index == total_curves - 1
                                        is_terminal_before_verify = (
                                            early_user_abort
                                            or early_auto_or_incomplete
                                            or early_final_curve
                                            or run_token.mode != CancelMode.NONE
                                            or th_fault_now is not None
                                        )
                                        if is_terminal_before_verify and (
                                            (
                                                shutdown_report is None
                                                and self.backend.outputs_may_be_energized
                                            )
                                            or (
                                                shutdown_report is not None
                                                and not shutdown_report.confirmed_safe
                                                and not _is_disconnect_persisted(shutdown_report)
                                            )
                                        ):
                                            early_sd_reason = (
                                                "abort"
                                                if (
                                                    early_user_abort
                                                    or early_auto_or_incomplete
                                                    or run_token.mode != CancelMode.NONE
                                                    or th_fault_now is not None
                                                )
                                                else "normal_completion"
                                            )
                                            shutdown_report = _ensure_verified_shutdown(
                                                early_sd_reason,
                                                seed_transition_errors=(
                                                    self.backend.extract_transition_faults(
                                                        shutdown_report
                                                    )
                                                    if shutdown_report is not None
                                                    else ()
                                                ),
                                                seed_steps=(
                                                    shutdown_report.steps_executed
                                                    if shutdown_report is not None
                                                    else ()
                                                ),
                                            )

                                        def _fetch_since_pre() -> tuple[
                                            tuple[ThermalSnapshot, ...],
                                            bool,
                                            float | None,
                                            int | None,
                                        ]:
                                            if hasattr(
                                                thermal_monitor,
                                                "get_snapshots_since_with_in_flight",
                                            ):
                                                return (
                                                    thermal_monitor
                                                    .get_snapshots_since_with_in_flight(pre_seq)
                                                )
                                            snaps_only, ovf_only = (
                                                thermal_monitor.get_snapshots_since(pre_seq)
                                            )
                                            return snaps_only, ovf_only, None, None

                                        shutdown_unconfirmed = (
                                            shutdown_report is not None
                                            and not shutdown_report.confirmed_safe
                                        )
                                        th_fault_now = _get_in_flight_thermal_fault()
                                        if (
                                            not outcome.aborted_by_user
                                            and not outcome.auto_aborted_by_instrument
                                            and outcome.parsed.is_complete
                                            and th_fault_now is None
                                            and run_token.mode == CancelMode.NONE
                                            and not shutdown_unconfirmed
                                        ):
                                            if is_controlled_thermal and hasattr(
                                                thermal_monitor, "verify_live_control_mapping"
                                            ):
                                                map_timeout_s = min(
                                                    max(
                                                        1.0,
                                                        float(
                                                            active_thermal_backend
                                                            .timeouts.command_s
                                                        )
                                                        if active_thermal_backend is not None
                                                        else 5.0,
                                                    ),
                                                    5.0,
                                                )

                                                def _verify_post_curve_guard() -> None:
                                                    th_f_g = _get_in_flight_thermal_fault()
                                                    if th_f_g is not None:
                                                        raise ThermalFaultError(th_f_g)
                                                    if run_token.mode != CancelMode.NONE:
                                                        raise MeasurementAbortedError(
                                                            "Run cancelled during post-curve "
                                                            "live control mapping check",
                                                            mode=run_token.mode.value,
                                                        )

                                                verify_kwargs: dict[str, Any] = {
                                                    "require_closed_loop": True,
                                                    "timeout_s": map_timeout_s,
                                                }
                                                try:
                                                    v_params = inspect.signature(
                                                        thermal_monitor.verify_live_control_mapping
                                                    ).parameters
                                                except (TypeError, ValueError):
                                                    v_params = {}
                                                if "pre_exec_check" in v_params:
                                                    verify_kwargs["pre_exec_check"] = (
                                                        _verify_post_curve_guard
                                                    )
                                                if "cancel_token" in v_params:
                                                    verify_kwargs["cancel_token"] = run_token
                                                if "active_abort_only" in v_params:
                                                    verify_kwargs["active_abort_only"] = False

                                                try:
                                                    thermal_monitor.verify_live_control_mapping(
                                                        th_cfg.control_loop,
                                                        th_cfg.control_channel,
                                                        **verify_kwargs,
                                                    )
                                                except MeasurementAbortedError as ab_exc:
                                                    th_f_after = _get_in_flight_thermal_fault()
                                                    if th_f_after is not None:
                                                        post_th_exc = ThermalFaultError(th_f_after)
                                                    else:
                                                        verify_aborted = True
                                                        aborted_flag = True
                                                        abort_mode = ab_exc.mode
                                                    chunk_drift_ok = False
                                                    chunk_stabilized = False
                                                except Exception as map_exc:
                                                    post_th_exc = (
                                                        map_exc
                                                        if isinstance(map_exc, ThermalFaultError)
                                                        else ThermalFaultError(str(map_exc))
                                                    )
                                                    chunk_drift_ok = False
                                                    chunk_stabilized = False

                                                if (
                                                    not verify_aborted
                                                    and post_th_exc is None
                                                    and _get_in_flight_thermal_fault() is None
                                                    and run_token.mode != CancelMode.NONE
                                                ):
                                                    verify_aborted = True
                                                    aborted_flag = True
                                                    abort_mode = run_token.mode.value
                                                    chunk_drift_ok = False
                                                    chunk_stabilized = False

                                            if not verify_aborted and post_th_exc is None:
                                                (
                                                    all_snaps,
                                                    all_overflowed,
                                                    in_flight_start,
                                                    in_flight_perf_ns,
                                                ) = _fetch_since_pre()
                                                if (
                                                    in_flight_start is not None
                                                    and _ts_le_boundary(
                                                        in_flight_start,
                                                        in_flight_perf_ns,
                                                        boundary_mono_s=acq_end_s,
                                                        boundary_perf_ns=acq_end_perf_ns,
                                                    )
                                                    and hasattr(
                                                        thermal_monitor,
                                                        "wait_for_fresh_snapshot",
                                                    )
                                                ):
                                                    drain_timeout_s = min(
                                                        max(
                                                            0.5,
                                                            float(
                                                                active_thermal_backend
                                                                .timeouts.command_s
                                                            )
                                                            if active_thermal_backend is not None
                                                            else 2.0,
                                                        ),
                                                        5.0,
                                                    )
                                                    drain_deadline = (
                                                        time.monotonic() + drain_timeout_s
                                                    )
                                                    drain_wake = threading.Event()
                                                    unreg_drain = (
                                                        run_token._register_wake_event(
                                                            drain_wake,
                                                            active_abort_only=False,
                                                        )
                                                    )
                                                    try:
                                                        while (
                                                            in_flight_start is not None
                                                            and _ts_le_boundary(
                                                                in_flight_start,
                                                                in_flight_perf_ns,
                                                                boundary_mono_s=acq_end_s,
                                                                boundary_perf_ns=acq_end_perf_ns,
                                                            )
                                                            and run_token.mode == CancelMode.NONE
                                                            and _get_in_flight_thermal_fault()
                                                            is None
                                                        ):
                                                            rem_drain = (
                                                                drain_deadline - time.monotonic()
                                                            )
                                                            if rem_drain <= 0.0:
                                                                break
                                                            last_seen_seq = (
                                                                all_snaps[-1].sequence_id
                                                                if all_snaps
                                                                else pre_seq
                                                            )
                                                            thermal_monitor.wait_for_fresh_snapshot(
                                                                after_sequence_id=last_seen_seq,
                                                                timeout_s=min(0.25, rem_drain),
                                                                wake_event=drain_wake,
                                                            )
                                                            (
                                                                all_snaps,
                                                                all_overflowed,
                                                                in_flight_start,
                                                                in_flight_perf_ns,
                                                            ) = _fetch_since_pre()
                                                    finally:
                                                        unreg_drain()
                                                    if (
                                                        run_token.mode != CancelMode.NONE
                                                        and _get_in_flight_thermal_fault() is None
                                                    ):
                                                        verify_aborted = True
                                                        aborted_flag = True
                                                        abort_mode = run_token.mode.value
                                                        chunk_drift_ok = False
                                                        chunk_stabilized = False

                                                unresolved_in_curve_poll = bool(
                                                    in_flight_start is not None
                                                    and _ts_le_boundary(
                                                        in_flight_start,
                                                        in_flight_perf_ns,
                                                        boundary_mono_s=acq_end_s,
                                                        boundary_perf_ns=acq_end_perf_ns,
                                                    )
                                                )
                                                curve_snaps, post_safety_snaps = (
                                                    _partition_curve_thermal_snapshots(
                                                        all_snaps,
                                                        pre_snap=pre_snap,
                                                        th=th_cfg,
                                                        acq_end_s=acq_end_s,
                                                        acq_end_perf_ns=acq_end_perf_ns,
                                                        setpoint_k=sp_k,
                                                    )
                                                )
                                                post_snap = (
                                                    curve_snaps[-1] if curve_snaps else pre_snap
                                                )
                                                post_now = acq_end_s

                                                if not verify_aborted:
                                                    for later_s in post_safety_snaps:
                                                        if (
                                                            later_s.heater_status
                                                            != HeaterStatus.NO_ERROR
                                                        ):
                                                            post_curve_safety_fault = (
                                                                f"Model 335 loop "
                                                                f"{later_s.control_loop} latched "
                                                                f"heater fault "
                                                                f"{later_s.heater_status.name}"
                                                            )
                                                            break
                                                        if is_controlled_thermal:
                                                            obs_map = (
                                                                later_s.live_control_mapping()
                                                            )
                                                            if obs_map is not None:
                                                                obs_mode, obs_ch = obs_map
                                                                live_ch = obs_ch or "NONE"
                                                                if (
                                                                    live_ch
                                                                    != th_cfg.control_channel
                                                                ):
                                                                    lp_i = later_s.control_loop
                                                                    exp_ch = th_cfg.control_channel
                                                                    post_curve_safety_fault = (
                                                                        f"Model 335 loop {lp_i} "
                                                                        f"control input changed to "
                                                                        f"{live_ch}, "
                                                                        f"expected {exp_ch}"
                                                                    )
                                                                    post_curve_control_fault = True
                                                                    break
                                                                pid_mode = (
                                                                    OutputControlMode
                                                                    .CLOSED_LOOP_PID
                                                                )
                                                                if (
                                                                    obs_mode is not None
                                                                    and obs_mode != pid_mode
                                                                ):
                                                                    lp_i = later_s.control_loop
                                                                    mode_n = obs_mode.name
                                                                    post_curve_safety_fault = (
                                                                        f"Model 335 loop {lp_i} "
                                                                        f"control mode changed to "
                                                                        f"{mode_n}, expected "
                                                                        "CLOSED_LOOP_PID"
                                                                    )
                                                                    post_curve_control_fault = True
                                                                    break
                                                        check_alarm = (
                                                            is_controlled_thermal
                                                            or th_cfg.missing_data_policy == "fail"
                                                            or th_cfg.drift_during_sweep_policy
                                                            == "fail"
                                                        )
                                                        if check_alarm:
                                                            for m_ch in th_cfg.monitor_channels:
                                                                mr = later_s.readings.get(m_ch)
                                                                if (
                                                                    mr is not None
                                                                    and mr.alarm_active
                                                                ):
                                                                    hi = int(mr.alarm_high)
                                                                    lo = int(mr.alarm_low)
                                                                    post_curve_safety_fault = (
                                                                        f"Model 335 sensor {m_ch} "
                                                                        "active temperature alarm "
                                                                        f"(high={hi},low={lo})"
                                                                    )
                                                                    break
                                                                obs_al = (
                                                                    later_s.observed_alarms.get(
                                                                        m_ch
                                                                    )
                                                                )
                                                                if obs_al is not None and (
                                                                    obs_al[0] or obs_al[1]
                                                                ):
                                                                    hi = int(obs_al[0])
                                                                    lo = int(obs_al[1])
                                                                    post_curve_safety_fault = (
                                                                        f"Model 335 sensor {m_ch} "
                                                                        "active temperature alarm "
                                                                        f"(high={hi},low={lo})"
                                                                    )
                                                                    break
                                                            if post_curve_safety_fault is not None:
                                                                break
                                                    th_fault_now = _get_in_flight_thermal_fault()
                                                    if (
                                                        post_curve_safety_fault is None
                                                        and th_fault_now is not None
                                                    ):
                                                        post_curve_safety_fault = th_fault_now

                                                if not verify_aborted:
                                                    post_chk = _evaluate_thermal_window(
                                                        curve_snaps,
                                                        pre_snap=pre_snap,
                                                        overflowed=all_overflowed,
                                                        th=th_cfg,
                                                        setpoint_k=sp_k,
                                                        post_now_s=acq_end_s,
                                                    )
                                                    if (
                                                        unresolved_in_curve_poll
                                                        and post_chk.heater_fault is None
                                                        and post_chk.control_fault is None
                                                        and post_chk.fresh_and_valid
                                                        and post_chk.alarm_fault is None
                                                        and post_chk.drift_ok
                                                    ):
                                                        post_chk = _ThermalCheckResult(
                                                            heater_fault=None,
                                                            fresh_and_valid=False,
                                                            drift_ok=False,
                                                            reason=(
                                                                "In-curve thermal poll did not "
                                                                "finish before boundary cut; "
                                                                "boundary evidence unresolved"
                                                            ),
                                                            is_stale=True,
                                                        )
                                            else:
                                                raw_snaps, _ = (
                                                    thermal_monitor.get_snapshots_since(pre_seq)
                                                )
                                                curve_snaps, _ = (
                                                    _partition_curve_thermal_snapshots(
                                                        raw_snaps,
                                                        pre_snap=pre_snap,
                                                        th=th_cfg,
                                                        acq_end_s=acq_end_s,
                                                        acq_end_perf_ns=acq_end_perf_ns,
                                                        setpoint_k=sp_k,
                                                    )
                                                )
                                                post_snap = (
                                                    curve_snaps[-1] if curve_snaps else pre_snap
                                                )
                                                post_now = acq_end_s

                                            # Keep the curve's metadata frozen to its completion
                                            # window; post-verification samples are safety-only.
                                            if verify_aborted or post_th_exc is not None:
                                                chunk_drift_ok = False
                                                chunk_stabilized = False
                                            else:
                                                if post_chk.heater_fault is not None:
                                                    post_th_exc = ThermalFaultError(
                                                        post_chk.heater_fault
                                                    )
                                                    chunk_drift_ok = False
                                                elif post_chk.control_fault is not None:
                                                    post_th_exc = ThermalFaultError(
                                                        post_chk.control_fault
                                                    )
                                                    chunk_drift_ok = False
                                                    chunk_stabilized = False
                                                else:
                                                    if not post_chk.fresh_and_valid:
                                                        if th_cfg.missing_data_policy == "fail":
                                                            post_th_exc = (
                                                                ThermalStaleReadingError(
                                                                    post_chk.reason
                                                                    or "Stale thermal reading"
                                                                )
                                                                if post_chk.is_stale
                                                                else ThermalFaultError(
                                                                    post_chk.reason
                                                                    or "Invalid thermal reading"
                                                                )
                                                            )
                                                        chunk_drift_ok = False
                                                    if post_chk.alarm_fault is not None:
                                                        if post_th_exc is None and (
                                                            is_controlled_thermal
                                                            or th_cfg.missing_data_policy == "fail"
                                                            or th_cfg.drift_during_sweep_policy
                                                            == "fail"
                                                        ):
                                                            post_th_exc = ThermalFaultError(
                                                                post_chk.alarm_fault
                                                            )
                                                        chunk_drift_ok = False
                                                    has_confirmed_drift = (
                                                        post_chk.drift_fault is not None
                                                        or (
                                                            post_chk.fresh_and_valid
                                                            and not post_chk.drift_ok
                                                        )
                                                    )
                                                    drift_exc_msg = (
                                                        post_chk.drift_fault
                                                        if post_chk.drift_fault is not None
                                                        else post_chk.reason
                                                    )
                                                    if (
                                                        post_chk.alarm_fault is None
                                                        and has_confirmed_drift
                                                    ):
                                                        chunk_drift_ok = False
                                                        if post_th_exc is None:
                                                            if (
                                                                th_cfg.drift_during_sweep_policy
                                                                == "fail"
                                                            ):
                                                                post_th_exc = ThermalFaultError(
                                                                    drift_exc_msg
                                                                    or "Thermal drift during sweep"
                                                                )
                                                            elif (
                                                                th_cfg.drift_during_sweep_policy
                                                                == "pause_and_restabilize"
                                                                and is_controlled_thermal
                                                                and sp_k is not None
                                                                and retries_left > 0
                                                                and post_curve_safety_fault is None
                                                                and (
                                                                    shutdown_report is None
                                                                    or shutdown_report
                                                                    .confirmed_safe
                                                                )
                                                            ):
                                                                retries_left -= 1
                                                                if (
                                                                    shutdown_report is None
                                                                    or self.backend
                                                                    .outputs_may_be_energized
                                                                ):
                                                                    pause_sd = (
                                                                        _ensure_verified_shutdown(
                                                                            "thermal_drift_pause"
                                                                        )
                                                                    )
                                                                    if not pause_sd.confirmed_safe:
                                                                        shutdown_report = pause_sd
                                                                        group_failed_or_aborted = (
                                                                            True
                                                                        )
                                                                        break
                                                                shutdown_report = None
                                                                shutdown_report_gen = None
                                                                shutdown_attempts = 0
                                                                tw0 = time.monotonic()
                                                                try:
                                                                    stab_rep = (
                                                                        wait_for_stabilization(
                                                                            thermal_monitor,
                                                                            sp_k,
                                                                            th_cfg.stabilization,
                                                                            control_channel=(
                                                                                th_cfg
                                                                                .control_channel
                                                                            ),
                                                                            cancel_token=run_token,
                                                                        )
                                                                    )
                                                                except (
                                                                    MeasurementAbortedError
                                                                ) as th_ab_exc:
                                                                    t_thermal_wait_s += max(
                                                                        0.0, time.monotonic() - tw0
                                                                    )
                                                                    th_f = (
                                                                        _get_in_flight_thermal_fault()
                                                                    )
                                                                    if th_f is not None:
                                                                        raise ThermalFaultError(
                                                                            th_f
                                                                        ) from th_ab_exc
                                                                    aborted_flag = True
                                                                    abort_mode = th_ab_exc.mode
                                                                    group_failed_or_aborted = True
                                                                    break
                                                                t_thermal_wait_s += max(
                                                                    0.0, time.monotonic() - tw0
                                                                )
                                                                stabilization_reports.append(
                                                                    stab_rep
                                                                )
                                                                group_stabilized = (
                                                                    stab_rep.stabilized
                                                                )
                                                                if not _arm_smu_for_group(
                                                                    do_reset=False
                                                                ):
                                                                    group_failed_or_aborted = True
                                                                    break
                                                                smu_needs_full_dv = True
                                                                continue
                                                            elif (
                                                                th_cfg.drift_during_sweep_policy
                                                                == "pause_and_restabilize"
                                                                and retries_left <= 0
                                                            ):
                                                                post_th_exc = ThermalFaultError(
                                                                    drift_exc_msg
                                                                    or "Thermal drift persisted "
                                                                    "after max retries"
                                                                )

                                                if post_curve_safety_fault is not None:
                                                    if post_curve_control_fault:
                                                        chunk_drift_ok = False
                                                        chunk_stabilized = False
                                                    if post_th_exc is None:
                                                        post_th_exc = ThermalFaultError(
                                                            post_curve_safety_fault
                                                        )
                                        else:
                                            # Partial/aborted/faulted curves cannot establish full
                                            # thermal qualification; mark unknown/false while
                                            # keeping salvaged raw readings and original abort.
                                            raw_snaps, _ = thermal_monitor.get_snapshots_since(
                                                pre_seq
                                            )
                                            curve_snaps, _ = _partition_curve_thermal_snapshots(
                                                raw_snaps,
                                                pre_snap=pre_snap,
                                                th=th_cfg,
                                                acq_end_s=acq_end_s,
                                                acq_end_perf_ns=acq_end_perf_ns,
                                                setpoint_k=sp_k,
                                            )
                                            post_snap = (
                                                curve_snaps[-1] if curve_snaps else pre_snap
                                            )
                                            post_now = acq_end_s
                                            chunk_drift_ok = False
                                            if th_fault_now is not None:
                                                chunk_stabilized = False
                                                post_th_exc = ThermalFaultError(th_fault_now)
                                            if (
                                                run_token.mode != CancelMode.NONE
                                                or shutdown_unconfirmed
                                            ):
                                                chunk_stabilized = False

                                    eff_snap = post_snap if post_snap is not None else pre_snap
                                    eff_now = (
                                        post_now if post_snap is not None else curve_post_now
                                    )
                                    thermal_ctx = (
                                        _snapshot_to_thermal_context(
                                            eff_snap,
                                            th=th_cfg,
                                            setpoint_k=sp_k,
                                            stabilized=chunk_stabilized,
                                            drift_ok=chunk_drift_ok,
                                            now_s=eff_now,
                                        )
                                        if th_cfg is not None
                                        else None
                                    )

                                    def _handle_mid_step_cancel() -> None:
                                        nonlocal aborted_flag, abort_mode
                                        nonlocal acquisition_terminal, shutdown_report
                                        if (
                                            not acquisition_terminal
                                            and run_token.mode != CancelMode.NONE
                                        ):
                                            aborted_flag = True
                                            abort_mode = run_token.mode.value
                                            acquisition_terminal = True
                                            if self.backend.outputs_may_be_energized or (
                                                shutdown_report is not None
                                                and not shutdown_report.confirmed_safe
                                                and not _is_disconnect_persisted(shutdown_report)
                                            ):
                                                shutdown_report = _ensure_verified_shutdown(
                                                    "abort",
                                                    seed_transition_errors=(
                                                        self.backend.extract_transition_faults(
                                                            shutdown_report
                                                        )
                                                        if shutdown_report is not None
                                                        else ()
                                                    ),
                                                    seed_steps=(
                                                        shutdown_report.steps_executed
                                                        if shutdown_report is not None
                                                        else ()
                                                    ),
                                                )
                                            if (
                                                th_cfg is not None
                                                and active_thermal_backend is not None
                                            ):
                                                _run_thermal_teardown(
                                                    is_abort_or_fail=True,
                                                    stop_monitor=True,
                                                )
                                        elif (
                                            acquisition_terminal
                                            and th_cfg is not None
                                            and active_thermal_backend is not None
                                            and thermal_teardown_state == "not_started"
                                            and (
                                                run_token.mode != CancelMode.NONE
                                                or _get_in_flight_thermal_fault() is not None
                                            )
                                        ):
                                            if (
                                                _get_in_flight_thermal_fault() is None
                                                and not aborted_flag
                                                and run_token.mode != CancelMode.NONE
                                            ):
                                                aborted_flag = True
                                                abort_mode = run_token.mode.value
                                            _run_thermal_teardown(
                                                is_abort_or_fail=True,
                                                stop_monitor=True,
                                            )

                                    is_user_abort = outcome.aborted_by_user
                                    is_auto_or_incomplete = (
                                        outcome.auto_aborted_by_instrument
                                        or not outcome.parsed.is_complete
                                    )
                                    is_final_curve = curve.curve_index == total_curves - 1
                                    acquisition_terminal = (
                                        is_user_abort
                                        or is_auto_or_incomplete
                                        or is_final_curve
                                        or post_th_exc is not None
                                        or aborted_flag
                                    )

                                    if not acquisition_terminal:
                                        for (
                                            _h_th,
                                            h_done,
                                            h_wake,
                                            _h_exc,
                                            _h_fatal,
                                        ) in curve_hooks:
                                            _wait_event_cancellable(
                                                h_done,
                                                h_wake,
                                                run_token,
                                                on_cancel=_handle_mid_step_cancel,
                                            )

                                    is_cancel_pending = run_token.mode != CancelMode.NONE

                                    if is_user_abort:
                                        aborted_flag = True
                                        abort_mode = (
                                            run_token.mode.value
                                            if run_token.mode != CancelMode.NONE
                                            else CancelMode.ACTIVE_ABORT.value
                                        )
                                        last_sweep_interrupted = outcome.sweep_interrupted
                                        last_salvaged_points = outcome.salvaged_points
                                        last_expected_points = outcome.expected_points
                                        last_abort_readback_ok = outcome.abort_readback_ok
                                        last_abort_readback_error = outcome.abort_readback_error
                                    elif is_auto_or_incomplete:
                                        aborted_flag = True
                                        abort_mode = (
                                            outcome.parsed.incomplete_reason or "INCOMPLETE_CHUNK"
                                        )
                                        last_auto_aborted_by_instrument = (
                                            outcome.auto_aborted_by_instrument
                                        )
                                        last_instrument_errors = outcome.instrument_errors
                                    elif is_cancel_pending:
                                        aborted_flag = True
                                        abort_mode = run_token.mode.value

                                    acquisition_terminal = (
                                        is_user_abort
                                        or is_auto_or_incomplete
                                        or is_cancel_pending
                                        or is_final_curve
                                        or post_th_exc is not None
                                        or aborted_flag
                                    )

                                    # Safety FIRST on terminal acquisition: de-energize outputs
                                    # AND apply independent thermal abort policy BEFORE blocking
                                    # disk persistence or user observers.
                                    if acquisition_terminal and (
                                        (
                                            shutdown_report is None
                                            and self.backend.outputs_may_be_energized
                                        )
                                        or (
                                            shutdown_report is not None
                                            and not shutdown_report.confirmed_safe
                                            and not _is_disconnect_persisted(shutdown_report)
                                        )
                                    ):
                                        shutdown_report = _ensure_verified_shutdown(
                                            (
                                                "abort"
                                                if (aborted_flag or post_th_exc)
                                                else "normal_completion"
                                            ),
                                            seed_transition_errors=(
                                                self.backend.extract_transition_faults(
                                                    shutdown_report
                                                )
                                                if shutdown_report is not None
                                                else ()
                                            ),
                                            seed_steps=(
                                                shutdown_report.steps_executed
                                                if shutdown_report is not None
                                                else ()
                                            ),
                                        )
                                    if (
                                        acquisition_terminal
                                        and th_cfg is not None
                                        and active_thermal_backend is not None
                                        and (
                                            aborted_flag
                                            or post_th_exc is not None
                                            or _get_in_flight_thermal_fault() is not None
                                            or (
                                                shutdown_report is not None
                                                and not shutdown_report.confirmed_safe
                                            )
                                        )
                                    ):
                                        _run_thermal_teardown(
                                            is_abort_or_fail=True, stop_monitor=True
                                        )

                                    df = build_chunk_dataframe(
                                        curve.curve_index,
                                        curve,
                                        compiled,
                                        outcome.parsed,
                                        monotonic_s=done_monotonic,
                                        timestamp_utc=done_utc,
                                        thermal_context=thermal_ctx,
                                    )
                                    chunk = SweepChunk(
                                        chunk_id=curve.curve_index,
                                        outer_coords=dict(curve.outer_coords),
                                        constant_biases=dict(curve.constant_biases),
                                        parsed=outcome.parsed,
                                        dataframe=df,
                                        started_utc=curve_start_utc,
                                        completed_utc=done_utc,
                                        monotonic_s=done_monotonic,
                                        thermal_context=thermal_ctx,
                                    )

                                    # Durability BEFORE observers: commit chunk before callbacks.
                                    parsed_ok = outcome.parsed
                                    if parsed_ok.total_tokens_parsed > 0 or parsed_ok.anomalies:
                                        persist_t0 = time.monotonic()
                                        commit_protected = (
                                            primary_exc is not None
                                            or post_th_exc is not None
                                            or (
                                                shutdown_report is not None
                                                and not shutdown_report.confirmed_safe
                                            )
                                        )
                                        if not commit_protected:
                                            thermal_abort_pending = bool(
                                                th_cfg is not None
                                                and active_thermal_backend is not None
                                                and thermal_teardown_state == "not_started"
                                            )
                                            if not acquisition_terminal:
                                                receipt = store_runner.run_cancellable(
                                                    lambda ch=chunk: store.commit_chunk(ch),
                                                    run_token,
                                                    on_cancel=_handle_mid_step_cancel,
                                                )
                                            elif thermal_abort_pending:
                                                with _defer_sigint_during_shutdown() as commit_sig:
                                                    def _on_terminal_commit_cancel() -> None:
                                                        _handle_mid_step_cancel()
                                                        if (
                                                            commit_sig.poll_received()
                                                            and thermal_teardown_state
                                                            == "not_started"
                                                        ):
                                                            _run_thermal_teardown(
                                                                is_abort_or_fail=True,
                                                                stop_monitor=True,
                                                            )

                                                    receipt = store_runner.run_cancellable(
                                                        lambda ch=chunk: store.commit_chunk(ch),
                                                        run_token,
                                                        on_cancel=_on_terminal_commit_cancel,
                                                        extra_cancel=commit_sig.poll_received,
                                                    )
                                                if commit_sig.received:
                                                    if teardown_sigint_state is None:
                                                        teardown_sigint_state = commit_sig
                                                    if (
                                                        commit_sig.is_default_handler
                                                        and teardown_interrupt is None
                                                    ):
                                                        teardown_interrupt = KeyboardInterrupt(
                                                            "SIGINT received during terminal "
                                                            "chunk commit"
                                                        )
                                            else:
                                                with _defer_sigint_during_shutdown() as commit_sig:
                                                    receipt = store.commit_chunk(chunk)
                                                if commit_sig.received:
                                                    if teardown_sigint_state is None:
                                                        teardown_sigint_state = commit_sig
                                                    if (
                                                        commit_sig.is_default_handler
                                                        and teardown_interrupt is None
                                                    ):
                                                        teardown_interrupt = KeyboardInterrupt(
                                                            "SIGINT received during terminal "
                                                            "chunk commit"
                                                        )
                                            if receipt.is_complete:
                                                completed_chunks += 1
                                            else:
                                                incomplete_chunks += 1
                                        else:
                                            try:
                                                with _defer_sigint_during_shutdown() as commit_sig:
                                                    receipt = store.commit_chunk(chunk)
                                                if commit_sig.received:
                                                    if teardown_sigint_state is None:
                                                        teardown_sigint_state = commit_sig
                                                    if (
                                                        commit_sig.is_default_handler
                                                        and teardown_interrupt is None
                                                    ):
                                                        teardown_interrupt = KeyboardInterrupt(
                                                            "SIGINT received during terminal "
                                                            "chunk commit"
                                                        )
                                                if receipt.is_complete:
                                                    completed_chunks += 1
                                                else:
                                                    incomplete_chunks += 1
                                            except Exception as commit_exc:
                                                deferred_logs.append(
                                                    (
                                                        logging.ERROR,
                                                        "Failed committing terminal chunk %s "
                                                        "after shutdown failure: %s",
                                                        (curve.curve_index, commit_exc),
                                                    )
                                                )
                                        t_persistence_s += max(0.0, time.monotonic() - persist_t0)

                                    if post_th_exc is not None:
                                        raise post_th_exc
                                    th_f_post_commit = _get_in_flight_thermal_fault()
                                    if th_f_post_commit is not None and primary_exc is None:
                                        raise ThermalFaultError(th_f_post_commit)

                                    hook_fatal_excs = [
                                        h_fatal[0]
                                        for *_rest, h_fatal in curve_hooks
                                        if h_fatal
                                    ]
                                    if hook_fatal_excs:
                                        if primary_exc is None:
                                            primary_exc = hook_fatal_excs[0]
                                        group_failed_or_aborted = True
                                        break

                                    # Recheck cancellation after commit BEFORE entering observers.
                                    _handle_mid_step_cancel()

                                    # Never enter user callbacks with unresolved shutdown failure.
                                    if (
                                        shutdown_report is not None
                                        and not shutdown_report.confirmed_safe
                                    ):
                                        deferred_logs.append(
                                            (
                                                logging.CRITICAL,
                                                "Skipping observer callbacks on chunk %s because "
                                                "hardware safe shutdown is unconfirmed: %s",
                                                (
                                                    curve.curve_index,
                                                    "; ".join(shutdown_report.errors)
                                                    or shutdown_report.reason,
                                                ),
                                            )
                                        )
                                        group_failed_or_aborted = True
                                        break

                                    # Observer errors must never block cleanup or corrupt RunStore.
                                    # On abort/failure, execute thermal abort BEFORE callbacks so a
                                    # blocked on_chunk handler can never delay heater shutdown.
                                    if (
                                        acquisition_terminal
                                        and th_cfg is not None
                                        and (
                                            aborted_flag
                                            or post_th_exc is not None
                                            or (
                                                shutdown_report is not None
                                                and not shutdown_report.confirmed_safe
                                            )
                                        )
                                    ):
                                        _run_thermal_teardown(
                                            is_abort_or_fail=True, stop_monitor=True
                                        )
                                    if acquisition_terminal and (
                                        on_chunk is not None or on_progress is not None
                                    ):
                                        _persist_pre_observer_checkpoint(
                                            on_cancel=_handle_mid_step_cancel
                                        )
                                        _handle_mid_step_cancel()
                                        th_f_post_ckpt = _get_in_flight_thermal_fault()
                                        if th_f_post_ckpt is not None and primary_exc is None:
                                            raise ThermalFaultError(th_f_post_ckpt)

                                    if on_chunk is not None:
                                        def _invoke_on_chunk(
                                            ch: SweepChunk = chunk,
                                            c_idx: int = curve.curve_index,
                                        ) -> None:
                                            assert on_chunk is not None
                                            try:
                                                on_chunk(ch)
                                            except Exception as cb_exc:
                                                err_msg = (
                                                    f"on_chunk error (chunk {c_idx}): {cb_exc}"
                                                )
                                                observer_errors.append(err_msg)
                                                logger.exception(
                                                    "Observer on_chunk failed on chunk %s",
                                                    c_idx,
                                                )

                                        thermal_abort_pending = bool(
                                            th_cfg is not None
                                            and active_thermal_backend is not None
                                            and thermal_teardown_state == "not_started"
                                        )
                                        if not acquisition_terminal or thermal_abort_pending:
                                            callback_runner.run_cancellable(
                                                _invoke_on_chunk,
                                                run_token,
                                                on_cancel=_handle_mid_step_cancel,
                                            )
                                        else:
                                            callback_runner.run_sync(_invoke_on_chunk)

                                    _handle_mid_step_cancel()
                                    th_f_post_chunk = _get_in_flight_thermal_fault()
                                    if th_f_post_chunk is not None and primary_exc is None:
                                        raise ThermalFaultError(th_f_post_chunk)

                                    if (
                                        shutdown_report is not None
                                        and not shutdown_report.confirmed_safe
                                    ):
                                        deferred_logs.append(
                                            (
                                                logging.CRITICAL,
                                                "Skipping progress callback on chunk %s because "
                                                "hardware safe shutdown is unconfirmed: %s",
                                                (
                                                    curve.curve_index,
                                                    "; ".join(shutdown_report.errors)
                                                    or shutdown_report.reason,
                                                ),
                                            )
                                        )
                                        group_failed_or_aborted = True
                                        break

                                    if on_progress is not None:
                                        if acquisition_terminal:
                                            _persist_pre_observer_checkpoint(
                                                on_cancel=_handle_mid_step_cancel
                                            )
                                            _handle_mid_step_cancel()
                                            th_f_post_pg_ckpt = _get_in_flight_thermal_fault()
                                            if (
                                                th_f_post_pg_ckpt is not None
                                                and primary_exc is None
                                            ):
                                                raise ThermalFaultError(th_f_post_pg_ckpt)

                                        def _invoke_on_progress(
                                            c_done: int = curve.curve_index + 1,
                                            c_tot: int = compiled.total_curves,
                                            el_s: float = done_monotonic,
                                        ) -> None:
                                            assert on_progress is not None
                                            try:
                                                on_progress(c_done, c_tot, el_s)
                                            except Exception as pg_exc:
                                                observer_errors.append(
                                                    f"on_progress error: {pg_exc}"
                                                )
                                                logger.exception("Observer on_progress failed")

                                        thermal_abort_pending = bool(
                                            th_cfg is not None
                                            and active_thermal_backend is not None
                                            and thermal_teardown_state == "not_started"
                                        )
                                        if not acquisition_terminal or thermal_abort_pending:
                                            callback_runner.run_cancellable(
                                                _invoke_on_progress,
                                                run_token,
                                                on_cancel=_handle_mid_step_cancel,
                                            )
                                        else:
                                            callback_runner.run_sync(_invoke_on_progress)

                                    _handle_mid_step_cancel()
                                    th_f_post_prog = _get_in_flight_thermal_fault()
                                    if th_f_post_prog is not None and primary_exc is None:
                                        raise ThermalFaultError(th_f_post_prog)

                                    if acquisition_terminal or aborted_flag:
                                        group_failed_or_aborted = True
                                    break

                                if (
                                    group_failed_or_aborted
                                    or aborted_flag
                                    or primary_exc is not None
                                ):
                                    break

                            if group_failed_or_aborted or aborted_flag or primary_exc is not None:
                                break

                            # Between temperature setpoints, verify SMU outputs are safely OFF
                            # before ramping the cryostat to the next setpoint!
                            if is_controlled_thermal and not is_last_group:
                                inter_sd = _ensure_verified_shutdown("thermal_transition")
                                if not inter_sd.confirmed_safe:
                                    shutdown_report = inter_sd
                                    break
                                shutdown_report = None
                                shutdown_report_gen = None
                                shutdown_attempts = 0

                        th_f_end = _get_in_flight_thermal_fault()
                        if th_f_end is not None and primary_exc is None:
                            primary_exc = ThermalFaultError(th_f_end)
                        elif run_token.mode != CancelMode.NONE and not aborted_flag:
                            aborted_flag = True
                            abort_mode = run_token.mode.value

                except BaseException as exc:
                    primary_exc = exc
                    deferred_logs.append(
                        (
                            logging.ERROR,
                            "SweepEngine run %s aborted by exception: %s",
                            (store.run_dir.name, exc),
                        )
                    )
            finally:
                in_flight_hooks.extend(self.backend.consume_pending_in_flight_hooks())

            # ALWAYS perform verified safe shutdown FIRST (before logging or joining workers),
            # tolerating SIGINT / KeyboardInterrupt so outputs disconnect cleanly.
            reason = (
                "exception"
                if primary_exc is not None
                else ("abort" if aborted_flag else "normal_completion")
            )
            close_errors: tuple[str, ...] = ()

            def _is_shutdown_report_fresh() -> bool:
                return (
                    shutdown_report is not None
                    and shutdown_report.confirmed_safe
                    and shutdown_report_gen
                    == (
                        self.backend.session_generation,
                        self.backend.energization_generation,
                    )
                    and not self.backend.outputs_may_be_energized
                    and not self.backend._acquisition_active
                    and not self.backend._no_reset_unexpected_output
                    and not self.backend._external_io_seen
                    and self.backend.session_unconfirmed_shutdown is None
                    and not self.backend.safety_latch.has_in_memory_energized_state()
                )

            def _run_electrical_teardown() -> None:
                nonlocal shutdown_report, shutdown_report_gen, primary_exc
                nonlocal teardown_interrupt, teardown_sigint_state
                if (
                    shutdown_report is not None
                    and shutdown_report.confirmed_safe
                    and not _is_shutdown_report_fresh()
                ):
                    shutdown_report = None
                    shutdown_report_gen = None
                if shutdown_report is None:
                    if (
                        self.backend._no_reset_unexpected_output
                        and not self.backend.outputs_may_be_energized
                        and not self.backend._acquisition_active
                    ):
                        shutdown_report = (
                            self.backend.session_unconfirmed_shutdown
                            or ShutdownReport(
                                confirmed_safe=False,
                                reason="no_reset_off_verification_failed",
                                errors=(
                                    "Session detected unexpected/unverified output state "
                                    "without reset",
                                ),
                            )
                        )
                    elif (
                        self.backend.outputs_may_be_energized
                        or self.backend._acquisition_active
                        or self.backend._unresolved_operation
                    ):
                        shutdown_report = _ensure_verified_shutdown(reason)
                    elif (
                        self.backend._external_io_seen
                        and self.backend.session.is_open
                    ):
                        shutdown_report = _ensure_verified_shutdown(reason)
                    elif (
                        self.backend.session_had_stimulus_or_mutation
                        and not self.backend._no_reset_unexpected_output
                        and self.backend.session_unconfirmed_shutdown is not None
                        and self.backend.session.is_open
                    ):
                        if _is_disconnect_persisted(
                            self.backend.session_unconfirmed_shutdown
                        ):
                            shutdown_report = self.backend.session_unconfirmed_shutdown
                        else:
                            shutdown_report = _ensure_verified_shutdown(reason, max_attempts=1)
                    elif self.backend._external_io_seen:
                        ext_rep = (
                            self.backend.session_unconfirmed_shutdown
                            or ShutdownReport(
                                confirmed_safe=False,
                                reason="external_io_unverified_state",
                                errors=(
                                    "External transport I/O occurred on session without fresh "
                                    "verified safe shutdown",
                                ),
                            )
                        )
                        try:
                            self.backend.safety_latch.record_shutdown(
                                ext_rep, defer_log=deferred_logs
                            )
                        except Exception:
                            pass
                        shutdown_report = ext_rep
                    else:
                        latch_snap: SafetyLatchSnapshot | None = None
                        latch_read_exc: Exception | None = None
                        try:
                            latch_snap = self.backend.safety_latch.snapshot()
                        except KeyboardInterrupt as ki:
                            if teardown_interrupt is None:
                                teardown_interrupt = ki
                            latch_read_exc = RuntimeError(
                                f"Safety latch snapshot interrupted: {ki}"
                            )
                        except Exception as exc:
                            latch_read_exc = exc

                        if latch_read_exc is not None:
                            deferred_logs.append(
                                (
                                    logging.CRITICAL,
                                    "Failed reading safety latch state on open session (%s); "
                                    "attempting physical safe shutdown",
                                    (latch_read_exc,),
                                )
                            )
                            prev_unconfirmed_lr = self.backend.session_unconfirmed_shutdown
                            try:
                                try:
                                    with self.backend._deferred_shutdown_scope():
                                        sd_rep = self.backend.verified_safe_shutdown(
                                            "latch_read_error"
                                        )
                                finally:
                                    sd_inter, sd_sig = (
                                        self.backend._consume_last_shutdown_interrupt()
                                    )
                                    if sd_inter is not None and teardown_interrupt is None:
                                        teardown_interrupt = sd_inter
                                    if (
                                        sd_sig is not None
                                        and sd_sig.received
                                        and teardown_sigint_state is None
                                    ):
                                        teardown_sigint_state = sd_sig
                            except Exception as sd_exc:
                                cand_lr = self.backend.session_unconfirmed_shutdown
                                if cand_lr is not None and cand_lr is not prev_unconfirmed_lr:
                                    shutdown_report = replace(
                                        cand_lr,
                                        confirmed_safe=False,
                                        reason="latch_read_error",
                                        errors=tuple(
                                            dict.fromkeys(
                                                (
                                                    f"Failed reading safety latch: "
                                                    f"{latch_read_exc}",
                                                    *cand_lr.errors,
                                                )
                                            )
                                        ),
                                    )
                                else:
                                    shutdown_report = ShutdownReport(
                                        confirmed_safe=False,
                                        reason="latch_read_error",
                                        errors=(
                                            f"Failed reading safety latch: {latch_read_exc}",
                                            f"Safe shutdown failed: {sd_exc}",
                                        ),
                                        disconnect_verified=False,
                                    )
                            else:
                                shutdown_report = (
                                    sd_rep
                                    if not sd_rep.confirmed_safe
                                    else ShutdownReport(
                                        confirmed_safe=False,
                                        reason="latch_read_error",
                                        steps_executed=sd_rep.steps_executed,
                                        lop_response=sd_rep.lop_response,
                                        wz_response=sd_rep.wz_response,
                                        err_response=sd_rep.err_response,
                                        errors=(
                                            f"Failed reading safety latch: {latch_read_exc}",
                                        ),
                                        abort_escalated_to_device_clear=(
                                            sd_rep.abort_escalated_to_device_clear
                                        ),
                                        abort_latency_s=sd_rep.abort_latency_s,
                                        disconnect_verified=sd_rep.disconnect_verified,
                                        transition_errors=sd_rep.transition_errors,
                                        failed_attempts=sd_rep.failed_attempts,
                                    )
                                )
                            if primary_exc is None:
                                primary_exc = latch_read_exc
                        else:
                            assert latch_snap is not None
                            if latch_snap.state == SafetyState.ENERGIZED:
                                shutdown_report = _ensure_verified_shutdown(reason)
                            else:
                                has_new_report = (
                                    latch_snap.last_report is not None
                                    and latch_snap.last_report is not prev_shutdown_report
                                )
                                unconfirmed_cur = self.backend.session_unconfirmed_shutdown
                                if (
                                    unconfirmed_cur is not None
                                    and not unconfirmed_cur.confirmed_safe
                                ):
                                    shutdown_report = unconfirmed_cur
                                elif latch_snap.state == SafetyState.UNKNOWN_OUTPUT_STATE:
                                    if (
                                        has_new_report
                                        and latch_snap.last_report is not None
                                        and not latch_snap.last_report.confirmed_safe
                                    ):
                                        shutdown_report = latch_snap.last_report
                                    else:
                                        shutdown_report = ShutdownReport(
                                            confirmed_safe=False,
                                            reason="unknown_output_state",
                                            errors=(
                                                latch_snap.fault_reason
                                                or "Safety latch entered UNKNOWN_OUTPUT_STATE "
                                                "during run",
                                            ),
                                        )
                                elif primary_exc is not None and has_new_report:
                                    assert latch_snap.last_report is not None
                                    shutdown_report = latch_snap.last_report
                                else:
                                    shutdown_report = ShutdownReport(
                                        confirmed_safe=True, reason="never_energized"
                                    )
                elif (
                    not shutdown_report.confirmed_safe
                    and not self.backend._no_reset_unexpected_output
                    and not _is_disconnect_persisted(shutdown_report)
                    and self.backend.session.is_open
                    and shutdown_attempts < _max_shutdown_attempts
                ):
                    shutdown_report = _ensure_verified_shutdown(
                        reason,
                        seed_transition_errors=self.backend.extract_transition_faults(
                            shutdown_report
                        ),
                        seed_steps=shutdown_report.steps_executed,
                    )

            with _defer_sigint_during_shutdown() as teardown_sigint:
                try:
                    _run_electrical_teardown()
                except KeyboardInterrupt as ki:
                    if teardown_interrupt is None:
                        teardown_interrupt = ki
                    if (
                        shutdown_report is None
                        or (
                            not shutdown_report.confirmed_safe
                            and not _is_disconnect_persisted(shutdown_report)
                        )
                    ) and self.backend.session.is_open:
                        shutdown_report = _ensure_verified_shutdown(
                            reason,
                            seed_transition_errors=(
                                self.backend.extract_transition_faults(shutdown_report)
                                if shutdown_report is not None
                                else ()
                            ),
                            seed_steps=(
                                shutdown_report.steps_executed
                                if shutdown_report is not None
                                else ()
                            ),
                        )
                    elif shutdown_report is None:
                        shutdown_report = ShutdownReport(
                            confirmed_safe=False,
                            reason=reason,
                            errors=(f"Shutdown interrupted by KeyboardInterrupt: {ki}",),
                        )

                try:
                    close_errors = tuple(
                        self.backend._close_if_generation(run_session_gen)
                    )
                except KeyboardInterrupt as ki:
                    if teardown_interrupt is None:
                        teardown_interrupt = ki
                    close_errors = tuple(
                        self.backend._close_if_generation(run_session_gen)
                    )
                run_session_closed = True
                if (
                    shutdown_report is not None
                    and shutdown_report.confirmed_safe
                    and self.backend.safety_latch.in_memory_state
                    == SafetyState.UNKNOWN_OUTPUT_STATE
                ):
                    extra_err = (
                        self.backend.safety_latch._fault_reason
                        or "Safety latch entered UNKNOWN_OUTPUT_STATE on session close"
                    )
                    shutdown_report = replace(
                        shutdown_report,
                        confirmed_safe=False,
                        errors=tuple(dict.fromkeys((*shutdown_report.errors, extra_err))),
                    )
                    shutdown_report_gen = None

                # Apply thermal abort/teardown IMMEDIATELY after electrical shutdown & SMU close,
                # BEFORE closing workers, persisting checkpoints, or joining user callbacks.
                if th_cfg is not None and active_thermal_backend is not None:
                    def _needs_thermal_abort_now() -> bool:
                        return bool(
                            primary_exc is not None
                            or aborted_flag
                            or run_token.mode != CancelMode.NONE
                            or _get_in_flight_thermal_fault() is not None
                            or (
                                shutdown_report is not None
                                and not shutdown_report.confirmed_safe
                            )
                            or close_errors
                            or teardown_sigint.poll_received()
                            or teardown_interrupt is not None
                            or teardown_sigint_state is not None
                        )

                    def _escalate_pending_thermal_fault_or_cancel() -> None:
                        nonlocal primary_exc, aborted_flag, abort_mode
                        th_f_fin = _get_in_flight_thermal_fault()
                        if th_f_fin is not None and primary_exc is None:
                            primary_exc = ThermalFaultError(th_f_fin)
                        elif (
                            run_token.mode != CancelMode.NONE
                            and primary_exc is None
                            and not aborted_flag
                        ):
                            aborted_flag = True
                            abort_mode = run_token.mode.value

                    try:
                        if _needs_thermal_abort_now():
                            _escalate_pending_thermal_fault_or_cancel()
                            _run_thermal_teardown(
                                is_abort_or_fail=True,
                                stop_monitor=True,
                            )
                        else:
                            if thermal_monitor is not None:
                                try:
                                    thermal_monitor.stop()
                                except Exception:
                                    pass
                            if thermal_monitor is not None and thermal_monitor.is_running:
                                if primary_exc is None:
                                    primary_exc = ThermalFaultError(
                                        "Model 335 poller thread failed to stop before "
                                        "normal completion teardown"
                                    )
                                _run_thermal_teardown(
                                    is_abort_or_fail=True,
                                    stop_monitor=True,
                                )
                            elif _needs_thermal_abort_now():
                                _escalate_pending_thermal_fault_or_cancel()
                                _run_thermal_teardown(
                                    is_abort_or_fail=True,
                                    stop_monitor=True,
                                )
                            else:
                                _run_thermal_teardown(
                                    is_abort_or_fail=False,
                                    stop_monitor=True,
                                )
                    except KeyboardInterrupt as ki:
                        if teardown_interrupt is None:
                            teardown_interrupt = ki
                        _escalate_pending_thermal_fault_or_cancel()
                        _run_thermal_teardown(is_abort_or_fail=True, stop_monitor=True)

                # Outputs are safe and VISA is closed: flush RunStore worker and commit
                # status.json STILL under deferred SIGINT before joining user callbacks/hooks.
                while True:
                    try:
                        store_runner.close()
                        break
                    except KeyboardInterrupt as ki:
                        if teardown_interrupt is None:
                            teardown_interrupt = ki
                        if store_runner.has_active_worker:
                            continue
                        break
                    except BaseException as close_w_exc:
                        deferred_logs.append(
                            (
                                logging.ERROR,
                                "Failed shutting down %s: %s",
                                ("store worker", close_w_exc),
                            )
                        )
                        if primary_exc is None:
                            primary_exc = close_w_exc
                        else:
                            attach_exception_note(
                                primary_exc,
                                f"Failed shutting down store worker: {close_w_exc}",
                            )
                        break

                assert shutdown_report is not None
                teardown_interrupted_now = bool(
                    teardown_sigint.poll_received()
                    or teardown_interrupt is not None
                    or teardown_sigint_state is not None
                )
                if primary_exc is not None:
                    _persist_checkpoint(
                        "FAILED",
                        str(primary_exc) or type(primary_exc).__name__,
                        close_errors,
                    )
                elif aborted_flag:
                    _persist_checkpoint("ABORTED", f"Aborted ({abort_mode})", close_errors)
                elif not shutdown_report.confirmed_safe:
                    _persist_checkpoint(
                        "FAILED",
                        "; ".join(shutdown_report.errors) or shutdown_report.reason,
                        close_errors,
                    )
                elif close_errors:
                    _persist_checkpoint(
                        "FAILED",
                        "Hardware safe shutdown verified, but releasing the VISA resource "
                        "failed: " + "; ".join(close_errors),
                        close_errors,
                    )
                elif teardown_interrupted_now:
                    if _has_pending_custom_sigint(teardown_sigint):
                        _persist_checkpoint(
                            "FINALIZING",
                            None,
                            close_errors,
                            non_terminal=True,
                        )
                    else:
                        _persist_checkpoint(
                            "FAILED",
                            "Interrupted during safe shutdown teardown",
                            close_errors,
                        )
                else:
                    # Keep disk non-terminal FINALIZING through teardown; COMPLETED is written
                    # undeferred only once workers/hooks settle and any replay completes.
                    _persist_checkpoint("FINALIZING", None, close_errors, non_terminal=True)

            if teardown_sigint.received and teardown_sigint_state is None:
                teardown_sigint_state = teardown_sigint
            teardown_interrupted = bool(
                teardown_sigint.received
                or teardown_interrupt is not None
                or teardown_sigint_state is not None
            )
            assert shutdown_report is not None

            # Outputs are confirmed safe, VISA closed, and checkpoint committed: join user workers.
            try:
                callback_runner.close()
            except BaseException as close_w_exc:
                deferred_logs.append(
                    (
                        logging.ERROR,
                        "Failed shutting down %s: %s",
                        ("callback worker", close_w_exc),
                    )
                )
                if primary_exc is None:
                    primary_exc = close_w_exc
                else:
                    attach_exception_note(
                        primary_exc, f"Failed shutting down callback worker: {close_w_exc}"
                    )
            for h_thread, _h_done, _h_wake, h_exc, h_fatal in in_flight_hooks:
                if h_thread.ident is not None or h_thread.is_alive():
                    try:
                        h_thread.join()
                    except BaseException as join_exc:
                        deferred_logs.append(
                            (
                                logging.ERROR,
                                "Failed joining in-flight hook thread: %s",
                                (join_exc,),
                            )
                        )
                        if primary_exc is None:
                            primary_exc = join_exc
                        else:
                            attach_exception_note(
                                primary_exc,
                                f"Failed joining in-flight hook thread: {join_exc}",
                            )
                for hook_err in h_exc:
                    observer_errors.append(f"on_xe_in_flight error: {hook_err}")
                    deferred_logs.append(
                        (logging.ERROR, "on_xe_in_flight callback failed: %s", (hook_err,))
                    )
                if h_fatal and primary_exc is None:
                    primary_exc = h_fatal[0]

            replayed_sig_done = False
            replayed_sig_exc: BaseException | None = None
            if (
                primary_exc is None
                and not aborted_flag
                and shutdown_report.confirmed_safe
                and not close_errors
                and teardown_interrupted
                and teardown_interrupt is None
                and teardown_sigint_state is not None
                and not teardown_sigint_state.is_default_handler
                and not teardown_sigint_state.is_native_default
            ):
                _persist_checkpoint(
                    "FINALIZING",
                    None,
                    close_errors,
                    non_terminal=True,
                )
                if primary_exc is None:
                    replayed_sig_done = True
                    try:
                        teardown_sigint_state.replay_deferred()
                    except BaseException as sig_exc:
                        replayed_sig_exc = sig_exc

            if primary_exc is not None:
                req_state = "FAILED"
                err_str = str(primary_exc) or type(primary_exc).__name__
            elif aborted_flag:
                req_state = "ABORTED"
                err_str = f"Aborted ({abort_mode})"
                if close_errors:
                    err_str = (
                        f"{err_str}; releasing the VISA resource failed: "
                        + "; ".join(close_errors)
                    )
            elif not shutdown_report.confirmed_safe:
                req_state = "FAILED"
                err_str = "; ".join(shutdown_report.errors) or shutdown_report.reason
            elif close_errors:
                req_state = "FAILED"
                err_str = (
                    "Hardware safe shutdown verified, but releasing the VISA resource failed: "
                    + "; ".join(close_errors)
                )
            elif replayed_sig_exc is not None:
                req_state = "FAILED"
                err_str = (
                    f"Interrupted during safe shutdown teardown: {replayed_sig_exc}"
                    if str(replayed_sig_exc)
                    else "Interrupted during safe shutdown teardown"
                )
            elif teardown_interrupted and not replayed_sig_done:
                req_state = "FAILED"
                err_str = "Interrupted during safe shutdown teardown"
            else:
                req_state = "COMPLETED"
                err_str = None

            # Handle late transition to FAILED/ABORTED (e.g. callback/hook/replay failure)
            # before finalizing RunStore, while the Model 335 session is still open.
            if th_cfg is not None and active_thermal_backend is not None:
                is_abort_or_fail = bool(
                    primary_exc is not None
                    or aborted_flag
                    or not shutdown_report.confirmed_safe
                    or close_errors
                    or replayed_sig_exc is not None
                    or (teardown_interrupted and not replayed_sig_done)
                )
                _run_thermal_teardown(is_abort_or_fail=is_abort_or_fail, stop_monitor=True)

            if (
                req_state == "COMPLETED"
                and thermal_shutdown_report is not None
                and not thermal_shutdown_report.confirmed
            ):
                req_state = "FAILED"
                err_str = (
                    "; ".join(thermal_shutdown_report.errors)
                    or f"Thermal teardown not confirmed ({thermal_shutdown_report.action_taken})"
                )

            timing_summary = _build_timing_summary()

            def _finalize_deferred_non_completed(
                target_state: str,
                target_err: str | None,
                *,
                note_exc: BaseException | None = None,
            ) -> _SigintDeferState:
                nonlocal final_state, primary_exc, terminal_finalize_failed
                with _defer_sigint_during_shutdown() as fin_sigint:
                    try:
                        final_state = store.finalize(
                            target_state,
                            shutdown_report=shutdown_report,
                            error=target_err,
                            close_errors=close_errors,
                            timing_summary=timing_summary.to_dict(),
                            thermal_shutdown_report=(
                                thermal_shutdown_report.to_dict()
                                if thermal_shutdown_report is not None
                                else None
                            ),
                            stabilization_reports=(
                                [r.to_dict() for r in stabilization_reports]
                                if stabilization_reports
                                else None
                            ),
                        )
                    except Exception as fin_exc:
                        deferred_logs.append(
                            (
                                logging.ERROR,
                                "Failed finalizing RunStore checkpoint %s: %s",
                                (store.run_dir, fin_exc),
                            )
                        )
                        final_state = "FAILED"
                        if note_exc is not None:
                            attach_exception_note(
                                note_exc,
                                f"RunStore finalization also failed: {fin_exc}",
                            )
                        else:
                            terminal_finalize_failed = True
                            if primary_exc is None:
                                primary_exc = fin_exc
                            elif fin_exc is not primary_exc:
                                attach_exception_note(
                                    primary_exc,
                                    f"RunStore finalization also failed: {fin_exc}",
                                )
                return fin_sigint

            post_finalize_sigint_state: _SigintDeferState | None = None

            def _apply_post_seal_failure_thermal_policy() -> None:
                nonlocal teardown_interrupted, post_finalize_sigint_state
                if th_cfg is None or active_thermal_backend is None:
                    return
                with _defer_sigint_during_shutdown() as th_fail_sigint:
                    _run_thermal_teardown(is_abort_or_fail=True, stop_monitor=True)
                if th_fail_sigint.received:
                    teardown_interrupted = True
                    if post_finalize_sigint_state is None:
                        post_finalize_sigint_state = th_fail_sigint

            cur_th_key, cur_stab_cnt = _thermal_sd_key()
            if terminal_finalize_failed:
                final_state = "FAILED"
            elif provisional_checkpoint == (
                req_state,
                err_str,
                close_errors,
                cur_th_key,
                cur_stab_cnt,
            ):
                final_state = store.seal_provisional()
            elif req_state == "COMPLETED":
                # Commit COMPLETED undeferred with durable FINALIZING already on disk so pre-rename
                # SIGINTs run before COMPLETED is published; once os.replace commits COMPLETED on
                # disk, late interrupts or dir-fsync errors preserve COMPLETED consistently.
                try:
                    final_state = store.finalize(
                        "COMPLETED",
                        shutdown_report=shutdown_report,
                        error=None,
                        close_errors=close_errors,
                        timing_summary=timing_summary.to_dict(),
                        thermal_shutdown_report=(
                            thermal_shutdown_report.to_dict()
                            if thermal_shutdown_report is not None
                            else None
                        ),
                        stabilization_reports=(
                            [r.to_dict() for r in stabilization_reports]
                            if stabilization_reports
                            else None
                        ),
                    )
                except StorageError as fin_exc:
                    deferred_logs.append(
                        (
                            logging.ERROR,
                            "Failed finalizing RunStore checkpoint %s: %s",
                            (store.run_dir, fin_exc),
                        )
                    )
                    commit_state = store.completed_commit_state
                    if commit_state == "committed":
                        final_state = "COMPLETED"
                        terminal_finalize_failed = True
                        attach_exception_note(
                            fin_exc,
                            "Run status COMPLETED was atomically renamed on disk, but "
                            f"post-rename durability sync failed (power-loss durability "
                            f"unconfirmed): {fin_exc}",
                        )
                        try:
                            setattr(fin_exc, "post_commit_durability_error", True)
                            setattr(fin_exc, "durability_confirmed", False)
                            setattr(fin_exc, "final_state", "COMPLETED")
                        except Exception:
                            pass
                    elif commit_state == "uncertain":
                        final_state = "UNKNOWN"
                        terminal_finalize_failed = True
                        _apply_post_seal_failure_thermal_policy()
                        attach_exception_note(
                            fin_exc,
                            "Run COMPLETED commit visibility and power-loss durability could "
                            "not be confirmed after os.replace attempt (archive status on disk "
                            "may already be COMPLETED; inspect with RunStore.recover()): "
                            f"{fin_exc}",
                        )
                        try:
                            setattr(fin_exc, "commit_state_uncertain", True)
                            setattr(fin_exc, "durability_confirmed", False)
                            setattr(fin_exc, "final_state", "UNKNOWN")
                        except Exception:
                            pass
                    else:
                        final_state = "FAILED"
                        terminal_finalize_failed = True
                        _apply_post_seal_failure_thermal_policy()
                        fin_sigint = _finalize_deferred_non_completed(
                            "FAILED",
                            f"RunStore finalization failed: {fin_exc}",
                            note_exc=fin_exc,
                        )
                        if fin_sigint.received:
                            teardown_interrupted = True
                            if post_finalize_sigint_state is None:
                                post_finalize_sigint_state = fin_sigint
                    if primary_exc is None:
                        primary_exc = fin_exc
                    elif fin_exc is not primary_exc:
                        attach_exception_note(
                            primary_exc,
                            f"RunStore finalization also failed: {fin_exc}",
                        )
                except BaseException as sig_exc:
                    commit_state = store.completed_commit_state
                    if commit_state == "committed":
                        final_state = "COMPLETED"
                        teardown_interrupted = True
                        replayed_sig_done = True
                        replayed_sig_exc = sig_exc
                        attach_exception_note(
                            replayed_sig_exc,
                            "Run already committed as COMPLETED on disk before late "
                            "SIGINT/interruption (directory fsync durability may be unconfirmed); "
                            "archive preserved as COMPLETED",
                        )
                        try:
                            setattr(replayed_sig_exc, "post_commit_interrupt", True)
                            setattr(replayed_sig_exc, "durability_confirmed", False)
                            setattr(replayed_sig_exc, "final_state", "COMPLETED")
                        except Exception:
                            pass
                    elif commit_state == "uncertain":
                        final_state = "UNKNOWN"
                        teardown_interrupted = True
                        replayed_sig_done = True
                        replayed_sig_exc = sig_exc
                        _apply_post_seal_failure_thermal_policy()
                        attach_exception_note(
                            replayed_sig_exc,
                            "Interruption occurred during COMPLETED commit; archive commit "
                            "visibility and directory fsync durability could not be confirmed "
                            "(inspect with RunStore.recover())",
                        )
                        try:
                            setattr(replayed_sig_exc, "commit_state_uncertain", True)
                            setattr(replayed_sig_exc, "durability_confirmed", False)
                            setattr(replayed_sig_exc, "final_state", "UNKNOWN")
                        except Exception:
                            pass
                    else:
                        teardown_interrupted = True
                        replayed_sig_done = True
                        replayed_sig_exc = sig_exc
                        _apply_post_seal_failure_thermal_policy()
                        fin_sigint = _finalize_deferred_non_completed(
                            "FAILED",
                            (
                                f"Interrupted during safe shutdown teardown: {sig_exc}"
                                if str(sig_exc)
                                else "Interrupted during safe shutdown teardown"
                            ),
                            note_exc=replayed_sig_exc,
                        )
                        if fin_sigint.received:
                            if post_finalize_sigint_state is None:
                                post_finalize_sigint_state = fin_sigint
            else:
                store_finalize_sigint = _finalize_deferred_non_completed(req_state, err_str)
                if store_finalize_sigint.received:
                    teardown_interrupted = True
                    if teardown_sigint_state is None:
                        teardown_sigint_state = store_finalize_sigint
                    elif replayed_sig_done:
                        post_finalize_sigint_state = store_finalize_sigint

            # Outputs are safe, VISA closed, and checkpoint finalized: now flush deferred logs.
            _flush_all_logs()

            def _replay_post_finalize_sigint(prior_exc: BaseException | None) -> None:
                nonlocal post_finalize_sigint_state
                pending = post_finalize_sigint_state
                post_finalize_sigint_state = None
                if pending is None:
                    return
                try:
                    pending.replay_deferred()
                except BaseException as late_sig_exc:
                    if prior_exc is not None:
                        attach_exception_note(
                            late_sig_exc,
                            f"Follow-up SIGINT interrupted after prior failure: {prior_exc}",
                        )
                    attach_exception_note(
                        late_sig_exc,
                        f"Measurement data saved to {store.run_dir} with confirmed safe shutdown",
                    )
                    _attach_teardown_evidence(
                        late_sig_exc,
                        run_dir=store.run_dir,
                        shutdown_report=shutdown_report,
                        close_errors=close_errors,
                        thermal_shutdown_report=thermal_shutdown_report,
                    )
                    raise

            disconnect_status_phrase = (
                "electrical disconnect completed"
                if shutdown_report.confirmed_safe
                else "electrical disconnect was NOT verified"
            )
            if primary_exc is not None:
                _replay_post_finalize_sigint(primary_exc)
                if teardown_interrupted:
                    attach_exception_note(
                        primary_exc,
                        "KeyboardInterrupt/SIGINT received during safe shutdown teardown; "
                        f"{disconnect_status_phrase} "
                        f"(confirmed_safe={shutdown_report.confirmed_safe})",
                    )
                    try:
                        setattr(primary_exc, "teardown_interrupted", True)
                    except Exception:
                        pass
                _attach_teardown_evidence(
                    primary_exc,
                    run_dir=store.run_dir,
                    shutdown_report=shutdown_report,
                    close_errors=close_errors,
                    thermal_shutdown_report=thermal_shutdown_report,
                )
                raise primary_exc

            if aborted_flag:
                abort_exc = MeasurementAbortedError(
                    f"Measurement {store.run_dir.name} aborted ({abort_mode}); "
                    f"{completed_chunks} complete chunk(s) preserved in {store.run_dir}",
                    mode=abort_mode,
                    run_dir=store.run_dir,
                    completed_chunks=completed_chunks,
                    shutdown_report=shutdown_report,
                    sweep_interrupted=last_sweep_interrupted,
                    salvaged_points=last_salvaged_points,
                    expected_points=last_expected_points,
                    abort_readback_ok=last_abort_readback_ok,
                    abort_readback_error=last_abort_readback_error,
                    auto_aborted_by_instrument=last_auto_aborted_by_instrument,
                    instrument_errors=last_instrument_errors,
                    close_errors=close_errors,
                )
                _attach_teardown_evidence(
                    abort_exc,
                    run_dir=None,
                    shutdown_report=shutdown_report,
                    close_errors=close_errors,
                    thermal_shutdown_report=thermal_shutdown_report,
                )
                if teardown_interrupted:
                    attach_exception_note(
                        abort_exc,
                        "KeyboardInterrupt/SIGINT received during safe shutdown teardown; "
                        f"{disconnect_status_phrase}",
                    )
                raise abort_exc

            if not shutdown_report.confirmed_safe:
                sd_err = ShutdownError(
                    f"Measurement data saved to {store.run_dir}, but hardware safe shutdown "
                    f"could not be verified: {'; '.join(shutdown_report.errors)}",
                    shutdown_report=shutdown_report,
                )
                _attach_teardown_evidence(
                    sd_err,
                    run_dir=store.run_dir,
                    shutdown_report=shutdown_report,
                    close_errors=close_errors,
                    thermal_shutdown_report=thermal_shutdown_report,
                )
                if teardown_interrupted:
                    attach_exception_note(
                        sd_err,
                        "KeyboardInterrupt/SIGINT received during safe shutdown teardown",
                    )
                raise sd_err

            if close_errors:
                close_exc = TransportError(
                    f"Measurement data saved to {store.run_dir} and hardware safe shutdown "
                    f"verified, but releasing the VISA resource failed: {'; '.join(close_errors)}"
                )
                _attach_teardown_evidence(
                    close_exc,
                    run_dir=store.run_dir,
                    shutdown_report=shutdown_report,
                    close_errors=close_errors,
                    thermal_shutdown_report=thermal_shutdown_report,
                )
                if teardown_interrupted:
                    attach_exception_note(
                        close_exc,
                        "KeyboardInterrupt/SIGINT received during safe shutdown teardown",
                    )
                raise close_exc

            if teardown_interrupted:
                if replayed_sig_done:
                    _replay_post_finalize_sigint(replayed_sig_exc)
                    if replayed_sig_exc is not None:
                        attach_exception_note(
                            replayed_sig_exc,
                            f"Measurement data saved to {store.run_dir} "
                            "with confirmed safe shutdown",
                        )
                        _attach_teardown_evidence(
                            replayed_sig_exc,
                            run_dir=store.run_dir,
                            shutdown_report=shutdown_report,
                            close_errors=close_errors,
                            thermal_shutdown_report=thermal_shutdown_report,
                        )
                        raise replayed_sig_exc
                elif (
                    teardown_interrupt is None
                    and teardown_sigint_state is not None
                    and teardown_sigint_state.is_native_default
                ):
                    teardown_sigint_state.replay_deferred()
                    raise KeyboardInterrupt(
                        "SIGINT received during safe shutdown teardown; "
                        "electrical disconnect completed"
                    )
                elif (
                    teardown_interrupt is None
                    and teardown_sigint_state is not None
                    and not teardown_sigint_state.is_default_handler
                ):
                    try:
                        teardown_sigint_state.replay_deferred()
                    except BaseException as sig_exc:
                        attach_exception_note(
                            sig_exc,
                            f"Measurement data saved to {store.run_dir} "
                            "with confirmed safe shutdown",
                        )
                        _attach_teardown_evidence(
                            sig_exc,
                            run_dir=store.run_dir,
                            shutdown_report=shutdown_report,
                            close_errors=close_errors,
                            thermal_shutdown_report=thermal_shutdown_report,
                        )
                        raise
                else:
                    inter_exc = (
                        teardown_interrupt
                        if isinstance(teardown_interrupt, KeyboardInterrupt)
                        else KeyboardInterrupt(
                            "SIGINT received during safe shutdown teardown; "
                            "electrical disconnect completed"
                        )
                    )
                    attach_exception_note(
                        inter_exc,
                        f"Measurement data saved to {store.run_dir} with confirmed safe shutdown",
                    )
                    _attach_teardown_evidence(
                        inter_exc,
                        run_dir=store.run_dir,
                        shutdown_report=shutdown_report,
                        close_errors=close_errors,
                        thermal_shutdown_report=thermal_shutdown_report,
                    )
                    raise inter_exc

            completed_run_dir = store.run_dir
            completed_shutdown_report = shutdown_report
            return RunResult(
                run_id=store.run_dir.name,
                run_dir=store.run_dir,
                final_state=final_state,
                completed_chunks=completed_chunks,
                incomplete_chunks=incomplete_chunks,
                total_expected_chunks=compiled.total_curves,
                shutdown_report=shutdown_report,
                observer_errors=tuple(observer_errors),
                close_errors=close_errors,
                error=err_str,
                timing_summary=timing_summary,
                thermal_shutdown_report=thermal_shutdown_report,
                stabilization_reports=tuple(stabilization_reports),
            )
        except BaseException as exc:
            outer_exc = exc
            raise
        finally:
            try:
                unlink_run_token()
            except Exception:
                pass
            if thermal_monitor is not None:
                try:
                    if thermal_monitor.is_stopping and thermal_monitor.is_running:
                        thermal_monitor.stop(timeout_s=0.05)
                    else:
                        thermal_monitor.stop()
                except Exception:
                    pass
            if thermal_connected_here and active_thermal_backend is not None:
                th_close_errs: list[str] = []
                try:
                    if thermal_monitor is not None and thermal_monitor.is_running:
                        th_close_errs = list(
                            active_thermal_backend.close(
                                lock_timeout_s=min(
                                    max(0.05, float(active_thermal_backend.timeouts.command_s)),
                                    0.5,
                                ),
                                expected_generation=thermal_connected_gen,
                            )
                        )
                        if (
                            th_close_errs
                            and thermal_connected_gen is not None
                            and active_thermal_backend.session.is_open
                            and active_thermal_backend.session.session_generation
                            == thermal_connected_gen
                        ):
                            closed_now, sync_errs = thermal_monitor.request_close_on_exit(
                                thermal_connected_gen
                            )
                            if closed_now:
                                if sync_errs:
                                    th_close_errs.extend(sync_errs)
                                else:
                                    th_close_errs.clear()
                            else:
                                th_close_errs.append(
                                    "Deferred engine-owned Model 335 session close until "
                                    "stuck poller thread exits"
                                )
                    else:
                        th_close_errs = list(
                            active_thermal_backend.close(
                                expected_generation=thermal_connected_gen
                            )
                        )
                except Exception as th_close_exc:
                    th_close_errs.append(f"Model 335 session close raised: {th_close_exc}")
                if th_close_errs:
                    logger.warning(
                        "Model 335 session cleanup pending/failed: %s",
                        "; ".join(th_close_errs),
                    )
                    if outer_exc is not None:
                        attach_exception_note(
                            outer_exc,
                            "Model 335 session cleanup pending/failed: "
                            f"{'; '.join(th_close_errs)}",
                        )
                        try:
                            existing_th_errs = tuple(
                                getattr(outer_exc, "thermal_close_errors", ()) or ()
                            )
                            setattr(
                                outer_exc,
                                "thermal_close_errors",
                                tuple(dict.fromkeys((*existing_th_errs, *th_close_errs))),
                            )
                        except Exception:
                            pass
            emergency_sd_err: Exception | None = None
            emergency_sd_interrupted: BaseException | None = None
            same_session = (
                not run_session_closed
                and self.backend.session.is_open
                and self.backend.session_generation == run_session_gen
            )
            with _defer_sigint_during_shutdown() as final_sigint:
                unconfirmed_sess = self.backend.session_unconfirmed_shutdown
                already_disc_persisted = (
                    not self.backend.outputs_may_be_energized
                    and not self.backend._acquisition_active
                    and not self.backend._unresolved_operation
                    and unconfirmed_sess is not None
                    and getattr(self.backend, "_session_unconfirmed_latch_persisted", True)
                    and self.backend.is_disconnect_verified_report(unconfirmed_sess)
                )
                if same_session and (
                    self.backend.outputs_may_be_energized
                    or self.backend._acquisition_active
                    or self.backend._unresolved_operation
                    or (
                        self.backend.session_had_stimulus_or_mutation
                        and unconfirmed_sess is not None
                        and not self.backend._no_reset_unexpected_output
                        and not already_disc_persisted
                    )
                ):
                    try:
                        try:
                            with self.backend._deferred_shutdown_scope():
                                sd_rep = self.backend.verified_safe_shutdown("emergency_teardown")
                        finally:
                            em_inter, _em_sig = self.backend._consume_last_shutdown_interrupt()
                            if em_inter is not None:
                                emergency_sd_interrupted = em_inter
                        if not sd_rep.confirmed_safe:
                            emergency_sd_err = ShutdownError(
                                "Hardware safe shutdown could not be verified during teardown: "
                                + ("; ".join(sd_rep.errors) or sd_rep.reason),
                                shutdown_report=sd_rep,
                            )
                    except Exception as sd_exc:
                        emergency_sd_err = sd_exc
                if self.backend.session_generation == run_session_gen:
                    remaining_close_errors = tuple(
                        self.backend._close_if_generation(run_session_gen)
                    )
                    run_session_closed = True
                else:
                    remaining_close_errors = ()
            emergency_interrupted = final_sigint.received or (
                emergency_sd_interrupted is not None
            )
            self.backend._flush_deferred_logs()
            if emergency_sd_err is not None:
                if outer_exc is not None:
                    attach_exception_note(
                        outer_exc,
                        f"Emergency safe shutdown failed during teardown: {emergency_sd_err}",
                    )
                else:
                    if remaining_close_errors:
                        attach_exception_note(
                            emergency_sd_err,
                            "VISA session release failed during run teardown: "
                            + "; ".join(remaining_close_errors),
                        )
                    raise emergency_sd_err
            if remaining_close_errors:
                if outer_exc is not None:
                    attach_exception_note(
                        outer_exc,
                        "VISA session release failed during run teardown: "
                        + "; ".join(remaining_close_errors),
                    )
                    try:
                        setattr(outer_exc, "close_errors", remaining_close_errors)
                    except Exception:
                        pass
                else:
                    close_err_exc = TransportError(
                        "Releasing the VISA resource failed during run teardown: "
                        + "; ".join(remaining_close_errors)
                    )
                    _attach_teardown_evidence(
                        close_err_exc,
                        run_dir=completed_run_dir,
                        shutdown_report=completed_shutdown_report,
                        close_errors=remaining_close_errors,
                    )
                    if emergency_interrupted:
                        attach_exception_note(
                            close_err_exc,
                            "KeyboardInterrupt/SIGINT received during emergency teardown",
                        )
                    raise close_err_exc
            if emergency_interrupted:
                if outer_exc is not None:
                    attach_exception_note(
                        outer_exc,
                        "KeyboardInterrupt/SIGINT received during emergency teardown",
                    )
                elif (
                    final_sigint.received
                    and not final_sigint.is_default_handler
                    and emergency_sd_interrupted is None
                ):
                    try:
                        final_sigint.replay_deferred()
                    except BaseException as sig_exc:
                        if completed_run_dir is not None:
                            attach_exception_note(
                                sig_exc,
                                f"Measurement data saved to {completed_run_dir} "
                                "with confirmed safe shutdown",
                            )
                        _attach_teardown_evidence(
                            sig_exc,
                            run_dir=completed_run_dir,
                            shutdown_report=completed_shutdown_report,
                            close_errors=(),
                        )
                        raise
                else:
                    final_disconnect_phrase = (
                        "electrical disconnect completed"
                        if (
                            completed_shutdown_report is not None
                            and completed_shutdown_report.confirmed_safe
                        )
                        else "electrical disconnect was NOT verified"
                    )
                    inter_exc = (
                        emergency_sd_interrupted
                        if isinstance(emergency_sd_interrupted, KeyboardInterrupt)
                        else KeyboardInterrupt(
                            f"SIGINT received during final teardown; {final_disconnect_phrase}"
                        )
                    )
                    if completed_run_dir is not None:
                        attach_exception_note(
                            inter_exc,
                            f"Measurement data saved to {completed_run_dir} "
                            "with confirmed safe shutdown",
                        )
                    _attach_teardown_evidence(
                        inter_exc,
                        run_dir=completed_run_dir,
                        shutdown_report=completed_shutdown_report,
                        close_errors=(),
                    )
                    raise inter_exc
