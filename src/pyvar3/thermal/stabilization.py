"""Validated thermal stabilization state machine (Issue #9)."""

from __future__ import annotations

import inspect
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pyvar3.exceptions import (
    MeasurementAbortedError,
    ThermalFaultError,
    ThermalTimeoutError,
)
from pyvar3.experiment.plan import ThermalStabilizationPolicy
from pyvar3.instruments.model335 import ThermalMonitor, ThermalSnapshot
from pyvar3.instruments.model335_commands import HeaterStatus, OutputControlMode
from pyvar3.instruments.safety import CancellationToken


@dataclass(frozen=True)
class StabilizationStepResult:
    """Result of evaluating one thermal snapshot against stabilization policy."""

    stabilized: bool
    reason: str
    error_k: float | None
    slope_k_per_min: float | None
    dwell_elapsed_s: float
    dwell_resets: int


@dataclass(frozen=True)
class StabilizationReport:
    """Auditable outcome of a completed thermal ramp + dwell stabilization wait."""

    setpoint_k: float
    control_channel: str
    stabilized: bool
    elapsed_s: float
    final_temperature_k: float
    final_error_k: float
    final_slope_k_per_min: float
    dwell_elapsed_s: float
    dwell_resets: int
    samples_evaluated: int
    last_reset_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "setpoint_k": self.setpoint_k,
            "control_channel": self.control_channel,
            "stabilized": self.stabilized,
            "elapsed_s": self.elapsed_s,
            "final_temperature_k": self.final_temperature_k,
            "final_error_k": self.final_error_k,
            "final_slope_k_per_min": self.final_slope_k_per_min,
            "dwell_elapsed_s": self.dwell_elapsed_s,
            "dwell_resets": self.dwell_resets,
            "samples_evaluated": self.samples_evaluated,
            "last_reset_reason": self.last_reset_reason,
        }


def compute_ols_slope_k_per_min(samples: list[tuple[float, float]]) -> float | None:
    """Compute OLS linear regression slope ``dT/dt`` in K/min over ``(monotonic_s, temp_k)``."""
    n = len(samples)
    if n < 2:
        return None
    t0 = samples[0][0]
    ts = [t - t0 for t, _ in samples]
    ys = [y for _, y in samples]
    t_mean = sum(ts) / n
    y_mean = sum(ys) / n
    denom = sum((t - t_mean) ** 2 for t in ts)
    if denom <= 0.0:
        return None
    numer = sum((t - t_mean) * (y - y_mean) for t, y in zip(ts, ys))
    return (numer / denom) * 60.0


class ThermalStabilizer:
    """Continuous-dwell evaluator requiring error, slope, validity, freshness, and ramp-done."""

    def __init__(
        self,
        setpoint_k: float,
        policy: ThermalStabilizationPolicy,
        *,
        control_channel: str,
    ) -> None:
        if not math.isfinite(setpoint_k) or setpoint_k <= 0.0:
            raise ValueError(f"setpoint_k must be finite > 0, got {setpoint_k!r}")
        self.setpoint_k = float(setpoint_k)
        self.policy = policy
        self.control_channel = control_channel.strip().upper()
        self._window: deque[tuple[float, float]] = deque()
        self._dwell_start_s: float | None = None
        self._last_sample_s: float | None = None
        self._dwell_resets: int = 0
        self._last_reset_reason: str | None = None
        self._samples_evaluated: int = 0

    @property
    def dwell_resets(self) -> int:
        return self._dwell_resets

    def _reset_dwell(self, reason: str, *, clear_window: bool = False) -> None:
        if self._dwell_start_s is not None:
            self._dwell_resets += 1
            self._last_reset_reason = reason
        self._dwell_start_s = None
        if clear_window:
            self._window.clear()

    def reset_dwell_for_gap(self, reason: str) -> StabilizationStepResult:
        """Reset active dwell and slope window after snapshot overflow or sequence gap."""
        self._reset_dwell(reason, clear_window=True)
        self._last_sample_s = None
        return StabilizationStepResult(
            stabilized=False,
            reason=reason,
            error_k=None,
            slope_k_per_min=None,
            dwell_elapsed_s=0.0,
            dwell_resets=self._dwell_resets,
        )

    def evaluate(
        self,
        snapshot: ThermalSnapshot,
        *,
        now_s: float | None = None,
    ) -> StabilizationStepResult:
        """Evaluate one snapshot; raises ThermalFaultError on fatal heater/comm fault."""
        eval_now = time.monotonic() if now_s is None else now_s
        self._samples_evaluated += 1

        if snapshot.heater_status != HeaterStatus.NO_ERROR:
            self._reset_dwell(f"heater_fault:{snapshot.heater_status.name}", clear_window=True)
            self._last_sample_s = None
            raise ThermalFaultError(
                f"Model 335 loop {snapshot.control_loop} reported heater fault "
                f"{snapshot.heater_status.name}"
            )

        obs_map = snapshot.live_control_mapping()
        if obs_map is not None:
            obs_mode, obs_ch = obs_map
            if obs_ch != self.control_channel:
                ch_reason = (
                    f"control_channel_mismatch:live={obs_ch or 'NONE'},"
                    f"expected={self.control_channel}"
                )
                self._reset_dwell(ch_reason, clear_window=True)
                self._last_sample_s = None
                raise ThermalFaultError(
                    f"Model 335 loop {snapshot.control_loop} control input changed to "
                    f"{obs_ch or 'NONE'}, expected {self.control_channel}"
                )
            if obs_mode is not None and obs_mode != OutputControlMode.CLOSED_LOOP_PID:
                mode_reason = f"control_mode_mismatch:{obs_mode.name}"
                self._reset_dwell(mode_reason, clear_window=True)
                self._last_sample_s = None
                raise ThermalFaultError(
                    f"Model 335 loop {snapshot.control_loop} control mode changed to "
                    f"{obs_mode.name}, expected CLOSED_LOOP_PID"
                )

        if not snapshot.comm_ok:
            obs_alarm = snapshot.observed_alarms.get(self.control_channel)
            if obs_alarm is not None and (obs_alarm[0] or obs_alarm[1]):
                alarm_reason = (
                    f"temperature_alarm:high={int(obs_alarm[0])},"
                    f"low={int(obs_alarm[1])}"
                )
                self._reset_dwell(alarm_reason, clear_window=True)
            else:
                alarm_reason = None
                self._reset_dwell("comm_error", clear_window=True)
            self._last_sample_s = None
            if snapshot.consecutive_comm_errors >= self.policy.max_consecutive_comm_errors:
                raise ThermalFaultError(
                    f"Model 335 communication lost ({snapshot.consecutive_comm_errors} "
                    f"consecutive errors): {snapshot.last_error}"
                )
            return StabilizationStepResult(
                stabilized=False,
                reason=alarm_reason or f"comm_error:{snapshot.last_error}",
                error_k=None,
                slope_k_per_min=None,
                dwell_elapsed_s=0.0,
                dwell_resets=self._dwell_resets,
            )

        reading = snapshot.readings.get(self.control_channel)
        if reading is None:
            self._reset_dwell("missing_channel_reading", clear_window=True)
            self._last_sample_s = None
            return StabilizationStepResult(
                stabilized=False,
                reason="missing_channel_reading",
                error_k=None,
                slope_k_per_min=None,
                dwell_elapsed_s=0.0,
                dwell_resets=self._dwell_resets,
            )

        if not reading.is_valid or reading.raw_status_code != 0 or not math.isfinite(
            reading.temperature_k
        ):
            self._reset_dwell(
                f"invalid_sensor_status:{reading.raw_status_code:03d}",
                clear_window=True,
            )
            self._last_sample_s = None
            return StabilizationStepResult(
                stabilized=False,
                reason=f"invalid_sensor_status:{reading.raw_status_code:03d}",
                error_k=None,
                slope_k_per_min=None,
                dwell_elapsed_s=0.0,
                dwell_resets=self._dwell_resets,
            )

        if reading.alarm_active:
            alarm_reason = (
                f"temperature_alarm:high={int(reading.alarm_high)},"
                f"low={int(reading.alarm_low)}"
            )
            self._reset_dwell(alarm_reason, clear_window=True)
            self._last_sample_s = None
            return StabilizationStepResult(
                stabilized=False,
                reason=alarm_reason,
                error_k=reading.temperature_k - self.setpoint_k,
                slope_k_per_min=None,
                dwell_elapsed_s=0.0,
                dwell_resets=self._dwell_resets,
            )

        age_s = eval_now - reading.monotonic_s
        if age_s > self.policy.max_sample_age_s:
            self._reset_dwell(f"stale_sample:{age_s:.2f}s", clear_window=True)
            self._last_sample_s = None
            return StabilizationStepResult(
                stabilized=False,
                reason="stale_sample",
                error_k=None,
                slope_k_per_min=None,
                dwell_elapsed_s=0.0,
                dwell_resets=self._dwell_resets,
            )

        t_sample = reading.monotonic_s
        if self._last_sample_s is not None and t_sample < self._last_sample_s:
            self._reset_dwell("non_monotonic_timestamp", clear_window=True)
            self._last_sample_s = t_sample
            return StabilizationStepResult(
                stabilized=False,
                reason="non_monotonic_timestamp",
                error_k=reading.temperature_k - self.setpoint_k,
                slope_k_per_min=None,
                dwell_elapsed_s=0.0,
                dwell_resets=self._dwell_resets,
            )
        if self._last_sample_s is not None and t_sample == self._last_sample_s:
            return StabilizationStepResult(
                stabilized=False,
                reason="duplicate_sample",
                error_k=reading.temperature_k - self.setpoint_k,
                slope_k_per_min=None,
                dwell_elapsed_s=0.0,
                dwell_resets=self._dwell_resets,
            )
        if self._last_sample_s is not None:
            gap_s = t_sample - self._last_sample_s
            if gap_s > self.policy.max_sample_age_s:
                self._reset_dwell(f"sampling_gap:{gap_s:.2f}s", clear_window=True)
                self._last_sample_s = t_sample
                if not (self.policy.require_ramp_complete and snapshot.is_ramping):
                    self._window.append((t_sample, reading.temperature_k))
                return StabilizationStepResult(
                    stabilized=False,
                    reason="sampling_gap",
                    error_k=reading.temperature_k - self.setpoint_k,
                    slope_k_per_min=None,
                    dwell_elapsed_s=0.0,
                    dwell_resets=self._dwell_resets,
                )

        if self.policy.require_ramp_complete and snapshot.is_ramping:
            self._reset_dwell("ramp_in_progress", clear_window=False)
            self._last_sample_s = t_sample
            err_k = reading.temperature_k - self.setpoint_k
            return StabilizationStepResult(
                stabilized=False,
                reason="ramp_in_progress",
                error_k=err_k,
                slope_k_per_min=None,
                dwell_elapsed_s=0.0,
                dwell_resets=self._dwell_resets,
            )

        self._window.append((t_sample, reading.temperature_k))
        self._last_sample_s = t_sample
        cutoff = t_sample - self.policy.slope_window_s
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()

        err_k = reading.temperature_k - self.setpoint_k
        if abs(err_k) > self.policy.tolerance_k:
            self._reset_dwell("tolerance_exceeded", clear_window=False)
            return StabilizationStepResult(
                stabilized=False,
                reason="tolerance_exceeded",
                error_k=err_k,
                slope_k_per_min=compute_ols_slope_k_per_min(list(self._window)),
                dwell_elapsed_s=0.0,
                dwell_resets=self._dwell_resets,
            )

        span_s = (self._window[-1][0] - self._window[0][0]) if len(self._window) >= 2 else 0.0
        min_span_s = self.policy.resolved_min_slope_span_s()
        if len(self._window) < self.policy.min_slope_samples or span_s < min_span_s:
            self._reset_dwell("insufficient_slope_window", clear_window=False)
            return StabilizationStepResult(
                stabilized=False,
                reason="insufficient_slope_window",
                error_k=err_k,
                slope_k_per_min=None,
                dwell_elapsed_s=0.0,
                dwell_resets=self._dwell_resets,
            )

        slope = compute_ols_slope_k_per_min(list(self._window))
        if slope is None or abs(slope) > self.policy.max_slope_k_per_min:
            self._reset_dwell("slope_exceeded", clear_window=False)
            return StabilizationStepResult(
                stabilized=False,
                reason="slope_exceeded",
                error_k=err_k,
                slope_k_per_min=slope,
                dwell_elapsed_s=0.0,
                dwell_resets=self._dwell_resets,
            )

        if self._dwell_start_s is None:
            self._dwell_start_s = t_sample
        dwell_elapsed = max(0.0, t_sample - self._dwell_start_s)
        if dwell_elapsed >= self.policy.dwell_s:
            return StabilizationStepResult(
                stabilized=True,
                reason="stabilized",
                error_k=err_k,
                slope_k_per_min=slope,
                dwell_elapsed_s=dwell_elapsed,
                dwell_resets=self._dwell_resets,
            )
        return StabilizationStepResult(
            stabilized=False,
            reason="dwelling",
            error_k=err_k,
            slope_k_per_min=slope,
            dwell_elapsed_s=dwell_elapsed,
            dwell_resets=self._dwell_resets,
        )

    def build_report(
        self,
        *,
        elapsed_s: float,
        last_temp_k: float,
        step: StabilizationStepResult,
    ) -> StabilizationReport:
        return StabilizationReport(
            setpoint_k=self.setpoint_k,
            control_channel=self.control_channel,
            stabilized=step.stabilized,
            elapsed_s=elapsed_s,
            final_temperature_k=last_temp_k,
            final_error_k=step.error_k if step.error_k is not None else math.nan,
            final_slope_k_per_min=(
                step.slope_k_per_min if step.slope_k_per_min is not None else math.nan
            ),
            dwell_elapsed_s=step.dwell_elapsed_s,
            dwell_resets=self._dwell_resets,
            samples_evaluated=self._samples_evaluated,
            last_reset_reason=self._last_reset_reason,
        )


def wait_for_stabilization(
    monitor: ThermalMonitor,
    setpoint_k: float,
    policy: ThermalStabilizationPolicy,
    *,
    control_channel: str,
    cancel_token: CancellationToken | None = None,
    on_sample: Callable[[ThermalSnapshot, StabilizationStepResult], None] | None = None,
    fail_on_sensor_alarm: bool = True,
) -> StabilizationReport:
    """Wait reactively until continuous error/slope/dwell policy holds or timeout/cancel hits."""
    stabilizer = ThermalStabilizer(setpoint_k, policy, control_channel=control_channel)
    t0 = time.monotonic()
    deadline = t0 + policy.timeout_s
    last_seq = 0
    latest_cur = monitor.get_latest_snapshot()
    if latest_cur is not None:
        last_seq = latest_cur.sequence_id

    wake = threading.Event()
    unsub = cancel_token._register_wake_event(wake) if cancel_token is not None else (lambda: None)
    last_reason = "no_samples"
    norm_ch = control_channel.strip().upper()

    def _consume_snapshot_batch(
        batch: Sequence[ThermalSnapshot],
        overflowed: bool,
    ) -> tuple[ThermalSnapshot | None, StabilizationStepResult | None]:
        nonlocal last_seq, last_reason
        batch_snap: ThermalSnapshot | None = None
        batch_step: StabilizationStepResult | None = None
        if overflowed or (batch and batch[0].sequence_id != last_seq + 1):
            gap_reason = (
                "snapshot_history_overflow"
                if overflowed
                else "missing_snapshot_sequence"
            )
            gap_step = stabilizer.reset_dwell_for_gap(gap_reason)
            last_reason = gap_step.reason
            batch_step = gap_step
        for idx, snap in enumerate(batch):
            if cancel_token is not None and cancel_token.is_cancelled:
                raise MeasurementAbortedError(
                    f"Thermal stabilization to {setpoint_k:g} K cancelled "
                    f"({cancel_token.mode.value})",
                    mode=cancel_token.mode.value,
                )
            if idx > 0 and snap.sequence_id != last_seq + 1:
                gap_step = stabilizer.reset_dwell_for_gap("missing_snapshot_sequence")
                last_reason = gap_step.reason
            last_seq = snap.sequence_id
            eval_now = (
                time.monotonic() if idx == len(batch) - 1 else snap.captured_monotonic_s
            )
            step = stabilizer.evaluate(snap, now_s=eval_now)
            last_reason = step.reason
            batch_snap = snap
            batch_step = step
            if on_sample is not None:
                on_sample(snap, step)

            if fail_on_sensor_alarm and (
                step.reason.startswith("invalid_sensor_status:")
                or step.reason.startswith("temperature_alarm:")
            ):
                raise ThermalFaultError(
                    f"Model 335 sensor {control_channel} alarm during stabilization: "
                    f"{step.reason}"
                )
        return batch_snap, batch_step

    try:
        while True:
            if cancel_token is not None and cancel_token.is_cancelled:
                raise MeasurementAbortedError(
                    f"Thermal stabilization to {setpoint_k:g} K cancelled "
                    f"({cancel_token.mode.value})",
                    mode=cancel_token.mode.value,
                )

            now_s = time.monotonic()
            remaining = deadline - now_s
            if remaining <= 0.0:
                raise ThermalTimeoutError(
                    f"Thermal stabilization to {setpoint_k:g} K timed out after "
                    f"{policy.timeout_s:.1f}s (last state={last_reason}, "
                    f"dwell_resets={stabilizer.dwell_resets})"
                )

            woke_snap = monitor.wait_for_fresh_snapshot(
                after_sequence_id=last_seq,
                timeout_s=min(remaining, 0.25),
                wake_event=wake,
            )
            if woke_snap is None:
                continue

            snaps, overflowed = monitor.get_snapshots_since(last_seq)
            if not snaps:
                if overflowed:
                    _consume_snapshot_batch(snaps, overflowed)
                last_seq = max(last_seq, woke_snap.sequence_id)
                continue

            final_snap, final_step = _consume_snapshot_batch(snaps, overflowed)

            if final_step is not None and final_step.stabilized and final_snap is not None:
                reading = final_snap.readings[norm_ch]
                if hasattr(monitor, "verify_live_control_mapping"):
                    if cancel_token is not None and cancel_token.is_cancelled:
                        raise MeasurementAbortedError(
                            f"Thermal stabilization to {setpoint_k:g} K cancelled "
                            f"({cancel_token.mode.value})",
                            mode=cancel_token.mode.value,
                        )
                    rem_verify = deadline - time.monotonic()
                    if rem_verify <= 0.0:
                        raise ThermalTimeoutError(
                            f"Thermal stabilization to {setpoint_k:g} K timed out after "
                            f"{policy.timeout_s:.1f}s before live control mapping check "
                            f"(last state={last_reason}, dwell_resets={stabilizer.dwell_resets})"
                        )
                    verify_kwargs: dict[str, Any] = {
                        "require_closed_loop": True,
                        "timeout_s": min(rem_verify, 10.0),
                    }
                    if cancel_token is not None:
                        def _cancel_guard() -> None:
                            if cancel_token.is_cancelled:
                                raise MeasurementAbortedError(
                                    f"Thermal stabilization to {setpoint_k:g} K cancelled "
                                    f"({cancel_token.mode.value})",
                                    mode=cancel_token.mode.value,
                                )

                        try:
                            v_params = inspect.signature(
                                monitor.verify_live_control_mapping
                            ).parameters
                        except (TypeError, ValueError):
                            v_params = {}
                        if "pre_exec_check" in v_params:
                            verify_kwargs["pre_exec_check"] = _cancel_guard
                        if "cancel_token" in v_params:
                            verify_kwargs["cancel_token"] = cancel_token
                    try:
                        monitor.verify_live_control_mapping(
                            monitor.control_loop,
                            norm_ch,
                            **verify_kwargs,
                        )
                    except ThermalFaultError as verify_exc:
                        if (
                            getattr(verify_exc, "command_timed_out", False)
                            and time.monotonic() >= deadline
                        ):
                            raise ThermalTimeoutError(
                                f"Thermal stabilization to {setpoint_k:g} K timed out after "
                                f"{policy.timeout_s:.1f}s during live control mapping check "
                                f"(last state={last_reason}, "
                                f"dwell_resets={stabilizer.dwell_resets})"
                            ) from verify_exc
                        raise
                    if cancel_token is not None and cancel_token.is_cancelled:
                        raise MeasurementAbortedError(
                            f"Thermal stabilization to {setpoint_k:g} K cancelled "
                            f"({cancel_token.mode.value})",
                            mode=cancel_token.mode.value,
                        )
                    if time.monotonic() >= deadline:
                        raise ThermalTimeoutError(
                            f"Thermal stabilization to {setpoint_k:g} K timed out after "
                            f"{policy.timeout_s:.1f}s during live control mapping check "
                            f"(last state={last_reason}, dwell_resets={stabilizer.dwell_resets})"
                        )
                    still_stabilized = True
                    while True:
                        post_snaps, post_overflowed = monitor.get_snapshots_since(last_seq)
                        if not post_overflowed and not post_snaps:
                            break
                        drained_snap, drained_step = _consume_snapshot_batch(
                            post_snaps, post_overflowed
                        )
                        if cancel_token is not None and cancel_token.is_cancelled:
                            raise MeasurementAbortedError(
                                f"Thermal stabilization to {setpoint_k:g} K cancelled "
                                f"({cancel_token.mode.value})",
                                mode=cancel_token.mode.value,
                            )
                        if time.monotonic() >= deadline:
                            raise ThermalTimeoutError(
                                f"Thermal stabilization to {setpoint_k:g} K timed out after "
                                f"{policy.timeout_s:.1f}s during live control mapping check "
                                f"(last state={last_reason}, "
                                f"dwell_resets={stabilizer.dwell_resets})"
                            )
                        if (
                            post_overflowed
                            or drained_step is None
                            or not drained_step.stabilized
                            or drained_snap is None
                        ):
                            still_stabilized = False
                            break
                        final_snap = drained_snap
                        final_step = drained_step
                        reading = final_snap.readings[norm_ch]
                    if not still_stabilized:
                        continue
                    post_verify_now = time.monotonic()
                    if post_verify_now >= deadline:
                        raise ThermalTimeoutError(
                            f"Thermal stabilization to {setpoint_k:g} K timed out after "
                            f"{policy.timeout_s:.1f}s during live control mapping check "
                            f"(last state={last_reason}, dwell_resets={stabilizer.dwell_resets})"
                        )
                    post_age_s = post_verify_now - reading.monotonic_s
                    if post_age_s > policy.max_sample_age_s:
                        stale_step = stabilizer.reset_dwell_for_gap(
                            f"stale_sample_after_mapping_check:{post_age_s:.2f}s"
                        )
                        last_reason = stale_step.reason
                        continue
                return stabilizer.build_report(
                    elapsed_s=max(0.0, time.monotonic() - t0),
                    last_temp_k=reading.temperature_k,
                    step=final_step,
                )
    finally:
        unsub()
