"""Single-owner Lake Shore Model 335 backend and cached ThermalMonitor (#9)."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any

from pyvar3.exceptions import (
    DeviceNotConnectedError,
    MeasurementAbortedError,
    ProtocolError,
    ResourceBusyError,
    ThermalConfigurationError,
    ThermalFaultError,
)
from pyvar3.instruments import model335_commands as mc
from pyvar3.instruments.resource_id import is_sim_resource
from pyvar3.instruments.session import TimeoutPolicy, VisaSessionOwner
from pyvar3.sim.transport import VisaTransport

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InputConfiguration:
    """Discovered configuration of one Model 335 sensor input (`A` or `B`)."""

    channel: mc.ThermalChannel
    sensor_type: int
    autorange: bool
    range_code: int
    compensation: bool
    units: mc.InputUnits
    tlimit_k: float
    alarm_high: bool = False
    alarm_low: bool = False

    @property
    def alarm_active(self) -> bool:
        return bool(self.alarm_high or self.alarm_low)

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "sensor_type": self.sensor_type,
            "autorange": self.autorange,
            "range_code": self.range_code,
            "compensation": self.compensation,
            "units_code": int(self.units),
            "units": self.units.name,
            "tlimit_k": self.tlimit_k,
            "alarm_high": self.alarm_high,
            "alarm_low": self.alarm_low,
            "alarm_active": self.alarm_active,
        }


@dataclass(frozen=True)
class LoopConfiguration:
    """Discovered configuration of one Model 335 control loop (`1` or `2`)."""

    loop: int
    mode: mc.OutputControlMode
    control_input: mc.ControlInputChannel
    powerup_enable: bool
    setpoint: float
    ramp_enabled: bool
    ramp_rate_k_per_min: float
    heater_range: int
    heater_status: mc.HeaterStatus | None = None
    heater_type: mc.HeaterOutputType = mc.HeaterOutputType.CURRENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop": self.loop,
            "mode_code": int(self.mode),
            "mode": self.mode.name,
            "control_input_code": int(self.control_input),
            "control_input": self.control_input.name,
            "powerup_enable": self.powerup_enable,
            "setpoint": self.setpoint,
            "ramp_enabled": self.ramp_enabled,
            "ramp_rate_k_per_min": self.ramp_rate_k_per_min,
            "heater_range": self.heater_range,
            "heater_type_code": int(self.heater_type),
            "heater_type": self.heater_type.name,
            "heater_status_code": (
                int(self.heater_status) if self.heater_status is not None else None
            ),
            "heater_status": (
                self.heater_status.name if self.heater_status is not None else "NOT_QUERIED"
            ),
            "heater_status_queried": self.heater_status is not None,
        }


@dataclass(frozen=True)
class Model335Inventory:
    """Verified read-only Lake Shore Model 335 identity and configuration snapshot."""

    model: str
    serial: str
    firmware: str
    raw_idn: str
    inputs: dict[str, InputConfiguration]
    loops: dict[int, LoopConfiguration]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "serial": self.serial,
            "firmware": self.firmware,
            "raw_idn": self.raw_idn,
            "inputs": {ch: cfg.to_dict() for ch, cfg in sorted(self.inputs.items())},
            "loops": {str(lp): cfg.to_dict() for lp, cfg in sorted(self.loops.items())},
        }


@dataclass(frozen=True)
class ThermalReading:
    """Immutable timestamped reading for one Model 335 cryostat/stage sensor."""

    channel: str
    sensor_label: str
    temperature_k: float
    raw_status_code: int
    status_flags: mc.ThermalReadingStatusFlag
    is_valid: bool
    units: str
    timestamp_utc: str
    monotonic_s: float
    sequence_id: int
    alarm_high: bool = False
    alarm_low: bool = False
    completed_monotonic_s: float | None = None
    started_perf_ns: int | None = None
    completed_perf_ns: int | None = None
    status_started_monotonic_s: float | None = None
    status_completed_monotonic_s: float | None = None
    status_started_perf_ns: int | None = None
    status_completed_perf_ns: int | None = None
    alarm_started_monotonic_s: float | None = None
    alarm_completed_monotonic_s: float | None = None
    alarm_started_perf_ns: int | None = None
    alarm_completed_perf_ns: int | None = None
    alarm_known: bool = True

    @property
    def alarm_active(self) -> bool:
        return bool(self.alarm_high or self.alarm_low)

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "sensor_label": self.sensor_label,
            "temperature_k": None if not math.isfinite(self.temperature_k) else self.temperature_k,
            "raw_status_code": self.raw_status_code,
            "status_code": f"{self.raw_status_code:03d}",
            "status_flags": int(self.status_flags),
            "is_valid": self.is_valid,
            "alarm_high": self.alarm_high,
            "alarm_low": self.alarm_low,
            "alarm_active": self.alarm_active,
            "units": self.units,
            "timestamp_utc": self.timestamp_utc,
            "monotonic_s": self.monotonic_s,
            "completed_monotonic_s": self.completed_monotonic_s,
            "started_perf_ns": self.started_perf_ns,
            "completed_perf_ns": self.completed_perf_ns,
            "status_started_monotonic_s": self.status_started_monotonic_s,
            "status_completed_monotonic_s": self.status_completed_monotonic_s,
            "status_started_perf_ns": self.status_started_perf_ns,
            "status_completed_perf_ns": self.status_completed_perf_ns,
            "alarm_started_monotonic_s": self.alarm_started_monotonic_s,
            "alarm_completed_monotonic_s": self.alarm_completed_monotonic_s,
            "alarm_started_perf_ns": self.alarm_started_perf_ns,
            "alarm_completed_perf_ns": self.alarm_completed_perf_ns,
            "alarm_known": self.alarm_known,
            "sequence_id": self.sequence_id,
        }


@dataclass(frozen=True)
class ThermalSnapshot:
    """Immutable snapshot cached by ThermalMonitor; reads never touch VISA I/O."""

    captured_utc: str
    captured_monotonic_s: float
    sequence_id: int
    readings: Mapping[str, ThermalReading]
    control_loop: int
    control_channel: str | None
    setpoint_value: float | None
    setpoint_units: str | None
    ramp_enabled: bool | None
    ramp_rate_k_per_min: float | None
    is_ramping: bool | None
    heater_range: int | None
    heater_output_pct: float | None
    heater_status: mc.HeaterStatus
    comm_ok: bool = True
    last_error: str | None = None
    consecutive_comm_errors: int = 0
    observed_alarms: Mapping[str, tuple[bool, bool]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    observed_alarm_intervals: Mapping[
        str, tuple[float | None, int | None, float | None, int | None]
    ] = field(default_factory=lambda: MappingProxyType({}))
    control_mode: mc.OutputControlMode | None = None
    observed_control_mapping: tuple[mc.OutputControlMode, str | None] | None = None
    poll_started_monotonic_s: float | None = None
    poll_started_perf_ns: int | None = None
    heater_output_started_monotonic_s: float | None = None
    heater_output_completed_monotonic_s: float | None = None
    heater_output_started_perf_ns: int | None = None
    heater_output_completed_perf_ns: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "readings", MappingProxyType(dict(self.readings)))
        object.__setattr__(
            self, "observed_alarms", MappingProxyType(dict(self.observed_alarms))
        )
        object.__setattr__(
            self,
            "observed_alarm_intervals",
            MappingProxyType(dict(self.observed_alarm_intervals)),
        )

    def live_control_mapping(
        self,
    ) -> tuple[mc.OutputControlMode | None, str | None] | None:
        """Return affirmatively observed (mode, channel), or None if unreadable."""
        if self.observed_control_mapping is not None:
            return self.observed_control_mapping
        if self.comm_ok:
            return (self.control_mode, self.control_channel)
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "captured_utc": self.captured_utc,
            "captured_monotonic_s": self.captured_monotonic_s,
            "poll_started_monotonic_s": self.poll_started_monotonic_s,
            "poll_started_perf_ns": self.poll_started_perf_ns,
            "heater_output_started_monotonic_s": self.heater_output_started_monotonic_s,
            "heater_output_completed_monotonic_s": self.heater_output_completed_monotonic_s,
            "heater_output_started_perf_ns": self.heater_output_started_perf_ns,
            "heater_output_completed_perf_ns": self.heater_output_completed_perf_ns,
            "sequence_id": self.sequence_id,
            "readings": {ch: r.to_dict() for ch, r in sorted(self.readings.items())},
            "control_loop": self.control_loop,
            "control_channel": self.control_channel,
            "control_mode_code": (
                int(self.control_mode) if self.control_mode is not None else None
            ),
            "control_mode": (
                self.control_mode.name if self.control_mode is not None else None
            ),
            "observed_control_mapping": (
                None
                if self.observed_control_mapping is None
                else {
                    "control_mode_code": int(self.observed_control_mapping[0]),
                    "control_mode": self.observed_control_mapping[0].name,
                    "control_channel": self.observed_control_mapping[1],
                }
            ),
            "setpoint_value": self.setpoint_value,
            "setpoint_units": self.setpoint_units,
            "ramp_enabled": self.ramp_enabled,
            "ramp_rate_k_per_min": self.ramp_rate_k_per_min,
            "is_ramping": self.is_ramping,
            "heater_range": self.heater_range,
            "heater_output_pct": self.heater_output_pct,
            "heater_status_code": int(self.heater_status),
            "heater_status": self.heater_status.name,
            "comm_ok": self.comm_ok,
            "last_error": self.last_error,
            "consecutive_comm_errors": self.consecutive_comm_errors,
            "observed_alarms": {
                ch: {"alarm_high": bool(hi), "alarm_low": bool(lo)}
                for ch, (hi, lo) in sorted(self.observed_alarms.items())
            },
            "observed_alarm_intervals": {
                ch: {
                    "started_monotonic_s": s_m,
                    "started_perf_ns": s_p,
                    "completed_monotonic_s": d_m,
                    "completed_perf_ns": d_p,
                }
                for ch, (s_m, s_p, d_m, d_p) in sorted(
                    self.observed_alarm_intervals.items()
                )
            },
        }


@dataclass(frozen=True)
class ThermalShutdownReport:
    """Outcome of applying the explicit thermal abort/teardown policy."""

    policy: str
    action_taken: str
    confirmed: bool
    final_setpoint_k: float | None = None
    final_heater_range: int | None = None
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "action_taken": self.action_taken,
            "confirmed": self.confirmed,
            "final_setpoint_k": self.final_setpoint_k,
            "final_heater_range": self.final_heater_range,
            "errors": list(self.errors),
        }


def _is_serial_resource_name(name: str) -> bool:
    return name.strip().upper().startswith("ASRL")


def _is_serial_pyvisa_device(raw_res: Any) -> bool:
    import pyvisa

    serial_cls = getattr(pyvisa.resources, "SerialInstrument", None)
    if serial_cls is not None and isinstance(raw_res, serial_cls):
        return True
    if getattr(raw_res, "interface_type", None) == pyvisa.constants.InterfaceType.asrl:
        return True
    return _is_serial_resource_name(str(getattr(raw_res, "resource_name", "")))


class _QueuedThermalCommand:
    """Lifecycle-tracked command preventing execution after caller timeout or cancel."""

    def __init__(
        self,
        name: str,
        fn: Callable[[], Any],
        *,
        pre_exec_check: Callable[[], None] | None = None,
        generation_token: object | None = None,
        wake_event: threading.Event | None = None,
    ) -> None:
        self.name = name
        self.fn = fn
        self.pre_exec_check = pre_exec_check
        self.generation_token = generation_token
        self.wake_event = wake_event
        self.lock = threading.Lock()
        self.state: str = "PENDING"
        self.done = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None


class Model335Backend:
    """Exclusive single-owner VISA backend for Lake Shore Model 335 temperature controllers."""

    def __init__(
        self,
        resource: str,
        *,
        timeouts: TimeoutPolicy | None = None,
        transport_factory: Callable[[str, TimeoutPolicy], VisaTransport] | None = None,
        resource_manager: Any = None,
        lock_dir: str | None = None,
        allow_unvalidated_serial: bool = False,
    ) -> None:
        if not isinstance(allow_unvalidated_serial, bool):
            raise ValueError(
                f"allow_unvalidated_serial must be a bool, got {allow_unvalidated_serial!r}"
            )
        self.resource = resource
        self.timeouts = timeouts or TimeoutPolicy()
        self._allow_unvalidated_serial = allow_unvalidated_serial
        self._is_serial_transport = False
        self._serial_min_gap_s = 0.05
        self._next_serial_tx_monotonic = 0.0
        self._active_run_lock = threading.Lock()
        self._active_run = False
        self._active_run_owner_tid: int | None = None
        self._authorized_monitor_tids: set[int] = set()
        self._active_monitor: ThermalMonitor | None = None
        self._active_monitor_token: object | None = None
        self.session = VisaSessionOwner(
            resource,
            timeouts=self.timeouts,
            transport_factory=transport_factory,
            resource_manager=resource_manager,
            lock_dir=lock_dir,
            on_check_owner=self._assert_run_lease_owner,
            on_before_close=self._on_session_before_close,
            on_after_open=self._on_session_after_open,
            on_configure_device=self._configure_pyvisa_device,
        )
        self._io_lock = threading.RLock()
        self._verified_cache_lock = threading.Lock()
        self._inventory: Model335Inventory | None = None
        self._inventory_session_gen: int | None = None
        self._sequence_id = 0
        # HTRST? clears the hardware indicator on read, so latch any observed fault immediately.
        self._latched_heater_status: dict[int, mc.HeaterStatus] = {
            1: mc.HeaterStatus.NO_ERROR,
            2: mc.HeaterStatus.NO_ERROR,
        }
        self._verified_bounds: dict[int, tuple[float, float]] = {}
        self._verified_control_channel: dict[int, str] = {}
        self._verified_heater_loops: set[int] = set()
        self._verified_heater_session_gen: int | None = None
        self._heater_evidence_epoch: int = 0
        self._inventory_epoch: int = 0
        self._last_poll_observed_alarms: dict[str, tuple[bool, bool]] = {}
        self._last_poll_observed_alarm_intervals: dict[
            str, tuple[float, int, float, int]
        ] = {}
        self._last_poll_observed_readings: dict[str, ThermalReading] = {}
        self._last_poll_observed_control_mapping: (
            tuple[mc.OutputControlMode, str | None] | None
        ) = None
        self._last_poll_started_monotonic_s: float | None = None
        self._last_poll_started_perf_ns: int | None = None

    def _clear_verified_heater_cache(self, *, clear_inventory: bool = False) -> None:
        with self._verified_cache_lock:
            self._verified_heater_loops.clear()
            self._verified_heater_session_gen = None
            self._inventory_session_gen = None
            self._heater_evidence_epoch += 1
            self._inventory_epoch += 1
            if clear_inventory:
                self._inventory = None
                self._verified_bounds.clear()
                self._verified_control_channel.clear()

    def _invalidate_loop_evidence_locked(
        self,
        lp: int,
        *,
        invalidate_inventory: bool = True,
        expected_gen: int | None = None,
    ) -> bool:
        if expected_gen is not None:
            cur_open = self.session.is_open
            cur_gen = self.session.session_generation if cur_open else None
            if not cur_open or cur_gen != expected_gen:
                return False
        with self._verified_cache_lock:
            self._verified_heater_loops.discard(lp)
            self._heater_evidence_epoch += 1
            if invalidate_inventory:
                self._inventory_session_gen = None
            return True

    def _invalidate_loop_evidence_if_current(
        self,
        lp: int,
        *,
        observed_gen: int | None,
        observed_inv_epoch: int,
        observed_epoch: int,
    ) -> bool:
        with self._io_lock:
            cur_open = self.session.is_open
            cur_gen = self.session.session_generation if cur_open else None
            if not cur_open or observed_gen is None or cur_gen != observed_gen:
                return False
            with self._verified_cache_lock:
                if (
                    self._inventory_session_gen != observed_gen
                    or self._inventory_epoch != observed_inv_epoch
                    or self._heater_evidence_epoch != observed_epoch
                ):
                    return False
                self._verified_heater_loops.discard(lp)
                self._heater_evidence_epoch += 1
                self._inventory_session_gen = None
                return True

    def _sync_verified_heater_session_locked(self) -> None:
        is_open = self.session.is_open
        sess_gen = self.session.session_generation if is_open else None
        with self._verified_cache_lock:
            if not is_open or self._verified_heater_session_gen != sess_gen:
                self._verified_heater_loops.clear()
                self._verified_heater_session_gen = sess_gen

    def _acquire_io_lock_bounded(self, timeout_s: float) -> bool:
        return self._io_lock.acquire(timeout=timeout_s)

    def _on_session_before_close(self, _expected_generation: int | None) -> list[str]:
        self._clear_verified_heater_cache(clear_inventory=False)
        return []

    def _on_session_after_open(self) -> None:
        self._next_serial_tx_monotonic = 0.0
        self._clear_verified_heater_cache(clear_inventory=True)

    def _assert_run_lease_owner(self, op_name: str) -> None:
        tid = threading.get_ident()
        with self._active_run_lock:
            if (
                self._active_run
                and tid != self._active_run_owner_tid
                and tid not in self._authorized_monitor_tids
            ):
                raise ResourceBusyError(
                    f"Model 335 backend for {self.resource!r} holds an active run lease; "
                    f"{op_name}() is forbidden from another thread"
                )

    @contextmanager
    def _acquire_run_lease(self) -> Iterator[None]:
        with self._active_run_lock:
            if self._active_run:
                raise ResourceBusyError(
                    f"Model 335 backend for {self.resource!r} already has an active run"
                )
            self._active_run = True
            self._active_run_owner_tid = threading.get_ident()
        try:
            yield
        finally:
            with self._active_run_lock:
                self._active_run = False
                self._active_run_owner_tid = None

    def _claim_monitor(
        self, monitor: ThermalMonitor, token: object | None = None
    ) -> None:
        with self._active_run_lock:
            if self._active_monitor is not None:
                raise ResourceBusyError(
                    f"Model 335 backend for {self.resource!r} already has an active ThermalMonitor"
                )
            self._active_monitor = monitor
            self._active_monitor_token = token

    def _release_monitor(
        self, monitor: ThermalMonitor, token: object | None = None
    ) -> None:
        with self._active_run_lock:
            if self._active_monitor is monitor and self._active_monitor_token is token:
                self._active_monitor = None
                self._active_monitor_token = None

    def _pop_last_poll_observed_alarms(self) -> dict[str, tuple[bool, bool]]:
        with self._io_lock:
            obs = dict(self._last_poll_observed_alarms)
            self._last_poll_observed_alarms.clear()
            return obs

    def _pop_last_poll_observed_alarm_intervals(
        self,
    ) -> dict[str, tuple[float, int, float, int]]:
        with self._io_lock:
            obs = dict(self._last_poll_observed_alarm_intervals)
            self._last_poll_observed_alarm_intervals.clear()
            return obs

    def _pop_last_poll_observed_readings(self) -> dict[str, ThermalReading]:
        with self._io_lock:
            obs = dict(self._last_poll_observed_readings)
            self._last_poll_observed_readings.clear()
            return obs

    def _pop_last_poll_observed_control_mapping(
        self,
    ) -> tuple[mc.OutputControlMode, str | None] | None:
        with self._io_lock:
            obs = self._last_poll_observed_control_mapping
            self._last_poll_observed_control_mapping = None
            return obs

    def _pop_last_poll_started_monotonic_s(self) -> float | None:
        with self._io_lock:
            obs = self._last_poll_started_monotonic_s
            self._last_poll_started_monotonic_s = None
            return obs

    def _pop_last_poll_started_perf_ns(self) -> int | None:
        with self._io_lock:
            obs = self._last_poll_started_perf_ns
            self._last_poll_started_perf_ns = None
            return obs

    def _authorize_monitor_tid(self, tid: int) -> None:
        with self._active_run_lock:
            self._authorized_monitor_tids.add(tid)

    def _revoke_monitor_tid(self, tid: int) -> None:
        with self._active_run_lock:
            self._authorized_monitor_tids.discard(tid)

    def _configure_pyvisa_device(self, raw_res: Any) -> None:
        import pyvisa

        if _is_serial_pyvisa_device(raw_res):
            if not self._allow_unvalidated_serial:
                raise ThermalConfigurationError(
                    "Lake Shore Model 335 USB serial (ASRL) transport is unvalidated; pass "
                    "allow_unvalidated_serial=True (--allow-unvalidated-serial) to explicitly "
                    "configure 57600 baud, 7 data bits, odd parity, 1 stop bit, no flow control, "
                    "CRLF termination, and 50 ms post-transaction pacing."
                )
            try:
                raw_res.baud_rate = 57600
                raw_res.data_bits = 7
                raw_res.parity = pyvisa.constants.Parity.odd
                raw_res.stop_bits = pyvisa.constants.StopBits.one
                raw_res.flow_control = pyvisa.constants.VI_ASRL_FLOW_NONE
                raw_res.read_termination = "\r\n"
                raw_res.write_termination = "\r\n"
                raw_res.query_delay = 0.0
            except Exception as exc:
                raise ThermalConfigurationError(
                    f"Failed configuring Model 335 serial framing on {self.resource!r}: {exc}"
                ) from exc
            self._is_serial_transport = True
            self._next_serial_tx_monotonic = 0.0
            return

        iface = getattr(raw_res, "interface_type", None)
        rname_upper = str(getattr(raw_res, "resource_name", "")).strip().upper()
        is_gpib = (
            iface == pyvisa.constants.InterfaceType.gpib
            or rname_upper.startswith("GPIB")
            or self.session.normalized_resource.strip().upper().startswith("GPIB")
        )
        if not is_gpib:
            raise ThermalConfigurationError(
                f"Unsupported Model 335 PyVISA interface for {self.resource!r} "
                f"(interface_type={iface!r}); only GPIB and explicitly opted-in ASRL serial "
                "are supported."
            )
        self._is_serial_transport = False

    @property
    def is_simulated_transport(self) -> bool:
        if self.session.is_open:
            return bool(
                getattr(
                    self.session._raw_transport(),
                    "is_simulated",
                    is_sim_resource(self.resource),
                )
            )
        return is_sim_resource(self.resource)

    @property
    def inventory(self) -> Model335Inventory | None:
        return self._inventory

    def connect(self) -> None:
        self._assert_run_lease_owner("connect")
        is_asrl = _is_serial_resource_name(self.resource) or _is_serial_resource_name(
            self.session.normalized_resource
        )
        if is_asrl and not self._allow_unvalidated_serial:
            raise ThermalConfigurationError(
                "Lake Shore Model 335 USB serial (ASRL) transport is unvalidated; pass "
                "allow_unvalidated_serial=True (--allow-unvalidated-serial) to explicitly "
                "configure 57600 baud, 7 data bits, odd parity, 1 stop bit, no flow control, "
                "CRLF termination, and 50 ms post-transaction pacing."
            )
        with self._io_lock:
            self.session.open()
            self._next_serial_tx_monotonic = 0.0
            if is_asrl:
                self._is_serial_transport = True

    def close(
        self,
        *,
        lock_timeout_s: float | None = None,
        expected_generation: int | None = None,
    ) -> list[str]:
        self._assert_run_lease_owner("close")

        def _do_close_locked() -> list[str]:
            if (
                expected_generation is not None
                and self.session.session_generation != expected_generation
            ):
                return []
            self._next_serial_tx_monotonic = 0.0
            self._clear_verified_heater_cache(clear_inventory=False)
            return self.session.close(expected_generation=expected_generation)

        if lock_timeout_s is not None:
            if (
                isinstance(lock_timeout_s, bool)
                or not isinstance(lock_timeout_s, (int, float))
                or not math.isfinite(float(lock_timeout_s))
                or float(lock_timeout_s) <= 0.0
            ):
                raise ValueError(
                    f"lock_timeout_s must be finite > 0, got {lock_timeout_s!r}"
                )
            eff_to = float(lock_timeout_s)
            if not self._acquire_io_lock_bounded(eff_to):
                return [
                    f"Timed out after {eff_to:.2f}s waiting for Model 335 I/O lock during "
                    "close; session close skipped while in-flight I/O is blocked"
                ]
            try:
                return _do_close_locked()
            finally:
                self._io_lock.release()
        with self._io_lock:
            return _do_close_locked()

    def __enter__(self) -> Model335Backend:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _wait_serial_post_gap_locked(self) -> None:
        if self._is_serial_transport and self._next_serial_tx_monotonic > 0.0:
            rem = self._next_serial_tx_monotonic - time.monotonic()
            if rem > 0.0:
                time.sleep(rem)

    def _query_timed(
        self,
        command: str,
        *,
        transport: VisaTransport | None = None,
        pre_query_check: Callable[[], None] | None = None,
    ) -> tuple[str, float, int, float, int, str]:
        """Execute a paced query and return wire start/end timestamps after pacing."""
        with self._io_lock:
            if transport is None:
                if not self.session.is_open:
                    raise DeviceNotConnectedError(
                        f"Model 335 session for {self.resource!r} is not open"
                    )
                eff_transport = self.session.transport
            else:
                eff_transport = transport
            self._wait_serial_post_gap_locked()
            deadline_s = float(self.timeouts.command_s)
            if not math.isfinite(deadline_s) or deadline_s <= 0.0:
                raise ValueError(f"Deadline must be finite > 0 s, got {self.timeouts.command_s!r}")
            eff_transport.timeout_ms = deadline_s * 1000.0
            if pre_query_check is not None:
                pre_query_check()
            start_utc = datetime.now(timezone.utc).isoformat()
            start_mono = time.monotonic()
            start_perf_ns = time.perf_counter_ns()
            try:
                reply = eff_transport.query(command).strip()
                done_mono = time.monotonic()
                done_perf_ns = time.perf_counter_ns()
            finally:
                if self._is_serial_transport:
                    self._next_serial_tx_monotonic = time.monotonic() + self._serial_min_gap_s
            return (reply, start_mono, start_perf_ns, done_mono, done_perf_ns, start_utc)

    def _query(
        self,
        command: str,
        *,
        transport: VisaTransport | None = None,
        pre_query_check: Callable[[], None] | None = None,
    ) -> str:
        return self._query_timed(
            command, transport=transport, pre_query_check=pre_query_check
        )[0]

    def _write(
        self,
        command: str,
        *,
        transport: VisaTransport | None = None,
        pre_write_check: Callable[[], None] | None = None,
    ) -> None:
        with self._io_lock:
            if transport is None:
                if not self.session.is_open:
                    raise DeviceNotConnectedError(
                        f"Model 335 session for {self.resource!r} is not open"
                    )
                eff_transport = self.session.transport
            else:
                eff_transport = transport
            self._wait_serial_post_gap_locked()
            deadline_s = float(self.timeouts.command_s)
            if not math.isfinite(deadline_s) or deadline_s <= 0.0:
                raise ValueError(f"Deadline must be finite > 0 s, got {self.timeouts.command_s!r}")
            eff_transport.timeout_ms = deadline_s * 1000.0
            if pre_write_check is not None:
                pre_write_check()
            try:
                eff_transport.write(command)
            finally:
                if self._is_serial_transport:
                    self._next_serial_tx_monotonic = time.monotonic() + self._serial_min_gap_s

    def clear_latched_heater_fault(self, loop: int | None = None) -> None:
        """Explicitly acknowledge/clear software-latched HTRST? fault state after inspection."""
        self._assert_run_lease_owner("clear_latched_heater_fault")
        with self._io_lock:
            if loop is None:
                self._latched_heater_status[1] = mc.HeaterStatus.NO_ERROR
                self._latched_heater_status[2] = mc.HeaterStatus.NO_ERROR
            else:
                self._latched_heater_status[mc.require_loop(loop)] = mc.HeaterStatus.NO_ERROR

    def query_heater_status(self, loop: int) -> mc.HeaterStatus:
        """Query clear-on-read ``HTRST?`` for ``loop`` and latch any nonzero fault in software."""
        self._assert_run_lease_owner("query_heater_status")
        lp = mc.require_loop(loop)
        with self._io_lock:
            h_st = mc.parse_heater_status(self._query(mc.cmd_query_heater_status(lp)))
            if h_st != mc.HeaterStatus.NO_ERROR:
                self._latched_heater_status[lp] = h_st
            eff_st = self._latched_heater_status[lp]
            if self._inventory is not None and lp in self._inventory.loops:
                updated_loops = dict(self._inventory.loops)
                updated_loops[lp] = replace(updated_loops[lp], heater_status=eff_st)
                self._inventory = replace(self._inventory, loops=updated_loops)
            return eff_st

    def discover_inventory(
        self, *, query_heater_status: bool = False
    ) -> Model335Inventory:
        """Discover Model 335 identity, sensor units, loop mapping, and TLIMIT.

        By default ``query_heater_status=False`` so read-only probes never consume the
        hardware clear-on-read ``HTRST?`` fault indicator. Active runs pass
        ``query_heater_status=True`` to inspect and latch any active heater fault.
        """
        self._assert_run_lease_owner("discover_inventory")
        with self._io_lock:
            if not self.session.is_open:
                raise DeviceNotConnectedError(
                    f"Model 335 session for {self.resource!r} is not open"
                )
            observed_gen = self.session.session_generation
            pinned = self.session.transport
            with self._verified_cache_lock:
                self._inventory_session_gen = None
                self._inventory_epoch += 1
            raw_idn = self._query(mc.cmd_idn(), transport=pinned)
            manufacturer, model, serial, firmware = mc.parse_idn(raw_idn)
            if "335" not in model.upper():
                raise ProtocolError(
                    f"Connected instrument *IDN? {raw_idn!r} ({manufacturer} {model}) "
                    "does not identify as Lake Shore Model 335"
                )

            inputs: dict[str, InputConfiguration] = {}
            for ch in ("A", "B"):
                stype, autorange, rng_code, comp, units = mc.parse_intype(
                    self._query(mc.cmd_query_intype(ch), transport=pinned)
                )
                tlimit_k = mc.parse_tlimit(self._query(mc.cmd_query_tlimit(ch), transport=pinned))
                alarm_high, alarm_low = mc.parse_alarm_status(
                    self._query(mc.cmd_query_alarm_status(ch), transport=pinned)
                )
                inputs[ch] = InputConfiguration(
                    channel=ch,  # type: ignore[arg-type]
                    sensor_type=stype,
                    autorange=autorange,
                    range_code=rng_code,
                    compensation=comp,
                    units=units,
                    tlimit_k=tlimit_k,
                    alarm_high=alarm_high,
                    alarm_low=alarm_low,
                )

            self._sync_verified_heater_session_locked()
            loops: dict[int, LoopConfiguration] = {}
            for lp in (1, 2):
                mode, ctrl_in, powerup = mc.parse_outmode(
                    self._query(mc.cmd_query_outmode(lp), transport=pinned)
                )
                if mode in (
                    mc.OutputControlMode.MONITOR_OUT,
                    mc.OutputControlMode.WARMUP_SUPPLY,
                ):
                    self._invalidate_loop_evidence_locked(lp, expected_gen=observed_gen)
                setp = mc.parse_float_reading(
                    self._query(mc.cmd_query_setpoint(lp), transport=pinned), label=f"SETP? {lp}"
                )
                ramp_en, ramp_rate = mc.parse_ramp(
                    self._query(mc.cmd_query_ramp(lp), transport=pinned)
                )
                h_rng = mc.parse_heater_range(
                    self._query(mc.cmd_query_range(lp), transport=pinned)
                )
                htr_type, _h_res, _h_max_c, _h_user_c, _h_disp = mc.parse_heater_setup(
                    self._query(mc.cmd_query_heater_setup(lp), transport=pinned)
                )
                if htr_type != mc.HeaterOutputType.CURRENT:
                    self._invalidate_loop_evidence_locked(lp, expected_gen=observed_gen)
                eff_st: mc.HeaterStatus | None
                if query_heater_status:
                    h_st = mc.parse_heater_status(
                        self._query(mc.cmd_query_heater_status(lp), transport=pinned)
                    )
                    if h_st != mc.HeaterStatus.NO_ERROR:
                        self._latched_heater_status[lp] = h_st
                    eff_st = self._latched_heater_status[lp]
                elif self._latched_heater_status[lp] != mc.HeaterStatus.NO_ERROR:
                    eff_st = self._latched_heater_status[lp]
                else:
                    eff_st = None
                loops[lp] = LoopConfiguration(
                    loop=lp,
                    mode=mode,
                    control_input=ctrl_in,
                    powerup_enable=powerup,
                    setpoint=setp,
                    ramp_enabled=ramp_en,
                    ramp_rate_k_per_min=ramp_rate,
                    heater_range=h_rng,
                    heater_status=eff_st,
                    heater_type=htr_type,
                )

            inv = Model335Inventory(
                model=model,
                serial=serial,
                firmware=firmware,
                raw_idn=raw_idn,
                inputs=inputs,
                loops=loops,
            )
            if not self.session.is_open or self.session.session_generation != observed_gen:
                raise DeviceNotConnectedError(
                    f"Model 335 session for {self.resource!r} closed or changed generation "
                    "during discover_inventory"
                )
            with self._verified_cache_lock:
                self._inventory = inv
                self._inventory_session_gen = observed_gen
                self._inventory_epoch += 1
            return inv

    def validate_control_mapping(
        self,
        loop: int,
        expected_channel: str,
        *,
        setpoints_k: Sequence[float] = (),
        safe_standby_setpoint_k: float | None = None,
        min_temp_k: float = 2.0,
        max_temp_k: float = 400.0,
        require_closed_loop: bool = True,
        require_heater_output: bool = True,
        check_channel_mapping: bool = True,
    ) -> None:
        """Fail closed on mismatched units, sensor/output type, mode, alarm, or TLIMIT."""
        self._assert_run_lease_owner("validate_control_mapping")
        lp = mc.require_loop(loop)
        ch = mc.normalize_channel(expected_channel)
        with self._io_lock:
            if not self.session.is_open:
                raise DeviceNotConnectedError(
                    f"Model 335 session for {self.resource!r} is not open"
                )
            cur_gen = self.session.session_generation
            with self._verified_cache_lock:
                cached_inv = self._inventory
                cached_gen = self._inventory_session_gen
                cached_inv_epoch = self._inventory_epoch
                cached_epoch = self._heater_evidence_epoch
            if cached_inv is not None and cached_gen == cur_gen:
                inv = cached_inv
                observed_gen = cached_gen
                observed_inv_epoch = cached_inv_epoch
                observed_epoch = cached_epoch
            else:
                inv = self.discover_inventory(query_heater_status=True)
                with self._verified_cache_lock:
                    observed_gen = self._inventory_session_gen
                    observed_inv_epoch = self._inventory_epoch
                    observed_epoch = self._heater_evidence_epoch
        loop_cfg = inv.loops[lp]
        in_cfg = inv.inputs[ch]

        if check_channel_mapping:
            expected_ctrl_in = mc.ControlInputChannel.A if ch == "A" else mc.ControlInputChannel.B
            if loop_cfg.control_input != expected_ctrl_in:
                raise ThermalConfigurationError(
                    f"Model 335 loop {lp} is mapped to control input "
                    f"{loop_cfg.control_input.name}, expected sensor {ch}"
                )
        if require_closed_loop and loop_cfg.mode != mc.OutputControlMode.CLOSED_LOOP_PID:
            if loop_cfg.mode == mc.OutputControlMode.ZONE:
                raise ThermalConfigurationError(
                    f"Model 335 loop {lp} is in ZONE mode, which is unsupported because "
                    "zone tables override PID, heater range, and ramp rate per setpoint band; "
                    "switch loop to CLOSED_LOOP_PID."
                )
            raise ThermalConfigurationError(
                f"Model 335 loop {lp} is in mode {loop_cfg.mode.name}; "
                "expected CLOSED_LOOP_PID for controlled temperature sweeps or setpoint restore"
            )
        if require_heater_output:
            if loop_cfg.mode in (
                mc.OutputControlMode.MONITOR_OUT,
                mc.OutputControlMode.WARMUP_SUPPLY,
            ):
                self._invalidate_loop_evidence_if_current(
                    lp,
                    observed_gen=observed_gen,
                    observed_inv_epoch=observed_inv_epoch,
                    observed_epoch=observed_epoch,
                )
                raise ThermalConfigurationError(
                    f"Model 335 loop {lp} is in mode {loop_cfg.mode.name}; "
                    "analog/monitor outputs stay active independently of RANGE 0 and cannot "
                    "be used as a controllable heater output."
                )
            if loop_cfg.heater_type != mc.HeaterOutputType.CURRENT:
                self._invalidate_loop_evidence_if_current(
                    lp,
                    observed_gen=observed_gen,
                    observed_inv_epoch=observed_inv_epoch,
                    observed_epoch=observed_epoch,
                )
                raise ThermalConfigurationError(
                    f"Model 335 loop {lp} hardware output type is {loop_cfg.heater_type.name}; "
                    "expected CURRENT heater output for safe power control/disable verification."
                )
        if check_channel_mapping:
            if in_cfg.units != mc.InputUnits.KELVIN:
                raise ThermalConfigurationError(
                    f"Model 335 input {ch} preferred/setpoint units are {in_cfg.units.name}; "
                    "must be KELVIN (1) before sending Kelvin SETP commands"
                )
            if in_cfg.alarm_active:
                raise ThermalFaultError(
                    f"Model 335 input {ch} reports active temperature alarm "
                    f"(high={int(in_cfg.alarm_high)}, low={int(in_cfg.alarm_low)})"
                )
        if loop_cfg.heater_status is None:
            self.query_heater_status(lp)
        if self._latched_heater_status[lp] != mc.HeaterStatus.NO_ERROR:
            raise ThermalFaultError(
                f"Model 335 loop {lp} reports latched heater fault: "
                f"{self._latched_heater_status[lp].name}"
            )
        if not (
            math.isfinite(min_temp_k)
            and math.isfinite(max_temp_k)
            and 0 < min_temp_k < max_temp_k
        ):
            raise ThermalConfigurationError(
                f"Invalid temperature bounds [{min_temp_k}, {max_temp_k}] K"
            )

        def _validate_target(val: float, label: str) -> None:
            if isinstance(val, bool):
                raise ThermalConfigurationError(f"{label} must be finite > 0, got {val!r}")
            fv = float(val)
            if not math.isfinite(fv) or not (min_temp_k <= fv <= max_temp_k):
                raise ThermalConfigurationError(
                    f"{label} {fv} K outside allowed bounds [{min_temp_k}, {max_temp_k}] K"
                )
            if in_cfg.tlimit_k > 0.0 and fv >= in_cfg.tlimit_k:
                raise ThermalConfigurationError(
                    f"{label} {fv} K meets/exceeds Model 335 hardware TLIMIT "
                    f"{in_cfg.tlimit_k} K on sensor {ch}"
                )

        for sp in setpoints_k:
            _validate_target(sp, "Setpoint")
        if safe_standby_setpoint_k is not None:
            _validate_target(safe_standby_setpoint_k, "safe_standby_setpoint_k")
        with self._io_lock:
            cur_open = self.session.is_open
            cur_gen = self.session.session_generation if cur_open else None
            if not cur_open or observed_gen is None or cur_gen != observed_gen:
                raise DeviceNotConnectedError(
                    f"Model 335 session for {self.resource!r} closed or changed generation "
                    f"during validate_control_mapping "
                    f"(inspected={observed_gen}, current={cur_gen})"
                )
            with self._verified_cache_lock:
                if (
                    self._heater_evidence_epoch != observed_epoch
                    or self._inventory_epoch != observed_inv_epoch
                    or self._inventory_session_gen != observed_gen
                ):
                    raise ThermalFaultError(
                        "Model 335 control configuration evidence was invalidated during "
                        "validate_control_mapping; refusing to commit stale validation"
                    )
                if check_channel_mapping:
                    self._verified_bounds[lp] = (float(min_temp_k), float(max_temp_k))
                    self._verified_control_channel[lp] = ch
                if require_heater_output:
                    if self._verified_heater_session_gen != observed_gen:
                        self._verified_heater_loops.clear()
                        self._verified_heater_session_gen = observed_gen
                    self._verified_heater_loops.add(lp)

    def _control_channel_for_loop(self, loop: int) -> str | None:
        if self._inventory is None:
            return None
        inp = self._inventory.loops[loop].control_input
        if inp == mc.ControlInputChannel.A:
            return "A"
        if inp == mc.ControlInputChannel.B:
            return "B"
        return None

    def _revalidate_live_control_config_locked(
        self,
        lp: int,
        target_k: float,
        *,
        expected_channel: str | None = None,
        target_label: str = "Setpoint",
        transport: VisaTransport | None = None,
        expected_gen: int | None = None,
        pre_query_check: Callable[[], None] | None = None,
    ) -> tuple[str | None, str | None, str | None]:
        """Re-query live OUTMODE/HTRSET/INTYPE/TLIMIT under ``_io_lock`` before writes."""
        if (
            isinstance(target_k, bool)
            or not isinstance(target_k, (int, float))
            or not math.isfinite(float(target_k))
            or float(target_k) <= 0.0
        ):
            return (
                None,
                "rejected_temperature_limit",
                f"{target_label} must be finite > 0, got {target_k!r}",
            )
        val_k = float(target_k)
        with self._verified_cache_lock:
            verified_ch = self._verified_control_channel.get(lp)
            loop_bounds = self._verified_bounds.get(lp)
        req_ch = (
            mc.normalize_channel(expected_channel)
            if expected_channel is not None
            else verified_ch
        )
        mode, ctrl_in, powerup = mc.parse_outmode(
            self._query(
                mc.cmd_query_outmode(lp),
                transport=transport,
                pre_query_check=pre_query_check,
            )
        )
        if mode != mc.OutputControlMode.CLOSED_LOOP_PID:
            if mode in (
                mc.OutputControlMode.MONITOR_OUT,
                mc.OutputControlMode.WARMUP_SUPPLY,
            ):
                self._invalidate_loop_evidence_locked(lp, expected_gen=expected_gen)
            return (
                None,
                "rejected_output_mode",
                (
                    f"Model 335 loop {lp} is in mode {mode.name}; cannot confirm "
                    "safe setpoint control unless in CLOSED_LOOP_PID."
                ),
            )
        if ctrl_in == mc.ControlInputChannel.NONE:
            return (
                None,
                "rejected_unmapped_loop",
                f"Model 335 loop {lp} has no mapped control input sensor.",
            )
        htr_type, _hr, _mc, _muc, _cp = mc.parse_heater_setup(
            self._query(
                mc.cmd_query_heater_setup(lp),
                transport=transport,
                pre_query_check=pre_query_check,
            )
        )
        if htr_type != mc.HeaterOutputType.CURRENT:
            self._invalidate_loop_evidence_locked(lp, expected_gen=expected_gen)
            return (
                None,
                "rejected_output_type",
                (
                    f"Model 335 loop {lp} output type is {htr_type.name}; expected "
                    "CURRENT heater output for safe setpoint control."
                ),
            )
        live_ch = "A" if ctrl_in == mc.ControlInputChannel.A else "B"
        if req_ch is not None and live_ch != req_ch:
            return (
                None,
                "rejected_remapped_control_input",
                (
                    f"Model 335 loop {lp} control input changed to {live_ch}, "
                    f"expected {req_ch}; refusing {target_label.lower()} SETP write."
                ),
            )
        stype, autorange, rng_code, comp, live_units = mc.parse_intype(
            self._query(
                mc.cmd_query_intype(live_ch),
                transport=transport,
                pre_query_check=pre_query_check,
            )
        )
        live_tlimit_k = mc.parse_tlimit(
            self._query(
                mc.cmd_query_tlimit(live_ch),
                transport=transport,
                pre_query_check=pre_query_check,
            )
        )
        with self._verified_cache_lock:
            if self._inventory is not None:
                updated_inputs = dict(self._inventory.inputs)
                if live_ch in updated_inputs:
                    updated_inputs[live_ch] = replace(
                        updated_inputs[live_ch],
                        sensor_type=stype,
                        autorange=autorange,
                        range_code=rng_code,
                        compensation=comp,
                        units=live_units,
                        tlimit_k=live_tlimit_k,
                    )
                updated_loops = dict(self._inventory.loops)
                if lp in updated_loops:
                    updated_loops[lp] = replace(
                        updated_loops[lp],
                        mode=mode,
                        control_input=ctrl_in,
                        powerup_enable=powerup,
                        heater_type=htr_type,
                    )
                self._inventory = replace(
                    self._inventory, inputs=updated_inputs, loops=updated_loops
                )
                self._inventory_epoch += 1
        if live_units != mc.InputUnits.KELVIN:
            return (
                None,
                "rejected_input_units",
                (
                    f"Refusing Kelvin {target_label.lower()} SETP to loop {lp}: live input "
                    f"{live_ch} units are {live_units.name}, expected KELVIN."
                ),
            )
        if loop_bounds is not None:
            lo, hi = loop_bounds
            if not (lo <= val_k <= hi):
                return (
                    None,
                    "rejected_temperature_limit",
                    f"{target_label} {val_k} K outside verified bounds [{lo}, {hi}] K "
                    f"for loop {lp}.",
                )
        if live_tlimit_k > 0.0 and val_k >= live_tlimit_k:
            return (
                None,
                "rejected_temperature_limit",
                (
                    f"{target_label} {val_k} K meets/exceeds live hardware "
                    f"TLIMIT {live_tlimit_k} K on sensor {live_ch}."
                ),
            )
        return (live_ch, None, None)

    def _verify_live_sensor_and_heater_health_locked(
        self,
        lp: int,
        live_ch: str,
        *,
        action_desc: str,
        transport: VisaTransport | None = None,
        pre_query_check: Callable[[], None] | None = None,
    ) -> None:
        """Check live ALARMST?, KRDG?/RDGST?, and latched/live HTRST? under ``_io_lock``."""
        alarm_high, alarm_low = mc.parse_alarm_status(
            self._query(
                mc.cmd_query_alarm_status(live_ch),
                transport=transport,
                pre_query_check=pre_query_check,
            )
        )
        if alarm_high or alarm_low:
            raise ThermalFaultError(
                f"Model 335 input {live_ch} reports active temperature alarm "
                f"(high={int(alarm_high)}, low={int(alarm_low)}) {action_desc}"
            )
        raw_k = self._query(
            mc.cmd_kelvin_reading(live_ch),
            transport=transport,
            pre_query_check=pre_query_check,
        )
        raw_st = self._query(
            mc.cmd_reading_status(live_ch),
            transport=transport,
            pre_query_check=pre_query_check,
        )
        code, flags, st_ok = mc.parse_reading_status(raw_st)
        temp_val = mc.parse_float_reading(raw_k, label=f"KRDG? {live_ch}")
        if not (st_ok and math.isfinite(temp_val) and temp_val > 0.0):
            flag_names = [f.name for f in flags if f.name]
            flag_desc = (
                ", ".join(flag_names)
                if flag_names
                else (
                    f"unknown RDGST bits 0x{code:02X}"
                    if not st_ok
                    else f"non-positive/non-finite reading {temp_val!r}"
                )
            )
            raise ThermalFaultError(
                f"Model 335 input {live_ch} sensor reading is invalid "
                f"(KRDG?={temp_val!r}, RDGST?={code}: {flag_desc}) {action_desc}"
            )
        if self._latched_heater_status[lp] != mc.HeaterStatus.NO_ERROR:
            raise ThermalFaultError(
                f"Model 335 loop {lp} reports latched heater fault: "
                f"{self._latched_heater_status[lp].name} {action_desc}"
            )
        h_st = mc.parse_heater_status(
            self._query(
                mc.cmd_query_heater_status(lp),
                transport=transport,
                pre_query_check=pre_query_check,
            )
        )
        if h_st != mc.HeaterStatus.NO_ERROR:
            self._latched_heater_status[lp] = h_st
            with self._verified_cache_lock:
                if self._inventory is not None and lp in self._inventory.loops:
                    updated_loops = dict(self._inventory.loops)
                    updated_loops[lp] = replace(updated_loops[lp], heater_status=h_st)
                    self._inventory = replace(self._inventory, loops=updated_loops)
            raise ThermalFaultError(
                f"Model 335 loop {lp} reports active heater fault: {h_st.name} {action_desc}"
            )

    def set_setpoint(
        self,
        loop: int,
        temp_k: float,
        *,
        expected_channel: str | None = None,
        pre_write_check: Callable[[], None] | None = None,
    ) -> None:
        """Command a validated Kelvin setpoint on `loop` after live config revalidation."""
        self._assert_run_lease_owner("set_setpoint")
        lp = mc.require_loop(loop)
        with self._io_lock:
            observed_gen = self.session.session_generation if self.session.is_open else None
            pinned = self.session.transport
            live_ch, reject_action, reject_err = self._revalidate_live_control_config_locked(
                lp,
                temp_k,
                expected_channel=expected_channel,
                target_label="Setpoint",
                transport=pinned,
                expected_gen=observed_gen,
                pre_query_check=pre_write_check,
            )
            if reject_action is not None or live_ch is None:
                raise ThermalConfigurationError(
                    reject_err or "Model 335 live control configuration rejected SETP write"
                )
            val_k = float(temp_k)
            self._verify_live_sensor_and_heater_health_locked(
                lp,
                live_ch,
                action_desc=f"before writing setpoint {val_k:g} K",
                transport=pinned,
                pre_query_check=pre_write_check,
            )
            self._write(
                mc.cmd_set_setpoint(lp, val_k),
                transport=pinned,
                pre_write_check=pre_write_check,
            )
            actual_sp = mc.parse_float_reading(
                self._query(mc.cmd_query_setpoint(lp), transport=pinned), label=f"SETP? {lp}"
            )
            if not math.isclose(actual_sp, val_k, rel_tol=1e-4, abs_tol=1e-3):
                raise ThermalFaultError(
                    f"Model 335 loop {lp} setpoint write was not confirmed: "
                    f"requested {val_k:g} K, read back {actual_sp:g} K"
                )

    def configure_ramp(
        self,
        loop: int,
        enabled: bool,
        rate_k_per_min: float,
        *,
        pre_write_check: Callable[[], None] | None = None,
    ) -> None:
        self._assert_run_lease_owner("configure_ramp")
        lp = mc.require_loop(loop)
        with self._io_lock:
            pinned = self.session.transport
            self._write(
                mc.cmd_set_ramp(lp, enabled, rate_k_per_min),
                transport=pinned,
                pre_write_check=pre_write_check,
            )
            actual_en, actual_rate = mc.parse_ramp(
                self._query(mc.cmd_query_ramp(lp), transport=pinned)
            )
            if enabled:
                # Model 335 RAMP resolution is 0.1 K/min; rate 0 disables ramping (step jump).
                rate_ok = (
                    actual_rate >= 0.1 - 1e-6
                    and abs(actual_rate - rate_k_per_min) <= 0.05 + 1e-6
                )
            else:
                rate_ok = True
            if actual_en != enabled or not rate_ok:
                raise ThermalFaultError(
                    f"Model 335 loop {lp} ramp write was not confirmed: "
                    f"requested ({int(enabled)}, {rate_k_per_min:g}), "
                    f"read back ({int(actual_en)}, {actual_rate:g})"
                )

    def set_heater_range(
        self,
        loop: int,
        heater_range: int,
        *,
        expected_channel: str | None = None,
        expected_setpoint_k: float | None = None,
        pre_write_check: Callable[[], None] | None = None,
    ) -> None:
        self._assert_run_lease_owner("set_heater_range")
        lp = mc.require_loop(loop)
        cmd = mc.cmd_set_range(lp, heater_range)
        with self._io_lock:
            observed_gen = self.session.session_generation if self.session.is_open else None
            pinned = self.session.transport
            if heater_range > 0:
                live_sp = mc.parse_float_reading(
                    self._query(
                        mc.cmd_query_setpoint(lp),
                        transport=pinned,
                        pre_query_check=pre_write_check,
                    ),
                    label=f"SETP? {lp}",
                )
                if expected_setpoint_k is not None:
                    if (
                        isinstance(expected_setpoint_k, bool)
                        or not isinstance(expected_setpoint_k, (int, float))
                        or not math.isfinite(float(expected_setpoint_k))
                        or float(expected_setpoint_k) <= 0.0
                    ):
                        raise ThermalConfigurationError(
                            f"expected_setpoint_k must be finite > 0, got {expected_setpoint_k!r}"
                        )
                    exp_k = float(expected_setpoint_k)
                    if not math.isclose(live_sp, exp_k, rel_tol=1e-4, abs_tol=1e-3):
                        raise ThermalConfigurationError(
                            f"Model 335 loop {lp} live setpoint {live_sp:g} K does not match "
                            f"expected {exp_k:g} K before enabling heater range {heater_range}"
                        )
                live_ch, reject_action, reject_err = self._revalidate_live_control_config_locked(
                    lp,
                    live_sp,
                    expected_channel=expected_channel,
                    target_label="Active setpoint",
                    transport=pinned,
                    expected_gen=observed_gen,
                    pre_query_check=pre_write_check,
                )
                if reject_action is not None or live_ch is None:
                    raise ThermalConfigurationError(
                        reject_err
                        or "Model 335 live control configuration rejected nonzero RANGE write"
                    )
                self._verify_live_sensor_and_heater_health_locked(
                    lp,
                    live_ch,
                    action_desc=f"before enabling heater range {heater_range}",
                    transport=pinned,
                    pre_query_check=pre_write_check,
                )
            self._write(cmd, transport=pinned, pre_write_check=pre_write_check)
            actual_rng = mc.parse_heater_range(
                self._query(mc.cmd_query_range(lp), transport=pinned)
            )
            if actual_rng != heater_range:
                raise ThermalFaultError(
                    f"Model 335 loop {lp} heater range write was not confirmed: "
                    f"requested {heater_range}, read back {actual_rng}"
                )

    def verify_live_control_mapping(
        self,
        loop: int,
        expected_channel: str,
        *,
        require_closed_loop: bool = True,
    ) -> tuple[mc.OutputControlMode, str | None]:
        """Re-query live OUTMODE? on a pinned transport and fail on remap or wrong mode."""
        self._assert_run_lease_owner("verify_live_control_mapping")
        lp = mc.require_loop(loop)
        exp_ch = mc.normalize_channel(expected_channel)
        with self._io_lock:
            if not self.session.is_open:
                raise DeviceNotConnectedError(
                    f"Model 335 session for {self.resource!r} is not open"
                )
            observed_gen = self.session.session_generation
            pinned = self.session.transport
            mode, ctrl_in, _pu = mc.parse_outmode(
                self._query(mc.cmd_query_outmode(lp), transport=pinned)
            )
            if mode in (
                mc.OutputControlMode.MONITOR_OUT,
                mc.OutputControlMode.WARMUP_SUPPLY,
            ):
                self._invalidate_loop_evidence_locked(lp, expected_gen=observed_gen)
        if ctrl_in == mc.ControlInputChannel.A:
            live_ch: str | None = "A"
        elif ctrl_in == mc.ControlInputChannel.B:
            live_ch = "B"
        else:
            live_ch = None
        if live_ch != exp_ch:
            raise ThermalFaultError(
                f"Model 335 loop {lp} control input changed to {live_ch or 'NONE'}, "
                f"expected {exp_ch}"
            )
        if require_closed_loop and mode != mc.OutputControlMode.CLOSED_LOOP_PID:
            raise ThermalFaultError(
                f"Model 335 loop {lp} control mode changed to {mode.name}, "
                "expected CLOSED_LOOP_PID"
            )
        return (mode, live_ch)

    def poll_once(
        self,
        *,
        monitor_channels: Sequence[str] = ("A", "B"),
        control_loop: int = 1,
        sensor_labels: dict[str, str] | None = None,
    ) -> ThermalSnapshot:
        """Perform one serialized read cycle returning an immutable timestamped snapshot."""
        self._assert_run_lease_owner("poll_once")
        lp = mc.require_loop(control_loop)
        labels = sensor_labels or {}
        with self._io_lock:
            if not self.session.is_open:
                raise DeviceNotConnectedError(
                    f"Model 335 session for {self.resource!r} is not open"
                )
            observed_gen = self.session.session_generation
            pinned = self.session.transport
            self._sequence_id += 1
            seq = self._sequence_id
            self._wait_serial_post_gap_locked()
            poll_start_s = time.monotonic()
            poll_start_perf_ns = time.perf_counter_ns()
            self._last_poll_started_monotonic_s = poll_start_s
            self._last_poll_started_perf_ns = poll_start_perf_ns
            self._last_poll_observed_alarms = {}
            self._last_poll_observed_alarm_intervals = {}
            self._last_poll_observed_readings = {}
            self._last_poll_observed_control_mapping = None
            readings: dict[str, ThermalReading] = {}

            first_parse_err: ProtocolError | None = None
            for raw_ch in monitor_channels:
                ch = mc.normalize_channel(raw_ch)
                (
                    raw_k,
                    mono_s,
                    mono_perf_ns,
                    krdg_done_s,
                    krdg_done_perf_ns,
                    utc_s,
                ) = self._query_timed(mc.cmd_kelvin_reading(ch), transport=pinned)
                (
                    raw_st,
                    st_start_s,
                    st_start_perf_ns,
                    st_done_s,
                    st_done_perf_ns,
                    _st_utc,
                ) = self._query_timed(mc.cmd_reading_status(ch), transport=pinned)
                code: int | None = None
                flags = mc.ThermalReadingStatusFlag.NONE
                st_ok = False
                temp_val: float | None = None
                provisional_reading: ThermalReading | None = None
                try:
                    code, flags, st_ok = mc.parse_reading_status(raw_st)
                except ProtocolError as exc:
                    if first_parse_err is None:
                        first_parse_err = exc
                try:
                    temp_val = mc.parse_float_reading(raw_k, label=f"KRDG? {ch}")
                except ProtocolError as exc:
                    if first_parse_err is None:
                        first_parse_err = exc
                if code is not None:
                    valid = (
                        st_ok
                        and temp_val is not None
                        and math.isfinite(temp_val)
                        and temp_val > 0.0
                    )
                    # Persist completed RDGST? (and KRDG? when parsed) before ALARMST?
                    # so an alarm query failure or malformed KRDG? never drops
                    # definite excursion or valid status evidence.
                    provisional_reading = ThermalReading(
                        channel=ch,
                        sensor_label=labels.get(ch, f"cryostat_sensor_{ch}"),
                        temperature_k=temp_val if valid else math.nan,
                        raw_status_code=code,
                        status_flags=flags,
                        is_valid=valid,
                        units="K",
                        timestamp_utc=utc_s,
                        monotonic_s=mono_s,
                        sequence_id=seq,
                        alarm_high=False,
                        alarm_low=False,
                        alarm_known=False,
                        completed_monotonic_s=krdg_done_s,
                        started_perf_ns=mono_perf_ns,
                        completed_perf_ns=krdg_done_perf_ns,
                        status_started_monotonic_s=st_start_s,
                        status_completed_monotonic_s=st_done_s,
                        status_started_perf_ns=st_start_perf_ns,
                        status_completed_perf_ns=st_done_perf_ns,
                    )
                    self._last_poll_observed_readings[ch] = provisional_reading
                (
                    raw_al,
                    al_start_s,
                    al_start_perf_ns,
                    al_done_s,
                    al_done_perf_ns,
                    _al_utc,
                ) = self._query_timed(mc.cmd_query_alarm_status(ch), transport=pinned)
                alarm_high: bool | None = None
                alarm_low: bool | None = None
                try:
                    alarm_high, alarm_low = mc.parse_alarm_status(raw_al)
                except ProtocolError as exc:
                    if first_parse_err is None:
                        first_parse_err = exc
                if alarm_high is not None and alarm_low is not None:
                    if alarm_high or alarm_low:
                        self._last_poll_observed_alarms[ch] = (alarm_high, alarm_low)
                        self._last_poll_observed_alarm_intervals[ch] = (
                            al_start_s,
                            al_start_perf_ns,
                            al_done_s,
                            al_done_perf_ns,
                        )
                    if provisional_reading is not None:
                        reading = replace(
                            provisional_reading,
                            alarm_high=alarm_high,
                            alarm_low=alarm_low,
                            alarm_known=True,
                            alarm_started_monotonic_s=al_start_s,
                            alarm_completed_monotonic_s=al_done_s,
                            alarm_started_perf_ns=al_start_perf_ns,
                            alarm_completed_perf_ns=al_done_perf_ns,
                        )
                        self._last_poll_observed_readings[ch] = reading
                        if temp_val is not None:
                            readings[ch] = reading

            ctrl_mode: mc.OutputControlMode | None = None
            ctrl_ch: str | None = None
            raw_outmode = self._query(mc.cmd_query_outmode(lp), transport=pinned)
            try:
                ctrl_mode, ctrl_in, _pu = mc.parse_outmode(raw_outmode)
                if ctrl_mode in (
                    mc.OutputControlMode.MONITOR_OUT,
                    mc.OutputControlMode.WARMUP_SUPPLY,
                ):
                    self._invalidate_loop_evidence_locked(lp, expected_gen=observed_gen)
                if ctrl_in == mc.ControlInputChannel.A:
                    ctrl_ch = "A"
                elif ctrl_in == mc.ControlInputChannel.B:
                    ctrl_ch = "B"
                else:
                    ctrl_ch = None
                self._last_poll_observed_control_mapping = (ctrl_mode, ctrl_ch)
            except ProtocolError as exc:
                if first_parse_err is None:
                    first_parse_err = exc

            raw_setp = self._query(mc.cmd_query_setpoint(lp), transport=pinned)
            setp_val: float | None = None
            try:
                setp_val = mc.parse_float_reading(raw_setp, label=f"SETP? {lp}")
            except ProtocolError as exc:
                if first_parse_err is None:
                    first_parse_err = exc

            raw_ramp = self._query(mc.cmd_query_ramp(lp), transport=pinned)
            ramp_en: bool | None = None
            ramp_rate: float | None = None
            try:
                ramp_en, ramp_rate = mc.parse_ramp(raw_ramp)
            except ProtocolError as exc:
                if first_parse_err is None:
                    first_parse_err = exc

            raw_ramp_st = self._query(mc.cmd_query_ramp_status(lp), transport=pinned)
            is_ramping: bool | None = None
            try:
                is_ramping = mc.parse_ramp_status(raw_ramp_st)
            except ProtocolError as exc:
                if first_parse_err is None:
                    first_parse_err = exc

            raw_rng = self._query(mc.cmd_query_range(lp), transport=pinned)
            h_rng: int | None = None
            try:
                h_rng = mc.parse_heater_range(raw_rng)
            except ProtocolError as exc:
                if first_parse_err is None:
                    first_parse_err = exc

            (
                raw_htr,
                htr_start_s,
                htr_start_perf_ns,
                htr_done_s,
                htr_done_perf_ns,
                _htr_utc,
            ) = self._query_timed(mc.cmd_query_heater_output(lp), transport=pinned)
            h_pct: float | None = None
            try:
                h_pct = mc.parse_float_reading(raw_htr, label=f"HTR? {lp}")
            except ProtocolError as exc:
                if first_parse_err is None:
                    first_parse_err = exc

            raw_hst = self._query(mc.cmd_query_heater_status(lp), transport=pinned)
            try:
                h_st = mc.parse_heater_status(raw_hst)
                if h_st != mc.HeaterStatus.NO_ERROR:
                    self._latched_heater_status[lp] = h_st
            except ProtocolError as exc:
                if first_parse_err is None:
                    first_parse_err = exc
            eff_h_st = self._latched_heater_status[lp]

            if first_parse_err is not None:
                raise first_parse_err
            assert ctrl_mode is not None
            assert setp_val is not None
            assert ramp_en is not None
            assert ramp_rate is not None
            assert is_ramping is not None
            assert h_rng is not None
            assert h_pct is not None

            with self._verified_cache_lock:
                inv = self._inventory
            setp_units: str | None = None
            if inv is not None and ctrl_ch is not None and ctrl_ch in inv.inputs:
                setp_units = inv.inputs[ctrl_ch].units.name

            observed_alarms = dict(self._last_poll_observed_alarms)
            observed_alarm_intervals = dict(self._last_poll_observed_alarm_intervals)
            self._last_poll_observed_alarms.clear()
            self._last_poll_observed_alarm_intervals.clear()
            self._last_poll_observed_readings.clear()
            self._last_poll_observed_control_mapping = None
            self._last_poll_started_monotonic_s = None
            self._last_poll_started_perf_ns = None

            return ThermalSnapshot(
                captured_utc=datetime.now(timezone.utc).isoformat(),
                captured_monotonic_s=time.monotonic(),
                sequence_id=seq,
                readings=readings,
                control_loop=lp,
                control_channel=ctrl_ch,
                setpoint_value=setp_val,
                setpoint_units=setp_units,
                ramp_enabled=ramp_en,
                ramp_rate_k_per_min=ramp_rate,
                is_ramping=is_ramping,
                heater_range=h_rng,
                heater_output_pct=h_pct,
                heater_status=eff_h_st,
                comm_ok=True,
                last_error=None,
                consecutive_comm_errors=0,
                observed_alarms=observed_alarms,
                observed_alarm_intervals=observed_alarm_intervals,
                control_mode=ctrl_mode,
                observed_control_mapping=(ctrl_mode, ctrl_ch),
                poll_started_monotonic_s=poll_start_s,
                poll_started_perf_ns=poll_start_perf_ns,
                heater_output_started_monotonic_s=htr_start_s,
                heater_output_completed_monotonic_s=htr_done_s,
                heater_output_started_perf_ns=htr_start_perf_ns,
                heater_output_completed_perf_ns=htr_done_perf_ns,
            )

    def apply_abort_policy(
        self,
        policy: str,
        loop: int,
        *,
        safe_standby_setpoint_k: float | None = None,
        expected_channel: str | None = None,
        lock_timeout_s: float | None = None,
    ) -> ThermalShutdownReport:
        """Apply explicit thermal abort policy independently of SMU electrical shutdown."""
        self._assert_run_lease_owner("apply_abort_policy")
        lp = mc.require_loop(loop)
        if lock_timeout_s is not None and (
            isinstance(lock_timeout_s, bool)
            or not isinstance(lock_timeout_s, (int, float))
            or not math.isfinite(float(lock_timeout_s))
            or float(lock_timeout_s) <= 0.0
        ):
            raise ValueError(f"lock_timeout_s must be finite > 0, got {lock_timeout_s!r}")
        eff_lock_timeout_s = (
            max(0.05, float(self.timeouts.command_s))
            if lock_timeout_s is None
            else float(lock_timeout_s)
        )
        errors: list[str] = []
        final_sp: float | None = None
        final_rng: int | None = None
        try:
            if policy == "hold_current":
                action = "left_cryostat_state_unchanged"
                if self.session.is_open:
                    if not self._acquire_io_lock_bounded(eff_lock_timeout_s):
                        errors.append(
                            f"Timed out after {eff_lock_timeout_s:.2f}s waiting for Model 335 "
                            "I/O lock (in-flight poll/command still holding bus); hold_current "
                            "readback unconfirmed"
                        )
                    else:
                        try:
                            pinned = self.session.transport
                            final_sp = mc.parse_float_reading(
                                self._query(mc.cmd_query_setpoint(lp), transport=pinned),
                                label=f"SETP? {lp}",
                            )
                            final_rng = mc.parse_heater_range(
                                self._query(mc.cmd_query_range(lp), transport=pinned)
                            )
                        except Exception as exc:
                            errors.append(f"Readback during hold_current failed: {exc}")
                        finally:
                            self._io_lock.release()
                return ThermalShutdownReport(
                    policy=policy,
                    action_taken=action,
                    confirmed=(len(errors) == 0),
                    final_setpoint_k=final_sp,
                    final_heater_range=final_rng,
                    errors=tuple(errors),
                )
            if policy == "restore_safe_setpoint":
                if safe_standby_setpoint_k is None:
                    raise ThermalConfigurationError(
                        "safe_standby_setpoint_k required for restore_safe_setpoint"
                    )
                if (
                    isinstance(safe_standby_setpoint_k, bool)
                    or not isinstance(safe_standby_setpoint_k, (int, float))
                    or not math.isfinite(float(safe_standby_setpoint_k))
                    or float(safe_standby_setpoint_k) <= 0.0
                ):
                    return ThermalShutdownReport(
                        policy=policy,
                        action_taken="rejected_temperature_limit",
                        confirmed=False,
                        errors=(
                            "safe_standby_setpoint_k must be finite > 0, "
                            f"got {safe_standby_setpoint_k!r}",
                        ),
                    )
                target_k = float(safe_standby_setpoint_k)
                if not self._acquire_io_lock_bounded(eff_lock_timeout_s):
                    return ThermalShutdownReport(
                        policy=policy,
                        action_taken="failed",
                        confirmed=False,
                        errors=(
                            f"Timed out after {eff_lock_timeout_s:.2f}s waiting for Model 335 "
                            "I/O lock (in-flight poll/command still holding bus); standby "
                            "setpoint restore unconfirmed",
                        ),
                    )
                try:
                    observed_gen = (
                        self.session.session_generation if self.session.is_open else None
                    )
                    pinned = self.session.transport
                    live_ch, reject_action, reject_err = (
                        self._revalidate_live_control_config_locked(
                            lp,
                            float(safe_standby_setpoint_k),
                            expected_channel=expected_channel,
                            target_label="Standby setpoint",
                            transport=pinned,
                            expected_gen=observed_gen,
                        )
                    )
                    if reject_action is not None or live_ch is None:
                        return ThermalShutdownReport(
                            policy=policy,
                            action_taken=reject_action or "rejected_control_config",
                            confirmed=False,
                            errors=(
                                reject_err
                                or "Model 335 live control configuration rejected standby SETP",
                            ),
                        )
                    try:
                        self._verify_live_sensor_and_heater_health_locked(
                            lp,
                            live_ch,
                            action_desc=f"before restoring standby setpoint {target_k:g} K",
                            transport=pinned,
                        )
                    except ThermalFaultError as fault_exc:
                        return ThermalShutdownReport(
                            policy=policy,
                            action_taken="rejected_faulted_feedback",
                            confirmed=False,
                            errors=(str(fault_exc),),
                        )
                    self._write(mc.cmd_set_setpoint(lp, target_k), transport=pinned)
                    final_sp = mc.parse_float_reading(
                        self._query(mc.cmd_query_setpoint(lp), transport=pinned),
                        label=f"SETP? {lp}",
                    )
                finally:
                    self._io_lock.release()
                sp_ok = math.isclose(final_sp, target_k, rel_tol=1e-4, abs_tol=1e-3)
                if not sp_ok:
                    errors.append(
                        f"Model 335 loop {lp} standby setpoint read back {final_sp:g} K, "
                        f"expected {target_k:g} K"
                    )
                return ThermalShutdownReport(
                    policy=policy,
                    action_taken=f"restored_setpoint_to_{target_k:g}K",
                    confirmed=sp_ok,
                    final_setpoint_k=final_sp,
                    errors=tuple(errors),
                )
            if policy == "disable_heater":
                outmode_ok = False
                htrset_ok = False
                if not self._acquire_io_lock_bounded(eff_lock_timeout_s):
                    return ThermalShutdownReport(
                        policy=policy,
                        action_taken="failed",
                        confirmed=False,
                        errors=(
                            f"Timed out after {eff_lock_timeout_s:.2f}s waiting for Model 335 "
                            "I/O lock (in-flight poll/command still holding bus); heater state "
                            "unconfirmed",
                        ),
                    )
                try:
                    self._sync_verified_heater_session_locked()
                    observed_gen = (
                        self.session.session_generation if self.session.is_open else None
                    )
                    pinned = self.session.transport
                    try:
                        mode, _ctrl_in, _pu = mc.parse_outmode(
                            self._query(mc.cmd_query_outmode(lp), transport=pinned)
                        )
                        outmode_ok = True
                    except Exception as mode_exc:
                        errors.append(
                            f"Pre-disable validation readback failed (OUTMODE?): {mode_exc}"
                        )
                        mode = None
                    if outmode_ok and mode in (
                        mc.OutputControlMode.MONITOR_OUT,
                        mc.OutputControlMode.WARMUP_SUPPLY,
                    ):
                        self._invalidate_loop_evidence_locked(lp, expected_gen=observed_gen)
                        return ThermalShutdownReport(
                            policy=policy,
                            action_taken="rejected_output_mode",
                            confirmed=False,
                            errors=(
                                f"Model 335 loop {lp} is in mode {mode.name}; RANGE 0 does "
                                "not confirm analog/monitor output is OFF.",
                            ),
                        )

                    try:
                        htr_type, _hr, _mc, _muc, _cp = mc.parse_heater_setup(
                            self._query(mc.cmd_query_heater_setup(lp), transport=pinned)
                        )
                        htrset_ok = True
                    except Exception as htr_val_exc:
                        errors.append(
                            f"Pre-disable validation readback failed (HTRSET?): {htr_val_exc}"
                        )
                        htr_type = None
                    if htrset_ok and htr_type != mc.HeaterOutputType.CURRENT:
                        self._invalidate_loop_evidence_locked(lp, expected_gen=observed_gen)
                        return ThermalShutdownReport(
                            policy=policy,
                            action_taken="rejected_output_type",
                            confirmed=False,
                            errors=(
                                f"Model 335 loop {lp} output type is {htr_type.name}; "
                                "expected CURRENT heater output to confirm disable via "
                                "RANGE 0.",
                            ),
                        )

                    validation_ok = bool(outmode_ok and htrset_ok)
                    with self._verified_cache_lock:
                        loop_verified = lp in self._verified_heater_loops
                    if not validation_ok and not loop_verified:
                        return ThermalShutdownReport(
                            policy=policy,
                            action_taken="failed",
                            confirmed=False,
                            errors=tuple(errors),
                        )

                    try:
                        self._write(mc.cmd_set_range(lp, 0), transport=pinned)
                    except Exception as write_exc:
                        errors.append(f"Failed writing RANGE {lp},0: {write_exc}")
                        return ThermalShutdownReport(
                            policy=policy,
                            action_taken="failed",
                            confirmed=False,
                            errors=tuple(errors),
                        )

                    range_ok = False
                    try:
                        final_rng = mc.parse_heater_range(
                            self._query(mc.cmd_query_range(lp), transport=pinned)
                        )
                        if final_rng == 0:
                            range_ok = True
                        else:
                            errors.append(
                                f"Model 335 loop {lp} RANGE? returned {final_rng}, expected 0"
                            )
                    except Exception as rng_exc:
                        errors.append(f"Failed verifying RANGE? {lp}: {rng_exc}")

                    htr_ok = False
                    try:
                        htr_pct = mc.parse_float_reading(
                            self._query(mc.cmd_query_heater_output(lp), transport=pinned),
                            label=f"HTR? {lp}",
                        )
                        if 0.0 <= htr_pct <= 1e-3:
                            htr_ok = True
                        else:
                            errors.append(
                                f"Model 335 loop {lp} HTR? returned {htr_pct:.3f}%, "
                                "expected within [0.0%, 0.001%]"
                            )
                    except Exception as htr_exc:
                        errors.append(f"Failed verifying HTR? {lp}: {htr_exc}")
                finally:
                    self._io_lock.release()

                confirmed = bool(validation_ok and range_ok and htr_ok and len(errors) == 0)
                return ThermalShutdownReport(
                    policy=policy,
                    action_taken=(
                        "disabled_heater_range_0"
                        if confirmed
                        else "attempted_disable_heater_range_0_unconfirmed"
                    ),
                    confirmed=confirmed,
                    final_heater_range=final_rng,
                    errors=tuple(errors),
                )
            raise ThermalConfigurationError(f"Unsupported abort_thermal_policy: {policy!r}")
        except Exception as exc:
            errors.append(str(exc))
            return ThermalShutdownReport(
                policy=policy,
                action_taken="failed",
                confirmed=False,
                final_setpoint_k=final_sp,
                final_heater_range=final_rng,
                errors=tuple(errors),
            )


class ThermalMonitor:
    """Single-owner background poller publishing immutable cached ThermalSnapshots.

    - ``get_latest_snapshot()`` and ``get_latest_reading()`` strictly read memory under a
      lightweight state lock and NEVER perform VISA transport I/O.
    - All control commands serialize onto the same owning poller thread so polling and
      setpoint/ramp/range writes never interleave on the VISA bus.
    """

    def __init__(
        self,
        backend: Model335Backend,
        *,
        monitor_channels: Sequence[str] = ("A", "B"),
        control_loop: int = 1,
        sensor_labels: dict[str, str] | None = None,
        poll_interval_s: float = 0.5,
        max_history: int = 2048,
        on_snapshot: Callable[[ThermalSnapshot], None] | None = None,
    ) -> None:
        if (
            isinstance(poll_interval_s, bool)
            or not math.isfinite(poll_interval_s)
            or poll_interval_s <= 0.0
        ):
            raise ValueError(f"poll_interval_s must be finite > 0, got {poll_interval_s!r}")
        if isinstance(max_history, bool) or not isinstance(max_history, int) or max_history < 1:
            raise ValueError(f"max_history must be int >= 1, got {max_history!r}")
        self.backend = backend
        self.monitor_channels = tuple(mc.normalize_channel(ch) for ch in monitor_channels)
        self.control_loop = mc.require_loop(control_loop)
        self.sensor_labels = dict(sensor_labels or {})
        self.poll_interval_s = float(poll_interval_s)
        self._on_snapshot = on_snapshot

        self._cond = threading.Condition()
        self._lifecycle_lock = threading.Lock()
        self._active_token: object | None = None
        self._latest: ThermalSnapshot | None = None
        self._history: deque[ThermalSnapshot] = deque(maxlen=max_history)
        self._history_evicted_before_seq = 0
        self._indeterminate_writes: list[str] = []
        self._seq = 0
        self._consecutive_comm_errors = 0
        self._active_stop_event: threading.Event | None = None
        self._deferred_close_generation: int | None = None
        self._cmd_queue: queue.Queue[_QueuedThermalCommand] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._in_flight_poll_started_monotonic_s: float | None = None
        self._in_flight_poll_started_perf_ns: int | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_stopping(self) -> bool:
        with self._lifecycle_lock:
            return bool(
                self._active_stop_event is not None and self._active_stop_event.is_set()
            )

    @property
    def has_indeterminate_writes(self) -> bool:
        with self._cond:
            return bool(self._indeterminate_writes)

    @property
    def indeterminate_writes(self) -> tuple[str, ...]:
        with self._cond:
            return tuple(self._indeterminate_writes)

    def start(self) -> None:
        with self._lifecycle_lock:
            existing = self._thread
            if existing is not None:
                if existing.is_alive():
                    if (
                        self._active_stop_event is not None
                        and self._active_stop_event.is_set()
                    ):
                        raise ResourceBusyError(
                            "Previous Model 335 poller thread is still exiting; "
                            "cannot restart ThermalMonitor until it terminates"
                        )
                    return
                old_tok = self._active_token
                self._thread = None
                self._active_token = None
                self._active_stop_event = None
                self.backend._release_monitor(self, old_tok)
            self.backend._assert_run_lease_owner("ThermalMonitor.start")
            run_tok = object()
            stop_ev = threading.Event()
            cmd_q: queue.Queue[_QueuedThermalCommand] = queue.Queue()
            old_cmd_q = self._cmd_queue
            self.backend._claim_monitor(self, run_tok)
            thread = threading.Thread(
                target=self._run_loop,
                args=(run_tok, stop_ev, cmd_q),
                name="pyvar3-model335-poller",
                daemon=True,
            )
            try:
                self._active_token = run_tok
                self._active_stop_event = stop_ev
                self._cmd_queue = cmd_q
                self._thread = thread
                thread.start()
            except BaseException:
                self._thread = None
                self._active_token = None
                self._active_stop_event = None
                self._cmd_queue = old_cmd_q
                self.backend._release_monitor(self, run_tok)
                raise

    def stop(self, timeout_s: float = 5.0) -> None:
        with self._lifecycle_lock:
            th = self._thread
            tok = self._active_token
            stop_ev = self._active_stop_event
            if stop_ev is not None:
                stop_ev.set()
        with self._cond:
            self._cond.notify_all()
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=timeout_s)
        if th is not None and th.is_alive():
            logger.warning("Model 335 poller thread did not exit within %.2fs", timeout_s)
            return
        with self._lifecycle_lock:
            if tok is not None and self._active_token is tok:
                self._thread = None
                self._active_token = None
                self._active_stop_event = None
                self.backend._release_monitor(self, tok)

    def request_close_on_exit(self, expected_generation: int) -> tuple[bool, list[str]]:
        """Close ``expected_generation`` when the active poller exits (or immediately if dead)."""
        with self._lifecycle_lock:
            th = self._thread
            if th is not None and th.is_alive():
                self._deferred_close_generation = expected_generation
                if self._active_stop_event is not None:
                    self._active_stop_event.set()
                return (False, [])
        errs = self.backend.close(expected_generation=expected_generation)
        return (True, errs)

    def close(self) -> list[str]:
        self.stop()
        return self.backend.close()

    def get_latest_snapshot(self) -> ThermalSnapshot | None:
        """Return latest cached immutable snapshot WITHOUT performing any transport I/O."""
        with self._cond:
            return self._latest

    def get_snapshots_since(
        self, after_sequence_id: int
    ) -> tuple[tuple[ThermalSnapshot, ...], bool]:
        """Return ``(snapshots, overflowed)`` newer than ``after_sequence_id`` without I/O."""
        with self._cond:
            snaps = tuple(s for s in self._history if s.sequence_id > after_sequence_id)
            overflowed = self._history_evicted_before_seq > after_sequence_id
            return snaps, overflowed

    def get_snapshots_since_with_in_flight(
        self, after_sequence_id: int
    ) -> tuple[tuple[ThermalSnapshot, ...], bool, float | None, int | None]:
        """Atomically return ``(snapshots, overflowed, in_flight_mono_s, in_flight_perf_ns)``."""
        with self._cond:
            snaps = tuple(s for s in self._history if s.sequence_id > after_sequence_id)
            overflowed = self._history_evicted_before_seq > after_sequence_id
            return (
                snaps,
                overflowed,
                self._in_flight_poll_started_monotonic_s,
                self._in_flight_poll_started_perf_ns,
            )

    def get_latest_reading(self, channel: str) -> ThermalReading | None:
        """Return latest cached immutable reading for ``channel`` WITHOUT transport I/O."""
        ch = mc.normalize_channel(channel)
        with self._cond:
            snap = self._latest
        if snap is None:
            return None
        return snap.readings.get(ch)

    def wait_for_fresh_snapshot(
        self,
        *,
        after_sequence_id: int = 0,
        timeout_s: float = 5.0,
        wake_event: threading.Event | None = None,
    ) -> ThermalSnapshot | None:
        """Wait reactively until a snapshot newer than ``after_sequence_id`` arrives."""
        deadline = time.monotonic() + timeout_s
        with self._lifecycle_lock:
            stop_ev = self._active_stop_event
        with self._cond:
            while True:
                if self._latest is not None and self._latest.sequence_id > after_sequence_id:
                    return self._latest
                cur_stop = self._active_stop_event
                if (
                    (stop_ev is not None and stop_ev.is_set())
                    or (cur_stop is not None and cur_stop.is_set())
                    or (wake_event is not None and wake_event.is_set())
                ):
                    return None
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return None
                self._cond.wait(timeout=min(rem, 0.05))

    def _run_command(
        self,
        name: str,
        fn: Callable[[], Any],
        *,
        timeout_s: float = 10.0,
        pre_exec_check: Callable[[], None] | None = None,
        is_write: bool = True,
        cancel_token: Any | None = None,
        active_abort_only: bool = False,
    ) -> Any:
        self.backend._assert_run_lease_owner(f"ThermalMonitor.{name}")

        def _check_cancel_token() -> None:
            if cancel_token is None:
                return
            tripped = (
                bool(getattr(cancel_token, "is_active_abort", False))
                if active_abort_only
                else bool(getattr(cancel_token, "is_cancelled", False))
            )
            if tripped:
                mode_obj = getattr(cancel_token, "mode", None)
                mode_str = (
                    str(mode_obj.value)
                    if hasattr(mode_obj, "value")
                    else (str(mode_obj) if mode_obj is not None else "CANCELLED")
                )
                raise MeasurementAbortedError(
                    f"Model 335 command {name!r} cancelled ({mode_str})",
                    mode=mode_str,
                )

        eff_pre_exec: Callable[[], None] | None
        if pre_exec_check is not None or cancel_token is not None:
            def _combined_pre_exec() -> None:
                if pre_exec_check is not None:
                    pre_exec_check()
                _check_cancel_token()

            eff_pre_exec = _combined_pre_exec
        else:
            eff_pre_exec = None

        if eff_pre_exec is not None:
            eff_pre_exec()

        cmd: _QueuedThermalCommand | None = None
        wait_ev: threading.Event | None = None
        unreg_wake: Callable[[], None] | None = None
        if cancel_token is not None and hasattr(cancel_token, "_register_wake_event"):
            wait_ev = threading.Event()
            unreg_wake = cancel_token._register_wake_event(
                wait_ev, active_abort_only=active_abort_only
            )
        try:
            with self._lifecycle_lock:
                th = self._thread
                stop_ev = self._active_stop_event
                tok = self._active_token
                cmd_q = self._cmd_queue
                if th is not None and th.is_alive():
                    if stop_ev is not None and stop_ev.is_set():
                        raise ThermalFaultError(
                            f"Model 335 poller thread is stopping; refusing command {name!r}"
                        )
                    cmd = _QueuedThermalCommand(
                        name,
                        fn,
                        pre_exec_check=eff_pre_exec,
                        generation_token=tok,
                        wake_event=wait_ev,
                    )
                    cmd_q.put(cmd)
            if cmd is None:
                if eff_pre_exec is not None:
                    eff_pre_exec()
                raise ThermalFaultError(
                    f"ThermalMonitor poller is not running; start() is required for "
                    f"bounded/cancellable command {name!r}"
                )
            with self._cond:
                self._cond.notify_all()
            deadline = time.monotonic() + timeout_s
            try:
                while not cmd.done.is_set():
                    if eff_pre_exec is not None:
                        try:
                            eff_pre_exec()
                        except BaseException as guard_exc:
                            with cmd.lock:
                                if cmd.state == "PENDING":
                                    cmd.state = "CANCELLED"
                                    cmd.error = guard_exc
                                    raise
                                if cmd.state == "RUNNING" and not is_write:
                                    cmd.state = "TIMED_OUT_IN_FLIGHT"
                                    cmd.error = guard_exc
                                    raise
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    if wait_ev is not None and not wait_ev.is_set():
                        wait_ev.wait(timeout=min(0.05, rem))
                    else:
                        cmd.done.wait(timeout=min(0.02, rem))
            except BaseException as inter_exc:
                with cmd.lock:
                    if cmd.state == "PENDING":
                        cmd.state = "CANCELLED"
                    elif cmd.state == "RUNNING":
                        cmd.state = "TIMED_OUT_IN_FLIGHT"
                        if is_write:
                            msg = (
                                f"Interrupted ({type(inter_exc).__name__}) waiting for Model 335 "
                                f"control command {name!r} while already in flight; hardware state "
                                "is indeterminate"
                            )
                            with self._cond:
                                self._indeterminate_writes.append(msg)
                raise
        finally:
            if unreg_wake is not None:
                unreg_wake()
        with cmd.lock:
            if cmd.state == "COMPLETED":
                if cmd.error is not None:
                    raise cmd.error
                if not is_write and eff_pre_exec is not None:
                    eff_pre_exec()
                return cmd.result
            if cmd.state == "PENDING":
                cmd.state = "CANCELLED"
                msg = (
                    f"Timed out waiting {timeout_s:.2f}s for Model 335 control command "
                    f"{name!r}; queued write cancelled before execution"
                    if is_write
                    else f"Timed out waiting {timeout_s:.2f}s for Model 335 readback "
                    f"{name!r} before execution"
                )
                exc = ThermalFaultError(msg)
                try:
                    setattr(exc, "command_timed_out", True)
                except Exception:
                    pass
                raise exc
            if cmd.state == "RUNNING":
                cmd.state = "TIMED_OUT_IN_FLIGHT"
                if is_write:
                    msg = (
                        f"Timed out waiting {timeout_s:.2f}s for Model 335 control command "
                        f"{name!r} while already in flight; hardware state is indeterminate"
                    )
                    with self._cond:
                        self._indeterminate_writes.append(msg)
                    exc = ThermalFaultError(msg)
                    try:
                        setattr(exc, "write_indeterminate", True)
                        setattr(exc, "command_timed_out", True)
                    except Exception:
                        pass
                    raise exc
                msg = (
                    f"Timed out waiting {timeout_s:.2f}s for Model 335 readback "
                    f"{name!r} while in flight"
                )
                exc = ThermalFaultError(msg)
                try:
                    setattr(exc, "command_timed_out", True)
                except Exception:
                    pass
                raise exc
            if cmd.error is not None:
                raise cmd.error
            raise ThermalFaultError(
                f"Model 335 control command {name!r} ended in unexpected state {cmd.state!r}"
            )

    def set_setpoint(
        self,
        loop: int,
        temp_k: float,
        *,
        expected_channel: str | None = None,
        timeout_s: float = 10.0,
        pre_exec_check: Callable[[], None] | None = None,
    ) -> None:
        """Command a bounded setpoint write via the running poller (requires ``start()``)."""
        kwargs: dict[str, Any] = {}
        if expected_channel is not None:
            kwargs["expected_channel"] = expected_channel
        if pre_exec_check is not None:
            kwargs["pre_write_check"] = pre_exec_check
        self._run_command(
            f"SETP {loop},{temp_k:g}",
            lambda: self.backend.set_setpoint(loop, temp_k, **kwargs),
            timeout_s=timeout_s,
            pre_exec_check=pre_exec_check,
        )

    def configure_ramp(
        self,
        loop: int,
        enabled: bool,
        rate_k_per_min: float,
        *,
        timeout_s: float = 10.0,
        pre_exec_check: Callable[[], None] | None = None,
    ) -> None:
        """Command a bounded ramp write via the running poller (requires ``start()``)."""
        kwargs: dict[str, Any] = {}
        if pre_exec_check is not None:
            kwargs["pre_write_check"] = pre_exec_check
        self._run_command(
            f"RAMP {loop},{int(enabled)},{rate_k_per_min:g}",
            lambda: self.backend.configure_ramp(loop, enabled, rate_k_per_min, **kwargs),
            timeout_s=timeout_s,
            pre_exec_check=pre_exec_check,
        )

    def set_heater_range(
        self,
        loop: int,
        heater_range: int,
        *,
        expected_channel: str | None = None,
        expected_setpoint_k: float | None = None,
        timeout_s: float = 10.0,
        pre_exec_check: Callable[[], None] | None = None,
    ) -> None:
        """Command a bounded heater-range write via the running poller (requires ``start()``)."""
        kwargs: dict[str, Any] = {}
        if expected_channel is not None:
            kwargs["expected_channel"] = expected_channel
        if expected_setpoint_k is not None:
            kwargs["expected_setpoint_k"] = expected_setpoint_k
        if pre_exec_check is not None:
            kwargs["pre_write_check"] = pre_exec_check
        self._run_command(
            f"RANGE {loop},{heater_range}",
            lambda: self.backend.set_heater_range(loop, heater_range, **kwargs),
            timeout_s=timeout_s,
            pre_exec_check=pre_exec_check,
        )

    def verify_live_control_mapping(
        self,
        loop: int,
        expected_channel: str,
        *,
        require_closed_loop: bool = True,
        timeout_s: float = 10.0,
        pre_exec_check: Callable[[], None] | None = None,
        cancel_token: Any | None = None,
        active_abort_only: bool = False,
    ) -> tuple[mc.OutputControlMode, str | None]:
        """Verify live loop mapping via the running poller.

        Requires a running poller (``start()``) for bounded/cancellable readback;
        raises ``ThermalFaultError`` if stopped, or ``MeasurementAbortedError`` if
        ``cancel_token`` is already tripped.
        """
        return self._run_command(
            f"OUTMODE? {loop}",
            lambda: self.backend.verify_live_control_mapping(
                loop,
                expected_channel,
                require_closed_loop=require_closed_loop,
            ),
            timeout_s=timeout_s,
            pre_exec_check=pre_exec_check,
            is_write=False,
            cancel_token=cancel_token,
            active_abort_only=active_abort_only,
        )

    def apply_abort_policy(
        self,
        policy: str,
        loop: int,
        *,
        safe_standby_setpoint_k: float | None = None,
        expected_channel: str | None = None,
        timeout_s: float = 10.0,
    ) -> ThermalShutdownReport:
        """Apply abort policy via the running poller (requires ``start()``).

        For stopped-monitor safe-off, call ``backend.apply_abort_policy(..., lock_timeout_s=...)``
        directly.
        """
        return self._run_command(
            f"apply_abort_policy({policy})",
            lambda: self.backend.apply_abort_policy(
                policy,
                loop,
                safe_standby_setpoint_k=safe_standby_setpoint_k,
                expected_channel=expected_channel,
            ),
            timeout_s=timeout_s,
        )

    def _drain_commands(
        self,
        *,
        cancel_pending: bool = False,
        stop_event: threading.Event | None = None,
        cmd_queue: queue.Queue[_QueuedThermalCommand] | None = None,
        run_tok: object | None = None,
    ) -> None:
        cmd_q = cmd_queue if cmd_queue is not None else self._cmd_queue
        while True:
            try:
                cmd = cmd_q.get_nowait()
            except queue.Empty:
                return
            with cmd.lock:
                if cmd.state != "PENDING":
                    continue
                if (
                    run_tok is not None
                    and cmd.generation_token is not None
                    and cmd.generation_token is not run_tok
                ):
                    cmd.state = "CANCELLED"
                    cmd.error = ThermalFaultError(
                        f"Model 335 control command {cmd.name!r} belonged to a previous "
                        "poller generation"
                    )
                    cmd.done.set()
                    if cmd.wake_event is not None:
                        cmd.wake_event.set()
                    continue
                if cancel_pending or (stop_event is not None and stop_event.is_set()):
                    cmd.state = "CANCELLED"
                    cmd.error = ThermalFaultError(
                        f"ThermalMonitor stopped before executing queued command {cmd.name!r}"
                    )
                    cmd.done.set()
                    if cmd.wake_event is not None:
                        cmd.wake_event.set()
                    continue
                cmd.state = "RUNNING"
            res: Any = None
            err: BaseException | None = None
            try:
                if cmd.pre_exec_check is not None:
                    cmd.pre_exec_check()
                res = cmd.fn()
            except BaseException as exc:
                err = exc
            with cmd.lock:
                cmd.result = res
                cmd.error = err
                cmd.state = "COMPLETED"
                cmd.done.set()
                if cmd.wake_event is not None:
                    cmd.wake_event.set()

    def _publish_snapshot(self, snap: ThermalSnapshot) -> None:
        with self._cond:
            if self._history.maxlen is not None and len(self._history) == self._history.maxlen:
                self._history_evicted_before_seq = max(
                    self._history_evicted_before_seq,
                    self._history[0].sequence_id,
                )
            self._history.append(snap)
            self._latest = snap
            self._in_flight_poll_started_monotonic_s = None
            self._in_flight_poll_started_perf_ns = None
            self._cond.notify_all()
        cb = self._on_snapshot
        if cb is not None:
            try:
                cb(snap)
            except Exception:
                logger.exception("ThermalMonitor on_snapshot callback failed")

    def _run_loop(
        self,
        run_tok: object | None = None,
        stop_event: threading.Event | None = None,
        cmd_queue: queue.Queue[_QueuedThermalCommand] | None = None,
    ) -> None:
        tid = threading.get_ident()
        stop_ev = stop_event if stop_event is not None else threading.Event()
        cmd_q = cmd_queue if cmd_queue is not None else self._cmd_queue
        self.backend._authorize_monitor_tid(tid)
        try:
            while not stop_ev.is_set():
                cycle_t0 = time.monotonic()
                self._drain_commands(stop_event=stop_ev, cmd_queue=cmd_q, run_tok=run_tok)
                if stop_ev.is_set():
                    break

                poll_start_loop = time.monotonic()
                poll_start_perf_loop = time.perf_counter_ns()
                with self._cond:
                    self._in_flight_poll_started_monotonic_s = poll_start_loop
                    self._in_flight_poll_started_perf_ns = poll_start_perf_loop
                try:
                    snap = self.backend.poll_once(
                        monitor_channels=self.monitor_channels,
                        control_loop=self.control_loop,
                        sensor_labels=self.sensor_labels,
                    )
                    self._consecutive_comm_errors = 0
                    self._seq += 1
                    readings_with_seq = {
                        ch: replace(r, sequence_id=self._seq) for ch, r in snap.readings.items()
                    }
                    self._publish_snapshot(
                        replace(snap, sequence_id=self._seq, readings=readings_with_seq)
                    )
                except Exception as exc:
                    self._consecutive_comm_errors += 1
                    self._seq += 1
                    obs_alarms = self.backend._pop_last_poll_observed_alarms()
                    obs_alarm_intervals = (
                        self.backend._pop_last_poll_observed_alarm_intervals()
                    )
                    obs_readings = self.backend._pop_last_poll_observed_readings()
                    obs_readings_with_seq = {
                        ch: replace(r, sequence_id=self._seq)
                        for ch, r in obs_readings.items()
                    }
                    obs_mapping = self.backend._pop_last_poll_observed_control_mapping()
                    obs_poll_start = self.backend._pop_last_poll_started_monotonic_s()
                    obs_poll_perf = self.backend._pop_last_poll_started_perf_ns()
                    prev_snap = self._latest
                    if obs_mapping is not None:
                        err_ctrl_mode, err_ctrl_ch = obs_mapping
                    else:
                        err_ctrl_ch = prev_snap.control_channel if prev_snap else None
                        err_ctrl_mode = prev_snap.control_mode if prev_snap else None
                    err_snap = ThermalSnapshot(
                        captured_utc=datetime.now(timezone.utc).isoformat(),
                        captured_monotonic_s=time.monotonic(),
                        sequence_id=self._seq,
                        readings=obs_readings_with_seq,
                        control_loop=self.control_loop,
                        control_channel=err_ctrl_ch,
                        setpoint_value=prev_snap.setpoint_value if prev_snap else None,
                        setpoint_units=prev_snap.setpoint_units if prev_snap else None,
                        ramp_enabled=prev_snap.ramp_enabled if prev_snap else None,
                        ramp_rate_k_per_min=prev_snap.ramp_rate_k_per_min if prev_snap else None,
                        is_ramping=prev_snap.is_ramping if prev_snap else None,
                        heater_range=prev_snap.heater_range if prev_snap else None,
                        heater_output_pct=None,
                        heater_status=self.backend._latched_heater_status[self.control_loop],
                        comm_ok=False,
                        last_error=str(exc),
                        consecutive_comm_errors=self._consecutive_comm_errors,
                        observed_alarms=obs_alarms,
                        observed_alarm_intervals=obs_alarm_intervals,
                        control_mode=err_ctrl_mode,
                        observed_control_mapping=obs_mapping,
                        poll_started_monotonic_s=(
                            obs_poll_start if obs_poll_start is not None else poll_start_loop
                        ),
                        poll_started_perf_ns=(
                            obs_poll_perf if obs_poll_perf is not None else poll_start_perf_loop
                        ),
                    )
                    self._publish_snapshot(err_snap)
                finally:
                    with self._cond:
                        self._in_flight_poll_started_monotonic_s = None
                        self._in_flight_poll_started_perf_ns = None

                deadline = cycle_t0 + self.poll_interval_s
                while not stop_ev.is_set():
                    self._drain_commands(stop_event=stop_ev, cmd_queue=cmd_q, run_tok=run_tok)
                    if stop_ev.is_set():
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    stop_ev.wait(timeout=min(rem, 0.02))

            self._drain_commands(
                cancel_pending=True, stop_event=stop_ev, cmd_queue=cmd_q, run_tok=run_tok
            )
        finally:
            self._drain_commands(
                cancel_pending=True, stop_event=stop_ev, cmd_queue=cmd_q, run_tok=run_tok
            )
            deferred_gen: int | None = None
            with self._lifecycle_lock:
                if self._active_token is run_tok:
                    deferred_gen = self._deferred_close_generation
                    self._deferred_close_generation = None
                    self._thread = None
                    self._active_token = None
                    self._active_stop_event = None
            if deferred_gen is not None:
                try:
                    c_errs = self.backend.close(expected_generation=deferred_gen)
                    if c_errs:
                        logger.warning(
                            "Deferred Model 335 close (gen=%s) reported errors: %s",
                            deferred_gen,
                            "; ".join(c_errs),
                        )
                except Exception:
                    logger.exception(
                        "Deferred Model 335 close (gen=%s) failed on poller exit",
                        deferred_gen,
                    )
            self.backend._revoke_monitor_tid(tid)
            self.backend._release_monitor(self, run_tok)
