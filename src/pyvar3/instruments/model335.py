"""Single-owner Lake Shore Model 335 backend and cached ThermalMonitor (#9)."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from pyvar3.exceptions import (
    DeviceNotConnectedError,
    ProtocolError,
    ThermalConfigurationError,
    ThermalFaultError,
)
from pyvar3.instruments import model335_commands as mc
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
    heater_status: mc.HeaterStatus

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
            "heater_status_code": int(self.heater_status),
            "heater_status": self.heater_status.name,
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "sensor_label": self.sensor_label,
            "temperature_k": None if not math.isfinite(self.temperature_k) else self.temperature_k,
            "raw_status_code": self.raw_status_code,
            "status_code": f"{self.raw_status_code:03d}",
            "status_flags": int(self.status_flags),
            "is_valid": self.is_valid,
            "units": self.units,
            "timestamp_utc": self.timestamp_utc,
            "monotonic_s": self.monotonic_s,
            "sequence_id": self.sequence_id,
        }


@dataclass(frozen=True)
class ThermalSnapshot:
    """Immutable snapshot cached by ThermalMonitor; reads never touch VISA I/O."""

    captured_utc: str
    captured_monotonic_s: float
    sequence_id: int
    readings: dict[str, ThermalReading]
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "captured_utc": self.captured_utc,
            "captured_monotonic_s": self.captured_monotonic_s,
            "sequence_id": self.sequence_id,
            "readings": {ch: r.to_dict() for ch, r in sorted(self.readings.items())},
            "control_loop": self.control_loop,
            "control_channel": self.control_channel,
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
    ) -> None:
        self.resource = resource
        self.timeouts = timeouts or TimeoutPolicy()
        self.session = VisaSessionOwner(
            resource,
            timeouts=self.timeouts,
            transport_factory=transport_factory,
            resource_manager=resource_manager,
            lock_dir=lock_dir,
        )
        self._io_lock = threading.RLock()
        self._inventory: Model335Inventory | None = None
        self._sequence_id = 0
        # HTRST? clears the hardware indicator on read, so latch any observed fault immediately.
        self._latched_heater_status: dict[int, mc.HeaterStatus] = {
            1: mc.HeaterStatus.NO_ERROR,
            2: mc.HeaterStatus.NO_ERROR,
        }
        self._verified_bounds: tuple[float, float] | None = None

    @property
    def inventory(self) -> Model335Inventory | None:
        return self._inventory

    def connect(self) -> None:
        with self._io_lock:
            self.session.open()

    def close(self) -> list[str]:
        with self._io_lock:
            return self.session.close()

    def __enter__(self) -> Model335Backend:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _query(self, command: str) -> str:
        with self._io_lock:
            if not self.session.is_open:
                raise DeviceNotConnectedError(
                    f"Model 335 session for {self.resource!r} is not open"
                )
            self.session.set_deadline_s(self.timeouts.command_s)
            return self.session.transport.query(command).strip()

    def _write(self, command: str) -> None:
        with self._io_lock:
            if not self.session.is_open:
                raise DeviceNotConnectedError(
                    f"Model 335 session for {self.resource!r} is not open"
                )
            self.session.set_deadline_s(self.timeouts.command_s)
            self.session.transport.write(command)

    def clear_latched_heater_fault(self, loop: int | None = None) -> None:
        """Explicitly acknowledge/clear software-latched HTRST? fault state after inspection."""
        with self._io_lock:
            if loop is None:
                self._latched_heater_status[1] = mc.HeaterStatus.NO_ERROR
                self._latched_heater_status[2] = mc.HeaterStatus.NO_ERROR
            else:
                self._latched_heater_status[mc.require_loop(loop)] = mc.HeaterStatus.NO_ERROR

    def discover_inventory(self) -> Model335Inventory:
        """Strictly read-only identity, sensor unit, loop mapping, TLIMIT, and fault probe."""
        with self._io_lock:
            raw_idn = self._query(mc.cmd_idn())
            manufacturer, model, serial, firmware = mc.parse_idn(raw_idn)
            if "335" not in model.upper():
                raise ProtocolError(
                    f"Connected instrument *IDN? {raw_idn!r} ({manufacturer} {model}) "
                    "does not identify as Lake Shore Model 335"
                )

            inputs: dict[str, InputConfiguration] = {}
            for ch in ("A", "B"):
                stype, autorange, rng_code, comp, units = mc.parse_intype(
                    self._query(mc.cmd_query_intype(ch))
                )
                tlimit_k = mc.parse_tlimit(self._query(mc.cmd_query_tlimit(ch)))
                inputs[ch] = InputConfiguration(
                    channel=ch,  # type: ignore[arg-type]
                    sensor_type=stype,
                    autorange=autorange,
                    range_code=rng_code,
                    compensation=comp,
                    units=units,
                    tlimit_k=tlimit_k,
                )

            loops: dict[int, LoopConfiguration] = {}
            for lp in (1, 2):
                mode, ctrl_in, powerup = mc.parse_outmode(self._query(mc.cmd_query_outmode(lp)))
                setp = mc.parse_float_reading(
                    self._query(mc.cmd_query_setpoint(lp)), label=f"SETP? {lp}"
                )
                ramp_en, ramp_rate = mc.parse_ramp(self._query(mc.cmd_query_ramp(lp)))
                h_rng = mc.parse_heater_range(self._query(mc.cmd_query_range(lp)))
                h_st = mc.parse_heater_status(self._query(mc.cmd_query_heater_status(lp)))
                if h_st != mc.HeaterStatus.NO_ERROR:
                    self._latched_heater_status[lp] = h_st
                eff_st = self._latched_heater_status[lp]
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
                )

            inv = Model335Inventory(
                model=model,
                serial=serial,
                firmware=firmware,
                raw_idn=raw_idn,
                inputs=inputs,
                loops=loops,
            )
            self._inventory = inv
            return inv

    def validate_control_mapping(
        self,
        loop: int,
        expected_channel: str,
        *,
        setpoints_k: Sequence[float] = (),
        min_temp_k: float = 2.0,
        max_temp_k: float = 400.0,
        require_closed_loop: bool = True,
    ) -> None:
        """Fail closed on mismatched units, wrong sensor mapping, disabled loop, or TLIMIT."""
        lp = mc.require_loop(loop)
        ch = mc.normalize_channel(expected_channel)
        inv = self._inventory or self.discover_inventory()
        loop_cfg = inv.loops[lp]
        in_cfg = inv.inputs[ch]

        expected_ctrl_in = mc.ControlInputChannel.A if ch == "A" else mc.ControlInputChannel.B
        if loop_cfg.control_input != expected_ctrl_in:
            raise ThermalConfigurationError(
                f"Model 335 loop {lp} is mapped to control input {loop_cfg.control_input.name}, "
                f"expected sensor {ch}"
            )
        if require_closed_loop and loop_cfg.mode not in (
            mc.OutputControlMode.CLOSED_LOOP_PID,
            mc.OutputControlMode.ZONE,
        ):
            raise ThermalConfigurationError(
                f"Model 335 loop {lp} is in mode {loop_cfg.mode.name}; "
                "expected CLOSED_LOOP_PID or ZONE for controlled temperature sweeps"
            )
        if in_cfg.units != mc.InputUnits.KELVIN:
            raise ThermalConfigurationError(
                f"Model 335 input {ch} preferred/setpoint units are {in_cfg.units.name}; "
                "must be KELVIN (1) before sending Kelvin SETP commands"
            )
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
        for sp in setpoints_k:
            fv = float(sp)
            if not math.isfinite(fv) or not (min_temp_k <= fv <= max_temp_k):
                raise ThermalConfigurationError(
                    f"Setpoint {fv} K outside allowed bounds [{min_temp_k}, {max_temp_k}] K"
                )
            if in_cfg.tlimit_k > 0.0 and fv >= in_cfg.tlimit_k:
                raise ThermalConfigurationError(
                    f"Setpoint {fv} K meets/exceeds Model 335 hardware TLIMIT "
                    f"{in_cfg.tlimit_k} K on sensor {ch}"
                )
        self._verified_bounds = (float(min_temp_k), float(max_temp_k))

    def _control_channel_for_loop(self, loop: int) -> str | None:
        if self._inventory is None:
            return None
        inp = self._inventory.loops[loop].control_input
        if inp == mc.ControlInputChannel.A:
            return "A"
        if inp == mc.ControlInputChannel.B:
            return "B"
        return None

    def set_setpoint(self, loop: int, temp_k: float) -> None:
        """Command a validated Kelvin setpoint on `loop` after confirming Kelvin units."""
        lp = mc.require_loop(loop)
        inv = self._inventory or self.discover_inventory()
        ch = self._control_channel_for_loop(lp)
        if ch is None:
            raise ThermalConfigurationError(f"Model 335 loop {lp} has no mapped control input")
        in_cfg = inv.inputs[ch]
        if in_cfg.units != mc.InputUnits.KELVIN:
            raise ThermalConfigurationError(
                f"Refusing to send Kelvin SETP to loop {lp}: input {ch} units are "
                f"{in_cfg.units.name}, expected KELVIN"
            )
        if self._verified_bounds is not None:
            lo, hi = self._verified_bounds
            if not (lo <= temp_k <= hi):
                raise ThermalConfigurationError(
                    f"Setpoint {temp_k} K outside verified bounds [{lo}, {hi}] K"
                )
        if in_cfg.tlimit_k > 0.0 and temp_k >= in_cfg.tlimit_k:
            raise ThermalConfigurationError(
                f"Setpoint {temp_k} K meets/exceeds hardware TLIMIT {in_cfg.tlimit_k} K on {ch}"
            )
        with self._io_lock:
            self._write(mc.cmd_set_setpoint(lp, temp_k))

    def configure_ramp(self, loop: int, enabled: bool, rate_k_per_min: float) -> None:
        with self._io_lock:
            self._write(mc.cmd_set_ramp(loop, enabled, rate_k_per_min))

    def set_heater_range(self, loop: int, heater_range: int) -> None:
        with self._io_lock:
            self._write(mc.cmd_set_range(loop, heater_range))

    def poll_once(
        self,
        *,
        monitor_channels: Sequence[str] = ("A", "B"),
        control_loop: int = 1,
        sensor_labels: dict[str, str] | None = None,
    ) -> ThermalSnapshot:
        """Perform one serialized read cycle returning an immutable timestamped snapshot."""
        lp = mc.require_loop(control_loop)
        labels = sensor_labels or {}
        with self._io_lock:
            self._sequence_id += 1
            seq = self._sequence_id
            readings: dict[str, ThermalReading] = {}

            for raw_ch in monitor_channels:
                ch = mc.normalize_channel(raw_ch)
                raw_k = self._query(mc.cmd_kelvin_reading(ch))
                raw_st = self._query(mc.cmd_reading_status(ch))
                mono_s = time.monotonic()
                utc_s = datetime.now(timezone.utc).isoformat()
                code, flags, st_ok = mc.parse_reading_status(raw_st)
                temp_val = mc.parse_float_reading(raw_k, label=f"KRDG? {ch}")
                valid = st_ok and math.isfinite(temp_val) and temp_val > 0.0
                readings[ch] = ThermalReading(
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
                )

            setp_val = mc.parse_float_reading(
                self._query(mc.cmd_query_setpoint(lp)), label=f"SETP? {lp}"
            )
            ramp_en, ramp_rate = mc.parse_ramp(self._query(mc.cmd_query_ramp(lp)))
            is_ramping = mc.parse_ramp_status(self._query(mc.cmd_query_ramp_status(lp)))
            h_rng = mc.parse_heater_range(self._query(mc.cmd_query_range(lp)))
            h_pct = mc.parse_float_reading(
                self._query(mc.cmd_query_heater_output(lp)), label=f"HTR? {lp}"
            )
            h_st = mc.parse_heater_status(self._query(mc.cmd_query_heater_status(lp)))
            if h_st != mc.HeaterStatus.NO_ERROR:
                self._latched_heater_status[lp] = h_st
            eff_h_st = self._latched_heater_status[lp]

            ctrl_ch = self._control_channel_for_loop(lp)
            setp_units: str | None = None
            if self._inventory is not None and ctrl_ch is not None:
                setp_units = self._inventory.inputs[ctrl_ch].units.name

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
            )

    def apply_abort_policy(
        self,
        policy: str,
        loop: int,
        *,
        safe_standby_setpoint_k: float | None = None,
    ) -> ThermalShutdownReport:
        """Apply explicit thermal abort policy independently of SMU electrical shutdown."""
        lp = mc.require_loop(loop)
        errors: list[str] = []
        final_sp: float | None = None
        final_rng: int | None = None
        try:
            if policy == "hold_current":
                action = "left_cryostat_state_unchanged"
                if self.session.is_open:
                    try:
                        final_sp = mc.parse_float_reading(
                            self._query(mc.cmd_query_setpoint(lp)), label=f"SETP? {lp}"
                        )
                        final_rng = mc.parse_heater_range(self._query(mc.cmd_query_range(lp)))
                    except Exception as exc:
                        errors.append(f"Readback during hold_current failed: {exc}")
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
                self.set_setpoint(lp, safe_standby_setpoint_k)
                final_sp = mc.parse_float_reading(
                    self._query(mc.cmd_query_setpoint(lp)), label=f"SETP? {lp}"
                )
                return ThermalShutdownReport(
                    policy=policy,
                    action_taken=f"restored_setpoint_to_{safe_standby_setpoint_k:g}K",
                    confirmed=math.isclose(
                        final_sp, safe_standby_setpoint_k, rel_tol=1e-4, abs_tol=1e-3
                    ),
                    final_setpoint_k=final_sp,
                    errors=(),
                )
            if policy == "disable_heater":
                self.set_heater_range(lp, 0)
                final_rng = mc.parse_heater_range(self._query(mc.cmd_query_range(lp)))
                return ThermalShutdownReport(
                    policy=policy,
                    action_taken="disabled_heater_range_0",
                    confirmed=(final_rng == 0),
                    final_heater_range=final_rng,
                    errors=(),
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
    ) -> None:
        if (
            isinstance(poll_interval_s, bool)
            or not math.isfinite(poll_interval_s)
            or poll_interval_s <= 0.0
        ):
            raise ValueError(f"poll_interval_s must be finite > 0, got {poll_interval_s!r}")
        self.backend = backend
        self.monitor_channels = tuple(mc.normalize_channel(ch) for ch in monitor_channels)
        self.control_loop = mc.require_loop(control_loop)
        self.sensor_labels = dict(sensor_labels or {})
        self.poll_interval_s = float(poll_interval_s)

        self._cond = threading.Condition()
        self._latest: ThermalSnapshot | None = None
        self._seq = 0
        self._consecutive_comm_errors = 0
        self._stop_event = threading.Event()
        self._cmd_queue: queue.Queue[tuple[Callable[[], Any], threading.Event, list[Any]]] = (
            queue.Queue()
        )
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="pyvar3-model335-poller",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout_s)
        if th is not None and th.is_alive():
            logger.warning("Model 335 poller thread did not exit within %.2fs", timeout_s)
        self._thread = None

    def close(self) -> list[str]:
        self.stop()
        return self.backend.close()

    def get_latest_snapshot(self) -> ThermalSnapshot | None:
        """Return latest cached immutable snapshot WITHOUT performing any transport I/O."""
        with self._cond:
            return self._latest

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
        with self._cond:
            while True:
                if self._latest is not None and self._latest.sequence_id > after_sequence_id:
                    return self._latest
                if self._stop_event.is_set() or (wake_event is not None and wake_event.is_set()):
                    return None
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return None
                self._cond.wait(timeout=min(rem, 0.05))

    def _run_command(self, fn: Callable[[], Any], *, timeout_s: float = 10.0) -> Any:
        if not self.is_running:
            return fn()
        done = threading.Event()
        outcome: list[Any] = [None, None]
        self._cmd_queue.put((fn, done, outcome))
        with self._cond:
            self._cond.notify_all()
        if not done.wait(timeout=timeout_s):
            raise ThermalFaultError(
                f"Timed out waiting {timeout_s:.2f}s for Model 335 control command completion"
            )
        if outcome[1] is not None:
            raise outcome[1]
        return outcome[0]

    def set_setpoint(self, loop: int, temp_k: float) -> None:
        self._run_command(lambda: self.backend.set_setpoint(loop, temp_k))

    def configure_ramp(self, loop: int, enabled: bool, rate_k_per_min: float) -> None:
        self._run_command(lambda: self.backend.configure_ramp(loop, enabled, rate_k_per_min))

    def set_heater_range(self, loop: int, heater_range: int) -> None:
        self._run_command(lambda: self.backend.set_heater_range(loop, heater_range))

    def apply_abort_policy(
        self,
        policy: str,
        loop: int,
        *,
        safe_standby_setpoint_k: float | None = None,
    ) -> ThermalShutdownReport:
        return self._run_command(
            lambda: self.backend.apply_abort_policy(
                policy, loop, safe_standby_setpoint_k=safe_standby_setpoint_k
            )
        )

    def _drain_commands(self) -> None:
        while True:
            try:
                fn, done, outcome = self._cmd_queue.get_nowait()
            except queue.Empty:
                return
            try:
                outcome[0] = fn()
            except BaseException as exc:
                outcome[1] = exc
            finally:
                done.set()

    def _publish_snapshot(self, snap: ThermalSnapshot) -> None:
        with self._cond:
            self._latest = snap
            self._cond.notify_all()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            cycle_t0 = time.monotonic()
            self._drain_commands()
            if self._stop_event.is_set():
                break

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
                prev_snap = self._latest
                ctrl_ch = prev_snap.control_channel if prev_snap else None
                err_snap = ThermalSnapshot(
                    captured_utc=datetime.now(timezone.utc).isoformat(),
                    captured_monotonic_s=time.monotonic(),
                    sequence_id=self._seq,
                    readings={},
                    control_loop=self.control_loop,
                    control_channel=ctrl_ch,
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
                )
                self._publish_snapshot(err_snap)

            deadline = cycle_t0 + self.poll_interval_s
            while not self._stop_event.is_set():
                self._drain_commands()
                if self._stop_event.is_set():
                    break
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._stop_event.wait(timeout=min(rem, 0.02))

        self._drain_commands()
