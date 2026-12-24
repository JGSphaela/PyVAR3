"""Stateful Lake Shore Model 335 SCPI emulator with ramp, overshoot, noise, drift & faults."""

from __future__ import annotations

import math
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from pyvar3.exceptions import InstrumentTimeoutError
from pyvar3.instruments import model335_commands as mc


@dataclass
class _LoopState:
    mode: mc.OutputControlMode = mc.OutputControlMode.CLOSED_LOOP_PID
    control_input: mc.ControlInputChannel = mc.ControlInputChannel.A
    powerup_enable: bool = False
    setpoint: float = 300.0
    ramp_enabled: bool = False
    ramp_rate_k_per_min: float = 10.0
    heater_range: int = 3
    heater_status: mc.HeaterStatus = mc.HeaterStatus.NO_ERROR
    heater_type: mc.HeaterOutputType = mc.HeaterOutputType.CURRENT
    heater_resistance: int = 1
    max_current: int = 1
    max_user_current: float = 0.0
    current_or_power: int = 1
    pid: tuple[float, float, float] = (50.0, 20.0, 0.0)


@dataclass
class _InputState:
    sensor_type: int = 1  # Silicon diode
    autorange: bool = False
    range_code: int = 0
    compensation: bool = False
    units: mc.InputUnits = mc.InputUnits.KELVIN
    tlimit_k: float = 350.0
    rdgst: int = 0
    alarm_high: bool = False
    alarm_low: bool = False


class Model335Emulator:
    """Protocol-grounded emulator for Lake Shore Model 335 thermal response & fault injection."""

    def __init__(
        self,
        *,
        initial_temp_k: float = 300.0,
        natural_freq_hz: float = 0.25,
        damping_ratio: float = 0.72,
        noise_sigma_k: float = 0.0,
        time_scale: float = 1.0,
        sensor_offset_b_k: float = 0.5,
        seed: int = 42,
        units_a: mc.InputUnits = mc.InputUnits.KELVIN,
        units_b: mc.InputUnits = mc.InputUnits.KELVIN,
        tlimit_a_k: float = 400.0,
        tlimit_b_k: float = 400.0,
        on_temperature_change: Callable[[float], None] | None = None,
    ) -> None:
        self.raw_idn = "LSCI,MODEL335,3350001/3350002,1.6"
        self.natural_freq_hz = float(natural_freq_hz)
        self.damping_ratio = float(damping_ratio)
        self.noise_sigma_k = float(noise_sigma_k)
        self.time_scale = float(time_scale)
        self.sensor_offset_b_k = float(sensor_offset_b_k)
        self._rng = random.Random(seed)
        self.on_temperature_change = on_temperature_change

        self._lock = threading.RLock()
        self.inputs: dict[str, _InputState] = {
            "A": _InputState(units=units_a, tlimit_k=tlimit_a_k),
            "B": _InputState(units=units_b, tlimit_k=tlimit_b_k),
        }
        self.loops: dict[int, _LoopState] = {
            1: _LoopState(
                mode=mc.OutputControlMode.CLOSED_LOOP_PID,
                control_input=mc.ControlInputChannel.A,
                setpoint=float(initial_temp_k),
            ),
            2: _LoopState(
                mode=mc.OutputControlMode.OFF,
                control_input=mc.ControlInputChannel.NONE,
                setpoint=float(initial_temp_k),
                heater_range=0,
            ),
        }
        self._temp_k = float(initial_temp_k)
        self._vel_k_s = 0.0
        self._eff_target_k = float(initial_temp_k)
        self._last_update_s = time.monotonic()
        self._query_buffer: str | None = None
        self._drift_offset_k = 0.0
        self._active_drift: tuple[float, float, float] | None = None  # (start_s, end_s, delta_k)
        self._ramping_by_loop: dict[int, bool] = {1: False, 2: False}

    def set_drift_offset(self, delta_k: float) -> None:
        """Immediately apply a persistent additive thermal drift offset (in K)."""
        with self._lock:
            self._advance_locked()
            self._drift_offset_k = float(delta_k)

    def schedule_drift(self, start_after_s: float, duration_s: float, delta_k: float) -> None:
        """Schedule a temporary additive drift pulse in real wall-clock seconds."""
        now = time.monotonic()
        with self._lock:
            self._active_drift = (now + start_after_s, now + start_after_s + duration_s, delta_k)

    def set_rdgst(self, channel: str, status_code: int) -> None:
        ch = mc.normalize_channel(channel)
        with self._lock:
            self.inputs[ch].rdgst = int(status_code)

    def set_alarm_status(self, channel: str, *, high: bool = False, low: bool = False) -> None:
        ch = mc.normalize_channel(channel)
        with self._lock:
            self.inputs[ch].alarm_high = bool(high)
            self.inputs[ch].alarm_low = bool(low)

    def set_heater_type(self, loop: int, heater_type: mc.HeaterOutputType) -> None:
        lp = mc.require_loop(loop)
        with self._lock:
            self.loops[lp].heater_type = mc.HeaterOutputType(heater_type)

    def set_heater_status(self, loop: int, status: mc.HeaterStatus) -> None:
        lp = mc.require_loop(loop)
        with self._lock:
            self.loops[lp].heater_status = mc.HeaterStatus(status)

    def set_input_units(self, channel: str, units: mc.InputUnits) -> None:
        ch = mc.normalize_channel(channel)
        with self._lock:
            self.inputs[ch].units = mc.InputUnits(units)

    def set_outmode(
        self,
        loop: int,
        mode: mc.OutputControlMode,
        control_input: mc.ControlInputChannel,
    ) -> None:
        lp = mc.require_loop(loop)
        with self._lock:
            self.loops[lp].mode = mc.OutputControlMode(mode)
            self.loops[lp].control_input = mc.ControlInputChannel(control_input)

    def _advance_locked(self) -> None:
        now = time.monotonic()
        wall_dt = max(0.0, now - self._last_update_s)
        self._last_update_s = now
        if wall_dt <= 0.0:
            return

        def _select_active_loop() -> tuple[int | None, _LoopState | None]:
            for lp_id in (1, 2):
                cand = self.loops[lp_id]
                if (
                    cand.heater_range > 0
                    and cand.mode
                    in (mc.OutputControlMode.CLOSED_LOOP_PID, mc.OutputControlMode.ZONE)
                    and cand.control_input != mc.ControlInputChannel.NONE
                ):
                    return lp_id, cand
            return None, None

        active_lp_id, loop = _select_active_loop()
        dt_sim = wall_dt * self.time_scale
        omega = 2.0 * math.pi * self.natural_freq_hz
        zeta = self.damping_ratio
        max_h = min(0.05, 0.25 / max(omega, 1.0))

        self._ramping_by_loop[1] = False
        self._ramping_by_loop[2] = False
        if loop is not None and active_lp_id is not None:
            prev_eff_target = self._eff_target_k
            target = loop.setpoint
            is_still_ramping = False
            if loop.ramp_enabled and loop.ramp_rate_k_per_min > 0.0:
                max_step = (loop.ramp_rate_k_per_min / 60.0) * dt_sim
                diff = target - prev_eff_target
                if abs(diff) <= max_step:
                    self._eff_target_k = target
                else:
                    self._eff_target_k = prev_eff_target + math.copysign(max_step, diff)
                    is_still_ramping = True
            else:
                self._eff_target_k = target
            self._ramping_by_loop[active_lp_id] = is_still_ramping

            decay_rate = max(0.05, zeta * omega)
            settle_dt = 15.0 / decay_rate
            # Prevent explicit-Euler blow-up on CI stalls where wall_dt spikes at high time_scale:
            # after >=15 damping time constants at a fixed target, the damped stage has settled.
            if not is_still_ramping and dt_sim >= settle_dt:
                self._temp_k = max(1.0, self._eff_target_k)
                self._vel_k_s = 0.0
            else:
                sim_span = min(dt_sim, settle_dt)
                sub_steps = max(1, min(2000, int(math.ceil(sim_span / max_h))))
                h = min(max_h, sim_span / sub_steps)
                for step_i in range(1, sub_steps + 1):
                    frac = step_i / sub_steps
                    cur_target = prev_eff_target + (self._eff_target_k - prev_eff_target) * frac
                    accel = (
                        (omega**2) * (cur_target - self._temp_k)
                        - 2.0 * zeta * omega * self._vel_k_s
                    )
                    self._vel_k_s += accel * h
                    self._temp_k = max(1.0, self._temp_k + self._vel_k_s * h)

        drift = self._drift_offset_k
        if self._active_drift is not None:
            ds, de, ddelta = self._active_drift
            if ds <= now <= de:
                drift += ddelta
            elif now > de:
                self._active_drift = None

        eff_temp = max(1.0, self._temp_k + drift)
        if self.on_temperature_change is not None:
            try:
                self.on_temperature_change(eff_temp)
            except Exception:
                pass

    def _current_temp_locked(self, channel: str) -> float:
        self._advance_locked()
        now = time.monotonic()
        drift = self._drift_offset_k
        if self._active_drift is not None:
            ds, de, ddelta = self._active_drift
            if ds <= now <= de:
                drift += ddelta
        base = self._temp_k + drift
        if channel == "B":
            base += self.sensor_offset_b_k
        noise = self._rng.gauss(0.0, self.noise_sigma_k) if self.noise_sigma_k > 0.0 else 0.0
        return max(1.0, base + noise)

    def handle_clear(self) -> None:
        with self._lock:
            self._query_buffer = None

    def handle_write(self, raw_command: str) -> None:
        cmd = raw_command.strip()
        if not cmd:
            return
        upper = cmd.upper()
        with self._lock:
            self._advance_locked()
            if upper.startswith("SETP "):
                lp_s, val_s = cmd[5:].split(",", 1)
                lp = mc.require_loop(int(lp_s.strip()))
                self.loops[lp].setpoint = float(val_s.strip())
                return
            if upper.startswith("RAMP "):
                lp_s, en_s, rate_s = cmd[5:].split(",", 2)
                lp = mc.require_loop(int(lp_s.strip()))
                self.loops[lp].ramp_enabled = int(en_s.strip()) == 1
                self.loops[lp].ramp_rate_k_per_min = float(rate_s.strip())
                return
            if upper.startswith("RANGE "):
                lp_s, rng_s = cmd[6:].split(",", 1)
                lp = mc.require_loop(int(lp_s.strip()))
                self.loops[lp].heater_range = int(rng_s.strip())
                return
            if upper.startswith("OUTMODE "):
                lp_s, mode_s, in_s, pu_s = cmd[8:].split(",", 3)
                lp = mc.require_loop(int(lp_s.strip()))
                self.loops[lp].mode = mc.OutputControlMode(int(mode_s.strip()))
                self.loops[lp].control_input = mc.ControlInputChannel(int(in_s.strip()))
                self.loops[lp].powerup_enable = int(pu_s.strip()) == 1
                return

    def handle_query(self, raw_command: str) -> str:
        cmd = raw_command.strip()
        upper = cmd.upper()
        with self._lock:
            if upper == "*IDN?":
                return f"{self.raw_idn}\r\n"
            if upper.startswith("KRDG?"):
                ch = mc.normalize_channel(cmd[5:])
                return f"{self._current_temp_locked(ch):+08.3f}\r\n"
            if upper.startswith("CRDG?"):
                ch = mc.normalize_channel(cmd[5:])
                return f"{self._current_temp_locked(ch) - 273.15:+08.3f}\r\n"
            if upper.startswith("SRDG?"):
                ch = mc.normalize_channel(cmd[5:])
                val_k = self._current_temp_locked(ch)
                return f"{max(0.1, 1.0 - 0.002 * val_k):.5f}\r\n"
            if upper.startswith("RDGST?"):
                ch = mc.normalize_channel(cmd[6:])
                return f"{self.inputs[ch].rdgst:03d}\r\n"
            if upper.startswith("ALARMST?"):
                ch = mc.normalize_channel(cmd[8:])
                inp = self.inputs[ch]
                return f"{1 if inp.alarm_high else 0},{1 if inp.alarm_low else 0}\r\n"
            if upper.startswith("INTYPE?"):
                ch = mc.normalize_channel(cmd[7:])
                inp = self.inputs[ch]
                return (
                    f"{inp.sensor_type},{1 if inp.autorange else 0},{inp.range_code},"
                    f"{1 if inp.compensation else 0},{int(inp.units)}\r\n"
                )
            if upper.startswith("TLIMIT?"):
                ch = mc.normalize_channel(cmd[7:])
                return f"{self.inputs[ch].tlimit_k:.2f}\r\n"
            if upper.startswith("OUTMODE?"):
                lp = mc.require_loop(int(cmd[8:].strip()))
                st = self.loops[lp]
                return f"{int(st.mode)},{int(st.control_input)},{1 if st.powerup_enable else 0}\r\n"
            if upper.startswith("SETP?"):
                lp = mc.require_loop(int(cmd[5:].strip()))
                return f"{self.loops[lp].setpoint:+08.3f}\r\n"
            if upper.startswith("RAMP?"):
                lp = mc.require_loop(int(cmd[5:].strip()))
                st = self.loops[lp]
                return f"{1 if st.ramp_enabled else 0},{st.ramp_rate_k_per_min:05.1f}\r\n"
            if upper.startswith("RAMPST?"):
                self._advance_locked()
                lp = mc.require_loop(int(cmd[7:].strip()))
                return f"{1 if self._ramping_by_loop.get(lp, False) else 0}\r\n"
            if upper.startswith("RANGE?"):
                lp = mc.require_loop(int(cmd[6:].strip()))
                return f"{self.loops[lp].heater_range}\r\n"
            if upper.startswith("HTR?"):
                self._advance_locked()
                lp = mc.require_loop(int(cmd[4:].strip()))
                st = self.loops[lp]
                if st.heater_range == 0 or st.mode == mc.OutputControlMode.OFF:
                    pct = 0.0
                else:
                    pct = max(0.0, min(100.0, 25.0 + 4.0 * (st.setpoint - self._temp_k)))
                return f"{pct:05.1f}\r\n"
            if upper.startswith("HTRST?"):
                lp = mc.require_loop(int(cmd[6:].strip()))
                err = self.loops[lp].heater_status
                # Match real Model 335 hardware: HTRST? clears indicator upon query.
                self.loops[lp].heater_status = mc.HeaterStatus.NO_ERROR
                return f"{int(err)}\r\n"
            if upper.startswith("HTRSET?"):
                lp = mc.require_loop(int(cmd[7:].strip()))
                st = self.loops[lp]
                return (
                    f"{int(st.heater_type)},{st.heater_resistance},{st.max_current},"
                    f"{st.max_user_current:.3f},{st.current_or_power}\r\n"
                )
            if upper.startswith("PID?"):
                lp = mc.require_loop(int(cmd[4:].strip()))
                p, i, d = self.loops[lp].pid
                return f"{p:.1f},{i:.1f},{d:.1f}\r\n"
            raise InstrumentTimeoutError(f"Unsupported simulated Model 335 query: {raw_command!r}")

    def handle_read_terminated(self, term: str = "\n") -> str:
        del term
        raise InstrumentTimeoutError("Model 335 emulator has no pending read payload")

    def handle_read_bytes(self, count: int, *, break_on_termchar: bool = False) -> bytes:
        del count, break_on_termchar
        raise InstrumentTimeoutError("Model 335 emulator has no pending byte payload")

    def read_stb(self) -> int:
        return 0
