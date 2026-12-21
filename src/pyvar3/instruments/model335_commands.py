"""Pure SCPI command encoders and fail-closed parsers for Lake Shore Model 335 (#9).

Grounded in the Lake Shore Model 335 Temperature Controller User's Manual (Section 6:
Remote Operation / Interface Commands).
"""

from __future__ import annotations

import math
import re
from enum import IntEnum, IntFlag
from typing import Literal

from pyvar3.exceptions import ProtocolError

ThermalChannel = Literal["A", "B"]

VALID_THERMAL_CHANNELS: frozenset[str] = frozenset({"A", "B"})
VALID_CONTROL_LOOPS: frozenset[int] = frozenset({1, 2})
VALID_HEATER_RANGES: frozenset[int] = frozenset({0, 1, 2, 3})


class ThermalReadingStatusFlag(IntFlag):
    """Bit-weighted `RDGST? <input>` status register flags for Lake Shore Model 335."""

    NONE = 0
    INVALID_READING = 1
    TEMP_UNDERRANGE = 16
    TEMP_OVERRANGE = 32
    UNITS_ZERO = 64
    UNITS_OVER = 128


_KNOWN_RDGST_MASK = int(
    ThermalReadingStatusFlag.INVALID_READING
    | ThermalReadingStatusFlag.TEMP_UNDERRANGE
    | ThermalReadingStatusFlag.TEMP_OVERRANGE
    | ThermalReadingStatusFlag.UNITS_ZERO
    | ThermalReadingStatusFlag.UNITS_OVER
)


class HeaterStatus(IntEnum):
    """`HTRST? <output>` heater error codes (note: query clears indicator on hardware)."""

    NO_ERROR = 0
    OPEN_LOAD = 1
    SHORT = 2


class HeaterOutputType(IntEnum):
    """`HTRSET? <output>` hardware output type (`0=current`, `1=voltage`)."""

    CURRENT = 0
    VOLTAGE = 1


class OutputControlMode(IntEnum):
    """`OUTMODE <output>,<mode>,<input>,<powerup>` mode codes."""

    OFF = 0
    CLOSED_LOOP_PID = 1
    ZONE = 2
    OPEN_LOOP = 3
    MONITOR_OUT = 4
    WARMUP_SUPPLY = 5


class ControlInputChannel(IntEnum):
    """`OUTMODE` control sensor input assignment."""

    NONE = 0
    A = 1
    B = 2


class InputUnits(IntEnum):
    """`INTYPE` preferred display / setpoint units (`1=K, 2=C, 3=Sensor`)."""

    KELVIN = 1
    CELSIUS = 2
    SENSOR = 3


def normalize_channel(channel: str) -> ThermalChannel:
    if not isinstance(channel, str):
        raise ValueError(f"Model 335 input channel must be 'A' or 'B', got {channel!r}")
    ch = channel.strip().upper()
    if ch not in VALID_THERMAL_CHANNELS:
        raise ValueError(f"Model 335 input channel must be 'A' or 'B', got {channel!r}")
    return ch  # type: ignore[return-value]


def require_loop(loop: int) -> int:
    if isinstance(loop, bool) or not isinstance(loop, int) or loop not in VALID_CONTROL_LOOPS:
        raise ValueError(f"Model 335 control loop must be 1 or 2, got {loop!r}")
    return loop


def _require_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fv


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------


def cmd_idn() -> str:
    return "*IDN?"


def cmd_kelvin_reading(channel: str) -> str:
    return f"KRDG? {normalize_channel(channel)}"


def cmd_celsius_reading(channel: str) -> str:
    return f"CRDG? {normalize_channel(channel)}"


def cmd_sensor_reading(channel: str) -> str:
    return f"SRDG? {normalize_channel(channel)}"


def cmd_reading_status(channel: str) -> str:
    return f"RDGST? {normalize_channel(channel)}"


def cmd_query_setpoint(loop: int) -> str:
    return f"SETP? {require_loop(loop)}"


def cmd_set_setpoint(loop: int, value_k: float) -> str:
    lp = require_loop(loop)
    val = _require_finite(value_k, "setpoint")
    if val <= 0.0:
        raise ValueError(f"Model 335 Kelvin setpoint must be > 0, got {val}")
    return f"SETP {lp},{val:.6g}"


def cmd_query_outmode(loop: int) -> str:
    return f"OUTMODE? {require_loop(loop)}"


def cmd_set_outmode(
    loop: int,
    mode: OutputControlMode | int,
    input_channel: ControlInputChannel | int,
    powerup_enable: bool = False,
) -> str:
    lp = require_loop(loop)
    m = OutputControlMode(mode)
    inp = ControlInputChannel(input_channel)
    pu = 1 if powerup_enable else 0
    return f"OUTMODE {lp},{int(m)},{int(inp)},{pu}"


def cmd_query_intype(channel: str) -> str:
    return f"INTYPE? {normalize_channel(channel)}"


def cmd_query_ramp(loop: int) -> str:
    return f"RAMP? {require_loop(loop)}"


def cmd_set_ramp(loop: int, enabled: bool, rate_k_per_min: float) -> str:
    lp = require_loop(loop)
    if not isinstance(enabled, bool):
        raise ValueError(f"RAMP enabled must be a bool, got {enabled!r}")
    rate = _require_finite(rate_k_per_min, "rate_k_per_min")
    if enabled:
        if not (0.1 <= rate <= 100.0):
            raise ValueError(
                f"Model 335 RAMP rate must be 0.1..100.0 K/min when enabled, got {rate}"
            )
    elif rate < 0.0 or rate > 100.0:
        raise ValueError(f"Model 335 RAMP rate must be 0..100.0 K/min, got {rate}")
    return f"RAMP {lp},{1 if enabled else 0},{rate:.3f}"


def cmd_query_ramp_status(loop: int) -> str:
    return f"RAMPST? {require_loop(loop)}"


def cmd_query_range(loop: int) -> str:
    return f"RANGE? {require_loop(loop)}"


def cmd_set_range(loop: int, heater_range: int) -> str:
    lp = require_loop(loop)
    if (
        isinstance(heater_range, bool)
        or not isinstance(heater_range, int)
        or heater_range not in VALID_HEATER_RANGES
    ):
        raise ValueError(f"Model 335 heater range must be 0..3, got {heater_range!r}")
    return f"RANGE {lp},{heater_range}"


def cmd_query_heater_output(loop: int) -> str:
    return f"HTR? {require_loop(loop)}"


def cmd_query_heater_status(loop: int) -> str:
    return f"HTRST? {require_loop(loop)}"


def cmd_query_alarm_status(channel: str) -> str:
    return f"ALARMST? {normalize_channel(channel)}"


def cmd_query_heater_setup(loop: int) -> str:
    return f"HTRSET? {require_loop(loop)}"


def cmd_query_tlimit(channel: str) -> str:
    return f"TLIMIT? {normalize_channel(channel)}"


def cmd_query_pid(loop: int) -> str:
    return f"PID? {require_loop(loop)}"


# ---------------------------------------------------------------------------
# Fail-closed parsers
# ---------------------------------------------------------------------------


def _require_nonempty(raw: str, label: str) -> str:
    if not isinstance(raw, str):
        raise ProtocolError(f"Expected string for {label}, got {type(raw).__name__}")
    text = raw.strip()
    if not text:
        raise ProtocolError(f"Empty Model 335 {label} response: {raw!r}")
    return text


def _parse_int_token(token: str, label: str) -> int:
    t = token.strip()
    if not re.fullmatch(r"\d+", t):
        raise ProtocolError(f"Malformed integer in Model 335 {label}: {token!r}")
    return int(t)


def parse_idn(raw: str) -> tuple[str, str, str, str]:
    text = _require_nonempty(raw, "*IDN?")
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4 or not parts[0] or not parts[1]:
        raise ProtocolError(
            f"Malformed Model 335 *IDN? response (expected 4 comma fields): {raw!r}"
        )
    return parts[0], parts[1], parts[2], parts[3]


def parse_float_reading(raw: str, *, label: str = "reading") -> float:
    text = _require_nonempty(raw, label)
    try:
        val = float(text)
    except ValueError as exc:
        raise ProtocolError(f"Malformed float in Model 335 {label}: {raw!r}") from exc
    if not math.isfinite(val):
        raise ProtocolError(f"Non-finite Model 335 {label}: {raw!r}")
    return val


def parse_reading_status(raw: str) -> tuple[int, ThermalReadingStatusFlag, bool]:
    """Parse `RDGST?` response -> `(raw_code, flags, is_valid)`.

    Fail closed: ANY nonzero status code (including reserved/undocumented bits) is invalid.
    """
    text = _require_nonempty(raw, "RDGST?")
    code = _parse_int_token(text, "RDGST?")
    if code > 255:
        raise ProtocolError(f"Out-of-range Model 335 RDGST? byte value: {raw!r}")
    flags = ThermalReadingStatusFlag(code & _KNOWN_RDGST_MASK)
    return code, flags, (code == 0)


def parse_outmode(raw: str) -> tuple[OutputControlMode, ControlInputChannel, bool]:
    text = _require_nonempty(raw, "OUTMODE?")
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ProtocolError(f"Expected 3 fields in Model 335 OUTMODE?, got {raw!r}")
    mode_code = _parse_int_token(parts[0], "OUTMODE?.mode")
    inp_code = _parse_int_token(parts[1], "OUTMODE?.input")
    pu_code = _parse_int_token(parts[2], "OUTMODE?.powerup")
    if pu_code not in (0, 1):
        raise ProtocolError(f"Invalid OUTMODE? powerup bit in {raw!r}")
    try:
        mode = OutputControlMode(mode_code)
        inp = ControlInputChannel(inp_code)
    except ValueError as exc:
        raise ProtocolError(f"Invalid OUTMODE? enum code in {raw!r}: {exc}") from exc
    return mode, inp, (pu_code == 1)


def parse_intype(raw: str) -> tuple[int, bool, int, bool, InputUnits]:
    text = _require_nonempty(raw, "INTYPE?")
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 5:
        raise ProtocolError(f"Expected 5 fields in Model 335 INTYPE?, got {raw!r}")
    sensor_type = _parse_int_token(parts[0], "INTYPE?.sensor_type")
    autorange_i = _parse_int_token(parts[1], "INTYPE?.autorange")
    range_code = _parse_int_token(parts[2], "INTYPE?.range")
    comp_i = _parse_int_token(parts[3], "INTYPE?.compensation")
    units_i = _parse_int_token(parts[4], "INTYPE?.units")
    if autorange_i not in (0, 1) or comp_i not in (0, 1):
        raise ProtocolError(f"Invalid INTYPE? boolean flag in {raw!r}")
    try:
        units = InputUnits(units_i)
    except ValueError as exc:
        raise ProtocolError(f"Invalid INTYPE? units code in {raw!r}: {exc}") from exc
    return sensor_type, (autorange_i == 1), range_code, (comp_i == 1), units


def parse_ramp(raw: str) -> tuple[bool, float]:
    text = _require_nonempty(raw, "RAMP?")
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        raise ProtocolError(f"Expected 2 fields in Model 335 RAMP?, got {raw!r}")
    st = _parse_int_token(parts[0], "RAMP?.status")
    if st not in (0, 1):
        raise ProtocolError(f"Invalid RAMP? status bit in {raw!r}")
    rate = parse_float_reading(parts[1], label="RAMP?.rate")
    if rate < 0.0:
        raise ProtocolError(f"Negative RAMP? rate in {raw!r}")
    return (st == 1), rate


def parse_ramp_status(raw: str) -> bool:
    text = _require_nonempty(raw, "RAMPST?")
    st = _parse_int_token(text, "RAMPST?")
    if st not in (0, 1):
        raise ProtocolError(f"Invalid RAMPST? value in {raw!r}")
    return st == 1


def parse_heater_range(raw: str) -> int:
    text = _require_nonempty(raw, "RANGE?")
    rng = _parse_int_token(text, "RANGE?")
    if rng not in VALID_HEATER_RANGES:
        raise ProtocolError(f"Invalid Model 335 RANGE? value: {raw!r}")
    return rng


def parse_heater_status(raw: str) -> HeaterStatus:
    text = _require_nonempty(raw, "HTRST?")
    code = _parse_int_token(text, "HTRST?")
    try:
        return HeaterStatus(code)
    except ValueError as exc:
        raise ProtocolError(f"Invalid Model 335 HTRST? code: {raw!r}") from exc


def parse_alarm_status(raw: str) -> tuple[bool, bool]:
    """Parse read-only `ALARMST? <input>` response -> `(high_alarm, low_alarm)`."""
    text = _require_nonempty(raw, "ALARMST?")
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        raise ProtocolError(f"Expected 2 fields in Model 335 ALARMST?, got {raw!r}")
    high_i = _parse_int_token(parts[0], "ALARMST?.high")
    low_i = _parse_int_token(parts[1], "ALARMST?.low")
    if high_i not in (0, 1) or low_i not in (0, 1):
        raise ProtocolError(f"Invalid Model 335 ALARMST? flag in {raw!r}")
    return (high_i == 1), (low_i == 1)


def parse_heater_setup(raw: str) -> tuple[HeaterOutputType, int, int, float, int]:
    """Parse `HTRSET? <output>` -> `(type, resistance, max_current, max_user_current, disp)`."""
    text = _require_nonempty(raw, "HTRSET?")
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 5:
        raise ProtocolError(f"Expected 5 fields in Model 335 HTRSET?, got {raw!r}")
    htr_type_i = _parse_int_token(parts[0], "HTRSET?.type")
    try:
        htr_type = HeaterOutputType(htr_type_i)
    except ValueError as exc:
        raise ProtocolError(f"Invalid Model 335 HTRSET? output type: {raw!r}") from exc
    htr_res = _parse_int_token(parts[1], "HTRSET?.resistance")
    max_curr = _parse_int_token(parts[2], "HTRSET?.max_current")
    max_user_curr = parse_float_reading(parts[3], label="HTRSET?.max_user_current")
    if max_user_curr < 0.0:
        raise ProtocolError(f"Negative Model 335 HTRSET? max_user_current: {raw!r}")
    curr_or_pwr = _parse_int_token(parts[4], "HTRSET?.current_or_power")
    return htr_type, htr_res, max_curr, max_user_curr, curr_or_pwr


def parse_tlimit(raw: str) -> float:
    val = parse_float_reading(raw, label="TLIMIT?")
    if val < 0.0:
        raise ProtocolError(f"Negative Model 335 TLIMIT? value: {raw!r}")
    return val


def parse_pid(raw: str) -> tuple[float, float, float]:
    text = _require_nonempty(raw, "PID?")
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ProtocolError(f"Expected 3 fields in Model 335 PID?, got {raw!r}")
    p = parse_float_reading(parts[0], label="PID?.P")
    i = parse_float_reading(parts[1], label="PID?.I")
    d = parse_float_reading(parts[2], label="PID?.D")
    return p, i, d
