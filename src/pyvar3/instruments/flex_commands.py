"""Pure FLEX command encoders audited against Keysight E5260-90010 (Ed. 4)."""

from __future__ import annotations

import math
from typing import Sequence

from pyvar3.instruments.capabilities import (
    ADCType,
    InstrumentFamily,
    SweepMode,
    max_sweep_steps_for_family,
)

VALID_ASCII_FORMATS = frozenset({1, 2, 5, 11, 12, 15, 21, 22, 25})
VALID_ALL_FORMATS = VALID_ASCII_FORMATS | frozenset({3, 4})


def _require_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _require_slot(channel: int, name: str = "channel") -> int:
    if isinstance(channel, bool) or not isinstance(channel, int):
        raise TypeError(f"{name} must be int, got {type(channel).__name__}")
    if not (1 <= channel <= 10):
        raise ValueError(f"{name} must be between 1 and 10, got {channel}")
    return channel


def _require_slots(channels: Sequence[int]) -> list[int]:
    if not channels:
        raise ValueError("channels must be non-empty")
    seen: set[int] = set()
    out: list[int] = []
    for ch in channels:
        slot = _require_slot(ch)
        if slot in seen:
            raise ValueError(f"Duplicate channel {slot}")
        seen.add(slot)
        out.append(slot)
    return out


def _fmt_float(value: float) -> str:
    return repr(float(value))


def cmd_reset() -> str:
    return "*RST"


def cmd_idn() -> str:
    return "*IDN?"


def cmd_unt(mode: int = 1) -> str:
    if mode not in (0, 1):
        raise ValueError(f"UNT? mode must be 0 or 1, got {mode}")
    return f"UNT? {mode}"


def cmd_auto_calibration(enable: bool) -> str:
    """Enable/disable 30-min idle auto-calibration (`CM`, p. 4-44). Always set CM 0 for DUT runs."""
    return f"CM {1 if enable else 0}"


def cmd_clear_buffer() -> str:
    return "BC"


def cmd_clear_channel_mapping() -> str:
    """Clear any active FLEX program-to-slot channel mappings (`ACH`, p. 4-20)."""
    return "ACH"


def cmd_assign_channel(actual: int, program: int | None = None) -> str:
    """Map program channel to actual slot (`ACH actual[,program]`, p. 4-20)."""
    act_slot = _require_slot(actual, "actual")
    if program is None:
        return f"ACH {act_slot}"
    prog_slot = _require_slot(program, "program")
    return f"ACH {act_slot},{prog_slot}"


def cmd_output_format(fmt: int, mode: int = 0) -> str:
    """Format command (`FMT`, p. 4-59). Must be sent standalone (never in `;` chains)."""
    if fmt not in VALID_ALL_FORMATS:
        raise ValueError(f"Unsupported FMT format {fmt}")
    if not (0 <= mode <= 8):
        raise ValueError(f"FMT mode must be 0..8, got {mode}")
    return f"FMT {fmt},{mode}"


def cmd_enable_channels(channels: Sequence[int] | None = None) -> str:
    if channels is None:
        return "CN"
    slots = _require_slots(channels)
    return "CN " + ",".join(str(s) for s in slots)


def cmd_disable_channels(channels: Sequence[int] | None = None) -> str:
    if channels is None:
        return "CL"
    slots = _require_slots(channels)
    return "CL " + ",".join(str(s) for s in slots)


def cmd_zero_outputs(channels: Sequence[int] | None = None) -> str:
    """Force 0 V cleanly (`IN`, p. 4-62) without saving settings."""
    if channels is None:
        return "IN"
    slots = _require_slots(channels)
    return "IN " + ",".join(str(s) for s in slots)


def cmd_dz(channels: Sequence[int] | None = None) -> str:
    if channels is None:
        return "DZ"
    slots = _require_slots(channels)
    return "DZ " + ",".join(str(s) for s in slots)


def cmd_abort() -> str:
    return "AB"


def cmd_filter(enable: bool, channels: Sequence[int] | None = None) -> str:
    """Set SMU filter (`FL mode[,chnum,...]`, p. 4-58). Uses comma syntax, never spaces."""
    mode = 1 if enable else 0
    if channels is None:
        return f"FL {mode}"
    slots = _require_slots(channels)
    return f"FL {mode}," + ",".join(str(s) for s in slots)


def cmd_adc_type(channel: int, adc_type: ADCType | int) -> str:
    slot = _require_slot(channel)
    adc = int(ADCType(adc_type))
    return f"AAD {slot},{adc}"


def cmd_adc_integration(adc_type: ADCType | int, mode: int, n: int | None = None) -> str:
    """Set ADC averaging/integration (`AIT type,mode[,N]`, Table 4-8 p. 4-21)."""
    adc = ADCType(adc_type)
    if mode not in (0, 1, 2):
        raise ValueError(f"AIT mode must be 0, 1, or 2, got {mode}")
    if n is None:
        return f"AIT {int(adc)},{mode}"
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("AIT N must be an integer")
    if adc == ADCType.HSADC:
        max_n = 100 if mode == 2 else 1023
        if not (1 <= n <= max_n):
            raise ValueError(f"HSADC AIT N must be 1..{max_n} for mode={mode}, got {n}")
    else:
        max_n = 100 if mode == 2 else 127
        if not (1 <= n <= max_n):
            raise ValueError(f"HRADC AIT N must be 1..{max_n} for mode={mode}, got {n}")
    return f"AIT {int(adc)},{mode},{n}"


def cmd_auto_zero(enable: bool) -> str:
    return f"AZ {1 if enable else 0}"


def cmd_wait_time(
    wait_type: int,
    coeff: float = 1.0,
    offset: float = 0.0,
    *,
    family: InstrumentFamily = InstrumentFamily.E5270B,
) -> str:
    """Set wait time (`WAT wait_type,coeff[,offset]`, E5260-90010 p. 4-130).

    E5270B only supports types 1 (source) and 2 (measurement); B1500 also allows 3.
    """
    allowed_types = (1, 2, 3) if family == InstrumentFamily.B1500 else (1, 2)
    if wait_type not in allowed_types:
        raise ValueError(
            f"WAT wait_type must be in {allowed_types} for {family.value}, got {wait_type}"
        )
    c = _require_finite(coeff, "coeff")
    o = _require_finite(offset, "offset")
    if not (0.0 <= c <= 10.0):
        raise ValueError(f"WAT coeff must be 0..10, got {c}")
    if not (0.0 <= o <= 1.0):
        raise ValueError(f"WAT offset must be 0..1, got {o}")
    return f"WAT {wait_type},{_fmt_float(c)},{_fmt_float(o)}"


def cmd_measurement_mode(mode: int, channels: Sequence[int]) -> str:
    if mode not in (1, 2, 3, 4, 5, 9, 14, 15, 16):
        raise ValueError(f"Unsupported MM mode {mode}")
    slots = _require_slots(channels)
    return f"MM {mode}," + ",".join(str(s) for s in slots)


def cmd_smu_meas_mode(channel: int, mode: int) -> str:
    slot = _require_slot(channel)
    if mode not in (0, 1, 2, 3):
        raise ValueError(f"CMM mode must be 0..3, got {mode}")
    return f"CMM {slot},{mode}"


def cmd_current_meas_range(channel: int, range_code: int) -> str:
    slot = _require_slot(channel)
    if isinstance(range_code, bool) or not isinstance(range_code, int):
        raise TypeError("range_code must be int")
    return f"RI {slot},{range_code}"


def cmd_voltage_meas_range(channel: int, range_code: int) -> str:
    slot = _require_slot(channel)
    if isinstance(range_code, bool) or not isinstance(range_code, int):
        raise TypeError("range_code must be int")
    return f"RV {slot},{range_code}"


def cmd_sweep_timing(
    hold: float = 0.0,
    delay: float = 0.0,
    sdelay: float | None = None,
    tdelay: float | None = None,
    mdelay: float | None = None,
) -> str:
    """Set sweep timing (`WT hold,delay[,sdelay[,tdelay[,mdelay]]]`, p. 4-145)."""
    h = _require_finite(hold, "hold")
    d = _require_finite(delay, "delay")
    if not (0.0 <= h <= 655.35):
        raise ValueError(f"WT hold must be in 0..655.35 s, got {h}")
    if not (0.0 <= d <= 65.535):
        raise ValueError(f"WT delay must be in 0..65.535 s, got {d}")

    parts = [_fmt_float(h), _fmt_float(d)]
    if sdelay is not None or tdelay is not None or mdelay is not None:
        sd = _require_finite(0.0 if sdelay is None else sdelay, "sdelay")
        if not (0.0 <= sd <= 1.0):
            raise ValueError(f"WT sdelay must be in 0..1.0 s, got {sd}")
        parts.append(_fmt_float(sd))
    if tdelay is not None or mdelay is not None:
        td = _require_finite(0.0 if tdelay is None else tdelay, "tdelay")
        if not (0.0 <= td <= d):
            raise ValueError(f"WT tdelay must be in 0..delay ({d} s), got {td}")
        parts.append(_fmt_float(td))
    if mdelay is not None:
        md = _require_finite(mdelay, "mdelay")
        if not (0.0 <= md <= 65.535):
            raise ValueError(f"WT mdelay must be in 0..65.535 s, got {md}")
        parts.append(_fmt_float(md))
    return "WT " + ",".join(parts)


def cmd_auto_abort(abort: int = 2, post: int = 1) -> str:
    if abort not in (1, 2):
        raise ValueError(f"WM abort must be 1 or 2, got {abort}")
    if post not in (1, 2):
        raise ValueError(f"WM post must be 1 or 2, got {post}")
    return f"WM {abort},{post}"


def cmd_voltage_sweep(
    channel: int,
    mode: SweepMode | int,
    v_range: int,
    start: float,
    stop: float,
    step: int,
    icomp: float | None = None,
    pcomp: float | None = None,
    *,
    family: InstrumentFamily = InstrumentFamily.E5270B,
) -> str:
    """Encode `WV ch,mode,range,start,stop,step[,Icomp[,Pcomp]]` (p. 4-147)."""
    slot = _require_slot(channel)
    sweep_mode = SweepMode(mode)
    if isinstance(v_range, bool) or not isinstance(v_range, int) or v_range < 0:
        raise ValueError(f"WV source v_range must be non-negative int, got {v_range!r}")
    s_start = _require_finite(start, "start")
    s_stop = _require_finite(stop, "stop")
    max_steps = max_sweep_steps_for_family(family)
    if isinstance(step, bool) or not isinstance(step, int) or step < 1 or step > max_steps:
        raise ValueError(f"WV step must be integer 1..{max_steps} for {family.value}, got {step!r}")
    if sweep_mode.is_log and (s_start == 0.0 or s_stop == 0.0 or (s_start * s_stop) < 0):
        raise ValueError("Log sweep start and stop must be non-zero with identical polarity")
    if pcomp is not None and icomp is None:
        raise ValueError("pcomp requires icomp in WV command")

    cmd = (
        f"WV {slot},{int(sweep_mode)},{v_range},"
        f"{_fmt_float(s_start)},{_fmt_float(s_stop)},{step}"
    )
    if icomp is not None:
        ic = _require_finite(icomp, "icomp")
        if ic == 0.0:
            raise ValueError("icomp cannot be 0")
        cmd += f",{_fmt_float(ic)}"
    if pcomp is not None:
        pc = _require_finite(pcomp, "pcomp")
        if pc <= 0.0:
            raise ValueError("pcomp must be positive")
        cmd += f",{_fmt_float(pc)}"
    return cmd


def cmd_force_voltage(
    channel: int,
    v_range: int,
    voltage: float,
    icomp: float | None = None,
    comp_polarity: int | None = None,
    i_range: int | None = None,
) -> str:
    """Encode `DV ch,vrange,voltage[,Icomp[,comp_polarity[,irange]]]` (p. 4-51)."""
    slot = _require_slot(channel)
    if isinstance(v_range, bool) or not isinstance(v_range, int) or v_range < 0:
        raise ValueError(f"DV source v_range must be non-negative int, got {v_range!r}")
    v = _require_finite(voltage, "voltage")
    if (comp_polarity is not None or i_range is not None) and icomp is None:
        raise ValueError("comp_polarity / i_range require icomp in DV command")

    cmd = f"DV {slot},{v_range},{_fmt_float(v)}"
    if icomp is not None:
        ic = _require_finite(icomp, "icomp")
        if ic == 0.0:
            raise ValueError("icomp cannot be 0")
        cmd += f",{_fmt_float(ic)}"
        if comp_polarity is not None or i_range is not None:
            pol = 0 if comp_polarity is None else comp_polarity
            if pol not in (0, 1):
                raise ValueError(f"DV comp_polarity must be 0 or 1, got {pol}")
            cmd += f",{pol}"
        if i_range is not None:
            if isinstance(i_range, bool) or not isinstance(i_range, int) or i_range < 0:
                raise ValueError(f"DV compliance i_range must be non-negative int, got {i_range!r}")
            cmd += f",{i_range}"
    return cmd


def cmd_timestamp_enable(enable: bool) -> str:
    return f"TSC {1 if enable else 0}"


def cmd_timestamp_reset() -> str:
    return "TSR"


def cmd_execute() -> str:
    return "XE"


def cmd_query_error(mode: int = 0) -> str:
    if mode not in (0, 1):
        raise ValueError(f"ERR? mode must be 0 or 1, got {mode}")
    return "ERR?" if mode == 0 else "ERR? 1"


def cmd_query_error_message(code: int) -> str:
    return f"EMG? {int(code)}"


def cmd_query_nub() -> str:
    return "NUB?"


def cmd_query_wnu() -> str:
    return "WNU?"


def cmd_query_lop() -> str:
    return "LOP?"


def cmd_query_wz(timeout_s: float = 0.0) -> str:
    t = _require_finite(timeout_s, "timeout_s")
    if t < 0.0 or t > 655.35:
        raise ValueError(f"WZ? timeout must be 0..655.35 s, got {t}")
    return "WZ?" if t == 0.0 else f"WZ? {t:.2f}"


def cmd_query_stb() -> str:
    return "*STB?"


def cmd_query_opc() -> str:
    return "*OPC?"
