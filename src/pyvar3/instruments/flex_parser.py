"""Strict, schema-driven FLEX ASCII response parser (Issues #4 & #12).

Grounded in Keysight E5260-90010 (Edition 4), Section 1 "Data Output Format"
(pp. 1-22 to 1-29) and Section 5 "Channel Status Code" (p. 5-3).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from enum import Enum, IntFlag
from typing import Literal, Sequence

from pyvar3.exceptions import ProtocolError
from pyvar3.instruments.capabilities import (
    VOLTAGE_RANGE_FULLSCALE_V,
    VOLTAGE_RESOLUTION_BY_FULLSCALE_V,
    VOLTAGE_RESOLUTIONS_BY_MODULE,
    SMUModuleType,
    SweepMode,
    max_current_for_output_range,
    normal_voltage_range_fullscale_v,
    voltage_resolutions_for_module,
)


class StatusFlag(IntFlag):
    """Additive measurement status flags (`E5260-90010` Table 1-4; B1500 Table 1-8)."""

    NONE = 0
    ADC_OVERFLOW = 1
    OSCILLATION_OR_FORCE_SATURATION = 2
    OSCILLATING = 2
    OTHER_COMPLIANCE = 4
    THIS_COMPLIANCE = 8
    SEARCH_NOT_FOUND = 16
    SEARCH_AUTO_STOPPED = 32
    INVALID_DATA = 64
    END_OF_DATA = 128
    FORCE_SATURATION = 256


def describe_status_flags(
    flags: StatusFlag,
    *,
    status_code: str = "",
) -> tuple[str, ...]:
    """Return human-readable diagnostics preserving B1500 Table 1-8 bit-2 ambiguity."""
    if status_code == "V":
        return ("ADC overflow / invalid data",)
    if status_code == "X":
        return ("oscillation",)
    if status_code == "F":
        return ("force saturation",)

    labels: list[str] = []
    if flags & StatusFlag.ADC_OVERFLOW:
        labels.append("ADC overflow")
    if flags & StatusFlag.OSCILLATION_OR_FORCE_SATURATION:
        labels.append("oscillation or force saturation")
    if flags & StatusFlag.OTHER_COMPLIANCE:
        labels.append("other channel compliance")
    if flags & StatusFlag.THIS_COMPLIANCE:
        labels.append("this channel compliance")
    if flags & StatusFlag.SEARCH_NOT_FOUND:
        labels.append("search target not found")
    if flags & StatusFlag.SEARCH_AUTO_STOPPED:
        labels.append("search auto-stopped")
    if flags & StatusFlag.INVALID_DATA:
        labels.append("invalid data")
    if flags & StatusFlag.END_OF_DATA:
        labels.append("end of data")
    if flags & StatusFlag.FORCE_SATURATION:
        labels.append("force saturation")
    return tuple(labels)


class StepBoundary(str, Enum):
    """Sweep step boundary marker on source-coordinate records (`W` vs `E`)."""

    NONE = "NONE"
    INTERMEDIATE = "W"
    FINAL = "E"


CHANNEL_CHAR_TO_SLOT: dict[str, int] = {
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
    "E": 5,
    "F": 6,
    "G": 7,
    "H": 8,
    "I": 9,
    "J": 10,
    "V": 0,   # GNDU
    "Z": -1,  # Extraneous / invalid channel marker
}

SLOT_TO_CHANNEL_CHAR: dict[int, str] = {v: k for k, v in CHANNEL_CHAR_TO_SLOT.items() if v > 0}

# Exact ASCII item widths per E5260-90010 Ed. 4 Table 1-1 / Table 4-11 (pp. 1-25, 3-23, 4-60).
FMT_ASCII_ITEM_BYTES: dict[int, int] = {
    1: 15,   # 3-char header + 12-char data
    5: 15,   # 3-char header + 12-char data + ','
    11: 16,  # 3-char header + 13-char data
    15: 16,  # 3-char header + 13-char data + ','
    21: 18,  # 5-char header + 13-char data
    25: 18,  # 5-char header + 13-char data + ','
}
FMT_COMMA_TERMINATED: frozenset[int] = frozenset({5, 15, 25})


def expected_ascii_byte_count(
    fmt: int,
    nub: int,
    *,
    include_trailing_comma: bool,
) -> int:
    """Return expected FLEX ASCII byte count for ``nub`` items under ``fmt``."""
    if fmt not in FMT_ASCII_ITEM_BYTES:
        raise ValueError(f"Unsupported ASCII format for counted byte read: FMT {fmt}")
    if nub <= 0:
        raise ValueError(f"nub must be > 0, got {nub}")
    item_bytes = FMT_ASCII_ITEM_BYTES[fmt]
    if include_trailing_comma:
        return nub * (item_bytes + 1)
    return nub * (item_bytes + 1) - 1

_ONE_CHAR_STATUS_TO_FLAGS: dict[str, StatusFlag] = {
    "N": StatusFlag.NONE,
    "T": StatusFlag.OTHER_COMPLIANCE,
    "C": StatusFlag.THIS_COMPLIANCE,
    "V": StatusFlag.ADC_OVERFLOW | StatusFlag.INVALID_DATA,
    "X": StatusFlag.OSCILLATING,
    "F": StatusFlag.FORCE_SATURATION,
    "G": StatusFlag.SEARCH_NOT_FOUND,
    "S": StatusFlag.SEARCH_AUTO_STOPPED,
}


def decode_status_code(status_code: str) -> StatusFlag:
    """Decode a FLEX 3-digit bitmask or 1-char alpha status code into ``StatusFlag``."""
    token = status_code.strip()
    if len(token) == 3 and token.isdigit():
        code_int = int(token)
        if code_int <= 255:
            return StatusFlag(code_int)
    if token in _ONE_CHAR_STATUS_TO_FLAGS:
        return _ONE_CHAR_STATUS_TO_FLAGS[token]
    raise ValueError(f"Unknown FLEX status code: {status_code!r}")

# Full-token strict regexes (no prefix matching; E5260-90010 Ed. 4 p. 1-27 exact sign & widths).
_FLEX_NUM_12 = r"[+-](?:\d\.\d{5}|\d{2}\.\d{4}|\d{3}\.\d{3})E[+-]\d{2}"
_FLEX_NUM_13 = r"[+-](?:\d\.\d{6}|\d{2}\.\d{5}|\d{3}\.\d{4})E[+-]\d{2}"

_FMT_3CHAR_12_RE = re.compile(
    rf"^(?P<status>[NTCVXFGSWE])(?P<channel>[A-JVZ])(?P<dtype>[VITZ])(?P<value>{_FLEX_NUM_12})$"
)
_FMT_3CHAR_13_RE = re.compile(
    rf"^(?P<status>[NTCVXFGSWE])(?P<channel>[A-JVZ])(?P<dtype>[VITZ])(?P<value>{_FLEX_NUM_13})$"
)
_FMT_5CHAR_13_RE = re.compile(
    r"^(?:(?P<bitmask>\d{3})|(?P<src_marker>(?:00)?[WE]))(?P<channel>[A-JVZ])"
    rf"(?P<dtype>[VvIiTZz])(?P<value>{_FLEX_NUM_13})$"
)

_SENTINEL_THRESHOLD = 1.99e99


@dataclass(frozen=True)
class ParsedToken:
    """Single decoded FLEX ASCII response element preserving raw token and status."""

    raw_token: str
    channel_char: str
    slot: int
    data_type: Literal["V", "I", "T", "Z"]
    is_source_setup: bool
    step_boundary: StepBoundary
    status_code: str
    status_flags: StatusFlag
    numeric_value: float
    is_valid: bool
    compliance_hit: bool
    is_sentinel_overflow: bool

    @property
    def status_descriptions(self) -> tuple[str, ...]:
        """Human-readable status descriptions preserving numeric bit-2 ambiguity."""
        return describe_status_flags(self.status_flags, status_code=self.status_code)


def pcomp_dynamic_range_active(
    abs_voltage_v: float | None = None,
    *,
    source_range_code: int = 0,
    source_module_type: SMUModuleType | str | None = None,
    sweep_peak_v: float | None = None,
    power_compliance_w: float | None = None,
    current_compliance_a: float | None = None,
) -> bool:
    """Return True when WV Pcomp satisfies Keysight pp. 4-147–4-148 dynamic >=20 V criteria."""
    if power_compliance_w is None:
        return False
    pcomp_f = float(power_compliance_w)
    if not math.isfinite(pcomp_f) or pcomp_f <= 0.0:
        return False
    peak_ref = (
        abs(float(sweep_peak_v))
        if sweep_peak_v is not None
        else (abs(float(abs_voltage_v)) if abs_voltage_v is not None else 0.0)
    )
    normal_fs_v, _ = normal_voltage_range_fullscale_v(
        peak_ref,
        source_range_code=source_range_code,
        source_module_type=source_module_type,
    )
    if normal_fs_v <= 20.0:
        return False
    range_max_i = max_current_for_output_range(source_module_type, normal_fs_v)
    if range_max_i is None:
        if normal_fs_v <= 40.0:
            range_max_i = 0.05
        elif normal_fs_v <= 100.0:
            range_max_i = 0.02
        else:
            range_max_i = 0.05
    if current_compliance_a is not None and abs(float(current_compliance_a)) <= range_max_i + 1e-15:
        return False
    step_v = abs(float(abs_voltage_v)) if abs_voltage_v is not None else 0.0
    if step_v <= 0.0:
        return True
    return (pcomp_f / step_v) > (range_max_i + 1e-15)


def source_dac_resolution_v(
    abs_voltage_v: float,
    *,
    source_range_code: int = 0,
    source_module_type: SMUModuleType | str | None = None,
    sweep_peak_v: float | None = None,
    conservative_unknown_auto: bool = False,
    power_compliance_w: float | None = None,
    current_compliance_a: float | None = None,
) -> float:
    """Return Keysight Table 4-6 DAC setting resolution (V) for the physical sweep range."""
    range_floor_v = (
        VOLTAGE_RANGE_FULLSCALE_V.get(abs(source_range_code), 0.0)
        if source_range_code != 0
        else 0.0
    )
    dyn_active = pcomp_dynamic_range_active(
        abs_voltage_v,
        source_range_code=source_range_code,
        source_module_type=source_module_type,
        sweep_peak_v=sweep_peak_v,
        power_compliance_w=power_compliance_w,
        current_compliance_a=current_compliance_a,
    )
    if dyn_active:
        # Keysight 9018-05181 WV pp. 4-147–4-148: uses lowest range (>= 20 V) covering step value.
        eff_fs = max(abs(float(abs_voltage_v)), 20.0, range_floor_v)
    else:
        ref_v = abs(float(sweep_peak_v)) if sweep_peak_v is not None else abs(float(abs_voltage_v))
        eff_fs = max(ref_v, range_floor_v)
    table = voltage_resolutions_for_module(source_module_type)
    if table is None:
        if abs(source_range_code) in (5, 50) and not dyn_active:
            table = VOLTAGE_RESOLUTIONS_BY_MODULE[SMUModuleType.E5281B]
        elif source_range_code == 0 and conservative_unknown_auto:
            table = VOLTAGE_RESOLUTIONS_BY_MODULE[SMUModuleType.E5280B]
        else:
            table = VOLTAGE_RESOLUTION_BY_FULLSCALE_V
    for full_scale, res in table:
        if eff_fs <= full_scale:
            return res
    return table[-1][1]


def possible_dac_voltages_v(
    voltage_v: float,
    *,
    source_range_code: int = 0,
    source_module_type: SMUModuleType | str | None = None,
    sweep_peak_v: float | None = None,
    conservative_unknown_auto: bool = False,
    power_compliance_w: float | None = None,
    current_compliance_a: float | None = None,
) -> tuple[float, ...]:
    """Return physical DAC output voltage candidate(s) (V) representable for ``voltage_v``."""
    v = float(voltage_v)
    res_v = source_dac_resolution_v(
        v,
        source_range_code=source_range_code,
        source_module_type=source_module_type,
        sweep_peak_v=sweep_peak_v,
        conservative_unknown_auto=conservative_unknown_auto,
        power_compliance_w=power_compliance_w,
        current_compliance_a=current_compliance_a,
    )
    ratio = v / res_v
    nearest = round(ratio)
    if abs(ratio - nearest) <= 1e-9:
        q = 0.0 if nearest == 0 else nearest * res_v
        return (0.0 if abs(q) <= 1e-18 else q,)
    lo_i = math.floor(ratio)
    hi_i = math.ceil(ratio)
    lo = 0.0 if lo_i == 0 else lo_i * res_v
    hi = 0.0 if hi_i == 0 else hi_i * res_v
    return (lo,) if lo == hi else (lo, hi)


def quantize_dac_voltage_v(
    voltage_v: float,
    *,
    source_range_code: int = 0,
    source_module_type: SMUModuleType | str | None = None,
    sweep_peak_v: float | None = None,
    power_compliance_w: float | None = None,
    current_compliance_a: float | None = None,
) -> float:
    """Quantize ``voltage_v`` to nearest Table 4-6 DAC code for emulator simulation."""
    v = float(voltage_v)
    res_v = source_dac_resolution_v(
        v,
        source_range_code=source_range_code,
        source_module_type=source_module_type,
        sweep_peak_v=sweep_peak_v,
        power_compliance_w=power_compliance_w,
        current_compliance_a=current_compliance_a,
    )
    q = round(v / res_v) * res_v
    return 0.0 if abs(q) <= 1e-18 else q


def fmt_voltage_half_ulp_v(abs_voltage_v: float, *, fmt: int = 21) -> float:
    """Return half-ULP wire rounding bound for FLEX ASCII voltage output under ``fmt``."""
    mag = abs(float(abs_voltage_v))
    if mag == 0.0:
        return 0.0
    frac_digits = 5 if fmt in (1, 5) else 6
    exp10 = math.floor(math.log10(mag))
    return 0.5 * (10.0 ** (exp10 - frac_digits))


def default_source_grid_tolerance_v(
    expected_values: Sequence[float],
    *,
    source_range_code: int = 0,
    fmt: int = 21,
    source_module_type: SMUModuleType | str | None = None,
    power_compliance_w: float | None = None,
    current_compliance_a: float | None = None,
) -> float:
    """Return physical source-coordinate tolerance from DAC quantization + FMT precision."""
    max_abs_v = max((abs(float(v)) for v in expected_values), default=0.0)
    dac_res_v = source_dac_resolution_v(
        max_abs_v,
        source_range_code=source_range_code,
        source_module_type=source_module_type,
        sweep_peak_v=max_abs_v,
        power_compliance_w=power_compliance_w,
        current_compliance_a=current_compliance_a,
    )
    half_ulp = fmt_voltage_half_ulp_v(max_abs_v, fmt=fmt)
    return 0.5 * dac_res_v + half_ulp


def source_value_matches_expected_point(
    actual_v: float,
    expected_v: float,
    *,
    source_range_code: int = 0,
    fmt: int = 21,
    explicit_tolerance: float | None = None,
    source_module_type: SMUModuleType | str | None = None,
    sweep_peak_v: float | None = None,
    power_compliance_w: float | None = None,
    current_compliance_a: float | None = None,
) -> bool:
    """Check whether returned source coordinate ``actual_v`` matches ``expected_v``."""
    if explicit_tolerance is not None:
        return abs(float(actual_v) - float(expected_v)) <= float(explicit_tolerance)
    exp_f = float(expected_v)
    act_f = float(actual_v)
    res_v = source_dac_resolution_v(
        exp_f,
        source_range_code=source_range_code,
        source_module_type=source_module_type,
        sweep_peak_v=sweep_peak_v,
        power_compliance_w=power_compliance_w,
        current_compliance_a=current_compliance_a,
    )
    ulp_v = fmt_voltage_half_ulp_v(exp_f, fmt=fmt)
    pt_tol = 0.5 * res_v + ulp_v + 1e-12
    if abs(act_f - exp_f) <= pt_tol:
        return True
    lo_q = math.floor(exp_f / res_v + 1e-9) * res_v
    hi_q = math.ceil(exp_f / res_v - 1e-9) * res_v
    return (lo_q - ulp_v - 1e-12) <= act_f <= (hi_q + ulp_v + 1e-12)


def check_source_grid_distinguishable(
    expected_values: Sequence[float],
    *,
    source_range_code: int = 0,
    fmt: int = 21,
    sweep_mode: SweepMode = SweepMode.LINEAR_SINGLE,
    steps: int | None = None,
    source_module_type: SMUModuleType | str | None = None,
    sweep_peak_v: float | None = None,
    power_compliance_w: float | None = None,
    current_compliance_a: float | None = None,
) -> list[str]:
    """Return reasons if adjacent commanded sweep steps collapse under DAC/FMT quantization."""
    n_pts = len(expected_values)
    if n_pts < 2:
        return []
    leg_steps = (
        steps
        if steps is not None
        else (n_pts // 2 if sweep_mode.is_double and n_pts % 2 == 0 else n_pts)
    )
    prec = 5 if fmt in (1, 5) else 6
    eff_peak_v = (
        abs(float(sweep_peak_v))
        if sweep_peak_v is not None
        else max((abs(float(v)) for v in expected_values), default=0.0)
    )
    issues: list[str] = []
    for idx in range(n_pts - 1):
        if sweep_mode.is_double and idx == leg_steps - 1:
            continue
        v0 = float(expected_values[idx])
        v1 = float(expected_values[idx + 1])
        d_exp = v1 - v0
        if abs(d_exp) <= 1e-12:
            continue
        res0 = source_dac_resolution_v(
            v0,
            source_range_code=source_range_code,
            source_module_type=source_module_type,
            sweep_peak_v=eff_peak_v,
            conservative_unknown_auto=True,
            power_compliance_w=power_compliance_w,
            current_compliance_a=current_compliance_a,
        )
        res1 = source_dac_resolution_v(
            v1,
            source_range_code=source_range_code,
            source_module_type=source_module_type,
            sweep_peak_v=eff_peak_v,
            conservative_unknown_auto=True,
            power_compliance_w=power_compliance_w,
            current_compliance_a=current_compliance_a,
        )
        q0 = round(v0 / res0) * res0
        q1 = round(v1 / res1) * res1
        f0 = float(f"{q0:+.{prec}E}")
        f1 = float(f"{q1:+.{prec}E}")
        if d_exp > 0.0:
            ok = (q1 > q0) and (f1 > f0)
        else:
            ok = (q1 < q0) and (f1 < f0)
        if not ok:
            mod_label = (
                source_module_type.value
                if isinstance(source_module_type, SMUModuleType)
                else (str(source_module_type) if source_module_type is not None else "unknown")
            )
            step_res = max(res0, res1)
            issues.append(
                f"Sweep steps {idx}->{idx + 1} ({v0:g} V -> {v1:g} V) cannot be distinguished "
                f"under DAC resolution ({step_res:g} V, "
                f"range={source_range_code}, module={mod_label}) and FMT {fmt} precision"
            )
    return issues


@dataclass(frozen=True)
class ExpectedSweepSchema:
    """Expected response structure derived from the compiled measurement setup."""

    fmt: int
    fmt_mode: int
    measured_channels: tuple[int, ...]
    measured_types: dict[int, Literal["I", "V"]]
    source_channel: int | None
    source_type: Literal["V", "I"]
    sweep_mode: SweepMode
    steps: int
    timestamps_enabled: bool = False
    expected_source_values: tuple[float, ...] | None = None
    source_value_tolerance: float | None = None
    source_range_code: int = 0
    source_module_type: SMUModuleType | None = None
    source_power_compliance_w: float | None = None
    source_current_compliance_a: float | None = None
    source_peak_v: float | None = None

    def __post_init__(self) -> None:
        if self.fmt not in (1, 5, 11, 15, 21, 25):
            raise ValueError(f"Unsupported ASCII format with header: FMT {self.fmt}")
        if self.fmt_mode not in (0, 1):
            raise ValueError(f"ExpectedSweepSchema supports fmt_mode 0 or 1, got {self.fmt_mode}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if not self.measured_channels:
            raise ValueError("measured_channels must be non-empty")
        for ch in self.measured_channels:
            if ch not in self.measured_types:
                raise ValueError(f"Missing measured_types entry for channel {ch}")
        if self.fmt_mode == 1 and self.source_channel is None:
            raise ValueError("source_channel is required when fmt_mode == 1")
        if self.expected_source_values is not None:
            if len(self.expected_source_values) != self.expected_points:
                raise ValueError(
                    f"expected_source_values length ({len(self.expected_source_values)}) "
                    f"must equal expected_points ({self.expected_points})"
                )
            for val in self.expected_source_values:
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(float(val))
                ):
                    raise ValueError(
                        f"expected_source_values entries must be finite, got {val!r}"
                    )
        if self.source_value_tolerance is not None:
            if (
                isinstance(self.source_value_tolerance, bool)
                or not isinstance(self.source_value_tolerance, (int, float))
                or not math.isfinite(float(self.source_value_tolerance))
                or float(self.source_value_tolerance) < 0.0
            ):
                raise ValueError(
                    f"source_value_tolerance must be finite >= 0, "
                    f"got {self.source_value_tolerance!r}"
                )
        if isinstance(self.source_range_code, bool) or not isinstance(
            self.source_range_code, int
        ):
            raise ValueError(
                f"source_range_code must be an integer, got {self.source_range_code!r}"
            )
        if self.source_module_type is not None and not isinstance(
            self.source_module_type, SMUModuleType
        ):
            object.__setattr__(
                self,
                "source_module_type",
                SMUModuleType(str(self.source_module_type)),
            )
        if self.source_power_compliance_w is not None:
            if (
                isinstance(self.source_power_compliance_w, bool)
                or not isinstance(self.source_power_compliance_w, (int, float))
                or not math.isfinite(float(self.source_power_compliance_w))
                or float(self.source_power_compliance_w) <= 0.0
            ):
                raise ValueError(
                    f"source_power_compliance_w must be finite > 0, "
                    f"got {self.source_power_compliance_w!r}"
                )
        if self.source_current_compliance_a is not None:
            if (
                isinstance(self.source_current_compliance_a, bool)
                or not isinstance(self.source_current_compliance_a, (int, float))
                or not math.isfinite(float(self.source_current_compliance_a))
                or float(self.source_current_compliance_a) <= 0.0
            ):
                raise ValueError(
                    f"source_current_compliance_a must be finite > 0, "
                    f"got {self.source_current_compliance_a!r}"
                )
        if self.source_peak_v is not None:
            if (
                isinstance(self.source_peak_v, bool)
                or not isinstance(self.source_peak_v, (int, float))
                or not math.isfinite(float(self.source_peak_v))
                or float(self.source_peak_v) < 0.0
            ):
                raise ValueError(
                    f"source_peak_v must be finite >= 0, got {self.source_peak_v!r}"
                )

    @property
    def expected_points(self) -> int:
        return self.steps * self.sweep_mode.branch_multiplier

    @property
    def tokens_per_point(self) -> int:
        meas_per_ch = 2 if self.timestamps_enabled else 1
        return (len(self.measured_channels) * meas_per_ch) + (1 if self.fmt_mode == 1 else 0)

    @property
    def expected_tokens(self) -> int:
        return self.expected_points * self.tokens_per_point


@dataclass(frozen=True)
class ParsedPointRecord:
    """One sweep step combining measured channels, timestamps, source data, and flags."""

    point_index: int
    step_boundary: StepBoundary
    source_value: float | None
    source_slot: int | None
    source_token: ParsedToken | None
    measurements: dict[int, ParsedToken]
    timestamps: dict[int, ParsedToken]
    is_complete: bool
    source_matches_expected: bool = True


@dataclass(frozen=True)
class ParsedSweepResult:
    """Complete result of parsing a FLEX sweep response against ExpectedSweepSchema."""

    schema: ExpectedSweepSchema
    raw_text: str
    points: tuple[ParsedPointRecord, ...]
    is_complete: bool
    incomplete_reason: str | None = None
    anomalies: tuple[str, ...] = field(default_factory=tuple)
    total_tokens_parsed: int = 0
    raw_tokens: tuple[str, ...] = field(default_factory=tuple)
    raw_bytes: bytes | None = None
    abort_salvage_framing: bool = False


def decode_token(raw_token: str, *, fmt: int) -> ParsedToken:
    """Strictly decode a single FLEX ASCII token according to ``fmt``."""
    token = raw_token.strip("\r\n\t ")
    if not token:
        raise ProtocolError("Empty token in FLEX response")

    is_5char = fmt in (21, 25)
    if is_5char:
        match = _FMT_5CHAR_13_RE.match(token)
    elif fmt in (1, 5):
        match = _FMT_3CHAR_12_RE.match(token)
    elif fmt in (11, 15):
        match = _FMT_3CHAR_13_RE.match(token)
    else:
        raise ValueError(f"Unsupported FLEX header format FMT {fmt}")

    if not match:
        raise ProtocolError(f"Malformed FLEX token for FMT {fmt}: {raw_token!r}")

    ch_char = match.group("channel")
    slot = CHANNEL_CHAR_TO_SLOT[ch_char]
    dtype_raw = match.group("dtype")
    val_str = match.group("value")
    raw_float = float(val_str)
    is_sentinel = (not math.isfinite(raw_float)) or (abs(raw_float) >= _SENTINEL_THRESHOLD)

    if is_5char:
        bitmask_str = match.group("bitmask")
        src_marker_str = match.group("src_marker")
        if src_marker_str is not None:
            if dtype_raw not in ("v", "i"):
                raise ProtocolError(
                    f"Malformed FMT {fmt} source token with non-source dtype: {raw_token!r}"
                )
            marker_char = src_marker_str[-1]
            step_boundary = StepBoundary(marker_char)
            status_code = marker_char
            status_flags = StatusFlag.NONE
            is_source_setup = True
        else:
            code_int = int(bitmask_str)
            if code_int > 255:
                raise ProtocolError(f"Out-of-range status bitmask {bitmask_str!r} in {raw_token!r}")
            status_code = bitmask_str
            status_flags = StatusFlag(code_int)
            step_boundary = StepBoundary.NONE
            is_source_setup = dtype_raw in ("v", "i")
    else:
        status_char = match.group("status")
        status_code = status_char
        if status_char in ("W", "E"):
            step_boundary = StepBoundary(status_char)
            status_flags = StatusFlag.NONE
            is_source_setup = True
        else:
            step_boundary = StepBoundary.NONE
            status_flags = _ONE_CHAR_STATUS_TO_FLAGS[status_char]
            is_source_setup = False

    dtype_norm: Literal["V", "I", "T", "Z"]
    if dtype_raw in ("V", "v"):
        dtype_norm = "V"
    elif dtype_raw in ("I", "i"):
        dtype_norm = "I"
    elif dtype_raw == "T":
        dtype_norm = "T"
    else:
        dtype_norm = "Z"

    # Sentinel / invalid / overflow / oscillating / force saturation / extraneous -> invalid.
    invalid_flags = (
        StatusFlag.INVALID_DATA
        | StatusFlag.ADC_OVERFLOW
        | StatusFlag.OSCILLATION_OR_FORCE_SATURATION
        | StatusFlag.FORCE_SATURATION
    )
    search_bad = StatusFlag.SEARCH_NOT_FOUND | StatusFlag.SEARCH_AUTO_STOPPED
    is_bad_channel = slot <= 0 or dtype_norm == "Z"
    is_bad_status = bool(status_flags & (invalid_flags | search_bad))
    is_valid = not (is_sentinel or is_bad_channel or is_bad_status)

    unusable_value = (
        is_sentinel
        or is_bad_channel
        or bool(status_flags & (StatusFlag.INVALID_DATA | StatusFlag.ADC_OVERFLOW))
    )
    numeric_value = math.nan if unusable_value else raw_float

    compliance_hit = bool(
        status_flags & (StatusFlag.THIS_COMPLIANCE | StatusFlag.OTHER_COMPLIANCE)
    )

    return ParsedToken(
        raw_token=token,
        channel_char=ch_char,
        slot=slot,
        data_type=dtype_norm,
        is_source_setup=is_source_setup,
        step_boundary=step_boundary,
        status_code=status_code,
        status_flags=status_flags,
        numeric_value=numeric_value,
        is_valid=is_valid,
        compliance_hit=compliance_hit,
        is_sentinel_overflow=is_sentinel,
    )


def _split_raw_tokens(
    raw_text: str,
    *,
    fmt: int,
    allow_abort_trailing_comma: bool = False,
) -> list[str]:
    stripped = raw_text.strip("\r\n\t ")
    if not stripped:
        return []
    # FMT 5/15/25 use comma (',') as response terminator (E5260-90010 Table 4-11 p. 4-60);
    # abort-salvaged frames on FMT 1/11/21 may also include a single optional trailing comma
    # between tokens or before CR/LF. Strip at most one terminal comma while keeping interior/
    # double commas strict.
    if (fmt in (5, 15, 25) or allow_abort_trailing_comma) and stripped.endswith(","):
        stripped = stripped[:-1]
        if not stripped:
            return [""]
    return [seg.strip("\r\n\t ") for seg in stripped.split(",")]


def parse_sweep_response(
    raw_text: str,
    schema: ExpectedSweepSchema,
    *,
    expected_nub: int | None = None,
    raw_bytes: bytes | None = None,
    allow_abort_trailing_comma: bool = False,
) -> ParsedSweepResult:
    """Strictly parse and validate a sweep response against ``ExpectedSweepSchema``.

    Guarantees:
    - Never drops unparseable or trailing tokens silently; records explicit anomalies.
    - Preserves compliance (`C`/`T`/bit 4/8), oscillating (`X`/bit 2), overflow/invalid
      (`V`/bit 1/64 and `199.999E+99` sentinel) statuses per reading.
    - Separates source coordinate markers (`W`/`E`) from measurement statuses.
    - Retains partial valid/quarantined points when truncated or auto-aborted, marking
      ``is_complete=False`` with an explicit ``incomplete_reason``.
    """
    anomalies: list[str] = []
    raw_segments = _split_raw_tokens(
        raw_text, fmt=schema.fmt, allow_abort_trailing_comma=allow_abort_trailing_comma
    )
    if not raw_segments:
        return ParsedSweepResult(
            schema=schema,
            raw_text=raw_text,
            points=(),
            is_complete=False,
            incomplete_reason="empty_response",
            anomalies=("Empty instrument response",),
            total_tokens_parsed=0,
            raw_tokens=(),
            raw_bytes=raw_bytes,
            abort_salvage_framing=bool(allow_abort_trailing_comma),
        )

    other_anomalies_seen = False
    stripped_raw = raw_text.strip("\r\n\t ")
    if schema.fmt in FMT_COMMA_TERMINATED and stripped_raw:
        if not stripped_raw.endswith(","):
            anomalies.append(
                f"Comma-terminated FMT {schema.fmt} response missing trailing comma terminator"
            )
            other_anomalies_seen = True
        elif raw_bytes is not None and raw_bytes and not raw_bytes.endswith(b","):
            anomalies.append(
                f"Comma-terminated FMT {schema.fmt} response has unexpected trailing bytes "
                "after comma terminator"
            )
            other_anomalies_seen = True
    if any(seg == "" for seg in raw_segments):
        anomalies.append("Empty comma-separated token detected (possible truncated framing)")
        other_anomalies_seen = True

    decoded_tokens: list[ParsedToken] = []
    for idx, seg in enumerate(raw_segments):
        if not seg:
            break
        try:
            decoded_tokens.append(decode_token(seg, fmt=schema.fmt))
        except ProtocolError as exc:
            anomalies.append(f"Token {idx}: {exc}")
            other_anomalies_seen = True
            # Stop consuming after malformed payload to avoid desynced point boundaries.
            break

    if expected_nub is not None and expected_nub != len(raw_segments):
        anomalies.append(
            f"NUB? count mismatch: instrument reported {expected_nub} tokens, "
            f"received {len(raw_segments)}"
        )
        other_anomalies_seen = True

    points: list[ParsedPointRecord] = []
    cursor = 0
    n_toks = len(decoded_tokens)
    sentinel_abort_seen = False
    final_marker_seen = False
    source_grid_mismatch_seen = False
    source_grid_mismatch_count = 0
    unverifiable_grid_resolution = False
    expected_source_vals = schema.expected_source_values
    if schema.source_peak_v is not None:
        sweep_peak_v: float | None = abs(float(schema.source_peak_v))
    elif expected_source_vals is not None:
        sweep_peak_v = max((abs(float(v)) for v in expected_source_vals), default=0.0)
    else:
        sweep_peak_v = None
    if (
        schema.fmt_mode == 1
        and expected_source_vals is not None
        and schema.source_type == "V"
    ):
        unverifiable_reasons = check_source_grid_distinguishable(
            expected_source_vals,
            source_range_code=schema.source_range_code,
            fmt=schema.fmt,
            sweep_mode=schema.sweep_mode,
            steps=schema.steps,
            source_module_type=schema.source_module_type,
            sweep_peak_v=sweep_peak_v,
            power_compliance_w=schema.source_power_compliance_w,
            current_compliance_a=schema.source_current_compliance_a,
        )
        if unverifiable_reasons:
            unverifiable_grid_resolution = True
            anomalies.extend(unverifiable_reasons[:5])
            if len(unverifiable_reasons) > 5:
                anomalies.append(
                    f"... ({len(unverifiable_reasons)} total unresolvable source steps)"
                )

    point_idx = 0
    while cursor < n_toks:
        measurements: dict[int, ParsedToken] = {}
        timestamps: dict[int, ParsedToken] = {}
        source_tok: ParsedToken | None = None
        point_boundary = StepBoundary.NONE
        point_ok = True
        point_ts_valid = True

        # Expect ordered measurement entries defined by MM (+ optional TSC timestamps).
        for ch in schema.measured_channels:
            expected_dtype = schema.measured_types[ch]
            if schema.timestamps_enabled:
                if cursor >= n_toks:
                    point_ok = False
                    other_anomalies_seen = True
                    anomalies.append(
                        f"Point {point_idx}: truncated before timestamp for channel {ch}"
                    )
                    break
                t_tok = decoded_tokens[cursor]
                cursor += 1
                if t_tok.is_sentinel_overflow:
                    sentinel_abort_seen = True
                    point_ts_valid = False
                if t_tok.data_type != "T" or t_tok.slot != ch:
                    point_ok = False
                    other_anomalies_seen = True
                    anomalies.append(
                        f"Point {point_idx}: expected timestamp T on slot {ch}, "
                        f"got {t_tok.raw_token!r}"
                    )
                    break
                if t_tok.is_source_setup or t_tok.step_boundary != StepBoundary.NONE:
                    point_ok = False
                    other_anomalies_seen = True
                    anomalies.append(
                        f"Point {point_idx}: unexpected source setup token {t_tok.raw_token!r} "
                        f"where timestamp for slot {ch} was expected"
                    )
                    break
                if ch in timestamps:
                    point_ok = False
                    other_anomalies_seen = True
                    anomalies.append(f"Point {point_idx}: duplicate timestamp for slot {ch}")
                    break
                if (
                    not t_tok.is_valid
                    or t_tok.status_flags != StatusFlag.NONE
                    or not math.isfinite(t_tok.numeric_value)
                    or t_tok.numeric_value < 0.0
                ):
                    point_ts_valid = False
                    if not t_tok.is_sentinel_overflow:
                        other_anomalies_seen = True
                    anomalies.append(
                        f"Point {point_idx}: invalid timestamp status/value on slot {ch}: "
                        f"{t_tok.raw_token!r}"
                    )
                timestamps[ch] = t_tok

            if cursor >= n_toks:
                point_ok = False
                other_anomalies_seen = True
                anomalies.append(f"Point {point_idx}: missing measurement for channel {ch}")
                break
            m_tok = decoded_tokens[cursor]
            cursor += 1

            if m_tok.is_sentinel_overflow:
                sentinel_abort_seen = True

            if m_tok.slot != ch and m_tok.slot != -1:
                point_ok = False
                other_anomalies_seen = True
                anomalies.append(
                    f"Point {point_idx}: expected slot {ch} ({expected_dtype}), "
                    f"got slot {m_tok.slot} in {m_tok.raw_token!r}"
                )
                break
            if m_tok.is_source_setup or m_tok.step_boundary != StepBoundary.NONE:
                point_ok = False
                other_anomalies_seen = True
                anomalies.append(
                    f"Point {point_idx}: unexpected source setup token {m_tok.raw_token!r} "
                    f"where measurement for slot {ch} was expected"
                )
                break
            if m_tok.data_type != expected_dtype and m_tok.data_type != "Z":
                point_ok = False
                other_anomalies_seen = True
                anomalies.append(
                    f"Point {point_idx}: expected dtype {expected_dtype} on slot {ch}, "
                    f"got {m_tok.data_type} in {m_tok.raw_token!r}"
                )
                break
            if ch in measurements:
                point_ok = False
                other_anomalies_seen = True
                anomalies.append(f"Point {point_idx}: duplicate measurement for slot {ch}")
                break
            measurements[ch] = m_tok

        if not point_ok:
            if measurements or timestamps:
                points.append(
                    ParsedPointRecord(
                        point_index=point_idx,
                        step_boundary=point_boundary,
                        source_value=None,
                        source_slot=None,
                        source_token=None,
                        measurements=measurements,
                        timestamps=timestamps,
                        is_complete=False,
                    )
                )
            break

        # Expect sweep source token if fmt_mode == 1.
        if schema.fmt_mode == 1:
            if cursor >= n_toks:
                other_anomalies_seen = True
                anomalies.append(f"Point {point_idx}: missing sweep source token")
                points.append(
                    ParsedPointRecord(
                        point_index=point_idx,
                        step_boundary=StepBoundary.NONE,
                        source_value=None,
                        source_slot=None,
                        source_token=None,
                        measurements=measurements,
                        timestamps=timestamps,
                        is_complete=False,
                    )
                )
                break

            s_tok = decoded_tokens[cursor]
            cursor += 1
            if not s_tok.is_source_setup or s_tok.step_boundary not in (
                StepBoundary.INTERMEDIATE,
                StepBoundary.FINAL,
            ):
                other_anomalies_seen = True
                anomalies.append(
                    f"Point {point_idx}: expected source token with W/E boundary marker, "
                    f"got {s_tok.raw_token!r}"
                )
                points.append(
                    ParsedPointRecord(
                        point_index=point_idx,
                        step_boundary=s_tok.step_boundary,
                        source_value=None,
                        source_slot=s_tok.slot if s_tok.is_source_setup else None,
                        source_token=s_tok,
                        measurements=measurements,
                        timestamps=timestamps,
                        is_complete=False,
                    )
                )
                break
            if s_tok.slot != schema.source_channel:
                other_anomalies_seen = True
                anomalies.append(
                    f"Point {point_idx}: source token slot {s_tok.slot} != expected "
                    f"source_channel {schema.source_channel}"
                )
                points.append(
                    ParsedPointRecord(
                        point_index=point_idx,
                        step_boundary=s_tok.step_boundary,
                        source_value=None,
                        source_slot=s_tok.slot,
                        source_token=s_tok,
                        measurements=measurements,
                        timestamps=timestamps,
                        is_complete=False,
                    )
                )
                break
            if s_tok.data_type != schema.source_type:
                other_anomalies_seen = True
                anomalies.append(
                    f"Point {point_idx}: source token dtype {s_tok.data_type} != "
                    f"{schema.source_type}"
                )
                points.append(
                    ParsedPointRecord(
                        point_index=point_idx,
                        step_boundary=s_tok.step_boundary,
                        source_value=None,
                        source_slot=s_tok.slot,
                        source_token=s_tok,
                        measurements=measurements,
                        timestamps=timestamps,
                        is_complete=False,
                    )
                )
                break

            source_tok = s_tok
            point_boundary = s_tok.step_boundary
            if s_tok.step_boundary == StepBoundary.FINAL:
                final_marker_seen = True

        source_valid = (
            source_tok is None
            or (
                source_tok.is_valid
                and not source_tok.is_sentinel_overflow
                and math.isfinite(source_tok.numeric_value)
            )
        )
        if source_tok is not None and not source_valid:
            if source_tok.is_sentinel_overflow:
                sentinel_abort_seen = True
            other_anomalies_seen = True
            anomalies.append(
                f"Point {point_idx}: invalid or non-finite sweep source coordinate "
                f"in {source_tok.raw_token!r}"
            )

        source_matches_expected = True
        if source_tok is not None and source_valid and expected_source_vals is not None:
            if point_idx < len(expected_source_vals):
                exp_val = expected_source_vals[point_idx]
                if not source_value_matches_expected_point(
                    source_tok.numeric_value,
                    exp_val,
                    source_range_code=schema.source_range_code,
                    fmt=schema.fmt,
                    explicit_tolerance=schema.source_value_tolerance,
                    source_module_type=schema.source_module_type,
                    sweep_peak_v=sweep_peak_v,
                    power_compliance_w=schema.source_power_compliance_w,
                    current_compliance_a=schema.source_current_compliance_a,
                ):
                    dac_res = source_dac_resolution_v(
                        exp_val,
                        source_range_code=schema.source_range_code,
                        source_module_type=schema.source_module_type,
                        sweep_peak_v=sweep_peak_v,
                        power_compliance_w=schema.source_power_compliance_w,
                        current_compliance_a=schema.source_current_compliance_a,
                    )
                    pt_tol_desc = (
                        f"tol={schema.source_value_tolerance:g}"
                        if schema.source_value_tolerance is not None
                        else f"dac_res={dac_res:g}"
                    )
                    source_matches_expected = False
                    source_grid_mismatch_seen = True
                    source_grid_mismatch_count += 1
                    if source_grid_mismatch_count <= 10:
                        anomalies.append(
                            f"Point {point_idx}: returned source coordinate "
                            f"{source_tok.numeric_value:g} disagrees with expected "
                            f"{exp_val:g} ({pt_tol_desc})"
                        )
            else:
                source_matches_expected = False
                source_grid_mismatch_seen = True
                source_grid_mismatch_count += 1
                if source_grid_mismatch_count <= 10:
                    anomalies.append(
                        f"Point {point_idx}: returned source coordinate beyond expected "
                        f"grid length {len(expected_source_vals)}"
                    )

        points.append(
            ParsedPointRecord(
                point_index=point_idx,
                step_boundary=point_boundary,
                source_value=(
                    source_tok.numeric_value
                    if (source_tok is not None and source_valid)
                    else None
                ),
                source_slot=source_tok.slot if source_tok else None,
                source_token=source_tok,
                measurements=measurements,
                timestamps=timestamps,
                is_complete=(source_valid and source_matches_expected and point_ts_valid),
                source_matches_expected=source_matches_expected,
            )
        )
        point_idx += 1

        if final_marker_seen:
            if cursor < n_toks:
                other_anomalies_seen = True
                anomalies.append(
                    f"Unexpected trailing tokens after final E marker ({n_toks - cursor} extra)"
                )
            break

    # Enforce strict monotonic branch progression on distinct commanded steps.
    if expected_source_vals is not None and len(points) >= 2:
        for idx in range(min(len(points), len(expected_source_vals)) - 1):
            if schema.sweep_mode.is_double and idx == schema.steps - 1:
                continue
            sv0 = points[idx].source_value
            sv1 = points[idx + 1].source_value
            if sv0 is None or sv1 is None:
                continue
            d_exp = expected_source_vals[idx + 1] - expected_source_vals[idx]
            d_act = sv1 - sv0
            if (d_exp > 1e-12 and not (d_act > 0.0)) or (
                d_exp < -1e-12 and not (d_act < 0.0)
            ):
                source_grid_mismatch_seen = True
                source_grid_mismatch_count += 1
                if source_grid_mismatch_count <= 10:
                    direction = "increasing" if d_exp > 0.0 else "decreasing"
                    anomalies.append(
                        f"Point {idx + 1}: non-monotonic or flat source coordinate "
                        f"{sv1:g} after {sv0:g} (expected strictly {direction})"
                    )
                points[idx + 1] = replace(
                    points[idx + 1],
                    is_complete=False,
                    source_matches_expected=False,
                )

    if source_grid_mismatch_count > 10:
        anomalies.append(
            f"... ({source_grid_mismatch_count} total source coordinate mismatches)"
        )

    # Verify point count and marker completeness.
    incomplete_reason: str | None = None
    if sentinel_abort_seen:
        incomplete_reason = "auto_aborted_sentinel"
        anomalies.append("Sentinel overflow/auto-abort reading (199.999E+99) encountered")
    elif other_anomalies_seen:
        incomplete_reason = "protocol_anomaly"
    elif len(points) != schema.expected_points:
        incomplete_reason = (
            "source_grid_mismatch" if source_grid_mismatch_seen else "point_count_mismatch"
        )
        anomalies.append(
            f"Expected {schema.expected_points} sweep points, parsed {len(points)}"
        )
    elif schema.fmt_mode == 1 and not final_marker_seen:
        incomplete_reason = "missing_final_marker"
        anomalies.append("Sweep ended without final 'E' source boundary marker")
    elif unverifiable_grid_resolution:
        incomplete_reason = "unverifiable_source_grid_resolution"
    elif source_grid_mismatch_seen:
        incomplete_reason = "source_grid_mismatch"
    elif anomalies:
        incomplete_reason = "protocol_anomaly"
    elif not all(p.is_complete for p in points):
        incomplete_reason = "truncated_point"

    is_complete = incomplete_reason is None and len(anomalies) == 0
    return ParsedSweepResult(
        schema=schema,
        raw_text=raw_text,
        points=tuple(points),
        is_complete=is_complete,
        incomplete_reason=incomplete_reason,
        anomalies=tuple(anomalies),
        total_tokens_parsed=len(decoded_tokens),
        raw_tokens=tuple(raw_segments),
        raw_bytes=raw_bytes,
        abort_salvage_framing=bool(allow_abort_trailing_comma),
    )
