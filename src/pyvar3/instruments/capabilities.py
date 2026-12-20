"""Instrument family and per-slot SMU capability models.

Grounded in Keysight E5260/E5270 Programming Guide (E5260-90010, Ed. 4),
Tables 4-1 through 4-7, and the E5270B Data Sheet (5989-1355EN).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
from typing import Any


def _strict_bool(value: Any, *, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a bool, got {value!r}")
    return value


class InstrumentFamily(str, Enum):
    """Supported parametric analyzer mainframe families."""

    E5270B = "E5270B"
    B1500 = "B1500"


MAX_SWEEP_STEPS_BY_FAMILY: dict[InstrumentFamily, int] = {
    InstrumentFamily.E5270B: 1001,  # E5260-90010 p. 4-148: WV step 1 to 1001
    InstrumentFamily.B1500: 10001,
}


def max_sweep_steps_for_family(family: InstrumentFamily) -> int:
    """Return the documented maximum staircase sweep steps (`WV` `step`) per mainframe family."""
    return MAX_SWEEP_STEPS_BY_FAMILY[family]


class SMUModuleType(str, Enum):
    """Supported SMU module types across E5270B and B1500 mainframes."""

    E5281B = "E5281B"  # MPSMU (100 V, 100 mA, 1 nA min range)
    E5287A = "E5287A"  # HRSMU (100 V, 100 mA, 10 pA min; 1 pA requires E5288A ASU)
    E5280B = "E5280B"  # HPSMU (200 V, 1 A, 2 slots, 1 nA min range)
    B1517A = "B1517A"  # B1500 HRSMU (100 V, 100 mA, 10 pA min; 1 pA requires ASU)
    B1511B = "B1511B"  # B1500 MPSMU (100 V, 100 mA, 1 nA min; 1/10/100 pA require ASU)
    B1510A = "B1510A"  # B1500 HPSMU (200 V, 1 A, 1 nA min range)
    UNKNOWN = "UNKNOWN"


class ADCType(IntEnum):
    """E5270B / B1500 A/D converter selector (`AAD` command)."""

    HSADC = 0
    HRADC = 1


class SweepMode(IntEnum):
    """Staircase sweep mode (`WV` / `WI` command parameter)."""

    LINEAR_SINGLE = 1
    LOG_SINGLE = 2
    LINEAR_DOUBLE = 3
    LOG_DOUBLE = 4

    @property
    def is_log(self) -> bool:
        return self in (SweepMode.LOG_SINGLE, SweepMode.LOG_DOUBLE)

    @property
    def is_double(self) -> bool:
        return self in (SweepMode.LINEAR_DOUBLE, SweepMode.LOG_DOUBLE)

    @property
    def branch_multiplier(self) -> int:
        return 2 if self.is_double else 1


# Voltage range code -> nominal full-scale magnitude in volts (Table 4-2 / 4-4).
VOLTAGE_RANGE_FULLSCALE_V: dict[int, float] = {
    5: 0.5,
    11: 2.0,
    20: 2.0,
    50: 5.0,
    12: 20.0,
    200: 20.0,
    13: 40.0,
    400: 40.0,
    14: 100.0,
    1000: 100.0,
    15: 200.0,
    2000: 200.0,
}

# Voltage range full-scale -> setting resolution in volts (Table 4-6).
VOLTAGE_RESOLUTION_BY_FULLSCALE_V: tuple[tuple[float, float], ...] = (
    (0.5, 25e-6),
    (2.0, 100e-6),
    (5.0, 250e-6),
    (20.0, 1e-3),
    (40.0, 2e-3),
    (100.0, 5e-3),
    (200.0, 10e-3),
)

_STD_100V_V_RESOLUTIONS: tuple[tuple[float, float], ...] = (
    (0.5, 25e-6),
    (2.0, 100e-6),
    (5.0, 250e-6),
    (20.0, 1e-3),
    (40.0, 2e-3),
    (100.0, 5e-3),
)
_HPSMU_200V_V_RESOLUTIONS: tuple[tuple[float, float], ...] = (
    (2.0, 100e-6),
    (20.0, 1e-3),
    (40.0, 2e-3),
    (100.0, 5e-3),
    (200.0, 10e-3),
)
VOLTAGE_RESOLUTIONS_BY_MODULE: dict[SMUModuleType, tuple[tuple[float, float], ...]] = {
    SMUModuleType.E5281B: _STD_100V_V_RESOLUTIONS,
    SMUModuleType.E5287A: _STD_100V_V_RESOLUTIONS,
    SMUModuleType.B1511B: _STD_100V_V_RESOLUTIONS,
    SMUModuleType.B1517A: _STD_100V_V_RESOLUTIONS,
    SMUModuleType.E5280B: _HPSMU_200V_V_RESOLUTIONS,
    SMUModuleType.B1510A: _HPSMU_200V_V_RESOLUTIONS,
}


def opposite_polarity_compliance_allowance_a(covering_range_a: float) -> float:
    """Return opposite-polarity compliance allowance (A) per Keysight 9018-01855 pp. 6-9–6-10."""
    if (
        isinstance(covering_range_a, bool)
        or not isinstance(covering_range_a, (int, float))
        or not math.isfinite(float(covering_range_a))
        or float(covering_range_a) <= 0.0
    ):
        raise ValueError(f"covering_range_a must be finite > 0, got {covering_range_a!r}")
    rng = float(covering_range_a)
    # 1 pA .. 10 nA ranges -> +12% of range; 100 nA .. 1 A ranges -> +2.5% of range.
    pct = 0.12 if rng <= 10e-9 * (1.0 + 1e-12) else 0.025
    return pct * rng


def worst_case_compliance_current_a(
    abs_current_a: float,
    *,
    min_range_a: float = 1e-12,
) -> float:
    """Return worst-case opposite-polarity compliance ceiling (A) across standard I ranges."""
    if (
        isinstance(abs_current_a, bool)
        or not isinstance(abs_current_a, (int, float))
        or not math.isfinite(float(abs_current_a))
        or float(abs_current_a) <= 0.0
    ):
        raise ValueError(f"abs_current_a must be finite > 0, got {abs_current_a!r}")
    req = float(abs_current_a)
    for fs in sorted(CURRENT_RANGE_FULLSCALE_A.values()):
        if fs < min_range_a * (1.0 - 1e-12):
            continue
        if req <= fs * (1.0 + 1e-12):
            return req + opposite_polarity_compliance_allowance_a(fs)
    max_fs = max(CURRENT_RANGE_FULLSCALE_A.values())
    return req + opposite_polarity_compliance_allowance_a(max_fs)


def voltage_resolutions_for_module(
    module_type: SMUModuleType | str | None,
) -> tuple[tuple[float, float], ...] | None:
    """Return ordered ``(full_scale_v, resolution_v)`` DAC table for ``module_type``."""
    if module_type is None:
        return None
    mod = (
        module_type
        if isinstance(module_type, SMUModuleType)
        else SMUModuleType(str(module_type))
    )
    return VOLTAGE_RESOLUTIONS_BY_MODULE.get(mod)


def max_current_for_output_range(
    module_type: SMUModuleType | str | None,
    output_range_v: float,
) -> float | None:
    """Return Table 4-6 maximum current (A) for a module's voltage output range."""
    if module_type is None:
        return None
    mod = (
        module_type
        if isinstance(module_type, SMUModuleType)
        else SMUModuleType(str(module_type))
    )
    if mod == SMUModuleType.UNKNOWN:
        return None
    rv = abs(float(output_range_v))
    if mod in (SMUModuleType.E5280B, SMUModuleType.B1510A):
        if rv <= 20.0:
            return 1.0
        if rv <= 40.0:
            return 0.5
        if rv <= 100.0:
            return 0.125
        return 0.05
    if rv <= 20.0:
        return 0.1
    if rv <= 40.0:
        return 0.05
    return 0.02


def normal_voltage_range_fullscale_v(
    abs_peak_v: float,
    *,
    source_range_code: int = 0,
    source_module_type: SMUModuleType | str | None = None,
    conservative_unknown_auto: bool = False,
) -> tuple[float, float]:
    """Return normal ``(full_scale_v, dac_resolution_v)`` covering ``abs_peak_v``."""
    range_floor_v = (
        VOLTAGE_RANGE_FULLSCALE_V.get(abs(source_range_code), 0.0)
        if source_range_code != 0
        else 0.0
    )
    eff_v = max(abs(float(abs_peak_v)), range_floor_v)
    table = voltage_resolutions_for_module(source_module_type)
    if table is None:
        if abs(source_range_code) in (5, 50):
            table = VOLTAGE_RESOLUTIONS_BY_MODULE[SMUModuleType.E5281B]
        elif source_range_code == 0 and conservative_unknown_auto:
            table = VOLTAGE_RESOLUTIONS_BY_MODULE[SMUModuleType.E5280B]
        else:
            table = VOLTAGE_RESOLUTION_BY_FULLSCALE_V
    for full_scale, res in table:
        if eff_v <= full_scale:
            return full_scale, res
    return table[-1]

# Current range code (magnitude) -> nominal full-scale magnitude in amps (Table 4-3 / 4-5).
CURRENT_RANGE_FULLSCALE_A: dict[int, float] = {
    8: 1e-12,   # 1 pA (E5287A / B1517A / B1511B + verified ASU only)
    9: 10e-12,  # 10 pA (HRSMU; or B1511B + verified ASU)
    10: 100e-12,  # 100 pA (HRSMU; or B1511B + verified ASU)
    11: 1e-9,
    12: 10e-9,
    13: 100e-9,
    14: 1e-6,
    15: 10e-6,
    16: 100e-6,
    17: 1e-3,
    18: 10e-3,
    19: 100e-3,
    20: 1.0,    # 1 A (HPSMU) or 200 mA (E5291A)
}

_STD_100V_V_SRC = frozenset({0, 5, 11, 20, 50, 12, 200, 13, 400, 14, 1000})
_STD_100V_V_MEAS = _STD_100V_V_SRC | frozenset({-c for c in _STD_100V_V_SRC if c > 0})
_HPSMU_200V_V_SRC = frozenset({0, 11, 20, 12, 200, 13, 400, 14, 1000, 15, 2000})
_HPSMU_200V_V_MEAS = _HPSMU_200V_V_SRC | frozenset({-c for c in _HPSMU_200V_V_SRC if c > 0})

_MPSMU_I_SRC = frozenset(range(11, 20)) | {0}        # 0, 11..19 (1 nA .. 100 mA)
_HRSMU_NO_ASU_I_SRC = frozenset(range(9, 20)) | {0}  # 0, 9..19 (10 pA .. 100 mA)
_HRSMU_ASU_I_SRC = frozenset(range(8, 20)) | {0}     # 0, 8..19 (1 pA .. 100 mA)
_HPSMU_I_SRC = frozenset(range(11, 21)) | {0}        # 0, 11..20 (1 nA .. 1 A)


def _with_fixed(codes: frozenset[int]) -> frozenset[int]:
    return codes | frozenset({-c for c in codes if c > 0})


EXPECTED_SLOT_SPAN_BY_MODULE: dict[SMUModuleType, int] = {
    SMUModuleType.E5281B: 1,
    SMUModuleType.E5287A: 1,
    SMUModuleType.E5280B: 2,
    SMUModuleType.B1517A: 1,
    SMUModuleType.B1511B: 1,
    SMUModuleType.B1510A: 2,
}
_E5280B_VALID_PRIMARY_SLOTS: frozenset[int] = frozenset({2, 3, 4, 6, 7, 8})


@dataclass(frozen=True)
class SMUSlotCapability:
    """Electrical, ranging, and compliance capability of one physical SMU slot."""

    slot: int
    module_type: SMUModuleType
    revision: str
    max_voltage_v: float
    max_power_w: float
    valid_v_source_ranges: frozenset[int]
    valid_v_meas_ranges: frozenset[int]
    valid_i_source_ranges: frozenset[int]
    valid_i_meas_ranges: frozenset[int]
    has_verified_asu: bool = False
    supports_hsadc: bool = True
    supports_hradc: bool = True
    slot_span: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.slot, bool)
            or not isinstance(self.slot, int)
            or not (1 <= self.slot <= 10)
        ):
            raise ValueError(f"SMU slot must be between 1 and 10, got {self.slot!r}")
        expected_span = EXPECTED_SLOT_SPAN_BY_MODULE.get(self.module_type)
        if self.slot_span is None:
            object.__setattr__(
                self,
                "slot_span",
                expected_span if expected_span is not None else 1,
            )
        else:
            if (
                isinstance(self.slot_span, bool)
                or not isinstance(self.slot_span, int)
                or self.slot_span < 1
            ):
                raise ValueError(
                    f"slot_span must be a positive integer, got {self.slot_span!r}"
                )
            if expected_span is not None and self.slot_span != expected_span:
                raise ValueError(
                    f"{self.module_type.value} requires slot_span={expected_span}, "
                    f"got {self.slot_span}"
                )
        if (
            self.module_type == SMUModuleType.E5280B
            and self.slot not in _E5280B_VALID_PRIMARY_SLOTS
        ):
            raise ValueError(
                f"E5280B occupies 2 slots and cannot use primary channel {self.slot}"
            )
        if self.module_type == SMUModuleType.B1510A and not (1 <= self.slot <= 9):
            raise ValueError(
                f"B1510A occupies 2 slots and cannot use primary channel {self.slot}"
            )

    @property
    def occupied_slots(self) -> tuple[int, ...]:
        """Return physical slots claimed by this module (including dual-slot HPSMUs)."""
        span = self.slot_span if self.slot_span is not None else 1
        if self.module_type == SMUModuleType.E5280B:
            # Keysight E5260/E5270 User's Guide (9018-01855 p. 36): higher slot is channel number.
            return (self.slot - 1, self.slot)
        if self.module_type == SMUModuleType.B1510A:
            # Keysight B1500 Programming Guide (9018-01851): lower slot is channel number.
            return (self.slot, self.slot + 1)
        if span == 1:
            return (self.slot,)
        return tuple(range(self.slot, self.slot + span))

    def max_icomp_for_voltage(
        self,
        abs_voltage_v: float,
        *,
        output_range_v: float | None = None,
    ) -> float:
        """Return max allowed current compliance (A) per Keysight Table 4-6.

        - 100 V MPSMU/HRSMU (`E5281B`, `E5287A`, `B1511B`, `B1517A`): derates by actual
          output voltage (`<=20V -> 100mA`, `<=40V -> 50mA`, `<=100V -> 20mA`) regardless
          of the selected output range.
        - 200 V HPSMU (`E5280B`, `B1510A`): derates by the selected output range actually
          used (`max(abs_voltage_v, output_range_v)`).
        """
        if (
            isinstance(abs_voltage_v, bool)
            or not isinstance(abs_voltage_v, (int, float))
            or not math.isfinite(float(abs_voltage_v))
            or abs_voltage_v < 0
        ):
            raise ValueError("abs_voltage_v must be non-negative")
        if abs_voltage_v > self.max_voltage_v:
            raise ValueError(
                f"Voltage {abs_voltage_v} V exceeds {self.module_type.value} limit "
                f"{self.max_voltage_v} V"
            )
        if output_range_v is not None:
            if (
                isinstance(output_range_v, bool)
                or not isinstance(output_range_v, (int, float))
                or not math.isfinite(float(output_range_v))
                or output_range_v < 0
            ):
                raise ValueError("output_range_v must be non-negative")
            if output_range_v > self.max_voltage_v:
                raise ValueError(
                    f"Output range {output_range_v} V exceeds {self.module_type.value} limit "
                    f"{self.max_voltage_v} V"
                )
        if self.module_type in (SMUModuleType.E5280B, SMUModuleType.B1510A):
            eff_v = max(float(abs_voltage_v), float(output_range_v or 0.0))
            if eff_v <= 20.0:
                hw_limit = 1.0
            elif eff_v <= 40.0:
                hw_limit = 0.5
            elif eff_v <= 100.0:
                hw_limit = 0.125
            else:
                hw_limit = 0.05
        else:
            # E5281B, E5287A, B1517A, B1511B (Table 4-6 actual voltage axis)
            if abs_voltage_v <= 20.0:
                hw_limit = 0.1
            elif abs_voltage_v <= 40.0:
                hw_limit = 0.05
            else:
                hw_limit = 0.02
        source_caps = [
            CURRENT_RANGE_FULLSCALE_A[c]
            for c in self.valid_i_source_ranges
            if c > 0 and c in CURRENT_RANGE_FULLSCALE_A
        ]
        capped = min(hw_limit, max(source_caps)) if source_caps else hw_limit
        if float(abs_voltage_v) > 0.0:
            capped = min(capped, float(self.max_power_w) / float(abs_voltage_v))
        return capped

    def covering_current_range_a(self, abs_current_a: float) -> float:
        """Return lowest supported source current range full-scale covering ``abs_current_a``."""
        if (
            isinstance(abs_current_a, bool)
            or not isinstance(abs_current_a, (int, float))
            or not math.isfinite(float(abs_current_a))
            or float(abs_current_a) <= 0.0
        ):
            raise ValueError(f"abs_current_a must be finite > 0, got {abs_current_a!r}")
        req = float(abs_current_a)
        candidates = sorted(
            CURRENT_RANGE_FULLSCALE_A[code]
            for code in self.valid_i_source_ranges
            if code > 0 and code in CURRENT_RANGE_FULLSCALE_A
        )
        if not candidates:
            raise ValueError(
                f"Slot {self.slot} ({self.module_type.value}) has no positive current source ranges"
            )
        for fs in candidates:
            if req <= fs * (1.0 + 1e-12):
                return fs
        return candidates[-1]

    def opposite_polarity_compliance_a(self, abs_current_a: float) -> float:
        """Return worst-case opposite-polarity compliance magnitude (A) for this slot."""
        req = float(abs_current_a)
        cov = self.covering_current_range_a(req)
        return req + opposite_polarity_compliance_allowance_a(cov)

    def voltage_resolution_v(
        self,
        abs_voltage_v: float,
        *,
        source_range_code: int = 0,
    ) -> float:
        """Return voltage DAC resolution (V) for the supported range covering ``abs_voltage_v``."""
        supported_fs = {
            VOLTAGE_RANGE_FULLSCALE_V[code]
            for code in self.valid_v_source_ranges
            if code > 0 and code in VOLTAGE_RANGE_FULLSCALE_V
        }
        range_floor_v = (
            VOLTAGE_RANGE_FULLSCALE_V.get(abs(source_range_code), 0.0)
            if source_range_code != 0
            else 0.0
        )
        eff_v = max(abs(float(abs_voltage_v)), range_floor_v)
        for full_scale, res in VOLTAGE_RESOLUTION_BY_FULLSCALE_V:
            if full_scale > self.max_voltage_v:
                break
            if supported_fs and full_scale not in supported_fs:
                continue
            if eff_v <= full_scale:
                return res
        raise ValueError(
            f"Voltage {eff_v} V exceeds {self.module_type.value} limit "
            f"{self.max_voltage_v} V"
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "slot": self.slot,
            "module_type": self.module_type.value,
            "revision": self.revision,
            "max_voltage_v": self.max_voltage_v,
            "max_power_w": self.max_power_w,
            "has_verified_asu": self.has_verified_asu,
            "supports_hsadc": self.supports_hsadc,
            "supports_hradc": self.supports_hradc,
            "slot_span": self.slot_span,
        }
        canon: SMUSlotCapability | None = None
        if self.module_type != SMUModuleType.UNKNOWN:
            try:
                canon = build_slot_capability(
                    self.slot,
                    self.module_type,
                    revision=self.revision,
                    has_verified_asu=self.has_verified_asu,
                )
            except ValueError:
                canon = None
        for attr in (
            "valid_v_source_ranges",
            "valid_v_meas_ranges",
            "valid_i_source_ranges",
            "valid_i_meas_ranges",
        ):
            cur_rngs = getattr(self, attr)
            if canon is None or frozenset(cur_rngs) != getattr(canon, attr):
                data[attr] = sorted(cur_rngs)
        return data


def build_slot_capability(
    slot: int,
    module_type: SMUModuleType,
    revision: str = "",
    *,
    has_verified_asu: bool = False,
) -> SMUSlotCapability:
    """Construct a validated SMUSlotCapability for a known module type."""
    has_verified_asu = _strict_bool(has_verified_asu, field_name="has_verified_asu")
    if not (1 <= slot <= 10):
        raise ValueError(f"SMU slot must be between 1 and 10, got {slot}")

    if module_type == SMUModuleType.E5281B:
        return SMUSlotCapability(
            slot=slot,
            module_type=module_type,
            revision=revision,
            max_voltage_v=100.0,
            max_power_w=2.0,
            valid_v_source_ranges=_STD_100V_V_SRC,
            valid_v_meas_ranges=_STD_100V_V_MEAS,
            valid_i_source_ranges=_MPSMU_I_SRC,
            valid_i_meas_ranges=_with_fixed(_MPSMU_I_SRC),
            has_verified_asu=False,
        )
    if module_type == SMUModuleType.E5287A:
        i_src = _HRSMU_ASU_I_SRC if has_verified_asu else _HRSMU_NO_ASU_I_SRC
        return SMUSlotCapability(
            slot=slot,
            module_type=module_type,
            revision=revision,
            max_voltage_v=100.0,
            max_power_w=2.0,
            valid_v_source_ranges=_STD_100V_V_SRC,
            valid_v_meas_ranges=_STD_100V_V_MEAS,
            valid_i_source_ranges=i_src,
            valid_i_meas_ranges=_with_fixed(i_src),
            has_verified_asu=has_verified_asu,
        )
    if module_type == SMUModuleType.E5280B:
        if slot not in (2, 3, 4, 6, 7, 8):
            raise ValueError(f"E5280B occupies 2 slots and cannot use primary channel {slot}")
        return SMUSlotCapability(
            slot=slot,
            module_type=module_type,
            revision=revision,
            max_voltage_v=200.0,
            max_power_w=20.0,
            valid_v_source_ranges=_HPSMU_200V_V_SRC,
            valid_v_meas_ranges=_HPSMU_200V_V_MEAS,
            valid_i_source_ranges=_HPSMU_I_SRC,
            valid_i_meas_ranges=_with_fixed(_HPSMU_I_SRC),
            has_verified_asu=False,
            slot_span=2,
        )
    if module_type == SMUModuleType.B1517A:
        i_src = _HRSMU_ASU_I_SRC if has_verified_asu else _HRSMU_NO_ASU_I_SRC
        return SMUSlotCapability(
            slot=slot,
            module_type=module_type,
            revision=revision,
            max_voltage_v=100.0,
            max_power_w=2.0,
            valid_v_source_ranges=_STD_100V_V_SRC,
            valid_v_meas_ranges=_STD_100V_V_MEAS,
            valid_i_source_ranges=i_src,
            valid_i_meas_ranges=_with_fixed(i_src),
            has_verified_asu=has_verified_asu,
        )
    if module_type == SMUModuleType.B1511B:
        i_src = _HRSMU_ASU_I_SRC if has_verified_asu else _MPSMU_I_SRC
        return SMUSlotCapability(
            slot=slot,
            module_type=module_type,
            revision=revision,
            max_voltage_v=100.0,
            max_power_w=2.0,
            valid_v_source_ranges=_STD_100V_V_SRC,
            valid_v_meas_ranges=_STD_100V_V_MEAS,
            valid_i_source_ranges=i_src,
            valid_i_meas_ranges=_with_fixed(i_src),
            has_verified_asu=has_verified_asu,
        )
    if module_type == SMUModuleType.B1510A:
        if not (1 <= slot <= 9):
            raise ValueError(f"B1510A occupies 2 slots and cannot use primary channel {slot}")
        return SMUSlotCapability(
            slot=slot,
            module_type=module_type,
            revision=revision,
            max_voltage_v=200.0,
            max_power_w=20.0,
            valid_v_source_ranges=_HPSMU_200V_V_SRC,
            valid_v_meas_ranges=_HPSMU_200V_V_MEAS,
            valid_i_source_ranges=_HPSMU_I_SRC,
            valid_i_meas_ranges=_with_fixed(_HPSMU_I_SRC),
            has_verified_asu=False,
            slot_span=2,
        )
    raise ValueError(f"Unsupported or unknown SMU module type: {module_type}")


_UNT_TOKEN_RE = re.compile(r"^\s*([^,;]*?)\s*,\s*([^,;]*?)\s*$")


def _normalize_module_type(model_token: str) -> SMUModuleType | None:
    token = model_token.strip().upper()
    if not token or token in {"0", "NONE", "EMPTY", "N/A"}:
        return None
    for member in SMUModuleType:
        if token == member.value or token.startswith(member.value):
            return member
    return SMUModuleType.UNKNOWN


ASU_ELIGIBLE_MODULE_TYPES: frozenset[SMUModuleType] = frozenset(
    {
        SMUModuleType.E5287A,
        SMUModuleType.B1517A,
        SMUModuleType.B1511B,
    }
)

FAMILY_COMPATIBLE_MODULE_TYPES: dict[InstrumentFamily, frozenset[SMUModuleType]] = {
    InstrumentFamily.E5270B: frozenset(
        {
            SMUModuleType.E5281B,
            SMUModuleType.E5287A,
            SMUModuleType.E5280B,
        }
    ),
    InstrumentFamily.B1500: frozenset(
        {
            SMUModuleType.B1517A,
            SMUModuleType.B1511B,
            SMUModuleType.B1510A,
        }
    ),
}


def expected_slots_for_mainframe(family: InstrumentFamily, model: str = "") -> int:
    """Return physical slot count for ``(family, model)``."""
    if family == InstrumentFamily.B1500:
        return 10
    model_upper = model.upper()
    if "E5262" in model_upper or "E5263" in model_upper:
        return 2
    return 8


def validate_slot_footprints(
    slots: dict[int, SMUSlotCapability],
    *,
    family: InstrumentFamily,
    max_slots: int,
    unsupported_slots: dict[int, str] | None = None,
) -> None:
    """Validate that no two installed modules overlap on physical mainframe slots."""
    claimed_by: dict[int, tuple[int, str]] = {}
    for slot_num, cap in sorted(slots.items()):
        expected_span = EXPECTED_SLOT_SPAN_BY_MODULE.get(cap.module_type)
        if expected_span is not None and cap.slot_span != expected_span:
            raise ValueError(
                f"{cap.module_type.value} in channel {slot_num} requires "
                f"slot_span={expected_span}, got {cap.slot_span}"
            )
        if (
            cap.module_type == SMUModuleType.E5280B
            and slot_num not in _E5280B_VALID_PRIMARY_SLOTS
        ):
            raise ValueError(
                f"E5280B occupies 2 slots and cannot use primary channel {slot_num}"
            )
        if cap.module_type == SMUModuleType.B1510A and not (1 <= slot_num <= 9):
            raise ValueError(
                f"B1510A occupies 2 slots and cannot use primary channel {slot_num}"
            )
        for phys_slot in cap.occupied_slots:
            if not (1 <= phys_slot <= max_slots):
                raise ValueError(
                    f"{cap.module_type.value} in channel {slot_num} occupies physical slot "
                    f"{phys_slot}, outside {family.value} frame range 1..{max_slots}"
                )
            if phys_slot in claimed_by:
                prev_slot, prev_label = claimed_by[phys_slot]
                raise ValueError(
                    f"Physical slot {phys_slot} overlap: {prev_label} (channel {prev_slot}) "
                    f"conflicts with {cap.module_type.value} (channel {slot_num})"
                )
            claimed_by[phys_slot] = (slot_num, cap.module_type.value)

    if unsupported_slots:
        for u_slot, u_name in sorted(unsupported_slots.items()):
            if u_slot in claimed_by:
                prev_slot, prev_label = claimed_by[u_slot]
                raise ValueError(
                    f"Physical slot {u_slot} overlap: {prev_label} (channel {prev_slot}) "
                    f"conflicts with {u_name} (slot {u_slot})"
                )


def validate_slot_capability(
    cap: SMUSlotCapability,
    *,
    slot_label: str | None = None,
) -> SMUSlotCapability:
    """Validate an SMUSlotCapability against canonical hardware limits and ASU rules."""
    label = slot_label or f"Slot {getattr(cap, 'slot', '?')}"
    if not isinstance(cap, SMUSlotCapability):
        raise ValueError(f"{label} must be SMUSlotCapability, got {type(cap).__name__}")
    if not isinstance(cap.module_type, SMUModuleType) or cap.module_type == SMUModuleType.UNKNOWN:
        raise ValueError(f"{label} has unsupported or unknown module_type {cap.module_type!r}")
    _strict_bool(cap.has_verified_asu, field_name=f"{label}.has_verified_asu")
    _strict_bool(cap.supports_hsadc, field_name=f"{label}.supports_hsadc")
    _strict_bool(cap.supports_hradc, field_name=f"{label}.supports_hradc")
    if cap.has_verified_asu and cap.module_type not in ASU_ELIGIBLE_MODULE_TYPES:
        raise ValueError(
            f"ASU cannot be attached to {cap.module_type.value} in slot {cap.slot}"
        )
    canon = build_slot_capability(
        cap.slot,
        cap.module_type,
        revision=cap.revision,
        has_verified_asu=cap.has_verified_asu,
    )
    if (
        isinstance(cap.max_voltage_v, bool)
        or not isinstance(cap.max_voltage_v, (int, float))
        or not math.isfinite(float(cap.max_voltage_v))
        or float(cap.max_voltage_v) <= 0.0
        or float(cap.max_voltage_v) > canon.max_voltage_v
    ):
        raise ValueError(
            f"{label} ({cap.module_type.value}) max_voltage_v={cap.max_voltage_v!r} "
            f"exceeds canonical limit {canon.max_voltage_v} V"
        )
    if (
        isinstance(cap.max_power_w, bool)
        or not isinstance(cap.max_power_w, (int, float))
        or not math.isfinite(float(cap.max_power_w))
        or float(cap.max_power_w) <= 0.0
        or float(cap.max_power_w) > canon.max_power_w
    ):
        raise ValueError(
            f"{label} ({cap.module_type.value}) max_power_w={cap.max_power_w!r} "
            f"exceeds canonical limit {canon.max_power_w} W"
        )
    if cap.supports_hsadc and not canon.supports_hsadc:
        raise ValueError(
            f"{label} ({cap.module_type.value}) advertises unsupported HSADC capability"
        )
    if cap.supports_hradc and not canon.supports_hradc:
        raise ValueError(
            f"{label} ({cap.module_type.value}) advertises unsupported HRADC capability"
        )
    intersected_ranges: dict[str, frozenset[int]] = {}
    for attr in (
        "valid_v_source_ranges",
        "valid_v_meas_ranges",
        "valid_i_source_ranges",
        "valid_i_meas_ranges",
    ):
        raw_rngs = getattr(cap, attr)
        canon_rngs = getattr(canon, attr)
        if not isinstance(raw_rngs, (set, frozenset)) or any(
            isinstance(code, bool) or not isinstance(code, int) for code in raw_rngs
        ):
            raise ValueError(f"{label} {attr} must contain only integer range codes")
        extra = sorted(raw_rngs - canon_rngs)
        if extra:
            raise ValueError(
                f"{label} ({cap.module_type.value}, has_verified_asu={cap.has_verified_asu}) "
                f"{attr} contains unsupported range code(s) {extra}"
            )
        intersected_ranges[attr] = frozenset(raw_rngs) & canon_rngs
    return SMUSlotCapability(
        slot=cap.slot,
        module_type=cap.module_type,
        revision=cap.revision,
        max_voltage_v=float(cap.max_voltage_v),
        max_power_w=float(cap.max_power_w),
        valid_v_source_ranges=intersected_ranges["valid_v_source_ranges"],
        valid_v_meas_ranges=intersected_ranges["valid_v_meas_ranges"],
        valid_i_source_ranges=intersected_ranges["valid_i_source_ranges"],
        valid_i_meas_ranges=intersected_ranges["valid_i_meas_ranges"],
        has_verified_asu=cap.has_verified_asu,
        supports_hsadc=cap.supports_hsadc and canon.supports_hsadc,
        supports_hradc=cap.supports_hradc and canon.supports_hradc,
        slot_span=canon.slot_span,
    )


def validate_manual_slots(
    manual_slots: dict[int, SMUSlotCapability],
    *,
    family: InstrumentFamily,
    expected_slots: int | None,
    asu_slots: frozenset[int] = frozenset(),
) -> dict[int, SMUSlotCapability]:
    """Validate ``manual_slots`` against mainframe bounds, module family, and ASU rules."""
    if not manual_slots:
        raise ValueError("manual_slots fallback must define at least one SMU slot")

    max_slots = (
        expected_slots
        if expected_slots is not None
        else (10 if family == InstrumentFamily.B1500 else 8)
    )
    compatible = FAMILY_COMPATIBLE_MODULE_TYPES[family]
    resolved_manual: dict[int, SMUSlotCapability] = {}
    for slot_num, cap in sorted(manual_slots.items()):
        if isinstance(slot_num, bool) or not isinstance(slot_num, int):
            raise ValueError(f"Manual slot key must be an integer, got {slot_num!r}")
        if not (1 <= slot_num <= max_slots):
            raise ValueError(
                f"Manual slot {slot_num} is outside {family.value} frame range 1..{max_slots}"
            )
        if not isinstance(cap, SMUSlotCapability):
            raise ValueError(
                f"Manual slot {slot_num} must be SMUSlotCapability, got {type(cap).__name__}"
            )
        if isinstance(cap.slot, bool) or cap.slot != slot_num:
            raise ValueError(
                f"Manual slot key {slot_num} does not match capability slot {cap.slot}"
            )
        if cap.module_type not in compatible:
            raise ValueError(
                f"Module {cap.module_type.value} in slot {slot_num} is incompatible with "
                f"{family.value} mainframe"
            )
        canon = validate_slot_capability(cap, slot_label=f"Manual slot {slot_num}")
        resolved_manual[slot_num] = canon

    for slot_num in sorted(asu_slots):
        cap = resolved_manual.get(slot_num)
        if cap is None:
            raise ValueError(
                f"ASU cannot be attached to empty or missing slot {slot_num}"
            )
        if cap.module_type not in ASU_ELIGIBLE_MODULE_TYPES:
            raise ValueError(
                f"ASU cannot be attached to {cap.module_type.value} in slot {slot_num}"
            )
        if not cap.has_verified_asu:
            canon_no_asu = build_slot_capability(
                slot_num,
                cap.module_type,
                revision=cap.revision,
                has_verified_asu=False,
            )
            canon_with_asu = build_slot_capability(
                slot_num,
                cap.module_type,
                revision=cap.revision,
                has_verified_asu=True,
            )
            asu_i_src_delta = (
                canon_with_asu.valid_i_source_ranges - canon_no_asu.valid_i_source_ranges
            )
            asu_i_meas_delta = (
                canon_with_asu.valid_i_meas_ranges - canon_no_asu.valid_i_meas_ranges
            )
            resolved_manual[slot_num] = replace(
                cap,
                has_verified_asu=True,
                valid_i_source_ranges=cap.valid_i_source_ranges | asu_i_src_delta,
                valid_i_meas_ranges=cap.valid_i_meas_ranges | asu_i_meas_delta,
            )
    validate_slot_footprints(resolved_manual, family=family, max_slots=max_slots)
    return resolved_manual


@dataclass(frozen=True)
class ParsedUntInventory:
    """Per-slot live hardware evidence parsed from a syntactically valid ``UNT?`` reply."""

    control_info: str
    supported_slots: dict[int, SMUSlotCapability]
    empty_slots: frozenset[int]
    unsupported_slots: dict[int, str]


def parse_unt_inventory(
    raw_unt: str,
    *,
    mode: int = 1,
    asu_slots: frozenset[int] = frozenset(),
    expected_slots: int | None = None,
    family: InstrumentFamily | None = None,
) -> ParsedUntInventory:
    """Parse ``UNT? 0`` or ``UNT? 1`` into supported, empty, and unsupported per-slot evidence.

    E5260-90010 p. 4-128:
      - ``UNT? 0`` returns slot ``model,rev`` entries (slots 1..N).
      - ``UNT? 1`` prepends ``control_part,control_rev;`` before slots 1..N.

    Preserves known SMU identities and explicit empty slots even when other slots
    contain unrecognized or non-SMU modules (for example B1520A/B1530A).
    """
    stripped = raw_unt.strip()
    if not stripped:
        raise ValueError("Empty UNT? response")

    entries = [part for part in stripped.split(";")]
    control_info = ""
    if mode == 1:
        if len(entries) < 2:
            raise ValueError(f"Malformed UNT? 1 response (missing control unit/slots): {raw_unt!r}")
        control_info = entries[0].strip()
        slot_entries = entries[1:]
    elif mode == 0:
        slot_entries = entries
    else:
        raise ValueError(f"UNT? mode must be 0 or 1, got {mode}")

    if expected_slots is not None and len(slot_entries) != expected_slots:
        raise ValueError(
            f"Unexpected slot count ({len(slot_entries)}, expected {expected_slots}) "
            f"in UNT? response: {raw_unt!r}"
        )
    if len(slot_entries) > 10:
        raise ValueError(
            f"Unexpected slot count ({len(slot_entries)}) in UNT? response: {raw_unt!r}"
        )

    supported_slots: dict[int, SMUSlotCapability] = {}
    empty_slots: set[int] = set()
    unsupported_slots: dict[int, str] = {}
    for idx, entry in enumerate(slot_entries, start=1):
        match = _UNT_TOKEN_RE.match(entry)
        if not match:
            raise ValueError(f"Malformed UNT? slot {idx} entry {entry!r} in {raw_unt!r}")
        model_str, rev_str = match.group(1).strip(), match.group(2).strip()
        mod_type = _normalize_module_type(model_str)
        if mod_type is None:
            empty_slots.add(idx)
            continue
        if mod_type == SMUModuleType.UNKNOWN:
            unsupported_slots[idx] = model_str
            continue
        if family is not None and mod_type not in FAMILY_COMPATIBLE_MODULE_TYPES[family]:
            unsupported_slots[idx] = model_str
            continue
        has_asu = idx in asu_slots
        if has_asu and mod_type not in ASU_ELIGIBLE_MODULE_TYPES:
            raise ValueError(f"ASU cannot be attached to {mod_type.value} in slot {idx}")
        supported_slots[idx] = build_slot_capability(
            idx,
            mod_type,
            revision=rev_str,
            has_verified_asu=has_asu,
        )

    for slot_num in sorted(asu_slots):
        if slot_num in unsupported_slots:
            raise ValueError(
                f"ASU cannot be attached to unsupported module "
                f"{unsupported_slots[slot_num]!r} in slot {slot_num}"
            )
        if slot_num not in supported_slots:
            raise ValueError(f"ASU cannot be attached to empty or missing slot {slot_num}")

    if supported_slots:
        if family is not None:
            footprint_family = family
        elif any(
            cap.module_type in FAMILY_COMPATIBLE_MODULE_TYPES[InstrumentFamily.B1500]
            for cap in supported_slots.values()
        ):
            footprint_family = InstrumentFamily.B1500
        else:
            footprint_family = InstrumentFamily.E5270B
        validate_slot_footprints(
            supported_slots,
            family=footprint_family,
            max_slots=len(slot_entries),
            unsupported_slots=unsupported_slots,
        )

    return ParsedUntInventory(
        control_info=control_info,
        supported_slots=supported_slots,
        empty_slots=frozenset(empty_slots),
        unsupported_slots=unsupported_slots,
    )


def parse_unt_response(
    raw_unt: str,
    *,
    mode: int = 1,
    asu_slots: frozenset[int] = frozenset(),
    expected_slots: int | None = None,
) -> tuple[str, dict[int, SMUSlotCapability]]:
    """Parse ``UNT? 0`` or ``UNT? 1`` into ``(control_unit_info, slots)``.

    E5260-90010 p. 4-128:
      - ``UNT? 0`` returns 8 semicolon-separated ``model,rev`` entries (slots 1..8).
      - ``UNT? 1`` prepends ``control_part,control_rev;`` before slot 1..8.

    Note: ASU availability is NEVER inferred from ``E5287A``; callers must
    explicitly supply confirmed ``asu_slots``.
    """
    parsed = parse_unt_inventory(
        raw_unt,
        mode=mode,
        asu_slots=asu_slots,
        expected_slots=expected_slots,
    )
    if parsed.unsupported_slots:
        first_slot = sorted(parsed.unsupported_slots)[0]
        raise ValueError(
            f"Unrecognized SMU model {parsed.unsupported_slots[first_slot]!r} in slot {first_slot}"
        )
    return parsed.control_info, parsed.supported_slots


def _parse_canonical_slot_key(key: Any) -> int:
    if isinstance(key, bool):
        raise ValueError(f"Inventory slot key must be an integer slot id, got {key!r}")
    if isinstance(key, int):
        return key
    if isinstance(key, str):
        if key != key.strip() or not key.isascii() or not key.isdigit() or str(int(key)) != key:
            raise ValueError(f"Inventory slot key must be a canonical slot id, got {key!r}")
        return int(key)
    raise ValueError(f"Inventory slot key must be a canonical slot id, got {key!r}")


def validate_inventory_slots(inventory: MainframeInventory) -> None:
    """Validate an in-memory MainframeInventory before trusting slot ASU/range capabilities."""
    if not isinstance(inventory, MainframeInventory):
        raise ValueError(f"Expected MainframeInventory, got {type(inventory).__name__}")
    if not isinstance(inventory.slots, dict):
        raise ValueError("Inventory 'slots' must be a mapping")
    max_slots = expected_slots_for_mainframe(inventory.family, inventory.model)
    compatible = FAMILY_COMPATIBLE_MODULE_TYPES[inventory.family]
    for slot_key, cap in sorted(inventory.slots.items()):
        if isinstance(slot_key, bool) or not isinstance(slot_key, int):
            raise ValueError(f"Inventory slot key must be an integer, got {slot_key!r}")
        if not (1 <= slot_key <= max_slots):
            raise ValueError(
                f"Inventory slot {slot_key} is outside {inventory.family.value} "
                f"({inventory.model or 'default'}) frame range 1..{max_slots}"
            )
        if not isinstance(cap, SMUSlotCapability):
            raise ValueError(
                f"Inventory slot {slot_key} must be SMUSlotCapability, got {type(cap).__name__}"
            )
        if isinstance(cap.slot, bool) or cap.slot != slot_key:
            raise ValueError(
                f"Inventory slot key {slot_key} does not match capability slot {cap.slot!r}"
            )
        if cap.module_type not in compatible:
            raise ValueError(
                f"Inventory module {cap.module_type.value} in slot {slot_key} is incompatible "
                f"with {inventory.family.value}"
            )
        validate_slot_capability(cap, slot_label=f"Inventory slot {slot_key}")
    validate_slot_footprints(inventory.slots, family=inventory.family, max_slots=max_slots)


@dataclass(frozen=True)
class MainframeInventory:
    """Verified or manually confirmed hardware inventory for one analyzer mainframe."""

    family: InstrumentFamily
    model: str
    firmware: str
    raw_idn: str
    raw_unt: str
    slots: dict[int, SMUSlotCapability]
    verified_via_discovery: bool = True
    supports_lop_query: bool = True
    supports_wz_query: bool = True

    def format_unt(self, mode: int = 1, max_slots: int | None = None) -> str:
        """Render a canonical ``UNT?`` response string for simulation/export."""
        if max_slots is None:
            max_slots = expected_slots_for_mainframe(self.family, self.model)
        parts = []
        if mode == 1:
            parts.append(f"{self.model},{self.firmware}")
        for slot_num in range(1, max_slots + 1):
            cap = self.slots.get(slot_num)
            if cap is None:
                parts.append("0,0")
            else:
                parts.append(f"{cap.module_type.value},{cap.revision or '1'}")
        return ";".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family.value,
            "model": self.model,
            "firmware": self.firmware,
            "raw_idn": self.raw_idn,
            "raw_unt": self.raw_unt,
            "verified_via_discovery": self.verified_via_discovery,
            "supports_lop_query": self.supports_lop_query,
            "supports_wz_query": self.supports_wz_query,
            "slots": {str(k): v.to_dict() for k, v in sorted(self.slots.items())},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MainframeInventory:
        if not isinstance(data, dict):
            raise ValueError(f"Inventory JSON must be an object, got {type(data).__name__}")
        raw_slots = data.get("slots")
        if not isinstance(raw_slots, dict):
            raise ValueError("Inventory JSON 'slots' must be an object")
        family = InstrumentFamily(data["family"])
        model = str(data["model"])
        max_slots = expected_slots_for_mainframe(family, model)
        compatible = FAMILY_COMPATIBLE_MODULE_TYPES[family]
        slots: dict[int, SMUSlotCapability] = {}
        seen_slot_keys: dict[int, Any] = {}
        for key, item in raw_slots.items():
            if not isinstance(item, dict):
                raise ValueError(f"Inventory slot {key!r} must be an object")
            slot_num = _parse_canonical_slot_key(key)
            if slot_num in seen_slot_keys:
                raise ValueError(
                    f"Duplicate inventory slot {slot_num} ({seen_slot_keys[slot_num]!r} vs {key!r})"
                )
            seen_slot_keys[slot_num] = key
            if not (1 <= slot_num <= max_slots):
                raise ValueError(
                    f"Inventory slot {slot_num} is outside {family.value} ({model}) "
                    f"frame range 1..{max_slots}"
                )
            if "slot" in item:
                inner_slot = item["slot"]
                if (
                    isinstance(inner_slot, bool)
                    or not isinstance(inner_slot, int)
                    or inner_slot != slot_num
                ):
                    raise ValueError(
                        f"Inventory slot {key!r} has inconsistent inner slot id {inner_slot!r}"
                    )
            mod_type = SMUModuleType(item["module_type"])
            if mod_type not in compatible:
                raise ValueError(
                    f"Inventory module {mod_type.value} in slot {slot_num} is incompatible "
                    f"with {family.value}"
                )
            has_asu = _strict_bool(
                item.get("has_verified_asu", False),
                field_name=f"slots[{key!r}].has_verified_asu",
            )
            if has_asu and mod_type not in ASU_ELIGIBLE_MODULE_TYPES:
                raise ValueError(
                    f"ASU cannot be attached to {mod_type.value} in slot {slot_num}"
                )
            canon_slot = build_slot_capability(
                slot_num,
                mod_type,
                revision=str(item.get("revision", "")),
                has_verified_asu=has_asu,
            )
            max_v = canon_slot.max_voltage_v
            if "max_voltage_v" in item and item["max_voltage_v"] is not None:
                raw_max_v = item["max_voltage_v"]
                if isinstance(raw_max_v, bool) or not isinstance(raw_max_v, (int, float)):
                    raise ValueError(
                        f"slots[{key!r}].max_voltage_v must be numeric, got {raw_max_v!r}"
                    )
                max_v = float(raw_max_v)
            max_p = canon_slot.max_power_w
            if "max_power_w" in item and item["max_power_w"] is not None:
                raw_max_p = item["max_power_w"]
                if isinstance(raw_max_p, bool) or not isinstance(raw_max_p, (int, float)):
                    raise ValueError(
                        f"slots[{key!r}].max_power_w must be numeric, got {raw_max_p!r}"
                    )
                max_p = float(raw_max_p)
            supports_hsadc = canon_slot.supports_hsadc
            if "supports_hsadc" in item:
                supports_hsadc = _strict_bool(
                    item["supports_hsadc"], field_name=f"slots[{key!r}].supports_hsadc"
                )
            supports_hradc = canon_slot.supports_hradc
            if "supports_hradc" in item:
                supports_hradc = _strict_bool(
                    item["supports_hradc"], field_name=f"slots[{key!r}].supports_hradc"
                )
            slot_span = canon_slot.slot_span
            if "slot_span" in item and item["slot_span"] is not None:
                raw_span = item["slot_span"]
                if isinstance(raw_span, bool) or not isinstance(raw_span, int):
                    raise ValueError(
                        f"slots[{key!r}].slot_span must be an int, got {raw_span!r}"
                    )
                slot_span = raw_span
            range_sets: dict[str, frozenset[int]] = {}
            for attr in (
                "valid_v_source_ranges",
                "valid_v_meas_ranges",
                "valid_i_source_ranges",
                "valid_i_meas_ranges",
            ):
                if attr in item and item[attr] is not None:
                    raw_rng = item[attr]
                    if not isinstance(raw_rng, (list, tuple, set, frozenset)) or any(
                        isinstance(code, bool) or not isinstance(code, int)
                        for code in raw_rng
                    ):
                        raise ValueError(
                            f"slots[{key!r}].{attr} must be a list of integer range codes"
                        )
                    range_sets[attr] = frozenset(raw_rng)
                else:
                    range_sets[attr] = getattr(canon_slot, attr)
            slots[slot_num] = validate_slot_capability(
                SMUSlotCapability(
                    slot=slot_num,
                    module_type=mod_type,
                    revision=str(item.get("revision", "")),
                    max_voltage_v=max_v,
                    max_power_w=max_p,
                    valid_v_source_ranges=range_sets["valid_v_source_ranges"],
                    valid_v_meas_ranges=range_sets["valid_v_meas_ranges"],
                    valid_i_source_ranges=range_sets["valid_i_source_ranges"],
                    valid_i_meas_ranges=range_sets["valid_i_meas_ranges"],
                    has_verified_asu=has_asu,
                    supports_hsadc=supports_hsadc,
                    supports_hradc=supports_hradc,
                    slot_span=slot_span,
                ),
                slot_label=f"Inventory slot {slot_num}",
            )
        validate_slot_footprints(slots, family=family, max_slots=max_slots)
        return cls(
            family=family,
            model=model,
            firmware=str(data.get("firmware", "")),
            raw_idn=str(data.get("raw_idn", "")),
            raw_unt=str(data.get("raw_unt", "")),
            slots=slots,
            verified_via_discovery=_strict_bool(
                data.get("verified_via_discovery", False),
                field_name="verified_via_discovery",
            ),
            supports_lop_query=_strict_bool(
                data.get("supports_lop_query", True),
                field_name="supports_lop_query",
            ),
            supports_wz_query=_strict_bool(
                data.get("supports_wz_query", True),
                field_name="supports_wz_query",
            ),
        )


def default_lab_e5270b_inventory(
    *,
    asu_slots: frozenset[int] = frozenset(),
    verified_via_discovery: bool = False,
) -> MainframeInventory:
    """Default inventory matching issue #12 target lab E5270B (slots 1-3 E5281B, 4-8 E5287A)."""
    slots: dict[int, SMUSlotCapability] = {}
    for s in (1, 2, 3):
        slots[s] = build_slot_capability(s, SMUModuleType.E5281B, revision="0")
    for s in (4, 5, 6, 7, 8):
        slots[s] = build_slot_capability(
            s,
            SMUModuleType.E5287A,
            revision="0",
            has_verified_asu=(s in asu_slots),
        )
    inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.00",
        raw_idn="Agilent Technologies,E5270B,0,B.01.00",
        raw_unt="",
        slots=slots,
        verified_via_discovery=verified_via_discovery,
        supports_lop_query=True,
        supports_wz_query=True,
    )
    return MainframeInventory(
        family=inv.family,
        model=inv.model,
        firmware=inv.firmware,
        raw_idn=inv.raw_idn,
        raw_unt=inv.format_unt(mode=1),
        slots=inv.slots,
        verified_via_discovery=inv.verified_via_discovery,
        supports_lop_query=True,
        supports_wz_query=True,
    )


def compute_sweep_grid(
    mode: SweepMode,
    start_v: float,
    stop_v: float,
    steps: int,
) -> tuple[float, ...]:
    """Compute the exact staircase sweep grid with pinned ``start_v``/``stop_v`` endpoints."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps!r}")
    s_start = float(start_v)
    s_stop = float(stop_v)
    if not (math.isfinite(s_start) and math.isfinite(s_stop)):
        raise ValueError(f"Sweep endpoints must be finite, got ({start_v!r}, {stop_v!r})")
    if steps == 1:
        forward = [s_start]
    elif mode.is_log:
        if s_start == 0.0 or s_stop == 0.0 or (s_start * s_stop) < 0.0:
            raise ValueError(
                "Log sweep start_v and stop_v must be non-zero and have identical polarity"
            )
        s0 = math.log10(abs(s_start))
        s1 = math.log10(abs(s_stop))
        sign = 1.0 if s_start > 0 else -1.0
        forward = [
            sign * (10.0 ** (s0 + (s1 - s0) * i / (steps - 1)))
            for i in range(steps)
        ]
    else:
        delta = (s_stop - s_start) / (steps - 1)
        forward = [s_start + i * delta for i in range(steps)]
    if steps >= 2:
        forward[0] = s_start
        forward[-1] = s_stop
    if mode.is_double:
        return tuple(forward + list(reversed(forward)))
    return tuple(forward)


def default_b1500_inventory(
    *,
    asu_slots: frozenset[int] = frozenset(),
    verified_via_discovery: bool = False,
) -> MainframeInventory:
    """Default 4-HRSMU inventory for B1500 simulation and dry-run validation."""
    slots = {
        s: build_slot_capability(
            s,
            SMUModuleType.B1517A,
            revision="0",
            has_verified_asu=(s in asu_slots),
        )
        for s in (1, 2, 3, 4)
    }
    inv = MainframeInventory(
        family=InstrumentFamily.B1500,
        model="B1500A",
        firmware="A.01.00",
        raw_idn="Agilent Technologies,B1500A,0,A.01.00",
        raw_unt="",
        slots=slots,
        verified_via_discovery=verified_via_discovery,
        supports_lop_query=True,
        supports_wz_query=True,
    )
    return MainframeInventory(
        family=inv.family,
        model=inv.model,
        firmware=inv.firmware,
        raw_idn=inv.raw_idn,
        raw_unt=inv.format_unt(mode=1, max_slots=10),
        slots=inv.slots,
        verified_via_discovery=inv.verified_via_discovery,
        supports_lop_query=True,
        supports_wz_query=True,
    )
