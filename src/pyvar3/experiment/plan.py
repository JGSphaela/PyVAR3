"""Immutable, versioned ExperimentPlan schema (Issues #6 & #12)."""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import FrozenInstanceError, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Literal

from pyvar3.exceptions import PlanValidationError
from pyvar3.experiment.presets import ACQUISITION_PRESET_SPECS, parse_acquisition_preset
from pyvar3.instruments.capabilities import (
    ADCType,
    InstrumentFamily,
    SweepMode,
    compute_sweep_grid,
)

EXPERIMENT_SCHEMA_VERSION = 2

class _UnsetSentinel(Enum):
    UNSET = "UNSET"


_UNSET: Any = _UnsetSentinel.UNSET


class _ImplicitInt(int):
    """Int subclass marking preset/default-populated values across dataclass replace()."""

_PLAN_ALLOWED_KEYS = frozenset(
    {
        "schema_version",
        "name",
        "instrument_family",
        "terminals",
        "inner_sweep",
        "outer_axes",
        "constant_biases",
        "protection",
        "acquisition",
        "thermal",
        "metadata",
    }
)
_TERMINAL_ALLOWED_KEYS = frozenset(
    {
        "role",
        "slot",
        "measure_current",
        "measure_voltage",
        "current_range_code",
        "voltage_range_code",
        "adc_type",
        "filter_enabled",
    }
)
_INNER_ALLOWED_KEYS = frozenset(
    {
        "role",
        "start_v",
        "stop_v",
        "steps",
        "mode",
        "source_range_code",
        "current_compliance_a",
        "power_compliance_w",
    }
)
_OUTER_ALLOWED_KEYS = frozenset(
    {
        "role",
        "values_v",
        "start_v",
        "stop_v",
        "steps",
        "source_range_code",
        "current_compliance_a",
    }
)
_CONST_ALLOWED_KEYS = frozenset(
    {
        "role",
        "voltage_v",
        "source_range_code",
        "current_compliance_a",
    }
)
_PROTECTION_ALLOWED_KEYS = frozenset(
    {
        "max_abs_voltage_by_role",
        "max_abs_current_by_role",
        "max_differential_voltage",
        "require_explicit_compliance",
        "allow_high_voltage_above_42v",
    }
)
_ACQUISITION_ALLOWED_KEYS = frozenset(
    {
        "preset",
        "adc_mode",
        "adc_n",
        "hsadc_mode",
        "hsadc_n",
        "hradc_mode",
        "hradc_n",
        "auto_zero",
        "hold_s",
        "delay_s",
        "step_delay_s",
        "wait_source_coeff",
        "wait_source_offset_s",
        "wait_meas_coeff",
        "wait_meas_offset_s",
        "auto_abort_on_compliance",
        "post_sweep_state",
        "timestamps_enabled",
        "output_format",
    }
)
_THERMAL_STAB_ALLOWED_KEYS = frozenset(
    {
        "tolerance_k",
        "max_slope_k_per_min",
        "slope_window_s",
        "min_slope_samples",
        "min_slope_span_s",
        "dwell_s",
        "timeout_s",
        "max_sample_age_s",
        "require_ramp_complete",
        "max_consecutive_comm_errors",
    }
)
_THERMAL_ALLOWED_KEYS = frozenset(
    {
        "mode",
        "control_loop",
        "control_channel",
        "monitor_channels",
        "sensor_labels",
        "setpoints_k",
        "min_temp_k",
        "max_temp_k",
        "ramp_rate_k_per_min",
        "heater_range",
        "poll_interval_s",
        "stabilization",
        "max_chunk_sample_age_s",
        "missing_data_policy",
        "drift_during_sweep_policy",
        "abort_thermal_policy",
        "safe_standby_setpoint_k",
    }
)
_VALID_THERMAL_MODES = frozenset({"monitor_only", "controlled_sweep"})
_VALID_THERMAL_CHANNELS = frozenset({"A", "B"})
_VALID_MISSING_DATA_POLICIES = frozenset({"fail", "mark_invalid"})
_VALID_DRIFT_POLICIES = frozenset({"fail", "pause_and_restabilize", "mark_invalid"})
_VALID_ABORT_THERMAL_POLICIES = frozenset(
    {"hold_current", "restore_safe_setpoint", "disable_heater"}
)


def _require_finite_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return fval


def _reject_unknown_keys(d: dict[str, Any], allowed: frozenset[str], ctx: str) -> None:
    if not isinstance(d, dict):
        raise PlanValidationError([f"{ctx} must be a JSON object, got {type(d).__name__}"])
    unknown = set(d.keys()) - allowed
    if unknown:
        raise PlanValidationError([f"{ctx} contains unknown fields: {sorted(unknown)}"])


def _req_str(d: dict[str, Any], key: str, ctx: str) -> str:
    if key not in d:
        raise PlanValidationError([f"{ctx} missing required field {key!r}"])
    val = d[key]
    if not isinstance(val, str) or not val.strip():
        raise PlanValidationError([f"{ctx}.{key} must be a non-empty string"])
    return val.strip()


def _req_int(d: dict[str, Any], key: str, ctx: str) -> int:
    if key not in d:
        raise PlanValidationError([f"{ctx} missing required field {key!r}"])
    val = d[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise PlanValidationError([f"{ctx}.{key} must be an integer, got {val!r}"])
    return val


def _req_bool(d: dict[str, Any], key: str, ctx: str, *, default: bool | None = None) -> bool:
    if key not in d:
        if default is None:
            raise PlanValidationError([f"{ctx} missing required field {key!r}"])
        return default
    val = d[key]
    if not isinstance(val, bool):
        raise PlanValidationError([f"{ctx}.{key} must be a boolean, got {val!r}"])
    return val


def _req_finite_float(
    d: dict[str, Any], key: str, ctx: str, *, allow_none: bool = False
) -> float | None:
    if key not in d:
        if allow_none:
            return None
        raise PlanValidationError([f"{ctx} missing required field {key!r}"])
    val = d[key]
    if val is None:
        if allow_none:
            return None
        raise PlanValidationError([f"{ctx}.{key} cannot be null"])
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise PlanValidationError([f"{ctx}.{key} must be a finite number, got {val!r}"])
    f = float(val)
    if not math.isfinite(f):
        raise PlanValidationError([f"{ctx}.{key} must be finite, got {val!r}"])
    return f


@dataclass(frozen=True)
class TerminalMapping:
    """Binds a semantic electrical role (e.g. Gate, Drain) to one physical slot."""

    role: str
    slot: int
    measure_current: bool = True
    measure_voltage: bool = False
    current_range_code: int = 0
    voltage_range_code: int = 0
    adc_type: ADCType | None = None
    filter_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "slot": self.slot,
            "measure_current": self.measure_current,
            "measure_voltage": self.measure_voltage,
            "current_range_code": self.current_range_code,
            "voltage_range_code": self.voltage_range_code,
            "adc_type": int(self.adc_type) if self.adc_type is not None else None,
            "filter_enabled": self.filter_enabled,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], idx: int = 0) -> TerminalMapping:
        ctx = f"terminals[{idx}]"
        _reject_unknown_keys(d, _TERMINAL_ALLOWED_KEYS, ctx)
        adc: ADCType | None
        if "adc_type" not in d or d["adc_type"] is None:
            adc = None
        else:
            adc_raw = _req_int(d, "adc_type", ctx)
            try:
                adc = ADCType(adc_raw)
            except ValueError as exc:
                raise PlanValidationError([f"{ctx}.adc_type invalid: {adc_raw}"]) from exc
        role = _req_str(d, "role", ctx)
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in role):
            raise PlanValidationError(
                [f"{ctx}.role {role!r} must not contain newlines or control characters"]
            )
        return cls(
            role=role,
            slot=_req_int(d, "slot", ctx),
            measure_current=_req_bool(d, "measure_current", ctx, default=True),
            measure_voltage=_req_bool(d, "measure_voltage", ctx, default=False),
            current_range_code=(
                _req_int(d, "current_range_code", ctx) if "current_range_code" in d else 0
            ),
            voltage_range_code=(
                _req_int(d, "voltage_range_code", ctx) if "voltage_range_code" in d else 0
            ),
            adc_type=adc,
            filter_enabled=_req_bool(d, "filter_enabled", ctx, default=False),
        )


@dataclass(frozen=True)
class InnerSweepAxis:
    """Hardware-executed staircase voltage sweep axis (`WV`)."""

    role: str
    start_v: float
    stop_v: float
    steps: int
    mode: SweepMode = SweepMode.LINEAR_SINGLE
    source_range_code: int = 0
    current_compliance_a: float | None = None
    power_compliance_w: float | None = None

    def grid(self) -> tuple[float, ...]:
        """Exact commanded voltage grid in sweep step order (full float64 precision)."""
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps!r}")
        start_v = _require_finite_number(self.start_v, label=f"Inner sweep {self.role!r} start_v")
        stop_v = _require_finite_number(self.stop_v, label=f"Inner sweep {self.role!r} stop_v")
        return compute_sweep_grid(self.mode, start_v, stop_v, self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "start_v": self.start_v,
            "stop_v": self.stop_v,
            "steps": self.steps,
            "mode": int(self.mode),
            "source_range_code": self.source_range_code,
            "current_compliance_a": self.current_compliance_a,
            "power_compliance_w": self.power_compliance_w,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> InnerSweepAxis:
        ctx = "inner_sweep"
        _reject_unknown_keys(d, _INNER_ALLOWED_KEYS, ctx)
        mode_raw = _req_int(d, "mode", ctx) if "mode" in d else int(SweepMode.LINEAR_SINGLE)
        try:
            mode = SweepMode(mode_raw)
        except ValueError as exc:
            raise PlanValidationError([f"{ctx}.mode invalid: {mode_raw}"]) from exc
        return cls(
            role=_req_str(d, "role", ctx),
            start_v=_req_finite_float(d, "start_v", ctx),  # type: ignore[arg-type]
            stop_v=_req_finite_float(d, "stop_v", ctx),  # type: ignore[arg-type]
            steps=_req_int(d, "steps", ctx),
            mode=mode,
            source_range_code=(
                _req_int(d, "source_range_code", ctx) if "source_range_code" in d else 0
            ),
            current_compliance_a=_req_finite_float(
                d, "current_compliance_a", ctx, allow_none=True
            ),
            power_compliance_w=_req_finite_float(d, "power_compliance_w", ctx, allow_none=True),
        )


@dataclass(frozen=True)
class OuterVoltageAxis:
    """Host-looped outer bias axis supporting arbitrary dimensions and full float precision."""

    role: str
    values_v: tuple[float, ...] | None = None
    start_v: float | None = None
    stop_v: float | None = None
    steps: int | None = None
    source_range_code: int = 0
    current_compliance_a: float | None = None

    def __post_init__(self) -> None:
        if (
            self.values_v is not None
            and not isinstance(
                self.values_v, (tuple, str, bytes, bytearray, Mapping, AbstractSet)
            )
            and isinstance(self.values_v, Iterable)
        ):
            object.__setattr__(self, "values_v", tuple(self.values_v))

    def resolved_values(self) -> tuple[float, ...]:
        """Resolve explicit list or start/stop/steps grid without precision truncation."""
        if self.values_v is not None:
            if self.start_v is not None or self.stop_v is not None or self.steps is not None:
                raise ValueError(
                    f"Outer axis {self.role!r} cannot mix values_v with start_v/stop_v/steps"
                )
            if isinstance(self.values_v, (str, bytes, bytearray, Mapping, AbstractSet)):
                raise ValueError(
                    f"Outer axis {self.role!r} values_v must be a sequence of finite numbers"
                )
            try:
                raw_vals = tuple(self.values_v)
            except TypeError as exc:
                raise ValueError(
                    f"Outer axis {self.role!r} values_v must be a sequence of finite numbers"
                ) from exc
            if len(raw_vals) < 1:
                raise ValueError(f"Outer axis {self.role!r} values_v must be non-empty")
            return tuple(
                _require_finite_number(
                    v, label=f"Outer axis {self.role!r} values_v[{idx}]"
                )
                for idx, v in enumerate(raw_vals)
            )

        if self.start_v is None or self.stop_v is None or self.steps is None:
            raise ValueError(
                f"Outer axis {self.role!r} requires either values_v or (start_v, stop_v, steps)"
            )
        start_v = _require_finite_number(self.start_v, label=f"Outer axis {self.role!r} start_v")
        stop_v = _require_finite_number(self.stop_v, label=f"Outer axis {self.role!r} stop_v")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError(f"Outer axis {self.role!r} steps must be >= 1, got {self.steps!r}")
        if self.steps == 1:
            return (start_v,)
        delta = (stop_v - start_v) / (self.steps - 1)
        vals = [start_v + i * delta for i in range(self.steps)]
        vals[0] = start_v
        vals[-1] = stop_v
        return tuple(vals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "values_v": list(self.values_v) if self.values_v is not None else None,
            "start_v": self.start_v,
            "stop_v": self.stop_v,
            "steps": self.steps,
            "source_range_code": self.source_range_code,
            "current_compliance_a": self.current_compliance_a,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], idx: int = 0) -> OuterVoltageAxis:
        ctx = f"outer_axes[{idx}]"
        _reject_unknown_keys(d, _OUTER_ALLOWED_KEYS, ctx)
        values_raw = d.get("values_v")
        values_v: tuple[float, ...] | None = None
        if values_raw is not None:
            if not isinstance(values_raw, list):
                raise PlanValidationError([f"{ctx}.values_v must be a list of numbers"])
            parsed_vals: list[float] = []
            for j, item in enumerate(values_raw):
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise PlanValidationError([f"{ctx}.values_v[{j}] must be numeric"])
                f = float(item)
                if not math.isfinite(f):
                    raise PlanValidationError([f"{ctx}.values_v[{j}] must be finite"])
                parsed_vals.append(f)
            values_v = tuple(parsed_vals)

        steps_val = d.get("steps")
        if steps_val is not None and (
            isinstance(steps_val, bool) or not isinstance(steps_val, int)
        ):
            raise PlanValidationError([f"{ctx}.steps must be an int or null"])

        return cls(
            role=_req_str(d, "role", ctx),
            values_v=values_v,
            start_v=_req_finite_float(d, "start_v", ctx, allow_none=True),
            stop_v=_req_finite_float(d, "stop_v", ctx, allow_none=True),
            steps=steps_val,
            source_range_code=(
                _req_int(d, "source_range_code", ctx) if "source_range_code" in d else 0
            ),
            current_compliance_a=_req_finite_float(
                d, "current_compliance_a", ctx, allow_none=True
            ),
        )


@dataclass(frozen=True)
class ConstantBias:
    """Explicit constant DC voltage bias applied throughout the experiment."""

    role: str
    voltage_v: float
    source_range_code: int = 0
    current_compliance_a: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "voltage_v": self.voltage_v,
            "source_range_code": self.source_range_code,
            "current_compliance_a": self.current_compliance_a,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], idx: int = 0) -> ConstantBias:
        ctx = f"constant_biases[{idx}]"
        _reject_unknown_keys(d, _CONST_ALLOWED_KEYS, ctx)
        return cls(
            role=_req_str(d, "role", ctx),
            voltage_v=_req_finite_float(d, "voltage_v", ctx),  # type: ignore[arg-type]
            source_range_code=(
                _req_int(d, "source_range_code", ctx) if "source_range_code" in d else 0
            ),
            current_compliance_a=_req_finite_float(
                d, "current_compliance_a", ctx, allow_none=True
            ),
        )


def _canonical_differential_pair(pair_key: str) -> tuple[str, str] | None:
    sep_positions = [idx for idx, ch in enumerate(pair_key) if ch in ("-", "/")]
    if len(sep_positions) != 1:
        return None
    idx = sep_positions[0]
    left = pair_key[:idx].strip()
    right = pair_key[idx + 1 :].strip()
    if left and right:
        a, b = sorted((left, right))
        return (a, b)
    return None


def resolve_differential_key(
    pair_key: str,
    declared_roles: Collection[str],
) -> tuple[str, str]:
    """Resolve a differential limit key against declared terminal roles unambiguously."""
    roles = set(declared_roles)
    any_nonempty_split = False
    self_pairs: set[str] = set()
    distinct_pairs: dict[tuple[str, str], tuple[str, str]] = {}

    for idx, ch in enumerate(pair_key):
        if ch not in ("-", "/"):
            continue
        left = pair_key[:idx].strip()
        right = pair_key[idx + 1 :].strip()
        if not left or not right:
            continue
        any_nonempty_split = True
        if left in roles and right in roles:
            if left == right:
                self_pairs.add(left)
            else:
                canon = (left, right) if left < right else (right, left)
                distinct_pairs.setdefault(canon, (left, right))

    if len(distinct_pairs) > 1 or (len(distinct_pairs) == 1 and self_pairs):
        matches = sorted(f"{a}-{b}" for a, b in distinct_pairs.values())
        for sp in sorted(self_pairs):
            matches.append(f"{sp}-{sp}")
        raise ValueError(
            f"Differential voltage limit key {pair_key!r} is ambiguous across declared "
            f"terminal pairs ({', '.join(matches)}); use distinct non-ambiguous role names"
        )
    if len(distinct_pairs) == 1:
        return next(iter(distinct_pairs.values()))
    if self_pairs:
        raise ValueError(
            f"Differential voltage limit key {pair_key!r} must reference two distinct "
            "terminal roles"
        )
    if not any_nonempty_split:
        raise ValueError(
            f"Differential voltage limit key {pair_key!r} must use 'RoleA-RoleB' format"
        )
    raise ValueError(f"Differential limit {pair_key!r} references undeclared terminal role")


@dataclass(frozen=True)
class ProtectionPolicy:
    """DUT-specific electrical safety envelopes enforced prior to energizing."""

    max_abs_voltage_by_role: dict[str, float]
    max_abs_current_by_role: dict[str, float]
    max_differential_voltage: dict[str, float] = field(default_factory=dict)
    require_explicit_compliance: bool = True
    allow_high_voltage_above_42v: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_abs_voltage_by_role": dict(self.max_abs_voltage_by_role),
            "max_abs_current_by_role": dict(self.max_abs_current_by_role),
            "max_differential_voltage": dict(self.max_differential_voltage),
            "require_explicit_compliance": self.require_explicit_compliance,
            "allow_high_voltage_above_42v": self.allow_high_voltage_above_42v,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProtectionPolicy:
        ctx = "protection"
        _reject_unknown_keys(d, _PROTECTION_ALLOWED_KEYS, ctx)

        def _float_map(
            key: str, *, required: bool, check_diff_pairs: bool = False
        ) -> dict[str, float]:
            if key not in d:
                if required:
                    raise PlanValidationError([f"{ctx} missing required field {key!r}"])
                return {}
            raw = d[key]
            if not isinstance(raw, dict):
                raise PlanValidationError([f"{ctx}.{key} must be an object"])
            out: dict[str, float] = {}
            seen_raw_by_norm: dict[str, str] = {}
            seen_raw_by_pair: dict[tuple[str, str], str] = {}
            for k, v in raw.items():
                if not isinstance(k, str) or not k.strip():
                    raise PlanValidationError([f"{ctx}.{key} has invalid key {k!r}"])
                if (
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not math.isfinite(float(v))
                ):
                    raise PlanValidationError([f"{ctx}.{key}[{k!r}] must be finite number"])
                norm = k.strip()
                if norm in seen_raw_by_norm:
                    raise PlanValidationError(
                        [
                            f"{ctx}.{key} has duplicate normalized key {norm!r} "
                            f"({seen_raw_by_norm[norm]!r} vs {k!r})"
                        ]
                    )
                if check_diff_pairs:
                    pair = _canonical_differential_pair(norm)
                    if pair is not None and pair in seen_raw_by_pair:
                        raise PlanValidationError(
                            [
                                f"{ctx}.{key} has duplicate differential pair "
                                f"{pair[0]!r}-{pair[1]!r} "
                                f"({seen_raw_by_pair[pair]!r} vs {k!r})"
                            ]
                        )
                    if pair is not None:
                        seen_raw_by_pair[pair] = k
                seen_raw_by_norm[norm] = k
                out[norm] = float(v)
            return out

        return cls(
            max_abs_voltage_by_role=_float_map("max_abs_voltage_by_role", required=True),
            max_abs_current_by_role=_float_map("max_abs_current_by_role", required=True),
            max_differential_voltage=_float_map(
                "max_differential_voltage", required=False, check_diff_pairs=True
            ),
            require_explicit_compliance=_req_bool(
                d, "require_explicit_compliance", ctx, default=True
            ),
            allow_high_voltage_above_42v=_req_bool(
                d, "allow_high_voltage_above_42v", ctx, default=False
            ),
        )


@dataclass(frozen=True, init=False)
class AcquisitionSettings:
    """Explicit ADC, preset, per-ADC integration, timing, wait, auto-abort, and format settings."""

    adc_mode: int = _UNSET  # type: ignore[assignment]
    adc_n: int = _UNSET  # type: ignore[assignment]
    hold_s: float = 0.0
    delay_s: float = 0.0
    step_delay_s: float = 0.0
    wait_source_coeff: float = 1.0
    wait_source_offset_s: float = 0.0
    wait_meas_coeff: float = 1.0
    wait_meas_offset_s: float = 0.0
    auto_abort_on_compliance: bool = True
    post_sweep_state: int = 1  # 1 = start value, 2 = stop value
    timestamps_enabled: bool = False
    output_format: int | None = None
    preset: str | None = None
    hsadc_mode: int | None = None
    hsadc_n: int | None = None
    hradc_mode: int | None = None
    hradc_n: int | None = None
    _legacy_adc_mode_explicit: bool = field(default=False, repr=False, compare=False)
    _legacy_adc_n_explicit: bool = field(default=False, repr=False, compare=False)
    _auto_zero_override: Any = field(default=_UNSET, repr=False, compare=False)
    _auto_zero_resolved: bool = field(default=False, init=False, repr=False, compare=True)

    def __init__(
        self,
        adc_mode: int = _UNSET,  # type: ignore[assignment]
        adc_n: int = _UNSET,  # type: ignore[assignment]
        auto_zero: Any = _UNSET,
        hold_s: float = 0.0,
        delay_s: float = 0.0,
        step_delay_s: float = 0.0,
        wait_source_coeff: float = 1.0,
        wait_source_offset_s: float = 0.0,
        wait_meas_coeff: float = 1.0,
        wait_meas_offset_s: float = 0.0,
        auto_abort_on_compliance: bool = True,
        post_sweep_state: int = 1,
        timestamps_enabled: bool = False,
        output_format: int | None = None,
        preset: str | None = None,
        hsadc_mode: int | None = None,
        hsadc_n: int | None = None,
        hradc_mode: int | None = None,
        hradc_n: int | None = None,
        _legacy_adc_mode_explicit: bool = False,
        _legacy_adc_n_explicit: bool = False,
        _auto_zero_override: Any = _UNSET,
    ) -> None:
        raw_mode = adc_mode
        raw_n = adc_n
        mode_explicit = raw_mode is not _UNSET and not isinstance(raw_mode, _ImplicitInt)
        n_explicit = raw_n is not _UNSET and not isinstance(raw_n, _ImplicitInt)
        az_override = auto_zero if auto_zero is not _UNSET else _auto_zero_override

        spec = None
        norm_preset = preset
        if preset is not None:
            try:
                parsed_preset = parse_acquisition_preset(preset)
                if parsed_preset is not None:
                    spec = ACQUISITION_PRESET_SPECS[parsed_preset]
                    norm_preset = parsed_preset.value
            except ValueError:
                spec = None

        eff_az = (
            az_override
            if az_override is not _UNSET
            else (spec.auto_zero if spec is not None else False)
        )
        object.__setattr__(self, "adc_mode", raw_mode if mode_explicit else _ImplicitInt(0))
        object.__setattr__(self, "adc_n", raw_n if n_explicit else _ImplicitInt(1))
        object.__setattr__(self, "hold_s", hold_s)
        object.__setattr__(self, "delay_s", delay_s)
        object.__setattr__(self, "step_delay_s", step_delay_s)
        object.__setattr__(self, "wait_source_coeff", wait_source_coeff)
        object.__setattr__(self, "wait_source_offset_s", wait_source_offset_s)
        object.__setattr__(self, "wait_meas_coeff", wait_meas_coeff)
        object.__setattr__(self, "wait_meas_offset_s", wait_meas_offset_s)
        object.__setattr__(self, "auto_abort_on_compliance", auto_abort_on_compliance)
        object.__setattr__(self, "post_sweep_state", post_sweep_state)
        object.__setattr__(self, "timestamps_enabled", timestamps_enabled)
        object.__setattr__(self, "output_format", output_format)
        object.__setattr__(self, "preset", norm_preset)
        object.__setattr__(
            self, "hsadc_mode", None if isinstance(hsadc_mode, _ImplicitInt) else hsadc_mode
        )
        object.__setattr__(
            self, "hsadc_n", None if isinstance(hsadc_n, _ImplicitInt) else hsadc_n
        )
        object.__setattr__(
            self, "hradc_mode", None if isinstance(hradc_mode, _ImplicitInt) else hradc_mode
        )
        object.__setattr__(
            self, "hradc_n", None if isinstance(hradc_n, _ImplicitInt) else hradc_n
        )
        object.__setattr__(self, "_legacy_adc_mode_explicit", mode_explicit)
        object.__setattr__(self, "_legacy_adc_n_explicit", n_explicit)
        object.__setattr__(self, "_auto_zero_override", az_override)
        object.__setattr__(self, "_auto_zero_resolved", eff_az)

        # Populate per-ADC fields from preset unless legacy adc_mode/adc_n explicitly override.
        if spec is not None and not (mode_explicit or n_explicit):
            if self.hsadc_mode is None:
                object.__setattr__(self, "hsadc_mode", _ImplicitInt(spec.hsadc_mode))
            if self.hsadc_n is None:
                object.__setattr__(self, "hsadc_n", _ImplicitInt(spec.hsadc_n))
            if self.hradc_mode is None:
                object.__setattr__(self, "hradc_mode", _ImplicitInt(spec.hradc_mode))
            if self.hradc_n is None:
                object.__setattr__(self, "hradc_n", _ImplicitInt(spec.hradc_n))

    @property
    def auto_zero(self) -> bool:
        return self._auto_zero_resolved

    @auto_zero.setter
    def auto_zero(self, _value: Any) -> None:
        raise FrozenInstanceError("cannot assign to field 'auto_zero'")

    @property
    def _auto_zero_explicit(self) -> bool:
        return self._auto_zero_override is not _UNSET

    def to_dict(self) -> dict[str, Any]:
        def _strict_int_override(field_name: str, value: Any) -> int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise PlanValidationError(
                    [f"acquisition.{field_name} must be an integer, got {value!r}"]
                )
            return int(value)

        out: dict[str, Any] = {}
        if self._legacy_adc_mode_explicit:
            out["adc_mode"] = _strict_int_override("adc_mode", self.adc_mode)
        if self._legacy_adc_n_explicit:
            out["adc_n"] = _strict_int_override("adc_n", self.adc_n)
        if self._auto_zero_explicit:
            if not isinstance(self.auto_zero, bool):
                raise PlanValidationError(
                    [f"acquisition.auto_zero must be a boolean, got {self.auto_zero!r}"]
                )
            out["auto_zero"] = self.auto_zero
        out.update(
            {
                "hold_s": self.hold_s,
                "delay_s": self.delay_s,
                "step_delay_s": self.step_delay_s,
                "wait_source_coeff": self.wait_source_coeff,
                "wait_source_offset_s": self.wait_source_offset_s,
                "wait_meas_coeff": self.wait_meas_coeff,
                "wait_meas_offset_s": self.wait_meas_offset_s,
                "auto_abort_on_compliance": self.auto_abort_on_compliance,
                "post_sweep_state": self.post_sweep_state,
                "timestamps_enabled": self.timestamps_enabled,
                "output_format": self.output_format,
            }
        )
        if self.preset is not None:
            out["preset"] = self.preset
        if self.hsadc_mode is not None and not isinstance(self.hsadc_mode, _ImplicitInt):
            out["hsadc_mode"] = _strict_int_override("hsadc_mode", self.hsadc_mode)
        if self.hsadc_n is not None and not isinstance(self.hsadc_n, _ImplicitInt):
            out["hsadc_n"] = _strict_int_override("hsadc_n", self.hsadc_n)
        if self.hradc_mode is not None and not isinstance(self.hradc_mode, _ImplicitInt):
            out["hradc_mode"] = _strict_int_override("hradc_mode", self.hradc_mode)
        if self.hradc_n is not None and not isinstance(self.hradc_n, _ImplicitInt):
            out["hradc_n"] = _strict_int_override("hradc_n", self.hradc_n)
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AcquisitionSettings:
        ctx = "acquisition"
        _reject_unknown_keys(d, _ACQUISITION_ALLOWED_KEYS, ctx)
        out_fmt = d.get("output_format")
        if out_fmt is not None and (isinstance(out_fmt, bool) or not isinstance(out_fmt, int)):
            raise PlanValidationError([f"{ctx}.output_format must be int or null"])

        raw_preset = d.get("preset")
        preset_str: str | None = None
        if raw_preset is not None:
            try:
                parsed_preset = parse_acquisition_preset(raw_preset)
                preset_str = parsed_preset.value if parsed_preset is not None else None
            except ValueError as exc:
                raise PlanValidationError([str(exc)]) from exc

        def _opt_int(key: str) -> int | None:
            if key not in d or d[key] is None:
                return None
            return _req_int(d, key, ctx)

        kwargs: dict[str, Any] = {
            "preset": preset_str,
            "hsadc_mode": _opt_int("hsadc_mode"),
            "hsadc_n": _opt_int("hsadc_n"),
            "hradc_mode": _opt_int("hradc_mode"),
            "hradc_n": _opt_int("hradc_n"),
            "hold_s": (
                _req_finite_float(d, "hold_s", ctx) if "hold_s" in d else 0.0
            ),
            "delay_s": (
                _req_finite_float(d, "delay_s", ctx) if "delay_s" in d else 0.0
            ),
            "step_delay_s": (
                _req_finite_float(d, "step_delay_s", ctx) if "step_delay_s" in d else 0.0
            ),
            "wait_source_coeff": (
                _req_finite_float(d, "wait_source_coeff", ctx)
                if "wait_source_coeff" in d
                else 1.0
            ),
            "wait_source_offset_s": (
                _req_finite_float(d, "wait_source_offset_s", ctx)
                if "wait_source_offset_s" in d
                else 0.0
            ),
            "wait_meas_coeff": (
                _req_finite_float(d, "wait_meas_coeff", ctx)
                if "wait_meas_coeff" in d
                else 1.0
            ),
            "wait_meas_offset_s": (
                _req_finite_float(d, "wait_meas_offset_s", ctx)
                if "wait_meas_offset_s" in d
                else 0.0
            ),
            "auto_abort_on_compliance": _req_bool(
                d, "auto_abort_on_compliance", ctx, default=True
            ),
            "post_sweep_state": _req_int(d, "post_sweep_state", ctx)
            if "post_sweep_state" in d
            else 1,
            "timestamps_enabled": _req_bool(d, "timestamps_enabled", ctx, default=False),
            "output_format": out_fmt,
        }
        if "adc_mode" in d:
            kwargs["adc_mode"] = _req_int(d, "adc_mode", ctx)
        if "adc_n" in d:
            kwargs["adc_n"] = _req_int(d, "adc_n", ctx)
        if "auto_zero" in d:
            kwargs["auto_zero"] = _req_bool(d, "auto_zero", ctx)
        return cls(**kwargs)


@dataclass(frozen=True)
class ThermalStabilizationPolicy:
    """Criteria requiring continuous error and slope compliance across the full dwell interval."""

    tolerance_k: float = 0.1
    max_slope_k_per_min: float = 0.05
    slope_window_s: float = 30.0
    min_slope_samples: int = 3
    min_slope_span_s: float | None = None
    dwell_s: float = 60.0
    timeout_s: float = 1800.0
    max_sample_age_s: float = 5.0
    require_ramp_complete: bool = True
    max_consecutive_comm_errors: int = 3

    def resolved_min_slope_span_s(self) -> float:
        if self.min_slope_span_s is not None:
            return float(self.min_slope_span_s)
        return min(float(self.slope_window_s) * 0.5, float(self.dwell_s))

    def to_dict(self) -> dict[str, Any]:
        return {
            "tolerance_k": self.tolerance_k,
            "max_slope_k_per_min": self.max_slope_k_per_min,
            "slope_window_s": self.slope_window_s,
            "min_slope_samples": self.min_slope_samples,
            "min_slope_span_s": self.min_slope_span_s,
            "dwell_s": self.dwell_s,
            "timeout_s": self.timeout_s,
            "max_sample_age_s": self.max_sample_age_s,
            "require_ramp_complete": self.require_ramp_complete,
            "max_consecutive_comm_errors": self.max_consecutive_comm_errors,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ThermalStabilizationPolicy:
        ctx = "thermal.stabilization"
        _reject_unknown_keys(d, _THERMAL_STAB_ALLOWED_KEYS, ctx)
        return cls(
            tolerance_k=(
                _req_finite_float(d, "tolerance_k", ctx) if "tolerance_k" in d else 0.1
            ),  # type: ignore[arg-type]
            max_slope_k_per_min=(
                _req_finite_float(d, "max_slope_k_per_min", ctx)
                if "max_slope_k_per_min" in d
                else 0.05
            ),  # type: ignore[arg-type]
            slope_window_s=(
                _req_finite_float(d, "slope_window_s", ctx) if "slope_window_s" in d else 30.0
            ),  # type: ignore[arg-type]
            min_slope_samples=(
                _req_int(d, "min_slope_samples", ctx) if "min_slope_samples" in d else 3
            ),
            min_slope_span_s=_req_finite_float(d, "min_slope_span_s", ctx, allow_none=True),
            dwell_s=(
                _req_finite_float(d, "dwell_s", ctx) if "dwell_s" in d else 60.0
            ),  # type: ignore[arg-type]
            timeout_s=(
                _req_finite_float(d, "timeout_s", ctx) if "timeout_s" in d else 1800.0
            ),  # type: ignore[arg-type]
            max_sample_age_s=(
                _req_finite_float(d, "max_sample_age_s", ctx) if "max_sample_age_s" in d else 5.0
            ),  # type: ignore[arg-type]
            require_ramp_complete=_req_bool(d, "require_ramp_complete", ctx, default=True),
            max_consecutive_comm_errors=(
                _req_int(d, "max_consecutive_comm_errors", ctx)
                if "max_consecutive_comm_errors" in d
                else 3
            ),
        )


def _default_sensor_labels() -> dict[str, str]:
    return {"A": "cryostat_sensor_A", "B": "cryostat_sensor_B"}


@dataclass(frozen=True)
class ThermalPlanConfig:
    """Optional Lake Shore Model 335 monitoring or controlled-temperature sweep configuration."""

    mode: Literal["monitor_only", "controlled_sweep"] = "monitor_only"
    control_loop: int = 1
    control_channel: Literal["A", "B"] = "A"
    monitor_channels: tuple[str, ...] = ("A", "B")
    sensor_labels: dict[str, str] = field(default_factory=_default_sensor_labels)
    setpoints_k: tuple[float, ...] = ()
    min_temp_k: float = 2.0
    max_temp_k: float = 400.0
    ramp_rate_k_per_min: float | None = None
    heater_range: int | None = None
    poll_interval_s: float = 0.5
    stabilization: ThermalStabilizationPolicy = field(default_factory=ThermalStabilizationPolicy)
    max_chunk_sample_age_s: float = 5.0
    missing_data_policy: Literal["fail", "mark_invalid"] = "fail"
    drift_during_sweep_policy: Literal["fail", "pause_and_restabilize", "mark_invalid"] = "fail"
    abort_thermal_policy: Literal[
        "hold_current", "restore_safe_setpoint", "disable_heater"
    ] = "hold_current"
    safe_standby_setpoint_k: float | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.monitor_channels, (tuple, str, bytes, bytearray, Mapping))
            and isinstance(self.monitor_channels, Iterable)
        ):
            object.__setattr__(self, "monitor_channels", tuple(self.monitor_channels))
        if (
            not isinstance(self.setpoints_k, (tuple, str, bytes, bytearray, Mapping))
            and isinstance(self.setpoints_k, Iterable)
        ):
            object.__setattr__(self, "setpoints_k", tuple(self.setpoints_k))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "control_loop": self.control_loop,
            "control_channel": self.control_channel,
            "monitor_channels": list(self.monitor_channels),
            "sensor_labels": dict(self.sensor_labels),
            "setpoints_k": list(self.setpoints_k),
            "min_temp_k": self.min_temp_k,
            "max_temp_k": self.max_temp_k,
            "ramp_rate_k_per_min": self.ramp_rate_k_per_min,
            "heater_range": self.heater_range,
            "poll_interval_s": self.poll_interval_s,
            "stabilization": self.stabilization.to_dict(),
            "max_chunk_sample_age_s": self.max_chunk_sample_age_s,
            "missing_data_policy": self.missing_data_policy,
            "drift_during_sweep_policy": self.drift_during_sweep_policy,
            "abort_thermal_policy": self.abort_thermal_policy,
            "safe_standby_setpoint_k": self.safe_standby_setpoint_k,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ThermalPlanConfig:
        ctx = "thermal"
        _reject_unknown_keys(d, _THERMAL_ALLOWED_KEYS, ctx)
        mode = _req_str(d, "mode", ctx) if "mode" in d else "monitor_only"
        if mode not in _VALID_THERMAL_MODES:
            raise PlanValidationError(
                [f"{ctx}.mode must be one of {sorted(_VALID_THERMAL_MODES)}, got {mode!r}"]
            )
        ctrl_ch = _req_str(d, "control_channel", ctx) if "control_channel" in d else "A"
        ctrl_ch_u = ctrl_ch.upper()
        if ctrl_ch_u not in _VALID_THERMAL_CHANNELS:
            raise PlanValidationError(
                [f"{ctx}.control_channel must be 'A' or 'B', got {ctrl_ch!r}"]
            )

        mon_raw = d.get("monitor_channels", ["A", "B"])
        if not isinstance(mon_raw, list) or not mon_raw:
            raise PlanValidationError([f"{ctx}.monitor_channels must be a non-empty list"])
        mon_chs: list[str] = []
        for idx, ch in enumerate(mon_raw):
            if not isinstance(ch, str) or ch.strip().upper() not in _VALID_THERMAL_CHANNELS:
                raise PlanValidationError(
                    [f"{ctx}.monitor_channels[{idx}] must be 'A' or 'B', got {ch!r}"]
                )
            cu = ch.strip().upper()
            if cu not in mon_chs:
                mon_chs.append(cu)

        labels_raw = d.get("sensor_labels")
        if labels_raw is None:
            labels = _default_sensor_labels()
        else:
            if not isinstance(labels_raw, dict):
                raise PlanValidationError([f"{ctx}.sensor_labels must be an object"])
            labels = {}
            for k, v in labels_raw.items():
                if not isinstance(k, str) or k.strip().upper() not in _VALID_THERMAL_CHANNELS:
                    raise PlanValidationError([f"{ctx}.sensor_labels has invalid channel {k!r}"])
                if not isinstance(v, str) or not v.strip():
                    raise PlanValidationError(
                        [f"{ctx}.sensor_labels[{k!r}] must be a non-empty string"]
                    )
                labels[k.strip().upper()] = v.strip()

        sp_raw = d.get("setpoints_k", [])
        if not isinstance(sp_raw, list):
            raise PlanValidationError([f"{ctx}.setpoints_k must be a list of numbers"])
        setpoints: list[float] = []
        for idx, sp in enumerate(sp_raw):
            if isinstance(sp, bool) or not isinstance(sp, (int, float)):
                raise PlanValidationError([f"{ctx}.setpoints_k[{idx}] must be numeric"])
            fv = float(sp)
            if not math.isfinite(fv):
                raise PlanValidationError([f"{ctx}.setpoints_k[{idx}] must be finite"])
            setpoints.append(fv)

        missing_pol = (
            _req_str(d, "missing_data_policy", ctx) if "missing_data_policy" in d else "fail"
        )
        if missing_pol not in _VALID_MISSING_DATA_POLICIES:
            raise PlanValidationError(
                [
                    f"{ctx}.missing_data_policy must be one of "
                    f"{sorted(_VALID_MISSING_DATA_POLICIES)}, got {missing_pol!r}"
                ]
            )
        drift_pol = (
            _req_str(d, "drift_during_sweep_policy", ctx)
            if "drift_during_sweep_policy" in d
            else "fail"
        )
        if drift_pol not in _VALID_DRIFT_POLICIES:
            raise PlanValidationError(
                [
                    f"{ctx}.drift_during_sweep_policy must be one of "
                    f"{sorted(_VALID_DRIFT_POLICIES)}, got {drift_pol!r}"
                ]
            )
        abort_pol = (
            _req_str(d, "abort_thermal_policy", ctx)
            if "abort_thermal_policy" in d
            else "hold_current"
        )
        if abort_pol not in _VALID_ABORT_THERMAL_POLICIES:
            raise PlanValidationError(
                [
                    f"{ctx}.abort_thermal_policy must be one of "
                    f"{sorted(_VALID_ABORT_THERMAL_POLICIES)}, got {abort_pol!r}"
                ]
            )

        stab_raw = d.get("stabilization")
        stab = (
            ThermalStabilizationPolicy.from_dict(stab_raw)
            if stab_raw is not None
            else ThermalStabilizationPolicy()
        )
        heater_rng_raw = d.get("heater_range")
        if heater_rng_raw is not None and (
            isinstance(heater_rng_raw, bool) or not isinstance(heater_rng_raw, int)
        ):
            raise PlanValidationError([f"{ctx}.heater_range must be an int or null"])

        return cls(
            mode=mode,  # type: ignore[arg-type]
            control_loop=_req_int(d, "control_loop", ctx) if "control_loop" in d else 1,
            control_channel=ctrl_ch_u,  # type: ignore[arg-type]
            monitor_channels=tuple(mon_chs),
            sensor_labels=labels,
            setpoints_k=tuple(setpoints),
            min_temp_k=(
                _req_finite_float(d, "min_temp_k", ctx) if "min_temp_k" in d else 2.0
            ),  # type: ignore[arg-type]
            max_temp_k=(
                _req_finite_float(d, "max_temp_k", ctx) if "max_temp_k" in d else 400.0
            ),  # type: ignore[arg-type]
            ramp_rate_k_per_min=_req_finite_float(
                d, "ramp_rate_k_per_min", ctx, allow_none=True
            ),
            heater_range=heater_rng_raw,
            poll_interval_s=(
                _req_finite_float(d, "poll_interval_s", ctx) if "poll_interval_s" in d else 0.5
            ),  # type: ignore[arg-type]
            stabilization=stab,
            max_chunk_sample_age_s=(
                _req_finite_float(d, "max_chunk_sample_age_s", ctx)
                if "max_chunk_sample_age_s" in d
                else 5.0
            ),  # type: ignore[arg-type]
            missing_data_policy=missing_pol,  # type: ignore[arg-type]
            drift_during_sweep_policy=drift_pol,  # type: ignore[arg-type]
            abort_thermal_policy=abort_pol,  # type: ignore[arg-type]
            safe_standby_setpoint_k=_req_finite_float(
                d, "safe_standby_setpoint_k", ctx, allow_none=True
            ),
        )


def reject_duplicate_json_keys(
    pairs: list[tuple[str, Any]],
    *,
    exc_factory: Callable[[str], Exception],
    source_desc: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise exc_factory(f"Duplicate JSON key {k!r} in {source_desc}")
        out[k] = v
    return out


@dataclass(frozen=True)
class ExperimentPlan:
    """Versioned, immutable requested experiment specification."""

    name: str
    instrument_family: InstrumentFamily
    terminals: tuple[TerminalMapping, ...]
    inner_sweep: InnerSweepAxis
    protection: ProtectionPolicy
    acquisition: AcquisitionSettings = field(default_factory=AcquisitionSettings)
    outer_axes: tuple[OuterVoltageAxis, ...] = ()
    constant_biases: tuple[ConstantBias, ...] = ()
    thermal: ThermalPlanConfig | None = None
    schema_version: int = EXPERIMENT_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "name": self.name,
            "instrument_family": self.instrument_family.value,
            "terminals": [t.to_dict() for t in self.terminals],
            "inner_sweep": self.inner_sweep.to_dict(),
            "outer_axes": [a.to_dict() for a in self.outer_axes],
            "constant_biases": [b.to_dict() for b in self.constant_biases],
            "protection": self.protection.to_dict(),
            "acquisition": self.acquisition.to_dict(),
            "metadata": dict(self.metadata),
        }
        if self.thermal is not None:
            out["thermal"] = self.thermal.to_dict()
        return out

    @classmethod
    def from_json(cls, raw_text: str, *, source_desc: str = "plan JSON") -> ExperimentPlan:
        """Load and strictly validate an ExperimentPlan from JSON text (rejects duplicate keys)."""
        raw = json.loads(
            raw_text,
            object_pairs_hook=lambda pairs: reject_duplicate_json_keys(
                pairs,
                exc_factory=lambda msg: PlanValidationError([msg]),
                source_desc=source_desc,
            ),
        )
        if not isinstance(raw, dict):
            raise PlanValidationError(
                [f"Plan JSON in {source_desc} must be an object, got {type(raw).__name__}"]
            )
        return cls.from_dict(raw)

    @classmethod
    def from_json_file(cls, path: str | Path) -> ExperimentPlan:
        """Load and strictly validate an ExperimentPlan from a JSON file path."""
        plan_path = Path(path)
        return cls.from_json(
            plan_path.read_text(encoding="utf-8"),
            source_desc=f"plan {plan_path}",
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExperimentPlan:
        _reject_unknown_keys(d, _PLAN_ALLOWED_KEYS, "plan")
        schema_ver = _req_int(d, "schema_version", "plan")
        if schema_ver != EXPERIMENT_SCHEMA_VERSION:
            raise PlanValidationError(
                [
                    f"Unsupported plan schema_version {schema_ver}; "
                    f"expected {EXPERIMENT_SCHEMA_VERSION}"
                ]
            )

        fam_str = _req_str(d, "instrument_family", "plan")
        try:
            family = InstrumentFamily(fam_str)
        except ValueError as exc:
            raise PlanValidationError([f"Unsupported instrument_family: {fam_str!r}"]) from exc

        terms_raw = d.get("terminals")
        if not isinstance(terms_raw, list) or not terms_raw:
            raise PlanValidationError(["plan.terminals must be a non-empty list"])
        terminals = tuple(TerminalMapping.from_dict(item, i) for i, item in enumerate(terms_raw))

        if "inner_sweep" not in d:
            raise PlanValidationError(["plan missing required field 'inner_sweep'"])
        inner_sweep = InnerSweepAxis.from_dict(d["inner_sweep"])

        outer_raw = d.get("outer_axes", [])
        if not isinstance(outer_raw, list):
            raise PlanValidationError(["plan.outer_axes must be a list"])
        outer_axes = tuple(OuterVoltageAxis.from_dict(item, i) for i, item in enumerate(outer_raw))

        const_raw = d.get("constant_biases", [])
        if not isinstance(const_raw, list):
            raise PlanValidationError(["plan.constant_biases must be a list"])
        constant_biases = tuple(ConstantBias.from_dict(item, i) for i, item in enumerate(const_raw))

        if "protection" not in d:
            raise PlanValidationError(["plan missing required field 'protection'"])
        protection = ProtectionPolicy.from_dict(d["protection"])

        declared_roles = [t.role.strip() for t in terminals if t.role.strip()]
        seen_diff_pairs: dict[tuple[str, str], str] = {}
        for diff_key in protection.max_differential_voltage:
            try:
                ra, rb = resolve_differential_key(diff_key, declared_roles)
            except ValueError as exc:
                raise PlanValidationError([str(exc)]) from exc
            canon_pair = (ra, rb) if ra < rb else (rb, ra)
            if canon_pair in seen_diff_pairs:
                raise PlanValidationError(
                    [
                        f"protection.max_differential_voltage has duplicate differential pair "
                        f"{canon_pair[0]!r}-{canon_pair[1]!r} "
                        f"({seen_diff_pairs[canon_pair]!r} vs {diff_key!r})"
                    ]
                )
            seen_diff_pairs[canon_pair] = diff_key

        acq_raw = d.get("acquisition", {})
        acquisition = AcquisitionSettings.from_dict(acq_raw)

        thermal_raw = d.get("thermal")
        thermal: ThermalPlanConfig | None = None
        if thermal_raw is not None:
            if not isinstance(thermal_raw, dict):
                raise PlanValidationError(["plan.thermal must be an object or null"])
            thermal = ThermalPlanConfig.from_dict(thermal_raw)

        meta_raw = d.get("metadata", {})
        if not isinstance(meta_raw, dict):
            raise PlanValidationError(["plan.metadata must be an object"])

        return cls(
            schema_version=schema_ver,
            name=_req_str(d, "name", "plan"),
            instrument_family=family,
            terminals=terminals,
            inner_sweep=inner_sweep,
            outer_axes=outer_axes,
            constant_biases=constant_biases,
            protection=protection,
            acquisition=acquisition,
            thermal=thermal,
            metadata=dict(meta_raw),
        )
