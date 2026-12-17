"""Immutable, versioned ExperimentPlan schema (Issues #6 & #12)."""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pyvar3.exceptions import PlanValidationError
from pyvar3.instruments.capabilities import (
    ADCType,
    InstrumentFamily,
    SweepMode,
    compute_sweep_grid,
)

EXPERIMENT_SCHEMA_VERSION = 2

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
        "adc_mode",
        "adc_n",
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
    adc_type: ADCType = ADCType.HSADC
    filter_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "slot": self.slot,
            "measure_current": self.measure_current,
            "measure_voltage": self.measure_voltage,
            "current_range_code": self.current_range_code,
            "voltage_range_code": self.voltage_range_code,
            "adc_type": int(self.adc_type),
            "filter_enabled": self.filter_enabled,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], idx: int = 0) -> TerminalMapping:
        ctx = f"terminals[{idx}]"
        _reject_unknown_keys(d, _TERMINAL_ALLOWED_KEYS, ctx)
        adc_raw = _req_int(d, "adc_type", ctx) if "adc_type" in d else int(ADCType.HSADC)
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


@dataclass(frozen=True)
class AcquisitionSettings:
    """Explicit ADC, timing, wait, auto-abort, and output format parameters."""

    adc_mode: int = 0
    adc_n: int = 1
    auto_zero: bool = False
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "adc_mode": self.adc_mode,
            "adc_n": self.adc_n,
            "auto_zero": self.auto_zero,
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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AcquisitionSettings:
        ctx = "acquisition"
        _reject_unknown_keys(d, _ACQUISITION_ALLOWED_KEYS, ctx)
        out_fmt = d.get("output_format")
        if out_fmt is not None and (isinstance(out_fmt, bool) or not isinstance(out_fmt, int)):
            raise PlanValidationError([f"{ctx}.output_format must be int or null"])
        return cls(
            adc_mode=_req_int(d, "adc_mode", ctx) if "adc_mode" in d else 0,
            adc_n=_req_int(d, "adc_n", ctx) if "adc_n" in d else 1,
            auto_zero=_req_bool(d, "auto_zero", ctx, default=False),
            hold_s=(
                _req_finite_float(d, "hold_s", ctx) if "hold_s" in d else 0.0
            ),  # type: ignore[arg-type]
            delay_s=(
                _req_finite_float(d, "delay_s", ctx) if "delay_s" in d else 0.0
            ),  # type: ignore[arg-type]
            step_delay_s=(
                _req_finite_float(d, "step_delay_s", ctx) if "step_delay_s" in d else 0.0
            ),  # type: ignore[arg-type]
            wait_source_coeff=(
                _req_finite_float(d, "wait_source_coeff", ctx)
                if "wait_source_coeff" in d
                else 1.0
            ),  # type: ignore[arg-type]
            wait_source_offset_s=(
                _req_finite_float(d, "wait_source_offset_s", ctx)
                if "wait_source_offset_s" in d
                else 0.0
            ),  # type: ignore[arg-type]
            wait_meas_coeff=(
                _req_finite_float(d, "wait_meas_coeff", ctx)
                if "wait_meas_coeff" in d
                else 1.0
            ),  # type: ignore[arg-type]
            wait_meas_offset_s=(
                _req_finite_float(d, "wait_meas_offset_s", ctx)
                if "wait_meas_offset_s" in d
                else 0.0
            ),  # type: ignore[arg-type]
            auto_abort_on_compliance=_req_bool(
                d, "auto_abort_on_compliance", ctx, default=True
            ),
            post_sweep_state=_req_int(d, "post_sweep_state", ctx) if "post_sweep_state" in d else 1,
            timestamps_enabled=_req_bool(d, "timestamps_enabled", ctx, default=False),
            output_format=out_fmt,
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
    schema_version: int = EXPERIMENT_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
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
            metadata=dict(meta_raw),
        )
