"""Pre-energize ExperimentPlan compiler and safety validator (Issues #6 & #12)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Literal

from pyvar3.exceptions import PlanValidationError, SafetyViolationError
from pyvar3.experiment.plan import (
    EXPERIMENT_SCHEMA_VERSION,
    ExperimentPlan,
    ThermalPlanConfig,
    resolve_differential_key,
)
from pyvar3.experiment.presets import (
    ResolvedAcquisitionProfile,
    parse_acquisition_preset,
    resolve_acquisition_profile,
)
from pyvar3.instruments import flex_commands as fc
from pyvar3.instruments.base import BiasCommandSpec, ChannelSetupSpec, SweepExecutionConfig
from pyvar3.instruments.capabilities import (
    CURRENT_RANGE_FULLSCALE_A,
    FAMILY_COMPATIBLE_MODULE_TYPES,
    VOLTAGE_RANGE_FULLSCALE_V,
    ADCType,
    InstrumentFamily,
    MainframeInventory,
    SMUModuleType,
    SMUSlotCapability,
    expected_slots_for_mainframe,
    max_sweep_steps_for_family,
    validate_slot_capability,
    validate_slot_footprints,
)
from pyvar3.instruments.flex_parser import (
    ExpectedSweepSchema,
    check_source_grid_distinguishable,
    possible_dac_voltages_v,
)

_MAX_BUFFER_ITEMS_E5270B = 34034  # E5260-90010 Error 260 limit
_DEFAULT_UNSPECIFIED_ICOMP_A = 1e-4  # Fallback current compliance when explicitly permitted
_ADC_INTEGRATION_MODE_NAMES: dict[int, str] = {
    0: "AUTO",
    1: "MANUAL",
    2: "PLC",
}


def _describe_current_range(code: int) -> dict[str, Any]:
    if code == 0:
        return {
            "code": 0,
            "mode": "AUTO",
            "floor_a": None,
            "full_scale_a": None,
        }
    full_scale = CURRENT_RANGE_FULLSCALE_A.get(abs(code))
    if code > 0:
        return {
            "code": code,
            "mode": "LIMITED_AUTO",
            "floor_a": full_scale,
            "full_scale_a": full_scale,
        }
    return {
        "code": code,
        "mode": "FIXED",
        "floor_a": None,
        "full_scale_a": full_scale,
    }


def _describe_voltage_range(code: int) -> dict[str, Any]:
    if code == 0:
        return {
            "code": 0,
            "mode": "AUTO",
            "floor_v": None,
            "full_scale_v": None,
        }
    full_scale = VOLTAGE_RANGE_FULLSCALE_V.get(abs(code))
    if code > 0:
        return {
            "code": code,
            "mode": "LIMITED_AUTO",
            "floor_v": full_scale,
            "full_scale_v": full_scale,
        }
    return {
        "code": code,
        "mode": "FIXED",
        "floor_v": None,
        "full_scale_v": full_scale,
    }


@dataclass(frozen=True)
class CurvePointSet:
    """One outer-loop point's constant/outer biases plus sweep trajectory info."""

    curve_index: int
    outer_coords: dict[str, float]
    constant_biases: dict[str, float]
    bias_commands: tuple[BiasCommandSpec, ...]
    temperature_setpoint_k: float | None = None
    temperature_index: int | None = None


@dataclass(frozen=True)
class CompiledExperimentPlan:
    """Validated, ready-to-run experiment specification derived before energizing."""

    plan: ExperimentPlan
    inventory: MainframeInventory
    role_to_slot: dict[str, int]
    slot_to_role: dict[int, str]
    execution_config: SweepExecutionConfig
    curves: tuple[CurvePointSet, ...]
    inner_grid_v: tuple[float, ...]
    simultaneous_measurement_eligible: bool
    simultaneous_measurement_reasons: tuple[str, ...]
    preview_commands: tuple[str, ...]
    warnings: tuple[str, ...]
    acquisition_profile: ResolvedAcquisitionProfile | None = None
    temperature_setpoints_k: tuple[float, ...] = ()

    @property
    def total_curves(self) -> int:
        return len(self.curves)

    @property
    def total_points(self) -> int:
        return len(self.curves) * self.execution_config.expected_schema.expected_points

    def _channel_provenance(self) -> list[dict[str, Any]]:
        setup_by_slot = {s.slot: s for s in self.execution_config.channel_setups}
        outer_by_role = {ax.role: ax for ax in self.plan.outer_axes}
        const_by_role = {cb.role: cb for cb in self.plan.constant_biases}
        bias_by_slot = {b.slot: b for b in self.curves[0].bias_commands} if self.curves else {}
        profile = self.acquisition_profile

        channels: list[dict[str, Any]] = []
        for term in self.plan.terminals:
            spec = setup_by_slot.get(term.slot)
            cap = self.inventory.slots.get(term.slot)
            if term.role == self.plan.inner_sweep.role:
                axis_kind = "inner_sweep"
                src_rng = self.execution_config.inner_v_range
                src_icomp = self.execution_config.inner_icomp_a
                src_pcomp = self.execution_config.inner_pcomp_w
            elif term.role in outer_by_role:
                ax = outer_by_role[term.role]
                axis_kind = "outer_axis"
                src_rng = ax.source_range_code
                bias_cmd = bias_by_slot.get(term.slot)
                src_icomp = (
                    bias_cmd.current_compliance_a
                    if bias_cmd is not None
                    else (
                        ax.current_compliance_a
                        if ax.current_compliance_a is not None
                        else _DEFAULT_UNSPECIFIED_ICOMP_A
                    )
                )
                src_pcomp = None
            else:
                cb = const_by_role.get(term.role)
                axis_kind = "constant_bias"
                src_rng = cb.source_range_code if cb is not None else 0
                bias_cmd = bias_by_slot.get(term.slot)
                src_icomp = (
                    bias_cmd.current_compliance_a
                    if bias_cmd is not None
                    else (
                        cb.current_compliance_a
                        if cb is not None and cb.current_compliance_a is not None
                        else _DEFAULT_UNSPECIFIED_ICOMP_A
                    )
                )
                src_pcomp = None

            if profile is not None:
                resolved_adc = profile.terminal_adcs[term.role]
                adc_source = profile.terminal_adc_sources[term.role]
            else:
                resolved_adc = term.adc_type if term.adc_type is not None else ADCType.HSADC
                adc_source = "override" if term.adc_type is not None else "default"

            if resolved_adc == ADCType.HSADC:
                adc_mode = self.execution_config.hsadc_mode
                adc_n = self.execution_config.hsadc_n
            else:
                adc_mode = self.execution_config.hradc_mode
                adc_n = self.execution_config.hradc_n

            i_code = spec.current_range_code if spec is not None else term.current_range_code
            v_code = spec.voltage_range_code if spec is not None else term.voltage_range_code
            cmm_mode = spec.cmm_mode if spec is not None else (2 if term.measure_voltage else 1)

            channels.append(
                {
                    "role": term.role,
                    "slot": term.slot,
                    "module_type": cap.module_type.value if cap is not None else None,
                    "axis_kind": axis_kind,
                    "measure_quantity": (
                        "V" if term.measure_voltage else ("I" if term.measure_current else "NONE")
                    ),
                    "cmm_mode": cmm_mode,
                    "programmed_current_range": (
                        _describe_current_range(i_code) if term.measure_current else None
                    ),
                    "actual_current_range": "unknown" if term.measure_current else None,
                    "programmed_voltage_range": (
                        _describe_voltage_range(v_code) if term.measure_voltage else None
                    ),
                    "actual_voltage_range": "unknown" if term.measure_voltage else None,
                    "source_range_code": src_rng,
                    "source_range_mode": "AUTO" if src_rng == 0 else "LIMITED_AUTO",
                    "source_range_floor_v": (
                        None if src_rng == 0 else VOLTAGE_RANGE_FULLSCALE_V.get(src_rng)
                    ),
                    "source_compliance_a": src_icomp,
                    "power_compliance_w": src_pcomp,
                    "adc_type": resolved_adc.name,
                    "adc_type_code": int(resolved_adc),
                    "adc_source": adc_source,
                    "adc_integration_mode": adc_mode,
                    "adc_integration_mode_name": _ADC_INTEGRATION_MODE_NAMES.get(
                        adc_mode, str(adc_mode)
                    ),
                    "adc_integration_n": adc_n,
                    "auto_zero": self.execution_config.auto_zero,
                    "filter_enabled": term.filter_enabled,
                }
            )
        return channels

    def to_dict(self) -> dict[str, Any]:
        eff_acq = (
            self.acquisition_profile.to_dict()
            if self.acquisition_profile is not None
            else {
                "preset": None,
                "hsadc_mode": self.execution_config.hsadc_mode,
                "hsadc_n": self.execution_config.hsadc_n,
                "hradc_mode": self.execution_config.hradc_mode,
                "hradc_n": self.execution_config.hradc_n,
                "auto_zero": self.execution_config.auto_zero,
            }
        )
        out: dict[str, Any] = {
            "schema_version": self.plan.schema_version,
            "name": self.plan.name,
            "instrument_family": self.inventory.family.value,
            "fmt": self.execution_config.fmt,
            "fmt_mode": self.execution_config.fmt_mode,
            "acquisition_preset": eff_acq["preset"],
            "effective_acquisition": eff_acq,
            "role_to_slot": dict(self.role_to_slot),
            "measured_slots": list(self.execution_config.mm_channels),
            "channels": self._channel_provenance(),
            "inner_grid_points": len(self.inner_grid_v),
            "total_curves": self.total_curves,
            "total_points": self.total_points,
            "simultaneous_measurement_eligible": self.simultaneous_measurement_eligible,
            "simultaneous_measurement_reasons": list(self.simultaneous_measurement_reasons),
            "preview_commands": list(self.preview_commands),
            "warnings": list(self.warnings),
        }
        if self.plan.thermal is not None:
            th = self.plan.thermal
            out["thermal"] = {
                "mode": th.mode,
                "control_loop": th.control_loop,
                "control_channel": th.control_channel,
                "monitor_channels": list(th.monitor_channels),
                "sensor_labels": dict(th.sensor_labels),
                "setpoints_k": list(self.temperature_setpoints_k),
                "abort_thermal_policy": th.abort_thermal_policy,
                "drift_during_sweep_policy": th.drift_during_sweep_policy,
                "missing_data_policy": th.missing_data_policy,
                "junction_temperature_measured": False,
            }
        return out


def _validate_thermal_config(
    th: ThermalPlanConfig,
    errors: list[str],
    safety_errors: list[str],
) -> None:
    if th.mode not in ("monitor_only", "controlled_sweep"):
        errors.append(f"thermal.mode invalid: {th.mode!r}")
    if isinstance(th.control_loop, bool) or th.control_loop not in (1, 2):
        errors.append(f"thermal.control_loop must be 1 or 2, got {th.control_loop!r}")
    if th.control_channel not in ("A", "B"):
        errors.append(f"thermal.control_channel must be 'A' or 'B', got {th.control_channel!r}")
    if not th.monitor_channels or any(ch not in ("A", "B") for ch in th.monitor_channels):
        errors.append(
            f"thermal.monitor_channels must be a non-empty subset of ('A', 'B'), "
            f"got {th.monitor_channels!r}"
        )
    if th.mode == "controlled_sweep" and th.control_channel not in th.monitor_channels:
        errors.append(
            f"thermal.control_channel {th.control_channel!r} must be included in "
            f"monitor_channels {list(th.monitor_channels)}"
        )

    def _pos_finite(val: Any, label: str, *, allow_zero: bool = False) -> float | None:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            errors.append(f"{label} must be a finite number, got {val!r}")
            return None
        fv = float(val)
        if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
            op = ">= 0" if allow_zero else "> 0"
            errors.append(f"{label} must be finite {op}, got {val!r}")
            return None
        return fv

    min_t = _pos_finite(th.min_temp_k, "thermal.min_temp_k")
    max_t = _pos_finite(th.max_temp_k, "thermal.max_temp_k")
    if min_t is not None and max_t is not None and min_t >= max_t:
        errors.append(f"thermal.min_temp_k ({min_t}) must be < max_temp_k ({max_t})")

    _pos_finite(th.poll_interval_s, "thermal.poll_interval_s")
    _pos_finite(th.max_chunk_sample_age_s, "thermal.max_chunk_sample_age_s")

    if th.ramp_rate_k_per_min is not None:
        rr = _pos_finite(th.ramp_rate_k_per_min, "thermal.ramp_rate_k_per_min")
        if rr is not None and not (0.1 <= rr <= 100.0):
            errors.append(
                f"thermal.ramp_rate_k_per_min must be in 0.1..100.0 K/min, got {rr}"
            )
    if th.heater_range is not None and (
        isinstance(th.heater_range, bool) or th.heater_range not in (0, 1, 2, 3)
    ):
        errors.append(f"thermal.heater_range must be 0..3 or null, got {th.heater_range!r}")

    if th.mode == "controlled_sweep":
        if not th.setpoints_k:
            errors.append("thermal.setpoints_k must be non-empty in 'controlled_sweep' mode")
        for idx, sp in enumerate(th.setpoints_k):
            sp_v = _pos_finite(sp, f"thermal.setpoints_k[{idx}]")
            if sp_v is not None and min_t is not None and max_t is not None:
                if not (min_t <= sp_v <= max_t):
                    safety_errors.append(
                        f"thermal.setpoints_k[{idx}]={sp_v} K outside allowed bounds "
                        f"[{min_t}, {max_t}] K"
                    )
    elif th.setpoints_k:
        errors.append("thermal.setpoints_k must be empty in 'monitor_only' mode")

    if th.abort_thermal_policy not in ("hold_current", "restore_safe_setpoint", "disable_heater"):
        errors.append(f"thermal.abort_thermal_policy invalid: {th.abort_thermal_policy!r}")
    if th.abort_thermal_policy == "restore_safe_setpoint":
        if th.safe_standby_setpoint_k is None:
            errors.append(
                "thermal.safe_standby_setpoint_k is required when "
                "abort_thermal_policy='restore_safe_setpoint'"
            )
        else:
            sb = _pos_finite(th.safe_standby_setpoint_k, "thermal.safe_standby_setpoint_k")
            if sb is not None and min_t is not None and max_t is not None:
                if not (min_t <= sb <= max_t):
                    safety_errors.append(
                        f"thermal.safe_standby_setpoint_k={sb} K outside allowed bounds "
                        f"[{min_t}, {max_t}] K"
                    )

    if th.missing_data_policy not in ("fail", "mark_invalid"):
        errors.append(f"thermal.missing_data_policy invalid: {th.missing_data_policy!r}")
    if th.drift_during_sweep_policy not in ("fail", "pause_and_restabilize", "mark_invalid"):
        errors.append(
            f"thermal.drift_during_sweep_policy invalid: {th.drift_during_sweep_policy!r}"
        )

    stab = th.stabilization
    _pos_finite(stab.tolerance_k, "thermal.stabilization.tolerance_k")
    _pos_finite(stab.max_slope_k_per_min, "thermal.stabilization.max_slope_k_per_min")
    sw = _pos_finite(stab.slope_window_s, "thermal.stabilization.slope_window_s")
    if isinstance(stab.min_slope_samples, bool) or stab.min_slope_samples < 2:
        errors.append(
            f"thermal.stabilization.min_slope_samples must be int >= 2, "
            f"got {stab.min_slope_samples!r}"
        )
    if stab.min_slope_span_s is not None:
        span = _pos_finite(
            stab.min_slope_span_s, "thermal.stabilization.min_slope_span_s", allow_zero=True
        )
        if span is not None and sw is not None and span > sw:
            errors.append(
                f"thermal.stabilization.min_slope_span_s ({span}) must be <= slope_window_s ({sw})"
            )
    _pos_finite(stab.dwell_s, "thermal.stabilization.dwell_s", allow_zero=True)
    _pos_finite(stab.timeout_s, "thermal.stabilization.timeout_s")
    _pos_finite(stab.max_sample_age_s, "thermal.stabilization.max_sample_age_s")
    if not isinstance(stab.require_ramp_complete, bool):
        errors.append(
            f"thermal.stabilization.require_ramp_complete must be a bool, "
            f"got {stab.require_ramp_complete!r}"
        )
    if (
        isinstance(stab.max_consecutive_comm_errors, bool)
        or stab.max_consecutive_comm_errors < 1
    ):
        errors.append(
            "thermal.stabilization.max_consecutive_comm_errors must be int >= 1, "
            f"got {stab.max_consecutive_comm_errors!r}"
        )


class PlanCompiler:
    """Validates an ExperimentPlan against hardware inventory and electrical safety rules."""

    @staticmethod
    def compile(plan: ExperimentPlan, inventory: MainframeInventory) -> CompiledExperimentPlan:
        errors: list[str] = []
        safety_errors: list[str] = []
        warnings: list[str] = []

        if (
            isinstance(plan.schema_version, bool)
            or plan.schema_version != EXPERIMENT_SCHEMA_VERSION
        ):
            errors.append(
                f"Unsupported schema_version {plan.schema_version}; "
                f"expected {EXPERIMENT_SCHEMA_VERSION}"
            )
        if not plan.name.strip():
            errors.append("Plan name must be non-empty")
        if plan.instrument_family != inventory.family:
            errors.append(
                f"Plan targets {plan.instrument_family.value}, "
                f"but inventory is {inventory.family.value}"
            )

        max_slots = expected_slots_for_mainframe(inventory.family, inventory.model)
        compatible_modules = FAMILY_COMPATIBLE_MODULE_TYPES[inventory.family]
        canon_slot_caps: dict[int, SMUSlotCapability] = {}
        for inv_slot, inv_cap in sorted(inventory.slots.items()):
            if isinstance(inv_slot, bool) or not isinstance(inv_slot, int):
                errors.append(f"Inventory slot key must be an integer, got {inv_slot!r}")
                continue
            if not (1 <= inv_slot <= max_slots):
                errors.append(
                    f"Inventory slot {inv_slot} is outside {inventory.family.value} "
                    f"({inventory.model or 'default'}) frame range 1..{max_slots}"
                )
            if not isinstance(inv_cap, SMUSlotCapability):
                errors.append(
                    f"Inventory slot {inv_slot} must be SMUSlotCapability, "
                    f"got {type(inv_cap).__name__}"
                )
                continue
            if isinstance(inv_cap.slot, bool) or inv_cap.slot != inv_slot:
                errors.append(
                    f"Inventory slot key {inv_slot} does not match capability slot {inv_cap.slot}"
                )
            if inv_cap.module_type not in compatible_modules:
                errors.append(
                    f"Inventory slot {inv_slot} module {inv_cap.module_type.value} is "
                    f"incompatible with {inventory.family.value}"
                )
            try:
                canon_slot_caps[inv_slot] = validate_slot_capability(
                    inv_cap, slot_label=f"Inventory slot {inv_slot}"
                )
            except ValueError as exc:
                errors.append(str(exc))
        try:
            validate_slot_footprints(
                inventory.slots,
                family=inventory.family,
                max_slots=max_slots,
            )
        except ValueError as exc:
            errors.append(str(exc))

        # 1. Terminal uniqueness & slot existence checks.
        role_to_term = {}
        role_to_slot: dict[str, int] = {}
        slot_to_role: dict[int, str] = {}
        slot_caps: dict[int, SMUSlotCapability] = {}

        for term in plan.terminals:
            if not term.role.strip():
                errors.append("Terminal role must be non-empty")
                continue
            if term.role != term.role.strip():
                errors.append(
                    f"Terminal role {term.role!r} must not have leading or trailing whitespace"
                )
                continue
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in term.role):
                errors.append(
                    f"Terminal role {term.role!r} must not contain newlines or control characters"
                )
                continue
            if term.role in role_to_term:
                errors.append(f"Duplicate terminal role {term.role!r}")
                continue
            if isinstance(term.slot, bool) or not isinstance(term.slot, int):
                errors.append(
                    f"Terminal {term.role!r} slot must be an integer, got {term.slot!r}"
                )
                continue
            if term.slot in slot_to_role:
                errors.append(
                    f"Duplicate physical slot {term.slot} assigned to {slot_to_role[term.slot]!r} "
                    f"and {term.role!r}"
                )
                continue
            cap = inventory.slots.get(term.slot)
            if cap is None:
                errors.append(
                    f"Terminal {term.role!r} requests slot {term.slot}, which is absent from "
                    f"inventory slots {sorted(inventory.slots)}"
                )
                continue
            canon_cap = canon_slot_caps.get(term.slot, cap)
            if not isinstance(term.measure_current, bool):
                errors.append(
                    f"Terminal {term.role!r} measure_current must be a bool, "
                    f"got {term.measure_current!r}"
                )
            if not isinstance(term.measure_voltage, bool):
                errors.append(
                    f"Terminal {term.role!r} measure_voltage must be a bool, "
                    f"got {term.measure_voltage!r}"
                )
            if not isinstance(term.filter_enabled, bool):
                errors.append(
                    f"Terminal {term.role!r} filter_enabled must be a bool, "
                    f"got {term.filter_enabled!r}"
                )
            if term.measure_current and term.measure_voltage:
                errors.append(
                    f"Terminal {term.role!r} cannot select both measure_current and "
                    "measure_voltage in a single MM pass"
                )
            if isinstance(term.current_range_code, bool) or not isinstance(
                term.current_range_code, int
            ):
                errors.append(
                    f"Terminal {term.role!r} current_range_code must be an integer, "
                    f"got {term.current_range_code!r}"
                )
            elif term.measure_current and term.current_range_code not in (
                cap.valid_i_meas_ranges & canon_cap.valid_i_meas_ranges
            ):
                errors.append(
                    f"Slot {term.slot} ({cap.module_type.value}) does not support current range "
                    f"code {term.current_range_code} (has_verified_asu={cap.has_verified_asu})"
                )
            if isinstance(term.voltage_range_code, bool) or not isinstance(
                term.voltage_range_code, int
            ):
                errors.append(
                    f"Terminal {term.role!r} voltage_range_code must be an integer, "
                    f"got {term.voltage_range_code!r}"
                )
            elif term.measure_voltage and term.voltage_range_code not in (
                cap.valid_v_meas_ranges & canon_cap.valid_v_meas_ranges
            ):
                errors.append(
                    f"Slot {term.slot} ({cap.module_type.value}) does not support voltage meas "
                    f"range code {term.voltage_range_code}"
                )
            if term.adc_type is not None and (
                isinstance(term.adc_type, bool)
                or not isinstance(term.adc_type, int)
                or term.adc_type not in (int(ADCType.HSADC), int(ADCType.HRADC))
            ):
                errors.append(
                    f"Terminal {term.role!r} adc_type invalid: {term.adc_type!r}"
                )

            role_to_term[term.role] = term
            role_to_slot[term.role] = term.slot
            slot_to_role[term.slot] = term.role
            slot_caps[term.slot] = canon_cap

        measured_terms = [t for t in plan.terminals if t.measure_current or t.measure_voltage]
        if not measured_terms:
            errors.append("At least one terminal must measure current or voltage")

        # 2. Validate role assignments across inner sweep, outer axes, and constant biases.
        assigned_roles: set[str] = set()
        inner = plan.inner_sweep
        if inner.role not in role_to_term:
            errors.append(f"inner_sweep.role {inner.role!r} is not declared in terminals")
        assigned_roles.add(inner.role)

        inner_bounds_ok = True
        if (
            isinstance(inner.start_v, bool)
            or isinstance(inner.stop_v, bool)
            or not isinstance(inner.start_v, (int, float))
            or not isinstance(inner.stop_v, (int, float))
            or not (math.isfinite(float(inner.start_v)) and math.isfinite(float(inner.stop_v)))
        ):
            errors.append("inner_sweep start_v and stop_v must be finite")
            inner_bounds_ok = False
        max_steps = max_sweep_steps_for_family(inventory.family)
        if (
            isinstance(inner.steps, bool)
            or not isinstance(inner.steps, int)
            or inner.steps < 1
            or inner.steps > max_steps
        ):
            errors.append(
                f"inner_sweep.steps must be 1..{max_steps} for {inventory.family.value}, "
                f"got {inner.steps}"
            )
        if isinstance(inner.mode, bool) or not hasattr(inner.mode, "is_log"):
            errors.append(f"inner_sweep.mode must be a valid SweepMode, got {inner.mode!r}")
        elif inner_bounds_ok and inner.mode.is_log and (
            inner.start_v == 0.0 or inner.stop_v == 0.0 or (inner.start_v * inner.stop_v) < 0
        ):
            errors.append(
                "Log sweep start_v and stop_v must be non-zero and have identical polarity"
            )
        if (
            isinstance(inner.source_range_code, bool)
            or not isinstance(inner.source_range_code, int)
            or inner.source_range_code < 0
        ):
            errors.append(
                "inner_sweep.source_range_code must be non-negative (>= 0), "
                f"got {inner.source_range_code!r}"
            )
        elif inner.role in role_to_slot:
            inner_cap = slot_caps[role_to_slot[inner.role]]
            raw_inner_cap = inventory.slots[role_to_slot[inner.role]]
            if inner.source_range_code not in (
                inner_cap.valid_v_source_ranges & raw_inner_cap.valid_v_source_ranges
            ):
                errors.append(
                    f"Slot {inner_cap.slot} ({inner_cap.module_type.value}) does not support "
                    f"source voltage range code {inner.source_range_code}"
                )

        outer_grids: list[tuple[str, tuple[float, ...], int, float | None]] = []
        for ax in plan.outer_axes:
            if ax.role not in role_to_term:
                errors.append(f"outer axis role {ax.role!r} is not declared in terminals")
            elif ax.role in assigned_roles:
                errors.append(f"Role {ax.role!r} assigned multiple times across sweep/bias")
            assigned_roles.add(ax.role)
            if (
                isinstance(ax.source_range_code, bool)
                or not isinstance(ax.source_range_code, int)
                or ax.source_range_code < 0
            ):
                errors.append(f"outer axis {ax.role!r} source_range_code must be >= 0")
            try:
                vals = ax.resolved_values()
                outer_grids.append((ax.role, vals, ax.source_range_code, ax.current_compliance_a))
            except (ValueError, TypeError) as exc:
                errors.append(str(exc))

        const_map: dict[str, tuple[float, int, float | None]] = {}
        for cb in plan.constant_biases:
            if cb.role not in role_to_term:
                errors.append(f"constant bias role {cb.role!r} is not declared in terminals")
            elif cb.role in assigned_roles:
                errors.append(f"Role {cb.role!r} assigned multiple times across sweep/bias")
            assigned_roles.add(cb.role)
            if (
                isinstance(cb.voltage_v, bool)
                or not isinstance(cb.voltage_v, (int, float))
                or not math.isfinite(float(cb.voltage_v))
            ):
                errors.append(f"constant bias {cb.role!r} voltage_v must be finite")
            if (
                isinstance(cb.source_range_code, bool)
                or not isinstance(cb.source_range_code, int)
                or cb.source_range_code < 0
            ):
                errors.append(f"constant bias {cb.role!r} source_range_code must be >= 0")
            if (
                not isinstance(cb.voltage_v, bool)
                and isinstance(cb.voltage_v, (int, float))
                and math.isfinite(float(cb.voltage_v))
            ):
                const_map[cb.role] = (
                    float(cb.voltage_v),
                    cb.source_range_code,
                    cb.current_compliance_a,
                )

        for role in role_to_term:
            if role not in assigned_roles:
                errors.append(
                    f"Declared terminal {role!r} has no voltage assignment "
                    "(inner, outer, or constant)"
                )

        # 3. Acquisition parameter validation before compiling.
        acq = plan.acquisition
        default_fmt = 21 if inventory.family == InstrumentFamily.E5270B else 11
        fmt = default_fmt if acq.output_format is None else acq.output_format
        if isinstance(fmt, bool) or not isinstance(fmt, int) or fmt not in (1, 5, 11, 15, 21, 25):
            errors.append(f"Unsupported ASCII output_format {fmt!r} (expected 1,5,11,15,21,25)")
        if isinstance(acq.post_sweep_state, bool) or acq.post_sweep_state not in (1, 2):
            errors.append(
                f"acquisition.post_sweep_state must be 1 or 2, got {acq.post_sweep_state!r}"
            )
        if isinstance(acq.adc_mode, bool) or not isinstance(acq.adc_mode, int):
            errors.append(f"acquisition.adc_mode must be an int, got {acq.adc_mode!r}")
        if isinstance(acq.adc_n, bool) or not isinstance(acq.adc_n, int):
            errors.append(f"acquisition.adc_n must be an int, got {acq.adc_n!r}")
        if acq.preset is not None:
            try:
                parse_acquisition_preset(acq.preset)
            except ValueError as exc:
                errors.append(str(exc))
        for opt_name in ("hsadc_mode", "hsadc_n", "hradc_mode", "hradc_n"):
            oval = getattr(acq, opt_name)
            if oval is not None and (isinstance(oval, bool) or not isinstance(oval, int)):
                errors.append(f"acquisition.{opt_name} must be an int or null, got {oval!r}")
        for bname in ("auto_zero", "auto_abort_on_compliance", "timestamps_enabled"):
            bval = getattr(acq, bname)
            if not isinstance(bval, bool):
                errors.append(f"acquisition.{bname} must be a bool, got {bval!r}")
        if plan.thermal is not None:
            _validate_thermal_config(plan.thermal, errors, safety_errors)
        time_limits: tuple[tuple[str, float], ...] = (
            ("hold_s", 655.35),
            ("delay_s", 65.535),
            ("step_delay_s", 1.0),
            ("wait_source_offset_s", 1.0),
            ("wait_meas_offset_s", 1.0),
        )
        for tname, tmax in time_limits:
            tval = getattr(acq, tname)
            if (
                isinstance(tval, bool)
                or not isinstance(tval, (int, float))
                or not math.isfinite(float(tval))
                or not (0.0 <= float(tval) <= tmax)
            ):
                errors.append(f"acquisition.{tname} must be in 0..{tmax} s, got {tval!r}")
        for cname in ("wait_source_coeff", "wait_meas_coeff"):
            cval = getattr(acq, cname)
            if (
                isinstance(cval, bool)
                or not isinstance(cval, (int, float))
                or not math.isfinite(float(cval))
                or not (0.0 <= float(cval) <= 10.0)
            ):
                errors.append(f"acquisition.{cname} must be in 0..10, got {cval!r}")

        # Early bailout on structural errors before safety envelope checks.
        if errors:
            raise PlanValidationError(errors)

        # 4. Compute exact inner grid and validate electrical safety + compliance + trajectory.
        inner_grid = inner.grid()
        role_voltages_bounds: dict[str, tuple[float, float]] = {}

        # Inner role peak voltage includes 0 V initial/shutdown state for transition checks.
        inner_min = min(inner_grid)
        inner_max = max(inner_grid)
        role_voltages_bounds[inner.role] = (min(0.0, inner_min), max(0.0, inner_max))

        for role, vals, _, _ in outer_grids:
            role_voltages_bounds[role] = (min(0.0, min(vals)), max(0.0, max(vals)))
        for role, (v, _, _) in const_map.items():
            role_voltages_bounds[role] = (min(0.0, v), max(0.0, v))

        pol = plan.protection
        if not isinstance(pol.allow_high_voltage_above_42v, bool):
            safety_errors.append(
                "protection.allow_high_voltage_above_42v must be a bool, "
                f"got {pol.allow_high_voltage_above_42v!r}"
            )
        allow_hv_confirmed = pol.allow_high_voltage_above_42v is True

        if not isinstance(pol.require_explicit_compliance, bool):
            safety_errors.append(
                "protection.require_explicit_compliance must be a bool, "
                f"got {pol.require_explicit_compliance!r}"
            )
        require_explicit_confirmed = pol.require_explicit_compliance is not False

        valid_max_v: dict[str, float] = {}
        valid_max_i: dict[str, float] = {}
        valid_max_diff: dict[str, float] = {}

        def _check_policy_limit(value: Any, *, field_label: str, allow_zero: bool) -> float | None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                safety_errors.append(f"{field_label} must be a finite number, got {value!r}")
                return None
            fval = float(value)
            if not math.isfinite(fval):
                safety_errors.append(f"{field_label} must be finite, got {value!r}")
                return None
            if (fval < 0.0) if allow_zero else (fval <= 0.0):
                op_label = ">= 0" if allow_zero else "> 0"
                safety_errors.append(f"{field_label} must be {op_label}, got {fval}")
                return None
            return fval

        resolved_diff_pairs: dict[str, tuple[str, str]] = {}

        def _validate_policy_map_keys(
            raw_map: Any,
            *,
            map_name: str,
            check_diff_pairs: bool = False,
        ) -> dict[str, Any]:
            if not isinstance(raw_map, dict):
                errors.append(f"protection.{map_name} must be a mapping")
                return {}
            seen_norm: dict[str, str] = {}
            seen_pair: dict[tuple[str, str], str] = {}
            validated: dict[str, Any] = {}
            for raw_key, raw_val in raw_map.items():
                if not isinstance(raw_key, str) or not raw_key.strip():
                    errors.append(f"protection.{map_name} has invalid key {raw_key!r}")
                    continue
                norm = raw_key.strip()
                if norm in seen_norm:
                    errors.append(
                        f"protection.{map_name} has duplicate normalized key {norm!r} "
                        f"({seen_norm[norm]!r} vs {raw_key!r})"
                    )
                    continue
                seen_norm[norm] = raw_key
                if raw_key != norm:
                    errors.append(
                        f"protection.{map_name} key {raw_key!r} must not have leading or "
                        "trailing whitespace"
                    )
                    continue
                if check_diff_pairs:
                    try:
                        ra, rb = resolve_differential_key(raw_key, role_to_term)
                    except ValueError as exc:
                        errors.append(str(exc))
                        continue
                    a, b = sorted((ra, rb))
                    pair = (a, b)
                    if pair in seen_pair:
                        errors.append(
                            f"protection.{map_name} has duplicate differential pair "
                            f"{pair[0]!r}-{pair[1]!r} ({seen_pair[pair]!r} vs {raw_key!r})"
                        )
                        continue
                    seen_pair[pair] = raw_key
                    resolved_diff_pairs[raw_key] = (ra, rb)
                validated[raw_key] = raw_val
            return validated

        checked_max_v_map = _validate_policy_map_keys(
            pol.max_abs_voltage_by_role, map_name="max_abs_voltage_by_role"
        )
        checked_max_i_map = _validate_policy_map_keys(
            pol.max_abs_current_by_role, map_name="max_abs_current_by_role"
        )
        checked_diff_map = _validate_policy_map_keys(
            pol.max_differential_voltage,
            map_name="max_differential_voltage",
            check_diff_pairs=True,
        )

        for v_role, v_limit in checked_max_v_map.items():
            checked_v = _check_policy_limit(
                v_limit,
                field_label=f"protection.max_abs_voltage_by_role[{v_role!r}]",
                allow_zero=True,
            )
            if checked_v is not None:
                valid_max_v[v_role] = checked_v

        for i_role, i_limit in checked_max_i_map.items():
            checked_i = _check_policy_limit(
                i_limit,
                field_label=f"protection.max_abs_current_by_role[{i_role!r}]",
                allow_zero=False,
            )
            if checked_i is not None:
                valid_max_i[i_role] = checked_i

        for pair_key, d_limit in checked_diff_map.items():
            checked_d = _check_policy_limit(
                d_limit,
                field_label=f"protection.max_differential_voltage[{pair_key!r}]",
                allow_zero=False,
            )
            if checked_d is not None:
                valid_max_diff[pair_key] = checked_d

        # Per-terminal voltage, compliance, power, and interlock validation.
        role_specs: list[tuple[str, float | None, float | None, tuple[float, ...], int]] = []
        inner_raw_voltages = tuple(
            dict.fromkeys([float(inner.start_v), float(inner.stop_v)] + list(inner_grid))
        )
        role_specs.append(
            (
                inner.role,
                inner.current_compliance_a,
                inner.power_compliance_w,
                inner_raw_voltages,
                inner.source_range_code,
            )
        )
        for role, vals, src_rng, icomp in outer_grids:
            cap = slot_caps[role_to_slot[role]]
            raw_cap = inventory.slots[role_to_slot[role]]
            if src_rng not in (cap.valid_v_source_ranges & raw_cap.valid_v_source_ranges):
                errors.append(
                    f"Slot {cap.slot} ({cap.module_type.value}) cannot use "
                    f"source_range_code {src_rng}"
                )
            role_specs.append((role, icomp, None, tuple(float(v) for v in vals), src_rng))
        for role, (v, src_rng, icomp) in const_map.items():
            cap = slot_caps[role_to_slot[role]]
            raw_cap = inventory.slots[role_to_slot[role]]
            if src_rng not in (cap.valid_v_source_ranges & raw_cap.valid_v_source_ranges):
                errors.append(
                    f"Slot {cap.slot} ({cap.module_type.value}) cannot use "
                    f"source_range_code {src_rng}"
                )
            role_specs.append((role, icomp, None, (float(v),), src_rng))

        effective_icomp_by_role: dict[str, float] = {}
        role_zero_rng_by_role: dict[str, int] = {}
        role_quantized_candidates: dict[str, tuple[float, ...]] = {}
        for role, raw_icomp, pcomp, raw_voltages, src_rng in role_specs:
            cap = slot_caps[role_to_slot[role]]
            raw_cap = inventory.slots[role_to_slot[role]]

            pcomp_valid = False
            if pcomp is not None:
                if raw_icomp is None:
                    safety_errors.append(
                        f"{role}: power_compliance_w requires current_compliance_a"
                    )
                elif (
                    isinstance(pcomp, bool)
                    or not isinstance(pcomp, (int, float))
                    or not math.isfinite(float(pcomp))
                    or float(pcomp) < 0.001
                    or float(pcomp) > cap.max_power_w
                ):
                    safety_errors.append(
                        f"{role}: power_compliance_w {pcomp} W outside 0.001..{cap.max_power_w} W"
                    )
                else:
                    pcomp_valid = True

            if require_explicit_confirmed and raw_icomp is None:
                safety_errors.append(
                    f"{role}: explicit current_compliance_a is required by ProtectionPolicy"
                )
                effective_icomp = _DEFAULT_UNSPECIFIED_ICOMP_A
            else:
                effective_icomp = (
                    raw_icomp if raw_icomp is not None else _DEFAULT_UNSPECIFIED_ICOMP_A
                )

            src_note = (
                " (resolved default when omitted)" if raw_icomp is None else ""
            )

            icomp_valid = False
            if raw_icomp is not None or not require_explicit_confirmed:
                if (
                    isinstance(effective_icomp, bool)
                    or not isinstance(effective_icomp, (int, float))
                    or not math.isfinite(float(effective_icomp))
                    or float(effective_icomp) <= 0.0
                ):
                    safety_errors.append(
                        f"{role}: current_compliance_a must be > 0, got {effective_icomp}"
                    )
                else:
                    effective_icomp = float(effective_icomp)
                    effective_icomp_by_role[role] = effective_icomp
                    icomp_valid = True

            if role not in effective_icomp_by_role:
                effective_icomp_by_role[role] = _DEFAULT_UNSPECIFIED_ICOMP_A

            is_inner_role = role == inner.role
            req_peak_v = max((abs(v) for v in raw_voltages), default=0.0)
            allowed_v_src = cap.valid_v_source_ranges & raw_cap.valid_v_source_ranges
            if src_rng in allowed_v_src:
                role_q_vals: list[float] = []
                for rv in raw_voltages:
                    role_q_vals.extend(
                        possible_dac_voltages_v(
                            rv,
                            source_range_code=src_rng,
                            source_module_type=cap.module_type,
                            sweep_peak_v=(req_peak_v if is_inner_role else abs(rv)),
                            power_compliance_w=(
                                float(pcomp) if (is_inner_role and pcomp_valid) else None
                            ),
                            current_compliance_a=(
                                float(effective_icomp_by_role[role]) if icomp_valid else None
                            ),
                        )
                    )
                role_quantized_candidates[role] = tuple(dict.fromkeys([0.0] + role_q_vals))
                quant_peak_v = max((abs(q) for q in role_q_vals), default=0.0)
            else:
                role_quantized_candidates[role] = tuple(dict.fromkeys([0.0] + list(raw_voltages)))
                quant_peak_v = req_peak_v
            eff_peak_v = max(req_peak_v, quant_peak_v)
            if abs(quant_peak_v - req_peak_v) > 1e-12:
                peak_desc = f"{quant_peak_v:g} V (DAC-quantized from {req_peak_v:g} V)"
            else:
                peak_desc = f"{req_peak_v:g} V"

            if req_peak_v > cap.max_voltage_v or quant_peak_v > cap.max_voltage_v + 1e-12:
                safety_errors.append(
                    f"{role}: peak voltage {peak_desc} exceeds {cap.module_type.value} hardware "
                    f"limit {cap.max_voltage_v} V"
                )
            if req_peak_v > 42.0 or quant_peak_v > 42.0 + 1e-12:
                if not allow_hv_confirmed:
                    safety_errors.append(
                        f"{role}: peak voltage {peak_desc} exceeds 42 V interlock threshold "
                        "(set allow_high_voltage_above_42v=true after verifying interlock)"
                    )
            if role not in pol.max_abs_voltage_by_role:
                safety_errors.append(
                    f"Protection policy missing max_abs_voltage_by_role for {role!r}"
                )
            elif role in valid_max_v and (
                req_peak_v > valid_max_v[role] or quant_peak_v > valid_max_v[role] + 1e-12
            ):
                safety_errors.append(
                    f"{role}: peak voltage {peak_desc} exceeds protection limit "
                    f"{valid_max_v[role]} V"
                )

            if icomp_valid:
                eff_icomp = effective_icomp_by_role[role]
                cov_range_a = cap.covering_current_range_a(eff_icomp)
                opp_pol_i = cap.opposite_polarity_compliance_a(eff_icomp)
                worst_dir_i = max(eff_icomp, opp_pol_i)
                if not pcomp_valid and pcomp is None:
                    available_power_w = eff_peak_v * worst_dir_i
                    if available_power_w > cap.max_power_w + 1e-12:
                        safety_errors.append(
                            f"{role}: available power {available_power_w:.6g} W "
                            f"({eff_peak_v:g} V * {worst_dir_i:g} A worst-polarity ceiling for "
                            f"{eff_icomp:g} A on {cov_range_a:g} A range){src_note} exceeds "
                            f"{cap.module_type.value} max {cap.max_power_w:g} W"
                        )
                if role not in pol.max_abs_current_by_role:
                    safety_errors.append(
                        f"Protection policy missing max_abs_current_by_role for {role!r}"
                    )
                elif role in valid_max_i:
                    if eff_icomp > valid_max_i[role]:
                        safety_errors.append(
                            f"{role}: compliance {eff_icomp} A{src_note} exceeds "
                            f"protection limit {valid_max_i[role]} A"
                        )
                    elif opp_pol_i > valid_max_i[role] + 1e-15:
                        safety_errors.append(
                            f"{role}: opposite-polarity compliance ceiling {opp_pol_i:g} A "
                            f"(programmed {eff_icomp:g} A{src_note} on "
                            f"{cov_range_a:g} A range, Keysight 9018-01855) exceeds "
                            f"protection limit {valid_max_i[role]} A"
                        )
                try:
                    if pcomp_valid:
                        # E5260-90010 p. 4-148: setting Pcomp allows module max Icomp
                        # regardless of output range setting (instrument switches dynamically).
                        hw_max_i = cap.max_icomp_for_voltage(0.0)
                        limit_desc = f"with Pcomp={float(pcomp):g} W"
                    else:
                        range_floor_v = (
                            VOLTAGE_RANGE_FULLSCALE_V.get(src_rng)
                            if src_rng > 0
                            else None
                        )
                        hw_check_v = (
                            min(eff_peak_v, cap.max_voltage_v)
                            if (
                                req_peak_v <= cap.max_voltage_v
                                and quant_peak_v <= cap.max_voltage_v + 1e-12
                            )
                            else req_peak_v
                        )
                        hw_max_i = cap.max_icomp_for_voltage(
                            hw_check_v, output_range_v=range_floor_v
                        )
                        is_hpsmu = cap.module_type in (
                            SMUModuleType.E5280B,
                            SMUModuleType.B1510A,
                        )
                        limit_desc = (
                            f"at limited-auto range floor {range_floor_v} V (peak {eff_peak_v} V)"
                            if (
                                is_hpsmu
                                and range_floor_v is not None
                                and range_floor_v > eff_peak_v
                            )
                            else f"at {eff_peak_v} V"
                        )
                    if eff_icomp > hw_max_i + 1e-15:
                        safety_errors.append(
                            f"{role}: compliance {eff_icomp} A{src_note} exceeds "
                            f"{cap.module_type.value} max {hw_max_i} A {limit_desc}"
                        )
                except ValueError as exc:
                    safety_errors.append(str(exc))

            if icomp_valid:
                eff_ic = effective_icomp_by_role[role]
                if 0 in allowed_v_src:
                    if cap.max_icomp_for_voltage(0.0) >= eff_ic - 1e-15:
                        role_zero_rng_by_role[role] = 0
                    else:
                        safety_errors.append(
                            f"{role}: 0 V AUTO initialization range on {cap.module_type.value} "
                            f"cannot enforce compliance {eff_ic} A"
                        )
                else:
                    matched_zero_rng: int | None = None
                    for cand_rng in sorted(
                        (c for c in allowed_v_src if c > 0 and c in VOLTAGE_RANGE_FULLSCALE_V),
                        key=lambda c: VOLTAGE_RANGE_FULLSCALE_V[c],
                    ):
                        fs = VOLTAGE_RANGE_FULLSCALE_V[cand_rng]
                        if (
                            fs <= cap.max_voltage_v + 1e-12
                            and cap.max_icomp_for_voltage(0.0, output_range_v=fs) >= eff_ic - 1e-15
                        ):
                            matched_zero_rng = cand_rng
                            break
                    if matched_zero_rng is not None:
                        role_zero_rng_by_role[role] = matched_zero_rng
                    else:
                        safety_errors.append(
                            f"{role}: allowed source ranges {sorted(allowed_v_src)} on "
                            f"{cap.module_type.value} include no valid 0 V initialization range "
                            f"for compliance {eff_ic} A"
                        )

        # 5. Cross-terminal differential stress check across full quantized DAC trajectory + 0 V.
        for pair_key in checked_diff_map:
            max_diff = valid_max_diff.get(pair_key)
            if max_diff is None or pair_key not in resolved_diff_pairs:
                continue
            role_a, role_b = resolved_diff_pairs[pair_key]
            cands_a = role_quantized_candidates[role_a]
            cands_b = role_quantized_candidates[role_b]

            worst_diff = 0.0
            worst_pair = (0.0, 0.0)
            for va in cands_a:
                for vb in cands_b:
                    diff = abs(va - vb)
                    if diff > worst_diff:
                        worst_diff = diff
                        worst_pair = (va, vb)
            if worst_diff > max_diff + 1e-12:
                safety_errors.append(
                    f"Differential stress |V({role_a}) - V({role_b})| reaches {worst_diff:.4g} V "
                    f"(at {worst_pair[0]:.4g} V vs {worst_pair[1]:.4g} V), exceeding limit "
                    f"{max_diff:.4g} V"
                )

        if errors:
            raise PlanValidationError(errors + safety_errors)
        if safety_errors:
            raise SafetyViolationError(safety_errors)

        # 6. Check output buffer size & simultaneous measurement eligibility.
        mm_channels = tuple(t.slot for t in measured_terms)
        measured_types: dict[int, Literal["I", "V"]] = {
            t.slot: ("V" if t.measure_voltage else "I") for t in measured_terms
        }

        tokens_per_pt = len(mm_channels) * (2 if acq.timestamps_enabled else 1) + 1
        total_buf_items = inner.steps * inner.mode.branch_multiplier * tokens_per_pt
        if total_buf_items > _MAX_BUFFER_ITEMS_E5270B:
            raise PlanValidationError(
                [
                    f"Single sweep emits {total_buf_items} output items, exceeding hardware buffer "
                    f"limit {_MAX_BUFFER_ITEMS_E5270B} (E5260-90010 Error 260)"
                ]
            )

        try:
            acq_profile = resolve_acquisition_profile(acq, plan.terminals)
        except ValueError as exc:
            raise PlanValidationError([str(exc)]) from exc

        for term in plan.terminals:
            resolved_adc = acq_profile.terminal_adcs[term.role]
            cap = inventory.slots[term.slot]
            canon_cap = slot_caps[term.slot]
            if resolved_adc == ADCType.HRADC and not (
                cap.supports_hradc and canon_cap.supports_hradc
            ):
                raise PlanValidationError(
                    [f"Slot {term.slot} ({cap.module_type.value}) does not support HRADC"]
                )
            if resolved_adc == ADCType.HSADC and not (
                cap.supports_hsadc and canon_cap.supports_hsadc
            ):
                raise PlanValidationError(
                    [f"Slot {term.slot} ({cap.module_type.value}) does not support HSADC"]
                )

        sim_reasons: list[str] = []
        if any(acq_profile.terminal_adcs[t.role] != ADCType.HSADC for t in measured_terms):
            sim_reasons.append(
                "Simultaneous measurement requires HSADC (AAD ch,0) on all measured slots"
            )
        for t in measured_terms:
            rng = t.voltage_range_code if t.measure_voltage else t.current_range_code
            if rng >= 0:
                sim_reasons.append(
                    f"Slot {t.slot} ({t.role}) uses range {rng}; "
                    "fixed negative RI/RV required for simultaneous measurement"
                )
        simultaneous_ok = len(sim_reasons) == 0

        # 7. Build SweepExecutionConfig and Cartesian outer curves.
        channel_setups = tuple(
            ChannelSetupSpec(
                slot=t.slot,
                adc_type=acq_profile.terminal_adcs[t.role],
                cmm_mode=(2 if t.measure_voltage else 1),
                current_range_code=t.current_range_code,
                voltage_range_code=t.voltage_range_code,
                filter_enabled=t.filter_enabled,
                initial_icomp_a=effective_icomp_by_role.get(t.role),
                zero_bias_v_range=role_zero_rng_by_role.get(t.role, 0),
            )
            for t in plan.terminals
        )

        hsadc_mode, hsadc_n = acq_profile.hsadc_mode, acq_profile.hsadc_n
        hradc_mode, hradc_n = acq_profile.hradc_mode, acq_profile.hradc_n

        # Validate AIT parameters via command builder upfront.
        try:
            _ = fc.cmd_adc_integration(ADCType.HSADC, hsadc_mode, hsadc_n)
            _ = fc.cmd_adc_integration(ADCType.HRADC, hradc_mode, hradc_n)
        except (ValueError, TypeError) as exc:
            raise PlanValidationError([f"Invalid ADC integration configuration: {exc}"]) from exc

        inner_slot = role_to_slot[inner.role]
        inner_cap = slot_caps[inner_slot]
        inner_icomp = effective_icomp_by_role[inner.role]
        inner_programmed_peak_v = max(abs(float(inner.start_v)), abs(float(inner.stop_v)))

        unres_grid = check_source_grid_distinguishable(
            inner_grid,
            source_range_code=inner.source_range_code,
            fmt=fmt,
            sweep_mode=inner.mode,
            steps=inner.steps,
            source_module_type=inner_cap.module_type,
            sweep_peak_v=inner_programmed_peak_v,
            power_compliance_w=inner.power_compliance_w,
            current_compliance_a=inner_icomp,
        )
        if unres_grid:
            grid_errs = list(unres_grid[:5])
            if len(unres_grid) > 5:
                grid_errs.append(
                    f"... ({len(unres_grid)} total unresolvable source grid steps)"
                )
            raise PlanValidationError(grid_errs)

        schema = ExpectedSweepSchema(
            fmt=fmt,
            fmt_mode=1,
            measured_channels=mm_channels,
            measured_types=measured_types,
            source_channel=inner_slot,
            source_type="V",
            sweep_mode=inner.mode,
            steps=inner.steps,
            timestamps_enabled=acq.timestamps_enabled,
            expected_source_values=inner_grid,
            source_value_tolerance=None,
            source_range_code=inner.source_range_code,
            source_module_type=inner_cap.module_type,
            source_power_compliance_w=inner.power_compliance_w,
            source_current_compliance_a=inner_icomp,
            source_peak_v=inner_programmed_peak_v,
        )

        exec_cfg = SweepExecutionConfig(
            fmt=fmt,
            fmt_mode=1,
            channel_setups=channel_setups,
            mm_mode=16,
            mm_channels=mm_channels,
            hsadc_mode=hsadc_mode,
            hsadc_n=hsadc_n,
            hradc_mode=hradc_mode,
            hradc_n=hradc_n,
            auto_zero=acq_profile.auto_zero,
            wait_source_coeff=acq.wait_source_coeff,
            wait_source_offset_s=acq.wait_source_offset_s,
            wait_meas_coeff=acq.wait_meas_coeff,
            wait_meas_offset_s=acq.wait_meas_offset_s,
            hold_s=acq.hold_s,
            delay_s=acq.delay_s,
            step_delay_s=acq.step_delay_s,
            auto_abort=2 if acq.auto_abort_on_compliance else 1,
            post_sweep_state=acq.post_sweep_state,
            timestamps_enabled=acq.timestamps_enabled,
            inner_slot=inner_slot,
            inner_mode=inner.mode,
            inner_v_range=inner.source_range_code,
            inner_start_v=inner.start_v,
            inner_stop_v=inner.stop_v,
            inner_steps=inner.steps,
            inner_icomp_a=inner_icomp,
            inner_pcomp_w=inner.power_compliance_w,
            expected_schema=schema,
            family=inventory.family,
        )

        voltage_curves: list[
            tuple[dict[str, float], dict[str, float], tuple[BiasCommandSpec, ...]]
        ] = []
        const_vals = {r: v for r, (v, _, _) in const_map.items()}
        if outer_grids:
            outer_roles = [og[0] for og in outer_grids]
            outer_value_lists = [og[1] for og in outer_grids]
            outer_ranges = {og[0]: og[2] for og in outer_grids}
            for combo in itertools.product(*outer_value_lists):
                o_coords = dict(zip(outer_roles, combo))
                bias_cmds: list[BiasCommandSpec] = []
                for role in outer_roles:
                    ic = effective_icomp_by_role[role]
                    bias_cmds.append(
                        BiasCommandSpec(
                            slot=role_to_slot[role],
                            voltage_v=o_coords[role],
                            source_range_code=outer_ranges[role],
                            current_compliance_a=ic,
                        )
                    )
                for c_role, (c_v, c_rng, _c_ic) in const_map.items():
                    bias_cmds.append(
                        BiasCommandSpec(
                            slot=role_to_slot[c_role],
                            voltage_v=c_v,
                            source_range_code=c_rng,
                            current_compliance_a=effective_icomp_by_role[c_role],
                        )
                    )
                voltage_curves.append((o_coords, dict(const_vals), tuple(bias_cmds)))
        else:
            bias_cmds = [
                BiasCommandSpec(
                    slot=role_to_slot[c_role],
                    voltage_v=c_v,
                    source_range_code=c_rng,
                    current_compliance_a=effective_icomp_by_role[c_role],
                )
                for c_role, (c_v, c_rng, _c_ic) in const_map.items()
            ]
            voltage_curves.append(({}, dict(const_vals), tuple(bias_cmds)))

        temp_setpoints: tuple[float, ...] = (
            tuple(float(t) for t in plan.thermal.setpoints_k)
            if plan.thermal is not None and plan.thermal.mode == "controlled_sweep"
            else ()
        )
        curves: list[CurvePointSet] = []
        if temp_setpoints:
            c_idx = 0
            for t_idx, sp_k in enumerate(temp_setpoints):
                for o_coords, c_biases, b_cmds in voltage_curves:
                    curves.append(
                        CurvePointSet(
                            curve_index=c_idx,
                            outer_coords=dict(o_coords),
                            constant_biases=dict(c_biases),
                            bias_commands=b_cmds,
                            temperature_setpoint_k=sp_k,
                            temperature_index=t_idx,
                        )
                    )
                    c_idx += 1
        else:
            for c_idx, (o_coords, c_biases, b_cmds) in enumerate(voltage_curves):
                curves.append(
                    CurvePointSet(
                        curve_index=c_idx,
                        outer_coords=dict(o_coords),
                        constant_biases=dict(c_biases),
                        bias_commands=b_cmds,
                    )
                )

        # Build exact preview command trace.
        preview = _build_preview_commands(exec_cfg, curves[0].bias_commands if curves else ())

        return CompiledExperimentPlan(
            plan=plan,
            inventory=inventory,
            role_to_slot=role_to_slot,
            slot_to_role=slot_to_role,
            execution_config=exec_cfg,
            curves=tuple(curves),
            inner_grid_v=inner_grid,
            simultaneous_measurement_eligible=simultaneous_ok,
            simultaneous_measurement_reasons=tuple(sim_reasons),
            preview_commands=preview,
            warnings=tuple(warnings),
            acquisition_profile=acq_profile,
            temperature_setpoints_k=temp_setpoints,
        )


def _build_preview_commands(
    setup: SweepExecutionConfig,
    first_biases: tuple[BiasCommandSpec, ...],
) -> tuple[str, ...]:
    cmds = [
        fc.cmd_reset(),
        fc.cmd_clear_buffer(),
        fc.cmd_auto_calibration(False),
        fc.cmd_output_format(setup.fmt, setup.fmt_mode),
    ]
    for spec in setup.channel_setups:
        cmds.append(fc.cmd_adc_type(spec.slot, spec.adc_type))
    cmds.append(fc.cmd_adc_integration(ADCType.HSADC, setup.hsadc_mode, setup.hsadc_n))
    cmds.append(fc.cmd_adc_integration(ADCType.HRADC, setup.hradc_mode, setup.hradc_n))
    cmds.append(fc.cmd_auto_zero(setup.auto_zero))
    cmds.append(
        fc.cmd_wait_time(
            1, setup.wait_source_coeff, setup.wait_source_offset_s, family=setup.family
        )
    )
    cmds.append(
        fc.cmd_wait_time(2, setup.wait_meas_coeff, setup.wait_meas_offset_s, family=setup.family)
    )
    filter_on = [s.slot for s in setup.channel_setups if s.filter_enabled]
    filter_off = [s.slot for s in setup.channel_setups if not s.filter_enabled]
    if filter_on:
        cmds.append(fc.cmd_filter(True, filter_on))
    if filter_off:
        cmds.append(fc.cmd_filter(False, filter_off))
    cmds.append(fc.cmd_timestamp_enable(setup.timestamps_enabled))
    cmds.append(fc.cmd_measurement_mode(setup.mm_mode, setup.mm_channels))
    for spec in setup.channel_setups:
        cmds.append(fc.cmd_smu_meas_mode(spec.slot, spec.cmm_mode))
        if spec.slot in setup.mm_channels:
            if spec.cmm_mode in (0, 1):
                cmds.append(fc.cmd_current_meas_range(spec.slot, spec.current_range_code))
            else:
                cmds.append(fc.cmd_voltage_meas_range(spec.slot, spec.voltage_range_code))
    cmds.append(fc.cmd_sweep_timing(setup.hold_s, setup.delay_s, setup.step_delay_s))
    cmds.append(fc.cmd_auto_abort(setup.auto_abort, setup.post_sweep_state))
    cmds.append(fc.cmd_enable_channels(setup.enabled_slots))
    for spec in setup.channel_setups:
        if spec.initial_icomp_a is not None:
            cmds.append(
                fc.cmd_force_voltage(
                    channel=spec.slot,
                    v_range=spec.zero_bias_v_range,
                    voltage=0.0,
                    icomp=spec.initial_icomp_a,
                )
            )
    cmds.append(
        fc.cmd_voltage_sweep(
            channel=setup.inner_slot,
            mode=setup.inner_mode,
            v_range=setup.inner_v_range,
            start=setup.inner_start_v,
            stop=setup.inner_stop_v,
            step=setup.inner_steps,
            icomp=setup.inner_icomp_a,
            pcomp=setup.inner_pcomp_w,
            family=setup.family,
        )
    )
    for b in first_biases:
        cmds.append(
            fc.cmd_force_voltage(
                channel=b.slot,
                v_range=b.source_range_code,
                voltage=b.voltage_v,
                icomp=b.current_compliance_a,
                comp_polarity=b.comp_polarity,
                i_range=b.i_comp_range,
            )
        )
    cmds.append(fc.cmd_execute())
    return tuple(cmds)
