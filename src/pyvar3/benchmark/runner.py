"""Reproducible EasyEXPERT speed & parity benchmark harness (#2, #8).

Benchmarks standard characterization workloads across ``fast``, ``balanced``, ``precision``,
and a ``legacy_v1`` baseline (HRADC, AIT 1,0,6, AZ 1, auto-range, all terminals measured).
Live non-``sim://`` hardware requires ``confirm_sacrificial_load=True``.
"""

from __future__ import annotations

import csv
import io
import json
import math
import platform
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import pyvar3
from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import MeasurementAbortedError, SafetyViolationError
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.b1500 import B1500Backend
from pyvar3.instruments.capabilities import ADCType, InstrumentFamily, SweepMode
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.flex_parser import StatusFlag, decode_status_code
from pyvar3.instruments.resource_id import is_sim_resource
from pyvar3.instruments.safety import attach_exception_note
from pyvar3.sim.dut_models import DUTModel, MosfetDUT, OpenCircuitDUT, ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport
from pyvar3.storage.run_store import RunStore, _atomic_write_text

DEFAULT_BENCHMARK_PRESETS: tuple[str, ...] = ("fast", "balanced", "precision", "legacy_v1")
DEFAULT_BENCHMARK_WORKLOADS: tuple[str, ...] = (
    "resistor_1k",
    "open_input_leakage",
    "mosfet_on_state",
    "mosfet_subthreshold",
    "mosfet_double_sweep",
    "mosfet_family_var2_host",
)
BENCHMARK_FIXTURES: dict[str, tuple[str, ...]] = {
    "resistor_1k": ("resistor_1k",),
    "open_input": ("open_input_leakage",),
    "mosfet": (
        "mosfet_on_state",
        "mosfet_subthreshold",
        "mosfet_double_sweep",
        "mosfet_family_var2_host",
    ),
}
WORKLOAD_TO_FIXTURE: dict[str, str] = {
    wl: fix for fix, wls in BENCHMARK_FIXTURES.items() for wl in wls
}

_INVALID_STATUS_MASK = (
    StatusFlag.INVALID_DATA
    | StatusFlag.ADC_OVERFLOW
    | StatusFlag.OSCILLATION_OR_FORCE_SATURATION
    | StatusFlag.FORCE_SATURATION
    | StatusFlag.SEARCH_NOT_FOUND
    | StatusFlag.SEARCH_AUTO_STOPPED
)
_COMP_STATUS_MASK = StatusFlag.THIS_COMPLIANCE | StatusFlag.OTHER_COMPLIANCE
_BENCHMARK_CSV_FIELDNAMES: tuple[str, ...] = (
    "invocation_id",
    "workload",
    "fixture",
    "profile",
    "expected_ohms",
    "noise_seed",
    "simultaneous_eligible",
    "total_points",
    "usable_points_mean",
    "invalid_points_total",
    "bias_invalid_points_total",
    "measured_bias_channels",
    "unmeasured_bias_terminals",
    "compliance_limited_points_total",
    "target_compliance_limited_points_total",
    "bias_compliance_limited_points_total",
    "unattributed_compliance_limited_points_total",
    "raw_evidence_valid",
    "invalid_evidence_repeats",
    "integrity_errors",
    "total_wall_s",
    "engine_wall_s",
    "end_to_end_wall_s",
    "points_per_s",
    "engine_points_per_s",
    "end_to_end_points_per_s",
    "config_s",
    "outer_bias_s",
    "acquisition_s",
    "acquisition_points_per_s",
    "sweep_active_s",
    "sweep_active_points_per_s",
    "readback_parse_s",
    "persistence_s",
    "shutdown_s",
    "dv_commands_elided",
    "median_repeat_std_a",
    "median_repeat_iqr_a",
    "max_hysteresis_delta_a",
    "mean_repeat_max_hysteresis_delta_a",
    "raw_run_dirs",
    "status",
    "aborted_run_dir",
    "abort_mode",
    "error",
)


def _parse_status_flags(val: Any) -> StatusFlag | None:
    if not isinstance(val, str):
        return None
    try:
        return decode_status_code(val)
    except ValueError:
        return None


def _slots_for_family(
    family: InstrumentFamily,
    force_slot: int,
    sense_slot: int,
    *,
    gate_slot: int | None = None,
    drain_slot: int | None = None,
    source_slot: int | None = None,
    bulk_slot: int | None = None,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(gate, drain, source, bulk, res_force, res_sense)`` slots."""
    if family == InstrumentFamily.B1500:
        dg, dd, ds, db = 2, 1, 3, 4
    else:
        dg, dd, ds, db = 4, 1, 2, 3
    return (
        dg if gate_slot is None else gate_slot,
        dd if drain_slot is None else drain_slot,
        ds if source_slot is None else source_slot,
        db if bulk_slot is None else bulk_slot,
        force_slot,
        sense_slot,
    )


def _build_acquisition_for_profile(profile: str, fmt: int) -> tuple[AcquisitionSettings, bool, int]:
    """Return ``(AcquisitionSettings, use_fixed_range, force_legacy_all_hradc)``."""
    if profile == "fast":
        return AcquisitionSettings(preset="fast", output_format=fmt), True, 0
    if profile == "balanced":
        return AcquisitionSettings(preset="balanced", output_format=fmt), True, 0
    if profile == "precision":
        return AcquisitionSettings(preset="precision", output_format=fmt), False, 1
    if profile == "legacy_v1":
        # Mirrors legacy v1 hardcoded basic_sweep.py settings: HRADC, AIT 1,0,6, AZ 1, auto-range.
        return (
            AcquisitionSettings(
                adc_mode=0,
                adc_n=6,
                auto_zero=True,
                output_format=fmt,
            ),
            False,
            2,  # legacy: measure every terminal including Bulk on HRADC
        )
    raise ValueError(
        f"Unsupported benchmark profile {profile!r}; expected one of {DEFAULT_BENCHMARK_PRESETS}"
    )


def _build_workload_plan(
    workload: str,
    profile: str,
    family: InstrumentFamily,
    *,
    force_slot: int,
    sense_slot: int,
    gate_slot: int | None = None,
    drain_slot: int | None = None,
    source_slot: int | None = None,
    bulk_slot: int | None = None,
) -> tuple[ExperimentPlan, str, str, str]:
    """Build an ExperimentPlan plus ``(target_col, target_role, target_suffix)``."""
    fmt = 21 if family == InstrumentFamily.E5270B else 11
    gate_s, drain_s, source_s, bulk_s, rf_s, rs_s = _slots_for_family(
        family,
        force_slot,
        sense_slot,
        gate_slot=gate_slot,
        drain_slot=drain_slot,
        source_slot=source_slot,
        bulk_slot=bulk_slot,
    )
    acq, use_fixed, hradc_flag = _build_acquisition_for_profile(profile, fmt)
    meas_bulk = hradc_flag == 2
    term_adc = ADCType.HRADC if hradc_flag in (1, 2) else ADCType.HSADC

    def _i_rng(fixed_code: int) -> int:
        return fixed_code if use_fixed else 0

    if workload == "resistor_1k":
        plan = ExperimentPlan(
            name=f"bench_resistor_1k_{profile}",
            instrument_family=family,
            terminals=(
                TerminalMapping(
                    role="Force",
                    slot=rf_s,
                    measure_current=True,
                    current_range_code=_i_rng(-17),  # fixed 1 mA for 0.5 V / 1 kOhm
                    adc_type=term_adc,
                ),
                TerminalMapping(
                    role="Return",
                    slot=rs_s,
                    measure_current=meas_bulk,
                    current_range_code=_i_rng(-17),
                    adc_type=term_adc,
                ),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force",
                start_v=0.0,
                stop_v=0.5,
                steps=21,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
            constant_biases=(
                ConstantBias(
                    role="Return",
                    voltage_v=0.0,
                    source_range_code=11,
                    current_compliance_a=0.01,
                ),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
                max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
                max_differential_voltage={"Force-Return": 1.0},
            ),
            acquisition=acq,
            metadata={"workload": workload, "profile": profile},
        )
        return plan, "meas_Force_I_A", "Force", "I"

    if workload == "open_input_leakage":
        plan = ExperimentPlan(
            name=f"bench_open_leakage_{profile}",
            instrument_family=family,
            terminals=(
                TerminalMapping(
                    role="Probe",
                    slot=rf_s,
                    measure_current=True,
                    current_range_code=_i_rng(-11),  # fixed 1 nA floor
                    adc_type=term_adc,
                ),
            ),
            inner_sweep=InnerSweepAxis(
                role="Probe",
                start_v=0.0,
                stop_v=0.5,
                steps=11,
                source_range_code=11,
                current_compliance_a=1e-6,
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Probe": 1.0},
                max_abs_current_by_role={"Probe": 2e-6},
            ),
            acquisition=acq,
            metadata={"workload": workload, "profile": profile},
        )
        return plan, "meas_Probe_I_A", "Probe", "I"

    # MOSFET workloads (on-state, subthreshold, double sweep, host-looped VAR2 family).
    terminals = (
        TerminalMapping(
            role="Gate",
            slot=gate_s,
            measure_current=meas_bulk,
            current_range_code=_i_rng(-14),
            adc_type=term_adc,
        ),
        TerminalMapping(
            role="Drain",
            slot=drain_s,
            measure_current=True,
            current_range_code=_i_rng(-18),  # fixed 10 mA covers on-state without overrange
            adc_type=term_adc,
        ),
        TerminalMapping(
            role="Source",
            slot=source_s,
            measure_current=meas_bulk,
            current_range_code=_i_rng(-18),
            adc_type=term_adc,
        ),
        TerminalMapping(
            role="Bulk",
            slot=bulk_s,
            measure_current=meas_bulk,
            current_range_code=_i_rng(-14),
            adc_type=term_adc,
        ),
    )
    prot = ProtectionPolicy(
        max_abs_voltage_by_role={"Gate": 2.0, "Drain": 2.0, "Source": 0.5, "Bulk": 1.0},
        max_abs_current_by_role={"Gate": 0.011, "Drain": 0.011, "Source": 0.011, "Bulk": 0.011},
        max_differential_voltage={"Gate-Source": 2.0, "Drain-Source": 2.0, "Gate-Drain": 2.0},
    )

    if workload == "mosfet_on_state":
        inner = InnerSweepAxis(
            role="Gate",
            start_v=0.6,
            stop_v=1.8,
            steps=13,
            source_range_code=11,
            current_compliance_a=0.01,
        )
        outer: tuple[OuterVoltageAxis, ...] = ()
        consts = (
            ConstantBias(
                role="Drain",
                voltage_v=1.0,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
            ConstantBias(
                role="Source",
                voltage_v=0.0,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
            ConstantBias(
                role="Bulk",
                voltage_v=0.0,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
        )
    elif workload == "mosfet_subthreshold":
        inner = InnerSweepAxis(
            role="Gate",
            start_v=0.0,
            stop_v=0.6,
            steps=13,
            source_range_code=11,
            current_compliance_a=0.01,
        )
        outer = ()
        consts = (
            ConstantBias(
                role="Drain",
                voltage_v=0.1,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
            ConstantBias(
                role="Source",
                voltage_v=0.0,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
            ConstantBias(
                role="Bulk",
                voltage_v=0.0,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
        )
    elif workload == "mosfet_double_sweep":
        inner = InnerSweepAxis(
            role="Gate",
            start_v=0.0,
            stop_v=1.8,
            steps=19,
            mode=SweepMode.LINEAR_DOUBLE,
            source_range_code=11,
            current_compliance_a=0.01,
        )
        outer = ()
        consts = (
            ConstantBias(
                role="Drain",
                voltage_v=0.5,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
            ConstantBias(
                role="Source",
                voltage_v=0.0,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
            ConstantBias(
                role="Bulk",
                voltage_v=0.0,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
        )
    elif workload == "mosfet_family_var2_host":
        inner = InnerSweepAxis(
            role="Drain",
            start_v=0.0,
            stop_v=1.5,
            steps=16,
            source_range_code=11,
            current_compliance_a=0.01,
        )
        outer = (
            OuterVoltageAxis(
                role="Gate",
                values_v=(0.6, 1.0, 1.4, 1.8),
                source_range_code=11,
                current_compliance_a=0.01,
            ),
        )
        consts = (
            ConstantBias(
                role="Source",
                voltage_v=0.0,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
            ConstantBias(
                role="Bulk",
                voltage_v=0.0,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
        )
    else:
        raise ValueError(
            f"Unsupported benchmark workload {workload!r}; expected one of "
            f"{DEFAULT_BENCHMARK_WORKLOADS}"
        )

    plan = ExperimentPlan(
        name=f"bench_{workload}_{profile}",
        instrument_family=family,
        terminals=terminals,
        inner_sweep=inner,
        outer_axes=outer,
        constant_biases=consts,
        protection=prot,
        acquisition=acq,
        metadata={"workload": workload, "profile": profile},
    )
    return plan, "meas_Drain_I_A", "Drain", "I"


def _dut_for_workload(
    workload: str,
    family: InstrumentFamily,
    *,
    force_slot: int,
    sense_slot: int,
    expected_ohms: float,
    gate_slot: int | None = None,
    drain_slot: int | None = None,
    source_slot: int | None = None,
    bulk_slot: int | None = None,
) -> DUTModel:
    gate_s, drain_s, source_s, bulk_s, rf_s, rs_s = _slots_for_family(
        family,
        force_slot,
        sense_slot,
        gate_slot=gate_slot,
        drain_slot=drain_slot,
        source_slot=source_slot,
        bulk_slot=bulk_slot,
    )
    if workload == "resistor_1k":
        return ResistorDUT(slot_a=rf_s, slot_b=rs_s, resistance_ohm=expected_ohms)
    if workload == "open_input_leakage":
        return OpenCircuitDUT(leakage_a=2.0e-12)
    return MosfetDUT(gate_slot=gate_s, drain_slot=drain_s, source_slot=source_s, bulk_slot=bulk_s)


def run_speed_benchmark(
    resource: str,
    *,
    family: InstrumentFamily = InstrumentFamily.E5270B,
    out_dir: str | Path,
    presets: Sequence[str] = DEFAULT_BENCHMARK_PRESETS,
    workloads: Sequence[str] | None = None,
    fixture: str | None = None,
    confirm_fixture: str | None = None,
    repeats: int = 2,
    confirm_sacrificial_load: bool = False,
    force_slot: int | None = None,
    sense_slot: int | None = None,
    gate_slot: int | None = None,
    drain_slot: int | None = None,
    source_slot: int | None = None,
    bulk_slot: int | None = None,
    expected_ohms: float = 1000.0,
    timing_scale: float = 0.005,
    noise_seed: int = 42,
) -> dict[str, Any]:
    """Run reproducible speed/noise benchmarks and retain raw per-repeat RunStore evidence."""
    if repeats < 1 or isinstance(repeats, bool):
        raise ValueError(f"repeats must be int >= 1, got {repeats!r}")
    if not isinstance(confirm_sacrificial_load, bool):
        raise ValueError(
            f"confirm_sacrificial_load must be a bool, got {confirm_sacrificial_load!r}"
        )
    if isinstance(presets, (str, bytes)):
        raise ValueError(
            f"presets must be a sequence of preset names, got {type(presets).__name__}"
        )
    eff_presets = tuple(presets)
    if not eff_presets:
        raise ValueError("presets must be non-empty")
    for preset_name in eff_presets:
        if not isinstance(preset_name, str) or preset_name not in DEFAULT_BENCHMARK_PRESETS:
            raise ValueError(
                f"Unsupported benchmark profile {preset_name!r}; expected one of "
                f"{DEFAULT_BENCHMARK_PRESETS}"
            )
    if isinstance(workloads, (str, bytes)):
        raise ValueError(
            f"workloads must be a sequence of workload names, got {type(workloads).__name__}"
        )
    is_sim = is_sim_resource(resource)
    if not is_sim:
        if confirm_sacrificial_load is not True:
            raise SafetyViolationError(
                [
                    "Refusing to run speed benchmark on live VISA hardware without "
                    "--confirm-sacrificial-load"
                ]
            )
        if fixture not in BENCHMARK_FIXTURES:
            raise SafetyViolationError(
                [
                    "Live speed benchmarks require one explicit --fixture "
                    f"({', '.join(sorted(BENCHMARK_FIXTURES))}) per invocation to avoid "
                    "energizing unconfirmed fixtures without a rewire checkpoint."
                ]
            )
        if confirm_fixture != fixture:
            raise SafetyViolationError(
                [
                    f"Live speed benchmark for fixture {fixture!r} requires explicit "
                    f"--confirm-fixture {fixture} (got {confirm_fixture!r})."
                ]
            )
        eff_workloads = (
            tuple(workloads) if workloads is not None else BENCHMARK_FIXTURES[fixture]
        )
        if not eff_workloads:
            raise ValueError("workloads must be non-empty")
        for wl in eff_workloads:
            if wl not in WORKLOAD_TO_FIXTURE:
                raise ValueError(
                    f"Unsupported benchmark workload {wl!r}; expected one of "
                    f"{DEFAULT_BENCHMARK_WORKLOADS}"
                )
            if WORKLOAD_TO_FIXTURE[wl] != fixture:
                raise SafetyViolationError(
                    [
                        f"Workload {wl!r} requires fixture {WORKLOAD_TO_FIXTURE[wl]!r}, "
                        f"which conflicts with confirmed live fixture {fixture!r}. "
                        "Rewire and invoke separately per fixture."
                    ]
                )
    else:
        if workloads is not None:
            eff_workloads = tuple(workloads)
            if not eff_workloads:
                raise ValueError("workloads must be non-empty")
            for wl in eff_workloads:
                if wl not in WORKLOAD_TO_FIXTURE:
                    raise ValueError(
                        f"Unsupported benchmark workload {wl!r}; expected one of "
                        f"{DEFAULT_BENCHMARK_WORKLOADS}"
                    )
            if fixture is not None:
                if fixture not in BENCHMARK_FIXTURES:
                    raise ValueError(
                        f"Unsupported benchmark fixture {fixture!r}; expected one of "
                        f"{tuple(BENCHMARK_FIXTURES)}"
                    )
                for wl in eff_workloads:
                    if WORKLOAD_TO_FIXTURE[wl] != fixture:
                        raise ValueError(
                            f"Workload {wl!r} does not belong to fixture {fixture!r}"
                        )
        elif fixture is not None:
            if fixture not in BENCHMARK_FIXTURES:
                raise ValueError(
                    f"Unsupported benchmark fixture {fixture!r}; expected one of "
                    f"{tuple(BENCHMARK_FIXTURES)}"
                )
            eff_workloads = BENCHMARK_FIXTURES[fixture]
        else:
            eff_workloads = DEFAULT_BENCHMARK_WORKLOADS

    default_force, default_sense = (1, 2) if family == InstrumentFamily.B1500 else (4, 5)
    eff_force_slot = default_force if force_slot is None else force_slot
    eff_sense_slot = default_sense if sense_slot is None else sense_slot

    out_root = Path(out_dir)
    raw_runs_root = out_root / "raw_runs"
    raw_runs_root.mkdir(parents=True, exist_ok=True)
    invocation_id = uuid.uuid4().hex
    json_path = out_root / "benchmark_report.json"
    csv_path = out_root / "benchmark_summary.csv"
    rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    env_meta = {
        "invocation_id": invocation_id,
        "pyvar3_version": pyvar3.__version__,
        "python_version": sys.version,
        "platform": platform.platform(),
        "resource": resource,
        "family": family.value,
        "fixture": fixture,
        "confirm_fixture": confirm_fixture,
        "workloads": list(eff_workloads),
        "presets": list(eff_presets),
        "raw_runs_dir": str(raw_runs_root),
        "is_simulated": is_sim,
        "hardware_parity_verified": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "timing_scale": timing_scale if is_sim else 1.0,
        "repeats": repeats,
        "expected_ohms": float(expected_ohms),
        "noise_seed": int(noise_seed) if is_sim else None,
    }

    for workload in eff_workloads:
        dut = _dut_for_workload(
            workload,
            family,
            force_slot=eff_force_slot,
            sense_slot=eff_sense_slot,
            expected_ohms=expected_ohms,
            gate_slot=gate_slot,
            drain_slot=drain_slot,
            source_slot=source_slot,
            bulk_slot=bulk_slot,
        )
        for profile in eff_presets:
            plan, target_col, target_role, target_suffix = _build_workload_plan(
                workload,
                profile,
                family,
                force_slot=eff_force_slot,
                sense_slot=eff_sense_slot,
                gate_slot=gate_slot,
                drain_slot=drain_slot,
                source_slot=source_slot,
                bulk_slot=bulk_slot,
            )
            target_ch_key = f"{target_role}_{target_suffix}"
            active_terminal_roles: list[str] = []
            plan_measured_bias: list[str] = []
            plan_meas_col_by_key: dict[str, str] = {}
            unmeasured_bias_terminals: list[str] = []
            for term in plan.terminals:
                if term.role not in active_terminal_roles:
                    active_terminal_roles.append(term.role)
                if term.measure_current:
                    key = f"{term.role}_I"
                    if key != target_ch_key and key not in plan_meas_col_by_key:
                        plan_measured_bias.append(key)
                        plan_meas_col_by_key[key] = f"meas_{term.role}_I_A"
                if term.measure_voltage:
                    key = f"{term.role}_V"
                    if key != target_ch_key and key not in plan_meas_col_by_key:
                        plan_measured_bias.append(key)
                        plan_meas_col_by_key[key] = f"meas_{term.role}_V_V"
                if (
                    term.role != target_role
                    and not term.measure_current
                    and not term.measure_voltage
                    and term.role not in unmeasured_bias_terminals
                ):
                    unmeasured_bias_terminals.append(term.role)
            other_terminal_roles = [r for r in active_terminal_roles if r != target_role]

            repeat_timings: list[dict[str, Any]] = []
            repeat_outer_wall_s: list[float] = []
            repeat_records: list[dict[str, Any]] = []
            repeat_traces: list[np.ndarray] = []
            hysteresis_deltas: list[float] = []
            raw_run_dirs: list[str] = []
            usable_counts: list[int] = []
            invalid_total = 0
            bias_invalid_total = 0
            comp_total = 0
            target_comp_total = 0
            bias_comp_total = 0
            unattributed_comp_total = 0
            invalid_evidence_repeats = 0
            series_integrity_errors: list[str] = []
            observed_measured_bias_channels: list[str] = list(plan_measured_bias)
            sim_eligible: bool | None = None
            total_points = 0
            dv_elided_last = 0

            for rep in range(repeats):
                if is_sim:
                    def _make_sim_transport(
                        _res: str,
                        _to: Any,
                        *,
                        _dut: DUTModel = dut,
                        _seed: int = noise_seed + rep,
                    ) -> MockVisaTransport:
                        return MockVisaTransport(
                            FlexInstrumentEmulator(
                                family=family,
                                dut=_dut,
                                simulate_adc_timing=True,
                                timing_scale=timing_scale,
                                noise_seed=_seed,
                            )
                        )

                    backend = (
                        E5270BBackend(resource, transport_factory=_make_sim_transport)
                        if family == InstrumentFamily.E5270B
                        else B1500Backend(resource, transport_factory=_make_sim_transport)
                    )
                else:
                    backend = (
                        E5270BBackend(resource)
                        if family == InstrumentFamily.E5270B
                        else B1500Backend(resource)
                    )

                rep_meta = dict(plan.metadata)
                rep_meta["invocation_id"] = invocation_id
                rep_meta["is_simulated"] = is_sim
                rep_meta["repeat_index"] = rep
                if workload == "resistor_1k":
                    rep_meta["expected_ohms"] = float(expected_ohms)
                    if is_sim:
                        rep_meta["sim_expected_ohms"] = float(expected_ohms)
                rep_noise_seed = int(noise_seed + rep) if is_sim else None
                if rep_noise_seed is not None:
                    rep_meta["sim_noise_seed"] = rep_noise_seed
                rep_plan = replace(plan, metadata=rep_meta)

                rep_root = raw_runs_root / f"{workload}_{profile}_rep{rep:02d}"
                inv_t0 = time.monotonic()
                res: Any = None
                try:
                    res = SweepEngine(backend).run(rep_plan, rep_root)
                    rep_inv_wall_s = max(0.0, time.monotonic() - inv_t0)
                    assert res.timing_summary is not None
                    t_dict = res.timing_summary.to_dict()
                    rel_dir = str(res.run_dir.relative_to(out_root))

                    rec = RunStore.recover(res.run_dir)
                    recovery_errors = list(rec.integrity_errors)
                    if not rec.manifest_valid and not any(
                        "manifest" in e.lower() for e in recovery_errors
                    ):
                        recovery_errors.append("manifest_valid=False during RunStore.recover()")
                    if not rec.status_valid and not any(
                        "status" in e.lower() for e in recovery_errors
                    ):
                        recovery_errors.append("status_valid=False during RunStore.recover()")
                    evidence_valid = bool(rec.is_clean and rec.manifest_valid and rec.status_valid)
                    eff = rec.manifest.get("effective_plan", {})
                    if isinstance(eff, dict):
                        sim_eligible = eff.get("simultaneous_measurement_eligible")
                    df = rec.dataframe
                    total_points = len(df)
                    usable_cnt = 0
                    inv_cnt = 0
                    bias_inv_cnt = 0
                    comp_hit_cnt = 0
                    target_comp_hit_cnt = 0
                    bias_comp_hit_cnt = 0
                    unattributed_comp_hit_cnt = 0
                    rep_bias_channels = list(plan_measured_bias)
                    hyst_val: float | None = None
                    rep_trace: np.ndarray | None = None
                    rep_hyst_append: float | None = None
                    if not evidence_valid:
                        inv_cnt = total_points
                    elif target_col in df.columns and len(df) > 0:
                        n_rows = len(df)
                        vals = df[target_col].to_numpy(dtype=float, na_value=np.nan)
                        finite_mask = np.isfinite(vals)
                        pt_valid = (
                            df["is_point_valid"].fillna(False).to_numpy(dtype=bool)
                            if "is_point_valid" in df.columns
                            else np.ones(n_rows, dtype=bool)
                        )
                        valid_col = f"valid_{target_ch_key}"
                        ch_valid = (
                            df[valid_col].fillna(False).to_numpy(dtype=bool)
                            if valid_col in df.columns
                            else np.ones(n_rows, dtype=bool)
                        )
                        target_status_col = f"status_{target_ch_key}"
                        target_flags = (
                            [_parse_status_flags(v) for v in df[target_status_col].tolist()]
                            if target_status_col in df.columns
                            else None
                        )
                        comp_col = f"comp_{target_ch_key}"
                        raw_target_comp = (
                            df[comp_col].fillna(False).to_numpy(dtype=bool)
                            if comp_col in df.columns
                            else np.zeros(n_rows, dtype=bool)
                        )
                        target_comp_hits = np.zeros(n_rows, dtype=bool)
                        bias_comp_hits = np.zeros(n_rows, dtype=bool)
                        other_obs_comp_hits = np.zeros(n_rows, dtype=bool)
                        target_status_valid = np.ones(n_rows, dtype=bool)
                        for row_i in range(n_rows):
                            if target_flags is not None:
                                t_flag = target_flags[row_i]
                                if t_flag is None or bool(t_flag & _INVALID_STATUS_MASK):
                                    target_status_valid[row_i] = False
                                if t_flag is not None and bool(t_flag & _COMP_STATUS_MASK):
                                    if t_flag & StatusFlag.THIS_COMPLIANCE:
                                        target_comp_hits[row_i] = True
                                    if t_flag & StatusFlag.OTHER_COMPLIANCE:
                                        other_obs_comp_hits[row_i] = True
                                        if len(other_terminal_roles) >= 1:
                                            bias_comp_hits[row_i] = True
                                else:
                                    target_comp_hits[row_i] = bool(raw_target_comp[row_i])
                            else:
                                target_comp_hits[row_i] = bool(raw_target_comp[row_i])

                        for col_name in df.columns:
                            bkey: str | None = None
                            for prefix in ("valid_", "status_", "comp_"):
                                if col_name.startswith(prefix):
                                    bkey = col_name[len(prefix) :]
                                    break
                            if bkey and bkey != target_ch_key and bkey not in rep_bias_channels:
                                rep_bias_channels.append(bkey)

                        bias_valid_mask = np.ones(n_rows, dtype=bool)
                        for bkey in rep_bias_channels:
                            b_valid_col = f"valid_{bkey}"
                            b_status_col = f"status_{bkey}"
                            b_comp_col = f"comp_{bkey}"
                            b_meas_col = plan_meas_col_by_key.get(bkey)
                            if b_meas_col is None:
                                if bkey.endswith("_I"):
                                    b_meas_col = f"meas_{bkey}_A"
                                elif bkey.endswith("_V"):
                                    b_meas_col = f"meas_{bkey}_V"
                            if bkey in plan_meas_col_by_key and b_valid_col not in df.columns:
                                bias_valid_mask[:] = False
                            elif b_valid_col in df.columns:
                                bias_valid_mask &= df[b_valid_col].fillna(False).to_numpy(
                                    dtype=bool
                                )
                            b_flags = (
                                [_parse_status_flags(v) for v in df[b_status_col].tolist()]
                                if b_status_col in df.columns
                                else None
                            )
                            if b_flags is not None:
                                for row_i in range(n_rows):
                                    bf = b_flags[row_i]
                                    if bf is None or bool(bf & _INVALID_STATUS_MASK):
                                        bias_valid_mask[row_i] = False
                            if b_meas_col is not None and b_meas_col in df.columns:
                                b_vals = df[b_meas_col].to_numpy(dtype=float, na_value=np.nan)
                                bias_valid_mask &= np.isfinite(b_vals)

                            raw_b_comp = (
                                df[b_comp_col].fillna(False).to_numpy(dtype=bool)
                                if b_comp_col in df.columns
                                else np.zeros(n_rows, dtype=bool)
                            )
                            b_role = bkey[:-2] if bkey.endswith(("_I", "_V")) else bkey
                            for row_i in range(n_rows):
                                if b_flags is not None:
                                    bf = b_flags[row_i]
                                    if bf is not None and bool(bf & _COMP_STATUS_MASK):
                                        if bf & StatusFlag.THIS_COMPLIANCE:
                                            bias_comp_hits[row_i] = True
                                        if bf & StatusFlag.OTHER_COMPLIANCE:
                                            other_obs_comp_hits[row_i] = True
                                            if b_role == target_role:
                                                if len(other_terminal_roles) >= 1:
                                                    bias_comp_hits[row_i] = True
                                            elif len(other_terminal_roles) == 1:
                                                target_comp_hits[row_i] = True
                                    elif raw_b_comp[row_i]:
                                        bias_comp_hits[row_i] = True
                                elif raw_b_comp[row_i]:
                                    bias_comp_hits[row_i] = True

                        comp_hits = target_comp_hits | bias_comp_hits | other_obs_comp_hits
                        unattributed_comp_hits = (
                            other_obs_comp_hits & (~target_comp_hits) & (~bias_comp_hits)
                        )
                        bias_invalid_mask = ~bias_valid_mask
                        valid_reading_mask = (
                            finite_mask
                            & pt_valid
                            & ch_valid
                            & target_status_valid
                            & bias_valid_mask
                        )
                        usable_mask = valid_reading_mask & (~comp_hits)
                        inv_cnt = int(np.sum(~valid_reading_mask))
                        bias_inv_cnt = int(np.sum(bias_invalid_mask))
                        target_comp_hit_cnt = int(np.sum(target_comp_hits))
                        bias_comp_hit_cnt = int(np.sum(bias_comp_hits))
                        unattributed_comp_hit_cnt = int(np.sum(unattributed_comp_hits))
                        comp_hit_cnt = int(np.sum(comp_hits))
                        usable_cnt = int(np.sum(usable_mask))
                        masked_vals = np.where(usable_mask, vals, np.nan)
                        rep_trace = masked_vals
                        if workload == "mosfet_double_sweep" and len(masked_vals) % 2 == 0:
                            half = len(masked_vals) // 2
                            fwd = masked_vals[:half]
                            rev = masked_vals[half:][::-1]
                            diffs = np.abs(fwd - rev)
                            finite_diffs = diffs[np.isfinite(diffs)]
                            if finite_diffs.size > 0:
                                hyst_val = float(np.max(finite_diffs))
                                rep_hyst_append = hyst_val

                    rep_acq_s = t_dict["acquisition_s"]
                    rep_act_s = (
                        t_dict["outer_bias_s"]
                        + t_dict["acquisition_s"]
                        + t_dict["readback_parse_s"]
                    )
                    rep_engine_wall_s = t_dict["total_wall_s"]
                    repeat_rec = {
                        "repeat_index": rep,
                        "run_id": res.run_id,
                        "run_dir": rel_dir,
                        "final_state": res.final_state,
                        "status": "completed" if evidence_valid else "invalid",
                        "raw_evidence_valid": evidence_valid,
                        "recovery_is_clean": bool(rec.is_clean),
                        "manifest_valid": bool(rec.manifest_valid),
                        "status_valid": bool(rec.status_valid),
                        "integrity_errors": recovery_errors,
                        "noise_seed": rep_noise_seed,
                        "total_points": total_points,
                        "usable_points": usable_cnt,
                        "invalid_points": inv_cnt,
                        "bias_invalid_points": bias_inv_cnt,
                        "measured_bias_channels": list(rep_bias_channels),
                        "unmeasured_bias_terminals": list(unmeasured_bias_terminals),
                        "compliance_hit_points": comp_hit_cnt,
                        "target_compliance_hit_points": target_comp_hit_cnt,
                        "bias_compliance_hit_points": bias_comp_hit_cnt,
                        "unattributed_compliance_hit_points": unattributed_comp_hit_cnt,
                        "timing": t_dict,
                        "engine_wall_s": rep_engine_wall_s,
                        "end_to_end_wall_s": rep_inv_wall_s,
                        "acquisition_points_per_s": (
                            (total_points / rep_acq_s) if rep_acq_s > 0.0 else None
                        ),
                        "sweep_active_points_per_s": (
                            (total_points / rep_act_s) if rep_act_s > 0.0 else None
                        ),
                        "engine_points_per_s": (
                            (total_points / rep_engine_wall_s)
                            if rep_engine_wall_s > 0.0
                            else None
                        ),
                        "end_to_end_points_per_s": (
                            (total_points / rep_inv_wall_s) if rep_inv_wall_s > 0.0 else None
                        ),
                        "hysteresis_delta_a": hyst_val,
                    }
                    repeat_timings.append(t_dict)
                    repeat_outer_wall_s.append(rep_inv_wall_s)
                    dv_elided_last = res.timing_summary.dv_commands_elided
                    if not evidence_valid:
                        invalid_evidence_repeats += 1
                        series_integrity_errors.extend(recovery_errors)
                    else:
                        for bkey in rep_bias_channels:
                            if bkey not in observed_measured_bias_channels:
                                observed_measured_bias_channels.append(bkey)
                        if rep_trace is not None:
                            repeat_traces.append(rep_trace)
                        if rep_hyst_append is not None:
                            hysteresis_deltas.append(rep_hyst_append)
                    usable_counts.append(usable_cnt)
                    invalid_total += inv_cnt
                    bias_invalid_total += bias_inv_cnt
                    comp_total += comp_hit_cnt
                    target_comp_total += target_comp_hit_cnt
                    bias_comp_total += bias_comp_hit_cnt
                    unattributed_comp_total += unattributed_comp_hit_cnt
                    raw_run_dirs.append(rel_dir)
                    repeat_records.append(repeat_rec)
                except BaseException as run_exc:
                    exc_run_dir = getattr(run_exc, "run_dir", None)
                    if exc_run_dir is None and res is not None:
                        exc_run_dir = getattr(res, "run_dir", None)
                    rel_aborted_dir: str | None = None
                    if exc_run_dir is not None:
                        exc_dir_path = Path(exc_run_dir)
                        try:
                            rel_aborted_dir = str(exc_dir_path.relative_to(out_root))
                        except ValueError:
                            rel_aborted_dir = str(exc_dir_path)
                    inv_status = (
                        "aborted"
                        if isinstance(run_exc, (MeasurementAbortedError, KeyboardInterrupt))
                        else "failed"
                    )
                    sd_rep = getattr(run_exc, "shutdown_report", None)
                    abort_mode_val = getattr(run_exc, "mode", None)
                    report_write_errors: dict[str, str] = {}
                    csv_written = False
                    json_written = False
                    all_raw_dirs = list(
                        dict.fromkeys(
                            [
                                *raw_run_dirs,
                                *([rel_aborted_dir] if rel_aborted_dir else []),
                            ]
                        )
                    )
                    abort_csv_rows = [
                        *csv_rows,
                        {
                            "invocation_id": invocation_id,
                            "workload": workload,
                            "fixture": WORKLOAD_TO_FIXTURE[workload],
                            "profile": profile,
                            "expected_ohms": (
                                float(expected_ohms) if workload == "resistor_1k" else ""
                            ),
                            "noise_seed": int(noise_seed) if is_sim else "",
                            "raw_run_dirs": ";".join(all_raw_dirs),
                            "status": inv_status,
                            "aborted_run_dir": rel_aborted_dir or "",
                            "abort_mode": str(abort_mode_val or ""),
                            "error": str(run_exc),
                        },
                    ]
                    try:
                        buf = io.StringIO()
                        writer = csv.DictWriter(
                            buf,
                            fieldnames=_BENCHMARK_CSV_FIELDNAMES,
                            restval="",
                            extrasaction="ignore",
                            lineterminator="\n",
                        )
                        writer.writeheader()
                        writer.writerows(abort_csv_rows)
                        _atomic_write_text(csv_path, buf.getvalue())
                        csv_written = True
                    except Exception as csv_exc:
                        report_write_errors["benchmark_summary.csv"] = (
                            f"{type(csv_exc).__name__}: {csv_exc}"
                        )
                    abort_info = {
                        "invocation_id": invocation_id,
                        "status": inv_status,
                        "workload": workload,
                        "fixture": WORKLOAD_TO_FIXTURE[workload],
                        "profile": profile,
                        "repeat_index": rep,
                        "run_dir": rel_aborted_dir,
                        "error_type": type(run_exc).__name__,
                        "error": str(run_exc),
                        "abort_mode": abort_mode_val,
                        "auto_aborted_by_instrument": getattr(
                            run_exc, "auto_aborted_by_instrument", None
                        ),
                        "completed_chunks": getattr(run_exc, "completed_chunks", None),
                        "instrument_errors": list(
                            getattr(run_exc, "instrument_errors", ()) or ()
                        ),
                        "shutdown_confirmed_safe": (
                            bool(sd_rep.confirmed_safe)
                            if sd_rep is not None and hasattr(sd_rep, "confirmed_safe")
                            else None
                        ),
                        "completed_repeats_in_current_series": repeat_records,
                        "completed_raw_run_dirs_in_current_series": raw_run_dirs,
                        "report_write_errors": dict(report_write_errors),
                    }
                    try:
                        abort_report = {
                            "schema_version": 2,
                            "invocation_id": invocation_id,
                            "status": inv_status,
                            "environment": env_meta,
                            "results": rows,
                            "abort": abort_info,
                        }
                        _atomic_write_text(
                            json_path, json.dumps(abort_report, indent=2, ensure_ascii=False)
                        )
                        json_written = True
                    except Exception as json_exc:
                        report_write_errors["benchmark_report.json"] = (
                            f"{type(json_exc).__name__}: {json_exc}"
                        )
                    if report_write_errors:
                        err_msg = (
                            "Benchmark abort report replacement failed for artifact(s): "
                            + "; ".join(f"{k}: {v}" for k, v in report_write_errors.items())
                            + " (unreplaced report files on disk may reflect an earlier "
                            "invocation)"
                        )
                        attach_exception_note(run_exc, err_msg)
                    try:
                        setattr(run_exc, "benchmark_invocation_id", invocation_id)
                        setattr(
                            run_exc,
                            "benchmark_json_path",
                            str(json_path) if json_written else None,
                        )
                        setattr(
                            run_exc,
                            "benchmark_csv_path",
                            str(csv_path) if csv_written else None,
                        )
                        setattr(run_exc, "benchmark_report_errors", dict(report_write_errors))
                    except Exception:
                        pass
                    raise

            def _mean(key: str) -> float:
                return float(np.mean([t[key] for t in repeat_timings]))

            mean_engine_s = _mean("total_wall_s")
            mean_total_s = float(np.mean(repeat_outer_wall_s)) if repeat_outer_wall_s else 0.0
            mean_acq_s = _mean("acquisition_s")
            mean_outer_s = _mean("outer_bias_s")
            mean_parse_s = _mean("readback_parse_s")
            mean_sweep_active_s = mean_outer_s + mean_acq_s + mean_parse_s
            pts_per_s = (total_points / mean_total_s) if mean_total_s > 0.0 else math.nan
            engine_pts_per_s = (
                (total_points / mean_engine_s) if mean_engine_s > 0.0 else None
            )
            acq_pts_per_s = (total_points / mean_acq_s) if mean_acq_s > 0.0 else None
            act_pts_per_s = (
                (total_points / mean_sweep_active_s) if mean_sweep_active_s > 0.0 else None
            )
            series_valid = invalid_evidence_repeats == 0
            series_status = "completed" if series_valid else "invalid"
            unique_series_integrity_errors = list(dict.fromkeys(series_integrity_errors))
            noise_std_a: float | None = None
            noise_iqr_a: float | None = None
            if series_valid and len(repeat_traces) >= 2 and all(
                len(tr) == len(repeat_traces[0]) for tr in repeat_traces
            ):
                mat = np.vstack(repeat_traces)
                valid_per_col = np.sum(np.isfinite(mat), axis=0)
                good_cols = mat[:, valid_per_col >= 2]
                if good_cols.shape[1] > 0:
                    point_stds = np.nanstd(good_cols, axis=0, ddof=1)
                    q75, q25 = np.nanpercentile(good_cols, [75, 25], axis=0)
                    noise_std_a = float(np.nanmedian(point_stds))
                    noise_iqr_a = float(np.nanmedian(q75 - q25))

            summary_row = {
                "invocation_id": invocation_id,
                "workload": workload,
                "fixture": WORKLOAD_TO_FIXTURE[workload],
                "profile": profile,
                "expected_ohms": float(expected_ohms) if workload == "resistor_1k" else None,
                "noise_seed": int(noise_seed) if is_sim else None,
                "simultaneous_eligible": sim_eligible,
                "total_points": total_points,
                "usable_points_mean": float(np.mean(usable_counts)) if usable_counts else 0.0,
                "invalid_points_total": invalid_total,
                "bias_invalid_points_total": bias_invalid_total,
                "measured_bias_channels": list(observed_measured_bias_channels),
                "unmeasured_bias_terminals": list(unmeasured_bias_terminals),
                "compliance_limited_points_total": comp_total,
                "target_compliance_limited_points_total": target_comp_total,
                "bias_compliance_limited_points_total": bias_comp_total,
                "unattributed_compliance_limited_points_total": unattributed_comp_total,
                "raw_evidence_valid": series_valid,
                "invalid_evidence_repeats": invalid_evidence_repeats,
                "total_wall_s": mean_engine_s,
                "engine_wall_s": mean_engine_s,
                "end_to_end_wall_s": mean_total_s,
                "points_per_s": pts_per_s,
                "engine_points_per_s": engine_pts_per_s,
                "end_to_end_points_per_s": pts_per_s,
                "config_s": _mean("config_s"),
                "outer_bias_s": mean_outer_s,
                "acquisition_s": mean_acq_s,
                "acquisition_points_per_s": acq_pts_per_s,
                "sweep_active_s": mean_sweep_active_s,
                "sweep_active_points_per_s": act_pts_per_s,
                "readback_parse_s": mean_parse_s,
                "persistence_s": _mean("persistence_s"),
                "shutdown_s": _mean("shutdown_s"),
                "dv_commands_elided": dv_elided_last,
                "median_repeat_std_a": noise_std_a,
                "median_repeat_iqr_a": noise_iqr_a,
                "max_hysteresis_delta_a": (
                    float(np.max(hysteresis_deltas))
                    if (series_valid and hysteresis_deltas)
                    else None
                ),
                "mean_repeat_max_hysteresis_delta_a": (
                    float(np.mean(hysteresis_deltas))
                    if (series_valid and hysteresis_deltas)
                    else None
                ),
            }
            json_row = dict(summary_row)
            json_row["status"] = series_status
            json_row["integrity_errors"] = unique_series_integrity_errors
            json_row["raw_run_dirs"] = raw_run_dirs
            json_row["repeats"] = repeat_records
            rows.append(json_row)

            csv_row = dict(summary_row)
            csv_row["raw_run_dirs"] = ";".join(raw_run_dirs)
            csv_row["measured_bias_channels"] = ";".join(observed_measured_bias_channels)
            csv_row["unmeasured_bias_terminals"] = ";".join(unmeasured_bias_terminals)
            csv_row["integrity_errors"] = ";".join(unique_series_integrity_errors)
            csv_row["status"] = series_status
            csv_row["aborted_run_dir"] = ""
            csv_row["abort_mode"] = ""
            csv_row["error"] = ""
            csv_rows.append(csv_row)

    overall_status = (
        "completed" if (rows and all(r["status"] == "completed" for r in rows)) else "invalid"
    )
    all_integrity_errors = list(dict.fromkeys(e for r in rows for e in r["integrity_errors"]))
    report = {
        "schema_version": 2,
        "invocation_id": invocation_id,
        "status": overall_status,
        "environment": env_meta,
        "results": rows,
        "abort": None,
        "integrity_errors": all_integrity_errors,
    }
    report_write_errors: dict[str, str] = {}
    json_written = False
    csv_written = False
    first_write_exc: Exception | None = None
    try:
        _atomic_write_text(json_path, json.dumps(report, indent=2, ensure_ascii=False))
        json_written = True
    except Exception as json_exc:
        report_write_errors["benchmark_report.json"] = f"{type(json_exc).__name__}: {json_exc}"
        first_write_exc = json_exc

    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=_BENCHMARK_CSV_FIELDNAMES,
        restval="",
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(csv_rows)
    try:
        _atomic_write_text(csv_path, buf.getvalue())
        csv_written = True
    except Exception as csv_exc:
        report_write_errors["benchmark_summary.csv"] = f"{type(csv_exc).__name__}: {csv_exc}"
        if first_write_exc is None:
            first_write_exc = csv_exc

    if first_write_exc is not None:
        err_msg = (
            "Benchmark report replacement failed for artifact(s): "
            + "; ".join(f"{k}: {v}" for k, v in report_write_errors.items())
            + " (unreplaced report files on disk may reflect an earlier invocation)"
        )
        attach_exception_note(first_write_exc, err_msg)
        try:
            setattr(first_write_exc, "benchmark_invocation_id", invocation_id)
            setattr(
                first_write_exc,
                "benchmark_json_path",
                str(json_path) if json_written else None,
            )
            setattr(
                first_write_exc,
                "benchmark_csv_path",
                str(csv_path) if csv_written else None,
            )
            setattr(first_write_exc, "benchmark_report_errors", dict(report_write_errors))
        except Exception:
            pass
        raise first_write_exc
    report["json_path"] = str(json_path)
    report["csv_path"] = str(csv_path)
    return report
