"""Reproducible EasyEXPERT speed & parity benchmark harness (#2, #8).

Benchmarks standard characterization workloads across ``fast``, ``balanced``, ``precision``,
and a ``legacy_v1`` baseline (HRADC, AIT 1,0,6, AZ 1, auto-range, all terminals measured).
Live non-``sim://`` hardware requires ``confirm_sacrificial_load=True``.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import sys
import tempfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import pyvar3
from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import SafetyViolationError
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
from pyvar3.instruments.resource_id import is_sim_resource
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


def _slots_for_family(
    family: InstrumentFamily, force_slot: int, sense_slot: int
) -> tuple[int, int, int, int, int, int]:
    """Return ``(gate, drain, source, bulk, res_force, res_sense)`` slots."""
    if family == InstrumentFamily.B1500:
        return (2, 1, 3, 4, force_slot, sense_slot)
    return (4, 1, 2, 3, force_slot, sense_slot)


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
) -> tuple[ExperimentPlan, str]:
    """Build a conservative ExperimentPlan and primary current column name for ``workload``."""
    fmt = 21 if family == InstrumentFamily.E5270B else 11
    gate_s, drain_s, source_s, bulk_s, rf_s, rs_s = _slots_for_family(
        family, force_slot, sense_slot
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
        return plan, "meas_Force_I_A"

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
        return plan, "meas_Probe_I_A"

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
    return plan, "meas_Drain_I_A"


def _dut_for_workload(
    workload: str,
    family: InstrumentFamily,
    *,
    force_slot: int,
    sense_slot: int,
    expected_ohms: float,
) -> DUTModel:
    gate_s, drain_s, source_s, bulk_s, rf_s, rs_s = _slots_for_family(
        family, force_slot, sense_slot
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
    workloads: Sequence[str] = DEFAULT_BENCHMARK_WORKLOADS,
    repeats: int = 2,
    confirm_sacrificial_load: bool = False,
    force_slot: int | None = None,
    sense_slot: int | None = None,
    expected_ohms: float = 1000.0,
    timing_scale: float = 0.005,
    noise_seed: int = 42,
) -> dict[str, Any]:
    """Run reproducible speed/noise benchmarks and emit JSON + CSV reports."""
    if repeats < 1 or isinstance(repeats, bool):
        raise ValueError(f"repeats must be int >= 1, got {repeats!r}")
    is_sim = is_sim_resource(resource)
    if not is_sim and not confirm_sacrificial_load:
        raise SafetyViolationError(
            [
                "Refusing to run speed benchmark on live VISA hardware without "
                "--confirm-sacrificial-load"
            ]
        )
    default_force, default_sense = (1, 2) if family == InstrumentFamily.B1500 else (4, 5)
    eff_force_slot = default_force if force_slot is None else force_slot
    eff_sense_slot = default_sense if sense_slot is None else sense_slot

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    env_meta = {
        "pyvar3_version": pyvar3.__version__,
        "python_version": sys.version,
        "platform": platform.platform(),
        "resource": resource,
        "family": family.value,
        "is_simulated": is_sim,
        "hardware_parity_verified": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "timing_scale": timing_scale if is_sim else 1.0,
        "repeats": repeats,
    }

    with tempfile.TemporaryDirectory(prefix="pyvar3_bench_") as tmp_runs:
        for workload in workloads:
            dut = _dut_for_workload(
                workload,
                family,
                force_slot=eff_force_slot,
                sense_slot=eff_sense_slot,
                expected_ohms=expected_ohms,
            )
            for profile in presets:
                plan, target_col = _build_workload_plan(
                    workload,
                    profile,
                    family,
                    force_slot=eff_force_slot,
                    sense_slot=eff_sense_slot,
                )
                repeat_timings: list[dict[str, Any]] = []
                repeat_traces: list[np.ndarray] = []
                hysteresis_deltas: list[float] = []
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

                    res = SweepEngine(backend).run(
                        plan,
                        Path(tmp_runs) / f"{workload}_{profile}_{rep}",
                    )
                    assert res.timing_summary is not None
                    repeat_timings.append(res.timing_summary.to_dict())
                    dv_elided_last = res.timing_summary.dv_commands_elided

                    rec = RunStore.recover(res.run_dir)
                    eff = rec.manifest.get("effective_plan", {})
                    if isinstance(eff, dict):
                        sim_eligible = eff.get("simultaneous_measurement_eligible")
                    df = rec.dataframe
                    total_points = len(df)
                    if target_col in df.columns and len(df) > 0:
                        vals = df[target_col].to_numpy(dtype=float)
                        repeat_traces.append(vals)
                        if workload == "mosfet_double_sweep" and len(vals) % 2 == 0:
                            half = len(vals) // 2
                            fwd = vals[:half]
                            rev = vals[half:][::-1]
                            hysteresis_deltas.append(float(np.nanmax(np.abs(fwd - rev))))

                def _mean(key: str) -> float:
                    return float(np.mean([t[key] for t in repeat_timings]))

                mean_total_s = _mean("total_wall_s")
                pts_per_s = (total_points / mean_total_s) if mean_total_s > 0.0 else math.nan
                noise_std_a: float | None = None
                noise_iqr_a: float | None = None
                if len(repeat_traces) >= 2 and all(
                    len(tr) == len(repeat_traces[0]) for tr in repeat_traces
                ):
                    mat = np.vstack(repeat_traces)
                    point_stds = np.nanstd(mat, axis=0, ddof=1)
                    q75, q25 = np.nanpercentile(mat, [75, 25], axis=0)
                    noise_std_a = float(np.nanmedian(point_stds))
                    noise_iqr_a = float(np.nanmedian(q75 - q25))

                rows.append(
                    {
                        "workload": workload,
                        "profile": profile,
                        "simultaneous_eligible": sim_eligible,
                        "total_points": total_points,
                        "total_wall_s": mean_total_s,
                        "points_per_s": pts_per_s,
                        "config_s": _mean("config_s"),
                        "outer_bias_s": _mean("outer_bias_s"),
                        "acquisition_s": _mean("acquisition_s"),
                        "readback_parse_s": _mean("readback_parse_s"),
                        "persistence_s": _mean("persistence_s"),
                        "shutdown_s": _mean("shutdown_s"),
                        "dv_commands_elided": dv_elided_last,
                        "median_repeat_std_a": noise_std_a,
                        "median_repeat_iqr_a": noise_iqr_a,
                        "max_hysteresis_delta_a": (
                            float(np.mean(hysteresis_deltas)) if hysteresis_deltas else None
                        ),
                    }
                )

    report = {
        "schema_version": 1,
        "environment": env_meta,
        "results": rows,
    }
    json_path = out_root / "benchmark_report.json"
    csv_path = out_root / "benchmark_summary.csv"
    _atomic_write_text(json_path, json.dumps(report, indent=2, ensure_ascii=False))

    fieldnames = list(rows[0].keys()) if rows else []
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_text(csv_path, buf.getvalue())
    report["json_path"] = str(json_path)
    report["csv_path"] = str(csv_path)
    return report
