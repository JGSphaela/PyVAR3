"""Tests for ExperimentPlan schema validation and PlanCompiler safety gates (Issues #6, #12)."""

import copy
import json
import math

import pytest

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import PlanValidationError, SafetyViolationError
from pyvar3.experiment.compiler import PlanCompiler
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import (
    ADCType,
    InstrumentFamily,
    SweepMode,
    default_lab_e5270b_inventory,
)
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport


def _base_plan_dict() -> dict:
    return {
        "schema_version": 2,
        "name": "nmos_idvg",
        "instrument_family": "E5270B",
        "terminals": [
            {
                "role": "Gate",
                "slot": 4,
                "measure_current": True,
                "measure_voltage": False,
                "current_range_code": -11,
                "adc_type": 0,
            },
            {
                "role": "Drain",
                "slot": 1,
                "measure_current": True,
                "measure_voltage": False,
                "current_range_code": -11,
                "adc_type": 0,
            },
            {
                "role": "Source",
                "slot": 2,
                "measure_current": False,
                "measure_voltage": False,
            },
            {
                "role": "Bulk",
                "slot": 3,
                "measure_current": False,
                "measure_voltage": False,
            },
        ],
        "inner_sweep": {
            "role": "Gate",
            "start_v": 0.0,
            "stop_v": 1.8,
            "steps": 19,
            "mode": 1,
            "source_range_code": 11,
            "current_compliance_a": 0.01,
        },
        "outer_axes": [
            {
                "role": "Drain",
                "values_v": [0.05, 1.0],
                "source_range_code": 11,
                "current_compliance_a": 0.01,
            }
        ],
        "constant_biases": [
            {
                "role": "Source",
                "voltage_v": 0.0,
                "source_range_code": 11,
                "current_compliance_a": 0.01,
            },
            {
                "role": "Bulk",
                "voltage_v": 0.0,
                "source_range_code": 11,
                "current_compliance_a": 0.01,
            },
        ],
        "protection": {
            "max_abs_voltage_by_role": {"Gate": 2.0, "Drain": 2.0, "Source": 0.5, "Bulk": 1.0},
            "max_abs_current_by_role": {
                "Gate": 0.011,
                "Drain": 0.011,
                "Source": 0.011,
                "Bulk": 0.011,
            },
            "max_differential_voltage": {"Gate-Source": 2.0, "Drain-Source": 2.0},
            "require_explicit_compliance": True,
            "allow_high_voltage_above_42v": False,
        },
        "acquisition": {
            "adc_mode": 0,
            "adc_n": 1,
            "auto_zero": False,
            "output_format": 21,
        },
    }


def test_valid_plan_compiles_simultaneous_eligibility_and_round_trips():
    d = _base_plan_dict()
    plan = ExperimentPlan.from_dict(d)
    assert plan.to_dict()["name"] == "nmos_idvg"

    inv = default_lab_e5270b_inventory()
    compiled = PlanCompiler.compile(plan, inv)
    assert compiled.simultaneous_measurement_eligible is True
    assert compiled.total_curves == 2
    assert compiled.total_points == 38
    assert compiled.preview_commands[0] == "*RST"
    assert "CM 0" in compiled.preview_commands
    assert compiled.preview_commands[-1] == "XE"


def test_plan_from_dict_rejects_unknown_fields_and_nan():
    bad_unknown = _base_plan_dict()
    bad_unknown["extra_field"] = 123
    with pytest.raises(PlanValidationError, match="unknown fields"):
        ExperimentPlan.from_dict(bad_unknown)

    bad_nan = _base_plan_dict()
    bad_nan["inner_sweep"]["stop_v"] = math.nan
    with pytest.raises(PlanValidationError, match="finite"):
        ExperimentPlan.from_dict(bad_nan)


def test_compiler_rejects_e5281b_10pa_and_e5287a_1pa_without_asu():
    inv_no_asu = default_lab_e5270b_inventory(asu_slots=frozenset())

    # Slot 1 is E5281B: 10 pA (code 9) MUST be rejected.
    d_mpsmu = _base_plan_dict()
    d_mpsmu["terminals"][1]["current_range_code"] = 9
    with pytest.raises(PlanValidationError, match="E5281B"):
        PlanCompiler.compile(ExperimentPlan.from_dict(d_mpsmu), inv_no_asu)

    # Slot 4 is E5287A: 1 pA (code 8) MUST be rejected without verified ASU!
    d_hrsmu = _base_plan_dict()
    d_hrsmu["terminals"][0]["current_range_code"] = -8
    with pytest.raises(PlanValidationError, match="has_verified_asu=False"):
        PlanCompiler.compile(ExperimentPlan.from_dict(d_hrsmu), inv_no_asu)

    # With explicitly confirmed ASU on slot 4, -8 compiles cleanly.
    inv_asu = default_lab_e5270b_inventory(asu_slots=frozenset({4}))
    compiled = PlanCompiler.compile(ExperimentPlan.from_dict(d_hrsmu), inv_asu)
    assert compiled.execution_config.channel_setups[0].current_range_code == -8


def test_compiler_rejects_missing_compliance_and_diff_stress_and_emits_zero_commands(
    tmp_path,
):
    inv = default_lab_e5270b_inventory()

    # 1. Missing compliance rejected.
    d_no_comp = _base_plan_dict()
    d_no_comp["inner_sweep"]["current_compliance_a"] = None
    with pytest.raises(SafetyViolationError, match="explicit current_compliance_a is required"):
        PlanCompiler.compile(ExperimentPlan.from_dict(d_no_comp), inv)

    # 2. Differential stress: Gate=+1.8 V and Source=-1.8 V pass individual 2 V caps,
    #    but |Vg - Vs| = 3.6 V violates Gate-Source limit of 2.0 V!
    d_diff = _base_plan_dict()
    d_diff["constant_biases"][0]["voltage_v"] = -1.8
    d_diff["protection"]["max_abs_voltage_by_role"]["Source"] = 2.0
    plan_bad = ExperimentPlan.from_dict(d_diff)
    with pytest.raises(SafetyViolationError, match="Differential stress"):
        PlanCompiler.compile(plan_bad, inv)

    # Verify SweepEngine emits ZERO energizing commands (CN/DV/WV/XE) when plan is invalid!
    emu = FlexInstrumentEmulator(family=InstrumentFamily.E5270B, inventory=inv)
    transport = MockVisaTransport(emu)
    backend = E5270BBackend("MOCK::INVALID", transport_factory=lambda _r, _t: transport)
    with pytest.raises(SafetyViolationError):
        SweepEngine(backend).run(plan_bad, tmp_path)

    sent_cmds = [cmd for op, cmd in transport.history if op == "WRITE"]
    assert not any(c.startswith(("CN", "DV", "WV", "XE")) for c in sent_cmds)


def test_compiler_checks_full_precision_outer_axis_and_single_axis_with_constants():
    inv = default_lab_e5270b_inventory()
    plan = ExperimentPlan(
        name="single_axis_precise",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Gate", slot=4, measure_current=True, adc_type=ADCType.HRADC),
            TerminalMapping(role="Drain", slot=1, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Gate",
            start_v=0.0,
            stop_v=1.0,
            steps=1,  # Single-point sweep!
            mode=SweepMode.LINEAR_SINGLE,
            current_compliance_a=0.005,
        ),
        outer_axes=(
            OuterVoltageAxis(
                role="Drain",
                values_v=(0.123456789,),  # Full float64 precision preserved!
                current_compliance_a=0.01,
            ),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Gate": 2.0, "Drain": 2.0},
            max_abs_current_by_role={"Gate": 0.011, "Drain": 0.011},
        ),
        acquisition=AcquisitionSettings(),
    )
    compiled = PlanCompiler.compile(plan, inv)
    assert compiled.curves[0].outer_coords["Drain"] == 0.123456789
    assert compiled.simultaneous_measurement_eligible is False


def test_compiler_enforces_42v_interlock_gate_and_icomp_derating():
    inv = default_lab_e5270b_inventory()
    d = _base_plan_dict()
    d["inner_sweep"]["stop_v"] = 60.0
    d["protection"]["max_abs_voltage_by_role"]["Gate"] = 80.0
    d["protection"]["max_differential_voltage"] = {}
    with pytest.raises(SafetyViolationError, match="interlock"):
        PlanCompiler.compile(ExperimentPlan.from_dict(copy.deepcopy(d)), inv)

    # Even with interlock flag allowed, 100 mA compliance at 60 V exceeds Table 4-6 20 mA cap!
    d["protection"]["allow_high_voltage_above_42v"] = True
    d["inner_sweep"]["current_compliance_a"] = 0.05
    d["protection"]["max_abs_current_by_role"]["Gate"] = 0.1
    with pytest.raises(SafetyViolationError, match="max 0.02 A"):
        PlanCompiler.compile(ExperimentPlan.from_dict(d), inv)


def test_compiler_scopes_ait_bounds_to_active_adcs():
    inv = default_lab_e5270b_inventory()
    # HSADC supports mode=1, N=256 (up to 1023), whereas HRADC caps mode=1 at 100.
    d_hsadc = _base_plan_dict()
    d_hsadc["acquisition"]["adc_mode"] = 1
    d_hsadc["acquisition"]["adc_n"] = 256
    compiled = PlanCompiler.compile(ExperimentPlan.from_dict(d_hsadc), inv)
    assert compiled.execution_config.hsadc_mode == 1
    assert compiled.execution_config.hsadc_n == 256
    assert compiled.execution_config.hradc_mode == 0
    assert compiled.execution_config.hradc_n == 6

    # When a measured terminal uses HRADC mode=1, manual allows 1..127 so N=256 fails.
    d_hradc = _base_plan_dict()
    d_hradc["terminals"][0]["adc_type"] = 1
    d_hradc["acquisition"]["adc_mode"] = 1
    d_hradc["acquisition"]["adc_n"] = 256
    with pytest.raises(PlanValidationError, match="HRADC AIT N must be 1..127"):
        PlanCompiler.compile(ExperimentPlan.from_dict(d_hradc), inv)

    # N=127 succeeds in HRADC manual mode, whereas N=128 fails.
    d_hradc["acquisition"]["adc_n"] = 127
    compiled_127 = PlanCompiler.compile(ExperimentPlan.from_dict(d_hradc), inv)
    assert compiled_127.execution_config.hradc_n == 127

    d_hradc["acquisition"]["adc_n"] = 128
    with pytest.raises(PlanValidationError, match="HRADC AIT N must be 1..127"):
        PlanCompiler.compile(ExperimentPlan.from_dict(d_hradc), inv)


def test_compiler_validates_resolved_default_compliance_and_e5270b_step_cap():
    inv_e5270b = default_lab_e5270b_inventory()

    # Even with require_explicit_compliance=False, omitted compliance defaults to 100 uA and MUST
    # be validated against max_abs_current_by_role (e.g. 1 uA)!
    d_def = _base_plan_dict()
    d_def["protection"]["require_explicit_compliance"] = False
    d_def["protection"]["max_abs_current_by_role"] = {
        "Gate": 1e-6,
        "Drain": 1e-6,
        "Source": 1e-6,
        "Bulk": 1e-6,
    }
    d_def["inner_sweep"]["current_compliance_a"] = None
    d_def["outer_axes"][0]["current_compliance_a"] = None
    with pytest.raises(SafetyViolationError, match="exceeds protection limit 1e-06 A"):
        PlanCompiler.compile(ExperimentPlan.from_dict(d_def), inv_e5270b)

    # E5270B enforces WV 1,001-step limit (1,002 rejected); 1,001 allowed.
    d_steps = _base_plan_dict()
    d_steps["inner_sweep"]["steps"] = 1002
    with pytest.raises(PlanValidationError, match="1..1001 for E5270B"):
        PlanCompiler.compile(ExperimentPlan.from_dict(d_steps), inv_e5270b)

    d_steps["inner_sweep"]["steps"] = 1001
    assert PlanCompiler.compile(ExperimentPlan.from_dict(d_steps), inv_e5270b).total_curves == 2

    from pyvar3.instruments.capabilities import default_b1500_inventory

    inv_b1500 = default_b1500_inventory()
    d_b1500 = _base_plan_dict()
    d_b1500["instrument_family"] = "B1500"
    d_b1500["inner_sweep"]["steps"] = 1002
    assert PlanCompiler.compile(ExperimentPlan.from_dict(d_b1500), inv_b1500).total_curves == 2


def test_compiler_rejects_nonfinite_and_invalid_protection_limits_direct_python(tmp_path):
    inv = default_lab_e5270b_inventory()

    def _direct_plan(
        *,
        max_v: float = 0.5,
        max_i: float = 0.01,
        max_diff: float = 0.5,
    ) -> ExperimentPlan:
        return ExperimentPlan(
            name="direct_resistor_python",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(role="Force", slot=4, measure_current=True),
                TerminalMapping(role="Return", slot=2, measure_current=True),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force",
                start_v=0.0,
                stop_v=0.5,
                steps=11,
                current_compliance_a=0.01,
            ),
            constant_biases=(
                ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": max_v, "Return": 0.5},
                max_abs_current_by_role={"Force": max_i, "Return": 0.01},
                max_differential_voltage={"Force-Return": max_diff},
                require_explicit_compliance=True,
            ),
            acquisition=AcquisitionSettings(),
        )

    # Sanity check: tight valid ceiling rejects the 0.5 V sweep.
    with pytest.raises(SafetyViolationError, match="exceeds protection limit"):
        PlanCompiler.compile(_direct_plan(max_v=0.01), inv)

    # Non-finite (NaN / +inf / -inf) limits via direct Python construction OR post-init dict
    # mutation MUST all fail closed BEFORE any instrument I/O!
    bad_plans = [
        _direct_plan(max_v=float("nan")),
        _direct_plan(max_v=float("inf")),
        _direct_plan(max_v=-0.1),
        _direct_plan(max_i=float("nan")),
        _direct_plan(max_i=float("inf")),
        _direct_plan(max_i=0.0),
        _direct_plan(max_diff=float("nan")),
        _direct_plan(max_diff=float("-inf")),
        _direct_plan(max_diff=0.0),
    ]
    mutated = _direct_plan()
    mutated.protection.max_abs_voltage_by_role["Force"] = math.nan
    bad_plans.append(mutated)

    for bad in bad_plans:
        with pytest.raises(SafetyViolationError, match="must be (finite|>|>=)"):
            PlanCompiler.compile(bad, inv)

    emu = FlexInstrumentEmulator(family=InstrumentFamily.E5270B, inventory=inv)
    transport = MockVisaTransport(emu)
    backend = E5270BBackend("MOCK::NAN_POLICY", transport_factory=lambda _r, _t: transport)
    with pytest.raises(SafetyViolationError, match="must be finite"):
        SweepEngine(backend).run(mutated, tmp_path / "nan_policy_blocked")
    sent_writes = [cmd for op, cmd in transport.history if op == "WRITE"]
    assert sent_writes == []


def test_compiler_rejects_non_bool_protection_flags_and_timing_upper_bounds():
    inv = default_lab_e5270b_inventory()
    base = ExperimentPlan.from_dict(_base_plan_dict())

    for bad_flag in ("false", 1, 0):
        hv_plan = ExperimentPlan(
            name=base.name,
            instrument_family=base.instrument_family,
            terminals=base.terminals,
            inner_sweep=InnerSweepAxis(
                role="Gate",
                start_v=0.0,
                stop_v=50.0,
                steps=3,
                current_compliance_a=0.01,
            ),
            outer_axes=base.outer_axes,
            constant_biases=base.constant_biases,
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Gate": 60.0, "Drain": 2.0, "Source": 0.5, "Bulk": 1.0},
                max_abs_current_by_role={"Gate": 0.02, "Drain": 0.02, "Source": 0.02, "Bulk": 0.02},
                allow_high_voltage_above_42v=bad_flag,  # type: ignore[arg-type]
            ),
            acquisition=base.acquisition,
        )
        with pytest.raises(
            SafetyViolationError, match="allow_high_voltage_above_42v must be a bool"
        ):
            PlanCompiler.compile(hv_plan, inv)

        comp_plan = ExperimentPlan(
            name=base.name,
            instrument_family=base.instrument_family,
            terminals=base.terminals,
            inner_sweep=base.inner_sweep,
            outer_axes=base.outer_axes,
            constant_biases=base.constant_biases,
            protection=ProtectionPolicy(
                max_abs_voltage_by_role=base.protection.max_abs_voltage_by_role,
                max_abs_current_by_role=base.protection.max_abs_current_by_role,
                require_explicit_compliance=bad_flag,  # type: ignore[arg-type]
            ),
            acquisition=base.acquisition,
        )
        with pytest.raises(
            SafetyViolationError, match="require_explicit_compliance must be a bool"
        ):
            PlanCompiler.compile(comp_plan, inv)

    for bad_acq in (
        AcquisitionSettings(hold_s=655.36),
        AcquisitionSettings(delay_s=65.536),
        AcquisitionSettings(step_delay_s=1.01),
        AcquisitionSettings(wait_source_offset_s=1.01),
        AcquisitionSettings(wait_meas_offset_s=1.01),
    ):
        timed_plan = ExperimentPlan(
            name=base.name,
            instrument_family=base.instrument_family,
            terminals=base.terminals,
            inner_sweep=base.inner_sweep,
            outer_axes=base.outer_axes,
            constant_biases=base.constant_biases,
            protection=base.protection,
            acquisition=bad_acq,
        )
        with pytest.raises(PlanValidationError, match="must be in 0\\.\\."):
            PlanCompiler.compile(timed_plan, inv)


def test_compiler_enforces_source_range_floor_and_pcomp_icomp_rules(tmp_path):
    from pyvar3.instruments.capabilities import SMUModuleType, build_slot_capability
    from pyvar3.sim.dut_models import ResistorDUT

    inv = default_lab_e5270b_inventory()

    def _pcomp_plan(
        *,
        stop_v: float,
        src_rng: int,
        icomp_a: float,
        pcomp_w: float | None = None,
        const_slot: int = 2,
        const_rng: int = 0,
        const_icomp_a: float = 0.01,
        max_abs_i: float = 1.0,
    ) -> ExperimentPlan:
        return ExperimentPlan(
            name="source_range_pcomp_check",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(role="Force", slot=4, measure_current=True),
                TerminalMapping(role="Return", slot=const_slot, measure_current=True),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force",
                start_v=0.0,
                stop_v=stop_v,
                steps=3,
                source_range_code=src_rng,
                current_compliance_a=icomp_a,
                power_compliance_w=pcomp_w,
            ),
            constant_biases=(
                ConstantBias(
                    role="Return",
                    voltage_v=0.0,
                    source_range_code=const_rng,
                    current_compliance_a=const_icomp_a,
                ),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": 60.0, "Return": 1.0},
                max_abs_current_by_role={"Force": max_abs_i, "Return": max_abs_i},
                allow_high_voltage_above_42v=True,
            ),
            acquisition=AcquisitionSettings(output_format=21, auto_abort_on_compliance=False),
        )

    # Keysight Table 4-6: 100 V E5287A/E5281B max Icomp depends on ACTUAL voltage (not range):
    # at 1.0 V (or 0.0 V), 50 mA and 100 mA MUST succeed even on the 100 V limited-auto range!
    PlanCompiler.compile(_pcomp_plan(stop_v=1.0, src_rng=14, icomp_a=0.05), inv)
    PlanCompiler.compile(
        _pcomp_plan(stop_v=1.0, src_rng=14, icomp_a=0.1, const_rng=14, const_icomp_a=0.1),
        inv,
    )
    with pytest.raises(SafetyViolationError, match="max 0.1 A at 1.0 V"):
        PlanCompiler.compile(_pcomp_plan(stop_v=1.0, src_rng=14, icomp_a=0.101), inv)

    # 200 V HPSMU (E5280B) max Icomp DOES depend on output range actually used (Table 4-6):
    # 100 V range (code 14) caps at 125 mA; 200 V range (code 15) caps at 50 mA even at 1 V.
    inv_hpsmu = default_lab_e5270b_inventory()
    hpsmu_slots = dict(inv_hpsmu.slots)
    hpsmu_slots.pop(3, None)
    hpsmu_slots.pop(5, None)
    hpsmu_slots[4] = build_slot_capability(4, SMUModuleType.E5280B, revision="1")
    hpsmu_slots[6] = build_slot_capability(6, SMUModuleType.E5280B, revision="1")
    from dataclasses import replace

    inv_hpsmu = replace(inv_hpsmu, slots=hpsmu_slots, raw_unt=inv_hpsmu.format_unt(mode=1))
    PlanCompiler.compile(
        _pcomp_plan(stop_v=1.0, src_rng=14, icomp_a=0.125, const_slot=6, const_rng=14),
        inv_hpsmu,
    )
    with pytest.raises(SafetyViolationError, match="limited-auto range floor 100.0 V"):
        PlanCompiler.compile(
            _pcomp_plan(stop_v=1.0, src_rng=14, icomp_a=0.2, const_slot=6),
            inv_hpsmu,
        )
    PlanCompiler.compile(
        _pcomp_plan(stop_v=1.0, src_rng=15, icomp_a=0.05, const_slot=6, const_rng=15),
        inv_hpsmu,
    )
    with pytest.raises(SafetyViolationError, match="limited-auto range floor 200.0 V"):
        PlanCompiler.compile(
            _pcomp_plan(stop_v=1.0, src_rng=15, icomp_a=0.1, const_slot=6),
            inv_hpsmu,
        )
    with pytest.raises(SafetyViolationError, match="limited-auto range floor 100.0 V"):
        PlanCompiler.compile(
            _pcomp_plan(
                stop_v=1.0,
                src_rng=0,
                icomp_a=0.01,
                const_slot=6,
                const_rng=14,
                const_icomp_a=0.2,
            ),
            inv_hpsmu,
        )

    # At 50 V without Pcomp, 50 mA violates the 20 mA high-voltage ceiling; WITH Pcomp=2 W,
    # E5260-90010 p. 4-148 allows max module Icomp across ranges in both PlanCompiler & emulator.
    with pytest.raises(SafetyViolationError, match="max 0.02 A at 50.0 V"):
        PlanCompiler.compile(
            _pcomp_plan(stop_v=50.0, src_rng=0, icomp_a=0.05, pcomp_w=None, max_abs_i=0.1),
            inv,
        )

    valid_pcomp = _pcomp_plan(stop_v=50.0, src_rng=0, icomp_a=0.05, pcomp_w=2.0, max_abs_i=0.1)
    compiled = PlanCompiler.compile(valid_pcomp, inv)
    assert any(cmd.startswith("WV 4,1,0,0.0,50.0,3,0.05,2.0") for cmd in compiled.preview_commands)

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        inventory=inv,
        dut=ResistorDUT(slot_a=4, slot_b=2, resistance_ohm=10000.0),
        interlock_closed=True,
    )
    backend = E5270BBackend("MOCK::PCOMP", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    res = SweepEngine(backend).run(valid_pcomp, tmp_path / "pcomp_run")
    assert res.final_state == "COMPLETED"
    assert res.shutdown_report.confirmed_safe is True


def test_compiled_channel_provenance_and_auto_current_range_defaults():
    import json
    from pathlib import Path

    inv = default_lab_e5270b_inventory()
    plans_dir = Path(__file__).resolve().parents[1] / "examples" / "plans"
    for preset_name in (
        "e5270b_nmos_idvg.json",
        "e5270b_pmos_idvg.json",
        "e5270b_nmos_idvd_vsub.json",
    ):
        plan = ExperimentPlan.from_dict(
            json.loads((plans_dir / preset_name).read_text(encoding="utf-8"))
        )
        for term in plan.terminals:
            if term.measure_current:
                assert term.current_range_code == 0, preset_name
        compiled = PlanCompiler.compile(plan, inv)
        for term in plan.terminals:
            if term.measure_current:
                assert f"RI {term.slot},0" in compiled.preview_commands
        meta = compiled.to_dict()
        gate_ch = next(c for c in meta["channels"] if c["role"] == "Gate")
        assert gate_ch["programmed_current_range"] == {
            "code": 0,
            "mode": "AUTO",
            "floor_a": None,
            "full_scale_a": None,
        }
        assert gate_ch["actual_current_range"] == "unknown"
        assert gate_ch["source_compliance_a"] == pytest.approx(0.01)

    # Verify LIMITED_AUTO and FIXED range provenance metadata + non-inference from Icomp.
    mixed = ExperimentPlan(
        name="mixed_range_provenance",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(
                role="Gate",
                slot=4,
                measure_current=True,
                current_range_code=11,
                adc_type=ADCType.HRADC,
                filter_enabled=True,
            ),
            TerminalMapping(
                role="Drain",
                slot=1,
                measure_current=True,
                current_range_code=-14,
                adc_type=ADCType.HSADC,
            ),
        ),
        inner_sweep=InnerSweepAxis(
            role="Gate", start_v=0.0, stop_v=1.0, steps=3, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Drain", voltage_v=0.5, current_compliance_a=0.05),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Gate": 2.0, "Drain": 2.0},
            max_abs_current_by_role={"Gate": 0.055, "Drain": 0.055},
        ),
        acquisition=AcquisitionSettings(adc_mode=2, adc_n=4, auto_zero=True),
    )
    meta = PlanCompiler.compile(mixed, inv).to_dict()
    by_role = {c["role"]: c for c in meta["channels"]}
    assert by_role["Gate"]["programmed_current_range"] == {
        "code": 11,
        "mode": "LIMITED_AUTO",
        "floor_a": pytest.approx(1e-9),
        "full_scale_a": pytest.approx(1e-9),
    }
    assert by_role["Gate"]["actual_current_range"] == "unknown"
    assert by_role["Gate"]["source_compliance_a"] == pytest.approx(0.01)
    assert by_role["Gate"]["adc_type"] == "HRADC"
    assert by_role["Gate"]["adc_integration_mode_name"] == "PLC"
    assert by_role["Gate"]["adc_integration_n"] == 4
    assert by_role["Gate"]["auto_zero"] is True
    assert by_role["Gate"]["filter_enabled"] is True

    assert by_role["Drain"]["programmed_current_range"] == {
        "code": -14,
        "mode": "FIXED",
        "floor_a": None,
        "full_scale_a": pytest.approx(1e-6),
    }
    assert by_role["Drain"]["actual_current_range"] == "unknown"
    assert by_role["Drain"]["source_compliance_a"] == pytest.approx(0.05)


def test_compiler_rejects_padded_sdk_terminal_roles():
    """Direct SDK ExperimentPlan objects with leading/trailing role whitespace are rejected."""
    padded_plan = ExperimentPlan(
        name="padded_role_check",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role=" Force ", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role=" Force ",
            start_v=0.0,
            stop_v=0.4,
            steps=9,
            current_compliance_a=0.01,
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={" Force ": 1.0, "Return": 1.0},
            max_abs_current_by_role={" Force ": 0.02, "Return": 0.02},
        ),
    )
    with pytest.raises(PlanValidationError, match="leading or trailing whitespace"):
        PlanCompiler.compile(padded_plan, default_lab_e5270b_inventory())


def test_protection_maps_reject_duplicate_normalized_keys_and_json_duplicates(tmp_path):
    """Duplicate normalized or unordered differential protection keys are rejected."""
    import copy

    from pyvar3.cli import _load_plan
    from pyvar3.cli import main as cli_main

    base_dict = _base_plan_dict()

    for map_key in ("max_abs_voltage_by_role", "max_abs_current_by_role"):
        for pair in (
            {"Gate": 0.5, " Gate ": 5.0, "Drain": 5.0, "Source": 1.0, "Bulk": 1.0},
            {" Gate ": 5.0, "Gate": 0.5, "Drain": 5.0, "Source": 1.0, "Bulk": 1.0},
        ):
            bad_dict = copy.deepcopy(base_dict)
            bad_dict["protection"][map_key] = pair
            with pytest.raises(PlanValidationError, match="duplicate normalized key"):
                ExperimentPlan.from_dict(bad_dict)

    for diff_map in (
        {"Gate-Source": 0.5, " Gate - Source ": 5.0},
        {"Gate-Source": 0.5, "Source-Gate": 5.0},
        {"Gate-Source": 0.5, "Gate/Source": 5.0},
    ):
        bad_dict = copy.deepcopy(base_dict)
        bad_dict["protection"]["max_differential_voltage"] = diff_map
        with pytest.raises(PlanValidationError, match="duplicate"):
            ExperimentPlan.from_dict(bad_dict)

    # Direct Python SDK ProtectionPolicy instances are also rejected by PlanCompiler.compile().
    sdk_padded_map = ExperimentPlan(
        name="sdk_padded_prot",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=9, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 0.5, " Force ": 5.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
    )
    with pytest.raises(PlanValidationError, match="duplicate normalized key"):
        PlanCompiler.compile(sdk_padded_map, default_lab_e5270b_inventory())

    sdk_dup_diff = ExperimentPlan(
        name="sdk_dup_diff",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=9, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
            max_differential_voltage={"Force-Return": 0.5, "Return-Force": 5.0},
        ),
    )
    with pytest.raises(PlanValidationError, match="duplicate differential pair"):
        PlanCompiler.compile(sdk_dup_diff, default_lab_e5270b_inventory())

    # CLI _load_plan rejects duplicate literal JSON keys before overwriting earlier limits.
    dup_json = tmp_path / "dup_keys.json"
    txt = json.dumps(base_dict, indent=2)
    txt = txt.replace(
        '"Gate": 2.0,',
        '"Gate": 0.5,\n      "Gate": 5.0,',
        1,
    )
    dup_json.write_bytes(txt.encode("utf-8"))
    with pytest.raises(PlanValidationError, match="Duplicate JSON key"):
        _load_plan(str(dup_json))
    assert cli_main(["validate", str(dup_json)]) == 2


def test_differential_keys_reject_ambiguous_separator_roles_and_require_strict_bools():
    """Separator-bearing roles require unique resolution; SDK acq bools are validated."""
    import copy

    from pyvar3.exceptions import SafetyViolationError

    # 1. Roles {"A", "B-C", "A-B", "C"} -> "A-B-C" is ambiguous, while "C-A-B" is unique.
    ambig_dict = _base_plan_dict()
    ambig_dict["terminals"] = [
        {"role": "A", "slot": 4, "measure_current": True},
        {"role": "B-C", "slot": 5, "measure_current": True},
        {"role": "A-B", "slot": 6, "measure_current": False},
        {"role": "C", "slot": 7, "measure_current": False},
    ]
    ambig_dict["inner_sweep"] = {
        "role": "A",
        "start_v": 0.0,
        "stop_v": 0.5,
        "steps": 5,
        "current_compliance_a": 0.01,
    }
    ambig_dict["outer_axes"] = []
    ambig_dict["constant_biases"] = [
        {"role": "B-C", "voltage_v": 0.0, "current_compliance_a": 0.01},
        {"role": "A-B", "voltage_v": 2.0, "current_compliance_a": 0.01},
        {"role": "C", "voltage_v": 0.0, "current_compliance_a": 0.01},
    ]
    ambig_dict["protection"] = {
        "max_abs_voltage_by_role": {"A": 5.0, "B-C": 5.0, "A-B": 5.0, "C": 5.0},
        "max_abs_current_by_role": {"A": 0.02, "B-C": 0.02, "A-B": 0.02, "C": 0.02},
        "max_differential_voltage": {"A-B-C": 1.0},
    }
    with pytest.raises(PlanValidationError, match="ambiguous"):
        ExperimentPlan.from_dict(ambig_dict)

    ambig_sdk = ExperimentPlan(
        name="ambig_sdk",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="A", slot=4, measure_current=True),
            TerminalMapping(role="B-C", slot=5, measure_current=True),
            TerminalMapping(role="A-B", slot=6, measure_current=False),
            TerminalMapping(role="C", slot=7, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="A", start_v=0.0, stop_v=0.5, steps=5, current_compliance_a=0.01
        ),
        constant_biases=(
            ConstantBias(role="B-C", voltage_v=0.0, current_compliance_a=0.01),
            ConstantBias(role="A-B", voltage_v=2.0, current_compliance_a=0.01),
            ConstantBias(role="C", voltage_v=0.0, current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"A": 5.0, "B-C": 5.0, "A-B": 5.0, "C": 5.0},
            max_abs_current_by_role={"A": 0.02, "B-C": 0.02, "A-B": 0.02, "C": 0.02},
            max_differential_voltage={"A-B-C": 1.0},
        ),
    )
    with pytest.raises(PlanValidationError, match="ambiguous"):
        PlanCompiler.compile(ambig_sdk, default_lab_e5270b_inventory())

    # Unique reversed key "C-A-B" resolves to ("C", "A-B") and rejects 2V > 1V stress.
    uniq_dict = copy.deepcopy(ambig_dict)
    uniq_dict["protection"]["max_differential_voltage"] = {"C-A-B": 1.0}
    uniq_plan = ExperimentPlan.from_dict(uniq_dict)
    with pytest.raises(SafetyViolationError, match=r"\|V\(C\) - V\(A-B\)\|"):
        PlanCompiler.compile(uniq_plan, default_lab_e5270b_inventory())

    # Role containing separator ("Gate-1" vs "Source") works in both orientations and rejects dup.
    sep_role_base = _base_plan_dict()
    sep_role_base["terminals"] = [
        {"role": "Gate-1", "slot": 4, "measure_current": True},
        {"role": "Source", "slot": 5, "measure_current": True},
    ]
    sep_role_base["inner_sweep"] = {
        "role": "Gate-1",
        "start_v": 0.0,
        "stop_v": 1.5,
        "steps": 5,
        "current_compliance_a": 0.01,
    }
    sep_role_base["outer_axes"] = []
    sep_role_base["constant_biases"] = [
        {"role": "Source", "voltage_v": 0.0, "current_compliance_a": 0.01},
    ]
    sep_role_base["protection"] = {
        "max_abs_voltage_by_role": {"Gate-1": 5.0, "Source": 5.0},
        "max_abs_current_by_role": {"Gate-1": 0.02, "Source": 0.02},
        "max_differential_voltage": {"Gate-1-Source": 1.0},
    }
    with pytest.raises(SafetyViolationError, match="Gate-1"):
        PlanCompiler.compile(
            ExperimentPlan.from_dict(sep_role_base), default_lab_e5270b_inventory()
        )
    rev_dict = copy.deepcopy(sep_role_base)
    rev_dict["protection"]["max_differential_voltage"] = {"Source-Gate-1": 1.0}
    with pytest.raises(SafetyViolationError, match="Source"):
        PlanCompiler.compile(
            ExperimentPlan.from_dict(rev_dict), default_lab_e5270b_inventory()
        )
    dup_sep = copy.deepcopy(sep_role_base)
    dup_sep["protection"]["max_differential_voltage"] = {"Gate-1-Source": 2.0, "Source-Gate-1": 2.0}
    with pytest.raises(PlanValidationError, match="duplicate differential pair"):
        ExperimentPlan.from_dict(dup_sep)

    # Self-pair must fail validation cleanly.
    self_sep = copy.deepcopy(sep_role_base)
    self_sep["protection"]["max_differential_voltage"] = {"Source-Source": 1.0}
    with pytest.raises(PlanValidationError, match="two distinct"):
        ExperimentPlan.from_dict(self_sep)

    # 2. Direct SDK AcquisitionSettings bool validation rejects None / 0 / non-bool values.
    for bad_acq in (
        AcquisitionSettings(auto_abort_on_compliance=None),  # type: ignore[arg-type]
        AcquisitionSettings(auto_abort_on_compliance=0),  # type: ignore[arg-type]
        AcquisitionSettings(auto_abort_on_compliance="false"),  # type: ignore[arg-type]
        AcquisitionSettings(auto_zero=None),  # type: ignore[arg-type]
        AcquisitionSettings(timestamps_enabled="no"),  # type: ignore[arg-type]
        AcquisitionSettings(output_format=True),  # type: ignore[arg-type]
        AcquisitionSettings(post_sweep_state=True),  # type: ignore[arg-type]
        AcquisitionSettings(adc_mode=False),  # type: ignore[arg-type]
        AcquisitionSettings(adc_n=True),  # type: ignore[arg-type]
    ):
        sdk_bad_acq = ExperimentPlan(
            name="bad_sdk_acq",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(role="Force", slot=4, measure_current=True),
                TerminalMapping(role="Return", slot=5, measure_current=True),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
            ),
            constant_biases=(
                ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
                max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
            ),
            acquisition=bad_acq,
        )
        with pytest.raises(PlanValidationError):
            PlanCompiler.compile(sdk_bad_acq, default_lab_e5270b_inventory())


def test_direct_sdk_outer_axis_rejects_booleans_and_non_numeric_before_enable(tmp_path):
    """Direct SDK outer axes and compiler fields reject bool/non-numeric before enabling."""
    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.experiment.plan import OuterVoltageAxis
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport

    inv = default_lab_e5270b_inventory()

    bad_axes = (
        OuterVoltageAxis(
            role="Return",
            values_v=(False, True),  # type: ignore[arg-type]
            current_compliance_a=0.01,
        ),
        OuterVoltageAxis(
            role="Return",
            start_v=False,  # type: ignore[arg-type]
            stop_v=True,  # type: ignore[arg-type]
            steps=2,
            current_compliance_a=0.01,
        ),
        OuterVoltageAxis(
            role="Return",
            values_v=("0.0", "0.5"),  # type: ignore[arg-type]
            current_compliance_a=0.01,
        ),
        OuterVoltageAxis(
            role="Return",
            start_v="0.0",  # type: ignore[arg-type]
            stop_v=0.5,
            steps=2,
            current_compliance_a=0.01,
        ),
        OuterVoltageAxis(
            role="Return",
            values_v=(0.0, 0.2),
            source_range_code=False,  # type: ignore[arg-type]
            current_compliance_a=0.01,
        ),
    )

    for idx, bad_ax in enumerate(bad_axes):
        if idx < 4:
            with pytest.raises(ValueError):
                bad_ax.resolved_values()
        sdk_plan = ExperimentPlan(
            name=f"bad_outer_sdk_{idx}",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(role="Force", slot=4, measure_current=True),
                TerminalMapping(role="Return", slot=5, measure_current=True),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
            ),
            outer_axes=(bad_ax,),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
                max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
            ),
            acquisition=AcquisitionSettings(output_format=21),
        )
        with pytest.raises(PlanValidationError):
            PlanCompiler.compile(sdk_plan, inv)

        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        backend = E5270BBackend(f"MOCK::BOOL_{idx}", transport_factory=lambda _r, _t: tr)
        with pytest.raises(PlanValidationError):
            SweepEngine(backend).run(sdk_plan, tmp_path / f"run_{idx}")
        assert not any(
            op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE", "RI", "RV"))
            for op, cmd in tr.history
        )

    # Direct SDK TerminalMapping bool slot / range codes must also fail PlanCompiler cleanly.
    for bad_term in (
        TerminalMapping(role="Force", slot=True, measure_current=True),  # type: ignore[arg-type]
        TerminalMapping(
            role="Force",
            slot=4,
            measure_current=True,
            current_range_code=False,  # type: ignore[arg-type]
        ),
    ):
        plan_bad_term = ExperimentPlan(
            name="bad_sdk_term_bool",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(bad_term, TerminalMapping(role="Return", slot=5, measure_current=True)),
            inner_sweep=InnerSweepAxis(
                role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
            ),
            constant_biases=(
                ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
                max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
            ),
            acquisition=AcquisitionSettings(output_format=21),
        )
        with pytest.raises(PlanValidationError):
            PlanCompiler.compile(plan_bad_term, inv)


def test_outer_axis_materializes_ordered_generator_and_rejects_unordered_collections(tmp_path):
    """Generators materialize once before manifest serialization; unordered sets/dicts fail."""
    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.experiment.plan import OuterVoltageAxis
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport

    gen_ax = OuterVoltageAxis(
        role="Return",
        values_v=(v for v in (0.0, 0.2)),  # type: ignore[arg-type]
        current_compliance_a=0.01,
    )
    assert gen_ax.resolved_values() == (0.0, 0.2)
    assert gen_ax.resolved_values() == (0.0, 0.2)
    assert gen_ax.to_dict()["values_v"] == [0.0, 0.2]

    plan = ExperimentPlan(
        name="outer_generator",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
        ),
        outer_axes=(gen_ax,),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend("MOCK::OUTER_GEN", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(plan, tmp_path / "gen_run")
    manifest = json.loads((res.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["requested_plan"]["outer_axes"][0]["values_v"] == [0.0, 0.2]

    inv = default_lab_e5270b_inventory()
    for bad_coll in ({0.0, 0.2}, {0.0: 1}):
        bad_ax = OuterVoltageAxis(
            role="Return",
            values_v=bad_coll,  # type: ignore[arg-type]
            current_compliance_a=0.01,
        )
        with pytest.raises(ValueError, match="sequence of finite numbers"):
            bad_ax.resolved_values()
        bad_plan = ExperimentPlan(
            name="outer_unordered",
            instrument_family=InstrumentFamily.E5270B,
            terminals=plan.terminals,
            inner_sweep=plan.inner_sweep,
            outer_axes=(bad_ax,),
            protection=plan.protection,
            acquisition=plan.acquisition,
        )
        with pytest.raises(PlanValidationError):
            PlanCompiler.compile(bad_plan, inv)


def test_compiler_enforces_narrowed_max_power_w_and_opposite_polarity_headroom(tmp_path):
    from dataclasses import replace

    from pyvar3.instruments.capabilities import (
        MainframeInventory,
        SMUModuleType,
        build_slot_capability,
    )
    from pyvar3.sim.dut_models import ResistorDUT

    # 1. Narrowed cap.max_power_w without Pcomp rejects peak_v * icomp > cap.max_power_w.
    narrow_inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.00",
        raw_idn="Keysight,E5270B,0,B.01.00",
        raw_unt="E5270B,B.01.00;0,0;0,0;0,0;E5287A,0;E5287A,0;0,0;0,0;0,0",
        slots={
            4: replace(
                build_slot_capability(4, SMUModuleType.E5287A, revision="0"),
                max_power_w=0.5,
            ),
            5: build_slot_capability(5, SMUModuleType.E5287A, revision="0"),
        },
        verified_via_discovery=True,
    )
    over_power_plan = ExperimentPlan(
        name="narrow_power_fail",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=10.0, steps=3, current_compliance_a=0.06
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.06),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 10.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.1, "Return": 0.1},
            max_differential_voltage={"Force-Return": 10.0},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    with pytest.raises(SafetyViolationError, match="max 0.5 W"):
        PlanCompiler.compile(over_power_plan, narrow_inv)

    within_power_plan = replace(
        over_power_plan,
        name="narrow_power_ok",
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=10.0, steps=3, current_compliance_a=0.04
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.04),),
    )
    assert PlanCompiler.compile(within_power_plan, narrow_inv).total_curves == 1

    # 2. Opposite-polarity compliance allowance (9018-01855: +2.5% >=100nA, +12% <=10nA).
    std_inv = default_lab_e5270b_inventory()
    tight_10ma = ExperimentPlan(
        name="opp_pol_10ma",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=1.0, steps=3, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.01, "Return": 0.01025},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    with pytest.raises(SafetyViolationError, match="opposite-polarity compliance ceiling"):
        PlanCompiler.compile(tight_10ma, std_inv)
    ok_10ma = replace(
        tight_10ma,
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.01025, "Return": 0.01025},
        ),
    )
    assert PlanCompiler.compile(ok_10ma, std_inv).total_curves == 1

    tight_10na = ExperimentPlan(
        name="opp_pol_5na",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=1.0, steps=3, current_compliance_a=5e-9
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=5e-9),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 6.0e-9, "Return": 6.2e-9},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    with pytest.raises(SafetyViolationError, match="opposite-polarity compliance ceiling"):
        PlanCompiler.compile(tight_10na, std_inv)
    ok_10na = replace(
        tight_10na,
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 6.2e-9, "Return": 6.2e-9},
        ),
    )
    assert PlanCompiler.compile(ok_10na, std_inv).total_curves == 1

    # 3. FlexInstrumentEmulator clamps opposite-polarity current at +2.5% headroom.
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    assert emu._effective_polarity_icomp(4, 0.01, 5.0, 0.01) == pytest.approx(0.01)
    assert emu._effective_polarity_icomp(5, 0.01, 0.0, -0.01) == pytest.approx(0.01025)

    # Full sweep on ResistorDUT: Force=+6 V / Return=0 V (Return has icomp=0.005 A on 0.01 A range
    # -> opposite-polarity ceiling = 0.00525 A; Force has icomp=0.01 A).
    # Plus Force icomp=0.005 A / Return icomp=0.01 A (same-polarity clamps at +0.005 A).
    from pyvar3.storage.run_store import RunStore

    opp_plan = ExperimentPlan(
        name="emu_opp_pol_clamp",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=6.0, steps=2, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.005),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 6.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.011, "Return": 0.006},
            max_differential_voltage={"Force-Return": 6.0},
        ),
        acquisition=AcquisitionSettings(output_format=21, auto_abort_on_compliance=False),
    )
    res_opp = SweepEngine(
        E5270BBackend("MOCK::OPP_POL", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(opp_plan, tmp_path / "opp_pol_run")
    df_opp = RunStore.recover(res_opp.run_dir).dataframe
    assert float(df_opp.iloc[-1]["meas_Force_I_A"]) == pytest.approx(0.00525)
    assert float(df_opp.iloc[-1]["meas_Return_I_A"]) == pytest.approx(-0.00525)

    same_plan = ExperimentPlan(
        name="emu_same_pol_clamp",
        instrument_family=InstrumentFamily.E5270B,
        terminals=opp_plan.terminals,
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=6.0, steps=2, current_compliance_a=0.005
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 6.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.006, "Return": 0.011},
            max_differential_voltage={"Force-Return": 6.0},
        ),
        acquisition=AcquisitionSettings(output_format=21, auto_abort_on_compliance=False),
    )
    same_res = SweepEngine(
        E5270BBackend("MOCK::SAME_POL", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(same_plan, tmp_path / "same_pol_run")
    df_same = RunStore.recover(same_res.run_dir).dataframe
    assert float(df_same.iloc[-1]["meas_Force_I_A"]) == pytest.approx(0.005)
    assert float(df_same.iloc[-1]["meas_Return_I_A"]) == pytest.approx(-0.005)


def test_compiler_rejects_dac_quantized_voltage_overruns_and_opp_pol_power(tmp_path):
    """Findings 1 & 5: DAC-quantized voltage caps and opposite-polarity power caps."""
    from dataclasses import replace

    from pyvar3.instruments.capabilities import (
        MainframeInventory,
        SMUModuleType,
        build_slot_capability,
    )

    std_inv = default_lab_e5270b_inventory()

    # 1. Finding 1: E5287A range 14 (100 V, 5 mV DAC step) 0 -> 2.6 mV rounds to 5 mV,
    #    violating 2.6 mV abs & differential protection caps before enabling any channel.
    dac_overrun = ExperimentPlan(
        name="dac_quant_overrun",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.0,
            stop_v=0.0026,
            steps=2,
            source_range_code=14,
            current_compliance_a=0.01,
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 0.0026, "Return": 0.0026},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
            max_differential_voltage={"Force-Return": 0.0026},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    with pytest.raises(SafetyViolationError) as exc_dac:
        PlanCompiler.compile(dac_overrun, std_inv)
    msg = str(exc_dac.value)
    assert "DAC-quantized" in msg and "0.005 V" in msg
    assert "Differential stress" in msg

    tr_dac = MockVisaTransport(FlexInstrumentEmulator(family=InstrumentFamily.E5270B))
    with pytest.raises(SafetyViolationError):
        SweepEngine(
            E5270BBackend("MOCK::DAC_GUARD", transport_factory=lambda _r, _t: tr_dac)
        ).run(dac_overrun, tmp_path / "dac_blocked")
    assert [cmd for op, cmd in tr_dac.history if op == "WRITE"] == []

    # Constant DV 2.6 mV on range 14 against 2.6 mV cap also fails.
    dv_overrun = replace(
        dac_overrun,
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.0,
            stop_v=0.0,
            steps=1,
            source_range_code=14,
            current_compliance_a=0.01,
        ),
        constant_biases=(
            ConstantBias(
                role="Return", voltage_v=0.0026, source_range_code=14, current_compliance_a=0.01
            ),
        ),
    )
    with pytest.raises(SafetyViolationError, match="0.005 V"):
        PlanCompiler.compile(dv_overrun, std_inv)

    # 2. Finding 5: +10 V return with 50 mA compliance on narrowed 0.5 W cap has
    #    52.5 mA opposite-polarity ceiling -> 0.525 W > 0.5 W -> REJECTED.
    narrow_inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.00",
        raw_idn="Keysight,E5270B,0,B.01.00",
        raw_unt="E5270B,B.01.00;0,0;0,0;0,0;E5287A,0;E5287A,0;0,0;0,0;0,0",
        slots={
            4: build_slot_capability(4, SMUModuleType.E5287A, revision="0"),
            5: replace(
                build_slot_capability(5, SMUModuleType.E5287A, revision="0"),
                max_power_w=0.5,
            ),
        },
        verified_via_discovery=True,
    )
    opp_power_return = ExperimentPlan(
        name="opp_power_return",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=1.0, steps=3, current_compliance_a=0.05
        ),
        constant_biases=(
            ConstantBias(role="Return", voltage_v=10.0, current_compliance_a=0.05),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 10.0, "Return": 10.0},
            max_abs_current_by_role={"Force": 0.06, "Return": 0.06},
            max_differential_voltage={"Force-Return": 10.0},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    with pytest.raises(SafetyViolationError, match="worst-polarity ceiling"):
        PlanCompiler.compile(opp_power_return, narrow_inv)


def test_review_6387408395_compiler_rejects_incompatible_init_range(tmp_path):
    """Verify Finding 3b: PlanCompiler rejects narrowed ranges lacking valid 0 V init range."""
    from dataclasses import replace

    from pyvar3.instruments.capabilities import (
        MainframeInventory,
        SMUModuleType,
        build_slot_capability,
    )

    hpsmu_cap = replace(
        build_slot_capability(2, SMUModuleType.E5280B, revision="0"),
        valid_v_source_ranges=frozenset({14}),  # 100 V fixed/limited-auto ONLY (excludes 0 AUTO)
    )
    ret_cap = build_slot_capability(5, SMUModuleType.E5287A, revision="0")
    narrow_hpsmu_inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.00",
        raw_idn="Keysight,E5270B,0,B.01.00",
        raw_unt="E5270B,B.01.00;0,0;E5280B,0;0,0;0,0;E5287A,0;0,0;0,0;0,0",
        slots={2: hpsmu_cap, 5: ret_cap},
        verified_via_discovery=True,
    )
    bad_init_plan = ExperimentPlan(
        name="r43_bad_init_range",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=2, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.0,
            stop_v=1.0,
            steps=3,
            source_range_code=14,
            current_compliance_a=0.5,
            power_compliance_w=5.0,
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 100.0, "Return": 5.0},
            max_abs_current_by_role={"Force": 1.5, "Return": 0.05},
            max_differential_voltage={"Force-Return": 100.0},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    with pytest.raises(SafetyViolationError, match="no valid 0 V initialization range"):
        PlanCompiler.compile(bad_init_plan, narrow_hpsmu_inv)

    tr = MockVisaTransport(
        FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B, inventory=narrow_hpsmu_inv
        )
    )
    with pytest.raises(SafetyViolationError, match="no valid 0 V initialization range"):
        SweepEngine(
            E5270BBackend("MOCK::R43_3B", transport_factory=lambda _r, _t: tr)
        ).run(bad_init_plan, tmp_path / "r43_3b", inventory=narrow_hpsmu_inv)
    assert [cmd for op, cmd in tr.history if op == "WRITE" and cmd.startswith("CN")] == []
