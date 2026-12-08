"""Tests for ExperimentPlan schema validation and PlanCompiler safety gates (Issues #6, #12)."""

import copy
import math

import pytest

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import PlanValidationError, SafetyViolationError
from pyvar3.experiment.compiler import PlanCompiler
from pyvar3.experiment.plan import (
    AcquisitionSettings,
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
            "max_abs_current_by_role": {"Gate": 0.01, "Drain": 0.01, "Source": 0.01, "Bulk": 0.01},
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
            max_abs_current_by_role={"Gate": 0.01, "Drain": 0.01},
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

    # When a measured terminal uses HRADC, N=256 MUST still be rejected.
    d_hradc = _base_plan_dict()
    d_hradc["terminals"][0]["adc_type"] = 1
    d_hradc["acquisition"]["adc_mode"] = 1
    d_hradc["acquisition"]["adc_n"] = 256
    with pytest.raises(PlanValidationError, match="HRADC AIT N must be 1..100"):
        PlanCompiler.compile(ExperimentPlan.from_dict(d_hradc), inv)
