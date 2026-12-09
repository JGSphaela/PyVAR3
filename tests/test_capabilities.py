"""Tests for SMU capability modeling and E5270B/B1500 UNT? inventory discovery (#12)."""

import pytest

from pyvar3.instruments.capabilities import (
    InstrumentFamily,
    MainframeInventory,
    ParsedUntInventory,
    SMUModuleType,
    build_slot_capability,
    default_lab_e5270b_inventory,
    parse_unt_inventory,
    parse_unt_response,
)


def test_e5281b_vs_e5287a_range_and_asu_asymmetry():
    mpsmu = build_slot_capability(1, SMUModuleType.E5281B)
    hrsmu_no_asu = build_slot_capability(4, SMUModuleType.E5287A, has_verified_asu=False)
    hrsmu_with_asu = build_slot_capability(4, SMUModuleType.E5287A, has_verified_asu=True)

    # E5281B minimum current range is 1 nA (code 11); 10 pA (9), 100 pA (10), 1 pA (8) invalid.
    assert 11 in mpsmu.valid_i_meas_ranges
    assert -11 in mpsmu.valid_i_meas_ranges
    assert 9 not in mpsmu.valid_i_meas_ranges
    assert 10 not in mpsmu.valid_i_meas_ranges
    assert 8 not in mpsmu.valid_i_meas_ranges

    # E5287A supports 10 pA (9) and 100 pA (10), but NOT 1 pA (8) without verified E5288A ASU.
    assert 9 in hrsmu_no_asu.valid_i_meas_ranges
    assert -9 in hrsmu_no_asu.valid_i_meas_ranges
    assert 8 not in hrsmu_no_asu.valid_i_meas_ranges
    assert -8 not in hrsmu_no_asu.valid_i_meas_ranges

    # Confirmed ASU unlocks 1 pA (8 / -8).
    assert 8 in hrsmu_with_asu.valid_i_meas_ranges
    assert -8 in hrsmu_with_asu.valid_i_meas_ranges

    # Neither E5281B nor E5287A supports 200 V (codes 15/2000).
    assert 15 not in mpsmu.valid_v_source_ranges
    assert 2000 not in hrsmu_no_asu.valid_v_source_ranges


def test_icomp_voltage_derating_table_4_6():
    mpsmu = build_slot_capability(1, SMUModuleType.E5281B)
    hrsmu = build_slot_capability(4, SMUModuleType.E5287A)
    assert mpsmu.max_icomp_for_voltage(5.0) == pytest.approx(0.1)
    assert mpsmu.max_icomp_for_voltage(20.0) == pytest.approx(0.1)
    assert mpsmu.max_icomp_for_voltage(25.0) == pytest.approx(0.05)
    assert mpsmu.max_icomp_for_voltage(40.0) == pytest.approx(0.05)
    assert mpsmu.max_icomp_for_voltage(100.0) == pytest.approx(0.02)
    # 100 V MPSMU/HRSMU derate by actual voltage regardless of output_range_v.
    assert mpsmu.max_icomp_for_voltage(1.0, output_range_v=100.0) == pytest.approx(0.1)
    assert hrsmu.max_icomp_for_voltage(25.0, output_range_v=100.0) == pytest.approx(0.05)
    with pytest.raises(ValueError, match="exceeds"):
        mpsmu.max_icomp_for_voltage(105.0)

    hpsmu = build_slot_capability(4, SMUModuleType.E5280B)
    b1510a = build_slot_capability(2, SMUModuleType.B1510A)
    assert hpsmu.max_icomp_for_voltage(20.0) == pytest.approx(1.0)
    assert hpsmu.max_icomp_for_voltage(150.0) == pytest.approx(0.05)
    # 200 V HPSMU derates by output_range_v when higher than actual voltage.
    assert hpsmu.max_icomp_for_voltage(1.0, output_range_v=100.0) == pytest.approx(0.125)
    assert b1510a.max_icomp_for_voltage(1.0, output_range_v=200.0) == pytest.approx(0.05)


def test_parse_unt_mode_1_with_mixed_modules_and_empty_slots():
    raw_unt = "E5270B,01.02;E5281B,1;E5281B,1;0,0;E5287A,2;E5287A,2;0,0;E5287A,2;0,0"
    ctrl, slots = parse_unt_response(raw_unt, mode=1)
    assert ctrl == "E5270B,01.02"
    assert sorted(slots) == [1, 2, 4, 5, 7]
    assert slots[1].module_type == SMUModuleType.E5281B
    assert slots[4].module_type == SMUModuleType.E5287A
    # Never infer ASU availability from E5287A alone!
    assert slots[4].has_verified_asu is False


def test_parse_unt_mode_0_and_explicit_asu_slots():
    raw_unt = "E5281B,0;E5287A,1;E5287A,1;0,0;0,0;0,0;0,0;0,0"
    ctrl, slots = parse_unt_response(raw_unt, mode=0, asu_slots=frozenset({2}))
    assert ctrl == ""
    assert slots[2].has_verified_asu is True
    assert slots[3].has_verified_asu is False


def test_parse_unt_rejects_asu_on_mpsmu_and_malformed_strings():
    with pytest.raises(ValueError, match="ASU cannot be attached"):
        parse_unt_response("E5281B,0;E5287A,0", mode=0, asu_slots=frozenset({1}))
    with pytest.raises(ValueError, match="Empty UNT"):
        parse_unt_response("", mode=1)
    with pytest.raises(ValueError, match="Unrecognized SMU model"):
        parse_unt_response("UNKNOWN_SMU,1", mode=0)
    with pytest.raises(ValueError, match="expected 8"):
        parse_unt_response("E5270B,0;E5281B,0;0,0", mode=1, expected_slots=8)
    with pytest.raises(ValueError, match="expected 10"):
        parse_unt_response("B1500A,0;" + ";".join(["0,0"] * 8), mode=1, expected_slots=10)


def test_inventory_round_trip():
    inv = default_lab_e5270b_inventory(asu_slots=frozenset({4}), verified_via_discovery=True)
    reloaded = MainframeInventory.from_dict(inv.to_dict())
    assert reloaded.family == InstrumentFamily.E5270B
    assert reloaded.slots[1].module_type == SMUModuleType.E5281B
    assert reloaded.slots[4].has_verified_asu is True
    assert reloaded.slots[5].has_verified_asu is False

    from pyvar3.instruments.capabilities import default_b1500_inventory

    b1500_unt = default_b1500_inventory().format_unt(mode=1)
    assert len(b1500_unt.split(";")) == 11


def test_inventory_and_slot_reject_non_bool_security_flags():
    for bad_flag in ("false", "true", 1, 0):
        with pytest.raises(ValueError, match="has_verified_asu must be a bool"):
            build_slot_capability(4, SMUModuleType.E5287A, has_verified_asu=bad_flag)  # type: ignore[arg-type]

        inv_d = default_lab_e5270b_inventory().to_dict()
        inv_d["slots"]["4"]["has_verified_asu"] = bad_flag
        with pytest.raises(ValueError, match="has_verified_asu must be a bool"):
            MainframeInventory.from_dict(inv_d)

        for top_key in ("verified_via_discovery", "supports_lop_query", "supports_wz_query"):
            inv_top = default_lab_e5270b_inventory().to_dict()
            inv_top[top_key] = bad_flag
            with pytest.raises(ValueError, match=f"{top_key} must be a bool"):
                MainframeInventory.from_dict(inv_top)


def test_b1511b_asu_requires_explicit_verification_and_unlocks_pa_ranges():
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )

    # Without verified ASU, B1511B retains standard 1 nA MPSMU floor and ignores 8/9/10.
    mpsmu_no_asu = build_slot_capability(1, SMUModuleType.B1511B)
    assert mpsmu_no_asu.has_verified_asu is False
    for pa_code in (8, -8, 9, -9, 10, -10):
        assert pa_code not in mpsmu_no_asu.valid_i_meas_ranges
    assert 11 in mpsmu_no_asu.valid_i_meas_ranges

    # Explicit verified ASU unlocks 1 pA / 10 pA / 100 pA ranges on B1511B.
    mpsmu_with_asu = build_slot_capability(1, SMUModuleType.B1511B, has_verified_asu=True)
    assert mpsmu_with_asu.has_verified_asu is True
    for pa_code in (8, -8, 9, -9, 10, -10):
        assert pa_code in mpsmu_with_asu.valid_i_meas_ranges
    assert {8, 9, 10} <= mpsmu_with_asu.valid_i_source_ranges

    # Discovery NEVER infers ASU for B1511B; only explicit asu_slots grants ASU.
    raw_unt = "B1500A,A.01.00;B1511B,0;B1511B,0;" + ";".join(["0,0"] * 8)
    _, slots_default = parse_unt_response(raw_unt, mode=1, expected_slots=10)
    assert slots_default[1].has_verified_asu is False
    assert slots_default[2].has_verified_asu is False

    _, slots_asu = parse_unt_response(
        raw_unt, mode=1, asu_slots=frozenset({1}), expected_slots=10
    )
    assert slots_asu[1].has_verified_asu is True
    assert slots_asu[2].has_verified_asu is False
    assert -8 in slots_asu[1].valid_i_meas_ranges
    assert -8 not in slots_asu[2].valid_i_meas_ranges

    # Inventory round-trip preserves verified ASU on B1511B and PlanCompiler honors 1 pA range.
    inv = MainframeInventory(
        family=InstrumentFamily.B1500,
        model="B1500A",
        firmware="A.01.00",
        raw_idn="Keysight Technologies,B1500A,0,A.01.00",
        raw_unt=raw_unt,
        slots=slots_asu,
        verified_via_discovery=True,
    )
    reloaded = MainframeInventory.from_dict(inv.to_dict())
    assert reloaded.slots[1].has_verified_asu is True
    assert 8 in reloaded.slots[1].valid_i_meas_ranges

    plan_1pa = ExperimentPlan(
        name="b1511b_asu_1pa",
        instrument_family=InstrumentFamily.B1500,
        terminals=(
            TerminalMapping(role="Force", slot=1, measure_current=True, current_range_code=-8),
            TerminalMapping(role="Return", slot=2, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=1e-6
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=1e-3),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 1e-3, "Return": 1e-3},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    compiled = PlanCompiler.compile(plan_1pa, reloaded)
    assert compiled.execution_config.channel_setups[0].current_range_code == -8

    # E5281B still strictly forbids ASU attachment and pA ranges.
    e5281b_cap = build_slot_capability(1, SMUModuleType.E5281B, has_verified_asu=True)
    assert e5281b_cap.has_verified_asu is False
    with pytest.raises(ValueError, match="ASU cannot be attached"):
        parse_unt_response("E5281B,0;E5287A,0", mode=0, asu_slots=frozenset({1}))


def test_parse_unt_inventory_preserves_known_empty_and_unsupported_slots():
    raw_unt = "B1500A,A.01.00;0,0;B1510A,1;0,0;B1520A,2;B1511B,3;" + ";".join(["0,0"] * 5)
    parsed = parse_unt_inventory(raw_unt, mode=1, expected_slots=10)
    assert isinstance(parsed, ParsedUntInventory)
    assert parsed.control_info == "B1500A,A.01.00"
    assert sorted(parsed.supported_slots) == [2, 5]
    assert parsed.supported_slots[2].module_type == SMUModuleType.B1510A
    assert parsed.supported_slots[5].module_type == SMUModuleType.B1511B
    assert parsed.empty_slots == frozenset({1, 3, 6, 7, 8, 9, 10})
    assert parsed.unsupported_slots == {4: "B1520A"}

    with pytest.raises(ValueError, match="empty or missing slot 1"):
        parse_unt_inventory(raw_unt, mode=1, asu_slots=frozenset({1}), expected_slots=10)
    with pytest.raises(ValueError, match="unsupported module 'B1520A' in slot 4"):
        parse_unt_inventory(raw_unt, mode=1, asu_slots=frozenset({4}), expected_slots=10)
    with pytest.raises(ValueError, match="Unrecognized SMU model 'B1520A' in slot 4"):
        parse_unt_response(raw_unt, mode=1, expected_slots=10)
