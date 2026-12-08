"""Tests for SMU capability modeling and E5270B/B1500 UNT? inventory discovery (#12)."""

import pytest

from pyvar3.instruments.capabilities import (
    InstrumentFamily,
    MainframeInventory,
    SMUModuleType,
    build_slot_capability,
    default_lab_e5270b_inventory,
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
    assert mpsmu.max_icomp_for_voltage(5.0) == pytest.approx(0.1)
    assert mpsmu.max_icomp_for_voltage(20.0) == pytest.approx(0.1)
    assert mpsmu.max_icomp_for_voltage(25.0) == pytest.approx(0.05)
    assert mpsmu.max_icomp_for_voltage(40.0) == pytest.approx(0.05)
    assert mpsmu.max_icomp_for_voltage(100.0) == pytest.approx(0.02)
    with pytest.raises(ValueError, match="exceeds"):
        mpsmu.max_icomp_for_voltage(105.0)

    hpsmu = build_slot_capability(4, SMUModuleType.E5280B)
    assert hpsmu.max_icomp_for_voltage(20.0) == pytest.approx(1.0)
    assert hpsmu.max_icomp_for_voltage(150.0) == pytest.approx(0.05)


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


def test_inventory_round_trip():
    inv = default_lab_e5270b_inventory(asu_slots=frozenset({4}), verified_via_discovery=True)
    reloaded = MainframeInventory.from_dict(inv.to_dict())
    assert reloaded.family == InstrumentFamily.E5270B
    assert reloaded.slots[1].module_type == SMUModuleType.E5281B
    assert reloaded.slots[4].has_verified_asu is True
    assert reloaded.slots[5].has_verified_asu is False
