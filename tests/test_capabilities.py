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
            max_abs_current_by_role={"Force": 1.1e-3, "Return": 1.1e-3},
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


def test_inventory_rejects_duplicate_aliases_inner_slot_mismatch_and_invalid_asu_merge(
    tmp_path,
):
    """Inventory loading and SweepEngine refuse duplicate/mismatched slots before ASU merge."""
    import json

    from pyvar3.cli import _load_inventory
    from pyvar3.cli import main as cli_main
    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport

    base_inv = default_lab_e5270b_inventory(asu_slots=frozenset()).to_dict()

    # 1. Duplicate literal JSON keys in inventory file rejected by _load_inventory and CLI.
    dup_inv_path = tmp_path / "dup_slot_inv.json"
    txt = json.dumps(base_inv, indent=2)
    old_slot4 = json.dumps(base_inv["slots"]["4"], indent=2)
    forged_slot4 = dict(base_inv["slots"]["4"], has_verified_asu=True)
    new_slot4 = json.dumps(forged_slot4, indent=2)
    indented_old = '\n    "4": ' + old_slot4.replace("\n", "\n    ")
    indented_new = ',\n    "4": ' + new_slot4.replace("\n", "\n    ")
    assert indented_old in txt
    txt = txt.replace(indented_old, indented_old + indented_new, 1)
    dup_inv_path.write_bytes(txt.encode("utf-8"))

    with pytest.raises(ValueError, match="Duplicate JSON key"):
        _load_inventory(str(dup_inv_path), "sim-e5270b")

    plan_1pa = ExperimentPlan(
        name="slot_1pa_check",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True, current_range_code=-8),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=1e-6
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=1e-3),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 1.1e-3, "Return": 1.1e-3},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    plan_path = tmp_path / "plan_1pa.json"
    plan_path.write_bytes(json.dumps(plan_1pa.to_dict(), indent=2).encode("utf-8"))
    assert cli_main(["validate", str(plan_path), "--inventory", str(dup_inv_path)]) == 1

    # 2. Numeric aliases ("04", " 4 ", "+4") and duplicate numeric keys rejected.
    for bad_alias in ("04", " 4 ", "+4", True):
        bad_d = default_lab_e5270b_inventory().to_dict()
        bad_d["slots"][bad_alias] = bad_d["slots"].pop("4")
        with pytest.raises(ValueError, match="slot"):
            MainframeInventory.from_dict(bad_d)

    alias_dup_d = default_lab_e5270b_inventory().to_dict()
    alias_dup_d["slots"][4] = dict(alias_dup_d["slots"]["4"], has_verified_asu=True)
    with pytest.raises(ValueError, match="Duplicate inventory slot 4"):
        MainframeInventory.from_dict(alias_dup_d)

    # 3. Inconsistent inner "slot" field in JSON rejected before ASU elevation.
    mismatch_inner_d = default_lab_e5270b_inventory().to_dict()
    mismatch_inner_d["slots"]["4"] = {
        "slot": 5,
        "module_type": "E5287A",
        "revision": "0",
        "has_verified_asu": True,
    }
    with pytest.raises(ValueError, match="inconsistent inner slot"):
        MainframeInventory.from_dict(mismatch_inner_d)

    # 4. In-memory MainframeInventory with mismatched slot key vs SMUSlotCapability.slot
    # is rejected by SweepEngine.run BEFORE merging has_verified_asu into discover_inventory.
    bad_mem_inv = default_lab_e5270b_inventory()
    bad_slots = dict(bad_mem_inv.slots)
    bad_slots[4] = build_slot_capability(5, SMUModuleType.E5287A, has_verified_asu=True)
    forged_inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model=bad_mem_inv.model,
        firmware=bad_mem_inv.firmware,
        raw_idn=bad_mem_inv.raw_idn,
        raw_unt=bad_mem_inv.raw_unt,
        slots=bad_slots,
    )
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    discover_called = {"flag": False}

    class _SpyBackend(E5270BBackend):
        def discover_inventory(self, **kwargs):
            discover_called["flag"] = True
            return super().discover_inventory(**kwargs)

    backend = _SpyBackend("MOCK::BAD_INV", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    with pytest.raises(ValueError, match="does not match capability slot"):
        SweepEngine(backend).run(plan_1pa, tmp_path / "bad_inv_run", inventory=forged_inv)
    assert discover_called["flag"] is False


def test_manual_fallback_and_direct_inventory_reject_unverified_asu_with_stale_ranges(tmp_path):
    """Inconsistent has_verified_asu=False with ASU ranges fails before enabling outputs."""
    from dataclasses import replace

    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.exceptions import InstrumentTimeoutError, PlanValidationError
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport

    stale_cap4 = replace(
        build_slot_capability(4, SMUModuleType.E5287A, revision="0", has_verified_asu=True),
        has_verified_asu=False,
    )
    stale_slots = {
        4: stale_cap4,
        5: build_slot_capability(5, SMUModuleType.E5287A, revision="0", has_verified_asu=False),
    }
    stale_inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.00",
        raw_idn="Agilent Technologies,E5270B,0,B.01.00",
        raw_unt="",
        slots=stale_slots,
        verified_via_discovery=False,
    )
    plan_1pa = ExperimentPlan(
        name="stale_asu_1pa",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True, current_range_code=-8),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=1e-6
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=1e-3),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 1.1e-3, "Return": 1.1e-3},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # 1. Direct PlanCompiler refuses inconsistent SDK capability struct.
    with pytest.raises(PlanValidationError, match="unsupported range code"):
        PlanCompiler.compile(plan_1pa, stale_inv)

    # 2. Simulated UNT? timeout falling back to stale manual_slots refuses before CN/RI/WV/XE.
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr = MockVisaTransport(emu)
    orig_query = tr.query

    def _timeout_unt(cmd: str) -> str:
        if cmd.strip().upper().startswith("UNT?"):
            raise InstrumentTimeoutError("Simulated UNT? timeout")
        return orig_query(cmd)

    tr.query = _timeout_unt  # type: ignore[method-assign]
    backend = E5270BBackend("MOCK::STALE_MANUAL", transport_factory=lambda _r, _t: tr)
    with pytest.raises(ValueError, match="unsupported range code"):
        SweepEngine(backend).run(plan_1pa, tmp_path / "manual_run", manual_slots=stale_slots)
    assert not any(
        op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE", "RI", "RV"))
        for op, cmd in tr.history
    )

    # 3. Direct inconsistent MainframeInventory passed to SweepEngine.run also fails upfront.
    tr2 = MockVisaTransport(emu)
    backend2 = E5270BBackend("MOCK::STALE_INV", transport_factory=lambda _r, _t: tr2)
    with pytest.raises(ValueError, match="unsupported range code"):
        SweepEngine(backend2).run(plan_1pa, tmp_path / "inv_run", inventory=stale_inv)
    assert not any(
        op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE", "RI", "RV"))
        for op, cmd in tr2.history
    )


def test_narrowed_manual_slots_and_json_inventory_preserve_limits_before_enable(tmp_path):
    """Narrowed slot voltage/power/range/ADC caps survive validation, ASU upgrade, and JSON."""
    from dataclasses import replace

    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.exceptions import (
        InstrumentTimeoutError,
        PlanValidationError,
        SafetyViolationError,
    )
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.instruments.capabilities import ADCType, validate_manual_slots
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport

    base_slot4 = build_slot_capability(4, SMUModuleType.E5287A, has_verified_asu=False)
    narrow_slot4 = replace(
        base_slot4,
        max_voltage_v=10.0,
        max_power_w=0.5,
        supports_hradc=False,
        valid_i_meas_ranges=base_slot4.valid_i_meas_ranges - {17, -17},
    )
    manual_slots = {
        4: narrow_slot4,
        5: build_slot_capability(5, SMUModuleType.E5281B),
    }

    # 1. validate_manual_slots and ASU upgrade retain narrowed limits/exclusions.
    validated = validate_manual_slots(
        manual_slots, family=InstrumentFamily.E5270B, expected_slots=8
    )
    assert validated[4].max_voltage_v == 10.0
    assert validated[4].max_power_w == 0.5
    assert validated[4].supports_hradc is False
    assert 17 not in validated[4].valid_i_meas_ranges
    assert -17 not in validated[4].valid_i_meas_ranges

    validated_asu = validate_manual_slots(
        manual_slots,
        family=InstrumentFamily.E5270B,
        expected_slots=8,
        asu_slots=frozenset({4}),
    )
    assert validated_asu[4].has_verified_asu is True
    assert validated_asu[4].max_voltage_v == 10.0
    assert validated_asu[4].max_power_w == 0.5
    assert 8 in validated_asu[4].valid_i_meas_ranges
    assert 17 not in validated_asu[4].valid_i_meas_ranges
    assert -17 not in validated_asu[4].valid_i_meas_ranges

    # 2. MainframeInventory.to_dict()/from_dict() preserves narrowed ceilings & range exclusions.
    narrow_inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.04",
        raw_idn="Agilent,E5270B,0,B.01.04",
        raw_unt="E5270B,0;0,0;0,0;0,0;E5287A,0;E5281B,0;0,0;0,0;0,0",
        slots=validated,
        verified_via_discovery=False,
    )
    roundtrip_inv = MainframeInventory.from_dict(narrow_inv.to_dict())
    assert roundtrip_inv.slots[4].max_voltage_v == 10.0
    assert roundtrip_inv.slots[4].max_power_w == 0.5
    assert roundtrip_inv.slots[4].supports_hradc is False
    assert 17 not in roundtrip_inv.slots[4].valid_i_meas_ranges
    assert -17 not in roundtrip_inv.slots[4].valid_i_meas_ranges

    live_base = default_lab_e5270b_inventory(verified_via_discovery=True)
    live_slots_narrow = dict(live_base.slots)
    live_slots_narrow[4] = narrow_slot4
    live_narrow_inv = MainframeInventory.from_dict(
        replace(live_base, slots=live_slots_narrow).to_dict()
    )

    def _plan(
        *,
        stop_v: float = 2.0,
        pcomp_w: float | None = None,
        i_rng: int = 0,
        adc: ADCType = ADCType.HSADC,
    ) -> ExperimentPlan:
        return ExperimentPlan(
            name="narrow_limit_test",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(
                    role="Force",
                    slot=4,
                    measure_current=True,
                    current_range_code=i_rng,
                    adc_type=adc,
                ),
                TerminalMapping(role="Return", slot=5, measure_current=False),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force",
                start_v=0.0,
                stop_v=stop_v,
                steps=5,
                current_compliance_a=0.01,
                power_compliance_w=pcomp_w,
            ),
            constant_biases=(
                ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": 50.0, "Return": 5.0},
                max_abs_current_by_role={"Force": 0.1, "Return": 0.1},
                allow_high_voltage_above_42v=True,
            ),
            acquisition=AcquisitionSettings(output_format=21),
        )

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )

    for idx, (bad_plan, expected_exc) in enumerate(
        (
            (_plan(stop_v=15.0), SafetyViolationError),
            (_plan(stop_v=5.0, pcomp_w=1.0), SafetyViolationError),
            (_plan(stop_v=2.0, i_rng=-17), PlanValidationError),
            (_plan(stop_v=2.0, adc=ADCType.HRADC), PlanValidationError),
        )
    ):
        tr = MockVisaTransport(emu)
        orig_q = tr.query

        def _timeout_unt(cmd: str, _orig=orig_q) -> str:
            if cmd.strip().upper().startswith("UNT?"):
                raise InstrumentTimeoutError("Simulated UNT? timeout")
            return _orig(cmd)

        tr.query = _timeout_unt  # type: ignore[method-assign]
        backend = E5270BBackend(f"MOCK::NARROW_FB_{idx}", transport_factory=lambda _r, _t, t=tr: t)
        with pytest.raises(expected_exc):
            SweepEngine(backend).run(
                bad_plan, tmp_path / f"fb_{idx}", manual_slots=manual_slots
            )
        assert not any(
            op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE", "RI", "RV"))
            for op, cmd in tr.history
        )

        # Also rejected under live discovery when constrained via explicit inventory argument.
        tr_live = MockVisaTransport(emu)
        backend_live = E5270BBackend(
            f"MOCK::NARROW_LIVE_{idx}", transport_factory=lambda _r, _t, t=tr_live: t
        )
        with pytest.raises(expected_exc):
            SweepEngine(backend_live).run(
                bad_plan, tmp_path / f"live_{idx}", inventory=live_narrow_inv
            )
        assert not any(
            op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE", "RI", "RV"))
            for op, cmd in tr_live.history
        )

    # Valid within narrowed limits succeeds cleanly.
    ok_compiled = PlanCompiler.compile(_plan(stop_v=5.0, pcomp_w=0.25), roundtrip_inv)
    assert ok_compiled.total_curves == 1


def test_max_icomp_and_opposite_polarity_compliance_honors_narrowed_power_and_ranges():
    from dataclasses import replace

    from pyvar3.instruments.capabilities import (
        opposite_polarity_compliance_allowance_a,
        worst_case_compliance_current_a,
    )

    assert opposite_polarity_compliance_allowance_a(1e-9) == pytest.approx(0.12e-9)
    assert opposite_polarity_compliance_allowance_a(10e-9) == pytest.approx(1.2e-9)
    assert opposite_polarity_compliance_allowance_a(100e-9) == pytest.approx(2.5e-9)
    assert opposite_polarity_compliance_allowance_a(0.01) == pytest.approx(0.00025)
    assert worst_case_compliance_current_a(0.01) == pytest.approx(0.01025)
    assert worst_case_compliance_current_a(5e-9) == pytest.approx(6.2e-9)

    base = build_slot_capability(4, SMUModuleType.E5287A, revision="0")
    assert base.covering_current_range_a(0.01) == pytest.approx(0.01)
    assert base.opposite_polarity_compliance_a(0.01) == pytest.approx(0.01025)
    assert base.opposite_polarity_compliance_a(5e-9) == pytest.approx(6.2e-9)
    assert base.max_icomp_for_voltage(10.0) == pytest.approx(0.1)

    narrow_p = replace(base, max_power_w=0.5)
    assert narrow_p.max_icomp_for_voltage(10.0) == pytest.approx(0.05)

    narrow_i = replace(base, valid_i_source_ranges=frozenset({0, 11, 17, -11, -17}))
    assert narrow_i.max_icomp_for_voltage(0.0) == pytest.approx(0.001)
    assert narrow_i.max_icomp_for_voltage(5.0) == pytest.approx(0.001)
