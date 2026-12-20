"""Tests for stateful FLEX emulator grammar, interlock, AB/DCL, and DUT physics (#10, #12)."""

import time

import pytest

from pyvar3.instruments.capabilities import InstrumentFamily, SweepMode
from pyvar3.instruments.flex_parser import ExpectedSweepSchema, parse_sweep_response
from pyvar3.sim.dut_models import MosfetDUT, ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator


def _check_no_err(emu: FlexInstrumentEmulator) -> list[int]:
    codes = [int(x) for x in emu.handle_query("ERR?").strip().split(",")]
    return [c for c in codes if c != 0]


def test_emulator_rejects_legacy_space_fl_and_multi_cmd_fmt():
    emu = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    emu.handle_write("FL 1 1,2,3")
    assert 102 in _check_no_err(emu)

    emu.handle_write("FL 1,1,2,3")
    assert _check_no_err(emu) == []

    emu.handle_write("CN 1;FMT 21,1")
    assert 103 in _check_no_err(emu)


def test_emulator_enforces_module_ranges_and_interlock():
    emu = FlexInstrumentEmulator(family=InstrumentFamily.E5270B, interlock_closed=False)
    # Slot 1 is E5281B (1 nA min): 10 pA code 9 must fail (error 124).
    emu.handle_write("RI 1,9")
    assert 124 in _check_no_err(emu)

    # Slot 4 is E5287A without ASU: 10 pA (9) succeeds, 1 pA (8) fails.
    emu.handle_write("RI 4,9")
    assert _check_no_err(emu) == []
    emu.handle_write("RI 4,8")
    assert 124 in _check_no_err(emu)

    # High voltage > 42 V with open interlock triggers error 202 and STB bit 8.
    emu.handle_write("CN 1")
    emu.handle_write("DV 1,0,50.0,0.01")
    assert emu.read_stb() & 8
    assert 202 in _check_no_err(emu)


def test_emulator_ab_blocked_by_queued_command_until_device_clear():
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.05,
    )
    emu.handle_write("CM 0")
    emu.handle_write("FMT 21,1")
    emu.handle_write("MM 16,4,5")
    emu.handle_write("CN 4,5")
    emu.handle_write("DV 5,0,0.0,0.01")
    emu.handle_write("WV 4,1,0,0.0,0.5,20,0.01")
    emu.handle_write("XE")
    # Queue *OPC? right behind XE -> per E5260-90010 p. 4-19, AB cannot interrupt now!
    emu.handle_write("*OPC?")
    emu.handle_write("AB")
    assert emu.executing_xe is True
    assert not emu._abort_event.is_set()

    # Device Clear unblocks immediately and restores Table 2-5 initial settings (auto-cal ON!).
    emu.handle_clear()
    assert emu.executing_xe is False
    assert emu.read_stb() & 16
    assert emu.auto_cal_enabled is True
    assert emu.enabled_channels == set()
    assert emu.fmt == 1


def test_emulator_async_ab_leaves_start_voltage_and_returns_partial_data():
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.02,
    )
    emu.handle_write("FMT 21,1")
    emu.handle_write("MM 16,4")
    emu.handle_write("CN 4,5")
    emu.handle_write("DV 5,0,0.0,0.01")
    emu.handle_write("WV 4,1,0,0.2,0.5,25,0.01")
    emu.handle_write("XE")
    step_deadline = time.monotonic() + 2.0
    reached_partial = False
    while time.monotonic() < step_deadline:
        with emu._lock:
            # Step 0 forces 0.200 V; step 1 forces 0.2125 V (ensures >= 1 point captured
            # and verifies AB returns slot 4 back down to start_v=0.200 V).
            if emu.forced_voltages.get(4, 0.0) >= 0.212:
                reached_partial = True
                break
        time.sleep(0.005)
    assert reached_partial
    emu.handle_write("AB")

    deadline = time.monotonic() + 1.0
    while not (emu.read_stb() & 16) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert emu.read_stb() & 16
    # AB returns sweep channel to start_v (0.2 V), NOT 0 V!
    assert emu.forced_voltages[4] == pytest.approx(0.2)

    raw = emu.handle_read()
    schema = ExpectedSweepSchema(
        fmt=21,
        fmt_mode=1,
        measured_channels=(4,),
        measured_types={4: "I"},
        source_channel=4,
        source_type="V",
        sweep_mode=SweepMode.LINEAR_SINGLE,
        steps=25,
    )
    parsed = parse_sweep_response(raw, schema)
    assert parsed.is_complete is False
    assert 0 < len(parsed.points) < 25


def test_emulator_pmos_produces_signed_negative_currents():
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=MosfetDUT(gate_slot=4, drain_slot=1, source_slot=2, bulk_slot=3, polarity="pmos"),
    )
    emu.handle_write("FMT 21,1")
    emu.handle_write("MM 16,1")
    emu.handle_write("CN 1,2,3,4")
    emu.handle_write("DV 1,0,-1.0,0.01")
    emu.handle_write("DV 2,0,0.0,0.01")
    emu.handle_write("DV 3,0,0.0,0.01")
    emu.handle_write("WV 4,1,0,0.0,-1.8,7,0.01")
    emu.handle_write("XE")
    raw = emu.handle_read()
    schema = ExpectedSweepSchema(
        fmt=21,
        fmt_mode=1,
        measured_channels=(1,),
        measured_types={1: "I"},
        source_channel=4,
        source_type="V",
        sweep_mode=SweepMode.LINEAR_SINGLE,
        steps=7,
    )
    parsed = parse_sweep_response(raw, schema)
    assert parsed.is_complete is True
    # PMOS at Vg=-1.8 V, Vd=-1.0 V has negative drain current!
    assert parsed.points[-1].measurements[1].numeric_value < -1e-4


def test_emulator_high_voltage_cl_semantics():
    emu = FlexInstrumentEmulator(family=InstrumentFamily.E5270B, interlock_closed=True)
    emu.handle_write("CN 1")
    emu.handle_write("DV 1,0,60.0,0.01")
    assert emu.handle_query("WZ?").strip() == "1"

    # Specific CL 1 in HV state fails with 204 (E5260-90010 p. 4-43).
    emu.handle_write("CL 1")
    assert 204 in _check_no_err(emu)

    # Bare CL disables all channels safely even in HV state!
    emu.handle_write("CL")
    assert _check_no_err(emu) == []
    assert emu.handle_query("WZ?").strip() == "0"
    assert emu.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"


def test_emulator_enforces_e5270b_limits_and_comma_terminator_for_fmt25():
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    # HRADC manual mode allows 1..127, PLC caps at 100.
    emu.handle_write("AIT 1,1,127")
    assert _check_no_err(emu) == []
    emu.handle_write("AIT 1,1,128")
    assert 120 in _check_no_err(emu)
    emu.handle_write("AIT 1,2,101")
    assert 120 in _check_no_err(emu)

    # WAT 3 is rejected on E5270B.
    emu.handle_write("WAT 3,1.0,0.0")
    assert 120 in _check_no_err(emu)

    # WV > 1,001 steps rejected on E5270B, accepted on B1500.
    emu.handle_write("WV 4,1,0,0.0,1.0,1002,0.01")
    assert 120 in _check_no_err(emu)

    emu_b = FlexInstrumentEmulator(family=InstrumentFamily.B1500)
    emu_b.handle_write("WAT 3,1.0,0.0")
    emu_b.handle_write("WV 1,1,0,0.0,1.0,1002,0.01")
    assert _check_no_err(emu_b) == []

    # FMT 25 emits trailing comma terminator matching NUB? and parses cleanly.
    emu.handle_write("FMT 25,1")
    emu.handle_write("MM 16,4,5")
    emu.handle_write("CN 4,5")
    emu.handle_write("DV 5,0,0.0,0.01")
    emu.handle_write("WV 4,1,0,0.0,0.5,3,0.01")
    emu.handle_write("XE")
    nub = int(emu.handle_query("NUB?").strip())
    raw = emu.handle_read()
    assert raw.endswith(",")
    schema25 = ExpectedSweepSchema(
        fmt=25,
        fmt_mode=1,
        measured_channels=(4, 5),
        measured_types={4: "I", 5: "I"},
        source_channel=4,
        source_type="V",
        sweep_mode=SweepMode.LINEAR_SINGLE,
        steps=3,
    )
    parsed = parse_sweep_response(raw, schema25, expected_nub=nub)
    assert parsed.is_complete is True
    assert len(parsed.points) == 3


def test_emulator_power_compliance_auto_aborts_even_with_wm_disabled():
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=10.0),
    )
    emu.handle_write("FMT 21,1")
    emu.handle_write("MM 16,4,5")
    emu.handle_write("WM 1,1")  # Auto-abort explicitly disabled
    emu.handle_write("CN 4,5")
    emu.handle_write("DV 5,0,0.0,0.1")
    # 20 mA Icomp + 2.0 W Pcomp: hits 20 mA compliance at 0.25 V (< 2 W), must auto-abort anyway!
    emu.handle_write("WV 4,1,0,0.0,1.0,5,0.02,2.0")
    emu.handle_write("XE")

    assert 227 in _check_no_err(emu)
    raw = emu.handle_read()
    schema = ExpectedSweepSchema(
        fmt=21,
        fmt_mode=1,
        measured_channels=(4, 5),
        measured_types={4: "I", 5: "I"},
        source_channel=4,
        source_type="V",
        sweep_mode=SweepMode.LINEAR_SINGLE,
        steps=5,
    )
    parsed = parse_sweep_response(raw, schema)
    assert parsed.is_complete is False
    assert parsed.incomplete_reason == "auto_aborted_sentinel"


def test_emulator_table_4_6_dv_wv_icomp_range_distinction():
    from dataclasses import replace

    from pyvar3.instruments.capabilities import (
        SMUModuleType,
        build_slot_capability,
        default_lab_e5270b_inventory,
    )

    # E5287A at 1 V on 100 V range (code 14) allows up to 100 mA.
    emu = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    emu.handle_write("CN 4")
    emu.handle_write("DV 4,14,1.0,0.05")
    assert _check_no_err(emu) == []
    emu.handle_write("WV 4,1,14,0.0,1.0,3,0.1")
    assert _check_no_err(emu) == []
    emu.handle_write("WV 4,1,14,0.0,1.0,3,0.101")
    assert 123 in _check_no_err(emu)

    # E5280B at 1 V on 100 V range (code 14) caps at 125 mA per Table 4-6.
    inv_hpsmu = default_lab_e5270b_inventory()
    slots = dict(inv_hpsmu.slots)
    slots.pop(3, None)
    slots[4] = build_slot_capability(4, SMUModuleType.E5280B, revision="1")
    inv_hpsmu = replace(inv_hpsmu, slots=slots, raw_unt=inv_hpsmu.format_unt(mode=1))
    emu_hpsmu = FlexInstrumentEmulator(family=InstrumentFamily.E5270B, inventory=inv_hpsmu)
    emu_hpsmu.handle_write("CN 4")
    emu_hpsmu.handle_write("DV 4,14,1.0,0.2")
    assert 123 in _check_no_err(emu_hpsmu)
    emu_hpsmu.handle_write("WV 4,1,14,0.0,1.0,3,0.2")
    assert 123 in _check_no_err(emu_hpsmu)
    emu_hpsmu.handle_write("WV 4,1,14,0.0,1.0,3,0.125")
    assert _check_no_err(emu_hpsmu) == []


def test_review_6371868258_emulator_quantized_held_endpoints():
    """Verify Finding 10b: held post-sweep start/stop voltages match Table 4-6 DAC quantization."""
    import time

    from pyvar3.instruments.capabilities import InstrumentFamily
    from pyvar3.instruments.flex_parser import quantize_dac_voltage_v
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator

    # E5287A on 100 V fixed range (14): 5 mV step -> 0.003 quantizes to 0.005, 0.012 to 0.010.
    start_q = quantize_dac_voltage_v(0.003, source_range_code=14)
    stop_q = quantize_dac_voltage_v(0.012, source_range_code=14)
    assert start_q == pytest.approx(0.005)
    assert stop_q == pytest.approx(0.010)

    for post_mode, expected_held in ((1, start_q), (2, stop_q)):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        emu.handle_write("CN 4,5")
        emu.handle_write("DV 5,0,0.0,0.01")
        emu.handle_write("FMT 21,1")
        emu.handle_write("MM 1,4")
        emu.handle_write(f"WM 1,{post_mode}")
        emu.handle_write("WV 4,1,14,0.003,0.012,3,0.01")
        emu.handle_write("XE")
        assert emu.forced_voltages[4] == pytest.approx(expected_held, abs=1e-12)

    # Auto-abort returns held voltage to quantized start_actual.
    emu_aa = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1.0),
    )
    emu_aa.handle_write("CN 4,5")
    emu_aa.handle_write("DV 5,0,0.0,1.0")
    emu_aa.handle_write("FMT 21,1")
    emu_aa.handle_write("MM 1,4")
    emu_aa.handle_write("WM 2,2")
    emu_aa.handle_write("WV 4,1,14,0.003,5.0,10,0.0001")
    emu_aa.handle_write("XE")
    assert emu_aa.forced_voltages[4] == pytest.approx(start_q, abs=1e-12)

    # User AB abort returns held voltage to quantized start_actual.
    emu_ab = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.05,
    )
    emu_ab.handle_write("CN 4,5")
    emu_ab.handle_write("DV 5,0,0.0,0.01")
    emu_ab.handle_write("FMT 21,1")
    emu_ab.handle_write("MM 1,4")
    emu_ab.handle_write("WM 1,2")
    emu_ab.handle_write("WV 4,1,14,0.003,0.012,20,0.01")
    emu_ab.handle_write("XE")
    time.sleep(0.03)
    emu_ab.handle_write("AB")
    deadline = time.monotonic() + 2.0
    while emu_ab.executing_xe and time.monotonic() < deadline:
        time.sleep(0.005)
    assert emu_ab.forced_voltages[4] == pytest.approx(start_q, abs=1e-12)
