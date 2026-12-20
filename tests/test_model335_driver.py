"""Tests for Lake Shore Model 335 SCPI protocol, single-owner driver & ThermalMonitor (#9)."""

from __future__ import annotations

import threading
import time

import pytest

from pyvar3.exceptions import (
    ProtocolError,
    ResourceBusyError,
    ThermalConfigurationError,
    ThermalFaultError,
)
from pyvar3.instruments import model335_commands as mc
from pyvar3.instruments.model335 import Model335Backend, ThermalMonitor
from pyvar3.sim.model335_emulator import Model335Emulator
from pyvar3.sim.transport import FaultInjectionConfig, MockVisaTransport


def test_model335_scpi_encoders_and_strict_parsers() -> None:
    assert mc.cmd_kelvin_reading("a") == "KRDG? A"
    assert mc.cmd_reading_status("B") == "RDGST? B"
    assert mc.cmd_set_setpoint(1, 77.35) == "SETP 1,77.35"
    assert mc.cmd_set_ramp(1, True, 5.0) == "RAMP 1,1,5.000"
    assert mc.cmd_set_range(2, 0) == "RANGE 2,0"

    with pytest.raises(ValueError):
        mc.cmd_kelvin_reading("C")
    with pytest.raises(ValueError):
        mc.cmd_set_setpoint(3, 300.0)
    with pytest.raises(ValueError):
        mc.cmd_set_setpoint(1, 0.0)
    with pytest.raises(ValueError):
        mc.cmd_set_ramp(1, True, 0.05)

    # Exact RDGST? bit weights: 0 valid; 1, 16, 32, 64, 128 invalid; reserved bits fail closed!
    code, flags, ok = mc.parse_reading_status("000")
    assert (code, flags, ok) == (0, mc.ThermalReadingStatusFlag.NONE, True)

    for bit, expected_flag in (
        (1, mc.ThermalReadingStatusFlag.INVALID_READING),
        (16, mc.ThermalReadingStatusFlag.TEMP_UNDERRANGE),
        (32, mc.ThermalReadingStatusFlag.TEMP_OVERRANGE),
        (64, mc.ThermalReadingStatusFlag.UNITS_ZERO),
        (128, mc.ThermalReadingStatusFlag.UNITS_OVER),
    ):
        c, f, is_ok = mc.parse_reading_status(str(bit))
        assert c == bit
        assert f & expected_flag
        assert is_ok is False

    # Reserved bit 2 must fail closed as invalid!
    c_res, _f_res, ok_res = mc.parse_reading_status("2")
    assert c_res == 2 and ok_res is False

    assert mc.parse_intype("1,0,0,0,1") == (1, False, 0, False, mc.InputUnits.KELVIN)
    assert mc.parse_outmode("1,1,0") == (
        mc.OutputControlMode.CLOSED_LOOP_PID,
        mc.ControlInputChannel.A,
        False,
    )
    assert mc.parse_heater_status("1") == mc.HeaterStatus.OPEN_LOAD
    assert mc.parse_tlimit("350.0") == pytest.approx(350.0)
    assert mc.parse_pid("50.0,20.0,0.0") == (50.0, 20.0, 0.0)

    for bad in ("", "NaN", "inf", "abc"):
        with pytest.raises(ProtocolError):
            mc.parse_float_reading(bad)
    with pytest.raises(ProtocolError):
        mc.parse_outmode("1,1")
    with pytest.raises(ProtocolError):
        mc.parse_intype("1,0,0,0,9")
    with pytest.raises(ProtocolError):
        mc.parse_heater_status("9")


def test_model335_backend_exclusive_lock_unit_and_tlimit_validation(tmp_path) -> None:
    emu = Model335Emulator(initial_temp_k=300.0, tlimit_a_k=320.0)
    b1 = Model335Backend(
        "GPIB0::12::INSTR",
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
        lock_dir=str(tmp_path / "locks"),
    )
    b2 = Model335Backend(
        "gpib0::12::instr",
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
        lock_dir=str(tmp_path / "locks"),
    )
    with b1:
        with pytest.raises(ResourceBusyError):
            b2.connect()

        inv = b1.discover_inventory()
        assert inv.model == "MODEL335"
        assert inv.inputs["A"].units == mc.InputUnits.KELVIN

        # Hardware TLIMIT rejection.
        with pytest.raises(ThermalConfigurationError, match="TLIMIT"):
            b1.validate_control_mapping(
                1, "A", setpoints_k=(300.0, 320.0), min_temp_k=4.0, max_temp_k=350.0
            )
        # Wrong control sensor mapping rejection.
        with pytest.raises(ThermalConfigurationError, match="expected sensor B"):
            b1.validate_control_mapping(
                1, "B", setpoints_k=(300.0,), min_temp_k=4.0, max_temp_k=350.0
            )

        # Celsius units must refuse Kelvin setpoints!
        emu.set_input_units("A", mc.InputUnits.CELSIUS)
        b1.discover_inventory()
        with pytest.raises(ThermalConfigurationError, match="CELSIUS"):
            b1.validate_control_mapping(
                1, "A", setpoints_k=(300.0,), min_temp_k=4.0, max_temp_k=350.0
            )
        with pytest.raises(ThermalConfigurationError, match="CELSIUS"):
            b1.set_setpoint(1, 300.0)

        # HTRST? latches fault on read even though emulator clears indicator on read!
        emu.set_input_units("A", mc.InputUnits.KELVIN)
        emu.set_heater_status(1, mc.HeaterStatus.OPEN_LOAD)
        inv_fault = b1.discover_inventory()
        assert inv_fault.loops[1].heater_status == mc.HeaterStatus.OPEN_LOAD
        snap = b1.poll_once()
        assert snap.heater_status == mc.HeaterStatus.OPEN_LOAD
        with pytest.raises(ThermalFaultError, match="OPEN_LOAD"):
            b1.validate_control_mapping(
                1, "A", setpoints_k=(300.0,), min_temp_k=4.0, max_temp_k=350.0
            )
        b1.clear_latched_heater_fault(1)
        b1.validate_control_mapping(1, "A", setpoints_k=(250.0,), min_temp_k=4.0, max_temp_k=310.0)


def test_thermal_monitor_cache_zero_io_and_comm_recovery_sequence_monotonic() -> None:
    emu = Model335Emulator(initial_temp_k=300.0, time_scale=200.0)
    faults = FaultInjectionConfig()
    tr = MockVisaTransport(emu, faults=faults)
    backend = Model335Backend("sim://model335-mon", transport_factory=lambda _r, _t: tr)
    monitor = ThermalMonitor(backend, monitor_channels=("A", "B"), poll_interval_s=0.03)
    try:
        backend.connect()
        backend.discover_inventory()
        monitor.start()

        s1 = monitor.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=3.0)
        assert s1 is not None and s1.comm_ok is True
        hist_before = len(tr.history)

        # Reading cached snapshot/reading 50 times must perform ZERO VISA I/O!
        for _ in range(50):
            cached = monitor.get_latest_snapshot()
            rd_a = monitor.get_latest_reading("A")
            assert cached is not None and cached.sequence_id == s1.sequence_id
            assert rd_a is not None and rd_a.is_valid
        # Wait: ensure background poller wasn't the source — verify directly under stopped state!
        monitor.stop()
        hist_stopped = len(tr.history)
        for _ in range(50):
            assert monitor.get_latest_snapshot() is not None
            assert monitor.get_latest_reading("B") is not None
        assert len(tr.history) == hist_stopped
        assert hist_before >= 1

        # Restart and verify sequence_id strictly increases across comm errors + recovery!
        monitor.start()
        s_pre = monitor.wait_for_fresh_snapshot(after_sequence_id=s1.sequence_id, timeout_s=3.0)
        assert s_pre is not None
        faults.disconnect_on_cmd_prefix = "KRDG?"
        s_err = monitor.wait_for_fresh_snapshot(after_sequence_id=s_pre.sequence_id, timeout_s=3.0)
        assert s_err is not None and s_err.comm_ok is False
        assert s_err.consecutive_comm_errors >= 1
        assert s_err.sequence_id > s_pre.sequence_id

        faults.disconnect_on_cmd_prefix = None
        s_rec = monitor.wait_for_fresh_snapshot(after_sequence_id=s_err.sequence_id, timeout_s=3.0)
        assert s_rec is not None and s_rec.comm_ok is True
        assert s_rec.sequence_id > s_err.sequence_id

        # Serialized control write from another thread works without interleaving.
        done = threading.Event()
        errs: list[Exception] = []

        def _write_sp() -> None:
            try:
                monitor.set_setpoint(1, 280.0)
            except Exception as exc:
                errs.append(exc)
            finally:
                done.set()

        t = threading.Thread(target=_write_sp)
        t.start()
        assert done.wait(timeout=3.0)
        assert not errs
        time.sleep(0.05)
        assert monitor.get_latest_snapshot() is not None
    finally:
        monitor.close()
