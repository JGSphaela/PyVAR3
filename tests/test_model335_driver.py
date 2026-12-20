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

        # Read-only discover_inventory() must NOT query/clear HTRST? on hardware!
        emu.set_input_units("A", mc.InputUnits.KELVIN)
        emu.set_heater_status(1, mc.HeaterStatus.OPEN_LOAD)
        inv_ro = b1.discover_inventory()
        assert inv_ro.loops[1].heater_status is None
        assert inv_ro.loops[1].to_dict()["heater_status_queried"] is False
        assert emu.loops[1].heater_status == mc.HeaterStatus.OPEN_LOAD

        # query_heater_status=True queries HTRST?, latches fault in software even as emu clears.
        inv_fault = b1.discover_inventory(query_heater_status=True)
        assert inv_fault.loops[1].heater_status == mc.HeaterStatus.OPEN_LOAD
        assert emu.loops[1].heater_status == mc.HeaterStatus.NO_ERROR
        snap = b1.poll_once()
        assert snap.heater_status == mc.HeaterStatus.OPEN_LOAD
        with pytest.raises(ThermalFaultError, match="OPEN_LOAD"):
            b1.validate_control_mapping(
                1, "A", setpoints_k=(300.0,), min_temp_k=4.0, max_temp_k=350.0
            )
        b1.clear_latched_heater_fault(1)
        b1.validate_control_mapping(1, "A", setpoints_k=(250.0,), min_temp_k=4.0, max_temp_k=310.0)

        # ZONE mode must fail closed because zone tables override PID/range/ramp.
        emu.set_outmode(1, mc.OutputControlMode.ZONE, mc.ControlInputChannel.A)
        b1.discover_inventory()
        with pytest.raises(ThermalConfigurationError, match="ZONE"):
            b1.validate_control_mapping(
                1, "A", setpoints_k=(250.0,), min_temp_k=4.0, max_temp_k=310.0
            )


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


def test_model335_asrl_serial_gate_and_framing() -> None:
    import pyvisa

    # Direct ASRL resource fails closed unless opted in.
    b_denied = Model335Backend("ASRL3::INSTR")
    with pytest.raises(ThermalConfigurationError, match="ASRL"):
        b_denied.connect()

    class _FakeSerial:
        def __init__(self, rname: str, iface: object) -> None:
            self.resource_name = rname
            self.interface_type = iface
            self.baud_rate = 9600
            self.data_bits = 8
            self.parity = pyvisa.constants.Parity.none
            self.stop_bits = pyvisa.constants.StopBits.one
            self.flow_control = 1
            self.read_termination = "\n"
            self.write_termination = "\n"
            self.query_delay = 0.0

    # Alias resolving to ASRL still fails closed without opt-in.
    alias_dev = _FakeSerial("ASRL3::INSTR", pyvisa.constants.InterfaceType.asrl)
    with pytest.raises(ThermalConfigurationError, match="ASRL"):
        b_denied._configure_pyvisa_device(alias_dev)

    # Non-GPIB/non-ASRL interface fails closed even with opt-in.
    b_allowed = Model335Backend("ASRL3::INSTR", allow_unvalidated_serial=True)
    tcp_dev = _FakeSerial("TCPIP0::1.2.3.4::inst0::INSTR", pyvisa.constants.InterfaceType.tcpip)
    with pytest.raises(ThermalConfigurationError, match="Unsupported Model 335"):
        b_allowed._configure_pyvisa_device(tcp_dev)

    # Opt-in configures documented Model 335 57600 7O1 CRLF framing + 50 ms delay.
    ser_dev = _FakeSerial("ASRL3::INSTR", pyvisa.constants.InterfaceType.asrl)
    b_allowed._configure_pyvisa_device(ser_dev)
    assert ser_dev.baud_rate == 57600
    assert ser_dev.data_bits == 7
    assert ser_dev.parity == pyvisa.constants.Parity.odd
    assert ser_dev.stop_bits == pyvisa.constants.StopBits.one
    assert ser_dev.flow_control == pyvisa.constants.VI_ASRL_FLOW_NONE
    assert ser_dev.read_termination == "\r\n"
    assert ser_dev.write_termination == "\r\n"
    assert ser_dev.query_delay == pytest.approx(0.05)


def test_model335_run_lease_and_single_monitor_enforcement() -> None:
    emu = Model335Emulator(initial_temp_k=300.0, time_scale=200.0)
    backend = Model335Backend(
        "sim://model335-lease", transport_factory=lambda _r, _t: MockVisaTransport(emu)
    )
    mon1 = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.03)
    mon2 = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.03)
    other_errs: list[Exception] = []
    with backend:
        with backend._acquire_run_lease():
            def _intrude() -> None:
                try:
                    backend.set_setpoint(1, 250.0)
                except Exception as exc:
                    other_errs.append(exc)

            t = threading.Thread(target=_intrude)
            t.start()
            t.join(timeout=2.0)
            assert len(other_errs) == 1
            assert isinstance(other_errs[0], ResourceBusyError)

            mon1.start()
            try:
                assert mon1.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0) is not None
                with pytest.raises(ResourceBusyError):
                    mon2.start()
            finally:
                mon1.stop()


def test_thermal_monitor_expires_queued_writes_and_tracks_in_flight() -> None:
    emu = Model335Emulator(initial_temp_k=300.0, time_scale=200.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend("sim://model335-timeout", transport_factory=lambda _r, _t: tr)
    monitor = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.02)

    poll_entered = threading.Event()
    release_poll = threading.Event()
    orig_poll = backend.poll_once
    block_next_poll = {"flag": False}

    def _blocked_poll(*args, **kwargs):
        if block_next_poll["flag"]:
            block_next_poll["flag"] = False
            poll_entered.set()
            release_poll.wait(timeout=3.0)
        return orig_poll(*args, **kwargs)

    backend.poll_once = _blocked_poll  # type: ignore[method-assign]
    try:
        backend.connect()
        backend.discover_inventory(query_heater_status=True)
        monitor.start()
        assert monitor.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0) is not None

        # 1. Queued SETP that has NOT started must cancel on timeout and never run on drain/stop.
        block_next_poll["flag"] = True
        assert poll_entered.wait(timeout=2.0)
        with pytest.raises(ThermalFaultError, match="cancelled before execution"):
            monitor.set_setpoint(1, 200.0, timeout_s=0.08)
        assert monitor.has_indeterminate_writes is False
        release_poll.set()
        monitor.stop(timeout_s=2.0)
        assert emu.loops[1].setpoint == pytest.approx(300.0)
        assert not any("SETP 1,200" in cmd for op, cmd in tr.history if op == "WRITE")

        # 2. Write already IN FLIGHT at timeout is flagged indeterminate.
        write_entered = threading.Event()
        release_write = threading.Event()
        orig_set_sp = backend.set_setpoint

        def _slow_set_sp(loop: int, temp_k: float) -> None:
            write_entered.set()
            release_write.wait(timeout=3.0)
            orig_set_sp(loop, temp_k)

        backend.set_setpoint = _slow_set_sp  # type: ignore[method-assign]
        monitor.start()
        with pytest.raises(ThermalFaultError, match="indeterminate") as exc_info:
            monitor.set_setpoint(1, 250.0, timeout_s=0.08)
        assert getattr(exc_info.value, "write_indeterminate", False) is True
        assert monitor.has_indeterminate_writes is True
        assert write_entered.is_set()
        release_write.set()
    finally:
        release_poll.set()
        monitor.close()
