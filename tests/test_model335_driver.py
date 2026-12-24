"""Tests for Lake Shore Model 335 SCPI protocol, single-owner driver & ThermalMonitor (#9)."""

from __future__ import annotations

import math
import threading
import time

import pytest

from pyvar3.exceptions import (
    DeviceNotConnectedError,
    MeasurementAbortedError,
    ProtocolError,
    ResourceBusyError,
    ThermalConfigurationError,
    ThermalFaultError,
)
from pyvar3.instruments import model335_commands as mc
from pyvar3.instruments.model335 import Model335Backend, ThermalMonitor, ThermalSnapshot
from pyvar3.instruments.safety import CancellationToken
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

    # Opt-in configures documented Model 335 57600 7O1 CRLF framing; pacing is post-transaction.
    ser_dev = _FakeSerial("ASRL3::INSTR", pyvisa.constants.InterfaceType.asrl)
    b_allowed._configure_pyvisa_device(ser_dev)
    assert ser_dev.baud_rate == 57600
    assert ser_dev.data_bits == 7
    assert ser_dev.parity == pyvisa.constants.Parity.odd
    assert ser_dev.stop_bits == pyvisa.constants.StopBits.one
    assert ser_dev.flow_control == pyvisa.constants.VI_ASRL_FLOW_NONE
    assert ser_dev.read_termination == "\r\n"
    assert ser_dev.write_termination == "\r\n"
    assert ser_dev.query_delay == pytest.approx(0.0)

    # Non-bool allow_unvalidated_serial must be rejected before opening resources.
    with pytest.raises(ValueError, match="bool"):
        Model335Backend("ASRL3::INSTR", allow_unvalidated_serial="false")  # type: ignore[arg-type]

    # Post-transaction 50 ms pacing applies after completed writes and query responses.
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    tx_starts: list[float] = []
    orig_write = tr.write
    orig_query = tr.query

    def _timed_write(cmd: str) -> None:
        tx_starts.append(time.monotonic())
        orig_write(cmd)

    def _timed_query(cmd: str) -> str:
        tx_starts.append(time.monotonic())
        return orig_query(cmd)

    tr.write = _timed_write  # type: ignore[method-assign]
    tr.query = _timed_query  # type: ignore[method-assign]
    b_paced = Model335Backend(
        "ASRL3::INSTR",
        allow_unvalidated_serial=True,
        transport_factory=lambda _r, _t: tr,
    )
    with b_paced:
        b_paced._write("RANGE 1,0")
        b_paced._query("RANGE? 1")
        b_paced._query("HTR? 1")
    assert len(tx_starts) == 3
    assert tx_starts[1] - tx_starts[0] >= 0.045
    assert tx_starts[2] - tx_starts[1] >= 0.045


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
        prev_snap = monitor.get_latest_snapshot()
        prev_seq = prev_snap.sequence_id if prev_snap is not None else 0
        monitor.start()
        assert (
            monitor.wait_for_fresh_snapshot(after_sequence_id=prev_seq, timeout_s=2.0) is not None
        )
        with pytest.raises(ThermalFaultError, match="indeterminate") as exc_info:
            monitor.set_setpoint(1, 250.0, timeout_s=0.5)
        assert getattr(exc_info.value, "write_indeterminate", False) is True
        assert monitor.has_indeterminate_writes is True
        assert write_entered.is_set()
        release_write.set()
    finally:
        release_poll.set()
        monitor.close()


def test_model335_write_readback_alarm_output_mode_and_poller_retention() -> None:
    # 1. ALARMST? parsers and distinct tracking from RDGST? validity.
    assert mc.parse_alarm_status("0,0") == (False, False)
    assert mc.parse_alarm_status("1,0") == (True, False)
    with pytest.raises(ProtocolError):
        mc.parse_alarm_status("1")
    with pytest.raises(ProtocolError):
        mc.parse_alarm_status("2,0")
    assert mc.parse_heater_setup("0,1,1,0.000,1") == (
        mc.HeaterOutputType.CURRENT,
        1,
        1,
        0.0,
        1,
    )
    with pytest.raises(ProtocolError):
        mc.parse_heater_setup("0,1,1")

    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend("sim://m335-adv", transport_factory=lambda _r, _t: tr)
    with backend:
        emu.set_alarm_status("A", high=True, low=False)
        inv = backend.discover_inventory()
        assert inv.inputs["A"].alarm_high is True
        assert inv.inputs["A"].alarm_active is True
        snap = backend.poll_once(monitor_channels=("A",))
        assert snap.readings["A"].is_valid is True
        assert snap.readings["A"].alarm_high is True
        assert snap.readings["A"].alarm_active is True
        with pytest.raises(ThermalFaultError, match="alarm"):
            backend.validate_control_mapping(1, "A", setpoints_k=(300.0,))
        emu.set_alarm_status("A", high=False, low=False)
        backend.discover_inventory()

        # 2. Ignored SETP/RAMP/RANGE writes fail closed via readback verification.
        orig_write = tr.write
        ignore_prefix = {"val": "SETP "}

        def _drop_write(cmd: str) -> None:
            if cmd.strip().startswith(ignore_prefix["val"]):
                return
            orig_write(cmd)

        tr.write = _drop_write  # type: ignore[method-assign]
        with pytest.raises(ThermalFaultError, match="setpoint write was not confirmed"):
            backend.set_setpoint(1, 250.0)
        ignore_prefix["val"] = "RAMP "
        with pytest.raises(ThermalFaultError, match="ramp write was not confirmed"):
            backend.configure_ramp(1, True, 5.0)
        ignore_prefix["val"] = "RANGE "
        with pytest.raises(ThermalFaultError, match="heater range write was not confirmed"):
            backend.set_heater_range(1, 1)
        tr.write = orig_write  # type: ignore[method-assign]

        # 3. Output mode & HTRSET? validation for restore_safe_setpoint and disable_heater.
        emu.set_outmode(1, mc.OutputControlMode.OPEN_LOOP, mc.ControlInputChannel.A)
        backend.discover_inventory()
        with pytest.raises(ThermalConfigurationError, match="OPEN_LOOP"):
            backend.validate_control_mapping(1, "A", safe_standby_setpoint_k=290.0)
        rep_ol = backend.apply_abort_policy(
            "restore_safe_setpoint", 1, safe_standby_setpoint_k=290.0
        )
        assert rep_ol.confirmed is False
        assert "OPEN_LOOP" in rep_ol.errors[0]

        emu.set_outmode(2, mc.OutputControlMode.MONITOR_OUT, mc.ControlInputChannel.A)
        emu.set_heater_type(2, mc.HeaterOutputType.VOLTAGE)
        backend.discover_inventory()
        with pytest.raises(ThermalConfigurationError, match="MONITOR_OUT"):
            backend.validate_control_mapping(
                2, "A", require_closed_loop=False, require_heater_output=True
            )
        rep_mon = backend.apply_abort_policy("disable_heater", 2)
        assert rep_mon.confirmed is False
        assert "MONITOR_OUT" in rep_mon.errors[0]

        # disable_heater confirms RANGE? == 0 AND HTR? == 0.0%.
        emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.A)
        emu.loops[1].heater_range = 2
        orig_query = tr.query
        force_htr_nonzero = {"flag": True}

        def _fake_htr(cmd: str) -> str:
            if force_htr_nonzero["flag"] and cmd.strip() == "HTR? 1":
                return "012.5\r\n"
            return orig_query(cmd)

        tr.query = _fake_htr  # type: ignore[method-assign]
        rep_htr = backend.apply_abort_policy("disable_heater", 1)
        assert rep_htr.confirmed is False
        assert any("HTR?" in e for e in rep_htr.errors)
        force_htr_nonzero["flag"] = False
        rep_ok = backend.apply_abort_policy("disable_heater", 1)
        assert rep_ok.confirmed is True
        tr.query = orig_query  # type: ignore[method-assign]

    # 4. Timed-out stop() retains thread handle and refuses restart until worker exits.
    emu2 = Model335Emulator(initial_temp_k=300.0)
    b2 = Model335Backend(
        "sim://m335-retain",
        transport_factory=lambda _r, _t: MockVisaTransport(emu2),
    )
    mon = ThermalMonitor(b2, monitor_channels=("A",), poll_interval_s=0.02)
    entered = threading.Event()
    release = threading.Event()
    orig_poll2 = b2.poll_once

    def _stuck_poll(*args, **kwargs):
        entered.set()
        release.wait(timeout=3.0)
        return orig_poll2(*args, **kwargs)

    b2.poll_once = _stuck_poll  # type: ignore[method-assign]
    with b2:
        mon.start()
        assert entered.wait(timeout=2.0)
        old_thread = mon._thread
        mon.stop(timeout_s=0.05)
        assert old_thread is not None and old_thread.is_alive()
        assert mon._thread is old_thread
        with pytest.raises(ResourceBusyError, match="still exiting"):
            mon.start()
        release.set()
        old_thread.join(timeout=2.0)
        assert not old_thread.is_alive()
        mon.start()
        mon.stop(timeout_s=2.0)


def test_rereview_ramp_zero_readback_and_live_standby_validation() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend("sim://m335-rereview1", transport_factory=lambda _r, _t: tr)
    with backend:
        backend.discover_inventory()
        backend.validate_control_mapping(
            1,
            "A",
            setpoints_k=(250.0, 300.0),
            safe_standby_setpoint_k=280.0,
            min_temp_k=2.0,
            max_temp_k=400.0,
        )
        orig_query = tr.query
        ramp_override: dict[str, str | None] = {"val": "1,0\r\n"}

        def _fake_ramp_query(cmd: str) -> str:
            if cmd.strip() == "RAMP? 1" and ramp_override["val"] is not None:
                return ramp_override["val"]
            return orig_query(cmd)

        tr.query = _fake_ramp_query  # type: ignore[method-assign]
        with pytest.raises(ThermalFaultError, match="ramp write was not confirmed"):
            backend.configure_ramp(1, True, 0.1)
        ramp_override["val"] = "1,0.2\r\n"
        with pytest.raises(ThermalFaultError, match="ramp write was not confirmed"):
            backend.configure_ramp(1, True, 0.1)
        ramp_override["val"] = None
        backend.configure_ramp(1, True, 0.1)
        tr.query = orig_query  # type: ignore[method-assign]

        # Live remapped control input, non-Kelvin units, and lowered TLIMIT block standby SETP.
        tr.history.clear()
        emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.B)
        rep_remap = backend.apply_abort_policy(
            "restore_safe_setpoint", 1, safe_standby_setpoint_k=280.0
        )
        assert rep_remap.confirmed is False
        assert rep_remap.action_taken == "rejected_remapped_control_input"
        assert not any(c.startswith("SETP ") for op, c in tr.history if op == "WRITE")

        emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.A)
        unit_mode = {"intype": None, "tlimit": None}

        def _fake_live_meta(cmd: str) -> str:
            c = cmd.strip()
            if c == "INTYPE? A" and unit_mode["intype"] is not None:
                return unit_mode["intype"]
            if c == "TLIMIT? A" and unit_mode["tlimit"] is not None:
                return unit_mode["tlimit"]
            return orig_query(cmd)

        tr.query = _fake_live_meta  # type: ignore[method-assign]
        unit_mode["intype"] = "1,0,0,0,2\r\n"  # Celsius
        rep_units = backend.apply_abort_policy(
            "restore_safe_setpoint", 1, safe_standby_setpoint_k=280.0
        )
        assert rep_units.confirmed is False
        assert rep_units.action_taken == "rejected_input_units"
        assert not any(c.startswith("SETP ") for op, c in tr.history if op == "WRITE")

        unit_mode["intype"] = None
        unit_mode["tlimit"] = "250.0\r\n"
        rep_lim = backend.apply_abort_policy(
            "restore_safe_setpoint", 1, safe_standby_setpoint_k=280.0
        )
        assert rep_lim.confirmed is False
        assert rep_lim.action_taken == "rejected_temperature_limit"
        assert not any(c.startswith("SETP ") for op, c in tr.history if op == "WRITE")
        tr.query = orig_query  # type: ignore[method-assign]


def test_rereview_disable_heater_lost_readback_and_queued_cancel() -> None:
    from pyvar3.exceptions import MeasurementAbortedError

    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend("sim://m335-rereview2", transport_factory=lambda _r, _t: tr)
    with backend:
        backend.discover_inventory()
        # Unpreflighted loop must NOT send blind RANGE 0 if OUTMODE? fails.
        orig_query = tr.query

        def _fail_outmode(cmd: str) -> str:
            if cmd.strip().startswith("OUTMODE? "):
                raise TimeoutError("lost OUTMODE readback")
            return orig_query(cmd)

        tr.query = _fail_outmode  # type: ignore[method-assign]
        rep_unverified = backend.apply_abort_policy("disable_heater", 1)
        assert rep_unverified.confirmed is False
        assert rep_unverified.action_taken == "failed"
        assert not any(c.startswith("RANGE ") for op, c in tr.history if op == "WRITE")
        tr.query = orig_query  # type: ignore[method-assign]

        # Preflighted loop 1 attempts best-effort RANGE 1,0 when OUTMODE? times out.
        backend.validate_control_mapping(
            1, "A", require_closed_loop=True, require_heater_output=True
        )
        emu.loops[1].heater_range = 2
        tr.history.clear()
        tr.query = _fail_outmode  # type: ignore[method-assign]
        rep_best_effort = backend.apply_abort_policy("disable_heater", 1)
        assert rep_best_effort.confirmed is False
        assert rep_best_effort.action_taken == "attempted_disable_heater_range_0_unconfirmed"
        assert any(c.strip() == "RANGE 1,0" for op, c in tr.history if op == "WRITE")
        assert emu.loops[1].heater_range == 0
        assert any("Pre-disable validation readback failed" in e for e in rep_best_effort.errors)
        tr.query = orig_query  # type: ignore[method-assign]

        # Known MONITOR_OUT remains explicitly rejected with no RANGE write.
        tr.history.clear()
        emu.set_outmode(2, mc.OutputControlMode.MONITOR_OUT, mc.ControlInputChannel.A)
        rep_mon = backend.apply_abort_policy("disable_heater", 2)
        assert rep_mon.confirmed is False
        assert rep_mon.action_taken == "rejected_output_mode"
        assert not any(c.startswith("RANGE ") for op, c in tr.history if op == "WRITE")

        # Queued energizing RANGE write is aborted at execution time when cancelled during poll.
        tr.history.clear()
        emu.loops[1].heater_range = 0
        mon = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.05)
        entered = threading.Event()
        release = threading.Event()
        orig_poll = backend.poll_once
        poll_count = {"n": 0}

        def _block_first_poll(*args, **kwargs):
            poll_count["n"] += 1
            if poll_count["n"] == 1:
                entered.set()
                release.wait(timeout=3.0)
            return orig_poll(*args, **kwargs)

        backend.poll_once = _block_first_poll  # type: ignore[method-assign]
        cancelled = {"flag": False}

        def _guard() -> None:
            if cancelled["flag"]:
                raise MeasurementAbortedError("cancelled while queued", mode="ACTIVE_ABORT")

        exc_holder: list[BaseException] = []

        def _submit_range() -> None:
            try:
                mon.set_heater_range(1, 2, timeout_s=3.0, pre_exec_check=_guard)
            except BaseException as exc:
                exc_holder.append(exc)

        mon.start()
        try:
            assert entered.wait(timeout=2.0)
            th = threading.Thread(target=_submit_range, daemon=True)
            th.start()
            deadline = time.monotonic() + 2.0
            while mon._cmd_queue.empty() and time.monotonic() < deadline:
                time.sleep(0.005)
            cancelled["flag"] = True
            release.set()
            th.join(timeout=3.0)
        finally:
            release.set()
            mon.stop(timeout_s=2.0)
            backend.poll_once = orig_poll  # type: ignore[method-assign]
        assert len(exc_holder) == 1
        assert isinstance(exc_holder[0], MeasurementAbortedError)
        assert not any(c.startswith("RANGE ") for op, c in tr.history if op == "WRITE")
        assert emu.loops[1].heater_range == 0


def test_rereview_conservative_timestamp_and_atomic_start(monkeypatch) -> None:
    import pyvar3.instruments.model335 as m335_mod

    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend("sim://m335-rereview3", transport_factory=lambda _r, _t: tr)
    fake_clock = {"t": 100.0}
    orig_monotonic = m335_mod.time.monotonic
    monkeypatch.setattr(m335_mod.time, "monotonic", lambda: fake_clock["t"])
    orig_query = tr.query

    def _slow_status_query(cmd: str) -> str:
        c = cmd.strip()
        if c == "KRDG? A":
            fake_clock["t"] += 0.25
        elif c in ("RDGST? A", "ALARMST? A"):
            fake_clock["t"] += 10.0
        return orig_query(cmd)

    tr.query = _slow_status_query  # type: ignore[method-assign]
    with backend:
        snap = backend.poll_once(monitor_channels=("A",), control_loop=1)
    assert snap.readings["A"].monotonic_s == pytest.approx(100.0)
    assert snap.captured_monotonic_s >= 120.25
    monkeypatch.setattr(m335_mod.time, "monotonic", orig_monotonic)
    tr.query = orig_query  # type: ignore[method-assign]

    # Barrier-synchronized concurrent start() must launch exactly one poller thread.
    b2 = Model335Backend(
        "sim://m335-atomic-start",
        transport_factory=lambda _r, _t: MockVisaTransport(Model335Emulator(initial_temp_k=300.0)),
    )
    mon = ThermalMonitor(b2, monitor_channels=("A",), poll_interval_s=0.05)
    active_polls = {"cur": 0, "max": 0}
    lock = threading.Lock()
    threads_seen: set[int] = set()
    orig_poll2 = b2.poll_once

    def _track_poll(*args, **kwargs):
        tid = threading.get_ident()
        with lock:
            threads_seen.add(tid)
            active_polls["cur"] += 1
            active_polls["max"] = max(active_polls["max"], active_polls["cur"])
        try:
            time.sleep(0.01)
            return orig_poll2(*args, **kwargs)
        finally:
            with lock:
                active_polls["cur"] -= 1

    b2.poll_once = _track_poll  # type: ignore[method-assign]
    barrier = threading.Barrier(2)
    start_errors: list[BaseException] = []

    def _caller() -> None:
        try:
            barrier.wait(timeout=2.0)
            mon.start()
        except BaseException as exc:
            start_errors.append(exc)

    with b2:
        t1 = threading.Thread(target=_caller, daemon=True)
        t2 = threading.Thread(target=_caller, daemon=True)
        t1.start()
        t2.start()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        assert mon.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0) is not None
        assert mon.is_running is True
        mon.stop(timeout_s=2.0)
    assert not start_errors
    assert len(threads_seen) == 1
    assert active_polls["max"] == 1
    assert b2._active_monitor is None


def test_rereview_set_setpoint_live_revalidation() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend("sim://m335-live-setp", transport_factory=lambda _r, _t: tr)
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=4.0, max_temp_k=350.0
        )
        tr.history.clear()

        # 1. Front-panel remap A -> B without rediscovery.
        emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.B)
        with pytest.raises(ThermalConfigurationError, match="changed to B"):
            backend.set_setpoint(1, 290.0)
        assert not any(c.startswith("SETP ") for op, c in tr.history if op == "WRITE")

        # 2. Front-panel units switch KELVIN -> CELSIUS without rediscovery.
        emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.A)
        emu.set_input_units("A", mc.InputUnits.CELSIUS)
        with pytest.raises(ThermalConfigurationError, match="CELSIUS"):
            backend.set_setpoint(1, 290.0)
        assert not any(c.startswith("SETP ") for op, c in tr.history if op == "WRITE")

        # 3. Front-panel output mode switch CLOSED_LOOP_PID -> OPEN_LOOP without rediscovery.
        emu.set_input_units("A", mc.InputUnits.KELVIN)
        emu.set_outmode(1, mc.OutputControlMode.OPEN_LOOP, mc.ControlInputChannel.A)
        with pytest.raises(ThermalConfigurationError, match="OPEN_LOOP"):
            backend.set_setpoint(1, 290.0)
        assert not any(c.startswith("SETP ") for op, c in tr.history if op == "WRITE")

        # 4. Front-panel TLIMIT lowered below target without rediscovery.
        emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.A)
        emu.inputs["A"].tlimit_k = 280.0
        with pytest.raises(ThermalConfigurationError, match="TLIMIT"):
            backend.set_setpoint(1, 290.0)
        assert not any(c.startswith("SETP ") for op, c in tr.history if op == "WRITE")

        # Valid target below lowered TLIMIT succeeds and writes SETP.
        backend.set_setpoint(1, 270.0, expected_channel="A")
        assert emu.loops[1].setpoint == pytest.approx(270.0)


def test_rereview_concurrent_start_stop_race() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    backend = Model335Backend(
        "sim://m335-start-stop-race",
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    mon = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.02)
    orig_claim = backend._claim_monitor

    with backend:
        for _ in range(10):
            claim_entered = threading.Event()
            release_claim = threading.Event()
            stop_started = threading.Event()
            errors: list[BaseException] = []

            def _blocking_claim(m, tok, _e=claim_entered, _r=release_claim):
                res = orig_claim(m, tok)
                _e.set()
                _r.wait(timeout=2.0)
                return res

            backend._claim_monitor = _blocking_claim  # type: ignore[method-assign]

            def _do_start() -> None:
                try:
                    mon.start()
                except BaseException as exc:
                    errors.append(exc)

            def _do_stop(_ss=stop_started) -> None:
                try:
                    _ss.set()
                    mon.stop(timeout_s=2.0)
                except BaseException as exc:
                    errors.append(exc)

            t_start = threading.Thread(target=_do_start, daemon=True)
            t_start.start()
            assert claim_entered.wait(timeout=2.0)
            t_stop = threading.Thread(target=_do_stop, daemon=True)
            t_stop.start()
            assert stop_started.wait(timeout=2.0)
            time.sleep(0.02)
            release_claim.set()
            t_start.join(timeout=3.0)
            t_stop.join(timeout=3.0)
            backend._claim_monitor = orig_claim  # type: ignore[method-assign]

            assert not errors, f"Unexpected start/stop errors: {errors}"
            assert not t_start.is_alive()
            assert not t_stop.is_alive()
            assert mon.is_running is False
            assert backend._active_monitor is None
            assert not [
                th for th in threading.enumerate() if th.name == "pyvar3-model335-poller"
            ]


def test_rereview_cancel_during_setp_validation_and_asrl_pacing_blocks_write() -> None:
    # (a) Cancellation arriving during live INTYPE? validation blocks SETP dispatch.
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend("sim://m335-cancel-val", transport_factory=lambda _r, _t: tr)
    cancelled = threading.Event()
    orig_query = tr.query

    def _cancel_on_intype(cmd: str) -> str:
        resp = orig_query(cmd)
        if cmd.strip() == "INTYPE? A":
            cancelled.set()
        return resp

    def _guard() -> None:
        if cancelled.is_set():
            raise ThermalFaultError("cancelled before write")

    tr.query = _cancel_on_intype  # type: ignore[method-assign]
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=4.0, max_temp_k=350.0
        )
        tr.history.clear()
        with pytest.raises(ThermalFaultError, match="cancelled before write"):
            backend.set_setpoint(1, 290.0, expected_channel="A", pre_write_check=_guard)
        assert not any(c.startswith("SETP ") for op, c in tr.history if op == "WRITE")
        assert emu.loops[1].setpoint == pytest.approx(300.0)

    # (b) Cancellation arriving during ASRL 50 ms post-transaction sleep blocks RANGE write.
    emu_s = Model335Emulator(initial_temp_k=300.0)
    tr_s = MockVisaTransport(emu_s)
    backend_s = Model335Backend(
        "ASRL3::INSTR",
        allow_unvalidated_serial=True,
        transport_factory=lambda _r, _t: tr_s,
    )
    cancel_s = threading.Event()

    def _guard_s() -> None:
        if cancel_s.is_set():
            raise ThermalFaultError("cancelled during ASRL pacing")

    with backend_s:
        backend_s._serial_min_gap_s = 0.25
        backend_s.discover_inventory(query_heater_status=True)
        tr_s.history.clear()
        assert backend_s._query("*IDN?")
        prev_next_tx = backend_s._next_serial_tx_monotonic
        init_rng = emu_s.loops[1].heater_range
        orig_sleep = time.sleep
        pacing_entered = threading.Event()

        def _sleep_and_cancel(sec: float) -> None:
            pacing_entered.set()
            cancel_s.set()
            orig_sleep(min(sec, 0.01))

        err_holder: list[BaseException] = []

        def _run_range() -> None:
            try:
                backend_s.set_heater_range(1, 2, pre_write_check=_guard_s)
            except BaseException as exc:
                err_holder.append(exc)

        time_sleep_saved = time.sleep
        time.sleep = _sleep_and_cancel  # type: ignore[assignment]
        try:
            th = threading.Thread(target=_run_range, daemon=True)
            th.start()
            assert pacing_entered.wait(timeout=2.0)
            th.join(timeout=2.0)
        finally:
            time.sleep = time_sleep_saved  # type: ignore[assignment]
        assert len(err_holder) == 1
        assert isinstance(err_holder[0], ThermalFaultError)
        assert "ASRL pacing" in str(err_holder[0])
        assert not any(c.startswith("RANGE ") for op, c in tr_s.history if op == "WRITE")
        assert emu_s.loops[1].heater_range == init_rng
        assert backend_s._next_serial_tx_monotonic == prev_next_tx


@pytest.mark.parametrize(
    "bad_mode",
    (mc.OutputControlMode.MONITOR_OUT, mc.OutputControlMode.WARMUP_SUPPLY),
)
def test_rereview_disable_heater_preserves_known_unsupported_mode_when_htrset_fails(
    bad_mode: mc.OutputControlMode,
) -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend("sim://m335-bad-mode-htrset", transport_factory=lambda _r, _t: tr)
    orig_query = tr.query
    fail_htrset = {"active": False}

    def _query_hook(cmd: str) -> str:
        if fail_htrset["active"] and cmd.strip() == "HTRSET? 1":
            raise TimeoutError("HTRSET? timed out")
        return orig_query(cmd)

    tr.query = _query_hook  # type: ignore[method-assign]
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=4.0, max_temp_k=350.0
        )
        assert 1 in backend._verified_heater_loops
        emu.set_outmode(1, bad_mode, mc.ControlInputChannel.A)
        fail_htrset["active"] = True
        tr.history.clear()
        rep = backend.apply_abort_policy("disable_heater", 1)
        assert rep.confirmed is False
        assert rep.action_taken == "rejected_output_mode"
        assert 1 not in backend._verified_heater_loops
        assert not any(c.startswith("RANGE ") for op, c in tr.history if op == "WRITE")


def test_rereview_disable_heater_preserves_voltage_output_type_when_outmode_fails() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend("sim://m335-volt-outmode-fail", transport_factory=lambda _r, _t: tr)
    orig_query = tr.query
    fail_outmode = {"active": False}

    def _query_hook(cmd: str) -> str:
        if fail_outmode["active"] and cmd.strip() == "OUTMODE? 1":
            raise TimeoutError("OUTMODE? timed out")
        if fail_outmode["active"] and cmd.strip() == "HTRSET? 1":
            return "1,1,1,0.0,1"  # output type 1 = VOLTAGE
        return orig_query(cmd)

    tr.query = _query_hook  # type: ignore[method-assign]
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=4.0, max_temp_k=350.0
        )
        assert 1 in backend._verified_heater_loops
        fail_outmode["active"] = True
        tr.history.clear()
        rep = backend.apply_abort_policy("disable_heater", 1)
        assert rep.confirmed is False
        assert rep.action_taken == "rejected_output_type"
        assert 1 not in backend._verified_heater_loops
        assert not any(c.startswith("RANGE ") for op, c in tr.history if op == "WRITE")


def test_rereview_poller_generation_binds_queued_commands() -> None:
    from pyvar3.instruments.model335 import _QueuedThermalCommand

    emu = Model335Emulator(initial_temp_k=300.0)
    backend = Model335Backend(
        "sim://m335-gen-queue",
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    mon = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.02)

    with backend:
        mon.start()
        gen1_tok = mon._active_token
        gen1_q = mon._cmd_queue
        assert gen1_tok is not None
        assert mon.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0) is not None

        # Deterministically hold the gen-1 poller inside poll_once so it cannot drain
        # gen1_q before stop() acquires _lifecycle_lock and sets stop_ev.
        orig_poll = backend.poll_once
        gate_poll = {"on": False}
        poll_held = threading.Event()
        release_poll = threading.Event()

        def _gated_poll(*args, **kwargs):
            if gate_poll["on"] and not release_poll.is_set():
                poll_held.set()
                release_poll.wait(timeout=5.0)
            return orig_poll(*args, **kwargs)

        backend.poll_once = _gated_poll  # type: ignore[method-assign]
        try:
            gate_poll["on"] = True
            assert poll_held.wait(timeout=2.0)

            # Hold a caller inside gen1_q.put while stop() attempts to stop gen1:
            # stop() cannot complete admission/clear before enqueue finishes atomically.
            orig_put = gen1_q.put
            put_entered = threading.Event()
            release_put = threading.Event()
            stop_finished = threading.Event()
            gen1_cmd_ran = {"count": 0}
            caller_err: list[BaseException] = []

            def _paused_put(item, *args, **kwargs):
                put_entered.set()
                assert release_put.wait(timeout=3.0)
                return orig_put(item, *args, **kwargs)

            gen1_q.put = _paused_put  # type: ignore[method-assign]

            def _submit_gen1() -> None:
                try:
                    mon._run_command(
                        "GEN1_CMD",
                        lambda: gen1_cmd_ran.__setitem__("count", gen1_cmd_ran["count"] + 1),
                        timeout_s=2.0,
                    )
                except BaseException as exc:
                    caller_err.append(exc)

            def _do_stop() -> None:
                mon.stop(timeout_s=3.0)
                stop_finished.set()

            t_caller = threading.Thread(target=_submit_gen1, daemon=True)
            t_caller.start()
            assert put_entered.wait(timeout=2.0)
            t_stop = threading.Thread(target=_do_stop, daemon=True)
            t_stop.start()
            # stop() must remain serialized behind the in-progress atomic enqueue.
            assert not stop_finished.wait(timeout=0.08)
            release_put.set()
            # Wait until stop() has acquired _lifecycle_lock and marked gen-1 stopping
            # before releasing the held poller thread.
            deadline = time.monotonic() + 2.0
            while not mon.is_stopping and time.monotonic() < deadline:
                time.sleep(0.002)
            assert mon.is_stopping is True
            release_poll.set()
            t_stop.join(timeout=3.0)
            t_caller.join(timeout=3.0)
            assert stop_finished.is_set()
            assert mon.is_running is False
            assert gen1_cmd_ran["count"] == 0
            assert len(caller_err) == 1 and isinstance(caller_err[0], ThermalFaultError)
        finally:
            release_poll.set()
            backend.poll_once = orig_poll  # type: ignore[method-assign]

        # Start generation 2: gets a distinct queue & token, and rejects stale-token commands.
        mon.start()
        try:
            gen2_tok = mon._active_token
            gen2_q = mon._cmd_queue
            assert gen2_tok is not None and gen2_tok is not gen1_tok
            assert gen2_q is not gen1_q

            stale_ran = {"flag": False}
            stale_cmd = _QueuedThermalCommand(
                "STALE_GEN1",
                lambda: stale_ran.__setitem__("flag", True),
                generation_token=gen1_tok,
            )
            gen2_q.put(stale_cmd)
            assert stale_cmd.done.wait(timeout=2.0)
            assert stale_ran["flag"] is False
            assert stale_cmd.state == "CANCELLED"
            assert isinstance(stale_cmd.error, ThermalFaultError)
            assert "previous poller generation" in str(stale_cmd.error)
        finally:
            mon.stop(timeout_s=3.0)


def test_rereview_cancel_in_timeout_setter_blocks_setp_and_range_write() -> None:
    from pyvar3.exceptions import MeasurementAbortedError

    emu = Model335Emulator(initial_temp_k=300.0)
    emu.loops[1].setpoint = 300.0
    emu.loops[1].heater_range = 0
    base_tr = MockVisaTransport(emu)
    state = {"arm": False, "cancelled": False}

    class _CancelInTimeoutTransport(MockVisaTransport):
        def __init__(self) -> None:
            super().__init__(emu)

        @property
        def timeout_ms(self) -> float:
            return base_tr.timeout_ms

        @timeout_ms.setter
        def timeout_ms(self, value: float) -> None:
            base_tr.timeout_ms = value
            if state["arm"]:
                state["cancelled"] = True

    tr = _CancelInTimeoutTransport()
    backend = Model335Backend("sim://m335-timeout-cancel", transport_factory=lambda _r, _t: tr)

    def _guard() -> None:
        if state["cancelled"]:
            raise MeasurementAbortedError("cancelled in timeout setter")

    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0, 310.0), min_temp_k=2.0, max_temp_k=350.0
        )

        # SETP 1,310 must NOT be dispatched if cancellation flips inside set_deadline_s().
        state["arm"] = True
        state["cancelled"] = False
        with pytest.raises(MeasurementAbortedError, match="cancelled in timeout setter"):
            backend.set_setpoint(1, 310.0, expected_channel="A", pre_write_check=_guard)
        assert not any(c.strip().startswith("SETP 1,310") for op, c in tr.history if op == "WRITE")
        assert emu.loops[1].setpoint == pytest.approx(300.0)

        # RANGE 1,2 must NOT be dispatched if cancellation flips inside set_deadline_s().
        state["arm"] = True
        state["cancelled"] = False
        with pytest.raises(MeasurementAbortedError, match="cancelled in timeout setter"):
            backend.set_heater_range(1, 2, pre_write_check=_guard)
        assert not any(c.strip().startswith("RANGE 1,2") for op, c in tr.history if op == "WRITE")
        assert emu.loops[1].heater_range == 0


def test_rereview_verified_heater_cache_scoped_to_session_and_rediscovery() -> None:
    # Case A: close/reconnect (via backend.close/connect AND session.close/open) clears cache.
    emu = Model335Emulator(initial_temp_k=300.0)
    emu.loops[1].heater_range = 2
    fail_reads = {"on": False}
    transports: list[MockVisaTransport] = []

    def _factory(_r, _t):
        t = MockVisaTransport(emu)
        orig_q = t.query

        def _q(cmd: str) -> str:
            if fail_reads["on"] and cmd.strip() in ("OUTMODE? 1", "HTRSET? 1"):
                raise TimeoutError(f"simulated readback failure for {cmd}")
            return orig_q(cmd)

        t.query = _q  # type: ignore[method-assign]
        transports.append(t)
        return t

    backend = Model335Backend("sim://m335-session-scope", transport_factory=_factory)

    # Subcase A1: backend.close() / backend.connect()
    backend.connect()
    try:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        assert 1 in backend._verified_heater_loops
    finally:
        backend.close()
    assert 1 not in backend._verified_heater_loops

    backend.connect()
    try:
        fail_reads["on"] = True
        rep = backend.apply_abort_policy("disable_heater", 1)
        assert rep.action_taken == "failed"
        assert rep.confirmed is False
        assert not any(c.startswith("RANGE ") for op, c in transports[-1].history if op == "WRITE")
    finally:
        fail_reads["on"] = False
        backend.close()

    # Subcase A2: direct session.close() / session.open()
    backend.connect()
    try:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        assert 1 in backend._verified_heater_loops
        backend.session.close()
        assert 1 not in backend._verified_heater_loops
        backend.session.open()
        fail_reads["on"] = True
        rep2 = backend.apply_abort_policy("disable_heater", 1)
        assert rep2.action_taken == "failed"
        assert rep2.confirmed is False
        assert not any(c.startswith("RANGE ") for op, c in transports[-1].history if op == "WRITE")
    finally:
        fail_reads["on"] = False
        backend.close()

    # Case B: contradictory rediscovery within the same session invalidates cached loop 1.
    for contradiction in ("monitor_out", "voltage_type"):
        emu_b = Model335Emulator(initial_temp_k=300.0)
        emu_b.loops[1].heater_range = 2
        tr_b = MockVisaTransport(emu_b)
        orig_qb = tr_b.query
        state_b = {"fail": False, "voltage": False}

        def _qb(cmd: str, _orig=orig_qb, _st=state_b) -> str:
            c = cmd.strip()
            if _st["fail"] and c in ("OUTMODE? 1", "HTRSET? 1"):
                raise TimeoutError(f"simulated failure for {c}")
            if _st["voltage"] and c == "HTRSET? 1":
                return "1,1,1,0.0,1"
            return _orig(cmd)

        tr_b.query = _qb  # type: ignore[method-assign]
        b_b = Model335Backend(
            "sim://m335-rediscover",
            transport_factory=lambda _r, _t, _t0=tr_b: _t0,
        )
        with b_b:
            b_b.discover_inventory(query_heater_status=True)
            b_b.validate_control_mapping(
                1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
            )
            assert 1 in b_b._verified_heater_loops
            if contradiction == "monitor_out":
                emu_b.set_outmode(1, mc.OutputControlMode.MONITOR_OUT, mc.ControlInputChannel.A)
            else:
                state_b["voltage"] = True
            b_b.discover_inventory(query_heater_status=False)
            assert 1 not in b_b._verified_heater_loops
            state_b["fail"] = True
            rep_b = b_b.apply_abort_policy("disable_heater", 1)
            assert rep_b.action_taken == "failed"
            assert rep_b.confirmed is False
            assert not any(c.startswith("RANGE ") for op, c in tr_b.history if op == "WRITE")


@pytest.mark.parametrize(
    ("htr_resp", "expect_confirmed"),
    [
        ("+000.0005", True),
        ("-0.0", True),
        ("-5.0", False),
    ],
)
def test_rereview_disable_heater_rejects_negative_htr_readback(
    htr_resp: str, expect_confirmed: bool
) -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    emu.loops[1].heater_range = 2
    tr = MockVisaTransport(emu)
    orig_q = tr.query

    def _query_override(cmd: str) -> str:
        if cmd.strip() == "HTR? 1":
            return htr_resp
        return orig_q(cmd)

    tr.query = _query_override  # type: ignore[method-assign]
    backend = Model335Backend("sim://m335-neg-htr", transport_factory=lambda _r, _t: tr)
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        rep = backend.apply_abort_policy("disable_heater", 1)
        assert rep.confirmed is expect_confirmed
        if expect_confirmed:
            assert rep.action_taken == "disabled_heater_range_0"
        else:
            assert rep.action_taken == "attempted_disable_heater_range_0_unconfirmed"
            assert any("-5.000%" in e for e in rep.errors)


def test_rereview_partial_rediscovery_invalidates_verified_heater_on_timeout() -> None:
    # Case 1: OUTMODE? returns MONITOR_OUT, then SETP? times out before scan finishes.
    emu1 = Model335Emulator(initial_temp_k=300.0)
    emu1.loops[1].heater_range = 2
    tr1 = MockVisaTransport(emu1)
    orig_q1 = tr1.query
    st1 = {"timeout_setp": False, "fail_val": False}

    def _q1(cmd: str) -> str:
        c = cmd.strip()
        if st1["timeout_setp"] and c == "SETP? 1":
            raise TimeoutError("simulated timeout on SETP? 1")
        if st1["fail_val"] and c in ("OUTMODE? 1", "HTRSET? 1"):
            raise TimeoutError(f"simulated abort validation failure on {c}")
        return orig_q1(cmd)

    tr1.query = _q1  # type: ignore[method-assign]
    b1 = Model335Backend("sim://m335-partial-mode", transport_factory=lambda _r, _t: tr1)
    with b1:
        b1.discover_inventory(query_heater_status=True)
        b1.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        assert 1 in b1._verified_heater_loops
        emu1.set_outmode(1, mc.OutputControlMode.MONITOR_OUT, mc.ControlInputChannel.A)
        st1["timeout_setp"] = True
        with pytest.raises(TimeoutError, match="SETP\\? 1"):
            b1.discover_inventory(query_heater_status=False)
        assert 1 not in b1._verified_heater_loops
        st1["timeout_setp"] = False
        st1["fail_val"] = True
        rep1 = b1.apply_abort_policy("disable_heater", 1)
        assert rep1.action_taken == "failed"
        assert rep1.confirmed is False
        assert not any(c.startswith("RANGE ") for op, c in tr1.history if op == "WRITE")

    # Case 2: HTRSET? 1 returns VOLTAGE, then loop 2 OUTMODE? 2 times out before scan finishes.
    emu2 = Model335Emulator(initial_temp_k=300.0)
    emu2.loops[1].heater_range = 2
    tr2 = MockVisaTransport(emu2)
    orig_q2 = tr2.query
    st2 = {"voltage_and_timeout_lp2": False, "fail_val": False}

    def _q2(cmd: str) -> str:
        c = cmd.strip()
        if st2["voltage_and_timeout_lp2"] and c == "HTRSET? 1":
            return "1,1,1,0.0,1"
        if st2["voltage_and_timeout_lp2"] and c == "OUTMODE? 2":
            raise TimeoutError("simulated timeout on OUTMODE? 2")
        if st2["fail_val"] and c in ("OUTMODE? 1", "HTRSET? 1"):
            raise TimeoutError(f"simulated abort validation failure on {c}")
        return orig_q2(cmd)

    tr2.query = _q2  # type: ignore[method-assign]
    b2 = Model335Backend("sim://m335-partial-type", transport_factory=lambda _r, _t: tr2)
    with b2:
        b2.discover_inventory(query_heater_status=True)
        b2.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        assert 1 in b2._verified_heater_loops
        st2["voltage_and_timeout_lp2"] = True
        with pytest.raises(TimeoutError, match="OUTMODE\\? 2"):
            b2.discover_inventory(query_heater_status=False)
        assert 1 not in b2._verified_heater_loops
        st2["voltage_and_timeout_lp2"] = False
        st2["fail_val"] = True
        rep2 = b2.apply_abort_policy("disable_heater", 1)
        assert rep2.action_taken == "failed"
        assert rep2.confirmed is False
        assert not any(c.startswith("RANGE ") for op, c in tr2.history if op == "WRITE")


def test_rereview_validate_control_mapping_rejects_session_change_before_commit() -> None:
    transports: list[MockVisaTransport] = []
    fail_reads = {"on": False}

    def _factory(_res: str, _to) -> MockVisaTransport:
        emu = Model335Emulator(initial_temp_k=300.0)
        emu.loops[1].heater_range = 2
        tr = MockVisaTransport(emu)
        orig_q = tr.query

        def _q(cmd: str) -> str:
            c = cmd.strip()
            if fail_reads["on"] and c in ("OUTMODE? 1", "HTRSET? 1"):
                raise TimeoutError(f"simulated failure for {c}")
            return orig_q(cmd)

        tr.query = _q  # type: ignore[method-assign]
        transports.append(tr)
        return tr

    backend = Model335Backend("sim://m335-val-gen-race", transport_factory=_factory)
    orig_qhs = backend.query_heater_status
    switched = {"done": False}

    def _qhs_switch(loop: int) -> mc.HeaterStatus:
        st = orig_qhs(loop)
        if not switched["done"]:
            switched["done"] = True
            backend.session.close()
            backend.session.open()
        return st

    backend.connect()
    try:
        # Leave loop_cfg.heater_status=None so validate_control_mapping calls query_heater_status.
        backend.discover_inventory(query_heater_status=False)
        backend.query_heater_status = _qhs_switch  # type: ignore[method-assign]
        with pytest.raises(DeviceNotConnectedError, match="changed generation"):
            backend.validate_control_mapping(
                1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
            )
        assert switched["done"] is True
        assert len(transports) == 2
        assert 1 not in backend._verified_heater_loops
        fail_reads["on"] = True
        rep = backend.apply_abort_policy("disable_heater", 1)
        assert rep.action_taken == "failed"
        assert rep.confirmed is False
        assert not any(c.startswith("RANGE ") for op, c in transports[1].history if op == "WRITE")
    finally:
        backend.query_heater_status = orig_qhs  # type: ignore[method-assign]
        fail_reads["on"] = False
        backend.close()


def test_rereview_redundant_connect_preserves_verified_heater_cache() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    emu.loops[1].heater_range = 2
    tr = MockVisaTransport(emu)
    orig_q = tr.query
    fail_reads = {"on": False}

    def _q(cmd: str) -> str:
        c = cmd.strip()
        if fail_reads["on"] and c in ("OUTMODE? 1", "HTRSET? 1"):
            raise TimeoutError(f"simulated failure for {c}")
        return orig_q(cmd)

    tr.query = _q  # type: ignore[method-assign]
    backend = Model335Backend("sim://m335-redundant-connect", transport_factory=lambda _r, _t: tr)
    backend.connect()
    try:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        assert 1 in backend._verified_heater_loops
        assert backend.inventory is not None

        with pytest.raises(ResourceBusyError):
            backend.connect()

        assert 1 in backend._verified_heater_loops
        assert backend.inventory is not None

        fail_reads["on"] = True
        rep = backend.apply_abort_policy("disable_heater", 1)
        assert rep.action_taken == "attempted_disable_heater_range_0_unconfirmed"
        assert rep.confirmed is False
        assert any(c.strip() == "RANGE 1,0" for op, c in tr.history if op == "WRITE")
    finally:
        fail_reads["on"] = False
        backend.close()


def test_rereview_positive_heater_range_revalidates_closed_loop_and_keeps_off_available() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    emu.loops[1].heater_range = 0
    tr = MockVisaTransport(emu)
    orig_q = tr.query
    overrides: dict[str, str] = {}

    def _q(cmd: str) -> str:
        c = cmd.strip()
        if c in overrides:
            return overrides[c]
        return orig_q(cmd)

    tr.query = _q  # type: ignore[method-assign]
    backend = Model335Backend("sim://m335-pos-range-guard", transport_factory=lambda _r, _t: tr)
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        # OPEN_LOOP rejected before RANGE 1,2.
        emu.set_outmode(1, mc.OutputControlMode.OPEN_LOOP, mc.ControlInputChannel.A)
        with pytest.raises(ThermalConfigurationError, match="OPEN_LOOP"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)

        # ZONE rejected before RANGE 1,2.
        emu.set_outmode(1, mc.OutputControlMode.ZONE, mc.ControlInputChannel.A)
        with pytest.raises(ThermalConfigurationError, match="ZONE"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)

        # MONITOR_OUT rejected before RANGE 1,2.
        emu.set_outmode(1, mc.OutputControlMode.MONITOR_OUT, mc.ControlInputChannel.A)
        with pytest.raises(ThermalConfigurationError, match="MONITOR_OUT"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)

        # Restore CLOSED_LOOP_PID, then reject VOLTAGE, wrong channel, non-KELVIN, mismatch,
        # TLIMIT, and active alarm.
        emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.A)
        overrides["HTRSET? 1"] = "1,1,1,0.0,1"
        with pytest.raises(ThermalConfigurationError, match="VOLTAGE"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)
        overrides.clear()

        with pytest.raises(ThermalConfigurationError, match="control input changed"):
            backend.set_heater_range(1, 2, expected_channel="B", expected_setpoint_k=300.0)

        overrides["INTYPE? A"] = "1,1,0,0,2"
        with pytest.raises(ThermalConfigurationError, match="KELVIN"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)
        overrides.clear()

        with pytest.raises(ThermalConfigurationError, match="does not match expected"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=310.0)

        overrides["TLIMIT? A"] = "290.0"
        with pytest.raises(ThermalConfigurationError, match="TLIMIT"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)
        overrides.clear()

        overrides["ALARMST? A"] = "1,0"
        with pytest.raises(ThermalFaultError, match="active temperature alarm"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)
        overrides.clear()

        assert not any(c.strip() == "RANGE 1,2" for op, c in tr.history if op == "WRITE")
        assert emu.loops[1].heater_range == 0

        # Heater-off path (RANGE 0) remains available even in OPEN_LOOP.
        emu.set_outmode(1, mc.OutputControlMode.OPEN_LOOP, mc.ControlInputChannel.A)
        emu.loops[1].heater_range = 2
        backend.set_heater_range(1, 0)
        assert emu.loops[1].heater_range == 0


def test_rereview_partial_rediscovery_invalidates_stale_inventory_and_late_validation() -> None:
    # Subcase 1: exact reviewer sequence:
    # preflight CURRENT -> partial rediscovery sees MONITOR_OUT then SETP? times out ->
    # validate_control_mapping() again (must NOT reuse stale CLOSED_LOOP_PID inventory) ->
    # both abort checks time out -> NO RANGE 1,0 write.
    emu1 = Model335Emulator(initial_temp_k=300.0)
    emu1.loops[1].heater_range = 2
    tr1 = MockVisaTransport(emu1)
    orig_q1 = tr1.query
    st1 = {"timeout_setp": False, "fail_val": False}

    def _q1(cmd: str) -> str:
        c = cmd.strip()
        if st1["timeout_setp"] and c == "SETP? 1":
            raise TimeoutError("simulated timeout on SETP? 1")
        if st1["fail_val"] and c in ("OUTMODE? 1", "HTRSET? 1"):
            raise TimeoutError(f"simulated readback failure on {c}")
        return orig_q1(cmd)

    tr1.query = _q1  # type: ignore[method-assign]
    b1 = Model335Backend("sim://m335-stale-inv-seq", transport_factory=lambda _r, _t: tr1)
    with b1:
        b1.discover_inventory(query_heater_status=True)
        b1.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        assert 1 in b1._verified_heater_loops
        emu1.set_outmode(1, mc.OutputControlMode.MONITOR_OUT, mc.ControlInputChannel.A)
        st1["timeout_setp"] = True
        with pytest.raises(TimeoutError, match="SETP\\? 1"):
            b1.discover_inventory(query_heater_status=False)
        assert 1 not in b1._verified_heater_loops
        assert b1._inventory_session_gen is None

        # Even if OUTMODE?/HTRSET? now fail during the second validate_control_mapping,
        # stale CLOSED_LOOP_PID inventory is NOT reused.
        st1["timeout_setp"] = False
        st1["fail_val"] = True
        with pytest.raises(TimeoutError, match="OUTMODE\\? 1"):
            b1.validate_control_mapping(
                1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
            )
        assert 1 not in b1._verified_heater_loops

        rep1 = b1.apply_abort_policy("disable_heater", 1)
        assert rep1.action_taken == "failed"
        assert rep1.confirmed is False
        assert not any(c.startswith("RANGE ") for op, c in tr1.history if op == "WRITE")

    # Subcase 2: late-completing validate_control_mapping refuses to commit after epoch bump.
    emu2 = Model335Emulator(initial_temp_k=300.0)
    emu2.loops[1].heater_range = 2
    tr2 = MockVisaTransport(emu2)
    orig_q2 = tr2.query
    st2 = {"timeout_setp": False, "fail_val": False}

    def _q2(cmd: str) -> str:
        c = cmd.strip()
        if st2["timeout_setp"] and c == "SETP? 1":
            raise TimeoutError("simulated timeout on SETP? 1")
        if st2["fail_val"] and c in ("OUTMODE? 1", "HTRSET? 1"):
            raise TimeoutError(f"simulated readback failure on {c}")
        return orig_q2(cmd)

    tr2.query = _q2  # type: ignore[method-assign]
    b2 = Model335Backend("sim://m335-late-val-epoch", transport_factory=lambda _r, _t: tr2)
    orig_qhs = b2.query_heater_status
    injected = {"done": False}

    def _qhs_inject(loop: int) -> mc.HeaterStatus:
        res = orig_qhs(loop)
        if not injected["done"]:
            injected["done"] = True
            emu2.set_outmode(1, mc.OutputControlMode.MONITOR_OUT, mc.ControlInputChannel.A)
            st2["timeout_setp"] = True
            with pytest.raises(TimeoutError, match="SETP\\? 1"):
                b2.discover_inventory(query_heater_status=False)
            st2["timeout_setp"] = False
        return res

    with b2:
        b2.discover_inventory(query_heater_status=False)
        b2.query_heater_status = _qhs_inject  # type: ignore[method-assign]
        with pytest.raises(ThermalFaultError, match="invalidated during validate_control_mapping"):
            b2.validate_control_mapping(
                1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
            )
        assert injected["done"] is True
        assert 1 not in b2._verified_heater_loops
        st2["fail_val"] = True
        rep2 = b2.apply_abort_policy("disable_heater", 1)
        assert rep2.action_taken == "failed"
        assert rep2.confirmed is False
        assert not any(c.startswith("RANGE ") for op, c in tr2.history if op == "WRITE")


def test_rereview_set_setpoint_pins_validation_write_and_readback_to_session() -> None:
    # Subcase 1: swap Kelvin session -> Celsius session right after TLIMIT? A.
    transports1: list[MockVisaTransport] = []
    swapped1 = {"done": False}

    def _factory1(_r, _t) -> MockVisaTransport:
        emu = Model335Emulator(initial_temp_k=300.0)
        tr = MockVisaTransport(emu)
        idx = len(transports1)
        transports1.append(tr)
        orig_q = tr.query

        def _q(cmd: str) -> str:
            c = cmd.strip()
            if idx == 1 and c == "INTYPE? A":
                return "1,1,0,0,2"  # Celsius on replacement session
            if idx == 1 and c == "TLIMIT? A":
                return "400.0"
            resp = orig_q(cmd)
            if idx == 0 and c == "TLIMIT? A" and not swapped1["done"]:
                swapped1["done"] = True
                backend1.session.close()
                backend1.session.open()
            return resp

        tr.query = _q  # type: ignore[method-assign]
        return tr

    backend1 = Model335Backend("sim://m335-pin-setp-1", transport_factory=_factory1)
    backend1.connect()
    try:
        with pytest.raises(DeviceNotConnectedError):
            backend1.set_setpoint(1, 5.0, expected_channel="A")
        assert swapped1["done"] is True
        assert len(transports1) == 2
        assert not any(c.startswith("SETP ") for op, c in transports1[1].history if op == "WRITE")
    finally:
        backend1.close()

    # Subcase 2: swap session between SETP write and SETP? readback.
    transports2: list[MockVisaTransport] = []
    swapped2 = {"done": False}

    def _factory2(_r, _t) -> MockVisaTransport:
        emu = Model335Emulator(initial_temp_k=300.0)
        tr = MockVisaTransport(emu)
        idx = len(transports2)
        transports2.append(tr)
        orig_w = tr.write

        def _w(cmd: str) -> None:
            orig_w(cmd)
            if idx == 0 and cmd.strip().startswith("SETP 1,305") and not swapped2["done"]:
                swapped2["done"] = True
                backend2.session.close()
                backend2.session.open()

        tr.write = _w  # type: ignore[method-assign]
        return tr

    backend2 = Model335Backend("sim://m335-pin-setp-2", transport_factory=_factory2)
    backend2.connect()
    try:
        with pytest.raises(DeviceNotConnectedError):
            backend2.set_setpoint(1, 305.0, expected_channel="A")
        assert swapped2["done"] is True
        assert len(transports2) == 2
        assert transports2[1].history == []
    finally:
        backend2.close()


def test_rereview_positive_heater_range_blocks_invalid_sensor_and_heater_faults() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    emu.loops[1].heater_range = 0
    tr = MockVisaTransport(emu)
    orig_q = tr.query
    overrides: dict[str, str] = {}

    def _q(cmd: str) -> str:
        c = cmd.strip()
        if c in overrides:
            return overrides[c]
        return orig_q(cmd)

    tr.query = _q  # type: ignore[method-assign]
    backend = Model335Backend("sim://m335-pos-range-faults", transport_factory=lambda _r, _t: tr)
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )

        # Invalid sensor status (RDGST? != 0).
        emu.set_rdgst("A", int(mc.ThermalReadingStatusFlag.INVALID_READING))
        with pytest.raises(ThermalFaultError, match="sensor reading is invalid"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)
        emu.set_rdgst("A", 0)

        # Overrange sensor status (RDGST? = 32).
        emu.set_rdgst("A", int(mc.ThermalReadingStatusFlag.TEMP_OVERRANGE))
        with pytest.raises(ThermalFaultError, match="TEMP_OVERRANGE"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)
        emu.set_rdgst("A", 0)

        # Non-positive KRDG? reading.
        overrides["KRDG? A"] = "+000.000"
        with pytest.raises(ThermalFaultError, match="sensor reading is invalid"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)
        overrides.clear()

        # Live HTRST? SHORT fault rejects nonzero write and latches in software.
        emu.set_heater_status(1, mc.HeaterStatus.SHORT)
        with pytest.raises(ThermalFaultError, match="active heater fault: SHORT"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)
        # Emulator cleared HTRST? on read; software latch must still block nonzero range.
        assert emu.loops[1].heater_status == mc.HeaterStatus.NO_ERROR
        assert backend._latched_heater_status[1] == mc.HeaterStatus.SHORT
        with pytest.raises(ThermalFaultError, match="latched heater fault: SHORT"):
            backend.set_heater_range(1, 2, expected_channel="A", expected_setpoint_k=300.0)

        assert not any(c.strip() == "RANGE 1,2" for op, c in tr.history if op == "WRITE")
        assert emu.loops[1].heater_range == 0

        # Zero-range shutdown (RANGE 0) remains available despite invalid sensor & latched fault.
        emu.set_rdgst("A", int(mc.ThermalReadingStatusFlag.INVALID_READING))
        emu.loops[1].heater_range = 2
        backend.set_heater_range(1, 0)
        assert emu.loops[1].heater_range == 0


@pytest.mark.parametrize("bad_case", ("monitor_out", "voltage_type"))
def test_rereview_stale_negative_validation_does_not_erase_newer_safe_off_evidence(
    bad_case: str,
) -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    emu.loops[1].heater_range = 2
    if bad_case == "monitor_out":
        emu.set_outmode(1, mc.OutputControlMode.MONITOR_OUT, mc.ControlInputChannel.A)
    else:
        emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.A)
        emu.set_heater_type(1, mc.HeaterOutputType.VOLTAGE)

    tr = MockVisaTransport(emu)
    orig_q = tr.query
    fail_val = {"on": False}

    def _q(cmd: str) -> str:
        c = cmd.strip()
        if fail_val["on"] and c in ("OUTMODE? 1", "HTRSET? 1"):
            raise TimeoutError(f"simulated readback failure on {c}")
        return orig_q(cmd)

    tr.query = _q  # type: ignore[method-assign]
    backend = Model335Backend(
        f"sim://m335-stale-neg-{bad_case}", transport_factory=lambda _r, _t: tr
    )
    orig_inval = backend._invalidate_loop_evidence_if_current
    entered = threading.Event()
    release = threading.Event()

    def _paused_inval(lp: int, **kwargs):
        entered.set()
        assert release.wait(timeout=5.0)
        return orig_inval(lp, **kwargs)

    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend._invalidate_loop_evidence_if_current = _paused_inval  # type: ignore[method-assign]
        err_holder: list[BaseException] = []

        def _old_validator() -> None:
            try:
                backend.validate_control_mapping(
                    1,
                    "A",
                    setpoints_k=(300.0,),
                    min_temp_k=2.0,
                    max_temp_k=350.0,
                    require_closed_loop=(bad_case != "monitor_out"),
                    require_heater_output=True,
                )
            except BaseException as exc:
                err_holder.append(exc)

        th = threading.Thread(target=_old_validator, daemon=True)
        th.start()
        try:
            assert entered.wait(timeout=5.0)
            # Newer valid rediscovery + preflight establishes positive safe-off evidence.
            emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.A)
            emu.set_heater_type(1, mc.HeaterOutputType.CURRENT)
            backend.discover_inventory(query_heater_status=True)
            backend.validate_control_mapping(
                1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
            )
            assert 1 in backend._verified_heater_loops
        finally:
            release.set()
            th.join(timeout=5.0)

        assert len(err_holder) == 1
        assert isinstance(err_holder[0], ThermalConfigurationError)
        # Older negative observation must NOT have erased the newer positive safe-off evidence.
        assert 1 in backend._verified_heater_loops

        fail_val["on"] = True
        rep = backend.apply_abort_policy("disable_heater", 1)
        assert rep.action_taken == "attempted_disable_heater_range_0_unconfirmed"
        assert rep.confirmed is False
        assert any(c.strip() == "RANGE 1,0" for op, c in tr.history if op == "WRITE")
        assert emu.loops[1].heater_range == 0


def test_rereview_set_setpoint_blocks_sensor_alarm_invalid_reading_and_heater_faults() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    emu.loops[1].heater_range = 2
    tr = MockVisaTransport(emu)
    orig_q = tr.query
    overrides: dict[str, str] = {}

    def _q(cmd: str) -> str:
        c = cmd.strip()
        if c in overrides:
            return overrides[c]
        return orig_q(cmd)

    tr.query = _q  # type: ignore[method-assign]
    backend = Model335Backend("sim://m335-setp-faults", transport_factory=lambda _r, _t: tr)
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0, 310.0), min_temp_k=2.0, max_temp_k=350.0
        )

        # Active temperature alarm blocks SETP write.
        emu.set_alarm_status("A", high=True, low=False)
        with pytest.raises(ThermalFaultError, match="active temperature alarm"):
            backend.set_setpoint(1, 310.0, expected_channel="A")
        emu.set_alarm_status("A", high=False, low=False)

        # Invalid sensor reading status (INVALID_READING and TEMP_OVERRANGE).
        emu.set_rdgst("A", int(mc.ThermalReadingStatusFlag.INVALID_READING))
        with pytest.raises(ThermalFaultError, match="sensor reading is invalid"):
            backend.set_setpoint(1, 310.0, expected_channel="A")
        emu.set_rdgst("A", int(mc.ThermalReadingStatusFlag.TEMP_OVERRANGE))
        with pytest.raises(ThermalFaultError, match="TEMP_OVERRANGE"):
            backend.set_setpoint(1, 310.0, expected_channel="A")
        emu.set_rdgst("A", 0)

        # Non-positive KRDG? reading blocks SETP write.
        overrides["KRDG? A"] = "+000.000"
        with pytest.raises(ThermalFaultError, match="sensor reading is invalid"):
            backend.set_setpoint(1, 310.0, expected_channel="A")
        overrides.clear()

        # Live HTRST? SHORT fault blocks SETP write and latches in software.
        emu.set_heater_status(1, mc.HeaterStatus.SHORT)
        with pytest.raises(ThermalFaultError, match="active heater fault: SHORT"):
            backend.set_setpoint(1, 310.0, expected_channel="A")
        assert emu.loops[1].heater_status == mc.HeaterStatus.NO_ERROR
        assert backend._latched_heater_status[1] == mc.HeaterStatus.SHORT
        with pytest.raises(ThermalFaultError, match="latched heater fault: SHORT"):
            backend.set_setpoint(1, 310.0, expected_channel="A")

        assert not any(c.strip().startswith("SETP 1,310") for op, c in tr.history if op == "WRITE")
        assert emu.loops[1].setpoint == pytest.approx(300.0)

        # Zero-range shutdown paths remain available despite sensor & latched heater faults.
        emu.set_rdgst("A", int(mc.ThermalReadingStatusFlag.INVALID_READING))
        backend.set_heater_range(1, 0)
        assert emu.loops[1].heater_range == 0
        emu.loops[1].heater_range = 2
        rep = backend.apply_abort_policy("disable_heater", 1)
        assert rep.confirmed is True
        assert emu.loops[1].heater_range == 0


def test_rereview_verified_bounds_are_scoped_per_loop() -> None:
    emu = Model335Emulator(initial_temp_k=300.0, tlimit_a_k=400.0, tlimit_b_k=400.0)
    emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.A)
    emu.set_outmode(2, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.B)
    emu.set_heater_type(1, mc.HeaterOutputType.CURRENT)
    emu.set_heater_type(2, mc.HeaterOutputType.CURRENT)
    tr = MockVisaTransport(emu)
    backend = Model335Backend("sim://m335-per-loop-bounds", transport_factory=lambda _r, _t: tr)
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=310.0
        )
        with pytest.raises(ThermalConfigurationError, match="loop 1"):
            backend.set_setpoint(1, 330.0, expected_channel="A")

        # Preflighting loop 2 with a higher cap must NOT overwrite loop 1's verified cap.
        backend.validate_control_mapping(
            2, "B", setpoints_k=(330.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        backend.set_setpoint(2, 330.0, expected_channel="B")
        assert emu.loops[2].setpoint == pytest.approx(330.0)

        with pytest.raises(ThermalConfigurationError, match=r"\[2\.0, 310\.0\].*loop 1"):
            backend.set_setpoint(1, 330.0, expected_channel="A")
        assert emu.loops[1].setpoint == pytest.approx(300.0)

        backend.set_setpoint(1, 305.0, expected_channel="A")
        assert emu.loops[1].setpoint == pytest.approx(305.0)


def test_rereview_poll_once_tracks_live_outmode_and_invalidates_monitor_out() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend("sim://m335-poll-outmode", transport_factory=lambda _r, _t: tr)
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        assert 1 in backend._verified_heater_loops

        snap_a = backend.poll_once(monitor_channels=("A", "B"), control_loop=1)
        assert snap_a.control_channel == "A"
        assert snap_a.control_mode == mc.OutputControlMode.CLOSED_LOOP_PID

        emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.B)
        snap_b = backend.poll_once(monitor_channels=("A", "B"), control_loop=1)
        assert snap_b.control_channel == "B"
        assert snap_b.control_mode == mc.OutputControlMode.CLOSED_LOOP_PID

        emu.set_outmode(1, mc.OutputControlMode.OPEN_LOOP, mc.ControlInputChannel.B)
        snap_ol = backend.poll_once(monitor_channels=("A", "B"), control_loop=1)
        assert snap_ol.control_channel == "B"
        assert snap_ol.control_mode == mc.OutputControlMode.OPEN_LOOP
        assert 1 in backend._verified_heater_loops

        emu.set_outmode(1, mc.OutputControlMode.MONITOR_OUT, mc.ControlInputChannel.B)
        snap_mon = backend.poll_once(monitor_channels=("A", "B"), control_loop=1)
        assert snap_mon.control_mode == mc.OutputControlMode.MONITOR_OUT
        assert 1 not in backend._verified_heater_loops


def test_rereview_restore_safe_setpoint_blocks_sensor_alarm_invalid_reading_and_heater_faults(
) -> None:
    emu = Model335Emulator(initial_temp_k=300.0, tlimit_a_k=400.0)
    tr = MockVisaTransport(emu)
    orig_query = tr.query
    overrides: dict[str, str] = {}

    def _query_hook(cmd: str) -> str:
        c = cmd.strip()
        if c in overrides:
            return overrides[c]
        return orig_query(cmd)

    tr.query = _query_hook  # type: ignore[method-assign]
    backend = Model335Backend("sim://m335-standby-faults", transport_factory=lambda _r, _t: tr)
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0, 320.0), min_temp_k=2.0, max_temp_k=350.0
        )

        # Active temperature alarm blocks standby SETP.
        emu.set_alarm_status("A", high=True, low=False)
        rep_alarm = backend.apply_abort_policy(
            "restore_safe_setpoint", 1, safe_standby_setpoint_k=320.0, expected_channel="A"
        )
        assert rep_alarm.confirmed is False
        assert rep_alarm.action_taken == "rejected_faulted_feedback"
        assert any("active temperature alarm" in e for e in rep_alarm.errors)
        emu.set_alarm_status("A", high=False, low=False)

        # Invalid sensor reading status (INVALID_READING and TEMP_OVERRANGE).
        emu.set_rdgst("A", int(mc.ThermalReadingStatusFlag.INVALID_READING))
        rep_inv = backend.apply_abort_policy(
            "restore_safe_setpoint", 1, safe_standby_setpoint_k=320.0, expected_channel="A"
        )
        assert rep_inv.confirmed is False
        assert rep_inv.action_taken == "rejected_faulted_feedback"
        assert any("sensor reading is invalid" in e for e in rep_inv.errors)

        emu.set_rdgst("A", int(mc.ThermalReadingStatusFlag.TEMP_OVERRANGE))
        rep_ovr = backend.apply_abort_policy(
            "restore_safe_setpoint", 1, safe_standby_setpoint_k=320.0, expected_channel="A"
        )
        assert rep_ovr.confirmed is False
        assert rep_ovr.action_taken == "rejected_faulted_feedback"
        assert any("TEMP_OVERRANGE" in e for e in rep_ovr.errors)
        emu.set_rdgst("A", 0)

        # Non-positive KRDG? reading blocks standby SETP.
        overrides["KRDG? A"] = "+000.000"
        rep_zero = backend.apply_abort_policy(
            "restore_safe_setpoint", 1, safe_standby_setpoint_k=320.0, expected_channel="A"
        )
        assert rep_zero.confirmed is False
        assert rep_zero.action_taken == "rejected_faulted_feedback"
        assert any("sensor reading is invalid" in e for e in rep_zero.errors)
        overrides.clear()

        # Live HTRST? SHORT blocks standby SETP and latches in software.
        emu.set_heater_status(1, mc.HeaterStatus.SHORT)
        rep_short = backend.apply_abort_policy(
            "restore_safe_setpoint", 1, safe_standby_setpoint_k=320.0, expected_channel="A"
        )
        assert rep_short.confirmed is False
        assert rep_short.action_taken == "rejected_faulted_feedback"
        assert any("active heater fault: SHORT" in e for e in rep_short.errors)
        assert emu.loops[1].heater_status == mc.HeaterStatus.NO_ERROR
        assert backend._latched_heater_status[1] == mc.HeaterStatus.SHORT

        rep_latched = backend.apply_abort_policy(
            "restore_safe_setpoint", 1, safe_standby_setpoint_k=320.0, expected_channel="A"
        )
        assert rep_latched.confirmed is False
        assert rep_latched.action_taken == "rejected_faulted_feedback"
        assert any("latched heater fault: SHORT" in e for e in rep_latched.errors)

        assert not any(c.strip().startswith("SETP 1,320") for op, c in tr.history if op == "WRITE")
        assert emu.loops[1].setpoint == pytest.approx(300.0)

        # Zero-range shutdown remains available despite invalid sensor & latched heater fault.
        emu.set_rdgst("A", int(mc.ThermalReadingStatusFlag.INVALID_READING))
        emu.loops[1].heater_range = 2
        rep_off = backend.apply_abort_policy("disable_heater", 1)
        assert rep_off.confirmed is True
        assert emu.loops[1].heater_range == 0

        # Timed-out read-only verify_live_control_mapping must not record indeterminate writes.
        emu.set_rdgst("A", 0)
        backend._latched_heater_status[1] = mc.HeaterStatus.NO_ERROR
        entered = threading.Event()
        release = threading.Event()
        orig_verify = backend.verify_live_control_mapping

        def _slow_verify(*args, **kwargs):
            entered.set()
            release.wait(timeout=2.0)
            return orig_verify(*args, **kwargs)

        backend.verify_live_control_mapping = _slow_verify  # type: ignore[method-assign]
        mon = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.05)
        mon.start()
        try:
            assert mon.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0) is not None
            with pytest.raises(ThermalFaultError) as exc_info:
                mon.verify_live_control_mapping(1, "A", timeout_s=0.25)
            assert entered.is_set() is True
            assert getattr(exc_info.value, "command_timed_out", False) is True
            assert getattr(exc_info.value, "write_indeterminate", False) is False
            assert mon.indeterminate_writes == ()
        finally:
            release.set()
            backend.verify_live_control_mapping = orig_verify  # type: ignore[method-assign]
            mon.stop(timeout_s=2.0)


def test_rereview_verify_mapping_preempts_in_flight_without_indeterminate_writes() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend(
        "sim://m335-verify-preempt", transport_factory=lambda _r, _t: tr
    )
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        entered = threading.Event()
        release = threading.Event()
        orig_verify = backend.verify_live_control_mapping

        def _blocked_verify(*args, **kwargs):
            entered.set()
            release.wait(timeout=3.0)
            return orig_verify(*args, **kwargs)

        backend.verify_live_control_mapping = _blocked_verify  # type: ignore[method-assign]
        tok = CancellationToken()
        mon = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.02)
        mon.start()
        try:
            def _abort_when_running() -> None:
                assert entered.wait(timeout=2.0) is True
                tok.request_active_abort("Operator abort during OUTMODE?")

            aborter = threading.Thread(target=_abort_when_running, daemon=True)
            aborter.start()

            def _guard() -> None:
                if tok.is_active_abort:
                    raise MeasurementAbortedError(
                        "Aborted during readback", mode=tok.mode.value
                    )

            t0 = time.monotonic()
            with pytest.raises(MeasurementAbortedError, match="Aborted during readback"):
                mon.verify_live_control_mapping(
                    1,
                    "A",
                    timeout_s=5.0,
                    pre_exec_check=_guard,
                    cancel_token=tok,
                    active_abort_only=True,
                )
            elapsed = time.monotonic() - t0
            assert elapsed < 0.5
            assert release.is_set() is False
            assert entered.is_set() is True
            assert mon.indeterminate_writes == ()
            aborter.join(timeout=2.0)
        finally:
            release.set()
            backend.verify_live_control_mapping = orig_verify  # type: ignore[method-assign]
            mon.stop(timeout_s=2.0)


def test_rereview_partial_poll_preserves_observed_mapping_and_unreadable_stays_none() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    orig_q = tr.query
    fail_mode: dict[str, str | None] = {"cmd": None}

    def _q(cmd: str) -> str:
        c = cmd.strip()
        if fail_mode["cmd"] is not None and c == fail_mode["cmd"]:
            raise TimeoutError(f"simulated timeout on {c}")
        return orig_q(cmd)

    tr.query = _q  # type: ignore[method-assign]
    backend = Model335Backend(
        "sim://m335-partial-poll-map", transport_factory=lambda _r, _t: tr
    )
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        mon = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.02)
        mon.start()
        try:
            s0 = mon.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0)
            assert s0 is not None and s0.comm_ok is True
            assert s0.control_channel == "A"
            assert s0.observed_control_mapping == (mc.OutputControlMode.CLOSED_LOOP_PID, "A")
            assert s0.live_control_mapping() == (mc.OutputControlMode.CLOSED_LOOP_PID, "A")

            # OUTMODE? succeeds (reports remap to B), then SETP? times out.
            fail_mode["cmd"] = "SETP? 1"
            emu.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.B)
            s1 = mon.wait_for_fresh_snapshot(after_sequence_id=s0.sequence_id, timeout_s=2.0)
            assert s1 is not None and s1.comm_ok is False
            assert s1.control_channel == "B"
            assert s1.observed_control_mapping == (mc.OutputControlMode.CLOSED_LOOP_PID, "B")
            assert s1.live_control_mapping() == (mc.OutputControlMode.CLOSED_LOOP_PID, "B")

            # OUTMODE? succeeds (reports OPEN_LOOP, NONE), then SETP? times out.
            emu.set_outmode(1, mc.OutputControlMode.OPEN_LOOP, mc.ControlInputChannel.NONE)
            s2 = mon.wait_for_fresh_snapshot(after_sequence_id=s1.sequence_id, timeout_s=2.0)
            assert s2 is not None and s2.comm_ok is False
            assert s2.control_channel is None
            assert s2.control_mode == mc.OutputControlMode.OPEN_LOOP
            assert s2.observed_control_mapping == (mc.OutputControlMode.OPEN_LOOP, None)
            assert s2.live_control_mapping() == (mc.OutputControlMode.OPEN_LOOP, None)

            # OUTMODE? itself times out: mapping must stay unreadable (None), not mismatch.
            fail_mode["cmd"] = "OUTMODE? 1"
            s3 = mon.wait_for_fresh_snapshot(after_sequence_id=s2.sequence_id, timeout_s=2.0)
            assert s3 is not None and s3.comm_ok is False
            assert s3.observed_control_mapping is None
            assert s3.live_control_mapping() is None
        finally:
            mon.stop(timeout_s=2.0)


def test_rereview_verify_live_control_mapping_honors_cancel_token_without_guard() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend(
        "sim://m335-verify-tok-only", transport_factory=lambda _r, _t: tr
    )
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        orig_verify = backend.verify_live_control_mapping
        mon = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.02)
        mon.start()
        try:
            # Case 1: Pre-cancelled token never executes backend readback.
            called_pre = {"n": 0}

            def _count_verify(*args, **kwargs):
                called_pre["n"] += 1
                return orig_verify(*args, **kwargs)

            backend.verify_live_control_mapping = _count_verify  # type: ignore[method-assign]
            tok_pre = CancellationToken()
            tok_pre.request_stop_after_curve("already cancelled")
            with pytest.raises(MeasurementAbortedError) as exc_pre:
                mon.verify_live_control_mapping(1, "A", timeout_s=2.0, cancel_token=tok_pre)
            assert exc_pre.value.mode == "STOP_AFTER_CURVE"
            assert called_pre["n"] == 0

            # Case 2: Held read with default active_abort_only=False honors STOP_AFTER_CURVE.
            entered1 = threading.Event()
            release1 = threading.Event()

            def _held1(*args, **kwargs):
                entered1.set()
                release1.wait(timeout=3.0)
                return orig_verify(*args, **kwargs)

            backend.verify_live_control_mapping = _held1  # type: ignore[method-assign]
            tok1 = CancellationToken()

            def _stop1() -> None:
                assert entered1.wait(timeout=2.0) is True
                tok1.request_stop_after_curve("stop during readback")

            th1 = threading.Thread(target=_stop1, daemon=True)
            th1.start()
            t0 = time.monotonic()
            with pytest.raises(MeasurementAbortedError) as exc1:
                mon.verify_live_control_mapping(1, "A", timeout_s=5.0, cancel_token=tok1)
            assert time.monotonic() - t0 < 0.5
            assert exc1.value.mode == "STOP_AFTER_CURVE"
            assert release1.is_set() is False
            assert mon.indeterminate_writes == ()
            release1.set()
            th1.join(timeout=2.0)

            # Case 3: Held read with active_abort_only=True ignores STOP_AFTER_CURVE until abort.
            entered2 = threading.Event()
            release2 = threading.Event()

            def _held2(*args, **kwargs):
                entered2.set()
                release2.wait(timeout=3.0)
                return orig_verify(*args, **kwargs)

            backend.verify_live_control_mapping = _held2  # type: ignore[method-assign]
            tok2 = CancellationToken()

            def _escalate2() -> None:
                assert entered2.wait(timeout=2.0) is True
                tok2.request_stop_after_curve("graceful ignored")
                time.sleep(0.08)
                tok2.request_active_abort("escalate abort")

            th2 = threading.Thread(target=_escalate2, daemon=True)
            th2.start()
            t1 = time.monotonic()
            with pytest.raises(MeasurementAbortedError) as exc2:
                mon.verify_live_control_mapping(
                    1,
                    "A",
                    timeout_s=5.0,
                    cancel_token=tok2,
                    active_abort_only=True,
                )
            elapsed2 = time.monotonic() - t1
            assert 0.06 <= elapsed2 < 0.8
            assert exc2.value.mode == "ACTIVE_ABORT"
            assert release2.is_set() is False
            assert mon.indeterminate_writes == ()
            release2.set()
            th2.join(timeout=2.0)
        finally:
            backend.verify_live_control_mapping = orig_verify  # type: ignore[method-assign]
            mon.stop(timeout_s=2.0)


def test_rereview_verify_live_control_mapping_requires_running_poller_and_honors_cancel() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    orig_q = tr.query
    hold_outmode = {"active": True, "calls": 0}
    release = threading.Event()
    entered = threading.Event()

    def _q(cmd: str) -> str:
        if hold_outmode["active"] and cmd.strip() == "OUTMODE? 1":
            hold_outmode["calls"] += 1
            entered.set()
            release.wait(timeout=0.25)
        return orig_q(cmd)

    tr.query = _q  # type: ignore[method-assign]
    backend = Model335Backend(
        "sim://m335-no-poller-verify", transport_factory=lambda _r, _t: tr
    )
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        assert hold_outmode["calls"] >= 1
        hold_outmode["calls"] = 0
        mon = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.02)

        # Before start(): uncancelled call fails immediately without touching transport.
        tok = CancellationToken()
        t0 = time.monotonic()
        with pytest.raises(ThermalFaultError, match="poller is not running"):
            mon.verify_live_control_mapping(1, "A", timeout_s=0.04, cancel_token=tok)
        assert time.monotonic() - t0 < 0.05
        assert hold_outmode["calls"] == 0
        assert mon.indeterminate_writes == ()

        # Before start(): pre-cancelled tokens raise MeasurementAbortedError directly.
        for req_fn, exp_mode in (
            (lambda tk: tk.request_active_abort("pre-abort"), "ACTIVE_ABORT"),
            (lambda tk: tk.request_stop_after_curve("pre-stop"), "STOP_AFTER_CURVE"),
        ):
            tok_c = CancellationToken()
            req_fn(tok_c)
            with pytest.raises(MeasurementAbortedError) as exc_c:
                mon.verify_live_control_mapping(1, "A", timeout_s=0.04, cancel_token=tok_c)
            assert exc_c.value.mode == exp_mode
            assert hold_outmode["calls"] == 0

        # While running: unblocked readback succeeds, and ACTIVE_ABORT cancels held readback.
        hold_outmode["active"] = False
        mon.start()
        try:
            assert mon.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0) is not None
            assert mon.verify_live_control_mapping(1, "A", timeout_s=2.0) == (
                mc.OutputControlMode.CLOSED_LOOP_PID,
                "A",
            )
            hold_outmode["active"] = True
            entered.clear()
            release.clear()
            tok_run = CancellationToken()

            def _abort_in_flight() -> None:
                assert entered.wait(timeout=2.0) is True
                tok_run.request_active_abort("abort while running")

            aborter = threading.Thread(target=_abort_in_flight, daemon=True)
            aborter.start()
            t_run = time.monotonic()
            with pytest.raises(MeasurementAbortedError) as exc_run:
                mon.verify_live_control_mapping(1, "A", timeout_s=2.0, cancel_token=tok_run)
            assert time.monotonic() - t_run < 0.5
            assert exc_run.value.mode == "ACTIVE_ABORT"
            assert mon.indeterminate_writes == ()
            release.set()
            aborter.join(timeout=2.0)
        finally:
            release.set()
            mon.stop(timeout_s=2.0)

        # After stop(): fails immediately without invoking held OUTMODE? 1.
        calls_after_run = hold_outmode["calls"]
        tok_after = CancellationToken()
        t_after = time.monotonic()
        with pytest.raises(ThermalFaultError, match="poller is not running"):
            mon.verify_live_control_mapping(1, "A", timeout_s=0.04, cancel_token=tok_after)
        assert time.monotonic() - t_after < 0.05
        assert hold_outmode["calls"] == calls_after_run
        assert mon.indeterminate_writes == ()

        tok_after_c = CancellationToken()
        tok_after_c.request_active_abort("post-stop abort")
        with pytest.raises(MeasurementAbortedError) as exc_after_c:
            mon.verify_live_control_mapping(1, "A", timeout_s=0.04, cancel_token=tok_after_c)
        assert exc_after_c.value.mode == "ACTIVE_ABORT"
        assert hold_outmode["calls"] == calls_after_run


def test_rereview_stopped_monitor_rejects_bounded_writes_under_lock_contention() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    orig_write = tr.write
    writes: list[str] = []

    def _w(cmd: str) -> int:
        writes.append(cmd.strip())
        return orig_write(cmd)

    tr.write = _w  # type: ignore[method-assign]
    backend = Model335Backend(
        "sim://m335-stopped-writes", transport_factory=lambda _r, _t: tr
    )
    with backend:
        backend.discover_inventory(query_heater_status=True)
        backend.validate_control_mapping(
            1, "A", setpoints_k=(300.0,), min_temp_k=2.0, max_temp_k=350.0
        )
        mon = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.02)

        def _assert_stopped_rejected(phase: str) -> None:
            lock_held = threading.Event()
            release_lock = threading.Event()

            def _hold_io_lock() -> None:
                backend._io_lock.acquire()
                try:
                    lock_held.set()
                    release_lock.wait(timeout=0.5)
                finally:
                    backend._io_lock.release()

            holder = threading.Thread(target=_hold_io_lock, daemon=True)
            holder.start()
            try:
                assert lock_held.wait(timeout=1.0) is True
                writes_before = len(writes)
                calls = (
                    lambda: mon.set_setpoint(1, 290.0, expected_channel="A", timeout_s=0.02),
                    lambda: mon.configure_ramp(1, True, 10.0, timeout_s=0.02),
                    lambda: mon.set_heater_range(1, 1, expected_channel="A", timeout_s=0.02),
                    lambda: mon.apply_abort_policy("disable_heater", 1, timeout_s=0.02),
                )
                for fn in calls:
                    t0 = time.monotonic()
                    with pytest.raises(ThermalFaultError, match="poller is not running"):
                        fn()
                    assert time.monotonic() - t0 < 0.05, f"{phase} call blocked past deadline"
                assert len(writes) == writes_before

                # pre_exec_check still runs first when stopped.
                guard_err = MeasurementAbortedError("guard tripped", mode="ACTIVE_ABORT")
                with pytest.raises(MeasurementAbortedError, match="guard tripped"):
                    mon.set_setpoint(
                        1,
                        290.0,
                        timeout_s=0.02,
                        pre_exec_check=lambda: (_ for _ in ()).throw(guard_err),
                    )
                assert len(writes) == writes_before

                # Separate safe-off backend path honors lock_timeout_s under contention.
                t_off = time.monotonic()
                rep_busy = backend.apply_abort_policy("disable_heater", 1, lock_timeout_s=0.05)
                assert rep_busy.confirmed is False
                assert time.monotonic() - t_off < 0.2
                assert len(writes) == writes_before
            finally:
                release_lock.set()
                holder.join(timeout=1.0)

            rep_ok = backend.apply_abort_policy("disable_heater", 1, lock_timeout_s=0.5)
            assert rep_ok.confirmed is True

        # Before start().
        _assert_stopped_rejected("pre-start")

        # While running, bounded write succeeds normally.
        mon.start()
        try:
            assert mon.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0) is not None
            mon.set_setpoint(1, 295.0, expected_channel="A", timeout_s=2.0)
            assert emu.loops[1].setpoint == pytest.approx(295.0)
        finally:
            mon.stop(timeout_s=2.0)

        # After stop().
        _assert_stopped_rejected("post-stop")


def test_rereview_thermal_snapshot_nested_mappings_are_immutable() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    emu.set_alarm_status("A", high=True, low=False)
    tr = MockVisaTransport(emu)
    backend = Model335Backend(
        "sim://m335-immutable-snap", transport_factory=lambda _r, _t: tr
    )
    seen_cb: list[ThermalSnapshot] = []
    cb_called = threading.Event()

    def _on_snap(snap: ThermalSnapshot) -> None:
        seen_cb.append(snap)
        cb_called.set()

    with backend:
        backend.discover_inventory(query_heater_status=True)
        mon = ThermalMonitor(
            backend,
            monitor_channels=("A", "B"),
            poll_interval_s=0.02,
            on_snapshot=_on_snap,
        )
        mon.start()
        try:
            s_wait = mon.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0)
            assert s_wait is not None
            assert cb_called.wait(timeout=2.0) is True
            s_latest = mon.get_latest_snapshot()
            assert s_latest is not None
            snaps, _ovf = mon.get_snapshots_since(0)
            snaps_if, _ovf_if, _st, _pn = mon.get_snapshots_since_with_in_flight(0)
            assert snaps and snaps_if and seen_cb

            for candidate in (s_wait, s_latest, snaps[0], snaps_if[0], seen_cb[0]):
                assert set(candidate.readings.keys()) == {"A", "B"}
                assert candidate.observed_alarms.get("A") == (True, False)
                assert "A" in candidate.observed_alarm_intervals
                with pytest.raises((TypeError, AttributeError)):
                    candidate.readings.pop("B")  # type: ignore[attr-defined]
                with pytest.raises(TypeError):
                    del candidate.readings["B"]  # type: ignore[attr-defined]
                with pytest.raises(TypeError):
                    candidate.readings["C"] = candidate.readings["A"]  # type: ignore[index]
                with pytest.raises(TypeError):
                    candidate.observed_alarms["B"] = (True, False)  # type: ignore[index]
                with pytest.raises(TypeError):
                    del candidate.observed_alarms["A"]  # type: ignore[attr-defined]
                with pytest.raises(TypeError):
                    candidate.observed_alarm_intervals["B"] = (1.0, 1, 1.0, 2)  # type: ignore[index]
                with pytest.raises(TypeError):
                    del candidate.observed_alarm_intervals["A"]  # type: ignore[attr-defined]

            # Caller-mutated dict passed to ThermalSnapshot constructor cannot leak in.
            src_readings = dict(s_latest.readings)
            src_alarms = dict(s_latest.observed_alarms)
            src_alarm_ivs = dict(s_latest.observed_alarm_intervals)
            constructed = ThermalSnapshot(
                captured_utc=s_latest.captured_utc,
                captured_monotonic_s=s_latest.captured_monotonic_s,
                sequence_id=999,
                readings=src_readings,
                control_loop=1,
                control_channel="A",
                setpoint_value=300.0,
                setpoint_units="K",
                ramp_enabled=False,
                ramp_rate_k_per_min=0.0,
                is_ramping=False,
                heater_range=0,
                heater_output_pct=0.0,
                heater_status=mc.HeaterStatus.NO_ERROR,
                observed_alarms=src_alarms,
                observed_alarm_intervals=src_alarm_ivs,
            )
            src_readings.pop("B")
            src_alarms["A"] = (False, False)
            src_alarm_ivs.pop("A")
            assert set(constructed.readings.keys()) == {"A", "B"}
            assert constructed.observed_alarms["A"] == (True, False)
            assert "A" in constructed.observed_alarm_intervals

            # to_dict() returns independent mutable plain dicts.
            d_copy = s_latest.to_dict()
            d_copy["readings"].pop("B")
            d_copy["observed_alarms"].pop("A")
            d_copy["observed_alarm_intervals"].pop("A")

            # Stored history remains intact after all attempted mutations.
            after_latest = mon.get_latest_snapshot()
            after_hist, _ = mon.get_snapshots_since(0)
            target = next(s for s in after_hist if s.sequence_id == s_latest.sequence_id)
            assert after_latest is not None and set(after_latest.readings.keys()) == {"A", "B"}
            assert set(target.readings.keys()) == {"A", "B"}
            assert target.observed_alarms["A"] == (True, False)
            assert "A" in target.observed_alarm_intervals
        finally:
            mon.stop(timeout_s=2.0)


def test_rereview_partial_poll_preserves_completed_readings_immutably() -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend(
        "sim://m335-partial-readings", transport_factory=lambda _r, _t: tr
    )
    orig_query = tr.query
    mode = {"fault": "none"}

    def _query(cmd: str) -> str:
        c = cmd.strip()
        if mode["fault"] == "setp":
            if c == "KRDG? A":
                return "308.0"
            if c == "SETP? 1":
                raise TimeoutError("simulated SETP? timeout")
        elif mode["fault"] == "krdg_b":
            if c == "KRDG? A":
                return "307.5"
            if c == "KRDG? B":
                raise TimeoutError("simulated KRDG? B timeout")
        elif mode["fault"] == "alarm_a":
            if c == "KRDG? A":
                return "309.0"
            if c == "RDGST? A":
                return "0"
            if c == "ALARMST? A":
                raise TimeoutError("simulated ALARMST? timeout")
        elif mode["fault"] == "alarm_a_bad_status":
            if c == "KRDG? A":
                return "309.0"
            if c == "RDGST? A":
                return "16"
            if c == "ALARMST? A":
                raise TimeoutError("simulated ALARMST? timeout")
        elif mode["fault"] == "rdgst_a":
            if c == "KRDG? A":
                return "309.0"
            if c == "RDGST? A":
                raise TimeoutError("simulated RDGST? timeout")
        return orig_query(cmd)

    tr.query = _query  # type: ignore[method-assign]
    with backend:
        backend.discover_inventory(query_heater_status=True)
        mode["fault"] = "setp"
        mon = ThermalMonitor(
            backend,
            monitor_channels=("A", "B"),
            poll_interval_s=0.02,
        )
        mon.start()
        try:
            # 1) A and B finish all three queries before SETP? fails -> both preserved.
            s1 = mon.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0)
            assert s1 is not None and s1.comm_ok is False
            assert set(s1.readings.keys()) == {"A", "B"}
            r_a = s1.readings["A"]
            assert r_a.temperature_k == pytest.approx(308.0)
            assert r_a.is_valid is True
            assert r_a.raw_status_code == 0
            assert r_a.sequence_id == s1.sequence_id
            with pytest.raises(TypeError):
                del s1.readings["B"]  # type: ignore[attr-defined]

            # 2) A finishes before KRDG? B fails -> A preserved, B absent.
            mode["fault"] = "krdg_b"
            s1b = mon.wait_for_fresh_snapshot(after_sequence_id=s1.sequence_id, timeout_s=2.0)
            assert s1b is not None and s1b.comm_ok is False
            assert set(s1b.readings.keys()) == {"A"}
            assert s1b.readings["A"].temperature_k == pytest.approx(307.5)
            assert s1b.readings["A"].sequence_id == s1b.sequence_id
            with pytest.raises(TypeError):
                s1b.readings["B"] = r_a  # type: ignore[index]

            # 3) Healthy poll clears cached partial readings.
            mode["fault"] = "none"
            s2 = mon.wait_for_fresh_snapshot(after_sequence_id=s1b.sequence_id, timeout_s=2.0)
            assert s2 is not None and s2.comm_ok is True
            assert set(s2.readings.keys()) == {"A", "B"}

            # 4) ALARMST? A failure preserves completed KRDG?/RDGST? with alarm_known=False.
            mode["fault"] = "alarm_a"
            s3 = mon.wait_for_fresh_snapshot(after_sequence_id=s2.sequence_id, timeout_s=2.0)
            assert s3 is not None and s3.comm_ok is False
            assert set(s3.readings.keys()) == {"A"}
            r_a3 = s3.readings["A"]
            assert r_a3.temperature_k == pytest.approx(309.0)
            assert r_a3.is_valid is True
            assert r_a3.raw_status_code == 0
            assert r_a3.alarm_known is False
            assert r_a3.alarm_high is False
            assert r_a3.alarm_low is False
            assert r_a3.alarm_completed_monotonic_s is None
            assert r_a3.sequence_id == s3.sequence_id
            with pytest.raises(TypeError):
                del s3.readings["A"]  # type: ignore[attr-defined]

            # 5) ALARMST? A failure also preserves explicit invalid RDGST? status.
            mode["fault"] = "alarm_a_bad_status"
            s4 = mon.wait_for_fresh_snapshot(after_sequence_id=s3.sequence_id, timeout_s=2.0)
            assert s4 is not None and s4.comm_ok is False
            assert set(s4.readings.keys()) == {"A"}
            r_a4 = s4.readings["A"]
            assert r_a4.raw_status_code == 16
            assert r_a4.is_valid is False
            assert r_a4.alarm_known is False
            assert r_a4.sequence_id == s4.sequence_id

            # 6) Mid-channel failure on RDGST? A -> A is not falsely marked completed.
            mode["fault"] = "rdgst_a"
            s5 = mon.wait_for_fresh_snapshot(after_sequence_id=s4.sequence_id, timeout_s=2.0)
            assert s5 is not None and s5.comm_ok is False
            assert dict(s5.readings) == {}
        finally:
            tr.query = orig_query  # type: ignore[method-assign]
            mon.stop(timeout_s=2.0)


@pytest.mark.parametrize("bad_field", ["krdg", "rdgst"])
def test_rereview_malformed_krdg_or_rdgst_still_queries_and_records_alarm(
    bad_field: str,
) -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend(
        f"sim://m335-malformed-{bad_field}", transport_factory=lambda _r, _t: tr
    )
    orig_query = tr.query
    alarm_queries = 0

    def _query(cmd: str) -> str:
        nonlocal alarm_queries
        c = cmd.strip()
        if c == "KRDG? A" and bad_field == "krdg":
            return "ERR_TEMP"
        if c == "RDGST? A" and bad_field == "rdgst":
            return "ERR_STATUS"
        if c == "ALARMST? A":
            alarm_queries += 1
            return "1,0"
        return orig_query(cmd)

    tr.query = _query  # type: ignore[method-assign]
    with backend:
        backend.discover_inventory(query_heater_status=True)
        mon = ThermalMonitor(backend, monitor_channels=("A",), poll_interval_s=0.02)
        mon.start()
        try:
            snap = mon.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0)
            assert snap is not None and snap.comm_ok is False
            assert alarm_queries >= 1
            if bad_field == "krdg":
                assert set(snap.readings.keys()) == {"A"}
                r_a = snap.readings["A"]
                assert math.isnan(r_a.temperature_k)
                assert r_a.is_valid is False
                assert r_a.raw_status_code == 0
                assert r_a.alarm_known is True
                assert r_a.alarm_high is True
                assert r_a.alarm_low is False
            else:
                assert dict(snap.readings) == {}
            assert snap.observed_alarms == {"A": (True, False)}
            assert "A" in snap.observed_alarm_intervals
        finally:
            tr.query = orig_query  # type: ignore[method-assign]
            mon.stop(timeout_s=2.0)


@pytest.mark.parametrize(
    "case",
    ["krdg_a_alarm_b", "krdg_a_heater_short", "setp_heater_short"],
)
def test_rereview_malformed_parse_continues_to_other_channel_and_heater_status(
    case: str,
) -> None:
    emu = Model335Emulator(initial_temp_k=300.0)
    tr = MockVisaTransport(emu)
    backend = Model335Backend(
        f"sim://m335-parse-cont-{case}", transport_factory=lambda _r, _t: tr
    )
    orig_query = tr.query
    seen_queries: list[str] = []
    armed = {"on": False}

    def _query(cmd: str) -> str:
        c = cmd.strip()
        if not armed["on"]:
            return orig_query(cmd)
        seen_queries.append(c)
        if case == "krdg_a_alarm_b":
            if c == "KRDG? A":
                return "ERR_TEMP"
            if c == "RDGST? A":
                return "0"
            if c == "ALARMST? A":
                return "0,0"
            if c == "KRDG? B":
                return "301.0"
            if c == "RDGST? B":
                return "0"
            if c == "ALARMST? B":
                return "1,0"
        elif case == "krdg_a_heater_short":
            if c == "KRDG? A":
                return "ERR_TEMP"
            if c == "ALARMST? A":
                return "0,0"
            if c == "ALARMST? B":
                return "0,0"
            if c == "HTRST? 1":
                return "2"
        elif case == "setp_heater_short":
            if c == "SETP? 1":
                return "BAD_SETP"
            if c == "HTRST? 1":
                return "2"
        return orig_query(cmd)

    tr.query = _query  # type: ignore[method-assign]
    with backend:
        backend.discover_inventory(query_heater_status=True)
        armed["on"] = True
        mon = ThermalMonitor(backend, monitor_channels=("A", "B"), poll_interval_s=0.02)
        mon.start()
        try:
            snap = mon.wait_for_fresh_snapshot(after_sequence_id=0, timeout_s=2.0)
            assert snap is not None and snap.comm_ok is False
            assert "HTRST? 1" in seen_queries
            if case == "krdg_a_alarm_b":
                assert "ALARMST? B" in seen_queries
                assert set(snap.readings.keys()) == {"A", "B"}
                r_a = snap.readings["A"]
                assert math.isnan(r_a.temperature_k)
                assert r_a.is_valid is False
                assert r_a.raw_status_code == 0
                assert r_a.alarm_known is True
                assert r_a.alarm_high is False
                assert r_a.alarm_low is False
                r_b = snap.readings["B"]
                assert r_b.temperature_k == pytest.approx(301.0)
                assert r_b.is_valid is True
                assert r_b.alarm_high is True
                assert snap.observed_alarms == {"B": (True, False)}
                assert "B" in snap.observed_alarm_intervals
            else:
                assert snap.heater_status == mc.HeaterStatus.SHORT
        finally:
            tr.query = orig_query  # type: ignore[method-assign]
            mon.stop(timeout_s=2.0)
