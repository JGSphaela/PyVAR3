"""Fault-injection and safety lifecycle tests (Issues #5 & #12)."""

import _thread
import contextvars
import errno
import json
import os
import queue
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pyvar3.cli import main as cli_main
from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.exceptions import (
    CommunicationLostError,
    InstrumentError,
    InstrumentTimeoutError,
    MeasurementAbortedError,
    ProtocolError,
    ResourceBusyError,
    SafetyLatchError,
    ShutdownError,
    StorageError,
    TransportError,
)
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.hil.bringup import run_verified_safe_shutdown
from pyvar3.instruments.b1500 import B1500Backend
from pyvar3.instruments.capabilities import (
    ADCType,
    InstrumentFamily,
    SMUModuleType,
    SMUSlotCapability,
    build_slot_capability,
    default_b1500_inventory,
    default_lab_e5270b_inventory,
)
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import (
    CancellationToken,
    CancelMode,
    SafetyLatch,
    SafetyState,
    ShutdownReport,
)
from pyvar3.instruments.session import TimeoutPolicy, VisaSessionOwner
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import FaultInjectionConfig, MockVisaTransport
from pyvar3.storage.run_store import RunStore


def _resistor_plan(*, outer: bool = False) -> ExperimentPlan:
    outer_axes = (
        (
            OuterVoltageAxis(
                role="Return",
                values_v=(0.0, 0.1, 0.2),
                current_compliance_a=0.01,
            ),
        )
        if outer
        else ()
    )
    const_biases = (
        () if outer else (ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),)
    )
    return ExperimentPlan(
        name="safety_test",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.0,
            stop_v=0.5,
            steps=21,
            current_compliance_a=0.01,
        ),
        outer_axes=outer_axes,
        constant_biases=const_biases,
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
            max_differential_voltage={"Force-Return": 1.0},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )


def test_timeout_policy_forbids_infinite_wait():
    with pytest.raises(ValueError):
        TimeoutPolicy(command_s=0.0)
    with pytest.raises(ValueError):
        TimeoutPolicy(sweep_s=-1.0)
    with pytest.raises(ValueError):
        TimeoutPolicy(connect_s=float("inf"))


def test_exclusive_session_ownership_blocks_concurrent_open_and_closes_owned_rm():
    s1 = VisaSessionOwner("sim://e5270b")
    s2 = VisaSessionOwner("sim://e5270b")
    s1.open()
    try:
        with pytest.raises(ResourceBusyError, match="already owned"):
            s2.open()
    finally:
        s1.close()

    # After close, resource is cleanly re-acquireable.
    with s2 as owner:
        assert owner.is_open
    assert not s2.is_open

    # External/shared ResourceManager is NOT closed by per-session close().
    mock_rm = MagicMock()
    mock_res = MagicMock()
    import pyvisa

    mock_res.__class__ = pyvisa.resources.MessageBasedResource
    mock_rm.open_resource.return_value = mock_res
    s_ext = VisaSessionOwner("GPIB0::17::INSTR", resource_manager=mock_rm)
    s_ext.open()
    mock_rm.open_resource.assert_called_with(
        "GPIB0::17::INSTR",
        access_mode=pyvisa.constants.AccessModes.exclusive_lock,
        open_timeout=5000,
    )
    s_ext.close()
    mock_res.close.assert_called_once()
    mock_rm.close.assert_not_called()

    # VI_ERROR_RSRC_LOCKED maps to ResourceBusyError and cleans up local/OS locks.
    mock_rm_locked = MagicMock()
    mock_rm_locked.open_resource.side_effect = pyvisa.VisaIOError(
        pyvisa.constants.VI_ERROR_RSRC_LOCKED
    )
    s_locked = VisaSessionOwner("GPIB0::18::INSTR", resource_manager=mock_rm_locked)
    with pytest.raises(ResourceBusyError, match="exclusively locked"):
        s_locked.open()
    # Fallback succeeds if backend rejects AccessModes.exclusive_lock with VI_ERROR_NSUP_OPER.
    mock_rm_nsup = MagicMock()
    mock_rm_nsup.open_resource.side_effect = [
        pyvisa.VisaIOError(pyvisa.constants.VI_ERROR_NSUP_OPER),
        mock_res,
    ]
    s_nsup = VisaSessionOwner("GPIB0::18::INSTR", resource_manager=mock_rm_nsup)
    s_nsup.open()
    assert mock_rm_nsup.open_resource.call_count == 2
    s_nsup.close()


def test_active_abort_interrupts_hung_xe_via_ab_or_dcl_and_confirms_shutdown(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.03,
    )
    faults = FaultInjectionConfig(hang_xe_forever=True)
    transport = MockVisaTransport(emu, faults=faults)
    backend = E5270BBackend(
        "MOCK::HANG",
        timeouts=TimeoutPolicy(command_s=1.0, poll_interval_s=0.01, abort_s=0.08, sweep_s=5.0),
        transport_factory=lambda _res, _to: transport,
    )
    engine = SweepEngine(backend)
    token = CancellationToken()
    xe_in_flight = threading.Event()

    def _trigger_abort():
        assert xe_in_flight.wait(timeout=3.0)
        time.sleep(0.02)
        token.request_active_abort("Operator emergency stop")

    t = threading.Thread(target=_trigger_abort, daemon=True)
    t.start()

    with pytest.raises(MeasurementAbortedError) as exc_info:
        engine.run(
            _resistor_plan(),
            tmp_path,
            cancel_token=token,
            on_xe_in_flight=xe_in_flight.set,
        )
    t.join(timeout=2.0)

    rep = exc_info.value.shutdown_report
    assert rep is not None
    assert rep.confirmed_safe is True
    assert rep.abort_escalated_to_device_clear is True
    assert rep.abort_latency_s is not None
    assert "CM 0" in rep.steps_executed
    assert emu.auto_cal_enabled is False
    assert backend.safety_latch.state == SafetyState.SAFE
    assert any(op == "CLEAR" for op, _ in transport.history)
    assert any(op == "WRITE" and cmd == "IN" for op, cmd in transport.history)
    assert any(op == "WRITE" and cmd == "CL" for op, cmd in transport.history)
    assert any(op == "WRITE" and cmd == "CM 0" for op, cmd in transport.history)


def test_stop_after_curve_completes_first_curve_before_exiting(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend = E5270BBackend(
        "MOCK::CURVE_STOP",
        transport_factory=lambda _res, _to: MockVisaTransport(emu),
    )
    engine = SweepEngine(backend)
    token = CancellationToken()

    def _on_chunk(chunk):
        if chunk.chunk_id == 0:
            token.request_stop_after_curve("Finish after curve 0")

    with pytest.raises(MeasurementAbortedError) as exc_info:
        engine.run(_resistor_plan(outer=True), tmp_path, cancel_token=token, on_chunk=_on_chunk)

    assert exc_info.value.completed_chunks == 1
    assert exc_info.value.shutdown_report.confirmed_safe is True
    status = json.loads((exc_info.value.run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "ABORTED"
    assert status["completed_chunks"] == 1


def test_failed_shutdown_latches_unknown_output_state_and_blocks_next_run(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    faults = FaultInjectionConfig(fail_shutdown_cmd_prefix="CL")
    backend = E5270BBackend(
        "MOCK::FAIL_SHUTDOWN",
        transport_factory=lambda _res, _to: MockVisaTransport(emu, faults=faults),
    )
    engine = SweepEngine(backend)

    with pytest.raises(ShutdownError, match="could not be verified"):
        engine.run(_resistor_plan(), tmp_path)

    assert backend.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    # Status file MUST NOT claim COMPLETED when shutdown failed!
    run_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    status = json.loads((run_dirs[0] / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "UNKNOWN_OUTPUT_STATE"

    # Subsequent run is strictly blocked until explicit operator recovery!
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        engine.run(_resistor_plan(), tmp_path)

    backend.safety_latch.acknowledge_recovery("Verified front panel outputs OFF")
    assert backend.safety_latch.state == SafetyState.SAFE


def test_timeout_during_xe_still_runs_verified_shutdown_and_marks_failed(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.05,
    )
    faults = FaultInjectionConfig(hang_xe_forever=True)
    backend = E5270BBackend(
        "MOCK::XE_TIMEOUT",
        timeouts=TimeoutPolicy(command_s=0.5, poll_interval_s=0.01, sweep_s=0.06, abort_s=0.06),
        transport_factory=lambda _res, _to: MockVisaTransport(emu, faults=faults),
    )
    with pytest.raises(InstrumentTimeoutError):
        SweepEngine(backend).run(_resistor_plan(), tmp_path)

    assert backend.safety_latch.state == SafetyState.SAFE
    run_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    status = json.loads((run_dirs[0] / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "FAILED"


def test_observer_callback_exception_does_not_corrupt_store_or_skip_shutdown(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend = E5270BBackend(
        "MOCK::OBS_ERR",
        transport_factory=lambda _res, _to: MockVisaTransport(emu),
    )

    def _bad_plot(_chunk):
        raise RuntimeError("Plot widget crashed!")

    res = SweepEngine(backend).run(_resistor_plan(), tmp_path, on_chunk=_bad_plot)
    assert res.final_state == "COMPLETED"
    assert res.completed_chunks == 1
    assert res.shutdown_report.confirmed_safe is True
    assert len(res.observer_errors) == 1
    assert backend.safety_latch.state == SafetyState.SAFE


def test_read_stb_failure_during_xe_and_ab_interrupts_via_device_clear(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.05,
    )
    transport = MockVisaTransport(emu)
    orig_write = transport.write
    orig_stb = transport.read_stb

    def _write_arm_poll_failure(cmd: str) -> None:
        orig_write(cmd)
        if cmd.strip().upper() == "XE":
            # Simulate poll failing mid-acquisition AND during AB follow-up poll!
            transport.faults.fail_read_stb = True

    transport.write = _write_arm_poll_failure  # type: ignore[method-assign]
    backend = E5270BBackend(
        "MOCK::POLL_FAIL",
        timeouts=TimeoutPolicy(command_s=1.0, poll_interval_s=0.01, abort_s=0.05, sweep_s=2.0),
        transport_factory=lambda _res, _to: transport,
    )
    with pytest.raises(TransportError, match="Injected read_stb failure"):
        SweepEngine(backend).run(_resistor_plan(), tmp_path)

    # Active sweep MUST have been interrupted via AB + DCL before shutdown IN/CL!
    assert emu.executing_xe is False
    assert emu.enabled_channels == set()
    ops = transport.history
    xe_idx = next(i for i, (op, cmd) in enumerate(ops) if op == "WRITE" and cmd == "XE")
    in_idx = next(i for i, (op, cmd) in enumerate(ops) if op == "WRITE" and cmd == "IN")
    dcl_indices = [i for i, (op, _) in enumerate(ops) if op == "CLEAR"]
    assert any(xe_idx < i < in_idx for i in dcl_indices)
    assert backend.safety_latch.state == SafetyState.SAFE

    # Also verify poll failure inside active-abort's AB wait loop escalates directly to DCL.
    transport.read_stb = orig_stb  # type: ignore[method-assign]
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.04,
    )
    t2 = MockVisaTransport(emu2)
    token2 = CancellationToken()

    def _break_stb_on_ab(cmd: str) -> None:
        MockVisaTransport.write(t2, cmd)
        if cmd.strip().upper() == "AB":
            t2.faults.fail_read_stb = True

    t2.write = _break_stb_on_ab  # type: ignore[method-assign]
    b2 = E5270BBackend(
        "MOCK::AB_POLL_FAIL",
        timeouts=TimeoutPolicy(command_s=1.0, poll_interval_s=0.01, abort_s=0.2, sweep_s=2.0),
        transport_factory=lambda _res, _to: t2,
    )
    with pytest.raises(MeasurementAbortedError) as exc2:
        SweepEngine(b2).run(
            _resistor_plan(),
            tmp_path / "ab_poll",
            cancel_token=token2,
            on_xe_in_flight=lambda: token2.request_active_abort("abort during poll test"),
        )
    assert exc2.value.shutdown_report is not None
    assert exc2.value.shutdown_report.abort_escalated_to_device_clear is True
    assert exc2.value.shutdown_report.confirmed_safe is True


@pytest.mark.parametrize("bad_lop", ["LOP", "LOP00,00", "LOP00,XX,00,00,00,00,00,00"])
def test_incomplete_or_malformed_lop_rejected_even_when_wz_zero(tmp_path, bad_lop):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    transport = MockVisaTransport(emu)
    orig_query = transport.query

    def _bad_lop_query(cmd: str) -> str:
        resp = orig_query(cmd)
        if cmd.strip().upper() == "LOP?":
            return f"{bad_lop}\r\n"
        return resp

    transport.query = _bad_lop_query  # type: ignore[method-assign]
    backend = E5270BBackend(
        f"MOCK::BAD_LOP::{bad_lop}",
        transport_factory=lambda _res, _to: transport,
    )
    with pytest.raises(ShutdownError) as exc:
        SweepEngine(backend).run(_resistor_plan(), tmp_path)

    assert exc.value.shutdown_report.confirmed_safe is False
    assert backend.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE


def test_persisted_safety_latch_blocks_new_backend_and_recovers_via_safe_shutdown(tmp_path):
    resource = "MOCK::PERSIST_RESOURCE"
    emu_bad = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    bad_transport = MockVisaTransport(
        emu_bad, faults=FaultInjectionConfig(fail_shutdown_cmd_prefix="CL")
    )
    b1 = E5270BBackend(resource, transport_factory=lambda _r, _t: bad_transport)
    with pytest.raises(ShutdownError):
        SweepEngine(b1).run(_resistor_plan(), tmp_path / "run1")

    # A completely fresh backend (and mixed-case VISA string) stays latched in UNKNOWN_OUTPUT_STATE!
    emu_ok = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    clean_transport = MockVisaTransport(emu_ok)
    b2 = E5270BBackend(resource.lower(), transport_factory=lambda _r, _t: clean_transport)
    with pytest.raises(SafetyLatchError, match="safe-shutdown"):
        SweepEngine(b2).run(_resistor_plan(), tmp_path / "run2")
    # Never opened or emitted commands on the blocked backend!
    assert clean_transport.history == []

    # Verified safe-shutdown queries IN -> CL -> LOP? -> WZ? and clears the persisted latch.
    sd_report = run_verified_safe_shutdown(
        resource,
        family=InstrumentFamily.E5270B,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_ok),
    )
    assert sd_report["confirmed_safe"] is True
    assert sd_report["latch_state"] == "SAFE"

    # Now a third fresh backend can energize cleanly!
    b3 = E5270BBackend(resource, transport_factory=lambda _r, _t: MockVisaTransport(emu_ok))
    res3 = SweepEngine(b3).run(_resistor_plan(), tmp_path / "run3")
    assert res3.final_state == "COMPLETED"


def test_inventory_override_still_verifies_live_instrument_and_slots(tmp_path):
    supplied_e5270b = default_lab_e5270b_inventory(verified_via_discovery=True)

    # 1. Wrong mainframe family connected (B1500 instead of E5270B) must fail BEFORE energizing!
    emu_b1500 = FlexInstrumentEmulator(family=InstrumentFamily.B1500)
    t_b1500 = MockVisaTransport(emu_b1500)
    b_mismatch = E5270BBackend("MOCK::MISMATCH", transport_factory=lambda _r, _t: t_b1500)
    with pytest.raises(ProtocolError, match="does not identify as E5270"):
        SweepEngine(b_mismatch).run(_resistor_plan(), tmp_path / "m1", inventory=supplied_e5270b)
    assert not any(
        op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE")) for op, cmd in t_b1500.history
    )
    assert any(op == "QUERY_TX" and cmd == "*IDN?" for op, cmd in t_b1500.history)

    # 2. Same E5270B mainframe model, but slot 4 has E5281B instead of expected E5287A!
    slots_modified = dict(supplied_e5270b.slots)
    slots_modified[4] = build_slot_capability(4, SMUModuleType.E5281B, revision="0")
    inv_different_slot = default_lab_e5270b_inventory(verified_via_discovery=True)
    from dataclasses import replace

    inv_wrong = replace(inv_different_slot, slots=slots_modified)
    emu_wrong_card = FlexInstrumentEmulator(family=InstrumentFamily.E5270B, inventory=inv_wrong)
    t_card = MockVisaTransport(emu_wrong_card)
    b_card = E5270BBackend("MOCK::SLOT_MISMATCH", transport_factory=lambda _r, _t: t_card)
    with pytest.raises(ProtocolError, match="failed --inventory identity verification"):
        SweepEngine(b_card).run(_resistor_plan(), tmp_path / "m2", inventory=supplied_e5270b)
    assert not any(
        op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE")) for op, cmd in t_card.history
    )


def test_pre_energize_marker_survives_subprocess_hard_exit_and_fails_closed(tmp_path, monkeypatch):
    resource = "MOCK::SUBPROC_HARD_EXIT"
    child_code = """
import os, sys
from pathlib import Path
from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings, ConstantBias, ExperimentPlan, InnerSweepAxis,
    ProtectionPolicy, TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

res = sys.argv[1]
out_dir = Path(sys.argv[2])
emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.05,
)
backend = E5270BBackend(res, transport_factory=lambda _r, _t: MockVisaTransport(emu))
plan = ExperimentPlan(
    name="crash_mid_xe",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.5, steps=11, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
def _hard_exit():
    assert emu.executing_xe and emu.enabled_channels
    os._exit(99)

SweepEngine(backend).run(plan, out_dir, on_xe_in_flight=_hard_exit)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, resource, str(tmp_path / "sub_run")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 99, proc.stderr

    # Fresh SafetyLatch / backend in next process sees UNKNOWN_OUTPUT_STATE and blocks!
    assert SafetyLatch(resource).state == SafetyState.UNKNOWN_OUTPUT_STATE
    emu_next = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    t_next = MockVisaTransport(emu_next)
    b_next = E5270BBackend(resource, transport_factory=lambda _r, _t: t_next)
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        SweepEngine(b_next).run(_resistor_plan(), tmp_path / "blocked")
    assert t_next.history == []

    # Verified safe shutdown clears the persisted ENERGIZED crash marker.
    sd = run_verified_safe_shutdown(
        resource,
        family=InstrumentFamily.E5270B,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_next),
    )
    assert sd["confirmed_safe"] is True
    assert SafetyLatch(resource).state == SafetyState.SAFE

    # Fail closed if latch root is not a directory OR pre-energize marker write fails!
    res_io = "MOCK::MARKER_WRITE_FAIL"
    bad_latch_dir = tmp_path / "not_a_directory"
    bad_latch_dir.write_text("file-blocking-mkdir", encoding="utf-8")
    bad_latch = SafetyLatch(res_io, state_dir=bad_latch_dir)
    assert bad_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    emu_io = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    t_io = MockVisaTransport(emu_io)
    b_io = E5270BBackend(
        res_io,
        safety_latch=bad_latch,
        transport_factory=lambda _r, _t: t_io,
    )
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        SweepEngine(b_io).run(_resistor_plan(), tmp_path / "marker_dir_fail")
    assert t_io.history == []

    import pyvar3.instruments.safety as safety_mod

    write_fail_dir = tmp_path / "write_fail_latch_dir"
    write_fail_dir.mkdir()
    write_fail_latch = SafetyLatch(res_io, state_dir=write_fail_dir)
    assert write_fail_latch.state == SafetyState.SAFE
    orig_replace = safety_mod.os.replace

    def _fail_marker_replace(src, dst):
        if Path(dst).parent == write_fail_dir:
            raise OSError(errno.ENOSPC, "Simulated no space left for safety marker")
        return orig_replace(src, dst)

    monkeypatch.setattr(safety_mod.os, "replace", _fail_marker_replace)
    t_io2 = MockVisaTransport(emu_io)
    b_io2 = E5270BBackend(
        res_io,
        safety_latch=write_fail_latch,
        transport_factory=lambda _r, _t: t_io2,
    )
    with pytest.raises(SafetyLatchError, match="Failed persisting safety marker"):
        SweepEngine(b_io2).run(_resistor_plan(), tmp_path / "marker_write_fail")
    assert b_io2.safety_latch.state != SafetyState.ENERGIZED
    assert not any(
        op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE")) for op, cmd in t_io2.history
    )


def test_cross_process_exclusive_ownership_blocks_concurrent_cli_and_recovery(tmp_path):
    resource = "MOCK::CROSS_PROC_LOCK"
    ready_file = tmp_path / "child_ready.txt"
    stop_file = tmp_path / "child_stop.txt"
    holder_code = """
import sys, time
from pathlib import Path
from pyvar3.instruments.session import VisaSessionOwner
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

res = sys.argv[1]
ready = Path(sys.argv[2])
stop = Path(sys.argv[3])
emu = FlexInstrumentEmulator()
with VisaSessionOwner(res, transport_factory=lambda _r, _t: MockVisaTransport(emu)):
    ready.write_text("LOCKED", encoding="utf-8")
    deadline = time.monotonic() + 10.0
    while not stop.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, resource, str(ready_file), str(stop_file)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        err_out = proc.stderr.read() if proc.poll() is not None and proc.stderr else ""
        assert ready_file.is_file(), f"child exited early: rc={proc.poll()} stderr={err_out}"

        # Another process cannot open session, run safe-shutdown, or clear latch offline!
        with pytest.raises(ResourceBusyError):
            VisaSessionOwner(
                resource,
                transport_factory=lambda _r, _t: MockVisaTransport(FlexInstrumentEmulator()),
            ).open()

        with pytest.raises(ResourceBusyError):
            run_verified_safe_shutdown(
                resource,
                family=InstrumentFamily.E5270B,
                transport_factory=lambda _r, _t: MockVisaTransport(FlexInstrumentEmulator()),
            )

        assert (
            cli_main(
                [
                    "safe-shutdown",
                    "--resource",
                    resource,
                    "--acknowledge-offline-note",
                    "Should be rejected while held",
                ]
            )
            == 2
        )
    finally:
        stop_file.write_text("STOP", encoding="utf-8")
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        assert proc.returncode == 0

    # Lock released cleanly after child exits!
    with VisaSessionOwner(
        resource,
        transport_factory=lambda _r, _t: MockVisaTransport(FlexInstrumentEmulator()),
    ) as owner:
        assert owner.is_open

    # Even an abrupt child crash releases OS file lock automatically!
    crash_res = "MOCK::CRASH_LOCK_RELEASE"
    crash_code = """
import os, sys
from pyvar3.instruments.session import VisaSessionOwner
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

VisaSessionOwner(
    sys.argv[1],
    transport_factory=lambda _r, _t: MockVisaTransport(FlexInstrumentEmulator()),
).open()
os._exit(42)
"""
    crash_proc = subprocess.run(
        [sys.executable, "-c", crash_code, crash_res],
        stdin=subprocess.DEVNULL,
        timeout=10.0,
        check=False,
    )
    assert crash_proc.returncode == 42
    with VisaSessionOwner(
        crash_res,
        transport_factory=lambda _r, _t: MockVisaTransport(FlexInstrumentEmulator()),
    ) as recovered_owner:
        assert recovered_owner.is_open


def test_shutdown_cm0_failure_latches_unknown_output_state(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    faults = FaultInjectionConfig(fail_shutdown_cmd_prefix="CM")
    # Allow initialize_session CM 0 to pass first, then arm CM failure right before shutdown!
    transport = MockVisaTransport(emu)
    orig_write = transport.write

    def _fail_shutdown_cm(cmd: str) -> None:
        if cmd.strip().upper() == "CL":
            transport.faults.fail_shutdown_cmd_prefix = "CM"
        orig_write(cmd)

    transport.write = _fail_shutdown_cm  # type: ignore[method-assign]
    backend = E5270BBackend(
        "MOCK::FAIL_CM_SHUTDOWN",
        transport_factory=lambda _r, _t: transport,
    )
    with pytest.raises(ShutdownError, match="CM 0 failed"):
        SweepEngine(backend).run(_resistor_plan(), tmp_path / "cm_fail")
    assert backend.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    assert faults.fail_shutdown_cmd_prefix == "CM"


def test_live_unt_discovery_beats_manual_slots_and_rejects_conflicts(tmp_path):
    # Live E5270B reports E5287A in slot 4; passing BOTH wrong inventory and wrong manual_slots
    # declaring E5281B in slot 4 MUST reject conflict before emitting CN/DV/WV/XE!
    wrong_slots = dict(default_lab_e5270b_inventory(verified_via_discovery=False).slots)
    wrong_slots[4] = build_slot_capability(4, SMUModuleType.E5281B, revision="0")
    wrong_inv = replace(
        default_lab_e5270b_inventory(verified_via_discovery=False), slots=wrong_slots
    )
    emu_live = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    t_live = MockVisaTransport(emu_live)
    b_live = E5270BBackend("MOCK::CONFLICT_E5270B", transport_factory=lambda _r, _t: t_live)
    with pytest.raises(ProtocolError, match="conflicts with manual_slots"):
        SweepEngine(b_live).run(
            _resistor_plan(),
            tmp_path / "conflict_e5270b",
            inventory=wrong_inv,
            manual_slots=wrong_slots,
        )
    assert not any(
        op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE")) for op, cmd in t_live.history
    )

    # Matching manual_slots alongside succeeding UNT? 1 keeps verified_via_discovery=True!
    b_match = E5270BBackend(
        "MOCK::MATCH_E5270B",
        transport_factory=lambda _r, _t: MockVisaTransport(emu_live),
    )
    b_match.connect()
    try:
        inv_match = b_match.discover_inventory(
            manual_slots=default_lab_e5270b_inventory(verified_via_discovery=False).slots
        )
    finally:
        b_match.close()
    assert inv_match.verified_via_discovery is True

    # Same live UNT? priority check on B1500Backend!
    wrong_b1500_slots = dict(default_b1500_inventory(verified_via_discovery=False).slots)
    wrong_b1500_slots[1] = build_slot_capability(1, SMUModuleType.B1511B, revision="0")
    emu_b = FlexInstrumentEmulator(family=InstrumentFamily.B1500)
    b_b1500 = B1500Backend(
        "MOCK::CONFLICT_B1500", transport_factory=lambda _r, _t: MockVisaTransport(emu_b)
    )
    b_b1500.connect()
    try:
        with pytest.raises(ProtocolError, match="conflicts with manual_slots"):
            b_b1500.discover_inventory(manual_slots=wrong_b1500_slots)
    finally:
        b_b1500.close()

    # Genuine UNT? failure on E5270B falls back to manual_slots with verified_via_discovery=False.
    t_fallback = MockVisaTransport(emu_live)
    orig_query = t_fallback.query

    def _no_unt(cmd: str) -> str:
        if cmd.startswith("UNT?"):
            raise TransportError("UNT? unsupported")
        return orig_query(cmd)

    t_fallback.query = _no_unt  # type: ignore[method-assign]
    b_fb = E5270BBackend("MOCK::FB_E5270B", transport_factory=lambda _r, _t: t_fallback)
    b_fb.connect()
    try:
        inv_fb = b_fb.discover_inventory(manual_slots=wrong_slots)
        assert inv_fb.verified_via_discovery is False
        assert inv_fb.slots[4].module_type == SMUModuleType.E5281B
    finally:
        b_fb.close()


def test_canonical_visa_keys_aliases_and_legacy_markers(tmp_path):
    import hashlib
    from pathlib import Path

    import pyvisa

    from pyvar3.instruments.resource_id import canonicalize_resource_name
    from pyvar3.instruments.safety import default_latch_dir

    # 1. All equivalent VISA spellings canonicalize to the exact same key.
    assert canonicalize_resource_name("GPIB::17") == "GPIB0::17::INSTR"
    assert canonicalize_resource_name("gpib::17") == "GPIB0::17::INSTR"
    assert canonicalize_resource_name("gpib0::17::instr") == "GPIB0::17::INSTR"
    assert (
        canonicalize_resource_name("tcpip::192.168.1.10::inst0::instr")
        == canonicalize_resource_name("TCPIP0::192.168.1.10::INSTR")
    )
    assert canonicalize_resource_name("asrl1") == canonicalize_resource_name("ASRL1::INSTR")

    # 2. ENERGIZED / fault marker persisted under long spelling blocks short & mixed-case!
    latch_long = SafetyLatch("GPIB0::17::INSTR")
    latch_long.mark_energized()
    assert SafetyLatch("GPIB::17").state == SafetyState.UNKNOWN_OUTPUT_STATE
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        SafetyLatch("gpib0::17::instr").assert_can_energize()
    SafetyLatch("gpib::17").acknowledge_recovery("Verified GPIB0::17::INSTR outputs OFF")
    assert SafetyLatch("GPIB0::17::INSTR").state == SafetyState.SAFE

    # 3. Legacy marker written under pre-canonicalization sha256("GPIB::17") filename still blocks!
    legacy_digest = hashlib.sha256(b"GPIB::17").hexdigest()[:24]
    legacy_dir: Path = default_latch_dir()
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_file = legacy_dir / f"{legacy_digest}.json"
    legacy_file.write_text(
        json.dumps(
            {
                "resource": "GPIB::17",
                "normalized_resource": "GPIB::17",
                "state": "UNKNOWN_OUTPUT_STATE",
                "fault_reason": "Legacy pre-canonical shutdown failure",
            }
        ),
        encoding="utf-8",
    )
    latch_canon = SafetyLatch("GPIB0::17::INSTR")
    assert latch_canon.state == SafetyState.UNKNOWN_OUTPUT_STATE
    latch_canon.acknowledge_recovery("Cleared legacy short-spelling marker")
    assert not legacy_file.exists()
    assert latch_canon.state == SafetyState.SAFE

    # 4. Cross-process exclusive lock blocks alternate VISA spellings!
    ready_file = tmp_path / "canon_lock_ready.txt"
    stop_file = tmp_path / "canon_lock_stop.txt"
    holder_code = """
import sys, time
from pathlib import Path
from pyvar3.instruments.session import VisaSessionOwner
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

res, ready, stop = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
emu = FlexInstrumentEmulator()
with VisaSessionOwner(res, transport_factory=lambda _r, _t: MockVisaTransport(emu)):
    ready.write_text("LOCKED", encoding="utf-8")
    deadline = time.monotonic() + 10.0
    while not stop.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
"""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            holder_code,
            "GPIB0::17::INSTR",
            str(ready_file),
            str(stop_file),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready_file.is_file()

        with pytest.raises(ResourceBusyError):
            VisaSessionOwner(
                "GPIB::17",
                transport_factory=lambda _r, _t: MockVisaTransport(FlexInstrumentEmulator()),
            ).open()
        with pytest.raises(ResourceBusyError):
            VisaSessionOwner(
                "gpib::17",
                transport_factory=lambda _r, _t: MockVisaTransport(FlexInstrumentEmulator()),
            ).open()
        assert (
            cli_main(
                [
                    "safe-shutdown",
                    "--resource",
                    "GPIB::17",
                    "--acknowledge-offline-note",
                    "Must fail while GPIB0::17::INSTR is locked",
                ]
            )
            == 2
        )
    finally:
        stop_file.write_text("STOP", encoding="utf-8")
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        assert proc.returncode == 0

    with VisaSessionOwner(
        "GPIB::17",
        transport_factory=lambda _r, _t: MockVisaTransport(FlexInstrumentEmulator()),
    ) as owner_after:
        assert owner_after.is_open

    # 5. Configured VISA alias resolved via ResourceManager shares latch and exclusive lock!
    mock_rm = MagicMock()
    mock_rm.resource_info.return_value = pyvisa.highlevel.ResourceInfo(
        pyvisa.constants.InterfaceType.gpib,
        0,
        "INSTR",
        "GPIB0::17::INSTR",
        "E5270B_LAB",
    )

    SafetyLatch("GPIB0::17::INSTR").mark_energized()
    emu_alias = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    t_alias = MockVisaTransport(emu_alias)
    b_alias = E5270BBackend(
        "E5270B_LAB",
        resource_manager=mock_rm,
        transport_factory=lambda _r, _t: t_alias,
    )
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        SweepEngine(b_alias).run(_resistor_plan(), tmp_path / "alias_blocked")
    assert [entry for entry in t_alias.history if entry[0] != "CLOSE"] == []

    # Active session opened by alias locks out alternate canonical spelling!
    sd_rep = run_verified_safe_shutdown(
        "E5270B_LAB",
        family=InstrumentFamily.E5270B,
        resource_manager=mock_rm,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_alias),
    )
    assert sd_rep["confirmed_safe"] is True
    assert SafetyLatch("GPIB0::17::INSTR").state == SafetyState.SAFE

    s_alias = VisaSessionOwner(
        "E5270B_LAB",
        resource_manager=mock_rm,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_alias),
    )
    s_alias.open()
    try:
        with pytest.raises(ResourceBusyError):
            VisaSessionOwner(
                "GPIB::17",
                transport_factory=lambda _r, _t: MockVisaTransport(emu_alias),
            ).open()
    finally:
        s_alias.close()


def test_reassigned_alias_recovery_preserves_other_canonical_and_ambiguous_markers(
    tmp_path, monkeypatch
):
    import pyvisa

    from pyvar3.instruments.resource_id import resource_digest
    from pyvar3.instruments.safety import default_latch_dir

    def _rm_for(target_canonical: str, alias: str = "LAB_SMU") -> MagicMock:
        rm = MagicMock()

        def _info(res: str) -> pyvisa.highlevel.ResourceInfo:
            up = res.strip().upper()
            if up in (alias, target_canonical):
                return pyvisa.highlevel.ResourceInfo(
                    pyvisa.constants.InterfaceType.gpib,
                    0,
                    "INSTR",
                    target_canonical,
                    alias,
                )
            return pyvisa.highlevel.ResourceInfo(
                pyvisa.constants.InterfaceType.gpib,
                0,
                "INSTR",
                up,
                None,
            )

        rm.resource_info.side_effect = _info
        return rm

    rm_17 = _rm_for("GPIB0::17::INSTR")
    rm_18 = _rm_for("GPIB0::18::INSTR")
    latch_dir = default_latch_dir()
    marker_17 = latch_dir / f"{resource_digest('GPIB0::17::INSTR')}.json"
    marker_alias = latch_dir / f"{resource_digest('LAB_SMU')}.json"

    # 1. Mark energized while LAB_SMU resolves to GPIB0::17::INSTR.
    canon_17, aliases_17 = (
        rm_17.resource_info("LAB_SMU").resource_name,
        frozenset({"LAB_SMU"}),
    )
    latch_17 = SafetyLatch("LAB_SMU")
    latch_17.bind_canonical_resource(canon_17, aliases=aliases_17)
    latch_17.mark_energized()
    assert marker_17.is_file()

    # Reassign LAB_SMU -> GPIB0::18::INSTR and verify address 18 safe shutdown.
    emu_18 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    sd_18 = run_verified_safe_shutdown(
        "LAB_SMU",
        family=InstrumentFamily.E5270B,
        resource_manager=rm_18,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_18),
    )
    assert sd_18["confirmed_safe"] is True
    assert sd_18["canonical_resource"] == "GPIB0::18::INSTR"
    assert sd_18["latch_state"] == "SAFE"

    # Address 17 MUST remain latched and blocked!
    assert marker_17.is_file()
    assert SafetyLatch("GPIB0::17::INSTR").state == SafetyState.UNKNOWN_OUTPUT_STATE
    assert SafetyLatch("GPIB::17").state == SafetyState.UNKNOWN_OUTPUT_STATE
    t_blocked_17 = MockVisaTransport(emu_18)
    b_blocked_17 = E5270BBackend(
        "GPIB0::17::INSTR",
        transport_factory=lambda _r, _t: t_blocked_17,
    )
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        SweepEngine(b_blocked_17).run(_resistor_plan(), tmp_path / "blocked_17")
    assert t_blocked_17.history == []

    # Reassigned alias LAB_SMU -> address 18 CAN run without being blocked or deleting 17.
    b_18 = E5270BBackend(
        "LAB_SMU",
        resource_manager=rm_18,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_18),
    )
    res_18 = SweepEngine(b_18).run(_resistor_plan(), tmp_path / "run_18")
    assert res_18.final_state == "COMPLETED"
    assert marker_17.is_file()

    # Unresolved offline alias latch MUST block and refuse to clear concrete address 17.
    latch_offline = SafetyLatch("LAB_SMU")
    assert latch_offline.state == SafetyState.UNKNOWN_OUTPUT_STATE
    with pytest.raises(SafetyLatchError, match="GPIB0::17::INSTR"):
        latch_offline.acknowledge_recovery("Cannot prove 17 is safe without RM")
    assert marker_17.is_file()

    # Explicitly shutting down GPIB0::17::INSTR clears 17 cleanly.
    emu_17 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    sd_17 = run_verified_safe_shutdown(
        "GPIB0::17::INSTR",
        family=InstrumentFamily.E5270B,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_17),
    )
    assert sd_17["confirmed_safe"] is True
    assert sd_17["latch_state"] == "SAFE"
    assert not marker_17.exists()
    assert SafetyLatch("GPIB0::17::INSTR").state == SafetyState.SAFE

    # 2. Unresolved legacy alias marker blocks runs and is preserved by live shutdown.
    latch_17_again = SafetyLatch("LAB_SMU")
    latch_17_again.bind_canonical_resource("GPIB0::17::INSTR", aliases=frozenset({"LAB_SMU"}))
    latch_17_again.mark_energized()
    assert marker_17.is_file()

    latch_dir.mkdir(parents=True, exist_ok=True)
    marker_alias.write_text(
        json.dumps(
            {
                "resource": "LAB_SMU",
                "normalized_resource": "LAB_SMU",
                "state": "UNKNOWN_OUTPUT_STATE",
                "fault_reason": "Legacy alias-only marker without concrete address",
            }
        ),
        encoding="utf-8",
    )

    t_alias_blocked = MockVisaTransport(emu_18)
    b_alias_blocked = E5270BBackend(
        "LAB_SMU",
        resource_manager=rm_18,
        transport_factory=lambda _r, _t: t_alias_blocked,
    )
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        SweepEngine(b_alias_blocked).run(_resistor_plan(), tmp_path / "ambig_blocked")
    assert t_alias_blocked.history == []

    sd_ambig = run_verified_safe_shutdown(
        "LAB_SMU",
        family=InstrumentFamily.E5270B,
        resource_manager=rm_18,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_18),
    )
    assert sd_ambig["confirmed_safe"] is True
    assert sd_ambig["canonical_resource"] == "GPIB0::18::INSTR"
    assert sd_ambig["latch_state"] == "UNKNOWN_OUTPUT_STATE"
    assert marker_alias.is_file()
    assert marker_17.is_file()

    monkeypatch.setattr("pyvar3.cli.run_verified_safe_shutdown", lambda *_a, **_kw: sd_ambig)
    assert cli_main(["safe-shutdown", "--resource", "LAB_SMU"]) == 2

    # Offline ack on concrete GPIB0::18::INSTR preserves unresolved LAB_SMU marker.
    latch_18_only = SafetyLatch("GPIB0::18::INSTR")
    latch_18_only.bind_canonical_resource("GPIB0::18::INSTR", aliases=frozenset({"LAB_SMU"}))
    with pytest.raises(SafetyLatchError, match="LAB_SMU"):
        latch_18_only.acknowledge_recovery("Target concrete 18 should not wipe LAB_SMU")
    assert marker_alias.is_file()

    # Explicit offline ack naming LAB_SMU (resolved to 18) clears LAB_SMU.json, leaving 17 intact.
    latch_explicit = SafetyLatch("LAB_SMU")
    latch_explicit.bind_canonical_resource("GPIB0::18::INSTR", aliases=frozenset({"LAB_SMU"}))
    latch_explicit.acknowledge_recovery("Verified all instruments using LAB_SMU are OFF")
    assert latch_explicit.state == SafetyState.SAFE
    assert not marker_alias.exists()
    assert marker_17.is_file()
    assert SafetyLatch("GPIB0::17::INSTR").state == SafetyState.UNKNOWN_OUTPUT_STATE


def test_unresolved_legacy_alias_marker_blocks_direct_concrete_visa_and_sim_unaffected(tmp_path):
    from pyvar3.instruments.resource_id import resource_digest
    from pyvar3.instruments.safety import default_latch_dir

    latch_dir = default_latch_dir()
    latch_dir.mkdir(parents=True, exist_ok=True)
    marker_alias = latch_dir / f"{resource_digest('LAB_SMU')}.json"
    marker_alias.write_text(
        json.dumps(
            {
                "resource": "LAB_SMU",
                "normalized_resource": "LAB_SMU",
                "canonical_resolved": False,
                "aliases": [],
                "state": "UNKNOWN_OUTPUT_STATE",
                "fault_reason": "Legacy 64c0977 alias-only crash marker without canonical address",
            }
        ),
        encoding="utf-8",
    )

    # Direct canonical GPIB0::17::INSTR (without LAB_SMU alias) MUST be blocked fail-closed!
    direct_latch = SafetyLatch("GPIB0::17::INSTR")
    assert direct_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    assert direct_latch.fault_reason is not None
    assert "LAB_SMU" in direct_latch.fault_reason
    assert "--acknowledge-offline-note" in direct_latch.fault_reason

    emu_17 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    t_17 = MockVisaTransport(emu_17)
    b_17 = E5270BBackend("GPIB0::17::INSTR", transport_factory=lambda _r, _t: t_17)
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        SweepEngine(b_17).run(_resistor_plan(), tmp_path / "direct_blocked")
    assert t_17.history == []

    # Live verified safe-shutdown on GPIB0::17::INSTR verifies hardware safe but preserves LAB_SMU!
    sd_17 = run_verified_safe_shutdown(
        "GPIB0::17::INSTR",
        family=InstrumentFamily.E5270B,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_17),
    )
    assert sd_17["confirmed_safe"] is True
    assert sd_17["latch_state"] == "UNKNOWN_OUTPUT_STATE"
    assert marker_alias.is_file()

    # Offline simulator URIs remain unblocked so development/tests keep running.
    sim_latch = SafetyLatch("sim://e5270b")
    assert sim_latch.state == SafetyState.SAFE
    sim_res = SweepEngine(E5270BBackend("sim://e5270b-resistor")).run(
        _resistor_plan(), tmp_path / "sim_allowed"
    )
    assert sim_res.final_state == "COMPLETED"

    # Concrete offline ack refuses to delete unresolved alias marker; explicit LAB_SMU ack clears.
    with pytest.raises(SafetyLatchError, match="LAB_SMU"):
        SafetyLatch("GPIB0::17::INSTR").acknowledge_recovery("Not sufficient for unresolved alias")
    assert marker_alias.is_file()

    assert (
        cli_main(
            [
                "safe-shutdown",
                "--resource",
                "LAB_SMU",
                "--acknowledge-offline-note",
                "Verified all bench instruments powered OFF",
            ]
        )
        == 0
    )
    assert not marker_alias.exists()
    assert SafetyLatch("GPIB0::17::INSTR").state == SafetyState.SAFE

    # Corrupt/unreadable latch JSON also blocks concrete VISA while leaving sim:// unaffected.
    corrupt_file = latch_dir / "corrupt_legacy.json"
    corrupt_file.write_text("{not-valid-json", encoding="utf-8")
    assert SafetyLatch("GPIB0::17::INSTR").state == SafetyState.UNKNOWN_OUTPUT_STATE
    assert SafetyLatch("sim://e5270b").state == SafetyState.SAFE
    corrupt_file.unlink()
    assert SafetyLatch("GPIB0::17::INSTR").state == SafetyState.SAFE


def test_initialize_session_after_rst_failure_triggers_verified_cm0_shutdown(tmp_path):
    # 1. BC timeout right after *RST -> shutdown runs IN/CL/CM 0/LOP?/WZ?/ERR? & disables CM 1!
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    # Put emulator auto-cal OFF initially to prove *RST turns it ON and shutdown turns it OFF.
    emu1.handle_write("CM 0")
    assert emu1.auto_cal_enabled is False

    tr1 = MockVisaTransport(emu1, faults=FaultInjectionConfig(timeout_on_cmd_prefix="BC"))
    b1 = E5270BBackend("MOCK::RST_BC_TIMEOUT", transport_factory=lambda _r, _t: tr1)
    with pytest.raises(InstrumentTimeoutError, match="BC"):
        SweepEngine(b1).run(_resistor_plan(), tmp_path / "rst_bc_ok_sd")

    assert emu1.auto_cal_enabled is False
    assert b1.safety_latch.state == SafetyState.SAFE
    ops1 = [cmd for op, cmd in tr1.history if op in ("WRITE", "QUERY_TX")]
    assert "*RST" in ops1
    rst_idx = ops1.index("*RST")
    assert "CM 0" in ops1[rst_idx:]

    run_dir1 = next((tmp_path / "rst_bc_ok_sd").iterdir())
    status1 = json.loads((run_dir1 / "status.json").read_text(encoding="utf-8"))
    assert status1["state"] == "FAILED"
    assert status1["shutdown_report"]["confirmed_safe"] is True
    assert status1["shutdown_report"]["reason"] == "initialize_session_after_reset_failed"
    assert "CM 0" in status1["shutdown_report"]["steps_executed"]

    # 2. If CM 0 also fails during post-*RST shutdown -> latch UNKNOWN_OUTPUT_STATE & block next!
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr2 = MockVisaTransport(
        emu2,
        faults=FaultInjectionConfig(
            timeout_on_cmd_prefix="BC",
            fail_shutdown_cmd_prefix="CM",
        ),
    )
    b2 = E5270BBackend("MOCK::RST_BC_CM_FAIL", transport_factory=lambda _r, _t: tr2)
    with pytest.raises(InstrumentTimeoutError, match="BC"):
        SweepEngine(b2).run(_resistor_plan(), tmp_path / "rst_bc_fail_sd")

    assert emu2.auto_cal_enabled is True
    assert b2.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    run_dir2 = next((tmp_path / "rst_bc_fail_sd").iterdir())
    status2 = json.loads((run_dir2 / "status.json").read_text(encoding="utf-8"))
    assert status2["state"] == "UNKNOWN_OUTPUT_STATE"
    assert status2["shutdown_report"]["confirmed_safe"] is False

    # Subsequent run is strictly blocked until recovery!
    b2_retry = E5270BBackend(
        "MOCK::RST_BC_CM_FAIL",
        transport_factory=lambda _r, _t: MockVisaTransport(emu2),
    )
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        SweepEngine(b2_retry).run(_resistor_plan(), tmp_path / "rst_blocked_next")


def test_competing_open_and_alias_resolution_do_not_close_shared_resource_manager(
    tmp_path, monkeypatch
):
    import pyvisa

    from pyvar3.instruments.resource_id import (
        close_shared_resource_manager,
        resolve_visa_identity,
    )

    class _FakeSharedHandle(pyvisa.resources.MessageBasedResource):
        _session = None
        resource_name = ""
        timeout = 5000.0
        read_termination = "\n"
        write_termination = "\n"

        def __init__(self, rname: str, rm: "_FakeSharedRM") -> None:
            self.resource_name = rname
            self._rm = rm
            self.closed = False
            self.timeout = 5000.0
            self.queries: list[str] = []

        def __del__(self) -> None:
            pass

        def query(self, command: str) -> str:
            if self.closed or self._rm.closed:
                raise RuntimeError("Handle invalidated because ResourceManager was closed")
            self.queries.append(command)
            return "Keysight,E5270B,0,B.01.04\r\n"

        def write(self, command: str) -> int:
            if self.closed or self._rm.closed:
                raise RuntimeError("Handle invalidated because ResourceManager was closed")
            self.queries.append(command)
            return len((command + "\n").encode("ascii"))

        def read(self) -> str:
            if self.closed or self._rm.closed:
                raise RuntimeError("Handle invalidated because ResourceManager was closed")
            return "Keysight,E5270B,0,B.01.04\r\n"

        def read_stb(self) -> int:
            if self.closed or self._rm.closed:
                raise RuntimeError("Handle invalidated because ResourceManager was closed")
            return 16

        def close(self) -> None:
            self.closed = True

    class _FakeSharedRM:
        def __init__(self) -> None:
            self.closed = False
            self.close_calls = 0
            self.handles: list[_FakeSharedHandle] = []

        def resource_info(self, resource: str) -> pyvisa.highlevel.ResourceInfo:
            if self.closed:
                raise RuntimeError("ResourceManager is closed")
            up = resource.strip().upper()
            if up in ("LAB_SMU", "GPIB0::17::INSTR", "GPIB::17"):
                return pyvisa.highlevel.ResourceInfo(
                    pyvisa.constants.InterfaceType.gpib,
                    0,
                    "INSTR",
                    "GPIB0::17::INSTR",
                    "LAB_SMU",
                )
            return pyvisa.highlevel.ResourceInfo(
                pyvisa.constants.InterfaceType.gpib,
                0,
                "INSTR",
                up,
                None,
            )

        def open_resource(self, resource: str, **_kwargs) -> _FakeSharedHandle:
            if self.closed:
                raise RuntimeError("ResourceManager is closed")
            canonical = self.resource_info(resource).resource_name or resource
            h = _FakeSharedHandle(canonical, self)
            self.handles.append(h)
            return h

        def close(self) -> None:
            self.close_calls += 1
            self.closed = True
            for h in self.handles:
                h.closed = True

    shared_rm = _FakeSharedRM()
    monkeypatch.setattr(pyvisa, "ResourceManager", lambda: shared_rm)
    close_shared_resource_manager()

    owner1 = VisaSessionOwner("GPIB0::17::INSTR", lock_dir=tmp_path / "locks")
    owner2 = VisaSessionOwner("GPIB0::17::INSTR", lock_dir=tmp_path / "locks")
    try:
        tr1 = owner1.open()
        assert tr1.query("*IDN?").startswith("Keysight,E5270B")

        # Competing open fails on lock, but MUST NOT close the shared ResourceManager!
        with pytest.raises(ResourceBusyError, match="already owned"):
            owner2.open()
        assert shared_rm.closed is False
        assert shared_rm.close_calls == 0
        assert shared_rm.handles[0].closed is False
        assert tr1.query("WZ?").strip() != ""

        # Alias resolution with allow_open_rm=True also must NOT close the shared ResourceManager!
        canon, aliases = resolve_visa_identity("LAB_SMU", allow_open_rm=True)
        assert canon == "GPIB0::17::INSTR"
        assert "LAB_SMU" in aliases
        assert shared_rm.closed is False
        assert shared_rm.close_calls == 0
        assert tr1.query("*IDN?").startswith("Keysight,E5270B")
    finally:
        owner2.close()
        owner1.close()
        assert shared_rm.close_calls == 0
        close_shared_resource_manager()


@pytest.mark.parametrize(
    "bad_err_reply",
    ["", "   ", "\r\n", ",", ",,,", "0,", "0,,0", "0", "227", "0,0", "0,1,2", "ERR0", "-1"],
)
def test_malformed_err_query_fails_closed_in_preflight_and_shutdown(
    tmp_path, bad_err_reply
):
    # 1. Preflight _query_errors / initialize_session rejects blank or delimiter-only ERR?.
    emu_pre = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_pre = MockVisaTransport(emu_pre)
    orig_query_pre = tr_pre.query

    def _bad_err_pre(cmd: str) -> str:
        if cmd.strip().upper().startswith("ERR?"):
            return bad_err_reply
        return orig_query_pre(cmd)

    tr_pre.query = _bad_err_pre  # type: ignore[method-assign]
    b_pre = E5270BBackend("MOCK::BAD_ERR_PRE", transport_factory=lambda _r, _t: tr_pre)
    with pytest.raises(ProtocolError, match="ERR\\?"):
        SweepEngine(b_pre).run(_resistor_plan(), tmp_path / "pre_fail")
    assert b_pre.safety_latch.state == SafetyState.SAFE

    # 2. Shutdown ERR? with blank/malformed reply leaves confirmed_safe=False & latch UNSAFE.
    emu_sd = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_sd = MockVisaTransport(emu_sd)
    orig_query_sd = tr_sd.query
    state = {"corrupt_err": False}

    def _bad_err_on_sd(cmd: str) -> str:
        if cmd.strip().upper().startswith("ERR?") and state["corrupt_err"]:
            return bad_err_reply
        return orig_query_sd(cmd)

    tr_sd.query = _bad_err_on_sd  # type: ignore[method-assign]
    b_sd = E5270BBackend("MOCK::BAD_ERR_SD", transport_factory=lambda _r, _t: tr_sd)
    b_sd.connect()
    try:
        b_sd.initialize_session()
        b_sd.safety_latch.mark_energized()
        state["corrupt_err"] = True
        report = b_sd.verified_safe_shutdown("test malformed ERR?")
        assert report.confirmed_safe is False
        assert any("ERR?" in err for err in report.errors)
        assert b_sd.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    finally:
        b_sd.close()

    # Persisted UNKNOWN_OUTPUT_STATE survives backend reload and blocks next run.
    reloaded = SafetyLatch("MOCK::BAD_ERR_SD")
    assert reloaded.state == SafetyState.UNKNOWN_OUTPUT_STATE
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        reloaded.assert_can_energize()


def test_err_query_mode_strict_field_count():
    from pyvar3.instruments.base import _parse_error_query_response

    assert _parse_error_query_response("0,0,0,0\r\n", mode=0) == (0, 0, 0, 0)
    assert _parse_error_query_response("227\r\n", mode=1) == (227,)
    with pytest.raises(ProtocolError, match="mode=0"):
        _parse_error_query_response("227\r\n", mode=0)
    with pytest.raises(ProtocolError, match="mode=1"):
        _parse_error_query_response("0,0,0,0\r\n", mode=1)


@pytest.mark.parametrize(
    "bad_idn",
    [
        "",
        "GARBAGE\r\n",
        "Keysight,E5270B,0\r\n",
        ",E5270B,0,B.01.04\r\n",
        "Keysight,,0,B.01.04\r\n",
    ],
)
def test_malformed_idn_fails_closed_on_e5270b_and_b1500(bad_idn):
    for cls, family, label in (
        (E5270BBackend, InstrumentFamily.E5270B, "E5270B"),
        (B1500Backend, InstrumentFamily.B1500, "B1500"),
    ):
        emu = FlexInstrumentEmulator(family=family)
        tr = MockVisaTransport(emu)
        orig_query = tr.query
        tr.query = (  # type: ignore[method-assign]
            lambda cmd, oq=orig_query: bad_idn if cmd.strip().upper() == "*IDN?" else oq(cmd)
        )
        backend = cls(f"MOCK::BAD_IDN_{label}", transport_factory=lambda _r, _t, t=tr: t)
        backend.connect()
        try:
            with pytest.raises(ProtocolError, match="\\*IDN\\?"):
                backend.discover_inventory()
        finally:
            backend.close()


def test_mid_run_unknown_latch_still_executes_hardware_shutdown(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.01,
    )
    tr = MockVisaTransport(emu)
    backend = E5270BBackend("MOCK::MID_RUN_UNKNOWN", transport_factory=lambda _r, _t: tr)
    state = {"done": False, "observed_unknown": False}

    def _corrupt_latch_mid_run() -> None:
        if not state["done"]:
            state["done"] = True
            latch_file = backend.safety_latch._latch_file
            assert latch_file is not None
            # Simulate external corruption/overwrite turning the latch UNKNOWN_OUTPUT_STATE mid-XE.
            latch_file.write_text("{corrupt-mid-run", encoding="utf-8")
            state["observed_unknown"] = (
                backend.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
            )

    res = SweepEngine(backend).run(
        _resistor_plan(),
        tmp_path / "mid_run_unknown",
        on_xe_in_flight=_corrupt_latch_mid_run,
    )

    assert state["observed_unknown"] is True
    assert res.final_state == "COMPLETED"
    assert res.shutdown_report.confirmed_safe is True
    assert emu.enabled_channels == set()
    assert backend.outputs_may_be_energized is False
    assert any(op == "WRITE" and cmd == "IN" for op, cmd in tr.history)
    assert any(op == "WRITE" and cmd == "CL" for op, cmd in tr.history)
    assert any(op == "WRITE" and cmd == "CM 0" for op, cmd in tr.history)
    assert backend.safety_latch.state == SafetyState.SAFE


@pytest.mark.parametrize("cancel_mode", [CancelMode.ACTIVE_ABORT, CancelMode.STOP_AFTER_CURVE])
def test_precancelled_sweep_engine_and_execute_inner_sweep_emit_zero_stimulus(
    tmp_path, cancel_mode
):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr = MockVisaTransport(emu)
    backend = E5270BBackend(
        f"MOCK::PRECANCEL_{cancel_mode.value}", transport_factory=lambda _r, _t: tr
    )
    token = CancellationToken()
    if cancel_mode == CancelMode.ACTIVE_ABORT:
        token.request_active_abort("pre-cancelled before run")
    else:
        token.request_stop_after_curve("pre-cancelled stop_after_curve")

    with pytest.raises(MeasurementAbortedError) as exc_info:
        SweepEngine(backend).run(_resistor_plan(), tmp_path / "precancel", cancel_token=token)

    assert exc_info.value.mode == cancel_mode.value
    assert exc_info.value.shutdown_report is not None
    assert exc_info.value.shutdown_report.confirmed_safe is True
    assert exc_info.value.shutdown_report.reason == "never_energized"
    assert [cmd for op, cmd in tr.history if op == "WRITE"] == []

    # Unarmed execute_inner_sweep fails closed; armed execute_inner_sweep with pre-cancelled
    # token emits neither TSR nor XE.
    tr2 = MockVisaTransport(emu)
    b2 = E5270BBackend("MOCK::DIRECT_PRECANCEL", transport_factory=lambda _r, _t: tr2)
    plan = _resistor_plan()
    from pyvar3.experiment.compiler import PlanCompiler

    exec_cfg = PlanCompiler.compile(plan, default_lab_e5270b_inventory()).execution_config
    schema = exec_cfg.expected_schema
    b2.connect()
    try:
        with pytest.raises(InstrumentError, match="armed sweep configuration"):
            b2.execute_inner_sweep(schema, cancel_token=token)
        b2.initialize_session()
        b2.configure_sweep(exec_cfg)
        hist_before_exec = len(tr2.history)
        outcome = b2.execute_inner_sweep(schema, cancel_token=token)
        assert outcome.aborted_by_user is True
        assert outcome.sweep_interrupted is False
        assert outcome.salvaged_points == 0
        assert [cmd for op, cmd in tr2.history[hist_before_exec:] if op == "WRITE"] == []
        b2.verified_safe_shutdown("precancel_cleanup")
    finally:
        b2.close()


def test_explicit_ri_auto_overrides_prior_fixed_range_without_reset(tmp_path):
    for cls, family, slots in (
        (E5270BBackend, InstrumentFamily.E5270B, (4, 5)),
        (B1500Backend, InstrumentFamily.B1500, (1, 2)),
    ):
        emu = FlexInstrumentEmulator(
            family=family,
            dut=ResistorDUT(slot_a=slots[0], slot_b=slots[1], resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        tr.write(f"RI {slots[0]},-14")
        tr.write(f"RI {slots[1]},-14")
        assert emu.ri[slots[0]] == -14

        plan = ExperimentPlan(
            name=f"auto_override_{family.value}",
            instrument_family=family,
            terminals=(
                TerminalMapping(
                    role="Force",
                    slot=slots[0],
                    measure_current=True,
                    current_range_code=0,
                    adc_type=ADCType.HSADC,
                ),
                TerminalMapping(
                    role="Return",
                    slot=slots[1],
                    measure_current=True,
                    current_range_code=0,
                    adc_type=ADCType.HSADC,
                ),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=0.01
            ),
            constant_biases=(
                ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
                max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
            ),
            acquisition=AcquisitionSettings(output_format=21),
        )
        backend = cls(
            f"MOCK::AUTO_OVERRIDE_{family.value}",
            transport_factory=lambda _r, _t, t=tr: t,
        )
        res = SweepEngine(backend).run(plan, tmp_path / family.value, reset_instrument=False)
        assert res.final_state == "COMPLETED"
        assert emu.ri[slots[0]] == 0
        assert emu.ri[slots[1]] == 0
        writes = [cmd for op, cmd in tr.history if op == "WRITE"]
        assert f"RI {slots[0]},0" in writes
        assert f"RI {slots[1]},0" in writes


def test_closed_shared_resource_manager_is_recreated(monkeypatch):
    import pyvisa

    from pyvar3.instruments.resource_id import (
        close_shared_resource_manager,
        get_shared_resource_manager,
    )

    created: list[object] = []

    class _ClosableRM:
        def __init__(self) -> None:
            self.closed = False
            created.append(self)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(pyvisa, "ResourceManager", _ClosableRM)
    close_shared_resource_manager()
    try:
        rm1 = get_shared_resource_manager()
        assert get_shared_resource_manager() is rm1
        rm1.close()
        rm2 = get_shared_resource_manager()
        assert rm2 is not rm1
        assert rm2.closed is False
        assert len(created) == 2
    finally:
        close_shared_resource_manager()


def test_safety_latch_fsyncs_parent_directory_on_posix(monkeypatch, tmp_path):
    if os.name == "nt":
        pytest.skip("Directory fsync test applies on POSIX hosts")

    from pyvar3.instruments import safety as safety_mod

    fsynced_dirs: list[Path] = []
    real_fsync_dir = safety_mod._fsync_directory

    def _spy_fsync_dir(directory: Path) -> None:
        fsynced_dirs.append(directory)
        real_fsync_dir(directory)

    monkeypatch.setattr(safety_mod, "_fsync_directory", _spy_fsync_dir)
    fresh_parent = tmp_path / "fresh_parent"
    latch_dir = fresh_parent / "latches"
    latch = SafetyLatch("MOCK::FSYNC_DIR", state_dir=latch_dir)
    latch.mark_energized()
    scoped_fsyncs = [d for d in fsynced_dirs if d == tmp_path or tmp_path in d.parents]
    assert scoped_fsyncs[:3] == [tmp_path, fresh_parent, latch_dir]

    fsynced_dirs.clear()
    latch.clear_provisional_marker()
    assert latch_dir in fsynced_dirs

    # Failing parent-dir sync during fresh latch directory creation fails before energizing.
    failing_root = tmp_path / "fail_parent_sync" / "latches"

    def _fail_parent_sync(directory: Path) -> None:
        if directory == tmp_path / "fail_parent_sync":
            raise OSError(errno.EIO, "injected parent dir sync failure")
        real_fsync_dir(directory)

    monkeypatch.setattr(safety_mod, "_fsync_directory", _fail_parent_sync)
    latch_fail = SafetyLatch("MOCK::FSYNC_FAIL", state_dir=failing_root)
    with pytest.raises(safety_mod.SafetyLatchError):
        latch_fail.mark_energized()

    monkeypatch.setattr(safety_mod, "_fsync_directory", _spy_fsync_dir)
    fsynced_dirs.clear()
    latch.mark_energized()
    latch.record_shutdown(
        safety_mod.ShutdownReport(
            confirmed_safe=True,
            reason="verified",
            steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
        )
    )
    assert len(fsynced_dirs) >= 2


def test_cancellation_during_configure_sweep_biases_and_tsr_halts_before_cn_wv_xe(tmp_path):
    from pyvar3.experiment.compiler import PlanCompiler

    # (a) Cancellation arriving during RI inside configure_sweep skips CN/WV/DV/XE.
    emu_ri = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_ri = MockVisaTransport(emu_ri)
    tok_ri = CancellationToken()
    orig_write_ri = tr_ri.write

    def _cancel_on_ri(cmd: str) -> None:
        orig_write_ri(cmd)
        if cmd.strip().upper().startswith("RI "):
            tok_ri.request_active_abort("cancel during RI setup")

    tr_ri.write = _cancel_on_ri  # type: ignore[method-assign]
    b_ri = E5270BBackend("MOCK::CANCEL_RI", transport_factory=lambda _r, _t: tr_ri)
    with pytest.raises(MeasurementAbortedError) as exc_ri:
        SweepEngine(b_ri).run(_resistor_plan(), tmp_path / "cancel_ri", cancel_token=tok_ri)
    assert exc_ri.value.shutdown_report is not None
    assert exc_ri.value.shutdown_report.confirmed_safe is True
    assert exc_ri.value.shutdown_report.reason == "never_energized"
    writes_ri = [cmd for op, cmd in tr_ri.history if op == "WRITE"]
    assert not any(c.startswith(("CN", "WV", "DV", "XE")) for c in writes_ri)

    # (b) Cancellation arriving during CN inside configure_sweep skips WV/DV/XE and runs shutdown.
    emu_cn = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_cn = MockVisaTransport(emu_cn)
    tok_cn = CancellationToken()
    orig_write_cn = tr_cn.write

    def _cancel_on_cn(cmd: str) -> None:
        orig_write_cn(cmd)
        if cmd.strip().upper().startswith("CN"):
            tok_cn.request_active_abort("cancel during CN")

    tr_cn.write = _cancel_on_cn  # type: ignore[method-assign]
    b_cn = E5270BBackend("MOCK::CANCEL_CN", transport_factory=lambda _r, _t: tr_cn)
    with pytest.raises(MeasurementAbortedError) as exc_cn:
        SweepEngine(b_cn).run(_resistor_plan(), tmp_path / "cancel_cn", cancel_token=tok_cn)
    assert exc_cn.value.shutdown_report is not None
    assert exc_cn.value.shutdown_report.confirmed_safe is True
    assert exc_cn.value.shutdown_report.reason == "abort"
    writes_cn = [cmd for op, cmd in tr_cn.history if op == "WRITE"]
    assert any(c.startswith("CN") for c in writes_cn)
    assert not any(c.startswith(("WV", "DV", "XE")) for c in writes_cn)
    assert b_cn.safety_latch.state == SafetyState.SAFE

    # (c) Cancellation arriving during first DV skips remaining DVs and XE.
    multi_bias_plan = ExperimentPlan(
        name="multi_bias_cancel",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Gate", slot=4, measure_current=True),
            TerminalMapping(role="Drain", slot=1, measure_current=True),
            TerminalMapping(role="Source", slot=2, measure_current=False),
            TerminalMapping(role="Bulk", slot=3, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Gate", start_v=0.0, stop_v=0.5, steps=5, current_compliance_a=0.01
        ),
        constant_biases=(
            ConstantBias(role="Drain", voltage_v=0.1, current_compliance_a=0.01),
            ConstantBias(role="Source", voltage_v=0.0, current_compliance_a=0.01),
            ConstantBias(role="Bulk", voltage_v=0.0, current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Gate": 1.0, "Drain": 1.0, "Source": 1.0, "Bulk": 1.0},
            max_abs_current_by_role={"Gate": 0.02, "Drain": 0.02, "Source": 0.02, "Bulk": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    emu_dv = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    tr_dv = MockVisaTransport(emu_dv)
    tok_dv = CancellationToken()
    orig_write_dv = tr_dv.write

    def _cancel_on_first_dv(cmd: str) -> None:
        orig_write_dv(cmd)
        if cmd.strip().upper().startswith("DV "):
            tok_dv.request_active_abort("cancel during DV")

    tr_dv.write = _cancel_on_first_dv  # type: ignore[method-assign]
    b_dv = E5270BBackend("MOCK::CANCEL_DV", transport_factory=lambda _r, _t: tr_dv)
    with pytest.raises(MeasurementAbortedError) as exc_dv:
        SweepEngine(b_dv).run(multi_bias_plan, tmp_path / "cancel_dv", cancel_token=tok_dv)
    assert exc_dv.value.shutdown_report is not None
    assert exc_dv.value.shutdown_report.confirmed_safe is True
    writes_dv = [cmd for op, cmd in tr_dv.history if op == "WRITE"]
    assert sum(1 for c in writes_dv if c.startswith("DV ")) == 1
    assert "XE" not in writes_dv

    # (d) Cancellation arriving during TSR inside execute_inner_sweep skips XE and AB.
    emu_tsr = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_tsr = MockVisaTransport(emu_tsr)
    tok_tsr = CancellationToken()
    orig_write_tsr = tr_tsr.write

    def _cancel_on_tsr(cmd: str) -> None:
        orig_write_tsr(cmd)
        if cmd.strip().upper() == "TSR":
            tok_tsr.request_active_abort("cancel during TSR")

    tr_tsr.write = _cancel_on_tsr  # type: ignore[method-assign]
    ts_plan = replace(
        _resistor_plan(),
        acquisition=AcquisitionSettings(output_format=21, timestamps_enabled=True),
    )
    schema_ts = PlanCompiler.compile(
        ts_plan, default_lab_e5270b_inventory()
    ).execution_config.expected_schema
    b_tsr = E5270BBackend("MOCK::CANCEL_TSR", transport_factory=lambda _r, _t: tr_tsr)
    b_tsr.connect()
    try:
        b_tsr.initialize_session()
        b_tsr.configure_sweep(
            PlanCompiler.compile(ts_plan, default_lab_e5270b_inventory()).execution_config
        )
        outcome = b_tsr.execute_inner_sweep(schema_ts, cancel_token=tok_tsr)
        assert outcome.aborted_by_user is True
        assert outcome.sweep_interrupted is False
        assert outcome.salvaged_points == 0
        writes_tsr = [cmd for op, cmd in tr_tsr.history if op == "WRITE"]
        assert "TSR" in writes_tsr
        assert "XE" not in writes_tsr
        assert "AB" not in writes_tsr
        b_tsr.verified_safe_shutdown("tsr_cancel_cleanup")
    finally:
        b_tsr.close()


def test_verified_safe_shutdown_runs_in_cl_when_interrupt_and_deadline_fail(tmp_path):
    # (1) set_deadline_s raising during _interrupt_active_operation still runs AB/IN/CL/CM 0.
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr1 = MockVisaTransport(emu1)
    b1 = E5270BBackend("MOCK::ABORT_DEADLINE_ERR", transport_factory=lambda _r, _t: tr1)
    b1.connect()
    try:
        b1.initialize_session()
        b1.safety_latch.mark_energized()
        b1._outputs_may_be_energized = True
        b1._acquisition_active = True
        tr1.write("CN 4,5")
        orig_set_deadline = b1.session.set_deadline_s

        def _fail_abort_deadline(seconds: float) -> None:
            if seconds == b1.timeouts.abort_s:
                raise RuntimeError("abort deadline failed")
            orig_set_deadline(seconds)

        b1.session.set_deadline_s = _fail_abort_deadline  # type: ignore[method-assign]
        rep1 = b1.verified_safe_shutdown("deadline error test")
        assert rep1.confirmed_safe is True
        assert "IN" in rep1.steps_executed
        assert "CL" in rep1.steps_executed
        assert "CM 0" in rep1.steps_executed
        assert emu1.enabled_channels == set()
        assert b1.safety_latch.state == SafetyState.SAFE
    finally:
        b1.close()

    # (2) Unexpected exception in _interrupt_active_operation still runs IN/CL/CM 0 & latches.
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr2 = MockVisaTransport(emu2)
    b2 = E5270BBackend("MOCK::INTERRUPT_CRASH", transport_factory=lambda _r, _t: tr2)
    b2.connect()
    try:
        b2.initialize_session()
        b2.safety_latch.mark_energized()
        b2._outputs_may_be_energized = True
        b2._acquisition_active = True
        tr2.write("CN 4,5")

        def _boom_interrupt() -> None:
            raise RuntimeError("interrupt crashed")

        b2._interrupt_active_operation = _boom_interrupt  # type: ignore[method-assign]
        rep2 = b2.verified_safe_shutdown("interrupt crash test")
        assert rep2.confirmed_safe is False
        assert any("interrupt crashed" in err for err in rep2.errors)
        assert {"IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"} <= set(rep2.steps_executed)
        assert emu2.enabled_channels == set()
        assert b2.outputs_may_be_energized is False
        assert b2.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    finally:
        b2.close()


def test_same_owner_concurrent_open_serialized_and_post_open_handle_closed_on_failure(tmp_path):
    import pyvisa

    # (1) Concurrent open() calls on the SAME VisaSessionOwner are serialized cleanly.
    entered = threading.Event()
    release = threading.Event()
    factory_calls = {"n": 0}

    def _slow_factory(_res, _to):
        factory_calls["n"] += 1
        entered.set()
        assert release.wait(timeout=3.0)
        return MockVisaTransport(FlexInstrumentEmulator(family=InstrumentFamily.E5270B))

    owner = VisaSessionOwner(
        "MOCK::SAME_OWNER_RACE",
        lock_dir=tmp_path / "locks",
        transport_factory=_slow_factory,
    )
    successes: list[object] = []
    errors: list[Exception] = []

    def _worker(wait_first: bool) -> None:
        if wait_first:
            assert entered.wait(timeout=3.0)
        try:
            successes.append(owner.open())
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=(False,))
    t2 = threading.Thread(target=_worker, args=(True,))
    t1.start()
    t2.start()
    assert entered.wait(timeout=3.0)
    time.sleep(0.03)
    release.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    try:
        assert factory_calls["n"] == 1
        assert len(successes) == 1
        assert len(errors) == 1
        assert isinstance(errors[0], ResourceBusyError)
        assert owner.is_open is True
        assert owner.transport.query("*IDN?").strip() != ""
    finally:
        owner.close()

    # (2) Post-open PyVisaTransport setup failure closes raw_res without leaking handle or locks.
    class _FailingTermHandle(pyvisa.resources.MessageBasedResource):
        _session = None
        resource_name = "GPIB0::29::INSTR"
        write_termination = "\n"

        def __init__(self) -> None:
            self._timeout = 5000.0
            self.closed = False

        def __del__(self) -> None:
            pass

        @property
        def timeout(self) -> float:
            return self._timeout

        @timeout.setter
        def timeout(self, val: float) -> None:
            self._timeout = float(val)

        @property
        def read_termination(self) -> str:
            return "\n"

        @read_termination.setter
        def read_termination(self, _val: str) -> None:
            raise RuntimeError("failed configuring read_termination")

        def close(self) -> None:
            self.closed = True

    raw_handle = _FailingTermHandle()
    mock_rm = MagicMock()
    mock_rm.resource_info.side_effect = Exception("no alias info")
    mock_rm.open_resource.return_value = raw_handle

    s_fail = VisaSessionOwner(
        "GPIB0::29::INSTR",
        resource_manager=mock_rm,
        lock_dir=tmp_path / "locks",
    )
    with pytest.raises(RuntimeError, match="read_termination"):
        s_fail.open()
    assert raw_handle.closed is True
    assert s_fail.is_open is False

    # Same resource lock is released cleanly and can be acquired immediately.
    mock_ok_res = MagicMock()
    mock_ok_res.__class__ = pyvisa.resources.MessageBasedResource
    mock_rm.open_resource.return_value = mock_ok_res
    s_ok = VisaSessionOwner(
        "GPIB0::29::INSTR",
        resource_manager=mock_rm,
        lock_dir=tmp_path / "locks",
    )
    s_ok.open()
    s_ok.close()


def test_discovery_rejects_truncated_unt_and_manual_slots_enforces_idn_match(tmp_path):
    # (1) Truncated UNT? 1 fails closed on both E5270B (<8 slots) and B1500 (<10 slots).
    emu_e = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    tr_e = MockVisaTransport(emu_e)
    orig_qe = tr_e.query
    tr_e.query = (  # type: ignore[method-assign]
        lambda cmd: "E5270B,B.01.04;E5281B,0;0,0;0,0;0,0"
        if cmd.strip().upper().startswith("UNT?")
        else orig_qe(cmd)
    )
    b_e = E5270BBackend("MOCK::TRUNC_UNT_E5270B", transport_factory=lambda _r, _t: tr_e)
    b_e.connect()
    try:
        with pytest.raises(ValueError, match="expected 8"):
            b_e.discover_inventory()
    finally:
        b_e.close()

    emu_b = FlexInstrumentEmulator(family=InstrumentFamily.B1500)
    tr_b = MockVisaTransport(emu_b)
    orig_qb = tr_b.query
    tr_b.query = (  # type: ignore[method-assign]
        lambda cmd: "B1500A,A.01.00;" + ";".join(["B1517A,0"] * 8)
        if cmd.strip().upper().startswith("UNT?")
        else orig_qb(cmd)
    )
    b_b = B1500Backend("MOCK::TRUNC_UNT_B1500", transport_factory=lambda _r, _t: tr_b)
    b_b.connect()
    try:
        with pytest.raises(ValueError, match="expected 10"):
            b_b.discover_inventory()
    finally:
        b_b.close()

    # (2) Even under manual_slots fallback (verified_via_discovery=False), mismatched live *IDN?
    #     must fail _validate_inventory_match BEFORE emitting CN/DV/WV/XE!
    expected_inv = replace(
        default_lab_e5270b_inventory(verified_via_discovery=False),
        raw_idn="Agilent Technologies,E5270B,SN_EXPECTED,B.01.04",
    )
    live_inv = replace(
        default_lab_e5270b_inventory(verified_via_discovery=True),
        raw_idn="Agilent Technologies,E5270B,SN_OTHER_BENCH,B.01.04",
    )
    emu_idn = FlexInstrumentEmulator(family=InstrumentFamily.E5270B, inventory=live_inv)
    tr_idn = MockVisaTransport(emu_idn)
    orig_qidn = tr_idn.query

    def _fail_unt(cmd: str) -> str:
        if cmd.strip().upper().startswith("UNT?"):
            raise TransportError("UNT? unsupported on legacy firmware")
        return orig_qidn(cmd)

    tr_idn.query = _fail_unt  # type: ignore[method-assign]
    b_idn = E5270BBackend("MOCK::MANUAL_IDN_MISMATCH", transport_factory=lambda _r, _t: tr_idn)
    with pytest.raises(ProtocolError, match="\\*IDN\\? live="):
        SweepEngine(b_idn).run(
            _resistor_plan(),
            tmp_path / "manual_idn_mismatch",
            inventory=expected_inv,
            manual_slots=expected_inv.slots,
        )
    assert not any(
        op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE")) for op, cmd in tr_idn.history
    )


def test_cancellation_after_mark_energized_before_cn_and_dv_conservatively_shuts_down(tmp_path):
    from pyvar3.experiment.compiler import PlanCompiler

    # (a) Cancellation at the end of mark_energized() inside configure_sweep skips CN/WV/DV/XE
    #     while running conservative verified_safe_shutdown and removing the marker only after.
    emu_cfg = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_cfg = MockVisaTransport(emu_cfg)
    tok_cfg = CancellationToken()
    b_cfg = E5270BBackend("MOCK::CANCEL_AFTER_MARK_CN", transport_factory=lambda _r, _t: tr_cfg)
    orig_mark_cfg = b_cfg.safety_latch.mark_energized
    state_cfg = {"armed": False, "saw_marker_before_sd": False}

    def _mark_then_cancel_in_cfg() -> None:
        orig_mark_cfg()
        if state_cfg["armed"]:
            state_cfg["saw_marker_before_sd"] = (
                b_cfg.safety_latch._latch_file is not None
                and b_cfg.safety_latch._latch_file.is_file()
            )
            tok_cfg.request_active_abort("cancel after marker commit before CN")

    b_cfg.safety_latch.mark_energized = _mark_then_cancel_in_cfg  # type: ignore[method-assign]
    orig_init_session = b_cfg.initialize_session

    def _arm_after_init(*args, **kwargs) -> None:
        orig_init_session(*args, **kwargs)
        state_cfg["armed"] = True

    b_cfg.initialize_session = _arm_after_init  # type: ignore[method-assign]
    orig_sd_cfg = b_cfg.verified_safe_shutdown

    def _check_marker_during_sd(reason: str) -> ShutdownReport:
        assert state_cfg["saw_marker_before_sd"] is True
        assert b_cfg.safety_latch._latch_file is not None
        assert b_cfg.safety_latch._latch_file.is_file()
        return orig_sd_cfg(reason)

    b_cfg.verified_safe_shutdown = _check_marker_during_sd  # type: ignore[method-assign]

    with pytest.raises(MeasurementAbortedError) as exc_cfg:
        SweepEngine(b_cfg).run(_resistor_plan(), tmp_path / "post_marker_cn", cancel_token=tok_cfg)

    assert exc_cfg.value.shutdown_report is not None
    assert exc_cfg.value.shutdown_report.confirmed_safe is True
    assert exc_cfg.value.shutdown_report.reason == "abort"
    writes_cfg = [cmd for op, cmd in tr_cfg.history if op == "WRITE"]
    assert not any(c.startswith(("CN", "WV", "DV", "XE")) for c in writes_cfg)
    assert {"IN", "CL", "CM 0"} <= set(writes_cfg)
    assert b_cfg.safety_latch.state == SafetyState.SAFE
    assert b_cfg.safety_latch._latch_file is not None
    assert not b_cfg.safety_latch._latch_file.exists()

    # (b) Same boundary inside set_constant_biases skips DV/XE and shuts down cleanly.
    emu_dv = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_dv = MockVisaTransport(emu_dv)
    tok_dv = CancellationToken()
    b_dv = E5270BBackend("MOCK::CANCEL_AFTER_MARK_DV", transport_factory=lambda _r, _t: tr_dv)
    b_dv.connect()
    try:
        plan = _resistor_plan()
        compiled = PlanCompiler.compile(plan, default_lab_e5270b_inventory())
        b_dv.initialize_session()
        b_dv.configure_sweep(compiled.execution_config)
        orig_mark_dv = b_dv.safety_latch.mark_energized

        def _mark_then_cancel_dv() -> None:
            orig_mark_dv()
            tok_dv.request_active_abort("cancel after marker commit before DV")

        hist_after_cfg = len(tr_dv.history)
        b_dv.safety_latch.mark_energized = _mark_then_cancel_dv  # type: ignore[method-assign]
        b_dv.set_constant_biases(compiled.curves[0].bias_commands, cancel_token=tok_dv)
        writes_dv = [cmd for op, cmd in tr_dv.history[hist_after_cfg:] if op == "WRITE"]
        assert not any(c.startswith(("DV", "XE")) for c in writes_dv)
        rep = b_dv.verified_safe_shutdown("abort")
        assert rep.confirmed_safe is True
        assert b_dv.safety_latch.state == SafetyState.SAFE
    finally:
        b_dv.close()


def test_unpersisted_fault_remains_latched_in_memory_and_blocks_same_backend_retry(
    tmp_path, monkeypatch
):
    from pyvar3.instruments import safety as safety_mod

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    faults = FaultInjectionConfig(fail_shutdown_cmd_prefix="CL")
    tr_fail = MockVisaTransport(emu, faults=faults)
    backend = E5270BBackend(
        "MOCK::STICKY_UNPERSISTED_FAULT",
        transport_factory=lambda _r, _t: tr_fail,
    )
    real_replace = safety_mod.os.replace
    state = {"fail_unknown_write": True}

    def _fail_unknown_replace(src, dst) -> None:
        latch_file = backend.safety_latch._latch_file
        if (
            state["fail_unknown_write"]
            and latch_file is not None
            and Path(dst) == latch_file
            and latch_file.is_file()
        ):
            raise OSError("simulated disk write error replacing ENERGIZED marker")
        real_replace(src, dst)

    monkeypatch.setattr(safety_mod.os, "replace", _fail_unknown_replace)

    with pytest.raises(SafetyLatchError, match="Failed persisting safety marker"):
        SweepEngine(backend).run(_resistor_plan(), tmp_path / "fail_persist")

    # Even though the stale own-owner ENERGIZED marker remains on disk, same backend
    # stays latched in UNKNOWN_OUTPUT_STATE and blocks re-energization completely!
    assert backend.safety_latch._latch_file is not None
    assert backend.safety_latch._latch_file.is_file()
    assert backend.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        backend.safety_latch.assert_can_energize()
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        backend.safety_latch.mark_energized()

    tr_retry = MockVisaTransport(emu)
    backend.session._transport_factory = lambda _r, _t: tr_retry  # type: ignore[attr-defined]
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        SweepEngine(backend).run(_resistor_plan(), tmp_path / "blocked_same_backend")
    assert tr_retry.history == []

    # Verified shutdown once storage recovers clears both disk marker and in-memory fault.
    state["fail_unknown_write"] = False
    backend.session._transport_factory = (  # type: ignore[attr-defined]
        lambda _r, _t: MockVisaTransport(emu)
    )
    backend.connect()
    try:
        sd_rep = backend.verified_safe_shutdown("recover after disk error")
    finally:
        backend.close()
    assert sd_rep.confirmed_safe is True
    assert backend.safety_latch.state == SafetyState.SAFE

    res_ok = SweepEngine(backend).run(_resistor_plan(), tmp_path / "after_recovery")
    assert res_ok.final_state == "COMPLETED"

    # In-memory-only latch (persist=False) also clears on confirmed recovery.
    mem_latch = SafetyLatch("MOCK::MEM_ONLY", persist=False)
    mem_latch.record_shutdown(ShutdownReport(confirmed_safe=False, reason="fault"))
    assert mem_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    mem_latch.record_shutdown(
        ShutdownReport(
            confirmed_safe=True,
            reason="verified",
            steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
        )
    )
    assert mem_latch.state == SafetyState.SAFE


def test_standalone_safe_shutdown_identifies_e526x_and_fails_closed_on_idn_fault():
    from pyvar3.instruments.capabilities import MainframeInventory

    for idx, model in enumerate(("E5262A", "E5263A")):
        inv_e526x = MainframeInventory(
            family=InstrumentFamily.E5270B,
            model=model,
            firmware="B.01.00",
            raw_idn=f"Agilent Technologies,{model},0,B.01.00",
            raw_unt=f"{model},B.01.00;E5287A,0;E5287A,0",
            slots={
                1: build_slot_capability(1, SMUModuleType.E5287A),
                2: build_slot_capability(2, SMUModuleType.E5287A),
            },
            verified_via_discovery=True,
        )
        emu = FlexInstrumentEmulator(family=InstrumentFamily.E5270B, inventory=inv_e526x)
        assert emu.handle_query("LOP?").strip() == "LOP00,00"

        res_name = f"MOCK::{model}_STANDALONE_{idx}"
        SafetyLatch(res_name).mark_energized()
        report = run_verified_safe_shutdown(
            res_name,
            family=InstrumentFamily.E5270B,
            transport_factory=lambda _r, _t, e=emu: MockVisaTransport(e),
        )
        assert report["confirmed_safe"] is True
        assert report["latch_state"] == "SAFE"
        assert report["lop_response"] == "LOP00,00"
        assert "*IDN?" in report["steps_executed"]

        # If *IDN? fails during standalone shutdown, outputs MUST still be turned off first
        # (IN/CL/CM 0) while verification fails closed!
        tr_bad_idn = MockVisaTransport(emu)
        orig_q = tr_bad_idn.query

        def _fail_idn(cmd: str, q=orig_q) -> str:
            if cmd.strip().upper() == "*IDN?":
                raise TransportError("IDN query timeout")
            return q(cmd)

        tr_bad_idn.query = _fail_idn  # type: ignore[method-assign]
        fail_res = f"MOCK::{model}_IDN_FAIL_{idx}"
        fail_report = run_verified_safe_shutdown(
            fail_res,
            family=InstrumentFamily.E5270B,
            transport_factory=lambda _r, _t, tr=tr_bad_idn: tr,
        )
        assert fail_report["confirmed_safe"] is False
        assert fail_report["latch_state"] == "UNKNOWN_OUTPUT_STATE"
        assert {"IN", "CL", "CM 0"} <= set(fail_report["steps_executed"])
        assert any("*IDN?" in err for err in fail_report["errors"])
        SafetyLatch(fail_res).acknowledge_recovery("Test cleanup after IDN fault")

    # An E5270B returning a 2-slot LOP00,00 MUST still fail standalone safe-shutdown!
    emu_8slot = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    tr_short_lop = MockVisaTransport(emu_8slot)
    orig_q8 = tr_short_lop.query
    tr_short_lop.query = (  # type: ignore[method-assign]
        lambda cmd: "LOP00,00\r\n" if cmd.strip().upper() == "LOP?" else orig_q8(cmd)
    )
    rep_bad_8 = run_verified_safe_shutdown(
        "MOCK::E5270B_SHORT_LOP",
        family=InstrumentFamily.E5270B,
        transport_factory=lambda _r, _t: tr_short_lop,
    )
    assert rep_bad_8["confirmed_safe"] is False
    assert rep_bad_8["latch_state"] == "UNKNOWN_OUTPUT_STATE"
    assert any("expected 8 slot statuses" in err for err in rep_bad_8["errors"])


def test_physical_shutdown_executes_when_latch_read_fails_with_eio_or_null_errors(
    tmp_path, monkeypatch
):
    import pyvar3.instruments.safety as safety_mod

    # 1. SweepEngine cleanup still runs IN/CL/CM 0/LOP?/WZ?/ERR? when os.scandir raises EIO.
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr1 = MockVisaTransport(emu1)
    b1 = E5270BBackend("MOCK::LATCH_EIO_ENGINE", transport_factory=lambda _r, _t: tr1)
    latch1_file = b1.safety_latch._latch_file
    assert latch1_file is not None

    orig_scandir = safety_mod.os.scandir
    state = {"inject_eio": False, "target_dir": latch1_file.parent}

    def _eio_scandir(path="."):
        if state["inject_eio"] and Path(path) == state["target_dir"]:
            raise OSError(errno.EIO, "Simulated latch storage I/O error")
        return orig_scandir(path)

    monkeypatch.setattr(safety_mod.os, "scandir", _eio_scandir)
    orig_write1 = tr1.write

    def _arm_eio_on_shutdown(cmd: str) -> None:
        if cmd.strip().upper() == "IN":
            state["inject_eio"] = True
        orig_write1(cmd)

    tr1.write = _arm_eio_on_shutdown  # type: ignore[method-assign]

    with pytest.raises(SafetyLatchError, match="Simulated latch storage I/O error"):
        SweepEngine(b1).run(
            _resistor_plan(),
            tmp_path / "eio_engine",
        )

    assert emu1.enabled_channels == set()
    assert emu1.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
    writes1 = [cmd for op, cmd in tr1.history if op == "WRITE"]
    assert {"IN", "CL", "CM 0"} <= set(writes1)
    run_dir1 = next((tmp_path / "eio_engine").iterdir())
    status1 = json.loads((run_dir1 / "status.json").read_text(encoding="utf-8"))
    assert status1["state"] == "UNKNOWN_OUTPUT_STATE"
    assert status1["shutdown_report"]["confirmed_safe"] is False
    assert {"IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"} <= set(
        status1["shutdown_report"]["steps_executed"]
    )

    state["inject_eio"] = False
    SafetyLatch("MOCK::LATCH_EIO_ENGINE").acknowledge_recovery("Test cleanup after EIO")

    # 2. Context manager __exit__ also executes physical shutdown when os.scandir raises EIO.
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr2 = MockVisaTransport(emu2)
    b2 = E5270BBackend("MOCK::LATCH_EIO_CTX", transport_factory=lambda _r, _t: tr2)
    latch2_file = b2.safety_latch._latch_file
    assert latch2_file is not None

    with pytest.raises(SafetyLatchError, match="Simulated latch storage I/O error"):
        with b2:
            b2.initialize_session()
            b2.safety_latch.mark_energized()
            b2._outputs_may_be_energized = True
            tr2.write("CN 4,5")
            state["target_dir"] = latch2_file.parent
            state["inject_eio"] = True

    state["inject_eio"] = False
    assert emu2.enabled_channels == set()
    assert emu2.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
    assert tr2.closed is True
    writes2 = [cmd for op, cmd in tr2.history if op == "WRITE"]
    assert {"IN", "CL", "CM 0"} <= set(writes2)
    SafetyLatch("MOCK::LATCH_EIO_CTX").acknowledge_recovery("Test cleanup after ctx EIO")

    # 3. Persisted marker with null errors/steps in last_report latches cleanly without TypeError.
    res_null = "MOCK::NULL_ERRORS_MARKER"
    null_latch = SafetyLatch(res_null)
    assert null_latch._latch_file is not None
    null_latch._latch_file.parent.mkdir(parents=True, exist_ok=True)
    null_latch._latch_file.write_text(
        json.dumps(
            {
                "resource": res_null,
                "normalized_resource": res_null,
                "state": "UNKNOWN_OUTPUT_STATE",
                "fault_reason": "Prior unverified shutdown",
                "last_report": {
                    "confirmed_safe": False,
                    "reason": "abort",
                    "errors": None,
                    "steps_executed": None,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = SafetyLatch(res_null)
    assert loaded.state == SafetyState.UNKNOWN_OUTPUT_STATE
    assert loaded.last_report is not None
    assert loaded.last_report.errors == ()
    assert loaded.last_report.steps_executed == ()
    loaded.acknowledge_recovery("Cleared null-errors test marker")


def test_live_unt_module_mismatch_rejected_even_with_incompatible_asu_override(tmp_path):
    from pyvar3.instruments.capabilities import MainframeInventory

    live_inv = MainframeInventory(
        family=InstrumentFamily.B1500,
        model="B1500A",
        firmware="A.01.00",
        raw_idn="Keysight Technologies,B1500A,0,A.01.00",
        raw_unt=(
            "B1500A,A.01.00;B1517A,0;B1510A,0;" + ";".join(["0,0"] * 8)
        ),
        slots={
            1: build_slot_capability(1, SMUModuleType.B1517A),
            2: build_slot_capability(2, SMUModuleType.B1510A),
        },
        verified_via_discovery=True,
    )
    stale_manual_slots = {
        1: build_slot_capability(1, SMUModuleType.B1517A),
        2: build_slot_capability(2, SMUModuleType.B1511B, has_verified_asu=True),
    }

    emu = FlexInstrumentEmulator(family=InstrumentFamily.B1500, inventory=live_inv)
    tr = MockVisaTransport(emu)
    plan_ri8 = ExperimentPlan(
        name="b1500_stale_manual_asu",
        instrument_family=InstrumentFamily.B1500,
        terminals=(
            TerminalMapping(role="Force", slot=2, measure_current=True, current_range_code=-8),
            TerminalMapping(role="Return", slot=1, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=5, current_compliance_a=1e-4
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=1e-3),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 1e-3, "Return": 1e-3},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    backend = B1500Backend("MOCK::B1500_ASU_CONFLICT", transport_factory=lambda _r, _t: tr)
    with pytest.raises(ProtocolError, match="conflicts with manual_slots"):
        SweepEngine(backend).run(
            plan_ri8,
            tmp_path / "asu_conflict",
            asu_slots=frozenset({2}),
            manual_slots=stale_manual_slots,
        )
    assert not any(
        op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE")) for op, cmd in tr.history
    )

    # Matching manual_slots (or None) still rejects invalid ASU attachment to B1510A.
    backend2 = B1500Backend(
        "MOCK::B1500_ASU_INVALID",
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    backend2.connect()
    try:
        with pytest.raises(ValueError, match="ASU cannot be attached to B1510A"):
            backend2.discover_inventory(asu_slots=frozenset({2}))
    finally:
        backend2.close()


def test_unreadable_latch_directory_fails_closed_and_preserves_blocking(tmp_path, monkeypatch):
    import pyvar3.instruments.safety as safety_mod

    state_dir = tmp_path / "perm_latches"
    latch = SafetyLatch("GPIB0::17::INSTR", state_dir=state_dir)
    assert latch._latch_root is not None
    latch._latch_root.mkdir(parents=True, exist_ok=True)
    alias_latch = SafetyLatch("AliasBench", state_dir=state_dir)
    alias_latch.record_shutdown(
        ShutdownReport(confirmed_safe=False, reason="abort", errors=("Prior power loss",))
    )

    assert latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        latch.assert_can_energize()

    orig_scandir = safety_mod.os.scandir
    scan_exc: BaseException | None = None

    def _failing_scandir(path="."):
        if scan_exc is not None and Path(path) == latch._latch_root:
            raise scan_exc
        return orig_scandir(path)

    monkeypatch.setattr(safety_mod.os, "scandir", _failing_scandir)
    for err in (
        PermissionError(errno.EACCES, "Simulated unreadable latch dir"),
        OSError(errno.EIO, "Simulated latch dir I/O failure"),
    ):
        scan_exc = err
        assert latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
        with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
            latch.assert_can_energize()

    scan_exc = None
    assert latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        latch.assert_can_energize()

    if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() != 0:
        latch._latch_root.chmod(0o111)
        try:
            assert latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
            with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
                latch.assert_can_energize()
        finally:
            latch._latch_root.chmod(0o755)
        assert latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
        with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
            latch.assert_can_energize()

    # Non-directory latch root fails closed; genuinely absent latch root is SAFE.
    file_root = tmp_path / "file_latch_root"
    file_root.write_text("not a directory", encoding="utf-8")
    assert SafetyLatch("GPIB0::17::INSTR", state_dir=file_root).state == (
        SafetyState.UNKNOWN_OUTPUT_STATE
    )
    absent_root = tmp_path / "does_not_exist_yet"
    assert SafetyLatch("GPIB0::17::INSTR", state_dir=absent_root).state == SafetyState.SAFE


def test_backend_context_manager_raises_on_unconfirmed_shutdown_and_preserves_body_exception():
    # 1. Clean context exit when shutdown fails to confirm (disconnect on CL) raises ShutdownError.
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr1 = MockVisaTransport(emu1)
    b1 = E5270BBackend("MOCK::CTX_UNCONFIRMED_1", transport_factory=lambda _r, _t: tr1)

    with pytest.raises(ShutdownError, match="could not be verified on context exit") as exc1:
        with b1:
            b1.initialize_session()
            b1.safety_latch.mark_energized()
            b1._outputs_may_be_energized = True
            tr1.write("CN 4,5")
            tr1.faults.disconnect_on_cmd_prefix = "CL"

    assert exc1.value.shutdown_report is not None
    assert exc1.value.shutdown_report.confirmed_safe is False
    assert b1.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    assert tr1.closed is True
    assert emu1.enabled_channels == {4, 5}
    SafetyLatch("MOCK::CTX_UNCONFIRMED_1").acknowledge_recovery("Test cleanup after unconfirmed 1")

    # 2. Body exception + unconfirmed shutdown preserves body exception and surfaces failure.
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr2 = MockVisaTransport(emu2)
    b2 = E5270BBackend("MOCK::CTX_UNCONFIRMED_2", transport_factory=lambda _r, _t: tr2)

    with pytest.raises(RuntimeError, match="body boom") as exc2:
        with b2:
            b2.initialize_session()
            b2.safety_latch.mark_energized()
            b2._outputs_may_be_energized = True
            tr2.write("CN 4,5")
            tr2.faults.disconnect_on_cmd_prefix = "CL"
            raise RuntimeError("body boom")

    notes = getattr(exc2.value, "__notes__", [])
    assert any("Hardware safe shutdown could not be verified" in n for n in notes)
    rep2 = getattr(exc2.value, "shutdown_report", None)
    assert rep2 is not None and rep2.confirmed_safe is False
    assert b2.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    assert tr2.closed is True
    SafetyLatch("MOCK::CTX_UNCONFIRMED_2").acknowledge_recovery("Test cleanup after unconfirmed 2")


def test_sweep_engine_single_latch_snapshot_prevents_second_read_masking_setup_failure(
    tmp_path, monkeypatch
):
    # 1. Pre-energization setup failure + simulated failure on any 2nd unwind latch sync:
    #    single snapshot ensures original setup failure propagates and status.json is FAILED.
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr1 = MockVisaTransport(emu1)
    b1 = E5270BBackend("MOCK::SINGLE_SNAP_OK", transport_factory=lambda _r, _t: tr1)
    orig_sync = b1.safety_latch._sync_from_disk_locked
    state1 = {"after_setup": False, "unwind_syncs": 0}

    def _fail_setup(**_kwargs):
        state1["after_setup"] = True
        raise InstrumentError("Simulated setup failure", error_codes=(901,))

    def _guarded_sync():
        if state1["after_setup"]:
            state1["unwind_syncs"] += 1
            if state1["unwind_syncs"] >= 2:
                raise OSError(errno.EIO, "Unexpected second unwind latch sync")
        orig_sync()

    monkeypatch.setattr(b1, "initialize_session", _fail_setup)
    monkeypatch.setattr(b1.safety_latch, "_sync_from_disk_locked", _guarded_sync)

    with pytest.raises(InstrumentError, match="Simulated setup failure"):
        SweepEngine(b1).run(_resistor_plan(), tmp_path / "single_snap_1")

    assert state1["unwind_syncs"] == 1
    assert tr1.closed is True
    run_dir1 = next((tmp_path / "single_snap_1").iterdir())
    status1 = json.loads((run_dir1 / "status.json").read_text(encoding="utf-8"))
    assert status1["state"] == "FAILED"
    assert status1["shutdown_report"]["confirmed_safe"] is True
    assert status1["error"] == "Simulated setup failure"

    # 2. Even if the single unwind snapshot itself fails with EIO, original setup error
    #    still propagates, physical safe shutdown still runs, and status.json is finalized.
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr2 = MockVisaTransport(emu2)
    b2 = E5270BBackend("MOCK::SINGLE_SNAP_EIO", transport_factory=lambda _r, _t: tr2)
    state2 = {"after_setup": False}

    def _fail_setup2(**_kwargs):
        state2["after_setup"] = True
        raise InstrumentError("Simulated setup failure 2", error_codes=(902,))

    orig_sync2 = b2.safety_latch._sync_from_disk_locked

    def _eio_on_unwind():
        if state2["after_setup"]:
            raise OSError(errno.EIO, "Simulated unwind EIO")
        orig_sync2()

    with monkeypatch.context() as mp:
        mp.setattr(b2, "initialize_session", _fail_setup2)
        mp.setattr(b2.safety_latch, "_sync_from_disk_locked", _eio_on_unwind)

        with pytest.raises(InstrumentError, match="Simulated setup failure 2") as exc2:
            SweepEngine(b2).run(_resistor_plan(), tmp_path / "single_snap_2")

    assert any("not confirmed" in n for n in getattr(exc2.value, "__notes__", []))
    assert {"IN", "CL", "CM 0"} <= {cmd for op, cmd in tr2.history if op == "WRITE"}
    assert tr2.closed is True
    run_dir2 = next((tmp_path / "single_snap_2").iterdir())
    status2 = json.loads((run_dir2 / "status.json").read_text(encoding="utf-8"))
    assert status2["state"] == "UNKNOWN_OUTPUT_STATE"
    assert status2["shutdown_report"]["reason"] == "latch_read_error"
    SafetyLatch("MOCK::SINGLE_SNAP_EIO").acknowledge_recovery("Test cleanup after single snap EIO")


def test_live_unt_per_slot_evidence_rejects_stale_manual_on_empty_or_mixed_unsupported():
    from pyvar3.instruments.capabilities import MainframeInventory

    stale_manual = {
        2: build_slot_capability(2, SMUModuleType.B1511B, has_verified_asu=True),
    }

    # 1. Syntactically valid all-empty UNT? 1 MUST reject stale manual_slots.
    emu_empty = FlexInstrumentEmulator(family=InstrumentFamily.B1500)
    tr_empty = MockVisaTransport(emu_empty)
    orig_q_empty = tr_empty.query
    empty_unt = "B1500A,A.01.00;" + ";".join(["0,0"] * 10)
    tr_empty.query = (  # type: ignore[method-assign]
        lambda cmd: empty_unt if cmd.strip().upper().startswith("UNT?") else orig_q_empty(cmd)
    )
    b_empty = B1500Backend("MOCK::B1500_ALL_EMPTY", transport_factory=lambda _r, _t: tr_empty)
    b_empty.connect()
    try:
        with pytest.raises(ProtocolError, match="conflicts with manual_slots"):
            b_empty.discover_inventory(asu_slots=frozenset({2}), manual_slots=stale_manual)
        with pytest.raises(ProtocolError, match="No SMU modules detected"):
            b_empty.discover_inventory()
    finally:
        b_empty.close()

    # 2. Mixed live UNT? 1 (slot 2 = B1510A occupying 2-3, slot 4 = unsupported B1520A) rejects
    #    stale manual B1511B+ASU while keeping live B1510A + explicit empty slots if consistent.
    mixed_unt = (
        "B1500A,A.01.00;0,0;B1510A,0;0,0;B1520A,0;" + ";".join(["0,0"] * 6)
    )
    mixed_inv = MainframeInventory(
        family=InstrumentFamily.B1500,
        model="B1500A",
        firmware="A.01.00",
        raw_idn="Keysight Technologies,B1500A,0,A.01.00",
        raw_unt=mixed_unt,
        slots={2: build_slot_capability(2, SMUModuleType.B1510A)},
        verified_via_discovery=True,
    )
    emu_mixed = FlexInstrumentEmulator(family=InstrumentFamily.B1500, inventory=mixed_inv)
    tr_mixed = MockVisaTransport(emu_mixed)
    orig_q_mixed = tr_mixed.query
    tr_mixed.query = (  # type: ignore[method-assign]
        lambda cmd: mixed_unt if cmd.strip().upper().startswith("UNT?") else orig_q_mixed(cmd)
    )
    b_mixed = B1500Backend("MOCK::B1500_MIXED_UNSUP", transport_factory=lambda _r, _t: tr_mixed)
    b_mixed.connect()
    try:
        with pytest.raises(ProtocolError, match="conflicts with manual_slots"):
            b_mixed.discover_inventory(asu_slots=frozenset({2}), manual_slots=stale_manual)
        with pytest.raises(ProtocolError, match="conflicts with manual_slots"):
            b_mixed.discover_inventory(
                manual_slots={
                    2: build_slot_capability(2, SMUModuleType.B1510A),
                    4: build_slot_capability(4, SMUModuleType.B1511B),
                }
            )
        inv_ok = b_mixed.discover_inventory()
        assert inv_ok.verified_via_discovery is True
        assert sorted(inv_ok.slots) == [2]
        assert inv_ok.slots[2].module_type == SMUModuleType.B1510A
        inv_match = b_mixed.discover_inventory(
            manual_slots={2: build_slot_capability(2, SMUModuleType.B1510A)}
        )
        assert inv_match.verified_via_discovery is True
        with pytest.raises(ValueError, match="ASU cannot be attached to B1510A"):
            b_mixed.discover_inventory(asu_slots=frozenset({2}))
        with pytest.raises(ValueError, match="unsupported module 'B1520A' in slot 4"):
            b_mixed.discover_inventory(asu_slots=frozenset({4}))
        with pytest.raises(ValueError, match="empty or missing slot 1"):
            b_mixed.discover_inventory(asu_slots=frozenset({1}))
    finally:
        b_mixed.close()


def test_backend_context_manager_retries_or_surfaces_current_session_unconfirmed_shutdown():
    from pyvar3.experiment.compiler import PlanCompiler

    inv = default_lab_e5270b_inventory(verified_via_discovery=True)
    compiled = PlanCompiler.compile(_resistor_plan(), inv)

    # 1. Explicit verified_safe_shutdown() fails transiently (CL disconnect), fault removed before
    #    context exit -> __exit__() retries CL and disconnects slots 4 & 5.
    res1 = "MOCK::CTX_UNCONFIRMED_TRANSIENT"
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    faults1 = FaultInjectionConfig(fail_shutdown_cmd_prefix="CL")
    b1 = E5270BBackend(
        res1, transport_factory=lambda _r, _t: MockVisaTransport(emu1, faults=faults1)
    )
    try:
        with b1:
            b1.initialize_session()
            b1.configure_sweep(compiled.execution_config)
            assert emu1.enabled_channels == {4, 5}
            rep1 = b1.verified_safe_shutdown("explicit unconfirmed test")
            assert rep1.confirmed_safe is False
            assert b1.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
            faults1.fail_shutdown_cmd_prefix = None
        assert emu1.enabled_channels == set()
        assert emu1.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
        assert b1.safety_latch.state == SafetyState.SAFE
    finally:
        SafetyLatch(res1).acknowledge_recovery("Test cleanup 1")

    # 2. Persistent CL failure after explicit verified_safe_shutdown() -> __exit__ raises
    #    ShutdownError (never closes cleanly while outputs may still be connected).
    res2 = "MOCK::CTX_UNCONFIRMED_PERSIST"
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    faults2 = FaultInjectionConfig(fail_shutdown_cmd_prefix="CL")
    b2 = E5270BBackend(
        res2, transport_factory=lambda _r, _t: MockVisaTransport(emu2, faults=faults2)
    )
    try:
        with pytest.raises(ShutdownError, match="CL failed"):
            with b2:
                b2.initialize_session()
                b2.configure_sweep(compiled.execution_config)
                rep2 = b2.verified_safe_shutdown("explicit persistent failure")
                assert rep2.confirmed_safe is False
    finally:
        SafetyLatch(res2).acknowledge_recovery("Test cleanup 2")

    # 3. Transient failure during initialize_session(reset_instrument=True) cleanup: when *RST
    #    fails transiently while channels are energized and CL fails during internal cleanup,
    #    catching the init error and clearing the CL fault still lets __exit__() disconnect them.
    res3 = "MOCK::CTX_INIT_UNCONFIRMED"
    emu3 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    faults3 = FaultInjectionConfig(timeout_on_cmd_prefix="*RST", fail_shutdown_cmd_prefix="CL")
    tr3 = MockVisaTransport(emu3, faults=faults3)
    orig_write3 = tr3.write

    def _energize_during_rst_write(cmd: str) -> None:
        if cmd.strip().upper() == "*RST":
            emu3.handle_write("CN 4,5")
        orig_write3(cmd)

    tr3.write = _energize_during_rst_write  # type: ignore[method-assign]
    b3 = E5270BBackend(res3, transport_factory=lambda _r, _t: tr3)
    try:
        with b3:
            with pytest.raises(InstrumentTimeoutError, match=r"\*RST"):
                b3.initialize_session(reset_instrument=True)
            assert 4 in emu3.enabled_channels and 5 in emu3.enabled_channels
            assert b3.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
            faults3.fail_shutdown_cmd_prefix = None
        assert emu3.enabled_channels == set()
        assert emu3.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
        assert b3.safety_latch.state == SafetyState.SAFE
    finally:
        SafetyLatch(res3).acknowledge_recovery("Test cleanup 3")

    # 4. Pre-existing UNKNOWN_OUTPUT_STATE marker on read-only `with backend:` exits cleanly.
    res4 = "MOCK::CTX_READONLY_PREEXISTING"
    pre_latch = SafetyLatch(res4)
    pre_latch.record_shutdown(ShutdownReport(confirmed_safe=False, reason="prior crash"))
    try:
        emu4 = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
        b4 = E5270BBackend(res4, transport_factory=lambda _r, _t: MockVisaTransport(emu4))
        with b4:
            inv4 = b4.discover_inventory()
            assert inv4.verified_via_discovery is True
        assert b4.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    finally:
        pre_latch.acknowledge_recovery("Test cleanup 4")


def test_terminal_acquisition_shuts_down_before_blocked_observers_and_commit(tmp_path, monkeypatch):
    from pyvar3.storage.run_store import RunStore

    orig_commit = RunStore.commit_chunk

    # 1. Active cancel during XE: blocked on_chunk/on_progress observes outputs ALREADY OFF.
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.05,
    )
    b1 = E5270BBackend(
        "MOCK::ORDER_ABORT", transport_factory=lambda _r, _t: MockVisaTransport(emu1)
    )
    tok1 = CancellationToken()
    snapshots1: list[tuple[str, set[int], str]] = []
    chunk_entered = threading.Event()
    release_cb = threading.Event()

    def _recording_commit(self, chunk):
        snapshots1.append(
            ("commit", set(emu1.enabled_channels), emu1.handle_query("LOP?").strip())
        )
        return orig_commit(self, chunk)

    def _blocking_on_chunk1(_chunk):
        snapshots1.append(
            ("on_chunk", set(emu1.enabled_channels), emu1.handle_query("LOP?").strip())
        )
        chunk_entered.set()
        assert release_cb.wait(timeout=3.0)

    def _on_progress1(_cur, _tot, _el):
        snapshots1.append(
            ("on_progress", set(emu1.enabled_channels), emu1.handle_query("LOP?").strip())
        )

    exc_holder: list[BaseException] = []

    def _runner():
        try:
            SweepEngine(b1).run(
                ExperimentPlan(
                    name="abort_order",
                    instrument_family=InstrumentFamily.E5270B,
                    terminals=(
                        TerminalMapping(role="Force", slot=4, measure_current=True),
                        TerminalMapping(role="Return", slot=5, measure_current=True),
                    ),
                    inner_sweep=InnerSweepAxis(
                        role="Force", start_v=0.0, stop_v=0.5, steps=51, current_compliance_a=0.01
                    ),
                    constant_biases=(
                        ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
                    ),
                    protection=ProtectionPolicy(
                        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
                        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
                    ),
                    acquisition=AcquisitionSettings(output_format=21),
                ),
                tmp_path / "order_abort",
                cancel_token=tok1,
                on_chunk=_blocking_on_chunk1,
                on_progress=_on_progress1,
                on_xe_in_flight=lambda: tok1.request_active_abort("Active abort while stalled"),
            )
        except BaseException as exc:
            exc_holder.append(exc)

    with monkeypatch.context() as mp:
        mp.setattr(RunStore, "commit_chunk", _recording_commit)
        th = threading.Thread(target=_runner)
        th.start()
        assert chunk_entered.wait(timeout=3.0)
        # While observer is still blocked, outputs MUST already be disconnected!
        assert emu1.enabled_channels == set()
        assert emu1.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
        release_cb.set()
        th.join(timeout=3.0)

    assert len(exc_holder) == 1 and isinstance(exc_holder[0], MeasurementAbortedError)
    assert exc_holder[0].shutdown_report.confirmed_safe is True
    assert [tag for tag, _ch, _lop in snapshots1] == ["commit", "on_chunk", "on_progress"]
    assert all(
        ch == set() and lop == "LOP00,00,00,00,00,00,00,00" for _tag, ch, lop in snapshots1
    )

    # 2. Stop-after-curve requested before final XE returns & on normal final curve ->
    #    outputs are ALREADY OFF inside both commit_chunk, on_chunk, and on_progress.
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.02,
    )
    b2 = E5270BBackend("MOCK::ORDER_STOP", transport_factory=lambda _r, _t: MockVisaTransport(emu2))
    tok2 = CancellationToken()
    stop_obs: list[tuple[str, int, set[int]]] = []
    with pytest.raises(MeasurementAbortedError):
        SweepEngine(b2).run(
            _resistor_plan(outer=True),
            tmp_path / "order_stop",
            cancel_token=tok2,
            on_xe_in_flight=lambda: tok2.request_stop_after_curve("Stop after curve 0"),
            on_chunk=lambda c: stop_obs.append(
                ("on_chunk", c.chunk_id, set(emu2.enabled_channels))
            ),
            on_progress=lambda cur, _tot, _el: stop_obs.append(
                ("on_progress", cur, set(emu2.enabled_channels))
            ),
        )
    assert stop_obs == [("on_chunk", 0, set()), ("on_progress", 1, set())]

    emu3 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    b3 = E5270BBackend(
        "MOCK::ORDER_NORMAL", transport_factory=lambda _r, _t: MockVisaTransport(emu3)
    )
    norm_obs: list[tuple[str, int, set[int]]] = []
    res3 = SweepEngine(b3).run(
        _resistor_plan(outer=True),
        tmp_path / "order_normal",
        on_chunk=lambda c: norm_obs.append(("on_chunk", c.chunk_id, set(emu3.enabled_channels))),
        on_progress=lambda cur, _tot, _el: norm_obs.append(
            ("on_progress", cur, set(emu3.enabled_channels))
        ),
    )
    assert res3.final_state == "COMPLETED"
    # Curves 0 & 1 keep bias enabled; final curve (chunk 2) shuts down before observers!
    assert norm_obs == [
        ("on_chunk", 0, {4, 5}),
        ("on_progress", 1, {4, 5}),
        ("on_chunk", 1, {4, 5}),
        ("on_progress", 2, {4, 5}),
        ("on_chunk", 2, set()),
        ("on_progress", 3, set()),
    ]


def test_reused_backend_unknown_latch_never_reuses_prior_safe_shutdown_report(
    tmp_path, monkeypatch
):
    from pyvar3.instruments import safety as safety_mod

    res = "MOCK::REUSED_STALE_REPORT"
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend = E5270BBackend(res, transport_factory=lambda _r, _t: MockVisaTransport(emu))

    # Run 1 succeeds cleanly -> _last_report holds Run 1's SAFE report.
    res1 = SweepEngine(backend).run(_resistor_plan(), tmp_path / "run1")
    ts1 = res1.shutdown_report.timestamp_utc
    assert res1.shutdown_report.confirmed_safe is True

    # Run 2 hits PermissionError during pre-energize latch read inside initialize_session.
    latch_file = backend.safety_latch._latch_file
    assert latch_file is not None
    orig_scandir = safety_mod.os.scandir
    inject = {"perm": False}

    def _perm_scandir(path="."):
        if inject["perm"] and Path(path) == latch_file.parent:
            raise PermissionError(errno.EACCES, "Simulated EACCES on latch dir")
        return orig_scandir(path)

    orig_init = backend.initialize_session

    def _init_with_perm(**kwargs):
        inject["perm"] = True
        return orig_init(**kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(safety_mod.os, "scandir", _perm_scandir)
        mp.setattr(backend, "initialize_session", _init_with_perm)

        with pytest.raises(SafetyLatchError, match="Simulated EACCES"):
            SweepEngine(backend).run(_resistor_plan(), tmp_path / "run2")

    inject["perm"] = False
    run2_dir = next((tmp_path / "run2").iterdir())
    status2 = json.loads((run2_dir / "status.json").read_text(encoding="utf-8"))
    assert status2["state"] == "UNKNOWN_OUTPUT_STATE"
    sd2 = status2["shutdown_report"]
    assert sd2["confirmed_safe"] is False
    assert sd2["timestamp_utc"] != ts1
    assert any("Simulated EACCES" in err for err in sd2["errors"])

    # Also test real POSIX chmod 0o111 when running non-root.
    if os.name == "posix" and os.geteuid() != 0:
        latch_dir = latch_file.parent
        latch_dir.mkdir(parents=True, exist_ok=True)
        try:
            def _chmod_init(**kwargs):
                os.chmod(latch_dir, 0o111)
                return orig_init(**kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(backend, "initialize_session", _chmod_init)
                with pytest.raises(SafetyLatchError):
                    SweepEngine(backend).run(_resistor_plan(), tmp_path / "run3_posix")
        finally:
            os.chmod(latch_dir, 0o755)
        run3_dir = next((tmp_path / "run3_posix").iterdir())
        status3 = json.loads((run3_dir / "status.json").read_text(encoding="utf-8"))
        assert status3["state"] == "UNKNOWN_OUTPUT_STATE"
        assert status3["shutdown_report"]["confirmed_safe"] is False
        assert status3["shutdown_report"]["timestamp_utc"] != ts1


def test_live_unt_with_err_query_failure_fails_closed_without_manual_fallback():
    live_unt = "B1500A,A.01.00;0,0;B1510A,0;" + ";".join(["0,0"] * 8)
    stale_manual = {
        2: build_slot_capability(2, SMUModuleType.B1511B, has_verified_asu=True),
    }

    for err_mode, expect_exc in (
        ("code", InstrumentError),
        ("malformed", ProtocolError),
        ("timeout", InstrumentTimeoutError),
    ):
        emu = FlexInstrumentEmulator(family=InstrumentFamily.B1500)
        tr = MockVisaTransport(emu)
        orig_query = tr.query

        def _query(cmd: str, _mode: str = err_mode, _orig=orig_query) -> str:
            u = cmd.strip().upper()
            if u.startswith("UNT?"):
                return live_unt
            if u.startswith("ERR?"):
                if _mode == "code":
                    return "302,0,0,0\r\n"
                if _mode == "malformed":
                    return "0\r\n"
                raise InstrumentTimeoutError("Injected timeout on ERR?")
            return _orig(cmd)

        tr.query = _query  # type: ignore[method-assign]
        b = B1500Backend(f"MOCK::UNT_ERR_{err_mode}", transport_factory=lambda _r, _t: tr)
        b.connect()
        try:
            with pytest.raises(expect_exc):
                b.discover_inventory(asu_slots=frozenset({2}), manual_slots=stale_manual)
            assert not any(
                op == "WRITE" and cmd.strip().upper().startswith(("CN", "DV", "WV", "XE"))
                for op, cmd in tr.history
            )
        finally:
            b.close()


def test_initialize_session_cleanup_latch_write_failure_preserves_original_setup_error(
    tmp_path, monkeypatch
):
    res = "MOCK::SETUP_BC_CL_ENOSPC"
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    faults = FaultInjectionConfig(disconnect_on_cmd_prefix="BC", fail_shutdown_cmd_prefix="CL")
    backend = E5270BBackend(
        res, transport_factory=lambda _r, _t: MockVisaTransport(emu, faults=faults)
    )

    orig_persist = backend.safety_latch._persist_state_locked
    persist_calls = {"n": 0}

    def _enospc_on_second_persist(state, reason):
        persist_calls["n"] += 1
        if state == SafetyState.UNKNOWN_OUTPUT_STATE:
            raise SafetyLatchError(
                f"Failed persisting safety marker ({state.value}) for {res!r}: "
                "[Errno 28] No space left on device"
            )
        return orig_persist(state, reason)

    with monkeypatch.context() as mp:
        mp.setattr(backend.safety_latch, "_persist_state_locked", _enospc_on_second_persist)

        with pytest.raises(CommunicationLostError, match="BC") as exc_info:
            SweepEngine(backend).run(_resistor_plan(), tmp_path / "setup_enospc")

    notes = " | ".join(str(n) for n in getattr(exc_info.value, "__notes__", ()))
    assert "No space left on device" in notes
    assert "CL failed" in notes
    run_dir = next((tmp_path / "setup_enospc").iterdir())
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "UNKNOWN_OUTPUT_STATE"
    assert "BC" in status["error"]
    sd_errs = " | ".join(status["shutdown_report"]["errors"])
    assert "CL failed" in sd_errs
    assert "No space left on device" in sd_errs

    SafetyLatch(res).acknowledge_recovery("Test cleanup after setup enospc")


def test_visa_close_failure_surfaced_separately_from_electrical_safety(tmp_path):
    # 1. SweepEngine with ONLY fail_close=True: electrical safety confirmed SAFE,
    #    SafetyLatch remains SAFE, status.json is FAILED (not COMPLETED), and TransportError raised.
    res1 = "MOCK::CLOSE_FAIL_ENGINE"
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    b1 = E5270BBackend(
        res1,
        transport_factory=lambda _r, _t: MockVisaTransport(
            emu1, faults=FaultInjectionConfig(fail_close=True)
        ),
    )
    with pytest.raises(TransportError, match="releasing the VISA resource failed") as exc1:
        SweepEngine(b1).run(_resistor_plan(), tmp_path / "close_only")

    assert emu1.enabled_channels == set()
    assert b1.safety_latch.state == SafetyState.SAFE
    assert getattr(exc1.value, "close_errors", ())
    run_dir1 = Path(getattr(exc1.value, "run_dir"))
    status1 = json.loads((run_dir1 / "status.json").read_text(encoding="utf-8"))
    assert status1["state"] == "FAILED"
    assert status1["shutdown_report"]["confirmed_safe"] is True
    assert status1["close_errors"]

    # 2. Backend context manager surfaces fail_close on clean exit without masking body errors.
    b2 = E5270BBackend(
        "MOCK::CLOSE_FAIL_CTX_CLEAN",
        transport_factory=lambda _r, _t: MockVisaTransport(
            FlexInstrumentEmulator(family=InstrumentFamily.E5270B),
            faults=FaultInjectionConfig(fail_close=True),
        ),
    )
    with pytest.raises(TransportError, match="releasing the VISA resource failed"):
        with b2:
            b2.discover_inventory()

    b3 = E5270BBackend(
        "MOCK::CLOSE_FAIL_CTX_BODY",
        transport_factory=lambda _r, _t: MockVisaTransport(
            FlexInstrumentEmulator(family=InstrumentFamily.E5270B),
            faults=FaultInjectionConfig(fail_close=True),
        ),
    )
    with pytest.raises(RuntimeError, match="body boom") as exc3:
        with b3:
            raise RuntimeError("body boom")
    assert getattr(exc3.value, "close_errors", ())
    notes3 = getattr(exc3.value, "__notes__", ())
    assert any("VISA session release failed" in str(n) for n in notes3)

    # 3. SweepEngine with BOTH primary failure (XE timeout) and fail_close=True preserves primary.
    emu4 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.05,
    )
    b4 = E5270BBackend(
        "MOCK::CLOSE_FAIL_PRIMARY",
        timeouts=TimeoutPolicy(command_s=0.5, poll_interval_s=0.01, sweep_s=0.05, abort_s=0.05),
        transport_factory=lambda _r, _t: MockVisaTransport(
            emu4, faults=FaultInjectionConfig(hang_xe_forever=True, fail_close=True)
        ),
    )
    with pytest.raises(InstrumentTimeoutError) as exc4:
        SweepEngine(b4).run(_resistor_plan(), tmp_path / "close_with_primary")
    assert getattr(exc4.value, "close_errors", ())
    assert emu4.enabled_channels == set()


def test_cancel_during_nonterminal_commit_shuts_down_before_observers(tmp_path, monkeypatch):
    from pyvar3.storage.run_store import RunStore

    plan_2curve = ExperimentPlan(
        name="two_curve_commit_cancel",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=5, current_compliance_a=0.01
        ),
        outer_axes=(
            OuterVoltageAxis(role="Return", values_v=(0.1, 0.2), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    orig_commit = RunStore.commit_chunk

    for req_kind in ("active", "stop_after_curve"):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        backend = E5270BBackend(
            f"MOCK::COMMIT_CANCEL_{req_kind}",
            transport_factory=lambda _r, _t, e=emu: MockVisaTransport(e),
        )
        tok = CancellationToken()
        observed: list[tuple[str, int, set[int], str, float]] = []

        def _cancelling_commit(self, chunk, _t=tok, _e=emu, _k=req_kind):
            receipt = orig_commit(self, chunk)
            if chunk.chunk_id == 0:
                # Right as first non-terminal commit completes, channels are still connected @ 0.1V
                assert _e.enabled_channels == {4, 5}
                assert _e.forced_voltages.get(5) == pytest.approx(0.1)
                if _k == "active":
                    _t.request_active_abort("Cancel right as commit 0 finishes")
                else:
                    _t.request_stop_after_curve("Stop right as commit 0 finishes")
            return receipt

        def _on_chunk(chunk):
            observed.append(
                (
                    "on_chunk",
                    chunk.chunk_id,
                    set(emu.enabled_channels),
                    emu.handle_query("LOP?").strip(),
                    emu.forced_voltages.get(5, 0.0),
                )
            )

        def _on_progress(cur, _tot, _el):
            observed.append(
                (
                    "on_progress",
                    cur,
                    set(emu.enabled_channels),
                    emu.handle_query("LOP?").strip(),
                    emu.forced_voltages.get(5, 0.0),
                )
            )

        with monkeypatch.context() as mp:
            mp.setattr(RunStore, "commit_chunk", _cancelling_commit)
            with pytest.raises(MeasurementAbortedError) as exc_info:
                SweepEngine(backend).run(
                    plan_2curve,
                    tmp_path / f"commit_cancel_{req_kind}",
                    cancel_token=tok,
                    on_chunk=_on_chunk,
                    on_progress=_on_progress,
                )

        assert exc_info.value.shutdown_report.confirmed_safe is True
        assert observed == [
            ("on_chunk", 0, set(), "LOP00,00,00,00,00,00,00,00", 0.0),
            ("on_progress", 1, set(), "LOP00,00,00,00,00,00,00,00", 0.0),
        ]
        assert emu.enabled_channels == set()


def test_terminal_shutdown_transient_cl_retries_and_persistent_skips_observers(tmp_path):
    # 1. Transient failure on first shutdown CL on final curve:
    #    bounded retry succeeds BEFORE on_chunk/on_progress enter, disconnecting outputs -> SAFE.
    res1 = "MOCK::TERM_SD_TRANSIENT"
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr1 = MockVisaTransport(emu1)
    orig_write1 = tr1.write
    cl_calls1 = {"n": 0}

    def _fail_first_cl_only(cmd: str) -> None:
        if cmd.strip().upper() == "CL":
            cl_calls1["n"] += 1
            if cl_calls1["n"] == 1:
                raise TransportError("Transient CL failure on first shutdown attempt")
        orig_write1(cmd)

    tr1.write = _fail_first_cl_only  # type: ignore[method-assign]
    b1 = E5270BBackend(res1, transport_factory=lambda _r, _t: tr1)
    obs1: list[tuple[str, set[int], SafetyState, str]] = []
    run_res1 = SweepEngine(b1).run(
        _resistor_plan(),
        tmp_path / "term_sd_transient",
        on_chunk=lambda _c: obs1.append(
            (
                "on_chunk",
                set(emu1.enabled_channels),
                b1.safety_latch.state,
                emu1.handle_query("LOP?").strip(),
            )
        ),
        on_progress=lambda _cur, _tot, _el: obs1.append(
            (
                "on_progress",
                set(emu1.enabled_channels),
                b1.safety_latch.state,
                emu1.handle_query("LOP?").strip(),
            )
        ),
    )
    assert cl_calls1["n"] == 2
    assert run_res1.final_state == "COMPLETED"
    assert run_res1.shutdown_report.confirmed_safe is True
    assert len(run_res1.shutdown_report.failed_attempts) == 1
    assert b1.safety_latch.state == SafetyState.SAFE
    assert obs1 == [
        ("on_chunk", set(), SafetyState.SAFE, "LOP00,00,00,00,00,00,00,00"),
        ("on_progress", set(), SafetyState.SAFE, "LOP00,00,00,00,00,00,00,00"),
    ]

    # 2. Persistent CL failure on final curve: retries once (2 total attempts), preserves chunk,
    #    skips user callbacks completely, closes VISA, latches UNKNOWN_OUTPUT_STATE, raises!
    res2 = "MOCK::TERM_SD_PERSIST"
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr2 = MockVisaTransport(emu2, faults=FaultInjectionConfig(fail_shutdown_cmd_prefix="CL"))
    orig_write2 = tr2.write
    cl_calls2 = {"n": 0}

    def _count_cl(cmd: str) -> None:
        if cmd.strip().upper() == "CL":
            cl_calls2["n"] += 1
        orig_write2(cmd)

    tr2.write = _count_cl  # type: ignore[method-assign]
    b2 = E5270BBackend(res2, transport_factory=lambda _r, _t: tr2)
    callback_entered: list[str] = []
    with pytest.raises(ShutdownError, match="CL failed"):
        SweepEngine(b2).run(
            _resistor_plan(),
            tmp_path / "term_sd_persist",
            on_chunk=lambda _c: callback_entered.append("on_chunk"),
            on_progress=lambda *_a: callback_entered.append("on_progress"),
        )
    assert cl_calls2["n"] == 2
    assert callback_entered == []
    assert tr2.closed is True
    run_dir2 = next((tmp_path / "term_sd_persist").iterdir())
    status2 = json.loads((run_dir2 / "status.json").read_text(encoding="utf-8"))
    assert status2["state"] == "UNKNOWN_OUTPUT_STATE"
    assert status2["completed_chunks"] == 1
    assert b2.safety_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    SafetyLatch(res2).acknowledge_recovery("Test cleanup after persistent shutdown failure")

    # 3. Transient CL failure inside initialize_session(reset_instrument=True) gets bounded
    #    teardown retry while preserving the original setup error.
    res3 = "MOCK::INIT_SD_TRANSIENT"
    emu3 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr3 = MockVisaTransport(emu3)
    orig_write3 = tr3.write
    cl_calls3 = {"n": 0}

    def _fail_rst_and_first_cl(cmd: str) -> None:
        u = cmd.strip().upper()
        if u == "*RST":
            emu3.handle_write("CN 4,5")
            raise InstrumentTimeoutError("Injected *RST failure")
        if u == "CL":
            cl_calls3["n"] += 1
            if cl_calls3["n"] == 1:
                raise TransportError("Transient CL failure in initialize_session")
        orig_write3(cmd)

    tr3.write = _fail_rst_and_first_cl  # type: ignore[method-assign]
    b3 = E5270BBackend(res3, transport_factory=lambda _r, _t: tr3)
    with pytest.raises(InstrumentTimeoutError, match="Injected \\*RST failure"):
        SweepEngine(b3).run(_resistor_plan(), tmp_path / "init_sd_transient")
    assert cl_calls3["n"] == 2
    assert emu3.enabled_channels == set()
    assert b3.safety_latch.state == SafetyState.SAFE


def test_rejected_duplicate_connect_preserves_session_unconfirmed_shutdown():
    from pyvar3.experiment.compiler import PlanCompiler

    inv = default_lab_e5270b_inventory(verified_via_discovery=True)
    compiled = PlanCompiler.compile(_resistor_plan(), inv)

    res = "MOCK::DUP_CONNECT_UNCONFIRMED"
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    faults = FaultInjectionConfig(fail_shutdown_cmd_prefix="CL")
    backend = E5270BBackend(
        res, transport_factory=lambda _r, _t: MockVisaTransport(emu, faults=faults)
    )
    try:
        with backend:
            backend.initialize_session()
            backend.configure_sweep(compiled.execution_config)
            assert emu.enabled_channels == {4, 5}
            rep = backend.verified_safe_shutdown("transient unconfirmed CL")
            assert rep.confirmed_safe is False
            assert backend.session_unconfirmed_shutdown is not None

            # Rejected duplicate/nested connect() MUST NOT clear _session_unconfirmed_shutdown.
            with pytest.raises(ResourceBusyError):
                backend.connect()
            with pytest.raises(ResourceBusyError):
                with backend:
                    pass
            assert backend.session_unconfirmed_shutdown is not None

            faults.fail_shutdown_cmd_prefix = None
        # Outer __exit__() still retries CL and disconnects both channels!
        assert emu.enabled_channels == set()
        assert emu.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
        assert backend.safety_latch.state == SafetyState.SAFE
    finally:
        SafetyLatch(res).acknowledge_recovery("Test cleanup after duplicate connect")


def test_manual_inventory_fallback_validates_frame_slot_bounds_and_module_family():
    from pyvar3.exceptions import PlanValidationError
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.instruments.capabilities import MainframeInventory, parse_unt_inventory

    def _no_unt_backend(family: InstrumentFamily, model: str, res_id: str):
        inv = MainframeInventory(
            family=family,
            model=model,
            firmware="B.01.00",
            raw_idn=f"Agilent Technologies,{model},0,B.01.00",
            raw_unt="",
            slots={},
            verified_via_discovery=False,
        )
        emu = FlexInstrumentEmulator(family=family, inventory=inv)
        tr = MockVisaTransport(emu)
        orig_q = tr.query

        def _query_no_unt(cmd: str) -> str:
            if cmd.strip().upper().startswith("UNT?"):
                raise ProtocolError("UNT? unsupported")
            return orig_q(cmd)

        tr.query = _query_no_unt  # type: ignore[method-assign]
        if family == InstrumentFamily.E5270B:
            return E5270BBackend(res_id, transport_factory=lambda _r, _t: tr), tr
        return B1500Backend(res_id, transport_factory=lambda _r, _t: tr), tr

    # 1. E5270B (8 slots) rejects manual slots 9 and 10 and B15xx modules.
    b_5270, tr_5270 = _no_unt_backend(InstrumentFamily.E5270B, "E5270B", "MOCK::MANUAL_5270")
    b_5270.connect()
    try:
        with pytest.raises(ValueError, match="outside E5270B frame range 1..8"):
            b_5270.discover_inventory(
                manual_slots={
                    9: build_slot_capability(9, SMUModuleType.E5287A),
                    10: build_slot_capability(10, SMUModuleType.E5287A),
                }
            )
        with pytest.raises(ValueError, match="incompatible with E5270B"):
            b_5270.discover_inventory(
                manual_slots={1: build_slot_capability(1, SMUModuleType.B1517A)}
            )
        with pytest.raises(ValueError, match="must define at least one SMU slot"):
            b_5270.discover_inventory(manual_slots={})
        with pytest.raises(ValueError, match="does not match capability slot"):
            b_5270.discover_inventory(
                manual_slots={1: build_slot_capability(2, SMUModuleType.E5287A)}
            )
        assert not any(
            op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE"))
            for op, cmd in tr_5270.history
        )
    finally:
        b_5270.close()

    # 2. 2-slot E5262A and E5263A reject manual slots outside 1..2.
    for model in ("E5262A", "E5263A"):
        b_2, tr_2 = _no_unt_backend(InstrumentFamily.E5270B, model, f"MOCK::MANUAL_{model}")
        b_2.connect()
        try:
            with pytest.raises(ValueError, match="outside E5270B frame range 1..2"):
                b_2.discover_inventory(
                    manual_slots={3: build_slot_capability(3, SMUModuleType.E5287A)}
                )
            inv_ok = b_2.discover_inventory(
                manual_slots={
                    1: build_slot_capability(1, SMUModuleType.E5287A),
                    2: build_slot_capability(2, SMUModuleType.E5287A),
                }
            )
            assert inv_ok.verified_via_discovery is False
            assert sorted(inv_ok.slots) == [1, 2]
            assert not any(
                op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE"))
                for op, cmd in tr_2.history
            )
        finally:
            b_2.close()

    # 3. B1500 rejects E528x modules in manual_slots and accepts slots 9/10 for B15xx.
    b_1500, tr_1500 = _no_unt_backend(InstrumentFamily.B1500, "B1500A", "MOCK::MANUAL_B1500")
    b_1500.connect()
    try:
        with pytest.raises(ValueError, match="incompatible with B1500"):
            b_1500.discover_inventory(
                manual_slots={1: build_slot_capability(1, SMUModuleType.E5287A)}
            )
        inv_b = b_1500.discover_inventory(
            manual_slots={
                9: build_slot_capability(9, SMUModuleType.B1517A),
                10: build_slot_capability(10, SMUModuleType.B1511B),
            }
        )
        assert sorted(inv_b.slots) == [9, 10]
        assert not any(
            op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE"))
            for op, cmd in tr_1500.history
        )
    finally:
        b_1500.close()

    # 4. PlanCompiler & MainframeInventory.from_dict enforce defense-in-depth too.
    bad_e5270_inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.00",
        raw_idn="Agilent Technologies,E5270B,0,B.01.00",
        raw_unt="",
        slots={9: build_slot_capability(9, SMUModuleType.E5287A)},
        verified_via_discovery=False,
    )
    bad_plan = ExperimentPlan(
        name="bad_slot_9",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(TerminalMapping(role="Force", slot=9, measure_current=True),),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=1e-3
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0},
            max_abs_current_by_role={"Force": 1e-2},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    with pytest.raises(PlanValidationError, match="outside E5270B .* frame range 1..8"):
        PlanCompiler.compile(bad_plan, bad_e5270_inv)
    with pytest.raises(ValueError, match="outside E5270B .* frame range 1..8"):
        MainframeInventory.from_dict(bad_e5270_inv.to_dict())

    cross_family_inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.00",
        raw_idn="Agilent Technologies,E5270B,0,B.01.00",
        raw_unt="",
        slots={1: build_slot_capability(1, SMUModuleType.B1517A)},
        verified_via_discovery=False,
    )
    with pytest.raises(ValueError, match="incompatible with E5270B"):
        MainframeInventory.from_dict(cross_family_inv.to_dict())

    # 5. Dual-slot HPSMU physical footprint & overlap validation (Keysight 9018-01855 / 9018-01851).
    # E5280B on channel 4 occupies physical slots 3-4, so channel 3 cannot hold another module.
    b_ov_5270, tr_ov_5270 = _no_unt_backend(
        InstrumentFamily.E5270B, "E5270B", "MOCK::MANUAL_5270_OV"
    )
    b_ov_5270.connect()
    try:
        with pytest.raises(ValueError, match="Physical slot 3 overlap"):
            b_ov_5270.discover_inventory(
                manual_slots={
                    3: build_slot_capability(3, SMUModuleType.E5287A),
                    4: build_slot_capability(4, SMUModuleType.E5280B),
                }
            )
        with pytest.raises(ValueError, match="Physical slot 3 overlap"):
            b_ov_5270.discover_inventory(
                manual_slots={
                    3: build_slot_capability(3, SMUModuleType.E5280B),
                    4: build_slot_capability(4, SMUModuleType.E5280B),
                }
            )
        adj_inv = b_ov_5270.discover_inventory(
            manual_slots={
                2: build_slot_capability(2, SMUModuleType.E5287A),
                4: build_slot_capability(4, SMUModuleType.E5280B),
                5: build_slot_capability(5, SMUModuleType.E5287A),
            }
        )
        assert sorted(adj_inv.slots) == [2, 4, 5]
        dual_adj = b_ov_5270.discover_inventory(
            manual_slots={
                2: build_slot_capability(2, SMUModuleType.E5280B),
                4: build_slot_capability(4, SMUModuleType.E5280B),
                6: build_slot_capability(6, SMUModuleType.E5280B),
            }
        )
        assert sorted(dual_adj.slots) == [2, 4, 6]
        assert not any(
            op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE"))
            for op, cmd in tr_ov_5270.history
        )
    finally:
        b_ov_5270.close()

    overlap_e5270_inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.00",
        raw_idn="Agilent Technologies,E5270B,0,B.01.00",
        raw_unt="",
        slots={
            3: build_slot_capability(3, SMUModuleType.E5287A),
            4: build_slot_capability(4, SMUModuleType.E5280B),
        },
        verified_via_discovery=False,
    )
    with pytest.raises(ValueError, match="Physical slot 3 overlap"):
        MainframeInventory.from_dict(overlap_e5270_inv.to_dict())
    overlap_plan = ExperimentPlan(
        name="overlap_slots_4_3",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=3, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=1e-3
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=1e-3),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 1e-2, "Return": 1e-2},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    with pytest.raises(PlanValidationError, match="Physical slot 3 overlap"):
        PlanCompiler.compile(overlap_plan, overlap_e5270_inv)
    with pytest.raises(ValueError, match="Physical slot 3 overlap"):
        parse_unt_inventory(
            "E5270B,B.01.00;0,0;0,0;E5287A,0;E5280B,0;0,0;0,0;0,0;0,0",
            mode=1,
            expected_slots=8,
            family=InstrumentFamily.E5270B,
        )

    # Direct SDK SMUSlotCapability construction (without build_slot_capability or slot_span)
    # MUST still derive dual-slot spans and reject physical slot collisions / illegal channels.
    canon_5280 = build_slot_capability(4, SMUModuleType.E5280B, revision="0")
    sdk_5280 = SMUSlotCapability(
        slot=4,
        module_type=SMUModuleType.E5280B,
        revision="0",
        max_voltage_v=canon_5280.max_voltage_v,
        max_power_w=canon_5280.max_power_w,
        valid_v_source_ranges=canon_5280.valid_v_source_ranges,
        valid_v_meas_ranges=canon_5280.valid_v_meas_ranges,
        valid_i_source_ranges=canon_5280.valid_i_source_ranges,
        valid_i_meas_ranges=canon_5280.valid_i_meas_ranges,
    )
    assert sdk_5280.slot_span == 2
    assert sdk_5280.occupied_slots == (3, 4)

    sdk_overlap_inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.00",
        raw_idn="Agilent Technologies,E5270B,0,B.01.00",
        raw_unt="",
        slots={3: build_slot_capability(3, SMUModuleType.E5287A), 4: sdk_5280},
        verified_via_discovery=False,
    )
    with pytest.raises(PlanValidationError, match="Physical slot 3 overlap"):
        PlanCompiler.compile(overlap_plan, sdk_overlap_inv)

    b_sdk, _ = _no_unt_backend(InstrumentFamily.E5270B, "E5270B", "MOCK::MANUAL_5270_SDK")
    b_sdk.connect()
    try:
        with pytest.raises(ValueError, match="Physical slot 3 overlap"):
            b_sdk.discover_inventory(
                manual_slots={3: build_slot_capability(3, SMUModuleType.E5287A), 4: sdk_5280}
            )
    finally:
        b_sdk.close()

    with pytest.raises(ValueError, match="slot_span=2"):
        SMUSlotCapability(
            slot=4,
            module_type=SMUModuleType.E5280B,
            revision="0",
            max_voltage_v=200.0,
            max_power_w=20.0,
            valid_v_source_ranges=canon_5280.valid_v_source_ranges,
            valid_v_meas_ranges=canon_5280.valid_v_meas_ranges,
            valid_i_source_ranges=canon_5280.valid_i_source_ranges,
            valid_i_meas_ranges=canon_5280.valid_i_meas_ranges,
            slot_span=1,
        )
    for bad_e5280_slot in (1, 5):
        with pytest.raises(ValueError, match="E5280B occupies 2 slots"):
            SMUSlotCapability(
                slot=bad_e5280_slot,
                module_type=SMUModuleType.E5280B,
                revision="0",
                max_voltage_v=200.0,
                max_power_w=20.0,
                valid_v_source_ranges=canon_5280.valid_v_source_ranges,
                valid_v_meas_ranges=canon_5280.valid_v_meas_ranges,
                valid_i_source_ranges=canon_5280.valid_i_source_ranges,
                valid_i_meas_ranges=canon_5280.valid_i_meas_ranges,
            )
    with pytest.raises(ValueError, match="B1510A occupies 2 slots"):
        SMUSlotCapability(
            slot=10,
            module_type=SMUModuleType.B1510A,
            revision="0",
            max_voltage_v=200.0,
            max_power_w=20.0,
            valid_v_source_ranges=canon_5280.valid_v_source_ranges,
            valid_v_meas_ranges=canon_5280.valid_v_meas_ranges,
            valid_i_source_ranges=canon_5280.valid_i_source_ranges,
            valid_i_meas_ranges=canon_5280.valid_i_meas_ranges,
        )

    adj_plan = ExperimentPlan(
        name="adjacent_e5280b_4_and_5",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=1e-3
        ),
        constant_biases=(
            ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=1e-3),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 1e-2, "Return": 1e-2},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    assert PlanCompiler.compile(adj_plan, adj_inv).execution_config.inner_slot == 4

    # B1510A on channel 1 occupies physical slots 1-2, so channel 2 overlaps; slot 10 is invalid.
    with pytest.raises(ValueError, match="B1510A occupies 2 slots"):
        build_slot_capability(10, SMUModuleType.B1510A)
    b_ov_1500, tr_ov_1500 = _no_unt_backend(
        InstrumentFamily.B1500, "B1500A", "MOCK::MANUAL_B1500_OV"
    )
    b_ov_1500.connect()
    try:
        with pytest.raises(ValueError, match="Physical slot 2 overlap"):
            b_ov_1500.discover_inventory(
                manual_slots={
                    1: build_slot_capability(1, SMUModuleType.B1510A),
                    2: build_slot_capability(2, SMUModuleType.B1511B),
                }
            )
        b_adj = b_ov_1500.discover_inventory(
            manual_slots={
                1: build_slot_capability(1, SMUModuleType.B1510A),
                3: build_slot_capability(3, SMUModuleType.B1510A),
                5: build_slot_capability(5, SMUModuleType.B1511B),
            }
        )
        assert sorted(b_adj.slots) == [1, 3, 5]
        assert not any(
            op == "WRITE" and cmd.startswith(("CN", "DV", "WV", "XE"))
            for op, cmd in tr_ov_1500.history
        )
    finally:
        b_ov_1500.close()


def test_active_abort_shuts_down_before_blocked_nonterminal_commit_and_observers_release(
    tmp_path, monkeypatch
):
    from pyvar3.storage.run_store import RunStore

    plan_2curve = ExperimentPlan(
        name="blocked_nonterminal_abort",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=0.01
        ),
        outer_axes=(
            OuterVoltageAxis(role="Return", values_v=(0.1, 0.2), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    orig_commit = RunStore.commit_chunk

    for surface in ("on_progress", "on_chunk", "commit_chunk"):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        backend = E5270BBackend(
            f"MOCK::BLOCKED_SURFACE_{surface}",
            transport_factory=lambda _r, _t, _tr=tr: _tr,
        )
        tok = CancellationToken()
        entered = threading.Event()
        release = threading.Event()
        exc_holder: list[BaseException] = []
        late_observers: list[tuple[str, set[int], str, float]] = []

        def _guarded_commit(self, chunk, _orig=orig_commit):
            if surface == "commit_chunk" and chunk.chunk_id == 0:
                entered.set()
                assert release.wait(timeout=5.0)
            return _orig(self, chunk)

        def _on_chunk(chunk):
            if surface == "on_chunk" and chunk.chunk_id == 0:
                entered.set()
                assert release.wait(timeout=5.0)
            elif surface == "commit_chunk":
                late_observers.append(
                    (
                        "on_chunk",
                        set(emu.enabled_channels),
                        emu.handle_query("LOP?").strip(),
                        emu.forced_voltages.get(5, 0.0),
                    )
                )

        def _on_progress(_cur, _tot, _el):
            if surface == "on_progress":
                entered.set()
                assert release.wait(timeout=5.0)
            else:
                late_observers.append(
                    (
                        "on_progress",
                        set(emu.enabled_channels),
                        emu.handle_query("LOP?").strip(),
                        emu.forced_voltages.get(5, 0.0),
                    )
                )

        def _runner():
            try:
                SweepEngine(backend).run(
                    plan_2curve,
                    tmp_path / f"blocked_{surface}",
                    cancel_token=tok,
                    on_chunk=_on_chunk,
                    on_progress=_on_progress,
                )
            except BaseException as exc:
                exc_holder.append(exc)

        with monkeypatch.context() as mp:
            if surface == "commit_chunk":
                mp.setattr(RunStore, "commit_chunk", _guarded_commit)
            th = threading.Thread(target=_runner, daemon=True)
            th.start()
            try:
                assert entered.wait(timeout=5.0), f"Never entered {surface}; exc={exc_holder}"
                assert emu.enabled_channels == {4, 5}
                assert emu.forced_voltages.get(5) == pytest.approx(0.1)

                tok.request_active_abort(f"Abort while {surface} is blocked")

                # Hardware shutdown MUST complete BEFORE releasing the blocked callback/commit!
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if (
                        emu.enabled_channels == set()
                        and emu.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
                        and emu.forced_voltages.get(5, 0.0) == 0.0
                        and any(
                            op == "WRITE" and cmd.strip().upper() == "CL"
                            for op, cmd in list(tr.history)
                        )
                    ):
                        break
                    time.sleep(0.01)

                assert release.is_set() is False
                assert emu.enabled_channels == set()
                assert emu.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
                assert emu.forced_voltages.get(5, 0.0) == 0.0
                assert any(
                    op == "WRITE" and cmd.strip().upper() == "CL"
                    for op, cmd in list(tr.history)
                )
            finally:
                release.set()
                th.join(timeout=5.0)

        assert len(exc_holder) == 1 and isinstance(exc_holder[0], MeasurementAbortedError)
        assert exc_holder[0].completed_chunks == 1
        assert exc_holder[0].shutdown_report.confirmed_safe is True
        if surface == "on_chunk":
            assert late_observers == [
                ("on_progress", set(), "LOP00,00,00,00,00,00,00,00", 0.0)
            ]
        elif surface == "commit_chunk":
            assert late_observers == [
                ("on_chunk", set(), "LOP00,00,00,00,00,00,00,00", 0.0),
                ("on_progress", set(), "LOP00,00,00,00,00,00,00,00", 0.0),
            ]


def test_active_abort_interrupts_and_shuts_down_before_blocked_on_xe_in_flight_releases(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.02,
    )
    tr = MockVisaTransport(emu)
    backend = E5270BBackend("MOCK::BLOCKED_IN_FLIGHT", transport_factory=lambda _r, _t: tr)
    plan = ExperimentPlan(
        name="blocked_in_flight_abort",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=31, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.1, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    tok = CancellationToken()
    entered = threading.Event()
    release = threading.Event()
    exc_holder: list[BaseException] = []

    def _blocked_hook() -> None:
        entered.set()
        assert release.wait(timeout=5.0)

    def _runner() -> None:
        try:
            SweepEngine(backend).run(
                plan,
                tmp_path / "blocked_in_flight",
                cancel_token=tok,
                on_xe_in_flight=_blocked_hook,
            )
        except BaseException as exc:
            exc_holder.append(exc)

    th = threading.Thread(target=_runner, daemon=True)
    th.start()
    try:
        assert entered.wait(timeout=3.0), f"Never entered on_xe_in_flight; exc={exc_holder}"
        assert emu.executing_xe is True
        assert emu.enabled_channels == {4, 5}
        assert emu.forced_voltages.get(5) == pytest.approx(0.1)

        tok.request_active_abort("Abort while on_xe_in_flight is blocked")

        # Both AB interrupt and verified electrical shutdown MUST complete BEFORE hook releases.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            cmds = [cmd.strip().upper() for op, cmd in list(tr.history) if op == "WRITE"]
            if (
                emu.executing_xe is False
                and emu.enabled_channels == set()
                and emu.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
                and emu.forced_voltages.get(5, 0.0) == 0.0
                and {"AB", "IN", "CL", "CM 0"}.issubset(cmds)
            ):
                break
            time.sleep(0.01)

        cmds = [cmd.strip().upper() for op, cmd in list(tr.history) if op == "WRITE"]
        assert release.is_set() is False
        assert emu.executing_xe is False
        assert emu.enabled_channels == set()
        assert emu.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
        assert emu.forced_voltages.get(5, 0.0) == 0.0
        assert {"AB", "IN", "CL", "CM 0"}.issubset(cmds)
    finally:
        release.set()
        th.join(timeout=5.0)

    assert len(exc_holder) == 1 and isinstance(exc_holder[0], MeasurementAbortedError)
    assert exc_holder[0].sweep_interrupted is True
    assert exc_holder[0].shutdown_report is not None
    assert exc_holder[0].shutdown_report.confirmed_safe is True


def test_sigint_bridge_never_deadlocks_while_token_lock_held_and_handles_two_interrupts(tmp_path):
    child_code = """
import signal
import sys
import threading
import time
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import MeasurementAbortedError
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import CancelMode, CancellationToken, SigintCancellationBridge
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

out_dir = Path(sys.argv[1])

# 1. SIGINT delivered while main thread holds CancellationToken._lock MUST NOT deadlock.
tok1 = CancellationToken()
with SigintCancellationBridge(tok1, stream=sys.stderr):
    sent = threading.Event()

    def _raise_under_lock():
        time.sleep(0.04)
        signal.raise_signal(signal.SIGINT)
        sent.set()

    th1 = threading.Thread(target=_raise_under_lock, daemon=True)
    with tok1._lock:
        th1.start()
        assert sent.wait(timeout=3.0), "signal raise stalled"
        time.sleep(0.04)
    th1.join(timeout=3.0)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and tok1.mode == CancelMode.NONE:
        time.sleep(0.005)
    assert tok1.mode == CancelMode.STOP_AFTER_CURVE, f"Unexpected mode: {tok1.mode}"

# 2. First + second SIGINT while polling an active sweep escalates STOP_AFTER_CURVE -> ACTIVE_ABORT.
plan = ExperimentPlan(
    name="sigint_two_stage",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.5, steps=31, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.1, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.03,
)
tr = MockVisaTransport(emu)
backend = E5270BBackend("MOCK::SIGINT_SUB", transport_factory=lambda _r, _t: tr)
tok2 = CancellationToken()
in_flight = threading.Event()
th2 = None

def _send_two_sigints():
    assert in_flight.wait(timeout=3.0)
    signal.raise_signal(signal.SIGINT)
    dl = time.monotonic() + 2.0
    while time.monotonic() < dl and tok2.mode != CancelMode.STOP_AFTER_CURVE:
        time.sleep(0.005)
    assert tok2.mode == CancelMode.STOP_AFTER_CURVE
    signal.raise_signal(signal.SIGINT)

with SigintCancellationBridge(tok2, stream=sys.stderr):
    th2 = threading.Thread(target=_send_two_sigints, daemon=True)
    th2.start()
    try:
        SweepEngine(backend).run(
            plan,
            out_dir,
            cancel_token=tok2,
            on_xe_in_flight=in_flight.set,
        )
        raise AssertionError("Expected MeasurementAbortedError")
    except MeasurementAbortedError as exc:
        assert exc.mode == CancelMode.ACTIVE_ABORT.value
        assert exc.shutdown_report is not None and exc.shutdown_report.confirmed_safe is True
        assert emu.enabled_channels == set()
    finally:
        th2.join(timeout=3.0)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(tmp_path / "sigint_sub")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert "stopping gracefully after current curve" in proc.stderr
    assert "triggering immediate active abort!" in proc.stderr


def test_library_keyboard_interrupt_shuts_down_before_joining_blocked_worker(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr = MockVisaTransport(emu)
    backend = E5270BBackend("MOCK::LIB_KBD_INT", transport_factory=lambda _r, _t: tr)
    plan_2curve = ExperimentPlan(
        name="kbd_int_nonterminal_worker",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=0.01
        ),
        outer_axes=(
            OuterVoltageAxis(role="Return", values_v=(0.1, 0.2), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    tok = CancellationToken()
    cb_entered = threading.Event()
    cb_release = threading.Event()
    shutdown_checked = threading.Event()
    caught_exc: list[BaseException] = []

    def _blocking_progress(_cur: int, _tot: int, _el: float) -> None:
        cb_entered.set()
        assert cb_release.wait(timeout=5.0)

    def _interrupt_and_verify_main() -> None:
        assert cb_entered.wait(timeout=5.0)
        assert emu.enabled_channels == {4, 5}
        assert emu.forced_voltages.get(5) == pytest.approx(0.1)
        _thread.interrupt_main()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            cmds = [cmd.strip().upper() for op, cmd in list(tr.history) if op == "WRITE"]
            if (
                emu.enabled_channels == set()
                and emu.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
                and emu.forced_voltages.get(5, 0.0) == 0.0
                and "CL" in cmds
            ):
                break
            time.sleep(0.01)

        assert cb_release.is_set() is False
        assert emu.enabled_channels == set()
        assert emu.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
        assert emu.forced_voltages.get(5, 0.0) == 0.0
        shutdown_checked.set()
        cb_release.set()

    helper = threading.Thread(target=_interrupt_and_verify_main, daemon=True)
    helper.start()
    try:
        SweepEngine(backend).run(
            plan_2curve,
            tmp_path / "lib_kbd_int",
            cancel_token=tok,
            on_progress=_blocking_progress,
        )
    except KeyboardInterrupt as exc:
        caught_exc.append(exc)
    finally:
        cb_release.set()
        helper.join(timeout=5.0)

    assert shutdown_checked.is_set()
    assert len(caught_exc) == 1
    assert emu.enabled_channels == set()


def test_blocked_public_token_listener_cannot_starve_internal_abort_shutdown(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr = MockVisaTransport(emu)
    backend = E5270BBackend(
        "MOCK::BLOCKED_LISTENER",
        safety_latch=SafetyLatch("MOCK::BLOCKED_LISTENER", state_dir=tmp_path / "latch"),
        transport_factory=lambda _r, _t: tr,
    )
    plan_2curve = ExperimentPlan(
        name="blocked_public_listener",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=0.01
        ),
        outer_axes=(
            OuterVoltageAxis(role="Return", values_v=(0.1, 0.2), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    tok = CancellationToken()
    listener_entered = threading.Event()
    listener_release = threading.Event()
    tok.add_listener(lambda: (listener_entered.set(), listener_release.wait(timeout=20.0)))

    cb_entered = threading.Event()
    cb_release = threading.Event()
    exc_holder: list[BaseException] = []

    def _runner() -> None:
        try:
            SweepEngine(backend).run(
                plan_2curve,
                tmp_path / "blocked_listener",
                cancel_token=tok,
                on_progress=lambda *_a: (cb_entered.set(), cb_release.wait(timeout=20.0)),
            )
        except BaseException as exc:
            exc_holder.append(exc)

    th_run = threading.Thread(target=_runner, daemon=True)
    th_abort = threading.Thread(
        target=lambda: tok.request_active_abort("Abort despite blocked user listener"),
        daemon=True,
    )
    th_abort_started = False
    th_run.start()
    try:
        assert cb_entered.wait(timeout=20.0), f"on_progress not entered; exc_holder={exc_holder!r}"
        assert emu.enabled_channels == {4, 5}
        assert emu.forced_voltages.get(5) == pytest.approx(0.1)

        th_abort_started = True
        th_abort.start()
        assert listener_entered.wait(timeout=10.0)

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            cmds = [cmd.strip().upper() for op, cmd in list(tr.history) if op == "WRITE"]
            if (
                emu.enabled_channels == set()
                and emu.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
                and emu.forced_voltages.get(5, 0.0) == 0.0
                and "CL" in cmds
            ):
                break
            time.sleep(0.01)

        # Shutdown completes WHILE BOTH the public listener and on_progress remain held!
        assert listener_release.is_set() is False
        assert cb_release.is_set() is False
        assert emu.enabled_channels == set()
        assert emu.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
        assert emu.forced_voltages.get(5, 0.0) == 0.0
    finally:
        cb_release.set()
        listener_release.set()
        if th_abort_started:
            th_abort.join(timeout=5.0)
        th_run.join(timeout=5.0)

    assert len(exc_holder) == 1 and isinstance(exc_holder[0], MeasurementAbortedError)
    assert exc_holder[0].shutdown_report is not None
    assert exc_holder[0].shutdown_report.confirmed_safe is True


def test_callback_dispatch_thread_consistency_and_sqlite_callback_queue(tmp_path):
    ctx_var: contextvars.ContextVar[str] = contextvars.ContextVar("cb_ctx", default="unset")
    plan_2curve = _resistor_plan(outer=True)  # 3 curves: 2 non-final + 1 final

    # 1. SweepEngine.run() keeps callback thread identity & contextvars identical across all curves,
    #    both with and without cancel_token.
    for use_token in (False, True):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        backend = E5270BBackend(
            f"MOCK::CB_AFFINITY_{use_token}",
            transport_factory=lambda _r, _t, _e=emu: MockVisaTransport(_e),
        )
        records: list[tuple[str, int, int, str]] = []
        caller_tid = threading.get_ident()
        reset_tok = ctx_var.set(f"run-{use_token}")
        try:
            res = SweepEngine(backend).run(
                plan_2curve,
                tmp_path / f"affinity_{use_token}",
                cancel_token=CancellationToken() if use_token else None,
                on_chunk=lambda c: records.append(
                    ("on_chunk", c.chunk_id, threading.get_ident(), ctx_var.get())
                ),
                on_progress=lambda cur, _tot, _el: records.append(
                    ("on_progress", cur, threading.get_ident(), ctx_var.get())
                ),
            )
        finally:
            ctx_var.reset(reset_tok)

        assert res.final_state == "COMPLETED"
        assert len(records) == 6
        tids = {tid for _, _, tid, _ in records}
        assert len(tids) == 1
        assert caller_tid not in tids
        assert all(ctx_val == f"run-{use_token}" for _, _, _, ctx_val in records)

    # 2. Thread-affine SQLite connection via SweepCallbackQueue.run_on_worker() succeeds on ALL
    #    chunks with and without cancel_token, and still aborts hardware when callback stalls.
    for use_token in (False, True):
        conn = sqlite3.connect(":memory:")  # check_same_thread=True on calling thread
        try:
            conn.execute("CREATE TABLE chunks (cid INTEGER, nrows INTEGER, tid INTEGER)")
            emu_q = FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
            backend_q = E5270BBackend(
                f"MOCK::SQLITE_QUEUE_{use_token}",
                transport_factory=lambda _r, _t, _e=emu_q: MockVisaTransport(_e),
            )
            q_caller_tid = threading.get_ident()
            cb_q = SweepCallbackQueue()
            res_q = cb_q.run_on_worker(
                SweepEngine(backend_q),
                plan_2curve,
                tmp_path / f"sqlite_q_{use_token}",
                cancel_token=CancellationToken() if use_token else None,
                on_chunk=lambda ch: conn.execute(
                    "INSERT INTO chunks VALUES (?, ?, ?)",
                    (ch.chunk_id, len(ch.dataframe), threading.get_ident()),
                ),
            )
            assert res_q.final_state == "COMPLETED"
            assert res_q.observer_errors == ()
            rows = conn.execute("SELECT cid, nrows, tid FROM chunks ORDER BY cid").fetchall()
            assert rows == [
                (0, 21, q_caller_tid),
                (1, 21, q_caller_tid),
                (2, 21, q_caller_tid),
            ]
        finally:
            conn.close()

    # Blocked calling-thread SQLite callback under SweepCallbackQueue still shuts down hardware
    # immediately when ACTIVE_ABORT arrives from another thread.
    emu_blk = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_blk = MockVisaTransport(emu_blk)
    backend_blk = E5270BBackend(
        "MOCK::SQLITE_QUEUE_ABORT", transport_factory=lambda _r, _t: tr_blk
    )
    tok_blk = CancellationToken()
    conn_blk = sqlite3.connect(":memory:")
    conn_blk.execute("CREATE TABLE chunks (cid INTEGER)")
    sql_release = threading.Event()
    cb_q_blk = SweepCallbackQueue()

    def _trigger_abort_once_in_cb() -> None:
        tok_blk.request_active_abort("Abort while caller SQLite callback blocks")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if (
                emu_blk.enabled_channels == set()
                and emu_blk.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
            ):
                break
            time.sleep(0.01)
        assert emu_blk.enabled_channels == set()
        assert emu_blk.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
        sql_release.set()

    def _blocking_sql_on_chunk(ch) -> None:
        conn_blk.execute("INSERT INTO chunks VALUES (?)", (ch.chunk_id,))
        if ch.chunk_id == 0:
            th_a = threading.Thread(target=_trigger_abort_once_in_cb, daemon=True)
            th_a.start()
            assert sql_release.wait(timeout=3.0)
            th_a.join(timeout=3.0)

    try:
        with pytest.raises(MeasurementAbortedError) as exc_blk:
            cb_q_blk.run_on_worker(
                SweepEngine(backend_blk),
                plan_2curve,
                tmp_path / "sqlite_q_abort",
                cancel_token=tok_blk,
                on_chunk=_blocking_sql_on_chunk,
            )
        assert exc_blk.value.shutdown_report is not None
        assert exc_blk.value.shutdown_report.confirmed_safe is True
        abort_rows = conn_blk.execute("SELECT cid FROM chunks ORDER BY cid").fetchall()
        assert (0,) in abort_rows
        assert all(row[0] in (0, 1, 2) for row in abort_rows)
    finally:
        conn_blk.close()


def test_sigint_bridge_aborts_and_shuts_down_while_stderr_or_public_listener_blocked(tmp_path):
    child_code = """
import signal
import sys
import threading
import time
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import MeasurementAbortedError
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import CancelMode, CancellationToken, SigintCancellationBridge
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

out_root = Path(sys.argv[1])

def _make_plan(name: str) -> ExperimentPlan:
    return ExperimentPlan(
        name=name,
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=41, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.1, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

# (a) First diagnostic write blocks on stderr: two SIGINTs must still escalate to ACTIVE_ABORT
#     and disconnect hardware BEFORE releasing stderr.
write_started = threading.Event()
release_write = threading.Event()
write_count = {"n": 0}

class _BlockingStream:
    def write(self, text: str) -> int:
        write_count["n"] += 1
        if write_count["n"] == 1:
            write_started.set()
            release_write.wait(timeout=10.0)
        return len(text)

    def flush(self) -> None:
        pass

emu_a = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.05,
)
tr_a = MockVisaTransport(emu_a)
backend_a = E5270BBackend("MOCK::SIGINT_STDERR_BLK", transport_factory=lambda _r, _t: tr_a)
tok_a = CancellationToken()
in_flight_a = threading.Event()
verified_before_release_a = {"ok": False}

def _drive_sigint_stderr_blocked() -> None:
    try:
        assert in_flight_a.wait(timeout=5.0)
        signal.raise_signal(signal.SIGINT)
        assert write_started.wait(timeout=5.0)
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl and tok_a.mode != CancelMode.STOP_AFTER_CURVE:
            time.sleep(0.005)
        assert tok_a.mode == CancelMode.STOP_AFTER_CURVE
        signal.raise_signal(signal.SIGINT)
        dl2 = time.monotonic() + 3.0
        while time.monotonic() < dl2:
            if (
                tok_a.mode == CancelMode.ACTIVE_ABORT
                and not emu_a.executing_xe
                and emu_a.enabled_channels == set()
                and emu_a.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
            ):
                break
            time.sleep(0.01)
        assert tok_a.mode == CancelMode.ACTIVE_ABORT
        assert not emu_a.executing_xe
        assert emu_a.enabled_channels == set()
        assert emu_a.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
        verified_before_release_a["ok"] = True
    finally:
        release_write.set()

th_a = threading.Thread(target=_drive_sigint_stderr_blocked, daemon=True)
try:
    with SigintCancellationBridge(tok_a, stream=_BlockingStream()):
        th_a.start()
        try:
            SweepEngine(backend_a).run(
                _make_plan("sigint_stderr_blk"),
                out_root / "a",
                cancel_token=tok_a,
                on_xe_in_flight=in_flight_a.set,
            )
            raise AssertionError("Expected MeasurementAbortedError")
        except MeasurementAbortedError as exc_a:
            assert exc_a.mode == CancelMode.ACTIVE_ABORT.value
            assert exc_a.shutdown_report is not None and exc_a.shutdown_report.confirmed_safe
finally:
    release_write.set()
    th_a.join(timeout=5.0)
assert verified_before_release_a["ok"] is True

# (b) Responsive stderr, but public CancellationToken listener blocks on first STOP_AFTER_CURVE:
#     second SIGINT must still reach ACTIVE_ABORT and disconnect hardware BEFORE listener unblocks.
listener_started = threading.Event()
release_listener = threading.Event()
tok_b = CancellationToken()

def _slow_listener() -> None:
    if tok_b.mode == CancelMode.STOP_AFTER_CURVE:
        listener_started.set()
        release_listener.wait(timeout=10.0)

unsub_b = tok_b.add_listener(_slow_listener)
emu_b = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.05,
)
tr_b = MockVisaTransport(emu_b)
backend_b = E5270BBackend("MOCK::SIGINT_LISTENER_BLK", transport_factory=lambda _r, _t: tr_b)
in_flight_b = threading.Event()
verified_before_release_b = {"ok": False}

def _drive_sigint_listener_blocked() -> None:
    try:
        assert in_flight_b.wait(timeout=5.0)
        signal.raise_signal(signal.SIGINT)
        assert listener_started.wait(timeout=5.0)
        assert tok_b.mode == CancelMode.STOP_AFTER_CURVE
        signal.raise_signal(signal.SIGINT)
        dl = time.monotonic() + 3.0
        while time.monotonic() < dl:
            if (
                tok_b.mode == CancelMode.ACTIVE_ABORT
                and not emu_b.executing_xe
                and emu_b.enabled_channels == set()
                and emu_b.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
            ):
                break
            time.sleep(0.01)
        assert tok_b.mode == CancelMode.ACTIVE_ABORT
        assert not emu_b.executing_xe
        assert emu_b.enabled_channels == set()
        assert emu_b.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
        verified_before_release_b["ok"] = True
    finally:
        release_listener.set()

th_b = threading.Thread(target=_drive_sigint_listener_blocked, daemon=True)
try:
    with SigintCancellationBridge(tok_b, stream=sys.stderr):
        th_b.start()
        try:
            SweepEngine(backend_b).run(
                _make_plan("sigint_listener_blk"),
                out_root / "b",
                cancel_token=tok_b,
                on_xe_in_flight=in_flight_b.set,
            )
            raise AssertionError("Expected MeasurementAbortedError")
        except MeasurementAbortedError as exc_b:
            assert exc_b.mode == CancelMode.ACTIVE_ABORT.value
            assert exc_b.shutdown_report is not None and exc_b.shutdown_report.confirmed_safe
finally:
    release_listener.set()
    unsub_b()
    th_b.join(timeout=5.0)
assert verified_before_release_b["ok"] is True
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(tmp_path / "sigint_blocked")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


def test_sigint_during_exceptional_shutdown_still_disconnects_and_preserves_protocol_error(
    tmp_path,
):
    child_code = r"""
import json
import signal
import sys
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import ProtocolError
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyState
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

out_root = Path(sys.argv[1])
plan = ExperimentPlan(
    name="sigint_during_error_sd",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.5, steps=5, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.1, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

# Case 1: Real default SIGINT fires right before first shutdown IN write.
assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
emu1 = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
tr1 = MockVisaTransport(emu1)
orig_query1 = tr1.query
orig_write1 = tr1.write
saw_bad_nub1 = {"v": False}
sent_sigint1 = {"v": False}

def _bad_nub_query1(cmd: str) -> str:
    if cmd.strip().upper() == "NUB?" and not saw_bad_nub1["v"]:
        saw_bad_nub1["v"] = True
        return "BAD_NUB\r\n"
    return orig_query1(cmd)

def _sigint_before_in1(cmd: str) -> None:
    if cmd.strip().upper() == "IN" and saw_bad_nub1["v"] and not sent_sigint1["v"]:
        sent_sigint1["v"] = True
        signal.raise_signal(signal.SIGINT)
    orig_write1(cmd)

tr1.query = _bad_nub_query1  # type: ignore[method-assign]
tr1.write = _sigint_before_in1  # type: ignore[method-assign]
b1 = E5270BBackend("MOCK::ERR_SD_REAL_SIGINT", transport_factory=lambda _r, _t: tr1)
try:
    SweepEngine(b1).run(plan, out_root / "case1")
    raise AssertionError("Expected ProtocolError")
except ProtocolError as exc1:
    notes1 = " ".join(str(n) for n in getattr(exc1, "__notes__", ()))
    assert "SIGINT" in notes1 or "KeyboardInterrupt" in notes1

assert sent_sigint1["v"] is True
assert emu1.enabled_channels == set()
assert emu1.forced_voltages == {}
assert b1.safety_latch.snapshot().state == SafetyState.SAFE
assert b1.session.is_open is False
writes1 = [cmd for op, cmd in tr1.history if op == "WRITE"]
assert "IN" in writes1 and "CL" in writes1 and "CM 0" in writes1
run_dirs1 = list((out_root / "case1").iterdir())
assert len(run_dirs1) == 1
st1 = json.loads((run_dirs1[0] / "status.json").read_text(encoding="utf-8"))
assert st1["state"] == "FAILED"
assert st1["shutdown_report"]["confirmed_safe"] is True

# Case 2: Synthetic KeyboardInterrupt raised on first shutdown IN write also recovers cleanly.
emu2 = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
tr2 = MockVisaTransport(emu2)
orig_query2 = tr2.query
orig_write2 = tr2.write
saw_bad_nub2 = {"v": False}
raised_ki2 = {"v": False}

def _bad_nub_query2(cmd: str) -> str:
    if cmd.strip().upper() == "NUB?" and not saw_bad_nub2["v"]:
        saw_bad_nub2["v"] = True
        return "BAD_NUB\r\n"
    return orig_query2(cmd)

def _ki_before_in2(cmd: str) -> None:
    if cmd.strip().upper() == "IN" and saw_bad_nub2["v"] and not raised_ki2["v"]:
        raised_ki2["v"] = True
        raise KeyboardInterrupt("synthetic KI before IN")
    orig_write2(cmd)

tr2.query = _bad_nub_query2  # type: ignore[method-assign]
tr2.write = _ki_before_in2  # type: ignore[method-assign]
b2 = E5270BBackend("MOCK::ERR_SD_SYNTH_KI", transport_factory=lambda _r, _t: tr2)
try:
    SweepEngine(b2).run(plan, out_root / "case2")
    raise AssertionError("Expected ProtocolError")
except ProtocolError as exc2:
    notes2 = " ".join(str(n) for n in getattr(exc2, "__notes__", ()))
    assert "KeyboardInterrupt" in notes2

assert raised_ki2["v"] is True
assert emu2.enabled_channels == set()
assert emu2.forced_voltages == {}
assert b2.safety_latch.snapshot().state == SafetyState.SAFE
assert b2.session.is_open is False
writes2 = [cmd for op, cmd in tr2.history if op == "WRITE"]
assert "IN" in writes2 and "CL" in writes2 and "CM 0" in writes2
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(tmp_path / "sigint_err_sd")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


def test_blocked_logging_handler_cannot_stall_shutdown_or_retry(tmp_path):
    child_code = r"""
import logging
import signal
import sys
import threading
import time
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import ShutdownError
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyState
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import FaultInjectionConfig, MockVisaTransport
from pyvar3.storage.run_store import RunStore

out_root = Path(sys.argv[1])
pyvar_log = logging.getLogger("pyvar3")

# (a) Blocked logging handler + blocked non-final on_progress during default Ctrl-C:
#     electrical shutdown MUST complete BEFORE releasing either logger or progress callback.
log_started = threading.Event()
release_log = threading.Event()
progress_started = threading.Event()
release_progress = threading.Event()

class _BlockingHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        log_started.set()
        release_log.wait(timeout=10.0)

handler_a = _BlockingHandler()
pyvar_log.addHandler(handler_a)
plan_a = ExperimentPlan(
    name="log_blk_abort",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=5, current_compliance_a=0.01
    ),
    outer_axes=(OuterVoltageAxis(role="Return", values_v=(0.1, 0.2), current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
emu_a = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
tr_a = MockVisaTransport(emu_a)
backend_a = E5270BBackend("MOCK::LOG_BLK_KI", transport_factory=lambda _r, _t: tr_a)
verified_a = {"ok": False}

def _on_prog_a(cur: int, tot: int, el: float) -> None:
    del tot, el
    if cur == 1:
        progress_started.set()
        release_progress.wait(timeout=10.0)

def _trigger_ki_and_verify_a() -> None:
    try:
        assert progress_started.wait(timeout=5.0)
        signal.raise_signal(signal.SIGINT)
        dl = time.monotonic() + 3.0
        while time.monotonic() < dl:
            if (
                emu_a.enabled_channels == set()
                and emu_a.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
            ):
                break
            time.sleep(0.01)
        assert emu_a.enabled_channels == set()
        assert emu_a.handle_query("LOP?").strip() == "LOP00,00,00,00,00,00,00,00"
        assert not log_started.is_set(), "Logger blocked/fired BEFORE electrical disconnect"
        verified_a["ok"] = True
    finally:
        release_progress.set()
        release_log.set()

th_a = threading.Thread(target=_trigger_ki_and_verify_a, daemon=True)
th_a.start()
try:
    try:
        SweepEngine(backend_a).run(plan_a, out_root / "a", on_progress=_on_prog_a)
        raise AssertionError("Expected KeyboardInterrupt")
    except KeyboardInterrupt:
        pass
finally:
    release_progress.set()
    release_log.set()
    th_a.join(timeout=5.0)
    pyvar_log.removeHandler(handler_a)
assert verified_a["ok"] is True
assert emu_a.enabled_channels == set()
assert backend_a.safety_latch.snapshot().state == SafetyState.SAFE

# (b) Failing shutdown attempt 1 triggering retry attempt 2 while logging handler blocks:
#     attempt 2 must still execute IN/CL/CM 0 and disconnect BEFORE releasing logger.
log_started_b = threading.Event()
release_log_b = threading.Event()

class _BlockingHandlerB(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        log_started_b.set()
        release_log_b.wait(timeout=10.0)

handler_b = _BlockingHandlerB()
pyvar_log.addHandler(handler_b)
plan_b = ExperimentPlan(
    name="log_blk_retry",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=5, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.1, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
emu_b = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
tr_b = MockVisaTransport(emu_b)
orig_query_b = tr_b.query
lop_calls = {"n": 0}

def _fail_first_lop(cmd: str) -> str:
    if cmd.strip().upper() == "LOP?":
        lop_calls["n"] += 1
        if lop_calls["n"] == 1:
            return "LOP00,00,00,01,00,00,00,00\r\n"
    return orig_query_b(cmd)

tr_b.query = _fail_first_lop  # type: ignore[method-assign]
orig_close_b = tr_b.close
def _release_log_on_close_b() -> None:
    try:
        orig_close_b()
    finally:
        assert emu_b.enabled_channels == set()
        assert lop_calls["n"] == 2
        assert not log_started_b.is_set(), "Logger fired BEFORE shutdown retry + VISA close"
        release_log_b.set()

tr_b.close = _release_log_on_close_b  # type: ignore[method-assign]
backend_b = E5270BBackend("MOCK::LOG_BLK_RETRY", transport_factory=lambda _r, _t: tr_b)
try:
    res_b = SweepEngine(backend_b).run(plan_b, out_root / "b")
    assert res_b.final_state == "COMPLETED"
    assert res_b.shutdown_report.confirmed_safe is True
    assert len(res_b.shutdown_report.failed_attempts) == 1
    assert lop_calls["n"] == 2
    assert emu_b.enabled_channels == set()
    assert log_started_b.is_set(), "Deferred retry log should flush after shutdown & VISA close"
finally:
    release_log_b.set()
    pyvar_log.removeHandler(handler_b)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(tmp_path / "log_blk")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


def test_callback_queue_system_exit_aborts_worker_and_reuse_after_ctrl_c_isolated(tmp_path):
    plan = ExperimentPlan(
        name="cbq_safety",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=11, current_compliance_a=0.01
        ),
        outer_axes=(
            OuterVoltageAxis(role="Return", values_v=(0.1, 0.2), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # (a) SystemExit raised from run_on_worker callback MUST abort VISA worker and disconnect
    #     before returning to the caller.
    emu_se = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.04,
    )
    tr_se = MockVisaTransport(emu_se)
    backend_se = E5270BBackend("MOCK::CBQ_SYSEXIT", transport_factory=lambda _r, _t: tr_se)
    tok_se = CancellationToken()
    cbq_se = SweepCallbackQueue()

    def _raise_system_exit() -> None:
        raise SystemExit(7)

    with pytest.raises(SystemExit) as se_exc:
        cbq_se.run_on_worker(
            SweepEngine(backend_se),
            plan,
            tmp_path / "sys_exit",
            cancel_token=tok_se,
            on_xe_in_flight=_raise_system_exit,
        )
    assert se_exc.value.code == 7
    assert tok_se.mode == CancelMode.ACTIVE_ABORT
    assert emu_se.enabled_channels == set()
    assert emu_se.forced_voltages == {}
    assert backend_se.session.is_open is False
    assert backend_se.safety_latch.snapshot().state == SafetyState.SAFE
    writes_se = [cmd for op, cmd in tr_se.history if op == "WRITE"]
    assert "IN" in writes_se and "CL" in writes_se and "CM 0" in writes_se
    assert not any(
        t.name == "pyvar3-visa-worker" and t.is_alive() for t in threading.enumerate()
    )

    # (b) Concurrent reuse of the same SweepCallbackQueue raises RuntimeError.
    emu_conc = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_conc = E5270BBackend(
        "MOCK::CBQ_CONC", transport_factory=lambda _r, _t: MockVisaTransport(emu_conc)
    )
    cbq_shared = SweepCallbackQueue()
    conc_err: list[BaseException] = []

    def _try_concurrent(_ch) -> None:
        if not conc_err:
            th_c = threading.Thread(
                target=lambda: _capture_conc_err(),
                daemon=True,
            )
            th_c.start()
            th_c.join(timeout=2.0)

    def _capture_conc_err() -> None:
        try:
            cbq_shared.run_on_worker(SweepEngine(backend_conc), plan, tmp_path / "conc_sub")
        except BaseException as exc:
            conc_err.append(exc)

    # First run aborts via Ctrl-C (KeyboardInterrupt) inside on_chunk while reusing same queue.
    emu_ki1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_ki1 = E5270BBackend(
        "MOCK::CBQ_REUSE_1", transport_factory=lambda _r, _t: MockVisaTransport(emu_ki1)
    )
    with pytest.raises(KeyboardInterrupt):
        cbq_shared.run_on_worker(
            SweepEngine(backend_ki1),
            plan,
            tmp_path / "reuse_1",
            on_chunk=lambda ch: (
                _try_concurrent(ch),
                (_ for _ in ()).throw(KeyboardInterrupt()),
            ),
        )
    assert len(conc_err) == 1 and isinstance(conc_err[0], RuntimeError)
    assert emu_ki1.enabled_channels == set()
    assert backend_ki1.safety_latch.snapshot().state == SafetyState.SAFE

    # (c) Immediately reusing cbq_shared for a clean run must return the SECOND run's result,
    #     NOT a stale _done abort from run 1.
    emu_ok2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_ok2 = E5270BBackend(
        "MOCK::CBQ_REUSE_2", transport_factory=lambda _r, _t: MockVisaTransport(emu_ok2)
    )
    res2 = cbq_shared.run_on_worker(
        SweepEngine(backend_ok2),
        plan,
        tmp_path / "reuse_2",
        on_chunk=lambda _ch: None,
    )
    assert res2.final_state == "COMPLETED"
    assert res2.completed_chunks == 2
    assert res2.run_dir.parent == tmp_path / "reuse_2"
    assert emu_ok2.enabled_channels == set()


def test_callback_queue_sigint_during_start_and_abort_transition_and_normal_completion_token(
    tmp_path,
):
    # (a) Subprocess: real default SIGINT delivered inside delayed Thread.start() after worker
    #     sends XE MUST still abort/join VISA worker and disconnect outputs before unwinding;
    # (b) Subprocess: SystemExit in on_xe_in_flight + real default SIGINT delivered at
    #     _transition_active_abort MUST also abort/join VISA worker and disconnect outputs.
    child_code = r"""
import queue
import signal
import sys
import threading
import time
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import CancellationToken, CancelMode, SafetyState
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

out_root = Path(sys.argv[1])
plan = ExperimentPlan(
    name="cbq_sigint_edge",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=11, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

# (a) Delay Thread.start() until worker emits XE, then raise real default SIGINT before returning.
emu_a = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.04,
)
tr_a = MockVisaTransport(emu_a)
orig_write_a = tr_a.write
xe_sent_a = threading.Event()

def _watch_xe_a(cmd: str) -> None:
    orig_write_a(cmd)
    if cmd.strip().upper() == "XE":
        xe_sent_a.set()

tr_a.write = _watch_xe_a  # type: ignore[method-assign]
backend_a = E5270BBackend("MOCK::CBQ_START_KI", transport_factory=lambda _r, _t: tr_a)
tok_a = CancellationToken()
cbq_a = SweepCallbackQueue()

orig_thread_start = threading.Thread.start

def _delayed_start_with_sigint(self: threading.Thread) -> None:
    orig_thread_start(self)
    if self.name == "pyvar3-visa-worker":
        assert xe_sent_a.wait(timeout=5.0), "Worker never sent XE"
        signal.raise_signal(signal.SIGINT)

threading.Thread.start = _delayed_start_with_sigint  # type: ignore[method-assign]
try:
    try:
        cbq_a.run_on_worker(
            SweepEngine(backend_a),
            plan,
            out_root / "start_ki",
            cancel_token=tok_a,
        )
        raise AssertionError("Expected KeyboardInterrupt from delayed worker.start() SIGINT")
    except KeyboardInterrupt:
        pass
finally:
    threading.Thread.start = orig_thread_start  # type: ignore[method-assign]

assert not any(
    t.name == "pyvar3-visa-worker" and t.is_alive() for t in threading.enumerate()
), "VISA worker thread still alive after coordinator return"
assert tok_a.mode == CancelMode.ACTIVE_ABORT
assert emu_a.enabled_channels == set()
assert emu_a.forced_voltages == {}
assert backend_a.session.is_open is False
assert backend_a.safety_latch.snapshot().state == SafetyState.SAFE
writes_a = [cmd for op, cmd in tr_a.history if op == "WRITE"]
assert "AB" in writes_a and "IN" in writes_a and "CL" in writes_a and "CM 0" in writes_a

# (b) SystemExit inside on_xe_in_flight + real default SIGINT just before abort transition.
emu_b = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.04,
)
tr_b = MockVisaTransport(emu_b)
backend_b = E5270BBackend("MOCK::CBQ_TRANS_KI", transport_factory=lambda _r, _t: tr_b)
tok_b = CancellationToken()
cbq_b = SweepCallbackQueue()
orig_trans_b = tok_b._transition_active_abort
sigint_fired_b = {"done": False}

def _trans_with_sigint(reason: str = "Operator requested active abort"):
    if not sigint_fired_b["done"]:
        sigint_fired_b["done"] = True
        signal.raise_signal(signal.SIGINT)
    return orig_trans_b(reason)

tok_b._transition_active_abort = _trans_with_sigint  # type: ignore[method-assign]

def _raise_exit_b() -> None:
    raise SystemExit(9)

caught_b: BaseException | None = None
try:
    cbq_b.run_on_worker(
        SweepEngine(backend_b),
        plan,
        out_root / "trans_ki",
        cancel_token=tok_b,
        on_xe_in_flight=_raise_exit_b,
    )
    raise AssertionError("Expected SystemExit from on_xe_in_flight")
except BaseException as exc:
    caught_b = exc

assert isinstance(caught_b, SystemExit) and caught_b.code == 9
notes_b = getattr(caught_b, "__notes__", ()) or ()
assert any("SIGINT" in str(n) for n in notes_b)
assert not any(
    t.name == "pyvar3-visa-worker" and t.is_alive() for t in threading.enumerate()
)
assert tok_b.mode == CancelMode.ACTIVE_ABORT
assert emu_b.enabled_channels == set()
assert emu_b.forced_voltages == {}
assert backend_b.session.is_open is False
assert backend_b.safety_latch.snapshot().state == SafetyState.SAFE
writes_b = [cmd for op, cmd in tr_b.history if op == "WRITE"]
assert "IN" in writes_b and "CL" in writes_b and "CM 0" in writes_b
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(tmp_path / "cbq_sub")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"

    plan = ExperimentPlan(
        name="cbq_norm_and_start_err",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=5, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # (c) Delayed worker exit after publishing _done MUST NOT mutate token or fire abort listener.
    emu_c = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_c = E5270BBackend(
        "MOCK::CBQ_DONE_DELAY", transport_factory=lambda _r, _t: MockVisaTransport(emu_c)
    )
    tok_c = CancellationToken()
    listener_calls: list[str] = []
    tok_c.add_listener(lambda: listener_calls.append("aborted"))
    cbq_c = SweepCallbackQueue()

    orig_q_put = queue.Queue.put

    def _delay_after_done_put(self, item, block=True, timeout=None):  # type: ignore[no-untyped-def]
        orig_q_put(self, item, block=block, timeout=timeout)
        if (
            isinstance(item, tuple)
            and len(item) == 2
            and item[0] == "_done"
            and threading.current_thread().name == "pyvar3-visa-worker"
        ):
            time.sleep(0.2)

    queue.Queue.put = _delay_after_done_put  # type: ignore[method-assign]
    try:
        res_c = cbq_c.run_on_worker(
            SweepEngine(backend_c),
            plan,
            tmp_path / "done_delay",
            cancel_token=tok_c,
            on_chunk=lambda _ch: None,
        )
    finally:
        queue.Queue.put = orig_q_put  # type: ignore[method-assign]

    assert res_c.final_state == "COMPLETED"
    assert res_c.completed_chunks == 1
    assert tok_c.mode == CancelMode.NONE
    assert listener_calls == []
    assert emu_c.enabled_channels == set()
    assert backend_c.session.is_open is False
    assert not any(
        t.name == "pyvar3-visa-worker" and t.is_alive() for t in threading.enumerate()
    )

    # (d) Failure inside worker.start() propagates original error without joining unstarted thread.
    emu_d = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_d = E5270BBackend(
        "MOCK::CBQ_START_FAIL", transport_factory=lambda _r, _t: MockVisaTransport(emu_d)
    )
    tok_d = CancellationToken()
    cbq_d = SweepCallbackQueue()
    orig_start_d = threading.Thread.start

    def _fail_worker_start(self: threading.Thread) -> None:
        if self.name == "pyvar3-visa-worker":
            raise RuntimeError("cannot start worker")
        orig_start_d(self)

    threading.Thread.start = _fail_worker_start  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="cannot start worker"):
            cbq_d.run_on_worker(
                SweepEngine(backend_d),
                plan,
                tmp_path / "start_fail",
                cancel_token=tok_d,
            )
    finally:
        threading.Thread.start = orig_start_d  # type: ignore[method-assign]

    assert tok_d.mode == CancelMode.NONE
    assert backend_d.session.is_open is False
    res_d_ok = cbq_d.run_on_worker(SweepEngine(backend_d), plan, tmp_path / "start_ok")
    assert res_d_ok.final_state == "COMPLETED"


def test_direct_in_flight_hook_control_exits_and_start_failure_finalize_cleanly(tmp_path):
    plan = ExperimentPlan(
        name="direct_hook_safety",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=11, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # (a) Direct SweepEngine.run(on_xe_in_flight=...) raising KeyboardInterrupt & SystemExit
    for tag, exc_factory in (
        ("ki", lambda: KeyboardInterrupt("hook ki")),
        ("sysexit", lambda: SystemExit(3)),
    ):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.04,
        )
        tr = MockVisaTransport(emu)
        backend = E5270BBackend(f"MOCK::HOOK_{tag.upper()}", transport_factory=lambda _r, _t: tr)
        tok = CancellationToken()
        run_root = tmp_path / f"hook_{tag}"
        expected_exc = exc_factory()

        def _raise_hook(_exc=expected_exc) -> None:
            raise _exc

        with pytest.raises(type(expected_exc)) as raised_info:
            SweepEngine(backend).run(
                plan,
                run_root,
                cancel_token=tok,
                on_xe_in_flight=_raise_hook,
            )
        if isinstance(expected_exc, SystemExit):
            assert raised_info.value.code == 3
        else:
            assert "hook ki" in str(raised_info.value)

        assert tok.mode == CancelMode.ACTIVE_ABORT
        assert emu.enabled_channels == set()
        assert emu.forced_voltages == {}
        assert backend.session.is_open is False
        assert backend.safety_latch.snapshot().state == SafetyState.SAFE
        writes = [cmd for op, cmd in tr.history if op == "WRITE"]
        assert "AB" in writes and "IN" in writes and "CL" in writes and "CM 0" in writes

        run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        rec = RunStore.recover(run_dirs[0])
        assert rec.status_valid is True
        assert rec.status["state"] == "FAILED"
        assert rec.status["shutdown_report"]["confirmed_safe"] is True
        assert rec.status["error"]

    # (b) Hook thread-start failure preserves original error and finalizes archive cleanly.
    emu_sf = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.03,
    )
    tr_sf = MockVisaTransport(emu_sf)
    backend_sf = E5270BBackend("MOCK::HOOK_START_FAIL", transport_factory=lambda _r, _t: tr_sf)
    orig_start = threading.Thread.start

    def _fail_hook_start(self: threading.Thread) -> None:
        if self.name == "pyvar3-in-flight-hook":
            raise RuntimeError("hook start denied")
        orig_start(self)

    threading.Thread.start = _fail_hook_start  # type: ignore[method-assign]
    run_root_sf = tmp_path / "hook_start_fail"
    try:
        with pytest.raises(RuntimeError, match="hook start denied"):
            SweepEngine(backend_sf).run(
                plan,
                run_root_sf,
                on_xe_in_flight=lambda: None,
            )
    finally:
        threading.Thread.start = orig_start  # type: ignore[method-assign]

    assert emu_sf.enabled_channels == set()
    assert emu_sf.forced_voltages == {}
    assert backend_sf.session.is_open is False
    assert backend_sf.safety_latch.snapshot().state == SafetyState.SAFE
    writes_sf = [cmd for op, cmd in tr_sf.history if op == "WRITE"]
    assert "AB" in writes_sf and "IN" in writes_sf and "CL" in writes_sf and "CM 0" in writes_sf

    sf_dirs = [p for p in run_root_sf.iterdir() if p.is_dir()]
    assert len(sf_dirs) == 1
    rec_sf = RunStore.recover(sf_dirs[0])
    assert rec_sf.status_valid is True
    assert rec_sf.status["state"] == "FAILED"
    assert rec_sf.status["shutdown_report"]["confirmed_safe"] is True
    assert "hook start denied" in str(rec_sf.status["error"])
    assert "cannot join thread" not in str(rec_sf.status["error"])


def test_callback_queue_preserves_unconfirmed_shutdown_report_and_close_errors_on_control_exits(
    tmp_path,
):
    plan = ExperimentPlan(
        name="cbq_unconfirmed_sd",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=11, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # (a) Queued callback raising KeyboardInterrupt or SystemExit(7) under persistent CL failure
    #     (plus optional VISA close failure) MUST preserve shutdown_report, run_dir, close_errors,
    #     and the conspicuous unconfirmed-shutdown warning note on the propagated exception.
    for tag, exc_factory, fail_close in (
        ("ki_cl_fail", lambda: KeyboardInterrupt("queued ki"), False),
        ("sysexit_cl_close_fail", lambda: SystemExit(7), True),
    ):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.04,
        )
        tr = MockVisaTransport(
            emu,
            faults=FaultInjectionConfig(
                fail_shutdown_cmd_prefix="CL",
                fail_close=fail_close,
            ),
        )
        res_name = f"MOCK::CBQ_SD_{tag.upper()}"
        backend = E5270BBackend(
            res_name,
            safety_latch=SafetyLatch(res_name, state_dir=tmp_path / f"latch_{tag}"),
            transport_factory=lambda _r, _t: tr,
        )
        tok = CancellationToken()
        cbq = SweepCallbackQueue()
        expected_exc = exc_factory()

        def _raise_in_cbq(_exc=expected_exc) -> None:
            raise _exc

        with pytest.raises(type(expected_exc)) as raised_info:
            cbq.run_on_worker(
                SweepEngine(backend),
                plan,
                tmp_path / f"cbq_{tag}",
                cancel_token=tok,
                on_xe_in_flight=_raise_in_cbq,
            )

        exc = raised_info.value
        if isinstance(expected_exc, SystemExit):
            assert exc.code == 7
        else:
            assert "queued ki" in str(exc)

        sd_rep = getattr(exc, "shutdown_report", None)
        assert isinstance(sd_rep, ShutdownReport)
        assert sd_rep.confirmed_safe is False
        assert any("CL" in err for err in sd_rep.errors)

        run_dir = getattr(exc, "run_dir", None)
        assert isinstance(run_dir, Path) and run_dir.is_dir()

        notes = getattr(exc, "__notes__", ()) or ()
        assert any("Hardware safe shutdown was not confirmed" in str(n) for n in notes)

        if fail_close:
            close_errs = getattr(exc, "close_errors", ())
            assert close_errs
            assert any("VISA session release failed" in str(n) for n in notes)

        assert tok.mode == CancelMode.ACTIVE_ABORT
        assert backend.safety_latch.snapshot().state == SafetyState.UNKNOWN_OUTPUT_STATE
        assert not any(
            t.name == "pyvar3-visa-worker" and t.is_alive() for t in threading.enumerate()
        )

        rec = RunStore.recover(run_dir)
        assert rec.status_valid is True
        assert rec.status["state"] == "UNKNOWN_OUTPUT_STATE"
        assert rec.status["shutdown_report"]["confirmed_safe"] is False

    # (b) Direct SweepEngine.run(on_xe_in_flight=...) with SystemExit(7) and persistent CL
    #     failure exposes the same shutdown_report, run_dir, and note for queued/direct parity.
    emu_dir = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.04,
    )
    tr_dir = MockVisaTransport(emu_dir, faults=FaultInjectionConfig(fail_shutdown_cmd_prefix="CL"))
    backend_dir = E5270BBackend(
        "MOCK::DIRECT_SD_FAIL",
        safety_latch=SafetyLatch("MOCK::DIRECT_SD_FAIL", state_dir=tmp_path / "latch_direct"),
        transport_factory=lambda _r, _t: tr_dir,
    )
    with pytest.raises(SystemExit) as dir_info:
        SweepEngine(backend_dir).run(
            plan,
            tmp_path / "direct_cl_fail",
            on_xe_in_flight=lambda: (_ for _ in ()).throw(SystemExit(7)),
        )
    dir_exc = dir_info.value
    assert dir_exc.code == 7
    dir_sd = getattr(dir_exc, "shutdown_report", None)
    assert isinstance(dir_sd, ShutdownReport) and dir_sd.confirmed_safe is False
    dir_path = getattr(dir_exc, "run_dir", None)
    assert isinstance(dir_path, Path) and dir_path.is_dir()
    dir_notes = getattr(dir_exc, "__notes__", ()) or ()
    assert any("Hardware safe shutdown was not confirmed" in str(n) for n in dir_notes)
    assert backend_dir.safety_latch.snapshot().state == SafetyState.UNKNOWN_OUTPUT_STATE


def test_custom_sigint_handler_survives_abort_cleanup_start_and_verified_shutdown(tmp_path):
    """Custom SIGINT handlers must be deferred across electrical cleanup, never skip it."""
    child_code = """
import signal
import sys
import threading
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import CancelMode, CancellationToken, SafetyLatch, SafetyState
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

out_root = Path(sys.argv[1])
out_root.mkdir(parents=True, exist_ok=True)

plan = ExperimentPlan(
    name="custom_sigint_child",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=11, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

def custom_sigint(signum, _frame):
    del signum
    raise SystemExit(130)

signal.signal(signal.SIGINT, custom_sigint)

# (a) Exact reproducer: SystemExit(7) in on_xe_in_flight + real SIGINT at start of abort cleanup.
emu_a = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.04,
)
tr_a = MockVisaTransport(emu_a)
backend_a = E5270BBackend(
    "MOCK::CUSTOM_SIG_A",
    safety_latch=SafetyLatch("MOCK::CUSTOM_SIG_A", state_dir=out_root / "latch_a"),
    transport_factory=lambda _r, _t: tr_a,
)
tok_a = CancellationToken()
cbq_a = SweepCallbackQueue()
orig_trans_a = tok_a._transition_active_abort
fired_a = {"done": False}

def _trans_sigint_a(reason="Operator requested active abort"):
    if not fired_a["done"]:
        fired_a["done"] = True
        signal.raise_signal(signal.SIGINT)
    return orig_trans_a(reason)

tok_a._transition_active_abort = _trans_sigint_a  # type: ignore[method-assign]
caught_a = None
try:
    cbq_a.run_on_worker(
        SweepEngine(backend_a),
        plan,
        out_root / "case_a",
        cancel_token=tok_a,
        on_xe_in_flight=lambda: (_ for _ in ()).throw(SystemExit(7)),
    )
    raise AssertionError("Expected SystemExit(7) from on_xe_in_flight")
except BaseException as exc:
    caught_a = exc

assert isinstance(caught_a, SystemExit) and caught_a.code == 7
assert isinstance(getattr(caught_a, "run_dir", None), Path)
sd_a = getattr(caught_a, "shutdown_report", None)
assert sd_a is not None and sd_a.confirmed_safe is True
assert any("SIGINT" in str(n) for n in (getattr(caught_a, "__notes__", ()) or ()))
assert tok_a.mode == CancelMode.ACTIVE_ABORT
assert not any(t.name == "pyvar3-visa-worker" and t.is_alive() for t in threading.enumerate())
assert emu_a.enabled_channels == set()
assert emu_a.forced_voltages == {}
writes_a = [cmd for op, cmd in tr_a.history if op == "WRITE"]
assert "AB" in writes_a and "IN" in writes_a and "CL" in writes_a and "CM 0" in writes_a
assert backend_a.session.is_open is False
assert backend_a.safety_latch.snapshot().state == SafetyState.SAFE
assert signal.getsignal(signal.SIGINT) is custom_sigint
try:
    signal.raise_signal(signal.SIGINT)
    raise AssertionError("Post-shutdown SIGINT should invoke custom_sigint")
except SystemExit as post_exc:
    assert post_exc.code == 130

# (b) Raising custom SIGINT handler during worker.start() aborts, then raises SystemExit(130).
emu_b = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.04,
)
tr_b = MockVisaTransport(emu_b)
orig_write_b = tr_b.write
xe_sent_b = threading.Event()

def _watch_xe_b(cmd):
    orig_write_b(cmd)
    if cmd.strip().upper() == "XE":
        xe_sent_b.set()

tr_b.write = _watch_xe_b  # type: ignore[method-assign]
backend_b = E5270BBackend(
    "MOCK::CUSTOM_SIG_B",
    safety_latch=SafetyLatch("MOCK::CUSTOM_SIG_B", state_dir=out_root / "latch_b"),
    transport_factory=lambda _r, _t: tr_b,
)
tok_b = CancellationToken()
cbq_b = SweepCallbackQueue()
orig_start = threading.Thread.start

def _delayed_start_b(self):
    orig_start(self)
    if self.name == "pyvar3-visa-worker":
        assert xe_sent_b.wait(timeout=5.0)
        signal.raise_signal(signal.SIGINT)

threading.Thread.start = _delayed_start_b  # type: ignore[method-assign]
caught_b = None
try:
    try:
        cbq_b.run_on_worker(
            SweepEngine(backend_b),
            plan,
            out_root / "case_b",
            cancel_token=tok_b,
        )
        raise AssertionError("Expected SystemExit(130) from custom SIGINT handler")
    except BaseException as exc:
        caught_b = exc
finally:
    threading.Thread.start = orig_start  # type: ignore[method-assign]

assert isinstance(caught_b, SystemExit) and caught_b.code == 130
assert isinstance(getattr(caught_b, "run_dir", None), Path)
sd_b = getattr(caught_b, "shutdown_report", None)
assert sd_b is not None and sd_b.confirmed_safe is True
assert tok_b.mode == CancelMode.ACTIVE_ABORT
assert not any(t.name == "pyvar3-visa-worker" and t.is_alive() for t in threading.enumerate())
assert emu_b.enabled_channels == set()
assert emu_b.forced_voltages == {}
writes_b = [cmd for op, cmd in tr_b.history if op == "WRITE"]
assert "AB" in writes_b and "IN" in writes_b and "CL" in writes_b and "CM 0" in writes_b
assert backend_b.session.is_open is False
assert backend_b.safety_latch.snapshot().state == SafetyState.SAFE
assert signal.getsignal(signal.SIGINT) is custom_sigint

# (c) Non-raising custom SIGINT handler during worker.start() and normal worker.join().
seen_signals = []

def flag_handler(signum, _frame):
    seen_signals.append(signum)

signal.signal(signal.SIGINT, flag_handler)
plan_fast = ExperimentPlan(
    name="custom_sigint_fast",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=5, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
emu_c1 = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
backend_c1 = E5270BBackend(
    "MOCK::FLAG_SIG_START",
    safety_latch=SafetyLatch("MOCK::FLAG_SIG_START", state_dir=out_root / "latch_c1"),
    transport_factory=lambda _r, _t: MockVisaTransport(emu_c1),
)
fired_c1 = {"done": False}

def _start_nonraising(self):
    orig_start(self)
    if self.name == "pyvar3-visa-worker" and not fired_c1["done"]:
        fired_c1["done"] = True
        signal.raise_signal(signal.SIGINT)

threading.Thread.start = _start_nonraising  # type: ignore[method-assign]
res_c1 = None
exc_c1 = None
try:
    res_c1 = SweepCallbackQueue().run_on_worker(
        SweepEngine(backend_c1), plan_fast, out_root / "case_c1"
    )
except BaseException as exc:
    exc_c1 = exc
finally:
    threading.Thread.start = orig_start  # type: ignore[method-assign]

assert seen_signals == [signal.SIGINT]
assert signal.getsignal(signal.SIGINT) is flag_handler
assert emu_c1.enabled_channels == set()
assert backend_c1.safety_latch.snapshot().state == SafetyState.SAFE
if exc_c1 is not None:
    from pyvar3.exceptions import MeasurementAbortedError

    assert isinstance(exc_c1, MeasurementAbortedError)
    assert exc_c1.shutdown_report.confirmed_safe is True
else:
    assert res_c1 is not None and res_c1.final_state == "COMPLETED"

emu_c2 = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
backend_c2 = E5270BBackend(
    "MOCK::FLAG_SIG_JOIN",
    safety_latch=SafetyLatch("MOCK::FLAG_SIG_JOIN", state_dir=out_root / "latch_c2"),
    transport_factory=lambda _r, _t: MockVisaTransport(emu_c2),
)
import queue as _q  # noqa: E402
orig_q_put = _q.Queue.put
orig_join = threading.Thread.join
fired_c2 = {"done": False}

def _delay_after_done_c2(self, item, block=True, timeout=None):
    orig_q_put(self, item, block=block, timeout=timeout)
    if (
        isinstance(item, tuple)
        and len(item) == 2
        and item[0] == "_done"
        and threading.current_thread().name == "pyvar3-visa-worker"
    ):
        import time as _t
        _t.sleep(0.08)

def _join_with_nonraising_sigint(self, timeout=None):
    if self.name == "pyvar3-visa-worker" and not fired_c2["done"]:
        fired_c2["done"] = True
        signal.raise_signal(signal.SIGINT)
    return orig_join(self, timeout=timeout)

_q.Queue.put = _delay_after_done_c2  # type: ignore[method-assign]
threading.Thread.join = _join_with_nonraising_sigint  # type: ignore[method-assign]
try:
    res_c2 = SweepCallbackQueue().run_on_worker(
        SweepEngine(backend_c2), plan_fast, out_root / "case_c2"
    )
finally:
    _q.Queue.put = orig_q_put  # type: ignore[method-assign]
    threading.Thread.join = orig_join  # type: ignore[method-assign]

assert res_c2.final_state == "COMPLETED"
assert seen_signals == [signal.SIGINT, signal.SIGINT]
assert signal.getsignal(signal.SIGINT) is flag_handler
assert emu_c2.enabled_channels == set()
assert backend_c2.safety_latch.snapshot().state == SafetyState.SAFE

# (d) Raising custom SIGINT handler during standalone verified_safe_shutdown().
signal.signal(signal.SIGINT, custom_sigint)
emu_d = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
tr_d = MockVisaTransport(emu_d)
backend_d = E5270BBackend(
    "MOCK::STANDALONE_CUSTOM_SIG",
    safety_latch=SafetyLatch("MOCK::STANDALONE_CUSTOM_SIG", state_dir=out_root / "latch_d"),
    transport_factory=lambda _r, _t: tr_d,
)
backend_d.connect()
tr_d.write("CN 4,5")
tr_d.write("DV 4,0,0.5,0.01")
backend_d.safety_latch.mark_energized()
backend_d._outputs_may_be_energized = True
orig_write_d = tr_d.write
fired_d = {"done": False}

def _write_with_sigint_d(cmd):
    if cmd.strip().upper().startswith("IN") and not fired_d["done"]:
        fired_d["done"] = True
        signal.raise_signal(signal.SIGINT)
    orig_write_d(cmd)

tr_d.write = _write_with_sigint_d  # type: ignore[method-assign]
caught_d = None
try:
    backend_d.verified_safe_shutdown("manual_custom_sigint")
    raise AssertionError("Expected SystemExit(130) after verified_safe_shutdown")
except BaseException as exc:
    caught_d = exc
finally:
    backend_d.close()

assert isinstance(caught_d, SystemExit) and caught_d.code == 130
sd_d = getattr(caught_d, "shutdown_report", None)
assert sd_d is not None and sd_d.confirmed_safe is True
assert emu_d.enabled_channels == set()
assert emu_d.forced_voltages == {}
writes_d = [cmd for op, cmd in tr_d.history if op == "WRITE"]
queries_d = [cmd for op, cmd in tr_d.history if op == "QUERY_TX"]
assert "IN" in writes_d and "CL" in writes_d and "CM 0" in writes_d
assert any(q.startswith("LOP?") for q in queries_d)
assert any(q.startswith("WZ?") for q in queries_d)
assert backend_d.safety_latch.snapshot().state == SafetyState.SAFE
assert signal.getsignal(signal.SIGINT) is custom_sigint

# (e) Synthetic non-KeyboardInterrupt SystemExit(143) raised inside worker.join() in finally:.
emu_e = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.04,
)
tr_e = MockVisaTransport(emu_e)
backend_e = E5270BBackend(
    "MOCK::JOIN_SYSEXIT",
    safety_latch=SafetyLatch("MOCK::JOIN_SYSEXIT", state_dir=out_root / "latch_e"),
    transport_factory=lambda _r, _t: tr_e,
)
tok_e = CancellationToken()
fired_e = {"done": False}

def _join_with_sysexit(self, timeout=None):
    if self.name == "pyvar3-visa-worker" and not fired_e["done"]:
        fired_e["done"] = True
        raise SystemExit(143)
    return orig_join(self, timeout=timeout)

threading.Thread.join = _join_with_sysexit  # type: ignore[method-assign]
caught_e = None
try:
    try:
        SweepCallbackQueue().run_on_worker(
            SweepEngine(backend_e),
            plan,
            out_root / "case_e",
            cancel_token=tok_e,
            on_xe_in_flight=lambda: (_ for _ in ()).throw(SystemExit(7)),
        )
        raise AssertionError("Expected SystemExit(7) from on_xe_in_flight")
    except BaseException as exc:
        caught_e = exc
finally:
    threading.Thread.join = orig_join  # type: ignore[method-assign]

assert isinstance(caught_e, SystemExit) and caught_e.code == 7
sd_e = getattr(caught_e, "shutdown_report", None)
assert sd_e is not None and sd_e.confirmed_safe is True
notes_e = getattr(caught_e, "__notes__", ()) or ()
assert any(
    "SystemExit received while awaiting VISA worker safe shutdown" in str(n) for n in notes_e
)
assert tok_e.mode == CancelMode.ACTIVE_ABORT
assert not any(t.name == "pyvar3-visa-worker" and t.is_alive() for t in threading.enumerate())
assert emu_e.enabled_channels == set()
assert backend_e.safety_latch.snapshot().state == SafetyState.SAFE
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(tmp_path / "custom_sig")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


def test_callback_queue_successful_run_inside_except_does_not_overwrite_caller_exception(
    tmp_path,
):
    """Successful queued runs inside an except handler must never mutate the caller exception."""
    plan = ExperimentPlan(
        name="no_exc_info_clobber",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=5, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    emu_a = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_a = MockVisaTransport(emu_a, faults=FaultInjectionConfig(fail_shutdown_cmd_prefix="CL"))
    backend_a = E5270BBackend(
        "MOCK::ISOLATED_A",
        safety_latch=SafetyLatch("MOCK::ISOLATED_A", state_dir=tmp_path / "latch_a"),
        transport_factory=lambda _r, _t: tr_a,
    )

    emu_b = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_b = MockVisaTransport(emu_b)
    backend_b = E5270BBackend(
        "MOCK::ISOLATED_B",
        safety_latch=SafetyLatch("MOCK::ISOLATED_B", state_dir=tmp_path / "latch_b"),
        transport_factory=lambda _r, _t: tr_b,
    )

    res_b = None
    captured_err_a: ShutdownError | None = None
    orig_dir_a: Path | None = None
    orig_rep_a = None
    orig_close_a: tuple[str, ...] = ()
    orig_notes_a: tuple[object, ...] = ()

    try:
        SweepEngine(backend_a).run(plan, tmp_path / "out_a")
        raise AssertionError("Expected ShutdownError from backend A persistent CL failure")
    except ShutdownError as err_a:
        captured_err_a = err_a
        orig_dir_a = getattr(err_a, "run_dir", None)
        orig_rep_a = err_a.shutdown_report
        orig_close_a = tuple(getattr(err_a, "close_errors", ()) or ())
        orig_notes_a = tuple(getattr(err_a, "__notes__", ()) or ())
        assert isinstance(orig_dir_a, Path) and orig_rep_a.confirmed_safe is False

        res_b = SweepCallbackQueue().run_on_worker(
            SweepEngine(backend_b), plan, tmp_path / "out_b"
        )

    assert captured_err_a is not None and res_b is not None
    assert res_b.final_state == "COMPLETED"
    assert res_b.shutdown_report.confirmed_safe is True
    assert res_b.run_dir != orig_dir_a
    assert getattr(captured_err_a, "run_dir", None) == orig_dir_a
    assert captured_err_a.shutdown_report is orig_rep_a
    assert captured_err_a.shutdown_report.confirmed_safe is False
    assert tuple(getattr(captured_err_a, "close_errors", ()) or ()) == orig_close_a
    assert tuple(getattr(captured_err_a, "__notes__", ()) or ()) == orig_notes_a

    rec_a = RunStore.recover(orig_dir_a)
    rec_b = RunStore.recover(res_b.run_dir)
    assert rec_a.status_valid is True and rec_a.status["state"] == "UNKNOWN_OUTPUT_STATE"
    assert rec_a.status["shutdown_report"]["confirmed_safe"] is False
    assert rec_b.status_valid is True and rec_b.status["state"] == "COMPLETED"
    assert rec_b.status["shutdown_report"]["confirmed_safe"] is True

    # Also verify a generic caller except block gets zero attributes attached from healthy B.
    emu_c = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_c = E5270BBackend(
        "MOCK::ISOLATED_C",
        safety_latch=SafetyLatch("MOCK::ISOLATED_C", state_dir=tmp_path / "latch_c"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu_c),
    )
    try:
        raise RuntimeError("unrelated caller fault")
    except RuntimeError as caller_err:
        res_c = SweepCallbackQueue().run_on_worker(
            SweepEngine(backend_c), plan, tmp_path / "out_c"
        )
        assert res_c.final_state == "COMPLETED"
        assert not hasattr(caller_err, "run_dir")
        assert not hasattr(caller_err, "shutdown_report")
        assert not hasattr(caller_err, "close_errors")


def test_native_sig_dfl_startup_sigint_aborts_and_joins_before_os_termination(tmp_path):
    """Native SIG_DFL startup SIGINT must abort & join the worker before replaying OS SIGINT."""
    out_root = tmp_path / "sig_dfl_start"
    run_root = out_root / "runs"
    latch_dir = out_root / "latch"
    trace_path = out_root / "trace.log"

    child_code = """
import signal
import sys
import threading
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import CancellationToken, SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

run_root = Path(sys.argv[1])
latch_dir = Path(sys.argv[2])
trace_path = Path(sys.argv[3])
trace_path.parent.mkdir(parents=True, exist_ok=True)
trace_lock = threading.Lock()

def _log(msg):
    with trace_lock:
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\\n")
            fh.flush()

signal.signal(signal.SIGINT, signal.SIG_DFL)

plan = ExperimentPlan(
    name="sig_dfl_startup",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=11, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.04,
)
tr = MockVisaTransport(emu)
orig_write = tr.write
orig_close = tr.close
xe_sent = threading.Event()

def _watch_write(cmd):
    orig_write(cmd)
    stripped = cmd.strip().upper()
    _log(f"WRITE:{stripped}")
    if stripped == "XE":
        xe_sent.set()

def _watch_close():
    _log(f"CLOSE_STATE:{len(emu.enabled_channels)}:{len(emu.forced_voltages)}")
    orig_close()
    _log("CLOSE_DONE")

tr.write = _watch_write  # type: ignore[method-assign]
tr.close = _watch_close  # type: ignore[method-assign]

backend = E5270BBackend(
    "MOCK::SIG_DFL_START",
    safety_latch=SafetyLatch("MOCK::SIG_DFL_START", state_dir=latch_dir),
    transport_factory=lambda _r, _t: tr,
)

orig_start = threading.Thread.start

def _delayed_start_sigint(self):
    orig_start(self)
    if self.name == "pyvar3-visa-worker":
        assert xe_sent.wait(timeout=5.0)
        signal.raise_signal(signal.SIGINT)

threading.Thread.start = _delayed_start_sigint  # type: ignore[method-assign]
try:
    SweepCallbackQueue().run_on_worker(
        SweepEngine(backend),
        plan,
        run_root,
        cancel_token=CancellationToken(),
    )
finally:
    threading.Thread.start = orig_start  # type: ignore[method-assign]
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(run_root), str(latch_dir), str(trace_path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    if os.name != "nt":
        import signal

        assert proc.returncode == -signal.SIGINT, (
            f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
    else:
        assert proc.returncode != 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"

    trace_lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert "WRITE:XE" in trace_lines
    assert "WRITE:AB" in trace_lines
    assert trace_lines.index("WRITE:AB") > trace_lines.index("WRITE:XE")
    assert "WRITE:IN" in trace_lines
    assert "WRITE:CL" in trace_lines
    assert "WRITE:CM 0" in trace_lines
    assert "CLOSE_STATE:0:0" in trace_lines
    assert "CLOSE_DONE" in trace_lines

    snap = SafetyLatch("MOCK::SIG_DFL_START", state_dir=latch_dir).snapshot()
    assert snap.state == SafetyState.SAFE

    run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    rec = RunStore.recover(run_dirs[0])
    assert rec.status_valid is True
    assert rec.status["state"] == "ABORTED"
    assert rec.status["shutdown_report"]["confirmed_safe"] is True


def test_direct_sweep_nonraising_teardown_sigint_completes_and_final_close_sigint_propagates(
    tmp_path,
):
    """Non-raising custom SIGINT completes as COMPLETED; final-close SIGINT propagates."""
    child_code = """
import signal
import sys
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyLatch, SafetyState
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport
from pyvar3.storage.run_store import RunStore

out_root = Path(sys.argv[1])
out_root.mkdir(parents=True, exist_ok=True)

plan = ExperimentPlan(
    name="direct_teardown_sigint",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=5, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

seen = []

def flag_handler(signum, _frame):
    seen.append(signum)

def raising_handler(signum, _frame):
    del signum
    raise SystemExit(130)

# (a) Non-raising custom SIGINT injected at IN and at first close() returns COMPLETED.
signal.signal(signal.SIGINT, flag_handler)
for tag, trigger in (("at_in", "write_in"), ("at_close1", "first_close")):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr = MockVisaTransport(emu)
    backend = E5270BBackend(
        f"MOCK::NONRAISE_{tag.upper()}",
        safety_latch=SafetyLatch(f"MOCK::NONRAISE_{tag.upper()}", state_dir=out_root / f"l_{tag}"),
        transport_factory=lambda _r, _t, _tr=tr: _tr,
    )
    orig_write = tr.write
    orig_close = backend.close
    fired = {"done": False}
    if trigger == "write_in":
        def _w(cmd, _orig=orig_write, _f=fired):
            if cmd.strip().upper().startswith("IN") and not _f["done"]:
                _f["done"] = True
                signal.raise_signal(signal.SIGINT)
            _orig(cmd)
        tr.write = _w  # type: ignore[method-assign]
    else:
        def _c(_orig=orig_close, _f=fired):
            if not _f["done"]:
                _f["done"] = True
                signal.raise_signal(signal.SIGINT)
            return _orig()
        backend.close = _c  # type: ignore[method-assign]

    seen.clear()
    res = SweepEngine(backend).run(plan, out_root / tag)
    assert res.final_state == "COMPLETED"
    assert res.error is None
    assert res.shutdown_report.confirmed_safe is True
    assert seen == [signal.SIGINT]
    assert signal.getsignal(signal.SIGINT) is flag_handler
    rec = RunStore.recover(res.run_dir)
    assert rec.status_valid is True and rec.status["state"] == "COMPLETED"
    assert rec.status["shutdown_report"]["confirmed_safe"] is True
    assert rec.status["error"] is None
    assert backend.safety_latch.snapshot().state == SafetyState.SAFE

# (b) Raising custom SIGINT at IN archives FAILED and propagates SystemExit(130) with evidence.
signal.signal(signal.SIGINT, raising_handler)
emu_r = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
tr_r = MockVisaTransport(emu_r)
orig_write_r = tr_r.write
fired_r = {"done": False}

def _w_raise(cmd):
    if cmd.strip().upper().startswith("IN") and not fired_r["done"]:
        fired_r["done"] = True
        signal.raise_signal(signal.SIGINT)
    orig_write_r(cmd)

tr_r.write = _w_raise  # type: ignore[method-assign]
backend_r = E5270BBackend(
    "MOCK::RAISE_IN",
    safety_latch=SafetyLatch("MOCK::RAISE_IN", state_dir=out_root / "l_raise"),
    transport_factory=lambda _r, _t: tr_r,
)
caught_r = None
try:
    SweepEngine(backend_r).run(plan, out_root / "raise_in")
    raise AssertionError("Expected SystemExit(130)")
except BaseException as exc:
    caught_r = exc

assert isinstance(caught_r, SystemExit) and caught_r.code == 130
r_dir = getattr(caught_r, "run_dir", None)
r_sd = getattr(caught_r, "shutdown_report", None)
assert isinstance(r_dir, Path) and r_dir.is_dir()
assert r_sd is not None and r_sd.confirmed_safe is True
assert RunStore.recover(r_dir).status["state"] == "FAILED"

# (c) Real SIGINT during outer final close() (2nd close call) across default, raising, non-raising.
for mode_name, handler_fn, expect_exc_cls in (
    ("default", signal.default_int_handler, KeyboardInterrupt),
    ("raising_custom", raising_handler, SystemExit),
    ("nonraising_custom", flag_handler, None),
):
    signal.signal(signal.SIGINT, handler_fn)
    emu_fc = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_fc = MockVisaTransport(emu_fc)
    backend_fc = E5270BBackend(
        f"MOCK::FINAL_CLOSE_{mode_name.upper()}",
        safety_latch=SafetyLatch(
            f"MOCK::FINAL_CLOSE_{mode_name.upper()}",
            state_dir=out_root / f"l_fc_{mode_name}",
        ),
        transport_factory=lambda _r, _t, _tr=tr_fc: _tr,
    )
    orig_fc_close = backend_fc.close
    calls = {"n": 0}

    def _close_on_second(_orig=orig_fc_close, _c=calls):
        _c["n"] += 1
        if _c["n"] == 2:
            signal.raise_signal(signal.SIGINT)
        return _orig()

    backend_fc.close = _close_on_second  # type: ignore[method-assign]
    seen.clear()
    caught_fc = None
    res_fc = None
    try:
        res_fc = SweepEngine(backend_fc).run(plan, out_root / f"fc_{mode_name}")
    except BaseException as exc:
        caught_fc = exc

    assert calls["n"] >= 2
    assert emu_fc.enabled_channels == set()
    assert backend_fc.safety_latch.snapshot().state == SafetyState.SAFE
    if expect_exc_cls is None:
        assert caught_fc is None and res_fc is not None and res_fc.final_state == "COMPLETED"
        assert seen == [signal.SIGINT]
        assert RunStore.recover(res_fc.run_dir).status["state"] == "COMPLETED"
    else:
        assert isinstance(caught_fc, expect_exc_cls)
        if expect_exc_cls is SystemExit:
            assert caught_fc.code == 130
        fc_dir = getattr(caught_fc, "run_dir", None)
        fc_sd = getattr(caught_fc, "shutdown_report", None)
        assert isinstance(fc_dir, Path) and fc_dir.is_dir()
        assert fc_sd is not None and fc_sd.confirmed_safe is True
        assert RunStore.recover(fc_dir).status["state"] == "COMPLETED"
    assert signal.getsignal(signal.SIGINT) is handler_fn
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(tmp_path / "direct_teardown")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


def test_context_exit_preserves_close_errors_with_unconfirmed_shutdown_and_no_stale_replay(
    tmp_path,
):
    """__exit__ must keep close_errors beside ShutdownError and never replay handled interrupts."""
    # (a) CL + VISA close() failure with no body exception raises ShutdownError carrying both.
    emu_a = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_a = MockVisaTransport(
        emu_a, faults=FaultInjectionConfig(fail_shutdown_cmd_prefix="CL", fail_close=True)
    )
    backend_a = E5270BBackend(
        "MOCK::EXIT_CL_CLOSE_NONE",
        safety_latch=SafetyLatch("MOCK::EXIT_CL_CLOSE_NONE", state_dir=tmp_path / "latch_a"),
        transport_factory=lambda _r, _t: tr_a,
    )
    with pytest.raises(ShutdownError) as exc_info_a:
        with backend_a:
            backend_a.safety_latch.mark_energized()
            backend_a._outputs_may_be_energized = True

    err_a = exc_info_a.value
    assert err_a.shutdown_report.confirmed_safe is False
    close_a = getattr(err_a, "close_errors", ())
    assert close_a and any("close" in str(c).lower() for c in close_a)
    notes_a = getattr(err_a, "__notes__", ()) or ()
    assert any("VISA session release failed during context exit" in str(n) for n in notes_a)
    assert backend_a.safety_latch.snapshot().state == SafetyState.UNKNOWN_OUTPUT_STATE

    # (b) CL + VISA close() failure with body exception keeps BOTH shutdown_report and close_errors.
    emu_b = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_b = MockVisaTransport(
        emu_b, faults=FaultInjectionConfig(fail_shutdown_cmd_prefix="CL", fail_close=True)
    )
    backend_b = E5270BBackend(
        "MOCK::EXIT_CL_CLOSE_BODY",
        safety_latch=SafetyLatch("MOCK::EXIT_CL_CLOSE_BODY", state_dir=tmp_path / "latch_b"),
        transport_factory=lambda _r, _t: tr_b,
    )
    with pytest.raises(RuntimeError, match="body fail") as exc_info_b:
        with backend_b:
            backend_b.safety_latch.mark_energized()
            backend_b._outputs_may_be_energized = True
            raise RuntimeError("body fail")

    err_b = exc_info_b.value
    rep_b = getattr(err_b, "shutdown_report", None)
    assert isinstance(rep_b, ShutdownReport) and rep_b.confirmed_safe is False
    close_b = getattr(err_b, "close_errors", ())
    assert close_b and any("close" in str(c).lower() for c in close_b)
    notes_b = getattr(err_b, "__notes__", ()) or ()
    assert any("could not be verified on context exit" in str(n) for n in notes_b)
    assert any("VISA session release failed during context exit" in str(n) for n in notes_b)

    # (c) Handled verified_safe_shutdown() interrupt inside `with backend:` never replays on exit
    #     or in subsequent empty contexts (both custom SystemExit handler and default SIGINT).
    child_code = """
import signal
import sys
from pathlib import Path

from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyLatch, SafetyState
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

out_root = Path(sys.argv[1])
out_root.mkdir(parents=True, exist_ok=True)

def custom_sigint(signum, _frame):
    del signum
    raise SystemExit(130)

for mode, handler_fn, expected_cls in (
    ("custom", custom_sigint, SystemExit),
    ("default", signal.default_int_handler, KeyboardInterrupt),
):
    signal.signal(signal.SIGINT, handler_fn)
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr = MockVisaTransport(emu)
    backend = E5270BBackend(
        f"MOCK::NO_STALE_REPLAY_{mode.upper()}",
        safety_latch=SafetyLatch(
            f"MOCK::NO_STALE_REPLAY_{mode.upper()}", state_dir=out_root / f"l_{mode}"
        ),
        transport_factory=lambda _r, _t, _tr=tr: _tr,
    )
    orig_write = tr.write
    fired = {"done": False}

    def _trig_on_in(cmd, _orig=orig_write, _f=fired):
        if cmd.strip().upper().startswith("IN") and not _f["done"]:
            _f["done"] = True
            signal.raise_signal(signal.SIGINT)
        _orig(cmd)

    tr.write = _trig_on_in  # type: ignore[method-assign]
    caught = None
    with backend:
        tr.write("CN 4,5")
        tr.write("DV 4,0,0.5,0.01")
        backend.safety_latch.mark_energized()
        backend._outputs_may_be_energized = True
        try:
            backend.verified_safe_shutdown("explicit_inside_with")
            raise AssertionError("Expected interrupt from verified_safe_shutdown()")
        except BaseException as exc:
            caught = exc
    # Exited `with backend:` cleanly without re-raising `caught`.
    assert isinstance(caught, expected_cls)
    assert backend.safety_latch.snapshot().state == SafetyState.SAFE

    # Two subsequent empty contexts on the same backend MUST NOT replay the handled interrupt.
    with backend:
        pass
    with backend:
        pass
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(tmp_path / "no_stale_replay")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


def test_native_sig_dfl_double_sigint_across_startup_handoff_still_aborts_and_joins(tmp_path):
    """Native SIG_DFL deferral must never drop at startup restore even under two SIGINTs."""
    out_root = tmp_path / "sig_dfl_handoff"

    child_code = """
import contextlib
import signal
import sys
import threading
from pathlib import Path

import pyvar3.engine.sweep_engine as se_mod
from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import CancellationToken, SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

mode = sys.argv[1]
run_root = Path(sys.argv[2])
latch_dir = Path(sys.argv[3])
trace_path = Path(sys.argv[4])
trace_path.parent.mkdir(parents=True, exist_ok=True)
trace_lock = threading.Lock()
close_done = {"done": False}

def _log(msg):
    with trace_lock:
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\\n")
            fh.flush()

signal.signal(signal.SIGINT, signal.SIG_DFL)

orig_sig = signal.signal

def _watch_signal(sig_num, handler):
    if sig_num == signal.SIGINT and handler == signal.SIG_DFL:
        _log(f"SIG_DFL_RESTORED:close_done={int(close_done['done'])}")
    return orig_sig(sig_num, handler)

signal.signal = _watch_signal  # type: ignore[assignment]

orig_defer = se_mod._defer_sigint_during_shutdown
saw_start_defer = {"fired": False}

@contextlib.contextmanager
def _defer_with_handoff_sigint():
    with orig_defer() as st:
        yield st
    if not saw_start_defer["fired"]:
        saw_start_defer["fired"] = True
        if mode == "late_restore_pair":
            _log("FIRING_LATE_FIRST_AND_SECOND_SIGINT")
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGINT)
        elif mode == "startup_and_handoff":
            _log("FIRING_SECOND_SIGINT")
            signal.raise_signal(signal.SIGINT)

se_mod._defer_sigint_during_shutdown = _defer_with_handoff_sigint  # type: ignore[assignment]

plan = ExperimentPlan(
    name=f"sig_dfl_{mode}",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=11, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.04,
)
tr = MockVisaTransport(emu)
orig_write = tr.write
orig_close = tr.close
xe_sent = threading.Event()

def _watch_write(cmd):
    orig_write(cmd)
    stripped = cmd.strip().upper()
    _log(f"WRITE:{stripped}")
    if stripped == "XE":
        xe_sent.set()

def _watch_close():
    _log(f"CLOSE_STATE:{len(emu.enabled_channels)}:{len(emu.forced_voltages)}")
    orig_close()
    close_done["done"] = True
    _log("CLOSE_DONE")

tr.write = _watch_write  # type: ignore[method-assign]
tr.close = _watch_close  # type: ignore[method-assign]

backend = E5270BBackend(
    f"MOCK::SIG_DFL_{mode.upper()}",
    safety_latch=SafetyLatch(f"MOCK::SIG_DFL_{mode.upper()}", state_dir=latch_dir),
    transport_factory=lambda _r, _t: tr,
)

orig_start = threading.Thread.start

def _delayed_start_sigint(self):
    orig_start(self)
    if self.name == "pyvar3-visa-worker":
        assert xe_sent.wait(timeout=5.0)
        if mode == "startup_and_handoff":
            signal.raise_signal(signal.SIGINT)

threading.Thread.start = _delayed_start_sigint  # type: ignore[method-assign]
try:
    SweepCallbackQueue().run_on_worker(
        SweepEngine(backend),
        plan,
        run_root,
        cancel_token=CancellationToken(),
    )
finally:
    threading.Thread.start = orig_start  # type: ignore[method-assign]
"""
    for mode in ("startup_and_handoff", "late_restore_pair"):
        case_dir = out_root / mode
        run_root = case_dir / "runs"
        latch_dir = case_dir / "latch"
        trace_path = case_dir / "trace.log"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                child_code,
                mode,
                str(run_root),
                str(latch_dir),
                str(trace_path),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        if os.name != "nt":
            import signal

            assert proc.returncode == -signal.SIGINT, (
                f"[{mode}] rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
            )
        else:
            assert proc.returncode != 0, (
                f"[{mode}] stdout={proc.stdout!r} stderr={proc.stderr!r}"
            )

        trace_lines = trace_path.read_text(encoding="utf-8").splitlines()
        assert "WRITE:XE" in trace_lines
        assert "WRITE:AB" in trace_lines
        assert "WRITE:IN" in trace_lines
        assert "WRITE:CL" in trace_lines
        assert "WRITE:CM 0" in trace_lines
        assert "CLOSE_STATE:0:0" in trace_lines
        assert "CLOSE_DONE" in trace_lines
        restores = [line for line in trace_lines if line.startswith("SIG_DFL_RESTORED")]
        assert restores == ["SIG_DFL_RESTORED:close_done=1"]
        assert trace_lines.index("SIG_DFL_RESTORED:close_done=1") > trace_lines.index("CLOSE_DONE")

        snap = SafetyLatch(f"MOCK::SIG_DFL_{mode.upper()}", state_dir=latch_dir).snapshot()
        assert snap.state == SafetyState.SAFE

        run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        rec = RunStore.recover(run_dirs[0])
        assert rec.status_valid is True
        assert rec.status["state"] == "ABORTED"
        assert rec.status["shutdown_report"]["confirmed_safe"] is True


def test_unverified_shutdown_sigint_notes_never_claim_electrical_disconnect_completed(tmp_path):
    """SIGINT during failing CL must not emit 'electrical disconnect completed' notes."""
    child_code = """
import signal
import sys
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import ShutdownError
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyLatch, SafetyState
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import FaultInjectionConfig, MockVisaTransport

out_root = Path(sys.argv[1])
out_root.mkdir(parents=True, exist_ok=True)
assert signal.getsignal(signal.SIGINT) is signal.default_int_handler

def _make_failing_cl_backend(tag, delay_s=0.0):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=delay_s,
    )
    tr = MockVisaTransport(emu, faults=FaultInjectionConfig(fail_shutdown_cmd_prefix="CL"))
    orig_write = tr.write
    fired = {"done": False}

    def _w(cmd, _orig=orig_write, _f=fired):
        if cmd.strip().upper() == "CL" and not _f["done"]:
            _f["done"] = True
            signal.raise_signal(signal.SIGINT)
        _orig(cmd)

    tr.write = _w  # type: ignore[method-assign]
    backend = E5270BBackend(
        f"MOCK::UNVER_{tag.upper()}",
        safety_latch=SafetyLatch(f"MOCK::UNVER_{tag.upper()}", state_dir=out_root / f"l_{tag}"),
        transport_factory=lambda _r, _t, _tr=tr: _tr,
    )
    return emu, tr, backend

# (a) __exit__ with clean body and failing CL + SIGINT -> ShutdownError without false note.
emu_a, tr_a, backend_a = _make_failing_cl_backend("a")
caught_a = None
try:
    with backend_a:
        tr_a.write("CN 4,5")
        tr_a.write("DV 4,0,0.5,0.01")
        backend_a.safety_latch.mark_energized()
        backend_a._outputs_may_be_energized = True
    raise AssertionError("Expected ShutdownError")
except ShutdownError as exc:
    caught_a = exc

assert caught_a.shutdown_report.confirmed_safe is False
assert emu_a.enabled_channels == {4, 5}
assert backend_a.safety_latch.snapshot().state == SafetyState.UNKNOWN_OUTPUT_STATE
notes_a = [str(n) for n in (getattr(caught_a, "__notes__", ()) or ())]
assert not any("electrical disconnect completed" in n for n in notes_a)
assert any("electrical disconnect was NOT verified" in n for n in notes_a)

# (b) __exit__ with body RuntimeError and failing CL + SIGINT -> RuntimeError without false note.
emu_b, tr_b, backend_b = _make_failing_cl_backend("b")
caught_b = None
try:
    with backend_b:
        tr_b.write("CN 4,5")
        tr_b.write("DV 4,0,0.5,0.01")
        backend_b.safety_latch.mark_energized()
        backend_b._outputs_may_be_energized = True
        raise RuntimeError("body boom")
except RuntimeError as exc:
    caught_b = exc

assert caught_b.shutdown_report.confirmed_safe is False
notes_b = [str(n) for n in (getattr(caught_b, "__notes__", ()) or ())]
assert not any("electrical disconnect completed" in n for n in notes_b)
assert any("electrical disconnect was NOT verified" in n for n in notes_b)

# (c) Standalone verified_safe_shutdown() with failing CL + SIGINT -> truthful KeyboardInterrupt.
_emu_c, tr_c, backend_c = _make_failing_cl_backend("c")
backend_c.connect()
tr_c.write("CN 4,5")
tr_c.write("DV 4,0,0.5,0.01")
backend_c.safety_latch.mark_energized()
backend_c._outputs_may_be_energized = True
caught_c = None
try:
    backend_c.verified_safe_shutdown("standalone_fail")
    raise AssertionError("Expected KeyboardInterrupt")
except KeyboardInterrupt as exc:
    caught_c = exc
finally:
    backend_c.close()

assert caught_c.shutdown_report.confirmed_safe is False
assert "electrical disconnect completed" not in str(caught_c)
assert "electrical disconnect was NOT verified" in str(caught_c)

# (d) Direct SweepEngine.run() with on_xe_in_flight error + failing CL + SIGINT during teardown.
plan = ExperimentPlan(
    name="unverified_engine_note",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=5, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
_emu_d, _tr_d, backend_d = _make_failing_cl_backend("d", delay_s=0.04)
caught_d = None
try:
    SweepEngine(backend_d).run(
        plan,
        out_root / "runs_d",
        on_xe_in_flight=lambda: (_ for _ in ()).throw(SystemExit(9)),
    )
    raise AssertionError("Expected SystemExit(9)")
except SystemExit as exc:
    caught_d = exc

assert caught_d.code == 9
assert caught_d.shutdown_report.confirmed_safe is False
notes_d = [str(n) for n in (getattr(caught_d, "__notes__", ()) or ())]
assert not any("electrical disconnect completed" in n for n in notes_d)
assert any("electrical disconnect was NOT verified" in n for n in notes_d)

# (e) Clean body SweepEngine.run() with failing CL + SIGINT -> ShutdownError without false note.
_emu_e, _tr_e, backend_e = _make_failing_cl_backend("e")
caught_e = None
try:
    SweepEngine(backend_e).run(plan, out_root / "runs_e")
    raise AssertionError("Expected ShutdownError")
except ShutdownError as exc:
    caught_e = exc

assert caught_e.shutdown_report.confirmed_safe is False
notes_e = [str(n) for n in (getattr(caught_e, "__notes__", ()) or ())]
assert not any("electrical disconnect completed" in n for n in notes_e)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(tmp_path / "unver_notes")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


def test_custom_sigint_handler_hard_exit_persists_confirmed_shutdown_checkpoint(tmp_path):
    """Hard-exiting custom SIGINT handler must leave status.json finalized, never RUNNING."""
    out_root = tmp_path / "hard_exit_checkpoint"
    run_root = out_root / "runs"
    latch_dir = out_root / "latch"

    child_code = """
import os
import signal
import sys
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

run_root = Path(sys.argv[1])
latch_dir = Path(sys.argv[2])

def hard_exit_handler(signum, _frame):
    del signum
    os._exit(130)

signal.signal(signal.SIGINT, hard_exit_handler)

plan = ExperimentPlan(
    name="hard_exit_sigint",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=5, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
tr = MockVisaTransport(emu)
orig_write = tr.write
fired = {"done": False}

def _trig_on_in(cmd):
    if cmd.strip().upper().startswith("IN") and not fired["done"]:
        fired["done"] = True
        signal.raise_signal(signal.SIGINT)
    orig_write(cmd)

tr.write = _trig_on_in  # type: ignore[method-assign]
backend = E5270BBackend(
    "MOCK::HARD_EXIT_CKPT",
    safety_latch=SafetyLatch("MOCK::HARD_EXIT_CKPT", state_dir=latch_dir),
    transport_factory=lambda _r, _t: tr,
)
SweepEngine(backend).run(plan, run_root)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(run_root), str(latch_dir)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 130, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"

    snap = SafetyLatch("MOCK::HARD_EXIT_CKPT", state_dir=latch_dir).snapshot()
    assert snap.state == SafetyState.SAFE

    run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    rec = RunStore.recover(run_dirs[0])
    assert rec.status_valid is False
    assert rec.shutdown_verified is True
    assert rec.status["state"] == "FINALIZING"
    assert rec.status["error"] is None
    assert rec.status["shutdown_report"]["confirmed_safe"] is True
    assert len(rec.dataframe) == 5


def test_custom_terminating_sigint_handler_during_worker_start_aborts_and_joins_before_exit(
    tmp_path,
):
    """Terminating callable SIGINT during worker.start() must abort & join before exit."""
    out_root = tmp_path / "custom_hard_start"

    child_code = """
import contextlib
import os
import signal
import sys
import threading
from pathlib import Path

import pyvar3.engine.sweep_engine as se_mod
from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import CancellationToken, SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

mode = sys.argv[1]
run_root = Path(sys.argv[2])
latch_dir = Path(sys.argv[3])
trace_path = Path(sys.argv[4])
trace_path.parent.mkdir(parents=True, exist_ok=True)
trace_lock = threading.Lock()
close_done = {"done": False}

def _log(msg):
    with trace_lock:
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\\n")
            fh.flush()

def hard_exit_handler(signum, _frame):
    del signum
    _log(f"HARD_EXIT_CALLED:close_done={int(close_done['done'])}")
    os._exit(130)

signal.signal(signal.SIGINT, hard_exit_handler)

orig_sig = signal.signal

def _watch_signal(sig_num, handler):
    if sig_num == signal.SIGINT and handler is hard_exit_handler:
        _log(f"HANDLER_RESTORED:close_done={int(close_done['done'])}")
    return orig_sig(sig_num, handler)

signal.signal = _watch_signal  # type: ignore[assignment]

orig_defer = se_mod._defer_sigint_during_shutdown
orig_join = threading.Thread.join
fired_start_hook = {"done": False}
fired_join = {"done": False}

@contextlib.contextmanager
def _wrap_defer():
    with orig_defer() as st:
        yield st
    if mode == "late_restore_pair" and not fired_start_hook["done"]:
        fired_start_hook["done"] = True
        _log("FIRING_LATE_RESTORE_SIGINT_1")
        signal.raise_signal(signal.SIGINT)

def _join_with_second_sigint(self, timeout=None):
    if (
        mode == "late_restore_pair"
        and self.name == "pyvar3-visa-worker"
        and not fired_join["done"]
    ):
        fired_join["done"] = True
        _log("FIRING_JOIN_SIGINT_2")
        signal.raise_signal(signal.SIGINT)
    return orig_join(self, timeout=timeout)

se_mod._defer_sigint_during_shutdown = _wrap_defer  # type: ignore[assignment]
threading.Thread.join = _join_with_second_sigint  # type: ignore[method-assign]

plan = ExperimentPlan(
    name=f"custom_hard_{mode}",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=11, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.04,
)
tr = MockVisaTransport(emu)
orig_write = tr.write
orig_close = tr.close
xe_sent = threading.Event()

def _watch_write(cmd):
    orig_write(cmd)
    stripped = cmd.strip().upper()
    _log(f"WRITE:{stripped}")
    if stripped == "XE":
        xe_sent.set()

def _watch_close():
    _log(f"CLOSE_STATE:{len(emu.enabled_channels)}:{len(emu.forced_voltages)}")
    orig_close()
    close_done["done"] = True
    _log("CLOSE_DONE")

tr.write = _watch_write  # type: ignore[method-assign]
tr.close = _watch_close  # type: ignore[method-assign]

backend = E5270BBackend(
    f"MOCK::CUSTOM_HARD_{mode.upper()}",
    safety_latch=SafetyLatch(f"MOCK::CUSTOM_HARD_{mode.upper()}", state_dir=latch_dir),
    transport_factory=lambda _r, _t: tr,
)

orig_start = threading.Thread.start

def _delayed_start_sigint(self):
    orig_start(self)
    if self.name == "pyvar3-visa-worker":
        assert xe_sent.wait(timeout=5.0)
        if mode == "single_start":
            signal.raise_signal(signal.SIGINT)

threading.Thread.start = _delayed_start_sigint  # type: ignore[method-assign]
try:
    SweepCallbackQueue().run_on_worker(
        SweepEngine(backend),
        plan,
        run_root,
        cancel_token=CancellationToken(),
    )
finally:
    threading.Thread.start = orig_start  # type: ignore[method-assign]
"""
    for mode in ("single_start", "late_restore_pair"):
        case_dir = out_root / mode
        run_root = case_dir / "runs"
        latch_dir = case_dir / "latch"
        trace_path = case_dir / "trace.log"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                child_code,
                mode,
                str(run_root),
                str(latch_dir),
                str(trace_path),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        assert proc.returncode == 130, (
            f"[{mode}] rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )

        trace_lines = trace_path.read_text(encoding="utf-8").splitlines()
        assert "WRITE:XE" in trace_lines
        assert "WRITE:AB" in trace_lines
        assert trace_lines.index("WRITE:AB") > trace_lines.index("WRITE:XE")
        assert "WRITE:IN" in trace_lines
        assert "WRITE:CL" in trace_lines
        assert "WRITE:CM 0" in trace_lines
        assert "CLOSE_STATE:0:0" in trace_lines
        assert "CLOSE_DONE" in trace_lines
        assert "HARD_EXIT_CALLED:close_done=1" in trace_lines
        assert trace_lines.index("HARD_EXIT_CALLED:close_done=1") > trace_lines.index("CLOSE_DONE")
        restores = [line for line in trace_lines if line.startswith("HANDLER_RESTORED")]
        assert restores == ["HANDLER_RESTORED:close_done=1"]
        assert (
            trace_lines.index("HANDLER_RESTORED:close_done=1")
            > trace_lines.index("CLOSE_DONE")
        )

        snap = SafetyLatch(f"MOCK::CUSTOM_HARD_{mode.upper()}", state_dir=latch_dir).snapshot()
        assert snap.state == SafetyState.SAFE

        run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        rec = RunStore.recover(run_dirs[0])
        assert rec.status_valid is True
        assert rec.status["state"] == "ABORTED"
        assert rec.status["shutdown_report"]["confirmed_safe"] is True


def test_readonly_context_exit_with_unknown_output_state_never_claims_safe_disconnect(tmp_path):
    """Read-only context exits with pre-existing UNKNOWN_OUTPUT_STATE must not claim safe."""
    child_code = """
import signal
import sys
from pathlib import Path

from pyvar3.exceptions import TransportError
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyLatch, SafetyState
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import FaultInjectionConfig, MockVisaTransport

out_root = Path(sys.argv[1])
out_root.mkdir(parents=True, exist_ok=True)
latch_dir = out_root / "shared_latch"
res_name = "MOCK::RO_UNKNOWN_SHARED"

# Shared emulator: leave slots 4 and 5 energized and latch in UNKNOWN_OUTPUT_STATE via failed CL.
emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
tr_fail = MockVisaTransport(emu, faults=FaultInjectionConfig(fail_shutdown_cmd_prefix="CL"))
b_seed = E5270BBackend(
    res_name,
    safety_latch=SafetyLatch(res_name, state_dir=latch_dir),
    transport_factory=lambda _r, _t: tr_fail,
)
try:
    with b_seed:
        tr_fail.write("CN 4,5")
        tr_fail.write("DV 4,0,0.5,0.01")
        b_seed.safety_latch.mark_energized()
        b_seed._outputs_may_be_energized = True
    raise AssertionError("Expected ShutdownError on seed CL failure")
except Exception:
    pass

assert emu.enabled_channels == {4, 5}
assert (
    SafetyLatch(res_name, state_dir=latch_dir).snapshot().state
    == SafetyState.UNKNOWN_OUTPUT_STATE
)

def _make_ro_backend(*, fail_close=False):
    tr = MockVisaTransport(emu, faults=FaultInjectionConfig(fail_close=fail_close))
    b = E5270BBackend(
        res_name,
        safety_latch=SafetyLatch(res_name, state_dir=latch_dir),
        transport_factory=lambda _r, _t, _tr=tr: _tr,
    )
    return tr, b

# (a) Default SIGINT during read-only close(): must not claim disconnect completed.
signal.signal(signal.SIGINT, signal.default_int_handler)
tr_a, b_a = _make_ro_backend()
orig_close_a = b_a.close

def _sig_on_close_a():
    signal.raise_signal(signal.SIGINT)
    return orig_close_a()

b_a.close = _sig_on_close_a  # type: ignore[method-assign]
caught_a = None
try:
    with b_a:
        b_a.discover_inventory()
    raise AssertionError("Expected KeyboardInterrupt")
except KeyboardInterrupt as exc:
    caught_a = exc

assert "electrical disconnect completed" not in str(caught_a)
assert "Hardware safe shutdown verified" not in str(caught_a)
assert "UNKNOWN_OUTPUT_STATE" in str(caught_a)
assert "NOT verified" in str(caught_a)
assert not any(op == "WRITE" for op, _cmd in tr_a.history)
assert emu.enabled_channels == {4, 5}
assert (
    SafetyLatch(res_name, state_dir=latch_dir).snapshot().state
    == SafetyState.UNKNOWN_OUTPUT_STATE
)

# (b) Body exception + SIGINT during read-only close(): must not attach false safe note.
tr_b, b_b = _make_ro_backend()
orig_close_b = b_b.close

def _sig_on_close_b():
    signal.raise_signal(signal.SIGINT)
    return orig_close_b()

b_b.close = _sig_on_close_b  # type: ignore[method-assign]
caught_b = None
try:
    with b_b:
        b_b.discover_inventory()
        raise RuntimeError("ro boom")
except RuntimeError as exc:
    caught_b = exc

notes_b = [str(n) for n in (getattr(caught_b, "__notes__", ()) or ())]
assert not any("electrical disconnect completed" in n for n in notes_b)
assert not any("Hardware safe shutdown verified" in n for n in notes_b)
assert any("UNKNOWN_OUTPUT_STATE" in n and "NOT verified" in n for n in notes_b)
assert not any(op == "WRITE" for op, _cmd in tr_b.history)
assert emu.enabled_channels == {4, 5}

# (c) Close-error-only on read-only UNKNOWN_OUTPUT_STATE exit must not claim verified shutdown.
tr_c, b_c = _make_ro_backend(fail_close=True)
caught_c = None
try:
    with b_c:
        b_c.discover_inventory()
    raise AssertionError("Expected TransportError")
except TransportError as exc:
    caught_c = exc

assert "releasing the VISA resource failed" in str(caught_c)
assert "Hardware safe shutdown verified" not in str(caught_c)
assert "electrical disconnect completed" not in str(caught_c)
assert "UNKNOWN_OUTPUT_STATE" in str(caught_c)
assert "did not verify electrical disconnect" in str(caught_c)
assert not any(op == "WRITE" for op, _cmd in tr_c.history)
assert emu.enabled_channels == {4, 5}

# (d) Custom raising SIGINT during close() + fail_close=True keeps truthful note + close_errors.
def custom_sigint(signum, _frame):
    del signum
    raise SystemExit(130)

signal.signal(signal.SIGINT, custom_sigint)
tr_d, b_d = _make_ro_backend(fail_close=True)
orig_close_d = b_d.close

def _sig_on_close_d():
    signal.raise_signal(signal.SIGINT)
    return orig_close_d()

b_d.close = _sig_on_close_d  # type: ignore[method-assign]
caught_d = None
try:
    with b_d:
        b_d.discover_inventory()
    raise AssertionError("Expected SystemExit(130)")
except SystemExit as exc:
    caught_d = exc

assert caught_d.code == 130
assert getattr(caught_d, "close_errors", ())
notes_d = [str(n) for n in (getattr(caught_d, "__notes__", ()) or ())]
assert not any("electrical disconnect completed" in n for n in notes_d)
assert not any("Hardware safe shutdown verified" in n for n in notes_d)
assert any("UNKNOWN_OUTPUT_STATE" in n and "NOT verified" in n for n in notes_d)
assert not any(op == "WRITE" for op, _cmd in tr_d.history)

# (e) Read-only SAFE latch + fail_close=True says SAFE latch, not 'Hardware safe shutdown verified'.
emu_safe = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
tr_safe = MockVisaTransport(emu_safe, faults=FaultInjectionConfig(fail_close=True))
b_safe = E5270BBackend(
    "MOCK::RO_SAFE",
    safety_latch=SafetyLatch("MOCK::RO_SAFE", state_dir=out_root / "safe_latch"),
    transport_factory=lambda _r, _t: tr_safe,
)
caught_e = None
try:
    with b_safe:
        b_safe.discover_inventory()
    raise AssertionError("Expected TransportError")
except TransportError as exc:
    caught_e = exc

assert "releasing the VISA resource failed" in str(caught_e)
assert "Hardware safe shutdown verified" not in str(caught_e)
assert "safety latch SAFE" in str(caught_e)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(tmp_path / "ro_unknown")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


def test_direct_sweep_double_sigint_across_slow_in_flight_hook_preserves_valid_checkpoint(tmp_path):
    """Terminating SIGINT while joining slow user hooks must find a valid finalized checkpoint."""
    out_root = tmp_path / "hook_join_double_sigint"

    child_code = """
import os
import signal
import sys
import threading
import time
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

mode = sys.argv[1]
run_root = Path(sys.argv[2])
latch_dir = Path(sys.argv[3])
trace_path = Path(sys.argv[4])
trace_path.parent.mkdir(parents=True, exist_ok=True)
trace_lock = threading.Lock()
hook_started = threading.Event()
hook_gate = threading.Event()
close_done = {"done": False}

def _log(msg):
    with trace_lock:
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\\n")
            fh.flush()

def hard_exit_handler(signum, _frame):
    del signum
    _log(f"HARD_EXIT_CALLED:close_done={int(close_done['done'])}")
    os._exit(130)

signal.signal(signal.SIGINT, hard_exit_handler)

plan = ExperimentPlan(
    name=f"hook_sigint_{mode}",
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
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.04,
)
tr = MockVisaTransport(emu)
orig_write = tr.write
orig_close = tr.close
in_fired = {"done": False}

def _watch_write(cmd):
    stripped = cmd.strip().upper()
    if mode == "double_in_plus_hook" and stripped.startswith("IN") and not in_fired["done"]:
        in_fired["done"] = True
        _log("FIRING_SIGINT_1_ON_IN")
        signal.raise_signal(signal.SIGINT)
    orig_write(cmd)

def _watch_close():
    _log(f"CLOSE_STATE:{len(emu.enabled_channels)}:{len(emu.forced_voltages)}")
    orig_close()
    close_done["done"] = True
    _log("CLOSE_DONE")

tr.write = _watch_write  # type: ignore[method-assign]
tr.close = _watch_close  # type: ignore[method-assign]

def _slow_hook():
    hook_started.set()
    hook_gate.wait(timeout=5.0)
    time.sleep(0.05)

orig_join = threading.Thread.join
hook_sig_fired = {"done": False}

def _join_trigger_sigint(self, timeout=None):
    if (
        close_done["done"]
        and self.name == "pyvar3-in-flight-hook"
        and not hook_sig_fired["done"]
    ):
        hook_sig_fired["done"] = True
        hook_gate.set()
        _log("FIRING_SIGINT_ON_HOOK_JOIN")
        signal.raise_signal(signal.SIGINT)
    return orig_join(self, timeout=timeout)

threading.Thread.join = _join_trigger_sigint  # type: ignore[method-assign]

backend = E5270BBackend(
    f"MOCK::HOOK_CKPT_{mode.upper()}",
    safety_latch=SafetyLatch(f"MOCK::HOOK_CKPT_{mode.upper()}", state_dir=latch_dir),
    transport_factory=lambda _r, _t: tr,
)
try:
    SweepEngine(backend).run(plan, run_root, on_xe_in_flight=_slow_hook)
finally:
    threading.Thread.join = orig_join  # type: ignore[method-assign]
"""
    for mode in ("double_in_plus_hook", "single_hook_only"):
        case_dir = out_root / mode
        run_root = case_dir / "runs"
        latch_dir = case_dir / "latch"
        trace_path = case_dir / "trace.log"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                child_code,
                mode,
                str(run_root),
                str(latch_dir),
                str(trace_path),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=25.0,
            check=False,
        )
        assert proc.returncode == 130, (
            f"[{mode}] rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )

        trace_lines = trace_path.read_text(encoding="utf-8").splitlines()
        assert "CLOSE_STATE:0:0" in trace_lines
        assert "CLOSE_DONE" in trace_lines
        if mode == "double_in_plus_hook":
            assert "FIRING_SIGINT_1_ON_IN" in trace_lines
        assert "FIRING_SIGINT_ON_HOOK_JOIN" in trace_lines
        assert "HARD_EXIT_CALLED:close_done=1" in trace_lines

        snap = SafetyLatch(f"MOCK::HOOK_CKPT_{mode.upper()}", state_dir=latch_dir).snapshot()
        assert snap.state == SafetyState.SAFE

        run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        rec = RunStore.recover(run_dirs[0])
        assert rec.shutdown_verified is True
        assert rec.status["shutdown_report"]["confirmed_safe"] is True
        assert rec.status_valid is False
        assert rec.status["state"] == "FINALIZING"
        assert rec.status["error"] is None
        assert len(rec.dataframe) == 9


def test_worker_sigint_guard_aborts_while_public_callback_blocked_for_sig_dfl_and_custom_exit(
    tmp_path,
):
    """Blocked synchronous callbacks must still trigger active abort on SIGINT without bridge."""
    out_root = tmp_path / "blocked_cb_guard"

    child_code = """
import os
import signal
import sys
import threading
import time
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import CancellationToken, SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

mode = sys.argv[1]
run_root = Path(sys.argv[2])
latch_dir = Path(sys.argv[3])
trace_path = Path(sys.argv[4])
trace_path.parent.mkdir(parents=True, exist_ok=True)
trace_lock = threading.Lock()
close_done = threading.Event()

def _log(msg):
    with trace_lock:
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\\n")
            fh.flush()

def hard_exit_handler(signum, _frame):
    del signum
    _log(f"HARD_EXIT_CALLED:close_done={int(close_done.is_set())}")
    os._exit(130)

if mode == "sig_dfl":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
else:
    signal.signal(signal.SIGINT, hard_exit_handler)

plan = ExperimentPlan(
    name=f"blocked_cb_{mode}",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.5, steps=11, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
        max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.08,
)
tr = MockVisaTransport(emu)
orig_write = tr.write
orig_close = tr.close

def _watch_write(cmd):
    orig_write(cmd)
    _log(f"WRITE:{cmd.strip().upper()}")

def _watch_close():
    _log(f"CLOSE_STATE:{len(emu.enabled_channels)}:{len(emu.forced_voltages)}")
    orig_close()
    _log("CLOSE_DONE")
    close_done.set()

tr.write = _watch_write  # type: ignore[method-assign]
tr.close = _watch_close  # type: ignore[method-assign]

latch = SafetyLatch(f"MOCK::BLOCKED_CB_{mode.upper()}", state_dir=latch_dir)
backend = E5270BBackend(
    f"MOCK::BLOCKED_CB_{mode.upper()}",
    safety_latch=latch,
    transport_factory=lambda _r, _t: tr,
)
tok = CancellationToken()

def _blocked_callback():
    def _send_sigint():
        if os.name == "nt":
            signal.raise_signal(signal.SIGINT)
        else:
            os.kill(os.getpid(), signal.SIGINT)

    def _send_two_sigints():
        time.sleep(0.05)
        _send_sigint()
        time.sleep(0.04)
        _send_sigint()

    _log("CB_ENTER")
    threading.Thread(target=_send_two_sigints, daemon=True).start()
    # Keep the owner callback blocked until the independent worker closes.
    # A shutdown that depends on this callback returning hits the deadline.
    if not close_done.wait(timeout=8.0):
        _log("CB_CLOSE_TIMEOUT")
        return
    snap = latch.snapshot()
    report = snap.last_report
    verified = report is not None and report.confirmed_safe and report.disconnect_verified is True
    _log(
        f"CB_RETURN:abort={int(tok.is_active_abort)}:en={len(emu.enabled_channels)}:"
        f"latch={snap.state.value}:verified={int(verified)}"
    )

SweepCallbackQueue().run_on_worker(
    SweepEngine(backend),
    plan,
    run_root,
    cancel_token=tok,
    on_xe_in_flight=_blocked_callback,
)
"""
    for mode in ("sig_dfl", "custom_hard_exit"):
        case_dir = out_root / mode
        run_root = case_dir / "runs"
        latch_dir = case_dir / "latch"
        trace_path = case_dir / "trace.log"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                child_code,
                mode,
                str(run_root),
                str(latch_dir),
                str(trace_path),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        if mode == "sig_dfl":
            if os.name != "nt":
                import signal

                assert proc.returncode == -signal.SIGINT, (
                    f"[{mode}] rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
                )
            else:
                assert proc.returncode != 0
        else:
            assert proc.returncode == 130, (
                f"[{mode}] rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
            )

        trace_lines = trace_path.read_text(encoding="utf-8").splitlines()
        assert "CB_CLOSE_TIMEOUT" not in trace_lines, f"[{mode}] trace_lines={trace_lines}"
        ordered_events = [
            "CB_ENTER",
            "WRITE:AB",
            "WRITE:IN",
            "WRITE:CL",
            "WRITE:CM 0",
            "CLOSE_STATE:0:0",
            "CLOSE_DONE",
            "CB_RETURN:abort=1:en=0:latch=SAFE:verified=1",
        ]
        if mode == "custom_hard_exit":
            ordered_events.append("HARD_EXIT_CALLED:close_done=1")
        remaining_trace = iter(trace_lines)
        for expected in ordered_events:
            assert expected in remaining_trace, (
                f"[{mode}] missing ordered {expected}: {trace_lines}"
            )

        snap = SafetyLatch(f"MOCK::BLOCKED_CB_{mode.upper()}", state_dir=latch_dir).snapshot()
        assert snap.state == SafetyState.SAFE

        run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        rec = RunStore.recover(run_dirs[0])
        assert rec.status_valid is True
        assert rec.shutdown_verified is True
        assert rec.status["state"] == "ABORTED"
        assert rec.status["shutdown_report"]["confirmed_safe"] is True
        assert len(rec.dataframe) < 11


def test_direct_sweep_terminal_observers_persist_shutdown_checkpoint_on_hard_exit(tmp_path):
    """Terminating SIGINT inside terminal on_chunk/on_progress preserves shutdown checkpoint."""
    out_root = tmp_path / "term_observer_ckpt"

    child_code = """
import os
import signal
import sys
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

which_obs = sys.argv[1]
sig_mode = sys.argv[2]
run_root = Path(sys.argv[3])
latch_dir = Path(sys.argv[4])

def hard_exit_handler(signum, _frame):
    del signum
    os._exit(130)

signal.signal(signal.SIGINT, hard_exit_handler)

plan = ExperimentPlan(
    name=f"term_{which_obs}_{sig_mode}",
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
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
tr = MockVisaTransport(emu)
orig_write = tr.write
in_fired = {"done": False}

def _watch_write(cmd):
    if sig_mode == "double" and cmd.strip().upper().startswith("IN") and not in_fired["done"]:
        in_fired["done"] = True
        signal.raise_signal(signal.SIGINT)
    orig_write(cmd)

tr.write = _watch_write  # type: ignore[method-assign]
tag = f"MOCK::TERM_{which_obs.upper()}_{sig_mode.upper()}"
backend = E5270BBackend(
    tag,
    safety_latch=SafetyLatch(tag, state_dir=latch_dir),
    transport_factory=lambda _r, _t: tr,
)

def _obs_chunk(_ch):
    if which_obs == "on_chunk":
        signal.raise_signal(signal.SIGINT)

def _obs_progress(_c, _tot, _el):
    if which_obs == "on_progress":
        signal.raise_signal(signal.SIGINT)

SweepEngine(backend).run(
    plan,
    run_root,
    on_chunk=(_obs_chunk if which_obs == "on_chunk" else None),
    on_progress=(_obs_progress if which_obs == "on_progress" else None),
)
"""
    for which_obs in ("on_chunk", "on_progress"):
        for sig_mode in ("double", "single"):
            case_dir = out_root / f"{which_obs}_{sig_mode}"
            run_root = case_dir / "runs"
            latch_dir = case_dir / "latch"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    child_code,
                    which_obs,
                    sig_mode,
                    str(run_root),
                    str(latch_dir),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=25.0,
                check=False,
            )
            assert proc.returncode == 130, (
                f"[{which_obs}/{sig_mode}] rc={proc.returncode} "
                f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
            )

            tag = f"MOCK::TERM_{which_obs.upper()}_{sig_mode.upper()}"
            assert SafetyLatch(tag, state_dir=latch_dir).snapshot().state == SafetyState.SAFE

            run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
            assert len(run_dirs) == 1
            rec = RunStore.recover(run_dirs[0])
            assert rec.shutdown_verified is True
            assert rec.status["shutdown_report"]["confirmed_safe"] is True
            assert len(rec.dataframe) == 9
            assert rec.status_valid is False
            assert rec.status["state"] == "FINALIZING"
            assert rec.status["error"] is None


def test_live_reader_during_healthy_hook_and_observer_never_sees_terminal_failed(
    tmp_path, capsys
):
    """Healthy running callbacks/hooks show non-terminal FINALIZING + shutdown_verified=True."""
    from pyvar3.cli import main as cli_main

    plan = ExperimentPlan(
        name="live_reader_finalizing",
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
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # (a) Healthy slow on_xe_in_flight hook still running after verified disconnect + VISA close.
    emu_a = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.04,
    )
    tr_a = MockVisaTransport(emu_a)
    orig_close_a = tr_a.close
    hook_entered = threading.Event()
    hook_release = threading.Event()
    close_done_a = threading.Event()

    def _watch_close_a():
        orig_close_a()
        close_done_a.set()

    tr_a.close = _watch_close_a  # type: ignore[method-assign]
    backend_a = E5270BBackend(
        "MOCK::LIVE_HOOK",
        safety_latch=SafetyLatch("MOCK::LIVE_HOOK", state_dir=tmp_path / "latch_a"),
        transport_factory=lambda _r, _t: tr_a,
    )

    def _slow_healthy_hook():
        hook_entered.set()
        assert hook_release.wait(timeout=10.0)

    res_box = []
    err_box = []
    run_root_a = tmp_path / "runs_a"

    def _run_a():
        try:
            res_box.append(
                SweepEngine(backend_a).run(
                    plan, run_root_a, on_xe_in_flight=_slow_healthy_hook
                )
            )
        except BaseException as exc:
            err_box.append(exc)

    th_a = threading.Thread(target=_run_a, daemon=True)
    th_a.start()
    try:
        assert hook_entered.wait(timeout=5.0)
        assert close_done_a.wait(timeout=5.0)
        run_dirs_a = [p for p in run_root_a.iterdir() if p.is_dir()]
        assert len(run_dirs_a) == 1
        # Wait briefly until status.json transitions from RUNNING to FINALIZING before join.
        live_rec = None
        for _ in range(100):
            cand = RunStore.recover(run_dirs_a[0])
            if cand.status.get("state") != "RUNNING":
                live_rec = cand
                break
            time.sleep(0.01)
        assert live_rec is not None
        assert live_rec.status["state"] == "FINALIZING"
        assert live_rec.status["error"] is None
        assert live_rec.status_valid is False
        assert live_rec.shutdown_verified is True
        assert len(live_rec.dataframe) == 9

        capsys.readouterr()
        rc_mid = cli_main(["recover", str(run_dirs_a[0])])
        out_mid = json.loads(capsys.readouterr().out)
        assert rc_mid == 2
        assert out_mid["state"] == "UNVERIFIED"
        assert out_mid["unverified_status_state"] == "FINALIZING"
        assert out_mid["status_verified"] is False
        assert out_mid["shutdown_verified"] is True
    finally:
        hook_release.set()
        th_a.join(timeout=10.0)

    assert not err_box and len(res_box) == 1
    assert res_box[0].final_state == "COMPLETED"
    fin_rec_a = RunStore.recover(res_box[0].run_dir)
    assert fin_rec_a.status_valid is True
    assert fin_rec_a.shutdown_verified is True
    assert fin_rec_a.status["state"] == "COMPLETED"
    capsys.readouterr()
    assert cli_main(["recover", str(res_box[0].run_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["shutdown_verified"] is True

    # (b) Healthy terminal on_chunk observer sees FINALIZING + shutdown_verified=True mid-callback.
    emu_b = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_b = E5270BBackend(
        "MOCK::LIVE_OBS",
        safety_latch=SafetyLatch("MOCK::LIVE_OBS", state_dir=tmp_path / "latch_b"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu_b),
    )
    run_root_b = tmp_path / "runs_b"
    seen_mid_obs = []

    def _inspect_mid_chunk(_chunk):
        assert emu_b.enabled_channels == set()
        assert backend_b.safety_latch.snapshot().state == SafetyState.SAFE
        run_dirs_b = [p for p in run_root_b.iterdir() if p.is_dir()]
        assert len(run_dirs_b) == 1
        rec_mid = RunStore.recover(run_dirs_b[0])
        capsys.readouterr()
        rc = cli_main(["recover", str(run_dirs_b[0])])
        cli_json = json.loads(capsys.readouterr().out)
        seen_mid_obs.append((rec_mid, rc, cli_json))

    res_b = SweepEngine(backend_b).run(plan, run_root_b, on_chunk=_inspect_mid_chunk)
    assert res_b.final_state == "COMPLETED"
    assert len(seen_mid_obs) == 1
    rec_obs, rc_obs, cli_obs = seen_mid_obs[0]
    assert rec_obs.status["state"] == "FINALIZING"
    assert rec_obs.status["error"] is None
    assert rec_obs.status_valid is False
    assert rec_obs.shutdown_verified is True
    assert rc_obs == 2
    assert cli_obs["state"] == "UNVERIFIED"
    assert cli_obs["unverified_status_state"] == "FINALIZING"
    assert cli_obs["shutdown_verified"] is True

    fin_rec_b = RunStore.recover(res_b.run_dir)
    assert fin_rec_b.status_valid is True
    assert fin_rec_b.shutdown_verified is True
    assert fin_rec_b.status["state"] == "COMPLETED"


def test_worker_sigint_guard_aborts_during_gil_releasing_native_c_callback(tmp_path):
    """C-level wakeup fd must abort worker even while callback blocks in GIL-releasing C code."""
    child_code = """
import hashlib
import os
import signal
import sys
import threading
import time
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.exceptions import MeasurementAbortedError
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import (
    CancellationToken,
    SafetyLatch,
    SigintCancellationBridge,
)
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

mode = sys.argv[1]
run_root = Path(sys.argv[2])
latch_dir = Path(sys.argv[3])
trace_file = Path(sys.argv[4])

t_cal0 = time.monotonic()
hashlib.pbkdf2_hmac("sha256", b"pyvar3-pw", b"pyvar3-salt", 150_000)
t_cal = time.monotonic() - t_cal0
c_iters = max(200_000, int(0.75 / max(t_cal, 1e-4) * 150_000))

if mode == "sig_dfl":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
elif mode == "custom_exit":
    def _custom_exit(signum, _frame):
        del signum
        os._exit(130)
    signal.signal(signal.SIGINT, _custom_exit)
elif mode in ("default_int", "bridge"):
    signal.signal(signal.SIGINT, signal.default_int_handler)

plan = ExperimentPlan(
    name=f"c_call_{mode}",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=1.0, steps=11, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
        max_abs_current_by_role={"Force": 0.05, "Return": 0.05},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.10,
)
tr = MockVisaTransport(emu)
orig_write = tr.write

def _record_write(cmd):
    upper = cmd.strip().upper()
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write(f"{time.monotonic():.6f} CMD {upper}\\n")
    orig_write(cmd)

tr.write = _record_write  # type: ignore[method-assign]
tag = f"MOCK::CCALL_{mode.upper()}"
backend = E5270BBackend(
    tag,
    safety_latch=SafetyLatch(tag, state_dir=latch_dir),
    transport_factory=lambda _r, _t: tr,
)

tok = CancellationToken()

def _deliver_sigint():
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

def _c_blocking_cb():
    def _sender():
        time.sleep(0.08)
        _deliver_sigint()
        if mode == "bridge":
            dl = time.monotonic() + 2.0
            while time.monotonic() < dl and not tok.is_cancelled:
                time.sleep(0.01)
            _deliver_sigint()

    threading.Thread(target=_sender, daemon=True).start()
    try:
        hashlib.pbkdf2_hmac("sha256", b"pyvar3-pw", b"pyvar3-salt", c_iters)
    finally:
        with trace_file.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.monotonic():.6f} CB_DONE\\n")

q = SweepCallbackQueue()
if mode == "bridge":
    with SigintCancellationBridge(tok, stream=sys.stderr):
        try:
            q.run_on_worker(
                SweepEngine(backend),
                plan,
                run_root,
                cancel_token=tok,
                on_xe_in_flight=_c_blocking_cb,
            )
        except MeasurementAbortedError:
            sys.stdout.write("GOT_ABORTED\\n")
            sys.exit(1)
elif mode == "default_int":
    try:
        q.run_on_worker(
            SweepEngine(backend),
            plan,
            run_root,
            cancel_token=tok,
            on_xe_in_flight=_c_blocking_cb,
        )
    except KeyboardInterrupt:
        sys.stdout.write("GOT_KBD_INT\\n")
        sys.exit(1)
else:
    q.run_on_worker(
        SweepEngine(backend),
        plan,
        run_root,
        cancel_token=tok,
        on_xe_in_flight=_c_blocking_cb,
    )
"""
    for mode in ("sig_dfl", "custom_exit", "default_int", "bridge"):
        case_dir = tmp_path / f"ccall_{mode}"
        run_root = case_dir / "runs"
        latch_dir = case_dir / "latch"
        trace_file = case_dir / "trace.txt"
        case_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                child_code,
                mode,
                str(run_root),
                str(latch_dir),
                str(trace_file),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        if mode == "sig_dfl":
            if os.name == "nt":
                assert proc.returncode != 0
            else:
                assert proc.returncode == -signal.SIGINT, (
                    f"[{mode}] rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
                )
        elif mode == "custom_exit":
            assert proc.returncode == 130, (
                f"[{mode}] rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
            )
        elif mode == "default_int":
            assert proc.returncode == 1 and "GOT_KBD_INT" in proc.stdout, (
                f"[{mode}] rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
            )
        else:
            assert proc.returncode == 1 and "GOT_ABORTED" in proc.stdout, (
                f"[{mode}] rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
            )

        trace_lines = trace_file.read_text(encoding="utf-8").splitlines()
        cmds = [ln.split(" CMD ", 1)[1] for ln in trace_lines if " CMD " in ln]
        assert "AB" in cmds, f"[{mode}] expected AB command, cmds={cmds}"
        assert "IN" in cmds and "CL" in cmds

        if os.name != "nt":
            ab_t = next(float(ln.split()[0]) for ln in trace_lines if " CMD AB" in ln)
            cb_t = next(float(ln.split()[0]) for ln in trace_lines if " CB_DONE" in ln)
            assert ab_t < cb_t, f"[{mode}] AB ran at {ab_t} after CB_DONE at {cb_t}"

        tag = f"MOCK::CCALL_{mode.upper()}"
        assert SafetyLatch(tag, state_dir=latch_dir).snapshot().state == SafetyState.SAFE

        run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        rec = RunStore.recover(run_dirs[0])
        assert rec.status_valid is True
        assert rec.shutdown_verified is True
        assert rec.status["state"] == "ABORTED"
        assert rec.status["shutdown_report"]["confirmed_safe"] is True
        assert len(rec.dataframe) < 11


def test_nested_sweep_callback_queues_both_abort_on_single_sigint(tmp_path):
    """One external SIGINT during nested SweepCallbackQueue runs must abort BOTH runs cleanly."""
    child_code = """
import os
import signal
import sys
import threading
import time
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import CancellationToken, SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

mode = sys.argv[1]
outer_runs = Path(sys.argv[2])
inner_runs = Path(sys.argv[3])
outer_latch_dir = Path(sys.argv[4])
inner_latch_dir = Path(sys.argv[5])
outer_trace = Path(sys.argv[6])
inner_trace = Path(sys.argv[7])

if mode == "sig_dfl":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
elif mode == "custom_exit":
    def _custom_exit(signum, _frame):
        del signum
        os._exit(130)
    signal.signal(signal.SIGINT, _custom_exit)

def _make_plan(name):
    return ExperimentPlan(
        name=name,
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=1.0, steps=11, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
            max_abs_current_by_role={"Force": 0.05, "Return": 0.05},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

emu_outer = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.10,
)
tr_outer = MockVisaTransport(emu_outer)
orig_write_outer = tr_outer.write
def _w_outer(cmd):
    with outer_trace.open("a", encoding="utf-8") as fh:
        fh.write(cmd.strip().upper() + "\\n")
    orig_write_outer(cmd)
tr_outer.write = _w_outer  # type: ignore[method-assign]
backend_outer = E5270BBackend(
    "MOCK::NESTED_OUTER",
    safety_latch=SafetyLatch("MOCK::NESTED_OUTER", state_dir=outer_latch_dir),
    transport_factory=lambda _r, _t: tr_outer,
)

emu_inner = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.10,
)
tr_inner = MockVisaTransport(emu_inner)
orig_write_inner = tr_inner.write
def _w_inner(cmd):
    with inner_trace.open("a", encoding="utf-8") as fh:
        fh.write(cmd.strip().upper() + "\\n")
    orig_write_inner(cmd)
tr_inner.write = _w_inner  # type: ignore[method-assign]
backend_inner = E5270BBackend(
    "MOCK::NESTED_INNER",
    safety_latch=SafetyLatch("MOCK::NESTED_INNER", state_dir=inner_latch_dir),
    transport_factory=lambda _r, _t: tr_inner,
)

tok_outer = CancellationToken()
tok_inner = CancellationToken()
q_outer = SweepCallbackQueue()
q_inner = SweepCallbackQueue()

def _inner_cb():
    def _send_one():
        time.sleep(0.08)
        if os.name == "nt":
            signal.raise_signal(signal.SIGINT)
        else:
            os.kill(os.getpid(), signal.SIGINT)
    threading.Thread(target=_send_one, daemon=True).start()
    time.sleep(0.5)

def _outer_cb():
    try:
        q_inner.run_on_worker(
            SweepEngine(backend_inner),
            _make_plan("nested_inner"),
            inner_runs,
            cancel_token=tok_inner,
            on_xe_in_flight=_inner_cb,
        )
    except Exception:
        pass

q_outer.run_on_worker(
    SweepEngine(backend_outer),
    _make_plan("nested_outer"),
    outer_runs,
    cancel_token=tok_outer,
    on_xe_in_flight=_outer_cb,
)
"""
    for mode in ("sig_dfl", "custom_exit"):
        case_dir = tmp_path / f"nested_{mode}"
        outer_runs = case_dir / "outer_runs"
        inner_runs = case_dir / "inner_runs"
        outer_latch_dir = case_dir / "outer_latch"
        inner_latch_dir = case_dir / "inner_latch"
        outer_trace = case_dir / "outer_trace.txt"
        inner_trace = case_dir / "inner_trace.txt"
        case_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                child_code,
                mode,
                str(outer_runs),
                str(inner_runs),
                str(outer_latch_dir),
                str(inner_latch_dir),
                str(outer_trace),
                str(inner_trace),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        if mode == "sig_dfl":
            if os.name == "nt":
                assert proc.returncode != 0
            else:
                assert proc.returncode == -signal.SIGINT, (
                    f"[{mode}] rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
                )
        else:
            assert proc.returncode == 130, (
                f"[{mode}] rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
            )

        assert "AB" in outer_trace.read_text(encoding="utf-8").splitlines()
        assert "AB" in inner_trace.read_text(encoding="utf-8").splitlines()
        assert SafetyLatch("MOCK::NESTED_OUTER", state_dir=outer_latch_dir).snapshot().state == (
            SafetyState.SAFE
        )
        assert SafetyLatch("MOCK::NESTED_INNER", state_dir=inner_latch_dir).snapshot().state == (
            SafetyState.SAFE
        )

        for label, root in (("outer", outer_runs), ("inner", inner_runs)):
            run_dirs = [p for p in root.iterdir() if p.is_dir()]
            assert len(run_dirs) == 1, f"[{mode}/{label}] expected 1 run_dir, got {run_dirs}"
            rec = RunStore.recover(run_dirs[0])
            assert rec.status_valid is True
            assert rec.shutdown_verified is True
            assert rec.status["state"] == "ABORTED"
            assert rec.status["shutdown_report"]["confirmed_safe"] is True
            assert len(rec.dataframe) < 11


def test_logging_custom_sigint_during_terminal_disconnect_stays_finalizing_until_completed(
    tmp_path, capsys
):
    """Pending logging-only custom handler stays FINALIZING through observers and replay."""
    plan = ExperimentPlan(
        name="logging_sigint_finalizing",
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
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr = MockVisaTransport(emu)
    orig_write = tr.write
    in_fired = {"done": False}

    def _trig_on_in(cmd):
        if cmd.strip().upper().startswith("IN") and not in_fired["done"]:
            in_fired["done"] = True
            signal.raise_signal(signal.SIGINT)
        orig_write(cmd)

    tr.write = _trig_on_in  # type: ignore[method-assign]
    run_root = tmp_path / "runs"
    backend = E5270BBackend(
        "MOCK::LOG_HANDLER_FIN",
        safety_latch=SafetyLatch("MOCK::LOG_HANDLER_FIN", state_dir=tmp_path / "latch"),
        transport_factory=lambda _r, _t: tr,
    )

    observed: list[tuple[str, Any, int, dict[str, Any]]] = []

    def _capture_live(label: str) -> None:
        run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        rec_mid = RunStore.recover(run_dirs[0])
        capsys.readouterr()
        rc_mid = cli_main(["recover", str(run_dirs[0])])
        cli_mid = json.loads(capsys.readouterr().out)
        observed.append((label, rec_mid, rc_mid, cli_mid))

    def _logging_only_handler(signum, _frame):
        del signum
        _capture_live("custom_handler_replay")

    prev_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _logging_only_handler)
    try:
        res = SweepEngine(backend).run(
            plan,
            run_root,
            on_chunk=lambda _ch: _capture_live("on_chunk"),
            on_progress=lambda _c, _tot, _el: _capture_live("on_progress"),
        )
    finally:
        signal.signal(signal.SIGINT, prev_handler)

    assert [lbl for lbl, *_ in observed] == ["on_chunk", "on_progress", "custom_handler_replay"]
    for label, rec_mid, rc_mid, cli_mid in observed:
        assert rec_mid.status["state"] == "FINALIZING", label
        assert rec_mid.status["error"] is None, label
        assert rec_mid.status_valid is False, label
        assert rec_mid.shutdown_verified is True, label
        assert rec_mid.status["shutdown_report"]["confirmed_safe"] is True, label
        assert len(rec_mid.dataframe) == 9, label
        assert rc_mid == 2, label
        assert cli_mid["state"] == "UNVERIFIED", label
        assert cli_mid["unverified_status_state"] == "FINALIZING", label
        assert cli_mid["shutdown_verified"] is True, label

    assert res.final_state == "COMPLETED"
    fin_rec = RunStore.recover(res.run_dir)
    assert fin_rec.status_valid is True
    assert fin_rec.shutdown_verified is True
    assert fin_rec.status["state"] == "COMPLETED"
    assert len(fin_rec.dataframe) == 9


def test_transient_pre_observer_finalizing_failure_still_writes_post_close_failed_status(
    tmp_path, monkeypatch
):
    """One transient FINALIZING replace failure must still write post-close terminal FAILED."""
    plan = ExperimentPlan(
        name="transient_finalizing_err",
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
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    run_root = tmp_path / "runs"
    backend = E5270BBackend(
        "MOCK::TRANSIENT_FIN",
        safety_latch=SafetyLatch("MOCK::TRANSIENT_FIN", state_dir=tmp_path / "latch"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )

    orig_replace = os.replace
    failed_once = {"done": False}

    def _fail_once_on_finalizing(src, dst):
        dst_path = Path(dst)
        if dst_path.name == "status.json" and not failed_once["done"]:
            try:
                payload = Path(src).read_text(encoding="utf-8")
            except OSError:
                payload = ""
            if '"FINALIZING"' in payload:
                failed_once["done"] = True
                raise OSError("transient status.json replace failure")
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_once_on_finalizing)

    seen_callbacks = {"chunk": 0, "progress": 0}
    with pytest.raises(StorageError, match="transient status.json replace failure") as exc_info:
        SweepEngine(backend).run(
            plan,
            run_root,
            on_chunk=lambda _ch: seen_callbacks.__setitem__("chunk", seen_callbacks["chunk"] + 1),
            on_progress=lambda _c, _t, _e: seen_callbacks.__setitem__(
                "progress", seen_callbacks["progress"] + 1
            ),
        )

    assert failed_once["done"] is True
    assert seen_callbacks == {"chunk": 1, "progress": 1}
    assert backend.session.is_open is False
    assert backend.safety_latch.snapshot().state == SafetyState.SAFE

    run_dir = getattr(exc_info.value, "run_dir", None)
    assert run_dir is not None
    sd_rep = getattr(exc_info.value, "shutdown_report", None)
    assert sd_rep is not None and sd_rep.confirmed_safe is True

    rec = RunStore.recover(run_dir)
    assert rec.status_valid is True
    assert rec.shutdown_verified is True
    assert rec.status["state"] == "FAILED"
    assert "transient status.json replace failure" in (rec.status.get("error") or "")
    assert rec.status["shutdown_report"]["confirmed_safe"] is True
    assert len(rec.dataframe) == 9


def test_sigint_bridge_covers_own_token_two_stage_and_aborts_nested_different_token(tmp_path):
    """Bridge retains two-stage behavior for own token while aborting uncovered nested token."""
    child_code = """
import os
import signal
import sys
import threading
import time
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.exceptions import MeasurementAbortedError
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import (
    CancelMode,
    CancellationToken,
    SafetyLatch,
    SigintCancellationBridge,
)
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

base_dir = Path(sys.argv[1])
signal.signal(signal.SIGINT, signal.default_int_handler)

def _deliver_sigint():
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

# Part A: covered single token under SigintCancellationBridge stops after curve on 1st SIGINT.
plan_covered = ExperimentPlan(
    name="bridge_covered",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
    ),
    outer_axes=(
        OuterVoltageAxis(
            role="Return", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=0.01
        ),
    ),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
        max_abs_current_by_role={"Force": 0.05, "Return": 0.05},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
emu_a = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.06,
)
tr_a = MockVisaTransport(emu_a)
cmds_a = []
orig_w_a = tr_a.write
def _w_a(cmd):
    cmds_a.append(cmd.strip().upper())
    orig_w_a(cmd)
tr_a.write = _w_a  # type: ignore[method-assign]
backend_a = E5270BBackend(
    "MOCK::BRIDGE_COVERED",
    safety_latch=SafetyLatch("MOCK::BRIDGE_COVERED", state_dir=base_dir / "latch_a"),
    transport_factory=lambda _r, _t: tr_a,
)
tok_a = CancellationToken()
fired_a = {"done": False}
def _cb_a():
    if not fired_a["done"]:
        fired_a["done"] = True
        def _send():
            time.sleep(0.05)
            _deliver_sigint()
        threading.Thread(target=_send, daemon=True).start()

with SigintCancellationBridge(tok_a, stream=sys.stderr):
    try:
        SweepCallbackQueue().run_on_worker(
            SweepEngine(backend_a),
            plan_covered,
            base_dir / "runs_a",
            cancel_token=tok_a,
            on_xe_in_flight=_cb_a,
        )
        raise AssertionError("Expected MeasurementAbortedError for covered STOP_AFTER_CURVE")
    except MeasurementAbortedError as exc_a:
        assert exc_a.mode == CancelMode.STOP_AFTER_CURVE.value, exc_a.mode

assert "AB" not in cmds_a, cmds_a
(base_dir / "cmds_a.txt").write_text("\\n".join(cmds_a), encoding="utf-8")

# Part B: outer bridge(tok_outer) + nested inner SweepCallbackQueue(tok_inner).
def _make_1d_plan(name):
    return ExperimentPlan(
        name=name,
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=1.0, steps=11, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
            max_abs_current_by_role={"Force": 0.05, "Return": 0.05},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

emu_outer = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.10,
)
tr_outer = MockVisaTransport(emu_outer)
cmds_outer = []
orig_w_outer = tr_outer.write
def _w_outer(cmd):
    cmds_outer.append(cmd.strip().upper())
    orig_w_outer(cmd)
tr_outer.write = _w_outer  # type: ignore[method-assign]
backend_outer = E5270BBackend(
    "MOCK::BRIDGE_OUTER",
    safety_latch=SafetyLatch("MOCK::BRIDGE_OUTER", state_dir=base_dir / "latch_outer"),
    transport_factory=lambda _r, _t: tr_outer,
)

emu_inner = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.10,
)
tr_inner = MockVisaTransport(emu_inner)
cmds_inner = []
orig_w_inner = tr_inner.write
def _w_inner(cmd):
    cmds_inner.append(cmd.strip().upper())
    orig_w_inner(cmd)
tr_inner.write = _w_inner  # type: ignore[method-assign]
backend_inner = E5270BBackend(
    "MOCK::BRIDGE_INNER",
    safety_latch=SafetyLatch("MOCK::BRIDGE_INNER", state_dir=base_dir / "latch_inner"),
    transport_factory=lambda _r, _t: tr_inner,
)

tok_outer = CancellationToken()
tok_inner = CancellationToken()
outer_mode_after_first = []

def _inner_cb():
    def _send_first():
        time.sleep(0.08)
        _deliver_sigint()
    threading.Thread(target=_send_first, daemon=True).start()
    time.sleep(0.45)

def _outer_cb():
    try:
        SweepCallbackQueue().run_on_worker(
            SweepEngine(backend_inner),
            _make_1d_plan("nested_inner"),
            base_dir / "runs_inner",
            cancel_token=tok_inner,
            on_xe_in_flight=_inner_cb,
        )
        raise AssertionError("Expected MeasurementAbortedError from uncovered inner sweep")
    except MeasurementAbortedError as exc_in:
        assert exc_in.mode == CancelMode.ACTIVE_ABORT.value, exc_in.mode
    dl = time.monotonic() + 2.0
    while time.monotonic() < dl and tok_outer.mode == CancelMode.NONE:
        time.sleep(0.01)
    outer_mode_after_first.append(tok_outer.mode.value)
    assert tok_outer.mode == CancelMode.STOP_AFTER_CURVE, tok_outer.mode
    _deliver_sigint()

with SigintCancellationBridge(tok_outer, stream=sys.stderr):
    try:
        SweepCallbackQueue().run_on_worker(
            SweepEngine(backend_outer),
            _make_1d_plan("nested_outer"),
            base_dir / "runs_outer",
            cancel_token=tok_outer,
            on_xe_in_flight=_outer_cb,
        )
        raise AssertionError("Expected MeasurementAbortedError from outer sweep")
    except MeasurementAbortedError as exc_out:
        assert exc_out.mode == CancelMode.ACTIVE_ABORT.value, exc_out.mode

assert outer_mode_after_first == [CancelMode.STOP_AFTER_CURVE.value]
assert "AB" in cmds_inner, cmds_inner
assert "AB" in cmds_outer, cmds_outer
"""
    case_dir = tmp_path / "bridge_nested"
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(case_dir)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )

    assert SafetyLatch("MOCK::BRIDGE_COVERED", state_dir=case_dir / "latch_a").snapshot().state == (
        SafetyState.SAFE
    )
    rec_a = RunStore.recover(next((case_dir / "runs_a").iterdir()))
    assert rec_a.status_valid is True
    assert rec_a.shutdown_verified is True
    assert rec_a.status["state"] == "ABORTED"
    assert rec_a.status["error"] == "Aborted (STOP_AFTER_CURVE)"
    assert len(rec_a.dataframe) == 5

    for tag, latch_name, runs_name in (
        ("outer", "MOCK::BRIDGE_OUTER", "runs_outer"),
        ("inner", "MOCK::BRIDGE_INNER", "runs_inner"),
    ):
        assert SafetyLatch(latch_name, state_dir=case_dir / f"latch_{tag}").snapshot().state == (
            SafetyState.SAFE
        )
        rec = RunStore.recover(next((case_dir / runs_name).iterdir()))
        assert rec.status_valid is True
        assert rec.shutdown_verified is True
        assert rec.status["state"] == "ABORTED"
        assert rec.status["error"] == "Aborted (ACTIVE_ABORT)"
        assert rec.status["shutdown_report"]["confirmed_safe"] is True
        assert len(rec.dataframe) < 11


def test_transient_post_close_finalizing_failure_with_in_flight_hook_only_still_finalizes_failed(
    tmp_path, monkeypatch
):
    """Post-close provisional FINALIZING write failure still executes terminal FAILED write."""
    plan = ExperimentPlan(
        name="transient_post_close_fin",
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
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.04,
    )
    run_root = tmp_path / "runs"
    backend = E5270BBackend(
        "MOCK::TRANSIENT_HOOK_FIN",
        safety_latch=SafetyLatch("MOCK::TRANSIENT_HOOK_FIN", state_dir=tmp_path / "latch"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )

    orig_replace = os.replace
    failed_once = {"done": False}
    hook_released = {"ok": False}

    def _fail_once_on_post_close_finalizing(src, dst):
        dst_path = Path(dst)
        if dst_path.name == "status.json" and not failed_once["done"]:
            try:
                payload = Path(src).read_text(encoding="utf-8")
            except OSError:
                payload = ""
            if '"FINALIZING"' in payload:
                failed_once["done"] = True
                raise OSError("transient post-close status.json replace failure")
        return orig_replace(src, dst)

    def _slow_in_flight_hook():
        time.sleep(0.25)
        hook_released["ok"] = True

    monkeypatch.setattr(os, "replace", _fail_once_on_post_close_finalizing)

    with pytest.raises(
        StorageError, match="transient post-close status.json replace failure"
    ) as exc_info:
        SweepEngine(backend).run(plan, run_root, on_xe_in_flight=_slow_in_flight_hook)

    assert failed_once["done"] is True
    assert hook_released["ok"] is True
    assert backend.session.is_open is False
    assert backend.safety_latch.snapshot().state == SafetyState.SAFE

    run_dir = getattr(exc_info.value, "run_dir", None)
    assert run_dir is not None
    sd_rep = getattr(exc_info.value, "shutdown_report", None)
    assert sd_rep is not None and sd_rep.confirmed_safe is True

    rec = RunStore.recover(run_dir)
    assert rec.status_valid is True
    assert rec.shutdown_verified is True
    assert rec.status["state"] == "FAILED"
    assert "transient post-close status.json replace failure" in (rec.status.get("error") or "")
    assert rec.status["shutdown_report"]["confirmed_safe"] is True
    assert len(rec.dataframe) == 9


def test_connect_sigint_during_latch_binding_unwinds_new_session_without_closing_existing_owner(
    tmp_path, monkeypatch
):
    """BaseException during latch bind closes new session; duplicate connect leaves owner open."""
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    latch_dir = tmp_path / "latch"
    backend = E5270BBackend(
        "MOCK::CONN_SIGINT_BIND",
        safety_latch=SafetyLatch("MOCK::CONN_SIGINT_BIND", state_dir=latch_dir),
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )

    def _sigint_during_bind(_res, *, aliases=()):
        del aliases
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(backend.safety_latch, "bind_canonical_resource", _sigint_during_bind)
    with pytest.raises(KeyboardInterrupt):
        backend.connect()
    assert backend.session.is_open is False

    # Newly unwound session must allow a subsequent fresh backend to connect cleanly.
    backend_next = E5270BBackend(
        "MOCK::CONN_SIGINT_BIND",
        safety_latch=SafetyLatch("MOCK::CONN_SIGINT_BIND", state_dir=latch_dir),
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    backend_next.connect()
    assert backend_next.session.is_open is True
    backend_next.close()
    assert backend_next.session.is_open is False

    # Rejected duplicate connect() on an already-open session must leave the existing owner open.
    backend_dup = E5270BBackend(
        "MOCK::CONN_DUP_OPEN",
        safety_latch=SafetyLatch("MOCK::CONN_DUP_OPEN", state_dir=latch_dir),
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    backend_dup.connect()
    try:
        assert backend_dup.session.is_open is True
        with pytest.raises(ResourceBusyError):
            backend_dup.connect()
        assert backend_dup.session.is_open is True
    finally:
        backend_dup.close()


def test_sigint_before_final_completed_write_finalizes_failed_with_evidence_and_logging_handler(
    tmp_path, monkeypatch
):
    """SIGINT during final COMPLETED replace writes terminal FAILED for default_int, keeps log."""
    plan = ExperimentPlan(
        name="final_write_sigint",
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
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    orig_replace = os.replace

    for case in ("on_chunk", "on_xe_in_flight"):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.04,
        )
        tag = f"MOCK::FIN_SIGINT_{case.upper()}"
        backend = E5270BBackend(
            tag,
            safety_latch=SafetyLatch(tag, state_dir=tmp_path / f"latch_{case}"),
            transport_factory=lambda _r, _t, e=emu: MockVisaTransport(e),
        )
        fired = {"done": False}

        def _sigint_on_completed(src, dst, _fired=fired):
            if Path(dst).name == "status.json" and not _fired["done"]:
                try:
                    payload = Path(src).read_text(encoding="utf-8")
                except OSError:
                    payload = ""
                if '"COMPLETED"' in payload:
                    _fired["done"] = True
                    signal.raise_signal(signal.SIGINT)
            return orig_replace(src, dst)

        with monkeypatch.context() as mp:
            mp.setattr(os, "replace", _sigint_on_completed)
            prev_h = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, signal.default_int_handler)
            try:
                with pytest.raises(KeyboardInterrupt) as exc_info:
                    if case == "on_chunk":
                        SweepEngine(backend).run(
                            plan, tmp_path / f"runs_{case}", on_chunk=lambda _c: None
                        )
                    else:
                        SweepEngine(backend).run(
                            plan,
                            tmp_path / f"runs_{case}",
                            on_xe_in_flight=lambda: time.sleep(0.2),
                        )
            finally:
                signal.signal(signal.SIGINT, prev_h)

        assert fired["done"] is True
        assert backend.session.is_open is False
        assert backend.safety_latch.snapshot().state == SafetyState.SAFE
        run_dir = getattr(exc_info.value, "run_dir", None)
        assert run_dir is not None, case
        sd_rep = getattr(exc_info.value, "shutdown_report", None)
        assert sd_rep is not None and sd_rep.confirmed_safe is True, case
        rec = RunStore.recover(run_dir)
        assert rec.status_valid is True, case
        assert rec.shutdown_verified is True, case
        assert rec.status["state"] == "FAILED", case
        assert rec.status["shutdown_report"]["confirmed_safe"] is True, case
        assert len(rec.dataframe) == 9, case

    # Preserve logging-only non-raising custom handler semantics -> COMPLETED retained.
    emu_log = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_log = E5270BBackend(
        "MOCK::FIN_SIGINT_LOGGING",
        safety_latch=SafetyLatch("MOCK::FIN_SIGINT_LOGGING", state_dir=tmp_path / "latch_log"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu_log),
    )
    fired_log = {"done": False}
    handler_calls: list[int] = []

    def _sigint_on_completed_log(src, dst):
        if Path(dst).name == "status.json" and not fired_log["done"]:
            try:
                payload = Path(src).read_text(encoding="utf-8")
            except OSError:
                payload = ""
            if '"COMPLETED"' in payload:
                fired_log["done"] = True
                signal.raise_signal(signal.SIGINT)
        return orig_replace(src, dst)

    def _log_handler(signum, _frame):
        handler_calls.append(signum)

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _sigint_on_completed_log)
        prev_h = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _log_handler)
        try:
            res_log = SweepEngine(backend_log).run(
                plan, tmp_path / "runs_log", on_chunk=lambda _c: None
            )
        finally:
            signal.signal(signal.SIGINT, prev_h)

    assert fired_log["done"] is True
    assert handler_calls == [signal.SIGINT]
    assert res_log.final_state == "COMPLETED"
    rec_log = RunStore.recover(res_log.run_dir)
    assert rec_log.status_valid is True
    assert rec_log.shutdown_verified is True
    assert rec_log.status["state"] == "COMPLETED"
    assert len(rec_log.dataframe) == 9


def test_sigint_bridge_rejects_non_main_thread_cleanly_and_deduplicates_nested_same_token(tmp_path):
    """Non-main-thread bridge errors unwind cleanly; overlapping same-token bridges do not 2x."""
    child_code = """
import os
import signal
import sys
import threading
import time

from pyvar3.instruments.safety import (
    CancelMode,
    CancellationToken,
    SigintCancellationBridge,
)

def _deliver_sigint():
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

# (a) Non-main-thread entry raises ValueError without leaking hub subscription or threads.
tok = CancellationToken()
bg_errors = []

def _bg_try():
    bridge = SigintCancellationBridge(tok, stream=sys.stderr)
    try:
        bridge.__enter__()
    except BaseException as exc:
        bg_errors.append(type(exc).__name__)
    else:
        bridge.__exit__(None, None, None)

th = threading.Thread(target=_bg_try, daemon=True)
th.start()
th.join(timeout=5.0)
assert bg_errors == ["ValueError"], bg_errors

with SigintCancellationBridge(tok, stream=sys.stderr):
    _deliver_sigint()
    dl = time.monotonic() + 2.0
    while time.monotonic() < dl and tok.mode == CancelMode.NONE:
        time.sleep(0.01)
    time.sleep(0.05)
    assert tok.mode == CancelMode.STOP_AFTER_CURVE, tok.mode
    assert tok.is_active_abort is False

# (b) Nested bridges for the same token deduplicate 1st SIGINT and preserve 2nd escalation.
tok2 = CancellationToken()
with SigintCancellationBridge(tok2, stream=sys.stderr) as b_outer:
    try:
        b_outer.__enter__()
        raise AssertionError("Expected RuntimeError on same-instance re-entry")
    except RuntimeError:
        pass
    with SigintCancellationBridge(tok2, stream=sys.stderr):
        _deliver_sigint()
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl and tok2.mode == CancelMode.NONE:
            time.sleep(0.01)
        time.sleep(0.05)
        assert tok2.mode == CancelMode.STOP_AFTER_CURVE, tok2.mode
        assert tok2.is_active_abort is False
    # After inner bridge exits, outer bridge still escalates 2nd SIGINT -> ACTIVE_ABORT.
    _deliver_sigint()
    dl = time.monotonic() + 2.0
    while time.monotonic() < dl and not tok2.is_active_abort:
        time.sleep(0.01)
    assert tok2.mode == CancelMode.ACTIVE_ABORT, tok2.mode
"""
    del tmp_path
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )


def test_direct_sweep_custom_hard_exit_sigint_during_final_completed_write_leaves_finalizing(
    tmp_path, monkeypatch
):
    """Hard-exiting custom SIGINT during final COMPLETED replace leaves FINALIZING on disk."""
    for case in ("on_chunk", "on_xe_in_flight"):
        run_root = tmp_path / f"runs_{case}"
        latch_dir = tmp_path / f"latch_{case}"
        trace_path = tmp_path / f"trace_{case}.txt"
        child_script = f"""
import json
import os
import signal
import sys
import time
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

run_root = Path({str(run_root)!r})
latch_dir = Path({str(latch_dir)!r})
trace_path = Path({str(trace_path)!r})
case = {case!r}

def _log(msg):
    with trace_path.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\\n")
        fh.flush()

def _hard_exit_handler(signum, _frame):
    del signum
    dirs = sorted(p for p in run_root.iterdir() if p.is_dir())
    obs = "MISSING"
    if dirs:
        status_p = dirs[0] / "status.json"
        if status_p.is_file():
            obs = json.loads(status_p.read_text(encoding="utf-8")).get("state", "NONE")
    _log(f"HARD_EXIT_STATE:{{obs}}")
    os._exit(130)

signal.signal(signal.SIGINT, _hard_exit_handler)

plan = ExperimentPlan(
    name=f"hard_exit_{{case}}",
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
        max_abs_voltage_by_role={{"Force": 1.0, "Return": 1.0}},
        max_abs_current_by_role={{"Force": 0.02, "Return": 0.02}},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.04,
)
backend = E5270BBackend(
    f"MOCK::FIN_HARD_{{case.upper()}}",
    safety_latch=SafetyLatch(f"MOCK::FIN_HARD_{{case.upper()}}", state_dir=latch_dir),
    transport_factory=lambda _r, _t: MockVisaTransport(emu),
)
orig_replace = os.replace
fired = {{"done": False}}

def _sigint_on_completed(src, dst):
    if Path(dst).name == "status.json" and not fired["done"]:
        try:
            payload = Path(src).read_text(encoding="utf-8")
        except OSError:
            payload = ""
        if '"COMPLETED"' in payload:
            fired["done"] = True
            _log("FIRING_SIGINT_ON_COMPLETED")
            signal.raise_signal(signal.SIGINT)
    return orig_replace(src, dst)

os.replace = _sigint_on_completed
try:
    if case == "on_chunk":
        SweepEngine(backend).run(plan, run_root, on_chunk=lambda _c: None)
    else:
        SweepEngine(backend).run(plan, run_root, on_xe_in_flight=lambda: time.sleep(0.05))
finally:
    os.replace = orig_replace
"""
        proc = subprocess.run(
            [sys.executable, "-c", child_script],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=25.0,
            check=False,
        )
        assert proc.returncode == 130, (
            f"case={case} rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
        trace_lines = trace_path.read_text(encoding="utf-8").splitlines()
        assert "FIRING_SIGINT_ON_COMPLETED" in trace_lines, trace_lines
        assert "HARD_EXIT_STATE:FINALIZING" in trace_lines, trace_lines
        run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1, run_dirs
        rec = RunStore.recover(run_dirs[0])
        assert rec.status["state"] == "FINALIZING", rec.status
        assert rec.status_valid is False
        assert rec.shutdown_verified is True
        assert rec.status["shutdown_report"]["confirmed_safe"] is True
        assert len(rec.dataframe) == 9

    # Logging-only custom handler also observes FINALIZING on disk, then commits COMPLETED.
    plan_log = ExperimentPlan(
        name="final_write_sigint_log_obs",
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
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    run_obs = tmp_path / "runs_obs"
    emu_obs = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_obs = E5270BBackend(
        "MOCK::FIN_SIGINT_OBS",
        safety_latch=SafetyLatch("MOCK::FIN_SIGINT_OBS", state_dir=tmp_path / "latch_obs"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu_obs),
    )
    orig_replace = os.replace
    fired_obs = {"done": False}
    observed: list[tuple[int, str]] = []

    def _sigint_on_completed_obs(src, dst):
        if Path(dst).name == "status.json" and not fired_obs["done"]:
            try:
                payload = Path(src).read_text(encoding="utf-8")
            except OSError:
                payload = ""
            if '"COMPLETED"' in payload:
                fired_obs["done"] = True
                signal.raise_signal(signal.SIGINT)
        return orig_replace(src, dst)

    def _obs_handler(signum, _frame):
        dirs = sorted(p for p in run_obs.iterdir() if p.is_dir())
        state_seen = json.loads((dirs[0] / "status.json").read_text(encoding="utf-8"))["state"]
        observed.append((signum, state_seen))

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _sigint_on_completed_obs)
        prev_h = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _obs_handler)
        try:
            res_obs = SweepEngine(backend_obs).run(plan_log, run_obs, on_chunk=lambda _c: None)
        finally:
            signal.signal(signal.SIGINT, prev_h)

    assert fired_obs["done"] is True
    assert observed == [(signal.SIGINT, "FINALIZING")]
    assert res_obs.final_state == "COMPLETED"
    rec_obs = RunStore.recover(res_obs.run_dir)
    assert rec_obs.status["state"] == "COMPLETED"
    assert rec_obs.status_valid is True
    assert rec_obs.shutdown_verified is True
    assert len(rec_obs.dataframe) == 9


def test_sigint_wakeup_hub_unwinds_fd_and_watcher_on_base_exception_during_thread_start(
    monkeypatch,
):
    """BaseException after watcher thread launch unwinds wakeup_fd, watcher thread, and refcount."""
    from pyvar3.instruments.safety import _SIGINT_WAKEUP_HUB

    prev_wakeup = signal.set_wakeup_fd(-1)
    assert prev_wakeup == -1
    assert _SIGINT_WAKEUP_HUB._refcount == 0

    orig_start = threading.Thread.start
    launched: list[threading.Thread] = []

    def _inject_ki_after_launch(self):
        if self.name == "pyvar3-sigint-wakeup-hub":
            orig_start(self)
            launched.append(self)
            raise KeyboardInterrupt("injected after watcher start")
        return orig_start(self)

    with monkeypatch.context() as mp:
        mp.setattr(threading.Thread, "start", _inject_ki_after_launch)
        with pytest.raises(KeyboardInterrupt, match="injected after watcher start"):
            _SIGINT_WAKEUP_HUB.subscribe(lambda: None)

    assert len(launched) == 1
    assert not launched[0].is_alive()
    assert _SIGINT_WAKEUP_HUB._refcount == 0
    assert _SIGINT_WAKEUP_HUB._subscribers == []
    assert _SIGINT_WAKEUP_HUB._thread is None
    assert _SIGINT_WAKEUP_HUB._c_wakeup_live is False
    assert _SIGINT_WAKEUP_HUB._r_fd is None
    assert _SIGINT_WAKEUP_HUB._w_fd is None
    assert _SIGINT_WAKEUP_HUB._r_sock is None
    assert _SIGINT_WAKEUP_HUB._w_sock is None
    assert signal.set_wakeup_fd(-1) == -1

    sub_id, _ = _SIGINT_WAKEUP_HUB.subscribe(lambda: None)
    try:
        assert _SIGINT_WAKEUP_HUB._refcount == 1
    finally:
        _SIGINT_WAKEUP_HUB.unsubscribe(sub_id)
    assert _SIGINT_WAKEUP_HUB._refcount == 0


def test_sigint_bridge_thread_start_oserror_propagates_without_masking_runtime_error(monkeypatch):
    """Bridge cleanup never joins unstarted threads or masks startup OSError with RuntimeError."""
    from pyvar3.instruments.safety import SigintCancellationBridge

    orig_start = threading.Thread.start

    def _fail_diag(self):
        if self.name == "pyvar3-sigint-stderr":
            raise OSError("diag start failed")
        return orig_start(self)

    token = CancellationToken()
    bridge = SigintCancellationBridge(token, stream=sys.stderr)
    with monkeypatch.context() as mp:
        mp.setattr(threading.Thread, "start", _fail_diag)
        with pytest.raises(OSError, match="diag start failed"):
            bridge.__enter__()

    assert bridge._diag_thread is None
    assert bridge._listener_thread is None
    assert bridge._diag_queue is None
    assert bridge._listener_queue is None
    assert bridge._sub_id is None
    assert bridge._prev_handler is None
    assert bridge._token_registered is False

    started_diag: list[threading.Thread] = []

    def _fail_listener(self):
        if self.name == "pyvar3-sigint-stderr":
            orig_start(self)
            started_diag.append(self)
            return None
        if self.name == "pyvar3-sigint-listeners":
            raise OSError("listener start failed")
        return orig_start(self)

    with monkeypatch.context() as mp:
        mp.setattr(threading.Thread, "start", _fail_listener)
        with pytest.raises(OSError, match="listener start failed"):
            bridge.__enter__()

    assert len(started_diag) == 1
    assert not started_diag[0].is_alive()
    assert bridge._diag_thread is None
    assert bridge._listener_thread is None
    assert bridge._diag_queue is None
    assert bridge._listener_queue is None
    assert bridge._sub_id is None
    assert bridge._prev_handler is None
    assert bridge._token_registered is False

    with bridge:
        pass
    assert bridge._sub_id is None


def test_failed_corrective_write_after_sigint_never_leaves_archive_completed(
    tmp_path, monkeypatch
):
    """Corrective FAILED/FINALIZING failure after SIGINT never leaves status as COMPLETED."""
    plan = ExperimentPlan(
        name="failed_corrective_sigint",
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
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    orig_replace = os.replace

    # (a) Default handler: SIGINT during COMPLETED write + one-shot failure on corrective FAILED.
    emu_a = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_a = E5270BBackend(
        "MOCK::CORR_FAIL_DEFAULT",
        safety_latch=SafetyLatch("MOCK::CORR_FAIL_DEFAULT", state_dir=tmp_path / "latch_a"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu_a),
    )
    fired_a = {"sigint": False, "fail_failed": False}

    def _replace_a(src, dst):
        if Path(dst).name == "status.json":
            try:
                payload = Path(src).read_text(encoding="utf-8")
            except OSError:
                payload = ""
            if '"COMPLETED"' in payload and not fired_a["sigint"]:
                fired_a["sigint"] = True
                signal.raise_signal(signal.SIGINT)
            if '"FAILED"' in payload and not fired_a["fail_failed"]:
                fired_a["fail_failed"] = True
                raise OSError("transient corrective FAILED error")
        return orig_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _replace_a)
        prev_h = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with pytest.raises(KeyboardInterrupt) as exc_a:
                SweepEngine(backend_a).run(plan, tmp_path / "runs_a")
        finally:
            signal.signal(signal.SIGINT, prev_h)

    assert fired_a == {"sigint": True, "fail_failed": True}
    run_dir_a = getattr(exc_a.value, "run_dir", None)
    assert run_dir_a is not None
    sd_a = getattr(exc_a.value, "shutdown_report", None)
    assert sd_a is not None and sd_a.confirmed_safe is True
    notes_a = getattr(exc_a.value, "__notes__", [])
    assert any("RunStore finalization also failed" in n for n in notes_a), notes_a
    rec_a = RunStore.recover(run_dir_a)
    assert rec_a.status["state"] == "FINALIZING", rec_a.status
    assert rec_a.status_valid is False
    assert rec_a.shutdown_verified is True
    assert len(rec_a.dataframe) == 9
    assert cli_main(["recover", str(run_dir_a)]) == 2

    # (b) Default handler: teardown SIGINT during FINALIZING + corrective FAILED error.
    emu_b = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_b = E5270BBackend(
        "MOCK::CORR_FAIL_TEARDOWN",
        safety_latch=SafetyLatch("MOCK::CORR_FAIL_TEARDOWN", state_dir=tmp_path / "latch_b"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu_b),
    )
    fired_b = {"sigint": False, "fail_failed": False}

    def _replace_b(src, dst):
        if Path(dst).name == "status.json":
            try:
                payload = Path(src).read_text(encoding="utf-8")
            except OSError:
                payload = ""
            if '"FINALIZING"' in payload and not fired_b["sigint"]:
                fired_b["sigint"] = True
                signal.raise_signal(signal.SIGINT)
            if '"FAILED"' in payload and fired_b["sigint"] and not fired_b["fail_failed"]:
                fired_b["fail_failed"] = True
                raise OSError("transient teardown FAILED error")
        return orig_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _replace_b)
        prev_h = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with pytest.raises(StorageError, match="transient teardown FAILED error") as exc_b:
                SweepEngine(backend_b).run(plan, tmp_path / "runs_b")
        finally:
            signal.signal(signal.SIGINT, prev_h)

    assert fired_b == {"sigint": True, "fail_failed": True}
    assert getattr(exc_b.value, "teardown_interrupted", False) is True
    run_dir_b = getattr(exc_b.value, "run_dir", None)
    assert run_dir_b is not None
    rec_b = RunStore.recover(run_dir_b)
    assert rec_b.status["state"] == "FINALIZING", rec_b.status
    assert rec_b.status_valid is False
    assert rec_b.shutdown_verified is True
    assert len(rec_b.dataframe) == 9
    assert cli_main(["recover", str(run_dir_b)]) == 2

    # (c) Custom hard-exiting handler still executes and leaves FINALIZING even if post-write fails.
    run_c = tmp_path / "runs_c"
    latch_c = tmp_path / "latch_c"
    trace_c = tmp_path / "trace_c.txt"
    child_c = f"""
import json
import os
import signal
import sys
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

run_root = Path({str(run_c)!r})
latch_dir = Path({str(latch_c)!r})
trace_path = Path({str(trace_c)!r})

def _hard_exit(signum, _frame):
    del signum
    dirs = sorted(p for p in run_root.iterdir() if p.is_dir())
    obs = json.loads((dirs[0] / "status.json").read_text(encoding="utf-8")).get("state", "NONE")
    trace_path.write_text(f"CUSTOM_EXIT:{{obs}}\\n", encoding="utf-8")
    os._exit(130)

signal.signal(signal.SIGINT, _hard_exit)
plan = ExperimentPlan(
    name="corr_fail_custom",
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
        max_abs_voltage_by_role={{"Force": 1.0, "Return": 1.0}},
        max_abs_current_by_role={{"Force": 0.02, "Return": 0.02}},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
backend = E5270BBackend(
    "MOCK::CORR_FAIL_CUSTOM",
    safety_latch=SafetyLatch("MOCK::CORR_FAIL_CUSTOM", state_dir=latch_dir),
    transport_factory=lambda _r, _t: MockVisaTransport(emu),
)
orig_replace = os.replace
state = {{"fin_count": 0, "sigint": False}}

def _replace_c(src, dst):
    if Path(dst).name == "status.json":
        try:
            payload = Path(src).read_text(encoding="utf-8")
        except OSError:
            payload = ""
        if '"FINALIZING"' in payload:
            state["fin_count"] += 1
            if state["fin_count"] >= 2:
                raise OSError("unexpected corrective FINALIZING error")
        if '"COMPLETED"' in payload and not state["sigint"]:
            state["sigint"] = True
            signal.raise_signal(signal.SIGINT)
    return orig_replace(src, dst)

os.replace = _replace_c
SweepEngine(backend).run(plan, run_root)
"""
    proc_c = subprocess.run(
        [sys.executable, "-c", child_c],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc_c.returncode == 130, (
        f"rc={proc_c.returncode} stdout={proc_c.stdout!r} stderr={proc_c.stderr!r}"
    )
    assert trace_c.read_text(encoding="utf-8").strip() == "CUSTOM_EXIT:FINALIZING"
    dirs_c = [p for p in run_c.iterdir() if p.is_dir()]
    assert len(dirs_c) == 1
    rec_c = RunStore.recover(dirs_c[0])
    assert rec_c.status["state"] == "FINALIZING", rec_c.status
    assert rec_c.status_valid is False
    assert rec_c.shutdown_verified is True
    assert len(rec_c.dataframe) == 9
    assert cli_main(["recover", str(dirs_c[0])]) == 2


def test_second_sigint_during_post_replay_completed_commit_is_not_swallowed(tmp_path):
    """A second real SIGINT sent after custom replay returns is not swallowed on COMPLETED."""
    run_root = tmp_path / "runs"
    latch_dir = tmp_path / "latch"
    trace_path = tmp_path / "trace.txt"
    child_code = f"""
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

run_root = Path({str(run_root)!r})
latch_dir = Path({str(latch_dir)!r})
trace_path = Path({str(trace_path)!r})
hook_done = threading.Event()
close_done = {{"done": False}}
armed_second = {{"ready": False}}
fired = {{"first": False, "second": False}}
calls = {{"n": 0}}

def _log(msg):
    with trace_path.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\\n")
        fh.flush()

def _handler(signum, _frame):
    del signum
    calls["n"] += 1
    dirs = sorted(p for p in run_root.iterdir() if p.is_dir())
    obs = json.loads((dirs[0] / "status.json").read_text(encoding="utf-8")).get("state", "NONE")
    if calls["n"] == 1:
        _log(f"FIRST_HANDLER_SAW:{{obs}}")
        armed_second["ready"] = True
        return
    _log(f"SECOND_HANDLER_EXIT:{{obs}}")
    os._exit(130)

signal.signal(signal.SIGINT, _handler)
plan = ExperimentPlan(
    name="second_sigint_post_replay",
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
        max_abs_voltage_by_role={{"Force": 1.0, "Return": 1.0}},
        max_abs_current_by_role={{"Force": 0.02, "Return": 0.02}},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.04,
)
tr = MockVisaTransport(emu)
orig_close = tr.close

def _watch_close():
    orig_close()
    close_done["done"] = True

tr.close = _watch_close  # type: ignore[method-assign]
backend = E5270BBackend(
    "MOCK::SECOND_SIGINT_REPLAY",
    safety_latch=SafetyLatch("MOCK::SECOND_SIGINT_REPLAY", state_dir=latch_dir),
    transport_factory=lambda _r, _t: tr,
)

orig_join = threading.Thread.join

def _hook_join_sigint_1(self, timeout=None):
    if close_done["done"] and self.name == "pyvar3-in-flight-hook" and not fired["first"]:
        fired["first"] = True
        hook_done.set()
        _log("FIRING_FIRST_SIGINT_TEARDOWN")
        signal.raise_signal(signal.SIGINT)
    return orig_join(self, timeout=timeout)

orig_replace = os.replace

def _completed_replace_sigint_2(src, dst):
    if (
        armed_second["ready"]
        and Path(dst).name == "status.json"
        and not fired["second"]
    ):
        try:
            payload = Path(src).read_text(encoding="utf-8")
        except OSError:
            payload = ""
        if '"COMPLETED"' in payload:
            fired["second"] = True
            _log("FIRING_SECOND_SIGINT_ON_COMPLETED")
            signal.raise_signal(signal.SIGINT)
    return orig_replace(src, dst)

threading.Thread.join = _hook_join_sigint_1  # type: ignore[method-assign]
os.replace = _completed_replace_sigint_2
SweepEngine(backend).run(plan, run_root, on_xe_in_flight=lambda: time.sleep(0.05))
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 130, (
        f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "FIRING_FIRST_SIGINT_TEARDOWN",
        "FIRST_HANDLER_SAW:FINALIZING",
        "FIRING_SECOND_SIGINT_ON_COMPLETED",
        "SECOND_HANDLER_EXIT:FINALIZING",
    ], lines
    run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    rec = RunStore.recover(run_dirs[0])
    assert rec.status["state"] == "FINALIZING", rec.status
    assert rec.status_valid is False
    assert rec.shutdown_verified is True
    assert rec.status["shutdown_report"]["confirmed_safe"] is True
    assert len(rec.dataframe) == 9


def test_sigint_between_hub_launch_and_subscription_unwinds_cleanly_for_fresh_bridge():
    """SIGINT after _start_locked() or subscribe() returns leaves zero orphans and graceful 1st."""
    child_code = """
import os
import signal
import sys
import threading
import time

from pyvar3.instruments.safety import (
    _SIGINT_WAKEUP_HUB,
    CancelMode,
    CancellationToken,
    SigintCancellationBridge,
)

def _deliver_sigint():
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

def _assert_hub_clean():
    assert signal.set_wakeup_fd(-1) == -1
    assert not any(
        t.name == "pyvar3-sigint-wakeup-hub" and t.is_alive()
        for t in threading.enumerate()
    )
    assert _SIGINT_WAKEUP_HUB._refcount == 0
    assert _SIGINT_WAKEUP_HUB._subscribers == []
    assert _SIGINT_WAKEUP_HUB._thread is None
    assert _SIGINT_WAKEUP_HUB._c_wakeup_live is False
    assert _SIGINT_WAKEUP_HUB._r_fd is None
    assert _SIGINT_WAKEUP_HUB._w_fd is None
    assert _SIGINT_WAKEUP_HUB._r_sock is None
    assert _SIGINT_WAKEUP_HUB._w_sock is None

_assert_hub_clean()

# (a) Deliver real SIGINT immediately after _start_locked() returns before subscribe finishes.
orig_start_locked = _SIGINT_WAKEUP_HUB._start_locked
fired_a = {"done": False}

def _sigint_after_start_locked():
    orig_start_locked()
    if not fired_a["done"]:
        fired_a["done"] = True
        _deliver_sigint()

_SIGINT_WAKEUP_HUB._start_locked = _sigint_after_start_locked
try:
    b1 = SigintCancellationBridge(CancellationToken(), stream=sys.stderr)
    try:
        b1.__enter__()
        raise AssertionError("Expected KeyboardInterrupt after _start_locked")
    except KeyboardInterrupt:
        pass
finally:
    _SIGINT_WAKEUP_HUB._start_locked = orig_start_locked

assert fired_a["done"] is True
assert b1._sub_id is None
assert b1._diag_thread is None
assert b1._listener_thread is None
_assert_hub_clean()

# (b) Deliver real SIGINT immediately after subscribe() returns before signal.signal().
orig_subscribe = _SIGINT_WAKEUP_HUB.subscribe
fired_b = {"done": False}

def _sigint_after_subscribe(callback, *, on_subscribed=None):
    res = orig_subscribe(callback, on_subscribed=on_subscribed)
    if not fired_b["done"]:
        fired_b["done"] = True
        _deliver_sigint()
    return res

_SIGINT_WAKEUP_HUB.subscribe = _sigint_after_subscribe
try:
    b2 = SigintCancellationBridge(CancellationToken(), stream=sys.stderr)
    try:
        b2.__enter__()
        raise AssertionError("Expected KeyboardInterrupt after subscribe")
    except KeyboardInterrupt:
        pass
finally:
    _SIGINT_WAKEUP_HUB.subscribe = orig_subscribe

assert fired_b["done"] is True
assert b2._sub_id is None
assert b2._diag_thread is None
assert b2._listener_thread is None
_assert_hub_clean()

# (c) Fresh bridge + token: 1st real SIGINT is graceful STOP_AFTER_CURVE, 2nd is ACTIVE_ABORT.
tok = CancellationToken()
with SigintCancellationBridge(tok, stream=sys.stderr):
    _deliver_sigint()
    dl = time.monotonic() + 2.0
    while time.monotonic() < dl and tok.mode == CancelMode.NONE:
        time.sleep(0.01)
    time.sleep(0.05)
    assert tok.mode == CancelMode.STOP_AFTER_CURVE, tok.mode
    assert tok.is_active_abort is False

    _deliver_sigint()
    dl = time.monotonic() + 2.0
    while time.monotonic() < dl and not tok.is_active_abort:
        time.sleep(0.01)
    assert tok.mode == CancelMode.ACTIVE_ABORT, tok.mode

_assert_hub_clean()
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )


def test_post_rename_completed_interrupt_and_dir_fsync_error_preserve_completed_consistently(
    tmp_path, monkeypatch
):
    """Post-rename COMPLETED SIGINT or dir-fsync OSError preserves COMPLETED consistently."""
    import pyvar3.storage.run_store as run_store_mod

    plan = ExperimentPlan(
        name="post_rename_commit_consistency",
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
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    orig_replace = os.replace

    for inject_follow_up in (False, True):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tag = f"MOCK::POST_RENAME_{int(inject_follow_up)}"
        backend = E5270BBackend(
            tag,
            safety_latch=SafetyLatch(tag, state_dir=tmp_path / f"latch_{int(inject_follow_up)}"),
            transport_factory=lambda _r, _t, e=emu: MockVisaTransport(e),
        )
        state = {"renamed": False, "downgrades": 0}

        def _sigint_after_rename(src, dst, _s=state, _fail=inject_follow_up):
            if Path(dst).name == "status.json":
                try:
                    payload = Path(src).read_text(encoding="utf-8")
                except OSError:
                    payload = ""
                if _s["renamed"]:
                    _s["downgrades"] += 1
                    if _fail:
                        raise OSError("transient follow-up replace failure")
                if '"COMPLETED"' in payload and not _s["renamed"]:
                    res = orig_replace(src, dst)
                    _s["renamed"] = True
                    signal.raise_signal(signal.SIGINT)
                    return res
            return orig_replace(src, dst)

        with monkeypatch.context() as mp:
            mp.setattr(os, "replace", _sigint_after_rename)
            prev_h = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, signal.default_int_handler)
            try:
                with pytest.raises(KeyboardInterrupt) as exc_info:
                    SweepEngine(backend).run(plan, tmp_path / f"runs_{int(inject_follow_up)}")
            finally:
                signal.signal(signal.SIGINT, prev_h)

        assert state == {"renamed": True, "downgrades": 0}, state
        exc = exc_info.value
        assert getattr(exc, "post_commit_interrupt", False) is True
        assert getattr(exc, "final_state", None) == "COMPLETED"
        run_dir = getattr(exc, "run_dir", None)
        assert run_dir is not None
        sd_rep = getattr(exc, "shutdown_report", None)
        assert sd_rep is not None and sd_rep.confirmed_safe is True
        notes = getattr(exc, "__notes__", [])
        assert any("already committed as COMPLETED" in n for n in notes), notes
        rec = RunStore.recover(run_dir)
        assert rec.status["state"] == "COMPLETED", rec.status
        assert rec.status_valid is True
        assert rec.shutdown_verified is True
        assert len(rec.dataframe) == 9
        assert cli_main(["recover", str(run_dir)]) == 0

    # Post-rename directory fsync OSError also preserves COMPLETED while raising StorageError.
    emu_fs = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_fs = E5270BBackend(
        "MOCK::POST_RENAME_FSYNC",
        safety_latch=SafetyLatch("MOCK::POST_RENAME_FSYNC", state_dir=tmp_path / "latch_fsync"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu_fs),
    )
    orig_fsync_dir = run_store_mod._fsync_directory
    fsync_state = {"failed": False}

    def _fail_post_completed_dir_fsync(directory):
        status_p = Path(directory) / "status.json"
        if not fsync_state["failed"] and status_p.is_file():
            try:
                if json.loads(status_p.read_text(encoding="utf-8")).get("state") == "COMPLETED":
                    fsync_state["failed"] = True
                    raise OSError(errno.EIO, "post-rename dir fsync failed")
            except ValueError:
                pass
        return orig_fsync_dir(directory)

    with monkeypatch.context() as mp:
        mp.setattr(run_store_mod, "_fsync_directory", _fail_post_completed_dir_fsync)
        with pytest.raises(StorageError, match="post-rename dir fsync failed") as exc_fs:
            SweepEngine(backend_fs).run(plan, tmp_path / "runs_fsync")

    assert fsync_state["failed"] is True
    fs_err = exc_fs.value
    assert getattr(fs_err, "post_commit_durability_error", False) is True
    assert getattr(fs_err, "final_state", None) == "COMPLETED"
    run_dir_fs = getattr(fs_err, "run_dir", None)
    assert run_dir_fs is not None
    sd_fs = getattr(fs_err, "shutdown_report", None)
    assert sd_fs is not None and sd_fs.confirmed_safe is True
    notes_fs = getattr(fs_err, "__notes__", [])
    assert any("atomically renamed on disk" in n for n in notes_fs), notes_fs
    rec_fs = RunStore.recover(run_dir_fs)
    assert rec_fs.status["state"] == "COMPLETED", rec_fs.status
    assert rec_fs.status_valid is True
    assert rec_fs.shutdown_verified is True
    assert len(rec_fs.dataframe) == 9


def test_second_sigint_during_corrective_failed_write_is_replayed_after_failed_checkpoint(
    tmp_path, monkeypatch
):
    """2nd SIGINT during corrective FAILED write is replayed (never dropped or overwriting #1)."""
    plan = ExperimentPlan(
        name="second_sigint_corrective_failed",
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
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    orig_replace = os.replace

    # (a) With & without observer: handler #1 installs handler #2 & raises KI("first");
    # handler #2 sees 2nd SIGINT on FAILED replace & returns normally -> KI("first") preserved.
    for with_obs in (False, True):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tag = f"MOCK::REPLAY2_{int(with_obs)}"
        backend = E5270BBackend(
            tag,
            safety_latch=SafetyLatch(tag, state_dir=tmp_path / f"latch_a_{int(with_obs)}"),
            transport_factory=lambda _r, _t, e=emu: MockVisaTransport(e),
        )
        h2_calls: list[int] = []
        fired = {"sig1": False, "sig2": False}

        def _handler_2(signum, _frame, _calls=h2_calls):
            _calls.append(signum)

        def _handler_1(signum, _frame, _h2=_handler_2):
            del signum
            signal.signal(signal.SIGINT, _h2)
            raise KeyboardInterrupt("first handler interrupt")

        def _replace_2sig(src, dst, _f=fired):
            if Path(dst).name == "status.json":
                try:
                    payload = Path(src).read_text(encoding="utf-8")
                except OSError:
                    payload = ""
                if '"COMPLETED"' in payload and not _f["sig1"]:
                    _f["sig1"] = True
                    signal.raise_signal(signal.SIGINT)
                if '"FAILED"' in payload and _f["sig1"] and not _f["sig2"]:
                    _f["sig2"] = True
                    signal.raise_signal(signal.SIGINT)
            return orig_replace(src, dst)

        with monkeypatch.context() as mp:
            mp.setattr(os, "replace", _replace_2sig)
            prev_h = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _handler_1)
            try:
                with pytest.raises(KeyboardInterrupt, match="first handler interrupt") as exc_i:
                    if with_obs:
                        SweepEngine(backend).run(
                            plan,
                            tmp_path / f"runs_a_{int(with_obs)}",
                            on_chunk=lambda _c: None,
                        )
                    else:
                        SweepEngine(backend).run(plan, tmp_path / f"runs_a_{int(with_obs)}")
            finally:
                signal.signal(signal.SIGINT, prev_h)

        assert fired == {"sig1": True, "sig2": True}, fired
        assert h2_calls == [signal.SIGINT], h2_calls
        run_dir = getattr(exc_i.value, "run_dir", None)
        assert run_dir is not None
        rec = RunStore.recover(run_dir)
        assert rec.status["state"] == "FAILED", rec.status
        assert rec.status_valid is True
        assert rec.shutdown_verified is True
        assert len(rec.dataframe) == 9

    # (b) Subprocess with handler #2 calling os._exit(130) after FAILED checkpoint commits.
    for case in ("no_obs", "on_chunk"):
        run_root = tmp_path / f"runs_b_{case}"
        latch_dir = tmp_path / f"latch_b_{case}"
        trace_path = tmp_path / f"trace_b_{case}.txt"
        child_script = f"""
import json
import os
import signal
import sys
from pathlib import Path

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import SafetyLatch
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

run_root = Path({str(run_root)!r})
latch_dir = Path({str(latch_dir)!r})
trace_path = Path({str(trace_path)!r})
case = {case!r}

def _log(msg):
    with trace_path.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\\n")
        fh.flush()

def _handler_2(signum, _frame):
    del signum
    dirs = sorted(p for p in run_root.iterdir() if p.is_dir())
    obs = json.loads((dirs[0] / "status.json").read_text(encoding="utf-8")).get("state", "NONE")
    _log(f"SECOND_HANDLER_EXIT:{{obs}}")
    os._exit(130)

def _handler_1(signum, _frame):
    del signum
    _log("FIRST_HANDLER_RAISE")
    signal.signal(signal.SIGINT, _handler_2)
    raise KeyboardInterrupt("first custom raise")

signal.signal(signal.SIGINT, _handler_1)
plan = ExperimentPlan(
    name=f"exit2_{{case}}",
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
        max_abs_voltage_by_role={{"Force": 1.0, "Return": 1.0}},
        max_abs_current_by_role={{"Force": 0.02, "Return": 0.02}},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
backend = E5270BBackend(
    f"MOCK::EXIT2_{{case.upper()}}",
    safety_latch=SafetyLatch(f"MOCK::EXIT2_{{case.upper()}}", state_dir=latch_dir),
    transport_factory=lambda _r, _t: MockVisaTransport(emu),
)
orig_replace = os.replace
fired = {{"sig1": False, "sig2": False}}

def _replace(src, dst):
    if Path(dst).name == "status.json":
        try:
            payload = Path(src).read_text(encoding="utf-8")
        except OSError:
            payload = ""
        if '"COMPLETED"' in payload and not fired["sig1"]:
            fired["sig1"] = True
            signal.raise_signal(signal.SIGINT)
        if '"FAILED"' in payload and fired["sig1"] and not fired["sig2"]:
            fired["sig2"] = True
            signal.raise_signal(signal.SIGINT)
    return orig_replace(src, dst)

os.replace = _replace
if case == "on_chunk":
    SweepEngine(backend).run(plan, run_root, on_chunk=lambda _c: None)
else:
    SweepEngine(backend).run(plan, run_root)
"""
        proc = subprocess.run(
            [sys.executable, "-c", child_script],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=25.0,
            check=False,
        )
        assert proc.returncode == 130, (
            f"case={case} rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
        lines = trace_path.read_text(encoding="utf-8").splitlines()
        assert lines == ["FIRST_HANDLER_RAISE", "SECOND_HANDLER_EXIT:FAILED"], lines
        dirs = [p for p in run_root.iterdir() if p.is_dir()]
        assert len(dirs) == 1
        rec = RunStore.recover(dirs[0])
        assert rec.status["state"] == "FAILED", rec.status
        assert rec.status_valid is True
        assert rec.shutdown_verified is True
        assert len(rec.dataframe) == 9


def test_sigint_during_hub_pipe_and_wakeup_fd_acquisition_preserves_preexisting_fd():
    """SIGINT during pipe/socketpair or set_wakeup_fd acquisition restores prior wakeup fd."""
    child_code = """
import errno
import os
import signal
import socket
import sys
import threading
import time

from pyvar3.instruments.safety import (
    _SIGINT_WAKEUP_HUB,
    CancelMode,
    CancellationToken,
    SigintCancellationBridge,
)

def _deliver_sigint():
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

pre_r_fd = None
pre_w_fd = None
pre_r_sock = None
pre_w_sock = None
if os.name == "nt":
    pre_r_sock, pre_w_sock = socket.socketpair()
    pre_w_sock.setblocking(False)
    pre_w = pre_w_sock.fileno()
else:
    pre_r_fd, pre_w_fd = os.pipe()
    os.set_blocking(pre_w_fd, False)
    pre_w = pre_w_fd

try:
    signal.set_wakeup_fd(pre_w, warn_on_full_buffer=False)

    def _assert_clean_and_preexisting():
        cur_w = signal.set_wakeup_fd(pre_w, warn_on_full_buffer=False)
        assert cur_w == pre_w, (cur_w, pre_w)
        if os.name == "nt":
            assert pre_w_sock.fileno() == pre_w
        else:
            assert os.fstat(pre_w) is not None
        assert not any(
            t.name == "pyvar3-sigint-wakeup-hub" and t.is_alive()
            for t in threading.enumerate()
        )
        assert _SIGINT_WAKEUP_HUB._refcount == 0
        assert _SIGINT_WAKEUP_HUB._subscribers == []
        assert _SIGINT_WAKEUP_HUB._thread is None
        assert _SIGINT_WAKEUP_HUB._c_wakeup_live is False
        assert _SIGINT_WAKEUP_HUB._r_fd is None
        assert _SIGINT_WAKEUP_HUB._w_fd is None
        assert _SIGINT_WAKEUP_HUB._r_sock is None
        assert _SIGINT_WAKEUP_HUB._w_sock is None

    # (a) Interrupt right after os.pipe() / socket.socketpair() before hub records descriptors.
    if os.name == "nt":
        orig_pair = socket.socketpair
        created_socks = []
        fired_a = {"done": False}

        def _pair_and_sigint():
            rs, ws = orig_pair()
            created_socks.extend((rs, ws))
            if not fired_a["done"]:
                fired_a["done"] = True
                _deliver_sigint()
            return rs, ws

        socket.socketpair = _pair_and_sigint
        try:
            try:
                SigintCancellationBridge(CancellationToken(), stream=sys.stderr).__enter__()
                raise AssertionError("Expected KeyboardInterrupt after socketpair")
            except KeyboardInterrupt:
                pass
        finally:
            socket.socketpair = orig_pair
        assert fired_a["done"] is True
        assert all(s.fileno() == -1 for s in created_socks), created_socks
    else:
        orig_pipe = os.pipe
        created_fds = []
        fired_a = {"done": False}

        def _pipe_and_sigint():
            rf, wf = orig_pipe()
            created_fds.extend((rf, wf))
            if not fired_a["done"]:
                fired_a["done"] = True
                _deliver_sigint()
            return rf, wf

        os.pipe = _pipe_and_sigint
        try:
            try:
                SigintCancellationBridge(CancellationToken(), stream=sys.stderr).__enter__()
                raise AssertionError("Expected KeyboardInterrupt after os.pipe")
            except KeyboardInterrupt:
                pass
        finally:
            os.pipe = orig_pipe
        assert fired_a["done"] is True
        for fd in created_fds:
            try:
                os.fstat(fd)
                raise AssertionError(f"Leaked fd {fd}")
            except OSError as exc:
                assert exc.errno == errno.EBADF, exc

    _assert_clean_and_preexisting()

    # (b) Interrupt right after signal.set_wakeup_fd() returns before _c_wakeup_live is set.
    orig_set_wakeup = signal.set_wakeup_fd
    fired_b = {"done": False}

    def _wakeup_and_sigint(fd, *args, **kwargs):
        prev = orig_set_wakeup(fd, *args, **kwargs)
        if fd not in (-1, pre_w) and not fired_b["done"]:
            fired_b["done"] = True
            _deliver_sigint()
        return prev

    signal.set_wakeup_fd = _wakeup_and_sigint
    try:
        try:
            SigintCancellationBridge(CancellationToken(), stream=sys.stderr).__enter__()
            raise AssertionError("Expected KeyboardInterrupt after set_wakeup_fd")
        except KeyboardInterrupt:
            pass
    finally:
        signal.set_wakeup_fd = orig_set_wakeup

    assert fired_b["done"] is True
    _assert_clean_and_preexisting()

    # (c) Fresh bridge uses STOP_AFTER_CURVE on 1st real SIGINT and restores pre_w on exit.
    tok = CancellationToken()
    with SigintCancellationBridge(tok, stream=sys.stderr):
        _deliver_sigint()
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl and tok.mode == CancelMode.NONE:
            time.sleep(0.01)
        time.sleep(0.05)
        assert tok.mode == CancelMode.STOP_AFTER_CURVE, tok.mode
        assert tok.is_active_abort is False

        _deliver_sigint()
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl and not tok.is_active_abort:
            time.sleep(0.01)
        assert tok.mode == CancelMode.ACTIVE_ABORT, tok.mode

    _assert_clean_and_preexisting()
finally:
    signal.set_wakeup_fd(-1)
    for sock in (pre_r_sock, pre_w_sock):
        if sock is not None:
            sock.close()
    for fd in (pre_r_fd, pre_w_fd):
        if fd is not None:
            os.close(fd)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )


def test_worker_guard_and_bridge_registry_interrupt_during_entry_unwind_cleanly():
    """SIGINT after worker subscribe or bridge token append unwinds cleanly with zero leaks."""
    child_code = """
import os
import signal
import sys
import threading
import time

from pyvar3.instruments.safety import (
    _SIGINT_WAKEUP_HUB,
    _WorkerSigintGuard,
    CancelMode,
    CancellationToken,
    SigintCancellationBridge,
    _is_token_covered_by_bridge,
)

def _deliver_sigint():
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

def _assert_clean():
    assert signal.set_wakeup_fd(-1) == -1
    assert not any(
        t.name == "pyvar3-sigint-wakeup-hub" and t.is_alive()
        for t in threading.enumerate()
    )
    assert _SIGINT_WAKEUP_HUB._refcount == 0
    assert _SIGINT_WAKEUP_HUB._subscribers == []
    assert _SIGINT_WAKEUP_HUB._thread is None

# (a) Worker guard interrupted immediately after _subscribe_wakeup_hub() before active=True.
guard = _WorkerSigintGuard(lambda _r: None, token=CancellationToken())
orig_sub_hub = guard._subscribe_wakeup_hub
fired_a = {"done": False}

def _sub_then_sigint():
    res = orig_sub_hub()
    if not fired_a["done"]:
        fired_a["done"] = True
        _deliver_sigint()
    return res

guard._subscribe_wakeup_hub = _sub_then_sigint
prev_h = signal.getsignal(signal.SIGINT)
signal.signal(signal.SIGINT, signal.default_int_handler)
try:
    try:
        guard.__enter__()
        raise AssertionError("Expected KeyboardInterrupt after guard subscribe")
    except KeyboardInterrupt:
        pass
finally:
    guard._subscribe_wakeup_hub = orig_sub_hub
    signal.signal(signal.SIGINT, prev_h)

assert fired_a["done"] is True
assert guard.active is False
assert guard._sub_id is None
_assert_clean()

# (b) Bridge interrupted right after _ACTIVE_BRIDGE_TOKENS.append() before signal.signal().
tok = CancellationToken()
bridge = SigintCancellationBridge(tok, stream=sys.stderr)
orig_signal = signal.signal
fired_b = {"done": False}

def _signal_with_interrupt(signum, handler):
    if (
        signum == signal.SIGINT
        and getattr(handler, "_pyvar3_sigint_bridge", False)
        and not fired_b["done"]
    ):
        fired_b["done"] = True
        _deliver_sigint()
    return orig_signal(signum, handler)

signal.signal = _signal_with_interrupt
try:
    try:
        bridge.__enter__()
        raise AssertionError("Expected KeyboardInterrupt after token append")
    except KeyboardInterrupt:
        pass
finally:
    signal.signal = orig_signal

assert fired_b["done"] is True
assert tok.mode == CancelMode.NONE, tok.mode
assert bridge._token_registered is False
assert _is_token_covered_by_bridge(tok) is False
assert bridge._sub_id is None
_assert_clean()

# (c) Retrying a fresh bridge with the SAME token must NOT delegate to a nonexistent bridge.
with SigintCancellationBridge(tok, stream=sys.stderr):
    _deliver_sigint()
    dl = time.monotonic() + 2.0
    while time.monotonic() < dl and tok.mode == CancelMode.NONE:
        time.sleep(0.01)
    time.sleep(0.05)
    assert tok.mode == CancelMode.STOP_AFTER_CURVE, tok.mode
    assert tok.is_active_abort is False

    _deliver_sigint()
    dl = time.monotonic() + 2.0
    while time.monotonic() < dl and not tok.is_active_abort:
        time.sleep(0.01)
    assert tok.mode == CancelMode.ACTIVE_ABORT, tok.mode

_assert_clean()
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )


def test_atomic_sigint_teardown_prevents_self_forward_and_delivers_immediate_exit_signals():
    """Teardown SIGINT never leaves a dangling writer FD or drops immediate-exit signals."""
    child_code = """
import os
import signal
import sys
import threading
import time

from pyvar3.instruments.safety import (
    _ACTIVE_BRIDGE_TOKENS,
    _SIGINT_WAKEUP_HUB,
    _WorkerSigintGuard,
    CancelMode,
    CancellationToken,
    SigintCancellationBridge,
)

def _deliver_sigint():
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

def _assert_clean():
    assert signal.set_wakeup_fd(-1) == -1
    assert not any(
        t.name == "pyvar3-sigint-wakeup-hub" and t.is_alive()
        for t in threading.enumerate()
    )
    assert _SIGINT_WAKEUP_HUB._refcount == 0
    assert _SIGINT_WAKEUP_HUB._subscribers == []
    assert _SIGINT_WAKEUP_HUB._thread is None
    assert _SIGINT_WAKEUP_HUB._registered_wakeup_fd is None
    assert _ACTIVE_BRIDGE_TOKENS == []

# (a) Teardown SIGINT right before set_wakeup_fd(-1) restoration must NOT leak or self-forward.
orig_set_wakeup = signal.set_wakeup_fd
fired_restore = {"done": False}
seen_restores = []

def _sigint_before_restore(fd, *args, **kwargs):
    if (
        fd == -1
        and _SIGINT_WAKEUP_HUB._registered_wakeup_fd is not None
        and not fired_restore["done"]
    ):
        fired_restore["done"] = True
        _deliver_sigint()
    seen_restores.append(fd)
    return orig_set_wakeup(fd, *args, **kwargs)

sub_calls = []
signal.set_wakeup_fd = _sigint_before_restore
try:
    sid, _ = _SIGINT_WAKEUP_HUB.subscribe(lambda: sub_calls.append("hit"))
    try:
        _SIGINT_WAKEUP_HUB.unsubscribe(sid, drain=True)
        raise AssertionError("Expected deferred KeyboardInterrupt from teardown unsubscribe")
    except KeyboardInterrupt:
        pass
finally:
    signal.set_wakeup_fd = orig_set_wakeup

assert fired_restore["done"] is True
assert -1 in seen_restores
_assert_clean()

# Even if set_wakeup_fd somehow reports our own transport FD, self-forwarding is refused.
orig_sw2 = signal.set_wakeup_fd
fake_self_once = {"done": False}

def _self_fd_wakeup(fd, *args, **kwargs):
    prev = orig_sw2(fd, *args, **kwargs)
    if fd != -1 and not fake_self_once["done"]:
        fake_self_once["done"] = True
        return fd
    return prev

signal.set_wakeup_fd = _self_fd_wakeup
try:
    tok_self = CancellationToken()
    with SigintCancellationBridge(tok_self, stream=sys.stderr):
        _deliver_sigint()
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl and tok_self.mode == CancelMode.NONE:
            time.sleep(0.01)
        time.sleep(0.08)
        assert tok_self.mode == CancelMode.STOP_AFTER_CURVE, tok_self.mode
        assert tok_self.is_active_abort is False
finally:
    signal.set_wakeup_fd = orig_sw2

_assert_clean()

# (b) Uninstrumented immediate normal exit delivers 1-SIGINT and 2-SIGINT reliably (25/25).
for i in range(25):
    t1 = CancellationToken()
    with SigintCancellationBridge(t1, stream=sys.stderr):
        _deliver_sigint()
    assert t1.mode == CancelMode.STOP_AFTER_CURVE, (i, t1.mode)

    t2 = CancellationToken()
    with SigintCancellationBridge(t2, stream=sys.stderr):
        _deliver_sigint()
        _deliver_sigint()
    assert t2.mode == CancelMode.ACTIVE_ABORT, (i, t2.mode)

_assert_clean()

# Nested distinct-token immediate normal exit (refcount > 1) also delivers before removing sub.
tok_outer = CancellationToken()
tok_inner = CancellationToken()
with SigintCancellationBridge(tok_outer, stream=sys.stderr):
    with SigintCancellationBridge(tok_inner, stream=sys.stderr):
        _deliver_sigint()
    assert tok_inner.mode == CancelMode.STOP_AFTER_CURVE, tok_inner.mode
    assert tok_outer.mode == CancelMode.STOP_AFTER_CURVE, tok_outer.mode
    _deliver_sigint()
    dl = time.monotonic() + 2.0
    while time.monotonic() < dl and not tok_outer.is_active_abort:
        time.sleep(0.01)
    assert tok_outer.mode == CancelMode.ACTIVE_ABORT, tok_outer.mode
    assert tok_inner.mode == CancelMode.STOP_AFTER_CURVE, tok_inner.mode

_assert_clean()

# (c) Never close a writer FD if set_wakeup_fd restoration fails completely.
orig_sw3 = signal.set_wakeup_fd
block_restore = {"active": False}

def _fail_restore(fd, *args, **kwargs):
    if block_restore["active"] and fd == -1:
        raise ValueError("injected wakeup restore failure")
    return orig_sw3(fd, *args, **kwargs)

signal.set_wakeup_fd = _fail_restore
kept_fd = None
try:
    sid3, _ = _SIGINT_WAKEUP_HUB.subscribe(lambda: None)
    kept_fd = _SIGINT_WAKEUP_HUB._registered_wakeup_fd
    assert kept_fd is not None
    block_restore["active"] = True
    _SIGINT_WAKEUP_HUB.unsubscribe(sid3)
finally:
    block_restore["active"] = False
    signal.set_wakeup_fd = orig_sw3
    cur = signal.set_wakeup_fd(-1)
    assert cur == kept_fd, (cur, kept_fd)
    if os.name != "nt" and kept_fd is not None:
        os.close(kept_fd)
    elif kept_fd is not None:
        import socket

        socket.socket(fileno=kept_fd).close()
    _SIGINT_WAKEUP_HUB._registered_wakeup_fd = None

# (d) Teardown SIGINT during custom-handler _WorkerSigintGuard.__exit__ unwinds cleanly.
def _custom_noop(_s, _f):
    return None

prev_h = signal.signal(signal.SIGINT, _custom_noop)
try:
    g = _WorkerSigintGuard(lambda _r: None, token=CancellationToken())
    g.__enter__()
    orig_unsub = _SIGINT_WAKEUP_HUB.unsubscribe
    sig_sent = {"done": False}

    def _sig_during_guard_exit(*args, **kwargs):
        if not sig_sent["done"]:
            sig_sent["done"] = True
            _deliver_sigint()
        return orig_unsub(*args, **kwargs)

    _SIGINT_WAKEUP_HUB.unsubscribe = _sig_during_guard_exit
    try:
        g.__exit__(None, None, None)
    finally:
        _SIGINT_WAKEUP_HUB.unsubscribe = orig_unsub
    assert sig_sent["done"] is True
    assert g.active is False
    assert g.received is True
finally:
    signal.signal(signal.SIGINT, prev_h)

_assert_clean()

# (e) Bridge exit SIGINT right before set_wakeup_fd(-1) delivers once without raising KI.
orig_sw4 = signal.set_wakeup_fd
exit_bridge_fired = {"done": False}

def _bridge_exit_before_restore(fd, *args, **kwargs):
    if (
        fd == -1
        and _SIGINT_WAKEUP_HUB._registered_wakeup_fd is not None
        and not exit_bridge_fired["done"]
    ):
        exit_bridge_fired["done"] = True
        _deliver_sigint()
    return orig_sw4(fd, *args, **kwargs)

signal.set_wakeup_fd = _bridge_exit_before_restore
try:
    tok_be = CancellationToken()
    with SigintCancellationBridge(tok_be, stream=sys.stderr):
        pass
    assert exit_bridge_fired["done"] is True
    assert tok_be.mode == CancelMode.STOP_AFTER_CURVE, tok_be.mode
    assert tok_be.is_active_abort is False
finally:
    signal.set_wakeup_fd = orig_sw4

_assert_clean()
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )


def test_worker_guard_arming_failure_and_defer_rollback_do_not_expose_energized_run(tmp_path):
    """Unarmed guard fails before worker launch, and KI in defer/subscribe rolls back cleanly."""
    child_code = f"""
import signal
import sys
import threading

import pyvar3.instruments.safety as safety_mod
from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import (
    _SIGINT_WAKEUP_HUB,
    _defer_sigint_during_shutdown,
    CancelMode,
    CancellationToken,
    SigintCancellationBridge,
)
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

def _deliver_sigint():
    import os
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

# (a) Inject watcher thread-start failure: SweepCallbackQueue MUST fail before starting worker.
custom_hits = []
def _custom_handler(_s, _f):
    custom_hits.append(True)

prev_h = signal.signal(signal.SIGINT, _custom_handler)
plan = ExperimentPlan(
    name="guard_fail_before_worker",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=5, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={{"Force": 1.0, "Return": 1.0}},
        max_abs_current_by_role={{"Force": 0.02, "Return": 0.02}},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)
emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
created_transports = []
def _mk_transport(_r, _t):
    tr = MockVisaTransport(emu)
    created_transports.append(tr)
    return tr

backend = E5270BBackend("MOCK::GUARD_FAIL", transport_factory=_mk_transport)
engine = SweepEngine(backend)

orig_thread_start = threading.Thread.start
def _fail_wakeup_hub_thread(self):
    if self.name == "pyvar3-sigint-wakeup-hub":
        raise RuntimeError("injected wakeup thread start error")
    return orig_thread_start(self)

threading.Thread.start = _fail_wakeup_hub_thread
try:
    try:
        SweepCallbackQueue().run_on_worker(
            engine, plan, {repr(str(tmp_path / "runs"))}
        )
        raise AssertionError("Expected RuntimeError from failed worker guard arming")
    except RuntimeError as exc:
        assert "injected wakeup thread start error" in str(exc), exc
finally:
    threading.Thread.start = orig_thread_start
    assert signal.getsignal(signal.SIGINT) is _custom_handler
    assert safety_mod._SIGINT_DEFER_DEPTH == 0
    assert created_transports == []
    signal.signal(signal.SIGINT, prev_h)

# (b) KeyboardInterrupt during _defer_sigint_during_shutdown() setup rolls back _SIGINT_DEFER_DEPTH.
orig_signal_fn = signal.signal
inject_ki = {{"arm": True, "done": False}}
def _ki_on_defer_install(signum, handler):
    if (
        inject_ki["arm"]
        and signum == signal.SIGINT
        and getattr(handler, "__name__", "") == "_on_deferred_sigint"
    ):
        inject_ki["done"] = True
        raise KeyboardInterrupt("injected KI during defer setup")
    return orig_signal_fn(signum, handler)

signal.signal = _ki_on_defer_install
try:
    try:
        with _defer_sigint_during_shutdown():
            raise AssertionError("Expected KeyboardInterrupt during defer setup")
    except KeyboardInterrupt:
        pass
finally:
    inject_ki["arm"] = False
    signal.signal = orig_signal_fn

assert inject_ki["done"] is True
assert safety_mod._SIGINT_DEFER_DEPTH == 0
# Subsequent defer scope MUST own deferral properly (not think nested!).
with _defer_sigint_during_shutdown() as st_next:
    assert st_next.active is True and st_next.nested is False
    _deliver_sigint()
assert st_next.received is True
assert safety_mod._SIGINT_DEFER_DEPTH == 0

# (c) 2nd SIGINT during subscribe() handler restore cannot abort rollback or leak watcher.
seen_custom = []
def _replay_then_interrupt(_s, _f):
    seen_custom.append(len(seen_custom) + 1)
    if len(seen_custom) == 1:
        _deliver_sigint()

prev_h2 = signal.signal(signal.SIGINT, _replay_then_interrupt)
orig_sw = signal.set_wakeup_fd
first_sub = {{"done": False}}
def _sigint_inside_subscribe(fd, *args, **kwargs):
    prev = orig_sw(fd, *args, **kwargs)
    if fd != -1 and not first_sub["done"]:
        first_sub["done"] = True
        _deliver_sigint()
    return prev

signal.set_wakeup_fd = _sigint_inside_subscribe
try:
    tok_sub = CancellationToken()
    with SigintCancellationBridge(tok_sub, stream=sys.stderr):
        _deliver_sigint()
        import time
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl and tok_sub.mode == CancelMode.NONE:
            time.sleep(0.01)
        time.sleep(0.06)
        assert tok_sub.mode == CancelMode.STOP_AFTER_CURVE, tok_sub.mode
        assert tok_sub.is_active_abort is False
finally:
    signal.set_wakeup_fd = orig_sw
    signal.signal(signal.SIGINT, prev_h2)

assert _SIGINT_WAKEUP_HUB._refcount == 0
assert _SIGINT_WAKEUP_HUB._subscribers == []
assert _SIGINT_WAKEUP_HUB._thread is None
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )


def test_monotonic_post_commit_verdict_and_cli_durability_disclosure(tmp_path, monkeypatch, capsys):
    """Post-rename verdict is monotonic across transient 2nd reads, and CLI discloses it."""
    import pyvar3.storage.run_store as run_store_mod
    from pyvar3.cli import main as cli_main
    from pyvar3.storage.run_store import RunStore

    plan = ExperimentPlan(
        name="monotonic_commit_and_cli",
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
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # 1. Post-rename COMPLETED SIGINT + transient 2nd read error preserves COMPLETED monotonically.
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend1 = E5270BBackend(
        "MOCK::MONOTONIC_POST_COMMIT",
        safety_latch=SafetyLatch("MOCK::MONOTONIC_POST_COMMIT", state_dir=tmp_path / "l1"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu1),
    )
    orig_replace = os.replace
    orig_read_text = Path.read_text
    state1 = {"renamed": False, "reads": 0}

    def _sigint_after_rename(src, dst):
        if Path(dst).name == "status.json":
            try:
                raw_txt = orig_read_text(Path(src), encoding="utf-8")
                if '"COMPLETED"' in raw_txt and not state1["renamed"]:
                    res = orig_replace(src, dst)
                    state1["renamed"] = True
                    signal.raise_signal(signal.SIGINT)
                    return res
            except OSError:
                pass
        return orig_replace(src, dst)

    def _fail_second_status_read(self, *args, **kwargs):
        if self.name == "status.json" and state1["renamed"]:
            state1["reads"] += 1
            if state1["reads"] >= 2:
                raise OSError("transient 2nd status read failure")
        return orig_read_text(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _sigint_after_rename)
        mp.setattr(Path, "read_text", _fail_second_status_read)
        prev_h = signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with pytest.raises(KeyboardInterrupt) as exc1:
                SweepEngine(backend1).run(plan, tmp_path / "runs1")
        finally:
            signal.signal(signal.SIGINT, prev_h)

    assert state1["renamed"] is True
    assert state1["reads"] == 1
    assert getattr(exc1.value, "post_commit_interrupt", False) is True
    assert getattr(exc1.value, "durability_confirmed", True) is False
    assert getattr(exc1.value, "final_state", None) == "COMPLETED"
    rec1 = RunStore.recover(getattr(exc1.value, "run_dir"))
    assert rec1.status["state"] == "COMPLETED"
    assert rec1.status_valid is True
    assert rec1.shutdown_verified is True

    # 2. If 1st post-replace read itself fails, commit state stays 'uncertain' (not FAILED).
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend2 = E5270BBackend(
        "MOCK::UNCERTAIN_COMMIT",
        safety_latch=SafetyLatch("MOCK::UNCERTAIN_COMMIT", state_dir=tmp_path / "l2"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu2),
    )
    state2 = {"renamed": False, "downgrades": 0}

    def _sigint_and_unreadable(src, dst):
        if Path(dst).name == "status.json":
            if state2["renamed"]:
                state2["downgrades"] += 1
            raw_txt = orig_read_text(Path(src), encoding="utf-8")
            if '"COMPLETED"' in raw_txt and not state2["renamed"]:
                res = orig_replace(src, dst)
                state2["renamed"] = True
                signal.raise_signal(signal.SIGINT)
                return res
        return orig_replace(src, dst)

    probe_blocked = {"block": True}

    def _fail_first_read(self, *args, **kwargs):
        if probe_blocked["block"] and self.name == "status.json" and state2["renamed"]:
            raise OSError("unreadable on 1st post-rename probe")
        return orig_read_text(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _sigint_and_unreadable)
        mp.setattr(Path, "read_text", _fail_first_read)
        prev_h = signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with pytest.raises(KeyboardInterrupt) as exc2:
                SweepEngine(backend2).run(plan, tmp_path / "runs2")
        finally:
            signal.signal(signal.SIGINT, prev_h)
            probe_blocked["block"] = False

    assert state2 == {"renamed": True, "downgrades": 0}, state2
    assert getattr(exc2.value, "commit_state_uncertain", False) is True
    assert getattr(exc2.value, "durability_confirmed", True) is False
    assert getattr(exc2.value, "final_state", None) == "UNKNOWN"
    rec2 = RunStore.recover(getattr(exc2.value, "run_dir"))
    assert rec2.status["state"] == "COMPLETED"

    # 3. CLI discloses unconfirmed durability for both post-rename StorageError & KeyboardInterrupt.
    plan_file = tmp_path / "cli_plan.json"
    plan_file.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")

    orig_fsync_dir = run_store_mod._fsync_directory
    fs_done = {"fired": False}

    def _fail_completed_dir_fsync(directory):
        sp = Path(directory) / "status.json"
        if not fs_done["fired"] and sp.is_file():
            try:
                if json.loads(sp.read_text(encoding="utf-8")).get("state") == "COMPLETED":
                    fs_done["fired"] = True
                    raise OSError(errno.EIO, "cli dir fsync failed")
            except ValueError:
                pass
        return orig_fsync_dir(directory)

    with monkeypatch.context() as mp:
        mp.setattr(run_store_mod, "_fsync_directory", _fail_completed_dir_fsync)
        capsys.readouterr()
        rc_err = cli_main(
            [
                "run",
                str(plan_file),
                "--resource",
                "sim://e5270b-resistor",
                "--out-dir",
                str(tmp_path / "cli_fs"),
            ]
        )
    err_out = capsys.readouterr().err
    assert rc_err == 2
    assert "COMPLETED" in err_out and "durability" in err_out.lower()

    # Also verify CLI discloses uncertainty when post-rename durability fails AND read fails
    # (commit_state_uncertain), and when KeyboardInterrupt lands post-rename in _cmd_run.
    cli_unc = {"renamed": False}

    def _cli_uncertain_replace(src, dst):
        if Path(dst).name == "status.json":
            raw_txt = orig_read_text(Path(src), encoding="utf-8")
            if '"COMPLETED"' in raw_txt and not cli_unc["renamed"]:
                cli_unc["renamed"] = True
        return orig_replace(src, dst)

    def _cli_fail_probe(self, *args, **kwargs):
        if self.name == "status.json" and cli_unc["renamed"]:
            raise OSError("cli post-replace read failed")
        return orig_read_text(self, *args, **kwargs)

    def _cli_raise_eio_after_replace(src, dst):
        res = _cli_uncertain_replace(src, dst)
        if Path(dst).name == "status.json" and cli_unc["renamed"]:
            raise OSError(errno.EIO, "injected post-replace replace error")
        return res

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _cli_raise_eio_after_replace)
        mp.setattr(Path, "read_text", _cli_fail_probe)
        capsys.readouterr()
        rc_unc = cli_main(
            [
                "run",
                str(plan_file),
                "--resource",
                "sim://e5270b-resistor",
                "--out-dir",
                str(tmp_path / "cli_unc"),
            ]
        )
    unc_out = capsys.readouterr().err
    assert rc_unc == 2
    assert "COMPLETED" in unc_out and "uncertain" in unc_out.lower()

    cli_sig = {"fired": False}

    def _cli_post_rename_sigint(src, dst):
        if Path(dst).name == "status.json":
            raw_txt = orig_read_text(Path(src), encoding="utf-8")
            if '"COMPLETED"' in raw_txt and not cli_sig["fired"]:
                orig_replace(src, dst)
                cli_sig["fired"] = True
                raise KeyboardInterrupt("post-rename interrupt")
        return orig_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _cli_post_rename_sigint)
        capsys.readouterr()
        rc_sig = cli_main(
            [
                "run",
                str(plan_file),
                "--resource",
                "sim://e5270b-resistor",
                "--out-dir",
                str(tmp_path / "cli_ki"),
            ]
        )
    sig_out = capsys.readouterr().err
    assert rc_sig == 130
    assert "COMPLETED" in sig_out and "durability" in sig_out.lower()


def test_required_sigint_guard_fails_closed_when_wakeup_setup_fails(tmp_path):
    """Protected runs fail before worker launch if C-level wakeup setup or hub health fails."""
    child_code = f"""
import os
import signal
import socket
import sys
import threading

import pyvar3.instruments.safety as safety_mod
from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import (
    _ACTIVE_BRIDGE_TOKENS,
    _SIGINT_WAKEUP_HUB,
    _WorkerSigintGuard,
    CancellationToken,
    SigintCancellationBridge,
)
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

plan = ExperimentPlan(
    name="fail_closed_guard",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={{"Force": 1.0, "Return": 1.0}},
        max_abs_current_by_role={{"Force": 0.02, "Return": 0.02}},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

def _assert_clean():
    assert signal.set_wakeup_fd(-1) == -1
    assert _SIGINT_WAKEUP_HUB._refcount == 0
    assert _SIGINT_WAKEUP_HUB._subscribers == []
    assert _SIGINT_WAKEUP_HUB._registered_wakeup_fd is None
    assert _SIGINT_WAKEUP_HUB._c_wakeup_live is False
    assert _ACTIVE_BRIDGE_TOKENS == []
    assert not any(
        t.name == "pyvar3-sigint-wakeup-hub" and t.is_alive()
        for t in threading.enumerate()
    )

# (a) Inject non-blocking setup failure during worker startup under default handler.
worker_ran = {{"ran": False}}
orig_run = SweepEngine.run
def _mark_run(self, *args, **kwargs):
    worker_ran["ran"] = True
    return orig_run(self, *args, **kwargs)
SweepEngine.run = _mark_run

emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
backend = E5270BBackend(
    "MOCK::FAIL_NB", transport_factory=lambda _r, _t: MockVisaTransport(emu)
)
class _FailingSetBlockingSock:
    def __init__(self, inner):
        self._inner = inner
    def setblocking(self, _flag):
        raise OSError("injected socketpair nonblocking failure")
    def __getattr__(self, name):
        return getattr(self._inner, name)

def _fail_set_blocking(_fd, _flag):
    raise OSError("injected pipe nonblocking failure")

orig_set_blocking = getattr(os, "set_blocking", None)
orig_socketpair = getattr(socket, "socketpair", None)

def _fail_socketpair(*args, **kwargs):
    rs, ws = orig_socketpair(*args, **kwargs)
    return rs, _FailingSetBlockingSock(ws)

if os.name == "nt" and orig_socketpair is not None:
    socket.socketpair = _fail_socketpair
elif orig_set_blocking is not None:
    os.set_blocking = _fail_set_blocking
try:
    failed = False
    try:
        SweepCallbackQueue().run_on_worker(
            SweepEngine(backend), plan, r"{tmp_path / 'a'}"
        )
    except RuntimeError:
        failed = True
    assert failed is True
    assert worker_ran["ran"] is False
finally:
    if os.name == "nt" and orig_socketpair is not None:
        socket.socketpair = orig_socketpair
    elif orig_set_blocking is not None:
        os.set_blocking = orig_set_blocking

_assert_clean()

# (b) Inject set_wakeup_fd failure under custom handler AND on bridge entry.
def _custom_h(_s, _f):
    return None
prev_h = signal.signal(signal.SIGINT, _custom_h)
orig_sw = signal.set_wakeup_fd
def _fail_sw(fd, *args, **kwargs):
    if fd != -1:
        raise ValueError("injected set_wakeup_fd failure")
    return orig_sw(fd, *args, **kwargs)
signal.set_wakeup_fd = _fail_sw
try:
    failed_w = False
    try:
        SweepCallbackQueue().run_on_worker(
            SweepEngine(backend), plan, r"{tmp_path / 'b'}"
        )
    except RuntimeError:
        failed_w = True
    assert failed_w is True
    assert worker_ran["ran"] is False
    assert signal.getsignal(signal.SIGINT) is _custom_h

    failed_br = False
    try:
        with SigintCancellationBridge(CancellationToken(), stream=sys.stderr):
            pass
    except RuntimeError:
        failed_br = True
    assert failed_br is True
    assert signal.getsignal(signal.SIGINT) is _custom_h
finally:
    signal.set_wakeup_fd = orig_sw
    signal.signal(signal.SIGINT, prev_h)

_assert_clean()

# (c) Inherited bridge without live C-level wakeup also refuses worker launch before entry.
tok_inh = CancellationToken()
with SigintCancellationBridge(tok_inh, stream=sys.stderr):
    _SIGINT_WAKEUP_HUB._c_wakeup_live = False
    try:
        failed_inh = False
        try:
            SweepCallbackQueue().run_on_worker(
                SweepEngine(backend), plan, r"{tmp_path / 'c'}", cancel_token=tok_inh
            )
        except RuntimeError:
            failed_inh = True
        assert failed_inh is True
        assert worker_ran["ran"] is False
    finally:
        _SIGINT_WAKEUP_HUB._c_wakeup_live = True

_assert_clean()
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} err={proc.stderr!r}"


def test_default_worker_guard_exit_completes_cleanup_on_single_pre_defer_interrupt():
    """Pre-deferral KI in _WorkerSigintGuard.__exit__ still cleans up on one call."""
    child_code = """
import signal
import threading

import pyvar3.instruments.safety as safety_mod
from pyvar3.instruments.safety import (
    _SIGINT_WAKEUP_HUB,
    _WorkerSigintGuard,
    CancellationToken,
)

signal.signal(signal.SIGINT, signal.default_int_handler)
guard = _WorkerSigintGuard(lambda _r: None, token=CancellationToken())
guard.__enter__()
assert guard.active is True and guard.wakeup_only is True
assert guard._sub_id is not None and _SIGINT_WAKEUP_HUB._refcount == 1

orig_defer = safety_mod._defer_sigint_during_shutdown
state = {"raised": False}
def _interrupt_once(*args, **kwargs):
    if not state["raised"]:
        state["raised"] = True
        raise KeyboardInterrupt("injected pre-deferral interrupt")
    return orig_defer(*args, **kwargs)

safety_mod._defer_sigint_during_shutdown = _interrupt_once
try:
    got_ki = False
    try:
        guard.__exit__(None, None, None)
    except KeyboardInterrupt as exc:
        got_ki = True
        assert "injected pre-deferral interrupt" in str(exc)
    assert got_ki is True
    assert state["raised"] is True
finally:
    safety_mod._defer_sigint_during_shutdown = orig_defer

assert guard.active is False and guard._sub_id is None
assert _SIGINT_WAKEUP_HUB._refcount == 0
assert _SIGINT_WAKEUP_HUB._subscribers == []
assert signal.set_wakeup_fd(-1) == -1
assert not any(
    t.name == "pyvar3-sigint-wakeup-hub" and t.is_alive()
    for t in threading.enumerate()
)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} err={proc.stderr!r}"


def test_public_run_on_worker_cleans_up_guard_on_single_pre_deferral_sigint(tmp_path):
    """One public run_on_worker call releases guard + FD on pre-deferral Ctrl-C."""
    child_code = f"""
import signal
import threading

import pyvar3.instruments.safety as safety_mod
from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import _SIGINT_WAKEUP_HUB
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

signal.signal(signal.SIGINT, signal.default_int_handler)

plan = ExperimentPlan(
    name="public_pre_defer_ki",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={{"Force": 1.0, "Return": 1.0}},
        max_abs_current_by_role={{"Force": 0.02, "Return": 0.02}},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

def _assert_clean():
    assert signal.set_wakeup_fd(-1) == -1
    assert _SIGINT_WAKEUP_HUB._refcount == 0
    assert _SIGINT_WAKEUP_HUB._subscribers == []
    assert _SIGINT_WAKEUP_HUB._registered_wakeup_fd is None
    assert _SIGINT_WAKEUP_HUB._wakeup_state == "inactive"
    assert not any(
        t.name == "pyvar3-sigint-wakeup-hub" and t.is_alive()
        for t in threading.enumerate()
    )

worker_finished = {{"done": False}}
orig_run = SweepEngine.run
def _tracked_run(self, *args, **kwargs):
    try:
        return orig_run(self, *args, **kwargs)
    finally:
        worker_finished["done"] = True
SweepEngine.run = _tracked_run

orig_defer = safety_mod._defer_sigint_during_shutdown
state = {{"raised": False}}
def _ki_on_guard_exit(*args, **kwargs):
    if worker_finished["done"] and not state["raised"] and _SIGINT_WAKEUP_HUB._refcount == 1:
        state["raised"] = True
        raise KeyboardInterrupt("Ctrl-C immediately before guard exit deferral")
    return orig_defer(*args, **kwargs)

safety_mod._defer_sigint_during_shutdown = _ki_on_guard_exit
emu1 = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
backend1 = E5270BBackend(
    "MOCK::PUB_KI_1", transport_factory=lambda _r, _t: MockVisaTransport(emu1)
)
try:
    caught = None
    try:
        SweepCallbackQueue().run_on_worker(SweepEngine(backend1), plan, r"{tmp_path / 'run1'}")
    except KeyboardInterrupt as exc:
        caught = exc
    assert caught is not None
    assert state["raised"] is True
    assert "guard exit deferral" in str(caught)
    assert getattr(caught, "run_dir", None) is not None
finally:
    safety_mod._defer_sigint_during_shutdown = orig_defer

_assert_clean()

emu2 = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)
backend2 = E5270BBackend(
    "MOCK::PUB_KI_2", transport_factory=lambda _r, _t: MockVisaTransport(emu2)
)
res2 = SweepCallbackQueue().run_on_worker(SweepEngine(backend2), plan, r"{tmp_path / 'run2'}")
assert res2.completed_chunks == 1
_assert_clean()
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} err={proc.stderr!r}"


def test_sigint_bridge_arming_and_post_restore_transitions_never_drop_signals():
    """SIGINT right after handler install and right after set_wakeup_fd restore is never lost."""
    child_code = """
import os
import signal
import sys
import threading
import time

from pyvar3.instruments.safety import (
    _ACTIVE_BRIDGE_TOKENS,
    _SIGINT_WAKEUP_HUB,
    _WorkerSigintGuard,
    CancelMode,
    CancellationToken,
    SigintCancellationBridge,
)

def _deliver_sigint():
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

def _assert_clean():
    assert signal.set_wakeup_fd(-1) == -1
    assert _SIGINT_WAKEUP_HUB._refcount == 0
    assert _SIGINT_WAKEUP_HUB._subscribers == []
    assert _SIGINT_WAKEUP_HUB._registered_wakeup_fd is None
    assert _ACTIVE_BRIDGE_TOKENS == []
    assert not any(
        t.name == "pyvar3-sigint-wakeup-hub" and t.is_alive()
        for t in threading.enumerate()
    )

# (a) Arming: SIGINT arriving right after installing _on_sigint while _phase == "arming".
orig_signal = signal.signal
arm_state = {"done": False}
def _sig_during_arm(signum, handler):
    res = orig_signal(signum, handler)
    if (
        signum == signal.SIGINT
        and getattr(handler, "_pyvar3_sigint_bridge", False)
        and not arm_state["done"]
    ):
        arm_state["done"] = True
        _deliver_sigint()
        _SIGINT_WAKEUP_HUB.flush()
    return res

tok_arm = CancellationToken()
br_arm = SigintCancellationBridge(tok_arm, stream=sys.stderr)
signal.signal = _sig_during_arm
try:
    br_arm.__enter__()
finally:
    signal.signal = orig_signal
try:
    assert arm_state["done"] is True
    assert tok_arm.mode == CancelMode.STOP_AFTER_CURVE, tok_arm.mode
    assert tok_arm.is_active_abort is False
finally:
    br_arm.__exit__(None, None, None)

_assert_clean()

# (b) Post-restore (refcount == 1): SIGINT right after set_wakeup_fd(-1) returns replays KI.
orig_sw = signal.set_wakeup_fd
post_restore = {"done": False}
def _sig_after_restore(fd, *args, **kwargs):
    res = orig_sw(fd, *args, **kwargs)
    if fd == -1 and _SIGINT_WAKEUP_HUB._restoring_wakeup_fd and not post_restore["done"]:
        post_restore["done"] = True
        _deliver_sigint()
    return res

tok_post = CancellationToken()
got_post_ki = False
signal.set_wakeup_fd = _sig_after_restore
try:
    try:
        with SigintCancellationBridge(tok_post, stream=sys.stderr):
            pass
    except KeyboardInterrupt:
        got_post_ki = True
finally:
    signal.set_wakeup_fd = orig_sw
assert post_restore["done"] is True
assert got_post_ki is True
assert tok_post.mode == CancelMode.NONE, tok_post.mode

_assert_clean()

# (c) Nested exit (refcount > 1): signal after _begin_nested_exit before restore replays KI.
guard = _WorkerSigintGuard(lambda _r: None, token=CancellationToken())
guard.__enter__()
orig_unsub = _SIGINT_WAKEUP_HUB.unsubscribe
nested_fired = {"done": False}
def _sig_after_nested_begin(sub_id, *, drain=False, on_nested_before_remove=None):
    res = orig_unsub(
        sub_id, drain=drain, on_nested_before_remove=on_nested_before_remove
    )
    if on_nested_before_remove is not None and not nested_fired["done"]:
        nested_fired["done"] = True
        _deliver_sigint()
    return res

tok_nested = CancellationToken()
got_nested_ki = False
_SIGINT_WAKEUP_HUB.unsubscribe = _sig_after_nested_begin
try:
    try:
        with SigintCancellationBridge(tok_nested, stream=sys.stderr):
            pass
    except KeyboardInterrupt:
        got_nested_ki = True
finally:
    _SIGINT_WAKEUP_HUB.unsubscribe = orig_unsub
    guard.__exit__(None, None, None)

assert nested_fired["done"] is True
assert got_nested_ki is True
assert tok_nested.mode == CancelMode.NONE, tok_nested.mode

_assert_clean()
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} err={proc.stderr!r}"


def test_wakeup_forwarding_and_custom_handler_replay_emit_single_prev_wakeup_byte():
    """Forwarding + custom-handler replay delivers 1 custom call and 1 prev wakeup byte."""
    child_code = """
import os
import signal
import socket
import sys
import threading

from pyvar3.instruments.safety import (
    _SIGINT_WAKEUP_HUB,
    _WorkerSigintGuard,
    CancellationToken,
    SigintCancellationBridge,
)

def _deliver_sigint():
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

if os.name == "nt":
    pre_r, pre_w = socket.socketpair()
    pre_r.setblocking(False)
    pre_w.setblocking(False)
    pre_w_fd = pre_w.fileno()
    def _drain_prev():
        out = bytearray()
        while True:
            try:
                chunk = pre_r.recv(64)
            except OSError:
                break
            if not chunk:
                break
            out.extend(chunk)
        return bytes(out)
    def _close_prev():
        pre_r.close()
        pre_w.close()
else:
    pre_r, pre_w = os.pipe()
    os.set_blocking(pre_r, False)
    os.set_blocking(pre_w, False)
    pre_w_fd = pre_w
    def _drain_prev():
        out = bytearray()
        while True:
            try:
                chunk = os.read(pre_r, 64)
            except OSError:
                break
            if not chunk:
                break
            out.extend(chunk)
        return bytes(out)
    def _close_prev():
        os.close(pre_r)
        os.close(pre_w)

calls = []
def _custom_prev(sig, _frame):
    calls.append(sig)

prev_h = signal.signal(signal.SIGINT, _custom_prev)
signal.set_wakeup_fd(pre_w_fd, warn_on_full_buffer=False)
try:
    # (a) _WorkerSigintGuard forwarding + custom replay -> 1 handler call & 1 wakeup byte.
    g = _WorkerSigintGuard(lambda _r: None, token=CancellationToken())
    with g:
        _deliver_sigint()
        _SIGINT_WAKEUP_HUB.flush()
    assert g.received is True
    g.replay_deferred()
    data1 = _drain_prev()
    assert calls == [int(signal.SIGINT)], calls
    assert data1 == bytes((int(signal.SIGINT),)), data1

    # (b) SigintCancellationBridge boundary restore replay -> 1 handler call & 1 wakeup byte.
    calls.clear()
    orig_sw = signal.set_wakeup_fd
    sent_b = {"done": False}
    def _sig_post_restore(fd, *args, **kwargs):
        res = orig_sw(fd, *args, **kwargs)
        if fd == pre_w_fd and _SIGINT_WAKEUP_HUB._restoring_wakeup_fd and not sent_b["done"]:
            sent_b["done"] = True
            _deliver_sigint()
        return res
    signal.set_wakeup_fd = _sig_post_restore
    try:
        with SigintCancellationBridge(CancellationToken(), stream=sys.stderr):
            pass
    finally:
        signal.set_wakeup_fd = orig_sw
    assert sent_b["done"] is True
    data2 = _drain_prev()
    assert calls == [int(signal.SIGINT)], calls
    assert data2 == bytes((int(signal.SIGINT),)), data2
finally:
    assert signal.set_wakeup_fd(-1) == pre_w_fd
    signal.signal(signal.SIGINT, prev_h)
    _close_prev()
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} err={proc.stderr!r}"


def test_dead_sigint_reader_aborts_active_run_and_fails_closed_before_launch(tmp_path):
    """Dead wakeup watcher aborts active runs safely and blocks new worker/bridge launches."""
    child_code = f"""
import errno
import os
import signal
import socket
import sys
import threading

from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.exceptions import MeasurementAbortedError
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import (
    _ACTIVE_BRIDGE_TOKENS,
    _SIGINT_WAKEUP_HUB,
    CancellationToken,
    SafetyLatch,
    SafetyState,
    SigintCancellationBridge,
)
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

signal.signal(signal.SIGINT, signal.default_int_handler)

plan = ExperimentPlan(
    name="dead_reader_test",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
    ),
    outer_axes=(
        OuterVoltageAxis(role="Return", values_v=(0.0, 0.1, 0.2), current_compliance_a=0.01),
    ),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={{"Force": 1.0, "Return": 1.0}},
        max_abs_current_by_role={{"Force": 0.02, "Return": 0.02}},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

def _assert_clean():
    assert signal.set_wakeup_fd(-1) == -1
    assert _SIGINT_WAKEUP_HUB._refcount == 0
    assert _SIGINT_WAKEUP_HUB._subscribers == []
    assert _SIGINT_WAKEUP_HUB._registered_wakeup_fd is None
    assert _SIGINT_WAKEUP_HUB._wakeup_state == "inactive"
    assert _SIGINT_WAKEUP_HUB._watcher_failed is False
    assert _ACTIVE_BRIDGE_TOKENS == []
    assert not any(
        t.name == "pyvar3-sigint-wakeup-hub" and t.is_alive()
        for t in threading.enumerate()
    )

inject = {{"mode": None}}
orig_os_read = os.read
orig_socketpair = getattr(socket, "socketpair", None)

def _faulty_os_read(fd, n):
    data = orig_os_read(fd, n)
    if fd == _SIGINT_WAKEUP_HUB._r_fd and inject["mode"] is not None:
        mode = inject["mode"]
        inject["mode"] = None
        if mode == "eio":
            raise OSError(errno.EIO, "injected wakeup read error")
        if mode == "eof":
            return b""
    return data

class _FaultyRecvSocket:
    def __init__(self, inner):
        self._inner = inner
    def recv(self, bufsize):
        data = self._inner.recv(bufsize)
        if inject["mode"] is not None:
            mode = inject["mode"]
            inject["mode"] = None
            if mode == "eio":
                raise OSError(errno.EIO, "injected wakeup socket error")
            if mode == "eof":
                return b""
        return data
    def __getattr__(self, name):
        return getattr(self._inner, name)

def _faulty_socketpair(*args, **kwargs):
    rs, ws = orig_socketpair(*args, **kwargs)
    return _FaultyRecvSocket(rs), ws

def _trigger_reader_failure(mode: str) -> None:
    watcher = _SIGINT_WAKEUP_HUB._thread
    assert watcher is not None and watcher.is_alive()
    inject["mode"] = mode
    if os.name == "nt":
        ws = _SIGINT_WAKEUP_HUB._w_sock
        assert ws is not None
        ws.send(b"\\xfe")
    else:
        wfd = _SIGINT_WAKEUP_HUB._w_fd
        assert wfd is not None
        os.write(wfd, b"\\xfe")
    watcher.join(timeout=2.0)
    assert not watcher.is_alive()
    assert not _SIGINT_WAKEUP_HUB.c_wakeup_live

class _ReaderFailOnXeTransport(MockVisaTransport):
    def __init__(self, emulator, mode: str, state: dict):
        super().__init__(emulator)
        self._mode = mode
        self._state = state
    def write(self, cmd: str) -> None:
        if cmd.strip().upper() == "XE" and not self._state["done"]:
            self._state["done"] = True
            _trigger_reader_failure(self._mode)
        super().write(cmd)

if os.name == "nt" and orig_socketpair is not None:
    socket.socketpair = _faulty_socketpair
else:
    os.read = _faulty_os_read

orig_run = SweepEngine.run
try:
    # (a) Inject EIO while outer bridge + worker are active -> aborts + refuses relaunch.
    tok_a = CancellationToken()
    emu_a = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    latch_a = SafetyLatch("MOCK::DEAD_READER_A", state_dir=r"{tmp_path / 'latch_a'}")
    killed_a = {{"done": False}}
    backend_a = E5270BBackend(
        "MOCK::DEAD_READER_A",
        safety_latch=latch_a,
        transport_factory=lambda _r, _t: _ReaderFailOnXeTransport(emu_a, "eio", killed_a),
    )

    worker_calls = {{"count": 0}}
    def _spy_run(self, *args, **kwargs):
        worker_calls["count"] += 1
        return orig_run(self, *args, **kwargs)
    SweepEngine.run = _spy_run

    with SigintCancellationBridge(tok_a, stream=sys.stderr):
        got_abort = False
        try:
            SweepCallbackQueue().run_on_worker(
                SweepEngine(backend_a),
                plan,
                r"{tmp_path / 'run_a'}",
                cancel_token=tok_a,
            )
        except MeasurementAbortedError as exc:
            got_abort = True
            assert exc.shutdown_report is not None and exc.shutdown_report.confirmed_safe
        assert got_abort is True
        assert killed_a["done"] is True
        assert latch_a.state == SafetyState.SAFE
        assert not _SIGINT_WAKEUP_HUB.c_wakeup_live
        assert tok_a.is_active_abort is True

        # Launching another worker under the dead outer bridge must fail BEFORE SweepEngine.run.
        before_calls = worker_calls["count"]
        failed_relaunch = False
        try:
            SweepCallbackQueue().run_on_worker(
                SweepEngine(backend_a),
                plan,
                r"{tmp_path / 'run_a2'}",
                cancel_token=tok_a,
            )
        except RuntimeError:
            failed_relaunch = True
        assert failed_relaunch is True
        assert worker_calls["count"] == before_calls

        # Delegating a nested bridge under the dead bridge also fails closed.
        failed_del = False
        try:
            with SigintCancellationBridge(tok_a, stream=sys.stderr):
                pass
        except RuntimeError:
            failed_del = True
        assert failed_del is True

    _assert_clean()

    # (b) Direct _WorkerSigintGuard (no outer bridge) aborts active run on unexpected EOF.
    killed_b = {{"done": False}}
    emu_b = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    latch_b = SafetyLatch("MOCK::DEAD_READER_B", state_dir=r"{tmp_path / 'latch_b'}")
    backend_b = E5270BBackend(
        "MOCK::DEAD_READER_B",
        safety_latch=latch_b,
        transport_factory=lambda _r, _t: _ReaderFailOnXeTransport(emu_b, "eof", killed_b),
    )

    got_abort_b = False
    try:
        SweepCallbackQueue().run_on_worker(
            SweepEngine(backend_b),
            plan,
            r"{tmp_path / 'run_b'}",
        )
    except MeasurementAbortedError as exc:
        got_abort_b = True
        assert exc.shutdown_report is not None and exc.shutdown_report.confirmed_safe
    assert got_abort_b is True
    assert killed_b["done"] is True
    assert latch_b.state == SafetyState.SAFE

    _assert_clean()

    # (c) Fresh healthy run recovers after dead-reader run completes teardown.
    emu_c = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend_c = E5270BBackend(
        "MOCK::HEALTHY_C",
        transport_factory=lambda _r, _t: MockVisaTransport(emu_c),
    )
    res_c = SweepCallbackQueue().run_on_worker(
        SweepEngine(backend_c), plan, r"{tmp_path / 'run_c'}"
    )
    assert res_c.completed_chunks == 3
    _assert_clean()
finally:
    SweepEngine.run = orig_run
    os.read = orig_os_read
    if orig_socketpair is not None:
        socket.socketpair = orig_socketpair
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} err={proc.stderr!r}"


def test_wakeup_fd_restore_atomic_state_never_drops_sigint():
    """Single _wakeup_state transitions restoring->inactive with no drop window."""
    child_code = """
import os
import signal
import sys
import threading

from pyvar3.instruments.safety import (
    _ACTIVE_BRIDGE_TOKENS,
    _SIGINT_WAKEUP_HUB,
    CancelMode,
    CancellationToken,
    SigintCancellationBridge,
)

def _deliver_sigint():
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

observed_transitions = []
orig_sw = signal.set_wakeup_fd

def _spy_sw_and_send(fd, *args, **kwargs):
    if fd == -1:
        observed_transitions.append(
            (
                _SIGINT_WAKEUP_HUB._wakeup_state,
                _SIGINT_WAKEUP_HUB._restoring_wakeup_fd,
                _SIGINT_WAKEUP_HUB._c_wakeup_live,
            )
        )
    res = orig_sw(fd, *args, **kwargs)
    if fd == -1 and len(observed_transitions) == 1:
        assert _SIGINT_WAKEUP_HUB._wakeup_state == "restoring"
        _deliver_sigint()
    return res

tok1 = CancellationToken()
got_ki1 = False
signal.set_wakeup_fd = _spy_sw_and_send
try:
    try:
        with SigintCancellationBridge(tok1, stream=sys.stderr):
            pass
    except KeyboardInterrupt:
        got_ki1 = True
finally:
    signal.set_wakeup_fd = orig_sw

assert observed_transitions == [("restoring", True, False)], observed_transitions
assert got_ki1 is True
assert tok1.mode == CancelMode.NONE

# Also test SIGINT immediately after _teardown_hub_locked finishes (hub_state == "inactive").
orig_teardown = _SIGINT_WAKEUP_HUB._teardown_hub_locked
fired_post = {"done": False}
def _sig_right_after_teardown(*args, **kwargs):
    res = orig_teardown(*args, **kwargs)
    if not fired_post["done"]:
        fired_post["done"] = True
        assert _SIGINT_WAKEUP_HUB._wakeup_state == "inactive"
        assert _SIGINT_WAKEUP_HUB._restoring_wakeup_fd is False
        assert _SIGINT_WAKEUP_HUB._c_wakeup_live is False
        _deliver_sigint()
    return res

tok2 = CancellationToken()
got_ki2 = False
_SIGINT_WAKEUP_HUB._teardown_hub_locked = _sig_right_after_teardown
try:
    try:
        with SigintCancellationBridge(tok2, stream=sys.stderr):
            pass
    except KeyboardInterrupt:
        got_ki2 = True
finally:
    _SIGINT_WAKEUP_HUB._teardown_hub_locked = orig_teardown

assert fired_post["done"] is True
assert got_ki2 is True
assert tok2.mode == CancelMode.NONE
assert signal.set_wakeup_fd(-1) == -1
assert _ACTIVE_BRIDGE_TOKENS == []
assert not any(
    t.name == "pyvar3-sigint-wakeup-hub" and t.is_alive()
    for t in threading.enumerate()
)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} err={proc.stderr!r}"


def test_failed_sigint_bridge_startup_restores_ctrl_c_handler_for_next_sigint():
    """Failed SigintCancellationBridge startup restores original handler for next Ctrl-C."""
    child_code = """
import errno
import os
import signal
import socket
import sys
import threading

from pyvar3.instruments import safety as safety_mod
from pyvar3.instruments.safety import (
    _ACTIVE_BRIDGE_TOKENS,
    _SIGINT_WAKEUP_HUB,
    CancelMode,
    CancellationToken,
    SigintCancellationBridge,
)

signal.signal(signal.SIGINT, signal.default_int_handler)

inject = {"mode": None}
orig_os_read = os.read
orig_socketpair = getattr(socket, "socketpair", None)
orig_signal = signal.signal

def _faulty_os_read(fd, n):
    data = orig_os_read(fd, n)
    if fd == _SIGINT_WAKEUP_HUB._r_fd and inject["mode"] is not None:
        inject["mode"] = None
        raise OSError(errno.EIO, "injected startup wakeup read error")
    return data

class _FaultyRecvSocket:
    def __init__(self, inner):
        self._inner = inner
    def recv(self, bufsize):
        data = self._inner.recv(bufsize)
        if inject["mode"] is not None:
            inject["mode"] = None
            raise OSError(errno.EIO, "injected startup wakeup socket error")
        return data
    def __getattr__(self, name):
        return getattr(self._inner, name)

def _faulty_socketpair(*args, **kwargs):
    rs, ws = orig_socketpair(*args, **kwargs)
    return _FaultyRecvSocket(rs), ws

def _kill_reader_now():
    watcher = _SIGINT_WAKEUP_HUB._thread
    assert watcher is not None and watcher.is_alive()
    inject["mode"] = "eio"
    if os.name == "nt":
        ws = _SIGINT_WAKEUP_HUB._w_sock
        assert ws is not None
        ws.send(b"\\xfe")
    else:
        wfd = _SIGINT_WAKEUP_HUB._w_fd
        assert wfd is not None
        os.write(wfd, b"\\xfe")
    watcher.join(timeout=2.0)
    assert not watcher.is_alive()

kill_armed = {"done": False}
def _spy_signal(sig, handler):
    res = orig_signal(sig, handler)
    if (
        sig == signal.SIGINT
        and not kill_armed["done"]
        and getattr(handler, "_pyvar3_sigint_bridge", False)
    ):
        kill_armed["done"] = True
        _kill_reader_now()
    return res

if os.name == "nt" and orig_socketpair is not None:
    socket.socketpair = _faulty_socketpair
else:
    os.read = _faulty_os_read
signal.signal = _spy_signal

tok = CancellationToken()
startup_failed = False
try:
    try:
        with SigintCancellationBridge(tok, stream=sys.stderr):
            pass
    except RuntimeError:
        startup_failed = True
finally:
    signal.signal = orig_signal
    os.read = orig_os_read
    if orig_socketpair is not None:
        socket.socketpair = orig_socketpair

assert startup_failed is True
assert kill_armed["done"] is True
assert _SIGINT_WAKEUP_HUB._refcount == 0
assert _SIGINT_WAKEUP_HUB._subscribers == []
assert _ACTIVE_BRIDGE_TOKENS == []
assert safety_mod._SIGINT_DEFER_DEPTH == 0
assert safety_mod._SIGINT_DEFER_RECEIVED is False
assert safety_mod._SIGINT_DEFER_PREV_HANDLER is None
assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
assert signal.set_wakeup_fd(-1) == -1
assert tok.mode == CancelMode.NONE

next_ki = False
try:
    signal.raise_signal(signal.SIGINT)
except KeyboardInterrupt:
    next_ki = True
assert next_ki is True
assert tok.mode == CancelMode.NONE
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} err={proc.stderr!r}"


def test_sigint_reader_failure_aborts_before_blocked_logging_and_callback_errors():
    """Blocked log sink and failing earlier subscriber never delay ACTIVE_ABORT."""
    child_code = """
import errno
import logging
import os
import signal
import socket
import sys
import threading

from pyvar3.instruments.safety import (
    _SIGINT_WAKEUP_HUB,
    CancelMode,
    CancellationToken,
    SigintCancellationBridge,
)

signal.signal(signal.SIGINT, signal.default_int_handler)

inject = {"mode": None}
orig_os_read = os.read
orig_socketpair = getattr(socket, "socketpair", None)

def _faulty_os_read(fd, n):
    data = orig_os_read(fd, n)
    if fd == _SIGINT_WAKEUP_HUB._r_fd and inject["mode"] is not None:
        inject["mode"] = None
        raise OSError(errno.EIO, "injected blocked-log read error")
    return data

class _FaultyRecvSocket:
    def __init__(self, inner):
        self._inner = inner
    def recv(self, bufsize):
        data = self._inner.recv(bufsize)
        if inject["mode"] is not None:
            inject["mode"] = None
            raise OSError(errno.EIO, "injected blocked-log socket error")
        return data
    def __getattr__(self, name):
        return getattr(self._inner, name)

def _faulty_socketpair(*args, **kwargs):
    rs, ws = orig_socketpair(*args, **kwargs)
    return _FaultyRecvSocket(rs), ws

if os.name == "nt" and orig_socketpair is not None:
    socket.socketpair = _faulty_socketpair
else:
    os.read = _faulty_os_read

log_entered = threading.Event()
release_log = threading.Event()

class _BlockingHandler(logging.Handler):
    def emit(self, record):
        log_entered.set()
        release_log.wait(timeout=10.0)

safety_logger = logging.getLogger("pyvar3.instruments.safety")
old_level = safety_logger.level
blocker = _BlockingHandler(level=logging.ERROR)
safety_logger.addHandler(blocker)

tok = CancellationToken()
aborted_ev = threading.Event()
tok.add_listener(aborted_ev.set)

bad_sub_id = None
try:
    with SigintCancellationBridge(tok, stream=sys.stderr):
        def _bad_wakeup_cb():
            raise RuntimeError("boom wakeup")
        def _bad_failure_cb(_reason):
            raise RuntimeError("boom failure cb")
        _bad_wakeup_cb._pyvar3_on_reader_failure = _bad_failure_cb
        bad_sub_id, _ = _SIGINT_WAKEUP_HUB.subscribe(_bad_wakeup_cb)

        watcher = _SIGINT_WAKEUP_HUB._thread
        assert watcher is not None and watcher.is_alive()
        inject["mode"] = "eio"
        if os.name == "nt":
            _SIGINT_WAKEUP_HUB._w_sock.send(b"\\xfe")
        else:
            os.write(_SIGINT_WAKEUP_HUB._w_fd, b"\\xfe")

        assert aborted_ev.wait(timeout=2.0) is True
        assert tok.mode == CancelMode.ACTIVE_ABORT
        assert not _SIGINT_WAKEUP_HUB.c_wakeup_live
        watcher.join(timeout=2.0)
        assert not watcher.is_alive()
        assert log_entered.wait(timeout=2.0) is True
        assert release_log.is_set() is False

        release_log.set()
        if bad_sub_id is not None:
            _SIGINT_WAKEUP_HUB.unsubscribe(bad_sub_id, drain=False)
            bad_sub_id = None
finally:
    release_log.set()
    safety_logger.removeHandler(blocker)
    safety_logger.setLevel(old_level)
    os.read = orig_os_read
    if orig_socketpair is not None:
        socket.socketpair = orig_socketpair

assert signal.set_wakeup_fd(-1) == -1
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} err={proc.stderr!r}"


def test_safety_latch_durability_across_lock_creation_ancestor_retry_and_post_rename_eio(
    tmp_path, monkeypatch
):
    """Lock-created roots, ancestor sync retries, and post-rename EIOs publish durably."""
    import errno

    from pyvar3.instruments import safety as safety_mod
    from pyvar3.instruments.session import CrossProcessResourceLock

    if os.name == "nt":
        pytest.skip("Directory fsync test applies on POSIX hosts")

    synced: list[Path] = []
    real_fsync_dir = safety_mod._fsync_directory

    def _spy_fsync(directory: Path) -> None:
        synced.append(directory)
        real_fsync_dir(directory)

    monkeypatch.setattr(safety_mod, "_fsync_directory", _spy_fsync)

    # (a) CrossProcessResourceLock creating state_root syncs its parents cleanly.
    state_root = tmp_path / "lock_first_state"
    lock_dir = state_root / "resource_locks"
    latch_dir = state_root / "safety_latches"
    lock = CrossProcessResourceLock("MOCK::LOCK_FIRST", lock_dir=lock_dir)
    lock.acquire()
    try:
        scoped_syncs = [d for d in synced if d == tmp_path or tmp_path in d.parents]
        assert scoped_syncs[:2] == [tmp_path, state_root]
    finally:
        lock.release()

    synced.clear()
    latch_locked = SafetyLatch("MOCK::LOCK_FIRST", state_dir=latch_dir)
    latch_locked.mark_energized()
    assert state_root in synced
    assert latch_dir in synced

    # (b) One-shot EIO on ancestor dir sync keeps unconfirmed ancestors pending for retry.
    retry_parent = tmp_path / "retry_parent"
    retry_nested = retry_parent / "nested"
    retry_latches = retry_nested / "latches"
    injected_anc = {"done": False}

    def _fail_once_anc(directory: Path) -> None:
        if directory == retry_parent and not injected_anc["done"]:
            injected_anc["done"] = True
            raise OSError(errno.EIO, "one-shot ancestor sync failure")
        synced.append(directory)
        real_fsync_dir(directory)

    synced.clear()
    monkeypatch.setattr(safety_mod, "_fsync_directory", _fail_once_anc)
    latch_anc = SafetyLatch("MOCK::RETRY_ANC", state_dir=retry_latches)
    with pytest.raises(safety_mod.SafetyLatchError):
        latch_anc.mark_energized()
    assert injected_anc["done"] is True

    synced.clear()
    monkeypatch.setattr(safety_mod, "_fsync_directory", _spy_fsync)
    latch_anc.mark_energized()
    assert retry_parent in synced
    assert retry_nested in synced
    assert retry_latches in synced

    # (c) Post-rename EIO after os.replace does not count marker as durable until retry syncs.
    eio_latches = tmp_path / "post_rename_root" / "latches"
    eio_latches.mkdir(parents=True, exist_ok=True)
    latch_eio = SafetyLatch("MOCK::POST_RENAME", state_dir=eio_latches)
    injected_post = {"done": False}

    def _fail_once_post_rename(directory: Path) -> None:
        if directory == eio_latches and not injected_post["done"]:
            injected_post["done"] = True
            raise OSError(errno.EIO, "one-shot post-rename dir sync failure")
        synced.append(directory)
        real_fsync_dir(directory)

    monkeypatch.setattr(safety_mod, "_fsync_directory", _fail_once_post_rename)
    with pytest.raises(safety_mod.SafetyLatchError):
        latch_eio.mark_energized()
    assert injected_post["done"] is True
    assert latch_eio._latch_file is not None and latch_eio._latch_file.is_file()
    assert latch_eio.state == SafetyState.SAFE
    assert (
        SafetyLatch("MOCK::POST_RENAME", state_dir=eio_latches).state
        == SafetyState.UNKNOWN_OUTPUT_STATE
    )

    synced.clear()
    monkeypatch.setattr(safety_mod, "_fsync_directory", _spy_fsync)
    latch_eio.mark_energized()
    assert eio_latches in synced
    assert latch_eio.state == SafetyState.ENERGIZED
    latch_eio.clear_provisional_marker()
    assert latch_eio.state == SafetyState.SAFE


def test_foreign_wakeup_fd_or_asyncio_handler_never_disables_ctrl_c_or_clobbers_owner(tmp_path):
    """Displaced wakeup FD uses deduplicated Python fallback, fails closed, & preserves owner."""
    child_code = f"""
import asyncio
import os
import signal
import socket
import sys
import time

from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.exceptions import MeasurementAbortedError
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import (
    _ACTIVE_BRIDGE_TOKENS,
    _SIGINT_WAKEUP_HUB,
    CancelMode,
    CancellationToken,
    SigintCancellationBridge,
)
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

signal.signal(signal.SIGINT, signal.default_int_handler)

def _deliver_sigint():
    if os.name == "nt":
        signal.raise_signal(signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)

plan = ExperimentPlan(
    name="foreign_wakeup_fd_ctrl_c",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={{"Force": 1.0, "Return": 1.0}},
        max_abs_current_by_role={{"Force": 0.02, "Return": 0.02}},
    ),
    acquisition=AcquisitionSettings(output_format=21, step_delay_s=0.02),
)

# 1. Control: single genuine SIGINT without displacement stops ONLY at STOP_AFTER_CURVE.
tok_ctrl = CancellationToken()
with SigintCancellationBridge(tok_ctrl, stream=sys.stderr):
    _deliver_sigint()
    dl = time.monotonic() + 2.0
    while time.monotonic() < dl and tok_ctrl.mode == CancelMode.NONE:
        time.sleep(0.01)
    time.sleep(0.06)
    assert tok_ctrl.mode == CancelMode.STOP_AFTER_CURVE, tok_ctrl.mode
    assert tok_ctrl.is_active_abort is False

# 2. Displacing process-wide wakeup FD (via asyncio signal handler on POSIX, socketpair on NT)
#    must still escalate 2 genuine SIGINTs -> STOP_AFTER_CURVE -> ACTIVE_ABORT, fail closed for
#    new nested launches, and preserve the foreign owner's wakeup FD on teardown.
loop = None
foreign_r = None
foreign_w = None
foreign_fd = None

def _install_foreign_wakeup_owner():
    global loop, foreign_r, foreign_w, foreign_fd
    if os.name != "nt":
        loop = asyncio.new_event_loop()
        loop.add_signal_handler(signal.SIGTERM, lambda: None)
        cur_w = signal.set_wakeup_fd(-1)
        assert cur_w != -1
        signal.set_wakeup_fd(cur_w)
        foreign_fd = cur_w
    else:
        foreign_r, foreign_w = socket.socketpair()
        foreign_w.setblocking(False)
        foreign_fd = foreign_w.fileno()
        signal.set_wakeup_fd(foreign_fd, warn_on_full_buffer=False)

tok = CancellationToken()
emu = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
)

class _DisplaceAndSignalTransport(MockVisaTransport):
    def __init__(self, emulator, *, displace_on_xe: bool = False):
        super().__init__(emulator)
        self._xe_done = False
        self._displace_on_xe = displace_on_xe
    def write(self, cmd: str) -> None:
        super().write(cmd)
        if cmd.strip().upper() == "XE" and not self._xe_done:
            self._xe_done = True
            if self._displace_on_xe:
                _install_foreign_wakeup_owner()
                _deliver_sigint()
                time.sleep(0.05)
                _deliver_sigint()

backend = E5270BBackend(
    "MOCK::FOREIGN_WAKEUP",
    transport_factory=lambda _r, _t: _DisplaceAndSignalTransport(emu),
)

with SigintCancellationBridge(tok, stream=sys.stderr):
    _install_foreign_wakeup_owner()
    assert not _SIGINT_WAKEUP_HUB.c_wakeup_live

    # Nested bridge, worker launch, and direct SweepEngine.run() fail closed when wakeup
    # ownership was displaced.
    nested_failed = False
    try:
        with SigintCancellationBridge(tok, stream=sys.stderr):
            pass
    except RuntimeError:
        nested_failed = True
    assert nested_failed is True

    worker_failed = False
    try:
        SweepCallbackQueue().run_on_worker(
            SweepEngine(backend), plan, r"{tmp_path / 'fail_worker'}", cancel_token=tok
        )
    except RuntimeError:
        worker_failed = True
    assert worker_failed is True

    direct_failed = False
    try:
        SweepEngine(backend).run(plan, r"{tmp_path / 'fail_direct'}", cancel_token=tok)
    except RuntimeError:
        direct_failed = True
    assert direct_failed is True
    assert not backend.session.is_open

    # Two genuine SIGINTs via Python fallback still reach STOP_AFTER_CURVE -> ACTIVE_ABORT.
    _deliver_sigint()
    dl1 = time.monotonic() + 2.0
    while time.monotonic() < dl1 and tok.mode == CancelMode.NONE:
        time.sleep(0.01)
    assert tok.mode == CancelMode.STOP_AFTER_CURVE, tok.mode
    _deliver_sigint()
    dl2 = time.monotonic() + 2.0
    while time.monotonic() < dl2 and tok.mode != CancelMode.ACTIVE_ABORT:
        time.sleep(0.01)
    assert tok.mode == CancelMode.ACTIVE_ABORT, tok.mode

# Teardown must NOT clobber foreign_fd!
restored_check = signal.set_wakeup_fd(-1)
assert restored_check == foreign_fd, (restored_check, foreign_fd)
if loop is not None:
    signal.set_wakeup_fd(foreign_fd)
    loop.close()
if foreign_r is not None:
    foreign_r.close()
if foreign_w is not None:
    foreign_w.close()
assert _ACTIVE_BRIDGE_TOKENS == []

# 2b. Healthy launch followed by mid-run wakeup-FD displacement at XE still aborts cleanly
# via Python SIGINT fallback without clobbering the foreign wakeup FD.
tok_mid = CancellationToken()
loop_mid = None
foreign_r_mid = None
foreign_w_mid = None
emu_mid = FlexInstrumentEmulator(
    family=InstrumentFamily.E5270B,
    dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    step_delay_sim_s=0.05,
)
backend_mid = E5270BBackend(
    "MOCK::FOREIGN_WAKEUP_MID",
    transport_factory=lambda _r, _t: _DisplaceAndSignalTransport(emu_mid, displace_on_xe=True),
)
with SigintCancellationBridge(tok_mid, stream=sys.stderr):
    assert _SIGINT_WAKEUP_HUB.c_wakeup_live
    aborted_mid = False
    try:
        SweepEngine(backend_mid).run(plan, r"{tmp_path / 'aborted_mid'}", cancel_token=tok_mid)
    except MeasurementAbortedError as exc:
        aborted_mid = True
        assert exc.shutdown_report is not None and exc.shutdown_report.confirmed_safe
    assert aborted_mid is True

restored_mid = signal.set_wakeup_fd(-1)
assert restored_mid == foreign_fd, (restored_mid, foreign_fd)
if loop is not None:
    signal.set_wakeup_fd(foreign_fd)
    loop.close()
if foreign_r is not None:
    foreign_r.close()
if foreign_w is not None:
    foreign_w.close()
assert _ACTIVE_BRIDGE_TOKENS == []

# 3. Replacing BOTH SIGINT handler and wakeup FD fails closed and does not clobber foreign handler.
tok2 = CancellationToken()
foreign_hits = []
def _foreign_sigint_handler(sig, _frame):
    foreign_hits.append(sig)

with SigintCancellationBridge(tok2, stream=sys.stderr):
    signal.signal(signal.SIGINT, _foreign_sigint_handler)
    _install_foreign_wakeup_owner()
    worker_failed2 = False
    try:
        SweepCallbackQueue().run_on_worker(
            SweepEngine(backend), plan, r"{tmp_path / 'fail_worker2'}", cancel_token=tok2
        )
    except RuntimeError:
        worker_failed2 = True
    assert worker_failed2 is True
    direct_failed2 = False
    try:
        SweepEngine(backend).run(plan, r"{tmp_path / 'fail_direct2'}", cancel_token=tok2)
    except RuntimeError:
        direct_failed2 = True
    assert direct_failed2 is True
    assert not backend.session.is_open
assert signal.getsignal(signal.SIGINT) is _foreign_sigint_handler
signal.signal(signal.SIGINT, signal.default_int_handler)
signal.set_wakeup_fd(-1)
if loop is not None:
    loop.close()
if foreign_r is not None:
    foreign_r.close()
if foreign_w is not None:
    foreign_w.close()
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} err={proc.stderr!r}"


def test_two_process_latch_ancestor_durability_retry_syncs_chain_from_root(tmp_path):
    """Process-restart retry syncs full ancestor directory chain even after Process 1 EIO."""
    if os.name == "nt":
        pytest.skip("POSIX directory fsync test applies on POSIX hosts")

    retry_parent = tmp_path / "two_proc_parent"
    retry_nested = retry_parent / "nested"
    retry_latches = retry_nested / "latches"

    proc1_code = f"""
import errno
from pathlib import Path
from pyvar3.exceptions import SafetyLatchError
from pyvar3.instruments import safety as safety_mod

retry_parent = Path(r"{retry_parent}")
retry_latches = Path(r"{retry_latches}")
real_fsync_dir = safety_mod._fsync_directory

def _fail_anc(directory: Path) -> None:
    if directory == retry_parent:
        raise OSError(errno.EIO, "injected ancestor sync failure in process 1")
    real_fsync_dir(directory)

safety_mod._fsync_directory = _fail_anc
latch = safety_mod.SafetyLatch("MOCK::TWO_PROC", state_dir=retry_latches)
try:
    latch.mark_energized()
    raise AssertionError("Expected SafetyLatchError on Process 1 ancestor EIO")
except SafetyLatchError:
    pass
"""
    p1 = subprocess.run(
        [sys.executable, "-c", proc1_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert p1.returncode == 0, f"proc1 rc={p1.returncode} err={p1.stderr!r}"
    assert retry_latches.is_dir()

    # Persistent EIO in a fresh process still blocks reaching ENERGIZED.
    proc2_fail_code = proc1_code
    p2_fail = subprocess.run(
        [sys.executable, "-c", proc2_fail_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert p2_fail.returncode == 0, f"proc2_fail rc={p2_fail.returncode} err={p2_fail.stderr!r}"

    # Healthy Process 2 (fresh in-memory cache) syncs tmp_path, parent, nested, and leaf top-down.
    proc2_ok_code = f"""
from pathlib import Path
from pyvar3.instruments import safety as safety_mod

tmp_root = Path(r"{tmp_path}")
retry_parent = Path(r"{retry_parent}")
retry_nested = Path(r"{retry_nested}")
retry_latches = Path(r"{retry_latches}")
real_fsync_dir = safety_mod._fsync_directory
synced = []

def _spy_fsync(directory: Path) -> None:
    synced.append(directory)
    real_fsync_dir(directory)

safety_mod._fsync_directory = _spy_fsync
latch = safety_mod.SafetyLatch("MOCK::TWO_PROC", state_dir=retry_latches)
latch.mark_energized()
assert latch.state == safety_mod.SafetyState.ENERGIZED
scoped = [d for d in synced if d == tmp_root or tmp_root in d.parents]
assert scoped == [tmp_root, retry_parent, retry_nested, retry_latches], scoped
latch.clear_provisional_marker()
assert latch.state == safety_mod.SafetyState.SAFE
"""
    p2_ok = subprocess.run(
        [sys.executable, "-c", proc2_ok_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert p2_ok.returncode == 0, f"proc2_ok rc={p2_ok.returncode} err={p2_ok.stderr!r}"


def test_pyvisa_short_write_fails_cm0_and_latches_unknown_output_state(tmp_path):
    """Short/zero-byte PyVisaTransport.write raises CommunicationLostError & blocks safe flag."""
    from unittest.mock import MagicMock

    from pyvar3.exceptions import CommunicationLostError
    from pyvar3.instruments.session import PyVisaTransport

    emu = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    mock_dev = MagicMock()
    mock_dev.write_termination = "\n"
    mock_dev.encoding = "ascii"

    def _mock_write(cmd: str) -> int:
        if cmd.strip().upper() == "CM 0":
            return 0  # Simulated short/zero-byte write leaving auto-cal ON
        emu.write(cmd)
        return len((cmd + "\n").encode("ascii"))

    mock_dev.write.side_effect = _mock_write
    mock_dev.query.side_effect = lambda cmd: emu.query(cmd)
    mock_dev.read_raw.side_effect = lambda: emu.read_raw()
    mock_dev.read.side_effect = lambda: emu.read_raw().decode("ascii").rstrip("\r\n")
    mock_dev.read_stb.side_effect = lambda: emu.read_stb()

    transport = PyVisaTransport(mock_dev, timeout_ms=2500.0)
    with pytest.raises(CommunicationLostError, match="Incomplete VISA write"):
        transport.write("CM 0")
    assert emu.auto_cal_enabled is True

    latch = SafetyLatch("MOCK::SHORT_WRITE", state_dir=tmp_path / "latches")
    backend = E5270BBackend(
        "MOCK::SHORT_WRITE",
        safety_latch=latch,
        transport_factory=lambda _r, _t: transport,
    )
    backend.connect()
    try:
        report = backend.verified_safe_shutdown("short_write_check")
        assert report.confirmed_safe is False
        assert any("CM 0" in e and "Incomplete VISA write" in e for e in report.errors)
        assert emu.auto_cal_enabled is True
        assert latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
    finally:
        backend.close()
    assert SafetyLatch("MOCK::SHORT_WRITE", state_dir=tmp_path / "latches").state == (
        SafetyState.UNKNOWN_OUTPUT_STATE
    )


def test_session_boundary_close_lease_generation_and_query_short_write(tmp_path):
    """Covers Findings 1, 2 (teardown fallback), 5 (query write check/delay), and 6 (dir links)."""
    from unittest.mock import patch

    from pyvar3.instruments import safety as safety_mod
    from pyvar3.instruments import session as session_mod
    from pyvar3.instruments.session import PyVisaTransport

    # 1. Direct backend.close() while energized latches UNKNOWN_OUTPUT_STATE and rotates owner_id.
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    latch = SafetyLatch("MOCK::CLOSE_UNKNOWN", state_dir=tmp_path / "latch_close")
    backend = E5270BBackend(
        "MOCK::CLOSE_UNKNOWN",
        safety_latch=latch,
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    backend.connect()
    gen1 = backend.session_generation
    old_owner = latch._owner_id
    latch.mark_energized()
    backend._outputs_may_be_energized = True
    backend.close()
    assert latch._owner_id != old_owner
    assert SafetyLatch("MOCK::CLOSE_UNKNOWN", state_dir=tmp_path / "latch_close").state == (
        SafetyState.UNKNOWN_OUTPUT_STATE
    )

    # Verify generation-scoped close never closes a newer session generation, and
    # SafetyLatch blocks a new run until cleared.
    with pytest.raises(SafetyLatchError):
        SweepEngine(backend).run(
            ExperimentPlan(
                name="blocked_after_close",
                instrument_family=InstrumentFamily.E5270B,
                terminals=(
                    TerminalMapping(role="Force", slot=4, measure_current=True),
                    TerminalMapping(role="Return", slot=5, measure_current=True),
                ),
                inner_sweep=InnerSweepAxis(
                    role="Force", start_v=0.0, stop_v=0.2, steps=2, current_compliance_a=0.01
                ),
                constant_biases=(
                    ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
                ),
                protection=ProtectionPolicy(
                    max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
                    max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
                ),
                acquisition=AcquisitionSettings(output_format=21),
            ),
            tmp_path / "blocked_after_close",
        )
    latch.acknowledge_recovery("verified off")
    backend.connect()
    gen2 = backend.session_generation
    assert gen2 > gen1
    assert backend._close_if_generation(gen1) == []
    assert backend.session.is_open is True
    assert backend.session_generation == gen2

    # Concurrent SweepEngine run on same backend raises ResourceBusyError.
    plan = ExperimentPlan(
        name="lease_check",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=2, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    with backend._acquire_run_lease():
        with pytest.raises(ResourceBusyError, match="already has an active run"):
            SweepEngine(backend).run(plan, tmp_path / "busy_run")
    backend.close()

    # 2. PyVisaTransport.query() fails closed on short write and honors query_delay before read().
    dev = MagicMock()
    dev.write_termination = "\n"
    dev.encoding = "ascii"
    dev.query_delay = 0.02
    dev.write.return_value = 2  # short write for "*IDN?"
    t = PyVisaTransport(dev, timeout_ms=1000.0)
    with pytest.raises(CommunicationLostError, match="Incomplete VISA write"):
        t.query("*IDN?")
    dev.read.assert_not_called()

    call_events: list[tuple[str, float]] = []
    dev.write.side_effect = lambda cmd: (
        call_events.append(("w", 0.0)),
        len((cmd + "\n").encode("ascii")),
    )[1]
    dev.read.side_effect = lambda: (call_events.append(("r", 0.0)), "OK\r\n")[1]
    with patch.object(
        session_mod.time, "sleep", side_effect=lambda s: call_events.append(("sleep", s))
    ):
        assert t.query("*IDN?") == "OK\r\n"
    assert call_events == [("w", 0.0), ("sleep", 0.02), ("r", 0.0)]

    # 3. _has_unconfirmed_ancestor_dir_sync detects unconfirmed new sibling subdir link.
    if os.name != "nt":
        parent = tmp_path / "durable_parent"
        sub_a = parent / "sub_a"
        sub_b = parent / "sub_b"
        safety_mod._mkdir_durable(sub_a)
        safety_mod._fsync_directory(sub_a)
        safety_mod._mark_dir_confirmed(sub_a)
        assert safety_mod._has_unconfirmed_ancestor_dir_sync(sub_a) is False
        os.mkdir(sub_b)
        safety_mod._fsync_directory(sub_b)
        safety_mod._mark_dir_confirmed(sub_b)
        assert safety_mod._has_unconfirmed_ancestor_dir_sync(sub_b) is True
        safety_mod._mkdir_durable(sub_b)
        assert safety_mod._has_unconfirmed_ancestor_dir_sync(sub_b) is False

    # 4. Wakeup hub teardown with closed/invalid foreign FD falls back to -1 cleanly.
    sub_code = """
import signal, socket
from pyvar3.instruments import safety as safety_mod

tok = safety_mod.CancellationToken()
r_sock, w_sock = socket.socketpair()
w_sock.setblocking(False)
w_fd = w_sock.fileno()
try:
    with safety_mod.SigintCancellationBridge(tok):
        signal.set_wakeup_fd(w_fd, warn_on_full_buffer=False)
        real_swfd = signal.set_wakeup_fd
        def _bad_restore(fd, *a, **kw):
            if fd == w_fd:
                raise ValueError("closed foreign fd")
            return real_swfd(fd, *a, **kw)
        signal.set_wakeup_fd = _bad_restore
    assert safety_mod._SIGINT_WAKEUP_HUB._registered_wakeup_fd is None
    assert safety_mod._SIGINT_WAKEUP_HUB._wakeup_state == "inactive"
    assert real_swfd(-1) == -1
finally:
    r_sock.close()
    w_sock.close()
"""
    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"


def test_coupled_terminal_zero_bias_in_semantics_and_short_write_unt(tmp_path):
    """Findings 2 & 9b: coupled-terminal 0V setup, bare IN semantics, and UNT? short write."""
    from unittest.mock import MagicMock

    from pyvar3.exceptions import IncompleteVisaWriteError
    from pyvar3.instruments.capabilities import SMUModuleType, build_slot_capability
    from pyvar3.instruments.session import PyVisaTransport

    # 1. Coupled 100 kOhm DUT: Force applies 1 V/10 mA; Return has 1.1 uA ceiling (1 uA icomp).
    # Peak transient current on Return across ALL setup + teardown steps must never hit 10 uA!
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=100_000.0),
    )
    coupled_plan = ExperimentPlan(
        name="coupled_100k_tight_return",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=1.0, steps=3, current_compliance_a=0.01
        ),
        constant_biases=(
            ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=1e-6),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 1.1e-6},
        ),
        acquisition=AcquisitionSettings(output_format=21, auto_abort_on_compliance=False),
    )
    tr = MockVisaTransport(emu)
    backend = E5270BBackend("MOCK::COUPLED_100K", transport_factory=lambda _r, _t: tr)
    res = SweepEngine(backend).run(coupled_plan, tmp_path / "coupled_run")
    assert res.final_state == "COMPLETED"
    max_return_transient = max(abs(snap.get(5, 0.0)) for snap in emu.transient_current_trace)
    assert max_return_transient <= 1.1e-6 + 1e-12

    # 2. Bare IN on emulator zeros in descending voltage-range order and resets icomp to 100 uA.
    emu_in = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=100_000.0),
    )
    emu_in.handle_write("CN 4,5")
    emu_in.handle_write("DV 4,11,1.0,0.01")   # 2 V range on slot 4
    emu_in.handle_write("DV 5,14,1.0,1e-6")   # 100 V range on slot 5, 1 uA compliance
    emu_in.transient_current_trace.clear()
    emu_in.handle_write("IN")
    # Slot 5 (100 V range) zeroes FIRST -> resets slot 5 compliance to 100 uA while slot 4 = 1 V!
    assert len(emu_in.transient_current_trace) == 2
    assert abs(emu_in.transient_current_trace[0][5]) == pytest.approx(10e-6)
    assert abs(emu_in.transient_current_trace[1][5]) == pytest.approx(0.0)
    assert emu_in.forced_icomp[4] == pytest.approx(100e-6)
    assert emu_in.forced_icomp[5] == pytest.approx(100e-6)

    # Standalone emergency verified_safe_shutdown (no tracked _channel_programmed_state) emits
    # independent IN -> CL without sending pre-IN DV.
    emu_em = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    tr_em = MockVisaTransport(emu_em)
    tr_em.write("CN 4,5")
    tr_em.write("DV 4,0,1.0,0.01")
    hist_mark = len(tr_em.history)
    b_em = E5270BBackend("MOCK::EMERGENCY_SD", transport_factory=lambda _r, _t: tr_em)
    b_em.connect()
    try:
        rep_em = b_em.verified_safe_shutdown("manual_emergency")
        assert rep_em.confirmed_safe is True
        writes_em = [c for op, c in tr_em.history[hist_mark:] if op == "WRITE"]
        assert not any(c.startswith("DV ") for c in writes_em)
        assert {"IN", "CL", "CM 0"} <= set(writes_em)
    finally:
        b_em.close()

    # 3. Finding 9b: Short VISA write during UNT? 1 refuses manual_slots fallback & latches UNKNOWN.
    emu_unt = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    dev_short = MagicMock()
    dev_short.write_termination = "\n"
    dev_short.encoding = "ascii"
    dev_short.query_delay = 0.0

    def _short_unt_write(cmd: str) -> int:
        if cmd.strip().upper().startswith("UNT?"):
            return 2  # short write
        emu_unt.handle_write(cmd)
        return len((cmd + "\n").encode("ascii"))

    dev_short.write.side_effect = _short_unt_write
    dev_short.read.side_effect = lambda: emu_unt.handle_read_terminated().rstrip("\r\n")
    dev_short.read_stb.side_effect = lambda: emu_unt.read_stb()
    tr_short = PyVisaTransport(dev_short, timeout_ms=1000.0)
    latch_short = SafetyLatch("MOCK::UNT_SHORT_WRITE", state_dir=tmp_path / "latch_unt_short")
    b_short = E5270BBackend(
        "MOCK::UNT_SHORT_WRITE",
        safety_latch=latch_short,
        transport_factory=lambda _r, _t: tr_short,
    )
    b_short.connect()
    try:
        manual = {4: build_slot_capability(4, SMUModuleType.E5287A)}
        with pytest.raises(IncompleteVisaWriteError):
            b_short.discover_inventory(manual_slots=manual)
        assert latch_short.state == SafetyState.UNKNOWN_OUTPUT_STATE
    finally:
        b_short.close()


def test_armed_xe_session_close_ach_clear_and_callback_lease_guard(tmp_path):
    """Findings 3 & 4: session.close(), ACH/OFF no-reset init, armed XE, and callback lease."""
    from pyvar3.exceptions import InstrumentError, ResourceBusyError
    from pyvar3.experiment.compiler import PlanCompiler

    # 1. Calling backend.session.close() directly while energized latches UNKNOWN_OUTPUT_STATE.
    emu1 = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    latch1 = SafetyLatch("MOCK::DIRECT_SESS_CLOSE", state_dir=tmp_path / "latch_sc")
    b1 = E5270BBackend(
        "MOCK::DIRECT_SESS_CLOSE",
        safety_latch=latch1,
        transport_factory=lambda _r, _t: MockVisaTransport(emu1),
    )
    b1.connect()
    b1.initialize_session()
    cfg1 = PlanCompiler.compile(_resistor_plan(), default_lab_e5270b_inventory()).execution_config
    b1.configure_sweep(cfg1)
    assert b1._armed_session_generation == b1.session_generation
    b1.session.close()
    assert b1._armed_session_generation is None
    assert (
        SafetyLatch("MOCK::DIRECT_SESS_CLOSE", state_dir=tmp_path / "latch_sc").state
        == SafetyState.UNKNOWN_OUTPUT_STATE
    )
    latch1.acknowledge_recovery("verified off")

    # 2. Ambiguous XE write failure leaves outputs latched UNKNOWN on close() & __exit__().
    emu2 = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    tr2 = MockVisaTransport(emu2)
    orig_w2 = tr2.write

    def _fail_xe(cmd: str) -> None:
        if cmd.strip().upper() == "XE":
            raise TransportError("link dropped on XE")
        orig_w2(cmd)

    tr2.write = _fail_xe  # type: ignore[method-assign]
    latch2 = SafetyLatch("MOCK::AMBIG_XE", state_dir=tmp_path / "latch_xe")
    b2 = E5270BBackend(
        "MOCK::AMBIG_XE",
        safety_latch=latch2,
        transport_factory=lambda _r, _t: tr2,
    )
    b2.connect()
    b2.initialize_session()
    b2.configure_sweep(cfg1)
    with pytest.raises(TransportError, match="link dropped on XE"):
        b2.execute_inner_sweep(cfg1.expected_schema)
    b2.close()
    assert latch2.state == SafetyState.UNKNOWN_OUTPUT_STATE
    latch2.acknowledge_recovery("verified off")

    # 3. initialize_session(reset_instrument=False) fails on active LOP? and clears ACH remap.
    emu_ach = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_ach = MockVisaTransport(emu_ach)
    tr_ach.write("CN 4")
    latch_active_nr = SafetyLatch("MOCK::ACTIVE_NORESET", state_dir=tmp_path / "latch_active_nr")
    b_active = E5270BBackend(
        "MOCK::ACTIVE_NORESET",
        safety_latch=latch_active_nr,
        transport_factory=lambda _r, _t: tr_ach,
    )
    b_active.connect()
    try:
        with pytest.raises(InstrumentError, match="LOP\\?"):
            b_active.initialize_session(reset_instrument=False)
    finally:
        b_active.close()
    assert latch_active_nr.state == SafetyState.UNKNOWN_OUTPUT_STATE
    latch_active_nr.acknowledge_recovery("verified off")
    emu_ach.handle_write("CL")

    emu_ach.handle_write("ACH 1,4")
    assert emu_ach.channel_map == {4: 1}
    tr_ach2 = MockVisaTransport(emu_ach)
    b_noreset = E5270BBackend("MOCK::ACH_CLEAR", transport_factory=lambda _r, _t: tr_ach2)
    res_nr = SweepEngine(b_noreset).run(
        _resistor_plan(), tmp_path / "ach_clear_run", reset_instrument=False
    )
    assert res_nr.final_state == "COMPLETED"
    assert emu_ach.channel_map == {}
    # Confirm physical slot 4 (not slot 1!) measured the 1 kOhm resistor -> ~0.5 mA at 0.5 V!
    from pyvar3.storage.run_store import RunStore

    df_nr = RunStore.recover(res_nr.run_dir).dataframe
    assert abs(float(df_nr.iloc[-1]["meas_Force_I_A"])) == pytest.approx(0.0005, rel=0.05)

    # 4. Finding 4: Terminal on_chunk callback cannot mutate active backend; energization-gen bump
    # forces teardown re-shutdown if state changes while cached report exists.
    emu_cb = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    b_cb = E5270BBackend(
        "MOCK::CB_LEASE",
        transport_factory=lambda _r, _t: MockVisaTransport(emu_cb),
    )
    cb_errs: list[Exception] = []

    def _rogue_on_chunk(_chunk):
        try:
            b_cb.configure_sweep(cfg1)
        except Exception as exc:
            cb_errs.append(exc)

    res_cb = SweepEngine(b_cb).run(
        _resistor_plan(), tmp_path / "cb_lease_run", on_chunk=_rogue_on_chunk
    )
    assert res_cb.final_state == "COMPLETED"
    assert res_cb.shutdown_report.confirmed_safe is True
    assert len(cb_errs) == 1 and isinstance(cb_errs[0], ResourceBusyError)
    assert emu_cb.enabled_channels == set()

    # Same-thread energization_generation invalidation forces fresh shutdown before close.
    emu_gen = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_gen = MockVisaTransport(emu_gen)
    b_gen = E5270BBackend("MOCK::GEN_INVALID", transport_factory=lambda _r, _t: tr_gen)
    sd_calls = {"n": 0}
    orig_sd = b_gen.verified_safe_shutdown

    def _spy_sd(reason: str):
        sd_calls["n"] += 1
        return orig_sd(reason)

    def _invalidate_after_cached_shutdown(_chunk):
        # Runs after terminal _ensure_verified_shutdown cached shutdown_report_gen;
        # bump energization_generation + re-arm outputs so teardown re-runs shutdown.
        b_gen._energization_generation += 1
        b_gen._outputs_may_be_energized = True

    b_gen.verified_safe_shutdown = _spy_sd  # type: ignore[method-assign]
    res_gen = SweepEngine(b_gen).run(
        _resistor_plan(), tmp_path / "gen_invalid_run", on_chunk=_invalidate_after_cached_shutdown
    )
    assert res_gen.final_state == "COMPLETED"
    assert sd_calls["n"] == 2
    assert emu_gen.enabled_channels == set()


def test_worker_thread_bridge_requires_main_thread_wakeup_attestation(tmp_path):
    """Finding 7: Worker launch without main-thread probe must still reject displaced wakeup FD."""
    child_code = f"""
import asyncio, signal, socket, os, sys, threading
from pathlib import Path
from pyvar3.engine.sweep_engine import SweepCallbackQueue, SweepEngine
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import (
    _ACTIVE_BRIDGE_TOKENS,
    CancellationToken,
    SigintCancellationBridge,
)
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport

signal.signal(signal.SIGINT, signal.default_int_handler)

plan = ExperimentPlan(
    name="worker_attestation",
    instrument_family=InstrumentFamily.E5270B,
    terminals=(
        TerminalMapping(role="Force", slot=4, measure_current=True),
        TerminalMapping(role="Return", slot=5, measure_current=True),
    ),
    inner_sweep=InnerSweepAxis(
        role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=0.01
    ),
    constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
    protection=ProtectionPolicy(
        max_abs_voltage_by_role={{"Force": 1.0, "Return": 1.0}},
        max_abs_current_by_role={{"Force": 0.02, "Return": 0.02}},
    ),
    acquisition=AcquisitionSettings(output_format=21),
)

loop = None
r_sock = w_sock = None
foreign_fd = -1
tok = CancellationToken()
tr = MockVisaTransport(
    FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
)
backend = E5270BBackend("MOCK::WORKER_ATT", transport_factory=lambda _r, _t: tr)

with SigintCancellationBridge(tok, stream=sys.stderr):
    # Displace process wakeup FD WITHOUT touching _SIGINT_WAKEUP_HUB.c_wakeup_live on main!
    if os.name != "nt":
        loop = asyncio.new_event_loop()
        loop.add_signal_handler(signal.SIGTERM, lambda: None)
        foreign_fd = signal.set_wakeup_fd(-1)
        signal.set_wakeup_fd(foreign_fd)
    else:
        r_sock, w_sock = socket.socketpair()
        w_sock.setblocking(False)
        foreign_fd = w_sock.fileno()
        signal.set_wakeup_fd(foreign_fd, warn_on_full_buffer=False)

    worker_exc = []
    def _unattested_worker():
        try:
            SweepEngine(backend).run(plan, Path(r"{tmp_path / 'worker_fail'}"), cancel_token=tok)
        except BaseException as exc:
            worker_exc.append(exc)

    th = threading.Thread(target=_unattested_worker, daemon=True)
    th.start()
    th.join(timeout=5.0)
    assert len(worker_exc) == 1 and isinstance(worker_exc[0], RuntimeError), worker_exc
    assert tr.history == []

    # Off-main-thread SweepCallbackQueue.run_on_worker with a bridged token also fails closed!
    cbq_exc = []
    def _off_main_cbq():
        try:
            SweepCallbackQueue().run_on_worker(
                SweepEngine(backend), plan, Path(r"{tmp_path / 'cbq_fail'}"), cancel_token=tok
            )
        except BaseException as exc:
            cbq_exc.append(exc)

    th2 = threading.Thread(target=_off_main_cbq, daemon=True)
    th2.start()
    th2.join(timeout=5.0)
    assert len(cbq_exc) == 1 and isinstance(cbq_exc[0], RuntimeError), cbq_exc
    assert tr.history == []

restored = signal.set_wakeup_fd(-1)
assert restored == foreign_fd, (restored, foreign_fd)
if loop is not None:
    signal.set_wakeup_fd(foreign_fd)
    loop.close()
if r_sock is not None:
    r_sock.close()
if w_sock is not None:
    w_sock.close()
assert _ACTIVE_BRIDGE_TOKENS == []
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"


def test_review_6363302293_findings_1_to_4_safety_lifecycle(tmp_path):
    """Verify Findings 1-4 from Review #6363302293 in safety/session lifecycle."""
    from pyvar3.exceptions import InstrumentError, ResourceBusyError, ShutdownError
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.storage.run_store import RunStore

    cfg = PlanCompiler.compile(_resistor_plan(), default_lab_e5270b_inventory()).execution_config

    # Finding 1a: SweepEngine.run(reset_instrument=False) against live LOP? must record UNKNOWN!
    emu_live = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_live = MockVisaTransport(emu_live)
    tr_live.write("CN 4")
    latch_live = SafetyLatch("MOCK::NO_RESET_LIVE", state_dir=tmp_path / "latch_nr_live")
    b_live = E5270BBackend(
        "MOCK::NO_RESET_LIVE",
        safety_latch=latch_live,
        transport_factory=lambda _r, _t: tr_live,
    )
    hist_start = len(tr_live.history)
    run_nr_live = tmp_path / "run_nr_live"
    with pytest.raises(InstrumentError, match="LOP\\?"):
        SweepEngine(b_live).run(_resistor_plan(), run_nr_live, reset_instrument=False)
    # Must NOT have disturbed live outputs with IN/CL!
    writes_after = [c for op, c in tr_live.history[hist_start:] if op == "WRITE"]
    assert not any(c.startswith(("IN", "CL")) for c in writes_after)
    assert emu_live.enabled_channels == {4}
    assert SafetyLatch("MOCK::NO_RESET_LIVE", state_dir=tmp_path / "latch_nr_live").state == (
        SafetyState.UNKNOWN_OUTPUT_STATE
    )
    rec_nr = RunStore.recover(next(run_nr_live.iterdir()))
    assert rec_nr.status["state"] == "UNKNOWN_OUTPUT_STATE"
    assert rec_nr.shutdown_verified is False
    # Blocked until verified recovery!
    with pytest.raises(SafetyLatchError):
        SweepEngine(
            E5270BBackend(
                "MOCK::NO_RESET_LIVE",
                safety_latch=SafetyLatch(
                    "MOCK::NO_RESET_LIVE", state_dir=tmp_path / "latch_nr_live"
                ),
                transport_factory=lambda _r, _t: MockVisaTransport(emu_live),
            )
        ).run(_resistor_plan(), tmp_path / "run_nr_live_blocked")
    latch_live.acknowledge_recovery("verified off")

    # Finding 1b: Context exit latches UNKNOWN & raises ShutdownError if InstrumentError caught.
    emu_cm = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    tr_cm = MockVisaTransport(emu_cm)
    tr_cm.write("CN 4")
    latch_cm = SafetyLatch("MOCK::CM_NR", state_dir=tmp_path / "latch_cm_nr")
    b_cm = E5270BBackend(
        "MOCK::CM_NR", safety_latch=latch_cm, transport_factory=lambda _r, _t: tr_cm
    )
    with pytest.raises(ShutdownError, match="unexpected/unverified output state"):
        with b_cm:
            with pytest.raises(InstrumentError, match="LOP\\?"):
                b_cm.initialize_session(reset_instrument=False)
    assert emu_cm.enabled_channels == {4}
    assert latch_cm.state == SafetyState.UNKNOWN_OUTPUT_STATE
    latch_cm.acknowledge_recovery("verified off")

    # Finding 1c: Archived reason='never_energized' does NOT set shutdown_verified=True on disk.
    tok_ne = CancellationToken()
    tok_ne.request_active_abort("pre-cancel")
    ne_dir = tmp_path / "run_never_energized"
    with pytest.raises(MeasurementAbortedError) as exc_ne:
        SweepEngine(
            E5270BBackend(
                "MOCK::NEVER_EN",
                transport_factory=lambda _r, _t: MockVisaTransport(
                    FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
                ),
            )
        ).run(_resistor_plan(), ne_dir, cancel_token=tok_ne)
    assert exc_ne.value.run_dir is not None
    assert RunStore.recover(exc_ne.value.run_dir).shutdown_verified is False

    # Finding 2: Cancel arriving during execute_inner_sweep()'s mark_energized() skips XE.
    emu_xe = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_xe = MockVisaTransport(emu_xe)
    latch_xe = SafetyLatch("MOCK::CANCEL_MARK_XE", state_dir=tmp_path / "latch_mark_xe")
    b_xe = E5270BBackend(
        "MOCK::CANCEL_MARK_XE", safety_latch=latch_xe, transport_factory=lambda _r, _t: tr_xe
    )
    b_xe.connect()
    try:
        b_xe.initialize_session()
        b_xe.configure_sweep(cfg)
        tok_xe = CancellationToken()
        orig_mark_xe = latch_xe.mark_energized

        def _mark_then_cancel_xe() -> None:
            orig_mark_xe()
            tok_xe.request_active_abort("stop during mark_energized")

        latch_xe.mark_energized = _mark_then_cancel_xe  # type: ignore[method-assign]
        hist_xe = len(tr_xe.history)
        out_xe = b_xe.execute_inner_sweep(cfg.expected_schema, cancel_token=tok_xe)
        assert out_xe.aborted_by_user is True
        assert out_xe.salvaged_points == 0
        assert not [c for op, c in tr_xe.history[hist_xe:] if op == "WRITE" and c == "XE"]
        assert b_xe.outputs_may_be_energized is True
        assert b_xe.verified_safe_shutdown("post_cancel_cleanup").confirmed_safe is True
    finally:
        b_xe.close()

    # Finding 3: Init gating, ownership on discover/session/transport, & external-IO invalidation.
    emu_f3 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    b_f3 = E5270BBackend(
        "MOCK::F3_GATE", transport_factory=lambda _r, _t: MockVisaTransport(emu_f3)
    )
    b_f3.connect()
    try:
        with pytest.raises(InstrumentError, match="initialize_session"):
            b_f3.configure_sweep(cfg)
        with pytest.raises(InstrumentError, match="initialize_session"):
            b_f3.set_constant_biases([])
    finally:
        b_f3.close()

    # Worker callback cannot invoke discover_inventory, transport, or session open/deadline/close.
    cb_lease_errs: list[tuple[str, BaseException]] = []
    emu_cb = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    b_cb = E5270BBackend("MOCK::F3_CB", transport_factory=lambda _r, _t: MockVisaTransport(emu_cb))

    def _probe_lease_on_chunk(_chunk) -> None:
        ops = [
            ("discover", lambda: b_cb.discover_inventory()),
            ("tr_write", lambda: b_cb.transport.write("CN 4")),
            ("sess_tr_stb", lambda: b_cb.session.transport.read_stb()),
            ("sess_open", lambda: b_cb.session.open()),
            ("sess_deadline", lambda: b_cb.session.set_deadline_s(1.0)),
            ("sess_close", lambda: b_cb.session.close()),
        ]
        for label, fn in ops:
            try:
                fn()
            except BaseException as exc:
                cb_lease_errs.append((label, exc))

    res_cb = SweepEngine(b_cb).run(
        _resistor_plan(), tmp_path / "f3_cb_run", on_chunk=_probe_lease_on_chunk
    )
    assert res_cb.final_state == "COMPLETED"
    assert len(cb_lease_errs) == 6
    assert all(isinstance(exc, ResourceBusyError) for _, exc in cb_lease_errs), cb_lease_errs

    # Direct same-thread external I/O invalidates init/arm & cached shutdown_report reuse.
    emu_ext = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    b_ext = E5270BBackend(
        "MOCK::F3_EXT", transport_factory=lambda _r, _t: MockVisaTransport(emu_ext)
    )
    b_ext.connect()
    try:
        b_ext.initialize_session()
        b_ext.configure_sweep(cfg)
        b_ext.transport.write("DV 4,0,0.2,0.01")
        with pytest.raises(InstrumentError, match="armed sweep configuration"):
            b_ext.execute_inner_sweep(cfg.expected_schema)
        with pytest.raises(InstrumentError, match="initialize_session"):
            b_ext.configure_sweep(cfg)
        assert b_ext.outputs_may_be_energized is True
        assert b_ext.verified_safe_shutdown("ext_io_cleanup").confirmed_safe is True
    finally:
        b_ext.close()

    # Same-thread external transport I/O after verified_safe_shutdown forces fresh shutdown on exit.
    emu_ext2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    b_ext2 = E5270BBackend(
        "MOCK::F3_EXT2", transport_factory=lambda _r, _t: MockVisaTransport(emu_ext2)
    )
    sd_cnt = {"n": 0}
    orig_sd_ext2 = b_ext2.verified_safe_shutdown

    def _spy_sd_ext2(r: str):
        sd_cnt["n"] += 1
        return orig_sd_ext2(r)

    b_ext2.verified_safe_shutdown = _spy_sd_ext2  # type: ignore[method-assign]
    with b_ext2:
        b_ext2.initialize_session()
        b_ext2.configure_sweep(cfg)
        assert b_ext2.verified_safe_shutdown("mid_clean").confirmed_safe is True
        b_ext2.transport.write("CN 4")
    assert sd_cnt["n"] == 2
    assert emu_ext2.enabled_channels == set()

    # Finding 4a & 4b: Rejected duplicate connect preserves state; failed nonzero DV stays tracked.
    from pyvar3.instruments.base import BiasCommandSpec

    emu_f4 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_f4 = MockVisaTransport(emu_f4)
    b_f4 = E5270BBackend("MOCK::F4_STATE", transport_factory=lambda _r, _t: tr_f4)
    b_f4.connect()
    try:
        b_f4.initialize_session()
        b_f4.configure_sweep(cfg)
        orig_armed = b_f4._armed_session_generation
        orig_init = b_f4._initialized_session_generation
        with pytest.raises(ResourceBusyError):
            b_f4.connect()
        assert b_f4._armed_session_generation == orig_armed
        assert b_f4._initialized_session_generation == orig_init
        assert 4 in b_f4._channel_programmed_state

        # Ambiguous write failure on nonzero DV still tracks nonzero state for pre-IN zeroing.
        orig_w4 = tr_f4.write

        def _ambig_nz_dv(cmd: str) -> None:
            orig_w4(cmd)
            if cmd.startswith("DV 5,0,0.3,"):
                raise TransportError("ambiguous timeout after instrument accepted DV")

        tr_f4.write = _ambig_nz_dv  # type: ignore[method-assign]
        with pytest.raises(TransportError):
            b_f4.set_constant_biases(
                [
                    BiasCommandSpec(
                        slot=5,
                        voltage_v=0.3,
                        current_compliance_a=0.01,
                        source_range_code=0,
                    )
                ]
            )
        assert b_f4._channel_programmed_state[5][1] == pytest.approx(0.0)
        assert b_f4._channel_attempted_nonzero[5][1] == pytest.approx(0.3)

        # Next fail pre-IN DV zeroing during shutdown: error must remain in ShutdownReport while
        # emergency IN -> CL -> CM 0 -> LOP? -> WZ? -> ERR? still disconnect!
        def _fail_pre_zero_dv(cmd: str) -> None:
            if cmd.startswith("DV 5,0,0"):
                raise TransportError("pre-IN zero DV dropped")
            orig_w4(cmd)

        tr_f4.write = _fail_pre_zero_dv  # type: ignore[method-assign]
        rep_pz = b_f4.verified_safe_shutdown("pre_zero_test")
        assert rep_pz.confirmed_safe is False
        assert "PRE_ZERO_FAILED" in rep_pz.steps_executed
        assert "IN" in rep_pz.steps_executed and "CL" in rep_pz.steps_executed
        assert any("Pre-IN compliant zeroing" in e for e in rep_pz.errors)
        assert emu_f4.enabled_channels == set()

        tr_f4.write = orig_w4  # type: ignore[method-assign]
        assert b_f4.verified_safe_shutdown("recover_clean").confirmed_safe is True
    finally:
        b_f4.close()


def test_review_6363979391_findings_1_to_6_safety_and_wire_evidence(tmp_path):
    """Verify Round 40 remediation of Review #6363979391 & #6366016376 Findings 1-6."""
    import json

    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.instruments.base import BiasCommandSpec
    from pyvar3.instruments.capabilities import SweepMode
    from pyvar3.instruments.flex_parser import ExpectedSweepSchema
    from pyvar3.instruments.session import _GuardedTransportProxy

    # Finding 1: session.open() returns guarded proxy; mutating external I/O latches durable
    # ENERGIZED marker & blocks on UNKNOWN_OUTPUT_STATE while verified_safe_shutdown still runs.
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    f1_transports: list[MockVisaTransport] = []

    def _f1_factory(_r, _t) -> MockVisaTransport:
        tr_new = MockVisaTransport(emu1)
        f1_transports.append(tr_new)
        return tr_new

    latch1_dir = tmp_path / "latch_f1"
    latch1 = SafetyLatch("MOCK::R40_F1", state_dir=latch1_dir)
    b1 = E5270BBackend(
        "MOCK::R40_F1",
        safety_latch=latch1,
        transport_factory=_f1_factory,
    )
    opened_tr = b1.session.open()
    try:
        assert isinstance(opened_tr, _GuardedTransportProxy)
        opened_tr.write("CN 4")
        assert b1.outputs_may_be_energized is True
        assert latch1.state == SafetyState.ENERGIZED
        assert latch1._latch_file is not None and latch1._latch_file.is_file()
        assert json.loads(latch1._latch_file.read_text(encoding="utf-8"))["state"] == "ENERGIZED"
        assert (
            SafetyLatch("MOCK::R40_F1", state_dir=latch1_dir).state
            == SafetyState.UNKNOWN_OUTPUT_STATE
        )
        assert b1.verified_safe_shutdown("recover_open_proxy").confirmed_safe is True
    finally:
        b1.close()

    write_calls_before_block: list[str] = []
    b1.connect()
    try:
        tr1_cur = f1_transports[-1]
        orig_w1 = tr1_cur.write
        tr1_cur.write = lambda cmd: (write_calls_before_block.append(cmd), orig_w1(cmd))[1]  # type: ignore[method-assign]
        latch1.invalidate_owner_session(mark_unknown_reason="forced unknown test")
        write_calls_before_block.clear()
        with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
            b1.transport.write("CN 4")
        assert write_calls_before_block == []
        assert b1.verified_safe_shutdown("bypass_proxy_emergency").confirmed_safe is True
    finally:
        b1.close()

    # Finding 2: First failed pre-zero continues to remaining slots; state cleared only on OFF.
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr2 = MockVisaTransport(emu2)
    orig_w2 = tr2.write
    orig_q2 = tr2.query
    cmds2: list[str] = []
    fail_state2 = {"slot4_dv0": True, "lop": True}

    def _w2(cmd: str) -> None:
        cmds2.append(cmd)
        if fail_state2["slot4_dv0"] and cmd.startswith("DV 4,0,0"):
            raise TransportError("slot4 zero fault")
        orig_w2(cmd)

    def _q2(cmd: str) -> str:
        if fail_state2["lop"] and cmd.strip() == "LOP?":
            raise TransportError("lop transient fault")
        return orig_q2(cmd)

    tr2.write = _w2  # type: ignore[method-assign]
    tr2.query = _q2  # type: ignore[method-assign]
    b2 = E5270BBackend(
        "MOCK::R40_F2",
        safety_latch=SafetyLatch("MOCK::R40_F2", state_dir=tmp_path / "latch_f2"),
        transport_factory=lambda _r, _t: tr2,
    )
    plan_f2 = ExperimentPlan(
        name="f2_multi_slot",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=2, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=1.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 3.0, "Return": 3.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    fail_state2["slot4_dv0"] = False
    fail_state2["lop"] = False
    b2.connect()
    try:
        b2.initialize_session()
        b2.configure_sweep(PlanCompiler.compile(plan_f2, b2.discover_inventory()).execution_config)
        b2.set_constant_biases(
            [
                BiasCommandSpec(
                    slot=4, voltage_v=2.0, current_compliance_a=0.01, source_range_code=0
                ),
                BiasCommandSpec(
                    slot=5, voltage_v=1.0, current_compliance_a=0.01, source_range_code=0
                ),
            ]
        )
        fail_state2["slot4_dv0"] = True
        fail_state2["lop"] = True
        cmds2.clear()
        rep_f2_1 = b2.verified_safe_shutdown("f2_partial_zero")
        assert rep_f2_1.confirmed_safe is False
        assert "PRE_ZERO_FAILED" in rep_f2_1.steps_executed
        assert any(c.startswith("DV 5,0,0") for c in cmds2)
        assert b2.is_disconnect_verified_report(rep_f2_1) is False
        assert 4 in b2._channel_programmed_state and 5 in b2._channel_programmed_state

        fail_state2["lop"] = False
        rep_f2_2 = b2.verified_safe_shutdown("f2_verified_off_retry")
        assert rep_f2_2.confirmed_safe is False
        assert b2.is_disconnect_verified_report(rep_f2_2) is True
        assert rep_f2_2.disconnect_verified is True
        assert any("Pre-IN compliant zeroing" in e for e in rep_f2_2.transition_errors)
        assert "PRE_ZERO_FAILED" in rep_f2_2.steps_executed
        assert len(rep_f2_2.failed_attempts) == 1
        assert b2._channel_programmed_state == {}

        # Explicit follow-up recovery after verified disconnect recovers to SAFE.
        fail_state2["slot4_dv0"] = False
        assert b2.verified_safe_shutdown("f2_verified_off_recover").confirmed_safe is True

        # Also verify single-attempt PRE_ZERO_FAILED + LOP? OK clears state but keeps unsafe latch.
        b2.configure_sweep(PlanCompiler.compile(plan_f2, b2.discover_inventory()).execution_config)
        b2.set_constant_biases(
            [
                BiasCommandSpec(
                    slot=4, voltage_v=2.0, current_compliance_a=0.01, source_range_code=0
                ),
                BiasCommandSpec(
                    slot=5, voltage_v=1.0, current_compliance_a=0.01, source_range_code=0
                ),
            ]
        )
        fail_state2["slot4_dv0"] = True
        rep_f2_3 = b2.verified_safe_shutdown("f2_single_attempt_pz_fail")
        assert rep_f2_3.confirmed_safe is False
        assert "PRE_ZERO_FAILED" in rep_f2_3.steps_executed
        assert b2.is_disconnect_verified_report(rep_f2_3) is True
        assert b2._channel_programmed_state == {}

        fail_state2["slot4_dv0"] = False
        assert b2.verified_safe_shutdown("f2_clean_recover").confirmed_safe is True
    finally:
        b2.close()

    # Finding 3: SweepEngine retries when PRE_ZERO_FAILED accompanies unverified LOP?.
    emu3 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr3 = MockVisaTransport(emu3)
    orig_w3 = tr3.write
    orig_q3 = tr3.query
    plan3 = ExperimentPlan(
        name="f3_retry",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=2, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.5, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    f3_counts = {"dv5_0": 0, "lop": 0, "in": 0}

    def _w3(cmd: str) -> None:
        if cmd.strip() == "IN":
            f3_counts["in"] += 1
        if cmd.startswith("DV 5,0,0") and emu3.forced_voltages.get(5, 0.0) != 0.0:
            f3_counts["dv5_0"] += 1
            if f3_counts["dv5_0"] == 1:
                raise TransportError("transient pre-zero fail")
        orig_w3(cmd)

    def _q3(cmd: str) -> str:
        if cmd.strip() == "LOP?":
            f3_counts["lop"] += 1
            if f3_counts["lop"] == 1:
                raise TransportError("transient LOP? fail")
        return orig_q3(cmd)

    tr3.write = _w3  # type: ignore[method-assign]
    tr3.query = _q3  # type: ignore[method-assign]
    latch3 = SafetyLatch("MOCK::R40_F3", state_dir=tmp_path / "latch_f3")
    b3 = E5270BBackend("MOCK::R40_F3", safety_latch=latch3, transport_factory=lambda _r, _t: tr3)
    def _w3_xe(cmd: str) -> None:
        if cmd == "XE":
            raise TransportError("sweep XE fault after bias")
        _w3(cmd)

    tr3.write = _w3_xe  # type: ignore[method-assign]
    with pytest.raises(TransportError) as exc3:
        SweepEngine(b3).run(plan3, tmp_path / "run_f3")
    assert f3_counts["in"] == 2
    assert f3_counts["lop"] >= 2
    sd3 = exc3.value.shutdown_report  # type: ignore[attr-defined]
    assert sd3.confirmed_safe is False
    assert any("Pre-IN compliant zeroing" in e for e in sd3.errors)
    assert "LOP?" in sd3.steps_executed and "00" in (sd3.lop_response or "")
    assert latch3.state == SafetyState.UNKNOWN_OUTPUT_STATE

    # Finding 4: Disconnected idle backend returns not_attempted without mutating last_report.
    emu4 = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    latch4 = SafetyLatch("MOCK::R40_F4", state_dir=tmp_path / "latch_f4")
    b4 = E5270BBackend(
        "MOCK::R40_F4",
        safety_latch=latch4,
        transport_factory=lambda _r, _t: MockVisaTransport(emu4),
    )
    rep4_idle = b4.verified_safe_shutdown("idle_closed")
    assert rep4_idle.confirmed_safe is False
    assert rep4_idle.reason == "not_attempted"
    assert rep4_idle.steps_executed == ()
    assert latch4.state == SafetyState.SAFE
    assert latch4.last_report is None

    b4.connect()
    b4.initialize_session()
    rep4_open = b4.verified_safe_shutdown("open_verified")
    assert rep4_open.confirmed_safe is True
    b4.close()
    rep4_post = b4.verified_safe_shutdown("after_close")
    assert rep4_post.confirmed_safe is False
    assert rep4_post.reason == "not_attempted"
    assert latch4.state == SafetyState.SAFE
    assert latch4.last_report == rep4_open

    # Finding 5: Prior session's DCL escalation never suppresses next session's outer-bias
    # pre-zero; internal DCL invalidates init & arm generations.
    emu5 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    cmds5: list[str] = []
    fail_ab5 = {"fail": False}

    def _f5_factory(_r, _t) -> MockVisaTransport:
        tr_new = MockVisaTransport(emu5)
        orig_w5 = tr_new.write

        def _w5(cmd: str) -> None:
            cmds5.append(cmd)
            if fail_ab5["fail"] and cmd == "AB":
                raise TransportError("AB write failed")
            orig_w5(cmd)

        tr_new.write = _w5  # type: ignore[method-assign]
        return tr_new

    b5 = E5270BBackend(
        "MOCK::R40_F5",
        safety_latch=SafetyLatch("MOCK::R40_F5", state_dir=tmp_path / "latch_f5"),
        transport_factory=_f5_factory,
    )
    b5.connect()
    try:
        b5.initialize_session()
        inv5 = b5.discover_inventory()
        comp5 = PlanCompiler.compile(plan3, inv5)
        b5.configure_sweep(comp5.execution_config)
        assert b5._initialized_session_generation == b5.session_generation
        assert b5._armed_session_generation == b5.session_generation
        b5._acquisition_active = True
        fail_ab5["fail"] = True
        b5._interrupt_active_operation()
        assert b5._last_abort_escalated is True
        assert b5._initialized_session_generation is None
        assert b5._armed_session_generation is None
        with pytest.raises(InstrumentError, match="initialize_session"):
            b5.configure_sweep(comp5.execution_config)
        with pytest.raises(InstrumentError, match="initialize_session"):
            b5.set_constant_biases(
                [
                    BiasCommandSpec(
                        slot=5, voltage_v=1.5, current_compliance_a=0.01, source_range_code=0
                    )
                ]
            )
        assert b5.verified_safe_shutdown("s1_clean").confirmed_safe is True
    finally:
        b5.close()

    fail_ab5["fail"] = False
    b5._last_abort_escalated = True  # Simulate stale attribute surviving into next session.
    b5.connect()
    try:
        b5.initialize_session()
        b5.configure_sweep(comp5.execution_config)
        b5.set_constant_biases(
            [
                BiasCommandSpec(
                    slot=5, voltage_v=1.5, current_compliance_a=0.01, source_range_code=0
                )
            ]
        )
        cmds5.clear()
        rep5_s2 = b5.verified_safe_shutdown("s2_outer_bias")
        assert rep5_s2.confirmed_safe is True
        assert rep5_s2.abort_escalated_to_device_clear is False
        assert any(c.startswith("DV 5,0,0") for c in cmds5)
    finally:
        b5.close()

    # Finding 6: _salvage_partial_buffer keeps tail wire bytes and preserves collected bytes on
    # follow-up exceptions.
    emu6 = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    tr6 = MockVisaTransport(emu6)
    b6 = E5270BBackend(
        "MOCK::R40_F6",
        safety_latch=SafetyLatch("MOCK::R40_F6", state_dir=tmp_path / "latch_f6"),
        transport_factory=lambda _r, _t: tr6,
    )
    schema6 = ExpectedSweepSchema(
        fmt=21,
        fmt_mode=1,
        measured_channels=(4,),
        measured_types={4: "I"},
        source_channel=4,
        source_type="V",
        sweep_mode=SweepMode.LINEAR_SINGLE,
        steps=5,
    )
    payload6 = "000DI+0.000000E+00,  WDv+0.000000E+00,"
    b6.connect()
    try:
        emu6.data_buffer.clear()
        emu6.data_buffer.append(payload6)
        rb_ok = b6._salvage_partial_buffer(schema6)
        assert rb_ok.readback_ok is True
        assert rb_ok.raw_text == payload6
        assert rb_ok.raw_bytes == payload6.encode("ascii")

        emu6.data_buffer.clear()
        emu6.data_buffer.append(payload6)
        orig_stb6 = tr6.read_stb
        stb_hits6 = {"n": 0}

        def _stb6_late_err() -> int:
            stb_hits6["n"] += 1
            if stb_hits6["n"] >= 2:
                raise InstrumentTimeoutError("late stb fail after read_bytes")
            return orig_stb6()

        tr6.read_stb = _stb6_late_err  # type: ignore[method-assign]
        rb_err = b6._salvage_partial_buffer(schema6)
        assert rb_err.readback_ok is False
        assert rb_err.expected_nub == 2
        assert rb_err.raw_bytes is not None
        assert rb_err.raw_bytes.startswith(payload6[:-1].encode("ascii"))
    finally:
        b6.close()


def test_review_6366389619_and_6371276878_safety_and_abort_invariants(tmp_path):
    """Verify Round 41 fixes across Reviews #6366389619 (1-3) and #6371276878 (1, 2, 6)."""
    import pyvisa

    from pyvar3.exceptions import IncompleteVisaWriteError, InstrumentError, ShutdownError
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.hil.bringup import run_resistor_hil
    from pyvar3.instruments.base import BiasCommandSpec
    from pyvar3.instruments.capabilities import SweepMode
    from pyvar3.instruments.flex_parser import ExpectedSweepSchema

    # R1-1: Public backend.session.open() binds resolved canonical VISA identity BEFORE I/O.
    concrete_addr = "GPIB0::17::INSTR"
    latch_dir1 = tmp_path / "latch_r1_1"
    pre_latch = SafetyLatch(concrete_addr, state_dir=latch_dir1)
    pre_latch.mark_energized()
    pre_latch.record_shutdown(ShutdownReport(confirmed_safe=False, reason="prior_fault"))
    assert pre_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE

    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )

    class _AliasHandle(pyvisa.resources.MessageBasedResource):
        _session = None
        timeout = 5000.0
        read_termination = "\n"
        write_termination = "\n"

        def __init__(self, rname: str, emulator: FlexInstrumentEmulator) -> None:
            self._rname = rname
            self._emu = emulator
            self._last_tx: str | None = None

        @property
        def resource_name(self) -> str:
            return self._rname

        def write(self, cmd: str):
            self._last_tx = cmd
            if not cmd.strip().endswith("?"):
                self._emu.handle_write(cmd)
            return len((cmd + "\n").encode("ascii"))

        def read(self) -> str:
            if self._last_tx is not None and self._last_tx.strip().endswith("?"):
                return self._emu.handle_query(self._last_tx)
            return self._emu.handle_read()

        def read_raw(self) -> bytes:
            return self.read().encode("ascii")

        def read_bytes(self, count: int, break_on_termchar: bool = False) -> bytes:
            return self._emu.handle_read_bytes(count, break_on_termchar=break_on_termchar)

        def read_stb(self) -> int:
            return self._emu.read_stb()

        def clear(self) -> None:
            self._emu.handle_clear()

        def close(self) -> None:
            return None

    class _AliasRM:
        def resource_info(self, _name: str):
            raise RuntimeError("pre-open resource_info unavailable")

        def open_resource(self, _name: str, **_kwargs):
            return _AliasHandle(concrete_addr, emu1)

    alias_latch = SafetyLatch("LAB_SMU_ALIAS", state_dir=latch_dir1)
    b_alias = E5270BBackend(
        "LAB_SMU_ALIAS",
        safety_latch=alias_latch,
        resource_manager=_AliasRM(),
    )
    b_alias.session.open()
    try:
        assert alias_latch.normalized_resource == concrete_addr
        assert alias_latch.state == SafetyState.UNKNOWN_OUTPUT_STATE
        with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
            b_alias.initialize_session()
        assert b_alias.verified_safe_shutdown("recover_via_resolved_addr").confirmed_safe is True
        assert alias_latch.state == SafetyState.SAFE
        assert pre_latch.state == SafetyState.SAFE
    finally:
        b_alias.close()

    # R1-2: Rejected 0 V DV write preserves prior nonzero bias for pre-IN shutdown zeroing.
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr2 = MockVisaTransport(emu2)
    orig_q2 = tr2.query
    state2 = {"reject_zero_err": False, "capture_shutdown": False}
    sd_cmds2: list[str] = []

    def _q2(cmd: str) -> str:
        u = cmd.strip().upper()
        if state2["reject_zero_err"] and u.startswith("ERR?"):
            state2["reject_zero_err"] = False
            return "124,0,0,0\r\n"
        return orig_q2(cmd)

    orig_w2 = tr2.write

    def _w2(cmd: str) -> None:
        if state2["capture_shutdown"]:
            sd_cmds2.append(cmd)
        orig_w2(cmd)

    tr2.query = _q2  # type: ignore[method-assign]
    tr2.write = _w2  # type: ignore[method-assign]
    b2 = E5270BBackend(
        "MOCK::R41_R1_2",
        safety_latch=SafetyLatch("MOCK::R41_R1_2", state_dir=tmp_path / "latch_r1_2"),
        transport_factory=lambda _r, _t: tr2,
    )
    b2.connect()
    try:
        b2.initialize_session()
        b2._io.write("CN 4")
        b2.set_constant_biases(
            [BiasCommandSpec(slot=4, voltage_v=5.0, current_compliance_a=0.01, source_range_code=0)]
        )
        assert b2._channel_programmed_state[4][1] == pytest.approx(5.0)
        state2["reject_zero_err"] = True
        with pytest.raises(InstrumentError, match="124"):
            b2.set_constant_biases(
                [
                    BiasCommandSpec(
                        slot=4,
                        voltage_v=0.0,
                        current_compliance_a=0.01,
                        source_range_code=0,
                    )
                ]
            )
        assert b2._channel_programmed_state[4][1] == pytest.approx(5.0)
        state2["capture_shutdown"] = True
        rep2 = b2.verified_safe_shutdown("r1_2_after_rejected_zero")
        assert rep2.confirmed_safe is True
        assert any(c.startswith("DV 4,0,0.0,0.01") for c in sd_cmds2)
    finally:
        b2.close()

    # R1-3(a): ERR? transition failure drained on Attempt 1 stays unsafe across retry OFF.
    plan3 = ExperimentPlan(
        name="r1_3_err_retry",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=3, current_compliance_a=0.01
        ),
        constant_biases=(
            ConstantBias(role="Return", voltage_v=0.2, current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    emu3 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr3 = MockVisaTransport(emu3)
    orig_q3 = tr3.query
    orig_w3 = tr3.write
    r3_state = {"in_sd": False, "err_count": 0}

    def _w3(cmd: str) -> None:
        if cmd.strip().upper().startswith("IN"):
            r3_state["in_sd"] = True
        orig_w3(cmd)

    def _q3(cmd: str) -> str:
        if r3_state["in_sd"] and cmd.strip().upper().startswith("ERR?"):
            r3_state["err_count"] += 1
            if r3_state["err_count"] == 1:
                return "124,0,0,0\r\n"
        return orig_q3(cmd)

    tr3.write = _w3  # type: ignore[method-assign]
    tr3.query = _q3  # type: ignore[method-assign]
    latch3 = SafetyLatch("MOCK::R41_R1_3A", state_dir=tmp_path / "latch_r1_3a")
    b3 = E5270BBackend("MOCK::R41_R1_3A", safety_latch=latch3, transport_factory=lambda _r, _t: tr3)
    with pytest.raises(ShutdownError) as exc3:
        SweepEngine(b3).run(plan3, tmp_path / "run_r1_3a")
    sd3 = exc3.value.shutdown_report  # type: ignore[attr-defined]
    assert sd3.disconnect_verified is True
    assert sd3.confirmed_safe is False
    assert any("Shutdown ERR? nonzero codes: [124]" in e for e in sd3.transition_errors)
    assert any("Shutdown ERR? nonzero codes: [124]" in e for e in sd3.errors)
    assert r3_state["err_count"] == 2
    assert latch3.state == SafetyState.UNKNOWN_OUTPUT_STATE

    # R1-3(b): Failed DCL escalation does NOT skip pre-zero and stays confirmed_safe=False.
    emu3b = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr3b = MockVisaTransport(emu3b)
    cmds3b: list[str] = []
    orig_w3b = tr3b.write
    tr3b.write = lambda c: (cmds3b.append(c), orig_w3b(c))[1]  # type: ignore[method-assign]
    b3b = E5270BBackend(
        "MOCK::R41_R1_3B",
        safety_latch=SafetyLatch("MOCK::R41_R1_3B", state_dir=tmp_path / "latch_r1_3b"),
        transport_factory=lambda _r, _t: tr3b,
    )
    b3b.connect()
    try:
        b3b.initialize_session()
        b3b.configure_sweep(PlanCompiler.compile(plan3, b3b.discover_inventory()).execution_config)
        b3b.set_constant_biases(
            [BiasCommandSpec(slot=5, voltage_v=0.4, current_compliance_a=0.01, source_range_code=0)]
        )
        b3b._last_abort_escalated = True
        b3b._last_abort_dcl_succeeded = False
        b3b._last_abort_latency_s = 0.05
        b3b._last_abort_session_generation = b3b.session_generation
        b3b._last_abort_energization_generation = b3b.energization_generation
        cmds3b.clear()
        rep3b = b3b.verified_safe_shutdown("failed_dcl_still_prezeros")
        assert rep3b.confirmed_safe is False
        assert rep3b.disconnect_verified is True
        assert rep3b.abort_escalated_to_device_clear is True
        assert rep3b.abort_latency_s == pytest.approx(0.05)
        assert any(c.startswith("DV 5,0,0") for c in cmds3b)
        assert any("Device Clear failed" in e for e in rep3b.transition_errors)
    finally:
        b3b.close()

    # R2-1: Short write during read-only discovery closes without IN/CL/CM 0 writes.
    for reset_flag in (False, True):
        emu4 = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr4 = MockVisaTransport(emu4)
        orig_q4 = tr4.query
        writes4: list[str] = []
        orig_w4 = tr4.write

        def _w4(cmd: str, _log=writes4, _orig=orig_w4) -> None:
            _log.append(cmd)
            _orig(cmd)

        def _short_on_idn(cmd: str, _orig=orig_q4) -> str:
            if cmd.strip().upper() == "*IDN?":
                raise IncompleteVisaWriteError(
                    "Incomplete VISA write('*IDN?'): wrote 2 of 6 byte(s)"
                )
            return _orig(cmd)

        tr4.write = _w4  # type: ignore[method-assign]
        tr4.query = _short_on_idn  # type: ignore[method-assign]
        latch4 = SafetyLatch(
            f"MOCK::R41_R2_1_{reset_flag}", state_dir=tmp_path / f"latch_r2_1_{reset_flag}"
        )
        b4 = E5270BBackend(
            f"MOCK::R41_R2_1_{reset_flag}",
            safety_latch=latch4,
            transport_factory=lambda _r, _t, _tr=tr4: _tr,
        )
        with pytest.raises(IncompleteVisaWriteError):
            SweepEngine(b4).run(
                plan3, tmp_path / f"run_r2_1_{reset_flag}", reset_instrument=reset_flag
            )
        assert writes4 == []
        assert b4.session.is_open is False
        assert latch4.state == SafetyState.UNKNOWN_OUTPUT_STATE

    # R2-2: Direct SDK fmt_mode=0 pre-zeros actual armed slot; conflicting schema rejected pre-I/O.
    emu5 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr5 = MockVisaTransport(emu5)
    b5 = E5270BBackend(
        "MOCK::R41_R2_2",
        safety_latch=SafetyLatch("MOCK::R41_R2_2", state_dir=tmp_path / "latch_r2_2"),
        transport_factory=lambda _r, _t: tr5,
    )
    plan5 = replace(
        plan3,
        constant_biases=(
            ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.002),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=3, current_compliance_a=0.002
        ),
    )
    b5.connect()
    try:
        b5.initialize_session(fmt=21, fmt_mode=0)
        inv_ok5 = b5.discover_inventory()
        cfg5 = PlanCompiler.compile(plan5, inv_ok5).execution_config
        b5.configure_sweep(cfg5)
        bad_schema5 = ExpectedSweepSchema(
            fmt=21,
            fmt_mode=1,
            measured_channels=(4,),
            measured_types={4: "I"},
            source_channel=5,
            source_type="V",
            sweep_mode=SweepMode.LINEAR_SINGLE,
            steps=3,
        )
        hist_before_bad = len(tr5.history)
        with pytest.raises(InstrumentError, match="disagrees with armed inner sweep slot"):
            b5.execute_inner_sweep(bad_schema5)
        assert tr5.history[hist_before_bad:] == []

        schema_mode0 = ExpectedSweepSchema(
            fmt=21,
            fmt_mode=0,
            measured_channels=(4,),
            measured_types={4: "I"},
            source_channel=None,
            source_type="V",
            sweep_mode=SweepMode.LINEAR_SINGLE,
            steps=3,
        )
        out5 = b5.execute_inner_sweep(schema_mode0)
        assert out5.parsed.is_complete is True
        hist_before_sd5 = len(tr5.history)
        rep5 = b5.verified_safe_shutdown("r2_2_fmt_mode_0")
        assert rep5.confirmed_safe is True
        sd_writes5 = [cmd for op, cmd in tr5.history[hist_before_sd5:] if op == "WRITE"]
        in_idx5 = next(i for i, cmd in enumerate(sd_writes5) if cmd == "IN")
        assert any(cmd.startswith("DV 4,0,0.0,0.002") for cmd in sd_writes5[:in_idx5])
    finally:
        b5.close()

    # R2-6: Ordinary AB abort retains finite abort_latency_s in ShutdownReport and HIL report.
    emu6 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.02,
    )
    b6_abort = E5270BBackend(
        "MOCK::R41_R2_6",
        safety_latch=SafetyLatch("MOCK::R41_R2_6", state_dir=tmp_path / "latch_r2_6"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu6),
    )
    tok6 = CancellationToken()
    long_plan6 = replace(
        plan5,
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=30, current_compliance_a=0.01
        ),
        acquisition=AcquisitionSettings(output_format=21, step_delay_s=0.02),
    )
    with pytest.raises(MeasurementAbortedError) as exc6:
        SweepEngine(b6_abort).run(
            long_plan6,
            tmp_path / "run_r2_6",
            cancel_token=tok6,
            on_xe_in_flight=lambda: tok6.request_active_abort("ordinary AB latency"),
        )
    sd6 = exc6.value.shutdown_report  # type: ignore[attr-defined]
    assert sd6.confirmed_safe is True
    assert sd6.abort_escalated_to_device_clear is False
    assert sd6.abort_latency_s is not None and sd6.abort_latency_s >= 0.0

    hil_rep6 = run_resistor_hil(
        "MOCK::HIL_ABORT_LATENCY",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_r2_6",
        transport_factory=lambda _r, _t: MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
                step_delay_sim_s=0.002,
            )
        ),
    )
    ab_chk6 = hil_rep6["checks"]["active_abort_check"]
    assert ab_chk6["passed"] is True
    assert ab_chk6["escalated_to_device_clear"] is False
    assert ab_chk6["abort_latency_s"] is not None and ab_chk6["abort_latency_s"] >= 0.0

    # Subsequent non-abort operation on same session must not reuse stale abort_latency_s.
    b6_abort.connect()
    try:
        b6_abort.initialize_session()
        b6_abort.configure_sweep(
            PlanCompiler.compile(plan5, b6_abort.discover_inventory()).execution_config
        )
        b6_abort.set_constant_biases(
            [BiasCommandSpec(slot=4, voltage_v=0.1, current_compliance_a=0.01, source_range_code=0)]
        )
        rep6_next = b6_abort.verified_safe_shutdown("non_abort_next_op")
        assert rep6_next.confirmed_safe is True
        assert rep6_next.abort_latency_s is None
        assert rep6_next.abort_escalated_to_device_clear is False
    finally:
        b6_abort.close()


def test_review_6371868258_safety_lifecycle_and_sdk_invariants(tmp_path):
    """Verify Review #6371868258 Findings 1, 2, 3, 4, 5a, 5b, and 6 end-to-end."""
    from dataclasses import replace

    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.instruments.base import BiasCommandSpec
    from pyvar3.instruments.capabilities import InstrumentFamily, SweepMode
    from pyvar3.instruments.flex_parser import ExpectedSweepSchema

    plan = _resistor_plan()

    # Finding 1: Reopening in durable UNKNOWN_OUTPUT_STATE for a read-only session must NOT
    # auto-issue IN/CL/CM 0 on __exit__ and must keep UNKNOWN_OUTPUT_STATE intact.
    res1 = "MOCK::R42_F1"
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    faults1 = FaultInjectionConfig(fail_shutdown_cmd_prefix="CL")
    tr1_list: list[MockVisaTransport] = []

    def _fac1(_r, _t) -> MockVisaTransport:
        t = MockVisaTransport(emu1, faults=faults1)
        tr1_list.append(t)
        return t

    latch1 = SafetyLatch(res1, state_dir=tmp_path / "latch_r42_f1")
    b1 = E5270BBackend(res1, safety_latch=latch1, transport_factory=_fac1)
    inv1 = default_lab_e5270b_inventory(verified_via_discovery=True)
    comp1 = PlanCompiler.compile(plan, inv1)
    try:
        with pytest.raises(ShutdownError):
            with b1:
                b1.initialize_session()
                b1.configure_sweep(comp1.execution_config)
        assert latch1.state == SafetyState.UNKNOWN_OUTPUT_STATE

        # Second read-only session must exit quietly without sending IN/CL/CM 0/*RST.
        faults1.fail_shutdown_cmd_prefix = None
        with b1:
            st_ro = b1.probe_readonly_status()
            assert st_ro["wz"] == "0"
            assert b1.discover_inventory().model == "E5270B"
        writes_ro = [cmd for op, cmd in tr1_list[-1].history if op == "WRITE"]
        assert not any(c in ("IN", "CL", "CM 0", "*RST") for c in writes_ro)
        assert latch1.state == SafetyState.UNKNOWN_OUTPUT_STATE
    finally:
        latch1.acknowledge_recovery("Test F1 cleanup")

    # Finding 2: (a) Ambiguous XE write failure runs abort + invalidates arm so direct retry
    # fails; (b) double AB+DCL failure keeps _unresolved_operation=True blocking ordinary commands.
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr2 = MockVisaTransport(emu2)
    b2 = E5270BBackend(
        "MOCK::R42_F2",
        safety_latch=SafetyLatch("MOCK::R42_F2", state_dir=tmp_path / "latch_r42_f2"),
        transport_factory=lambda _r, _t: tr2,
    )
    b2.connect()
    try:
        b2.initialize_session()
        inv2 = b2.discover_inventory()
        cfg2 = PlanCompiler.compile(plan, inv2).execution_config
        b2.configure_sweep(cfg2)
        orig_w2 = tr2.write
        fail_state2 = {"fail_xe": True, "fail_ab": False, "fail_dcl": False}

        def _w2(cmd: str) -> None:
            if fail_state2["fail_xe"] and cmd.strip() == "XE":
                raise TransportError("ambiguous XE delivery")
            if fail_state2["fail_ab"] and cmd.strip() == "AB":
                raise TransportError("AB failed")
            orig_w2(cmd)

        orig_clr2 = tr2.clear

        def _clr2() -> None:
            if fail_state2["fail_dcl"]:
                raise TransportError("DCL failed")
            orig_clr2()

        tr2.write = _w2  # type: ignore[method-assign]
        tr2.clear = _clr2  # type: ignore[method-assign]
        with pytest.raises(TransportError, match="ambiguous XE delivery"):
            b2.execute_inner_sweep(cfg2.expected_schema)
        assert any(op == "WRITE" and cmd == "AB" for op, cmd in tr2.history)
        assert b2._armed_session_generation is None
        with pytest.raises(InstrumentError, match="armed sweep configuration"):
            b2.execute_inner_sweep(cfg2.expected_schema)

        # Now fail XE AND fail both AB and DCL -> unresolved_operation blocks all ordinary ops.
        fail_state2["fail_xe"] = True
        fail_state2["fail_ab"] = True
        fail_state2["fail_dcl"] = True
        b2.configure_sweep(cfg2)
        with pytest.raises(TransportError, match="ambiguous XE delivery"):
            b2.execute_inner_sweep(cfg2.expected_schema)
        assert b2._unresolved_operation is True
        assert b2._acquisition_active is True
        with pytest.raises(InstrumentError, match="unresolved"):
            b2.execute_inner_sweep(cfg2.expected_schema)
        with pytest.raises(InstrumentError, match="unresolved"):
            b2.configure_sweep(cfg2)
        with pytest.raises(InstrumentError, match="unresolved"):
            b2.set_constant_biases(
                [
                    BiasCommandSpec(
                        slot=5, voltage_v=0.0, current_compliance_a=0.01, source_range_code=0
                    )
                ]
            )
        with pytest.raises(InstrumentError, match="unresolved"):
            b2.initialize_session()

        fail_state2["fail_ab"] = False
        fail_state2["fail_dcl"] = False
        rep2 = b2.verified_safe_shutdown("resolve_xe")
        assert rep2.confirmed_safe is False
        assert rep2.disconnect_verified is True
        assert any("Device Clear failed" in e for e in rep2.transition_errors)
        assert len(rep2.failed_attempts) == 1
        assert b2._unresolved_operation is False
        assert b2._acquisition_active is False
        rep2_recover = b2.verified_safe_shutdown("resolve_xe_recover")
        assert rep2_recover.confirmed_safe is True
        assert rep2_recover.failed_attempts == ()
    finally:
        b2.close()

    # Finding 3: Uncertain compliance-tightening bias write (both nonzero and 0 V) never loosens
    # pre-zero compliance back to the older accepted higher value.
    for test_v, tag_f3 in ((1.5, "nz"), (0.0, "zero")):
        emu3 = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr3 = MockVisaTransport(emu3)
        b3 = E5270BBackend(
            f"MOCK::R42_F3_{tag_f3}",
            safety_latch=SafetyLatch(
                f"MOCK::R42_F3_{tag_f3}", state_dir=tmp_path / f"latch_r42_f3_{tag_f3}"
            ),
            transport_factory=lambda _r, _t, _tr=tr3: _tr,
        )
        b3.connect()
        try:
            b3.initialize_session()
            b3.discover_inventory()
            # Enable slots and accept 0.1 A compliance at 1.0 V on slot 5.
            cfg3 = PlanCompiler.compile(plan, inv1).execution_config
            b3.configure_sweep(cfg3)
            b3.set_constant_biases(
                [
                    BiasCommandSpec(
                        slot=5, voltage_v=1.0, current_compliance_a=0.1, source_range_code=12
                    )
                ]
            )
            assert b3._channel_programmed_state[5] == (12, 1.0, 0.1)

            orig_w3 = tr3.write

            def _ambig_tighten(cmd: str, _orig=orig_w3) -> None:
                _orig(cmd)
                if cmd.startswith("DV 5,12,") and ",0.001" in cmd:
                    raise TransportError("ambiguous tightened DV")

            tr3.write = _ambig_tighten  # type: ignore[method-assign]
            with pytest.raises(TransportError):
                b3.set_constant_biases(
                    [
                        BiasCommandSpec(
                            slot=5,
                            voltage_v=test_v,
                            current_compliance_a=0.001,
                            source_range_code=12,
                        )
                    ]
                )
            tr3.write = orig_w3  # type: ignore[method-assign]
            hist_before_sd3 = len(tr3.history)
            rep3 = b3.verified_safe_shutdown(f"strict_icomp_{tag_f3}")
            assert rep3.confirmed_safe is True
            sd_writes3 = [cmd for op, cmd in tr3.history[hist_before_sd3:] if op == "WRITE"]
            in_idx3 = next(i for i, cmd in enumerate(sd_writes3) if cmd == "IN")
            pre_zero_slot5 = [c for c in sd_writes3[:in_idx3] if c.startswith("DV 5,")]
            assert len(pre_zero_slot5) == 1
            assert pre_zero_slot5[0].endswith(",0.001")
        finally:
            b3.close()

    # Finding 4: Fatal Shutdown (128) or Interlock (8) on post-read poll preserves data and stops
    # 2-curve sweep before starting curve 1 (also invalidating direct SDK arm).
    plan_2c = replace(
        plan,
        outer_axes=(
            OuterVoltageAxis(role="Return", values_v=(0.0, 0.1), current_compliance_a=0.01),
        ),
        constant_biases=(),
    )
    for fatal_bit, exp_reason, exp_msg in (
        (128, "hardware_shutdown", "hardware Shutdown bit after readback"),
        (8, "interlock_open", "interlock open after readback"),
    ):
        emu4 = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr4 = MockVisaTransport(emu4)
        orig_stb4 = tr4.read_stb
        orig_rr4 = tr4.read_raw
        post_read_flag4 = {"seen": False, "xe_count": 0}
        orig_w4 = tr4.write

        def _w4_count(cmd: str, _orig=orig_w4, _flag=post_read_flag4) -> None:
            if cmd.strip() == "XE":
                _flag["xe_count"] += 1
            _orig(cmd)

        def _rr4_mark(_orig=orig_rr4, _flag=post_read_flag4) -> bytes:
            _flag["seen"] = True
            return _orig()

        def _stb4_fatal(_orig=orig_stb4, _flag=post_read_flag4, _bit=fatal_bit) -> int:
            val = _orig()
            if _flag["seen"]:
                _flag["seen"] = False
                return val | _bit
            return val

        tr4.write = _w4_count  # type: ignore[method-assign]
        tr4.read_raw = _rr4_mark  # type: ignore[method-assign]
        tr4.read_stb = _stb4_fatal  # type: ignore[method-assign]
        with pytest.raises(MeasurementAbortedError) as exc4:
            SweepEngine(
                E5270BBackend(
                    f"MOCK::R42_F4_{fatal_bit}",
                    safety_latch=SafetyLatch(
                        f"MOCK::R42_F4_{fatal_bit}",
                        state_dir=tmp_path / f"latch_r42_f4_{fatal_bit}",
                    ),
                    transport_factory=lambda _r, _t, _tr=tr4: _tr,
                )
            ).run(plan_2c, tmp_path / f"run_r42_f4_{fatal_bit}")
        assert post_read_flag4["xe_count"] == 1
        assert exc4.value.run_dir is not None
        rec4 = RunStore.recover(exc4.value.run_dir)
        assert rec4.status["state"] == "ABORTED"
        assert len(rec4.committed_chunks) == 1
        assert rec4.committed_chunks[0]["incomplete_reason"] == exp_reason
        assert any(exp_msg in a for a in rec4.committed_chunks[0]["anomalies"])
        assert len(rec4.dataframe) == plan.inner_sweep.steps

    # Finding 5a & 5b: Mid-step cancel PRE_ZERO_FAILED survives terminal teardown without retrying
    # verified disconnect, AND read-only transport poll does not erase abort latency/DCL evidence.
    emu5 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.0,
    )
    tr5 = MockVisaTransport(emu5)
    orig_w5 = tr5.write
    pz_state5 = {"failed_once": False}

    def _w5(cmd: str) -> None:
        if cmd.startswith("DV 5,0,0.2,"):
            tok5.request_active_abort("mid-step cancel before curve 1")
        if (
            cmd.startswith(("DV 5,0,0,", "DV 5,0,0.0,"))
            and emu5.forced_voltages.get(5, 0.0) != 0.0
            and not pz_state5["failed_once"]
        ):
            pz_state5["failed_once"] = True
            raise TransportError("transient pre-zero fail")
        orig_w5(cmd)

    tr5.write = _w5  # type: ignore[method-assign]
    b5 = E5270BBackend(
        "MOCK::R42_F5",
        safety_latch=SafetyLatch("MOCK::R42_F5", state_dir=tmp_path / "latch_r42_f5"),
        transport_factory=lambda _r, _t: tr5,
    )
    tok5 = CancellationToken()
    in_calls_before = [0]

    def _count_in_w5(cmd: str) -> None:
        if cmd.strip() == "IN":
            in_calls_before[0] += 1
        _w5(cmd)

    tr5.write = _count_in_w5  # type: ignore[method-assign]

    long_plan5 = replace(
        plan,
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=3, current_compliance_a=0.01
        ),
        outer_axes=(
            OuterVoltageAxis(role="Return", values_v=(0.5, 0.2), current_compliance_a=0.01),
        ),
        constant_biases=(),
        acquisition=AcquisitionSettings(output_format=21, step_delay_s=0.0),
    )
    with pytest.raises(MeasurementAbortedError) as exc5:
        SweepEngine(b5).run(
            long_plan5,
            tmp_path / "run_r42_f5",
            cancel_token=tok5,
        )
    sd5 = exc5.value.shutdown_report
    assert sd5 is not None
    assert sd5.confirmed_safe is False
    assert sd5.disconnect_verified is True
    assert "PRE_ZERO_FAILED" in sd5.steps_executed
    assert any("Pre-IN compliant zeroing" in e for e in sd5.transition_errors)
    assert in_calls_before[0] == 1  # Not redundantly restarted once disconnect was verified.

    # Also confirm direct read-only transport.read_stb() after abort leaves abort metrics
    # and failed-DCL transition error evidence intact.
    emu5b = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr5b = MockVisaTransport(emu5b)
    b5b = E5270BBackend(
        "MOCK::R42_F5B",
        safety_latch=SafetyLatch("MOCK::R42_F5B", state_dir=tmp_path / "latch_r42_f5b"),
        transport_factory=lambda _r, _t: tr5b,
    )
    b5b.connect()
    try:
        b5b.initialize_session()
        b5b.configure_sweep(PlanCompiler.compile(plan, inv1).execution_config)
        b5b._acquisition_active = True
        b5b._interrupt_active_operation()
        _ = b5b.transport.read_stb()
        rep5b = b5b.verified_safe_shutdown("ro_poll_preserves_abort_metrics")
        assert rep5b.confirmed_safe is True
        assert rep5b.abort_latency_s is not None

        b5b.initialize_session()
        b5b.configure_sweep(PlanCompiler.compile(plan, inv1).execution_config)
        orig_w5b = tr5b.write
        orig_clr5b = tr5b.clear
        dcl_fail_flags = {"fail_ab": True, "fail_dcl": False}

        def _w5b(cmd: str) -> None:
            if dcl_fail_flags["fail_ab"] and cmd.strip() == "AB":
                raise TransportError("AB failed")
            orig_w5b(cmd)

        def _clr5b() -> None:
            if dcl_fail_flags["fail_dcl"]:
                raise TransportError("DCL failed")
            orig_clr5b()

        tr5b.write = _w5b  # type: ignore[method-assign]
        tr5b.clear = _clr5b  # type: ignore[method-assign]
        b5b._acquisition_active = True
        b5b._interrupt_active_operation()
        _ = b5b.transport.read_stb()
        rep5b_escalated = b5b.verified_safe_shutdown("ro_poll_preserves_dcl_escalation")
        assert rep5b_escalated.confirmed_safe is True
        assert rep5b_escalated.abort_escalated_to_device_clear is True
        assert rep5b_escalated.abort_latency_s is not None

        b5b.initialize_session()
        b5b.configure_sweep(PlanCompiler.compile(plan, inv1).execution_config)
        dcl_fail_flags["fail_ab"] = True
        dcl_fail_flags["fail_dcl"] = True
        b5b._acquisition_active = True
        rep5b_fail = b5b.verified_safe_shutdown("active_ab_dcl_both_fail")
        assert rep5b_fail.confirmed_safe is False
        assert rep5b_fail.disconnect_verified is False
        assert rep5b_fail.abort_escalated_to_device_clear is True
        assert any("Active sweep interrupt DCL failed" in e for e in rep5b_fail.errors)
        assert any(
            "Active sweep interrupt DCL failed" in e for e in rep5b_fail.transition_errors
        )
    finally:
        b5b.close()

    # Finding 6: Direct SDK execute_inner_sweep rejects contradictory explicit compliance, pcomp,
    # peak, range, and expected_source_values before transport I/O.
    emu6 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr6 = MockVisaTransport(emu6)
    b6 = E5270BBackend(
        "MOCK::R42_F6",
        safety_latch=SafetyLatch("MOCK::R42_F6", state_dir=tmp_path / "latch_r42_f6"),
        transport_factory=lambda _r, _t: tr6,
    )
    plan6 = replace(
        plan,
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.0,
            stop_v=0.5,
            steps=3,
            source_range_code=11,
            current_compliance_a=0.01,
            power_compliance_w=0.5,
        ),
    )
    b6.connect()
    try:
        b6.initialize_session()
        inv6 = b6.discover_inventory()
        cfg6 = PlanCompiler.compile(plan6, inv6).execution_config
        b6.configure_sweep(cfg6)
        good_schema6 = cfg6.expected_schema
        bad_variants = [
            (
                replace(good_schema6, source_current_compliance_a=0.02),
                "source_current_compliance_a",
            ),
            (replace(good_schema6, source_power_compliance_w=1.0), "source_power_compliance_w"),
            (replace(good_schema6, source_peak_v=2.0), "source_peak_v"),
            (replace(good_schema6, source_range_code=12), "source_range_code"),
            (
                replace(good_schema6, expected_source_values=(0.0, 0.9, 0.5)),
                "expected_source_values",
            ),
        ]
        hist_b6 = len(tr6.history)
        for bad_sch, err_pat in bad_variants:
            with pytest.raises(InstrumentError, match=err_pat):
                b6.execute_inner_sweep(bad_sch)
        assert tr6.history[hist_b6:] == []

        # Omitted metadata in fmt_mode=0 remains permitted once shutdown is confirmed.
        assert b6.verified_safe_shutdown("r42_f6_before_mode0").confirmed_safe is True
        b6.initialize_session(fmt=21, fmt_mode=0)
        b6.configure_sweep(cfg6)
        mode0_schema = ExpectedSweepSchema(
            fmt=21,
            fmt_mode=0,
            measured_channels=(4, 5),
            measured_types={4: "I", 5: "I"},
            source_channel=None,
            source_type="V",
            sweep_mode=SweepMode.LINEAR_SINGLE,
            steps=3,
        )
        out6 = b6.execute_inner_sweep(mode0_schema)
        assert out6.parsed.is_complete is True
        assert b6.verified_safe_shutdown("r42_f6_clean").confirmed_safe is True
    finally:
        b6.close()


def test_review_6387408395_unresolved_reinit_inventory_and_retry_history(tmp_path):
    """Verify Review #6387408395 Findings 1a, 1b, 1c (SDK), 1d, 2a, and 2b end-to-end."""
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.instruments.base import BiasCommandSpec

    plan = _resistor_plan()
    inv = default_lab_e5270b_inventory(verified_via_discovery=True)
    cfg = PlanCompiler.compile(plan, inv).execution_config

    # 1a-i: Dual AB+DCL failure skips _salvage_partial_buffer completely (zero NUB?/read/BC).
    emu1a = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.05,
    )
    tr1a = MockVisaTransport(emu1a)
    b1a = E5270BBackend(
        "MOCK::R43_1A_DUAL",
        safety_latch=SafetyLatch("MOCK::R43_1A_DUAL", state_dir=tmp_path / "l_1a_dual"),
        transport_factory=lambda _r, _t: tr1a,
    )
    b1a.connect()
    try:
        b1a.initialize_session()
        b1a.configure_sweep(cfg)
        flags1a = {"fail_ab": True, "fail_dcl": True}
        orig_w1a = tr1a.write
        orig_clr1a = tr1a.clear
        orig_stb1a = tr1a.read_stb
        tok1a = CancellationToken()

        def _w1a(cmd: str) -> None:
            if flags1a["fail_ab"] and cmd.strip() == "AB":
                raise TransportError("AB failed")
            orig_w1a(cmd)

        def _clr1a() -> None:
            if flags1a["fail_dcl"]:
                raise TransportError("DCL failed")
            orig_clr1a()

        def _stb1a() -> int:
            if not tok1a.is_active_abort:
                return 0
            return orig_stb1a()

        tr1a.write = _w1a  # type: ignore[method-assign]
        tr1a.clear = _clr1a  # type: ignore[method-assign]
        tr1a.read_stb = _stb1a  # type: ignore[method-assign]
        hist_xe1a = len(tr1a.history)
        out1a = b1a.execute_inner_sweep(
            cfg.expected_schema,
            cancel_token=tok1a,
            on_xe_in_flight=lambda: tok1a.request_active_abort("dual abort fail test"),
        )
        assert out1a.aborted_by_user is True
        assert out1a.sweep_interrupted is False
        assert out1a.parsed.incomplete_reason == "abort_unconfirmed"
        assert b1a._unresolved_operation is True
        after_ops1a = tr1a.history[hist_xe1a:]
        assert not any(
            op in ("READ_RAW", "READ_BYTES", "READ") or (op == "QUERY" and c == "NUB?")
            for op, c in after_ops1a
        )
        assert not any(op == "WRITE" and c == "BC" for op, c in after_ops1a)

        # 1c (SDK): While unresolved, ordinary read/probe/transport calls are blocked pre-I/O.
        snap_hist1a = len(tr1a.history)
        with pytest.raises(InstrumentError, match="unresolved"):
            b1a.discover_inventory()
        with pytest.raises(InstrumentError, match="unresolved"):
            b1a.probe_readonly_status()
        with pytest.raises(InstrumentError, match="unresolved"):
            b1a.transport.read_stb()
        with pytest.raises(InstrumentError, match="unresolved"):
            b1a.transport.write("ERR?")
        assert len(tr1a.history) == snap_hist1a

        flags1a["fail_ab"] = False
        flags1a["fail_dcl"] = False
        rep1a = b1a.verified_safe_shutdown("r43_1a_recover")
        assert rep1a.confirmed_safe is False
        assert rep1a.disconnect_verified is True
        assert any("Device Clear failed" in e for e in rep1a.transition_errors)
        assert b1a._unresolved_operation is False
        assert len(rep1a.failed_attempts) == 1
        rep1a_recover = b1a.verified_safe_shutdown("r43_1a_recover_clean")
        assert rep1a_recover.confirmed_safe is True
        assert rep1a_recover.failed_attempts == ()
    finally:
        b1a.close()

    # 1a-ii: Fatal STB & 128 during AB poll leaves _unresolved_operation=True & skips salvage/BC.
    emu1a_poll = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.05,
    )
    tr1a_poll = MockVisaTransport(emu1a_poll)
    b1a_poll = E5270BBackend(
        "MOCK::R43_1A_AB_STB",
        safety_latch=SafetyLatch("MOCK::R43_1A_AB_STB", state_dir=tmp_path / "l_1a_poll"),
        transport_factory=lambda _r, _t: tr1a_poll,
    )
    b1a_poll.connect()
    try:
        b1a_poll.initialize_session()
        b1a_poll.configure_sweep(cfg)
        ab_seen = {"ab": False}
        orig_w_poll = tr1a_poll.write
        orig_stb_poll = tr1a_poll.read_stb
        tok_poll = CancellationToken()

        def _w_poll(cmd: str) -> None:
            if cmd.strip() == "AB":
                ab_seen["ab"] = True
            orig_w_poll(cmd)

        def _stb_poll() -> int:
            if not tok_poll.is_active_abort:
                return 0
            val = orig_stb_poll()
            if ab_seen["ab"]:
                if val & 16:
                    ab_seen["ab"] = False
                    return val | 128
                return val & ~16
            return val

        tr1a_poll.write = _w_poll  # type: ignore[method-assign]
        tr1a_poll.read_stb = _stb_poll  # type: ignore[method-assign]
        hist_ab_poll = len(tr1a_poll.history)
        out_poll = b1a_poll.execute_inner_sweep(
            cfg.expected_schema,
            cancel_token=tok_poll,
            on_xe_in_flight=lambda: tok_poll.request_active_abort("ab poll fatal stb"),
        )
        assert out_poll.aborted_by_user is True
        assert out_poll.parsed.incomplete_reason == "hardware_shutdown"
        assert b1a_poll._last_abort_fatal_stb == 128
        assert b1a_poll._unresolved_operation is True
        assert not any(
            (op == "WRITE" and c == "BC") or (op == "QUERY" and c == "NUB?")
            for op, c in tr1a_poll.history[hist_ab_poll:]
        )
        rep_poll = b1a_poll.verified_safe_shutdown("r43_1a_poll_sd")
        assert rep_poll.confirmed_safe is False
        assert rep_poll.disconnect_verified is True
        assert any("hardware Shutdown bit" in e for e in rep_poll.transition_errors)
        assert len(rep_poll.failed_attempts) == 1
    finally:
        b1a_poll.close()

    # 1a-iii: Fatal STB & 8 and STB & 32 during _salvage_partial_buffer().
    for salvage_stb, exp_reason in ((8 | 1, "interlock_open"), (32, "post_read_instrument_error")):
        emu_sal = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.05,
        )
        tr_sal = MockVisaTransport(emu_sal)
        b_sal = E5270BBackend(
            f"MOCK::R43_SAL_{salvage_stb}",
            safety_latch=SafetyLatch(
                f"MOCK::R43_SAL_{salvage_stb}", state_dir=tmp_path / f"l_sal_{salvage_stb}"
            ),
            transport_factory=lambda _r, _t, _tr=tr_sal: _tr,
        )
        b_sal.connect()
        try:
            b_sal.initialize_session()
            b_sal.configure_sweep(cfg)
            sal_state = {"ab": False, "inject": False, "err_queried": False}
            orig_w_sal = tr_sal.write
            orig_stb_sal = tr_sal.read_stb
            orig_q_sal = tr_sal.query
            tok_sal = CancellationToken()

            def _w_sal(cmd: str, _orig=orig_w_sal, _st=sal_state) -> None:
                if cmd.strip() == "AB":
                    _st["ab"] = True
                _orig(cmd)

            def _stb_sal(
                _orig=orig_stb_sal, _st=sal_state, _bits=salvage_stb, _t=tok_sal
            ) -> int:
                if not _t.is_active_abort:
                    return 0
                val = _orig()
                if _st["ab"]:
                    if val & 16:
                        _st["ab"] = False
                        _st["inject"] = True
                        return 16
                    return val & ~16
                if _st["inject"]:
                    _st["inject"] = False
                    return _bits
                return val

            def _q_sal(cmd: str, _orig=orig_q_sal, _bits=salvage_stb, _st=sal_state) -> str:
                if _bits == 32 and not _st["err_queried"] and cmd.strip().startswith("ERR?"):
                    _st["err_queried"] = True
                    return "201,0,0,0\r\n"
                return _orig(cmd)

            tr_sal.write = _w_sal  # type: ignore[method-assign]
            tr_sal.read_stb = _stb_sal  # type: ignore[method-assign]
            tr_sal.query = _q_sal  # type: ignore[method-assign]
            hist_sal = len(tr_sal.history)
            out_sal = b_sal.execute_inner_sweep(
                cfg.expected_schema,
                cancel_token=tok_sal,
                on_xe_in_flight=lambda _t=tok_sal: _t.request_active_abort("salvage stb check"),
            )
            assert out_sal.parsed.incomplete_reason == exp_reason
            assert b_sal._unresolved_operation is True
            assert b_sal._initialized_session_generation is None
            assert b_sal._armed_session_generation is None
            assert not any(op == "WRITE" and c == "BC" for op, c in tr_sal.history[hist_sal:])
            if salvage_stb == 32:
                assert out_sal.instrument_errors == (201,)
                assert sal_state["err_queried"] is True
            assert b_sal.verified_safe_shutdown(f"r43_sal_{salvage_stb}").confirmed_safe is True
        finally:
            b_sal.close()

    # 1b: Post-read STB & 32 AND post-read read_stb() exception halt 2-curve sweep + set
    #     unresolved, and fatal STB & 128 in XE poll keeps _unresolved_operation=True after except.
    plan_2c = _resistor_plan(outer=True)
    for mode_1b, exp_reason_1b in (
        ("stb_32", "post_read_instrument_error"),
        ("stb_exc", "post_read_error"),
    ):
        emu1b = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr1b = MockVisaTransport(emu1b)
        st1b = {"seen_read": False, "inject_err": False, "xe_count": 0}
        orig_w1b = tr1b.write
        orig_rr1b = tr1b.read_raw
        orig_stb1b = tr1b.read_stb
        orig_q1b = tr1b.query

        def _w1b(cmd: str, _orig=orig_w1b, _st=st1b) -> None:
            if cmd.strip() == "XE":
                _st["xe_count"] += 1
            _orig(cmd)

        def _rr1b(_orig=orig_rr1b, _st=st1b) -> bytes:
            _st["seen_read"] = True
            return _orig()

        def _stb1b(_orig=orig_stb1b, _st=st1b, _m=mode_1b) -> int:
            val = _orig()
            if _st["seen_read"]:
                _st["seen_read"] = False
                if _m == "stb_exc":
                    raise TransportError("post-read read_stb failed")
                _st["inject_err"] = True
                return val | 32
            return val

        def _q1b(cmd: str, _orig=orig_q1b, _st=st1b, _m=mode_1b) -> str:
            if _m == "stb_32" and _st["inject_err"] and cmd.strip().startswith("ERR?"):
                _st["inject_err"] = False
                return "201,0,0,0\r\n"
            return _orig(cmd)

        tr1b.write = _w1b  # type: ignore[method-assign]
        tr1b.read_raw = _rr1b  # type: ignore[method-assign]
        tr1b.read_stb = _stb1b  # type: ignore[method-assign]
        tr1b.query = _q1b  # type: ignore[method-assign]
        with pytest.raises(MeasurementAbortedError) as exc1b:
            SweepEngine(
                E5270BBackend(
                    f"MOCK::R43_1B_{mode_1b}",
                    safety_latch=SafetyLatch(
                        f"MOCK::R43_1B_{mode_1b}", state_dir=tmp_path / f"l_1b_{mode_1b}"
                    ),
                    transport_factory=lambda _r, _t, _tr=tr1b: _tr,
                )
            ).run(plan_2c, tmp_path / f"run_1b_{mode_1b}")
        assert st1b["xe_count"] == 1
        rec1b = RunStore.recover(exc1b.value.run_dir)
        assert rec1b.committed_chunks[0]["incomplete_reason"] == exp_reason_1b

    # Direct SDK fatal HW fault during XE poll keeps _unresolved_operation=True on except path.
    emu1b_xe = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr1b_xe = MockVisaTransport(emu1b_xe)
    b1b_xe = E5270BBackend(
        "MOCK::R43_1B_XE",
        safety_latch=SafetyLatch("MOCK::R43_1B_XE", state_dir=tmp_path / "l_1b_xe"),
        transport_factory=lambda _r, _t: tr1b_xe,
    )
    b1b_xe.connect()
    try:
        b1b_xe.initialize_session()
        b1b_xe.configure_sweep(cfg)
        xe_seen = {"on": False}
        orig_w_xe = tr1b_xe.write
        orig_stb_xe = tr1b_xe.read_stb

        def _w_xe(cmd: str) -> None:
            if cmd.strip() == "XE":
                xe_seen["on"] = True
            orig_w_xe(cmd)

        def _stb_xe() -> int:
            val = orig_stb_xe()
            if xe_seen["on"]:
                xe_seen["on"] = False
                return 128
            return val

        tr1b_xe.write = _w_xe  # type: ignore[method-assign]
        tr1b_xe.read_stb = _stb_xe  # type: ignore[method-assign]
        with pytest.raises(InstrumentError, match="hardware Shutdown bit"):
            b1b_xe.execute_inner_sweep(cfg.expected_schema)
        assert b1b_xe._unresolved_operation is True
        with pytest.raises(InstrumentError, match="unresolved"):
            b1b_xe.set_constant_biases(
                [
                    BiasCommandSpec(
                        slot=5, voltage_v=0.0, current_compliance_a=0.01, source_range_code=0
                    )
                ]
            )
        assert any("hardware Shutdown bit" in e for e in b1b_xe._op_abort_failures)
        rep_xe_sd = b1b_xe.verified_safe_shutdown("r43_1b_xe_sd")
        assert rep_xe_sd.confirmed_safe is False
        assert rep_xe_sd.disconnect_verified is True
        assert any("hardware Shutdown bit" in e for e in rep_xe_sd.transition_errors)
        assert b1b_xe._unresolved_operation is False
        rep_xe_recover = b1b_xe.verified_safe_shutdown("r43_1b_xe_recover")
        assert rep_xe_recover.confirmed_safe is True
    finally:
        b1b_xe.close()

    # 1d + RunStore tamper rejection: transition fault in failed_attempts invalidates
    #     confirmed_safe.
    emu1d = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    faults1d = FaultInjectionConfig(fail_shutdown_cmd_prefix="CL")
    b1d = E5270BBackend(
        "MOCK::R43_1D",
        safety_latch=SafetyLatch("MOCK::R43_1D", state_dir=tmp_path / "l_1d"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu1d, faults=faults1d),
    )
    b1d.connect()
    try:
        b1d.initialize_session()
        b1d.configure_sweep(cfg)
        rep1d_fail = b1d.verified_safe_shutdown("r43_1d_fail")
        assert rep1d_fail.confirmed_safe is False
        faults1d.fail_shutdown_cmd_prefix = None
        rep1d_ok = b1d.verified_safe_shutdown("r43_1d_ok")
        assert rep1d_ok.confirmed_safe is True
        assert len(rep1d_ok.failed_attempts) == 1
        assert "CL failed" in " ".join(rep1d_ok.failed_attempts[0]["errors"])
        rt1d = ShutdownReport.from_dict(rep1d_ok.to_dict())
        assert len(rt1d.failed_attempts) == 1
    finally:
        b1d.close()

    compiled1d = PlanCompiler.compile(plan, inv)
    store1d = RunStore.create_run(tmp_path / "tamper_fa", compiled1d, inv, plan)
    store1d.finalize(
        "ABORTED",
        shutdown_report=ShutdownReport(confirmed_safe=True, reason="clean_abort"),
        error="aborted",
    )
    tamper_rep = ShutdownReport(
        confirmed_safe=True,
        reason="tampered",
        steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
        lop_response="LOP00,00,00,00,00,00,00,00",
        wz_response="0",
        err_response="0,0,0,0",
        disconnect_verified=True,
        failed_attempts=(
            {
                "reason": "prior_pre_zero_fail",
                "confirmed_safe": False,
                "steps_executed": ["PRE_ZERO", "PRE_ZERO_FAILED", "IN", "CL", "CM 0"],
                "transition_errors": ["Pre-IN compliant zeroing failed"],
                "errors": ["Pre-IN compliant zeroing failed"],
            },
        ),
    )
    status_path_1d = store1d.run_dir / "status.json"
    st_json_1d = json.loads(status_path_1d.read_text(encoding="utf-8"))
    st_json_1d["shutdown_report"] = tamper_rep.to_dict()
    status_path_1d.write_text(json.dumps(st_json_1d), encoding="utf-8")
    rec_tamper = RunStore.recover(store1d.run_dir)
    assert rec_tamper.status_valid is False
    assert any("failed_attempts" in e for e in rec_tamper.integrity_errors)

    # 2a + 2b: Session-scoped inventory cleared on close/reopen, and initialize_session blocked
    #          while energized or holding an ENERGIZED safety marker.
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr2_list: list[MockVisaTransport] = []

    def _fac2(_r, _t) -> MockVisaTransport:
        t = MockVisaTransport(emu2)
        tr2_list.append(t)
        return t

    b2 = E5270BBackend(
        "MOCK::R43_2AB",
        safety_latch=SafetyLatch("MOCK::R43_2AB", state_dir=tmp_path / "l_2ab"),
        transport_factory=_fac2,
    )
    b2.connect()
    try:
        inv2_s1 = b2.discover_inventory()
        assert b2._inventory is inv2_s1
        assert b2._inventory_session_generation == b2.session_generation
        assert b2._current_session_inventory() is inv2_s1
        b2.close()
        assert b2._inventory is None
        assert b2._inventory_session_generation is None
        assert b2._current_session_inventory() is None

        b2.connect()
        assert b2._inventory is None
        assert b2._current_session_inventory() is None
        inv2_s2 = b2.discover_inventory()
        assert b2._current_session_inventory() is inv2_s2

        b2.initialize_session()
        b2.configure_sweep(cfg)
        assert b2.safety_latch.state == SafetyState.ENERGIZED
        hist_reinit = len(tr2_list[-1].history)
        for rst_flag in (True, False):
            with pytest.raises(InstrumentError, match="outputs may be energized"):
                b2.initialize_session(reset_instrument=rst_flag)
        assert tr2_list[-1].history[hist_reinit:] == []
        assert b2.safety_latch.state == SafetyState.ENERGIZED
        assert b2.verified_safe_shutdown("r43_2b_clean").confirmed_safe is True
        assert b2.safety_latch.state == SafetyState.SAFE
    finally:
        b2.close()


def test_review_6394737227_post_ready_classification_quarantine_and_shutdown_schema(tmp_path):
    """Verify Findings 1 & 2: post-Ready classification quarantine & unified shutdown schema."""
    from pyvar3.exceptions import InstrumentError, ProtocolError, ShutdownError, TransportError
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.instruments.base import BiasCommandSpec
    from pyvar3.storage.run_store import RunStore

    plan = ExperimentPlan(
        name="r44_f1_f2",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=3, current_compliance_a=0.01
        ),
        constant_biases=(
            ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=25),
    )

    plan_fmt21 = ExperimentPlan(
        name="r44_f1_fmt21",
        instrument_family=InstrumentFamily.E5270B,
        terminals=plan.terminals,
        inner_sweep=plan.inner_sweep,
        constant_biases=plan.constant_biases,
        protection=plan.protection,
        acquisition=AcquisitionSettings(output_format=21),
    )

    # Finding 1: Post-Ready failures in primary ERR?, NUB?, counted read_bytes, and line read_raw
    # keep _unresolved_operation=True, clear armed/init state, and block reuse pre-I/O.
    for fail_stage in (
        "err_nonzero",
        "err_exc",
        "nub_invalid",
        "nub_out_of_range",
        "nub_exc",
        "read_bytes_exc",
        "read_raw_exc",
    ):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        b = E5270BBackend(
            f"MOCK::R44_F1_{fail_stage}",
            safety_latch=SafetyLatch(
                f"MOCK::R44_F1_{fail_stage}", state_dir=tmp_path / f"l_f1_{fail_stage}"
            ),
            transport_factory=lambda _r, _t, _tr=tr: _tr,
        )
        use_plan = plan_fmt21 if fail_stage == "read_raw_exc" else plan
        b.connect()
        try:
            inv = b.discover_inventory()
            cfg = PlanCompiler.compile(use_plan, inv).execution_config
            b.initialize_session()
            b.configure_sweep(cfg)

            orig_q = tr.query
            orig_rb = tr.read_bytes
            orig_rr = tr.read_raw
            in_post_ready = {"active": False}
            orig_stb = tr.read_stb

            def _stb(_orig=orig_stb, _pr=in_post_ready) -> int:
                val = _orig()
                if val & 16:
                    _pr["active"] = True
                return val

            def _q(cmd: str, _orig=orig_q, _pr=in_post_ready, _st=fail_stage) -> str:
                u = cmd.strip().upper()
                if _pr["active"]:
                    if _st == "err_nonzero" and u.startswith("ERR?"):
                        return "124,0,0,0\r\n"
                    if _st == "err_exc" and u.startswith("ERR?"):
                        raise TransportError("ERR? timed out post-Ready")
                    if _st == "nub_invalid" and u == "NUB?":
                        return "NOT_AN_INT\r\n"
                    if _st == "nub_out_of_range" and u == "NUB?":
                        return "-5\r\n"
                    if _st == "nub_exc" and u == "NUB?":
                        raise TransportError("NUB? timed out post-Ready")
                return _orig(cmd)

            def _rb(count: int, *, break_on_termchar: bool = False, _orig=orig_rb, _st=fail_stage):
                if _st == "read_bytes_exc":
                    raise TransportError("payload read_bytes timed out post-Ready")
                return _orig(count, break_on_termchar=break_on_termchar)

            def _rr(_orig=orig_rr, _st=fail_stage) -> bytes:
                if _st == "read_raw_exc":
                    raise TransportError("payload read_raw timed out post-Ready")
                return _orig()

            tr.read_stb = _stb  # type: ignore[method-assign]
            tr.query = _q  # type: ignore[method-assign]
            tr.read_bytes = _rb  # type: ignore[method-assign]
            tr.read_raw = _rr  # type: ignore[method-assign]

            exp_exc = (
                (ProtocolError,)
                if fail_stage in ("nub_invalid", "nub_out_of_range")
                else (InstrumentError, TransportError)
            )
            with pytest.raises(exp_exc):
                b.execute_inner_sweep(cfg.expected_schema)

            assert b._acquisition_active is False
            assert b._unresolved_operation is True
            assert b._armed_session_generation is None
            assert b._armed_source_spec is None
            assert b._initialized_session_generation is None

            in_post_ready["active"] = False
            tr.read_stb = orig_stb  # type: ignore[method-assign]
            tr.query = orig_q  # type: ignore[method-assign]
            tr.read_bytes = orig_rb  # type: ignore[method-assign]
            tr.read_raw = orig_rr  # type: ignore[method-assign]

            snap_h = len(tr.history)
            with pytest.raises(InstrumentError, match="unresolved"):
                b.execute_inner_sweep(cfg.expected_schema)
            with pytest.raises(InstrumentError, match="unresolved"):
                b.set_constant_biases(
                    [
                        BiasCommandSpec(
                            slot=5,
                            voltage_v=0.1,
                            current_compliance_a=0.01,
                            source_range_code=0,
                        )
                    ]
                )
            with pytest.raises(InstrumentError, match="unresolved"):
                b.discover_inventory()
            assert len(tr.history) == snap_h

            assert b.verified_safe_shutdown(f"r44_recover_{fail_stage}").confirmed_safe is True
            assert b._unresolved_operation is False
        finally:
            b.close()

    # Non-raising post-Ready readback anomaly (e.g. blank NUB? in FMT 21) also quarantines.
    emu_anom = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_anom = MockVisaTransport(emu_anom)
    b_anom = E5270BBackend(
        "MOCK::R44_F1_ANOM",
        safety_latch=SafetyLatch("MOCK::R44_F1_ANOM", state_dir=tmp_path / "l_f1_anom"),
        transport_factory=lambda _r, _t: tr_anom,
    )
    b_anom.connect()
    try:
        inv_a = b_anom.discover_inventory()
        cfg_a = PlanCompiler.compile(plan_fmt21, inv_a).execution_config
        b_anom.initialize_session()
        b_anom.configure_sweep(cfg_a)
        orig_qa = tr_anom.query

        def _q_blank_nub(cmd: str) -> str:
            if cmd.strip().upper() == "NUB?":
                return ""
            return orig_qa(cmd)

        tr_anom.query = _q_blank_nub  # type: ignore[method-assign]
        out_anom = b_anom.execute_inner_sweep(cfg_a.expected_schema)
        assert out_anom.parsed.is_complete is False
        assert out_anom.parsed.incomplete_reason == "missing_nub_count"
        assert b_anom._unresolved_operation is True
        assert b_anom._armed_session_generation is None
        with pytest.raises(InstrumentError, match="unresolved"):
            b_anom.set_constant_biases(
                [
                    BiasCommandSpec(
                        slot=5,
                        voltage_v=0.0,
                        current_compliance_a=0.01,
                        source_range_code=0,
                    )
                ]
            )
        tr_anom.query = orig_qa  # type: ignore[method-assign]
        assert b_anom.verified_safe_shutdown("r44_recover_anom").confirmed_safe is True
        assert b_anom._unresolved_operation is False
    finally:
        b_anom.close()

    # Finding 1 (abort path): failure inside _salvage_partial_buffer stays unresolved & clears arm.
    emu_ab = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.05,
    )
    tr_ab = MockVisaTransport(emu_ab)
    b_ab = E5270BBackend(
        "MOCK::R44_F1_ABORT_FAIL",
        safety_latch=SafetyLatch("MOCK::R44_F1_ABORT_FAIL", state_dir=tmp_path / "l_f1_ab"),
        transport_factory=lambda _r, _t: tr_ab,
    )
    b_ab.connect()
    try:
        inv_ab = b_ab.discover_inventory()
        cfg_ab = PlanCompiler.compile(plan_fmt21, inv_ab).execution_config
        b_ab.initialize_session()
        b_ab.configure_sweep(cfg_ab)
        orig_wab = tr_ab.write
        orig_stbab = tr_ab.read_stb
        orig_qab = tr_ab.query
        ab_tok = CancellationToken()
        ab_salvage_state = {"ab_sent": False, "ab_ready": False}

        def _w_ab_salvage(cmd: str) -> None:
            if cmd.strip().upper() == "AB":
                ab_salvage_state["ab_sent"] = True
            orig_wab(cmd)

        def _stb_ab_salvage() -> int:
            val = orig_stbab()
            if ab_salvage_state["ab_ready"]:
                ab_salvage_state["ab_ready"] = False
                return val | 1
            if ab_salvage_state["ab_sent"] and (val & 16):
                ab_salvage_state["ab_sent"] = False
                ab_salvage_state["ab_ready"] = True
                return 16
            return val

        def _q_ab_fail(cmd: str) -> str:
            if ab_tok.is_active_abort and cmd.strip().upper() == "NUB?":
                return "BAD_NUB"
            return orig_qab(cmd)

        tr_ab.write = _w_ab_salvage  # type: ignore[method-assign]
        tr_ab.read_stb = _stb_ab_salvage  # type: ignore[method-assign]
        tr_ab.query = _q_ab_fail  # type: ignore[method-assign]
        out_ab = b_ab.execute_inner_sweep(
            cfg_ab.expected_schema,
            cancel_token=ab_tok,
            on_xe_in_flight=lambda: ab_tok.request_active_abort("abort salvage invalid nub"),
        )
        assert out_ab.abort_readback_ok is False
        assert "Invalid NUB?" in str(out_ab.abort_readback_error)
        assert b_ab._unresolved_operation is True
        assert b_ab._armed_session_generation is None
        with pytest.raises(InstrumentError, match="unresolved"):
            b_ab.discover_inventory()
        assert b_ab.verified_safe_shutdown("r44_recover_ab_salvage").confirmed_safe is True
        assert b_ab._unresolved_operation is False
    finally:
        b_ab.close()

    # Finding 2: Direct SDK shutdown schema matches RunStore validation, __exit__ preserves
    # disconnect_verified=True + confirmed_safe=False, and explicit recovery transitions to SAFE.
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    f2_flags = {"fail_dv0": False, "fail_lop": False, "fail_cl": False}

    def _f2_transport_factory(_r, _t) -> MockVisaTransport:
        tr = MockVisaTransport(emu2)
        orig_w = tr.write
        orig_q = tr.query

        def _w(cmd: str) -> None:
            u = cmd.strip().upper()
            if f2_flags["fail_dv0"] and u.startswith("DV 5,0,0"):
                raise TransportError("PRE_ZERO write failed")
            if f2_flags["fail_cl"] and u == "CL":
                raise TransportError("transient CL error")
            orig_w(cmd)

        def _q(cmd: str) -> str:
            if f2_flags["fail_lop"] and cmd.strip().upper() == "LOP?":
                raise TransportError("LOP? timed out")
            return orig_q(cmd)

        tr.write = _w  # type: ignore[method-assign]
        tr.query = _q  # type: ignore[method-assign]
        return tr

    latch2 = SafetyLatch("MOCK::R44_F2_SCHEMA", state_dir=tmp_path / "l_f2_schema")
    b2 = E5270BBackend(
        "MOCK::R44_F2_SCHEMA",
        safety_latch=latch2,
        transport_factory=_f2_transport_factory,
    )
    with pytest.raises(ShutdownError) as exc_exit:
        with b2:
            inv2 = b2.discover_inventory()
            compiled2 = PlanCompiler.compile(plan_fmt21, inv2)
            b2.initialize_session()
            b2.configure_sweep(compiled2.execution_config)
            b2.set_constant_biases(
                [
                    BiasCommandSpec(
                        slot=5,
                        voltage_v=0.5,
                        current_compliance_a=0.01,
                        source_range_code=0,
                    )
                ]
            )
            f2_flags["fail_dv0"] = True
            f2_flags["fail_lop"] = True
            rep_fail = b2.verified_safe_shutdown("r44_attempt1_fail")
            assert rep_fail.confirmed_safe is False
            assert rep_fail.disconnect_verified is False

            f2_flags["fail_lop"] = False
            rep_disc = b2.verified_safe_shutdown("r44_attempt2_disconnect")
            assert rep_disc.confirmed_safe is False
            assert rep_disc.disconnect_verified is True
            assert "PRE_ZERO_FAILED" in rep_disc.steps_executed
            assert any("PRE_ZERO" in e or "zeroing" in e for e in rep_disc.transition_errors)
            assert len(rep_disc.failed_attempts) == 1
            assert latch2.state == SafetyState.UNKNOWN_OUTPUT_STATE
            # Exiting the `with` block must NOT silently wipe the transition fault latch.

    exit_sd = exc_exit.value.shutdown_report
    assert exit_sd is not None
    assert exit_sd.confirmed_safe is False
    assert exit_sd.disconnect_verified is True
    assert latch2.state == SafetyState.UNKNOWN_OUTPUT_STATE

    # RunStore accepts UNKNOWN_OUTPUT_STATE + disconnect_verified + failed_attempts.
    compiled_rs = PlanCompiler.compile(plan_fmt21, default_lab_e5270b_inventory())
    store_rs = RunStore.create_run(
        tmp_path / "r44_unified_schema", compiled_rs, default_lab_e5270b_inventory(), plan_fmt21
    )
    store_rs.finalize(
        "ABORTED",
        shutdown_report=exit_sd,
        error="transition fault persisted alongside verified disconnect",
    )
    rec_rs = RunStore.recover(store_rs.run_dir)
    assert rec_rs.status_valid is True
    assert rec_rs.status["state"] == "UNKNOWN_OUTPUT_STATE"
    assert rec_rs.status["shutdown_report"]["disconnect_verified"] is True
    assert len(rec_rs.status["shutdown_report"]["failed_attempts"]) == 1

    # Explicit recovery after disconnect recovers to SAFE without re-flagging prior faults.
    f2_flags["fail_dv0"] = False
    b2.connect()
    try:
        rep_clean = b2.verified_safe_shutdown("r44_explicit_recovery")
        assert rep_clean.confirmed_safe is True
        assert rep_clean.failed_attempts == ()
        assert latch2.state == SafetyState.SAFE

        # Non-transition retry (CL fail -> retry) yields confirmed_safe=True with failed_attempts
        # accepted by RunStore.recover().
        b2.initialize_session()
        b2.configure_sweep(
            PlanCompiler.compile(plan_fmt21, b2.discover_inventory()).execution_config
        )
        f2_flags["fail_cl"] = True
        rep_cl_fail = b2.verified_safe_shutdown("r44_non_trans_fail")
        assert rep_cl_fail.confirmed_safe is False
        assert rep_cl_fail.transition_errors == ()
        f2_flags["fail_cl"] = False
        rep_cl_ok = b2.verified_safe_shutdown("r44_non_trans_retry")
        assert rep_cl_ok.confirmed_safe is True
        assert len(rep_cl_ok.failed_attempts) == 1
        assert "CL failed" in " ".join(rep_cl_ok.failed_attempts[0]["errors"])

        store_nontrans = RunStore.create_run(
            tmp_path / "r44_non_trans_ok",
            compiled_rs,
            default_lab_e5270b_inventory(),
            plan_fmt21,
        )
        store_nontrans.finalize("ABORTED", shutdown_report=rep_cl_ok, error="clean retry")
        rec_nt = RunStore.recover(store_nontrans.run_dir)
        assert rec_nt.status_valid is True
        assert rec_nt.status["state"] == "ABORTED"
        assert len(rec_nt.status["shutdown_report"]["failed_attempts"]) == 1
    finally:
        b2.close()


def test_review_6396245944_parser_rejection_quarantine_and_unpersisted_unknown_retry(tmp_path):
    """Verify Review #6396245944 Findings 1 and 2 end-to-end."""
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.instruments.base import BiasCommandSpec

    def _plan_3pt(*, icomp: float = 0.01, auto_abort: bool = False) -> ExperimentPlan:
        return ExperimentPlan(
            name="r45_safety",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(role="Force", slot=4, measure_current=True),
                TerminalMapping(role="Sense", slot=5, measure_current=False, measure_voltage=True),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force",
                start_v=0.0,
                stop_v=0.2,
                steps=3,
                current_compliance_a=icomp,
            ),
            constant_biases=(ConstantBias(role="Sense", voltage_v=0.0, current_compliance_a=0.01),),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": 1.0, "Sense": 1.0},
                max_abs_current_by_role={"Force": 0.02, "Sense": 0.02},
            ),
            acquisition=AcquisitionSettings(
                output_format=21,
                auto_abort_on_compliance=auto_abort,
            ),
        )

    # Finding 1a: Unexpected incomplete parser verdict (source_grid_mismatch on clean frame)
    # and Finding 1b (isolated sentinel without ERR? 227; ERR? 227 with hidden grid mismatch)
    # all quarantine _unresolved_operation=True until verified_safe_shutdown().
    wrong_grid_wire = (
        b"000DI+0.000000E+00,000EV+0.000000E+00,  WDv+0.000000E+00,"
        b"000DI+1.000000E-04,000EV+0.000000E+00,  WDv+1.500000E-01,"
        b"000DI+2.000000E-04,000EV+0.000000E+00,  EDv+2.000000E-01\r\n"
    )
    isolated_sentinel_wire = (
        b"000DI+0.000000E+00,000EV+0.000000E+00,  WDv+0.000000E+00,"
        b"192DI+199.9999E+99,000EV+0.000000E+00,  EDv+1.000000E-01\r\n"
    )
    auto_abort_bad_grid_wire = (
        b"000DI+0.000000E+00,000EV+0.000000E+00,  WDv+5.000000E-02,"
        b"192DI+199.9999E+99,000EV+0.000000E+00,  EDv+1.000000E-01\r\n"
    )
    for case_name, wire_bytes, fake_nub, inject_227, exp_reason in (
        ("source_grid_mismatch", wrong_grid_wire, "9", False, "source_grid_mismatch"),
        ("isolated_sentinel_no_227", isolated_sentinel_wire, "6", False, "auto_aborted_sentinel"),
        ("auto_abort_with_bad_grid", auto_abort_bad_grid_wire, "6", True, "auto_aborted_sentinel"),
    ):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=100.0),
        )
        tr = MockVisaTransport(emu)
        b = E5270BBackend(
            f"MOCK::R45_{case_name}",
            safety_latch=SafetyLatch(
                f"MOCK::R45_{case_name}", state_dir=tmp_path / f"l_{case_name}"
            ),
            transport_factory=lambda _r, _t, _tr=tr: _tr,
        )
        b.connect()
        try:
            inv = b.discover_inventory()
            plan_u = _plan_3pt(icomp=0.01, auto_abort=inject_227)
            cfg = PlanCompiler.compile(plan_u, inv).execution_config
            b.initialize_session()
            b.configure_sweep(cfg)

            orig_q = tr.query
            orig_rr = tr.read_raw
            post_ready = {"active": False}
            orig_stb = tr.read_stb

            def _stb(_orig=orig_stb, _pr=post_ready) -> int:
                val = _orig()
                if val & 16:
                    _pr["active"] = True
                return val

            def _q(
                cmd: str,
                _orig=orig_q,
                _pr=post_ready,
                _nub=fake_nub,
                _i227=inject_227,
            ) -> str:
                u = cmd.strip().upper()
                if _pr["active"]:
                    if u == "NUB?":
                        return f"{_nub}\r\n"
                    if _i227 and u.startswith("ERR?"):
                        return "227,0,0,0\r\n"
                return _orig(cmd)

            def _rr(_orig=orig_rr, _wb=wire_bytes) -> bytes:
                _ = _orig()
                return _wb

            tr.read_stb = _stb  # type: ignore[method-assign]
            tr.query = _q  # type: ignore[method-assign]
            tr.read_raw = _rr  # type: ignore[method-assign]

            out = b.execute_inner_sweep(cfg.expected_schema)
            assert out.parsed.is_complete is False
            assert out.parsed.incomplete_reason == exp_reason
            assert out.auto_aborted_by_instrument is inject_227
            assert b._unresolved_operation is True
            assert b._armed_session_generation is None
            assert b._armed_source_spec is None
            assert b._initialized_session_generation is None

            post_ready["active"] = False
            tr.read_stb = orig_stb  # type: ignore[method-assign]
            tr.query = orig_q  # type: ignore[method-assign]
            tr.read_raw = orig_rr  # type: ignore[method-assign]

            snap = len(tr.history)
            with pytest.raises(InstrumentError, match="unresolved"):
                b.execute_inner_sweep(cfg.expected_schema)
            with pytest.raises(InstrumentError, match="unresolved"):
                b.set_constant_biases(
                    [
                        BiasCommandSpec(
                            slot=5, voltage_v=0.0, current_compliance_a=0.01, source_range_code=0
                        )
                    ]
                )
            with pytest.raises(InstrumentError, match="unresolved"):
                b.configure_sweep(cfg)
            with pytest.raises(InstrumentError, match="unresolved"):
                b.probe_readonly_status()
            assert len(tr.history) == snap

            assert b.verified_safe_shutdown(f"r45_recover_{case_name}").confirmed_safe is True
            assert b._unresolved_operation is False
        finally:
            b.close()

    # Finding 1c: Clean documented WM 2 auto-abort (ERR? 227 + valid prefix + sentinel)
    # is NOT quarantined (probes/reconfig/shutdown still work) and disarms the sweep.
    emu_aa = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=100.0),
    )
    b_aa = E5270BBackend(
        "MOCK::R45_CLEAN_AUTO_ABORT",
        safety_latch=SafetyLatch("MOCK::R45_CLEAN_AUTO_ABORT", state_dir=tmp_path / "l_clean_aa"),
        transport_factory=lambda _r, _t: MockVisaTransport(emu_aa),
    )
    b_aa.connect()
    try:
        inv_aa = b_aa.discover_inventory()
        plan_aa = _plan_3pt(icomp=0.001, auto_abort=True)
        cfg_aa = PlanCompiler.compile(plan_aa, inv_aa).execution_config
        b_aa.initialize_session()
        b_aa.configure_sweep(cfg_aa)
        out_aa = b_aa.execute_inner_sweep(cfg_aa.expected_schema)
        assert out_aa.auto_aborted_by_instrument is True
        assert out_aa.parsed.is_complete is False
        assert b_aa._unresolved_operation is False
        assert b_aa._armed_session_generation is None
        assert b_aa._armed_source_spec is None
        assert b_aa._initialized_session_generation == b_aa.session.session_generation

        probe_aa = b_aa.probe_readonly_status()
        assert str(probe_aa["lop"]).startswith("LOP")
        with pytest.raises(InstrumentError, match="armed sweep configuration"):
            b_aa.execute_inner_sweep(cfg_aa.expected_schema)
        b_aa.configure_sweep(cfg_aa)
        b_aa.set_constant_biases(
            [BiasCommandSpec(slot=5, voltage_v=0.0, current_compliance_a=0.01, source_range_code=0)]
        )
        assert b_aa.verified_safe_shutdown("r45_clean_aa_sd").confirmed_safe is True
    finally:
        b_aa.close()

    # Finding 1d: User-abort salvage with corrupt source coordinate marks abort_readback_ok=False
    # and quarantines the session.
    emu_uab = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=100.0),
        step_delay_sim_s=0.05,
    )
    tr_uab = MockVisaTransport(emu_uab)
    b_uab = E5270BBackend(
        "MOCK::R45_UAB_CORRUPT",
        safety_latch=SafetyLatch("MOCK::R45_UAB_CORRUPT", state_dir=tmp_path / "l_uab_corrupt"),
        transport_factory=lambda _r, _t: tr_uab,
    )
    b_uab.connect()
    try:
        inv_u = b_uab.discover_inventory()
        cfg_u = PlanCompiler.compile(_plan_3pt(icomp=0.01), inv_u).execution_config
        b_uab.initialize_session()
        b_uab.configure_sweep(cfg_u)
        orig_wu = tr_uab.write
        orig_stbu = tr_uab.read_stb
        orig_qu = tr_uab.query
        orig_rru = tr_uab.read_raw
        orig_rbu = tr_uab.read_bytes
        tok_u = CancellationToken()
        u_state = {"ab": False, "ready": False}

        def _w_u(cmd: str) -> None:
            if cmd.strip().upper() == "AB":
                u_state["ab"] = True
            orig_wu(cmd)

        def _stb_u() -> int:
            val = orig_stbu()
            if u_state["ready"]:
                u_state["ready"] = False
                return val | 1
            if u_state["ab"] and (val & 16):
                u_state["ab"] = False
                u_state["ready"] = True
                return 16
            return val

        def _q_u(cmd: str) -> str:
            if tok_u.is_active_abort and cmd.strip().upper() == "NUB?":
                return "3\r\n"
            return orig_qu(cmd)

        def _rb_u(count: int, *, break_on_termchar: bool = False) -> bytes:
            if tok_u.is_active_abort:
                return b"000DI+0.000000E+00,000EV+0.000000E+00,  WDv+5.000000E-01,"
            return orig_rbu(count, break_on_termchar=break_on_termchar)

        tr_uab.write = _w_u  # type: ignore[method-assign]
        tr_uab.read_stb = _stb_u  # type: ignore[method-assign]
        tr_uab.query = _q_u  # type: ignore[method-assign]
        tr_uab.read_bytes = _rb_u  # type: ignore[method-assign]
        out_uab = b_uab.execute_inner_sweep(
            cfg_u.expected_schema,
            cancel_token=tok_u,
            on_xe_in_flight=lambda: tok_u.request_active_abort("corrupt salvage grid"),
        )
        assert out_uab.abort_readback_ok is False
        assert "Corrupt abort readback" in str(out_uab.abort_readback_error)
        assert b_uab._unresolved_operation is True
        tr_uab.write = orig_wu  # type: ignore[method-assign]
        tr_uab.read_stb = orig_stbu  # type: ignore[method-assign]
        tr_uab.query = orig_qu  # type: ignore[method-assign]
        tr_uab.read_raw = orig_rru  # type: ignore[method-assign]
        tr_uab.read_bytes = orig_rbu  # type: ignore[method-assign]
        assert b_uab.verified_safe_shutdown("r45_recover_uab").confirmed_safe is True
    finally:
        b_uab.close()

    # Finding 2a & 2b: First PRE_ZERO_FAILED + verified disconnect followed by SafetyLatchError
    # preserves transition history across explicit retry AND context-manager exit, without
    # dropping to SAFE until a separate verified recovery runs.
    for use_context_exit in (False, True):
        emu_f2 = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        f2_ctrl = {"fail_dv0": False, "fail_latch": False}

        def _f2_tr(_r, _t, _emu=emu_f2, _ctrl=f2_ctrl) -> MockVisaTransport:
            tr_f2 = MockVisaTransport(_emu)
            orig_wf2 = tr_f2.write

            def _wf2(cmd: str) -> None:
                if _ctrl["fail_dv0"] and cmd.strip().upper().startswith("DV 5,0,0"):
                    raise TransportError("PRE_ZERO failed on slot 5")
                orig_wf2(cmd)

            tr_f2.write = _wf2  # type: ignore[method-assign]
            return tr_f2

        suffix = "ctx" if use_context_exit else "retry"
        latch_f2 = SafetyLatch(
            f"MOCK::R45_F2_{suffix}", state_dir=tmp_path / f"l_r45_f2_{suffix}"
        )
        orig_record_sd = latch_f2.record_shutdown

        def _guarded_record(rep, *, defer_log=None, _orig=orig_record_sd, _ctrl=f2_ctrl):
            if _ctrl["fail_latch"]:
                _ctrl["fail_latch"] = False
                raise SafetyLatchError("Simulated disk failure saving UNKNOWN report")
            return _orig(rep, defer_log=defer_log)

        latch_f2.record_shutdown = _guarded_record  # type: ignore[method-assign]
        b_f2 = E5270BBackend(
            f"MOCK::R45_F2_{suffix}",
            safety_latch=latch_f2,
            transport_factory=_f2_tr,
        )

        if not use_context_exit:
            b_f2.connect()
            try:
                inv_f2 = b_f2.discover_inventory()
                cfg_f2 = PlanCompiler.compile(_plan_3pt(), inv_f2).execution_config
                b_f2.initialize_session()
                b_f2.configure_sweep(cfg_f2)
                b_f2.set_constant_biases(
                    [
                        BiasCommandSpec(
                            slot=5, voltage_v=0.5, current_compliance_a=0.01, source_range_code=0
                        )
                    ]
                )
                f2_ctrl["fail_dv0"] = True
                f2_ctrl["fail_latch"] = True
                with pytest.raises(SafetyLatchError, match="Simulated disk failure"):
                    b_f2.verified_safe_shutdown("r45_f2a_unpersisted")
                assert b_f2._session_unconfirmed_latch_persisted is False
                assert b_f2._op_saw_pre_zero_failed is True
                assert len(b_f2._op_transition_errors) >= 1
                assert len(b_f2._op_failed_shutdown_attempts) == 1

                f2_ctrl["fail_dv0"] = False
                rep_retry = b_f2.verified_safe_shutdown("r45_f2a_retry")
                assert rep_retry.confirmed_safe is False
                assert rep_retry.disconnect_verified is True
                assert "PRE_ZERO_FAILED" in rep_retry.steps_executed
                assert any(
                    "PRE_ZERO" in e or "zeroing" in e for e in rep_retry.transition_errors
                )
                assert len(rep_retry.failed_attempts) == 1
                assert latch_f2.state == SafetyState.UNKNOWN_OUTPUT_STATE
                assert b_f2._session_unconfirmed_latch_persisted is True

                rep_rec = b_f2.verified_safe_shutdown("r45_f2a_explicit_recovery")
                assert rep_rec.confirmed_safe is True
                assert rep_rec.transition_errors == ()
                assert rep_rec.failed_attempts == ()
                assert latch_f2.state == SafetyState.SAFE
            finally:
                b_f2.close()
        else:
            with pytest.raises(ShutdownError) as exc_ctx_f2:
                with b_f2:
                    inv_c = b_f2.discover_inventory()
                    cfg_c = PlanCompiler.compile(_plan_3pt(), inv_c).execution_config
                    b_f2.initialize_session()
                    b_f2.configure_sweep(cfg_c)
                    b_f2.set_constant_biases(
                        [
                            BiasCommandSpec(
                                slot=5,
                                voltage_v=0.5,
                                current_compliance_a=0.01,
                                source_range_code=0,
                            )
                        ]
                    )
                    f2_ctrl["fail_dv0"] = True
                    f2_ctrl["fail_latch"] = True
                    with pytest.raises(SafetyLatchError, match="Simulated disk failure"):
                        b_f2.verified_safe_shutdown("r45_f2b_unpersisted")
                    f2_ctrl["fail_dv0"] = False
            ctx_rep = exc_ctx_f2.value.shutdown_report
            assert ctx_rep is not None
            assert ctx_rep.confirmed_safe is False
            assert ctx_rep.disconnect_verified is True
            assert "PRE_ZERO_FAILED" in ctx_rep.steps_executed
            assert any("PRE_ZERO" in e or "zeroing" in e for e in ctx_rep.transition_errors)
            assert latch_f2.state == SafetyState.UNKNOWN_OUTPUT_STATE


def test_review_6397914376_wm_pcomp_auto_abort_gating_and_engine_latch_failure(tmp_path):
    """Verify Review #6397914376 Findings 1 and 2 across SDK and SweepEngine boundaries."""
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.instruments.base import BiasCommandSpec

    # Finding 1: Same clean ERR? 227 + valid prefix + sentinel readback must only stay
    # non-quarantined when the armed sweep could generate it (WM 2 or power_compliance_w set).
    clean_227_wire = (
        b"000DI+0.000000E+00,000EV+0.000000E+00,  WDv+0.000000E+00,"
        b"192DI+199.9999E+99,000EV+0.000000E+00,  EDv+1.000000E-01\r\n"
    )
    for case_id, auto_abort, pcomp_w, expect_quarantine in (
        ("wm2_only", True, None, False),
        ("wm1_with_pcomp", False, 0.005, False),
        ("wm1_no_pcomp", False, None, True),
    ):
        plan_f1 = ExperimentPlan(
            name=f"r46_f1_{case_id}",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(role="Force", slot=4, measure_current=True),
                TerminalMapping(role="Sense", slot=5, measure_current=False, measure_voltage=True),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force",
                start_v=0.0,
                stop_v=0.2,
                steps=3,
                current_compliance_a=0.01,
                power_compliance_w=pcomp_w,
            ),
            constant_biases=(
                ConstantBias(role="Sense", voltage_v=0.0, current_compliance_a=0.01),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": 1.0, "Sense": 1.0},
                max_abs_current_by_role={"Force": 0.02, "Sense": 0.02},
            ),
            acquisition=AcquisitionSettings(
                output_format=21,
                auto_abort_on_compliance=auto_abort,
            ),
        )
        emu_f1 = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=100.0),
        )
        tr_f1 = MockVisaTransport(emu_f1)
        b_f1 = E5270BBackend(
            f"MOCK::R46_F1_{case_id}",
            safety_latch=SafetyLatch(
                f"MOCK::R46_F1_{case_id}", state_dir=tmp_path / f"l_r46_f1_{case_id}"
            ),
            transport_factory=lambda _r, _t, _tr=tr_f1: _tr,
        )
        b_f1.connect()
        try:
            inv_f1 = b_f1.discover_inventory()
            cfg_f1 = PlanCompiler.compile(plan_f1, inv_f1).execution_config
            b_f1.initialize_session()
            b_f1.configure_sweep(cfg_f1)
            assert b_f1._armed_source_spec is not None
            assert b_f1._armed_source_spec.auto_abort == (2 if auto_abort else 1)

            orig_stb = tr_f1.read_stb
            orig_q = tr_f1.query
            orig_rr = tr_f1.read_raw
            post_ready = {"active": False}

            def _stb_f1(_orig=orig_stb, _pr=post_ready) -> int:
                val = _orig()
                if val & 16:
                    _pr["active"] = True
                return val

            def _q_f1(cmd: str, _orig=orig_q, _pr=post_ready) -> str:
                u = cmd.strip().upper()
                if _pr["active"]:
                    if u == "NUB?":
                        return "6\r\n"
                    if u.startswith("ERR?"):
                        return "227,0,0,0\r\n"
                return _orig(cmd)

            def _rr_f1(_orig=orig_rr, _wb=clean_227_wire) -> bytes:
                _ = _orig()
                return _wb

            tr_f1.read_stb = _stb_f1  # type: ignore[method-assign]
            tr_f1.query = _q_f1  # type: ignore[method-assign]
            tr_f1.read_raw = _rr_f1  # type: ignore[method-assign]

            out_f1 = b_f1.execute_inner_sweep(cfg_f1.expected_schema)
            assert out_f1.auto_aborted_by_instrument is True
            assert out_f1.parsed.is_complete is False
            assert b_f1._armed_session_generation is None
            assert b_f1._armed_source_spec is None

            post_ready["active"] = False
            tr_f1.read_stb = orig_stb  # type: ignore[method-assign]
            tr_f1.query = orig_q  # type: ignore[method-assign]
            tr_f1.read_raw = orig_rr  # type: ignore[method-assign]

            if expect_quarantine:
                assert b_f1._unresolved_operation is True
                assert b_f1._initialized_session_generation is None
                snap_f1 = len(tr_f1.history)
                with pytest.raises(InstrumentError, match="unresolved"):
                    b_f1.execute_inner_sweep(cfg_f1.expected_schema)
                with pytest.raises(InstrumentError, match="unresolved"):
                    b_f1.set_constant_biases(
                        [
                            BiasCommandSpec(
                                slot=5,
                                voltage_v=0.0,
                                current_compliance_a=0.01,
                                source_range_code=0,
                            )
                        ]
                    )
                with pytest.raises(InstrumentError, match="unresolved"):
                    b_f1.configure_sweep(cfg_f1)
                with pytest.raises(InstrumentError, match="unresolved"):
                    b_f1.probe_readonly_status()
                assert len(tr_f1.history) == snap_f1
            else:
                assert b_f1._unresolved_operation is False
                assert b_f1._initialized_session_generation == b_f1.session.session_generation
                assert str(b_f1.probe_readonly_status()["lop"]).startswith("LOP")
                snap_disarm = len(tr_f1.history)
                with pytest.raises(InstrumentError, match="armed sweep configuration"):
                    b_f1.execute_inner_sweep(cfg_f1.expected_schema)
                assert len(tr_f1.history) == snap_disarm
                b_f1.configure_sweep(cfg_f1)
                b_f1.set_constant_biases(
                    [
                        BiasCommandSpec(
                            slot=5,
                            voltage_v=0.0,
                            current_compliance_a=0.01,
                            source_range_code=0,
                        )
                    ]
                )

            assert b_f1.verified_safe_shutdown(f"r46_f1_{case_id}").confirmed_safe is True
            assert b_f1._unresolved_operation is False
        finally:
            b_f1.close()

    # Finding 2: SweepEngine preserves single real shutdown attempt (no duplicate synthetic
    # entry and no lost disconnect_verified) across transient and persistent latch-write errors.
    plan_f2 = ExperimentPlan(
        name="r46_engine_latch_fail",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Sense", slot=5, measure_current=False, measure_voltage=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.0,
            stop_v=0.2,
            steps=3,
            current_compliance_a=0.01,
        ),
        outer_axes=(
            OuterVoltageAxis(role="Sense", values_v=(0.5,), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Sense": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Sense": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # 2A: PRE_ZERO_FAILED + verified disconnect + one-shot SafetyLatchError -> Retry 2 persists
    # UNKNOWN_OUTPUT_STATE with len(failed_attempts) == 1 (exact deduplication).
    emu_2a = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    ctrl_2a = {"xe_seen": False, "fail_dv0": True}

    def _tr_2a(_r, _t) -> MockVisaTransport:
        tr = MockVisaTransport(emu_2a)
        orig_w = tr.write

        def _w(cmd: str) -> None:
            u = cmd.strip().upper()
            if u == "XE":
                ctrl_2a["xe_seen"] = True
            elif ctrl_2a["xe_seen"] and ctrl_2a["fail_dv0"] and u.startswith("DV 5,0,0"):
                ctrl_2a["fail_dv0"] = False
                raise TransportError("PRE_ZERO failed on slot 5")
            orig_w(cmd)

        tr.write = _w  # type: ignore[method-assign]
        return tr

    latch_2a = SafetyLatch("MOCK::R46_2A", state_dir=tmp_path / "l_r46_2a")
    orig_rec_2a = latch_2a.record_shutdown
    rec_calls_2a = {"n": 0}

    def _rec_2a(rep, *, defer_log=None):
        rec_calls_2a["n"] += 1
        if rec_calls_2a["n"] == 1:
            raise SafetyLatchError("Simulated transient latch write error")
        return orig_rec_2a(rep, defer_log=defer_log)

    latch_2a.record_shutdown = _rec_2a  # type: ignore[method-assign]
    b_2a = E5270BBackend("MOCK::R46_2A", safety_latch=latch_2a, transport_factory=_tr_2a)
    with pytest.raises(ShutdownError) as exc_2a:
        SweepEngine(b_2a).run(plan_f2, tmp_path / "eng_2a_runs")

    sd_2a = exc_2a.value.shutdown_report
    assert sd_2a is not None
    assert rec_calls_2a["n"] == 2
    assert sd_2a.confirmed_safe is False
    assert sd_2a.disconnect_verified is True
    assert "PRE_ZERO_FAILED" in sd_2a.steps_executed
    assert len(sd_2a.transition_errors) >= 1
    assert len(sd_2a.failed_attempts) == 1
    assert sd_2a.failed_attempts[0]["disconnect_verified"] is True
    assert any(
        "Safety latch persistence failed" in e
        and "Simulated transient latch write error" in e
        for e in sd_2a.failed_attempts[0]["errors"]
    )
    assert latch_2a.state == SafetyState.UNKNOWN_OUTPUT_STATE
    assert exc_2a.value.run_dir is not None
    rec_store_2a = RunStore.recover(exc_2a.value.run_dir)
    assert rec_store_2a.status_valid is True
    assert rec_store_2a.status["state"] == "UNKNOWN_OUTPUT_STATE"
    assert rec_store_2a.status["shutdown_report"]["disconnect_verified"] is True
    assert len(rec_store_2a.status["shutdown_report"]["failed_attempts"]) == 1

    # 2B: Clean disconnect + one-shot SafetyLatchError -> Retry 2 completes SAFE with 1 attempt.
    emu_2b = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    latch_2b = SafetyLatch("MOCK::R46_2B", state_dir=tmp_path / "l_r46_2b")
    orig_rec_2b = latch_2b.record_shutdown
    rec_calls_2b = {"n": 0}

    def _rec_2b(rep, *, defer_log=None):
        rec_calls_2b["n"] += 1
        if rec_calls_2b["n"] == 1:
            raise SafetyLatchError("Transient disk blip")
        return orig_rec_2b(rep, defer_log=defer_log)

    latch_2b.record_shutdown = _rec_2b  # type: ignore[method-assign]
    b_2b = E5270BBackend(
        "MOCK::R46_2B",
        safety_latch=latch_2b,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_2b),
    )
    res_2b = SweepEngine(b_2b).run(plan_f2, tmp_path / "eng_2b_runs")
    assert res_2b.final_state == "COMPLETED"
    assert rec_calls_2b["n"] == 2
    assert res_2b.shutdown_report.confirmed_safe is True
    assert res_2b.shutdown_report.disconnect_verified is True
    assert len(res_2b.shutdown_report.failed_attempts) == 1
    assert res_2b.shutdown_report.failed_attempts[0]["disconnect_verified"] is True
    assert any(
        "Transient disk blip" in e for e in res_2b.shutdown_report.failed_attempts[0]["errors"]
    )
    assert latch_2b.state == SafetyState.SAFE
    rec_store_2b = RunStore.recover(res_2b.run_dir)
    assert rec_store_2b.is_clean is True
    assert rec_store_2b.status_valid is True
    assert rec_store_2b.shutdown_verified is True
    assert len(rec_store_2b.status["shutdown_report"]["failed_attempts"]) == 1

    # 2C: Persistent SafetyLatchError on every attempt keeps disconnect_verified=True & 1 prior
    # attempt on both raised SafetyLatchError.shutdown_report and RunStore status.json.
    emu_2c = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    latch_2c = SafetyLatch("MOCK::R46_2C", state_dir=tmp_path / "l_r46_2c")
    rec_calls_2c = {"n": 0}

    def _rec_2c(rep, *, defer_log=None):
        del rep, defer_log
        rec_calls_2c["n"] += 1
        raise SafetyLatchError(f"Persistent disk error #{rec_calls_2c['n']}")

    latch_2c.record_shutdown = _rec_2c  # type: ignore[method-assign]
    b_2c = E5270BBackend(
        "MOCK::R46_2C",
        safety_latch=latch_2c,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_2c),
    )
    with pytest.raises(SafetyLatchError, match="Persistent disk error #2") as exc_2c:
        SweepEngine(b_2c).run(plan_f2, tmp_path / "eng_2c_runs")

    assert rec_calls_2c["n"] == 2
    sd_2c = getattr(exc_2c.value, "shutdown_report", None)
    assert sd_2c is not None
    assert sd_2c.confirmed_safe is False
    assert sd_2c.disconnect_verified is True
    assert len(sd_2c.failed_attempts) == 1
    assert sd_2c.failed_attempts[0]["disconnect_verified"] is True
    assert any("Persistent disk error #1" in e for e in sd_2c.failed_attempts[0]["errors"])
    assert any("Persistent disk error #2" in e for e in sd_2c.errors)
    run_dir_2c = getattr(exc_2c.value, "run_dir", None)
    assert run_dir_2c is not None
    rec_store_2c = RunStore.recover(run_dir_2c)
    assert rec_store_2c.status_valid is True
    assert rec_store_2c.status["state"] == "UNKNOWN_OUTPUT_STATE"
    assert rec_store_2c.status["shutdown_report"]["disconnect_verified"] is True
    assert len(rec_store_2c.status["shutdown_report"]["failed_attempts"]) == 1


def test_review_6404327311_real_marker_clear_failure_carries_consistent_report(
    tmp_path, monkeypatch, capsys
):
    """Real _clear_persisted_fault_locked failures carry one corrected ShutdownReport everywhere."""
    import pyvar3.instruments.safety as safety_mod

    orig_unlink = Path.unlink
    orig_fsync_dir = safety_mod._fsync_directory

    # Case A: Real Path.unlink failure on marker clear during direct SDK recovery -> close persists
    # UNKNOWN_OUTPUT_STATE with corrected (confirmed_safe=False, disconnect_verified=True) report.
    res_a = "MOCK::R47_UNLINK_FAIL"
    latch_a = SafetyLatch(res_a, state_dir=tmp_path / "l_r47_a")
    latch_a.record_shutdown(ShutdownReport(confirmed_safe=False, reason="prior crash"))
    marker_a = latch_a._latch_file
    assert marker_a is not None and marker_a.is_file()

    emu_a = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    b_a = E5270BBackend(
        res_a,
        safety_latch=latch_a,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_a),
    )
    fail_a = {"unlink": True}

    def _unlink_a(self: Path, missing_ok: bool = False) -> None:
        if fail_a["unlink"] and self == marker_a:
            raise PermissionError(errno.EACCES, "Simulated EACCES unlinking marker", str(self))
        orig_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "unlink", _unlink_a)
        b_a.connect()
        try:
            with pytest.raises(
                SafetyLatchError, match="Simulated EACCES unlinking marker"
            ) as exc_a:
                b_a.verified_safe_shutdown("case_a_recovery")
        finally:
            close_errs_a = b_a.close()

    assert close_errs_a == []
    sd_exc_a = getattr(exc_a.value, "shutdown_report", None)
    assert isinstance(sd_exc_a, ShutdownReport)
    assert sd_exc_a.confirmed_safe is False
    assert sd_exc_a.disconnect_verified is True
    assert sd_exc_a.latch_error is not None
    assert "Simulated EACCES unlinking marker" in sd_exc_a.latch_error
    assert any("Safety latch persistence failed" in e for e in sd_exc_a.errors)
    assert sd_exc_a.lop_response is not None and sd_exc_a.wz_response == "0"
    assert sd_exc_a.err_response is not None

    # Persisted close-time disk record carries corrected report & truthful fault_reason.
    disk_a = json.loads(marker_a.read_text(encoding="utf-8"))
    assert disk_a["state"] == "UNKNOWN_OUTPUT_STATE"
    assert "Electrical disconnect verified" in disk_a["fault_reason"]
    assert "outputs may be energized" not in disk_a["fault_reason"]
    assert disk_a["last_report"]["confirmed_safe"] is False
    assert disk_a["last_report"]["disconnect_verified"] is True
    assert "Simulated EACCES unlinking marker" in disk_a["last_report"]["latch_error"]

    fresh_a = SafetyLatch(res_a, state_dir=tmp_path / "l_r47_a")
    assert fresh_a.state == SafetyState.UNKNOWN_OUTPUT_STATE
    assert fresh_a.last_report == sd_exc_a
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        fresh_a.assert_can_energize()

    # Case B: Both marker-clear & close-time dir fsync fail -> in-memory latch and snapshot
    # retain the corrected report while close_errors report the storage failure.
    res_b = "MOCK::R47_FSYNC_FAIL"
    latch_b = SafetyLatch(res_b, state_dir=tmp_path / "l_r47_b")
    latch_b.record_shutdown(ShutdownReport(confirmed_safe=False, reason="prior brownout"))
    marker_b = latch_b._latch_file
    assert marker_b is not None

    emu_b = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    b_b = E5270BBackend(
        res_b,
        safety_latch=latch_b,
        transport_factory=lambda _r, _t: MockVisaTransport(emu_b),
    )

    def _fsync_b(directory: Path) -> None:
        if directory == marker_b.parent:
            raise OSError(errno.EIO, "Simulated EIO syncing latch dir")
        orig_fsync_dir(directory)

    with monkeypatch.context() as mp:
        mp.setattr(safety_mod, "_fsync_directory", _fsync_b)
        b_b.connect()
        try:
            with pytest.raises(SafetyLatchError, match="Simulated EIO syncing latch dir") as exc_b:
                b_b.verified_safe_shutdown("case_b_recovery")
            # Inside open session before close, snapshot() must preserve corrected report too!
            assert latch_b.snapshot().last_report == exc_b.value.shutdown_report
        finally:
            close_errs_b = b_b.close()

    assert len(close_errs_b) == 1
    assert "Simulated EIO syncing latch dir" in close_errs_b[0]
    sd_exc_b = getattr(exc_b.value, "shutdown_report", None)
    assert isinstance(sd_exc_b, ShutdownReport)
    assert sd_exc_b.confirmed_safe is False
    assert sd_exc_b.disconnect_verified is True
    assert sd_exc_b.latch_error is not None
    assert "Simulated EIO syncing latch dir" in sd_exc_b.latch_error
    assert latch_b.in_memory_state == SafetyState.UNKNOWN_OUTPUT_STATE
    assert latch_b.snapshot().last_report == sd_exc_b
    with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
        latch_b.assert_can_energize()

    # Case C: Direct recovery via run_verified_safe_shutdown() and CLI `safe-shutdown` under real
    # marker-clear unlink failure keeps command failed (exit 2), latch active, and JSON consistent.
    cli_res = "sim://e5270b"
    latch_c = SafetyLatch(cli_res)
    latch_c.record_shutdown(ShutdownReport(confirmed_safe=False, reason="simulated trip"))
    marker_c = latch_c._latch_file
    assert marker_c is not None and marker_c.is_file()
    fail_c = {"unlink": True}

    def _unlink_c(self: Path, missing_ok: bool = False) -> None:
        if fail_c["unlink"] and self == marker_c:
            raise PermissionError(errno.EACCES, "Simulated RO latch cleanup error", str(self))
        orig_unlink(self, missing_ok=missing_ok)

    capsys.readouterr()
    with monkeypatch.context() as mp:
        mp.setattr(Path, "unlink", _unlink_c)
        rec_c = run_verified_safe_shutdown(cli_res, family=InstrumentFamily.E5270B)
        assert rec_c["confirmed_safe"] is False
        assert rec_c["disconnect_verified"] is True
        assert rec_c["latch_state"] == "UNKNOWN_OUTPUT_STATE"
        assert "Simulated RO latch cleanup error" in str(rec_c["latch_error"])
        assert "Simulated RO latch cleanup error" in str(rec_c.get("latch_fault_reason", ""))
        assert rec_c["lop_response"] is not None and rec_c["wz_response"] == "0"
        assert rec_c["err_response"] is not None

        # Energization stays blocked and disk file reflects corrected report.
        with pytest.raises(SafetyLatchError, match="UNKNOWN_OUTPUT_STATE"):
            SafetyLatch(cli_res).assert_can_energize()
        disk_c = json.loads(marker_c.read_text(encoding="utf-8"))
        assert disk_c["state"] == "UNKNOWN_OUTPUT_STATE"
        assert disk_c["last_report"]["confirmed_safe"] is False
        assert disk_c["last_report"]["disconnect_verified"] is True
        assert "Simulated RO latch cleanup error" in disk_c["last_report"]["latch_error"]

        rc_c = cli_main(["safe-shutdown", "--resource", cli_res, "--backend", "e5270b"])
        io_c = capsys.readouterr()
        assert rc_c == 2
        cli_json_c = json.loads(io_c.out)
        assert cli_json_c["confirmed_safe"] is False
        assert cli_json_c["disconnect_verified"] is True
        assert cli_json_c["latch_state"] == "UNKNOWN_OUTPUT_STATE"
        assert "Simulated RO latch cleanup error" in cli_json_c["latch_error"]
        assert "electrical disconnect WAS verified" in io_c.err

    # Once cleanup permission is restored, safe-shutdown returns 0 and clears latch to SAFE.
    fail_c["unlink"] = False
    assert cli_main(["safe-shutdown", "--resource", cli_res, "--backend", "e5270b"]) == 0
    capsys.readouterr()
    assert SafetyLatch(cli_res).state == SafetyState.SAFE

    # Case D: SweepEngine.run() with (1) 1-shot transient _fsync_directory marker-clear failure ->
    # recovers CLEAN on retry 2; (2) persistent Path.unlink failure -> exit 2 CLI notice,
    # RunStore status.json, SafetyLatchError.shutdown_report, and close-time disk latch all agree.
    plan_d = ExperimentPlan(
        name="r47_real_clear_fail",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Sense", slot=5, measure_current=False, measure_voltage=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.0,
            stop_v=0.2,
            steps=3,
            current_compliance_a=0.01,
        ),
        outer_axes=(
            OuterVoltageAxis(role="Sense", values_v=(0.5,), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Sense": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Sense": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # D1: 1-shot transient _fsync_directory failure on marker clear -> retry 2 succeeds SAFE.
    res_d1 = "MOCK::R47_D1"
    latch_d1 = SafetyLatch(res_d1, state_dir=tmp_path / "l_r47_d1")
    marker_d1 = latch_d1._latch_file
    assert marker_d1 is not None
    fsync_calls_d1 = {"n": 0, "completed": 0, "armed": False}

    def _fsync_d1(directory: Path) -> None:
        if fsync_calls_d1["armed"] and directory == marker_d1.parent:
            fsync_calls_d1["n"] += 1
            if fsync_calls_d1["n"] == 1:
                raise OSError(errno.EIO, "Transient dir sync glitch")
        orig_fsync_dir(directory)
        if fsync_calls_d1["armed"] and directory == marker_d1.parent:
            fsync_calls_d1["completed"] += 1

    emu_d1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )

    def _tr_d1(_r, _t) -> MockVisaTransport:
        tr = MockVisaTransport(emu_d1)
        orig_w = tr.write

        def _w(cmd: str) -> None:
            if cmd.strip().upper() == "XE":
                fsync_calls_d1["armed"] = True
            orig_w(cmd)

        tr.write = _w  # type: ignore[method-assign]
        return tr

    with monkeypatch.context() as mp:
        mp.setattr(safety_mod, "_fsync_directory", _fsync_d1)
        res_out_d1 = SweepEngine(
            E5270BBackend(res_d1, safety_latch=latch_d1, transport_factory=_tr_d1)
        ).run(plan_d, tmp_path / "eng_d1")

    assert fsync_calls_d1["completed"] >= 1
    assert res_out_d1.final_state == "COMPLETED"
    assert res_out_d1.shutdown_report.confirmed_safe is True
    assert len(res_out_d1.shutdown_report.failed_attempts) == 1
    assert res_out_d1.shutdown_report.failed_attempts[0]["disconnect_verified"] is True
    assert "Transient dir sync glitch" in str(
        res_out_d1.shutdown_report.failed_attempts[0].get("latch_error", "")
    )
    assert latch_d1.state == SafetyState.SAFE

    # D2: Persistent Path.unlink failure on marker clear across SweepEngine retries.
    res_d2 = "MOCK::R47_D2"
    latch_d2 = SafetyLatch(res_d2, state_dir=tmp_path / "l_r47_d2")
    marker_d2 = latch_d2._latch_file
    assert marker_d2 is not None
    unlink_hits_d2 = {"n": 0, "armed": False}

    def _unlink_d2(self: Path, missing_ok: bool = False) -> None:
        if unlink_hits_d2["armed"] and self == marker_d2:
            unlink_hits_d2["n"] += 1
            raise PermissionError(errno.EACCES, "Persistent marker unlink EACCES", str(self))
        orig_unlink(self, missing_ok=missing_ok)

    emu_d2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )

    def _tr_d2(_r, _t) -> MockVisaTransport:
        tr = MockVisaTransport(emu_d2)
        orig_w = tr.write

        def _w(cmd: str) -> None:
            if cmd.strip().upper() == "XE":
                unlink_hits_d2["armed"] = True
            orig_w(cmd)

        tr.write = _w  # type: ignore[method-assign]
        return tr

    with monkeypatch.context() as mp:
        mp.setattr(Path, "unlink", _unlink_d2)
        with pytest.raises(SafetyLatchError, match="Persistent marker unlink EACCES") as exc_d2:
            SweepEngine(
                E5270BBackend(res_d2, safety_latch=latch_d2, transport_factory=_tr_d2)
            ).run(plan_d, tmp_path / "eng_d2")

    assert unlink_hits_d2["n"] == 2
    sd_d2 = getattr(exc_d2.value, "shutdown_report", None)
    assert isinstance(sd_d2, ShutdownReport)
    assert sd_d2.confirmed_safe is False
    assert sd_d2.disconnect_verified is True
    assert sd_d2.latch_error is not None
    assert "Persistent marker unlink EACCES" in sd_d2.latch_error
    from pyvar3.cli import _format_unconfirmed_shutdown_warning

    warn_d2 = _format_unconfirmed_shutdown_warning(exc_d2.value)
    assert warn_d2 is not None
    assert "electrical disconnect WAS verified" in warn_d2
    assert "Persistent marker unlink EACCES" in warn_d2
    assert len(sd_d2.failed_attempts) == 1
    assert sd_d2.failed_attempts[0]["disconnect_verified"] is True
    assert "Persistent marker unlink EACCES" in str(sd_d2.failed_attempts[0]["latch_error"])

    run_dir_d2 = getattr(exc_d2.value, "run_dir", None)
    assert run_dir_d2 is not None
    rec_d2 = RunStore.recover(run_dir_d2)
    assert rec_d2.status_valid is True
    assert rec_d2.status["state"] == "UNKNOWN_OUTPUT_STATE"
    assert rec_d2.status["shutdown_report"]["disconnect_verified"] is True
    assert "Persistent marker unlink EACCES" in rec_d2.status["shutdown_report"]["latch_error"]

    disk_d2 = json.loads(marker_d2.read_text(encoding="utf-8"))
    assert disk_d2["state"] == "UNKNOWN_OUTPUT_STATE"
    assert "Electrical disconnect verified" in disk_d2["fault_reason"]
    assert disk_d2["last_report"]["confirmed_safe"] is False
    assert disk_d2["last_report"]["disconnect_verified"] is True
    assert "Persistent marker unlink EACCES" in disk_d2["last_report"]["latch_error"]

    # Case E: invalidate_owner_session() without report never persists stale confirmed_safe=True.
    latch_e = SafetyLatch("MOCK::R47_E", state_dir=tmp_path / "l_r47_e")
    latch_e.record_shutdown(
        ShutdownReport(confirmed_safe=True, reason="prior clean", disconnect_verified=True)
    )
    latch_e.mark_energized()
    latch_e.invalidate_owner_session(mark_unknown_reason="session dropped")
    assert latch_e._latch_file is not None
    disk_e = json.loads(latch_e._latch_file.read_text(encoding="utf-8"))
    assert disk_e["state"] == "UNKNOWN_OUTPUT_STATE"
    assert disk_e["last_report"] is None


def test_sigint_bridge_deduplicates_py_before_c_wakeup_race(monkeypatch):
    """Reverse py-before-c wakeup delivery pairs cleanly without false FD displacement."""
    import io

    from pyvar3.instruments import safety as safety_mod
    from pyvar3.instruments.safety import (
        _PY_BEFORE_C_PAIR_WINDOW_S,
        _SIGINT_WAKEUP_HUB,
        SigintCancellationBridge,
    )

    # Case 1: reverse order 1st SIGINT, then reverse order 2nd SIGINT.
    tok1 = CancellationToken()
    with SigintCancellationBridge(tok1, stream=io.StringIO()) as bridge1:
        bridge1._handle_sigint_wakeup(source="py")
        bridge1._handle_sigint_wakeup(source="c")
        assert tok1.mode == CancelMode.STOP_AFTER_CURVE
        assert _SIGINT_WAKEUP_HUB.c_wakeup_live is True
        bridge1._handle_sigint_wakeup(source="py")
        bridge1._handle_sigint_wakeup(source="c")
        assert tok1.mode == CancelMode.ACTIVE_ABORT
        assert _SIGINT_WAKEUP_HUB.c_wakeup_live is True

    # Case 2: reverse order 1st SIGINT, then normal c-before-py order 2nd SIGINT.
    tok2 = CancellationToken()
    with SigintCancellationBridge(tok2, stream=io.StringIO()) as bridge2:
        bridge2._handle_sigint_wakeup(source="py")
        bridge2._handle_sigint_wakeup(source="c")
        assert tok2.mode == CancelMode.STOP_AFTER_CURVE
        bridge2._handle_sigint_wakeup(source="c")
        bridge2._handle_sigint_wakeup(source="py")
        assert tok2.mode == CancelMode.ACTIVE_ABORT
        assert _SIGINT_WAKEUP_HUB.c_wakeup_live is True

    # Case 3: expired unmatched py wakeup does not swallow a later c wakeup.
    now_box = [100.0]
    monkeypatch.setattr(safety_mod.time, "monotonic", lambda: now_box[0])
    tok3 = CancellationToken()
    with SigintCancellationBridge(tok3, stream=io.StringIO()) as bridge3:
        bridge3._handle_sigint_wakeup(source="py")
        assert tok3.mode == CancelMode.STOP_AFTER_CURVE
        now_box[0] += _PY_BEFORE_C_PAIR_WINDOW_S + 0.1
        bridge3._handle_sigint_wakeup(source="c")
        assert tok3.mode == CancelMode.ACTIVE_ABORT
        assert _SIGINT_WAKEUP_HUB.c_wakeup_live is True
