"""Fault-injection and safety lifecycle tests (Issues #5 & #12)."""

import json
import threading
import time
from unittest.mock import MagicMock

import pytest

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import (
    InstrumentTimeoutError,
    MeasurementAbortedError,
    ProtocolError,
    ResourceBusyError,
    SafetyLatchError,
    ShutdownError,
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
from pyvar3.instruments.capabilities import (
    InstrumentFamily,
    SMUModuleType,
    build_slot_capability,
    default_lab_e5270b_inventory,
)
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.safety import CancellationToken, SafetyState
from pyvar3.instruments.session import TimeoutPolicy, VisaSessionOwner
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import FaultInjectionConfig, MockVisaTransport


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

    # Owned ResourceManager is closed alongside resource; external ResourceManager is NOT closed.
    mock_rm = MagicMock()
    mock_res = MagicMock()
    import pyvisa

    mock_res.__class__ = pyvisa.resources.MessageBasedResource
    mock_rm.open_resource.return_value = mock_res
    s_ext = VisaSessionOwner("GPIB0::17::INSTR", resource_manager=mock_rm)
    s_ext.open()
    s_ext.close()
    mock_res.close.assert_called_once()
    mock_rm.close.assert_not_called()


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
    assert backend.safety_latch.state == SafetyState.SAFE
    assert any(op == "CLEAR" for op, _ in transport.history)
    assert any(op == "WRITE" and cmd == "IN" for op, cmd in transport.history)
    assert any(op == "WRITE" and cmd == "CL" for op, cmd in transport.history)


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
