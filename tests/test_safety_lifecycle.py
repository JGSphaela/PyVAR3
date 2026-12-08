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
    ResourceBusyError,
    SafetyLatchError,
    ShutdownError,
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
from pyvar3.instruments.capabilities import InstrumentFamily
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

    def _trigger_abort():
        time.sleep(0.05)
        token.request_active_abort("Operator emergency stop")

    t = threading.Thread(target=_trigger_abort, daemon=True)
    t.start()

    with pytest.raises(MeasurementAbortedError) as exc_info:
        engine.run(_resistor_plan(), tmp_path, cancel_token=token)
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
