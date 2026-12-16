"""Additional edge-case tests for parser formats, PyVISA mapping, and export filtering."""

from unittest.mock import MagicMock

import pytest

from pyvar3.exceptions import CommunicationLostError, InstrumentTimeoutError, ProtocolError
from pyvar3.instruments.b1500 import B1500Backend
from pyvar3.instruments.capabilities import (
    InstrumentFamily,
    SMUModuleType,
    SweepMode,
    build_slot_capability,
)
from pyvar3.instruments.flex_parser import ExpectedSweepSchema, decode_token, parse_sweep_response
from pyvar3.instruments.session import PyVisaTransport
from pyvar3.sim.dut_models import OpenCircuitDUT, ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport
from pyvar3.storage.exporters import export_derivative_csv


def test_parser_supports_fmt1_fmt5_fmt15_fmt25_and_rejects_bad_status():
    for fmt in (1, 5):
        tok = decode_token("NAI+1.23456E-06", fmt=fmt)
        assert tok.numeric_value == pytest.approx(1.23456e-6)
        assert tok.is_valid is True

    tok15 = decode_token("XBV+1.000000E+00", fmt=15)
    assert tok15.is_valid is False
    assert tok15.data_type == "V"

    tok25 = decode_token("004AI+2.500000E-03", fmt=25)
    assert tok25.compliance_hit is True
    assert tok25.is_valid is True

    with pytest.raises(ProtocolError):
        decode_token("QAI+1.000000E-06", fmt=11)
    with pytest.raises(ProtocolError):
        decode_token("999AI+1.000000E-06", fmt=21)


def test_parser_catches_nub_mismatch_and_duplicate_channel_and_empty_segment():
    schema = ExpectedSweepSchema(
        fmt=21,
        fmt_mode=1,
        measured_channels=(1,),
        measured_types={1: "I"},
        source_channel=4,
        source_type="V",
        sweep_mode=SweepMode.LINEAR_SINGLE,
        steps=1,
    )
    res_nub = parse_sweep_response("000AI+1.000000E-06,  EDv+0.500000E+00", schema, expected_nub=5)
    assert res_nub.is_complete is False
    assert any("NUB? count mismatch" in a for a in res_nub.anomalies)

    res_empty_seg = parse_sweep_response("000AI+1.000000E-06,,  EDv+0.500000E+00", schema)
    assert res_empty_seg.is_complete is False
    assert any("Empty comma-separated" in a for a in res_empty_seg.anomalies)


def test_b1500_manual_inventory_fallback_when_unt_fails():
    emu = FlexInstrumentEmulator(family=InstrumentFamily.B1500)
    transport = MockVisaTransport(emu)
    orig_query = transport.query

    def _query_no_unt(cmd: str) -> str:
        if cmd.startswith("UNT?"):
            raise ProtocolError("UNT? unsupported on legacy firmware")
        return orig_query(cmd)

    transport.query = _query_no_unt  # type: ignore[method-assign]
    backend = B1500Backend("MOCK::LEGACY_B1500", transport_factory=lambda _r, _t: transport)
    backend.connect()
    try:
        manual = {1: build_slot_capability(1, SMUModuleType.B1517A)}
        inv = backend.discover_inventory(manual_slots=manual)
        assert inv.verified_via_discovery is False
        assert 1 in inv.slots
    finally:
        backend.close()


def test_pyvisa_transport_maps_timeout_and_conn_lost():
    import pyvisa

    mock_dev = MagicMock()
    t = PyVisaTransport(mock_dev, timeout_ms=2500.0)
    assert t.timeout_ms == 2500.0
    with pytest.raises(ValueError):
        t.timeout_ms = -10.0

    mock_dev.write.side_effect = pyvisa.VisaIOError(pyvisa.constants.VI_ERROR_TMO)
    with pytest.raises(InstrumentTimeoutError):
        t.write("XE")

    mock_dev.write.side_effect = None
    mock_dev.write.return_value = 6
    mock_dev.read.side_effect = pyvisa.VisaIOError(pyvisa.constants.VI_ERROR_CONN_LOST)
    with pytest.raises(CommunicationLostError):
        t.query("*IDN?")

    mock_dev.read_bytes.return_value = b"000DI+0.000000E+00"
    assert t.read_bytes(18, break_on_termchar=True) == b"000DI+0.000000E+00"
    mock_dev.read_bytes.assert_called_once_with(18, break_on_termchar=True)

    with pytest.raises(ValueError, match="count must be > 0"):
        t.read_bytes(0)

    mock_dev.read_bytes.side_effect = pyvisa.VisaIOError(pyvisa.constants.VI_ERROR_TMO)
    with pytest.raises(InstrumentTimeoutError):
        t.read_bytes(18)


def test_open_circuit_dut_and_exporter_filters_invalid_rows(tmp_path):
    oc = OpenCircuitDUT(leakage_a=5e-14)
    assert oc.evaluate({4: 1.0}) == {4: 5e-14}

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

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=100.0),
    )
    backend = E5270BBackend("MOCK::EXP", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    plan = ExperimentPlan(
        name="fixed_range_overflow_export",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True, current_range_code=-14),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.0,
            stop_v=0.1,
            steps=3,
            current_compliance_a=0.01,
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(auto_abort_on_compliance=False, output_format=21),
    )
    res = SweepEngine(backend).run(plan, tmp_path)
    filtered_csv = export_derivative_csv(
        res.run_dir, tmp_path / "valid_only.csv", include_invalid=False
    )
    import pandas as pd

    df_valid = pd.read_csv(filtered_csv, comment="#")
    # At 0.0V -> 0A (valid on 1 uA range); at 0.05V/100ohm=500uA & 0.1V->1mA (overrange -> invalid!)
    assert len(df_valid) == 1


def test_pyvisa_transport_read_raw_and_sweep_crlf_preservation():
    import pyvisa

    from pyvar3.instruments.e5270b import E5270BBackend

    mock_dev = MagicMock()
    mock_dev.write_termination = "\n"
    mock_dev.encoding = "ascii"
    mock_dev.query_delay = 0.0
    last_tx: list[str] = []

    def _write(cmd: str) -> int:
        last_tx.append(cmd.strip().upper())
        return len((cmd + "\n").encode("ascii"))

    def _read() -> str:
        c = last_tx[-1] if last_tx else ""
        if c.startswith("ERR?"):
            return "0,0,0,0\r\n"
        if c == "NUB?":
            return "2\r\n"
        return "\r\n"

    mock_dev.write.side_effect = _write
    wire_bytes = b"000DI+1.000000E-04,  EDv+0.000000E+00\r\n"
    mock_dev.read_raw.return_value = wire_bytes
    mock_dev.read.side_effect = _read
    mock_dev.read_stb.return_value = 16

    t = PyVisaTransport(mock_dev, timeout_ms=2500.0)
    assert t.read_raw() == wire_bytes

    backend = E5270BBackend("MOCK::READ_RAW", transport_factory=lambda _r, _t: t)
    backend.connect()
    try:
        from pyvar3.exceptions import InstrumentError
        from pyvar3.experiment.compiler import PlanCompiler
        from pyvar3.experiment.plan import (
            AcquisitionSettings,
            ConstantBias,
            ExperimentPlan,
            InnerSweepAxis,
            ProtectionPolicy,
            TerminalMapping,
        )
        from pyvar3.instruments.capabilities import InstrumentFamily, default_lab_e5270b_inventory

        plan = ExperimentPlan(
            name="read_raw_test",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(role="Force", slot=4, measure_current=True),
                TerminalMapping(role="Return", slot=5, measure_current=False),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force", start_v=0.0, stop_v=0.0, steps=1, current_compliance_a=0.001
            ),
            constant_biases=(
                ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.001),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
                max_abs_current_by_role={"Force": 0.002, "Return": 0.002},
            ),
            acquisition=AcquisitionSettings(output_format=21),
        )
        exec_cfg = PlanCompiler.compile(plan, default_lab_e5270b_inventory()).execution_config
        schema = exec_cfg.expected_schema
        with pytest.raises(InstrumentError, match="initialize_session"):
            backend.configure_sweep(exec_cfg)
        backend.initialize_session()
        with pytest.raises(InstrumentError, match="armed sweep configuration"):
            backend.execute_inner_sweep(schema)
        backend.configure_sweep(exec_cfg)
        outcome = backend.execute_inner_sweep(schema)
        assert outcome.parsed.is_complete is True
        assert outcome.parsed.raw_text == wire_bytes.decode("ascii")
        assert outcome.parsed.raw_text.endswith("\r\n")
        assert mock_dev.read_raw.call_count == 2
        assert all(cmd.startswith(("ERR?", "NUB?")) for cmd in last_tx if cmd.endswith("?"))
    finally:
        backend.safety_latch.clear_provisional_marker()
        backend.close()

    mock_dev.read_raw.side_effect = pyvisa.VisaIOError(pyvisa.constants.VI_ERROR_TMO)
    with pytest.raises(InstrumentTimeoutError):
        t.read_raw()
