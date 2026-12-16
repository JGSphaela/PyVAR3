"""Tests for strict schema-driven FLEX response parser (Issue #4)."""

import math

import pytest

from pyvar3.exceptions import MeasurementAbortedError, PlanValidationError
from pyvar3.instruments.capabilities import (
    InstrumentFamily,
    SMUModuleType,
    SweepMode,
    default_lab_e5270b_inventory,
)
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.flex_parser import (
    ExpectedSweepSchema,
    StatusFlag,
    StepBoundary,
    decode_token,
    describe_status_flags,
    parse_sweep_response,
)


def _schema(
    fmt: int = 21,
    steps: int = 2,
    mode: SweepMode = SweepMode.LINEAR_SINGLE,
    ts: bool = False,
):
    return ExpectedSweepSchema(
        fmt=fmt,
        fmt_mode=1,
        measured_channels=(1, 4),
        measured_types={1: "I", 4: "I"},
        source_channel=4,
        source_type="V",
        sweep_mode=mode,
        steps=steps,
        timestamps_enabled=ts,
    )


def test_fmt21_additive_bitmask_and_source_marker_separation():
    # Step 0: Drain normal (000), Gate oscillating+this_compliance (010 = 2+8), Source W lowercase v
    # Step 1: Drain compliance (008), Gate other_compliance (004), Source E lowercase v
    raw = (
        "000AI+1.250000E-03,010DI-5.000000E-09,  WDv+0.000000E+00,"
        "008AI-9.990000E-03,004DI+1.200000E-11,  EDv+1.000000E+00"
    )
    res = parse_sweep_response(raw, _schema(fmt=21, steps=2), expected_nub=6)
    assert res.is_complete is True
    assert len(res.points) == 2

    p0 = res.points[0]
    assert p0.step_boundary == StepBoundary.INTERMEDIATE
    assert p0.source_value == pytest.approx(0.0)
    assert p0.measurements[1].numeric_value == pytest.approx(1.25e-3)
    assert p0.measurements[1].is_valid is True
    assert p0.measurements[1].compliance_hit is False

    # Slot 4 had bitmask 010 (OSCILLATING | THIS_COMPLIANCE) -> invalid + compliance_hit!
    g0 = p0.measurements[4]
    assert g0.status_code == "010"
    assert g0.status_flags == (StatusFlag.OSCILLATING | StatusFlag.THIS_COMPLIANCE)
    assert g0.compliance_hit is True
    assert g0.is_valid is False

    p1 = res.points[1]
    assert p1.step_boundary == StepBoundary.FINAL
    assert p1.measurements[1].numeric_value == pytest.approx(-9.99e-3)
    assert p1.measurements[1].compliance_hit is True
    assert p1.measurements[1].is_valid is True


def test_fmt11_status_letters_and_sentinel_quarantine():
    raw = (
        "NAI+1.200000E-05,CDI+1.000000E-03,WDV+0.500000E+00,"
        "VAI+199.9999E+99,TDI+199.9999E+99,EDV+1.000000E+00"
    )
    res = parse_sweep_response(raw, _schema(fmt=11, steps=2), expected_nub=6)
    assert res.is_complete is False
    assert res.incomplete_reason == "auto_aborted_sentinel"
    assert len(res.points) == 2

    # Point 0 preserved accurately with compliance flag on slot 4.
    assert res.points[0].measurements[4].compliance_hit is True
    assert res.points[0].measurements[4].numeric_value == pytest.approx(1e-3)
    assert res.points[0].measurements[4].is_valid is True

    # Point 1 sentinel 199.9999E+99 quarantined to NaN + is_valid=False, never ordinary float!
    m_over = res.points[1].measurements[1]
    assert math.isnan(m_over.numeric_value)
    assert m_over.is_valid is False
    assert m_over.is_sentinel_overflow is True
    assert m_over.raw_token == "VAI+199.9999E+99"


def test_missing_measurement_with_intact_we_markers_fails_strict_validation():
    # Issue #4 reproduction: 2 steps expected with slots (1, 4), but slot 4 dropped on step 0!
    raw = (
        "000AI+1.000000E-06,  WDv+0.000000E+00,"
        "000AI+2.000000E-06,000DI+1.000000E-11,  EDv+1.000000E+00"
    )
    res = parse_sweep_response(raw, _schema(fmt=21, steps=2))
    assert res.is_complete is False
    assert any("slot 4" in a for a in res.anomalies)


def test_double_sweep_requires_2x_points_and_single_point_passes():
    # Single point (steps=1) with only E marker.
    raw_1 = "000AI+1.000000E-06,000DI+2.000000E-11,  EDv+0.500000E+00"
    res1 = parse_sweep_response(raw_1, _schema(fmt=21, steps=1), expected_nub=3)
    assert res1.is_complete is True
    assert len(res1.points) == 1

    # Double sweep steps=2 expects 4 points; providing only 2 points must fail!
    raw_2 = (
        "000AI+1.000000E-06,000DI+2.000000E-11,  WDv+0.000000E+00,"
        "000AI+2.000000E-06,000DI+3.000000E-11,  EDv+0.500000E+00"
    )
    res_dbl = parse_sweep_response(raw_2, _schema(fmt=21, steps=2, mode=SweepMode.LINEAR_DOUBLE))
    assert res_dbl.is_complete is False
    assert res_dbl.incomplete_reason == "point_count_mismatch"


def test_trailing_tokens_and_malformed_tokens_detected():
    raw_trailing = (
        "000AI+1.000000E-06,000DI+2.000000E-11,  EDv+0.500000E+00,"
        "000AI+9.999999E-01"
    )
    res = parse_sweep_response(raw_trailing, _schema(fmt=21, steps=1))
    assert res.is_complete is False
    assert any("trailing tokens" in a.lower() for a in res.anomalies)

    raw_malformed = "000AI+1.000000E-06,BAD_TOKEN,  EDv+0.500000E+00"
    res2 = parse_sweep_response(raw_malformed, _schema(fmt=21, steps=1))
    assert res2.is_complete is False
    assert any("Malformed FLEX token" in a for a in res2.anomalies)

    with pytest.raises(Exception):
        decode_token("NAI+1.0E+00_EXTRA", fmt=11)


def test_timestamps_enabled_parsing():
    raw = (
        "000AT+1.000000E-03,000AI+1.000000E-06,"
        "000DT+1.100000E-03,000DI+2.000000E-11,"
        "  EDv+0.500000E+00"
    )
    res = parse_sweep_response(raw, _schema(fmt=21, steps=1, ts=True), expected_nub=5)
    assert res.is_complete is True
    assert res.points[0].timestamps[1].numeric_value == pytest.approx(1e-3)
    assert res.points[0].timestamps[4].numeric_value == pytest.approx(1.1e-3)


def test_fmt_5_15_25_terminal_comma_and_strict_interior_empty_fields():
    # Documented trailing comma terminator on FMT 5, 15, and 25 parses cleanly with exact NUB?
    raw25 = "000AI+1.000000E-06,000DI+2.000000E-11,  EDv+0.500000E+00,"
    res25 = parse_sweep_response(raw25, _schema(fmt=25, steps=1), expected_nub=3)
    assert res25.is_complete is True
    assert res25.anomalies == ()
    assert len(res25.points) == 1

    raw15 = "NAI+1.000000E-06,NDI+2.000000E-11,EDV+0.500000E+00,"
    res15 = parse_sweep_response(raw15, _schema(fmt=15, steps=1), expected_nub=3)
    assert res15.is_complete is True

    raw5 = "NAI+1.00000E-06,NDI+2.00000E-11,EDV+0.50000E+00,"
    res5 = parse_sweep_response(raw5, _schema(fmt=5, steps=1), expected_nub=3)
    assert res5.is_complete is True

    # Double trailing commas and interior empty fields remain rejected even on FMT 25!
    res_dbl_comma = parse_sweep_response(raw25 + ",", _schema(fmt=25, steps=1), expected_nub=3)
    assert res_dbl_comma.is_complete is False
    assert any("Empty comma-separated" in a for a in res_dbl_comma.anomalies)

    raw_interior = "000AI+1.000000E-06,,000DI+2.000000E-11,  EDv+0.500000E+00,"
    res_interior = parse_sweep_response(raw_interior, _schema(fmt=25, steps=1))
    assert res_interior.is_complete is False
    assert any("Empty comma-separated" in a for a in res_interior.anomalies)

    # Non-comma-terminated formats (e.g. FMT 21) STILL reject trailing commas.
    res21_trailing = parse_sweep_response(raw25, _schema(fmt=21, steps=1), expected_nub=3)
    assert res21_trailing.is_complete is False


def test_strict_flex_numeric_sign_and_fixed_width():
    from pyvar3.exceptions import ProtocolError

    # Valid 12-char layouts (FMT 1/5): sn.nnnnn, snn.nnnn, snnn.nnn
    for tok in ("NAI+1.23456E-06", "NAI-12.3456E+00", "VAI+199.999E+99"):
        assert decode_token(tok, fmt=1).raw_token == tok
        assert decode_token(tok, fmt=5).raw_token == tok

    # Valid 13-char layouts (FMT 11/15/21/25): sn.nnnnnn, snn.nnnnn, snnn.nnnn
    for tok in ("NAI+1.234567E-06", "NAI-12.34567E+00", "VAI+199.9999E+99"):
        assert decode_token(tok, fmt=11).raw_token == tok
        assert decode_token(tok, fmt=15).raw_token == tok
    for tok in ("000AI+1.234567E-06", "000AI-12.34567E+00", "001AI+199.9999E+99"):
        assert decode_token(tok, fmt=21).raw_token == tok
        assert decode_token(tok, fmt=25).raw_token == tok

    # Missing leading sign, short mantissa, and mismatched FMT 12/13 width MUST fail closed.
    bad_cases = [
        ("000AI1.234567E-06", 21),
        ("NAI1.23456E-06", 1),
        ("NAI1.234567E-06", 11),
        ("000AI+1.0E-06", 21),
        ("NAI+1.23456E-06", 11),
        ("NAI+1.234567E-06", 1),
        ("000AI+1234.567E+00", 21),
    ]
    for bad_tok, fmt in bad_cases:
        with pytest.raises(ProtocolError, match="Malformed FLEX token"):
            decode_token(bad_tok, fmt=fmt)


def test_b1500_channels_i_j_and_force_saturation_status_f(tmp_path):
    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.instruments.b1500 import B1500Backend
    from pyvar3.instruments.capabilities import (
        InstrumentFamily,
        MainframeInventory,
        SMUModuleType,
        build_slot_capability,
    )
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport

    # 1. Replay 1-point FMT 11 replies for slots 8 (H), 9 (I), and 10 (J).
    for ch_char, slot in (("H", 8), ("I", 9), ("J", 10)):
        schema_slot = ExpectedSweepSchema(
            fmt=11,
            fmt_mode=1,
            measured_channels=(slot,),
            measured_types={slot: "I"},
            source_channel=slot,
            source_type="V",
            sweep_mode=SweepMode.LINEAR_SINGLE,
            steps=1,
        )
        raw_11 = f"N{ch_char}I+1.234567E-04,E{ch_char}V+0.500000E+00"
        res_11 = parse_sweep_response(raw_11, schema_slot, expected_nub=2)
        assert res_11.is_complete is True
        assert res_11.points[0].measurements[slot].numeric_value == pytest.approx(1.234567e-4)

        schema_21 = ExpectedSweepSchema(
            fmt=21,
            fmt_mode=1,
            measured_channels=(slot,),
            measured_types={slot: "I"},
            source_channel=slot,
            source_type="V",
            sweep_mode=SweepMode.LINEAR_SINGLE,
            steps=1,
        )
        raw_21 = f"000{ch_char}I+1.234567E-04,  E{ch_char}v+0.500000E+00"
        res_21 = parse_sweep_response(raw_21, schema_21, expected_nub=2)
        assert res_21.is_complete is True
        assert res_21.points[0].measurements[slot].slot == slot

    # 2. Force saturation 'F' in point 0 flags is_valid=False without breaking alignment of point 1.
    raw_f = (
        "FAI+1.000000E-03,FDI+0.000000E+00,WDV+0.000000E+00,"
        "NAI+2.000000E-03,NDI+0.000000E+00,EDV+0.500000E+00"
    )
    res_f = parse_sweep_response(raw_f, _schema(fmt=11, steps=2), expected_nub=6)
    assert res_f.is_complete is True
    assert len(res_f.points) == 2
    assert res_f.points[0].measurements[1].status_code == "F"
    assert res_f.points[0].measurements[1].status_flags == StatusFlag.FORCE_SATURATION
    assert res_f.points[0].measurements[1].is_valid is False
    assert res_f.points[0].measurements[1].numeric_value == pytest.approx(1e-3)
    assert res_f.points[1].measurements[1].status_code == "N"
    assert res_f.points[1].measurements[1].is_valid is True
    assert res_f.points[1].measurements[1].numeric_value == pytest.approx(2e-3)

    # 3. End-to-end B1500 simulator sweep using slots 9 (I) and 10 (J) + emulator F encoding.
    b1500_unt = "B1500A,A.01.00;" + ";".join(["0,0"] * 8) + ";B1517A,0;B1511B,0"
    inv_9_10 = MainframeInventory(
        family=InstrumentFamily.B1500,
        model="B1500A",
        firmware="A.01.00",
        raw_idn="Keysight Technologies,B1500A,MY00000001,A.01.00",
        raw_unt=b1500_unt,
        slots={
            9: build_slot_capability(9, SMUModuleType.B1517A),
            10: build_slot_capability(10, SMUModuleType.B1511B),
        },
        verified_via_discovery=True,
    )
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.B1500,
        inventory=inv_9_10,
        dut=ResistorDUT(slot_a=9, slot_b=10, resistance_ohm=1000.0),
    )
    emu.fmt = 11
    assert emu._encode_meas_token(9, "I", 1e-3, StatusFlag.FORCE_SATURATION).startswith("FI")
    emu.fmt = 21
    assert emu._encode_meas_token(10, "I", 1e-3, StatusFlag.FORCE_SATURATION).startswith("002JI")

    plan = ExperimentPlan(
        name="b1500_slots_9_10",
        instrument_family=InstrumentFamily.B1500,
        terminals=(
            TerminalMapping(role="Force", slot=9, measure_current=True),
            TerminalMapping(role="Return", slot=10, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=6, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=11),
    )
    backend = B1500Backend(
        "MOCK::B1500_IJ",
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    run_res = SweepEngine(backend).run(plan, tmp_path / "b1500_ij")
    assert run_res.final_state == "COMPLETED"
    assert run_res.completed_chunks == 1


def test_malformed_or_sentinel_source_tokens_fail_completion_and_bit2_is_ambiguous(tmp_path):
    from pyvar3.engine.sweep_engine import SweepEngine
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
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.dataframe import build_chunk_dataframe
    from pyvar3.storage.run_store import RunStore

    # 1. Bit-2 ambiguity vs 1-char X/F certainty (Keysight B1500 Table 1-8).
    tok_002 = decode_token("002AI+1.000000E-03", fmt=21)
    assert tok_002.status_flags == StatusFlag.OSCILLATION_OR_FORCE_SATURATION
    assert tok_002.status_flags == StatusFlag.OSCILLATING
    assert tok_002.is_valid is False
    assert tok_002.status_descriptions == ("oscillation or force saturation",)
    assert describe_status_flags(tok_002.status_flags) == ("oscillation or force saturation",)

    tok_x = decode_token("XAI+1.000000E-03", fmt=11)
    assert tok_x.is_valid is False
    assert tok_x.status_descriptions == ("oscillation",)

    tok_f = decode_token("FAI+1.000000E-03", fmt=11)
    assert tok_f.is_valid is False
    assert tok_f.status_descriptions == ("force saturation",)

    # 2. Numeric-status lowercase source token lacking W/E marker cannot complete sweep/archive.
    schema_11pt = ExpectedSweepSchema(
        fmt=21,
        fmt_mode=1,
        measured_channels=(4, 5),
        measured_types={4: "I", 5: "I"},
        source_channel=4,
        source_type="V",
        sweep_mode=SweepMode.LINEAR_SINGLE,
        steps=2,
    )
    raw_no_marker = (
        "000DI+0.000000E+00,000EI+0.000000E+00,000Dv+0.000000E+00,"
        "000DI+5.000000E-05,000EI-5.000000E-05,  EDv+0.050000E+00"
    )
    res_no_marker = parse_sweep_response(raw_no_marker, schema_11pt, expected_nub=6)
    assert res_no_marker.is_complete is False
    assert res_no_marker.points[0].is_complete is False
    assert res_no_marker.points[0].source_value is None
    assert res_no_marker.points[0].source_token is not None
    assert any("W/E boundary marker" in a for a in res_no_marker.anomalies)

    # 3. W/E source token carrying invalid-data sentinel fails completion and leaves setpoint NaN.
    raw_sentinel_src = (
        "000DI+0.000000E+00,000EI+0.000000E+00,  WDv+199.9999E+99,"
        "000DI+5.000000E-05,000EI-5.000000E-05,  EDv+0.050000E+00"
    )
    res_sentinel = parse_sweep_response(raw_sentinel_src, schema_11pt, expected_nub=6)
    assert res_sentinel.is_complete is False
    assert res_sentinel.incomplete_reason == "auto_aborted_sentinel"
    assert res_sentinel.points[0].is_complete is False
    assert res_sentinel.points[0].source_value is None
    assert res_sentinel.points[0].source_token is not None
    assert res_sentinel.points[0].source_token.is_sentinel_overflow is True
    assert res_sentinel.points[1].is_complete is True
    assert res_sentinel.points[1].source_value == pytest.approx(0.05)

    # build_chunk_dataframe must NOT fabricate inner_grid coordinate over invalid fmt_mode=1 source!
    plan = ExperimentPlan(
        name="bad_src_tok",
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
    compiled = PlanCompiler.compile(plan, default_lab_e5270b_inventory(verified_via_discovery=True))
    df_s = build_chunk_dataframe(
        0, compiled.curves[0], compiled, res_sentinel, monotonic_s=0.1, timestamp_utc="now"
    )
    assert df_s["set_Force_V"].iloc[0] == pytest.approx(0.0)
    assert math.isnan(df_s["reported_Force_V"].iloc[0])

    # 4. End-to-end 11-point E5270B runs with tampered first source token MUST NOT finish CLEAN!
    for case_name, bad_first_src in (
        ("no_marker", "000Dv+0.000000E+00"),
        ("sentinel_w", "  WDv+199.9999E+99"),
    ):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        orig_read = tr.read

        def _replace_first_source(_orig=orig_read, _rep=bad_first_src) -> str:
            return _orig().replace("  WDv+0.000000E+00", _rep, 1)

        tr.read = _replace_first_source  # type: ignore[method-assign]
        backend = E5270BBackend(f"MOCK::BAD_SRC_{case_name}", transport_factory=lambda _r, _t: tr)
        with pytest.raises(MeasurementAbortedError) as exc_info:
            SweepEngine(backend).run(plan, tmp_path / f"bad_src_{case_name}")
        rec = RunStore.recover(exc_info.value.run_dir)
        assert rec.is_clean is False
        assert rec.status["state"] == "ABORTED"


def test_ordinary_sweep_rejects_well_formed_wrong_source_grid_and_preserves_distinct_coords(
    tmp_path,
):
    import json
    import re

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
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.run_store import RunStore

    plan_21 = ExperimentPlan(
        name="ordinary_21pt_grid_check",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=21, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # 1. Tamper ONLY returned source coordinates to +0.05 V while keeping W/E, count, & meas valid.
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr = MockVisaTransport(emu)
    orig_read = tr.read

    def _constant_005_src_read() -> str:
        payload = orig_read()
        return re.sub(
            r"  ([WE])Dv[+-]\d+\.\d+E[+-]\d+",
            lambda m: f"  {m.group(1)}Dv+5.000000E-02",
            payload,
        )

    tr.read = _constant_005_src_read  # type: ignore[method-assign]
    backend = E5270BBackend("MOCK::ORDINARY_BAD_GRID", transport_factory=lambda _r, _t: tr)
    with pytest.raises(MeasurementAbortedError) as exc_info:
        SweepEngine(backend).run(plan_21, tmp_path / "wrong_grid")

    assert exc_info.value.mode == "source_grid_mismatch"
    assert exc_info.value.shutdown_report.confirmed_safe is True
    assert emu.enabled_channels == set()

    run_dir = exc_info.value.run_dir
    assert run_dir is not None
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "ABORTED"

    rec = RunStore.recover(run_dir)
    assert rec.is_clean is False
    assert len(rec.dataframe) == 21
    assert any("disagrees with expected" in e for e in rec.integrity_errors) or any(
        "incomplete" in e.lower() for e in rec.integrity_errors
    )
    # Commanded set_Force_V (0..0.5 V) and returned reported_Force_V (0.05 V) stay distinct!
    assert rec.dataframe["set_Force_V"].tolist() == pytest.approx(
        [0.5 * i / 20 for i in range(21)]
    )
    assert rec.dataframe["reported_Force_V"].tolist() == pytest.approx([0.05] * 21)

    # Deleting data.csv STILL rebuilds all 21 rows from raw with distinct commanded vs reported V.
    (run_dir / "data.csv").unlink()
    rec_raw = RunStore.recover(run_dir)
    assert rec_raw.is_clean is False
    assert len(rec_raw.dataframe) == 21
    assert rec_raw.dataframe["set_Force_V"].tolist() == pytest.approx(
        [0.5 * i / 20 for i in range(21)]
    )
    assert rec_raw.dataframe["reported_Force_V"].tolist() == pytest.approx([0.05] * 21)

    # 2. Positive control: normal DAC-resolution rounding (+12 uV vs 50 uV tol on 0-0.5 V) passes!
    emu_ok = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_ok = MockVisaTransport(emu_ok)
    orig_read_ok = tr_ok.read

    def _dac_rounded_read() -> str:
        payload = orig_read_ok()

        def _nudge(m: re.Match[str]) -> str:
            val = float(m.group(2)) + 1.2e-5
            mant, exp = f"{val:+.6E}".split("E")
            return f"  {m.group(1)}Dv{mant}E{exp[0]}{int(exp[1:]):02d}"

        return re.sub(r"  ([WE])Dv([+-]\d+\.\d+E[+-]\d+)", _nudge, payload)

    tr_ok.read = _dac_rounded_read  # type: ignore[method-assign]
    res_ok = SweepEngine(
        E5270BBackend("MOCK::ORDINARY_DAC_TOL", transport_factory=lambda _r, _t: tr_ok)
    ).run(plan_21, tmp_path / "dac_tol_ok")
    assert res_ok.final_state == "COMPLETED"
    rec_ok = RunStore.recover(res_ok.run_dir)
    assert rec_ok.is_clean is True
    assert len(rec_ok.dataframe) == 21
    assert rec_ok.dataframe["set_Force_V"].tolist() == pytest.approx(
        [0.5 * i / 20 for i in range(21)]
    )
    assert rec_ok.dataframe["reported_Force_V"].tolist() == pytest.approx(
        [0.5 * i / 20 + 1.2e-5 for i in range(21)], abs=1e-6
    )


def test_fine_fmt21_sweep_rejects_flat_source_trace_and_unverifiable_resolution(tmp_path):
    import json
    import re

    from pyvar3.engine.sweep_engine import SweepEngine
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
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.run_store import RunStore

    def _fine_plan(start_v: float, stop_v: float, *, src_rng: int = 0) -> ExperimentPlan:
        return ExperimentPlan(
            name="fine_grid_test",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(role="Force", slot=4, measure_current=True),
                TerminalMapping(role="Return", slot=5, measure_current=True),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force",
                start_v=start_v,
                stop_v=stop_v,
                steps=3,
                source_range_code=src_rng,
                current_compliance_a=0.01,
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

    plan_25uv = _fine_plan(0.100000, 0.100050)
    inv = default_lab_e5270b_inventory(verified_via_discovery=True)

    # 1. Honest 0.100000, 0.100025, 0.100050 V FMT21 sweep completes clean.
    emu_honest = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res_honest = SweepEngine(
        E5270BBackend(
            "MOCK::FINE_HONEST",
            transport_factory=lambda _r, _t: MockVisaTransport(emu_honest),
        )
    ).run(plan_25uv, tmp_path / "fine_honest")
    assert res_honest.final_state == "COMPLETED"
    rec_honest = RunStore.recover(res_honest.run_dir)
    assert rec_honest.is_clean is True

    # 2. Replacing source tokens with flat 0.100025 V MUST reject as source_grid_mismatch.
    emu_flat = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_flat = MockVisaTransport(emu_flat)
    orig_flat_read = tr_flat.read

    def _flat_0100025_read() -> str:
        payload = orig_flat_read()
        return re.sub(
            r"  ([WE])Dv[+-]\d+\.\d+E[+-]\d+",
            lambda m: f"  {m.group(1)}Dv+1.000250E-01",
            payload,
        )

    tr_flat.read = _flat_0100025_read  # type: ignore[method-assign]
    with pytest.raises(MeasurementAbortedError) as exc_flat:
        SweepEngine(
            E5270BBackend("MOCK::FINE_FLAT", transport_factory=lambda _r, _t: tr_flat)
        ).run(plan_25uv, tmp_path / "fine_flat")
    assert exc_flat.value.mode == "source_grid_mismatch"
    assert exc_flat.value.shutdown_report.confirmed_safe is True
    assert RunStore.recover(exc_flat.value.run_dir).is_clean is False
    st_flat = json.loads((exc_flat.value.run_dir / "status.json").read_text(encoding="utf-8"))
    assert st_flat["state"] == "ABORTED"

    # 3. Indistinguishable grids (5 uV steps on 25 uV DAC, or 25 uV steps on 2 V 100 uV DAC)
    #    fail pre-enable compilation and parser defense-in-depth flags them too.
    for tag, unres_plan in (
        ("5uv_step", _fine_plan(0.100000, 0.100010, src_rng=0)),
        ("2v_range", _fine_plan(0.100000, 0.100050, src_rng=11)),
    ):
        with pytest.raises(PlanValidationError, match="cannot be distinguished"):
            PlanCompiler.compile(unres_plan, inv)

        emu_unres = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr_unres = MockVisaTransport(emu_unres)
        with pytest.raises(PlanValidationError, match="cannot be distinguished"):
            SweepEngine(
                E5270BBackend(
                    f"MOCK::UNRES_{tag}",
                    transport_factory=lambda _r, _t, _tr=tr_unres: _tr,
                )
            ).run(unres_plan, tmp_path / f"unres_{tag}")
        assert not [
            c
            for op, c in tr_unres.history
            if op == "WRITE" and c.startswith(("CN", "DV", "WV", "XE"))
        ]

        unres_grid = unres_plan.inner_sweep.grid()
        direct_schema = ExpectedSweepSchema(
            fmt=21,
            fmt_mode=1,
            measured_channels=(4,),
            measured_types={4: "I"},
            source_channel=4,
            source_type="V",
            sweep_mode=SweepMode.LINEAR_SINGLE,
            steps=unres_plan.inner_sweep.steps,
            expected_source_values=unres_grid,
            source_range_code=unres_plan.inner_sweep.source_range_code,
            source_module_type=SMUModuleType.E5287A,
            source_peak_v=max(
                abs(unres_plan.inner_sweep.start_v),
                abs(unres_plan.inner_sweep.stop_v),
            ),
        )
        flat_raw = (
            "000DI+1.000000E-04,  WDv+1.000000E-01,"
            "000DI+1.000000E-04,  WDv+1.000000E-01,"
            "000DI+1.000000E-04,  EDv+1.000000E-01\r\n"
        )
        parsed_unres = parse_sweep_response(flat_raw, direct_schema)
        assert parsed_unres.is_complete is False
        assert parsed_unres.incomplete_reason == "unverifiable_source_grid_resolution"


def test_auto_source_grid_uses_full_sweep_module_range_e5281b_and_e5280b(tmp_path):
    from dataclasses import replace

    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.instruments.capabilities import (
        InstrumentFamily,
        MainframeInventory,
        SMUModuleType,
        build_slot_capability,
    )
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.run_store import RunStore

    # 1. E5281B AUTO (range=0) on 41 uV -> 0.8 V uses the full-sweep 2 V range (100 uV DAC step)
    #    just like explicit 2 V (range=11), accepting quantized 0.0 V at the 41 uV start point.
    inv_e5281 = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.00",
        raw_idn="Agilent Technologies,E5270B,0,B.01.00",
        raw_unt="E5270B,B.01.00;E5281B,0;E5281B,0;0,0;0,0;0,0;0,0;0,0;0,0",
        slots={
            1: build_slot_capability(1, SMUModuleType.E5281B, revision="0"),
            2: build_slot_capability(2, SMUModuleType.E5281B, revision="0"),
        },
        verified_via_discovery=True,
    )

    def _e5281_plan(src_rng: int) -> ExperimentPlan:
        return ExperimentPlan(
            name="e5281_41uv_to_0p8v",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(role="Force", slot=1, measure_current=True),
                TerminalMapping(role="Return", slot=2, measure_current=True),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force",
                start_v=41e-6,
                stop_v=0.8,
                steps=3,
                source_range_code=src_rng,
                current_compliance_a=0.01,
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

    raw_2v_quantized = (
        "000AI+0.000000E+00,000BI+0.000000E+00,  WAv+0.000000E+00,"
        "000AI+4.000000E-04,000BI-4.000000E-04,  WAv+4.000000E-01,"
        "000AI+8.000000E-04,000BI-8.000000E-04,  EAv+8.000000E-01"
    )
    for src_rng in (0, 11):
        plan_e5281 = _e5281_plan(src_rng)
        comp = PlanCompiler.compile(plan_e5281, inv_e5281)
        assert comp.warnings == ()
        parsed = parse_sweep_response(
            raw_2v_quantized, comp.execution_config.expected_schema, expected_nub=9
        )
        assert parsed.is_complete is True

        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            inventory=inv_e5281,
            dut=ResistorDUT(slot_a=1, slot_b=2, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        orig_read = tr.read

        def _quantized_read(_orig=orig_read) -> str:
            _orig()
            return raw_2v_quantized + "\r\n"

        tr.read = _quantized_read  # type: ignore[method-assign]
        res = SweepEngine(
            E5270BBackend(f"MOCK::E5281_R{src_rng}", transport_factory=lambda _r, _t, _tr=tr: _tr)
        ).run(plan_e5281, tmp_path / f"e5281_r{src_rng}")
        assert res.final_state == "COMPLETED"
        assert RunStore.recover(res.run_dir).is_clean is True

    # 2. E5280B HPSMU smallest range is 2 V (100 uV resolution; no 0.5 V or 5 V range).
    #    AUTO (range=0) with 25 uV steps must emit compiler warning and fail just like range=11.
    hpsmu_cap = build_slot_capability(2, SMUModuleType.E5280B, revision="0")
    assert hpsmu_cap.voltage_resolution_v(0.1) == pytest.approx(100e-6)
    assert hpsmu_cap.voltage_resolution_v(3.0) == pytest.approx(1e-3)

    inv_e5280 = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="B.01.00",
        raw_idn="Agilent Technologies,E5270B,0,B.01.00",
        raw_unt="E5270B,B.01.00;0,0;E5280B,0;E5281B,0;0,0;0,0;0,0;0,0;0,0",
        slots={
            2: hpsmu_cap,
            3: build_slot_capability(3, SMUModuleType.E5281B, revision="0"),
        },
        verified_via_discovery=True,
    )
    for src_rng in (0, 11):
        plan_e5280 = replace(
            _e5281_plan(src_rng),
            name=f"e5280_25uv_r{src_rng}",
            terminals=(
                TerminalMapping(role="Force", slot=2, measure_current=True),
                TerminalMapping(role="Return", slot=3, measure_current=True),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force",
                start_v=0.100000,
                stop_v=0.100050,
                steps=3,
                source_range_code=src_rng,
                current_compliance_a=0.01,
            ),
        )
        with pytest.raises(PlanValidationError, match="cannot be distinguished"):
            PlanCompiler.compile(plan_e5280, inv_e5280)

        emu_hp = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            inventory=inv_e5280,
            dut=ResistorDUT(slot_a=2, slot_b=3, resistance_ohm=1000.0),
        )
        with pytest.raises(PlanValidationError, match="cannot be distinguished"):
            SweepEngine(
                E5270BBackend(
                    f"MOCK::E5280_R{src_rng}",
                    transport_factory=lambda _r, _t, _e=emu_hp: MockVisaTransport(_e),
                )
            ).run(plan_e5280, tmp_path / f"e5280_r{src_rng}")


def test_pcomp_dynamic_range_and_dac_quantization_distinguish_unverifiable_vs_mismatch(
    tmp_path,
):
    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.instruments.capabilities import (
        InstrumentFamily,
        SMUModuleType,
        default_lab_e5270b_inventory,
    )
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.instruments.flex_parser import (
        pcomp_dynamic_range_active,
        source_dac_resolution_v,
    )
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.run_store import RunStore

    # Keysight WV pp. 4-147–4-148: Pcomp only switches >= 20 V when BOTH
    # Icomp > max_i(normal_range) AND Pcomp/|V_step| > max_i(normal_range).
    assert pcomp_dynamic_range_active(power_compliance_w=None) is False
    assert (
        pcomp_dynamic_range_active(
            0.1,
            source_range_code=11,
            source_module_type=SMUModuleType.E5287A,
            sweep_peak_v=0.1005,
            power_compliance_w=1.0,
            current_compliance_a=0.05,
        )
        is False
    )
    assert (
        pcomp_dynamic_range_active(
            10.0,
            source_range_code=0,
            source_module_type=SMUModuleType.E5287A,
            sweep_peak_v=100.0,
            power_compliance_w=2.0,
            current_compliance_a=0.1,
        )
        is True
    )
    assert (
        pcomp_dynamic_range_active(
            100.0,
            source_range_code=0,
            source_module_type=SMUModuleType.E5287A,
            sweep_peak_v=100.0,
            power_compliance_w=2.0,
            current_compliance_a=0.1,
        )
        is False
    )
    assert (
        pcomp_dynamic_range_active(
            10.0,
            source_range_code=0,
            source_module_type=SMUModuleType.E5287A,
            sweep_peak_v=100.0,
            power_compliance_w=2.0,
            current_compliance_a=0.015,
        )
        is False
    )

    # 100.0 -> 100.5 mV on 2 V range stays 100 uV resolution even with Pcomp=1 W, 50 mA!
    assert source_dac_resolution_v(
        0.1,
        source_range_code=11,
        source_module_type=SMUModuleType.E5287A,
        sweep_peak_v=0.1005,
        power_compliance_w=1.0,
        current_compliance_a=0.05,
    ) == pytest.approx(100e-6)
    # 0 -> 100 V sweep at 100 mA and 2 W Pcomp switches >= 20 V on lower voltage steps.
    assert source_dac_resolution_v(
        10.0,
        source_range_code=0,
        source_module_type=SMUModuleType.E5287A,
        sweep_peak_v=100.0,
        power_compliance_w=2.0,
        current_compliance_a=0.1,
    ) == pytest.approx(1e-3)
    assert source_dac_resolution_v(
        30.0,
        source_range_code=0,
        source_module_type=SMUModuleType.E5287A,
        sweep_peak_v=100.0,
        power_compliance_w=2.0,
        current_compliance_a=0.1,
    ) == pytest.approx(2e-3)
    assert source_dac_resolution_v(
        100.0,
        source_range_code=0,
        source_module_type=SMUModuleType.E5287A,
        sweep_peak_v=100.0,
        power_compliance_w=2.0,
        current_compliance_a=0.1,
    ) == pytest.approx(5e-3)

    inv = default_lab_e5270b_inventory()
    plan_2v_pcomp = ExperimentPlan(
        name="pcomp_500uv_stays_2v",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.1000,
            stop_v=0.1005,
            steps=2,
            source_range_code=11,
            current_compliance_a=0.05,
            power_compliance_w=1.0,
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.05),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.1, "Return": 0.1},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    comp_ok = PlanCompiler.compile(plan_2v_pcomp, inv)
    assert not any("cannot be distinguished" in w for w in comp_ok.warnings)
    emu_ok = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res_ok = SweepEngine(
        E5270BBackend(
            "MOCK::PCOMP_2V_OK",
            transport_factory=lambda _r, _t: MockVisaTransport(emu_ok),
        )
    ).run(plan_2v_pcomp, tmp_path / "pcomp_2v_ok")
    assert res_ok.final_state == "COMPLETED"
    rec_ok = RunStore.recover(res_ok.run_dir)
    assert rec_ok.is_clean is True
    assert rec_ok.dataframe["reported_Force_V"].tolist() == pytest.approx([0.1000, 0.1005])

    # Unverifiable 500 uV step when Pcomp dynamic >= 20 V ranging IS active (10->10.0005 V
    # inside a 0..100 V style condition: range=14, 100 mA, 2 W).
    plan_pcomp_unv = ExperimentPlan(
        name="pcomp_500uv_unverifiable_hv",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=10.0000,
            stop_v=10.0005,
            steps=2,
            source_range_code=14,
            current_compliance_a=0.1,
            power_compliance_w=2.0,
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.1),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 20.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.11, "Return": 0.11},
            max_differential_voltage={"Force-Return": 20.0},
        ),
        acquisition=AcquisitionSettings(output_format=21, auto_abort_on_compliance=False),
    )
    with pytest.raises(PlanValidationError, match="cannot be distinguished"):
        PlanCompiler.compile(plan_pcomp_unv, inv)

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    with pytest.raises(PlanValidationError, match="cannot be distinguished"):
        SweepEngine(
            E5270BBackend(
                "MOCK::PCOMP_UNVERIFIABLE",
                transport_factory=lambda _r, _t: MockVisaTransport(emu),
            )
        ).run(plan_pcomp_unv, tmp_path / "pcomp_unv")

    # Verifiable 250 mV grid with corrupted flat source readback still reports source_grid_mismatch.
    verifiable_schema = ExpectedSweepSchema(
        fmt=21,
        fmt_mode=1,
        measured_channels=(4,),
        measured_types={4: "I"},
        source_channel=4,
        source_type="V",
        sweep_mode=SweepMode.LINEAR_SINGLE,
        steps=3,
        expected_source_values=(0.0, 0.25, 0.5),
        source_range_code=11,
        source_module_type=SMUModuleType.E5287A,
    )
    parsed_flat = parse_sweep_response(
        "000DI+0.000000E+00,  WDv+0.000000E+00,"
        "000DI+0.000000E+00,  WDv+0.000000E+00,"
        "000DI+0.000000E+00,  EDv+0.000000E+00\r\n",
        verifiable_schema,
    )
    assert parsed_flat.is_complete is False
    assert parsed_flat.incomplete_reason == "source_grid_mismatch"


def test_one_point_auto_range_peak_and_timestamp_status_validation(tmp_path):
    """Findings 5b & 5c: 1-pt AUTO uses max(|start_v|,|stop_v|) and timestamps validate status."""
    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.dataframe import build_chunk_dataframe_from_spec
    from pyvar3.storage.run_store import RunStore

    inv = default_lab_e5270b_inventory()
    plan_1pt = ExperimentPlan(
        name="one_point_auto_range_basis",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.102,
            stop_v=50.0,
            steps=1,
            source_range_code=0,
            current_compliance_a=0.01,
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            allow_high_voltage_above_42v=True,
            max_abs_voltage_by_role={"Force": 55.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
            max_differential_voltage={"Force-Return": 55.0},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    compiled_1pt = PlanCompiler.compile(plan_1pt, inv)
    assert compiled_1pt.execution_config.expected_schema.source_peak_v == pytest.approx(50.0)

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res_1pt = SweepEngine(
        E5270BBackend("MOCK::ONEPT_AUTO", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(plan_1pt, tmp_path / "onept_auto_run")
    assert res_1pt.final_state == "COMPLETED"
    rec_1pt = RunStore.recover(res_1pt.run_dir)
    assert rec_1pt.is_clean is True
    assert float(rec_1pt.dataframe.iloc[0]["reported_Force_V"]) == pytest.approx(0.1)

    # Finding 5c: Timestamp token with invalid status or sentinel fails validation and becomes NaN.
    ts_schema = ExpectedSweepSchema(
        fmt=21,
        fmt_mode=1,
        measured_channels=(4,),
        measured_types={4: "I"},
        source_channel=4,
        source_type="V",
        sweep_mode=SweepMode.LINEAR_SINGLE,
        steps=1,
        timestamps_enabled=True,
        expected_source_values=(0.0,),
        source_range_code=11,
        source_module_type=SMUModuleType.E5287A,
    )
    bad_ts_raw = "064DT+1.000000E-03,000DI+0.000000E+00,  EDv+0.000000E+00\r\n"
    parsed_bad_ts = parse_sweep_response(bad_ts_raw, ts_schema)
    assert parsed_bad_ts.is_complete is False
    assert parsed_bad_ts.incomplete_reason == "protocol_anomaly"
    assert any("invalid timestamp status/value" in a for a in parsed_bad_ts.anomalies)
    assert parsed_bad_ts.points[0].is_complete is False
    df_bad_ts = build_chunk_dataframe_from_spec(
        chunk_id=0,
        inner_role="Force",
        inner_grid=(0.0,),
        meas_terms=[TerminalMapping(role="Force", slot=4, measure_current=True)],
        timestamps_enabled=True,
        outer_coords={},
        constant_biases={},
        parsed=parsed_bad_ts,
        monotonic_s=0.1,
        timestamp_utc="2026-01-01T00:00:00+00:00",
    )
    assert math.isnan(float(df_bad_ts.iloc[0]["meas_Force_t_s"]))

    sent_ts_raw = "001DT+1.999990E+99,000DI+0.000000E+00,  EDv+0.000000E+00\r\n"
    parsed_sent_ts = parse_sweep_response(sent_ts_raw, ts_schema)
    assert parsed_sent_ts.is_complete is False
    assert parsed_sent_ts.incomplete_reason == "auto_aborted_sentinel"


def test_review_6371276878_readback_framing_and_count_evidence(tmp_path):
    """Verify normal readback requires NUB? count, terminator, and empty remaining STB (R2-4)."""
    from dataclasses import replace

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
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator, ResistorDUT
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.run_store import RunStore

    # 1. Parser rejects FMT 5/15/25 missing trailing comma or trailing CRLF while keeping bytes.
    no_comma_25 = "000AI+1.000000E-06,000DI+2.000000E-11,  EDv+0.500000E+00"
    res_nc = parse_sweep_response(
        no_comma_25, _schema(fmt=25, steps=1), expected_nub=3, raw_bytes=no_comma_25.encode("ascii")
    )
    assert res_nc.is_complete is False
    assert res_nc.incomplete_reason == "protocol_anomaly"
    assert any("missing trailing comma terminator" in a for a in res_nc.anomalies)
    assert res_nc.raw_bytes == no_comma_25.encode("ascii")
    assert len(res_nc.points) == 1

    crlf_25 = no_comma_25 + ",\r\n"
    res_crlf = parse_sweep_response(
        crlf_25, _schema(fmt=25, steps=1), expected_nub=3, raw_bytes=crlf_25.encode("ascii")
    )
    assert res_crlf.is_complete is False
    assert res_crlf.incomplete_reason == "protocol_anomaly"

    base_plan = ExperimentPlan(
        name="r2_4_readback_framing",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=2, current_compliance_a=0.01
        ),
        constant_biases=(
            ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # 2. Blank NUB? on FMT 21 preserves raw_bytes & refuses COMPLETED (missing_nub_count).
    emu_blank = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_blank = MockVisaTransport(emu_blank)
    orig_q_blank = tr_blank.query
    tr_blank.query = (
        lambda cmd: "\r\n" if cmd.strip().upper() == "NUB?" else orig_q_blank(cmd)
    )  # type: ignore[method-assign]
    with pytest.raises(MeasurementAbortedError) as exc_blank:
        SweepEngine(
            E5270BBackend("MOCK::BLANK_NUB", transport_factory=lambda _r, _t: tr_blank)
        ).run(base_plan, tmp_path / "blank_nub")
    assert exc_blank.value.completed_chunks == 0
    rec_blank = RunStore.recover(exc_blank.value.run_dir)
    assert rec_blank.status["state"] == "ABORTED"
    assert rec_blank.committed_chunks[0]["incomplete_reason"] == "missing_nub_count"
    raw_blank = (exc_blank.value.run_dir / rec_blank.committed_chunks[0]["raw_file"]).read_bytes()
    assert b"DI+" in raw_blank

    # 3. Unread trailing bytes remaining in buffer (STB & 1 set) on both FMT 21 and FMT 25
    # mark incomplete, preserve captured bytes, and send BC to clear residual buffer.
    for fmt_val, tag in ((21, "fmt21_stb1"), (25, "fmt25_stb1")):
        emu_stb = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr_stb = MockVisaTransport(emu_stb)
        orig_stb = tr_stb.read_stb
        state_stb = {"seen_read": False}
        orig_rr = tr_stb.read_raw
        orig_rb = tr_stb.read_bytes

        def _rr_mark():
            state_stb["seen_read"] = True
            return orig_rr()

        def _rb_mark(count: int, *, break_on_termchar: bool = False):
            state_stb["seen_read"] = True
            return orig_rb(count, break_on_termchar=break_on_termchar)

        def _stb_stuck() -> int:
            val = orig_stb()
            if state_stb["seen_read"]:
                state_stb["seen_read"] = False
                return val | 1
            return val

        tr_stb.read_raw = _rr_mark  # type: ignore[method-assign]
        tr_stb.read_bytes = _rb_mark  # type: ignore[method-assign]
        tr_stb.read_stb = _stb_stuck  # type: ignore[method-assign]
        plan_stb = replace(base_plan, acquisition=AcquisitionSettings(output_format=fmt_val))
        with pytest.raises(MeasurementAbortedError) as exc_stb:
            SweepEngine(
                E5270BBackend(f"MOCK::{tag}", transport_factory=lambda _r, _t, _t2=tr_stb: _t2)
            ).run(plan_stb, tmp_path / tag)
        assert exc_stb.value.completed_chunks == 0
        assert any(op == "WRITE" and cmd == "BC" for op, cmd in tr_stb.history)
        rec_stb = RunStore.recover(exc_stb.value.run_dir)
        assert rec_stb.status["state"] == "ABORTED"
        assert any(
            "Unread data remained" in a or "unread data remained" in a
            for a in rec_stb.committed_chunks[0]["anomalies"]
        )
        saved_bytes = (
            exc_stb.value.run_dir / rec_stb.committed_chunks[0]["raw_file"]
        ).read_bytes()
        assert len(saved_bytes) > 0


def test_review_6371868258_bare_cr_terminator_rejected(tmp_path):
    """Verify Finding 10a: line-terminated FMT readback rejects bare CR without LF."""
    from dataclasses import replace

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
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.run_store import RunStore

    plan = ExperimentPlan(
        name="bare_cr",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=0.01
        ),
        constant_biases=(
            ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
            max_abs_current_by_role={"Force": 0.05, "Return": 0.05},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr = MockVisaTransport(emu)
    orig_rr = tr.read_raw

    def _bare_cr_rr() -> bytes:
        raw = orig_rr()
        return raw.rstrip(b"\r\n") + b"\r"

    tr.read_raw = _bare_cr_rr  # type: ignore[method-assign]
    with pytest.raises(MeasurementAbortedError) as exc_cr:
        SweepEngine(
            E5270BBackend("MOCK::BARE_CR", transport_factory=lambda _r, _t: tr)
        ).run(replace(plan), tmp_path / "run_bare_cr")
    assert exc_cr.value.run_dir is not None
    rec = RunStore.recover(exc_cr.value.run_dir)
    assert rec.status["state"] == "ABORTED"
    assert any("missing LF line terminator" in a for a in rec.committed_chunks[0]["anomalies"])
