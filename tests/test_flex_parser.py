"""Tests for strict schema-driven FLEX response parser (Issue #4)."""

import math

import pytest

from pyvar3.instruments.capabilities import SweepMode
from pyvar3.instruments.flex_parser import (
    ExpectedSweepSchema,
    StatusFlag,
    StepBoundary,
    decode_token,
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
