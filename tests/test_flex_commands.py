"""Manual-audited FLEX command encoding tests against E5260-90010 (Ed. 4)."""

import math

import pytest

from pyvar3.instruments import flex_commands as fc
from pyvar3.instruments.capabilities import ADCType, InstrumentFamily, SweepMode


def test_fl_uses_comma_separated_syntax_not_space():
    # E5260-90010 p. 4-58: FL mode[,chnum[,chnum...]]
    assert fc.cmd_filter(True, [1, 2, 3]) == "FL 1,1,2,3"
    assert fc.cmd_filter(False, [4]) == "FL 0,4"
    assert fc.cmd_filter(False) == "FL 0"


def test_cm_auto_calibration_off():
    # E5260-90010 p. 1-42 / 4-44
    assert fc.cmd_auto_calibration(False) == "CM 0"
    assert fc.cmd_auto_calibration(True) == "CM 1"


def test_fmt_validation():
    assert fc.cmd_output_format(21, 1) == "FMT 21,1"
    assert fc.cmd_output_format(11, 1) == "FMT 11,1"
    with pytest.raises(ValueError):
        fc.cmd_output_format(99, 1)
    with pytest.raises(ValueError):
        fc.cmd_output_format(21, 9)


def test_wt_preserves_explicit_zero_intermediate_delays():
    assert fc.cmd_sweep_timing(0.0, 0.0) == "WT 0.0,0.0"
    assert fc.cmd_sweep_timing(0.0, 0.5, sdelay=0.0, tdelay=0.2) == "WT 0.0,0.5,0.0,0.2"
    assert fc.cmd_sweep_timing(0.0, 0.0, mdelay=0.05) == "WT 0.0,0.0,0.0,0.0,0.05"


def test_wt_enforces_e5260_90010_upper_bounds_and_tdelay_invariant():
    assert (
        fc.cmd_sweep_timing(655.35, 65.535, sdelay=1.0, tdelay=65.535, mdelay=65.535)
        == "WT 655.35,65.535,1.0,65.535,65.535"
    )
    with pytest.raises(ValueError, match="WT hold"):
        fc.cmd_sweep_timing(655.36, 0.0)
    with pytest.raises(ValueError, match="WT delay"):
        fc.cmd_sweep_timing(0.0, 65.536)
    with pytest.raises(ValueError, match="WT sdelay"):
        fc.cmd_sweep_timing(0.0, 0.0, sdelay=1.01)
    with pytest.raises(ValueError, match="WT tdelay"):
        fc.cmd_sweep_timing(0.0, 0.2, tdelay=0.3)
    with pytest.raises(ValueError, match="WT mdelay"):
        fc.cmd_sweep_timing(0.0, 0.0, mdelay=65.536)


def test_wv_and_dv_guard_finiteness_negative_ranges_and_positional_args():
    assert fc.cmd_voltage_sweep(4, SweepMode.LINEAR_SINGLE, 11, 0.0, 1.8, 37, 0.01) == (
        "WV 4,1,11,0.0,1.8,37,0.01"
    )
    assert fc.cmd_force_voltage(1, 0, 1.2, icomp=0.01, i_range=11) == "DV 1,0,1.2,0.01,0,11"

    with pytest.raises(ValueError, match="finite"):
        fc.cmd_voltage_sweep(1, 1, 0, math.nan, 1.0, 11, 0.01)
    with pytest.raises(ValueError, match="finite"):
        fc.cmd_force_voltage(1, 0, math.inf, icomp=0.01)
    with pytest.raises(ValueError, match="non-negative"):
        fc.cmd_voltage_sweep(1, 1, -11, 0.0, 1.0, 11, 0.01)
    with pytest.raises(ValueError, match="pcomp requires icomp"):
        fc.cmd_voltage_sweep(1, 1, 0, 0.0, 1.0, 11, icomp=None, pcomp=0.5)
    with pytest.raises(ValueError, match="identical polarity"):
        fc.cmd_voltage_sweep(1, SweepMode.LOG_SINGLE, 0, -0.1, 1.0, 11, 0.01)


def test_ait_bounds_per_table_4_8():
    assert fc.cmd_adc_integration(ADCType.HSADC, 2, 1) == "AIT 0,2,1"
    assert fc.cmd_adc_integration(ADCType.HRADC, 0, 6) == "AIT 1,0,6"
    assert fc.cmd_adc_integration(ADCType.HRADC, 1, 127) == "AIT 1,1,127"
    assert fc.cmd_adc_integration(ADCType.HRADC, 2, 100) == "AIT 1,2,100"
    with pytest.raises(ValueError):
        fc.cmd_adc_integration(ADCType.HSADC, 2, 101)
    with pytest.raises(ValueError):
        fc.cmd_adc_integration(ADCType.HRADC, 0, 128)
    with pytest.raises(ValueError):
        fc.cmd_adc_integration(ADCType.HRADC, 1, 128)
    with pytest.raises(ValueError):
        fc.cmd_adc_integration(ADCType.HRADC, 2, 101)


def test_wv_step_limits_and_wat_types_by_family():
    # E5270B WV caps staircase sweep at 1,001 steps (E5260-90010 p. 4-148).
    assert fc.cmd_voltage_sweep(
        4, SweepMode.LINEAR_SINGLE, 0, 0.0, 1.0, 1001, 0.01, family=InstrumentFamily.E5270B
    ).endswith(",1001,0.01")
    with pytest.raises(ValueError, match="1..1001 for E5270B"):
        fc.cmd_voltage_sweep(
            4, SweepMode.LINEAR_SINGLE, 0, 0.0, 1.0, 1002, 0.01, family=InstrumentFamily.E5270B
        )
    assert fc.cmd_voltage_sweep(
        1, SweepMode.LINEAR_SINGLE, 0, 0.0, 1.0, 1002, 0.01, family=InstrumentFamily.B1500
    ).endswith(",1002,0.01")

    # E5270B WAT allows only types 1 and 2 (p. 4-130); type 3 is B1500-only.
    assert fc.cmd_wait_time(1, 1.0, 0.0, family=InstrumentFamily.E5270B) == "WAT 1,1.0,0.0"
    assert fc.cmd_wait_time(2, 0.5, 0.01, family=InstrumentFamily.E5270B) == "WAT 2,0.5,0.01"
    with pytest.raises(ValueError, match="E5270B"):
        fc.cmd_wait_time(3, 1.0, 0.0, family=InstrumentFamily.E5270B)
    assert fc.cmd_wait_time(3, 1.0, 0.0, family=InstrumentFamily.B1500) == "WAT 3,1.0,0.0"


def test_shutdown_and_query_commands():
    assert fc.cmd_zero_outputs() == "IN"
    assert fc.cmd_disable_channels() == "CL"
    assert fc.cmd_query_lop() == "LOP?"
    assert fc.cmd_query_wz(2.0) == "WZ? 2.00"
    assert fc.cmd_unt(1) == "UNT? 1"
