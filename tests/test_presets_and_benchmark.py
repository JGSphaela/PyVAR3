"""Tests for EasyEXPERT presets, mixed-ADC compilation, DV elision & benchmark (#2, #8)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from pyvar3.benchmark.runner import run_speed_benchmark
from pyvar3.cli import main as cli_main
from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import MeasurementAbortedError, PlanValidationError, SafetyViolationError
from pyvar3.experiment.compiler import PlanCompiler
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.experiment.presets import AcquisitionPreset
from pyvar3.instruments.capabilities import (
    ADCType,
    InstrumentFamily,
    default_lab_e5270b_inventory,
)
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.sim.dut_models import MosfetDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport
from pyvar3.storage.run_store import RunStore


def _base_mosfet_plan(
    *,
    acquisition: AcquisitionSettings,
    gate_adc: ADCType | None = None,
    drain_adc: ADCType | None = None,
    drain_i_rng: int = -18,
    gate_i_rng: int = 0,
    outer_drain: tuple[float, ...] = (0.05, 1.0),
) -> ExperimentPlan:
    return ExperimentPlan(
        name="preset_test_nmos",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(
                role="Gate",
                slot=4,
                measure_current=True,
                current_range_code=gate_i_rng,
                adc_type=gate_adc,
            ),
            TerminalMapping(
                role="Drain",
                slot=1,
                measure_current=True,
                current_range_code=drain_i_rng,
                adc_type=drain_adc,
            ),
            TerminalMapping(role="Source", slot=2, measure_current=False),
            TerminalMapping(role="Bulk", slot=3, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Gate",
            start_v=0.0,
            stop_v=1.2,
            steps=5,
            source_range_code=11,
            current_compliance_a=0.01,
        ),
        outer_axes=(
            OuterVoltageAxis(
                role="Drain",
                values_v=outer_drain,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
        ),
        constant_biases=(
            ConstantBias(
                role="Source",
                voltage_v=0.0,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
            ConstantBias(
                role="Bulk",
                voltage_v=0.0,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Gate": 2.0, "Drain": 2.0, "Source": 0.5, "Bulk": 1.0},
            max_abs_current_by_role={"Gate": 0.011, "Drain": 0.011, "Source": 0.011, "Bulk": 0.011},
            max_differential_voltage={"Gate-Source": 2.0, "Drain-Source": 2.0, "Gate-Drain": 2.0},
        ),
        acquisition=acquisition,
    )


def test_presets_compile_expected_adc_ait_az_and_preserve_wat() -> None:
    inv = default_lab_e5270b_inventory()

    fast = PlanCompiler.compile(
        _base_mosfet_plan(
            acquisition=AcquisitionSettings(preset="fast", output_format=21),
            gate_i_rng=-14,
            drain_i_rng=-18,
        ),
        inv,
    )
    assert fast.acquisition_profile is not None
    assert fast.acquisition_profile.preset == AcquisitionPreset.FAST
    assert fast.simultaneous_measurement_eligible is True
    assert "AAD 4,0" in fast.preview_commands
    assert "AAD 1,0" in fast.preview_commands
    assert "AIT 0,0,1" in fast.preview_commands
    assert "AZ 0" in fast.preview_commands
    assert "WAT 1,1.0,0.0" in fast.preview_commands
    assert "WAT 2,1.0,0.0" in fast.preview_commands

    balanced = PlanCompiler.compile(
        _base_mosfet_plan(
            acquisition=AcquisitionSettings(preset="balanced", output_format=21),
            gate_i_rng=-14,
            drain_i_rng=-18,
        ),
        inv,
    )
    assert balanced.simultaneous_measurement_eligible is True
    assert "AIT 0,2,1" in balanced.preview_commands
    assert "AZ 0" in balanced.preview_commands

    precision = PlanCompiler.compile(
        _base_mosfet_plan(
            acquisition=AcquisitionSettings(preset="precision", output_format=21),
            gate_i_rng=0,
            drain_i_rng=-18,
        ),
        inv,
    )
    assert precision.simultaneous_measurement_eligible is False
    assert "AAD 4,1" in precision.preview_commands
    assert "AAD 1,1" in precision.preview_commands
    assert "AIT 1,0,6" in precision.preview_commands
    assert "AZ 1" in precision.preview_commands
    assert "WAT 1,1.0,0.0" in precision.preview_commands


def test_mixed_adc_independent_ait_and_runstore_recovery(tmp_path: Path) -> None:
    plan = _base_mosfet_plan(
        acquisition=AcquisitionSettings(
            preset="fast",
            hsadc_mode=0,
            hsadc_n=1,
            hradc_mode=2,
            hradc_n=2,
            output_format=21,
        ),
        gate_adc=ADCType.HRADC,  # override preset HSADC
        drain_adc=None,  # inherits HSADC from fast preset
        gate_i_rng=0,
        drain_i_rng=-18,
    )
    inv = default_lab_e5270b_inventory()
    compiled = PlanCompiler.compile(plan, inv)
    assert "AAD 4,1" in compiled.preview_commands
    assert "AAD 1,0" in compiled.preview_commands
    assert "AIT 0,0,1" in compiled.preview_commands
    assert "AIT 1,2,2" in compiled.preview_commands
    assert compiled.simultaneous_measurement_eligible is False

    meta = compiled.to_dict()
    by_role = {ch["role"]: ch for ch in meta["channels"]}
    assert by_role["Gate"]["adc_type"] == "HRADC"
    assert by_role["Gate"]["adc_source"] == "override"
    assert by_role["Gate"]["adc_integration_mode"] == 2
    assert by_role["Gate"]["adc_integration_n"] == 2
    assert by_role["Drain"]["adc_type"] == "HSADC"
    assert by_role["Drain"]["adc_source"] == "preset"
    assert by_role["Drain"]["adc_integration_mode"] == 0
    assert by_role["Drain"]["adc_integration_n"] == 1

    # Round-trip JSON + RunStore recovery cross-validation.
    plan_rt = ExperimentPlan.from_dict(plan.to_dict())
    res = SweepEngine(E5270BBackend("sim://e5270b")).run(plan_rt, tmp_path / "runs")
    assert res.final_state == "COMPLETED"
    rec = RunStore.recover(res.run_dir)
    assert rec.is_clean is True
    assert rec.manifest_valid is True
    assert rec.status_valid is True
    assert rec.status["timing_summary"]["dv_commands_elided"] == 2  # Source + Bulk on curve 1


def test_preset_json_omitting_adc_fields_and_invalid_preset_rejected() -> None:
    d = _base_mosfet_plan(acquisition=AcquisitionSettings(output_format=21)).to_dict()
    d["acquisition"] = {"preset": "precision", "output_format": 21}
    d["terminals"][0]["adc_type"] = None
    d["terminals"][1]["adc_type"] = None
    p = ExperimentPlan.from_dict(d)
    assert p.acquisition.auto_zero is True
    assert p.acquisition.hradc_mode == 0
    assert p.acquisition.hradc_n == 6

    d_bad = dict(d)
    d_bad["acquisition"] = {"preset": "turbo_unsafe"}
    with pytest.raises(PlanValidationError, match="preset"):
        ExperimentPlan.from_dict(d_bad)

    # Explicit null auto_zero under a preset is still rejected strictly.
    d_null_az = dict(d)
    d_null_az["acquisition"] = {"preset": "precision", "auto_zero": None}
    with pytest.raises(PlanValidationError, match="auto_zero"):
        ExperimentPlan.from_dict(d_null_az)


def test_dv_elision_in_sweep_engine_and_disabled_by_default_on_direct_calls(
    tmp_path: Path,
) -> None:
    plan = _base_mosfet_plan(
        acquisition=AcquisitionSettings(preset="fast", output_format=21),
        outer_drain=(0.1, 0.5, 1.0),
    )
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=MosfetDUT(gate_slot=4, drain_slot=1, source_slot=2, bulk_slot=3),
    )
    tr = MockVisaTransport(emu)
    backend = E5270BBackend("sim://e5270b-elide", transport_factory=lambda _r, _t: tr)
    res = SweepEngine(backend).run(plan, tmp_path / "elide")
    assert res.timing_summary is not None
    # 3 curves: curve 0 writes Drain+Source+Bulk (3 DV); curves 1 & 2 elide Source+Bulk (4 elided).
    assert res.timing_summary.dv_commands_elided == 4
    dv_cmds = [cmd for op, cmd in tr.history if op == "WRITE" and cmd.startswith("DV ")]
    source_dvs = [c for c in dv_cmds if c.startswith("DV 2,")]
    bulk_dvs = [c for c in dv_cmds if c.startswith("DV 3,")]
    # Initial 0 V compliance in configure_sweep + curve 0 only (2 each, NOT 4!).
    assert len(source_dvs) == 2
    assert len(bulk_dvs) == 2

    # Timing buckets are populated and non-negative.
    ts = res.timing_summary
    assert ts.config_s >= 0.0
    assert ts.outer_bias_s >= 0.0
    assert ts.acquisition_s >= 0.0
    assert ts.readback_parse_s >= 0.0
    assert ts.persistence_s >= 0.0
    assert ts.shutdown_s >= 0.0
    assert ts.total_wall_s > 0.0

    # Direct set_constant_biases() default skip_unchanged=False MUST still emit DV.
    emu2 = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    tr2 = MockVisaTransport(emu2)
    b2 = E5270BBackend("sim://e5270b-direct", transport_factory=lambda _r, _t: tr2)
    compiled = PlanCompiler.compile(plan, default_lab_e5270b_inventory())
    with b2:
        b2.initialize_session(fmt=21, fmt_mode=1)
        b2.configure_sweep(compiled.execution_config)
        before = sum(1 for op, cmd in tr2.history if op == "WRITE" and cmd.startswith("DV "))
        b2.set_constant_biases(compiled.curves[0].bias_commands)
        mid = sum(1 for op, cmd in tr2.history if op == "WRITE" and cmd.startswith("DV "))
        b2.set_constant_biases(compiled.curves[0].bias_commands)
        after = sum(1 for op, cmd in tr2.history if op == "WRITE" and cmd.startswith("DV "))
        b2.verified_safe_shutdown("test")
    assert mid > before
    assert after > mid


def test_benchmark_runner_and_cli_gates(tmp_path: Path) -> None:
    with pytest.raises(SafetyViolationError, match="confirm-sacrificial-load"):
        run_speed_benchmark(
            "GPIB0::17::INSTR",
            family=InstrumentFamily.E5270B,
            out_dir=tmp_path / "blocked",
            presets=("fast",),
            workloads=("resistor_1k",),
            repeats=1,
        )

    out_e5270b = tmp_path / "bench_e5270b"
    rep = run_speed_benchmark(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        out_dir=out_e5270b,
        presets=("fast", "balanced", "precision", "legacy_v1"),
        workloads=("resistor_1k", "mosfet_double_sweep", "mosfet_family_var2_host"),
        repeats=2,
        timing_scale=0.002,
    )
    assert rep["environment"]["is_simulated"] is True
    assert rep["environment"]["hardware_parity_verified"] is False
    assert Path(rep["json_path"]).is_file()
    assert Path(rep["csv_path"]).is_file()
    assert len(rep["results"]) == 12

    loaded = json.loads(Path(rep["json_path"]).read_text(encoding="utf-8"))
    by_key = {(r["workload"], r["profile"]): r for r in loaded["results"]}
    assert by_key[("resistor_1k", "fast")]["simultaneous_eligible"] is True
    assert by_key[("resistor_1k", "legacy_v1")]["simultaneous_eligible"] is False
    assert by_key[("mosfet_family_var2_host", "fast")]["dv_commands_elided"] > 0
    assert by_key[("mosfet_double_sweep", "fast")]["max_hysteresis_delta_a"] is not None

    # CLI smoke for benchmark on B1500 simulator + validate fast preset example.
    repo_root = Path(__file__).resolve().parents[1]
    assert (
        cli_main(
            [
                "validate",
                str(repo_root / "examples" / "plans" / "e5270b_nmos_idvg_fast_preset.json"),
                "--backend",
                "sim-e5270b",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "benchmark",
                "--resource",
                "sim://b1500",
                "--backend",
                "b1500",
                "--out-dir",
                str(tmp_path / "bench_b1500"),
                "--repeats",
                "1",
            ]
        )
        == 0
    )
    assert (tmp_path / "bench_b1500" / "benchmark_report.json").is_file()


def test_partial_preset_override_round_trip_and_runstore(tmp_path: Path) -> None:
    cases = [
        (AcquisitionSettings(preset="balanced", adc_n=4, output_format=21), 2, 4, 2, 4),
        (AcquisitionSettings(preset="precision", adc_mode=2, output_format=21), 2, 1, 2, 6),
        (
            AcquisitionSettings(preset="balanced", adc_n=4, hradc_mode=1, output_format=21),
            2,
            4,
            1,
            4,
        ),
    ]
    inv = default_lab_e5270b_inventory()
    for idx, (acq, exp_hs_m, exp_hs_n, exp_hr_m, exp_hr_n) in enumerate(cases):
        plan = _base_mosfet_plan(
            acquisition=acq,
            gate_adc=ADCType.HRADC,
            drain_adc=ADCType.HSADC,
            gate_i_rng=0,
            drain_i_rng=-18,
            outer_drain=(0.5,),
        )
        c1 = PlanCompiler.compile(plan, inv)
        raw = json.loads(json.dumps(plan.to_dict()))
        reloaded = ExperimentPlan.from_dict(raw)
        c2 = PlanCompiler.compile(reloaded, inv)

        assert c1.execution_config.hsadc_mode == c2.execution_config.hsadc_mode == exp_hs_m
        assert c1.execution_config.hsadc_n == c2.execution_config.hsadc_n == exp_hs_n
        assert c1.execution_config.hradc_mode == c2.execution_config.hradc_mode == exp_hr_m
        assert c1.execution_config.hradc_n == c2.execution_config.hradc_n == exp_hr_n

        res = SweepEngine(E5270BBackend("sim://e5270b")).run(
            reloaded, tmp_path / f"partial_rt_{idx}"
        )
        rec = RunStore.recover(res.run_dir)
        assert rec.is_clean is True
        assert rec.manifest_valid is True


def test_benchmark_live_fixture_gate_retention_masking_and_timing(
    tmp_path: Path, monkeypatch
) -> None:
    # Live hardware rejects missing fixture, mismatched confirmation, and cross-fixture workloads.
    with pytest.raises(SafetyViolationError, match="--fixture"):
        run_speed_benchmark(
            "GPIB0::17::INSTR",
            family=InstrumentFamily.E5270B,
            out_dir=tmp_path / "live_no_fix",
            confirm_sacrificial_load=True,
            repeats=1,
        )
    with pytest.raises(SafetyViolationError, match="--confirm-fixture"):
        run_speed_benchmark(
            "GPIB0::17::INSTR",
            family=InstrumentFamily.E5270B,
            out_dir=tmp_path / "live_bad_confirm",
            fixture="resistor_1k",
            confirm_fixture="mosfet",
            confirm_sacrificial_load=True,
            repeats=1,
        )
    with pytest.raises(SafetyViolationError, match="conflicts with confirmed live fixture"):
        run_speed_benchmark(
            "GPIB0::17::INSTR",
            family=InstrumentFamily.E5270B,
            out_dir=tmp_path / "live_cross",
            fixture="resistor_1k",
            confirm_fixture="resistor_1k",
            workloads=("resistor_1k", "open_input_leakage"),
            confirm_sacrificial_load=True,
            repeats=1,
        )
    assert (
        cli_main(
            [
                "benchmark",
                "--resource",
                "GPIB0::17::INSTR",
                "--backend",
                "e5270b",
                "--confirm-sacrificial-load",
                "--out-dir",
                str(tmp_path / "cli_live_no_fix"),
            ]
        )
        == 2
    )

    # Raw repeat RunStores persist even when a later repeat fails!
    calls = {"n": 0}
    orig_run = SweepEngine.run

    def _fail_second(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("repeat 2 failed")
        return orig_run(self, *args, **kwargs)

    monkeypatch.setattr(SweepEngine, "run", _fail_second)
    fail_out = tmp_path / "bench_partial_fail"
    with pytest.raises(RuntimeError, match="repeat 2 failed"):
        run_speed_benchmark(
            "sim://e5270b",
            family=InstrumentFamily.E5270B,
            out_dir=fail_out,
            presets=("fast",),
            workloads=("resistor_1k",),
            repeats=2,
            timing_scale=0.002,
        )
    monkeypatch.setattr(SweepEngine, "run", orig_run)
    preserved = list((fail_out / "raw_runs" / "resistor_1k_fast_rep00").iterdir())
    assert len(preserved) == 1

    # Mask invalid and compliance-limited readings out of noise stats & expose distinct rates.
    orig_recover = RunStore.recover

    def _mask_recover(run_dir):
        rec = orig_recover(run_dir)
        df = rec.dataframe.copy()
        # Mark half of readings compliance-hit and one invalid; remaining stay usable.
        if "comp_Force_I" in df.columns and len(df) >= 4:
            df.loc[df.index[0], "valid_Force_I"] = False
            df.loc[df.index[1:3], "comp_Force_I"] = True
        from dataclasses import replace as dc_replace

        return dc_replace(rec, dataframe=df)

    monkeypatch.setattr(RunStore, "recover", staticmethod(_mask_recover))
    ok_out = tmp_path / "bench_masked"
    rep = run_speed_benchmark(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        out_dir=ok_out,
        presets=("fast",),
        fixture="resistor_1k",
        repeats=2,
        timing_scale=0.005,
    )
    monkeypatch.setattr(RunStore, "recover", orig_recover)
    row = rep["results"][0]
    assert row["invalid_points_total"] == 2
    assert row["compliance_limited_points_total"] == 4
    assert row["usable_points_mean"] == row["total_points"] - 3
    assert len(row["raw_run_dirs"]) == 2
    assert len(row["repeats"]) == 2
    assert all((ok_out / rel).is_dir() for rel in row["raw_run_dirs"])
    assert row["acquisition_points_per_s"] is not None
    assert row["sweep_active_points_per_s"] is not None
    assert row["end_to_end_points_per_s"] == pytest.approx(row["points_per_s"])
    assert row["end_to_end_wall_s"] >= row["engine_wall_s"]
    assert row["acquisition_points_per_s"] >= row["end_to_end_points_per_s"]


def test_acquisition_replace_strict_bool_hysteresis_and_abort_timing(
    tmp_path: Path, monkeypatch
) -> None:
    from dataclasses import replace as dc_replace

    from pyvar3.exceptions import MeasurementAbortedError
    from pyvar3.instruments.safety import CancellationToken

    # 1. dataclasses.replace() preserves implicit preset fields instead of flipping mode 2 -> 0.
    inv = default_lab_e5270b_inventory()
    base_acq = AcquisitionSettings(preset="balanced", adc_n=4, output_format=21)
    held_acq = dc_replace(base_acq, hold_s=0.1)
    c_held = PlanCompiler.compile(
        _base_mosfet_plan(
            acquisition=held_acq,
            gate_i_rng=-14,
            drain_i_rng=-18,
            outer_drain=(0.5,),
        ),
        inv,
    )
    assert c_held.execution_config.hsadc_mode == 2
    assert c_held.execution_config.hsadc_n == 4

    explicit_zero = dc_replace(base_acq, adc_mode=0)
    c_zero = PlanCompiler.compile(
        _base_mosfet_plan(
            acquisition=explicit_zero,
            gate_i_rng=-14,
            drain_i_rng=-18,
            outer_drain=(0.5,),
        ),
        inv,
    )
    assert c_zero.execution_config.hsadc_mode == 0
    assert c_zero.execution_config.hsadc_n == 4

    preset_then_n = dc_replace(AcquisitionSettings(preset="balanced", output_format=21), adc_n=4)
    c_pn = PlanCompiler.compile(
        _base_mosfet_plan(
            acquisition=preset_then_n,
            gate_i_rng=-14,
            drain_i_rng=-18,
            outer_drain=(0.5,),
        ),
        inv,
    )
    assert c_pn.execution_config.hsadc_mode == 2
    assert c_pn.execution_config.hsadc_n == 4

    # 1b. Equality and hash distinguish implicit preset mode/N from explicit legacy overrides.
    explicit_zero_ctor = AcquisitionSettings(
        preset="balanced", adc_n=4, adc_mode=0, output_format=21
    )
    assert base_acq != explicit_zero
    assert base_acq != explicit_zero_ctor
    assert explicit_zero == explicit_zero_ctor
    assert len({base_acq, explicit_zero, explicit_zero_ctor}) == 2
    assert base_acq == preset_then_n
    assert hash(base_acq) == hash(preset_then_n)
    base_rt = AcquisitionSettings.from_dict(json.loads(json.dumps(base_acq.to_dict())))
    zero_rt = AcquisitionSettings.from_dict(json.loads(json.dumps(explicit_zero_ctor.to_dict())))
    assert base_rt == base_acq
    assert zero_rt == explicit_zero_ctor
    assert base_rt != zero_rt

    prec_imp_n = AcquisitionSettings(preset="precision", adc_mode=2, output_format=21)
    prec_exp_n = AcquisitionSettings(preset="precision", adc_mode=2, adc_n=1, output_format=21)
    assert prec_imp_n != prec_exp_n
    assert len({prec_imp_n, prec_exp_n}) == 2
    c_prec_imp = PlanCompiler.compile(_base_mosfet_plan(acquisition=prec_imp_n), inv)
    c_prec_exp = PlanCompiler.compile(_base_mosfet_plan(acquisition=prec_exp_n), inv)
    assert c_prec_imp.execution_config.hradc_n == 6
    assert c_prec_exp.execution_config.hradc_n == 1

    # 2. Non-bool confirm_sacrificial_load must be rejected before opening resources.
    with pytest.raises(ValueError, match="bool"):
        run_speed_benchmark(
            "GPIB0::17::INSTR",
            family=InstrumentFamily.E5270B,
            out_dir=tmp_path / "bad_confirm",
            confirm_sacrificial_load="false",  # type: ignore[arg-type]
            fixture="resistor_1k",
            confirm_fixture="resistor_1k",
            repeats=1,
        )

    # 3. Benchmark distinguishes worst hysteresis vs mean of per-repeat maxima.
    orig_recover = RunStore.recover
    rep_counter = {"n": 0}

    def _skew_hyst(run_dir):
        rec = orig_recover(run_dir)
        df = rec.dataframe.copy()
        if "meas_Drain_I_A" in df.columns and len(df) >= 2:
            idx = rep_counter["n"]
            rep_counter["n"] += 1
            df["meas_Drain_I_A"] = 0.0
            df.loc[df.index[0], "meas_Drain_I_A"] = 0.0
            df.loc[df.index[-1], "meas_Drain_I_A"] = 1.0 if idx == 0 else 3.0
        return dc_replace(rec, dataframe=df)

    monkeypatch.setattr(RunStore, "recover", staticmethod(_skew_hyst))
    h_rep = run_speed_benchmark(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        out_dir=tmp_path / "bench_hyst",
        presets=("fast",),
        workloads=("mosfet_double_sweep",),
        repeats=2,
        timing_scale=0.002,
    )
    monkeypatch.setattr(RunStore, "recover", orig_recover)
    h_row = h_rep["results"][0]
    assert h_row["max_hysteresis_delta_a"] == pytest.approx(3.0)
    assert h_row["mean_repeat_max_hysteresis_delta_a"] == pytest.approx(2.0)

    # 4. Non-thermal aborted run retains timing_summary in status.json.
    plan = _base_mosfet_plan(
        acquisition=AcquisitionSettings(preset="fast", output_format=21),
        outer_drain=(0.1, 0.5),
    )
    tok = CancellationToken()
    tok.request_active_abort("abort timing check")
    with pytest.raises(MeasurementAbortedError) as ab_exc:
        SweepEngine(E5270BBackend("sim://e5270b")).run(
            plan, tmp_path / "nonthermal_abort", cancel_token=tok
        )
    assert ab_exc.value.run_dir is not None
    rec_ab = RunStore.recover(ab_exc.value.run_dir)
    assert isinstance(rec_ab.status.get("timing_summary"), dict)
    assert "total_wall_s" in rec_ab.status["timing_summary"]


def test_acquisition_replace_and_json_roundtrip_preserve_implicit_derived_fields() -> None:
    from dataclasses import replace as dc_replace

    inv = default_lab_e5270b_inventory()
    fast_acq = AcquisitionSettings(preset="fast", output_format=21)
    fast_dict = fast_acq.to_dict()
    for omitted in (
        "adc_mode",
        "adc_n",
        "auto_zero",
        "hsadc_mode",
        "hsadc_n",
        "hradc_mode",
        "hradc_n",
    ):
        assert omitted not in fast_dict

    # Switching preset from fast -> precision adopts precision auto_zero=True.
    assert dc_replace(fast_acq, preset="precision").auto_zero is True
    # Explicit auto_zero=False stays preserved across preset switch.
    explicit_az_acq = AcquisitionSettings(preset="fast", auto_zero=False, output_format=21)
    assert explicit_az_acq.to_dict()["auto_zero"] is False
    assert dc_replace(explicit_az_acq, preset="precision").auto_zero is False

    # JSON round-trip preserves implicit status for both preset switch and adc_n override.
    bal_acq = AcquisitionSettings(preset="balanced", output_format=21)
    bal_rt = AcquisitionSettings.from_dict(json.loads(json.dumps(bal_acq.to_dict())))
    assert bal_rt.to_dict() == bal_acq.to_dict()

    for label, src in (("direct", bal_acq), ("roundtrip", bal_rt)):
        sw_prec = dc_replace(src, preset="precision")
        assert sw_prec.auto_zero is True, label
        c_prec = PlanCompiler.compile(
            _base_mosfet_plan(acquisition=sw_prec, outer_drain=(0.5,)), inv
        )
        assert c_prec.execution_config.hradc_mode == 0, label
        assert c_prec.execution_config.hradc_n == 6, label
        assert c_prec.execution_config.auto_zero is True, label

        ov_n = dc_replace(src, adc_n=4)
        c_n = PlanCompiler.compile(
            _base_mosfet_plan(
                acquisition=ov_n, gate_i_rng=-14, drain_i_rng=-18, outer_drain=(0.5,)
            ),
            inv,
        )
        assert c_n.execution_config.hsadc_mode == 2, label
        assert c_n.execution_config.hsadc_n == 4, label


def test_rereview_explicit_auto_zero_and_unnamed_roundtrip() -> None:
    from dataclasses import FrozenInstanceError
    from dataclasses import replace as dc_replace

    inv = default_lab_e5270b_inventory()

    # 1. Explicit auto_zero matching old preset default stays explicit in both directions.
    fast_acq = AcquisitionSettings(preset="fast", output_format=21)
    fast_to_prec_explicit_false = dc_replace(fast_acq, preset="precision", auto_zero=False)
    assert fast_to_prec_explicit_false.auto_zero is False
    assert fast_to_prec_explicit_false.to_dict()["auto_zero"] is False
    c_f2p = PlanCompiler.compile(
        _base_mosfet_plan(acquisition=fast_to_prec_explicit_false, outer_drain=(0.5,)), inv
    )
    assert c_f2p.execution_config.auto_zero is False

    prec_acq = AcquisitionSettings(preset="precision", output_format=21)
    prec_to_fast_explicit_true = dc_replace(prec_acq, preset="fast", auto_zero=True)
    assert prec_to_fast_explicit_true.auto_zero is True
    assert prec_to_fast_explicit_true.to_dict()["auto_zero"] is True
    c_p2f = PlanCompiler.compile(
        _base_mosfet_plan(acquisition=prec_to_fast_explicit_true, outer_drain=(0.5,)), inv
    )
    assert c_p2f.execution_config.auto_zero is True

    chained = dc_replace(dc_replace(fast_acq, auto_zero=False), preset="precision")
    assert chained.auto_zero is False
    assert chained.to_dict()["auto_zero"] is False

    with pytest.raises(FrozenInstanceError):
        fast_acq.auto_zero = True  # type: ignore[misc]

    # 2. Unnamed default AcquisitionSettings preserves implicit provenance across JSON round-trip.
    unnamed = AcquisitionSettings(output_format=21)
    unnamed_dict = unnamed.to_dict()
    for omitted in ("adc_mode", "adc_n", "auto_zero"):
        assert omitted not in unnamed_dict
    unnamed_rt = AcquisitionSettings.from_dict(json.loads(json.dumps(unnamed_dict)))
    for label, src in (("direct", unnamed), ("roundtrip", unnamed_rt)):
        sw_prec = dc_replace(src, preset="precision")
        assert sw_prec.auto_zero is True, label
        c_prec = PlanCompiler.compile(
            _base_mosfet_plan(acquisition=sw_prec, outer_drain=(0.5,)), inv
        )
        assert c_prec.execution_config.hradc_mode == 0, label
        assert c_prec.execution_config.hradc_n == 6, label
        assert c_prec.execution_config.auto_zero is True, label

    # Explicit unnamed overrides DO serialize and survive round-trip + preset switch.
    unnamed_exp = AcquisitionSettings(adc_mode=0, adc_n=1, auto_zero=False, output_format=21)
    exp_dict = unnamed_exp.to_dict()
    assert exp_dict["adc_mode"] == 0
    assert exp_dict["adc_n"] == 1
    assert exp_dict["auto_zero"] is False
    unnamed_exp_rt = AcquisitionSettings.from_dict(json.loads(json.dumps(exp_dict)))
    sw_exp = dc_replace(unnamed_exp_rt, preset="precision")
    assert sw_exp.auto_zero is False
    c_exp = PlanCompiler.compile(
        _base_mosfet_plan(acquisition=sw_exp, outer_drain=(0.5,)), inv
    )
    assert c_exp.execution_config.hradc_n == 1
    assert c_exp.execution_config.auto_zero is False


def test_rereview_deepcopy_pickle_invalid_adc_and_mosfet_gate_compliance(
    tmp_path: Path, monkeypatch
) -> None:
    import copy
    import pickle
    from dataclasses import replace as dc_replace

    inv = default_lab_e5270b_inventory()

    # 1. Default/implicit auto_zero provenance survives copy, deepcopy, and pickle.
    for base in (
        AcquisitionSettings(output_format=21),
        AcquisitionSettings(preset="fast", output_format=21),
    ):
        assert base._auto_zero_explicit is False
        assert "auto_zero" not in base.to_dict()
        for copied in (
            copy.copy(base),
            copy.deepcopy(base),
            pickle.loads(pickle.dumps(base)),
        ):
            assert copied._auto_zero_explicit is False
            assert "auto_zero" not in copied.to_dict()
            sw_prec = dc_replace(copied, preset="precision")
            assert sw_prec.auto_zero is True
            c_prec = PlanCompiler.compile(
                _base_mosfet_plan(acquisition=sw_prec, outer_drain=(0.5,)), inv
            )
            assert c_prec.execution_config.auto_zero is True
            assert c_prec.execution_config.hradc_n == 6

    # 2. Invalid ADC overrides fail consistently on both save (to_dict) and compile.
    for bad_acq in (
        AcquisitionSettings(preset="precision", adc_n=True, output_format=21),  # type: ignore[arg-type]
        AcquisitionSettings(hradc_n=5.75, output_format=21),  # type: ignore[arg-type]
        AcquisitionSettings(auto_zero=None, output_format=21),
    ):
        with pytest.raises(PlanValidationError):
            bad_acq.to_dict()
        with pytest.raises(PlanValidationError):
            PlanCompiler.compile(
                _base_mosfet_plan(acquisition=bad_acq, outer_drain=(0.5,)), inv
            )

    # 3. MOSFET benchmark excludes gate-compliance points from usable noise & hysteresis stats.
    orig_recover = RunStore.recover

    def _gate_comp_recover(run_dir):
        rec = orig_recover(run_dir)
        df = rec.dataframe.copy()
        assert "comp_Drain_I" in df.columns
        assert "valid_Drain_I" in df.columns
        df["comp_Gate_I"] = False
        df["comp_Drain_I"] = False
        df["valid_Drain_I"] = True
        # Inject gate compliance on forward/reverse index 0 pair with huge drain outlier.
        last_idx = len(df) - 1
        df.loc[df.index[0], "comp_Gate_I"] = True
        df.loc[df.index[0], "meas_Drain_I_A"] = 0.999
        df.loc[df.index[last_idx], "comp_Gate_I"] = True
        df.loc[df.index[last_idx], "meas_Drain_I_A"] = -0.999
        return dc_replace(rec, dataframe=df)

    monkeypatch.setattr(RunStore, "recover", staticmethod(_gate_comp_recover))
    rep = run_speed_benchmark(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        out_dir=tmp_path / "bench_gate_comp",
        presets=("legacy_v1",),
        workloads=("mosfet_double_sweep",),
        repeats=2,
        timing_scale=0.002,
    )
    row = rep["results"][0]
    assert row["target_compliance_limited_points_total"] == 0
    assert row["bias_compliance_limited_points_total"] == 4
    assert row["compliance_limited_points_total"] == 4
    assert row["usable_points_mean"] == row["total_points"] - 2
    assert row["max_hysteresis_delta_a"] is not None
    assert row["max_hysteresis_delta_a"] < 0.05
    assert row["median_repeat_std_a"] is not None
    assert row["median_repeat_std_a"] < 0.05


def test_rereview_benchmark_flex_compliance_attribution_and_bias_validity(
    tmp_path: Path, monkeypatch
) -> None:
    import weakref

    from pyvar3.instruments.flex_parser import StatusFlag
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator

    orig_encode = FlexInstrumentEmulator._encode_meas_token

    def _run_scenario(
        name: str,
        profile: str,
        transform_fn,
        *,
        workload: str = "mosfet_double_sweep",
    ):
        counts: weakref.WeakKeyDictionary[
            FlexInstrumentEmulator, dict[int, int]
        ] = weakref.WeakKeyDictionary()

        def _hook(
            self: FlexInstrumentEmulator,
            slot: int,
            dtype: str,
            value: float,
            flags: StatusFlag,
            *,
            is_sentinel: bool = False,
        ) -> str:
            per_slot = counts.setdefault(self, {})
            step_idx = per_slot.get(slot, 0)
            per_slot[slot] = step_idx + 1
            new_val, new_flags = transform_fn(step_idx, slot, value, flags)
            return orig_encode(
                self, slot, dtype, new_val, new_flags, is_sentinel=is_sentinel
            )

        monkeypatch.setattr(FlexInstrumentEmulator, "_encode_meas_token", _hook)
        try:
            rep = run_speed_benchmark(
                "sim://e5270b",
                family=InstrumentFamily.E5270B,
                out_dir=tmp_path / name,
                presets=(profile,),
                workloads=(workload,),
                repeats=2,
                timing_scale=0.002,
            )
            return rep["results"][0]
        finally:
            monkeypatch.setattr(FlexInstrumentEmulator, "_encode_meas_token", orig_encode)

    # Scenario A: Gate-only compliance with Gate measured (legacy_v1).
    # Gate gets THIS_COMPLIANCE (008), Drain gets OTHER_COMPLIANCE (004) + huge outlier.
    def _gate_only_measured(step_idx: int, slot: int, value: float, flags: StatusFlag):
        if step_idx in (0, 1):
            if slot == 4:  # Gate
                return value, StatusFlag.THIS_COMPLIANCE
            if slot == 1:  # Drain
                return (0.999 if step_idx == 0 else -0.999), StatusFlag.OTHER_COMPLIANCE
            return value, StatusFlag.NONE
        return value, StatusFlag.NONE

    row_a = _run_scenario("scen_a", "legacy_v1", _gate_only_measured)
    assert row_a["target_compliance_limited_points_total"] == 0
    assert row_a["bias_compliance_limited_points_total"] == 4
    assert row_a["compliance_limited_points_total"] == 4
    assert row_a["bias_invalid_points_total"] == 0
    assert row_a["usable_points_mean"] == row_a["total_points"] - 2
    assert row_a["max_hysteresis_delta_a"] is not None and row_a["max_hysteresis_delta_a"] < 0.05
    assert row_a["median_repeat_std_a"] is not None and row_a["median_repeat_std_a"] < 0.05

    # Scenario B: Gate-only compliance with Gate unmeasured (fast).
    # Only Drain is measured and sees OTHER_COMPLIANCE (004).
    def _gate_only_unmeasured(step_idx: int, slot: int, value: float, flags: StatusFlag):
        if step_idx in (0, 1) and slot == 1:
            return (0.999 if step_idx == 0 else -0.999), StatusFlag.OTHER_COMPLIANCE
        return value, StatusFlag.NONE

    row_b = _run_scenario("scen_b", "fast", _gate_only_unmeasured)
    assert row_b["target_compliance_limited_points_total"] == 0
    assert row_b["bias_compliance_limited_points_total"] == 4
    assert row_b["compliance_limited_points_total"] == 4
    assert row_b["bias_invalid_points_total"] == 0
    assert row_b["measured_bias_channels"] == []
    assert row_b["unmeasured_bias_terminals"] == ["Gate", "Source", "Bulk"]
    assert row_b["usable_points_mean"] == row_b["total_points"] - 2
    assert row_b["max_hysteresis_delta_a"] is not None and row_b["max_hysteresis_delta_a"] < 0.05

    # Scenario C: Drain-only compliance with Gate measured (legacy_v1).
    # Drain gets THIS_COMPLIANCE (008); Gate/Source/Bulk echo OTHER_COMPLIANCE (004).
    def _drain_only_measured(step_idx: int, slot: int, value: float, flags: StatusFlag):
        if step_idx in (0, 1):
            if slot == 1:
                return value, StatusFlag.THIS_COMPLIANCE
            return value, StatusFlag.OTHER_COMPLIANCE
        return value, StatusFlag.NONE

    row_c = _run_scenario("scen_c", "legacy_v1", _drain_only_measured)
    assert row_c["target_compliance_limited_points_total"] == 4
    assert row_c["bias_compliance_limited_points_total"] == 0
    assert row_c["compliance_limited_points_total"] == 4
    assert row_c["bias_invalid_points_total"] == 0
    assert row_c["usable_points_mean"] == row_c["total_points"] - 2

    # Scenario D: Force-saturated/oscillating measured Gate (002), Drain normal (000),
    # zero compliance flags — must still invalidate and exclude Drain outliers.
    def _gate_force_sat(step_idx: int, slot: int, value: float, flags: StatusFlag):
        if step_idx in (0, 1):
            if slot == 4:
                return value, StatusFlag.FORCE_SATURATION
            if slot == 1:
                return (0.999 if step_idx == 0 else -0.999), StatusFlag.NONE
        return value, StatusFlag.NONE

    row_d = _run_scenario("scen_d", "legacy_v1", _gate_force_sat)
    assert row_d["compliance_limited_points_total"] == 0
    assert row_d["target_compliance_limited_points_total"] == 0
    assert row_d["bias_compliance_limited_points_total"] == 0
    assert row_d["bias_invalid_points_total"] == 4
    assert row_d["invalid_points_total"] == 4
    assert row_d["usable_points_mean"] == row_d["total_points"] - 2
    assert row_d["max_hysteresis_delta_a"] is not None and row_d["max_hysteresis_delta_a"] < 0.05
    assert row_d["median_repeat_std_a"] is not None and row_d["median_repeat_std_a"] < 0.05

    # Scenario E: 2-terminal resistor_1k (legacy_v1, Force=slot 4, Return=slot 5).
    # Force reports 000 with huge outlier, Return reports OTHER_COMPLIANCE (004) only.
    def _resistor_bias_other_only(step_idx: int, slot: int, value: float, flags: StatusFlag):
        if step_idx in (0, 1):
            if slot == 4:  # Force (target)
                return (0.999 if step_idx == 0 else -0.999), StatusFlag.NONE
            if slot == 5:  # Return (only other active terminal)
                return value, StatusFlag.OTHER_COMPLIANCE
        return value, StatusFlag.NONE

    row_e = _run_scenario(
        "scen_e", "legacy_v1", _resistor_bias_other_only, workload="resistor_1k"
    )
    assert row_e["target_compliance_limited_points_total"] == 4
    assert row_e["bias_compliance_limited_points_total"] == 0
    assert row_e["unattributed_compliance_limited_points_total"] == 0
    assert row_e["compliance_limited_points_total"] == 4
    assert row_e["usable_points_mean"] == row_e["total_points"] - 2
    assert row_e["median_repeat_std_a"] is not None and row_e["median_repeat_std_a"] < 0.05

    # Scenario F: 4-terminal MOSFET (legacy_v1). Only Source (slot 2) reports OTHER (004);
    # Drain/Gate/Bulk report 000 with Drain outliers -> unattributed, still excluded.
    def _mosfet_isolated_bias_other(step_idx: int, slot: int, value: float, flags: StatusFlag):
        if step_idx in (0, 1):
            if slot == 2:  # Source
                return value, StatusFlag.OTHER_COMPLIANCE
            if slot == 1:  # Drain
                return (0.999 if step_idx == 0 else -0.999), StatusFlag.NONE
            return value, StatusFlag.NONE
        return value, StatusFlag.NONE

    row_f = _run_scenario("scen_f", "legacy_v1", _mosfet_isolated_bias_other)
    assert row_f["target_compliance_limited_points_total"] == 0
    assert row_f["bias_compliance_limited_points_total"] == 0
    assert row_f["unattributed_compliance_limited_points_total"] == 4
    assert row_f["compliance_limited_points_total"] == 4
    assert row_f["usable_points_mean"] == row_f["total_points"] - 2
    assert row_f["max_hysteresis_delta_a"] is not None and row_f["max_hysteresis_delta_a"] < 0.05
    assert row_f["median_repeat_std_a"] is not None and row_f["median_repeat_std_a"] < 0.05


def test_rereview_benchmark_compliance_abort_overwrites_stale_reports(tmp_path: Path) -> None:
    out = tmp_path / "reused_bench"
    ok_rep = run_speed_benchmark(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        out_dir=out,
        workloads=("resistor_1k",),
        presets=("fast",),
        repeats=2,
        expected_ohms=1000.0,
        timing_scale=0.002,
    )
    assert ok_rep["status"] == "completed"
    assert ok_rep["abort"] is None
    rep1_dir = out / "raw_runs" / "resistor_1k_fast_rep01"
    rep1_existing = {p.name for p in rep1_dir.iterdir()}

    with pytest.raises(MeasurementAbortedError) as exc_info:
        run_speed_benchmark(
            "sim://e5270b",
            family=InstrumentFamily.E5270B,
            out_dir=out,
            workloads=("resistor_1k",),
            presets=("fast",),
            repeats=2,
            expected_ohms=1.0,
            timing_scale=0.002,
        )
    assert exc_info.value.auto_aborted_by_instrument is True
    assert {p.name for p in rep1_dir.iterdir()} == rep1_existing

    json_payload = json.loads((out / "benchmark_report.json").read_text(encoding="utf-8"))
    assert json_payload["status"] == "aborted"
    assert json_payload["results"] == []
    abort = json_payload["abort"]
    assert abort is not None
    assert abort["workload"] == "resistor_1k"
    assert abort["profile"] == "fast"
    assert abort["repeat_index"] == 0
    assert abort["auto_aborted_by_instrument"] is True
    aborted_rel = abort["run_dir"]
    assert aborted_rel
    aborted_dir = out / aborted_rel
    assert aborted_dir.is_dir()
    aborted_status = json.loads((aborted_dir / "status.json").read_text(encoding="utf-8"))
    assert aborted_status["state"] == "ABORTED"

    with (out / "benchmark_summary.csv").open(encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 1
    assert csv_rows[0]["status"] == "aborted"
    assert csv_rows[0]["aborted_run_dir"] == aborted_rel
    assert csv_rows[0]["workload"] == "resistor_1k"
    assert csv_rows[0]["profile"] == "fast"


def test_rereview_benchmark_marks_corrupted_raw_evidence_invalid(
    tmp_path: Path, monkeypatch
) -> None:
    orig_recover = RunStore.recover

    def _corrupt_then_recover(run_dir: Path):
        chunk_file = Path(run_dir) / "raw" / "chunk_000000.txt"
        with chunk_file.open("ab") as fh:
            fh.write(b"\n")
        return orig_recover(run_dir)

    monkeypatch.setattr(RunStore, "recover", _corrupt_then_recover)
    out = tmp_path / "corrupt_bench"
    rep = run_speed_benchmark(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        out_dir=out,
        workloads=("resistor_1k",),
        presets=("fast",),
        repeats=1,
        expected_ohms=1000.0,
        timing_scale=0.002,
    )
    assert rep["status"] == "invalid"
    assert rep["integrity_errors"]
    row = rep["results"][0]
    assert row["status"] == "invalid"
    assert row["raw_evidence_valid"] is False
    assert row["invalid_evidence_repeats"] == 1
    assert row["usable_points_mean"] == 0.0
    assert row["integrity_errors"]
    assert row["median_repeat_std_a"] is None
    assert row["repeats"][0]["status"] == "invalid"
    assert row["repeats"][0]["raw_evidence_valid"] is False
    assert row["repeats"][0]["recovery_is_clean"] is False
    assert row["repeats"][0]["integrity_errors"]
    assert (out / row["repeats"][0]["run_dir"]).is_dir()

    json_payload = json.loads((out / "benchmark_report.json").read_text(encoding="utf-8"))
    assert json_payload["status"] == "invalid"
    with (out / "benchmark_summary.csv").open(encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 1
    assert csv_rows[0]["status"] == "invalid"
    assert csv_rows[0]["raw_evidence_valid"] == "False"
    assert csv_rows[0]["integrity_errors"]


def test_rereview_benchmark_surfaces_partial_abort_report_write_failure(
    tmp_path: Path, monkeypatch
) -> None:
    import pyvar3.benchmark.runner as bench_runner

    out = tmp_path / "partial_abort_bench"
    ok_rep = run_speed_benchmark(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        out_dir=out,
        workloads=("resistor_1k",),
        presets=("fast",),
        repeats=1,
        expected_ohms=1000.0,
        timing_scale=0.002,
    )
    ok_inv_id = ok_rep["invocation_id"]
    assert ok_inv_id
    with (out / "benchmark_summary.csv").open(encoding="utf-8", newline="") as fh:
        old_csv_rows = list(csv.DictReader(fh))
    assert old_csv_rows[0]["invocation_id"] == ok_inv_id
    assert old_csv_rows[0]["status"] == "completed"

    orig_write = bench_runner._atomic_write_text

    def _fail_csv_write(path: Path, text: str) -> None:
        if Path(path).name == "benchmark_summary.csv":
            raise PermissionError("locked by spreadsheet")
        return orig_write(path, text)

    monkeypatch.setattr(bench_runner, "_atomic_write_text", _fail_csv_write)
    with pytest.raises(MeasurementAbortedError) as exc_info:
        run_speed_benchmark(
            "sim://e5270b",
            family=InstrumentFamily.E5270B,
            out_dir=out,
            workloads=("resistor_1k",),
            presets=("fast",),
            repeats=1,
            expected_ohms=1.0,
            timing_scale=0.002,
        )

    rep_errs = getattr(exc_info.value, "benchmark_report_errors", {})
    assert "benchmark_summary.csv" in rep_errs
    assert "locked by spreadsheet" in rep_errs["benchmark_summary.csv"]
    assert any("benchmark_summary.csv" in n for n in getattr(exc_info.value, "__notes__", ()))
    assert getattr(exc_info.value, "benchmark_csv_path", None) is None
    assert getattr(exc_info.value, "benchmark_json_path", None) == str(
        out / "benchmark_report.json"
    )

    json_payload = json.loads((out / "benchmark_report.json").read_text(encoding="utf-8"))
    assert json_payload["status"] == "aborted"
    assert json_payload["invocation_id"] != ok_inv_id
    assert json_payload["invocation_id"] == getattr(exc_info.value, "benchmark_invocation_id")
    assert "benchmark_summary.csv" in json_payload["abort"]["report_write_errors"]

    # Stale CSV retains the old invocation_id, making the cross-file mismatch explicit.
    with (out / "benchmark_summary.csv").open(encoding="utf-8", newline="") as fh:
        stale_csv_rows = list(csv.DictReader(fh))
    assert stale_csv_rows[0]["invocation_id"] == ok_inv_id
    assert stale_csv_rows[0]["invocation_id"] != json_payload["invocation_id"]


def test_rereview_benchmark_records_sim_resistance_and_noise_seed(tmp_path: Path) -> None:
    rep1 = run_speed_benchmark(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        out_dir=tmp_path / "sim_1k_s42",
        workloads=("resistor_1k",),
        presets=("fast",),
        repeats=2,
        expected_ohms=1000.0,
        noise_seed=42,
        timing_scale=0.002,
    )
    rep2 = run_speed_benchmark(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        out_dir=tmp_path / "sim_2k_s57",
        workloads=("resistor_1k",),
        presets=("fast",),
        repeats=2,
        expected_ohms=2000.0,
        noise_seed=57,
        timing_scale=0.002,
    )

    for out_name, rep, exp_ohms, base_seed in (
        ("sim_1k_s42", rep1, 1000.0, 42),
        ("sim_2k_s57", rep2, 2000.0, 57),
    ):
        assert rep["environment"]["expected_ohms"] == pytest.approx(exp_ohms)
        assert rep["environment"]["noise_seed"] == base_seed
        row = rep["results"][0]
        assert row["expected_ohms"] == pytest.approx(exp_ohms)
        assert row["noise_seed"] == base_seed
        assert [r["noise_seed"] for r in row["repeats"]] == [base_seed, base_seed + 1]
        for idx, rr in enumerate(row["repeats"]):
            manifest = json.loads(
                (tmp_path / out_name / rr["run_dir"] / "manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            meta = manifest["requested_plan"]["metadata"]
            assert meta["sim_expected_ohms"] == pytest.approx(exp_ohms)
            assert meta["sim_noise_seed"] == base_seed + idx
            assert meta["invocation_id"] == rep["invocation_id"]
        with (tmp_path / out_name / "benchmark_summary.csv").open(
            encoding="utf-8", newline=""
        ) as fh:
            csv_rows = list(csv.DictReader(fh))
        assert float(csv_rows[0]["expected_ohms"]) == pytest.approx(exp_ohms)
        assert int(csv_rows[0]["noise_seed"]) == base_seed
        assert csv_rows[0]["invocation_id"] == rep["invocation_id"]


def test_rereview_benchmark_recovery_exception_publishes_failure_report(
    tmp_path: Path, monkeypatch
) -> None:
    import pyvar3.benchmark.runner as bench_runner
    from pyvar3.exceptions import StorageError

    out = tmp_path / "recover_exc_bench"
    ok_rep = run_speed_benchmark(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        out_dir=out,
        workloads=("resistor_1k",),
        presets=("fast",),
        repeats=1,
        expected_ohms=1000.0,
        timing_scale=0.002,
    )
    ok_inv_id = ok_rep["invocation_id"]
    orig_recover = RunStore.recover

    def _corrupt_manifest_then_recover(run_dir: Path):
        (Path(run_dir) / "manifest.json").write_text("{corrupt", encoding="utf-8")
        return orig_recover(run_dir)

    monkeypatch.setattr(RunStore, "recover", _corrupt_manifest_then_recover)
    with pytest.raises(StorageError, match="Corrupt manifest\\.json") as exc_info:
        run_speed_benchmark(
            "sim://e5270b",
            family=InstrumentFamily.E5270B,
            out_dir=out,
            workloads=("resistor_1k",),
            presets=("fast",),
            repeats=1,
            expected_ohms=1000.0,
            timing_scale=0.002,
        )

    json_payload = json.loads((out / "benchmark_report.json").read_text(encoding="utf-8"))
    assert json_payload["status"] == "failed"
    assert json_payload["invocation_id"] != ok_inv_id
    assert json_payload["invocation_id"] == getattr(exc_info.value, "benchmark_invocation_id")
    assert json_payload["abort"]["status"] == "failed"
    assert json_payload["abort"]["run_dir"]
    assert json_payload["abort"]["completed_raw_run_dirs_in_current_series"] == []

    with (out / "benchmark_summary.csv").open(encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 1
    assert csv_rows[0]["status"] == "failed"
    assert csv_rows[0]["invocation_id"] == json_payload["invocation_id"]
    assert csv_rows[0]["aborted_run_dir"] == json_payload["abort"]["run_dir"]

    # Partial failure while publishing recovery exception reports surfaces per-artifact error.
    orig_write = bench_runner._atomic_write_text

    def _fail_csv_write(path: Path, text: str) -> None:
        if Path(path).name == "benchmark_summary.csv":
            raise PermissionError("csv locked during recovery failure")
        return orig_write(path, text)

    monkeypatch.setattr(bench_runner, "_atomic_write_text", _fail_csv_write)
    with pytest.raises(StorageError, match="Corrupt manifest\\.json") as exc_partial:
        run_speed_benchmark(
            "sim://e5270b",
            family=InstrumentFamily.E5270B,
            out_dir=out,
            workloads=("resistor_1k",),
            presets=("fast",),
            repeats=1,
            expected_ohms=1000.0,
            timing_scale=0.002,
        )
    assert "benchmark_summary.csv" in getattr(exc_partial.value, "benchmark_report_errors", {})
    assert any("benchmark_summary.csv" in n for n in getattr(exc_partial.value, "__notes__", ()))
    partial_json = json.loads((out / "benchmark_report.json").read_text(encoding="utf-8"))
    assert partial_json["status"] == "failed"
    assert "benchmark_summary.csv" in partial_json["abort"]["report_write_errors"]


def test_rereview_cli_benchmark_invalid_exit_code_and_report_write_failure_stderr(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import pyvar3.benchmark.runner as bench_runner

    # Subcase 1: invalid raw evidence yields nonzero exit code + JSON diagnostics.
    orig_recover = RunStore.recover

    def _corrupt_chunk_then_recover(run_dir: Path):
        chunk_file = Path(run_dir) / "raw" / "chunk_000000.txt"
        with chunk_file.open("ab") as fh:
            fh.write(b"\n")
        return orig_recover(run_dir)

    monkeypatch.setattr(RunStore, "recover", _corrupt_chunk_then_recover)
    out_inv = tmp_path / "cli_invalid_bench"
    rc_inv = cli_main(
        [
            "benchmark",
            "--resource",
            "sim://e5270b",
            "--backend",
            "e5270b",
            "--workload",
            "resistor_1k",
            "--out-dir",
            str(out_inv),
            "--repeats",
            "1",
        ]
    )
    assert rc_inv == 2
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["status"] == "invalid"
    assert cli_out["invocation_id"]
    assert cli_out["invalid_rows"] == cli_out["rows"] >= 1
    assert cli_out["integrity_errors"]

    # Subcase 2: partial abort-report write failure surfaces details on stderr.
    monkeypatch.setattr(RunStore, "recover", orig_recover)
    orig_write = bench_runner._atomic_write_text

    def _fail_csv_write(path: Path, text: str) -> None:
        if Path(path).name == "benchmark_summary.csv":
            raise PermissionError("locked by spreadsheet")
        return orig_write(path, text)

    monkeypatch.setattr(bench_runner, "_atomic_write_text", _fail_csv_write)
    out_abort = tmp_path / "cli_abort_write_err"
    rc_ab = cli_main(
        [
            "benchmark",
            "--resource",
            "sim://e5270b",
            "--backend",
            "e5270b",
            "--workload",
            "resistor_1k",
            "--expected-ohms",
            "1.0",
            "--out-dir",
            str(out_abort),
            "--repeats",
            "1",
        ]
    )
    assert rc_ab == 2
    err_txt = capsys.readouterr().err
    abort_json = json.loads((out_abort / "benchmark_report.json").read_text(encoding="utf-8"))
    assert "benchmark_summary.csv" in err_txt
    assert "locked by spreadsheet" in err_txt
    assert abort_json["invocation_id"] in err_txt
    assert "earlier invocation" in err_txt


def test_rereview_benchmark_rejects_empty_presets_without_touching_reports(
    tmp_path: Path,
) -> None:
    out = tmp_path / "empty_presets_bench"
    run_speed_benchmark(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        out_dir=out,
        workloads=("resistor_1k",),
        presets=("fast",),
        repeats=1,
        expected_ohms=1000.0,
        timing_scale=0.002,
    )
    json_path = out / "benchmark_report.json"
    csv_path = out / "benchmark_summary.csv"
    orig_json_bytes = json_path.read_bytes()
    orig_csv_bytes = csv_path.read_bytes()

    for bad_presets in ((), "fast", ("unknown_preset",)):
        with pytest.raises(ValueError):
            run_speed_benchmark(
                "sim://e5270b",
                family=InstrumentFamily.E5270B,
                out_dir=out,
                workloads=("resistor_1k",),
                presets=bad_presets,  # type: ignore[arg-type]
                repeats=1,
                expected_ohms=1000.0,
                timing_scale=0.002,
            )
    assert json_path.read_bytes() == orig_json_bytes
    assert csv_path.read_bytes() == orig_csv_bytes
