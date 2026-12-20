"""End-to-end integration tests for coupled SMU + Model 335 sweeps (#9)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from pyvar3.cli import main as cli_main
from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import (
    MeasurementAbortedError,
    ThermalConfigurationError,
    ThermalFaultError,
)
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
    ThermalPlanConfig,
    ThermalStabilizationPolicy,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.model335 import Model335Backend
from pyvar3.instruments.safety import CancellationToken
from pyvar3.sim.dut_models import MosfetDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.model335_emulator import Model335Emulator
from pyvar3.sim.transport import MockVisaTransport
from pyvar3.storage.exporters import export_derivative_csv, read_derivative_csv
from pyvar3.storage.run_store import RunStore


def _thermal_plan(
    *,
    mode: str = "controlled_sweep",
    setpoints_k: tuple[float, ...] = (300.0, 120.0),
    drift_policy: str = "fail",
    missing_policy: str = "fail",
    abort_policy: str = "hold_current",
    standby_k: float | None = None,
    dwell_s: float = 0.08,
    tolerance_k: float = 0.5,
    max_chunk_sample_age_s: float = 5.0,
) -> ExperimentPlan:
    return ExperimentPlan(
        name=f"thermal_{mode}_{drift_policy}",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Gate", slot=4, measure_current=True, current_range_code=0),
            TerminalMapping(role="Drain", slot=1, measure_current=True, current_range_code=-18),
            TerminalMapping(role="Source", slot=2, measure_current=False),
            TerminalMapping(role="Bulk", slot=3, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Gate",
            start_v=0.0,
            stop_v=1.5,
            steps=7,
            source_range_code=11,
            current_compliance_a=0.01,
        ),
        constant_biases=(
            ConstantBias(
                role="Drain",
                voltage_v=0.8,
                source_range_code=11,
                current_compliance_a=0.01,
            ),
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
        acquisition=AcquisitionSettings(preset="balanced", output_format=21),
        thermal=ThermalPlanConfig(
            mode=mode,  # type: ignore[arg-type]
            control_loop=1,
            control_channel="A",
            monitor_channels=("A", "B"),
            setpoints_k=setpoints_k if mode == "controlled_sweep" else (),
            min_temp_k=4.0,
            max_temp_k=350.0,
            poll_interval_s=0.02,
            stabilization=ThermalStabilizationPolicy(
                tolerance_k=tolerance_k,
                max_slope_k_per_min=50.0,
                slope_window_s=0.4,
                min_slope_samples=3,
                min_slope_span_s=0.04,
                dwell_s=dwell_s,
                timeout_s=5.0,
                max_sample_age_s=3.0,
                require_ramp_complete=True,
            ),
            max_chunk_sample_age_s=max_chunk_sample_age_s,
            missing_data_policy=missing_policy,  # type: ignore[arg-type]
            drift_during_sweep_policy=drift_policy,  # type: ignore[arg-type]
            abort_thermal_policy=abort_policy,  # type: ignore[arg-type]
            safe_standby_setpoint_k=standby_k,
        ),
    )


def _coupled_backends(
    *,
    initial_temp_k: float = 300.0,
    time_scale: float = 400.0,
    noise_sigma_k: float = 0.0,
    smu_step_delay_s: float = 0.0,
):
    smu_emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=MosfetDUT(gate_slot=4, drain_slot=1, source_slot=2, bulk_slot=3),
        step_delay_sim_s=smu_step_delay_s,
        temperature_k=initial_temp_k,
    )
    m335_emu = Model335Emulator(
        initial_temp_k=initial_temp_k,
        natural_freq_hz=0.8,
        damping_ratio=0.9,
        time_scale=time_scale,
        noise_sigma_k=noise_sigma_k,
        on_temperature_change=lambda t: setattr(smu_emu, "temperature_k", t),
    )
    smu_tr = MockVisaTransport(smu_emu)
    m335_tr = MockVisaTransport(m335_emu)
    smu_backend = E5270BBackend("sim://e5270b-coupled", transport_factory=lambda _r, _t: smu_tr)
    m335_backend = Model335Backend(
        "sim://model335-coupled",
        transport_factory=lambda _r, _t: m335_tr,
    )
    return smu_emu, m335_emu, smu_tr, m335_tr, smu_backend, m335_backend


def test_coupled_controlled_sweep_smu_off_between_temps_and_recovery(tmp_path: Path) -> None:
    plan = _thermal_plan(setpoints_k=(300.0, 120.0))
    _smu_emu, _m335_emu, smu_tr, _m335_tr, smu_b, m335_b = _coupled_backends()

    # Missing thermal backend fails cleanly before energizing SMU.
    with pytest.raises(ThermalConfigurationError, match="thermal backend"):
        SweepEngine(smu_b).run(plan, tmp_path / "missing_th")

    res = SweepEngine(smu_b, thermal_backend=m335_b).run(plan, tmp_path / "runs")
    assert res.final_state == "COMPLETED"
    assert res.completed_chunks == 2
    assert len(res.stabilization_reports) == 2
    assert res.timing_summary is not None and res.timing_summary.thermal_wait_s > 0.0
    assert res.thermal_shutdown_report is not None
    assert res.thermal_shutdown_report.confirmed is True

    # Verify SMU issued CL (de-energized) between the two XE sweeps!
    writes = [cmd for op, cmd in smu_tr.history if op == "WRITE"]
    xe_idxs = [i for i, c in enumerate(writes) if c == "XE"]
    assert len(xe_idxs) == 2
    between_cmds = writes[xe_idxs[0] + 1 : xe_idxs[1]]
    assert "IN" in between_cmds and "CL" in between_cmds

    # Verify RunStore recovery + raw-chunk cross-check + temperature-dependent Id!
    rec = RunStore.recover(res.run_dir)
    assert rec.is_clean is True
    assert rec.manifest["units"]["temperature"] == "K"
    assert rec.manifest["thermal"]["junction_temperature_measured"] is False
    df = rec.dataframe
    id_300 = float(df.loc[df["chunk_id"] == 0, "meas_Drain_I_A"].iloc[-1])
    id_120 = float(df.loc[df["chunk_id"] == 1, "meas_Drain_I_A"].iloc[-1])
    assert id_120 != pytest.approx(id_300, rel=0.05)
    assert set(df["temp_A_status"].unique()) == {"000"}

    # Derivative CSV export preserves junction_temperature_measured=False & string status codes.
    csv_out = export_derivative_csv(res.run_dir, tmp_path / "exported.csv")
    df_exp, meta = read_derivative_csv(csv_out)
    assert meta["thermal"]["junction_temperature_measured"] is False
    assert set(df_exp["temp_A_status"].unique()) == {"000"}


def _install_sync_drift_after_sweep(
    smu_backend: E5270BBackend,
    m_emu: Model335Emulator,
    m_backend: Model335Backend,
    offset_k: float,
    *,
    once: bool = False,
) -> dict[str, bool]:
    """Inject drift synchronously as ``execute_inner_sweep`` returns and wait for polls."""
    lock = threading.Lock()
    state = {"polls": 0, "target": None}
    fired = {"done": False, "cleared": False}
    synced = threading.Event()
    orig_poll = m_backend.poll_once
    orig_exec = smu_backend.execute_inner_sweep

    def _wrapped_poll(*args, **kwargs):
        snap = orig_poll(*args, **kwargs)
        with lock:
            state["polls"] += 1
            if state["target"] is not None and state["polls"] >= state["target"]:
                synced.set()
        return snap

    def _wrapped_exec(*args, **kwargs):
        outcome = orig_exec(*args, **kwargs)
        if not once or not fired["done"]:
            fired["done"] = True
            m_emu.set_drift_offset(offset_k)
            with lock:
                # Wait for 2 completed polls after injection so ThermalMonitor has
                # already published the drifted snapshot before post_snap reads it.
                state["target"] = state["polls"] + 2
                synced.clear()
            if not synced.wait(timeout=2.0):
                raise TimeoutError("Timed out waiting for ThermalMonitor to poll injected drift")
        return outcome

    m_backend.poll_once = _wrapped_poll  # type: ignore[method-assign]
    smu_backend.execute_inner_sweep = _wrapped_exec  # type: ignore[method-assign]
    return fired


def test_drift_policies_fail_mark_invalid_and_pause_and_restabilize(tmp_path: Path) -> None:
    # 1. mark_invalid marks thermal_drift_ok=False and completes.
    p_mark = _thermal_plan(setpoints_k=(300.0,), drift_policy="mark_invalid", tolerance_k=0.2)
    _s1, m1, _st1, _mt1, sb1, mb1 = _coupled_backends()
    m1.set_drift_offset(0.0)
    _install_sync_drift_after_sweep(sb1, m1, mb1, 5.0)
    res_mark = SweepEngine(sb1, thermal_backend=mb1).run(p_mark, tmp_path / "mark")
    assert res_mark.final_state == "COMPLETED"
    rec_mark = RunStore.recover(res_mark.run_dir)
    assert rec_mark.is_clean is True
    assert bool(rec_mark.dataframe["thermal_drift_ok"].any()) is False

    # 2. fail policy raises ThermalFaultError after electrical safe shutdown.
    p_fail = _thermal_plan(setpoints_k=(300.0,), drift_policy="fail", tolerance_k=0.2)
    _s2, m2, _st2, _mt2, sb2, mb2 = _coupled_backends()
    _install_sync_drift_after_sweep(sb2, m2, mb2, 5.0)

    with pytest.raises(ThermalFaultError, match="drift"):
        SweepEngine(sb2, thermal_backend=mb2).run(p_fail, tmp_path / "fail")

    # 3. pause_and_restabilize shuts down SMU, re-stabilizes once drift clears, and completes!
    p_pause = _thermal_plan(
        setpoints_k=(300.0,),
        drift_policy="pause_and_restabilize",
        tolerance_k=0.5,
        dwell_s=0.06,
    )
    _s3, m3, st3, _mt3, sb3, mb3 = _coupled_backends()
    fired = _install_sync_drift_after_sweep(sb3, m3, mb3, 3.0, once=True)
    orig_write = st3.write

    def _clear_on_pause_cl(cmd: str) -> None:
        orig_write(cmd)
        if fired["done"] and not fired["cleared"] and cmd.strip() == "CL":
            fired["cleared"] = True
            m3.set_drift_offset(0.0)

    st3.write = _clear_on_pause_cl  # type: ignore[method-assign]

    res_pause = SweepEngine(sb3, thermal_backend=mb3).run(p_pause, tmp_path / "pause")
    assert res_pause.final_state == "COMPLETED"
    assert fired["cleared"] is True
    assert len(res_pause.stabilization_reports) >= 2
    writes3 = [cmd for op, cmd in st3.history if op == "WRITE"]
    assert writes3.count("XE") >= 2
    assert "CL" in writes3


def test_monitor_only_missing_data_policy_mark_invalid(tmp_path: Path) -> None:
    p_mon = _thermal_plan(mode="monitor_only", missing_policy="mark_invalid")
    _s, m, _st, _mt, sb, mb = _coupled_backends()
    m.set_rdgst("A", 128)  # S.OVER invalid reading
    res = SweepEngine(sb, thermal_backend=mb).run(p_mon, tmp_path / "mon_inv")
    assert res.final_state == "COMPLETED"
    rec = RunStore.recover(res.run_dir)
    assert rec.is_clean is True
    assert bool(rec.dataframe["temp_A_valid"].any()) is False
    assert set(rec.dataframe["temp_A_status"].unique()) == {"128"}


@pytest.mark.parametrize(
    ("policy", "standby_k", "expected_sp", "expected_rng"),
    [
        ("hold_current", None, 120.0, 3),
        ("restore_safe_setpoint", 295.0, 295.0, 3),
        ("disable_heater", None, 120.0, 0),
    ],
)
def test_separate_electrical_and_thermal_abort_policies(
    tmp_path: Path,
    policy: str,
    standby_k: float | None,
    expected_sp: float,
    expected_rng: int,
) -> None:
    plan = _thermal_plan(
        setpoints_k=(120.0,),
        abort_policy=policy,
        standby_k=standby_k,
    )
    _s, m, _st, _mt, sb, mb = _coupled_backends(initial_temp_k=120.0, smu_step_delay_s=0.05)
    tok = CancellationToken()

    with pytest.raises(MeasurementAbortedError) as exc_info:
        SweepEngine(sb, thermal_backend=mb).run(
            plan,
            tmp_path / f"abort_{policy}",
            cancel_token=tok,
            on_xe_in_flight=lambda: tok.request_active_abort("stop test"),
        )
    assert exc_info.value.shutdown_report is not None
    assert exc_info.value.shutdown_report.confirmed_safe is True
    th_rep = getattr(exc_info.value, "thermal_shutdown_report", None)
    assert th_rep is not None
    assert th_rep.policy == policy
    assert th_rep.confirmed is True
    assert m.loops[1].setpoint == pytest.approx(expected_sp)
    assert m.loops[1].heater_range == expected_rng


def test_cli_probe_thermal_and_coupled_sim_run(tmp_path: Path, capsys) -> None:
    inv_out = tmp_path / "m335_inv.json"
    assert cli_main(["probe-thermal", "--resource", "sim://model335", "--out", str(inv_out)]) == 0
    inv_data = json.loads(inv_out.read_text(encoding="utf-8"))
    assert inv_data["model"] == "MODEL335"
    _ = capsys.readouterr()

    repo_root = Path(__file__).resolve().parents[1]
    cryo_plan_path = repo_root / "examples" / "plans" / "e5270b_nmos_idvg_cryo_thermal.json"
    assert cli_main(["validate", str(cryo_plan_path), "--backend", "sim-e5270b"]) == 0
    assert (
        cli_main(
            [
                "run",
                str(cryo_plan_path),
                "--resource",
                "sim://e5270b",
                "--thermal-resource",
                "sim://model335-fast",
                "--out-dir",
                str(tmp_path / "cli_runs"),
            ]
        )
        == 0
    )
    run_dirs = [p for p in (tmp_path / "cli_runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    assert RunStore.recover(run_dirs[0]).is_clean is True
