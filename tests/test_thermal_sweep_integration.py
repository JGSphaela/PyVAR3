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
    ResourceBusyError,
    SafetyViolationError,
    ThermalConfigurationError,
    ThermalFaultError,
    ThermalStaleReadingError,
)
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    ProtectionPolicy,
    TerminalMapping,
    ThermalPlanConfig,
    ThermalStabilizationPolicy,
)
from pyvar3.instruments.capabilities import InstrumentFamily
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.model335 import Model335Backend
from pyvar3.instruments.model335_commands import HeaterStatus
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
    smu_tr: MockVisaTransport,
    m_emu: Model335Emulator,
    m_backend: Model335Backend,
    offset_k: float,
    *,
    once: bool = False,
) -> dict[str, bool]:
    """Inject drift during ``execute_inner_sweep`` (before ``acq_end_s``) and wait for polls."""
    lock = threading.Lock()
    state = {"polls": 0, "target": None}
    fired = {"done": False, "cleared": False}
    synced = threading.Event()
    orig_poll = m_backend.poll_once
    orig_exec = smu_backend.execute_inner_sweep
    orig_read_stb = smu_tr.read_stb

    def _wrapped_poll(*args, **kwargs):
        snap = orig_poll(*args, **kwargs)
        with lock:
            state["polls"] += 1
            if state["target"] is not None and state["polls"] >= state["target"]:
                synced.set()
        return snap

    def _wrapped_exec(*args, **kwargs):
        if once and fired["done"]:
            return orig_exec(*args, **kwargs)
        injected_here = {"done": False}

        def _wrapped_stb() -> int:
            if not injected_here["done"]:
                injected_here["done"] = True
                fired["done"] = True
                m_emu.set_drift_offset(offset_k)
                with lock:
                    # Wait for 2 completed polls while XE is still in flight so the
                    # drifted reading timestamps strictly inside [acq_start_s, acq_end_s].
                    state["target"] = state["polls"] + 2
                    synced.clear()
                if not synced.wait(timeout=2.0):
                    raise TimeoutError(
                        "Timed out waiting for ThermalMonitor to poll injected drift"
                    )
            return orig_read_stb()

        smu_tr.read_stb = _wrapped_stb  # type: ignore[method-assign]
        try:
            return orig_exec(*args, **kwargs)
        finally:
            smu_tr.read_stb = orig_read_stb  # type: ignore[method-assign]

    m_backend.poll_once = _wrapped_poll  # type: ignore[method-assign]
    smu_backend.execute_inner_sweep = _wrapped_exec  # type: ignore[method-assign]
    return fired


def test_drift_policies_fail_mark_invalid_and_pause_and_restabilize(tmp_path: Path) -> None:
    # 1. mark_invalid marks thermal_drift_ok=False and completes.
    p_mark = _thermal_plan(setpoints_k=(300.0,), drift_policy="mark_invalid", tolerance_k=0.2)
    _s1, m1, st1, _mt1, sb1, mb1 = _coupled_backends()
    m1.set_drift_offset(0.0)
    _install_sync_drift_after_sweep(sb1, st1, m1, mb1, 5.0)
    res_mark = SweepEngine(sb1, thermal_backend=mb1).run(p_mark, tmp_path / "mark")
    assert res_mark.final_state == "COMPLETED"
    rec_mark = RunStore.recover(res_mark.run_dir)
    assert rec_mark.is_clean is True
    assert bool(rec_mark.dataframe["thermal_drift_ok"].any()) is False

    # 2. fail policy raises ThermalFaultError after electrical safe shutdown.
    p_fail = _thermal_plan(setpoints_k=(300.0,), drift_policy="fail", tolerance_k=0.2)
    _s2, m2, st2, _mt2, sb2, mb2 = _coupled_backends()
    _install_sync_drift_after_sweep(sb2, st2, m2, mb2, 5.0)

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
    fired = _install_sync_drift_after_sweep(sb3, st3, m3, mb3, 3.0, once=True)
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


def test_heating_blocked_until_cancel_smu_off_and_standby_preflight(tmp_path: Path) -> None:
    # 1. Pre-cancelled run sends zero heating commands (RAMP/SETP/RANGE 1,2);
    #    abort_policy="disable_heater" still applies RANGE 1,0 safely on abort teardown.
    plan = _thermal_plan(setpoints_k=(250.0,), abort_policy="disable_heater")
    plan = ExperimentPlan.from_dict(
        {
            **plan.to_dict(),
            "thermal": {
                **plan.to_dict()["thermal"],
                "ramp_rate_k_per_min": 5.0,
                "heater_range": 2,
            },
        }
    )
    _s1, m1, _st1, mt1, sb1, mb1 = _coupled_backends(initial_temp_k=300.0)
    m1.loops[1].heater_range = 0
    tok = CancellationToken()
    tok.request_active_abort("pre-cancel")
    with pytest.raises(MeasurementAbortedError) as pre_exc:
        SweepEngine(sb1, thermal_backend=mb1).run(plan, tmp_path / "precancel", cancel_token=tok)
    writes1 = [c for op, c in mt1.history if op == "WRITE"]
    assert not any(c.startswith(("RAMP ", "SETP ", "RANGE 1,2")) for c in writes1)
    assert m1.loops[1].heater_range == 0
    assert getattr(pre_exc.value, "thermal_shutdown_report").confirmed is True

    # 2. reset_instrument=False with energized output fails OFF check before any thermal write.
    _s2, m2, st2, mt2, sb2, mb2 = _coupled_backends(initial_temp_k=300.0)
    sb2 = E5270BBackend("sim://e5270b-smu-on-check", transport_factory=lambda _r, _t: st2)
    m2.loops[1].heater_range = 0
    orig_q = st2.query

    def _active_lop_query(cmd: str) -> str:
        if cmd.strip() == "LOP?":
            return "LOP01,00,00,00,00,00,00,00"
        return orig_q(cmd)

    st2.query = _active_lop_query  # type: ignore[method-assign]
    with pytest.raises(Exception, match="slot1=01"):
        SweepEngine(sb2, thermal_backend=mb2).run(
            plan, tmp_path / "smu_on", reset_instrument=False
        )
    writes2 = [c for op, c in mt2.history if op == "WRITE"]
    assert not any(c.startswith(("RAMP ", "SETP ", "RANGE 1,2")) for c in writes2)
    assert m2.loops[1].heater_range == 0

    # Under hold_current, pre-cancelled run emits ZERO RAMP/SETP/RANGE commands at all.
    plan_hc = ExperimentPlan.from_dict(
        {
            **plan.to_dict(),
            "thermal": {**plan.to_dict()["thermal"], "abort_thermal_policy": "hold_current"},
        }
    )
    _s1h, m1h, _st1h, mt1h, sb1h, mb1h = _coupled_backends(initial_temp_k=300.0)
    m1h.loops[1].heater_range = 0
    tok_h = CancellationToken()
    tok_h.request_active_abort("pre-cancel-hc")
    with pytest.raises(MeasurementAbortedError):
        SweepEngine(sb1h, thermal_backend=mb1h).run(
            plan_hc, tmp_path / "precancel_hc", cancel_token=tok_h
        )
    assert not any(
        c.startswith(("RAMP ", "SETP ", "RANGE ")) for op, c in mt1h.history if op == "WRITE"
    )

    # 3. safe_standby_setpoint_k >= TLIMIT fails preflight before enabling heater.
    plan_sb = _thermal_plan(
        setpoints_k=(250.0,),
        abort_policy="restore_safe_setpoint",
        standby_k=340.0,
    )
    _s3, m3, _st3, mt3, sb3, mb3 = _coupled_backends(initial_temp_k=300.0)
    m3.inputs["A"].tlimit_k = 320.0
    m3.loops[1].heater_range = 0
    with pytest.raises(ThermalConfigurationError, match="safe_standby_setpoint_k"):
        SweepEngine(sb3, thermal_backend=mb3).run(plan_sb, tmp_path / "standby_tlimit")
    assert not any(c.startswith(("RAMP ", "SETP ", "RANGE ")) for op, c in mt3.history)

    # 4. Controlled startup orders SMU IN/CL -> RAMP -> SETP -> RANGE.
    _s4, m4, st4, mt4, sb4, mb4 = _coupled_backends(initial_temp_k=250.0)
    m4.loops[1].heater_range = 0
    order: list[str] = []
    orig_sw = st4.write
    orig_mw = mt4.write

    def _rec_sw(cmd: str) -> None:
        if cmd.strip() in ("IN", "CL", "XE"):
            order.append(f"SMU:{cmd.strip()}")
        orig_sw(cmd)

    def _rec_mw(cmd: str) -> None:
        prefix = cmd.strip().split(" ", 1)[0]
        if prefix in ("RAMP", "SETP", "RANGE"):
            order.append(f"TH:{prefix}")
        orig_mw(cmd)

    st4.write = _rec_sw  # type: ignore[method-assign]
    mt4.write = _rec_mw  # type: ignore[method-assign]
    res4 = SweepEngine(sb4, thermal_backend=mb4).run(plan, tmp_path / "order_ok")
    assert res4.final_state == "COMPLETED"
    idx_ramp = order.index("TH:RAMP")
    idx_setp = order.index("TH:SETP")
    idx_rng = order.index("TH:RANGE")
    assert "SMU:CL" in order[:idx_ramp]
    assert idx_ramp < idx_setp < idx_rng < order.index("SMU:XE")


def test_latched_heater_fault_and_in_flight_excursion_caught(tmp_path: Path) -> None:
    # 1. Latched heater SHORT fails independently even under mark_invalid and in-tolerance temp!
    p_mark = _thermal_plan(
        setpoints_k=(300.0,),
        drift_policy="mark_invalid",
        missing_policy="mark_invalid",
    )
    _s1, m1, _st1, _mt1, sb1, mb1 = _coupled_backends(initial_temp_k=300.0)
    orig_poll = mb1.poll_once
    orig_exec = sb1.execute_inner_sweep
    short_lock = threading.Lock()
    short_state = {"polls": 0, "target": None}
    short_synced = threading.Event()

    def _poll_short(*args, **kwargs):
        snap = orig_poll(*args, **kwargs)
        with short_lock:
            short_state["polls"] += 1
            if (
                short_state["target"] is not None
                and short_state["polls"] >= short_state["target"]
            ):
                short_synced.set()
        return snap

    def _exec_inject_short(*args, **kwargs):
        outcome = orig_exec(*args, **kwargs)
        m1.set_heater_status(1, HeaterStatus.SHORT)
        with short_lock:
            short_state["target"] = short_state["polls"] + 2
            short_synced.clear()
        assert short_synced.wait(timeout=2.0)
        return outcome

    mb1.poll_once = _poll_short  # type: ignore[method-assign]
    sb1.execute_inner_sweep = _exec_inject_short  # type: ignore[method-assign]
    with pytest.raises(ThermalFaultError, match="SHORT"):
        SweepEngine(sb1, thermal_backend=mb1).run(p_mark, tmp_path / "short_fault")

    # 2. Transient in-flight drift excursion that resolves before post-check is still caught!
    for policy in ("fail", "mark_invalid"):
        p_tr = _thermal_plan(setpoints_k=(300.0,), drift_policy=policy, tolerance_k=0.2)
        _s2, m2, st2, _mt2, sb2, mb2 = _coupled_backends(initial_temp_k=300.0)
        excursion_done = threading.Event()
        recovered_done = threading.Event()
        lock = threading.Lock()
        phase = {"state": "idle", "count": 0}
        orig_p2 = mb2.poll_once
        orig_e2 = sb2.execute_inner_sweep
        orig_stb2 = st2.read_stb

        def _poll_transient(*args, _p=orig_p2, _ph=phase, _lk=lock, _ev1=excursion_done,
                            _ev2=recovered_done, **kwargs):
            snap = _p(*args, **kwargs)
            with _lk:
                if _ph["state"] == "spike":
                    _ph["count"] += 1
                    if _ph["count"] >= 2:
                        _ev1.set()
                elif _ph["state"] == "recover":
                    _ph["count"] += 1
                    if _ph["count"] >= 2:
                        _ev2.set()
            return snap

        def _exec_transient(*args, _e=orig_e2, _st=st2, _orig_stb=orig_stb2, _m=m2,
                            _ph=phase, _lk=lock, _ev1=excursion_done,
                            _ev2=recovered_done, **kwargs):
            done = {"ran": False}

            def _stb_transient() -> int:
                if not done["ran"]:
                    done["ran"] = True
                    with _lk:
                        _ph["state"] = "spike"
                        _ph["count"] = 0
                        _ev1.clear()
                    _m.set_drift_offset(5.0)
                    assert _ev1.wait(timeout=2.0)
                    with _lk:
                        _ph["state"] = "recover"
                        _ph["count"] = 0
                        _ev2.clear()
                    _m.set_drift_offset(0.0)
                    assert _ev2.wait(timeout=2.0)
                return _orig_stb()

            _st.read_stb = _stb_transient  # type: ignore[method-assign]
            try:
                return _e(*args, **kwargs)
            finally:
                _st.read_stb = _orig_stb  # type: ignore[method-assign]

        mb2.poll_once = _poll_transient  # type: ignore[method-assign]
        sb2.execute_inner_sweep = _exec_transient  # type: ignore[method-assign]
        if policy == "fail":
            with pytest.raises(ThermalFaultError, match="drift"):
                SweepEngine(sb2, thermal_backend=mb2).run(p_tr, tmp_path / f"tr_{policy}")
        else:
            res_m = SweepEngine(sb2, thermal_backend=mb2).run(p_tr, tmp_path / f"tr_{policy}")
            rec_m = RunStore.recover(res_m.run_dir)
            assert bool(rec_m.dataframe["thermal_drift_ok"].any()) is False


def test_mixed_sim_live_rejected_and_provenance_recorded(tmp_path: Path) -> None:
    plan = _thermal_plan(setpoints_k=(300.0,))
    _s, _m, _st, _mt, sb_sim, mb_sim = _coupled_backends(initial_temp_k=300.0)
    mb_live_uri = Model335Backend("GPIB0::12::INSTR")

    with pytest.raises(SafetyViolationError, match="mixed live and simulated"):
        SweepEngine(sb_sim, thermal_backend=mb_live_uri).run(plan, tmp_path / "mix1")

    plan_path = tmp_path / "cryo_plan.json"
    plan_path.write_text(json.dumps(plan.to_dict()), encoding="utf-8")
    assert (
        cli_main(
            [
                "run",
                str(plan_path),
                "--resource",
                "sim://e5270b",
                "--thermal-resource",
                "GPIB0::12::INSTR",
                "--out-dir",
                str(tmp_path / "cli_mix"),
            ]
        )
        == 2
    )

    res = SweepEngine(sb_sim, thermal_backend=mb_sim).run(plan, tmp_path / "sim_prov")
    rec = RunStore.recover(res.run_dir)
    assert rec.manifest["execution_provenance"]["smu_is_simulated"] is True
    assert rec.manifest["execution_provenance"]["thermal_is_simulated"] is True
    assert rec.manifest["execution_provenance"]["mixed_sim_live"] is False
    assert rec.manifest["thermal"]["is_simulated"] is True


def test_thermal_abort_before_blocking_callback_persists_and_cli_surfaces_failure(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import time

    # 1. Non-vacuously prove disable_heater runs WHILE an on_chunk callback is still blocked!
    plan_2c = _thermal_plan(setpoints_k=(120.0, 125.0), abort_policy="disable_heater")
    _s, m, _st, _mt, sb, mb = _coupled_backends(initial_temp_k=120.0)
    tok = CancellationToken()
    cb_entered = threading.Event()
    release_cb = threading.Event()
    heater_disabled_while_blocked = {"ok": False}

    def _blocking_chunk(_ch) -> None:
        cb_entered.set()
        assert release_cb.wait(timeout=4.0)

    def _abort_and_wait_for_heater_off() -> None:
        if not cb_entered.wait(timeout=4.0):
            return
        tok.request_active_abort("stop while cb blocked")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if m.loops[1].heater_range == 0:
                heater_disabled_while_blocked["ok"] = True
                break
            time.sleep(0.01)
        release_cb.set()

    watcher = threading.Thread(target=_abort_and_wait_for_heater_off, daemon=True)
    watcher.start()
    try:
        with pytest.raises(MeasurementAbortedError) as exc_info:
            SweepEngine(sb, thermal_backend=mb).run(
                plan_2c,
                tmp_path / "cb_abort",
                cancel_token=tok,
                on_chunk=_blocking_chunk,
            )
    finally:
        release_cb.set()
        watcher.join(timeout=5.0)
    assert cb_entered.is_set()
    assert heater_disabled_while_blocked["ok"] is True
    assert m.loops[1].heater_range == 0
    assert exc_info.value.shutdown_report is not None
    assert exc_info.value.shutdown_report.confirmed_safe is True
    assert exc_info.value.run_dir is not None
    rec = RunStore.recover(exc_info.value.run_dir)
    assert rec.status["thermal_shutdown_report"]["policy"] == "disable_heater"
    assert rec.status["thermal_shutdown_report"]["confirmed"] is True

    # 2. Failed heater confirmation surfaces in CLI with exit code 2 (not 130!) on a user-aborted
    #    MeasurementAbortedError run even when electrical shutdown IS confirmed_safe=True.
    plan = _thermal_plan(setpoints_k=(120.0,), abort_policy="disable_heater")
    plan_path = tmp_path / "fail_th_sd.json"
    plan_path.write_text(json.dumps(plan.to_dict()), encoding="utf-8")
    orig_apply = Model335Backend.apply_abort_policy

    def _fail_apply(self, *args, **kwargs):
        from pyvar3.instruments.model335 import ThermalShutdownReport

        return ThermalShutdownReport(
            policy="disable_heater",
            action_taken="failed",
            confirmed=False,
            errors=("Simulated Model 335 bus failure during RANGE 1,0",),
        )

    monkeypatch.setattr(Model335Backend, "apply_abort_policy", _fail_apply)
    orig_exec = E5270BBackend.execute_inner_sweep

    def _abort_sweep(self, *args, cancel_token=None, **kwargs):
        if cancel_token is not None:
            cancel_token.request_active_abort("cli abort test")
        return orig_exec(self, *args, cancel_token=cancel_token, **kwargs)

    monkeypatch.setattr(E5270BBackend, "execute_inner_sweep", _abort_sweep)
    rc = cli_main(
        [
            "run",
            str(plan_path),
            "--resource",
            "sim://e5270b",
            "--thermal-resource",
            "sim://model335-fast",
            "--out-dir",
            str(tmp_path / "cli_th_fail"),
        ]
    )
    monkeypatch.setattr(Model335Backend, "apply_abort_policy", orig_apply)
    monkeypatch.setattr(E5270BBackend, "execute_inner_sweep", orig_exec)
    err_text = capsys.readouterr().err
    assert rc == 2
    assert "Cryostat/thermal abort action" in err_text
    assert "NOT confirmed" in err_text
    cli_runs = [p for p in (tmp_path / "cli_th_fail").iterdir() if p.is_dir()]
    assert len(cli_runs) == 1
    cli_rec = RunStore.recover(cli_runs[0])
    assert cli_rec.status["shutdown_report"]["confirmed_safe"] is True
    assert cli_rec.status["thermal_shutdown_report"]["confirmed"] is False


def test_concurrent_runs_sharing_thermal_backend_rejected(tmp_path: Path) -> None:
    plan = _thermal_plan(setpoints_k=(300.0,))
    _s1, _m1, _st1, _mt1, sb1, mb = _coupled_backends(
        initial_temp_k=300.0, smu_step_delay_s=0.05
    )
    _s2, _m2, _st2, _mt2, sb2, _mb2 = _coupled_backends(initial_temp_k=300.0)
    entered = threading.Event()
    release = threading.Event()
    orig_exec = sb1.execute_inner_sweep

    def _hold(*args, **kwargs):
        entered.set()
        release.wait(timeout=3.0)
        return orig_exec(*args, **kwargs)

    sb1.execute_inner_sweep = _hold  # type: ignore[method-assign]
    errors: list[Exception] = []

    def _run1() -> None:
        try:
            SweepEngine(sb1, thermal_backend=mb).run(plan, tmp_path / "r1")
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_run1)
    t1.start()
    try:
        assert entered.wait(timeout=3.0)
        with pytest.raises(ResourceBusyError):
            SweepEngine(sb2, thermal_backend=mb).run(plan, tmp_path / "r2")
    finally:
        release.set()
        t1.join(timeout=5.0)
    assert not errors


def test_startup_cancel_and_ignored_setpoint_prevent_range_enable(tmp_path: Path) -> None:
    plan = ExperimentPlan.from_dict(
        {
            **_thermal_plan(setpoints_k=(250.0,), abort_policy="hold_current").to_dict(),
            "thermal": {
                **_thermal_plan(setpoints_k=(250.0,), abort_policy="hold_current").to_dict()[
                    "thermal"
                ],
                "ramp_rate_k_per_min": 5.0,
                "heater_range": 2,
            },
        }
    )
    # 1. Ignored SETP fails before RANGE enables heat.
    _s1, m1, _st1, mt1, sb1, mb1 = _coupled_backends(initial_temp_k=300.0)
    m1.loops[1].heater_range = 0
    orig_mw = mt1.write

    def _drop_setp(cmd: str) -> None:
        if cmd.strip().startswith("SETP "):
            return
        orig_mw(cmd)

    mt1.write = _drop_setp  # type: ignore[method-assign]
    with pytest.raises(ThermalFaultError, match="setpoint write was not confirmed"):
        SweepEngine(sb1, thermal_backend=mb1).run(plan, tmp_path / "drop_setp")
    assert not any(c.startswith("RANGE ") for op, c in mt1.history if op == "WRITE")
    assert m1.loops[1].heater_range == 0

    # 2. Cancellation triggered during SETP prevents RANGE from enabling heat.
    _s2, m2, _st2, mt2, sb2, mb2 = _coupled_backends(initial_temp_k=300.0)
    m2.loops[1].heater_range = 0
    tok = CancellationToken()
    orig_mw2 = mt2.write

    def _cancel_on_setp(cmd: str) -> None:
        orig_mw2(cmd)
        if cmd.strip().startswith("SETP "):
            tok.request_active_abort("cancel between setp and range")

    mt2.write = _cancel_on_setp  # type: ignore[method-assign]
    with pytest.raises(MeasurementAbortedError):
        SweepEngine(sb2, thermal_backend=mb2).run(
            plan, tmp_path / "cancel_setp", cancel_token=tok
        )
    assert not any(c.startswith("RANGE ") for op, c in mt2.history if op == "WRITE")
    assert m2.loops[1].heater_range == 0


def test_in_flight_heater_fault_wakes_blocked_sweep_and_leaves_caller_token_clean(
    tmp_path: Path,
) -> None:
    plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    _s, m, _st, _mt, sb, mb = _coupled_backends(initial_temp_k=300.0, smu_step_delay_s=0.1)
    caller_tok = CancellationToken()
    orig_exec = sb.execute_inner_sweep
    saw_run_abort = {"ok": False}

    def _watch_and_inject(schema, *, cancel_token=None, **kwargs):
        # Inject heater SHORT while sweep is in flight; confirm run-local token wakes!
        assert cancel_token is not None and cancel_token is not caller_tok
        m.set_heater_status(1, HeaterStatus.SHORT)
        assert cancel_token.wait(timeout_s=3.0)
        saw_run_abort["ok"] = True
        return orig_exec(schema, cancel_token=cancel_token, **kwargs)

    sb.execute_inner_sweep = _watch_and_inject  # type: ignore[method-assign]
    with pytest.raises(ThermalFaultError, match="SHORT"):
        SweepEngine(sb, thermal_backend=mb).run(
            plan, tmp_path / "in_flight_fault", cancel_token=caller_tok
        )
    assert saw_run_abort["ok"] is True
    assert caller_tok.is_cancelled is False
    assert m.loops[1].heater_range == 0


def test_alarm_policy_thermal_before_blocked_store_and_interrupt_retry(
    tmp_path: Path, monkeypatch
) -> None:
    import time

    # 1. Active ALARMST? alarm fails controlled sweep; monitor_only + mark_invalid marks row.
    p_ctrl = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    _sa, ma, _sta, _mta, sba, mba = _coupled_backends(initial_temp_k=300.0)
    ma.set_alarm_status("A", high=True, low=False)
    with pytest.raises(ThermalFaultError, match="alarm"):
        SweepEngine(sba, thermal_backend=mba).run(p_ctrl, tmp_path / "alarm_fail")

    p_mon = _thermal_plan(
        mode="monitor_only", missing_policy="mark_invalid", drift_policy="mark_invalid"
    )
    _sm, mm, _stm, _mtm, sbm, mbm = _coupled_backends(initial_temp_k=300.0)
    mm.set_alarm_status("A", high=True, low=False)
    res_mon = SweepEngine(sbm, thermal_backend=mbm).run(p_mon, tmp_path / "alarm_mon")
    rec_mon = RunStore.recover(res_mon.run_dir)
    assert bool(rec_mon.dataframe["temp_A_valid"].all()) is True
    assert bool(rec_mon.dataframe["temp_A_alarm_high"].all()) is True
    assert bool(rec_mon.dataframe["thermal_drift_ok"].any()) is False

    # 2. CSV valid-only export drops alarmed/drifted rows, keeps valid monitor_only rows,
    #    and carries typed execution_provenance.
    csv_all = export_derivative_csv(res_mon.run_dir, tmp_path / "mon_all.csv")
    _df_all, meta_all = read_derivative_csv(csv_all)
    assert meta_all["execution_provenance"]["smu_is_simulated"] is True
    assert meta_all["execution_provenance"]["thermal_is_simulated"] is True
    assert meta_all["execution_provenance"]["mixed_sim_live"] is False
    csv_filt = export_derivative_csv(
        res_mon.run_dir, tmp_path / "mon_filt.csv", include_invalid=False
    )
    df_filt, _ = read_derivative_csv(csv_filt)
    assert len(df_filt) == 0

    mm2 = _coupled_backends(initial_temp_k=300.0)
    res_mon_ok = SweepEngine(mm2[4], thermal_backend=mm2[5]).run(p_mon, tmp_path / "mon_ok")
    csv_mon_ok = export_derivative_csv(
        res_mon_ok.run_dir, tmp_path / "mon_ok_filt.csv", include_invalid=False
    )
    df_mon_ok, _ = read_derivative_csv(csv_mon_ok)
    assert len(df_mon_ok) > 0
    assert bool(df_mon_ok["thermal_stabilized"].any()) is False

    # 3. Terminal abort applies disable_heater BEFORE blocked RunStore.commit_chunk returns.
    p_blk = _thermal_plan(setpoints_k=(120.0,), abort_policy="disable_heater")
    _sb, mb, _stb, _mtb, sb_b, mb_b = _coupled_backends(
        initial_temp_k=120.0, smu_step_delay_s=0.05
    )
    tok_b = CancellationToken()
    commit_entered = threading.Event()
    release_commit = threading.Event()
    heater_off_during_commit = {"ok": False}
    orig_commit = RunStore.commit_chunk

    def _blocked_commit(self, chunk):
        commit_entered.set()
        release_commit.wait(timeout=4.0)
        return orig_commit(self, chunk)

    def _wait_heater_off() -> None:
        if not commit_entered.wait(timeout=4.0):
            return
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if mb.loops[1].heater_range == 0:
                heater_off_during_commit["ok"] = True
                break
            time.sleep(0.01)
        release_commit.set()

    monkeypatch.setattr(RunStore, "commit_chunk", _blocked_commit)
    wt = threading.Thread(target=_wait_heater_off, daemon=True)
    wt.start()
    try:
        with pytest.raises(MeasurementAbortedError) as ab_exc:
            SweepEngine(sb_b, thermal_backend=mb_b).run(
                p_blk,
                tmp_path / "blocked_store",
                cancel_token=tok_b,
                on_xe_in_flight=lambda: tok_b.request_active_abort("abort before commit"),
            )
    finally:
        release_commit.set()
        wt.join(timeout=5.0)
        monkeypatch.setattr(RunStore, "commit_chunk", orig_commit)
    assert heater_off_during_commit["ok"] is True
    assert mb.loops[1].heater_range == 0
    # Salvaged partial curve must NOT default to thermal_drift_ok=True.
    assert ab_exc.value.run_dir is not None
    rec_ab = RunStore.recover(ab_exc.value.run_dir)
    if len(rec_ab.dataframe) > 0:
        assert bool(rec_ab.dataframe["thermal_drift_ok"].any()) is False

    # 4. KeyboardInterrupt inside apply_abort_policy triggers retry & keeps report non-None.
    _si, mi, _sti, _mti, sb_i, mb_i = _coupled_backends(
        initial_temp_k=120.0, smu_step_delay_s=0.05
    )
    tok_i = CancellationToken()
    orig_apply = mb_i.apply_abort_policy
    apply_calls = {"n": 0}

    def _interrupt_once(*args, **kwargs):
        apply_calls["n"] += 1
        if apply_calls["n"] == 1:
            raise KeyboardInterrupt("simulated interrupt mid-policy")
        return orig_apply(*args, **kwargs)

    mb_i.apply_abort_policy = _interrupt_once  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt) as ki_exc:
        SweepEngine(sb_i, thermal_backend=mb_i).run(
            p_blk,
            tmp_path / "ki_retry",
            cancel_token=tok_i,
            on_xe_in_flight=lambda: tok_i.request_active_abort("abort with ki"),
        )
    assert apply_calls["n"] >= 2
    th_rep_ki = getattr(ki_exc.value, "thermal_shutdown_report", None)
    assert th_rep_ki is not None
    assert th_rep_ki.confirmed is True
    assert mi.loops[1].heater_range == 0

    # 5. Non-bool allow_mixed_sim_live rejected before opening resources.
    with pytest.raises(ValueError, match="bool"):
        SweepEngine(sb_i, thermal_backend=mb_i).run(
            p_blk,
            tmp_path / "bad_bool",
            allow_mixed_sim_live="false",  # type: ignore[arg-type]
        )


def test_rereview_unusable_startup_feedback_and_zero_ramp_block_heat(
    tmp_path: Path, monkeypatch
) -> None:
    from pyvar3.instruments.model335 import ThermalMonitor

    plan = ExperimentPlan.from_dict(
        {
            **_thermal_plan(setpoints_k=(250.0,), abort_policy="hold_current").to_dict(),
            "thermal": {
                **_thermal_plan(setpoints_k=(250.0,), abort_policy="hold_current").to_dict()[
                    "thermal"
                ],
                "ramp_rate_k_per_min": 0.1,
                "heater_range": 2,
            },
        }
    )

    # 1a. Invalid sensor status (no alarm) blocks SETP/RAMP/nonzero RANGE.
    _s1, m1, _st1, mt1, sb1, mb1 = _coupled_backends(initial_temp_k=300.0)
    m1.loops[1].heater_range = 0
    m1.inputs["A"].rdgst = 1
    with pytest.raises(ThermalFaultError, match="invalid"):
        SweepEngine(sb1, thermal_backend=mb1).run(plan, tmp_path / "invalid_startup")
    assert not any(
        c.startswith(("RAMP ", "SETP ", "RANGE ")) for op, c in mt1.history if op == "WRITE"
    )
    assert m1.loops[1].heater_range == 0

    # 1b. Startup snapshot timeout blocks energizing writes.
    _s2, m2, _st2, mt2, sb2, mb2 = _coupled_backends(initial_temp_k=300.0)
    m2.loops[1].heater_range = 0
    orig_wait = ThermalMonitor.wait_for_fresh_snapshot
    monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", lambda *a, **kw: None)
    with pytest.raises(ThermalFaultError, match="No fresh Model 335 snapshot"):
        SweepEngine(sb2, thermal_backend=mb2).run(plan, tmp_path / "timeout_startup")
    monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", orig_wait)
    assert not any(
        c.startswith(("RAMP ", "SETP ", "RANGE ")) for op, c in mt2.history if op == "WRITE"
    )

    # 1c. monitor_only with missing_data_policy="mark_invalid" still runs cleanly on invalid sensor.
    p_mon = _thermal_plan(
        mode="monitor_only", missing_policy="mark_invalid", drift_policy="mark_invalid"
    )
    _sm, mm, _stm, _mtm, sbm, mbm = _coupled_backends(initial_temp_k=300.0)
    mm.inputs["A"].rdgst = 1
    res_mon = SweepEngine(sbm, thermal_backend=mbm).run(p_mon, tmp_path / "mon_flag_inv")
    assert res_mon.final_state == "COMPLETED"

    # 3. RAMP? returning 1,0 for 0.1 K/min fails before SETP or nonzero RANGE.
    _s3, m3, _st3, mt3, sb3, mb3 = _coupled_backends(initial_temp_k=300.0)
    m3.loops[1].heater_range = 0
    orig_mq = mt3.query

    def _zero_ramp_q(cmd: str) -> str:
        if cmd.strip() == "RAMP? 1":
            return "1,0\r\n"
        return orig_mq(cmd)

    mt3.query = _zero_ramp_q  # type: ignore[method-assign]
    with pytest.raises(ThermalFaultError, match="ramp write was not confirmed"):
        SweepEngine(sb3, thermal_backend=mb3).run(plan, tmp_path / "zero_ramp_e2e")
    assert not any(
        c.startswith(("SETP ", "RANGE ")) for op, c in mt3.history if op == "WRITE"
    )
    assert m3.loops[1].heater_range == 0


def test_rereview_final_curve_commit_and_observer_abort_responsiveness(
    tmp_path: Path, monkeypatch
) -> None:
    import time

    from pyvar3.instruments.model335 import ThermalMonitor

    plan = _thermal_plan(setpoints_k=(120.0,), abort_policy="disable_heater")

    # 2a. Normal final curve: block RunStore.commit_chunk, then request abort.
    _s1, m1, _st1, _mt1, sb1, mb1 = _coupled_backends(initial_temp_k=120.0)
    tok1 = CancellationToken()
    entered1 = threading.Event()
    release1 = threading.Event()
    off_before_release1 = {"ok": False}
    orig_commit = RunStore.commit_chunk

    def _blk_commit(self, chunk):
        entered1.set()
        release1.wait(timeout=4.0)
        return orig_commit(self, chunk)

    def _abort_and_wait1() -> None:
        if not entered1.wait(timeout=4.0):
            return
        tok1.request_active_abort("abort during final commit")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if m1.loops[1].heater_range == 0:
                off_before_release1["ok"] = True
                break
            time.sleep(0.01)
        release1.set()

    monkeypatch.setattr(RunStore, "commit_chunk", _blk_commit)
    t1 = threading.Thread(target=_abort_and_wait1, daemon=True)
    t1.start()
    try:
        with pytest.raises(MeasurementAbortedError):
            SweepEngine(sb1, thermal_backend=mb1).run(
                plan, tmp_path / "final_commit_blk", cancel_token=tok1
            )
    finally:
        release1.set()
        t1.join(timeout=5.0)
        monkeypatch.setattr(RunStore, "commit_chunk", orig_commit)
    assert off_before_release1["ok"] is True
    assert m1.loops[1].heater_range == 0

    # 2b. Normal final curve: block on_chunk callback, then request abort.
    _s2, m2, _st2, _mt2, sb2, mb2 = _coupled_backends(initial_temp_k=120.0)
    tok2 = CancellationToken()
    entered2 = threading.Event()
    release2 = threading.Event()
    off_before_release2 = {"ok": False}

    def _blk_chunk(_chunk) -> None:
        entered2.set()
        release2.wait(timeout=4.0)

    def _abort_and_wait2() -> None:
        if not entered2.wait(timeout=4.0):
            return
        tok2.request_active_abort("abort during final on_chunk")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if m2.loops[1].heater_range == 0:
                off_before_release2["ok"] = True
                break
            time.sleep(0.01)
        release2.set()

    t2 = threading.Thread(target=_abort_and_wait2, daemon=True)
    t2.start()
    try:
        with pytest.raises(MeasurementAbortedError):
            SweepEngine(sb2, thermal_backend=mb2).run(
                plan,
                tmp_path / "final_observer_blk",
                cancel_token=tok2,
                on_chunk=_blk_chunk,
            )
    finally:
        release2.set()
        t2.join(timeout=5.0)
    assert off_before_release2["ok"] is True
    assert m2.loops[1].heater_range == 0

    # 2c. Fault arriving just before monitor stop in finally still triggers abort policy.
    _s3, m3, _st3, _mt3, sb3, mb3 = _coupled_backends(initial_temp_k=120.0)
    orig_stop = ThermalMonitor.stop
    injected = {"done": False}

    def _stop_with_late_fault(self, timeout_s: float = 5.0) -> None:
        if not injected["done"]:
            injected["done"] = True
            m3.set_alarm_status("A", high=True, low=False)
            if self._on_snapshot is not None:
                snap = self.backend.poll_once(
                    monitor_channels=self.monitor_channels,
                    control_loop=self.control_loop,
                    sensor_labels=self.sensor_labels,
                )
                self._on_snapshot(snap)
        orig_stop(self, timeout_s=timeout_s)

    monkeypatch.setattr(ThermalMonitor, "stop", _stop_with_late_fault)
    try:
        with pytest.raises(ThermalFaultError, match="alarm"):
            SweepEngine(sb3, thermal_backend=mb3).run(plan, tmp_path / "late_fault_finally")
    finally:
        monkeypatch.setattr(ThermalMonitor, "stop", orig_stop)
    assert m3.loops[1].heater_range == 0


def test_rereview_partial_poll_alarm_aborts_blocked_sweep(tmp_path: Path) -> None:
    plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    _s, m, _st, mt, sb, mb = _coupled_backends(initial_temp_k=300.0, smu_step_delay_s=0.1)
    orig_mq = mt.query
    fail_b = {"active": False}

    def _alarm_then_timeout(cmd: str) -> str:
        if fail_b["active"] and cmd.strip() == "KRDG? B":
            raise TimeoutError("mocked timeout after ALARMST? A")
        return orig_mq(cmd)

    mt.query = _alarm_then_timeout  # type: ignore[method-assign]
    orig_exec = sb.execute_inner_sweep
    saw_abort = {"ok": False}

    def _inject_partial_poll_alarm(schema, *, cancel_token=None, **kwargs):
        assert cancel_token is not None
        m.set_alarm_status("A", high=True, low=False)
        fail_b["active"] = True
        assert cancel_token.wait(timeout_s=3.0)
        saw_abort["ok"] = True
        return orig_exec(schema, cancel_token=cancel_token, **kwargs)

    sb.execute_inner_sweep = _inject_partial_poll_alarm  # type: ignore[method-assign]
    with pytest.raises(ThermalFaultError, match="alarm"):
        SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / "partial_poll_alarm")
    assert saw_abort["ok"] is True
    assert m.loops[1].heater_range == 0


def test_rereview_pre_alarm_schema_v2_recovery_and_export(tmp_path: Path) -> None:
    import csv
    import hashlib
    import io

    import pandas as pd

    from pyvar3.storage.dataframe import _thermal_row_fields

    # Missing/comm-error rows yield pd.NA (unknown), never fabricated False.
    miss_fields = _thermal_row_fields(("A",), None)
    assert pd.isna(miss_fields["temp_A_alarm_high"])
    assert pd.isna(miss_fields["temp_A_alarm_low"])

    # Build a valid monitor_only thermal run, then convert it into an intact pre-alarm archive.
    p_mon = _thermal_plan(
        mode="monitor_only", missing_policy="mark_invalid", drift_policy="mark_invalid"
    )
    _sm, _mm, _stm, _mtm, sbm, mbm = _coupled_backends(initial_temp_k=300.0)
    res = SweepEngine(sbm, thermal_backend=mbm).run(p_mon, tmp_path / "pre_alarm_run")
    run_dir = res.run_dir

    data_csv = run_dir / "data.csv"
    with data_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) >= 2
    header = rows[0]
    keep_idx = [
        idx for idx, col in enumerate(header) if not col.endswith(("_alarm_high", "_alarm_low"))
    ]
    assert len(keep_idx) < len(header)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for row in rows:
        writer.writerow([row[idx] for idx in keep_idx])
    new_csv_bytes = buf.getvalue().encode("utf-8")
    data_csv.write_bytes(new_csv_bytes)

    # Chunk 0's csv_sha256 covers the full serialized chunk text (including header).
    chunks_path = run_dir / "chunks.jsonl"
    recs = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 1
    recs[0]["csv_sha256"] = hashlib.sha256(new_csv_bytes).hexdigest()
    for ch_rec in recs[0]["thermal"]["readings"].values():
        ch_rec.pop("alarm_high", None)
        ch_rec.pop("alarm_low", None)
        ch_rec.pop("alarm_active", None)
    chunks_path.write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8"
    )

    rec = RunStore.recover(run_dir)
    assert rec.is_clean is True, f"Unexpected errors: {rec.integrity_errors}"
    assert "temp_A_alarm_high" not in rec.dataframe.columns

    # Rebuilding from raw emits pd.NA (unknown) with nullable boolean dtype, never False.
    from pyvar3.storage.run_store import _build_recovery_spec, _rebuild_single_chunk_from_raw

    spec = _build_recovery_spec(rec.manifest)
    assert spec is not None
    rebuilt_df, r_errs = _rebuild_single_chunk_from_raw(
        recs[0], run_dir / recs[0]["raw_file"], spec
    )
    assert not r_errs and rebuilt_df is not None
    assert str(rebuilt_df["temp_A_alarm_high"].dtype) == "boolean"
    assert bool(rebuilt_df["temp_A_alarm_high"].isna().all()) is True
    assert bool(rebuilt_df["temp_A_alarm_low"].isna().all()) is True

    # Valid-only export fails closed on missing alarm validity by default, passes with opt-in.
    csv_closed = export_derivative_csv(
        run_dir, tmp_path / "legacy_closed.csv", include_invalid=False
    )
    df_closed, _ = read_derivative_csv(csv_closed)
    assert len(df_closed) == 0

    csv_opt_in = export_derivative_csv(
        run_dir,
        tmp_path / "legacy_opt_in.csv",
        include_invalid=False,
        allow_unverified_legacy_validity=True,
    )
    df_opt_in, _ = read_derivative_csv(csv_opt_in)
    assert len(df_opt_in) == len(rows) - 1


def test_rereview_blocked_pre_observer_checkpoint_aborts_heater_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    for case in ("cancel", "alarm"):
        plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
        _s, m, _st, _mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
        m.loops[1].heater_range = 2
        tok = CancellationToken()

        ckpt_entered = threading.Event()
        release_ckpt = threading.Event()
        state: dict[str, object] = {"heater_off_while_blocked": False, "armed": True}
        orig_ckpt = RunStore.checkpoint_shutdown

        def _blocking_ckpt(
            self_store,
            *args,
            _entered=ckpt_entered,
            _release=release_ckpt,
            _st=state,
            **kwargs,
        ):
            if _st["armed"]:
                _st["armed"] = False
                _entered.set()
                _release.wait(timeout=5.0)
            return orig_ckpt(self_store, *args, **kwargs)

        monkeypatch.setattr(RunStore, "checkpoint_shutdown", _blocking_ckpt)

        def _trigger(
            _case=case,
            _m=m,
            _tok=tok,
            _entered=ckpt_entered,
            _release=release_ckpt,
            _st=state,
        ):
            if not _entered.wait(timeout=5.0):
                return
            try:
                if _case == "cancel":
                    _tok.request_active_abort()
                else:
                    _m.set_alarm_status("A", high=True, low=False)
                deadline = time.monotonic() + 3.0
                while _m.loops[1].heater_range != 0 and time.monotonic() < deadline:
                    time.sleep(0.01)
                _st["heater_off_while_blocked"] = _m.loops[1].heater_range == 0
            finally:
                _release.set()

        trig_th = threading.Thread(target=_trigger, daemon=True)
        trig_th.start()
        try:
            if case == "cancel":
                with pytest.raises(MeasurementAbortedError):
                    SweepEngine(sb, thermal_backend=mb).run(
                        plan,
                        tmp_path / f"ckpt_{case}",
                        cancel_token=tok,
                        on_chunk=lambda _c: None,
                    )
            else:
                with pytest.raises(ThermalFaultError, match="alarm"):
                    SweepEngine(sb, thermal_backend=mb).run(
                        plan,
                        tmp_path / f"ckpt_{case}",
                        cancel_token=tok,
                        on_chunk=lambda _c: None,
                    )
        finally:
            release_ckpt.set()
            trig_th.join(timeout=3.0)
            monkeypatch.setattr(RunStore, "checkpoint_shutdown", orig_ckpt)

        assert state["heater_off_while_blocked"] is True, f"Failed for case={case}"
        assert m.loops[1].heater_range == 0


def test_rereview_direct_api_sigint_during_blocked_terminal_commit_aborts_heater(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal
    import sys
    import time

    plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    _s, m, _st, _mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    m.loops[1].heater_range = 2

    commit_entered = threading.Event()
    release_commit = threading.Event()
    state: dict[str, object] = {"heater_off_while_blocked": False, "saw_deferred": False}
    orig_commit = RunStore.commit_chunk

    def _blocking_commit(self_store, chunk):
        commit_entered.set()
        release_commit.wait(timeout=5.0)
        return orig_commit(self_store, chunk)

    monkeypatch.setattr(RunStore, "commit_chunk", _blocking_commit)
    prev_sig = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)

    def _send_sigint() -> None:
        if not commit_entered.wait(timeout=5.0):
            return
        try:
            deadline_h = time.monotonic() + 2.0
            cur_h = signal.getsignal(signal.SIGINT)
            while cur_h is signal.default_int_handler and time.monotonic() < deadline_h:
                time.sleep(0.005)
                cur_h = signal.getsignal(signal.SIGINT)
            if cur_h is not signal.default_int_handler and callable(cur_h):
                state["saw_deferred"] = True
                if sys.platform == "win32":
                    cur_h(signal.SIGINT, None)
                else:
                    signal.raise_signal(signal.SIGINT)
            deadline = time.monotonic() + 3.0
            while m.loops[1].heater_range != 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            state["heater_off_while_blocked"] = m.loops[1].heater_range == 0
        finally:
            release_commit.set()

    sig_th = threading.Thread(target=_send_sigint, daemon=True)
    sig_th.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / "sigint_terminal_commit")
    finally:
        release_commit.set()
        sig_th.join(timeout=3.0)
        signal.signal(signal.SIGINT, prev_sig)
        monkeypatch.setattr(RunStore, "commit_chunk", orig_commit)

    assert state["saw_deferred"] is True
    assert state["heater_off_while_blocked"] is True
    assert m.loops[1].heater_range == 0


def test_rereview_per_channel_sensor_timestamp_continuity(tmp_path: Path) -> None:
    import time
    from dataclasses import replace as dc_replace

    from pyvar3.engine.sweep_engine import _evaluate_thermal_window
    from pyvar3.exceptions import ThermalStaleReadingError
    from pyvar3.instruments.model335 import ThermalReading, ThermalSnapshot
    from pyvar3.instruments.model335_commands import ThermalReadingStatusFlag

    plan_fail = _thermal_plan(
        setpoints_k=(300.0,),
        max_chunk_sample_age_s=1.0,
        missing_policy="fail",
        abort_policy="disable_heater",
    )
    assert plan_fail.thermal is not None
    th_cfg = plan_fail.thermal

    def _mk_snap(seq: int, t_a: float, t_b: float, cap_t: float) -> ThermalSnapshot:
        return ThermalSnapshot(
            captured_utc="2026-12-21T00:00:00+00:00",
            captured_monotonic_s=cap_t,
            sequence_id=seq,
            readings={
                "A": ThermalReading(
                    channel="A",
                    sensor_label="sensor_A",
                    temperature_k=300.0,
                    raw_status_code=0,
                    status_flags=ThermalReadingStatusFlag.NONE,
                    is_valid=True,
                    units="K",
                    timestamp_utc="2026-12-21T00:00:00+00:00",
                    monotonic_s=t_a,
                    sequence_id=seq,
                ),
                "B": ThermalReading(
                    channel="B",
                    sensor_label="sensor_B",
                    temperature_k=300.0,
                    raw_status_code=0,
                    status_flags=ThermalReadingStatusFlag.NONE,
                    is_valid=True,
                    units="K",
                    timestamp_utc="2026-12-21T00:00:00+00:00",
                    monotonic_s=t_b,
                    sequence_id=seq,
                ),
            },
            control_loop=1,
            control_channel="A",
            setpoint_value=300.0,
            setpoint_units="K",
            ramp_enabled=False,
            ramp_rate_k_per_min=0.0,
            is_ramping=False,
            heater_range=1,
            heater_output_pct=10.0,
            heater_status=HeaterStatus.NO_ERROR,
            comm_ok=True,
            last_error=None,
            consecutive_comm_errors=0,
        )

    # Poll completion gap is 0.45s (<= 1.0s), yet sensor A gap is 1.25s (> 1.0s).
    res_a = _evaluate_thermal_window(
        (_mk_snap(2, 1.25, 1.30, 1.35),),
        pre_snap=_mk_snap(1, 0.0, 0.1, 0.9),
        overflowed=False,
        th=th_cfg,
        setpoint_k=300.0,
        post_now_s=1.40,
    )
    assert res_a.fresh_and_valid is False
    assert res_a.is_stale is True
    assert "Sensor A" in (res_a.reason or "")

    # Gap strictly on non-control monitored channel B must also fail.
    res_b = _evaluate_thermal_window(
        (_mk_snap(2, 0.5, 1.25, 1.30),),
        pre_snap=_mk_snap(1, 0.0, 0.0, 0.9),
        overflowed=False,
        th=th_cfg,
        setpoint_k=300.0,
        post_now_s=1.35,
    )
    assert res_b.fresh_and_valid is False
    assert res_b.is_stale is True
    assert "Sensor B" in (res_b.reason or "")

    # Full SweepEngine regression with skewed pre-sweep reading timestamp vs captured time.
    _s, m, _st, _mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    orig_poll = mb.poll_once
    orig_cfg = sb.configure_sweep
    orig_exec = sb.execute_inner_sweep
    skew = {"skew_next": False, "shifted_once": False, "hold_next": False}
    skew_done = threading.Event()
    release_next_poll = threading.Event()
    from pyvar3.engine import sweep_engine as se_mod

    orig_wait_stab = se_mod.wait_for_stabilization
    active_monitor_holder: list[object] = []

    def _capture_monitor(monitor, *args, **kwargs):
        active_monitor_holder.append(monitor)
        return orig_wait_stab(monitor, *args, **kwargs)

    def _skewed_poll(*args, **kwargs):
        if skew["hold_next"]:
            skew["hold_next"] = False
            release_next_poll.wait(timeout=3.0)
        snap = orig_poll(*args, **kwargs)
        if skew["skew_next"] and not skew["shifted_once"]:
            skew["shifted_once"] = True
            skew["skew_next"] = False
            skew["hold_next"] = True
            shifted = dict(snap.readings)
            shifted["A"] = dc_replace(
                shifted["A"], monotonic_s=shifted["A"].monotonic_s - 0.75
            )
            skew_done.set()
            return dc_replace(snap, readings=shifted)
        return snap

    def _cfg_then_skew(*args, **kwargs):
        res = orig_cfg(*args, **kwargs)
        skew["skew_next"] = True
        assert skew_done.wait(timeout=3.0)
        # Wait briefly so the shifted snapshot is published to the monitor cache.
        if active_monitor_holder:
            mon = active_monitor_holder[0]
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                latest = mon.get_latest_snapshot()  # type: ignore[attr-defined]
                if (
                    latest is not None
                    and latest.readings.get("A") is not None
                    and (latest.captured_monotonic_s - latest.readings["A"].monotonic_s) >= 0.65
                ):
                    break
                time.sleep(0.005)
        return res

    def _exec_with_delay(schema, *, cancel_token=None, **kwargs):
        pre_seq = 0
        if active_monitor_holder:
            latest = active_monitor_holder[0].get_latest_snapshot()  # type: ignore[attr-defined]
            pre_seq = latest.sequence_id if latest is not None else 0
        time.sleep(0.35)
        release_next_poll.set()
        if active_monitor_holder:
            active_monitor_holder[0].wait_for_fresh_snapshot(  # type: ignore[attr-defined]
                after_sequence_id=pre_seq, timeout_s=2.0
            )
        return orig_exec(schema, cancel_token=cancel_token, **kwargs)

    mb.poll_once = _skewed_poll  # type: ignore[method-assign]
    sb.configure_sweep = _cfg_then_skew  # type: ignore[method-assign]
    sb.execute_inner_sweep = _exec_with_delay  # type: ignore[method-assign]
    se_mod.wait_for_stabilization = _capture_monitor  # type: ignore[assignment]
    try:
        with pytest.raises(ThermalStaleReadingError, match="Sensor A sampling gap"):
            SweepEngine(sb, thermal_backend=mb).run(plan_fail, tmp_path / "sensor_gap_fail")
    finally:
        release_next_poll.set()
        se_mod.wait_for_stabilization = orig_wait_stab  # type: ignore[assignment]
        mb.poll_once = orig_poll  # type: ignore[method-assign]
        sb.configure_sweep = orig_cfg  # type: ignore[method-assign]
        sb.execute_inner_sweep = orig_exec  # type: ignore[method-assign]
    assert skew["shifted_once"] is True
    assert m.loops[1].heater_range == 0


@pytest.mark.parametrize("mutation", ("remap_input", "celsius_units", "lower_tlimit"))
def test_rereview_live_revalidation_between_temperature_groups(
    tmp_path: Path, mutation: str
) -> None:
    from pyvar3.instruments import model335_commands as mc

    plan = _thermal_plan(setpoints_k=(300.0, 310.0), abort_policy="disable_heater")
    _s, m, _st, mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    mutated = {"done": False}

    def _mutate_between_groups(_chunk) -> None:
        if mutated["done"]:
            return
        mutated["done"] = True
        if mutation == "remap_input":
            m.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.B)
        elif mutation == "celsius_units":
            m.set_input_units("A", mc.InputUnits.CELSIUS)
        elif mutation == "lower_tlimit":
            m.inputs["A"].tlimit_k = 305.0

    # Background poller now queries live OUTMODE?, so remap_input can be caught either by
    # the poller (ThermalFaultError) or by set_setpoint revalidation (ThermalConfigurationError).
    expected_exc: type[Exception] | tuple[type[Exception], ...] = (
        (ThermalConfigurationError, ThermalFaultError)
        if mutation == "remap_input"
        else ThermalConfigurationError
    )
    with pytest.raises(expected_exc):
        SweepEngine(sb, thermal_backend=mb).run(
            plan,
            tmp_path / f"live_reval_{mutation}",
            on_chunk=_mutate_between_groups,
        )
    assert mutated["done"] is True
    assert not any(c.strip().startswith("SETP 1,310") for op, c in mt.history if op == "WRITE")
    assert m.loops[1].setpoint == pytest.approx(300.0)
    assert m.loops[1].heater_range == 0


@pytest.mark.parametrize("failure_kind", ("storage_pre", "sigint_pre", "storage_post"))
def test_rereview_final_seal_failure_applies_thermal_abort_policy(
    tmp_path: Path, monkeypatch, failure_kind: str
) -> None:
    from pyvar3.exceptions import StorageError

    plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    _s, m, _st, _mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    orig_finalize = RunStore.finalize
    injected = {"done": False}
    store_holder: list[RunStore] = []

    def _finalize_hook(self: RunStore, state: str, **kwargs):
        if state == "COMPLETED" and not injected["done"]:
            injected["done"] = True
            store_holder.append(self)
            if failure_kind == "storage_pre":
                assert self.completed_commit_state == "not_committed"
                raise StorageError("simulated pre-commit COMPLETED seal failure")
            if failure_kind == "sigint_pre":
                assert self.completed_commit_state == "not_committed"
                raise KeyboardInterrupt("simulated pre-commit Ctrl-C during seal")
            # storage_post: actually commit COMPLETED, then raise post-commit sync error.
            orig_finalize(self, state, **kwargs)
            assert self.completed_commit_state == "committed"
            raise StorageError("simulated post-commit dir-fsync failure")
        return orig_finalize(self, state, **kwargs)

    monkeypatch.setattr(RunStore, "finalize", _finalize_hook)
    if failure_kind == "sigint_pre":
        with pytest.raises(KeyboardInterrupt) as exc_info:
            SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / f"seal_{failure_kind}")
    else:
        with pytest.raises(StorageError) as exc_info:
            SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / f"seal_{failure_kind}")

    assert injected["done"] is True
    store_dir = store_holder[0].run_dir
    status = json.loads((store_dir / "status.json").read_text(encoding="utf-8"))
    th_rep = getattr(exc_info.value, "thermal_shutdown_report", None)
    assert th_rep is not None

    if failure_kind == "storage_post":
        # Confirmed post-commit success must NOT run failure thermal policy.
        assert getattr(exc_info.value, "final_state", None) == "COMPLETED"
        assert m.loops[1].heater_range != 0
        assert th_rep.action_taken == "completed_hold_current"
        assert th_rep.confirmed is True
        assert status["state"] == "COMPLETED"
    else:
        # Pre-commit seal failure must execute disable_heater and persist FAILED + report.
        assert m.loops[1].heater_range == 0
        assert th_rep.action_taken == "disabled_heater_range_0"
        assert th_rep.confirmed is True
        assert status["state"] == "FAILED"
        assert status["thermal_shutdown_report"]["action_taken"] == "disabled_heater_range_0"
        assert status["thermal_shutdown_report"]["confirmed"] is True


def test_rereview_cancel_during_live_setpoint_validation_blocks_setp_dispatch(
    tmp_path: Path,
) -> None:
    plan = _thermal_plan(setpoints_k=(300.0, 310.0), abort_policy="hold_current")
    _s, m, _st, mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    tok = CancellationToken()
    orig_mq = mt.query
    group1_done = {"ok": False}
    val_paused = threading.Event()
    release_val = threading.Event()
    cancelled_in_val = {"done": False}

    def _on_chunk(_chunk) -> None:
        group1_done["ok"] = True

    def _query_hook(cmd: str) -> str:
        resp = orig_mq(cmd)
        if (
            group1_done["ok"]
            and not cancelled_in_val["done"]
            and cmd.strip() == "INTYPE? A"
        ):
            cancelled_in_val["done"] = True
            val_paused.set()
            assert release_val.wait(timeout=3.0)
        return resp

    mt.query = _query_hook  # type: ignore[method-assign]

    def _canceller() -> None:
        if val_paused.wait(timeout=5.0):
            tok.request_active_abort()
            release_val.set()

    canceller = threading.Thread(target=_canceller, daemon=True)
    canceller.start()
    try:
        with pytest.raises(MeasurementAbortedError):
            SweepEngine(sb, thermal_backend=mb).run(
                plan,
                tmp_path / "cancel_during_live_val",
                cancel_token=tok,
                on_chunk=_on_chunk,
            )
    finally:
        release_val.set()
        canceller.join(timeout=3.0)

    assert cancelled_in_val["done"] is True
    assert not any(c.strip().startswith("SETP 1,310") for op, c in mt.history if op == "WRITE")
    assert m.loops[1].setpoint == pytest.approx(300.0)


def test_rereview_hung_poller_fails_normal_completion_and_applies_abort_policy(
    tmp_path: Path, monkeypatch
) -> None:
    from pyvar3.instruments.model335 import ThermalMonitor

    plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    _s, m, _st, _mt, sb, mb = _coupled_backends(initial_temp_k=300.0)

    orig_stop = ThermalMonitor.stop
    orig_poll = mb.poll_once
    block_armed = {"on": False}
    poll_held = threading.Event()
    release_poll = threading.Event()
    active_monitors: list[ThermalMonitor] = []

    def _fast_stop(self: ThermalMonitor, timeout_s: float = 5.0) -> None:
        active_monitors.append(self)
        return orig_stop(self, timeout_s=min(timeout_s, 0.15))

    def _poll_wrapper(*args, **kwargs):
        # Hold OUTSIDE mb._io_lock so apply_abort_policy can safely disable the heater
        # while the poller thread remains alive and marked stopping.
        if block_armed["on"] and not release_poll.is_set():
            poll_held.set()
            release_poll.wait(timeout=5.0)
        return orig_poll(*args, **kwargs)

    def _on_chunk(_chunk) -> None:
        block_armed["on"] = True
        assert poll_held.wait(timeout=3.0)

    monkeypatch.setattr(ThermalMonitor, "stop", _fast_stop)
    mb.poll_once = _poll_wrapper  # type: ignore[method-assign]
    out_dir = tmp_path / "hung_poller_completion"
    try:
        with pytest.raises(ThermalFaultError, match="failed to stop") as exc_info:
            SweepEngine(sb, thermal_backend=mb).run(plan, out_dir, on_chunk=_on_chunk)
    finally:
        release_poll.set()
        mb.poll_once = orig_poll  # type: ignore[method-assign]
        for mon in active_monitors:
            orig_stop(mon, timeout_s=2.0)

    assert poll_held.is_set() is True
    assert m.loops[1].heater_range == 0
    th_rep = getattr(exc_info.value, "thermal_shutdown_report", None)
    assert th_rep is not None
    assert th_rep.action_taken == "disabled_heater_range_0"
    assert th_rep.confirmed is True
    run_dir = getattr(exc_info.value, "run_dir", None)
    assert run_dir is not None
    status = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "FAILED"
    assert status["thermal_shutdown_report"]["action_taken"] == "disabled_heater_range_0"
    assert status["thermal_shutdown_report"]["confirmed"] is True


def test_rereview_hung_poller_holding_io_lock_bounds_teardown_and_persists_unconfirmed(
    tmp_path: Path, monkeypatch
) -> None:
    import time

    from pyvar3.instruments.model335 import ThermalMonitor
    from pyvar3.instruments.session import TimeoutPolicy

    plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    _s, _m, _st, mt, sb, _mb_unused = _coupled_backends(initial_temp_k=300.0)
    mb = Model335Backend(
        "sim://model335-coupled-locked",
        timeouts=TimeoutPolicy(connect_s=2.0, command_s=0.25),
        transport_factory=lambda _r, _t: mt,
    )

    orig_stop = ThermalMonitor.stop
    orig_mq = mt.query
    orig_mw = mt.write
    block_armed = {"on": False}
    poll_held = threading.Event()
    release_poll = threading.Event()
    blocked_tid: dict[str, int | None] = {"tid": None}
    competing_io: list[str] = []
    active_monitors: list[ThermalMonitor] = []

    def _fast_stop(self: ThermalMonitor, timeout_s: float = 5.0) -> None:
        active_monitors.append(self)
        return orig_stop(self, timeout_s=min(timeout_s, 0.15))

    def _query_hook(cmd: str) -> str:
        c = cmd.strip()
        if poll_held.is_set() and threading.get_ident() != blocked_tid["tid"]:
            competing_io.append(f"QUERY:{c}")
        if (
            block_armed["on"]
            and not release_poll.is_set()
            and not poll_held.is_set()
            and c == "KRDG? A"
        ):
            # Inside mb._io_lock because Model335Backend.poll_once holds _io_lock across _query.
            blocked_tid["tid"] = threading.get_ident()
            poll_held.set()
            release_poll.wait(timeout=5.0)
        return orig_mq(cmd)

    def _write_hook(cmd: str) -> None:
        if poll_held.is_set() and threading.get_ident() != blocked_tid["tid"]:
            competing_io.append(f"WRITE:{cmd.strip()}")
        return orig_mw(cmd)

    def _on_chunk(_chunk) -> None:
        block_armed["on"] = True
        assert poll_held.wait(timeout=3.0)

    monkeypatch.setattr(ThermalMonitor, "stop", _fast_stop)
    mt.query = _query_hook  # type: ignore[method-assign]
    mt.write = _write_hook  # type: ignore[method-assign]
    out_dir = tmp_path / "hung_poller_io_lock"
    t0 = time.monotonic()
    try:
        with pytest.raises(ThermalFaultError, match="failed to stop") as exc_info:
            SweepEngine(sb, thermal_backend=mb).run(plan, out_dir, on_chunk=_on_chunk)
        elapsed = time.monotonic() - t0
        close_errs = mb.close(lock_timeout_s=0.1)
    finally:
        release_poll.set()
        mt.query = orig_mq  # type: ignore[method-assign]
        mt.write = orig_mw  # type: ignore[method-assign]
        for mon in active_monitors:
            orig_stop(mon, timeout_s=2.0)
        if mb.session.is_open:
            mb.close()

    assert poll_held.is_set() is True
    assert elapsed < 4.0
    assert competing_io == []
    assert any("I/O lock" in e for e in close_errs)

    th_rep = getattr(exc_info.value, "thermal_shutdown_report", None)
    assert th_rep is not None
    assert th_rep.action_taken == "failed"
    assert th_rep.confirmed is False
    assert any("I/O lock" in e for e in th_rep.errors)
    run_dir = getattr(exc_info.value, "run_dir", None)
    assert run_dir is not None
    status = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "FAILED"
    assert status["thermal_shutdown_report"]["action_taken"] == "failed"
    assert status["thermal_shutdown_report"]["confirmed"] is False
    assert any("I/O lock" in e for e in status["thermal_shutdown_report"]["errors"])


def test_rereview_controlled_sweep_blocks_nonzero_range_if_mode_flips_open_loop(
    tmp_path: Path,
) -> None:
    from dataclasses import replace as dc_replace

    from pyvar3.instruments import model335_commands as mc

    base_plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="hold_current")
    assert base_plan.thermal is not None
    plan = dc_replace(base_plan, thermal=dc_replace(base_plan.thermal, heater_range=2))
    _s, m, _st, mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    orig_mq = mt.query
    flipped = {"done": False}
    setp_written = {"ok": False}
    orig_mw = mt.write

    def _write_hook(cmd: str) -> None:
        if cmd.strip().startswith("SETP 1,300"):
            setp_written["ok"] = True
        return orig_mw(cmd)

    def _query_hook(cmd: str) -> str:
        resp = orig_mq(cmd)
        if setp_written["ok"] and not flipped["done"] and cmd.strip() == "SETP? 1":
            flipped["done"] = True
            m.set_outmode(1, mc.OutputControlMode.OPEN_LOOP, mc.ControlInputChannel.A)
        return resp

    mt.write = _write_hook  # type: ignore[method-assign]
    mt.query = _query_hook  # type: ignore[method-assign]
    # Either the poller's live OUTMODE? check (ThermalFaultError) or set_heater_range()'s
    # live revalidation (ThermalConfigurationError) catches OPEN_LOOP before RANGE 1,2.
    with pytest.raises(
        (ThermalConfigurationError, ThermalFaultError), match="OPEN_LOOP"
    ) as exc_info:
        SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / "flip_open_loop_range")

    assert flipped["done"] is True
    assert not any(c.strip() == "RANGE 1,2" for op, c in mt.history if op == "WRITE")
    run_dir = getattr(exc_info.value, "run_dir", None)
    assert run_dir is not None
    status = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "FAILED"


def test_rereview_deferred_close_releases_resource_after_hung_poller_exits(
    tmp_path: Path, monkeypatch
) -> None:
    import time

    from pyvar3.instruments.model335 import ThermalMonitor
    from pyvar3.instruments.session import TimeoutPolicy

    resource = "sim://model335-deferred-close"
    plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    _s, _m, _st, mt, sb, _mb_unused = _coupled_backends(initial_temp_k=300.0)
    mb = Model335Backend(
        resource,
        timeouts=TimeoutPolicy(connect_s=2.0, command_s=0.25),
        transport_factory=lambda _r, _t: mt,
    )

    orig_stop = ThermalMonitor.stop
    orig_mq = mt.query
    block_armed = {"on": False}
    poll_held = threading.Event()
    release_poll = threading.Event()
    poller_threads: list[threading.Thread] = []
    active_monitors: list[ThermalMonitor] = []

    def _fast_stop(self: ThermalMonitor, timeout_s: float = 5.0) -> None:
        active_monitors.append(self)
        if self._thread is not None and self._thread not in poller_threads:
            poller_threads.append(self._thread)
        return orig_stop(self, timeout_s=min(timeout_s, 0.15))

    def _query_hook(cmd: str) -> str:
        if (
            block_armed["on"]
            and not release_poll.is_set()
            and not poll_held.is_set()
            and cmd.strip() == "KRDG? A"
        ):
            poll_held.set()
            release_poll.wait(timeout=5.0)
        return orig_mq(cmd)

    def _on_chunk(_chunk) -> None:
        block_armed["on"] = True
        assert poll_held.wait(timeout=3.0)

    monkeypatch.setattr(ThermalMonitor, "stop", _fast_stop)
    mt.query = _query_hook  # type: ignore[method-assign]
    t0 = time.monotonic()
    try:
        with pytest.raises(ThermalFaultError, match="failed to stop") as exc_info:
            SweepEngine(sb, thermal_backend=mb).run(
                plan, tmp_path / "deferred_close", on_chunk=_on_chunk
            )
        elapsed = time.monotonic() - t0
        assert elapsed < 4.0
        th_close_errs = getattr(exc_info.value, "thermal_close_errors", ())
        assert any("Deferred" in e for e in th_close_errs)
        assert any("cleanup pending/failed" in n for n in getattr(exc_info.value, "__notes__", ()))
        assert mb.session.is_open is True
    finally:
        release_poll.set()
        mt.query = orig_mq  # type: ignore[method-assign]
        for th in poller_threads:
            th.join(timeout=3.0)
        for mon in active_monitors:
            orig_stop(mon, timeout_s=1.0)

    assert mb.session.is_open is False
    # Fresh backend for the same resource must acquire cleanly without ResourceBusyError.
    fresh = Model335Backend(
        resource,
        transport_factory=lambda _r, _t: MockVisaTransport(Model335Emulator(initial_temp_k=300.0)),
    )
    with fresh:
        assert fresh.session.is_open is True
    assert fresh.session.is_open is False


def test_rereview_controlled_sweep_blocks_nonzero_range_on_heater_short_or_invalid_sensor(
    tmp_path: Path,
) -> None:
    from dataclasses import replace as dc_replace

    from pyvar3.instruments import model335_commands as mc

    for case in ("heater_short", "invalid_sensor"):
        base_plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="hold_current")
        assert base_plan.thermal is not None
        plan = dc_replace(base_plan, thermal=dc_replace(base_plan.thermal, heater_range=2))
        _s, m, _st, mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
        m.loops[1].heater_range = 0
        orig_mq = mt.query
        orig_mw = mt.write
        setp_written = {"ok": False}
        injected = {"done": False}

        def _write_hook(cmd: str, _orig=orig_mw, _sw=setp_written) -> None:
            if cmd.strip().startswith("SETP 1,300"):
                _sw["ok"] = True
            return _orig(cmd)

        def _query_hook(
            cmd: str,
            _orig=orig_mq,
            _m=m,
            _sw=setp_written,
            _inj=injected,
            _case=case,
        ) -> str:
            resp = _orig(cmd)
            # TLIMIT? A after SETP 1,300 runs strictly inside set_heater_range() (not the poller).
            if _sw["ok"] and not _inj["done"] and cmd.strip() == "TLIMIT? A":
                _inj["done"] = True
                if _case == "heater_short":
                    _m.set_heater_status(1, mc.HeaterStatus.SHORT)
                else:
                    _m.set_rdgst("A", int(mc.ThermalReadingStatusFlag.INVALID_READING))
            return resp

        mt.write = _write_hook  # type: ignore[method-assign]
        mt.query = _query_hook  # type: ignore[method-assign]
        expected_msg = (
            "active heater fault: SHORT" if case == "heater_short" else "sensor reading is invalid"
        )
        with pytest.raises(ThermalFaultError, match=expected_msg) as exc_info:
            SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / f"block_range_{case}")

        assert injected["done"] is True
        assert not any(c.strip() == "RANGE 1,2" for op, c in mt.history if op == "WRITE")
        assert m.loops[1].heater_range == 0
        run_dir = getattr(exc_info.value, "run_dir", None)
        assert run_dir is not None
        status = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
        assert status["state"] == "FAILED"


@pytest.mark.parametrize("case", ("heater_short", "invalid_sensor", "alarm"))
def test_rereview_controlled_sweep_blocks_setp_on_active_heater_when_faulted(
    tmp_path: Path,
    case: str,
) -> None:
    from pyvar3.instruments import model335_commands as mc

    plan = _thermal_plan(setpoints_k=(300.0, 310.0), abort_policy="disable_heater")
    assert plan.thermal is not None and plan.thermal.heater_range is None
    _s, m, _st, mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    m.loops[1].heater_range = 2
    orig_mq = mt.query
    orig_mw = mt.write
    setp_300_done = {"ok": False}
    injected = {"done": False}

    def _write_hook(cmd: str) -> None:
        if cmd.strip().startswith("SETP 1,300"):
            setp_300_done["ok"] = True
        return orig_mw(cmd)

    def _query_hook(cmd: str) -> str:
        resp = orig_mq(cmd)
        # After SETP 1,300 and with heater_range=None, TLIMIT? A runs strictly inside the
        # second set_setpoint(1, 310.0) call (never queried by the poller).
        if setp_300_done["ok"] and not injected["done"] and cmd.strip() == "TLIMIT? A":
            injected["done"] = True
            if case == "heater_short":
                m.set_heater_status(1, mc.HeaterStatus.SHORT)
            elif case == "invalid_sensor":
                m.set_rdgst("A", int(mc.ThermalReadingStatusFlag.INVALID_READING))
            else:
                m.set_alarm_status("A", high=True, low=False)
        return resp

    mt.write = _write_hook  # type: ignore[method-assign]
    mt.query = _query_hook  # type: ignore[method-assign]
    expected_msg = {
        "heater_short": "active heater fault: SHORT",
        "invalid_sensor": "sensor reading is invalid",
        "alarm": "active temperature alarm",
    }[case]
    with pytest.raises(ThermalFaultError, match=expected_msg) as exc_info:
        SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / f"block_setp_{case}")

    assert injected["done"] is True
    assert not any(c.strip().startswith("SETP 1,310") for op, c in mt.history if op == "WRITE")
    assert m.loops[1].heater_range == 0
    run_dir = getattr(exc_info.value, "run_dir", None)
    assert run_dir is not None
    status = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "FAILED"


def test_rereview_controlled_sweep_aborts_on_control_input_remap_after_final_setp(
    tmp_path: Path,
) -> None:
    from pyvar3.instruments import model335_commands as mc

    plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    _s, m, _st, mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    m.sensor_offset_b_k = 10.0  # Sensor A stays on target (300 K); sensor B is 10 K away.
    orig_mw = mt.write
    remapped = {"done": False}

    def _write_hook(cmd: str) -> None:
        orig_mw(cmd)
        if not remapped["done"] and cmd.strip().startswith("SETP 1,300"):
            remapped["done"] = True
            m.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.B)

    mt.write = _write_hook  # type: ignore[method-assign]
    with pytest.raises(
        ThermalFaultError, match=r"control input changed to B, expected A"
    ) as exc_info:
        SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / "remap_after_setp")

    assert remapped["done"] is True
    assert m.loops[1].heater_range == 0
    run_dir = getattr(exc_info.value, "run_dir", None)
    assert run_dir is not None
    status = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "FAILED"
    rec = RunStore.recover(run_dir)
    if "thermal_stabilized" in rec.dataframe.columns:
        assert not bool(rec.dataframe["thermal_stabilized"].fillna(False).any())


@pytest.mark.parametrize("case", ("heater_short", "invalid_sensor", "alarm"))
def test_rereview_restore_safe_setpoint_blocked_after_faulted_setp(
    tmp_path: Path,
    case: str,
) -> None:
    from pyvar3.instruments import model335_commands as mc

    plan = _thermal_plan(
        setpoints_k=(300.0, 310.0),
        abort_policy="restore_safe_setpoint",
        standby_k=320.0,
    )
    assert plan.thermal is not None and plan.thermal.heater_range is None
    _s, m, _st, mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    m.loops[1].heater_range = 2
    orig_mq = mt.query
    orig_mw = mt.write
    setp_300_done = {"ok": False}
    injected = {"done": False}

    def _write_hook(cmd: str) -> None:
        if cmd.strip().startswith("SETP 1,300"):
            setp_300_done["ok"] = True
        return orig_mw(cmd)

    def _query_hook(cmd: str) -> str:
        resp = orig_mq(cmd)
        if setp_300_done["ok"] and not injected["done"] and cmd.strip() == "TLIMIT? A":
            injected["done"] = True
            if case == "heater_short":
                m.set_heater_status(1, mc.HeaterStatus.SHORT)
            elif case == "invalid_sensor":
                m.set_rdgst("A", int(mc.ThermalReadingStatusFlag.INVALID_READING))
            else:
                m.set_alarm_status("A", high=True, low=False)
        return resp

    mt.write = _write_hook  # type: ignore[method-assign]
    mt.query = _query_hook  # type: ignore[method-assign]
    expected_msg = {
        "heater_short": "active heater fault: SHORT",
        "invalid_sensor": "sensor reading is invalid",
        "alarm": "active temperature alarm",
    }[case]
    with pytest.raises(ThermalFaultError, match=expected_msg) as exc_info:
        SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / f"standby_block_{case}")

    assert injected["done"] is True
    assert not any(
        c.strip().startswith(("SETP 1,310", "SETP 1,320"))
        for op, c in mt.history
        if op == "WRITE"
    )
    assert m.loops[1].setpoint == pytest.approx(300.0)
    th_rep = getattr(exc_info.value, "thermal_shutdown_report", None)
    assert th_rep is not None
    assert th_rep.confirmed is False
    assert th_rep.action_taken == "rejected_faulted_feedback"
    run_dir = getattr(exc_info.value, "run_dir", None)
    assert run_dir is not None
    status = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "FAILED"
    assert status["thermal_shutdown_report"]["confirmed"] is False
    assert status["thermal_shutdown_report"]["action_taken"] == "rejected_faulted_feedback"


def test_rereview_controlled_sweep_aborts_on_control_input_remap_at_acquisition_entry(
    tmp_path: Path,
) -> None:
    from dataclasses import replace as dc_replace

    from pyvar3.instruments import model335_commands as mc

    base_plan = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    assert base_plan.thermal is not None
    plan = dc_replace(
        base_plan,
        thermal=dc_replace(
            base_plan.thermal,
            poll_interval_s=0.25,
            stabilization=dc_replace(
                base_plan.thermal.stabilization,
                slope_window_s=1.0,
                min_slope_span_s=0.25,
                dwell_s=0.25,
            ),
        ),
    )
    _s, m, _st, _mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    m.sensor_offset_b_k = 10.0  # Sensor A stays on target (300 K); sensor B is 10 K away.
    orig_exec = sb.execute_inner_sweep
    remapped = {"done": False}

    def _remap_on_entry(schema, *, cancel_token=None, **kwargs):
        if not remapped["done"]:
            remapped["done"] = True
            m.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.B)
        return orig_exec(schema, cancel_token=cancel_token, **kwargs)

    sb.execute_inner_sweep = _remap_on_entry  # type: ignore[method-assign]
    with pytest.raises(
        ThermalFaultError, match=r"control input changed to B, expected A"
    ) as exc_info:
        SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / "remap_at_acq_entry")

    assert remapped["done"] is True
    assert m.loops[1].heater_range == 0
    run_dir = getattr(exc_info.value, "run_dir", None)
    assert run_dir is not None
    status = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "FAILED"
    rec = RunStore.recover(run_dir)
    if "thermal_stabilized" in rec.dataframe.columns:
        assert not bool(rec.dataframe["thermal_stabilized"].fillna(False).any())
    if "thermal_drift_ok" in rec.dataframe.columns:
        assert not bool(rec.dataframe["thermal_drift_ok"].fillna(False).any())


def test_rereview_post_curve_mapping_check_terminal_shutdown_and_nonterminal_abort_preemption(
    tmp_path: Path,
) -> None:
    from dataclasses import replace as dc_replace

    # Case A: Terminal curve shuts down SMU outputs BEFORE entering verify_live_control_mapping.
    plan_a = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    _sa, ma, sta, _mta, sba, mba = _coupled_backends(initial_temp_k=300.0)
    ma.loops[1].heater_range = 2
    tok_a = CancellationToken()
    after_sweep_a = threading.Event()
    entry_a = threading.Event()
    release_a = threading.Event()
    seen_a: dict[str, object] = {}
    orig_exec_a = sba.execute_inner_sweep
    orig_va = mba.verify_live_control_mapping

    def _exec_a(*args, **kwargs):
        out = orig_exec_a(*args, **kwargs)
        after_sweep_a.set()
        return out

    def _va(*args, **kwargs):
        if after_sweep_a.is_set() and not entry_a.is_set():
            writes = [c.strip() for op, c in sta.history if op == "WRITE"]
            xe_idxs = [i for i, c in enumerate(writes) if c == "XE"]
            seen_a["after_sweep"] = True
            seen_a["outputs_may_be_energized"] = sba.outputs_may_be_energized
            seen_a["cl_after_xe"] = bool(xe_idxs) and "CL" in writes[xe_idxs[-1] + 1 :]
            entry_a.set()
            release_a.wait(timeout=3.0)
        return orig_va(*args, **kwargs)

    sba.execute_inner_sweep = _exec_a  # type: ignore[method-assign]
    mba.verify_live_control_mapping = _va  # type: ignore[method-assign]
    err_a: list[BaseException] = []

    def _run_a() -> None:
        try:
            SweepEngine(sba, thermal_backend=mba).run(
                plan_a, tmp_path / "terminal_sd", cancel_token=tok_a
            )
        except BaseException as exc:
            err_a.append(exc)

    t_a = threading.Thread(target=_run_a, daemon=True)
    t_a.start()
    try:
        assert entry_a.wait(timeout=5.0) is True
        assert seen_a["after_sweep"] is True
        assert seen_a["outputs_may_be_energized"] is False
        assert seen_a["cl_after_xe"] is True
        tok_a.request_active_abort("Abort during terminal OUTMODE?")
    finally:
        release_a.set()
        t_a.join(timeout=3.0)
        sba.execute_inner_sweep = orig_exec_a  # type: ignore[method-assign]
        mba.verify_live_control_mapping = orig_va  # type: ignore[method-assign]

    assert not t_a.is_alive()
    assert len(err_a) == 1 and isinstance(err_a[0], MeasurementAbortedError)
    assert ma.loops[1].heater_range == 0
    run_dir_a = getattr(err_a[0], "run_dir", None)
    assert run_dir_a is not None
    status_a = json.loads((Path(run_dir_a) / "status.json").read_text(encoding="utf-8"))
    assert status_a["state"] == "ABORTED"
    rec_a = RunStore.recover(run_dir_a)
    if "thermal_stabilized" in rec_a.dataframe.columns:
        assert not bool(rec_a.dataframe["thermal_stabilized"].fillna(False).any())
    if "thermal_drift_ok" in rec_a.dataframe.columns:
        assert not bool(rec_a.dataframe["thermal_drift_ok"].fillna(False).any())

    # Case B: Nonterminal curve (2 outer bias steps) preempts in-flight verify_live_control_mapping
    # and de-energizes SMU BEFORE the held OUTMODE? query is released.
    base_b = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    plan_b = dc_replace(
        base_b,
        constant_biases=tuple(b for b in base_b.constant_biases if b.role != "Drain"),
        outer_axes=(
            OuterVoltageAxis(
                role="Drain",
                values_v=(0.4, 0.8),
                source_range_code=11,
                current_compliance_a=0.01,
            ),
        ),
    )
    _sb, mb, stb, _mtb, sbb, mbb = _coupled_backends(initial_temp_k=300.0)
    mb.loops[1].heater_range = 2
    tok_b = CancellationToken()
    after_sweep_b = threading.Event()
    entry_b = threading.Event()
    release_b = threading.Event()
    smu_sd_done_b = threading.Event()
    seen_b: dict[str, object] = {}
    orig_exec_b = sbb.execute_inner_sweep
    orig_vb = mbb.verify_live_control_mapping
    orig_sd_b = sbb.verified_safe_shutdown

    def _exec_b(*args, **kwargs):
        out = orig_exec_b(*args, **kwargs)
        after_sweep_b.set()
        return out

    def _vb(*args, **kwargs):
        if after_sweep_b.is_set() and not entry_b.is_set():
            seen_b["outputs_may_be_energized_at_entry"] = sbb.outputs_may_be_energized
            entry_b.set()
            release_b.wait(timeout=3.0)
        return orig_vb(*args, **kwargs)

    def _sd_spy_b(*args, **kwargs):
        rep = orig_sd_b(*args, **kwargs)
        if entry_b.is_set():
            smu_sd_done_b.set()
        return rep

    sbb.execute_inner_sweep = _exec_b  # type: ignore[method-assign]
    mbb.verify_live_control_mapping = _vb  # type: ignore[method-assign]
    sbb.verified_safe_shutdown = _sd_spy_b  # type: ignore[method-assign]
    err_b: list[BaseException] = []

    def _run_b() -> None:
        try:
            SweepEngine(sbb, thermal_backend=mbb).run(
                plan_b, tmp_path / "nonterminal_preempt", cancel_token=tok_b
            )
        except BaseException as exc:
            err_b.append(exc)

    t_b = threading.Thread(target=_run_b, daemon=True)
    t_b.start()
    try:
        assert entry_b.wait(timeout=5.0) is True
        assert seen_b["outputs_may_be_energized_at_entry"] is True
        tok_b.request_active_abort("Abort during nonterminal OUTMODE?")
        # SMU outputs MUST be de-energized BEFORE releasing the held OUTMODE? readback.
        assert smu_sd_done_b.wait(timeout=2.0) is True
        writes_b = [c.strip() for op, c in stb.history if op == "WRITE"]
        xe_idxs_b = [i for i, c in enumerate(writes_b) if c == "XE"]
        assert sbb.outputs_may_be_energized is False
        assert bool(xe_idxs_b) and "CL" in writes_b[xe_idxs_b[-1] + 1 :]
        assert release_b.is_set() is False
    finally:
        release_b.set()
        t_b.join(timeout=3.0)
        sbb.execute_inner_sweep = orig_exec_b  # type: ignore[method-assign]
        mbb.verify_live_control_mapping = orig_vb  # type: ignore[method-assign]
        sbb.verified_safe_shutdown = orig_sd_b  # type: ignore[method-assign]

    assert not t_b.is_alive()
    assert len(err_b) == 1 and isinstance(err_b[0], MeasurementAbortedError)
    assert mb.loops[1].heater_range == 0
    th_rep_b = getattr(err_b[0], "thermal_shutdown_report", None)
    assert th_rep_b is not None and th_rep_b.confirmed is True
    assert sum(1 for op, c in stb.history if op == "WRITE" and c.strip() == "XE") == 1
    run_dir_b = getattr(err_b[0], "run_dir", None)
    assert run_dir_b is not None
    rec_b = RunStore.recover(run_dir_b)
    if "thermal_stabilized" in rec_b.dataframe.columns:
        assert not bool(rec_b.dataframe["thermal_stabilized"].fillna(False).any())
    if "thermal_drift_ok" in rec_b.dataframe.columns:
        assert not bool(rec_b.dataframe["thermal_drift_ok"].fillna(False).any())


def test_rereview_post_curve_verification_snapshot_does_not_replace_curve_temp_or_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace as dc_replace

    from pyvar3.instruments import model335_commands as mc
    from pyvar3.instruments.model335 import ThermalMonitor

    orig_tm_verify = ThermalMonitor.verify_live_control_mapping

    def _run_with_post_verify_injection(*, two_curves: bool, inject_mode: str, sub: str):
        base = _thermal_plan(
            setpoints_k=(300.0,), drift_policy="fail", abort_policy="disable_heater"
        )
        plan = (
            dc_replace(
                base,
                constant_biases=tuple(b for b in base.constant_biases if b.role != "Drain"),
                outer_axes=(
                    OuterVoltageAxis(
                        role="Drain",
                        values_v=(0.4, 0.8),
                        source_range_code=11,
                        current_compliance_a=0.01,
                    ),
                ),
            )
            if two_curves
            else base
        )
        _s, m, st, _mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
        m.loops[1].heater_range = 2
        lock = threading.Lock()
        poll_state = {"count": 0, "target": None}
        synced = threading.Event()
        after_sweep = threading.Event()
        injected = {"done": False}
        orig_exec = sb.execute_inner_sweep
        orig_poll = mb.poll_once

        def _wrapped_exec(*args, **kwargs):
            out = orig_exec(*args, **kwargs)
            after_sweep.set()
            return out

        def _wrapped_poll(*args, **kwargs):
            snap = orig_poll(*args, **kwargs)
            with lock:
                poll_state["count"] += 1
                if poll_state["target"] is not None and poll_state["count"] >= poll_state["target"]:
                    synced.set()
            return snap

        def _wrapped_tm_verify(
            self: ThermalMonitor,
            loop: int,
            expected_channel: str,
            *,
            require_closed_loop: bool = True,
            timeout_s: float = 10.0,
            pre_exec_check=None,
            cancel_token=None,
            active_abort_only: bool = False,
        ):
            # Inject only during SweepEngine's post-curve check (after execute_inner_sweep),
            # keeping the poller thread free to publish snapshots while verification waits.
            if after_sweep.is_set() and not injected["done"]:
                injected["done"] = True
                if inject_mode == "drift":
                    m.set_drift_offset(8.0)
                else:
                    m.set_heater_status(1, mc.HeaterStatus.SHORT)
                with lock:
                    poll_state["target"] = poll_state["count"] + 2
                    synced.clear()
                assert synced.wait(timeout=2.0) is True
            return orig_tm_verify(
                self,
                loop,
                expected_channel,
                require_closed_loop=require_closed_loop,
                timeout_s=timeout_s,
                pre_exec_check=pre_exec_check,
                cancel_token=cancel_token,
                active_abort_only=active_abort_only,
            )

        sb.execute_inner_sweep = _wrapped_exec  # type: ignore[method-assign]
        mb.poll_once = _wrapped_poll  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", _wrapped_tm_verify)
        try:
            res = SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / sub)
            return res, None, m, st
        except BaseException as exc:
            return None, exc, m, st
        finally:
            sb.execute_inner_sweep = orig_exec  # type: ignore[method-assign]
            mb.poll_once = orig_poll  # type: ignore[method-assign]
            monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", orig_tm_verify)

    # Case A: Single curve with post-curve drift during verify_live_control_mapping -> COMPLETED.
    res_a, exc_a, _ma, _sta = _run_with_post_verify_injection(
        two_curves=False, inject_mode="drift", sub="case_a_single_drift"
    )
    assert exc_a is None and res_a is not None
    assert res_a.final_state == "COMPLETED"
    df_a = RunStore.recover(res_a.run_dir).dataframe
    assert float(df_a["meas_temp_A_K"].iloc[-1]) == pytest.approx(300.0, abs=0.5)
    assert bool(df_a["thermal_drift_ok"].all()) is True
    assert bool(df_a["thermal_stabilized"].all()) is True

    # Case B: Two curves; post-curve drift during curve 0 verify leaves curve 0 intact,
    # curve 1 fails on pre-check with ThermalFaultError (XE count == 1).
    res_b, exc_b, _mb, stb = _run_with_post_verify_injection(
        two_curves=True, inject_mode="drift", sub="case_b_two_curves_drift"
    )
    assert res_b is None and isinstance(exc_b, ThermalFaultError)
    assert sum(1 for op, c in stb.history if op == "WRITE" and c.strip() == "XE") == 1
    df_b = RunStore.recover(getattr(exc_b, "run_dir")).dataframe
    assert float(df_b["meas_temp_A_K"].iloc[-1]) == pytest.approx(300.0, abs=0.5)
    assert bool(df_b["thermal_drift_ok"].all()) is True
    assert bool(df_b["thermal_stabilized"].all()) is True

    # Case C: Two curves; heater SHORT arriving during curve 0 verify aborts safely
    # with heater disabled while preserving curve 0's 300 K reading.
    res_c, exc_c, mc_emu, stc = _run_with_post_verify_injection(
        two_curves=True, inject_mode="heater_short", sub="case_c_heater_short"
    )
    assert res_c is None and isinstance(exc_c, ThermalFaultError)
    assert sum(1 for op, c in stc.history if op == "WRITE" and c.strip() == "XE") == 1
    assert mc_emu.loops[1].heater_range == 0
    df_c = RunStore.recover(getattr(exc_c, "run_dir")).dataframe
    assert float(df_c["meas_temp_A_K"].iloc[-1]) == pytest.approx(300.0, abs=0.5)


@pytest.mark.parametrize("missing_policy", ("fail", "mark_invalid"))
def test_rereview_partial_poll_remap_aborts_in_flight_sweep_while_unreadable_does_not(
    tmp_path: Path,
    missing_policy: str,
) -> None:
    from pyvar3.instruments import model335_commands as mc

    plan = _thermal_plan(
        setpoints_k=(300.0,),
        missing_policy=missing_policy,
        drift_policy="mark_invalid",
        abort_policy="disable_heater",
    )
    _s, m, st, mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    m.loops[1].heater_range = 2
    fail_cmd: dict[str, str | None] = {"name": None, "count": 0, "limit": 999}
    remapped_polls_done = threading.Event()
    orig_mq = mt.query
    orig_read_stb = st.read_stb
    orig_exec = sb.execute_inner_sweep

    def _mq(cmd: str) -> str:
        c = cmd.strip()
        target = fail_cmd["name"]
        if target is not None and c == target and int(fail_cmd["count"]) < int(fail_cmd["limit"]):
            fail_cmd["count"] = int(fail_cmd["count"]) + 1
            if int(fail_cmd["count"]) >= 2:
                remapped_polls_done.set()
            raise TimeoutError(f"simulated partial-poll timeout on {c}")
        return orig_mq(cmd)

    def _exec_remap(schema, cancel_token=None, *, on_xe_in_flight=None):
        wake_ab = threading.Event()
        unreg = (
            cancel_token._register_wake_event(wake_ab, active_abort_only=True)
            if cancel_token is not None
            else (lambda: None)
        )
        m.set_outmode(1, mc.OutputControlMode.CLOSED_LOOP_PID, mc.ControlInputChannel.B)
        fail_cmd["name"] = "SETP? 1"
        fail_cmd["count"] = 0
        fail_cmd["limit"] = 999
        remapped_polls_done.clear()

        def _delayed_stb() -> int:
            # Hold sweep completion briefly so partial-poll remap runs in-flight.
            if not wake_ab.is_set():
                wake_ab.wait(timeout=1.5)
            return orig_read_stb()

        st.read_stb = _delayed_stb  # type: ignore[method-assign]
        try:
            return orig_exec(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
        finally:
            unreg()
            st.read_stb = orig_read_stb  # type: ignore[method-assign]

    mt.query = _mq  # type: ignore[method-assign]
    sb.execute_inner_sweep = _exec_remap  # type: ignore[method-assign]
    with pytest.raises(ThermalFaultError, match="control input changed to B"):
        SweepEngine(sb, thermal_backend=mb).run(
            plan, tmp_path / f"partial_remap_{missing_policy}"
        )
    assert int(fail_cmd["count"]) >= 1
    assert m.loops[1].heater_range == 0

    if missing_policy == "mark_invalid":
        # Control: unreadable OUTMODE? itself (no affirmative remap) must NOT raise remap fault.
        _s2, m2, st2, mt2, sb2, mb2 = _coupled_backends(initial_temp_k=300.0)
        m2.loops[1].heater_range = 2
        unreadable_done = threading.Event()
        fail_u: dict[str, int | bool] = {"armed": False, "count": 0}
        orig_mq2 = mt2.query
        orig_stb2 = st2.read_stb
        orig_exec2 = sb2.execute_inner_sweep

        def _mq2(cmd: str) -> str:
            if fail_u["armed"] and cmd.strip() == "OUTMODE? 1" and int(fail_u["count"]) < 2:
                fail_u["count"] = int(fail_u["count"]) + 1
                if int(fail_u["count"]) >= 2:
                    unreadable_done.set()
                raise TimeoutError("simulated unreadable OUTMODE?")
            return orig_mq2(cmd)

        def _exec_u(schema, cancel_token=None, *, on_xe_in_flight=None):
            fail_u["armed"] = True

            def _stb2() -> int:
                unreadable_done.wait(timeout=1.5)
                return orig_stb2()

            st2.read_stb = _stb2  # type: ignore[method-assign]
            try:
                return orig_exec2(
                    schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight
                )
            finally:
                st2.read_stb = orig_stb2  # type: ignore[method-assign]

        mt2.query = _mq2  # type: ignore[method-assign]
        sb2.execute_inner_sweep = _exec_u  # type: ignore[method-assign]
        res_u = SweepEngine(sb2, thermal_backend=mb2).run(
            plan, tmp_path / "partial_unreadable_control"
        )
        assert res_u.final_state == "COMPLETED"
        assert fail_u["count"] == 2


def test_rereview_stop_after_curve_preempts_post_curve_read_deenergizes_and_preserves_curve(
    tmp_path: Path,
) -> None:
    from dataclasses import replace as dc_replace

    base = _thermal_plan(setpoints_k=(300.0,), abort_policy="disable_heater")
    plan = dc_replace(
        base,
        constant_biases=tuple(b for b in base.constant_biases if b.role != "Drain"),
        outer_axes=(
            OuterVoltageAxis(
                role="Drain",
                values_v=(0.4, 0.8),
                source_range_code=11,
                current_compliance_a=0.01,
            ),
        ),
    )
    _s, m, st, _mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    m.loops[1].heater_range = 2
    tok = CancellationToken()
    after_sweep = threading.Event()
    entry = threading.Event()
    release = threading.Event()
    smu_sd_done = threading.Event()
    seen: dict[str, object] = {}
    orig_exec = sb.execute_inner_sweep
    orig_v = mb.verify_live_control_mapping
    orig_sd = sb.verified_safe_shutdown

    def _exec(*args, **kwargs):
        out = orig_exec(*args, **kwargs)
        seen["expected_pts"] = out.expected_points
        after_sweep.set()
        return out

    def _v(*args, **kwargs):
        if after_sweep.is_set() and not entry.is_set():
            seen["outputs_may_be_energized_at_entry"] = sb.outputs_may_be_energized
            entry.set()
            release.wait(timeout=3.0)
        return orig_v(*args, **kwargs)

    def _sd_spy(*args, **kwargs):
        rep = orig_sd(*args, **kwargs)
        if entry.is_set():
            smu_sd_done.set()
        return rep

    sb.execute_inner_sweep = _exec  # type: ignore[method-assign]
    mb.verify_live_control_mapping = _v  # type: ignore[method-assign]
    sb.verified_safe_shutdown = _sd_spy  # type: ignore[method-assign]
    err: list[BaseException] = []

    def _run() -> None:
        try:
            SweepEngine(sb, thermal_backend=mb).run(
                plan, tmp_path / "stop_after_curve_preempt", cancel_token=tok
            )
        except BaseException as exc:
            err.append(exc)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    try:
        assert entry.wait(timeout=5.0) is True
        assert seen["outputs_may_be_energized_at_entry"] is True
        tok.request_stop_after_curve("Graceful stop during post-curve OUTMODE?")
        assert smu_sd_done.wait(timeout=2.0) is True
        writes = [c.strip() for op, c in st.history if op == "WRITE"]
        xe_idxs = [i for i, c in enumerate(writes) if c == "XE"]
        assert sb.outputs_may_be_energized is False
        assert bool(xe_idxs) and "CL" in writes[xe_idxs[-1] + 1 :]
        assert release.is_set() is False
    finally:
        release.set()
        th.join(timeout=3.0)
        sb.execute_inner_sweep = orig_exec  # type: ignore[method-assign]
        mb.verify_live_control_mapping = orig_v  # type: ignore[method-assign]
        sb.verified_safe_shutdown = orig_sd  # type: ignore[method-assign]

    assert not th.is_alive()
    assert len(err) == 1 and isinstance(err[0], MeasurementAbortedError)
    assert err[0].mode == "STOP_AFTER_CURVE"
    assert m.loops[1].heater_range == 0
    assert sum(1 for op, c in st.history if op == "WRITE" and c.strip() == "XE") == 1
    run_dir = getattr(err[0], "run_dir", None)
    assert run_dir is not None
    status = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
    assert status["completed_chunks"] == 1
    rec = RunStore.recover(run_dir)
    assert len(rec.dataframe) == int(seen["expected_pts"])
    if "thermal_stabilized" in rec.dataframe.columns:
        assert not bool(rec.dataframe["thermal_stabilized"].fillna(False).any())
    if "thermal_drift_ok" in rec.dataframe.columns:
        assert not bool(rec.dataframe["thermal_drift_ok"].fillna(False).any())


def test_rereview_acq_time_classification_catches_late_drift_and_ignores_post_curve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace as dc_replace

    from pyvar3.engine.sweep_engine import _partition_curve_thermal_snapshots
    from pyvar3.instruments.model335 import ThermalMonitor, ThermalReading, ThermalSnapshot
    from pyvar3.instruments.model335_commands import ThermalReadingStatusFlag

    orig_tm_verify = ThermalMonitor.verify_live_control_mapping

    # Case A: Late-publishing 308 K reading measured DURING XE (r.monotonic_s <= acq_end_s)
    # blocks on SETP? until after execute_inner_sweep returns -> MUST fail with ThermalFaultError.
    plan_a = _thermal_plan(
        setpoints_k=(300.0,), drift_policy="fail", abort_policy="disable_heater"
    )
    _sa, ma, sta, mta, sba, mba = _coupled_backends(initial_temp_k=300.0)
    ma.loops[1].heater_range = 2
    in_sweep_a = threading.Event()
    after_sweep_a = threading.Event()
    setp_entered_a = threading.Event()
    setp_release_a = threading.Event()
    hold_once_a = {"armed": False, "fired": False}
    orig_exec_a = sba.execute_inner_sweep
    orig_stb_a = sta.read_stb
    orig_mq_a = mta.query

    def _mq_a(cmd: str) -> str:
        c = cmd.strip()
        if hold_once_a["armed"] and not hold_once_a["fired"] and c == "SETP? 1":
            hold_once_a["fired"] = True
            setp_entered_a.set()
            setp_release_a.wait(timeout=3.0)
        return orig_mq_a(cmd)

    def _exec_a(schema, cancel_token=None, *, on_xe_in_flight=None):
        in_sweep_a.set()
        ma.set_drift_offset(8.0)
        hold_once_a["armed"] = True

        def _stb_a() -> int:
            setp_entered_a.wait(timeout=2.0)
            return orig_stb_a()

        sta.read_stb = _stb_a  # type: ignore[method-assign]
        try:
            out = orig_exec_a(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            after_sweep_a.set()
            return out
        finally:
            sta.read_stb = orig_stb_a  # type: ignore[method-assign]

    def _tm_verify_a(self: ThermalMonitor, *args, **kwargs):
        if after_sweep_a.is_set():
            setp_release_a.set()
        return orig_tm_verify(self, *args, **kwargs)

    mta.query = _mq_a  # type: ignore[method-assign]
    sba.execute_inner_sweep = _exec_a  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", _tm_verify_a)
    try:
        with pytest.raises(ThermalFaultError, match="drifted"):
            SweepEngine(sba, thermal_backend=mba).run(plan_a, tmp_path / "case_a_late_in_curve")
        assert setp_entered_a.is_set() is True
    finally:
        setp_release_a.set()
        mta.query = orig_mq_a  # type: ignore[method-assign]
        sba.execute_inner_sweep = orig_exec_a  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", orig_tm_verify)

    # Case B: Fresh 308 K reading measured AFTER acq_end_s that publishes BEFORE post-curve cut
    # MUST NOT invalidate curve 0; curve 1 fails pre-check (XE count == 1).
    base_b = _thermal_plan(
        setpoints_k=(300.0,), drift_policy="fail", abort_policy="disable_heater"
    )
    plan_b = dc_replace(
        base_b,
        constant_biases=tuple(b for b in base_b.constant_biases if b.role != "Drain"),
        outer_axes=(
            OuterVoltageAxis(
                role="Drain",
                values_v=(0.4, 0.8),
                source_range_code=11,
                current_compliance_a=0.01,
            ),
        ),
    )
    _sb, mb, stb, _mtb, sbb, mbb = _coupled_backends(initial_temp_k=300.0)
    mb.loops[1].heater_range = 2
    lock_b = threading.Lock()
    polls_b = {"n": 0, "target": None}
    synced_b = threading.Event()
    orig_poll_b = mbb.poll_once
    orig_exec_b = sbb.execute_inner_sweep

    def _poll_b(*args, **kwargs):
        snap = orig_poll_b(*args, **kwargs)
        with lock_b:
            polls_b["n"] += 1
            if polls_b["target"] is not None and polls_b["n"] >= polls_b["target"]:
                synced_b.set()
        return snap

    def _exec_b(*args, **kwargs):
        out = orig_exec_b(*args, **kwargs)
        # acq_end_s is already recorded; drift and let 2 polls publish BEFORE returning.
        mb.set_drift_offset(8.0)
        with lock_b:
            polls_b["target"] = polls_b["n"] + 2
            synced_b.clear()
        assert synced_b.wait(timeout=2.0) is True
        return out

    mbb.poll_once = _poll_b  # type: ignore[method-assign]
    sbb.execute_inner_sweep = _exec_b  # type: ignore[method-assign]
    with pytest.raises(ThermalFaultError) as exc_b_info:
        SweepEngine(sbb, thermal_backend=mbb).run(plan_b, tmp_path / "case_b_early_post_curve")
    assert sum(1 for op, c in stb.history if op == "WRITE" and c.strip() == "XE") == 1
    df_b = RunStore.recover(getattr(exc_b_info.value, "run_dir")).dataframe
    assert float(df_b["meas_temp_A_K"].iloc[-1]) == pytest.approx(300.0, abs=0.5)
    assert bool(df_b["thermal_drift_ok"].all()) is True
    assert bool(df_b["thermal_stabilized"].all()) is True

    # Case C: Partition helper handles mixed-channel snapshots and failed in-curve vs post polls.
    def _mk_r(ch: str, t_s: float, temp_k: float, seq: int) -> ThermalReading:
        return ThermalReading(
            channel=ch,
            sensor_label=ch,
            temperature_k=temp_k,
            raw_status_code=0,
            status_flags=ThermalReadingStatusFlag(0),
            is_valid=True,
            units="K",
            timestamp_utc="",
            monotonic_s=t_s,
            sequence_id=seq,
        )

    def _mk_s(
        seq: int,
        readings: dict[str, ThermalReading],
        *,
        comm_ok: bool = True,
        start_s: float,
        end_s: float,
    ) -> ThermalSnapshot:
        return ThermalSnapshot(
            captured_utc="",
            captured_monotonic_s=end_s,
            sequence_id=seq,
            readings=readings,
            control_loop=1,
            control_channel="A",
            setpoint_value=300.0,
            setpoint_units="K",
            ramp_enabled=False,
            ramp_rate_k_per_min=0.0,
            is_ramping=False,
            heater_range=2,
            heater_output_pct=10.0,
            heater_status=HeaterStatus.NO_ERROR,
            comm_ok=comm_ok,
            poll_started_monotonic_s=start_s,
        )

    th_dual = dc_replace(plan_a.thermal, monitor_channels=("A", "B"))
    pre = _mk_s(1, {"A": _mk_r("A", 1.0, 300.0, 1), "B": _mk_r("B", 1.1, 290.0, 1)},
                start_s=1.0, end_s=1.2)
    mixed = _mk_s(2, {"A": _mk_r("A", 1.9, 301.0, 2), "B": _mk_r("B", 2.3, 350.0, 2)},
                  start_s=1.8, end_s=2.4)
    fail_in = _mk_s(3, {}, comm_ok=False, start_s=1.95, end_s=2.5)
    fail_post = _mk_s(4, {}, comm_ok=False, start_s=2.2, end_s=2.6)
    in_c, post_c = _partition_curve_thermal_snapshots(
        (mixed, fail_in, fail_post), pre_snap=pre, th=th_dual, acq_end_s=2.0
    )
    assert [s.sequence_id for s in in_c] == [2, 3]
    assert in_c[0].readings["A"].temperature_k == 301.0
    assert in_c[0].readings["B"].temperature_k == 290.0
    assert [s.sequence_id for s in post_c] == [2, 3, 4]
    assert post_c[0].readings["B"].temperature_k == 350.0

    # Same monotonic tick (Windows Python 3.11 GetTickCount64 equality): perf_ns breaks the tie.
    same_tick_post = _mk_s(
        5,
        {
            "A": dc_replace(
                _mk_r("A", 2.0, 308.0, 5), started_perf_ns=2_000_000_500
            )
        },
        start_s=2.0,
        end_s=2.0,
    )
    same_tick_post = dc_replace(same_tick_post, poll_started_perf_ns=2_000_000_400)
    same_tick_in = _mk_s(
        6,
        {
            "A": dc_replace(
                _mk_r("A", 2.0, 300.1, 6), started_perf_ns=1_999_999_500
            )
        },
        start_s=2.0,
        end_s=2.0,
    )
    same_tick_in = dc_replace(same_tick_in, poll_started_perf_ns=1_999_999_400)
    th_single = dc_replace(plan_a.thermal, monitor_channels=("A",))
    in_st, post_st = _partition_curve_thermal_snapshots(
        (same_tick_post, same_tick_in),
        pre_snap=None,
        th=th_single,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert [s.sequence_id for s in in_st] == [6]
    assert [s.sequence_id for s in post_st] == [5]


def test_rereview_boundary_spanning_and_paced_krdg_not_certified_in_curve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import math
    import time
    from dataclasses import replace as dc_replace

    from pyvar3.engine.sweep_engine import _partition_curve_thermal_snapshots
    from pyvar3.instruments.model335 import ThermalMonitor, ThermalReading, ThermalSnapshot
    from pyvar3.instruments.model335_commands import ThermalReadingStatusFlag

    orig_tm_verify = ThermalMonitor.verify_live_control_mapping

    # Subcase 1a: Serial pacing pushes KRDG? A past acq_end on a stale window;
    # the post-cutoff 300 K reading MUST NOT rescue freshness/drift qualification.
    plan_1a = _thermal_plan(
        setpoints_k=(300.0,),
        drift_policy="mark_invalid",
        missing_policy="mark_invalid",
        abort_policy="disable_heater",
        max_chunk_sample_age_s=0.14,
    )
    _s1a, m1a, st1a, mt1a, sb1a, mb1a = _coupled_backends(initial_temp_k=300.0)
    m1a.loops[1].heater_range = 2
    after_1a = threading.Event()
    pacing_entered_1a = threading.Event()
    pacing_done_1a = {"armed": False, "fired": False}
    krdg_tx_ns_1a: list[int] = []
    acq_end_ns_1a: list[int] = []
    orig_wait_1a = mb1a._wait_serial_post_gap_locked
    orig_mq_1a = mt1a.query
    orig_exec_1a = sb1a.execute_inner_sweep
    orig_stb_1a = st1a.read_stb

    def _wait_1a() -> None:
        if pacing_done_1a["armed"] and not pacing_done_1a["fired"]:
            pacing_done_1a["fired"] = True
            pacing_entered_1a.set()
            after_1a.wait(timeout=3.0)
            time.sleep(0.03)
            return
        orig_wait_1a()

    def _mq_1a(cmd: str) -> str:
        if pacing_done_1a["fired"] and not krdg_tx_ns_1a and cmd.strip() == "KRDG? A":
            krdg_tx_ns_1a.append(time.perf_counter_ns())
        return orig_mq_1a(cmd)

    def _exec_1a(schema, cancel_token=None, *, on_xe_in_flight=None):
        mb1a._is_serial_transport = True
        mb1a._serial_min_gap_s = 0.05
        pacing_done_1a["armed"] = True
        held = {"ran": False}

        def _stb_1a() -> int:
            if not held["ran"]:
                held["ran"] = True
                pacing_entered_1a.wait(timeout=2.0)
                time.sleep(0.18)  # Ensure pre_snap exceeds max_chunk_sample_age_s=0.14s.
            return orig_stb_1a()

        st1a.read_stb = _stb_1a  # type: ignore[method-assign]
        try:
            out = orig_exec_1a(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            if out.acquisition_end_perf_ns is not None:
                acq_end_ns_1a.append(out.acquisition_end_perf_ns)
            after_1a.set()
            return out
        finally:
            st1a.read_stb = orig_stb_1a  # type: ignore[method-assign]

    mb1a._wait_serial_post_gap_locked = _wait_1a  # type: ignore[method-assign]
    mt1a.query = _mq_1a  # type: ignore[method-assign]
    sb1a.execute_inner_sweep = _exec_1a  # type: ignore[method-assign]
    try:
        res_1a = SweepEngine(sb1a, thermal_backend=mb1a).run(plan_1a, tmp_path / "case_1a_paced")
    finally:
        after_1a.set()
        mb1a._wait_serial_post_gap_locked = orig_wait_1a  # type: ignore[method-assign]
        mt1a.query = orig_mq_1a  # type: ignore[method-assign]
        sb1a.execute_inner_sweep = orig_exec_1a  # type: ignore[method-assign]
    assert pacing_entered_1a.is_set() is True
    assert krdg_tx_ns_1a and acq_end_ns_1a and krdg_tx_ns_1a[0] > acq_end_ns_1a[0]
    df_1a = RunStore.recover(res_1a.run_dir).dataframe
    assert bool(df_1a["thermal_drift_ok"].any()) is False
    assert bool(df_1a["temp_A_valid"].any()) is False
    assert all(math.isnan(float(v)) for v in df_1a["meas_temp_A_K"])

    # Subcase 1b: Serial pacing pushes KRDG? A past acq_end on a fresh stable 300 K curve;
    # the post-pacing 308 K reading MUST NOT reject curve 0 (curve 1 fails pre-check).
    base_1b = _thermal_plan(
        setpoints_k=(300.0,),
        drift_policy="fail",
        missing_policy="fail",
        abort_policy="disable_heater",
    )
    plan_1b = dc_replace(
        base_1b,
        constant_biases=tuple(b for b in base_1b.constant_biases if b.role != "Drain"),
        outer_axes=(
            OuterVoltageAxis(
                role="Drain",
                values_v=(0.4, 0.8),
                source_range_code=11,
                current_compliance_a=0.01,
            ),
        ),
    )
    _s1b, m1b, st1b, mt1b, sb1b, mb1b = _coupled_backends(initial_temp_k=300.0)
    m1b.loops[1].heater_range = 2
    after_1b = threading.Event()
    pacing_entered_1b = threading.Event()
    pacing_state_1b = {"armed": False, "fired": False}
    krdg_tx_ns_1b: list[int] = []
    acq_end_ns_1b: list[int] = []
    orig_wait_1b = mb1b._wait_serial_post_gap_locked
    orig_mq_1b = mt1b.query
    orig_exec_1b = sb1b.execute_inner_sweep
    orig_stb_1b = st1b.read_stb

    def _wait_1b() -> None:
        if pacing_state_1b["armed"] and not pacing_state_1b["fired"]:
            pacing_state_1b["fired"] = True
            pacing_entered_1b.set()
            after_1b.wait(timeout=3.0)
            time.sleep(0.03)
            return
        orig_wait_1b()

    def _mq_1b(cmd: str) -> str:
        if pacing_state_1b["fired"] and not krdg_tx_ns_1b and cmd.strip() == "KRDG? A":
            krdg_tx_ns_1b.append(time.perf_counter_ns())
        return orig_mq_1b(cmd)

    def _exec_1b(schema, cancel_token=None, *, on_xe_in_flight=None):
        mb1b._is_serial_transport = True
        mb1b._serial_min_gap_s = 0.05
        pacing_state_1b["armed"] = True
        held = {"ran": False}

        def _stb_1b() -> int:
            if not held["ran"]:
                held["ran"] = True
                pacing_entered_1b.wait(timeout=2.0)
            return orig_stb_1b()

        st1b.read_stb = _stb_1b  # type: ignore[method-assign]
        try:
            out = orig_exec_1b(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            if out.acquisition_end_perf_ns is not None:
                acq_end_ns_1b.append(out.acquisition_end_perf_ns)
            m1b.set_drift_offset(8.0)
            after_1b.set()
            return out
        finally:
            st1b.read_stb = orig_stb_1b  # type: ignore[method-assign]

    mb1b._wait_serial_post_gap_locked = _wait_1b  # type: ignore[method-assign]
    mt1b.query = _mq_1b  # type: ignore[method-assign]
    sb1b.execute_inner_sweep = _exec_1b  # type: ignore[method-assign]
    try:
        with pytest.raises(ThermalFaultError) as exc_1b:
            SweepEngine(sb1b, thermal_backend=mb1b).run(plan_1b, tmp_path / "case_1b_paced_drift")
    finally:
        after_1b.set()
        mb1b._wait_serial_post_gap_locked = orig_wait_1b  # type: ignore[method-assign]
        mt1b.query = orig_mq_1b  # type: ignore[method-assign]
        sb1b.execute_inner_sweep = orig_exec_1b  # type: ignore[method-assign]
    assert pacing_entered_1b.is_set() is True
    assert krdg_tx_ns_1b and acq_end_ns_1b and krdg_tx_ns_1b[0] > acq_end_ns_1b[0]
    assert sum(1 for op, c in st1b.history if op == "WRITE" and c.strip() == "XE") == 1
    df_1b = RunStore.recover(getattr(exc_1b.value, "run_dir")).dataframe
    assert float(df_1b["meas_temp_A_K"].iloc[-1]) == pytest.approx(300.0, abs=0.5)
    assert bool(df_1b["thermal_drift_ok"].all()) is True
    assert bool(df_1b["thermal_stabilized"].all()) is True

    # Subcase 2a: Held KRDG? A crossing acq_end on a stale window MUST raise
    # ThermalStaleReadingError when missing_data_policy="fail".
    plan_2a = _thermal_plan(
        setpoints_k=(300.0,),
        drift_policy="fail",
        missing_policy="fail",
        abort_policy="disable_heater",
        max_chunk_sample_age_s=0.14,
    )
    _s2a, m2a, st2a, mt2a, sb2a, mb2a = _coupled_backends(initial_temp_k=300.0)
    m2a.loops[1].heater_range = 2
    after_2a = threading.Event()
    krdg_entered_2a = threading.Event()
    krdg_release_2a = threading.Event()
    span_state_2a = {"armed": False, "fired": False}
    orig_mq_2a = mt2a.query
    orig_exec_2a = sb2a.execute_inner_sweep
    orig_stb_2a = st2a.read_stb

    def _mq_2a(cmd: str) -> str:
        if span_state_2a["armed"] and not span_state_2a["fired"] and cmd.strip() == "KRDG? A":
            span_state_2a["fired"] = True
            krdg_entered_2a.set()
            krdg_release_2a.wait(timeout=3.0)
        return orig_mq_2a(cmd)

    def _exec_2a(schema, cancel_token=None, *, on_xe_in_flight=None):
        span_state_2a["armed"] = True
        held = {"ran": False}

        def _stb_2a() -> int:
            if not held["ran"]:
                held["ran"] = True
                krdg_entered_2a.wait(timeout=2.0)
                time.sleep(0.18)
            return orig_stb_2a()

        st2a.read_stb = _stb_2a  # type: ignore[method-assign]
        try:
            out = orig_exec_2a(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            after_2a.set()
            return out
        finally:
            st2a.read_stb = orig_stb_2a  # type: ignore[method-assign]

    def _tm_verify_2a(self: ThermalMonitor, *args, **kwargs):
        if after_2a.is_set():
            krdg_release_2a.set()
        return orig_tm_verify(self, *args, **kwargs)

    mt2a.query = _mq_2a  # type: ignore[method-assign]
    sb2a.execute_inner_sweep = _exec_2a  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", _tm_verify_2a)
    try:
        with pytest.raises(ThermalStaleReadingError):
            SweepEngine(sb2a, thermal_backend=mb2a).run(plan_2a, tmp_path / "case_2a_span_stale")
        assert krdg_entered_2a.is_set() is True
    finally:
        krdg_release_2a.set()
        mt2a.query = orig_mq_2a  # type: ignore[method-assign]
        sb2a.execute_inner_sweep = orig_exec_2a  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", orig_tm_verify)

    # Subcase 2b: Held KRDG? A crossing acq_end returning 308 K MUST NOT reject a 300 K curve.
    _s2b, m2b, st2b, mt2b, sb2b, mb2b = _coupled_backends(initial_temp_k=300.0)
    m2b.loops[1].heater_range = 2
    after_2b = threading.Event()
    krdg_entered_2b = threading.Event()
    krdg_release_2b = threading.Event()
    span_state_2b = {"armed": False, "fired": False}
    orig_mq_2b = mt2b.query
    orig_exec_2b = sb2b.execute_inner_sweep
    orig_stb_2b = st2b.read_stb

    def _mq_2b(cmd: str) -> str:
        if span_state_2b["armed"] and not span_state_2b["fired"] and cmd.strip() == "KRDG? A":
            span_state_2b["fired"] = True
            krdg_entered_2b.set()
            krdg_release_2b.wait(timeout=3.0)
        return orig_mq_2b(cmd)

    def _exec_2b(schema, cancel_token=None, *, on_xe_in_flight=None):
        span_state_2b["armed"] = True
        held = {"ran": False}

        def _stb_2b() -> int:
            if not held["ran"]:
                held["ran"] = True
                krdg_entered_2b.wait(timeout=2.0)
            return orig_stb_2b()

        st2b.read_stb = _stb_2b  # type: ignore[method-assign]
        try:
            out = orig_exec_2b(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            m2b.set_drift_offset(8.0)
            after_2b.set()
            return out
        finally:
            st2b.read_stb = orig_stb_2b  # type: ignore[method-assign]

    def _tm_verify_2b(self: ThermalMonitor, *args, **kwargs):
        if after_2b.is_set():
            krdg_release_2b.set()
        return orig_tm_verify(self, *args, **kwargs)

    mt2b.query = _mq_2b  # type: ignore[method-assign]
    sb2b.execute_inner_sweep = _exec_2b  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", _tm_verify_2b)
    try:
        with pytest.raises(ThermalFaultError) as exc_2b:
            SweepEngine(sb2b, thermal_backend=mb2b).run(plan_1b, tmp_path / "case_2b_span_drift")
        assert krdg_entered_2b.is_set() is True
    finally:
        krdg_release_2b.set()
        mt2b.query = orig_mq_2b  # type: ignore[method-assign]
        sb2b.execute_inner_sweep = orig_exec_2b  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", orig_tm_verify)
    assert sum(1 for op, c in st2b.history if op == "WRITE" and c.strip() == "XE") == 1
    df_2b = RunStore.recover(getattr(exc_2b.value, "run_dir")).dataframe
    assert float(df_2b["meas_temp_A_K"].iloc[-1]) == pytest.approx(300.0, abs=0.5)
    assert bool(df_2b["thermal_drift_ok"].all()) is True
    assert bool(df_2b["thermal_stabilized"].all()) is True

    # Subcase 2c: Safety observation in a boundary-spanning poll MUST still abort via post_safety.
    plan_2c = _thermal_plan(
        setpoints_k=(300.0,),
        drift_policy="fail",
        missing_policy="fail",
        abort_policy="disable_heater",
    )
    _s2c, m2c, st2c, mt2c, sb2c, mb2c = _coupled_backends(initial_temp_k=300.0)
    m2c.loops[1].heater_range = 2
    after_2c = threading.Event()
    krdg_entered_2c = threading.Event()
    krdg_release_2c = threading.Event()
    span_state_2c = {"armed": False, "fired": False}
    orig_mq_2c = mt2c.query
    orig_exec_2c = sb2c.execute_inner_sweep
    orig_stb_2c = st2c.read_stb

    def _mq_2c(cmd: str) -> str:
        c = cmd.strip()
        if span_state_2c["armed"] and not span_state_2c["fired"] and c == "KRDG? A":
            span_state_2c["fired"] = True
            krdg_entered_2c.set()
            krdg_release_2c.wait(timeout=3.0)
        if span_state_2c["fired"] and c == "ALARMST? A":
            return "1,0"
        return orig_mq_2c(cmd)

    def _exec_2c(schema, cancel_token=None, *, on_xe_in_flight=None):
        span_state_2c["armed"] = True
        held = {"ran": False}

        def _stb_2c() -> int:
            if not held["ran"]:
                held["ran"] = True
                krdg_entered_2c.wait(timeout=2.0)
            return orig_stb_2c()

        st2c.read_stb = _stb_2c  # type: ignore[method-assign]
        try:
            out = orig_exec_2c(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            after_2c.set()
            return out
        finally:
            st2c.read_stb = orig_stb_2c  # type: ignore[method-assign]

    def _tm_verify_2c(self: ThermalMonitor, *args, **kwargs):
        if after_2c.is_set():
            krdg_release_2c.set()
        return orig_tm_verify(self, *args, **kwargs)

    mt2c.query = _mq_2c  # type: ignore[method-assign]
    sb2c.execute_inner_sweep = _exec_2c  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", _tm_verify_2c)
    try:
        with pytest.raises(ThermalFaultError, match="alarm"):
            SweepEngine(sb2c, thermal_backend=mb2c).run(plan_2c, tmp_path / "case_2c_span_alarm")
        assert krdg_entered_2c.is_set() is True
    finally:
        krdg_release_2c.set()
        mt2c.query = orig_mq_2c  # type: ignore[method-assign]
        sb2c.execute_inner_sweep = orig_exec_2c  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", orig_tm_verify)

    # Subcase 3: Unit-level same-tick perf_counter_ns spanning read stays out of in_curve.
    th_single = dc_replace(plan_2c.thermal, monitor_channels=("A",))
    spanning_snap = ThermalSnapshot(
        captured_utc="",
        captured_monotonic_s=2.0,
        sequence_id=9,
        readings={
            "A": ThermalReading(
                channel="A",
                sensor_label="A",
                temperature_k=308.0,
                raw_status_code=0,
                status_flags=ThermalReadingStatusFlag(0),
                is_valid=True,
                units="K",
                timestamp_utc="",
                monotonic_s=2.0,
                sequence_id=9,
                completed_monotonic_s=2.0,
                started_perf_ns=1_999_999_500,
                completed_perf_ns=2_000_000_500,
            )
        },
        control_loop=1,
        control_channel="A",
        setpoint_value=300.0,
        setpoint_units="K",
        ramp_enabled=False,
        ramp_rate_k_per_min=0.0,
        is_ramping=False,
        heater_range=2,
        heater_output_pct=15.0,
        heater_status=HeaterStatus.NO_ERROR,
        comm_ok=True,
        poll_started_monotonic_s=2.0,
        poll_started_perf_ns=1_999_999_400,
    )
    in_sp, post_sp = _partition_curve_thermal_snapshots(
        (spanning_snap,),
        pre_snap=None,
        th=th_single,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert in_sp == ()
    assert [s.sequence_id for s in post_sp] == [9]


def test_rereview_late_heater_output_excluded_from_historical_curve_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import math
    from dataclasses import replace as dc_replace

    from pyvar3.engine.sweep_engine import (
        _partition_curve_thermal_snapshots,
        _snapshot_to_thermal_context,
    )
    from pyvar3.instruments.model335 import ThermalMonitor, ThermalReading, ThermalSnapshot
    from pyvar3.instruments.model335_commands import ThermalReadingStatusFlag

    orig_tm_verify = ThermalMonitor.verify_live_control_mapping
    plan = _thermal_plan(
        setpoints_k=(300.0,),
        drift_policy="fail",
        missing_policy="fail",
        abort_policy="disable_heater",
    )
    _s, m_emu, st, mt, sb, mb = _coupled_backends(initial_temp_k=300.0)
    m_emu.loops[1].heater_range = 2
    after_sweep = threading.Event()
    htr_entered = threading.Event()
    htr_release = threading.Event()
    htr_state = {"armed": False, "fired": False}
    orig_mq = mt.query
    orig_exec = sb.execute_inner_sweep
    orig_stb = st.read_stb

    def _mq(cmd: str) -> str:
        c = cmd.strip()
        if c == "HTR? 1":
            if htr_state["armed"] and not htr_state["fired"]:
                htr_state["fired"] = True
                htr_entered.set()
                htr_release.wait(timeout=3.0)
                return "90.0"
            return "90.0" if after_sweep.is_set() else "18.5"
        return orig_mq(cmd)

    def _exec(schema, cancel_token=None, *, on_xe_in_flight=None):
        htr_state["armed"] = True
        held = {"ran": False}

        def _stb() -> int:
            if not held["ran"]:
                held["ran"] = True
                htr_entered.wait(timeout=2.0)
            return orig_stb()

        st.read_stb = _stb  # type: ignore[method-assign]
        try:
            out = orig_exec(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            after_sweep.set()
            return out
        finally:
            st.read_stb = orig_stb  # type: ignore[method-assign]

    def _tm_verify(self: ThermalMonitor, *args, **kwargs):
        if after_sweep.is_set():
            htr_release.set()
        return orig_tm_verify(self, *args, **kwargs)

    mt.query = _mq  # type: ignore[method-assign]
    sb.execute_inner_sweep = _exec  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", _tm_verify)
    try:
        res = SweepEngine(sb, thermal_backend=mb).run(plan, tmp_path / "late_htr")
        assert htr_entered.is_set() is True
    finally:
        htr_release.set()
        mt.query = orig_mq  # type: ignore[method-assign]
        sb.execute_inner_sweep = orig_exec  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", orig_tm_verify)

    df = RunStore.recover(res.run_dir).dataframe
    assert float(df["heater_output_pct"].iloc[-1]) == pytest.approx(18.5)
    assert float(df["meas_temp_A_K"].iloc[-1]) == pytest.approx(300.0, abs=0.5)
    assert bool(df["thermal_drift_ok"].all()) is True

    # Unit checks: without fresh in-window duty, projected heater_output_pct is None/NaN;
    # when HTR? completes <= acq_end on the same monotonic tick, exact duty is retained.
    th_single = dc_replace(plan.thermal, monitor_channels=("A",))

    def _mk_snap(seq: int, htr_pct: float, h_start_ns: int, h_done_ns: int) -> ThermalSnapshot:
        return ThermalSnapshot(
            captured_utc="",
            captured_monotonic_s=2.0,
            sequence_id=seq,
            readings={
                "A": ThermalReading(
                    channel="A",
                    sensor_label="A",
                    temperature_k=300.0,
                    raw_status_code=0,
                    status_flags=ThermalReadingStatusFlag(0),
                    is_valid=True,
                    units="K",
                    timestamp_utc="",
                    monotonic_s=2.0,
                    sequence_id=seq,
                    completed_monotonic_s=2.0,
                    started_perf_ns=1_999_999_100,
                    completed_perf_ns=1_999_999_200,
                )
            },
            control_loop=1,
            control_channel="A",
            setpoint_value=300.0,
            setpoint_units="K",
            ramp_enabled=False,
            ramp_rate_k_per_min=0.0,
            is_ramping=False,
            heater_range=2,
            heater_output_pct=htr_pct,
            heater_status=HeaterStatus.NO_ERROR,
            comm_ok=True,
            poll_started_monotonic_s=2.0,
            poll_started_perf_ns=1_999_999_000,
            heater_output_started_monotonic_s=2.0,
            heater_output_completed_monotonic_s=2.0,
            heater_output_started_perf_ns=h_start_ns,
            heater_output_completed_perf_ns=h_done_ns,
        )

    late_htr_snap = _mk_snap(10, 90.0, 2_000_000_100, 2_000_000_200)
    in_none, post_none = _partition_curve_thermal_snapshots(
        (late_htr_snap,),
        pre_snap=None,
        th=th_single,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert len(in_none) == 1 and in_none[0].heater_output_pct is None
    assert _snapshot_to_thermal_context(
        in_none[0], th=th_single, setpoint_k=300.0, stabilized=True, drift_ok=True, now_s=2.0
    )["heater_output_pct"] is None
    assert len(post_none) == 1 and post_none[0].heater_output_pct == pytest.approx(90.0)

    # Stale pre_snap duty must also NOT be carried forward.
    stale_pre = dc_replace(
        _mk_snap(9, 12.0, 1_900_000_000, 1_900_000_100),
        heater_output_started_monotonic_s=0.0,
        heater_output_completed_monotonic_s=0.0,
    )
    th_tight = dc_replace(th_single, max_chunk_sample_age_s=1.0)
    in_stale, _ = _partition_curve_thermal_snapshots(
        (late_htr_snap,),
        pre_snap=stale_pre,
        th=th_tight,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert in_stale[0].heater_output_pct is None
    assert math.isnan(
        float(
            _snapshot_to_thermal_context(
                stale_pre,
                th=th_tight,
                setpoint_k=300.0,
                stabilized=True,
                drift_ok=True,
                now_s=2.0,
            )["heater_output_pct"]
            or math.nan
        )
    )

    in_window_htr = _mk_snap(11, 42.5, 1_999_999_500, 1_999_999_900)
    in_ok, post_ok = _partition_curve_thermal_snapshots(
        (in_window_htr,),
        pre_snap=None,
        th=th_single,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert len(in_ok) == 1 and in_ok[0].heater_output_pct == pytest.approx(42.5)
    assert post_ok == ()


def test_rereview_sensor_status_and_alarm_qualified_by_own_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from dataclasses import replace as dc_replace

    from pyvar3.engine.sweep_engine import _partition_curve_thermal_snapshots
    from pyvar3.instruments.model335 import ThermalMonitor, ThermalReading, ThermalSnapshot
    from pyvar3.instruments.model335_commands import ThermalReadingStatusFlag

    orig_tm_verify = ThermalMonitor.verify_live_control_mapping

    # Subcase 1a: KRDG? A finishes inside XE, but RDGST? A crosses acq_end returning "0".
    # On a stale window (missing_policy="fail"), the post-cutoff RDGST? MUST NOT rescue it.
    plan_1a = _thermal_plan(
        mode="monitor_only",
        drift_policy="mark_invalid",
        missing_policy="fail",
        abort_policy="hold_current",
        max_chunk_sample_age_s=0.14,
    )
    _s1a, _m1a, st1a, mt1a, sb1a, mb1a = _coupled_backends(initial_temp_k=300.0)
    after_1a = threading.Event()
    st_entered_1a = threading.Event()
    st_release_1a = threading.Event()
    state_1a = {"armed": False, "fired": False}
    orig_mq_1a = mt1a.query
    orig_exec_1a = sb1a.execute_inner_sweep
    orig_stb_1a = st1a.read_stb

    def _mq_1a(cmd: str) -> str:
        c = cmd.strip()
        if state_1a["armed"] and not state_1a["fired"] and c == "RDGST? A":
            state_1a["fired"] = True
            st_entered_1a.set()
            st_release_1a.wait(timeout=3.0)
            return "0"
        return orig_mq_1a(cmd)

    def _exec_1a(schema, cancel_token=None, *, on_xe_in_flight=None):
        state_1a["armed"] = True
        held = {"ran": False}

        def _stb_1a() -> int:
            if not held["ran"]:
                held["ran"] = True
                assert st_entered_1a.wait(timeout=2.0) is True
                time.sleep(0.18)
            return orig_stb_1a()

        st1a.read_stb = _stb_1a  # type: ignore[method-assign]
        try:
            out = orig_exec_1a(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            after_1a.set()
            return out
        finally:
            st1a.read_stb = orig_stb_1a  # type: ignore[method-assign]

    orig_wait_1a = ThermalMonitor.wait_for_fresh_snapshot

    def _wait_1a(self: ThermalMonitor, *args, **kwargs):
        if after_1a.is_set():
            st_release_1a.set()
        return orig_wait_1a(self, *args, **kwargs)

    mt1a.query = _mq_1a  # type: ignore[method-assign]
    sb1a.execute_inner_sweep = _exec_1a  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", _wait_1a)
    try:
        with pytest.raises(ThermalStaleReadingError):
            SweepEngine(sb1a, thermal_backend=mb1a).run(plan_1a, tmp_path / "rdgst_stale")
        assert st_entered_1a.is_set() is True
    finally:
        st_release_1a.set()
        mt1a.query = orig_mq_1a  # type: ignore[method-assign]
        sb1a.execute_inner_sweep = orig_exec_1a  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", orig_wait_1a)

    # Subcase 1b: Stable 300 K curve; KRDG? A finishes inside XE, RDGST? A crosses acq_end
    # returning "16" (invalid). Completed curve MUST NOT be invalidated by post-cutoff RDGST?.
    plan_1b = _thermal_plan(
        setpoints_k=(300.0,),
        drift_policy="fail",
        missing_policy="fail",
        abort_policy="disable_heater",
    )
    _s1b, m1b, st1b, mt1b, sb1b, mb1b = _coupled_backends(initial_temp_k=300.0)
    m1b.loops[1].heater_range = 2
    after_1b = threading.Event()
    st_entered_1b = threading.Event()
    st_release_1b = threading.Event()
    state_1b = {"armed": False, "fired": False}
    orig_mq_1b = mt1b.query
    orig_exec_1b = sb1b.execute_inner_sweep
    orig_stb_1b = st1b.read_stb

    def _mq_1b(cmd: str) -> str:
        c = cmd.strip()
        if state_1b["armed"] and not state_1b["fired"] and c == "RDGST? A":
            state_1b["fired"] = True
            st_entered_1b.set()
            st_release_1b.wait(timeout=3.0)
            return "16"
        return orig_mq_1b(cmd)

    def _exec_1b(schema, cancel_token=None, *, on_xe_in_flight=None):
        state_1b["armed"] = True
        held = {"ran": False}

        def _stb_1b() -> int:
            if not held["ran"]:
                held["ran"] = True
                assert st_entered_1b.wait(timeout=2.0) is True
            return orig_stb_1b()

        st1b.read_stb = _stb_1b  # type: ignore[method-assign]
        try:
            out = orig_exec_1b(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            after_1b.set()
            return out
        finally:
            st1b.read_stb = orig_stb_1b  # type: ignore[method-assign]

    def _tm_verify_1b(self: ThermalMonitor, *args, **kwargs):
        if after_1b.is_set():
            st_release_1b.set()
        return orig_tm_verify(self, *args, **kwargs)

    mt1b.query = _mq_1b  # type: ignore[method-assign]
    sb1b.execute_inner_sweep = _exec_1b  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", _tm_verify_1b)
    try:
        res_1b = SweepEngine(sb1b, thermal_backend=mb1b).run(plan_1b, tmp_path / "rdgst_late_bad")
        assert st_entered_1b.is_set() is True
    finally:
        st_release_1b.set()
        mt1b.query = orig_mq_1b  # type: ignore[method-assign]
        sb1b.execute_inner_sweep = orig_exec_1b  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", orig_tm_verify)
    df_1b = RunStore.recover(res_1b.run_dir).dataframe
    assert float(df_1b["meas_temp_A_K"].iloc[-1]) == pytest.approx(300.0, abs=0.5)
    assert set(df_1b["temp_A_status"].unique()) == {"000"}
    assert bool(df_1b["temp_A_valid"].all()) is True
    assert bool(df_1b["thermal_stabilized"].all()) is True
    assert bool(df_1b["thermal_drift_ok"].all()) is True

    # Subcase 1c: KRDG? A & RDGST? A finish inside XE, ALARMST? A crosses acq_end returning "1,0".
    # In monitor_only + mark_invalid, historical curve rows remain alarm-free;
    # in controlled_sweep + fail, post_safety still aborts on the late alarm.
    plan_1c_hist = _thermal_plan(
        mode="monitor_only",
        drift_policy="mark_invalid",
        missing_policy="mark_invalid",
        abort_policy="hold_current",
    )
    _s1ch, _m1ch, st1ch, mt1ch, sb1ch, mb1ch = _coupled_backends(initial_temp_k=300.0)
    after_1ch = threading.Event()
    al_entered_1ch = threading.Event()
    al_release_1ch = threading.Event()
    state_1ch = {"armed": False, "fired": False}
    orig_mq_1ch = mt1ch.query
    orig_exec_1ch = sb1ch.execute_inner_sweep
    orig_stb_1ch = st1ch.read_stb

    def _mq_1ch(cmd: str) -> str:
        c = cmd.strip()
        if state_1ch["armed"] and not state_1ch["fired"] and c == "ALARMST? A":
            state_1ch["fired"] = True
            al_entered_1ch.set()
            al_release_1ch.wait(timeout=3.0)
            return "1,0"
        return orig_mq_1ch(cmd)

    def _exec_1ch(schema, cancel_token=None, *, on_xe_in_flight=None):
        state_1ch["armed"] = True
        held = {"ran": False}

        def _stb_1ch() -> int:
            if not held["ran"]:
                held["ran"] = True
                assert al_entered_1ch.wait(timeout=2.0) is True
            return orig_stb_1ch()

        st1ch.read_stb = _stb_1ch  # type: ignore[method-assign]
        try:
            out = orig_exec_1ch(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            after_1ch.set()
            return out
        finally:
            st1ch.read_stb = orig_stb_1ch  # type: ignore[method-assign]

    def _wait_1ch(self: ThermalMonitor, *args, **kwargs):
        if after_1ch.is_set():
            al_release_1ch.set()
        return orig_wait_1a(self, *args, **kwargs)

    mt1ch.query = _mq_1ch  # type: ignore[method-assign]
    sb1ch.execute_inner_sweep = _exec_1ch  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", _wait_1ch)
    try:
        res_1ch = SweepEngine(sb1ch, thermal_backend=mb1ch).run(
            plan_1c_hist, tmp_path / "alarm_late_hist"
        )
        assert al_entered_1ch.is_set() is True
    finally:
        al_release_1ch.set()
        mt1ch.query = orig_mq_1ch  # type: ignore[method-assign]
        sb1ch.execute_inner_sweep = orig_exec_1ch  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", orig_wait_1a)
    df_1ch = RunStore.recover(res_1ch.run_dir).dataframe
    assert bool(df_1ch["temp_A_valid"].all()) is True
    assert bool((df_1ch["temp_A_alarm_high"] == False).all()) is True  # noqa: E712
    assert bool(df_1ch["thermal_stabilized"].all()) is False
    assert bool(df_1ch["thermal_drift_ok"].all()) is True

    _s1cs, m1cs, st1cs, mt1cs, sb1cs, mb1cs = _coupled_backends(initial_temp_k=300.0)
    m1cs.loops[1].heater_range = 2
    after_1cs = threading.Event()
    al_entered_1cs = threading.Event()
    al_release_1cs = threading.Event()
    state_1cs = {"armed": False, "fired": False}
    orig_mq_1cs = mt1cs.query
    orig_exec_1cs = sb1cs.execute_inner_sweep
    orig_stb_1cs = st1cs.read_stb

    def _mq_1cs(cmd: str) -> str:
        c = cmd.strip()
        if state_1cs["armed"] and not state_1cs["fired"] and c == "ALARMST? A":
            state_1cs["fired"] = True
            al_entered_1cs.set()
            al_release_1cs.wait(timeout=3.0)
            return "1,0"
        return orig_mq_1cs(cmd)

    def _exec_1cs(schema, cancel_token=None, *, on_xe_in_flight=None):
        state_1cs["armed"] = True
        held = {"ran": False}

        def _stb_1cs() -> int:
            if not held["ran"]:
                held["ran"] = True
                assert al_entered_1cs.wait(timeout=2.0) is True
            return orig_stb_1cs()

        st1cs.read_stb = _stb_1cs  # type: ignore[method-assign]
        try:
            out = orig_exec_1cs(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            after_1cs.set()
            return out
        finally:
            st1cs.read_stb = orig_stb_1cs  # type: ignore[method-assign]

    def _tm_verify_1cs(self: ThermalMonitor, *args, **kwargs):
        if after_1cs.is_set():
            al_release_1cs.set()
        return orig_tm_verify(self, *args, **kwargs)

    mt1cs.query = _mq_1cs  # type: ignore[method-assign]
    sb1cs.execute_inner_sweep = _exec_1cs  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", _tm_verify_1cs)
    try:
        with pytest.raises(ThermalFaultError, match="alarm"):
            SweepEngine(sb1cs, thermal_backend=mb1cs).run(plan_1b, tmp_path / "alarm_late_safe")
        assert al_entered_1cs.is_set() is True
    finally:
        al_release_1cs.set()
        mt1cs.query = orig_mq_1cs  # type: ignore[method-assign]
        sb1cs.execute_inner_sweep = orig_exec_1cs  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", orig_tm_verify)

    # Subcase 1d: Same-tick perf_counter_ns unit checks and ThermalReading.to_dict().
    def _mk_r(
        ch: str,
        seq: int,
        *,
        temp_k: float = 300.0,
        raw_status: int = 0,
        alarm_high: bool = False,
        k_ns: tuple[int, int] = (1_999_999_100, 1_999_999_200),
        s_ns: tuple[int, int] = (1_999_999_300, 1_999_999_400),
        a_ns: tuple[int, int] = (1_999_999_500, 1_999_999_600),
    ) -> ThermalReading:
        return ThermalReading(
            channel=ch,
            sensor_label=ch,
            temperature_k=temp_k,
            raw_status_code=raw_status,
            status_flags=ThermalReadingStatusFlag(raw_status),
            is_valid=(raw_status == 0),
            units="K",
            timestamp_utc="",
            monotonic_s=2.0,
            sequence_id=seq,
            alarm_high=alarm_high,
            completed_monotonic_s=2.0,
            started_perf_ns=k_ns[0],
            completed_perf_ns=k_ns[1],
            status_started_monotonic_s=2.0,
            status_completed_monotonic_s=2.0,
            status_started_perf_ns=s_ns[0],
            status_completed_perf_ns=s_ns[1],
            alarm_started_monotonic_s=2.0,
            alarm_completed_monotonic_s=2.0,
            alarm_started_perf_ns=a_ns[0],
            alarm_completed_perf_ns=a_ns[1],
        )

    def _mk_s(
        seq: int,
        readings: dict[str, ThermalReading],
        observed_alarms: dict[str, tuple[bool, bool]] | None = None,
    ) -> ThermalSnapshot:
        return ThermalSnapshot(
            captured_utc="",
            captured_monotonic_s=2.0,
            sequence_id=seq,
            readings=readings,
            control_loop=1,
            control_channel="A",
            setpoint_value=300.0,
            setpoint_units="K",
            ramp_enabled=False,
            ramp_rate_k_per_min=0.0,
            is_ramping=False,
            heater_range=2,
            heater_output_pct=15.0,
            heater_status=HeaterStatus.NO_ERROR,
            comm_ok=True,
            observed_alarms=observed_alarms or {},
            poll_started_monotonic_s=2.0,
            poll_started_perf_ns=1_999_999_000,
        )

    th_one = dc_replace(plan_1b.thermal, monitor_channels=("A",))
    th_two = dc_replace(plan_1b.thermal, monitor_channels=("A", "B"))
    r_bad_pre = _mk_r("A", 1, raw_status=16)
    r_post_good_st = _mk_r("A", 2, raw_status=0, s_ns=(1_999_999_900, 2_000_000_100))
    in_st, post_st = _partition_curve_thermal_snapshots(
        (_mk_s(2, {"A": r_post_good_st}),),
        pre_snap=_mk_s(1, {"A": r_bad_pre}),
        th=th_one,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert in_st == ()
    assert [s.sequence_id for s in post_st] == [2]

    r_alarm_pre = _mk_r("A", 3, alarm_high=True)
    r_post_clear_al = _mk_r("A", 4, alarm_high=False, a_ns=(2_000_000_050, 2_000_000_100))
    in_al, post_al = _partition_curve_thermal_snapshots(
        (_mk_s(4, {"A": r_post_clear_al}),),
        pre_snap=_mk_s(3, {"A": r_alarm_pre}, {"A": (True, False)}),
        th=th_one,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert in_al == ()
    assert [s.sequence_id for s in post_al] == [4]

    # Two-channel poll: A wholly in-curve, B's ALARMST? post-cutoff with alarm ->
    # projected in_curve keeps new A, restores prior B, strips B from observed_alarms;
    # post_safety keeps raw B alarm.
    pre_two = _mk_s(5, {"A": _mk_r("A", 5), "B": _mk_r("B", 5, temp_k=299.0)})
    snap_two = _mk_s(
        6,
        {
            "A": _mk_r("A", 6, temp_k=300.2),
            "B": _mk_r("B", 6, temp_k=305.0, alarm_high=True, a_ns=(2_000_000_100, 2_000_000_200)),
        },
        {"B": (True, False)},
    )
    in_two, post_two = _partition_curve_thermal_snapshots(
        (snap_two,),
        pre_snap=pre_two,
        th=th_two,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert len(in_two) == 1 and len(post_two) == 1
    assert in_two[0].readings["A"].temperature_k == pytest.approx(300.2)
    assert in_two[0].readings["B"].temperature_k == pytest.approx(299.0)
    assert in_two[0].readings["B"].alarm_active is False
    assert "B" not in in_two[0].observed_alarms
    assert post_two[0].observed_alarms["B"] == (True, False)

    # All three intervals finishing <= acq_end_perf_ns stay in in_curve only.
    r_all_in = _mk_r("A", 7, a_ns=(1_999_999_800, 2_000_000_000))
    in_all, post_all = _partition_curve_thermal_snapshots(
        (_mk_s(7, {"A": r_all_in}),),
        pre_snap=None,
        th=th_one,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert [s.sequence_id for s in in_all] == [7]
    assert post_all == ()
    rd_dict = r_all_in.to_dict()
    for key in (
        "status_started_monotonic_s",
        "status_completed_monotonic_s",
        "status_started_perf_ns",
        "status_completed_perf_ns",
        "alarm_started_monotonic_s",
        "alarm_completed_monotonic_s",
        "alarm_started_perf_ns",
        "alarm_completed_perf_ns",
    ):
        assert key in rd_dict


def test_rereview_in_curve_invalid_status_and_partial_poll_alarm_intervals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve definite in-curve errors and exclude post-curve partial-poll alarms."""
    import math
    from dataclasses import replace as dc_replace

    import pandas as pd

    from pyvar3.engine.sweep_engine import _partition_curve_thermal_snapshots
    from pyvar3.instruments.model335 import ThermalMonitor, ThermalReading, ThermalSnapshot
    from pyvar3.instruments.model335_commands import ThermalReadingStatusFlag

    orig_wait = ThermalMonitor.wait_for_fresh_snapshot
    orig_verify = ThermalMonitor.verify_live_control_mapping

    # Case 1: End-to-end single-channel monitor_only + mark_invalid where KRDG? A and
    # invalid RDGST? A (16) finish in-curve while ALARMST? A (1,0) finishes post-cutoff.
    plan_hist = _thermal_plan(
        mode="monitor_only",
        drift_policy="mark_invalid",
        missing_policy="mark_invalid",
        abort_policy="hold_current",
    )
    _s1, _m1, st1, mt1, sb1, mb1 = _coupled_backends(initial_temp_k=300.0)
    after_1 = threading.Event()
    al_entered_1 = threading.Event()
    al_release_1 = threading.Event()
    state_1 = {"armed": False, "fired": False}
    orig_mq_1 = mt1.query
    orig_exec_1 = sb1.execute_inner_sweep
    orig_stb_1 = st1.read_stb

    def _mq_1(cmd: str) -> str:
        c = cmd.strip()
        if state_1["armed"] and not state_1["fired"]:
            if c == "RDGST? A":
                return "16"
            if c == "ALARMST? A":
                state_1["fired"] = True
                al_entered_1.set()
                al_release_1.wait(timeout=3.0)
                return "1,0"
        return orig_mq_1(cmd)

    def _exec_1(schema, cancel_token=None, *, on_xe_in_flight=None):
        state_1["armed"] = True
        held = {"ran": False}

        def _stb_1() -> int:
            if not held["ran"]:
                held["ran"] = True
                assert al_entered_1.wait(timeout=2.0) is True
            return orig_stb_1()

        st1.read_stb = _stb_1  # type: ignore[method-assign]
        try:
            out = orig_exec_1(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            after_1.set()
            return out
        finally:
            st1.read_stb = orig_stb_1  # type: ignore[method-assign]

    def _wait_1(self: ThermalMonitor, *args, **kwargs):
        if after_1.is_set():
            al_release_1.set()
        return orig_wait(self, *args, **kwargs)

    mt1.query = _mq_1  # type: ignore[method-assign]
    sb1.execute_inner_sweep = _exec_1  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", _wait_1)
    try:
        res_1 = SweepEngine(sb1, thermal_backend=mb1).run(
            plan_hist, tmp_path / "bad_rdgst_late_alarm"
        )
        assert al_entered_1.is_set() is True
    finally:
        al_release_1.set()
        mt1.query = orig_mq_1  # type: ignore[method-assign]
        sb1.execute_inner_sweep = orig_exec_1  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", orig_wait)
    df_1 = RunStore.recover(res_1.run_dir).dataframe
    assert bool(df_1["temp_A_valid"].any()) is False
    assert bool((df_1["temp_A_status"] == "016").all()) is True
    assert bool(df_1["thermal_drift_ok"].any()) is False
    assert bool(pd.isna(df_1["temp_A_alarm_high"]).all()) is True
    assert bool(pd.isna(df_1["temp_A_alarm_low"]).all()) is True

    # Case 2: Same-tick unit checks for partial field intervals and to_dict().
    def _mk_r(
        ch: str,
        seq: int,
        *,
        temp_k: float = 300.0,
        raw_status: int = 0,
        is_valid: bool | None = None,
        alarm_high: bool = False,
        alarm_low: bool = False,
        k_ns: tuple[int, int] = (1_999_999_100, 1_999_999_200),
        s_ns: tuple[int, int] = (1_999_999_300, 1_999_999_400),
        a_ns: tuple[int, int] = (1_999_999_500, 1_999_999_600),
    ) -> ThermalReading:
        eff_valid = (raw_status == 0) if is_valid is None else is_valid
        return ThermalReading(
            channel=ch,
            sensor_label=ch,
            temperature_k=temp_k,
            raw_status_code=raw_status,
            status_flags=ThermalReadingStatusFlag(raw_status),
            is_valid=eff_valid,
            units="K",
            timestamp_utc="",
            monotonic_s=2.0,
            sequence_id=seq,
            alarm_high=alarm_high,
            alarm_low=alarm_low,
            completed_monotonic_s=2.0,
            started_perf_ns=k_ns[0],
            completed_perf_ns=k_ns[1],
            status_started_monotonic_s=2.0,
            status_completed_monotonic_s=2.0,
            status_started_perf_ns=s_ns[0],
            status_completed_perf_ns=s_ns[1],
            alarm_started_monotonic_s=2.0,
            alarm_completed_monotonic_s=2.0,
            alarm_started_perf_ns=a_ns[0],
            alarm_completed_perf_ns=a_ns[1],
        )

    def _mk_s(
        seq: int,
        readings: dict[str, ThermalReading],
        *,
        comm_ok: bool = True,
        observed_alarms: dict[str, tuple[bool, bool]] | None = None,
        observed_alarm_intervals: dict[
            str, tuple[float | None, int | None, float | None, int | None]
        ]
        | None = None,
    ) -> ThermalSnapshot:
        return ThermalSnapshot(
            captured_utc="",
            captured_monotonic_s=2.0,
            sequence_id=seq,
            readings=readings,
            control_loop=1,
            control_channel="A",
            setpoint_value=300.0,
            setpoint_units="K",
            ramp_enabled=False,
            ramp_rate_k_per_min=0.0,
            is_ramping=False,
            heater_range=2,
            heater_output_pct=15.0,
            heater_status=HeaterStatus.NO_ERROR,
            comm_ok=comm_ok,
            observed_alarms=observed_alarms or {},
            observed_alarm_intervals=observed_alarm_intervals or {},
            poll_started_monotonic_s=2.0,
            poll_started_perf_ns=1_999_999_000,
        )

    th_one = dc_replace(plan_hist.thermal, monitor_channels=("A",))
    th_two = dc_replace(plan_hist.thermal, monitor_channels=("A", "B"))

    # Single-channel: KRDG?+RDGST? (16) in-curve, ALARMST? (1,0) spanning cutoff.
    pre_ok = _mk_s(1, {"A": _mk_r("A", 1)})
    bad_s_late_a = _mk_s(
        2,
        {
            "A": _mk_r(
                "A",
                2,
                temp_k=math.nan,
                raw_status=16,
                alarm_high=True,
                a_ns=(1_999_999_900, 2_000_000_100),
            )
        },
        observed_alarms={"A": (True, False)},
        observed_alarm_intervals={"A": (2.0, 1_999_999_900, 2.0, 2_000_000_100)},
    )
    in_sc, post_sc = _partition_curve_thermal_snapshots(
        (bad_s_late_a,),
        pre_snap=pre_ok,
        th=th_one,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert len(in_sc) == 1 and len(post_sc) == 1
    assert in_sc[0].readings["A"].raw_status_code == 16
    assert in_sc[0].readings["A"].is_valid is False
    assert in_sc[0].readings["A"].alarm_active is False
    assert in_sc[0].readings["A"].alarm_known is False
    assert "A" not in in_sc[0].observed_alarms
    assert "A" not in in_sc[0].observed_alarm_intervals
    assert post_sc[0].readings["A"].alarm_high is True
    assert post_sc[0].observed_alarms["A"] == (True, False)
    assert "alarm_known" in in_sc[0].readings["A"].to_dict()
    assert "observed_alarm_intervals" in post_sc[0].to_dict()

    # Two-channel: A wholly in-curve, B has invalid RDGST? in-curve + late ALARMST?.
    pre_two = _mk_s(3, {"A": _mk_r("A", 3), "B": _mk_r("B", 3, temp_k=299.0)})
    snap_two = _mk_s(
        4,
        {
            "A": _mk_r("A", 4, temp_k=300.2),
            "B": _mk_r(
                "B",
                4,
                temp_k=math.nan,
                raw_status=16,
                alarm_high=True,
                a_ns=(2_000_000_100, 2_000_000_200),
            ),
        },
        observed_alarms={"B": (True, False)},
        observed_alarm_intervals={"B": (2.0, 2_000_000_100, 2.0, 2_000_000_200)},
    )
    in_two, post_two = _partition_curve_thermal_snapshots(
        (snap_two,),
        pre_snap=pre_two,
        th=th_two,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert len(in_two) == 1 and len(post_two) == 1
    assert in_two[0].readings["A"].temperature_k == pytest.approx(300.2)
    assert in_two[0].readings["B"].raw_status_code == 16
    assert in_two[0].readings["B"].is_valid is False
    assert in_two[0].readings["B"].alarm_known is False
    assert "B" not in in_two[0].observed_alarms
    assert post_two[0].observed_alarms["B"] == (True, False)

    # Synthetic out-of-order: KRDG? spanning, RDGST? (16) in-curve, ALARMST? post-curve.
    syn_s_bad = _mk_s(
        5,
        {
            "A": _mk_r(
                "A",
                5,
                temp_k=305.0,
                raw_status=16,
                alarm_high=True,
                k_ns=(1_999_999_900, 2_000_000_100),
                a_ns=(2_000_000_100, 2_000_000_200),
            )
        },
    )
    in_syn_s, _post_syn_s = _partition_curve_thermal_snapshots(
        (syn_s_bad,),
        pre_snap=pre_ok,
        th=th_one,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert len(in_syn_s) == 1
    assert in_syn_s[0].readings["A"].raw_status_code == 16
    assert math.isnan(in_syn_s[0].readings["A"].temperature_k)
    assert in_syn_s[0].readings["A"].alarm_known is False

    # Synthetic out-of-order: KRDG?/RDGST? post-curve, ALARMST? (1,0) in-curve.
    syn_a_bad = _mk_s(
        6,
        {
            "A": _mk_r(
                "A",
                6,
                temp_k=305.0,
                raw_status=16,
                alarm_high=True,
                k_ns=(2_000_000_050, 2_000_000_100),
                s_ns=(2_000_000_110, 2_000_000_120),
                a_ns=(1_999_999_500, 1_999_999_600),
            )
        },
    )
    in_syn_a, _post_syn_a = _partition_curve_thermal_snapshots(
        (syn_a_bad,),
        pre_snap=pre_ok,
        th=th_one,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert len(in_syn_a) == 1
    assert in_syn_a[0].readings["A"].alarm_high is True
    assert in_syn_a[0].readings["A"].alarm_known is True
    assert in_syn_a[0].readings["A"].is_valid is False
    assert in_syn_a[0].readings["A"].raw_status_code == 0
    assert math.isnan(in_syn_a[0].readings["A"].temperature_k)

    # Case 3: End-to-end failed partial poll where ALARMST? A (1,0) finishes post-cutoff
    # and SETP? 1 subsequently times out.
    _s3h, _m3h, st3h, mt3h, sb3h, mb3h = _coupled_backends(initial_temp_k=300.0)
    after_3h = threading.Event()
    al_entered_3h = threading.Event()
    al_release_3h = threading.Event()
    state_3h = {"armed": False, "fired": False}
    orig_mq_3h = mt3h.query
    orig_exec_3h = sb3h.execute_inner_sweep
    orig_stb_3h = st3h.read_stb

    def _mq_3h(cmd: str) -> str:
        c = cmd.strip()
        if state_3h["armed"] and not state_3h["fired"]:
            if c == "ALARMST? A":
                state_3h["fired"] = True
                al_entered_3h.set()
                al_release_3h.wait(timeout=3.0)
                return "1,0"
        if state_3h["fired"] and c == "SETP? 1":
            raise TimeoutError("simulated SETP? timeout after late ALARMST?")
        return orig_mq_3h(cmd)

    def _exec_3h(schema, cancel_token=None, *, on_xe_in_flight=None):
        state_3h["armed"] = True
        held = {"ran": False}

        def _stb_3h() -> int:
            if not held["ran"]:
                held["ran"] = True
                assert al_entered_3h.wait(timeout=2.0) is True
            return orig_stb_3h()

        st3h.read_stb = _stb_3h  # type: ignore[method-assign]
        try:
            out = orig_exec_3h(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            after_3h.set()
            return out
        finally:
            st3h.read_stb = orig_stb_3h  # type: ignore[method-assign]

    def _wait_3h(self: ThermalMonitor, *args, **kwargs):
        if after_3h.is_set():
            al_release_3h.set()
        return orig_wait(self, *args, **kwargs)

    mt3h.query = _mq_3h  # type: ignore[method-assign]
    sb3h.execute_inner_sweep = _exec_3h  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", _wait_3h)
    try:
        res_3h = SweepEngine(sb3h, thermal_backend=mb3h).run(
            plan_hist, tmp_path / "partial_poll_late_alarm_hist"
        )
        assert al_entered_3h.is_set() is True
    finally:
        al_release_3h.set()
        mt3h.query = orig_mq_3h  # type: ignore[method-assign]
        sb3h.execute_inner_sweep = orig_exec_3h  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", orig_wait)
    df_3h = RunStore.recover(res_3h.run_dir).dataframe
    assert bool(df_3h["temp_A_valid"].any()) is False
    assert bool((df_3h["temp_A_status"] == "MISSING").all()) is True
    assert bool(pd.isna(df_3h["temp_A_alarm_high"]).all()) is True
    assert bool(pd.isna(df_3h["temp_A_alarm_low"]).all()) is True

    # Same partial-poll timing in controlled_sweep (missing_policy="mark_invalid" so
    # post_chk does not mask post_safety) still aborts safely on the late alarm.
    plan_safe = _thermal_plan(
        mode="controlled_sweep",
        setpoints_k=(300.0,),
        drift_policy="fail",
        missing_policy="mark_invalid",
        abort_policy="disable_heater",
    )
    _s3s, m3s, st3s, mt3s, sb3s, mb3s = _coupled_backends(initial_temp_k=300.0)
    m3s.loops[1].heater_range = 2
    after_3s = threading.Event()
    al_entered_3s = threading.Event()
    al_release_3s = threading.Event()
    state_3s = {"armed": False, "fired": False}
    orig_mq_3s = mt3s.query
    orig_exec_3s = sb3s.execute_inner_sweep
    orig_stb_3s = st3s.read_stb

    def _mq_3s(cmd: str) -> str:
        c = cmd.strip()
        if state_3s["armed"] and not state_3s["fired"] and c == "ALARMST? A":
            state_3s["fired"] = True
            al_entered_3s.set()
            al_release_3s.wait(timeout=3.0)
            return "1,0"
        if state_3s["fired"] and c == "SETP? 1":
            raise TimeoutError("simulated SETP? timeout after late ALARMST?")
        return orig_mq_3s(cmd)

    def _exec_3s(schema, cancel_token=None, *, on_xe_in_flight=None):
        state_3s["armed"] = True
        held = {"ran": False}

        def _stb_3s() -> int:
            if not held["ran"]:
                held["ran"] = True
                assert al_entered_3s.wait(timeout=2.0) is True
            return orig_stb_3s()

        st3s.read_stb = _stb_3s  # type: ignore[method-assign]
        try:
            out = orig_exec_3s(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            after_3s.set()
            return out
        finally:
            st3s.read_stb = orig_stb_3s  # type: ignore[method-assign]

    def _verify_3s(self: ThermalMonitor, *args, **kwargs):
        if after_3s.is_set():
            al_release_3s.set()
        return orig_verify(self, *args, **kwargs)

    mt3s.query = _mq_3s  # type: ignore[method-assign]
    sb3s.execute_inner_sweep = _exec_3s  # type: ignore[method-assign]
    monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", _verify_3s)
    try:
        with pytest.raises(ThermalFaultError, match="alarm"):
            SweepEngine(sb3s, thermal_backend=mb3s).run(
                plan_safe, tmp_path / "partial_poll_late_alarm_safe"
            )
        assert al_entered_3s.is_set() is True
    finally:
        al_release_3s.set()
        mt3s.query = orig_mq_3s  # type: ignore[method-assign]
        sb3s.execute_inner_sweep = orig_exec_3s  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "verify_live_control_mapping", orig_verify)

    # Case 4: Mixed err_snap keeps in-curve A alarm, strips post-curve B alarm,
    # and preserves legacy synthetic err_snap without observed_alarm_intervals.
    err_mixed = _mk_s(
        7,
        {},
        comm_ok=False,
        observed_alarms={"A": (True, False), "B": (False, True)},
        observed_alarm_intervals={
            "A": (2.0, 1_999_999_500, 2.0, 1_999_999_600),
            "B": (2.0, 1_999_999_900, 2.0, 2_000_000_100),
        },
    )
    in_em, post_em = _partition_curve_thermal_snapshots(
        (err_mixed,),
        pre_snap=None,
        th=th_two,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert len(in_em) == 1 and len(post_em) == 1
    assert dict(in_em[0].observed_alarms) == {"A": (True, False)}
    assert dict(post_em[0].observed_alarms) == {"A": (True, False), "B": (False, True)}

    err_legacy = _mk_s(8, {}, comm_ok=False, observed_alarms={"A": (True, False)})
    in_el, post_el = _partition_curve_thermal_snapshots(
        (err_legacy,),
        pre_snap=None,
        th=th_one,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
    )
    assert len(in_el) == 1 and len(post_el) == 1
    assert dict(in_el[0].observed_alarms) == {"A": (True, False)}


def test_rereview_in_curve_drift_late_alarm_and_partial_poll_drift_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve in-curve drift when ALARMST? is late or a later SETP? times out."""
    from dataclasses import replace as dc_replace

    import pandas as pd

    from pyvar3.engine.sweep_engine import (
        _check_thermal_snapshot,
        _evaluate_thermal_window,
        _partition_curve_thermal_snapshots,
    )
    from pyvar3.instruments.model335 import ThermalMonitor, ThermalReading, ThermalSnapshot
    from pyvar3.instruments.model335_commands import ThermalReadingStatusFlag

    orig_wait = ThermalMonitor.wait_for_fresh_snapshot

    # Case 1: End-to-end KRDG? A (308 K, drifted) + RDGST? A (0, valid) complete in-curve
    # while clear ALARMST? A (0,0) completes post-cutoff.
    for idx, (drift_pol, run_name) in enumerate(
        (("fail", "drift_late_alarm_fail"), ("mark_invalid", "drift_late_alarm_mark"))
    ):
        plan_1 = _thermal_plan(
            mode="controlled_sweep",
            setpoints_k=(300.0,),
            drift_policy=drift_pol,
            missing_policy="mark_invalid",
            abort_policy="hold_current",
        )
        _s1, m1, st1, mt1, sb1, mb1 = _coupled_backends(initial_temp_k=300.0)
        m1.loops[1].heater_range = 2
        after_1 = threading.Event()
        al_entered_1 = threading.Event()
        al_release_1 = threading.Event()
        state_1 = {"armed": False, "fired": False}
        orig_mq_1 = mt1.query
        orig_exec_1 = sb1.execute_inner_sweep
        orig_stb_1 = st1.read_stb

        def _mq_1(
            cmd: str,
            _orig=orig_mq_1,
            _st=state_1,
            _ent=al_entered_1,
            _rel=al_release_1,
        ) -> str:
            c = cmd.strip()
            if _st["armed"] and not _st["fired"]:
                if c == "KRDG? A":
                    return "308.0"
                if c == "RDGST? A":
                    return "0"
                if c == "ALARMST? A":
                    _st["fired"] = True
                    _ent.set()
                    _rel.wait(timeout=3.0)
                    return "0,0"
            return _orig(cmd)

        def _exec_1(
            schema,
            cancel_token=None,
            *,
            on_xe_in_flight=None,
            _orig=orig_exec_1,
            _orig_stb=orig_stb_1,
            _st_dev=st1,
            _st=state_1,
            _ent=al_entered_1,
            _after=after_1,
        ):
            _st["armed"] = True
            held = {"ran": False}

            def _stb_1() -> int:
                if not held["ran"]:
                    held["ran"] = True
                    assert _ent.wait(timeout=2.0) is True
                return _orig_stb()

            _st_dev.read_stb = _stb_1  # type: ignore[method-assign]
            try:
                out = _orig(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
                _after.set()
                return out
            finally:
                _st_dev.read_stb = _orig_stb  # type: ignore[method-assign]

        def _wait_1(
            self: ThermalMonitor,
            *args,
            _after=after_1,
            _rel=al_release_1,
            **kwargs,
        ):
            if _after.is_set():
                _rel.set()
            return orig_wait(self, *args, **kwargs)

        mt1.query = _mq_1  # type: ignore[method-assign]
        sb1.execute_inner_sweep = _exec_1  # type: ignore[method-assign]
        monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", _wait_1)
        try:
            if idx == 0:
                with pytest.raises(ThermalFaultError, match="drifted"):
                    SweepEngine(sb1, thermal_backend=mb1).run(plan_1, tmp_path / run_name)
                assert al_entered_1.is_set() is True
            else:
                res_1 = SweepEngine(sb1, thermal_backend=mb1).run(plan_1, tmp_path / run_name)
                assert al_entered_1.is_set() is True
                df_1 = RunStore.recover(res_1.run_dir).dataframe
                assert all(
                    float(v) == pytest.approx(308.0) for v in df_1["meas_temp_A_K"]
                )
                assert bool(df_1["temp_A_valid"].all()) is True
                assert bool((df_1["temp_A_status"] == "000").all()) is True
                assert bool(df_1["thermal_drift_ok"].any()) is False
                assert bool(pd.isna(df_1["temp_A_alarm_high"]).all()) is True
                assert bool(pd.isna(df_1["temp_A_alarm_low"]).all()) is True
        finally:
            al_release_1.set()
            mt1.query = orig_mq_1  # type: ignore[method-assign]
            sb1.execute_inner_sweep = orig_exec_1  # type: ignore[method-assign]
            monkeypatch.setattr(ThermalMonitor, "wait_for_fresh_snapshot", orig_wait)

    # Case 2: End-to-end completed in-curve A (308 K, status=0, clear alarm) followed by
    # unrelated SETP? timeout -> drift preserved, never turned into MISSING.
    for drift_pol, missing_pol, match_rx, run_name in (
        ("fail", "mark_invalid", "drifted", "partial_poll_drift_fail_on_drift"),
        ("fail", "fail", "comm error", "partial_poll_drift_fail_on_comm"),
        ("mark_invalid", "mark_invalid", None, "partial_poll_drift_mark"),
    ):
        plan_2 = _thermal_plan(
            mode="controlled_sweep",
            setpoints_k=(300.0,),
            drift_policy=drift_pol,
            missing_policy=missing_pol,
            abort_policy="hold_current",
        )
        _s2, m2, st2, mt2, sb2, mb2 = _coupled_backends(initial_temp_k=300.0)
        m2.loops[1].heater_range = 2
        setp_entered_2 = threading.Event()
        state_2 = {"armed": False, "fired": False}
        orig_mq_2 = mt2.query
        orig_exec_2 = sb2.execute_inner_sweep
        orig_stb_2 = st2.read_stb

        def _mq_2(
            cmd: str,
            _orig=orig_mq_2,
            _st=state_2,
            _ent=setp_entered_2,
        ) -> str:
            c = cmd.strip()
            if _st["armed"] and not _st["fired"]:
                if c == "KRDG? A":
                    return "308.0"
                if c == "RDGST? A":
                    return "0"
                if c == "ALARMST? A":
                    return "0,0"
                if c == "SETP? 1":
                    _st["fired"] = True
                    _ent.set()
                    raise TimeoutError("simulated SETP? timeout after completed channel A")
            return _orig(cmd)

        def _exec_2(
            schema,
            cancel_token=None,
            *,
            on_xe_in_flight=None,
            _orig=orig_exec_2,
            _orig_stb=orig_stb_2,
            _st_dev=st2,
            _st=state_2,
            _ent=setp_entered_2,
        ):
            _st["armed"] = True
            held = {"ran": False}

            def _stb_2() -> int:
                if not held["ran"]:
                    held["ran"] = True
                    assert _ent.wait(timeout=2.0) is True
                return _orig_stb()

            _st_dev.read_stb = _stb_2  # type: ignore[method-assign]
            try:
                return _orig(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            finally:
                _st_dev.read_stb = _orig_stb  # type: ignore[method-assign]

        mt2.query = _mq_2  # type: ignore[method-assign]
        sb2.execute_inner_sweep = _exec_2  # type: ignore[method-assign]
        try:
            if match_rx is not None:
                with pytest.raises(ThermalFaultError, match=match_rx):
                    SweepEngine(sb2, thermal_backend=mb2).run(plan_2, tmp_path / run_name)
                assert setp_entered_2.is_set() is True
            else:
                res_2 = SweepEngine(sb2, thermal_backend=mb2).run(plan_2, tmp_path / run_name)
                assert setp_entered_2.is_set() is True
                df_2 = RunStore.recover(res_2.run_dir).dataframe
                assert all(
                    float(v) == pytest.approx(308.0) for v in df_2["meas_temp_A_K"]
                )
                assert bool(df_2["temp_A_valid"].all()) is True
                assert bool((df_2["temp_A_status"] == "000").all()) is True
                assert bool((df_2["temp_A_alarm_high"] == False).all()) is True  # noqa: E712
                assert bool(df_2["thermal_drift_ok"].any()) is False
        finally:
            mt2.query = orig_mq_2  # type: ignore[method-assign]
            sb2.execute_inner_sweep = orig_exec_2  # type: ignore[method-assign]

    # Case 3 & 4: Unit checks for same-tick partitioning, err_snap.readings filtering,
    # independent alarm_fault/drift_fault reporting, and alarm_known=False fail-closed.
    def _mk_r(
        ch: str,
        seq: int,
        *,
        temp_k: float = 300.0,
        raw_status: int = 0,
        alarm_high: bool = False,
        alarm_known: bool = True,
        k_ns: tuple[int, int] = (1_999_999_100, 1_999_999_200),
        s_ns: tuple[int, int] = (1_999_999_300, 1_999_999_400),
        a_ns: tuple[int, int] = (1_999_999_500, 1_999_999_600),
    ) -> ThermalReading:
        return ThermalReading(
            channel=ch,
            sensor_label=ch,
            temperature_k=temp_k,
            raw_status_code=raw_status,
            status_flags=ThermalReadingStatusFlag(raw_status),
            is_valid=(raw_status == 0),
            units="K",
            timestamp_utc="",
            monotonic_s=2.0,
            sequence_id=seq,
            alarm_high=alarm_high,
            alarm_known=alarm_known,
            completed_monotonic_s=2.0,
            started_perf_ns=k_ns[0],
            completed_perf_ns=k_ns[1],
            status_started_monotonic_s=2.0,
            status_completed_monotonic_s=2.0,
            status_started_perf_ns=s_ns[0],
            status_completed_perf_ns=s_ns[1],
            alarm_started_monotonic_s=2.0,
            alarm_completed_monotonic_s=2.0,
            alarm_started_perf_ns=a_ns[0],
            alarm_completed_perf_ns=a_ns[1],
        )

    def _mk_s(
        seq: int,
        readings: dict[str, ThermalReading],
        *,
        comm_ok: bool = True,
        observed_alarms: dict[str, tuple[bool, bool]] | None = None,
        observed_alarm_intervals: dict[
            str, tuple[float | None, int | None, float | None, int | None]
        ]
        | None = None,
    ) -> ThermalSnapshot:
        return ThermalSnapshot(
            captured_utc="",
            captured_monotonic_s=2.0,
            sequence_id=seq,
            readings=readings,
            control_loop=1,
            control_channel="A",
            setpoint_value=300.0,
            setpoint_units="K",
            ramp_enabled=False,
            ramp_rate_k_per_min=0.0,
            is_ramping=False,
            heater_range=2,
            heater_output_pct=15.0,
            heater_status=HeaterStatus.NO_ERROR,
            comm_ok=comm_ok,
            last_error=None if comm_ok else "simulated timeout",
            observed_alarms=observed_alarms or {},
            observed_alarm_intervals=observed_alarm_intervals or {},
            poll_started_monotonic_s=2.0,
            poll_started_perf_ns=1_999_999_000,
        )

    plan_u = _thermal_plan(
        mode="monitor_only",
        drift_policy="fail",
        missing_policy="mark_invalid",
        abort_policy="hold_current",
    )
    th_one = dc_replace(plan_u.thermal, monitor_channels=("A",))
    th_two = dc_replace(plan_u.thermal, monitor_channels=("A", "B"))

    # Same-tick comm_ok=True: 308 K + RDGST?=0 in-curve, ALARMST?=0,0 post-curve -> preserved.
    pre_ok = _mk_s(1, {"A": _mk_r("A", 1, temp_k=300.0)})
    drift_late_a = _mk_s(
        2,
        {
            "A": _mk_r(
                "A",
                2,
                temp_k=308.0,
                a_ns=(1_999_999_900, 2_000_000_100),
            )
        },
        observed_alarms={"A": (True, False)},
        observed_alarm_intervals={"A": (2.0, 1_999_999_900, 2.0, 2_000_000_100)},
    )
    in_d, post_d = _partition_curve_thermal_snapshots(
        (drift_late_a,),
        pre_snap=pre_ok,
        th=th_one,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
        setpoint_k=300.0,
    )
    assert len(in_d) == 1 and len(post_d) == 1
    assert in_d[0].readings["A"].temperature_k == pytest.approx(308.0)
    assert in_d[0].readings["A"].is_valid is True
    assert in_d[0].readings["A"].alarm_known is False
    assert "A" not in in_d[0].observed_alarms
    assert "A" not in in_d[0].observed_alarm_intervals
    chk_d = _evaluate_thermal_window(
        in_d, pre_snap=pre_ok, overflowed=False, th=th_one, setpoint_k=300.0, post_now_s=2.0
    )
    assert chk_d.fresh_and_valid is False
    assert chk_d.drift_ok is False
    assert chk_d.drift_fault is not None and "drifted" in chk_d.drift_fault
    assert chk_d.reason is not None and "alarm status unknown" in chk_d.reason

    # err_snap with in-curve A (308 K) and post-curve B (305 K, alarm=True).
    err_mixed_r = _mk_s(
        3,
        {
            "A": _mk_r("A", 3, temp_k=308.0),
            "B": _mk_r(
                "B",
                3,
                temp_k=305.0,
                alarm_high=True,
                k_ns=(2_000_000_050, 2_000_000_100),
                s_ns=(2_000_000_150, 2_000_000_200),
                a_ns=(2_000_000_250, 2_000_000_300),
            ),
        },
        comm_ok=False,
        observed_alarms={"B": (True, False)},
        observed_alarm_intervals={"B": (2.0, 2_000_000_250, 2.0, 2_000_000_300)},
    )
    in_er, post_er = _partition_curve_thermal_snapshots(
        (err_mixed_r,),
        pre_snap=None,
        th=th_two,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
        setpoint_k=300.0,
    )
    assert len(in_er) == 1 and len(post_er) == 1
    assert set(in_er[0].readings.keys()) == {"A"}
    assert "B" not in in_er[0].observed_alarms
    assert "B" not in in_er[0].observed_alarm_intervals
    assert set(post_er[0].readings.keys()) == {"A", "B"}
    assert post_er[0].observed_alarms["B"] == (True, False)
    chk_er = _evaluate_thermal_window(
        in_er, pre_snap=None, overflowed=False, th=th_two, setpoint_k=300.0, post_now_s=2.0
    )
    assert chk_er.fresh_and_valid is False
    assert chk_er.drift_ok is False
    assert chk_er.drift_fault is not None and "drifted" in chk_er.drift_fault

    # err_snap with in-curve A (308 K + RDGST?=0) and post-curve clear ALARMST? -> drift kept.
    err_drift_late_a = _mk_s(
        4,
        {
            "A": _mk_r(
                "A",
                4,
                temp_k=308.0,
                a_ns=(2_000_000_050, 2_000_000_100),
            )
        },
        comm_ok=False,
        observed_alarms={"A": (True, False)},
    )
    in_eda, _post_eda = _partition_curve_thermal_snapshots(
        (err_drift_late_a,),
        pre_snap=None,
        th=th_one,
        acq_end_s=2.0,
        acq_end_perf_ns=2_000_000_000,
        setpoint_k=300.0,
    )
    assert in_eda[0].readings["A"].temperature_k == pytest.approx(308.0)
    assert in_eda[0].readings["A"].alarm_known is False
    assert "A" not in in_eda[0].observed_alarms

    # comm_ok=False with both active alarm and drift preserves both fault fields.
    err_both = _mk_s(
        5,
        {"A": _mk_r("A", 5, temp_k=308.0, alarm_high=True)},
        comm_ok=False,
        observed_alarms={"A": (True, False)},
    )
    chk_both = _check_thermal_snapshot(err_both, th_one, setpoint_k=300.0, now_s=2.0)
    assert chk_both.fresh_and_valid is False
    assert chk_both.alarm_fault is not None and "alarm" in chk_both.alarm_fault
    assert chk_both.drift_fault is not None and "drifted" in chk_both.drift_fault

    # In-target valid reading with alarm_known=False fails closed instead of passing clear.
    unk_al_snap = _mk_s(6, {"A": _mk_r("A", 6, temp_k=300.0, alarm_known=False)})
    chk_unk = _check_thermal_snapshot(unk_al_snap, th_one, setpoint_k=300.0, now_s=2.0)
    assert chk_unk.fresh_and_valid is False
    assert chk_unk.drift_ok is False
    assert chk_unk.reason is not None and "alarm status unknown" in chk_unk.reason


def test_rereview_alarm_timeout_independent_drift_and_partial_poll_pause_retry(
    tmp_path: Path,
) -> None:
    """Offline regressions for review 6483013593 (ALARMST? timeout, independent drift, retry)."""
    from dataclasses import replace as dc_replace

    import pandas as pd

    from pyvar3.engine.sweep_engine import (
        _check_thermal_snapshot,
        _evaluate_thermal_window,
        _reading_field_in_curve,
    )
    from pyvar3.instruments.model335 import (
        ThermalMonitor,
        ThermalReading,
        ThermalSnapshot,
    )
    from pyvar3.instruments.model335_commands import ThermalReadingStatusFlag

    orig_wait = ThermalMonitor.wait_for_fresh_snapshot

    # Case 1a & 1b: In-curve KRDG? A=308 K + RDGST? A=0 followed by ALARMST? A TimeoutError.
    for drift_pol, run_name in (
        ("fail", "alarm_timeout_drift_fail"),
        ("mark_invalid", "alarm_timeout_drift_mark"),
    ):
        plan_1 = _thermal_plan(
            mode="controlled_sweep",
            setpoints_k=(300.0,),
            drift_policy=drift_pol,
            missing_policy="mark_invalid",
            abort_policy="hold_current",
        )
        _s1, m1, st1, mt1, sb1, mb1 = _coupled_backends(initial_temp_k=300.0)
        m1.loops[1].heater_range = 2
        after_1 = threading.Event()
        ent_1 = threading.Event()
        state_1 = {"armed": False, "cycle_hit": False}
        orig_mq_1 = mt1.query
        orig_exec_1 = sb1.execute_inner_sweep
        orig_stb_1 = st1.read_stb

        def _mq_1(
            cmd: str,
            _orig=orig_mq_1,
            _st=state_1,
            _ent=ent_1,
            _after=after_1,
        ) -> str:
            c = cmd.strip()
            if _st["armed"] and not _after.is_set():
                if c == "KRDG? A":
                    _st["cycle_hit"] = True
                    return "308.0"
                if c == "RDGST? A" and _st["cycle_hit"]:
                    return "0"
                if c == "ALARMST? A" and _st["cycle_hit"]:
                    _ent.set()
                    raise TimeoutError("simulated ALARMST? A timeout")
            return _orig(cmd)

        def _exec_1(
            schema,
            cancel_token=None,
            *,
            on_xe_in_flight=None,
            _orig=orig_exec_1,
            _orig_stb=orig_stb_1,
            _st_dev=st1,
            _st=state_1,
            _ent=ent_1,
            _after=after_1,
        ):
            _st["armed"] = True
            held = {"ran": False}

            def _stb_1() -> int:
                if not held["ran"]:
                    held["ran"] = True
                    assert _ent.wait(timeout=2.0) is True
                return _orig_stb()

            _st_dev.read_stb = _stb_1  # type: ignore[method-assign]
            try:
                out = _orig(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
                _after.set()
                return out
            finally:
                _st_dev.read_stb = _orig_stb  # type: ignore[method-assign]

        mt1.query = _mq_1  # type: ignore[method-assign]
        sb1.execute_inner_sweep = _exec_1  # type: ignore[method-assign]
        if drift_pol == "fail":
            with pytest.raises(ThermalFaultError, match="drifted"):
                SweepEngine(sb1, thermal_backend=mb1).run(plan_1, tmp_path / run_name)
        else:
            res_1 = SweepEngine(sb1, thermal_backend=mb1).run(plan_1, tmp_path / run_name)
            assert res_1.final_state == "COMPLETED"
            df_1 = RunStore.recover(res_1.run_dir).dataframe
            assert ((df_1["meas_temp_A_K"] - 308.0).abs() < 1e-6).all()
            assert df_1["temp_A_valid"].all()
            assert (df_1["temp_A_status"] == "000").all()
            assert df_1["temp_A_alarm_high"].isna().all()
            assert df_1["temp_A_alarm_low"].isna().all()
            assert not bool(df_1["thermal_drift_ok"].any())

    # Case 1c: Late-success clear ALARMST? control also raises drift under fail policy.
    plan_1c = _thermal_plan(
        mode="controlled_sweep",
        setpoints_k=(300.0,),
        drift_policy="fail",
        missing_policy="mark_invalid",
        abort_policy="hold_current",
    )
    _s1c, m1c, st1c, mt1c, sb1c, mb1c = _coupled_backends(initial_temp_k=300.0)
    m1c.loops[1].heater_range = 2
    after_1c = threading.Event()
    ent_1c = threading.Event()
    rel_1c = threading.Event()
    state_1c = {"armed": False, "fired": False}
    orig_mq_1c = mt1c.query
    orig_exec_1c = sb1c.execute_inner_sweep
    orig_stb_1c = st1c.read_stb

    def _mq_1c(cmd: str) -> str:
        c = cmd.strip()
        if state_1c["armed"] and not state_1c["fired"]:
            if c == "KRDG? A":
                return "308.0"
            if c == "RDGST? A":
                return "0"
            if c == "ALARMST? A":
                state_1c["fired"] = True
                ent_1c.set()
                rel_1c.wait(timeout=3.0)
                return "0,0"
        return orig_mq_1c(cmd)

    def _exec_1c(schema, cancel_token=None, *, on_xe_in_flight=None):
        state_1c["armed"] = True
        held = {"ran": False}

        def _stb_1c() -> int:
            if not held["ran"]:
                held["ran"] = True
                assert ent_1c.wait(timeout=2.0) is True
            return orig_stb_1c()

        st1c.read_stb = _stb_1c  # type: ignore[method-assign]
        try:
            out = orig_exec_1c(
                schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight
            )
            after_1c.set()
            return out
        finally:
            st1c.read_stb = orig_stb_1c  # type: ignore[method-assign]

    def _wait_1c(self: ThermalMonitor, *args, **kwargs):
        if after_1c.is_set():
            rel_1c.set()
        return orig_wait(self, *args, **kwargs)

    mt1c.query = _mq_1c  # type: ignore[method-assign]
    sb1c.execute_inner_sweep = _exec_1c  # type: ignore[method-assign]
    ThermalMonitor.wait_for_fresh_snapshot = _wait_1c  # type: ignore[method-assign]
    try:
        with pytest.raises(ThermalFaultError, match="drifted"):
            SweepEngine(sb1c, thermal_backend=mb1c).run(
                plan_1c, tmp_path / "alarm_late_success_control"
            )
    finally:
        ThermalMonitor.wait_for_fresh_snapshot = orig_wait  # type: ignore[method-assign]
        rel_1c.set()

    # Case 1d: Explicit invalid RDGST? A=16 before ALARMST? A timeout is preserved.
    plan_1d = _thermal_plan(
        mode="controlled_sweep",
        setpoints_k=(300.0,),
        drift_policy="mark_invalid",
        missing_policy="mark_invalid",
        abort_policy="hold_current",
    )
    _s1d, m1d, st1d, mt1d, sb1d, mb1d = _coupled_backends(initial_temp_k=300.0)
    m1d.loops[1].heater_range = 2
    after_1d = threading.Event()
    ent_1d = threading.Event()
    state_1d = {"armed": False, "cycle_hit": False}
    orig_mq_1d = mt1d.query
    orig_exec_1d = sb1d.execute_inner_sweep
    orig_stb_1d = st1d.read_stb

    def _mq_1d(cmd: str) -> str:
        c = cmd.strip()
        if state_1d["armed"] and not after_1d.is_set():
            if c == "KRDG? A":
                state_1d["cycle_hit"] = True
                return "300.0"
            if c == "RDGST? A" and state_1d["cycle_hit"]:
                return "16"
            if c == "ALARMST? A" and state_1d["cycle_hit"]:
                ent_1d.set()
                raise TimeoutError("simulated ALARMST? A timeout")
        return orig_mq_1d(cmd)

    def _exec_1d(schema, cancel_token=None, *, on_xe_in_flight=None):
        state_1d["armed"] = True
        held = {"ran": False}

        def _stb_1d() -> int:
            if not held["ran"]:
                held["ran"] = True
                assert ent_1d.wait(timeout=2.0) is True
            return orig_stb_1d()

        st1d.read_stb = _stb_1d  # type: ignore[method-assign]
        try:
            out = orig_exec_1d(
                schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight
            )
            after_1d.set()
            return out
        finally:
            st1d.read_stb = orig_stb_1d  # type: ignore[method-assign]

    mt1d.query = _mq_1d  # type: ignore[method-assign]
    sb1d.execute_inner_sweep = _exec_1d  # type: ignore[method-assign]
    res_1d = SweepEngine(sb1d, thermal_backend=mb1d).run(
        plan_1d, tmp_path / "alarm_timeout_bad_status"
    )
    assert res_1d.final_state == "COMPLETED"
    df_1d = RunStore.recover(res_1d.run_dir).dataframe
    assert (df_1d["temp_A_status"] == "016").all()
    assert not bool(df_1d["temp_A_valid"].any())
    assert df_1d["temp_A_alarm_high"].isna().all()
    assert df_1d["temp_A_alarm_low"].isna().all()
    assert not bool(df_1d["thermal_drift_ok"].any())
    assert pd.isna(df_1d["temp_A_alarm_high"].iloc[0])

    # Case 2: Definite control-channel drift stays independent of missing/invalid evidence.
    def _mk_r(
        ch: str,
        seq: int,
        *,
        temp_k: float = 300.0,
        raw_status: int = 0,
        alarm_high: bool = False,
        alarm_known: bool = True,
        alarm_ts: tuple[float | None, int | None, float | None, int | None] | None = None,
    ) -> ThermalReading:
        if alarm_ts is None:
            a_s_m, a_s_n, a_d_m, a_d_n = (
                (None, None, None, None)
                if not alarm_known
                else (2.0, 1_999_999_500, 2.0, 1_999_999_600)
            )
        else:
            a_s_m, a_s_n, a_d_m, a_d_n = alarm_ts
        return ThermalReading(
            channel=ch,
            sensor_label=ch,
            temperature_k=temp_k,
            raw_status_code=raw_status,
            status_flags=ThermalReadingStatusFlag(raw_status),
            is_valid=(raw_status == 0),
            units="K",
            timestamp_utc="",
            monotonic_s=2.0,
            sequence_id=seq,
            alarm_high=alarm_high,
            alarm_known=alarm_known,
            completed_monotonic_s=2.0,
            started_perf_ns=1_999_999_000,
            completed_perf_ns=1_999_999_100,
            status_started_monotonic_s=2.0,
            status_completed_monotonic_s=2.0,
            status_started_perf_ns=1_999_999_200,
            status_completed_perf_ns=1_999_999_300,
            alarm_started_monotonic_s=a_s_m,
            alarm_completed_monotonic_s=a_d_m,
            alarm_started_perf_ns=a_s_n,
            alarm_completed_perf_ns=a_d_n,
        )

    def _mk_s(
        seq: int,
        readings: dict[str, ThermalReading],
        *,
        comm_ok: bool = True,
    ) -> ThermalSnapshot:
        return ThermalSnapshot(
            captured_utc="",
            captured_monotonic_s=2.0,
            sequence_id=seq,
            readings=readings,
            control_loop=1,
            control_channel="A",
            setpoint_value=300.0,
            setpoint_units="K",
            ramp_enabled=False,
            ramp_rate_k_per_min=0.0,
            is_ramping=False,
            heater_range=2,
            heater_output_pct=15.0,
            heater_status=HeaterStatus.NO_ERROR,
            comm_ok=comm_ok,
            last_error=None if comm_ok else "simulated timeout",
            poll_started_monotonic_s=2.0,
            poll_started_perf_ns=1_999_999_000,
        )

    # _reading_field_in_curve must never certify alarmst_in=True when alarm_known=False.
    unk_r = _mk_r("A", 1, temp_k=308.0, alarm_known=False)
    assert _reading_field_in_curve(
        unk_r, acq_end_s=2.0, acq_end_perf_ns=2_000_000_000
    ) == (True, True, False)

    plan_u = _thermal_plan(
        mode="controlled_sweep",
        setpoints_k=(300.0,),
        drift_policy="fail",
        missing_policy="mark_invalid",
        abort_policy="hold_current",
    )
    th_two = dc_replace(plan_u.thermal, monitor_channels=("A", "B"))

    # 2a) Multi-channel: A=308 K valid + optional B=016 invalid / B missing keeps drift_fault.
    snap_b_bad = _mk_s(
        2,
        {"A": _mk_r("A", 2, temp_k=308.0), "B": _mk_r("B", 2, raw_status=16)},
    )
    chk_b_bad = _check_thermal_snapshot(snap_b_bad, th_two, setpoint_k=300.0, now_s=2.0)
    assert chk_b_bad.fresh_and_valid is False
    assert chk_b_bad.reason is not None and "016" in chk_b_bad.reason
    assert chk_b_bad.drift_fault is not None and "drifted" in chk_b_bad.drift_fault

    snap_b_missing = _mk_s(3, {"A": _mk_r("A", 3, temp_k=308.0)})
    chk_b_miss = _check_thermal_snapshot(snap_b_missing, th_two, setpoint_k=300.0, now_s=2.0)
    assert chk_b_miss.fresh_and_valid is False
    assert chk_b_miss.drift_fault is not None and "drifted" in chk_b_miss.drift_fault

    # 2b) Sequential mixed-evidence: valid A=308 K followed by invalid A=016 keeps drift_fault.
    s_drift = _mk_s(4, {"A": _mk_r("A", 4, temp_k=308.0), "B": _mk_r("B", 4)})
    s_inv = _mk_s(5, {"A": _mk_r("A", 5, raw_status=16), "B": _mk_r("B", 5)})
    chk_seq = _evaluate_thermal_window(
        (s_drift, s_inv),
        pre_snap=None,
        overflowed=False,
        th=th_two,
        setpoint_k=300.0,
        post_now_s=2.0,
    )
    assert chk_seq.fresh_and_valid is False
    assert chk_seq.drift_ok is False
    assert chk_seq.reason is not None and "016" in chk_seq.reason
    assert chk_seq.drift_fault is not None and "drifted" in chk_seq.drift_fault

    # 2c) Active alarm + drift preserves both alarm_fault and drift_fault.
    s_al_drift = _mk_s(
        6,
        {"A": _mk_r("A", 6, temp_k=308.0), "B": _mk_r("B", 6, alarm_high=True)},
    )
    chk_al_drift = _check_thermal_snapshot(s_al_drift, th_two, setpoint_k=300.0, now_s=2.0)
    assert chk_al_drift.alarm_fault is not None and "alarm" in chk_al_drift.alarm_fault
    assert chk_al_drift.drift_fault is not None and "drifted" in chk_al_drift.drift_fault

    # 2d) End-to-end: A=308 K valid + B=016 invalid under mark_invalid/fail raises drift error;
    # under fail/fail keeps missing_data_policy="fail" precedence for B=016.
    for miss_pol, match_pat, run_name in (
        ("mark_invalid", "drifted", "multich_b016_drift_fail"),
        ("fail", "016", "multich_b016_missing_fail"),
    ):
        plan_2d = _thermal_plan(
            mode="controlled_sweep",
            setpoints_k=(300.0,),
            drift_policy="fail",
            missing_policy=miss_pol,
            abort_policy="hold_current",
        )
        _s2d, m2d, st2d, mt2d, sb2d, mb2d = _coupled_backends(initial_temp_k=300.0)
        m2d.loops[1].heater_range = 2
        after_2d = threading.Event()
        ent_2d = threading.Event()
        state_2d = {"armed": False, "cycle_hit": False}
        orig_mq_2d = mt2d.query
        orig_exec_2d = sb2d.execute_inner_sweep
        orig_stb_2d = st2d.read_stb

        def _mq_2d(
            cmd: str,
            _orig=orig_mq_2d,
            _st=state_2d,
            _ent=ent_2d,
            _after=after_2d,
        ) -> str:
            c = cmd.strip()
            if _st["armed"] and not _after.is_set():
                if c == "KRDG? A":
                    _st["cycle_hit"] = True
                    return "308.0"
                if c == "RDGST? A" and _st["cycle_hit"]:
                    return "0"
                if c == "RDGST? B" and _st["cycle_hit"]:
                    return "16"
                if c == "ALARMST? B" and _st["cycle_hit"]:
                    _ent.set()
                    return "0,0"
            return _orig(cmd)

        def _exec_2d(
            schema,
            cancel_token=None,
            *,
            on_xe_in_flight=None,
            _orig=orig_exec_2d,
            _orig_stb=orig_stb_2d,
            _st_dev=st2d,
            _st=state_2d,
            _ent=ent_2d,
            _after=after_2d,
        ):
            _st["armed"] = True
            held = {"ran": False}

            def _stb_2d() -> int:
                if not held["ran"]:
                    held["ran"] = True
                    assert _ent.wait(timeout=2.0) is True
                return _orig_stb()

            _st_dev.read_stb = _stb_2d  # type: ignore[method-assign]
            try:
                out = _orig(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
                _after.set()
                return out
            finally:
                _st_dev.read_stb = _orig_stb  # type: ignore[method-assign]

        mt2d.query = _mq_2d  # type: ignore[method-assign]
        sb2d.execute_inner_sweep = _exec_2d  # type: ignore[method-assign]
        with pytest.raises(ThermalFaultError, match=match_pat):
            SweepEngine(sb2d, thermal_backend=mb2d).run(plan_2d, tmp_path / run_name)

    # Case 3: pause_and_restabilize applies to definite drift retained from partial polls.
    for mode_tag, miss_pol, max_faults, expect_ok, match_pat in (
        ("retry_once_recovers", "mark_invalid", 1, True, None),
        ("exhausts_retries", "mark_invalid", 4, False, "drifted"),
        ("missing_fail_precedence", "fail", 4, False, "comm error"),
    ):
        plan_3 = _thermal_plan(
            mode="controlled_sweep",
            setpoints_k=(300.0,),
            drift_policy="pause_and_restabilize",
            missing_policy=miss_pol,
            abort_policy="hold_current",
            tolerance_k=0.5,
            dwell_s=0.06,
        )
        _s3, m3, st3, mt3, sb3, mb3 = _coupled_backends(initial_temp_k=300.0)
        m3.loops[1].heater_range = 2
        state_3 = {"in_xe": False, "fault_count": 0, "cycle_armed": False, "xe_fired": False}
        orig_mq_3 = mt3.query
        orig_exec_3 = sb3.execute_inner_sweep
        orig_stb_3 = st3.read_stb

        def _mq_3(
            cmd: str,
            _orig=orig_mq_3,
            _st=state_3,
            _max=max_faults,
        ) -> str:
            c = cmd.strip()
            if _st["in_xe"] and not _st["xe_fired"] and _st["fault_count"] < _max:
                if c == "KRDG? A":
                    _st["cycle_armed"] = True
                    return "308.0"
                if c == "RDGST? A" and _st["cycle_armed"]:
                    return "0"
                if c == "ALARMST? A" and _st["cycle_armed"]:
                    return "0,0"
                if c == "SETP? 1" and _st["cycle_armed"]:
                    _st["fault_count"] += 1
                    _st["cycle_armed"] = False
                    _st["xe_fired"] = True
                    ev = _st.get("ent")
                    if ev is not None:
                        ev.set()
                    raise TimeoutError("simulated SETP? timeout")
            return _orig(cmd)

        def _exec_3(
            schema,
            cancel_token=None,
            *,
            on_xe_in_flight=None,
            _orig=orig_exec_3,
            _orig_stb=orig_stb_3,
            _st_dev=st3,
            _st=state_3,
            _max=max_faults,
        ):
            ev = threading.Event()
            _st["ent"] = ev
            _st["cycle_armed"] = False
            _st["xe_fired"] = False
            _st["in_xe"] = True
            should_wait = _st["fault_count"] < _max
            held = {"ran": False}

            def _stb_3() -> int:
                if should_wait and not held["ran"]:
                    held["ran"] = True
                    assert ev.wait(timeout=2.0) is True
                return _orig_stb()

            _st_dev.read_stb = _stb_3  # type: ignore[method-assign]
            try:
                return _orig(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            finally:
                _st["in_xe"] = False
                _st_dev.read_stb = _orig_stb  # type: ignore[method-assign]

        mt3.query = _mq_3  # type: ignore[method-assign]
        sb3.execute_inner_sweep = _exec_3  # type: ignore[method-assign]
        if expect_ok:
            res_3 = SweepEngine(sb3, thermal_backend=mb3).run(plan_3, tmp_path / mode_tag)
            assert res_3.final_state == "COMPLETED"
            assert state_3["fault_count"] == 1
            assert len(res_3.stabilization_reports) >= 2
            writes_3 = [cmd for op, cmd in st3.history if op == "WRITE"]
            assert writes_3.count("XE") >= 2
            assert "CL" in writes_3
        else:
            assert match_pat is not None
            with pytest.raises(ThermalFaultError, match=match_pat):
                SweepEngine(sb3, thermal_backend=mb3).run(plan_3, tmp_path / mode_tag)
            expected_attempts = 4 if mode_tag == "exhausts_retries" else 1
            assert state_3["fault_count"] == expected_attempts


def test_rereview_malformed_parse_alarm_pre_curve_drift_and_unknown_alarm_drift(
    tmp_path: Path,
) -> None:
    """Regressions for review 6484093939 (1 P1 + 2 P2)."""
    import time

    import pyvar3.engine.sweep_engine as se_mod
    from pyvar3.engine.sweep_engine import _check_thermal_snapshot
    from pyvar3.instruments.model335 import ThermalMonitor, ThermalReading, ThermalSnapshot
    from pyvar3.instruments.model335_commands import HeaterStatus, ThermalReadingStatusFlag

    # Case 1 (P1): Malformed KRDG? or RDGST? still queries ALARMST? and triggers abort.
    for bad_field in ("krdg", "rdgst"):
        plan_1 = _thermal_plan(
            mode="controlled_sweep",
            setpoints_k=(300.0,),
            drift_policy="mark_invalid",
            missing_policy="mark_invalid",
            abort_policy="hold_current",
        )
        _s1, m1, st1, mt1, sb1, mb1 = _coupled_backends(initial_temp_k=300.0)
        m1.loops[1].heater_range = 2
        state_1 = {"armed": False, "alarm_queries": 0}
        ent_1 = threading.Event()
        orig_mq_1 = mt1.query
        orig_exec_1 = sb1.execute_inner_sweep
        orig_stb_1 = st1.read_stb

        def _mq_1(
            cmd: str,
            _orig=orig_mq_1,
            _st=state_1,
            _ent=ent_1,
            _bad=bad_field,
        ) -> str:
            c = cmd.strip()
            if _st["armed"]:
                if c == "KRDG? A" and _bad == "krdg":
                    return "MALFORMED_K"
                if c == "RDGST? A" and _bad == "rdgst":
                    return "MALFORMED_ST"
                if c == "ALARMST? A":
                    _st["alarm_queries"] += 1
                    _ent.set()
                    return "1,0"
            return _orig(cmd)

        def _exec_1(
            schema,
            cancel_token=None,
            *,
            on_xe_in_flight=None,
            _orig=orig_exec_1,
            _orig_stb=orig_stb_1,
            _st_dev=st1,
            _st=state_1,
            _ent=ent_1,
        ):
            _st["armed"] = True
            held = {"ran": False}

            def _stb_1() -> int:
                if not held["ran"]:
                    held["ran"] = True
                    _ent.wait(timeout=2.0)
                return _orig_stb()

            _st_dev.read_stb = _stb_1  # type: ignore[method-assign]
            try:
                return _orig(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            finally:
                _st_dev.read_stb = _orig_stb  # type: ignore[method-assign]

        mt1.query = _mq_1  # type: ignore[method-assign]
        sb1.execute_inner_sweep = _exec_1  # type: ignore[method-assign]
        with pytest.raises(ThermalFaultError, match="active temperature alarm"):
            SweepEngine(sb1, thermal_backend=mb1).run(plan_1, tmp_path / f"malformed_{bad_field}")
        assert state_1["alarm_queries"] >= 1

    # Case 2 (P2): Pre-curve gate honors independent drift_fault before bias/acquisition.
    orig_wait_stab = se_mod.wait_for_stabilization

    for case_name, fault_kind, drift_pol in (
        ("pre_b_invalid_fail", "b_invalid", "fail"),
        ("pre_b_invalid_pause", "b_invalid", "pause_and_restabilize"),
        ("pre_partial_poll_fail", "partial_poll", "fail"),
    ):
        plan_2 = _thermal_plan(
            mode="controlled_sweep",
            setpoints_k=(300.0,),
            missing_policy="mark_invalid",
            drift_policy=drift_pol,
            abort_policy="hold_current",
            dwell_s=0.05,
        )
        _s2, m2, _st2, mt2, sb2, mb2 = _coupled_backends(initial_temp_k=300.0)
        m2.loops[1].heater_range = 2
        st_2 = {"inject": False, "wait_calls": 0, "cycle_armed": False}
        events_2: list[str] = []
        orig_mq_2 = mt2.query
        orig_bias_2 = sb2.set_constant_biases
        orig_exec_2 = sb2.execute_inner_sweep

        def _mq_2(
            cmd: str,
            _orig=orig_mq_2,
            _st=st_2,
            _kind=fault_kind,
        ) -> str:
            c = cmd.strip()
            if _st["inject"]:
                if c == "KRDG? A":
                    _st["cycle_armed"] = True
                    return "308.0"
                if _kind == "b_invalid" and c == "RDGST? B":
                    return "16"
                if _kind == "partial_poll" and c == "SETP? 1" and _st["cycle_armed"]:
                    _st["cycle_armed"] = False
                    raise TimeoutError("simulated pre-curve SETP? timeout")
            elif _kind == "b_invalid" and c == "RDGST? B":
                return "16"
            return _orig(cmd)

        def _wait_2(monitor, *args, _orig=orig_wait_stab, _st=st_2, _ev=events_2, **kwargs):
            _st["wait_calls"] += 1
            if _st["wait_calls"] == 1:
                rep = _orig(monitor, *args, **kwargs)
                _st["inject"] = True
                _st["cycle_armed"] = False
                latest = monitor.get_latest_snapshot()
                after_seq = latest.sequence_id if latest is not None else 0
                deadline = time.monotonic() + 2.0
                while True:
                    snap_f = monitor.wait_for_fresh_snapshot(
                        after_sequence_id=after_seq, timeout_s=2.0
                    )
                    assert snap_f is not None
                    after_seq = snap_f.sequence_id
                    ra = snap_f.readings.get("A")
                    if (
                        ra is not None
                        and ra.temperature_k > 305.0
                        and (fault_kind != "partial_poll" or not snap_f.comm_ok)
                    ):
                        break
                    assert time.monotonic() < deadline, (
                        f"Timed out waiting for injected pre-curve snapshot ({fault_kind})"
                    )
                _ev.append("injected")
                return rep
            _st["inject"] = False
            _st["cycle_armed"] = False
            _ev.append("restabilized")
            return _orig(monitor, *args, **kwargs)

        def _bias_2(*args, _orig=orig_bias_2, _ev=events_2, **kwargs):
            _ev.append("bias")
            return _orig(*args, **kwargs)

        def _exec_2(*args, _orig=orig_exec_2, _ev=events_2, **kwargs):
            _ev.append("xe")
            return _orig(*args, **kwargs)

        mt2.query = _mq_2  # type: ignore[method-assign]
        sb2.set_constant_biases = _bias_2  # type: ignore[method-assign]
        sb2.execute_inner_sweep = _exec_2  # type: ignore[method-assign]
        se_mod.wait_for_stabilization = _wait_2  # type: ignore[assignment]
        try:
            if drift_pol == "fail":
                with pytest.raises(ThermalFaultError, match="drifted"):
                    SweepEngine(sb2, thermal_backend=mb2).run(plan_2, tmp_path / case_name)
                assert "bias" not in events_2
                assert "xe" not in events_2
            else:
                res_2 = SweepEngine(sb2, thermal_backend=mb2).run(plan_2, tmp_path / case_name)
                assert res_2.final_state == "COMPLETED"
                assert len(res_2.stabilization_reports) >= 2
                assert events_2.index("restabilized") < events_2.index("bias")
                assert events_2.index("restabilized") < events_2.index("xe")
                df_2 = RunStore.recover(res_2.run_dir).dataframe
                assert not bool(df_2["thermal_drift_ok"].any())
        finally:
            se_mod.wait_for_stabilization = orig_wait_stab  # type: ignore[assignment]

    # Case 3 (P2): Known drift must not certify unavailable alarm coverage as fresh_and_valid.
    th_3 = ThermalPlanConfig(
        mode="controlled_sweep",
        control_loop=1,
        control_channel="A",
        monitor_channels=("A",),
        setpoints_k=(300.0,),
        min_temp_k=4.0,
        max_temp_k=350.0,
        poll_interval_s=0.02,
        stabilization=ThermalStabilizationPolicy(
            tolerance_k=0.5,
            max_slope_k_per_min=50.0,
            slope_window_s=0.4,
            min_slope_samples=3,
            min_slope_span_s=0.04,
            dwell_s=0.05,
            timeout_s=5.0,
            max_sample_age_s=3.0,
            require_ramp_complete=True,
        ),
        max_chunk_sample_age_s=5.0,
    )

    def _mk_unk_snap(seq: int, temp_k: float) -> ThermalSnapshot:
        r = ThermalReading(
            channel="A",
            sensor_label="sensor_A",
            temperature_k=temp_k,
            raw_status_code=0,
            status_flags=ThermalReadingStatusFlag.NONE,
            is_valid=True,
            units="K",
            timestamp_utc="2026-12-23T00:00:00+00:00",
            monotonic_s=1.0,
            sequence_id=seq,
            alarm_high=False,
            alarm_low=False,
            alarm_known=False,
        )
        return ThermalSnapshot(
            captured_utc="2026-12-23T00:00:00+00:00",
            captured_monotonic_s=1.0,
            sequence_id=seq,
            readings={"A": r},
            control_loop=1,
            control_channel="A",
            setpoint_value=300.0,
            setpoint_units="K",
            ramp_enabled=False,
            ramp_rate_k_per_min=0.0,
            is_ramping=False,
            heater_range=2,
            heater_output_pct=10.0,
            heater_status=HeaterStatus.NO_ERROR,
            comm_ok=True,
        )

    chk_ok_unk = _check_thermal_snapshot(_mk_unk_snap(1, 300.0), th_3, setpoint_k=300.0, now_s=1.1)
    assert chk_ok_unk.fresh_and_valid is False
    assert chk_ok_unk.drift_ok is False
    assert chk_ok_unk.drift_fault is None
    assert chk_ok_unk.reason is not None and "alarm status unknown" in chk_ok_unk.reason

    chk_dr_unk = _check_thermal_snapshot(_mk_unk_snap(2, 308.0), th_3, setpoint_k=300.0, now_s=1.1)
    assert chk_dr_unk.fresh_and_valid is False
    assert chk_dr_unk.drift_ok is False
    assert chk_dr_unk.drift_fault is not None and "drifted" in chk_dr_unk.drift_fault
    assert chk_dr_unk.reason is not None and "alarm status unknown" in chk_dr_unk.reason

    # End-to-end: 308 K + RDGST?=0 in-curve, ALARMST?=0,0 completing post-cutoff.
    orig_wait_3 = ThermalMonitor.wait_for_fresh_snapshot
    for name_3, miss_pol, drift_pol, expect_err in (
        ("unk_alarm_drift_miss_fail", "fail", "mark_invalid", "alarm status unknown"),
        ("unk_alarm_drift_drift_fail", "mark_invalid", "fail", "drifted"),
        ("unk_alarm_drift_both_mark", "mark_invalid", "mark_invalid", None),
    ):
        plan_3 = _thermal_plan(
            mode="controlled_sweep",
            setpoints_k=(300.0,),
            missing_policy=miss_pol,
            drift_policy=drift_pol,
            abort_policy="hold_current",
        )
        _s3, m3, st3, mt3, sb3, mb3 = _coupled_backends(initial_temp_k=300.0)
        m3.loops[1].heater_range = 2
        after_3 = threading.Event()
        ent_3 = threading.Event()
        rel_3 = threading.Event()
        state_3 = {"armed": False, "fired": False}
        orig_mq_3 = mt3.query
        orig_exec_3 = sb3.execute_inner_sweep
        orig_stb_3 = st3.read_stb

        def _mq_3(
            cmd: str,
            _orig=orig_mq_3,
            _st=state_3,
            _ent=ent_3,
            _rel=rel_3,
        ) -> str:
            c = cmd.strip()
            if _st["armed"] and not _st["fired"]:
                if c == "KRDG? A":
                    return "308.0"
                if c == "RDGST? A":
                    return "0"
                if c == "ALARMST? A":
                    _st["fired"] = True
                    _ent.set()
                    _rel.wait(timeout=3.0)
                    return "0,0"
            return _orig(cmd)

        def _exec_3(
            schema,
            cancel_token=None,
            *,
            on_xe_in_flight=None,
            _orig=orig_exec_3,
            _orig_stb=orig_stb_3,
            _st_dev=st3,
            _st=state_3,
            _ent=ent_3,
            _after=after_3,
        ):
            _st["armed"] = True
            held = {"ran": False}

            def _stb_3() -> int:
                if not held["ran"]:
                    held["ran"] = True
                    assert _ent.wait(timeout=2.0) is True
                return _orig_stb()

            _st_dev.read_stb = _stb_3  # type: ignore[method-assign]
            try:
                out = _orig(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
                _after.set()
                return out
            finally:
                _st_dev.read_stb = _orig_stb  # type: ignore[method-assign]

        def _wait_3(
            self: ThermalMonitor,
            *args,
            _orig=orig_wait_3,
            _after=after_3,
            _rel=rel_3,
            **kwargs,
        ):
            if _after.is_set():
                _rel.set()
            return _orig(self, *args, **kwargs)

        mt3.query = _mq_3  # type: ignore[method-assign]
        sb3.execute_inner_sweep = _exec_3  # type: ignore[method-assign]
        ThermalMonitor.wait_for_fresh_snapshot = _wait_3  # type: ignore[method-assign]
        try:
            if expect_err is not None:
                with pytest.raises(ThermalFaultError, match=expect_err):
                    SweepEngine(sb3, thermal_backend=mb3).run(plan_3, tmp_path / name_3)
            else:
                res_3 = SweepEngine(sb3, thermal_backend=mb3).run(plan_3, tmp_path / name_3)
                assert res_3.final_state == "COMPLETED"
                df_3 = RunStore.recover(res_3.run_dir).dataframe
                assert not bool(df_3["thermal_drift_ok"].any())
                assert df_3["temp_A_alarm_high"].isna().all()
                assert df_3["temp_A_alarm_low"].isna().all()
        finally:
            ThermalMonitor.wait_for_fresh_snapshot = orig_wait_3  # type: ignore[method-assign]


def test_rereview_mixed_channel_parse_abort_and_pre_curve_invalid_plus_alarm_gate(
    tmp_path: Path,
) -> None:
    """Regressions for review 6489474581 (1 P1 + 1 P2)."""
    import time

    import pyvar3.engine.sweep_engine as se_mod
    from pyvar3.engine.sweep_engine import _check_thermal_snapshot
    from pyvar3.instruments.model335 import ThermalMonitor, ThermalReading, ThermalSnapshot
    from pyvar3.instruments.model335_commands import ThermalReadingStatusFlag

    # Case 1 (P1): Malformed KRDG? A still queries B ALARMST? and HTRST? 1 and aborts.
    for fault_mode, expect_pat, required_cmd in (
        ("alarm_b", "sensor B active temperature alarm", "ALARMST? B"),
        ("heater_short", "heater", "HTRST? 1"),
    ):
        plan_1 = _thermal_plan(
            mode="controlled_sweep",
            setpoints_k=(300.0,),
            drift_policy="mark_invalid",
            missing_policy="mark_invalid",
            abort_policy="hold_current",
        )
        _s1, m1, st1, mt1, sb1, mb1 = _coupled_backends(initial_temp_k=300.0)
        m1.loops[1].heater_range = 2
        st_1: dict[str, object] = {"armed": False, "seen": []}
        ent_1 = threading.Event()
        orig_mq_1 = mt1.query
        orig_exec_1 = sb1.execute_inner_sweep
        orig_stb_1 = st1.read_stb

        def _mq_1(
            cmd: str,
            _orig=orig_mq_1,
            _st=st_1,
            _ent=ent_1,
            _mode=fault_mode,
        ) -> str:
            c = cmd.strip()
            if _st["armed"]:
                seen = _st["seen"]
                assert isinstance(seen, list)
                seen.append(c)
                if c == "KRDG? A":
                    return "MALFORMED_A"
                if c == "ALARMST? A":
                    return "0,0"
                if _mode == "alarm_b" and c == "ALARMST? B":
                    _ent.set()
                    return "1,0"
                if _mode == "heater_short" and c == "HTRST? 1":
                    _ent.set()
                    return "2"
            return _orig(cmd)

        def _exec_1(
            schema,
            cancel_token=None,
            *,
            on_xe_in_flight=None,
            _orig=orig_exec_1,
            _orig_stb=orig_stb_1,
            _st_dev=st1,
            _st=st_1,
            _ent=ent_1,
        ):
            _st["armed"] = True
            held = {"ran": False}

            def _stb_1() -> int:
                if not held["ran"]:
                    held["ran"] = True
                    _ent.wait(timeout=2.0)
                return _orig_stb()

            _st_dev.read_stb = _stb_1  # type: ignore[method-assign]
            try:
                return _orig(schema, cancel_token=cancel_token, on_xe_in_flight=on_xe_in_flight)
            finally:
                _st_dev.read_stb = _orig_stb  # type: ignore[method-assign]

        mt1.query = _mq_1  # type: ignore[method-assign]
        sb1.execute_inner_sweep = _exec_1  # type: ignore[method-assign]
        with pytest.raises(ThermalFaultError, match=expect_pat):
            SweepEngine(sb1, thermal_backend=mb1).run(plan_1, tmp_path / f"parse_{fault_mode}")
        assert required_cmd in st_1["seen"]  # type: ignore[operator]

    # Case 2a (P2 unit): _check_thermal_snapshot keeps alarm_fault alongside invalid/missing/stale.
    th_2 = ThermalPlanConfig(
        mode="controlled_sweep",
        control_loop=1,
        control_channel="A",
        monitor_channels=("A", "B"),
        setpoints_k=(300.0,),
        min_temp_k=4.0,
        max_temp_k=350.0,
        poll_interval_s=0.02,
        stabilization=ThermalStabilizationPolicy(
            tolerance_k=0.5,
            max_slope_k_per_min=50.0,
            slope_window_s=0.4,
            min_slope_samples=3,
            min_slope_span_s=0.04,
            dwell_s=0.05,
            timeout_s=5.0,
            max_sample_age_s=3.0,
            require_ramp_complete=True,
        ),
        max_chunk_sample_age_s=1.0,
    )

    def _mk_r(
        ch: str,
        *,
        status: int = 0,
        valid: bool = True,
        mono_s: float = 10.0,
        alarm_high: bool = False,
        alarm_known: bool = True,
    ) -> ThermalReading:
        return ThermalReading(
            channel=ch,
            sensor_label=f"sensor_{ch}",
            temperature_k=300.0 if valid else float("nan"),
            raw_status_code=status,
            status_flags=(
                ThermalReadingStatusFlag.NONE
                if status == 0
                else ThermalReadingStatusFlag.TEMP_OVERRANGE
            ),
            is_valid=valid,
            units="K",
            timestamp_utc="2026-12-24T00:00:00+00:00",
            monotonic_s=mono_s,
            sequence_id=1,
            alarm_high=alarm_high,
            alarm_low=False,
            alarm_known=alarm_known,
        )

    def _mk_s(readings: dict[str, ThermalReading]) -> ThermalSnapshot:
        return ThermalSnapshot(
            captured_utc="2026-12-24T00:00:00+00:00",
            captured_monotonic_s=10.0,
            sequence_id=1,
            readings=readings,
            control_loop=1,
            control_channel="A",
            setpoint_value=300.0,
            setpoint_units="K",
            ramp_enabled=False,
            ramp_rate_k_per_min=0.0,
            is_ramping=False,
            heater_range=2,
            heater_output_pct=10.0,
            heater_status=HeaterStatus.NO_ERROR,
            comm_ok=True,
        )

    for label, readings, expected_ch in (
        (
            "same_ch_invalid",
            {"A": _mk_r("A", status=16, valid=False, alarm_high=True), "B": _mk_r("B")},
            "sensor A",
        ),
        (
            "cross_ch_invalid",
            {"A": _mk_r("A", status=16, valid=False), "B": _mk_r("B", alarm_high=True)},
            "sensor B",
        ),
        (
            "missing_plus_alarm",
            {"B": _mk_r("B", alarm_high=True)},
            "sensor B",
        ),
        (
            "stale_plus_alarm",
            {"A": _mk_r("A", mono_s=1.0), "B": _mk_r("B", alarm_high=True)},
            "sensor B",
        ),
        (
            "alarm_plus_unknown",
            {"A": _mk_r("A", alarm_high=True), "B": _mk_r("B", alarm_known=False)},
            "sensor A",
        ),
    ):
        chk = _check_thermal_snapshot(_mk_s(readings), th_2, setpoint_k=300.0, now_s=10.1)
        assert chk.fresh_and_valid is False, label
        assert chk.drift_ok is False, label
        assert chk.is_stale is False, label
        assert chk.alarm_fault is not None and expected_ch in chk.alarm_fault, label

    # Case 2b (P2 end-to-end): Hold on_snapshot after publication; pre-curve gate still blocks
    # set_constant_biases() synchronously on invalid status=016 + active high alarm.
    orig_wait_stab = se_mod.wait_for_stabilization
    orig_mon_init = ThermalMonitor.__init__

    for alarm_mode in ("same_channel", "cross_channel"):
        plan_2 = _thermal_plan(
            mode="controlled_sweep",
            setpoints_k=(300.0,),
            drift_policy="mark_invalid",
            missing_policy="mark_invalid",
            abort_policy="hold_current",
            dwell_s=0.05,
        )
        _s2, m2, _st2, mt2, sb2, mb2 = _coupled_backends(initial_temp_k=300.0)
        m2.loops[1].heater_range = 2
        st_2 = {"inject": False}
        cb_entered = threading.Event()
        cb_release = threading.Event()
        events_2: list[str] = []
        orig_mq_2 = mt2.query
        orig_bias_2 = sb2.set_constant_biases
        orig_exec_2 = sb2.execute_inner_sweep

        def _mq_2(
            cmd: str,
            _orig=orig_mq_2,
            _st=st_2,
            _am=alarm_mode,
        ) -> str:
            c = cmd.strip()
            if _st["inject"]:
                if c == "RDGST? A":
                    return "16"
                if _am == "same_channel" and c == "ALARMST? A":
                    return "1,0"
                if _am == "cross_channel" and c == "ALARMST? B":
                    return "1,0"
            return _orig(cmd)

        def _mon_init_2(
            self: ThermalMonitor,
            *args,
            _orig_init=orig_mon_init,
            _st=st_2,
            _ent=cb_entered,
            _rel=cb_release,
            **kwargs,
        ) -> None:
            orig_cb = kwargs.get("on_snapshot")

            def _held_cb(snap: ThermalSnapshot) -> None:
                if _st["inject"] and any(
                    r.raw_status_code == 16 for r in snap.readings.values()
                ):
                    _ent.set()
                    _rel.wait(timeout=3.0)
                if orig_cb is not None:
                    orig_cb(snap)

            kwargs["on_snapshot"] = _held_cb
            _orig_init(self, *args, **kwargs)

        def _wait_2(
            monitor: ThermalMonitor,
            *args,
            _orig=orig_wait_stab,
            _st=st_2,
            _ent=cb_entered,
            **kwargs,
        ):
            rep = _orig(monitor, *args, **kwargs)
            latest = monitor.get_latest_snapshot()
            after_seq = latest.sequence_id if latest is not None else 0
            _st["inject"] = True
            deadline = time.monotonic() + 2.0
            while True:
                sf = monitor.wait_for_fresh_snapshot(
                    after_sequence_id=after_seq, timeout_s=2.0
                )
                assert sf is not None
                after_seq = sf.sequence_id
                ra = sf.readings.get("A")
                if ra is not None and ra.raw_status_code == 16:
                    break
                assert time.monotonic() < deadline
            assert _ent.wait(timeout=2.0) is True
            return rep

        def _bias_2(*args, _orig=orig_bias_2, _ev=events_2, **kwargs):
            _ev.append("bias")
            return _orig(*args, **kwargs)

        def _exec_2(*args, _orig=orig_exec_2, _ev=events_2, **kwargs):
            _ev.append("xe")
            return _orig(*args, **kwargs)

        mt2.query = _mq_2  # type: ignore[method-assign]
        sb2.set_constant_biases = _bias_2  # type: ignore[method-assign]
        sb2.execute_inner_sweep = _exec_2  # type: ignore[method-assign]
        se_mod.wait_for_stabilization = _wait_2  # type: ignore[assignment]
        ThermalMonitor.__init__ = _mon_init_2  # type: ignore[method-assign]
        try:
            with pytest.raises(ThermalFaultError, match="active temperature alarm"):
                SweepEngine(sb2, thermal_backend=mb2).run(
                    plan_2, tmp_path / f"pre_invalid_alarm_{alarm_mode}"
                )
            assert "bias" not in events_2
            assert "xe" not in events_2
        finally:
            cb_release.set()
            se_mod.wait_for_stabilization = orig_wait_stab  # type: ignore[assignment]
            ThermalMonitor.__init__ = orig_mon_init  # type: ignore[method-assign]
