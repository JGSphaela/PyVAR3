"""Offscreen PySide6 + pyqtgraph GUI smoke tests (marked gui; skipped on Qt-free CI)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyvar3.experiment.compiler import PlanCompiler
from pyvar3.experiment.plan import ExperimentPlan
from pyvar3.experiment.profiles import list_builtin_plan_paths
from pyvar3.instruments.capabilities import default_lab_e5270b_inventory
from pyvar3.instruments.safety import SafetyLatch

pytestmark = pytest.mark.gui
FIXTURES = Path(__file__).parent / "fixtures"


def _pump_until(app, predicate, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return predicate()


@pytest.fixture
def qapp():
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    from PySide6.QtWidgets import QApplication

    from pyvar3.gui.theme import apply_theme

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    apply_theme(app)
    yield app
    app.processEvents()


def test_gui_compiles_identical_plan_and_runs_sim_thermal_sweep(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    from pyvar3.gui.main_window import MainWindow

    monkeypatch.setenv("PYVAR3_STATE_DIR", str(tmp_path / "state"))
    plan_path = next(
        p for p in list_builtin_plan_paths() if p.name == "e5270b_nmos_idvg_cryo_thermal.json"
    )
    cli_plan = ExperimentPlan.from_json_file(plan_path)
    inv = default_lab_e5270b_inventory(verified_via_discovery=False)
    cli_compiled = PlanCompiler.compile(cli_plan, inv).to_dict()

    win = MainWindow()
    win.show()
    try:
        win.load_plan_file(plan_path)
        win.plan_editor.thermal_resource_combo.setCurrentText("sim://model335-fast")
        win.plan_editor.out_dir_edit.setText(str(tmp_path / "runs"))
        assert win._last_compiled is not None
        assert win._last_compiled.to_dict() == cli_compiled
        # Ensure PySide6 QVariant round-trip preserved real Python Enum types.
        from pyvar3.experiment.presets import AcquisitionPreset
        from pyvar3.instruments.capabilities import InstrumentFamily, SweepMode
        built = win.plan_editor.build_plan()
        assert isinstance(built.instrument_family, InstrumentFamily)
        assert isinstance(built.inner_sweep.mode, SweepMode)
        if built.acquisition.preset is not None:
            assert built.acquisition.preset == cli_plan.acquisition.preset
            assert AcquisitionPreset(built.acquisition.preset) == AcquisitionPreset(
                cli_plan.acquisition.preset
            )

        # Open non-blocking preview dialog and verify commands shown.
        win._on_preview_plan()
        assert win._preview_dialog is not None
        assert win._preview_dialog.isVisible()
        assert "FLEX command preview" in win._preview_dialog.commands_edit.toPlainText()

        win._on_start_run()
        assert win._worker is not None
        # Mutate editor mid-run; active SweepLaunchSpec snapshot MUST remain immutable.
        win.plan_editor.plan_name_edit.setText("mutated_mid_run_name")
        assert win._worker.spec.plan.name == cli_plan.name

        done = _pump_until(
            qapp,
            lambda: win._last_run_dir is not None and not win._worker.is_alive(),
            timeout_s=25.0,
        )
        assert done, "Simulated thermal sweep did not complete in time"
        assert win._last_run_dir is not None
        status = json.loads((win._last_run_dir / "status.json").read_text(encoding="utf-8"))
        assert status["state"] == "COMPLETED"
        assert len(win.plot_widget.rendered_series) >= 1

        # Toggle explicit |I| log mode.
        win.plot_widget.set_y_mode("abs_log")
        assert "|I_Drain|" in win.plot_widget.plot_widget.getPlotItem().getAxis("left").labelText
    finally:
        win.close()


def test_gui_fault_persists_across_save_error_and_blocks_start(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    from pyvar3.gui.main_window import MainWindow

    monkeypatch.setenv("PYVAR3_STATE_DIR", str(tmp_path / "state"))
    win = MainWindow()
    win.show()
    try:
        latch = SafetyLatch("sim://e5270b")
        latch.mark_energized()
        win._sync_latch_and_validate()
        # Simulate unconfirmed shutdown fault directly through safety state machine.
        win._safety.mark_unconfirmed_fault("LOP? failed during abort")
        win._render_safety_rail()
        assert win.safety_headline_lbl.text() == "UNKNOWN_OUTPUT_STATE"
        assert not win.start_btn.isEnabled()
        assert win.recover_btn.isVisible()

        win.report_save_error("Failed writing profile.json: permission denied")
        assert win.save_error_bar.isVisible()
        assert win.safety_headline_lbl.text() == "UNKNOWN_OUTPUT_STATE"
        assert not win.start_btn.isEnabled()

        win._on_dismiss_save_error()
        assert not win.save_error_bar.isVisible()
        assert win.safety_headline_lbl.text() == "UNKNOWN_OUTPUT_STATE"
        assert not win.start_btn.isEnabled()
    finally:
        win.close()


def test_gui_csv_import_dialog_requires_explicit_mapping(qapp) -> None:
    from PySide6.QtWidgets import QComboBox, QLineEdit

    from pyvar3.gui.csv_import_dialog import CsvImportDialog

    dlg = CsvImportDialog(FIXTURES / "legacy_semantic.csv")
    try:
        # Zero pre-guessed roles -> import disabled initially.
        assert not dlg.import_btn.isEnabled()
        specs = [
            ("set_voltage", "Gate", "inner"),
            ("set_voltage", "Bulk", "constant"),
            ("set_voltage", "Drain", "outer"),
            ("current", "Drain", ""),
            ("current", "Gate", ""),
        ]
        for row, (kind, role, grp) in enumerate(specs):
            kind_cb = dlg.map_table.cellWidget(row, 1)
            role_ed = dlg.map_table.cellWidget(row, 2)
            grp_cb = dlg.map_table.cellWidget(row, 3)
            assert isinstance(kind_cb, QComboBox)
            assert isinstance(role_ed, QLineEdit)
            assert isinstance(grp_cb, QComboBox)
            kind_cb.setCurrentIndex(kind_cb.findData(kind))
            role_ed.setText(role)
            grp_cb.setCurrentIndex(grp_cb.findData(grp))
        assert dlg.import_btn.isEnabled()
        dlg._on_import()
        assert dlg.import_result is not None
        assert dlg.import_result.metadata["legacy_status_unknown"] is True
    finally:
        dlg.close()


def test_gui_optional_3d_figure_builder(qapp) -> None:
    plotly = pytest.importorskip("plotly")
    assert plotly is not None
    import pandas as pd

    from pyvar3.gui.plot_data import build_3d_dataset
    from pyvar3.gui.viewer3d import build_3d_figure

    df = pd.DataFrame(
        [
            {
                "chunk_id": 0, "point_index": 0, "set_Gate_V": 0.0, "set_Drain_V": 0.1,
                "meas_Drain_I_A": 1e-8, "status_Drain_I": "N",
                "valid_Drain_I": True, "comp_Drain_I": False,
            },
            {
                "chunk_id": 0, "point_index": 1, "set_Gate_V": 1.0, "set_Drain_V": 0.1,
                "meas_Drain_I_A": 1e-4, "status_Drain_I": "N",
                "valid_Drain_I": True, "comp_Drain_I": False,
            },
        ]
    )
    ds = build_3d_dataset(
        df, x_col="set_Gate_V", y_col="set_Drain_V", z_col="meas_Drain_I_A", y_mode="abs_log"
    )
    fig = build_3d_figure(ds)
    assert len(fig.data) == 1
    assert fig.layout.scene.zaxis.title.text == "|I_Drain| (A, log10)"


def test_gui_deferred_close_separate_recovery_bound_resource_and_modal_guards(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    from PySide6.QtGui import QCloseEvent

    from pyvar3.gui.main_window import MainWindow
    from pyvar3.instruments.safety import CancellationToken, ShutdownReport

    monkeypatch.setenv("PYVAR3_STATE_DIR", str(tmp_path / "state"))
    win = MainWindow()
    win.show()
    try:
        # #1 Deferred close while worker stays alive, then completes cleanly.
        alive = {"on": True}
        fake_worker = SimpleNamespace(
            cancel_token=CancellationToken(),
            is_alive=lambda: alive["on"],
            latest_thermal_snapshot=lambda: None,
        )
        win._worker = fake_worker  # type: ignore[assignment]
        win._run_settled = False
        win._active_run_resource = "sim://e5270b"
        win._active_run_thermal_resource = "sim://model335-fast"
        win._safety.mark_run_started("r1")
        win._render_safety_rail()

        # #4 & #13 Modal file-picker actions disabled and offline load blocked mid-run.
        assert all(not b.isEnabled() for b in win._run_guarded_buttons)
        assert win.estop_btn.isEnabled()
        win.load_run_directory(tmp_path / "missing_run")
        assert "while a sweep is active" in win.save_error_lbl.text()

        ev = QCloseEvent()
        win.closeEvent(ev)
        assert not ev.isAccepted()
        assert win._timer.isActive()
        assert fake_worker.cancel_token.is_active_abort

        # #3 Fault on A remains bound to A even after editing next plan resource to B.
        win.plan_editor.resource_combo.setCurrentText("sim://b1500")
        alive["on"] = False
        latch_a = SafetyLatch("sim://e5270b")
        latch_a.mark_energized()
        bad_sd = ShutdownReport(confirmed_safe=False, reason="A failed shutdown")
        latch_a.record_shutdown(bad_sd)
        bad_th = SimpleNamespace(confirmed=False, errors=("HTRST SHORT",), action_taken="hold")
        win._handle_terminal_event(
            "run_aborted",
            SimpleNamespace(shutdown_report=bad_sd, thermal_shutdown_report=bad_th),
        )
        assert win._bound_fault_resource == "sim://e5270b"
        assert win.resource_badge_lbl.text() == "sim://e5270b"
        assert win._safety.snapshot().smu_fault_active
        assert win._safety.snapshot().thermal_fault_active

        # #2 SMU-only recovery MUST NOT clear thermal fault or enable Start!
        win._allow_close = True  # Keep window open for assertions below.
        win._close_pending = False
        latch_a.acknowledge_recovery("verified off")
        win._handle_terminal_event(
            "safe_shutdown_ok", {"resource": "sim://e5270b", "confirmed_safe": True}
        )
        assert not win._safety.snapshot().smu_fault_active
        assert win._safety.snapshot().thermal_fault_active
        assert not win.start_btn.isEnabled()

        # Separate thermal verification clears thermal fault.
        win._handle_terminal_event(
            "thermal_recovery_ok",
            {"resource": "sim://model335-fast", "mode": "verified_probe", "confirmed": True},
        )
        assert not win._safety.snapshot().thermal_fault_active
    finally:
        win._allow_close = True
        win.close()


def test_gui_async_probe_attribution_thermal_strip_and_degraded_run(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    from pyvar3.gui.main_window import MainWindow
    from pyvar3.instruments.capabilities import default_lab_e5270b_inventory
    from pyvar3.instruments.model335 import ThermalReading, ThermalSnapshot
    from pyvar3.instruments.model335_commands import HeaterStatus, ThermalReadingStatusFlag
    from pyvar3.storage.run_store import RunStore

    monkeypatch.setenv("PYVAR3_STATE_DIR", str(tmp_path / "state"))
    win = MainWindow()
    win.show()
    try:
        # #7 Async probe for resource A after editor changed to B caches under A only.
        win.plan_editor.resource_combo.setCurrentText("sim://b1500")
        inv_a = default_lab_e5270b_inventory(verified_via_discovery=True).to_dict()
        win._handle_terminal_event(
            "probe_ok", {"resource": "sim://e5270b", "inventory": inv_a, "idn": "E5270B"}
        )
        assert "sim://e5270b" in win._discovered_inventories
        assert "sim://b1500" not in win._discovered_inventories

        # #8 & #9 Alarmed/invalid sample with NO_ERROR heater never shows green Stable;
        # CELSIUS setpoint shows °C, never K!
        bad_reading = ThermalReading(
            channel="A", sensor_label="sample", temperature_k=290.0, raw_status_code=16,
            status_flags=ThermalReadingStatusFlag.TEMP_OVERRANGE, is_valid=False, units="K",
            timestamp_utc="", monotonic_s=1.0, sequence_id=1, alarm_high=True, alarm_low=False,
        )
        snap_alarm = ThermalSnapshot(
            captured_utc="", captured_monotonic_s=1.0, sequence_id=1,
            readings={"A": bad_reading}, control_loop=1, control_channel="A",
            setpoint_value=20.0, setpoint_units="CELSIUS",
            ramp_enabled=False, ramp_rate_k_per_min=0.0, is_ramping=False,
            heater_range=2, heater_output_pct=10.0, heater_status=HeaterStatus.NO_ERROR,
        )
        win._update_thermal_strip(snap_alarm)
        assert win.th_sp.text() == "20.00 °C"
        assert win.th_state.text() == "Alarm"

        ok_reading = ThermalReading(
            channel="A", sensor_label="sample", temperature_k=300.0, raw_status_code=0,
            status_flags=ThermalReadingStatusFlag(0), is_valid=True, units="K",
            timestamp_utc="", monotonic_s=2.0, sequence_id=2, alarm_high=False, alarm_low=False,
        )
        snap_ok = ThermalSnapshot(
            captured_utc="", captured_monotonic_s=2.0, sequence_id=2,
            readings={"A": ok_reading}, control_loop=1, control_channel="A",
            setpoint_value=300.0, setpoint_units="KELVIN",
            ramp_enabled=False, ramp_rate_k_per_min=0.0, is_ramping=False,
            heater_range=2, heater_output_pct=5.0, heater_status=HeaterStatus.NO_ERROR,
        )
        win._update_thermal_strip(snap_ok)
        assert win.th_sp.text() == "300.00 K"
        assert win.th_state.text() == "Heater OK"

        # #10 Marking stale after run end replaces live label.
        win._mark_thermal_strip_stale()
        assert win.th_state.text() == "Stale"

        # #14 Degraded RunStore surfaces integrity warning conspicuously.
        from types import SimpleNamespace

        import pandas as pd

        fake_rep = SimpleNamespace(
            dataframe=pd.DataFrame(),
            status={"state": "RUNNING", "expected_chunks": 2},
            committed_chunks=({"chunk_id": 0},),
            integrity_errors=("missing raw chunk 1",),
            status_valid=True,
            manifest_valid=True,
        )
        monkeypatch.setattr(RunStore, "recover", staticmethod(lambda _p: fake_rep))
        win.load_run_directory(tmp_path / "partial_run")
        assert win.progress_label.text().startswith("Degraded")
        assert win.save_error_bar.isVisible()
        assert "missing raw chunk 1" in win.save_error_lbl.text()
    finally:
        win._allow_close = True
        win.close()


def test_gui_plan_editor_roundtrip_fidelity_and_plot_preferences(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    import pandas as pd

    from pyvar3.experiment.plan import (
        ConstantBias,
        OuterVoltageAxis,
        ProtectionPolicy,
        TerminalMapping,
        ThermalPlanConfig,
    )
    from pyvar3.experiment.profiles import MeasurementProfile, UiPlotPreferences
    from pyvar3.gui.main_window import MainWindow
    from pyvar3.instruments.capabilities import InstrumentFamily, SweepMode

    monkeypatch.setenv("PYVAR3_STATE_DIR", str(tmp_path / "state"))
    win = MainWindow()
    win.show()
    try:
        # #5 10 nA compliance, #6 heater_range=0, #16 monitor_only empty setpoints,
        # #17 voltage_range_code=-11, #18 omitted outer/const compliance.
        plan = ExperimentPlan(
            name="roundtrip_fidelity",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(
                    "Gate", 4, measure_current=False, measure_voltage=True,
                    current_range_code=0, voltage_range_code=-11,
                ),
                TerminalMapping("Drain", 1, measure_current=True, current_range_code=-18),
                TerminalMapping("Source", 2, measure_current=False),
                TerminalMapping("Bulk", 3, measure_current=False),
            ),
            inner_sweep=win.plan_editor.build_plan().inner_sweep.__class__(
                role="Gate", start_v=0.0, stop_v=1.0, steps=5,
                mode=SweepMode.LINEAR_SINGLE, source_range_code=11,
                current_compliance_a=1e-8,
            ),
            outer_axes=(
                OuterVoltageAxis(role="Drain", values_v=(0.1,), source_range_code=11,
                                 current_compliance_a=None),
            ),
            constant_biases=(
                ConstantBias(role="Source", voltage_v=0.0, source_range_code=11,
                             current_compliance_a=None),
                ConstantBias(role="Bulk", voltage_v=0.0, source_range_code=11,
                             current_compliance_a=None),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Gate": 2.0, "Drain": 2.0, "Source": 0.5, "Bulk": 0.5},
                max_abs_current_by_role={"Gate": 1e-2, "Drain": 1e-2, "Source": 1e-2, "Bulk": 1e-2},
                max_differential_voltage={},
                require_explicit_compliance=False,
            ),
            thermal=ThermalPlanConfig(
                mode="monitor_only",
                setpoints_k=(),
                heater_range=0,
            ),
        )
        win.plan_editor.load_plan(plan)
        rebuilt = win.plan_editor.build_plan()
        assert rebuilt.inner_sweep.current_compliance_a == pytest.approx(1e-8)
        assert rebuilt.terminals[0].voltage_range_code == -11
        assert rebuilt.outer_axes[0].current_compliance_a is None
        assert rebuilt.constant_biases[0].current_compliance_a is None
        assert rebuilt.thermal is not None
        assert rebuilt.thermal.setpoints_k == ()
        assert rebuilt.thermal.heater_range == 0

        inv = default_lab_e5270b_inventory(verified_via_discovery=False)
        cli_cmds = PlanCompiler.compile(plan, inv).preview_commands
        gui_cmds = PlanCompiler.compile(rebuilt, inv).preview_commands
        assert gui_cmds == cli_cmds

        # #19 Invalid zero + nonzero in abs_log still plots nonzero cross marker.
        # #20 Exact temperature itemData preserved (4.2000004 K).
        # #21 Profile x_axis / y_axis restored when matching columns load.
        prof = MeasurementProfile(
            name="axis_restore",
            plan=plan,
            ui_preferences=UiPlotPreferences(
                y_mode="abs_log",
                x_axis="reported_Gate_V",
                y_axis="meas_Gate_I_A",
                show_compliance_markers=True,
                show_invalid_markers=True,
                separate_branches=True,
            ),
        )
        prof_path = tmp_path / "axis_restore.json"
        prof.save_json_atomic(prof_path)
        win.load_profile_file(prof_path, prompt_migration=False)

        df = pd.DataFrame(
            [
                {
                    "chunk_id": 0, "point_index": 0, "is_point_valid": True,
                    "set_Gate_V": 0.0, "reported_Gate_V": 0.0, "set_temperature_K": 4.2000004,
                    "meas_Drain_I_A": 1e-6, "status_Drain_I": "N",
                    "valid_Drain_I": True, "comp_Drain_I": False,
                    "meas_Gate_I_A": 0.0, "status_Gate_I": "X",
                    "valid_Gate_I": False, "comp_Gate_I": False,
                },
                {
                    "chunk_id": 0, "point_index": 1, "is_point_valid": True,
                    "set_Gate_V": 0.5, "reported_Gate_V": 0.5, "set_temperature_K": 4.2000004,
                    "meas_Drain_I_A": 2e-6, "status_Drain_I": "N",
                    "valid_Drain_I": True, "comp_Drain_I": False,
                    "meas_Gate_I_A": 1e-3, "status_Gate_I": "X",
                    "valid_Gate_I": False, "comp_Gate_I": False,
                },
            ]
        )
        win.plot_widget.set_dataframe(df)
        assert win.plot_widget.x_combo.currentText() == "reported_Gate_V"
        assert win.plot_widget.y_combo.currentText() == "meas_Gate_I_A"
        assert win.plot_widget.temp_combo.itemData(1) == pytest.approx(4.2000004, abs=1e-12)
        win.plot_widget.temp_combo.setCurrentIndex(1)
        assert len(win.plot_widget.rendered_series) == 1
        # Confirm nonzero invalid marker item exists even alongside zero invalid point.
        plot_items = win.plot_widget.plot_widget.getPlotItem().listDataItems()
        assert any(
            it.opts.get("symbol") == "x" and len(it.xData) == 1
            for it in plot_items
        )
    finally:
        win._allow_close = True
        win.close()


def test_gui_terminal_race_archive_isolation_exact_numerics_and_axis_persistence(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    import pandas as pd

    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        OuterVoltageAxis,
        ProtectionPolicy,
        TerminalMapping,
        ThermalPlanConfig,
        ThermalStabilizationPolicy,
    )
    from pyvar3.experiment.profiles import MeasurementProfile, UiPlotPreferences
    from pyvar3.gui.main_window import MainWindow
    from pyvar3.instruments.capabilities import InstrumentFamily, SweepMode
    from pyvar3.instruments.model335 import ThermalReading, ThermalSnapshot
    from pyvar3.instruments.model335_commands import HeaterStatus, ThermalReadingStatusFlag
    from pyvar3.instruments.safety import ShutdownReport
    from pyvar3.storage.run_store import RunStore, SweepChunk

    monkeypatch.setenv("PYVAR3_STATE_DIR", str(tmp_path / "state"))
    win = MainWindow()
    win.show()
    try:
        # CPv & CQB: 9 queued chunks (#0..#8) + run_completed while worker.is_alive()==True.
        ok_r = ThermalReading(
            channel="A", sensor_label="sample", temperature_k=300.0, raw_status_code=0,
            status_flags=ThermalReadingStatusFlag(0), is_valid=True, units="K",
            timestamp_utc="", monotonic_s=1.0, sequence_id=1,
        )
        snap_ok = ThermalSnapshot(
            captured_utc="", captured_monotonic_s=1.0, sequence_id=1,
            readings={"A": ok_r}, control_loop=1, control_channel="A",
            setpoint_value=300.0, setpoint_units="KELVIN",
            ramp_enabled=False, ramp_rate_k_per_min=0.0, is_ramping=False,
            heater_range=2, heater_output_pct=5.0, heater_status=HeaterStatus.NO_ERROR,
        )
        alive = {"on": True}
        win._active_run_generation = win._event_queue.reset_run_counters()
        win._run_settled = False
        win._worker = SimpleNamespace(  # type: ignore[assignment]
            is_alive=lambda: alive["on"],
            latest_thermal_snapshot=lambda: snap_ok,
        )
        win._active_run_resource = "sim://e5270b"
        win._safety.mark_run_started("r_tail")
        parsed = SimpleNamespace(raw_text="", points=(), is_complete=True)
        for cid in range(9):
            df_c = pd.DataFrame(
                [
                    {
                        "chunk_id": cid, "point_index": 0, "is_point_valid": True,
                        "set_Gate_V": float(cid), "meas_Drain_I_A": float(cid + 1),
                        "status_Drain_I": "N", "valid_Drain_I": True, "comp_Drain_I": False,
                    }
                ]
            )
            win._event_queue.push_chunk(
                SweepChunk(
                    chunk_id=cid, outer_coords={}, constant_biases={},
                    parsed=parsed, dataframe=df_c,  # type: ignore[arg-type]
                    started_utc="", completed_utc="", monotonic_s=float(cid),
                ),
                generation=win._active_run_generation,
            )
        win._event_queue.push_terminal(
            "run_completed",
            SimpleNamespace(
                run_dir=tmp_path / "r_tail",
                final_state="COMPLETED",
                shutdown_report=ShutdownReport(confirmed_safe=True, reason="ok"),
                thermal_shutdown_report=None,
            ),
            generation=win._active_run_generation,
        )
        # Tick 1 drains 8 chunks, flushes tail chunk #8 before settling terminal, marks Stale,
        # and re-enables toolbar even while is_alive() is still briefly True.
        win._on_timer_tick()
        assert win._run_settled is True
        assert win.th_state.text() == "Stale"
        assert all(b.isEnabled() for b in win._run_guarded_buttons)
        assert len(win.plot_widget.current_dataframe) == 9

        # Tick 2 while worker is still returning MUST keep thermal strip Stale.
        win._on_timer_tick()
        assert win.th_state.text() == "Stale"

        # Load archive [900]; next tick MUST NOT append stale chunk #8.
        arch_df = pd.DataFrame(
            [
                {
                    "chunk_id": 8, "point_index": 0, "is_point_valid": True,
                    "set_Gate_V": 0.0, "meas_Drain_I_A": 900.0,
                    "status_Drain_I": "N", "valid_Drain_I": True, "comp_Drain_I": False,
                }
            ]
        )
        monkeypatch.setattr(
            RunStore,
            "recover",
            staticmethod(
                lambda _p: SimpleNamespace(
                    dataframe=arch_df, status={"state": "COMPLETED", "expected_chunks": 1},
                    committed_chunks=({"chunk_id": 8},), integrity_errors=(),
                    status_valid=True, manifest_valid=True,
                )
            ),
        )
        win.load_run_directory(tmp_path / "archive")
        alive["on"] = False
        win._on_timer_tick()
        assert list(win.plot_widget.current_dataframe["meas_Drain_I_A"]) == [900.0]

        # CQv: pending X/Y preserved on empty-plot save, and updated when user picks new axis.
        win.plot_widget.clear_data()
        win.plot_widget.set_axis_preferences("reported_Gate_V", "meas_Gate_I_A")
        assert win.plot_widget.preferred_x_axis() == "reported_Gate_V"
        assert win.plot_widget.preferred_y_axis() == "meas_Gate_I_A"
        df_two = pd.DataFrame(
            [
                {
                    "chunk_id": 0, "point_index": 0, "is_point_valid": True,
                    "set_Gate_V": 0.0, "reported_Gate_V": 0.0,
                    "meas_Drain_I_A": 1e-6, "status_Drain_I": "N",
                    "valid_Drain_I": True, "comp_Drain_I": False,
                    "meas_Gate_I_A": 1e-9, "status_Gate_I": "N",
                    "valid_Gate_I": True, "comp_Gate_I": False,
                }
            ]
        )
        win.plot_widget.set_dataframe(df_two)
        win.plot_widget.x_combo.setCurrentText("set_Gate_V")
        win.plot_widget.y_combo.setCurrentText("meas_Drain_I_A")
        assert win.plot_widget.preferred_x_axis() == "set_Gate_V"
        assert win.plot_widget.preferred_y_axis() == "meas_Drain_I_A"
        win.plot_widget.set_dataframe(df_two)
        assert win.plot_widget.x_combo.currentText() == "set_Gate_V"
        assert win.plot_widget.y_combo.currentText() == "meas_Drain_I_A"

        # Exact numeric no-op round-trip parity (no clamping/rounding).
        plan_exact = ExperimentPlan(
            name="exact_numerics",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping("Gate", 4, measure_current=True, current_range_code=0),
                TerminalMapping("Drain", 1, measure_current=True, current_range_code=-18),
                TerminalMapping("Source", 2, measure_current=False),
                TerminalMapping("Bulk", 3, measure_current=False),
            ),
            inner_sweep=win.plan_editor.build_plan().inner_sweep.__class__(
                role="Gate", start_v=0.00012, stop_v=1.80004, steps=5,
                mode=SweepMode.LINEAR_SINGLE, source_range_code=400,
                current_compliance_a=1e-8,
            ),
            outer_axes=(
                OuterVoltageAxis(role="Drain", values_v=(0.1,), source_range_code=11,
                                 current_compliance_a=1e-2),
            ),
            constant_biases=(
                ConstantBias(role="Source", voltage_v=0.0, source_range_code=11,
                             current_compliance_a=1e-2),
                ConstantBias(role="Bulk", voltage_v=0.0, source_range_code=11,
                             current_compliance_a=1e-2),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Gate": 2.0, "Drain": 2.0, "Source": 0.5, "Bulk": 0.5},
                max_abs_current_by_role={"Gate": 1e-2, "Drain": 1e-2, "Source": 1e-2, "Bulk": 1e-2},
                max_differential_voltage={},
                require_explicit_compliance=True,
            ),
            acquisition=AcquisitionSettings(hold_s=0.0009, delay_s=0.0004),
            thermal=ThermalPlanConfig(
                mode="controlled_sweep",
                setpoints_k=(4.2000004,),
                stabilization=ThermalStabilizationPolicy(dwell_s=0.04),
                abort_thermal_policy="disable_heater",
            ),
        )
        win.plan_editor.load_plan(plan_exact)
        rebuilt = win.plan_editor.build_plan()
        assert rebuilt.inner_sweep.source_range_code == 400
        assert rebuilt.inner_sweep.start_v == pytest.approx(0.00012, abs=1e-12)
        assert rebuilt.inner_sweep.stop_v == pytest.approx(1.80004, abs=1e-12)
        assert rebuilt.acquisition.hold_s == pytest.approx(0.0009, abs=1e-12)
        assert rebuilt.acquisition.delay_s == pytest.approx(0.0004, abs=1e-12)
        assert rebuilt.thermal is not None
        assert rebuilt.thermal.stabilization.dwell_s == pytest.approx(0.04, abs=1e-12)
        assert rebuilt.thermal.setpoints_k == (pytest.approx(4.2000004, abs=1e-12),)
        # Confirm profile save/reload preserves pending preferences before data exists.
        prof = MeasurementProfile(
            name="p", plan=rebuilt,
            ui_preferences=UiPlotPreferences(
                y_mode="abs_log", x_axis="reported_Gate_V", y_axis="meas_Gate_I_A",
            ),
        )
        p_file = tmp_path / "p.json"
        prof.save_json_atomic(p_file)
        win.plot_widget.clear_data()
        win.load_profile_file(p_file, prompt_migration=False)
        assert win.plot_widget.preferred_x_axis() == "reported_Gate_V"
        assert win.plot_widget.preferred_y_axis() == "meas_Gate_I_A"
    finally:
        win._allow_close = True
        win.close()
