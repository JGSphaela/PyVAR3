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
