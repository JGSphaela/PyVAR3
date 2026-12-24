"""PyVAR3 v2 PySide6 + pyqtgraph desktop workbench."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from pyvar3.exceptions import PlanValidationError
from pyvar3.experiment.compiler import CompiledExperimentPlan, PlanCompiler
from pyvar3.experiment.plan import ExperimentPlan, reject_duplicate_json_keys
from pyvar3.experiment.profiles import (
    MeasurementProfile,
    UiPlotPreferences,
    list_builtin_plan_paths,
    migrate_profile_dict,
)
from pyvar3.gui.csv_import_dialog import CsvImportDialog
from pyvar3.gui.event_queue import BoundedUiEventQueue
from pyvar3.gui.icons import make_icon
from pyvar3.gui.plan_editor import PlanEditorWidget
from pyvar3.gui.plot_widget import LivePlotWidget
from pyvar3.gui.preview_dialog import PlanPreviewDialog
from pyvar3.gui.safety_state import SafetyUiState
from pyvar3.gui.theme import (
    ACCENT,
    STATUS_DANGER,
    STATUS_SAFE,
    STATUS_WARN,
    TEXT_PRIMARY,
)
from pyvar3.gui.viewer3d import Viewer3DDialog
from pyvar3.gui.worker import (
    SweepLaunchSpec,
    SweepWorker,
    launch_probe_worker,
    launch_safe_shutdown_worker,
    launch_thermal_probe_worker,
    launch_thermal_recovery_worker,
    resolve_family,
)
from pyvar3.instruments.capabilities import (
    InstrumentFamily,
    MainframeInventory,
    default_b1500_inventory,
    default_lab_e5270b_inventory,
)
from pyvar3.instruments.model335 import ThermalSnapshot
from pyvar3.instruments.model335_commands import HeaterStatus
from pyvar3.instruments.resource_id import canonicalize_resource_name
from pyvar3.instruments.safety import SafetyLatch, ShutdownReport
from pyvar3.storage.run_store import RunStore


def _format_setpoint_unit(units: str | None) -> str:
    if units is None or not str(units).strip():
        return "?"
    norm = str(units).strip().upper()
    if norm in ("KELVIN", "K"):
        return "K"
    if norm in ("CELSIUS", "C"):
        return "°C"
    if norm in ("SENSOR", "S"):
        return "sensor"
    return str(units).strip()


class _RecoveryDialog(QDialog):
    """Explicit recovery dialog keeping SMU and Model 335 thermal recovery separate."""

    def __init__(
        self,
        *,
        smu_resource: str,
        smu_fault_active: bool,
        thermal_resource: str | None,
        thermal_fault_active: bool,
        thermal_abort_policy: str = "hold_current",
        thermal_standby_setpoint_k: float | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Safety recovery")
        self.resize(520, 260)
        self.action: str | None = None
        self.offline_note: str = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        if smu_fault_active:
            lbl = QLabel(f"SMU fault resource: {smu_resource}")
            lbl.setObjectName("monoValue")
            layout.addWidget(lbl)
        if thermal_fault_active:
            sp_txt = (
                f" (standby={thermal_standby_setpoint_k:g} K)"
                if thermal_standby_setpoint_k is not None
                else ""
            )
            th_lbl = QLabel(
                f"Thermal fault resource: {thermal_resource or 'unbound Model 335'} · "
                f"policy={thermal_abort_policy}{sp_txt}"
            )
            th_lbl.setObjectName("monoValue")
            th_lbl.setWordWrap(True)
            layout.addWidget(th_lbl)

        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText(
            "Operator note (required for offline acknowledgement)"
        )
        layout.addWidget(self.note_edit)

        row = QHBoxLayout()
        row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        row.addWidget(cancel_btn)

        if smu_fault_active:
            smu_off_btn = QPushButton("Ack SMU offline")
            smu_off_btn.clicked.connect(lambda: self._pick("smu_offline", require_note=True))
            smu_ver_btn = QPushButton("Verify SMU shutdown")
            smu_ver_btn.setObjectName("primary")
            smu_ver_btn.clicked.connect(lambda: self._pick("smu_verify", require_note=False))
            row.addWidget(smu_off_btn)
            row.addWidget(smu_ver_btn)

        if thermal_fault_active:
            th_off_btn = QPushButton("Ack thermal fault")
            th_off_btn.clicked.connect(lambda: self._pick("thermal_offline", require_note=True))
            row.addWidget(th_off_btn)
            if thermal_resource:
                th_ver_btn = QPushButton("Verify Model 335")
                th_ver_btn.setObjectName("primary" if not smu_fault_active else "")
                th_ver_btn.clicked.connect(
                    lambda: self._pick("thermal_verify", require_note=False)
                )
                row.addWidget(th_ver_btn)
        layout.addLayout(row)

    def _pick(self, action: str, *, require_note: bool) -> None:
        note = self.note_edit.text().strip()
        if require_note and not note:
            self.note_edit.setFocus()
            return
        self.action = action
        self.offline_note = note
        self.accept()


class MainWindow(QMainWindow):
    """Single PySide6 frontend sharing PlanCompiler and SafetyLatch semantics with CLI."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("PyVAR3")
        self.resize(1440, 880)
        self.setMinimumSize(1120, 700)

        self._event_queue = BoundedUiEventQueue(max_chunks=64)
        self._safety = SafetyUiState("sim://e5270b")
        self._worker: SweepWorker | None = None
        self._last_compiled: CompiledExperimentPlan | None = None
        self._last_compile_error: str | None = None
        self._discovered_inventories: dict[str, MainframeInventory] = {}
        self._loaded_profile_meta: tuple[str, str, tuple[str, ...]] = ("", "", ())
        self._preview_dialog: PlanPreviewDialog | None = None
        self._last_run_dir: Path | None = None
        self._active_run_resource: str | None = None
        self._active_run_family: InstrumentFamily | None = None
        self._active_run_thermal_resource: str | None = None
        self._active_run_thermal_channels: tuple[str, ...] = ("A", "B")
        self._active_run_thermal_loop: int = 1
        self._active_run_thermal_abort_policy: str = "hold_current"
        self._active_run_thermal_standby_k: float | None = None
        self._active_run_thermal_tolerance_k: float = 0.5
        self._active_run_generation: int = 0
        self._run_settled: bool = True
        self._bound_fault_resource: str | None = None
        self._bound_fault_family: InstrumentFamily | None = None
        self._bound_fault_thermal_resource: str | None = None
        self._bound_fault_thermal_channels: tuple[str, ...] = ("A", "B")
        self._bound_fault_thermal_loop: int = 1
        self._bound_fault_thermal_abort_policy: str = "hold_current"
        self._bound_fault_thermal_standby_k: float | None = None
        self._bound_fault_thermal_tolerance_k: float = 0.5
        self._recovery_in_flight = False
        self._close_pending = False
        self._allow_close = False
        self._thermal_has_reading = False
        self._run_guarded_buttons: tuple[QPushButton, ...] = ()

        self._build_ui()
        self._bind_shortcuts()

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._on_timer_tick)
        self._timer.start()

        self._load_default_or_example_plan()
        self._sync_latch_and_validate()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # 1. Persistent top-edge Safety Rail (always visible, outside dialogs/scroll areas)
        self.safety_rail = QFrame()
        self.safety_rail.setObjectName("safetyRail")
        self.safety_rail.setProperty("level", "idle_safe")
        rail_layout = QHBoxLayout(self.safety_rail)
        rail_layout.setContentsMargins(16, 10, 16, 10)
        rail_layout.setSpacing(12)

        logo_lbl = QLabel()
        logo_path = Path(__file__).resolve().parents[1] / "assets" / "logo.png"
        if logo_path.is_file():
            px = QPixmap(str(logo_path)).scaled(
                24,
                24,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            logo_lbl.setPixmap(px)
        rail_layout.addWidget(logo_lbl)

        wordmark = QLabel("PyVAR3")
        wordmark.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {TEXT_PRIMARY};")
        rail_layout.addWidget(wordmark)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: #31363c; max-width: 1px;")
        rail_layout.addWidget(sep)

        self.safety_icon_lbl = QLabel()
        rail_layout.addWidget(self.safety_icon_lbl)

        self.safety_headline_lbl = QLabel("Safe OFF")
        self.safety_headline_lbl.setObjectName("safetyHeadline")
        self.safety_headline_lbl.setProperty("level", "idle_safe")
        rail_layout.addWidget(self.safety_headline_lbl)

        self.safety_detail_lbl = QLabel("Idle")
        self.safety_detail_lbl.setObjectName("secondary")
        rail_layout.addWidget(self.safety_detail_lbl, 1)

        self.resource_badge_lbl = QLabel("sim://e5270b")
        self.resource_badge_lbl.setObjectName("monoSmall")
        rail_layout.addWidget(self.resource_badge_lbl)

        self.recover_btn = QPushButton("Recover…")
        self.recover_btn.setVisible(False)
        self.recover_btn.clicked.connect(self._on_recover_clicked)
        rail_layout.addWidget(self.recover_btn)

        self.stop_curve_btn = QPushButton("Stop curve")
        self.stop_curve_btn.setIcon(make_icon("stop"))
        self.stop_curve_btn.setEnabled(False)
        self.stop_curve_btn.clicked.connect(self._on_stop_after_curve)
        rail_layout.addWidget(self.stop_curve_btn)

        self.estop_btn = QPushButton("Emergency stop")
        self.estop_btn.setObjectName("estop")
        self.estop_btn.setIcon(make_icon("estop", color="#ffffff"))
        self.estop_btn.setToolTip("Active abort (AB / DCL + safe shutdown) — Ctrl+Shift+.")
        self.estop_btn.setEnabled(False)
        self.estop_btn.clicked.connect(self._on_emergency_stop)
        rail_layout.addWidget(self.estop_btn)
        outer.addWidget(self.safety_rail)

        # 2. Compact action bar
        toolbar = QFrame()
        toolbar.setObjectName("toolbarBar")
        tb = QHBoxLayout(toolbar)
        tb.setContentsMargins(16, 8, 16, 8)
        tb.setSpacing(6)

        open_prof_btn = QPushButton("Open profile")
        open_prof_btn.setObjectName("quiet")
        open_prof_btn.setIcon(make_icon("folder"))
        open_prof_btn.clicked.connect(self._on_open_profile)

        save_prof_btn = QPushButton("Save profile")
        save_prof_btn.setObjectName("quiet")
        save_prof_btn.setIcon(make_icon("save"))
        save_prof_btn.clicked.connect(self._on_save_profile)

        load_plan_btn = QPushButton("Load plan")
        load_plan_btn.setObjectName("quiet")
        load_plan_btn.clicked.connect(self._on_open_plan)

        import_csv_btn = QPushButton("Import CSV")
        import_csv_btn.setObjectName("quiet")
        import_csv_btn.setIcon(make_icon("upload"))
        import_csv_btn.clicked.connect(self._on_import_csv)

        open_run_btn = QPushButton("Open run")
        open_run_btn.setObjectName("quiet")
        open_run_btn.clicked.connect(self._on_open_run)

        view3d_btn = QPushButton("3D view")
        view3d_btn.setObjectName("quiet")
        view3d_btn.setIcon(make_icon("cube"))
        view3d_btn.clicked.connect(self._on_open_3d)

        for b in (
            open_prof_btn,
            save_prof_btn,
            load_plan_btn,
            import_csv_btn,
            open_run_btn,
            view3d_btn,
        ):
            tb.addWidget(b)

        tb.addStretch()

        self.probe_btn = QPushButton("Probe")
        self.probe_btn.setIcon(make_icon("activity"))
        self.probe_btn.clicked.connect(self._on_probe_smu)

        self.probe_th_btn = QPushButton("Probe T")
        self.probe_th_btn.setIcon(make_icon("thermometer"))
        self.probe_th_btn.clicked.connect(self._on_probe_thermal)

        self.preview_btn = QPushButton("Preview")
        self.preview_btn.setIcon(make_icon("eye"))
        self.preview_btn.clicked.connect(self._on_preview_plan)

        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("primary")
        self.start_btn.setIcon(make_icon("play", color="#0d1518"))
        self.start_btn.clicked.connect(self._on_start_run)

        self._run_guarded_buttons = (
            open_prof_btn,
            save_prof_btn,
            load_plan_btn,
            import_csv_btn,
            open_run_btn,
            view3d_btn,
            self.probe_btn,
            self.probe_th_btn,
        )
        tb.addWidget(self.probe_btn)
        tb.addWidget(self.probe_th_btn)
        tb.addWidget(self.preview_btn)
        tb.addWidget(self.start_btn)
        outer.addWidget(toolbar)

        # 3. Non-blocking inline save/export error banner (independent of safety rail!)
        self.save_error_bar = QFrame()
        self.save_error_bar.setObjectName("saveErrorBar")
        self.save_error_bar.setVisible(False)
        se_layout = QHBoxLayout(self.save_error_bar)
        se_layout.setContentsMargins(12, 6, 12, 6)
        self.save_error_lbl = QLabel("")
        self.save_error_lbl.setWordWrap(True)
        se_layout.addWidget(self.save_error_lbl, 1)
        dismiss_btn = QPushButton("Dismiss")
        dismiss_btn.setObjectName("quiet")
        dismiss_btn.clicked.connect(self._on_dismiss_save_error)
        se_layout.addWidget(dismiss_btn)

        # 4. Main split body
        body_wrap = QVBoxLayout()
        body_wrap.setContentsMargins(16, 12, 16, 12)
        body_wrap.setSpacing(10)
        body_wrap.addWidget(self.save_error_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left inspector column
        left_panel = QFrame()
        left_panel.setObjectName("panel")
        left_panel.setMinimumWidth(392)
        left_panel.setMaximumWidth(520)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)

        self.plan_editor = PlanEditorWidget()
        self.plan_editor.plan_changed.connect(self._on_plan_changed)
        left_layout.addWidget(self.plan_editor, 1)

        self.validation_label = QLabel("—")
        self.validation_label.setObjectName("monoSmall")
        self.validation_label.setWordWrap(True)
        left_layout.addWidget(self.validation_label)

        splitter.addWidget(left_panel)

        # Right live-plot & telemetry viewport
        right_col = QWidget()
        right_layout = QVBoxLayout(right_col)
        right_layout.setContentsMargins(12, 0, 0, 0)
        right_layout.setSpacing(10)

        # Compact thermal telemetry strip (truthful unprimed labels: "—")
        self.thermal_strip = QFrame()
        self.thermal_strip.setObjectName("thermalStrip")
        th_l = QHBoxLayout(self.thermal_strip)
        th_l.setContentsMargins(14, 8, 14, 8)
        th_l.setSpacing(20)
        self.th_ch_a = self._add_metric(th_l, "Sensor A", "—")
        self.th_ch_b = self._add_metric(th_l, "Sensor B", "—")
        self.th_sp = self._add_metric(th_l, "Setpoint", "—")
        self.th_htr = self._add_metric(th_l, "Heater", "—")
        self.th_state = self._add_metric(th_l, "Thermal", "Unprimed")
        th_l.addStretch()
        right_layout.addWidget(self.thermal_strip)

        # Plot card
        plot_panel = QFrame()
        plot_panel.setObjectName("panel")
        pp_l = QVBoxLayout(plot_panel)
        pp_l.setContentsMargins(12, 12, 12, 10)
        self.plot_widget = LivePlotWidget()
        pp_l.addWidget(self.plot_widget, 1)
        right_layout.addWidget(plot_panel, 1)

        # Bottom run progress + compact log
        bottom_panel = QFrame()
        bottom_panel.setObjectName("panel")
        bp_l = QVBoxLayout(bottom_panel)
        bp_l.setContentsMargins(12, 8, 12, 8)
        bp_l.setSpacing(6)

        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_label = QLabel("Idle")
        self.progress_label.setObjectName("monoSmall")
        self.dropped_label = QLabel("")
        self.dropped_label.setObjectName("monoSmall")
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.progress_label)
        prog_row.addWidget(self.dropped_label)
        bp_l.addLayout(prog_row)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(96)
        bp_l.addWidget(self.log_view)
        right_layout.addWidget(bottom_panel)

        splitter.addWidget(right_col)
        splitter.setSizes([404, 1000])
        body_wrap.addWidget(splitter, 1)
        outer.addLayout(body_wrap, 1)

    def _add_metric(self, parent_layout: QHBoxLayout, label: str, initial: str) -> QLabel:
        box = QVBoxLayout()
        box.setSpacing(2)
        cap = QLabel(label)
        cap.setObjectName("muted")
        val = QLabel(initial)
        val.setObjectName("monoMetric")
        box.addWidget(cap)
        box.addWidget(val)
        parent_layout.addLayout(box)
        return val

    def _bind_shortcuts(self) -> None:
        estop_sc = QShortcut(QKeySequence("Ctrl+Shift+."), self)
        estop_sc.activated.connect(self._on_emergency_stop)

    def _load_default_or_example_plan(self) -> None:
        for path in list_builtin_plan_paths():
            if path.name == "e5270b_nmos_idvg.json":
                try:
                    self.plan_editor.load_plan(ExperimentPlan.from_json_file(path))
                    return
                except Exception:
                    return

    def _append_log(self, msg: str) -> None:
        self.log_view.appendPlainText(msg)

    def _is_worker_alive(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _is_run_active(self) -> bool:
        return self._worker is not None and (not self._run_settled)

    def _effective_inventory(self, plan: ExperimentPlan, resource: str) -> MainframeInventory:
        canon = canonicalize_resource_name(resource)
        cached = self._discovered_inventories.get(canon)
        if cached is not None and cached.family == resolve_family(plan, resource):
            return cached
        fam = resolve_family(plan, resource)
        if fam == InstrumentFamily.B1500:
            return default_b1500_inventory(verified_via_discovery=False)
        return default_lab_e5270b_inventory(verified_via_discovery=False)

    def _on_plan_changed(self) -> None:
        self._sync_latch_and_validate()

    def _sync_latch_and_validate(self) -> None:
        res = self.plan_editor.resource() or "sim://e5270b"
        running = self._is_run_active()
        snap_before = self._safety.snapshot()
        if running and self._active_run_resource is not None:
            self._safety.set_resource(self._active_run_resource)
        elif self._bound_fault_resource is not None and snap_before.smu_fault_active:
            self._safety.set_resource(self._bound_fault_resource)
            try:
                self._safety.sync_from_latch(SafetyLatch(self._bound_fault_resource))
            except Exception as exc:
                self._safety.mark_unconfirmed_fault(f"Latch read failed: {exc}")
        elif not running and not snap_before.smu_fault_active:
            self._safety.set_resource(res)
            try:
                latch = SafetyLatch(res)
                self._safety.sync_from_latch(latch)
                if self._safety.snapshot().smu_fault_active:
                    self._bound_fault_resource = res
                    try:
                        self._bound_fault_family = resolve_family(
                            self.plan_editor.build_plan(), res
                        )
                    except Exception:
                        self._bound_fault_family = InstrumentFamily.E5270B
            except Exception as exc:
                self._safety.mark_unconfirmed_fault(f"Latch read failed: {exc}")
                self._bound_fault_resource = res
                self._bound_fault_family = InstrumentFamily.E5270B

        if not self._safety.snapshot().smu_fault_active and not running:
            self._bound_fault_resource = None
            self._bound_fault_family = None

        try:
            plan = self.plan_editor.build_plan()
            inv = self._effective_inventory(plan, res)
            compiled = PlanCompiler.compile(plan, inv)
            self._last_compiled = compiled
            self._last_compile_error = None
            self._safety.set_plan_valid(True)
            self.validation_label.setText(
                f"Valid · {compiled.total_curves} curves · {compiled.total_points} pts"
            )
            self.validation_label.setStyleSheet(f"color: {STATUS_SAFE};")
            if self._preview_dialog is not None and self._preview_dialog.isVisible():
                self._preview_dialog.set_compiled_plan(compiled)
        except Exception as exc:
            self._last_compiled = None
            self._last_compile_error = str(exc)
            self._safety.set_plan_valid(False)
            self.validation_label.setText(str(exc))
            self.validation_label.setStyleSheet(f"color: {STATUS_WARN};")
            if self._preview_dialog is not None and self._preview_dialog.isVisible():
                self._preview_dialog.set_error(str(exc))

        self._render_safety_rail()

    def _render_safety_rail(self) -> None:
        snap = self._safety.snapshot()
        self.safety_rail.setProperty("level", snap.level)
        self.safety_headline_lbl.setProperty("level", snap.level)
        self.safety_headline_lbl.setText(snap.headline)
        self.safety_detail_lbl.setText(snap.detail)
        self.resource_badge_lbl.setText(snap.resource)

        icon_color = {
            "idle_safe": STATUS_SAFE,
            "energized": ACCENT,
            "stopping": STATUS_WARN,
            "fault_unknown": STATUS_DANGER,
        }[snap.level]
        icon_name = "shield_alert" if snap.level == "fault_unknown" else "shield_ok"
        self.safety_icon_lbl.setPixmap(make_icon(icon_name, color=icon_color).pixmap(16, 16))

        for w in (self.safety_rail, self.safety_headline_lbl):
            w.style().unpolish(w)
            w.style().polish(w)

        self.start_btn.setEnabled(snap.can_start and not self._recovery_in_flight)
        self.stop_curve_btn.setEnabled(snap.can_stop_graceful)
        self.estop_btn.setEnabled(snap.can_estop)
        self.recover_btn.setVisible(snap.can_recover and not self._recovery_in_flight)
        disable_actions = self._is_run_active() or snap.level in ("energized", "stopping")
        for btn in self._run_guarded_buttons:
            btn.setEnabled(not disable_actions)

        if snap.save_error_banner:
            self.save_error_lbl.setText(snap.save_error_banner)
            self.save_error_bar.setVisible(True)
        else:
            self.save_error_bar.setVisible(False)

        if snap.dropped_render_frames > 0:
            self.dropped_label.setText(f"{snap.dropped_render_frames} coalesced")
        else:
            self.dropped_label.setText("")

    def report_save_error(self, message: str) -> None:
        """Display a non-blocking save/export error without masking or clearing safety faults."""
        self._safety.set_save_error(message)
        self._append_log(f"Save error: {message}")
        self._render_safety_rail()

    def _on_dismiss_save_error(self) -> None:
        self._safety.clear_save_error()
        self._render_safety_rail()

    def load_plan_file(self, path: Path) -> None:
        try:
            plan = ExperimentPlan.from_json_file(path)
            self.plan_editor.load_plan(plan)
            self._append_log(f"Loaded plan {path.name}")
        except Exception as exc:
            self.report_save_error(f"Failed to load plan {path}: {exc}")

    def load_profile_file(self, path: Path, *, prompt_migration: bool = True) -> None:
        try:
            profile = MeasurementProfile.from_json_file(path)
        except Exception as exc:
            if not prompt_migration:
                self.report_save_error(f"Failed to load profile {path}: {exc}")
                return
            try:
                raw = json.loads(
                    path.read_text(encoding="utf-8"),
                    object_pairs_hook=lambda pairs: reject_duplicate_json_keys(
                        pairs,
                        exc_factory=lambda msg: PlanValidationError([msg]),
                        source_desc=f"profile {path}",
                    ),
                )
                migrated = migrate_profile_dict(raw)
            except Exception:
                self.report_save_error(f"Failed to load profile {path}: {exc}")
                return
            summary = "\n".join(f"- {c}" for c in migrated.changes)
            reply = QMessageBox.question(
                self,
                "Migrate raw plan to profile",
                f"{path.name} is a raw {migrated.source_kind} file, not a MeasurementProfile.\n\n"
                f"Apply explicit migration?\n{summary}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self._append_log(f"Skipped migrating {path.name}.")
                return
            profile = migrated.profile
            self._append_log(
                f"Explicitly migrated {path.name}: {'; '.join(migrated.changes)}"
            )
        self._loaded_profile_meta = (profile.name, profile.description, profile.tags)
        self.plan_editor.load_plan(profile.plan)
        prefs = profile.ui_preferences
        self.plot_widget.set_axis_preferences(prefs.x_axis, prefs.y_axis)
        self.plot_widget.set_y_mode(prefs.y_mode)
        self.plot_widget.comp_cb.setChecked(prefs.show_compliance_markers)
        self.plot_widget.inv_cb.setChecked(prefs.show_invalid_markers)
        self.plot_widget.sep_branch_cb.setChecked(prefs.separate_branches)
        self._append_log(f"Loaded profile {profile.name}")

    def load_run_directory(self, run_dir: Path) -> None:
        if self._is_run_active():
            self.report_save_error("Cannot open an archived run while a sweep is active.")
            return
        try:
            report = RunStore.recover(run_dir)
            self._event_queue.reset_run_counters()
            self._last_run_dir = run_dir
            self.plot_widget.set_dataframe(report.dataframe, include_legacy_unknown=False)
            status = report.status if isinstance(report.status, dict) else {}
            state_str = str(status.get("state", "UNKNOWN"))
            expected = status.get("expected_chunks")
            completed = len(report.committed_chunks)
            issues: list[str] = list(report.integrity_errors)
            if not report.status_valid:
                issues.append("status.json invalid or missing")
            if not report.manifest_valid:
                issues.append("manifest.json invalid or missing")
            if expected is not None and completed != expected:
                issues.append(f"incomplete chunks ({completed}/{expected})")
            if state_str != "COMPLETED" and not issues:
                issues.append(f"run state is {state_str}")
            if issues:
                msg = f"Degraded/partial run {run_dir.name}: " + "; ".join(issues)
                self.progress_label.setText(f"Degraded · {run_dir.name}")
                self.report_save_error(msg)
            else:
                self.progress_label.setText(f"Loaded {run_dir.name}")
                self._append_log(f"Loaded run {run_dir} ({len(report.dataframe)} rows)")
        except Exception as exc:
            self.report_save_error(f"Failed to open run {run_dir}: {exc}")

    def _on_open_profile(self) -> None:
        if self._is_run_active():
            self.report_save_error("Profile picker disabled while a sweep is active.")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open profile", "", "JSON (*.json)")
        if path:
            self.load_profile_file(Path(path))

    def _on_save_profile(self) -> None:
        if self._is_run_active():
            self.report_save_error("Profile save disabled while a sweep is active.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save profile", "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            plan = self.plan_editor.build_plan()
            _, desc, tags = self._loaded_profile_meta
            profile = MeasurementProfile(
                name=plan.name,
                plan=plan,
                description=desc,
                tags=tags,
                ui_preferences=UiPlotPreferences(
                    y_mode=self.plot_widget.y_mode,
                    x_axis=self.plot_widget.preferred_x_axis(),
                    y_axis=self.plot_widget.preferred_y_axis(),
                    show_compliance_markers=self.plot_widget.comp_cb.isChecked(),
                    show_invalid_markers=self.plot_widget.inv_cb.isChecked(),
                    separate_branches=self.plot_widget.sep_branch_cb.isChecked(),
                ),
            )
            dest = profile.save_json_atomic(path)
            self._append_log(f"Saved profile {dest}")
        except Exception as exc:
            self.report_save_error(f"Profile save failed: {exc}")

    def _on_open_plan(self) -> None:
        if self._is_run_active():
            self.report_save_error("Plan picker disabled while a sweep is active.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load ExperimentPlan JSON", "", "JSON (*.json)"
        )
        if path:
            self.load_plan_file(Path(path))

    def _on_import_csv(self) -> None:
        if self._is_run_active():
            self.report_save_error("CSV import disabled while a sweep is active.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Import historical CSV", "", "CSV (*.csv);;All files (*)"
        )
        if not path:
            return
        try:
            dlg = CsvImportDialog(path, self)
            if dlg.exec() == QDialog.DialogCode.Accepted and dlg.import_result is not None:
                if self._is_run_active():
                    self.report_save_error(
                        "Ignored CSV import because a sweep started before import completed."
                    )
                    return
                res = dlg.import_result
                self._event_queue.reset_run_counters()
                self.plot_widget.set_dataframe(res.dataframe, include_legacy_unknown=True)
                self.progress_label.setText(f"Legacy CSV · {len(res.dataframe)} rows")
                for w in res.warnings:
                    self._append_log(f"CSV warning: {w}")
        except Exception as exc:
            self.report_save_error(f"CSV import failed: {exc}")

    def _on_open_run(self) -> None:
        if self._is_run_active():
            self.report_save_error("Open run disabled while a sweep is active.")
            return
        d = QFileDialog.getExistingDirectory(self, "Open RunStore directory", "")
        if d:
            self.load_run_directory(Path(d))

    def _on_open_3d(self) -> None:
        if self._is_run_active():
            self.report_save_error("3D viewer disabled while a sweep is active.")
            return
        dlg = Viewer3DDialog(
            self.plot_widget.current_dataframe,
            include_legacy_unknown=self.plot_widget.include_legacy_unknown,
            parent=self,
        )
        dlg.exec()

    def _on_preview_plan(self) -> None:
        if self._preview_dialog is None:
            self._preview_dialog = PlanPreviewDialog(self)
        if self._last_compiled is not None:
            self._preview_dialog.set_compiled_plan(self._last_compiled)
        else:
            self._preview_dialog.set_error(self._last_compile_error or "Invalid plan")
        self._preview_dialog.show()
        self._preview_dialog.raise_()

    def _on_probe_smu(self) -> None:
        res = self.plan_editor.resource()
        try:
            plan = self.plan_editor.build_plan()
            fam = resolve_family(plan, res)
            asu = self.plan_editor.asu_slots()
        except Exception as exc:
            self.report_save_error(f"Probe setup error: {exc}")
            return
        self._append_log(f"Probing {res} ({fam.value})…")
        launch_probe_worker(res, fam, asu, self._event_queue)

    def _on_probe_thermal(self) -> None:
        th_res = self.plan_editor.thermal_resource()
        if not th_res:
            self.report_save_error("Set a thermal resource before probing Model 335.")
            return
        self._append_log(f"Probing thermal controller {th_res}…")
        launch_thermal_probe_worker(
            th_res,
            self.plan_editor.allow_unvalidated_serial(),
            self._event_queue,
        )

    def _on_start_run(self) -> None:
        self._sync_latch_and_validate()
        if not self._safety.snapshot().can_start or self._last_compiled is None:
            return
        try:
            res = self.plan_editor.resource()
            spec = SweepLaunchSpec(
                plan=self._last_compiled.plan,
                resource=res,
                out_dir=Path(self.plan_editor.out_dir()),
                thermal_resource=self.plan_editor.thermal_resource(),
                inventory=self._last_compiled.inventory,
                asu_slots=self.plan_editor.asu_slots(),
                allow_unvalidated_serial=self.plan_editor.allow_unvalidated_serial(),
                allow_mixed_sim_live=self.plan_editor.allow_mixed_sim_live(),
            )
        except Exception as exc:
            self.report_save_error(f"Launch spec error: {exc}")
            return

        self._active_run_generation = self._event_queue.reset_run_counters()
        self._run_settled = False
        self.plot_widget.clear_data()
        # Always clear previous run thermal readings until the new run actually polls.
        self._reset_thermal_strip()
        self._active_run_resource = spec.resource
        self._active_run_family = resolve_family(spec.plan, spec.resource)
        self._active_run_thermal_resource = spec.thermal_resource
        if spec.plan.thermal is not None:
            self._active_run_thermal_channels = tuple(spec.plan.thermal.monitor_channels)
            self._active_run_thermal_loop = int(spec.plan.thermal.control_loop)
            self._active_run_thermal_abort_policy = str(spec.plan.thermal.abort_thermal_policy)
            self._active_run_thermal_standby_k = spec.plan.thermal.safe_standby_setpoint_k
            self._active_run_thermal_tolerance_k = float(
                spec.plan.thermal.stabilization.tolerance_k
            )
        else:
            self._active_run_thermal_channels = ("A", "B")
            self._active_run_thermal_loop = 1
            self._active_run_thermal_abort_policy = "hold_current"
            self._active_run_thermal_standby_k = None
            self._active_run_thermal_tolerance_k = 0.5
        self._safety.set_resource(spec.resource)
        self.progress_bar.setValue(0)
        self.progress_label.setText(f"0 / {self._last_compiled.total_curves}")
        self._safety.mark_run_started()
        self._render_safety_rail()

        self._worker = SweepWorker(
            spec, self._event_queue, generation=self._active_run_generation
        )
        self._worker.start()

    def _on_stop_after_curve(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            self._worker.cancel_token.request_stop_after_curve("GUI stop after curve")
            self._safety.mark_stopping(active_abort=False)
            self._append_log("Stop after current curve requested.")
            self._render_safety_rail()

    def _on_emergency_stop(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            self._worker.cancel_token.request_active_abort("GUI emergency stop")
            self._safety.mark_stopping(active_abort=True)
            self._append_log("Emergency stop requested (AB / DCL + safe shutdown).")
            self._render_safety_rail()

    def _on_recover_clicked(self) -> None:
        snap = self._safety.snapshot()
        smu_res = self._bound_fault_resource or snap.resource
        smu_fam = self._bound_fault_family or InstrumentFamily.E5270B
        th_res = self._bound_fault_thermal_resource
        dlg = _RecoveryDialog(
            smu_resource=smu_res,
            smu_fault_active=snap.smu_fault_active,
            thermal_resource=th_res,
            thermal_fault_active=snap.thermal_fault_active,
            thermal_abort_policy=self._bound_fault_thermal_abort_policy,
            thermal_standby_setpoint_k=self._bound_fault_thermal_standby_k,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.action is None:
            return
        self._recovery_in_flight = True
        self._render_safety_rail()
        if dlg.action == "smu_offline":
            self._append_log(f"Acknowledging SMU offline safe state for {smu_res}…")
            launch_safe_shutdown_worker(
                smu_res, smu_fam, self._event_queue, acknowledge_offline_note=dlg.offline_note
            )
        elif dlg.action == "smu_verify":
            self._append_log(f"Running verified SMU safe shutdown on {smu_res}…")
            launch_safe_shutdown_worker(smu_res, smu_fam, self._event_queue)
        elif dlg.action == "thermal_offline":
            self._append_log(f"Acknowledging thermal fault offline for {th_res or 'Model 335'}…")
            launch_thermal_recovery_worker(
                th_res or "",
                self.plan_editor.allow_unvalidated_serial(),
                self._bound_fault_thermal_channels,
                self._bound_fault_thermal_loop,
                self._event_queue,
                abort_thermal_policy=self._bound_fault_thermal_abort_policy,
                safe_standby_setpoint_k=self._bound_fault_thermal_standby_k,
                tolerance_k=self._bound_fault_thermal_tolerance_k,
                acknowledge_offline_note=dlg.offline_note,
            )
        elif dlg.action == "thermal_verify" and th_res:
            self._append_log(
                f"Verifying Model 335 thermal recovery on {th_res} "
                f"(policy={self._bound_fault_thermal_abort_policy})…"
            )
            launch_thermal_recovery_worker(
                th_res,
                self.plan_editor.allow_unvalidated_serial(),
                self._bound_fault_thermal_channels,
                self._bound_fault_thermal_loop,
                self._event_queue,
                abort_thermal_policy=self._bound_fault_thermal_abort_policy,
                safe_standby_setpoint_k=self._bound_fault_thermal_standby_k,
                tolerance_k=self._bound_fault_thermal_tolerance_k,
            )

    def _reset_thermal_strip(self) -> None:
        self._thermal_has_reading = False
        self.th_ch_a.setText("—")
        self.th_ch_b.setText("—")
        self.th_sp.setText("—")
        self.th_htr.setText("—")
        self.th_state.setText("Unprimed")
        self.th_state.setStyleSheet("")

    def _mark_thermal_strip_stale(self) -> None:
        if self._thermal_has_reading:
            self.th_state.setText("Stale")
            self.th_state.setStyleSheet(f"color: {STATUS_WARN};")

    def _update_thermal_strip(self, snap: ThermalSnapshot | None) -> None:
        if snap is None:
            return
        self._thermal_has_reading = True
        ra = snap.readings.get("A")
        rb = snap.readings.get("B")
        self.th_ch_a.setText(
            f"{ra.temperature_k:.3f} K" if ra and math.isfinite(ra.temperature_k) else "—"
        )
        self.th_ch_b.setText(
            f"{rb.temperature_k:.3f} K" if rb and math.isfinite(rb.temperature_k) else "—"
        )
        if snap.setpoint_value is not None and math.isfinite(snap.setpoint_value):
            unit_lbl = _format_setpoint_unit(snap.setpoint_units)
            self.th_sp.setText(f"{snap.setpoint_value:.2f} {unit_lbl}")
        else:
            self.th_sp.setText("—")
        self.th_htr.setText(
            f"{snap.heater_output_pct:.1f} %" if snap.heater_output_pct is not None else "—"
        )

        has_alarm = any(r.alarm_active for r in snap.readings.values()) or any(
            hi or lo for hi, lo in snap.observed_alarms.values()
        )
        has_invalid = any(
            (not r.is_valid)
            or (r.raw_status_code != 0)
            or (not math.isfinite(r.temperature_k))
            or (r.temperature_k <= 0.0)
            for r in snap.readings.values()
        )
        if not snap.comm_ok:
            self.th_state.setText("Comm fault")
            self.th_state.setStyleSheet(f"color: {STATUS_DANGER};")
        elif snap.heater_status != HeaterStatus.NO_ERROR:
            self.th_state.setText(snap.heater_status.name)
            self.th_state.setStyleSheet(f"color: {STATUS_DANGER};")
        elif has_alarm:
            self.th_state.setText("Alarm")
            self.th_state.setStyleSheet(f"color: {STATUS_DANGER};")
        elif not snap.readings or has_invalid:
            self.th_state.setText("Invalid")
            self.th_state.setStyleSheet(f"color: {STATUS_DANGER};")
        elif snap.is_ramping:
            self.th_state.setText("Ramping")
            self.th_state.setStyleSheet(f"color: {STATUS_WARN};")
        else:
            # Never claim "Stable" from heater status + ramp-off alone without dwell evidence.
            self.th_state.setText("Heater OK")
            self.th_state.setStyleSheet("")

    def _on_timer_tick(self) -> None:
        batch = self._event_queue.drain(max_chunks=8)
        for line in batch.log_lines:
            self._append_log(line)
        for chunk in batch.chunks:
            self.plot_widget.append_chunk_dataframe(chunk.dataframe)
        if batch.latest_progress is not None:
            cur, tot, elapsed = batch.latest_progress
            pct = int(100 * cur / tot) if tot > 0 else 0
            self.progress_bar.setValue(pct)
            self.progress_label.setText(f"{cur}/{tot} · {elapsed:.1f}s")
        self._safety.set_dropped_render_frames(batch.dropped_render_frames)

        if self._worker is not None and not self._run_settled:
            self._update_thermal_strip(self._worker.latest_thermal_snapshot())

        has_run_terminal = any(
            evt.kind in ("run_completed", "run_aborted", "run_error")
            for evt in batch.terminal_events
        )
        if has_run_terminal:
            # Flush all remaining chunks of the finished run BEFORE releasing UI controls
            # so stale queued frames can never leak into a later archive/CSV load.
            for tail_chunk in self._event_queue.drain_chunks():
                self.plot_widget.append_chunk_dataframe(tail_chunk.dataframe)

        for evt in batch.terminal_events:
            self._handle_terminal_event(evt.kind, evt.payload)

        if batch.terminal_events or batch.dropped_render_frames > 0:
            self._render_safety_rail()

        if (
            self._close_pending
            and not self._is_worker_alive()
            and not self._recovery_in_flight
        ):
            self._allow_close = True
            self._timer.stop()
            self.close()

    def _bind_faults_from_run_outcome(self, th_sd: Any) -> None:
        if self._safety.snapshot().smu_fault_active and self._active_run_resource:
            self._bound_fault_resource = self._active_run_resource
            self._bound_fault_family = self._active_run_family or InstrumentFamily.E5270B
        if th_sd is not None and not getattr(th_sd, "confirmed", True):
            self._safety.set_thermal_fault(
                "; ".join(getattr(th_sd, "errors", ()) or ()) or str(th_sd.action_taken)
            )
            self._bound_fault_thermal_resource = self._active_run_thermal_resource
            self._bound_fault_thermal_channels = self._active_run_thermal_channels
            self._bound_fault_thermal_loop = self._active_run_thermal_loop
            self._bound_fault_thermal_abort_policy = (
                str(getattr(th_sd, "policy", "") or "")
                or self._active_run_thermal_abort_policy
            )
            self._bound_fault_thermal_standby_k = self._active_run_thermal_standby_k
            self._bound_fault_thermal_tolerance_k = self._active_run_thermal_tolerance_k

    def _handle_terminal_event(self, kind: str, payload: Any) -> None:
        if kind == "run_completed":
            self._run_settled = True
            self._event_queue.discard_pending_chunks()
            self._last_run_dir = payload.run_dir
            self._safety.apply_shutdown_report(payload.shutdown_report)
            self._bind_faults_from_run_outcome(
                getattr(payload, "thermal_shutdown_report", None)
            )
            self._mark_thermal_strip_stale()
            self.progress_bar.setValue(100)
            self.progress_label.setText(f"{payload.final_state}")
            self._append_log(f"Completed: {payload.run_dir}")
        elif kind == "run_aborted":
            self._run_settled = True
            self._event_queue.discard_pending_chunks()
            sd = getattr(payload, "shutdown_report", None)
            if isinstance(sd, ShutdownReport):
                self._safety.apply_shutdown_report(sd)
            else:
                self._safety.mark_unconfirmed_fault(str(payload))
            self._bind_faults_from_run_outcome(
                getattr(payload, "thermal_shutdown_report", None)
            )
            self._mark_thermal_strip_stale()
            self.progress_label.setText("Aborted")
            self._append_log(f"Aborted: {payload}")
        elif kind == "run_error":
            self._run_settled = True
            self._event_queue.discard_pending_chunks()
            sd = getattr(payload, "shutdown_report", None)
            if isinstance(sd, ShutdownReport):
                self._safety.apply_shutdown_report(sd)
            elif getattr(payload, "outputs_may_be_energized", False):
                self._safety.mark_unconfirmed_fault(str(payload))
            else:
                res = self._active_run_resource or self.plan_editor.resource()
                self._safety.mark_run_finished_without_energize()
                self._safety.sync_from_latch(SafetyLatch(res))
            self._bind_faults_from_run_outcome(
                getattr(payload, "thermal_shutdown_report", None)
            )
            self._mark_thermal_strip_stale()
            self.progress_label.setText("Error")
            self._append_log(f"Run error: {payload}")
        elif kind == "probe_ok":
            inv_dict = payload.get("inventory")
            probed_res = str(
                payload.get("resource")
                or (inv_dict.get("resource") if isinstance(inv_dict, dict) else "")
                or ""
            ).strip()
            idn_txt = ""
            if isinstance(inv_dict, dict):
                inv_obj = MainframeInventory.from_dict(inv_dict)
                idn_txt = str(inv_dict.get("idn", ""))
                if probed_res:
                    canon_probed = canonicalize_resource_name(probed_res)
                    self._discovered_inventories[canon_probed] = inv_obj
            cur_canon = canonicalize_resource_name(self.plan_editor.resource())
            self._append_log(
                f"Probe OK ({probed_res or 'unknown'}): {payload.get('idn', idn_txt)}"
            )
            if probed_res and canonicalize_resource_name(probed_res) == cur_canon:
                self._sync_latch_and_validate()
        elif kind == "probe_error":
            if isinstance(payload, dict):
                self._append_log(
                    f"Probe failed ({payload.get('resource', '')}): {payload.get('error', '')}"
                )
            else:
                self._append_log(f"Probe failed: {payload}")
        elif kind == "probe_thermal_ok":
            res_lbl = payload.get("resource", "") if isinstance(payload, dict) else ""
            idn_lbl = payload.get("idn", "") if isinstance(payload, dict) else ""
            self._append_log(f"Thermal probe OK ({res_lbl}): {idn_lbl}")
        elif kind == "probe_thermal_error":
            if isinstance(payload, dict):
                self._append_log(
                    f"Thermal probe failed ({payload.get('resource', '')}): "
                    f"{payload.get('error', '')}"
                )
            else:
                self._append_log(f"Thermal probe failed: {payload}")
        elif kind == "safe_shutdown_ok":
            self._recovery_in_flight = False
            rec_res = str(payload.get("resource") or self._bound_fault_resource or "")
            confirmed = bool(payload.get("confirmed_safe", False))
            if confirmed and rec_res:
                if (
                    self._bound_fault_resource is None
                    or canonicalize_resource_name(rec_res)
                    == canonicalize_resource_name(self._bound_fault_resource)
                ):
                    self._safety.sync_from_latch(SafetyLatch(rec_res))
                    if not self._safety.snapshot().smu_fault_active:
                        self._bound_fault_resource = None
                        self._bound_fault_family = None
            # Intentionally never clear thermal_fault_active on SMU-only recovery.
            self._sync_latch_and_validate()
            self._append_log(
                f"SMU recovery ({rec_res or 'unknown'}): confirmed_safe={confirmed}"
            )
        elif kind == "safe_shutdown_error":
            self._recovery_in_flight = False
            err_txt = (
                payload.get("error", str(payload)) if isinstance(payload, dict) else str(payload)
            )
            self._safety.mark_unconfirmed_fault(f"Safe shutdown failed: {err_txt}")
            self._append_log(f"Safe shutdown error: {err_txt}")
        elif kind == "thermal_recovery_ok":
            self._recovery_in_flight = False
            confirmed = bool(payload.get("confirmed", False))
            if confirmed:
                self._safety.clear_thermal_fault()
                self._bound_fault_thermal_resource = None
                self._append_log(
                    f"Thermal recovery confirmed ({payload.get('resource', '')}, "
                    f"mode={payload.get('mode', '')})."
                )
            else:
                probs = "; ".join(payload.get("problems", ()) or ())
                self._safety.set_thermal_fault(probs or "Model 335 verification failed")
                self._append_log(f"Thermal recovery rejected: {probs}")
        elif kind == "thermal_recovery_error":
            self._recovery_in_flight = False
            err_txt = (
                payload.get("error", str(payload)) if isinstance(payload, dict) else str(payload)
            )
            self._safety.set_thermal_fault(f"Thermal recovery failed: {err_txt}")
            self._append_log(f"Thermal recovery error: {err_txt}")
        self._render_safety_rail()

    def closeEvent(self, event: Any) -> None:
        if self._allow_close or (not self._is_worker_alive() and not self._recovery_in_flight):
            self._timer.stop()
            super().closeEvent(event)
            return
        # Defer window close until active worker/teardown completes on its own deadline.
        event.ignore()
        if not self._close_pending:
            self._close_pending = True
            if self._worker is not None and self._worker.is_alive():
                self._worker.cancel_token.request_active_abort("Window closed")
                self._safety.mark_stopping(active_abort=True)
            self._append_log("Close deferred until active shutdown completes.")
            self._render_safety_rail()
