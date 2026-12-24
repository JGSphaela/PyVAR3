"""Plan editor widget producing immutable ExperimentPlan objects identical to CLI JSON plans."""

from __future__ import annotations

import copy
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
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
from pyvar3.experiment.presets import AcquisitionPreset
from pyvar3.gui.icons import make_icon
from pyvar3.instruments.capabilities import ADCType, InstrumentFamily, SweepMode

_DEFAULT_PLAN_JSON_FALLBACK_ROLES = ("Gate", "Drain", "Source", "Bulk")


def _parse_float_list(text: str, field_name: str) -> tuple[float, ...]:
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{field_name} cannot be empty")
    out: list[float] = []
    for p in parts:
        out.append(float(p))
    return tuple(out)


def _parse_int_list(text: str) -> frozenset[int]:
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    return frozenset(int(p) for p in parts)


def _parse_str_list(text: str) -> tuple[str, ...]:
    return tuple(p.strip() for p in text.replace(";", ",").split(",") if p.strip())


def _safe_float_spin(
    val: float = 0.0,
    *,
    minimum: float = -200.0,
    maximum: float = 200.0,
    decimals: int = 4,
    step: float = 0.1,
) -> QDoubleSpinBox:
    sp = QDoubleSpinBox()
    sp.setRange(minimum, maximum)
    sp.setDecimals(decimals)
    sp.setSingleStep(step)
    sp.setValue(val)
    return sp


def _coerce_enum(enum_cls: type[Any], value: Any) -> Any:
    if value is None or isinstance(value, enum_cls):
        return value
    return enum_cls(value)


def _parse_float_field(edit: QLineEdit, field_name: str) -> float:
    txt = edit.text().strip()
    if not txt:
        raise ValueError(f"{field_name} cannot be empty")
    return float(txt)


def _parse_opt_float_field(edit: QLineEdit) -> float | None:
    txt = edit.text().strip()
    return float(txt) if txt else None


def _parse_int_field(edit: QLineEdit, field_name: str) -> int:
    txt = edit.text().strip()
    if not txt:
        raise ValueError(f"{field_name} cannot be empty")
    return int(txt)


def _fmt_float(val: float) -> str:
    return f"{float(val):.12g}"


def _make_adc_combo(value: ADCType | None = None) -> QComboBox:
    cb = QComboBox()
    cb.addItem("Default", None)
    cb.addItem("HSADC", ADCType.HSADC.value)
    cb.addItem("HRADC", ADCType.HRADC.value)
    target = value.value if isinstance(value, ADCType) else value
    for i in range(cb.count()):
        if cb.itemData(i) == target:
            cb.setCurrentIndex(i)
            break
    return cb


class PlanEditorWidget(QWidget):
    """Tabbed ExperimentPlan inspector synced with CLI PlanCompiler."""

    plan_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._metadata: dict[str, Any] = {}
        self._raw_protection_extra: dict[str, Any] = {}
        self._loading = False
        self._loaded_thermal_stab: ThermalStabilizationPolicy = ThermalStabilizationPolicy()
        self._loaded_thermal_cfg: ThermalPlanConfig | None = None
        self._loaded_acq: AcquisitionSettings = AcquisitionSettings()
        self._loaded_inner_pcomp: float | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_session_tab(), "Session")
        self.tabs.addTab(self._build_terminals_tab(), "Terminals")
        self.tabs.addTab(self._build_sweep_tab(), "Sweep")
        self.tabs.addTab(self._build_thermal_tab(), "Thermal")
        self.tabs.addTab(self._build_safety_tab(), "Limits")
        root.addWidget(self.tabs, 1)

        # Load conservative default NMOS E5270B plan.
        self.load_plan(self._default_plan())

    def _default_plan(self) -> ExperimentPlan:
        return ExperimentPlan(
            name="e5270b_nmos_idvg",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping("Gate", 4, measure_current=True, current_range_code=0),
                TerminalMapping("Drain", 1, measure_current=True, current_range_code=-18),
                TerminalMapping("Source", 2, measure_current=False),
                TerminalMapping("Bulk", 3, measure_current=False),
            ),
            inner_sweep=InnerSweepAxis(
                role="Gate",
                start_v=0.0,
                stop_v=1.8,
                steps=37,
                mode=SweepMode.LINEAR_SINGLE,
                source_range_code=11,
                current_compliance_a=1e-2,
            ),
            outer_axes=(
                OuterVoltageAxis(
                    role="Drain",
                    values_v=(0.05, 0.5, 1.0),
                    source_range_code=11,
                    current_compliance_a=1e-2,
                ),
            ),
            constant_biases=(
                ConstantBias("Source", 0.0, source_range_code=11, current_compliance_a=1e-2),
                ConstantBias("Bulk", 0.0, source_range_code=11, current_compliance_a=1e-2),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={
                    "Gate": 2.0,
                    "Drain": 2.0,
                    "Source": 0.5,
                    "Bulk": 0.5,
                },
                max_abs_current_by_role={
                    "Gate": 1e-2,
                    "Drain": 1e-2,
                    "Source": 1e-2,
                    "Bulk": 1e-2,
                },
                max_differential_voltage={"Gate-Drain": 2.2, "Gate-Source": 2.2},
                require_explicit_compliance=True,
                allow_high_voltage_above_42v=False,
            ),
            acquisition=AcquisitionSettings(preset=AcquisitionPreset.BALANCED),
        )

    def _wrap_scroll(self, inner: QWidget) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(inner)
        return sa

    def _build_session_tab(self) -> QScrollArea:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)

        self.plan_name_edit = QLineEdit("e5270b_nmos_idvg")
        self.plan_name_edit.textChanged.connect(self._emit_changed)

        self.family_combo = QComboBox()
        self.family_combo.addItem("E5270B", InstrumentFamily.E5270B.value)
        self.family_combo.addItem("B1500", InstrumentFamily.B1500.value)
        self.family_combo.currentIndexChanged.connect(self._emit_changed)

        self.resource_combo = QComboBox()
        self.resource_combo.setEditable(True)
        self.resource_combo.addItems(
            [
                "sim://e5270b",
                "sim://e5270b-pmos",
                "sim://e5270b-resistor",
                "sim://b1500",
            ]
        )
        self.resource_combo.currentTextChanged.connect(self._emit_changed)

        self.thermal_resource_combo = QComboBox()
        self.thermal_resource_combo.setEditable(True)
        self.thermal_resource_combo.addItems(["", "sim://model335-fast", "sim://model335"])
        self.thermal_resource_combo.setCurrentText("")
        self.thermal_resource_combo.currentTextChanged.connect(self._emit_changed)

        self.out_dir_edit = QLineEdit("runs")
        self.out_dir_edit.textChanged.connect(self._emit_changed)

        self.asu_slots_edit = QLineEdit("")
        self.asu_slots_edit.setPlaceholderText("e.g. 1, 2")
        self.asu_slots_edit.textChanged.connect(self._emit_changed)

        self.allow_unvalidated_serial_cb = QCheckBox("Allow unvalidated ASRL serial")
        self.allow_mixed_cb = QCheckBox("Allow mixed sim/live")

        self.preset_combo = QComboBox()
        self.preset_combo.addItem("Balanced (1 PLC, AZ off)", AcquisitionPreset.BALANCED.value)
        self.preset_combo.addItem("Fast (HSADC N=1, AZ off)", AcquisitionPreset.FAST.value)
        self.preset_combo.addItem("Precision (HRADC N=6, AZ on)", AcquisitionPreset.PRECISION.value)
        self.preset_combo.addItem("Custom", None)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)

        self.az_cb = QCheckBox("Auto-Zero")
        self.az_cb.toggled.connect(self._emit_changed)
        self.hold_edit = QLineEdit("0")
        self.hold_edit.textChanged.connect(self._emit_changed)
        self.delay_edit = QLineEdit("0")
        self.delay_edit.textChanged.connect(self._emit_changed)

        form.addRow("Plan name", self.plan_name_edit)
        form.addRow("Instrument", self.family_combo)
        form.addRow("SMU resource", self.resource_combo)
        form.addRow("Thermal resource", self.thermal_resource_combo)
        form.addRow("Output dir", self.out_dir_edit)
        form.addRow("ASU slots", self.asu_slots_edit)
        form.addRow("", self.allow_unvalidated_serial_cb)
        form.addRow("", self.allow_mixed_cb)

        sec = QLabel("Acquisition")
        sec.setObjectName("sectionTitle")
        form.addRow(sec)
        form.addRow("Preset", self.preset_combo)
        form.addRow("", self.az_cb)
        form.addRow("Hold (s)", self.hold_edit)
        form.addRow("Delay (s)", self.delay_edit)
        return self._wrap_scroll(w)

    def _build_terminals_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.term_table = QTableWidget(0, 8)
        self.term_table.setHorizontalHeaderLabels(
            ["Role", "Slot", "Meas I", "Meas V", "I range", "V range", "ADC", "Filter"]
        )
        hdr = self.term_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3, 4, 5, 6, 7):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.term_table.verticalHeader().setVisible(False)
        self.term_table.itemChanged.connect(lambda _it: self._emit_changed())
        layout.addWidget(self.term_table, 1)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add terminal")
        add_btn.setIcon(make_icon("plus"))
        add_btn.clicked.connect(lambda: self._add_terminal_row(
            TerminalMapping(f"Aux{self.term_table.rowCount() + 1}", self.term_table.rowCount() + 1)
        ))
        rm_btn = QPushButton("Remove selected")
        rm_btn.setIcon(make_icon("trash"))
        rm_btn.clicked.connect(self._remove_selected_terminal)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(rm_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)
        return w

    def _build_sweep_tab(self) -> QScrollArea:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        sec_in = QLabel("Inner sweep (WV / XE)")
        sec_in.setObjectName("sectionTitle")
        layout.addWidget(sec_in)

        form = QFormLayout()
        form.setSpacing(6)
        self.inner_role_edit = QLineEdit("Gate")
        self.inner_start_edit = QLineEdit("0")
        self.inner_stop_edit = QLineEdit("1.8")
        self.inner_steps_spin = QSpinBox()
        self.inner_steps_spin.setRange(2, 10001)
        self.inner_steps_spin.setValue(37)
        self.inner_mode_combo = QComboBox()
        self.inner_mode_combo.addItem("Linear single", SweepMode.LINEAR_SINGLE.value)
        self.inner_mode_combo.addItem("Log single", SweepMode.LOG_SINGLE.value)
        self.inner_mode_combo.addItem("Linear double (fwd/rev)", SweepMode.LINEAR_DOUBLE.value)
        self.inner_mode_combo.addItem("Log double (fwd/rev)", SweepMode.LOG_DOUBLE.value)
        self.inner_src_range_edit = QLineEdit("11")
        self.inner_icomp_edit = QLineEdit("0.01")
        self.inner_icomp_edit.setPlaceholderText("None (omitted)")
        for sig in (
            self.inner_role_edit.textChanged,
            self.inner_start_edit.textChanged,
            self.inner_stop_edit.textChanged,
            self.inner_steps_spin.valueChanged,
            self.inner_mode_combo.currentIndexChanged,
            self.inner_src_range_edit.textChanged,
            self.inner_icomp_edit.textChanged,
        ):
            sig.connect(self._emit_changed)
        form.addRow("Role", self.inner_role_edit)
        form.addRow("Start (V)", self.inner_start_edit)
        form.addRow("Stop (V)", self.inner_stop_edit)
        form.addRow("Steps", self.inner_steps_spin)
        form.addRow("Mode", self.inner_mode_combo)
        form.addRow("Source range", self.inner_src_range_edit)
        form.addRow("Icomp (A)", self.inner_icomp_edit)
        layout.addLayout(form)

        sec_out = QLabel("Outer voltage axes")
        sec_out.setObjectName("sectionTitle")
        layout.addWidget(sec_out)
        self.outer_table = QTableWidget(0, 4)
        self.outer_table.setHorizontalHeaderLabels(["Role", "Values (V)", "Src range", "Icomp (A)"])
        self.outer_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.outer_table.verticalHeader().setVisible(False)
        self.outer_table.setMinimumHeight(92)
        self.outer_table.itemChanged.connect(lambda _it: self._emit_changed())
        layout.addWidget(self.outer_table)

        out_btns = QHBoxLayout()
        add_out = QPushButton("Add axis")
        add_out.setIcon(make_icon("plus"))
        add_out.clicked.connect(
            lambda: self._add_outer_row("Drain", "0.05, 1.0", 11, 1e-2)
        )
        rm_out = QPushButton("Remove")
        rm_out.clicked.connect(self._remove_selected_outer)
        out_btns.addWidget(add_out)
        out_btns.addWidget(rm_out)
        out_btns.addStretch()
        layout.addLayout(out_btns)

        sec_const = QLabel("Constant biases")
        sec_const.setObjectName("sectionTitle")
        layout.addWidget(sec_const)
        self.const_table = QTableWidget(0, 4)
        self.const_table.setHorizontalHeaderLabels(["Role", "Bias (V)", "Src range", "Icomp (A)"])
        self.const_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.const_table.verticalHeader().setVisible(False)
        self.const_table.setMinimumHeight(92)
        self.const_table.itemChanged.connect(lambda _it: self._emit_changed())
        layout.addWidget(self.const_table)

        c_btns = QHBoxLayout()
        add_c = QPushButton("Add bias")
        add_c.setIcon(make_icon("plus"))
        add_c.clicked.connect(lambda: self._add_const_row("Bulk", 0.0, 11, 1e-2))
        rm_c = QPushButton("Remove")
        rm_c.clicked.connect(self._remove_selected_const)
        c_btns.addWidget(add_c)
        c_btns.addWidget(rm_c)
        c_btns.addStretch()
        layout.addLayout(c_btns)
        layout.addStretch()
        return self._wrap_scroll(w)

    def _build_thermal_tab(self) -> QScrollArea:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)

        self.thermal_enabled_cb = QCheckBox("Enable Model 335 thermal config")
        self.thermal_enabled_cb.toggled.connect(self._on_thermal_toggle)

        self.thermal_mode_combo = QComboBox()
        self.thermal_mode_combo.addItem("controlled_sweep", "controlled_sweep")
        self.thermal_mode_combo.addItem("monitor_only", "monitor_only")
        self.thermal_loop_spin = QSpinBox()
        self.thermal_loop_spin.setRange(1, 2)
        self.thermal_loop_spin.setValue(1)
        self.thermal_ctrl_ch_edit = QLineEdit("A")
        self.thermal_mon_ch_edit = QLineEdit("A, B")
        self.thermal_setpoints_edit = QLineEdit("300.0")
        self.thermal_min_k_edit = QLineEdit("4")
        self.thermal_max_k_edit = QLineEdit("320")
        self.thermal_ramp_edit = QLineEdit("10")
        self.thermal_ramp_edit.setPlaceholderText("None (unchanged)")
        self.thermal_heater_range_spin = QSpinBox()
        self.thermal_heater_range_spin.setRange(-1, 3)
        self.thermal_heater_range_spin.setSpecialValueText("Unchanged")
        self.thermal_heater_range_spin.setValue(2)
        self.thermal_poll_edit = QLineEdit("0.25")
        self.thermal_tol_edit = QLineEdit("0.2")
        self.thermal_dwell_edit = QLineEdit("1")
        self.thermal_abort_policy_combo = QComboBox()
        self.thermal_abort_policy_combo.addItem("hold_current", "hold_current")
        self.thermal_abort_policy_combo.addItem(
            "restore_safe_setpoint", "restore_safe_setpoint"
        )
        self.thermal_abort_policy_combo.addItem("disable_heater", "disable_heater")

        for widget in (
            self.thermal_mode_combo,
            self.thermal_loop_spin,
            self.thermal_ctrl_ch_edit,
            self.thermal_mon_ch_edit,
            self.thermal_setpoints_edit,
            self.thermal_min_k_edit,
            self.thermal_max_k_edit,
            self.thermal_ramp_edit,
            self.thermal_heater_range_spin,
            self.thermal_poll_edit,
            self.thermal_tol_edit,
            self.thermal_dwell_edit,
            self.thermal_abort_policy_combo,
        ):
            if hasattr(widget, "textChanged"):
                widget.textChanged.connect(self._emit_changed)
            elif hasattr(widget, "valueChanged"):
                widget.valueChanged.connect(self._emit_changed)
            elif hasattr(widget, "currentIndexChanged"):
                widget.currentIndexChanged.connect(self._emit_changed)

        form.addRow("", self.thermal_enabled_cb)
        form.addRow("Mode", self.thermal_mode_combo)
        form.addRow("Control loop", self.thermal_loop_spin)
        form.addRow("Control channel", self.thermal_ctrl_ch_edit)
        form.addRow("Monitor channels", self.thermal_mon_ch_edit)
        form.addRow("Setpoints (K)", self.thermal_setpoints_edit)
        form.addRow("Min limit (K)", self.thermal_min_k_edit)
        form.addRow("Max limit (K)", self.thermal_max_k_edit)
        form.addRow("Ramp (K/min)", self.thermal_ramp_edit)
        form.addRow("Heater range", self.thermal_heater_range_spin)
        form.addRow("Poll interval (s)", self.thermal_poll_edit)
        form.addRow("Tolerance (K)", self.thermal_tol_edit)
        form.addRow("Dwell (s)", self.thermal_dwell_edit)
        form.addRow("Abort policy", self.thermal_abort_policy_combo)
        self._set_thermal_widgets_enabled(False)
        return self._wrap_scroll(w)

    def _build_safety_tab(self) -> QScrollArea:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.req_explicit_comp_cb = QCheckBox("Require explicit compliance")
        self.req_explicit_comp_cb.setChecked(True)
        self.allow_hv_cb = QCheckBox("Allow high voltage (>42 V interlock)")
        self.req_explicit_comp_cb.toggled.connect(self._emit_changed)
        self.allow_hv_cb.toggled.connect(self._emit_changed)
        layout.addWidget(self.req_explicit_comp_cb)
        layout.addWidget(self.allow_hv_cb)

        sec_v = QLabel("Max |V| and |I| limits by role")
        sec_v.setObjectName("sectionTitle")
        layout.addWidget(sec_v)
        self.limits_table = QTableWidget(0, 3)
        self.limits_table.setHorizontalHeaderLabels(["Role", "Max |V| (V)", "Max |I| (A)"])
        self.limits_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.limits_table.verticalHeader().setVisible(False)
        self.limits_table.setMinimumHeight(110)
        self.limits_table.itemChanged.connect(lambda _it: self._emit_changed())
        layout.addWidget(self.limits_table)

        sec_d = QLabel("Max differential voltage pairs")
        sec_d.setObjectName("sectionTitle")
        layout.addWidget(sec_d)
        self.diff_table = QTableWidget(0, 2)
        self.diff_table.setHorizontalHeaderLabels(["Pair (e.g. Gate-Drain)", "Max |ΔV| (V)"])
        self.diff_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.diff_table.verticalHeader().setVisible(False)
        self.diff_table.setMinimumHeight(92)
        self.diff_table.itemChanged.connect(lambda _it: self._emit_changed())
        layout.addWidget(self.diff_table)
        layout.addStretch()
        return self._wrap_scroll(w)

    def _set_thermal_widgets_enabled(self, enabled: bool) -> None:
        for w in (
            self.thermal_mode_combo,
            self.thermal_loop_spin,
            self.thermal_ctrl_ch_edit,
            self.thermal_mon_ch_edit,
            self.thermal_setpoints_edit,
            self.thermal_min_k_edit,
            self.thermal_max_k_edit,
            self.thermal_ramp_edit,
            self.thermal_heater_range_spin,
            self.thermal_poll_edit,
            self.thermal_tol_edit,
            self.thermal_dwell_edit,
            self.thermal_abort_policy_combo,
        ):
            w.setEnabled(enabled)

    def _on_thermal_toggle(self, checked: bool) -> None:
        self._set_thermal_widgets_enabled(checked)
        self._emit_changed()

    def _on_preset_changed(self) -> None:
        if self._loading:
            return
        preset = _coerce_enum(AcquisitionPreset, self.preset_combo.currentData())
        if preset is not None:
            tmp = AcquisitionSettings(preset=preset)
            self._loaded_acq = AcquisitionSettings(
                preset=preset,
                auto_zero=tmp.auto_zero,
                hold_s=_parse_float_field(self.hold_edit, "acquisition.hold_s"),
                delay_s=_parse_float_field(self.delay_edit, "acquisition.delay_s"),
                step_delay_s=self._loaded_acq.step_delay_s,
                wait_source_coeff=self._loaded_acq.wait_source_coeff,
                wait_source_offset_s=self._loaded_acq.wait_source_offset_s,
                wait_meas_coeff=self._loaded_acq.wait_meas_coeff,
                wait_meas_offset_s=self._loaded_acq.wait_meas_offset_s,
                auto_abort_on_compliance=self._loaded_acq.auto_abort_on_compliance,
                post_sweep_state=self._loaded_acq.post_sweep_state,
                timestamps_enabled=self._loaded_acq.timestamps_enabled,
                output_format=self._loaded_acq.output_format,
            )
            self._loading = True
            self.az_cb.setChecked(bool(tmp.auto_zero))
            self._loading = False
        self._emit_changed()

    def _emit_changed(self) -> None:
        if not self._loading:
            self.plan_changed.emit()

    def _add_terminal_row(self, t: TerminalMapping) -> None:
        row = self.term_table.rowCount()
        self.term_table.insertRow(row)
        self.term_table.setItem(row, 0, QTableWidgetItem(t.role))
        self.term_table.setItem(row, 1, QTableWidgetItem(str(t.slot)))

        cb_i = QCheckBox()
        cb_i.setChecked(t.measure_current)
        cb_i.toggled.connect(self._emit_changed)
        self.term_table.setCellWidget(row, 2, cb_i)

        cb_v = QCheckBox()
        cb_v.setChecked(t.measure_voltage)
        cb_v.toggled.connect(self._emit_changed)
        self.term_table.setCellWidget(row, 3, cb_v)

        self.term_table.setItem(row, 4, QTableWidgetItem(str(t.current_range_code)))
        self.term_table.setItem(row, 5, QTableWidgetItem(str(t.voltage_range_code)))
        adc_cb = _make_adc_combo(t.adc_type)
        adc_cb.currentIndexChanged.connect(self._emit_changed)
        self.term_table.setCellWidget(row, 6, adc_cb)

        cb_f = QCheckBox()
        cb_f.setChecked(t.filter_enabled)
        cb_f.toggled.connect(self._emit_changed)
        self.term_table.setCellWidget(row, 7, cb_f)
        self._emit_changed()

    def _remove_selected_terminal(self) -> None:
        row = self.term_table.currentRow()
        if row >= 0:
            self.term_table.removeRow(row)
            self._emit_changed()

    def _add_outer_row(
        self, role: str, values_txt: str, src_range: int, icomp: float | None
    ) -> None:
        row = self.outer_table.rowCount()
        self.outer_table.insertRow(row)
        self.outer_table.setItem(row, 0, QTableWidgetItem(role))
        self.outer_table.setItem(row, 1, QTableWidgetItem(values_txt))
        self.outer_table.setItem(row, 2, QTableWidgetItem(str(src_range)))
        self.outer_table.setItem(
            row, 3, QTableWidgetItem("" if icomp is None else f"{icomp:.12g}")
        )
        self._emit_changed()

    def _remove_selected_outer(self) -> None:
        row = self.outer_table.currentRow()
        if row >= 0:
            self.outer_table.removeRow(row)
            self._emit_changed()

    def _add_const_row(
        self, role: str, voltage_v: float, src_range: int, icomp: float | None
    ) -> None:
        row = self.const_table.rowCount()
        self.const_table.insertRow(row)
        self.const_table.setItem(row, 0, QTableWidgetItem(role))
        self.const_table.setItem(row, 1, QTableWidgetItem(f"{voltage_v:.12g}"))
        self.const_table.setItem(row, 2, QTableWidgetItem(str(src_range)))
        self.const_table.setItem(
            row, 3, QTableWidgetItem("" if icomp is None else f"{icomp:.12g}")
        )
        self._emit_changed()

    def _remove_selected_const(self) -> None:
        row = self.const_table.currentRow()
        if row >= 0:
            self.const_table.removeRow(row)
            self._emit_changed()

    def resource(self) -> str:
        return self.resource_combo.currentText().strip()

    def thermal_resource(self) -> str | None:
        txt = self.thermal_resource_combo.currentText().strip()
        return txt or None

    def out_dir(self) -> str:
        return self.out_dir_edit.text().strip() or "runs"

    def asu_slots(self) -> frozenset[int]:
        return _parse_int_list(self.asu_slots_edit.text())

    def allow_unvalidated_serial(self) -> bool:
        return self.allow_unvalidated_serial_cb.isChecked()

    def allow_mixed_sim_live(self) -> bool:
        return self.allow_mixed_cb.isChecked()

    def load_plan(self, plan: ExperimentPlan) -> None:
        """Populate every widget faithfully from an immutable ExperimentPlan."""
        self._loading = True
        try:
            self._metadata = copy.deepcopy(plan.metadata)
            self._loaded_acq = plan.acquisition
            self._loaded_inner_pcomp = plan.inner_sweep.power_compliance_w
            self._loaded_thermal_cfg = plan.thermal
            self.plan_name_edit.setText(plan.name)
            for i in range(self.family_combo.count()):
                if self.family_combo.itemData(i) == plan.instrument_family.value:
                    self.family_combo.setCurrentIndex(i)
                    break

            self.term_table.setRowCount(0)
            for t in plan.terminals:
                self._add_terminal_row(t)

            self.inner_role_edit.setText(plan.inner_sweep.role)
            self.inner_start_edit.setText(_fmt_float(plan.inner_sweep.start_v))
            self.inner_stop_edit.setText(_fmt_float(plan.inner_sweep.stop_v))
            self.inner_steps_spin.setValue(int(plan.inner_sweep.steps))
            for i in range(self.inner_mode_combo.count()):
                if self.inner_mode_combo.itemData(i) == plan.inner_sweep.mode.value:
                    self.inner_mode_combo.setCurrentIndex(i)
                    break
            self.inner_src_range_edit.setText(str(int(plan.inner_sweep.source_range_code)))
            self.inner_icomp_edit.setText(
                ""
                if plan.inner_sweep.current_compliance_a is None
                else f"{plan.inner_sweep.current_compliance_a:.12g}"
            )

            self.outer_table.setRowCount(0)
            for ax in plan.outer_axes:
                vals = ax.resolved_values()
                self._add_outer_row(
                    ax.role,
                    ", ".join(f"{v:.12g}" for v in vals),
                    ax.source_range_code,
                    ax.current_compliance_a,
                )

            self.const_table.setRowCount(0)
            for cb in plan.constant_biases:
                self._add_const_row(
                    cb.role,
                    cb.voltage_v,
                    cb.source_range_code,
                    cb.current_compliance_a,
                )

            preset = plan.acquisition.preset
            preset_val = preset.value if isinstance(preset, AcquisitionPreset) else preset
            matched_preset = False
            for i in range(self.preset_combo.count()):
                if self.preset_combo.itemData(i) == preset_val:
                    self.preset_combo.setCurrentIndex(i)
                    matched_preset = True
                    break
            if not matched_preset:
                self.preset_combo.setCurrentIndex(self.preset_combo.count() - 1)
            self.az_cb.setChecked(bool(plan.acquisition.auto_zero))
            self.hold_edit.setText(_fmt_float(plan.acquisition.hold_s))
            self.delay_edit.setText(_fmt_float(plan.acquisition.delay_s))

            self.req_explicit_comp_cb.setChecked(plan.protection.require_explicit_compliance)
            self.allow_hv_cb.setChecked(plan.protection.allow_high_voltage_above_42v)

            roles = list(
                dict.fromkeys(
                    (
                        *plan.protection.max_abs_voltage_by_role.keys(),
                        *plan.protection.max_abs_current_by_role.keys(),
                    )
                )
            )
            self.limits_table.setRowCount(0)
            for r in roles:
                row = self.limits_table.rowCount()
                self.limits_table.insertRow(row)
                self.limits_table.setItem(row, 0, QTableWidgetItem(r))
                mv = plan.protection.max_abs_voltage_by_role.get(r)
                mi = plan.protection.max_abs_current_by_role.get(r)
                self.limits_table.setItem(
                    row, 1, QTableWidgetItem("" if mv is None else _fmt_float(mv))
                )
                self.limits_table.setItem(
                    row, 2, QTableWidgetItem("" if mi is None else _fmt_float(mi))
                )

            self.diff_table.setRowCount(0)
            for pair, dv in plan.protection.max_differential_voltage.items():
                row = self.diff_table.rowCount()
                self.diff_table.insertRow(row)
                self.diff_table.setItem(row, 0, QTableWidgetItem(pair))
                self.diff_table.setItem(row, 1, QTableWidgetItem(_fmt_float(dv)))

            if plan.thermal is not None:
                th = plan.thermal
                self._loaded_thermal_stab = th.stabilization
                self.thermal_enabled_cb.setChecked(True)
                self._set_thermal_widgets_enabled(True)
                for i in range(self.thermal_mode_combo.count()):
                    if self.thermal_mode_combo.itemData(i) == th.mode:
                        self.thermal_mode_combo.setCurrentIndex(i)
                        break
                self.thermal_loop_spin.setValue(int(th.control_loop))
                self.thermal_ctrl_ch_edit.setText(th.control_channel)
                self.thermal_mon_ch_edit.setText(", ".join(th.monitor_channels))
                self.thermal_setpoints_edit.setText(
                    ", ".join(_fmt_float(t) for t in th.setpoints_k)
                )
                self.thermal_min_k_edit.setText(_fmt_float(th.min_temp_k))
                self.thermal_max_k_edit.setText(_fmt_float(th.max_temp_k))
                self.thermal_ramp_edit.setText(
                    ""
                    if th.ramp_rate_k_per_min is None
                    else _fmt_float(th.ramp_rate_k_per_min)
                )
                self.thermal_heater_range_spin.setValue(
                    -1 if th.heater_range is None else int(th.heater_range)
                )
                self.thermal_poll_edit.setText(_fmt_float(th.poll_interval_s))
                self.thermal_tol_edit.setText(_fmt_float(th.stabilization.tolerance_k))
                self.thermal_dwell_edit.setText(_fmt_float(th.stabilization.dwell_s))
                for i in range(self.thermal_abort_policy_combo.count()):
                    if self.thermal_abort_policy_combo.itemData(i) == th.abort_thermal_policy:
                        self.thermal_abort_policy_combo.setCurrentIndex(i)
                        break
            else:
                self._loaded_thermal_stab = ThermalStabilizationPolicy()
                self.thermal_enabled_cb.setChecked(False)
                self._set_thermal_widgets_enabled(False)
        finally:
            self._loading = False
        self._emit_changed()

    def build_plan(self) -> ExperimentPlan:
        """Build an immutable ExperimentPlan identical to JSON CLI loading."""
        terminals: list[TerminalMapping] = []
        for row in range(self.term_table.rowCount()):
            role_item = self.term_table.item(row, 0)
            slot_item = self.term_table.item(row, 1)
            ir_item = self.term_table.item(row, 4)
            vr_item = self.term_table.item(row, 5)
            role = role_item.text().strip() if role_item else ""
            slot = int(slot_item.text().strip()) if slot_item else 0
            ir = int(ir_item.text().strip()) if ir_item else 0
            vr = int(vr_item.text().strip()) if vr_item else 0
            cb_i = self.term_table.cellWidget(row, 2)
            cb_v = self.term_table.cellWidget(row, 3)
            adc_cb = self.term_table.cellWidget(row, 6)
            cb_f = self.term_table.cellWidget(row, 7)
            terminals.append(
                TerminalMapping(
                    role=role,
                    slot=slot,
                    measure_current=isinstance(cb_i, QCheckBox) and cb_i.isChecked(),
                    measure_voltage=isinstance(cb_v, QCheckBox) and cb_v.isChecked(),
                    current_range_code=ir,
                    voltage_range_code=vr,
                    adc_type=(
                        _coerce_enum(ADCType, adc_cb.currentData())
                        if isinstance(adc_cb, QComboBox)
                        else None
                    ),
                    filter_enabled=isinstance(cb_f, QCheckBox) and cb_f.isChecked(),
                )
            )

        icomp_txt = self.inner_icomp_edit.text().strip()
        icomp_val: float | None = float(icomp_txt) if icomp_txt else None
        inner = InnerSweepAxis(
            role=self.inner_role_edit.text().strip(),
            start_v=_parse_float_field(self.inner_start_edit, "inner_sweep.start_v"),
            stop_v=_parse_float_field(self.inner_stop_edit, "inner_sweep.stop_v"),
            steps=self.inner_steps_spin.value(),
            mode=_coerce_enum(SweepMode, self.inner_mode_combo.currentData()),
            source_range_code=_parse_int_field(
                self.inner_src_range_edit, "inner_sweep.source_range_code"
            ),
            current_compliance_a=icomp_val,
            power_compliance_w=self._loaded_inner_pcomp,
        )

        outer_axes: list[OuterVoltageAxis] = []
        for row in range(self.outer_table.rowCount()):
            r_it = self.outer_table.item(row, 0)
            v_it = self.outer_table.item(row, 1)
            sr_it = self.outer_table.item(row, 2)
            ic_it = self.outer_table.item(row, 3)
            role = r_it.text().strip() if r_it else ""
            vals = _parse_float_list(v_it.text() if v_it else "", f"outer[{row}].values_v")
            sr = int(sr_it.text().strip()) if sr_it else 0
            ic_txt = ic_it.text().strip() if ic_it else ""
            ic = float(ic_txt) if ic_txt else None
            outer_axes.append(
                OuterVoltageAxis(
                    role=role,
                    values_v=vals,
                    source_range_code=sr,
                    current_compliance_a=ic,
                )
            )

        const_biases: list[ConstantBias] = []
        for row in range(self.const_table.rowCount()):
            r_it = self.const_table.item(row, 0)
            v_it = self.const_table.item(row, 1)
            sr_it = self.const_table.item(row, 2)
            ic_it = self.const_table.item(row, 3)
            role = r_it.text().strip() if r_it else ""
            vv = float(v_it.text().strip()) if v_it else 0.0
            sr = int(sr_it.text().strip()) if sr_it else 0
            ic_txt = ic_it.text().strip() if ic_it else ""
            ic = float(ic_txt) if ic_txt else None
            const_biases.append(
                ConstantBias(
                    role=role,
                    voltage_v=vv,
                    source_range_code=sr,
                    current_compliance_a=ic,
                )
            )

        max_v: dict[str, float] = {}
        max_i: dict[str, float] = {}
        for row in range(self.limits_table.rowCount()):
            r_it = self.limits_table.item(row, 0)
            mv_it = self.limits_table.item(row, 1)
            mi_it = self.limits_table.item(row, 2)
            role = r_it.text().strip() if r_it else ""
            if not role:
                continue
            if mv_it and mv_it.text().strip():
                max_v[role] = float(mv_it.text().strip())
            if mi_it and mi_it.text().strip():
                max_i[role] = float(mi_it.text().strip())

        max_diff: dict[str, float] = {}
        for row in range(self.diff_table.rowCount()):
            p_it = self.diff_table.item(row, 0)
            dv_it = self.diff_table.item(row, 1)
            if p_it and p_it.text().strip() and dv_it and dv_it.text().strip():
                max_diff[p_it.text().strip()] = float(dv_it.text().strip())

        protection = ProtectionPolicy(
            max_abs_voltage_by_role=max_v,
            max_abs_current_by_role=max_i,
            max_differential_voltage=max_diff,
            require_explicit_compliance=self.req_explicit_comp_cb.isChecked(),
            allow_high_voltage_above_42v=self.allow_hv_cb.isChecked(),
        )

        preset = _coerce_enum(AcquisitionPreset, self.preset_combo.currentData())
        base_acq = self._loaded_acq
        acquisition = AcquisitionSettings(
            preset=preset,
            adc_mode=base_acq.adc_mode,
            adc_n=base_acq.adc_n,
            hsadc_mode=base_acq.hsadc_mode,
            hsadc_n=base_acq.hsadc_n,
            hradc_mode=base_acq.hradc_mode,
            hradc_n=base_acq.hradc_n,
            auto_zero=self.az_cb.isChecked(),
            hold_s=_parse_float_field(self.hold_edit, "acquisition.hold_s"),
            delay_s=_parse_float_field(self.delay_edit, "acquisition.delay_s"),
            step_delay_s=base_acq.step_delay_s,
            wait_source_coeff=base_acq.wait_source_coeff,
            wait_source_offset_s=base_acq.wait_source_offset_s,
            wait_meas_coeff=base_acq.wait_meas_coeff,
            wait_meas_offset_s=base_acq.wait_meas_offset_s,
            auto_abort_on_compliance=base_acq.auto_abort_on_compliance,
            post_sweep_state=base_acq.post_sweep_state,
            timestamps_enabled=base_acq.timestamps_enabled,
            output_format=base_acq.output_format,
        )

        thermal: ThermalPlanConfig | None = None
        if self.thermal_enabled_cb.isChecked():
            base_s = self._loaded_thermal_stab
            stab = ThermalStabilizationPolicy(
                tolerance_k=_parse_float_field(
                    self.thermal_tol_edit, "thermal.stabilization.tolerance_k"
                ),
                max_slope_k_per_min=base_s.max_slope_k_per_min,
                slope_window_s=base_s.slope_window_s,
                min_slope_samples=base_s.min_slope_samples,
                min_slope_span_s=base_s.min_slope_span_s,
                dwell_s=_parse_float_field(
                    self.thermal_dwell_edit, "thermal.stabilization.dwell_s"
                ),
                timeout_s=base_s.timeout_s,
                max_sample_age_s=base_s.max_sample_age_s,
                require_ramp_complete=base_s.require_ramp_complete,
                max_consecutive_comm_errors=base_s.max_consecutive_comm_errors,
            )
            base_th = self._loaded_thermal_cfg
            ramp = _parse_opt_float_field(self.thermal_ramp_edit)
            hr = self.thermal_heater_range_spin.value()
            th_mode = self.thermal_mode_combo.currentData()
            sp_txt = self.thermal_setpoints_edit.text().strip()
            setpoints_k = (
                ()
                if (th_mode == "monitor_only" and not sp_txt)
                else _parse_float_list(sp_txt, "thermal.setpoints_k")
            )
            thermal = ThermalPlanConfig(
                mode=th_mode,
                control_loop=self.thermal_loop_spin.value(),
                control_channel=self.thermal_ctrl_ch_edit.text().strip(),
                monitor_channels=_parse_str_list(self.thermal_mon_ch_edit.text()),
                sensor_labels=dict(base_th.sensor_labels) if base_th else {},
                setpoints_k=setpoints_k,
                min_temp_k=_parse_float_field(self.thermal_min_k_edit, "thermal.min_temp_k"),
                max_temp_k=_parse_float_field(self.thermal_max_k_edit, "thermal.max_temp_k"),
                ramp_rate_k_per_min=ramp,
                heater_range=None if hr < 0 else hr,
                poll_interval_s=_parse_float_field(
                    self.thermal_poll_edit, "thermal.poll_interval_s"
                ),
                stabilization=stab,
                max_chunk_sample_age_s=base_th.max_chunk_sample_age_s if base_th else 5.0,
                missing_data_policy=base_th.missing_data_policy if base_th else "fail",
                drift_during_sweep_policy=(
                    base_th.drift_during_sweep_policy if base_th else "fail"
                ),
                abort_thermal_policy=self.thermal_abort_policy_combo.currentData(),
                safe_standby_setpoint_k=base_th.safe_standby_setpoint_k if base_th else None,
            )

        return ExperimentPlan(
            name=self.plan_name_edit.text().strip() or "untitled_plan",
            instrument_family=_coerce_enum(InstrumentFamily, self.family_combo.currentData()),
            terminals=tuple(terminals),
            inner_sweep=inner,
            outer_axes=tuple(outer_axes),
            constant_biases=tuple(const_biases),
            protection=protection,
            acquisition=acquisition,
            thermal=thermal,
            metadata=copy.deepcopy(self._metadata),
        )
