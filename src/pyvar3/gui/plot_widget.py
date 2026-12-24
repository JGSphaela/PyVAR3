"""Live 2D pyqtgraph curve-family plot with explicit |I| log mode and crosshair readout."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pyvar3.gui.plot_data import (
    BranchKind,
    PlotSeries,
    YDisplayMode,
    build_plot_series,
    discover_semantic_columns,
    x_axis_label,
    y_axis_label,
)
from pyvar3.gui.theme import (
    BG_CANVAS,
    BORDER_HAIRLINE,
    SERIES_PALETTE,
    STATUS_DANGER,
    STATUS_WARN,
    TEXT_MUTED,
    TEXT_SECONDARY,
)


class _Log10AxisItem(pg.AxisItem):
    """Formats log10(|Y|) coordinates honestly as decade powers (1e-9, 1e-6, ...)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._log_mode = False

    def set_log_mode(self, enabled: bool) -> None:
        self._log_mode = bool(enabled)
        self.picture = None
        self.update()

    def tickStrings(self, values: list[float], scale: float, spacing: float) -> list[str]:
        if not self._log_mode:
            return super().tickStrings(values, scale, spacing)
        out: list[str] = []
        for v in values:
            if not math.isfinite(v):
                out.append("")
                continue
            mag = 10.0**v
            if abs(v - round(v)) < 1e-6:
                out.append(f"1e{int(round(v))}")
            else:
                out.append(f"{mag:.1e}")
        return out


class LivePlotWidget(QWidget):
    """Semantic 2D curve-family plot backed by pyqtgraph with zero silent coercion."""

    preferences_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._df = pd.DataFrame()
        self._include_legacy_unknown = False
        self._y_mode: YDisplayMode = "linear"
        self._pending_x_axis: str | None = None
        self._pending_y_axis: str | None = None
        self._series: tuple[PlotSeries, ...] = ()
        self._crosshair_v: pg.InfiniteLine | None = None
        self._crosshair_h: pg.InfiniteLine | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Compact control bar
        bar = QHBoxLayout()
        bar.setSpacing(6)

        bar.addWidget(QLabel("X"))
        self.x_combo = QComboBox()
        self.x_combo.setMinimumWidth(116)
        self.x_combo.currentIndexChanged.connect(self._on_axis_combo_changed)
        bar.addWidget(self.x_combo)

        bar.addWidget(QLabel("Y"))
        self.y_combo = QComboBox()
        self.y_combo.setMinimumWidth(160)
        self.y_combo.currentIndexChanged.connect(self._on_axis_combo_changed)
        bar.addWidget(self.y_combo)

        self.linear_btn = QPushButton("Linear")
        self.linear_btn.clicked.connect(lambda: self.set_y_mode("linear"))
        self.log_btn = QPushButton("|I| log")
        self.log_btn.clicked.connect(lambda: self.set_y_mode("abs_log"))
        bar.addWidget(self.linear_btn)
        bar.addWidget(self.log_btn)

        bar.addWidget(QLabel("Branch"))
        self.branch_combo = QComboBox()
        self.branch_combo.addItem("All", "all")
        self.branch_combo.addItem("Forward", "forward")
        self.branch_combo.addItem("Reverse", "reverse")
        self.branch_combo.currentIndexChanged.connect(self._refresh_plot)
        bar.addWidget(self.branch_combo)

        bar.addWidget(QLabel("Slice"))
        self.temp_combo = QComboBox()
        self.temp_combo.addItem("All T", None)
        self.temp_combo.currentIndexChanged.connect(self._refresh_plot)
        bar.addWidget(self.temp_combo)

        bar.addStretch()

        self.comp_cb = QCheckBox("Comp")
        self.comp_cb.setChecked(True)
        self.comp_cb.toggled.connect(self._on_controls_changed)
        self.inv_cb = QCheckBox("Invalid")
        self.inv_cb.setChecked(True)
        self.inv_cb.toggled.connect(self._on_controls_changed)
        self.sep_branch_cb = QCheckBox("Split fwd/rev")
        self.sep_branch_cb.setChecked(True)
        self.sep_branch_cb.toggled.connect(self._on_controls_changed)
        bar.addWidget(self.comp_cb)
        bar.addWidget(self.inv_cb)
        bar.addWidget(self.sep_branch_cb)
        layout.addLayout(bar)

        # Main pyqtgraph plot
        self._left_axis = _Log10AxisItem(orientation="left")
        self.plot_widget = pg.PlotWidget(axisItems={"left": self._left_axis})
        self.plot_widget.setBackground(BG_CANVAS)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.18)
        self.plot_widget.getPlotItem().getAxis("bottom").setPen(pg.mkPen(BORDER_HAIRLINE))
        self.plot_widget.getPlotItem().getAxis("left").setPen(pg.mkPen(BORDER_HAIRLINE))
        self.plot_widget.getPlotItem().getAxis("bottom").setTextPen(pg.mkPen(TEXT_SECONDARY))
        self.plot_widget.getPlotItem().getAxis("left").setTextPen(pg.mkPen(TEXT_SECONDARY))
        self._legend = self.plot_widget.addLegend(offset=(12, 12))
        self._legend.setBrush(pg.mkBrush(QColor(26, 29, 32, 220)))
        self._legend.setPen(pg.mkPen(BORDER_HAIRLINE))
        self._legend.setVisible(False)

        self._crosshair_v = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen(TEXT_MUTED, style=Qt.PenStyle.DotLine)
        )
        self._crosshair_h = pg.InfiniteLine(
            angle=0, movable=False, pen=pg.mkPen(TEXT_MUTED, style=Qt.PenStyle.DotLine)
        )
        self._crosshair_v.setVisible(False)
        self._crosshair_h.setVisible(False)
        self.plot_widget.addItem(self._crosshair_v, ignoreBounds=True)
        self.plot_widget.addItem(self._crosshair_h, ignoreBounds=True)
        self.plot_widget.scene().sigMouseMoved.connect(self._on_mouse_moved)

        layout.addWidget(self.plot_widget, 1)

        # Bottom readout strip (crosshair + quiet omission counts)
        footer = QHBoxLayout()
        footer.setSpacing(12)
        self.crosshair_label = QLabel("—")
        self.crosshair_label.setObjectName("monoSmall")
        self.stats_label = QLabel("")
        self.stats_label.setObjectName("monoSmall")
        self.stats_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        footer.addWidget(self.crosshair_label, 1)
        footer.addWidget(self.stats_label)
        layout.addLayout(footer)

        self._update_mode_buttons()

    @property
    def current_dataframe(self) -> pd.DataFrame:
        return self._df

    @property
    def include_legacy_unknown(self) -> bool:
        return self._include_legacy_unknown

    @property
    def y_mode(self) -> YDisplayMode:
        return self._y_mode

    @property
    def rendered_series(self) -> tuple[PlotSeries, ...]:
        return self._series

    def set_y_mode(self, mode: YDisplayMode) -> None:
        if mode not in ("linear", "abs_log"):
            return
        self._y_mode = mode
        self._update_mode_buttons()
        self._refresh_plot()
        self.preferences_changed.emit()

    def preferred_x_axis(self) -> str | None:
        return self.x_combo.currentText() or self._pending_x_axis

    def preferred_y_axis(self) -> str | None:
        return self.y_combo.currentText() or self._pending_y_axis

    def set_axis_preferences(self, x_axis: str | None, y_axis: str | None) -> None:
        """Retain saved profile X/Y axes and apply immediately when those columns exist."""
        self._pending_x_axis = x_axis
        self._pending_y_axis = y_axis
        changed = False
        if x_axis and self.x_combo.findText(x_axis) >= 0:
            self.x_combo.blockSignals(True)
            self.x_combo.setCurrentText(x_axis)
            self.x_combo.blockSignals(False)
            changed = True
        if y_axis and self.y_combo.findText(y_axis) >= 0:
            self.y_combo.blockSignals(True)
            self.y_combo.setCurrentText(y_axis)
            self.y_combo.blockSignals(False)
            changed = True
        if changed:
            self._refresh_plot()

    def _update_mode_buttons(self) -> None:
        self.linear_btn.setObjectName("segActive" if self._y_mode == "linear" else "")
        self.log_btn.setObjectName("segActive" if self._y_mode == "abs_log" else "")
        for b in (self.linear_btn, self.log_btn):
            b.style().unpolish(b)
            b.style().polish(b)

    def clear_data(self) -> None:
        self._df = pd.DataFrame()
        self._include_legacy_unknown = False
        self._series = ()
        self.x_combo.blockSignals(True)
        self.y_combo.blockSignals(True)
        self.temp_combo.blockSignals(True)
        self.x_combo.clear()
        self.y_combo.clear()
        self.temp_combo.clear()
        self.temp_combo.addItem("All T", None)
        self.x_combo.blockSignals(False)
        self.y_combo.blockSignals(False)
        self.temp_combo.blockSignals(False)
        self.plot_widget.clear()
        self._reattach_crosshairs()
        if self._legend is not None:
            self._legend.clear()
            self._legend.setVisible(False)
        self.stats_label.setText("")
        self.crosshair_label.setText("—")

    def _reattach_crosshairs(self) -> None:
        if self._crosshair_v is not None:
            self.plot_widget.addItem(self._crosshair_v, ignoreBounds=True)
        if self._crosshair_h is not None:
            self.plot_widget.addItem(self._crosshair_h, ignoreBounds=True)

    def set_dataframe(
        self,
        df: pd.DataFrame,
        *,
        include_legacy_unknown: bool = False,
        preferred_x: str | None = None,
        preferred_y: str | None = None,
    ) -> None:
        self._df = df
        self._include_legacy_unknown = include_legacy_unknown
        cols = discover_semantic_columns(df)

        cur_x = preferred_x or self._pending_x_axis or self.x_combo.currentText()
        cur_y = preferred_y or self._pending_y_axis or self.y_combo.currentText()
        self.x_combo.blockSignals(True)
        self.y_combo.blockSignals(True)
        self.x_combo.clear()
        self.y_combo.clear()
        self.x_combo.addItems(list(cols.x_candidates))
        self.y_combo.addItems(list(cols.y_candidates))
        if cur_x in cols.x_candidates:
            self.x_combo.setCurrentText(cur_x)
        if cur_y in cols.y_candidates:
            self.y_combo.setCurrentText(cur_y)
        elif cols.y_candidates:
            # Prefer Drain current when available, otherwise first measured column.
            drain = [c for c in cols.y_candidates if c == "meas_Drain_I_A"]
            if drain:
                self.y_combo.setCurrentText(drain[0])
        self.x_combo.blockSignals(False)
        self.y_combo.blockSignals(False)

        self._sync_temp_filter_options()
        self._refresh_plot()

    def append_chunk_dataframe(self, chunk_df: pd.DataFrame) -> None:
        if chunk_df.empty:
            return
        if self._df.empty:
            self.set_dataframe(
                chunk_df,
                include_legacy_unknown=False,
                preferred_x=self._pending_x_axis,
                preferred_y=self._pending_y_axis,
            )
            return
        self._df = pd.concat([self._df, chunk_df], ignore_index=True, sort=False)
        self._sync_temp_filter_options()
        self._refresh_plot()

    def _sync_temp_filter_options(self) -> None:
        cur_val = self.temp_combo.currentData()
        temps: list[float] = []
        if "set_temperature_K" in self._df.columns:
            ser = pd.to_numeric(self._df["set_temperature_K"], errors="coerce").dropna()
            temps = sorted({float(v) for v in ser.tolist() if math.isfinite(float(v))})
        self.temp_combo.blockSignals(True)
        self.temp_combo.clear()
        self.temp_combo.addItem("All T", None)
        for t in temps:
            self.temp_combo.addItem(f"{t:.6g} K", t)
        if cur_val is not None:
            for i in range(self.temp_combo.count()):
                d = self.temp_combo.itemData(i)
                if d is not None and abs(float(d) - float(cur_val)) <= 1e-9:
                    self.temp_combo.setCurrentIndex(i)
                    break
        self.temp_combo.blockSignals(False)

    def _on_axis_combo_changed(self) -> None:
        x_txt = self.x_combo.currentText()
        y_txt = self.y_combo.currentText()
        if x_txt:
            self._pending_x_axis = x_txt
        if y_txt:
            self._pending_y_axis = y_txt
        self._on_controls_changed()

    def _on_controls_changed(self) -> None:
        self._refresh_plot()
        self.preferences_changed.emit()

    def _refresh_plot(self) -> None:
        self.plot_widget.clear()
        self._reattach_crosshairs()
        if self._legend is not None:
            self._legend.clear()

        x_col = self.x_combo.currentText()
        y_col = self.y_combo.currentText()
        self._left_axis.set_log_mode(self._y_mode == "abs_log")
        self.plot_widget.setLabel("bottom", x_axis_label(x_col) if x_col else "")
        self.plot_widget.setLabel("left", y_axis_label(y_col, self._y_mode) if y_col else "")

        if self._df.empty or not x_col or not y_col:
            self._series = ()
            if self._legend is not None:
                self._legend.setVisible(False)
            if self._y_mode == "abs_log":
                self.plot_widget.setYRange(-12.0, -2.0, padding=0.05)
            else:
                self.plot_widget.enableAutoRange()
            self.stats_label.setText("")
            return

        branch_raw = self.branch_combo.currentData()
        branch_filter: set[BranchKind] | None = (
            {branch_raw} if branch_raw in ("forward", "reverse") else None
        )
        temp_val = self.temp_combo.currentData()
        temp_filter = {float(temp_val)} if temp_val is not None else None

        self._series = build_plot_series(
            self._df,
            x_col=x_col,
            y_col=y_col,
            y_mode=self._y_mode,
            separate_branches=self.sep_branch_cb.isChecked(),
            include_legacy_unknown=self._include_legacy_unknown,
            temp_filter=temp_filter,
            branch_filter=branch_filter,
        )

        tot_zero = 0
        tot_inv = 0
        tot_nf = 0
        tot_comp = 0
        has_neg = False
        show_comp = self.comp_cb.isChecked()
        show_inv = self.inv_cb.isChecked()

        for idx, s in enumerate(self._series):
            color = SERIES_PALETTE[idx % len(SERIES_PALETTE)]
            style = Qt.PenStyle.DashLine if s.branch == "reverse" else Qt.PenStyle.SolidLine
            pen = pg.mkPen(color=color, width=1.8, style=style)
            label = s.label
            if self._y_mode == "abs_log" and s.sign_summary == "negative":
                label = f"{label} (−)"
                has_neg = True
            elif s.sign_summary in ("negative", "mixed"):
                has_neg = True
            self.plot_widget.plot(
                s.x,
                s.y_plot,
                pen=pen,
                connect="finite",
                name=label,
            )

            if show_comp and np.any(s.compliance_mask & np.isfinite(s.y_plot)):
                cm = s.compliance_mask & np.isfinite(s.y_plot)
                self.plot_widget.plot(
                    s.x[cm],
                    s.y_plot[cm],
                    pen=None,
                    symbol="t",
                    symbolSize=7,
                    symbolBrush=STATUS_WARN,
                    symbolPen=pg.mkPen(BG_CANVAS, width=0.8),
                )

            if show_inv:
                inv_m = (~s.valid_mask) & np.isfinite(s.x) & np.isfinite(s.y_signed)
                if self._y_mode == "abs_log":
                    nz_inv_m = inv_m & (s.y_signed != 0.0)
                    if np.any(nz_inv_m):
                        self.plot_widget.plot(
                            s.x[nz_inv_m],
                            np.log10(np.abs(s.y_signed[nz_inv_m])),
                            pen=None,
                            symbol="x",
                            symbolSize=7,
                            symbolPen=pg.mkPen(STATUS_DANGER, width=1.5),
                        )
                elif np.any(inv_m):
                    self.plot_widget.plot(
                        s.x[inv_m],
                        s.y_signed[inv_m],
                        pen=None,
                        symbol="x",
                        symbolSize=7,
                        symbolPen=pg.mkPen(STATUS_DANGER, width=1.5),
                    )

            tot_zero += s.omitted_zero_count
            tot_inv += s.omitted_invalid_count
            tot_nf += s.omitted_nonfinite_count
            tot_comp += s.compliance_count

        if self._legend is not None:
            self._legend.setVisible(bool(self._series))
        self.plot_widget.enableAutoRange()
        notes: list[str] = []
        if self._y_mode == "abs_log" and has_neg:
            notes.append("signed (−) shown as |I|")
        if tot_zero:
            notes.append(f"{tot_zero} zero omitted")
        if tot_inv:
            notes.append(f"{tot_inv} invalid")
        if tot_nf:
            notes.append(f"{tot_nf} NaN")
        if tot_comp:
            notes.append(f"{tot_comp} comp")
        self.stats_label.setText(" · ".join(notes))

    def _on_mouse_moved(self, pos: Any) -> None:
        vb = self.plot_widget.getPlotItem().vb
        if vb is None or not self.plot_widget.sceneBoundingRect().contains(pos):
            return
        pt = vb.mapSceneToView(pos)
        if self._crosshair_v is not None and self._crosshair_h is not None:
            self._crosshair_v.setPos(pt.x())
            self._crosshair_h.setPos(pt.y())
            self._crosshair_v.setVisible(True)
            self._crosshair_h.setVisible(True)

        # Snap readout to nearest finite point across rendered series.
        best_dist = float("inf")
        best_text = ""
        for s in self._series:
            mask = np.isfinite(s.x) & np.isfinite(s.y_plot)
            if not np.any(mask):
                continue
            idxs = np.nonzero(mask)[0]
            dx = s.x[idxs] - pt.x()
            dy = s.y_plot[idxs] - pt.y()
            d2 = dx * dx + dy * dy
            min_pos = int(np.argmin(d2))
            if float(d2[min_pos]) < best_dist:
                best_dist = float(d2[min_pos])
                i = int(idxs[min_pos])
                extra = []
                if s.set_temperature_k is not None:
                    extra.append(f"T={s.set_temperature_k:g}K")
                if s.branch != "single":
                    extra.append(s.branch)
                if s.compliance_mask[i]:
                    extra.append("COMP")
                if not s.valid_mask[i]:
                    extra.append("INVALID")
                tail = f" · {' '.join(extra)}" if extra else ""
                best_text = (
                    f"{s.label} · x={s.x[i]:.4g} · y={s.y_signed[i]:.4e} · "
                    f"status={s.status_codes[i]}{tail}"
                )
        if best_text:
            self.crosshair_label.setText(best_text)
