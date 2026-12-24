"""Optional offline 3D Plotly viewer consuming semantic Slice3DDataset (no positional guessing)."""

from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pyvar3.gui.plot_data import (
    Slice3DDataset,
    YDisplayMode,
    build_3d_dataset,
    discover_semantic_columns,
    x_axis_label,
)
from pyvar3.gui.theme import BG_CANVAS, BG_PANEL, SERIES_PALETTE, TEXT_PRIMARY, TEXT_SECONDARY
from pyvar3.storage.run_store import _atomic_write_text


def build_3d_figure(dataset: Slice3DDataset) -> Any:
    """Create a dark-graphite Plotly 3D line figure from a validated Slice3DDataset."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise RuntimeError(
            'Optional 3D viewer requires the plot extra: pip install "pyvar3[plot]"'
        ) from exc

    fig = go.Figure()
    for idx, (s, y_vals) in enumerate(zip(dataset.series, dataset.y_values)):
        color = SERIES_PALETTE[idx % len(SERIES_PALETTE)]
        dash = "dash" if s.branch == "reverse" else "solid"
        hover_text = [
            (
                f"{s.label}<br>"
                f"{x_axis_label(dataset.x_col)}: {xv:.4g}<br>"
                f"{x_axis_label(dataset.y_col)}: {yv:.4g}<br>"
                f"signed: {sy:.4e}<br>"
                f"status: {st} | valid={bool(vm)} | comp={bool(cm)}"
            )
            for xv, yv, sy, st, vm, cm in zip(
                s.x.tolist(),
                y_vals.tolist(),
                s.y_signed.tolist(),
                s.status_codes,
                s.valid_mask.tolist(),
                s.compliance_mask.tolist(),
            )
        ]
        fig.add_trace(
            go.Scatter3d(
                x=s.x,
                y=y_vals,
                z=s.y_plot,
                mode="lines+markers",
                name=s.label,
                line={"color": color, "width": 3, "dash": dash},
                marker={"color": color, "size": 2.5},
                text=hover_text,
                hoverinfo="text",
                connectgaps=False,
            )
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_CANVAS,
        plot_bgcolor=BG_CANVAS,
        font={"color": TEXT_PRIMARY, "family": "Inter, Segoe UI, sans-serif"},
        legend={"bgcolor": BG_PANEL, "bordercolor": "#31363c", "borderwidth": 1},
        margin={"l": 12, "r": 12, "t": 36, "b": 12},
        scene={
            "bgcolor": BG_CANVAS,
            "xaxis": {"title": x_axis_label(dataset.x_col), "color": TEXT_SECONDARY},
            "yaxis": {"title": x_axis_label(dataset.y_col), "color": TEXT_SECONDARY},
            "zaxis": {"title": dataset.z_axis_label, "color": TEXT_SECONDARY},
        },
        title=f"{dataset.z_axis_label} vs {x_axis_label(dataset.x_col)}, "
        f"{x_axis_label(dataset.y_col)}",
    )
    return fig


def export_3d_html(dataset: Slice3DDataset, destination: str | Path) -> Path:
    """Atomically write a standalone interactive Plotly HTML file."""
    fig = build_3d_figure(dataset)
    html = fig.to_html(include_plotlyjs=True, full_html=True)
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(dest, html)
    return dest


class Viewer3DDialog(QDialog):
    """Explicit semantic axis selector launching the optional Plotly 3D HTML viewer."""

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        include_legacy_unknown: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("3D slice viewer")
        self.resize(440, 260)
        self._df = df
        self._include_legacy_unknown = include_legacy_unknown
        cols = discover_semantic_columns(df)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(8)
        self.x_combo = QComboBox()
        self.x_combo.addItems(list(cols.x_candidates))
        self.y_combo = QComboBox()
        self.y_combo.addItems(list(cols.x_candidates))
        if len(cols.x_candidates) > 1:
            self.y_combo.setCurrentIndex(1)
        self.z_combo = QComboBox()
        self.z_combo.addItems(list(cols.y_candidates))
        self.scale_combo = QComboBox()
        self.scale_combo.addItem("Signed linear", "linear")
        self.scale_combo.addItem("Log magnitude |Y|", "abs_log")

        form.addRow("X axis", self.x_combo)
        form.addRow("Y slice axis", self.y_combo)
        form.addRow("Z measured", self.z_combo)
        form.addRow("Z scale", self.scale_combo)
        layout.addLayout(form)

        self.status_label = QLabel("")
        self.status_label.setObjectName("secondary")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.export_btn = QPushButton("Export HTML…")
        self.export_btn.clicked.connect(self._on_export)
        self.open_btn = QPushButton("Open in browser")
        self.open_btn.setObjectName("primary")
        self.open_btn.clicked.connect(self._on_open)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.export_btn)
        btn_row.addWidget(self.open_btn)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        has_axes = bool(cols.x_candidates and cols.y_candidates)
        self.export_btn.setEnabled(has_axes)
        self.open_btn.setEnabled(has_axes)
        if not has_axes:
            self.status_label.setText("Load sweep data before opening 3D view.")

    def _build_dataset(self) -> Slice3DDataset:
        y_mode: YDisplayMode = (
            "abs_log" if self.scale_combo.currentData() == "abs_log" else "linear"
        )
        return build_3d_dataset(
            self._df,
            x_col=self.x_combo.currentText(),
            y_col=self.y_combo.currentText(),
            z_col=self.z_combo.currentText(),
            y_mode=y_mode,
            include_legacy_unknown=self._include_legacy_unknown,
        )

    def _on_export(self) -> None:
        dest, _ = QFileDialog.getSaveFileName(
            self, "Export 3D HTML", "pyvar3_3d_view.html", "HTML (*.html)"
        )
        if not dest:
            return
        try:
            out = export_3d_html(self._build_dataset(), dest)
            self.status_label.setText(f"Saved {out}")
        except Exception as exc:
            self.status_label.setText(str(exc))

    def _on_open(self) -> None:
        import tempfile

        try:
            ds = self._build_dataset()
            tmp = Path(tempfile.gettempdir()) / "pyvar3_3d_view.html"
            out = export_3d_html(ds, tmp)
            webbrowser.open(out.resolve().as_uri())
            self.status_label.setText(f"Opened {out}")
        except Exception as exc:
            self.status_label.setText(str(exc))
