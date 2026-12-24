"""Graphite instrument-bench QSS theme anchored to PyVAR3 logo.png accent (#25c5e5)."""

from __future__ import annotations

from pathlib import Path

# Neutral graphite ramp derived from src/pyvar3/assets/logo.png (#24292e)
BG_CANVAS = "#141618"
BG_PANEL = "#1a1d20"
BG_CONTROL = "#22262a"
BG_ELEVATED = "#2a2f34"
BORDER_HAIRLINE = "#31363c"
BORDER_FOCUS = "#25c5e5"

TEXT_PRIMARY = "#ededed"
TEXT_SECONDARY = "#a6adb4"
TEXT_MUTED = "#737b84"

ACCENT = "#25c5e5"
ACCENT_HOVER = "#49d0eb"
ACCENT_INK = "#0d1518"

STATUS_SAFE = "#22c55e"
STATUS_SAFE_BG = "#14261c"
STATUS_WARN = "#f59e0b"
STATUS_WARN_BG = "#2b2112"
STATUS_DANGER = "#ef4444"
STATUS_DANGER_BG = "#2f1517"
STATUS_ACTIVE_BG = "#12272c"

SERIES_PALETTE: tuple[str, ...] = (
    "#25c5e5",
    "#e5a93c",
    "#66c28f",
    "#d47ea6",
    "#8c9eff",
    "#d9845b",
    "#92b4c2",
    "#c8b96a",
)

MONO_FAMILIES = "SF Mono, JetBrains Mono, Menlo, Consolas, monospace"
UI_FAMILIES = "Inter, SF Pro Text, Segoe UI, Helvetica Neue, sans-serif"


def _asset_icon_url(name: str) -> str:
    path = Path(__file__).resolve().parents[1] / "assets" / "icons" / name
    return path.as_posix()


def build_stylesheet() -> str:
    """Return dark-graphite QSS with custom styled QComboBox popups (no raw OS chrome)."""
    chevron_url = _asset_icon_url("chevron-down.svg")
    check_url = _asset_icon_url("check-dark.svg")
    return f"""
    QWidget {{
        background-color: {BG_CANVAS};
        color: {TEXT_PRIMARY};
        font-family: {UI_FAMILIES};
        font-size: 12px;
        font-weight: 400;
        selection-background-color: {ACCENT};
        selection-color: {ACCENT_INK};
    }}
    QMainWindow, QDialog {{
        background-color: {BG_CANVAS};
    }}
    QFrame#panel, QWidget#panel {{
        background-color: {BG_PANEL};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 8px;
    }}
    QFrame#safetyRail {{
        background-color: {BG_PANEL};
        border-bottom: 1px solid {BORDER_HAIRLINE};
    }}
    QFrame#safetyRail[level="idle_safe"] {{
        background-color: {BG_PANEL};
        border-bottom: 1px solid {BORDER_HAIRLINE};
    }}
    QFrame#safetyRail[level="energized"] {{
        background-color: {STATUS_ACTIVE_BG};
        border-bottom: 1px solid {ACCENT};
    }}
    QFrame#safetyRail[level="stopping"] {{
        background-color: {STATUS_WARN_BG};
        border-bottom: 1px solid {STATUS_WARN};
    }}
    QFrame#safetyRail[level="fault_unknown"] {{
        background-color: {STATUS_DANGER_BG};
        border-bottom: 1px solid {STATUS_DANGER};
    }}
    QFrame#thermalStrip {{
        background-color: {BG_PANEL};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 8px;
    }}
    QFrame#saveErrorBar {{
        background-color: {STATUS_WARN_BG};
        border: 1px solid {STATUS_WARN};
        border-radius: 6px;
    }}
    QFrame#toolbarBar {{
        background-color: {BG_PANEL};
        border-bottom: 1px solid {BORDER_HAIRLINE};
    }}
    QLabel {{
        background: transparent;
        color: {TEXT_PRIMARY};
    }}
    QLabel#muted {{
        color: {TEXT_MUTED};
    }}
    QLabel#secondary {{
        color: {TEXT_SECONDARY};
    }}
    QLabel#sectionTitle {{
        color: {TEXT_SECONDARY};
        font-size: 11px;
        font-weight: 500;
        padding-top: 8px;
        padding-bottom: 2px;
    }}
    QLabel#monoValue {{
        font-family: {MONO_FAMILIES};
        font-size: 13px;
        font-weight: 500;
        color: {TEXT_PRIMARY};
    }}
    QLabel#monoMetric {{
        font-family: {MONO_FAMILIES};
        font-size: 16px;
        font-weight: 500;
        color: {TEXT_PRIMARY};
    }}
    QLabel#monoSmall {{
        font-family: {MONO_FAMILIES};
        font-size: 11px;
        color: {TEXT_SECONDARY};
    }}
    QLabel#safetyHeadline {{
        font-size: 12px;
        font-weight: 600;
    }}
    QLabel#safetyHeadline[level="idle_safe"] {{
        color: {STATUS_SAFE};
    }}
    QLabel#safetyHeadline[level="energized"] {{
        color: {ACCENT};
    }}
    QLabel#safetyHeadline[level="stopping"] {{
        color: {STATUS_WARN};
    }}
    QLabel#safetyHeadline[level="fault_unknown"] {{
        color: {STATUS_DANGER};
    }}
    QGroupBox {{
        background-color: {BG_PANEL};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 8px;
        margin-top: 12px;
        padding: 12px 10px 10px 10px;
        font-weight: 500;
        color: {TEXT_SECONDARY};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 10px;
        padding: 0 4px;
        color: {TEXT_SECONDARY};
        background-color: {BG_PANEL};
    }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
        background-color: {BG_CONTROL};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 6px;
        padding: 4px 8px;
        color: {TEXT_PRIMARY};
        font-family: {MONO_FAMILIES};
        font-size: 12px;
        min-height: 20px;
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus,
    QPlainTextEdit:focus, QTextEdit:focus {{
        border: 1px solid {BORDER_FOCUS};
    }}
    QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
        color: {TEXT_MUTED};
        background-color: {BG_CANVAS};
    }}
    QComboBox {{
        background-color: {BG_CONTROL};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 6px;
        padding: 4px 24px 4px 8px;
        color: {TEXT_PRIMARY};
        min-height: 20px;
    }}
    QComboBox:hover {{
        background-color: {BG_ELEVATED};
        border-color: #414850;
    }}
    QComboBox:focus {{
        border: 1px solid {BORDER_FOCUS};
    }}
    QComboBox:disabled {{
        color: {TEXT_MUTED};
        background-color: {BG_CANVAS};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 22px;
        border: none;
        background: transparent;
    }}
    QComboBox::down-arrow {{
        image: url("{chevron_url}");
        width: 12px;
        height: 12px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {BG_CONTROL};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 6px;
        padding: 4px;
        color: {TEXT_PRIMARY};
        outline: 0;
        selection-background-color: {BG_ELEVATED};
        selection-color: {TEXT_PRIMARY};
    }}
    QComboBox QAbstractItemView::item {{
        min-height: 24px;
        padding: 2px 8px;
        border-radius: 4px;
    }}
    QComboBox QAbstractItemView::item:selected {{
        background-color: {BG_ELEVATED};
        color: {ACCENT};
    }}
    QPushButton {{
        background-color: {BG_CONTROL};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 6px;
        padding: 6px 12px;
        color: {TEXT_PRIMARY};
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: {BG_ELEVATED};
        border-color: #454d56;
    }}
    QPushButton:pressed {{
        background-color: {BG_PANEL};
    }}
    QPushButton:focus {{
        border: 1px solid {BORDER_FOCUS};
    }}
    QPushButton:disabled {{
        color: {TEXT_MUTED};
        background-color: {BG_PANEL};
        border-color: {BORDER_HAIRLINE};
    }}
    QPushButton#primary {{
        background-color: {ACCENT};
        border: 1px solid {ACCENT};
        color: {ACCENT_INK};
        font-weight: 600;
    }}
    QPushButton#primary:hover {{
        background-color: {ACCENT_HOVER};
        border-color: {ACCENT_HOVER};
    }}
    QPushButton#primary:disabled {{
        background-color: {BG_CONTROL};
        border-color: {BORDER_HAIRLINE};
        color: {TEXT_MUTED};
    }}
    QPushButton#estop {{
        background-color: {STATUS_DANGER};
        border: 1px solid {STATUS_DANGER};
        color: #ffffff;
        font-weight: 600;
        padding: 6px 14px;
    }}
    QPushButton#estop:hover {{
        background-color: #dc2626;
        border-color: #dc2626;
    }}
    QPushButton#estop:disabled {{
        background-color: {BG_CONTROL};
        border-color: {BORDER_HAIRLINE};
        color: {TEXT_MUTED};
    }}
    QPushButton#quiet {{
        background-color: transparent;
        border: 1px solid transparent;
        color: {TEXT_SECONDARY};
        padding: 4px 8px;
    }}
    QPushButton#quiet:hover {{
        background-color: {BG_CONTROL};
        color: {TEXT_PRIMARY};
    }}
    QPushButton#segActive {{
        background-color: {BG_ELEVATED};
        border: 1px solid {ACCENT};
        color: {TEXT_PRIMARY};
    }}
    QCheckBox {{
        spacing: 6px;
        color: {TEXT_SECONDARY};
        background: transparent;
    }}
    QCheckBox::indicator {{
        width: 14px;
        height: 14px;
        border-radius: 3px;
        border: 1px solid {BORDER_HAIRLINE};
        background-color: {BG_CONTROL};
    }}
    QCheckBox::indicator:checked {{
        background-color: {ACCENT};
        border-color: {ACCENT};
        image: url("{check_url}");
    }}
    QTableWidget {{
        background-color: {BG_CANVAS};
        alternate-background-color: {BG_PANEL};
        gridline-color: {BORDER_HAIRLINE};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 6px;
        color: {TEXT_PRIMARY};
        font-family: {MONO_FAMILIES};
        font-size: 11px;
    }}
    QTableWidget::item {{
        padding: 2px 6px;
        border: none;
    }}
    QTableWidget::item:selected {{
        background-color: {STATUS_ACTIVE_BG};
        color: {TEXT_PRIMARY};
    }}
    QHeaderView::section {{
        background-color: {BG_PANEL};
        color: {TEXT_SECONDARY};
        border: none;
        border-bottom: 1px solid {BORDER_HAIRLINE};
        border-right: 1px solid {BORDER_HAIRLINE};
        padding: 4px 6px;
        font-family: {UI_FAMILIES};
        font-size: 11px;
        font-weight: 500;
    }}
    QTabWidget::pane {{
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 6px;
        background-color: {BG_PANEL};
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: transparent;
        color: {TEXT_SECONDARY};
        padding: 6px 12px;
        border: none;
        border-bottom: 2px solid transparent;
        font-weight: 500;
    }}
    QTabBar::tab:hover {{
        color: {TEXT_PRIMARY};
    }}
    QTabBar::tab:selected {{
        color: {TEXT_PRIMARY};
        border-bottom: 2px solid {ACCENT};
    }}
    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    QSplitter::handle {{
        background-color: {BORDER_HAIRLINE};
    }}
    QSplitter::handle:horizontal {{
        width: 1px;
    }}
    QSplitter::handle:vertical {{
        height: 1px;
    }}
    QProgressBar {{
        background-color: {BG_CONTROL};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 4px;
        text-align: center;
        color: {TEXT_SECONDARY};
        font-family: {MONO_FAMILIES};
        font-size: 10px;
        min-height: 12px;
        max-height: 12px;
    }}
    QProgressBar::chunk {{
        background-color: {ACCENT};
        border-radius: 3px;
    }}
    QListWidget {{
        background-color: {BG_CANVAS};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 6px;
        padding: 2px;
    }}
    QListWidget::item {{
        padding: 4px 6px;
        border-radius: 4px;
        font-family: {MONO_FAMILIES};
        font-size: 11px;
    }}
    QListWidget::item:selected {{
        background-color: {BG_ELEVATED};
        color: {TEXT_PRIMARY};
    }}
    QMenu {{
        background-color: {BG_CONTROL};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 6px;
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 16px;
        border-radius: 4px;
        color: {TEXT_PRIMARY};
    }}
    QMenu::item:selected {{
        background-color: {BG_ELEVATED};
        color: {ACCENT};
    }}
    QToolTip {{
        background-color: {BG_ELEVATED};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER_HAIRLINE};
        border-radius: 4px;
        padding: 4px 6px;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 0;
    }}
    QScrollBar::handle:vertical {{
        background: #3a4047;
        border-radius: 4px;
        min-height: 24px;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 0;
    }}
    QScrollBar::handle:horizontal {{
        background: #3a4047;
        border-radius: 4px;
        min-width: 24px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0;
    }}
    """


def apply_theme(app: object) -> None:
    """Apply graphite QSS stylesheet and configure pyqtgraph defaults."""
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication

    if isinstance(app, QApplication):
        app.setStyle("Fusion")
        app.setStyleSheet(build_stylesheet())
    pg.setConfigOptions(
        background=BG_CANVAS,
        foreground=TEXT_SECONDARY,
        antialias=True,
        useOpenGL=False,
    )
