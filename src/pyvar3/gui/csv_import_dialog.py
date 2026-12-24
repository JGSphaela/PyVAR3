"""Explicit column-to-role mapping dialog for importing historical CSV files."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyvar3.storage.legacy_import import (
    LegacyAxisRoleMapping,
    LegacyColumnKind,
    LegacyCsvColumnMapping,
    LegacyCsvInspection,
    LegacyImportResult,
    import_legacy_csv,
    inspect_legacy_csv,
)


class CsvImportDialog(QDialog):
    """Requires explicit user mapping for every imported CSV column (zero guessing)."""

    def __init__(self, csv_path: str | Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import historical CSV")
        self.resize(780, 520)
        self._path = Path(csv_path)
        self._inspection: LegacyCsvInspection = inspect_legacy_csv(self._path)
        self.import_result: LegacyImportResult | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        head = QLabel(
            f"{self._path.name} · {len(self._inspection.columns)} columns · "
            f"{self._inspection.row_count} rows"
        )
        head.setObjectName("monoValue")
        layout.addWidget(head)

        # Sample preview table
        self.sample_table = QTableWidget(
            len(self._inspection.sample_rows), len(self._inspection.columns)
        )
        self.sample_table.setHorizontalHeaderLabels(list(self._inspection.columns))
        self.sample_table.verticalHeader().setVisible(False)
        self.sample_table.verticalHeader().setDefaultSectionSize(28)
        self.sample_table.setMaximumHeight(156)
        for r_idx, row in enumerate(self._inspection.sample_rows):
            for c_idx, col in enumerate(self._inspection.columns):
                self.sample_table.setItem(r_idx, c_idx, QTableWidgetItem(row.get(col, "")))
        self.sample_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.sample_table)

        # Explicit mapping table (all columns default to "Ignore" — never guessed!)
        self.map_table = QTableWidget(len(self._inspection.columns), 5)
        self.map_table.setHorizontalHeaderLabels(
            ["CSV column", "Kind", "Semantic role", "Axis group", "Scale"]
        )
        self.map_table.verticalHeader().setVisible(False)
        self.map_table.verticalHeader().setDefaultSectionSize(34)
        hdr = self.map_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        self.map_table.setColumnWidth(1, 175)
        self.map_table.setColumnWidth(2, 125)
        self.map_table.setColumnWidth(3, 110)
        self.map_table.setColumnWidth(4, 72)
        for r_idx, col in enumerate(self._inspection.columns):
            name_item = QTableWidgetItem(col)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.map_table.setItem(r_idx, 0, name_item)

            kind_cb = QComboBox()
            kind_cb.addItem("Ignore", "")
            kind_cb.addItem("Set voltage (V)", "set_voltage")
            kind_cb.addItem("Reported voltage (V)", "reported_voltage")
            kind_cb.addItem("Current (A)", "current")
            kind_cb.addItem("Voltage (V)", "voltage")
            kind_cb.addItem("Temperature (K)", "temperature")
            kind_cb.currentIndexChanged.connect(self._revalidate)
            self.map_table.setCellWidget(r_idx, 1, kind_cb)

            role_edit = QLineEdit("")
            role_edit.setPlaceholderText("e.g. Gate")
            role_edit.textChanged.connect(self._revalidate)
            self.map_table.setCellWidget(r_idx, 2, role_edit)

            grp_cb = QComboBox()
            grp_cb.addItem("—", "")
            grp_cb.addItem("Inner", "inner")
            grp_cb.addItem("Outer", "outer")
            grp_cb.addItem("Constant", "constant")
            grp_cb.currentIndexChanged.connect(self._revalidate)
            self.map_table.setCellWidget(r_idx, 3, grp_cb)

            scale_edit = QLineEdit("1.0")
            scale_edit.textChanged.connect(self._revalidate)
            self.map_table.setCellWidget(r_idx, 4, scale_edit)

        layout.addWidget(self.map_table, 1)

        self.split_cb = QCheckBox("Split forward/reverse sweeps on direction change")
        layout.addWidget(self.split_cb)

        self.status_label = QLabel("Assign explicit roles to enable import.")
        self.status_label.setObjectName("secondary")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        self.import_btn = QPushButton("Import into viewer")
        self.import_btn.setObjectName("primary")
        self.import_btn.setEnabled(False)
        self.import_btn.clicked.connect(self._on_import)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self.import_btn)
        layout.addLayout(btn_row)

    def _build_mapping(self) -> LegacyCsvColumnMapping:
        items: list[LegacyAxisRoleMapping] = []
        inner_roles: list[str] = []
        outer_roles: list[str] = []
        const_roles: list[str] = []

        for row, col in enumerate(self._inspection.columns):
            kind_cb = self.map_table.cellWidget(row, 1)
            role_edit = self.map_table.cellWidget(row, 2)
            grp_cb = self.map_table.cellWidget(row, 3)
            scale_edit = self.map_table.cellWidget(row, 4)
            assert isinstance(kind_cb, QComboBox)
            assert isinstance(role_edit, QLineEdit)
            assert isinstance(grp_cb, QComboBox)
            assert isinstance(scale_edit, QLineEdit)
            kind_val = kind_cb.currentData()
            if not kind_val:
                continue
            role = role_edit.text().strip()
            scale = float(scale_edit.text().strip() or "1.0")
            kind: LegacyColumnKind = kind_val
            items.append(
                LegacyAxisRoleMapping(column=col, role=role, kind=kind, unit_scale=scale)
            )
            grp = grp_cb.currentData()
            if grp == "inner":
                inner_roles.append(role)
            elif grp == "outer":
                outer_roles.append(role)
            elif grp == "constant":
                const_roles.append(role)

        if len(inner_roles) != 1:
            raise ValueError("Select exactly one Inner sweep axis column.")
        mapping = LegacyCsvColumnMapping(
            mappings=tuple(items),
            inner_role=inner_roles[0],
            outer_roles=tuple(outer_roles),
            constant_roles=tuple(const_roles),
            split_on_direction_change=self.split_cb.isChecked(),
        )
        mapping.validate(self._inspection.columns)
        return mapping

    def _revalidate(self) -> None:
        try:
            self._build_mapping()
            self.import_btn.setEnabled(True)
            self.status_label.setText(
                "Ready. Imported points preserve UNKNOWN status provenance."
            )
        except Exception as exc:
            self.import_btn.setEnabled(False)
            self.status_label.setText(str(exc))

    def _on_import(self) -> None:
        try:
            mapping = self._build_mapping()
            self.import_result = import_legacy_csv(self._path, mapping)
            self.accept()
        except Exception as exc:
            self.status_label.setText(str(exc))
