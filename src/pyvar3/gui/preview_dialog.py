"""Non-blocking pre-energize PlanCompiler preview dialog."""

from __future__ import annotations

import json

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pyvar3.experiment.compiler import CompiledExperimentPlan


class PlanPreviewDialog(QDialog):
    """Displays exact PlanCompiler output and FLEX commands prior to energizing outputs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Plan preview")
        self.setModal(False)
        self.resize(680, 520)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        self.summary_label = QLabel("No plan compiled")
        self.summary_label.setObjectName("monoValue")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.notes_label = QLabel("")
        self.notes_label.setObjectName("secondary")
        self.notes_label.setWordWrap(True)
        layout.addWidget(self.notes_label)

        self.commands_edit = QPlainTextEdit()
        self.commands_edit.setReadOnly(True)
        layout.addWidget(self.commands_edit, 1)

        row = QHBoxLayout()
        row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        row.addWidget(close_btn)
        layout.addLayout(row)

    def set_compiled_plan(self, compiled: CompiledExperimentPlan) -> None:
        plan = compiled.plan
        self.summary_label.setText(
            f"{plan.name} · {compiled.inventory.family.value} · "
            f"{compiled.total_curves} curves · {compiled.total_points} points"
        )
        notes = [
            f"Simultaneous meas eligible: {compiled.simultaneous_measurement_eligible}"
        ]
        notes.extend(compiled.simultaneous_measurement_reasons)
        self.notes_label.setText(" · ".join(notes))

        cmd_block = "\n".join(compiled.preview_commands)
        payload = json.dumps(compiled.to_dict(), indent=2, ensure_ascii=False)
        self.commands_edit.setPlainText(
            f"FLEX command preview ({len(compiled.preview_commands)} cmds):\n"
            f"{cmd_block}\n\n"
            f"Compiled specification:\n{payload}"
        )

    def set_error(self, message: str) -> None:
        self.summary_label.setText("Plan validation failed")
        self.notes_label.setText("")
        self.commands_edit.setPlainText(message)
