"""Optional PySide6 + pyqtgraph frontend for PyVAR3 v2 (install via pyvar3[gui])."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the PyVAR3 desktop workbench if the optional ``gui`` extra is installed."""
    try:
        import pyqtgraph  # noqa: F401
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        print(
            "PyVAR3 GUI requires optional dependencies: pip install \"pyvar3[gui]\"\n"
            f"Missing dependency: {exc}",
            file=sys.stderr,
        )
        return 1

    from pyvar3.gui.main_window import MainWindow
    from pyvar3.gui.theme import apply_theme

    parser = argparse.ArgumentParser(prog="pyvar3-gui", description="PyVAR3 v2 desktop workbench")
    parser.add_argument("--plan", default=None, help="Load an ExperimentPlan JSON on startup")
    parser.add_argument("--profile", default=None, help="Load a MeasurementProfile JSON on startup")
    parser.add_argument("--run-dir", default=None, help="Inspect an existing RunStore directory")
    args = parser.parse_args(list(argv) if argv is not None else None)

    app = QApplication(sys.argv[:1])
    app.setApplicationName("PyVAR3")
    apply_theme(app)

    window = MainWindow()
    if args.profile:
        window.load_profile_file(Path(args.profile))
    elif args.plan:
        window.load_plan_file(Path(args.plan))
    if args.run_dir:
        window.load_run_directory(Path(args.run_dir))

    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
