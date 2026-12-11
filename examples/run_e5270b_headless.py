"""Headless PyVAR3 v2 example for E5270B (runs in simulator mode by default)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyvar3 import E5270BBackend, ExperimentPlan, RunStore, SweepEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a headless E5270B Id-Vg sweep.")
    parser.add_argument(
        "--resource",
        default="sim://e5270b",
        help="VISA address (e.g. GPIB0::17::INSTR) or sim://e5270b",
    )
    parser.add_argument(
        "--plan",
        default=str(Path(__file__).resolve().parent / "plans" / "e5270b_nmos_idvg.json"),
        help="Path to v2 ExperimentPlan JSON",
    )
    parser.add_argument("--out-dir", default="runs", help="Durable RunStore directory")
    args = parser.parse_args()

    plan_dict = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    plan = ExperimentPlan.from_dict(plan_dict)

    backend = E5270BBackend(args.resource)
    engine = SweepEngine(backend)

    result = engine.run(
        plan,
        args.out_dir,
        on_progress=lambda cur, tot, elapsed: print(f"Curve {cur}/{tot} ({elapsed:.2f}s)"),
    )
    report = RunStore.recover(result.run_dir)
    print(
        f"Finished state={result.final_state}, rows={len(report.dataframe)}, dir={result.run_dir}"
    )


if __name__ == "__main__":
    main()
