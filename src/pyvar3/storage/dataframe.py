"""Shared DataFrame assembly from parsed FLEX sweeps and compiled plans."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import pandas as pd

from pyvar3.instruments.flex_parser import ParsedSweepResult

if TYPE_CHECKING:
    from pyvar3.experiment.compiler import CompiledExperimentPlan, CurvePointSet


def build_chunk_dataframe(
    chunk_id: int,
    curve: CurvePointSet,
    compiled: CompiledExperimentPlan,
    parsed: ParsedSweepResult,
    *,
    monotonic_s: float,
    timestamp_utc: str,
) -> pd.DataFrame:
    """Convert ParsedSweepResult into a scientifically explicit DataFrame.

    Commanded coordinates (`set_<role>_V`) and measured quantities (`meas_<role>_*`)
    are strictly separate columns; commanded voltages NEVER overwrite measured voltages.
    """
    inner_role = compiled.plan.inner_sweep.role
    inner_grid = compiled.inner_grid_v
    meas_terms = [t for t in compiled.plan.terminals if t.measure_current or t.measure_voltage]
    ts_enabled = compiled.plan.acquisition.timestamps_enabled

    rows: list[dict[str, Any]] = []
    for p in parsed.points:
        cmd_inner_v = p.source_value
        if cmd_inner_v is None and 0 <= p.point_index < len(inner_grid):
            cmd_inner_v = inner_grid[p.point_index]

        row: dict[str, Any] = {
            "chunk_id": chunk_id,
            "point_index": p.point_index,
            "timestamp_utc": timestamp_utc,
            "monotonic_s": monotonic_s,
            "is_chunk_complete": parsed.is_complete and p.is_complete,
            f"set_{inner_role}_V": cmd_inner_v if cmd_inner_v is not None else math.nan,
        }
        for role, val in curve.outer_coords.items():
            row[f"set_{role}_V"] = val
        for role, val in curve.constant_biases.items():
            row[f"set_{role}_V"] = val

        for term in meas_terms:
            role = term.role
            slot = term.slot
            suffix = "V" if term.measure_voltage else "I"
            unit_suffix = "V" if term.measure_voltage else "A"
            tok = p.measurements.get(slot)
            if tok is not None:
                row[f"meas_{role}_{suffix}_{unit_suffix}"] = tok.numeric_value
                row[f"status_{role}_{suffix}"] = tok.status_code
                row[f"valid_{role}_{suffix}"] = tok.is_valid
                row[f"comp_{role}_{suffix}"] = tok.compliance_hit
            else:
                row[f"meas_{role}_{suffix}_{unit_suffix}"] = math.nan
                row[f"status_{role}_{suffix}"] = "MISSING"
                row[f"valid_{role}_{suffix}"] = False
                row[f"comp_{role}_{suffix}"] = False

            if ts_enabled:
                t_tok = p.timestamps.get(slot)
                row[f"meas_{role}_t_s"] = t_tok.numeric_value if t_tok else math.nan

        rows.append(row)

    if not rows:
        cols = [
            "chunk_id",
            "point_index",
            "timestamp_utc",
            "monotonic_s",
            "is_chunk_complete",
            f"set_{inner_role}_V",
        ]
        cols.extend(f"set_{r}_V" for r in curve.outer_coords)
        cols.extend(f"set_{r}_V" for r in curve.constant_biases)
        for term in meas_terms:
            suffix = "V" if term.measure_voltage else "I"
            unit_suffix = "V" if term.measure_voltage else "A"
            cols.extend(
                [
                    f"meas_{term.role}_{suffix}_{unit_suffix}",
                    f"status_{term.role}_{suffix}",
                    f"valid_{term.role}_{suffix}",
                    f"comp_{term.role}_{suffix}",
                ]
            )
            if ts_enabled:
                cols.append(f"meas_{term.role}_t_s")
        return pd.DataFrame(columns=cols)

    return pd.DataFrame(rows)
