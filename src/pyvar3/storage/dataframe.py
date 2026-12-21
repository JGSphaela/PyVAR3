"""Shared DataFrame assembly from parsed FLEX sweeps and compiled plans."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence

import pandas as pd

from pyvar3.instruments.flex_parser import ParsedSweepResult, StatusFlag

if TYPE_CHECKING:
    from pyvar3.experiment.compiler import CompiledExperimentPlan, CurvePointSet
    from pyvar3.experiment.plan import TerminalMapping


def _thermal_row_fields(
    thermal_channels: Sequence[str],
    thermal_context: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build deterministic thermal DataFrame columns from an immutable chunk context dict."""
    if not thermal_channels:
        return {}
    ctx = thermal_context if isinstance(thermal_context, dict) else {}
    sp = ctx.get("set_temperature_k")
    out: dict[str, Any] = {
        "set_temperature_K": (
            float(sp)
            if sp is not None and not isinstance(sp, bool) and isinstance(sp, (int, float))
            else math.nan
        )
    }
    readings = ctx.get("readings")
    rd_map = readings if isinstance(readings, dict) else {}
    for ch in thermal_channels:
        r = rd_map.get(ch)
        if isinstance(r, dict):
            tv = r.get("temperature_k")
            out[f"meas_temp_{ch}_K"] = (
                float(tv)
                if tv is not None and not isinstance(tv, bool) and isinstance(tv, (int, float))
                else math.nan
            )
            st_raw = r.get("status_code")
            out[f"temp_{ch}_status"] = str(st_raw) if st_raw is not None else "MISSING"
            out[f"temp_{ch}_valid"] = bool(r.get("is_valid", False))
            al_hi_raw = r.get("alarm_high")
            al_lo_raw = r.get("alarm_low")
            out[f"temp_{ch}_alarm_high"] = al_hi_raw if isinstance(al_hi_raw, bool) else pd.NA
            out[f"temp_{ch}_alarm_low"] = al_lo_raw if isinstance(al_lo_raw, bool) else pd.NA
            age_raw = r.get("age_s")
            out[f"temp_{ch}_age_s"] = (
                float(age_raw)
                if age_raw is not None
                and not isinstance(age_raw, bool)
                and isinstance(age_raw, (int, float))
                else math.nan
            )
            utc_raw = r.get("timestamp_utc")
            out[f"temp_{ch}_utc"] = str(utc_raw) if utc_raw is not None else ""
            mono_raw = r.get("monotonic_s")
            out[f"temp_{ch}_monotonic_s"] = (
                float(mono_raw)
                if mono_raw is not None
                and not isinstance(mono_raw, bool)
                and isinstance(mono_raw, (int, float))
                else math.nan
            )
        else:
            out[f"meas_temp_{ch}_K"] = math.nan
            out[f"temp_{ch}_status"] = "MISSING"
            out[f"temp_{ch}_valid"] = False
            out[f"temp_{ch}_alarm_high"] = pd.NA
            out[f"temp_{ch}_alarm_low"] = pd.NA
            out[f"temp_{ch}_age_s"] = math.nan
            out[f"temp_{ch}_utc"] = ""
            out[f"temp_{ch}_monotonic_s"] = math.nan

    htr = ctx.get("heater_output_pct")
    out["heater_output_pct"] = (
        float(htr)
        if htr is not None and not isinstance(htr, bool) and isinstance(htr, (int, float))
        else math.nan
    )
    out["thermal_stabilized"] = bool(ctx.get("thermal_stabilized", False))
    out["thermal_drift_ok"] = bool(ctx.get("thermal_drift_ok", False))
    return out


def _thermal_column_names(thermal_channels: Sequence[str]) -> list[str]:
    if not thermal_channels:
        return []
    cols = ["set_temperature_K"]
    for ch in thermal_channels:
        cols.extend(
            [
                f"meas_temp_{ch}_K",
                f"temp_{ch}_status",
                f"temp_{ch}_valid",
                f"temp_{ch}_alarm_high",
                f"temp_{ch}_alarm_low",
                f"temp_{ch}_age_s",
                f"temp_{ch}_utc",
                f"temp_{ch}_monotonic_s",
            ]
        )
    cols.extend(["heater_output_pct", "thermal_stabilized", "thermal_drift_ok"])
    return cols


def build_chunk_dataframe_from_spec(
    *,
    chunk_id: int,
    inner_role: str,
    inner_grid: tuple[float, ...],
    meas_terms: Sequence[TerminalMapping],
    timestamps_enabled: bool,
    outer_coords: dict[str, float],
    constant_biases: dict[str, float],
    parsed: ParsedSweepResult,
    monotonic_s: float,
    timestamp_utc: str,
    thermal_channels: Sequence[str] = (),
    thermal_context: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Convert ParsedSweepResult into a scientifically explicit DataFrame."""
    thermal_fields = _thermal_row_fields(thermal_channels, thermal_context)
    rows: list[dict[str, Any]] = []
    for p in parsed.points:
        cmd_inner_v = (
            inner_grid[p.point_index] if 0 <= p.point_index < len(inner_grid) else math.nan
        )
        reported_inner_v = p.source_value if p.source_value is not None else math.nan

        row: dict[str, Any] = {
            "chunk_id": chunk_id,
            "point_index": p.point_index,
            "timestamp_utc": timestamp_utc,
            "monotonic_s": monotonic_s,
            "is_chunk_complete": parsed.is_complete and p.is_complete,
            "is_point_valid": bool(p.is_complete and 0 <= p.point_index < len(inner_grid)),
            f"set_{inner_role}_V": cmd_inner_v,
            f"reported_{inner_role}_V": reported_inner_v,
        }
        for role, val in outer_coords.items():
            row[f"set_{role}_V"] = val
        for role, val in constant_biases.items():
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

            if timestamps_enabled:
                t_tok = p.timestamps.get(slot)
                ts_ok = bool(
                    t_tok is not None
                    and t_tok.is_valid
                    and t_tok.status_flags == StatusFlag.NONE
                    and math.isfinite(t_tok.numeric_value)
                    and t_tok.numeric_value >= 0.0
                )
                row[f"meas_{role}_t_s"] = t_tok.numeric_value if (t_tok and ts_ok) else math.nan

        if thermal_fields:
            row.update(thermal_fields)
        rows.append(row)

    if not rows:
        cols = [
            "chunk_id",
            "point_index",
            "timestamp_utc",
            "monotonic_s",
            "is_chunk_complete",
            "is_point_valid",
            f"set_{inner_role}_V",
            f"reported_{inner_role}_V",
        ]
        cols.extend(f"set_{r}_V" for r in outer_coords)
        cols.extend(f"set_{r}_V" for r in constant_biases)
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
            if timestamps_enabled:
                cols.append(f"meas_{term.role}_t_s")
        cols.extend(_thermal_column_names(thermal_channels))
        empty_df = pd.DataFrame(columns=cols)
        for col in cols:
            if col.startswith("temp_") and col.endswith(("_alarm_high", "_alarm_low")):
                empty_df[col] = empty_df[col].astype("boolean")
        return empty_df

    df = pd.DataFrame(rows)
    for col in df.columns:
        if col.startswith("temp_") and col.endswith(("_alarm_high", "_alarm_low")):
            df[col] = df[col].astype("boolean")
    return df


def build_chunk_dataframe(
    chunk_id: int,
    curve: CurvePointSet,
    compiled: CompiledExperimentPlan,
    parsed: ParsedSweepResult,
    *,
    monotonic_s: float,
    timestamp_utc: str,
    thermal_context: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Convert ParsedSweepResult into a scientifically explicit DataFrame.

    Commanded coordinates (`set_<role>_V`), instrument-returned source coordinates
    (`reported_<inner_role>_V`), and measured quantities (`meas_<role>_*`) are strictly
    separate columns and never overwrite one another.
    """
    meas_terms = [t for t in compiled.plan.terminals if t.measure_current or t.measure_voltage]
    thermal_channels: Sequence[str] = (
        compiled.plan.thermal.monitor_channels if compiled.plan.thermal is not None else ()
    )
    return build_chunk_dataframe_from_spec(
        chunk_id=chunk_id,
        inner_role=compiled.plan.inner_sweep.role,
        inner_grid=compiled.inner_grid_v,
        meas_terms=meas_terms,
        timestamps_enabled=compiled.plan.acquisition.timestamps_enabled,
        outer_coords=curve.outer_coords,
        constant_biases=curve.constant_biases,
        parsed=parsed,
        monotonic_s=monotonic_s,
        timestamp_utc=timestamp_utc,
        thermal_channels=thermal_channels,
        thermal_context=thermal_context,
    )
