"""Qt-free semantic plot series builder for 2D live curves and optional 3D slices."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

YDisplayMode = Literal["linear", "abs_log"]
BranchKind = Literal["single", "forward", "reverse"]
SignSummary = Literal["positive", "negative", "mixed", "zero", "empty"]


@dataclass(frozen=True)
class SemanticColumns:
    """Semantic columns discovered from a canonical PyVAR3 or legacy-imported DataFrame."""

    x_candidates: tuple[str, ...]
    y_candidates: tuple[str, ...]
    voltage_set_roles: tuple[str, ...]
    temp_channels: tuple[str, ...]
    has_set_temperature: bool


@dataclass(frozen=True)
class PlotSeries:
    """One identified curve family branch with signed values and validity masks preserved."""

    series_id: str
    label: str
    chunk_id: int | None
    outer_coords: dict[str, float]
    set_temperature_k: float | None
    meas_temperature_k: float | None
    branch: BranchKind
    x: np.ndarray
    y_signed: np.ndarray
    y_plot: np.ndarray
    valid_mask: np.ndarray
    compliance_mask: np.ndarray
    status_codes: tuple[str, ...]
    sign_summary: SignSummary
    omitted_zero_count: int
    omitted_invalid_count: int
    omitted_nonfinite_count: int
    compliance_count: int
    legacy_unknown_validity: bool


@dataclass(frozen=True)
class Slice3DDataset:
    """Semantic 3D dataset consumed by the optional Plotly viewer (no positional guessing)."""

    x_col: str
    y_col: str
    z_col: str
    z_axis_label: str
    y_mode: YDisplayMode
    series: tuple[PlotSeries, ...]
    y_values: tuple[np.ndarray, ...]


def discover_semantic_columns(df: pd.DataFrame) -> SemanticColumns:
    """Discover semantic X/Y/slice columns directly from canonical column names."""
    cols = list(df.columns)
    set_v_cols = [c for c in cols if c.startswith("set_") and c.endswith("_V")]
    rep_v_cols = [c for c in cols if c.startswith("reported_") and c.endswith("_V")]
    meas_t_cols = [c for c in cols if c.startswith("meas_temp_") and c.endswith("_K")]
    meas_i_cols = [c for c in cols if c.startswith("meas_") and c.endswith("_I_A")]
    meas_v_cols = [c for c in cols if c.startswith("meas_") and c.endswith("_V_V")]

    x_candidates: list[str] = []
    for c in (*set_v_cols, *rep_v_cols, *meas_t_cols):
        if c not in x_candidates:
            x_candidates.append(c)
    if "set_temperature_K" in cols and "set_temperature_K" not in x_candidates:
        x_candidates.append("set_temperature_K")
    if "point_index" in cols and "point_index" not in x_candidates:
        x_candidates.append("point_index")

    y_candidates = tuple((*meas_i_cols, *meas_v_cols))
    voltage_set_roles = tuple(c[len("set_") : -len("_V")] for c in set_v_cols)
    temp_channels = tuple(c[len("meas_temp_") : -len("_K")] for c in meas_t_cols)
    return SemanticColumns(
        x_candidates=tuple(x_candidates),
        y_candidates=y_candidates,
        voltage_set_roles=voltage_set_roles,
        temp_channels=temp_channels,
        has_set_temperature="set_temperature_K" in cols,
    )


def _meas_suffix_for_col(y_col: str) -> tuple[str, str, str]:
    """Return (role, quantity_letter, unit) for ``meas_<role>_<I|V>_<A|V>``."""
    if not y_col.startswith("meas_"):
        return y_col, "", ""
    parts = y_col.rsplit("_", 2)
    if len(parts) == 3 and parts[1] in ("I", "V") and parts[2] in ("A", "V"):
        role = parts[0][len("meas_") :]
        return role, parts[1], parts[2]
    return y_col[len("meas_") :], "", ""


def y_axis_label(y_col: str, y_mode: YDisplayMode) -> str:
    """Format an honest scientific axis label distinguishing signed Y vs log10(|Y|)."""
    role, qty, unit = _meas_suffix_for_col(y_col)
    if qty and unit:
        if y_mode == "abs_log":
            return f"|{qty}_{role}| ({unit}, log10)"
        return f"{qty}_{role} ({unit})"
    if y_mode == "abs_log":
        return f"|{y_col}| (log10)"
    return y_col


def x_axis_label(x_col: str) -> str:
    if x_col.startswith("set_") and x_col.endswith("_V"):
        role = x_col[len("set_") : -len("_V")]
        return f"V_{role} set (V)"
    if x_col.startswith("reported_") and x_col.endswith("_V"):
        role = x_col[len("reported_") : -len("_V")]
        return f"V_{role} reported (V)"
    if x_col.startswith("meas_temp_") and x_col.endswith("_K"):
        ch = x_col[len("meas_temp_") : -len("_K")]
        return f"T_{ch} (K)"
    if x_col == "set_temperature_K":
        return "T set (K)"
    return x_col


def _companion_cols(y_col: str) -> tuple[str, str, str]:
    role, qty, _ = _meas_suffix_for_col(y_col)
    if qty:
        return f"status_{role}_{qty}", f"valid_{role}_{qty}", f"comp_{role}_{qty}"
    return "", "", ""


def _bool_series(df: pd.DataFrame, col: str, *, default: bool) -> np.ndarray:
    if not col or col not in df.columns:
        return np.full(len(df), default, dtype=bool)
    out = np.empty(len(df), dtype=bool)
    for i, val in enumerate(df[col].tolist()):
        if isinstance(val, (bool, np.bool_)):
            out[i] = bool(val)
        elif val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
            out[i] = False
        else:
            out[i] = bool(val)
    return out


def _status_tuple(df: pd.DataFrame, col: str) -> tuple[str, ...]:
    if not col or col not in df.columns:
        return tuple("UNKNOWN" for _ in range(len(df)))
    out: list[str] = []
    for val in df[col].tolist():
        if val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
            out.append("UNKNOWN")
        else:
            out.append(str(val))
    return tuple(out)


def _split_forward_reverse(x: np.ndarray) -> list[tuple[BranchKind, np.ndarray]]:
    """Split a sweep index array into non-overlapping forward/reverse branches."""
    n = len(x)
    if n < 3:
        return [("single", np.arange(n, dtype=int))]
    first_dir = 0
    split_idx: int | None = None
    for i in range(1, n):
        if not (math.isfinite(float(x[i - 1])) and math.isfinite(float(x[i]))):
            continue
        delta = float(x[i] - x[i - 1])
        if abs(delta) <= 1e-12:
            continue
        cur_dir = 1 if delta > 0 else -1
        if first_dir == 0:
            first_dir = cur_dir
        elif cur_dir != first_dir:
            # Find the start of any repeated turnaround plateau (e.g. [0,.5,1,1,.5,0]).
            plateau_start = i - 1
            while plateau_start > 0:
                prev_v = float(x[plateau_start - 1])
                turn_v = float(x[i - 1])
                if (
                    math.isfinite(prev_v)
                    and math.isfinite(turn_v)
                    and abs(prev_v - turn_v) <= 1e-12
                ):
                    plateau_start -= 1
                else:
                    break
            if plateau_start < i - 1:
                # Split cleanly between the repeated peak vertices: 0..p vs p+1..n-1.
                split_idx = plateau_start
            else:
                split_idx = i - 1
            break
    if split_idx is None or split_idx < 0 or split_idx >= n - 1:
        return [("single", np.arange(n, dtype=int))]
    fwd = np.arange(0, split_idx + 1, dtype=int)
    rev = np.arange(split_idx + 1, n, dtype=int)
    return [("forward", fwd), ("reverse", rev)]


def _branch_slices(grp: pd.DataFrame, x_col: str) -> list[tuple[BranchKind, np.ndarray]]:
    """Resolve acquisition branch identity independent of display X axis."""
    if "sweep_branch" in grp.columns:
        raw_vals = [str(v).strip().lower() for v in grp["sweep_branch"].tolist()]
        allowed = {"single", "forward", "reverse"}
        if raw_vals and all(v in allowed for v in raw_vals):
            out: list[tuple[BranchKind, np.ndarray]] = []
            seen: list[BranchKind] = []
            for v in raw_vals:
                bk: BranchKind = v  # type: ignore[assignment]
                if bk not in seen:
                    seen.append(bk)
            for bk in seen:
                idxs = np.array([i for i, v in enumerate(raw_vals) if v == bk], dtype=int)
                out.append((bk, idxs))
            return out

    # Prefer the acquisition swept voltage axis over display axes like point_index or T.
    candidates: list[str] = []
    if x_col.startswith("set_") and x_col.endswith("_V") and x_col in grp.columns:
        candidates.append(x_col)
    for col in grp.columns:
        if col.startswith("set_") and col.endswith("_V") and col not in candidates:
            candidates.append(col)
    for col in candidates:
        arr = pd.to_numeric(grp[col], errors="coerce").to_numpy(dtype=float)
        splits = _split_forward_reverse(arr)
        if len(splits) > 1:
            return splits
    if x_col in grp.columns and x_col != "point_index":
        arr = pd.to_numeric(grp[x_col], errors="coerce").to_numpy(dtype=float)
        return _split_forward_reverse(arr)
    return [("single", np.arange(len(grp), dtype=int))]


def _summarize_sign(vals: np.ndarray, usable_mask: np.ndarray) -> SignSummary:
    usable = vals[usable_mask & np.isfinite(vals)]
    if usable.size == 0:
        return "empty"
    has_pos = bool(np.any(usable > 0))
    has_neg = bool(np.any(usable < 0))
    if has_pos and has_neg:
        return "mixed"
    if has_pos:
        return "positive"
    if has_neg:
        return "negative"
    return "zero"


def _row_scalar_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _detect_outer_roles(df: pd.DataFrame, x_col: str) -> list[str]:
    x_role = ""
    if x_col.startswith("set_") and x_col.endswith("_V"):
        x_role = x_col[len("set_") : -len("_V")]
    elif x_col.startswith("reported_") and x_col.endswith("_V"):
        x_role = x_col[len("reported_") : -len("_V")]
    roles: list[str] = []
    for col in df.columns:
        if not (col.startswith("set_") and col.endswith("_V")):
            continue
        role = col[len("set_") : -len("_V")]
        if role == x_role:
            continue
        uniq = df[col].dropna().unique()
        if len(uniq) > 1:
            roles.append(role)
    return roles


def _coord_matches(actual: float | None, target: float | None) -> bool:
    if target is None:
        return True
    if actual is None:
        return False
    return abs(actual - target) <= 1e-9


def build_plot_series(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    y_mode: YDisplayMode = "linear",
    separate_branches: bool = True,
    include_legacy_unknown: bool = False,
    chunk_filter: set[int] | None = None,
    outer_filters: dict[str, set[float]] | None = None,
    temp_filter: set[float] | None = None,
    branch_filter: set[BranchKind] | None = None,
) -> tuple[PlotSeries, ...]:
    """Build semantic PlotSeries strictly preserving signs, NaN breaks, and validity flags.

    In ``abs_log`` mode, ``y_plot`` stores ``log10(|y_signed|)`` strictly for finite valid
    non-zero points and ``NaN`` elsewhere (no silent zero-clamping).
    """
    if df.empty:
        return ()
    if x_col not in df.columns or y_col not in df.columns:
        return ()
    if y_mode not in ("linear", "abs_log"):
        raise ValueError(f"Unsupported y_mode {y_mode!r}; expected 'linear' or 'abs_log'")

    status_col, valid_col, comp_col = _companion_cols(y_col)
    outer_roles = _detect_outer_roles(df, x_col)
    has_chunk_id = "chunk_id" in df.columns
    has_set_t = "set_temperature_K" in df.columns
    temp_meas_cols = [c for c in df.columns if c.startswith("meas_temp_") and c.endswith("_K")]

    # Group rows preserving insertion order per chunk_id (or whole frame if absent).
    if has_chunk_id:
        groups = [
            (int(cid), grp)
            for cid, grp in df.groupby("chunk_id", sort=False, dropna=False)
        ]
    else:
        groups = [(None, df)]

    result: list[PlotSeries] = []
    for cid, grp in groups:
        if chunk_filter is not None and (cid is None or cid not in chunk_filter):
            continue
        if "point_index" in grp.columns:
            grp = grp.sort_values("point_index", kind="stable")

        first_row = grp.iloc[0]
        outer_coords: dict[str, float] = {}
        for role in outer_roles:
            fv = _row_scalar_float(first_row.get(f"set_{role}_V"))
            if fv is not None:
                outer_coords[role] = fv

        if outer_filters:
            skip = False
            for role, allowed in outer_filters.items():
                if not allowed:
                    skip = True
                    break
                actual = _row_scalar_float(first_row.get(f"set_{role}_V"))
                if not any(_coord_matches(actual, t) for t in allowed):
                    skip = True
                    break
            if skip:
                continue

        set_t = _row_scalar_float(first_row.get("set_temperature_K")) if has_set_t else None
        if temp_filter is not None:
            if not temp_filter or not any(_coord_matches(set_t, t) for t in temp_filter):
                continue

        meas_t: float | None = None
        if temp_meas_cols:
            vals = pd.to_numeric(grp[temp_meas_cols[0]], errors="coerce").to_numpy(dtype=float)
            finite_t = vals[np.isfinite(vals)]
            if finite_t.size > 0:
                meas_t = float(np.median(finite_t))

        x_all = pd.to_numeric(grp[x_col], errors="coerce").to_numpy(dtype=float)
        y_all = pd.to_numeric(grp[y_col], errors="coerce").to_numpy(dtype=float)
        ch_valid_all = _bool_series(grp, valid_col, default=False)
        pt_valid_all = (
            _bool_series(grp, "is_point_valid", default=True)
            if "is_point_valid" in grp.columns
            else np.ones(len(grp), dtype=bool)
        )
        comp_all = _bool_series(grp, comp_col, default=False)
        status_all = _status_tuple(grp, status_col)
        legacy_unknown = all(s == "UNKNOWN" for s in status_all) and not bool(
            np.any(ch_valid_all)
        )
        valid_all = ch_valid_all if legacy_unknown else (ch_valid_all & pt_valid_all)

        branches = (
            _branch_slices(grp, x_col)
            if separate_branches
            else [("single", np.arange(len(x_all), dtype=int))]
        )
        for branch, idxs in branches:
            if branch_filter is not None and branch not in branch_filter:
                continue
            bx = x_all[idxs]
            by = y_all[idxs]
            bvalid = valid_all[idxs]
            bcomp = comp_all[idxs]
            bstatus = tuple(status_all[int(i)] for i in idxs)

            # Treat legacy UNKNOWN validity strictly unless caller opted in explicitly.
            allowed_valid = (
                np.ones(len(by), dtype=bool)
                if (include_legacy_unknown and legacy_unknown)
                else bvalid
            )
            finite_y = np.isfinite(by)
            finite_x = np.isfinite(bx)
            usable = finite_x & finite_y & allowed_valid

            omitted_nonfinite = int(np.sum(~finite_y))
            omitted_invalid = int(np.sum(finite_y & ~allowed_valid))
            comp_count = int(np.sum(bcomp))

            if y_mode == "abs_log":
                nonzero = by != 0.0
                omitted_zero = int(np.sum(usable & ~nonzero))
                plottable = usable & nonzero
                y_plot = np.full(len(by), np.nan, dtype=float)
                y_plot[plottable] = np.log10(np.abs(by[plottable]))
            else:
                omitted_zero = 0
                y_plot = np.full(len(by), np.nan, dtype=float)
                y_plot[usable] = by[usable]

            sign_summary = _summarize_sign(by, usable)
            label_parts: list[str] = []
            if cid is not None:
                label_parts.append(f"#{cid}")
            for role, val in outer_coords.items():
                label_parts.append(f"{role}={val:g} V")
            if set_t is not None:
                label_parts.append(f"T={set_t:g} K")
            elif meas_t is not None:
                label_parts.append(f"T≈{meas_t:.1f} K")
            if branch != "single":
                label_parts.append("fwd" if branch == "forward" else "rev")
            if legacy_unknown:
                label_parts.append("legacy")
            label = " · ".join(label_parts) if label_parts else y_col
            sid = (
                f"{cid if cid is not None else 'all'}:"
                f"{','.join(f'{k}={v:.6g}' for k, v in sorted(outer_coords.items()))}:"
                f"{'none' if set_t is None else f'{set_t:.6g}'}:{branch}"
            )
            result.append(
                PlotSeries(
                    series_id=sid,
                    label=label,
                    chunk_id=cid,
                    outer_coords=outer_coords,
                    set_temperature_k=set_t,
                    meas_temperature_k=meas_t,
                    branch=branch,
                    x=bx,
                    y_signed=by,
                    y_plot=y_plot,
                    valid_mask=bvalid,
                    compliance_mask=bcomp,
                    status_codes=bstatus,
                    sign_summary=sign_summary,
                    omitted_zero_count=omitted_zero,
                    omitted_invalid_count=omitted_invalid,
                    omitted_nonfinite_count=omitted_nonfinite,
                    compliance_count=comp_count,
                    legacy_unknown_validity=legacy_unknown,
                )
            )
    return tuple(result)


def build_3d_dataset(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    z_col: str,
    y_mode: YDisplayMode = "linear",
    separate_branches: bool = True,
    include_legacy_unknown: bool = False,
) -> Slice3DDataset:
    """Build a semantic 3D curve-family dataset sharing validity rules with 2D plotting."""
    if df.empty or y_col not in df.columns:
        return Slice3DDataset(
            x_col=x_col,
            y_col=y_col,
            z_col=z_col,
            z_axis_label=y_axis_label(z_col, y_mode),
            y_mode=y_mode,
            series=(),
            y_values=(),
        )
    series = build_plot_series(
        df,
        x_col=x_col,
        y_col=z_col,
        y_mode=y_mode,
        separate_branches=separate_branches,
        include_legacy_unknown=include_legacy_unknown,
    )
    y_arrays: list[np.ndarray] = []
    has_chunk = "chunk_id" in df.columns
    for s in series:
        if has_chunk and s.chunk_id is not None:
            grp = df[df["chunk_id"] == s.chunk_id]
            if "point_index" in grp.columns:
                grp = grp.sort_values("point_index", kind="stable")
        else:
            grp = df
        vals = pd.to_numeric(grp[y_col], errors="coerce").to_numpy(dtype=float)
        if s.branch == "single" or len(vals) == len(s.x):
            y_arrays.append(vals[: len(s.x)])
        else:
            # Align branch slice lengths using the same acquisition branch splitter.
            matched = dict(_branch_slices(grp, x_col)).get(s.branch)
            y_arrays.append(vals[matched] if matched is not None else vals[: len(s.x)])
    return Slice3DDataset(
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        z_axis_label=y_axis_label(z_col, y_mode),
        y_mode=y_mode,
        series=series,
        y_values=tuple(y_arrays),
    )
