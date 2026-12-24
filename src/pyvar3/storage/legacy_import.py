"""Explicit-mapping importer for historical PyVAR3 CSV files (no positional inference)."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from pyvar3.exceptions import StorageError
from pyvar3.instruments.flex_parser import _SENTINEL_THRESHOLD

LegacyColumnKind = Literal[
    "set_voltage",
    "reported_voltage",
    "current",
    "voltage",
    "temperature",
]

_VALID_KINDS: frozenset[str] = frozenset(
    {"set_voltage", "reported_voltage", "current", "voltage", "temperature"}
)


@dataclass(frozen=True)
class LegacyCsvInspection:
    """Header-only preview of a historical CSV without guessing electrical roles."""

    path: Path
    columns: tuple[str, ...]
    row_count: int
    sample_rows: tuple[dict[str, str], ...]
    comment_lines: tuple[str, ...]


@dataclass(frozen=True)
class LegacyAxisRoleMapping:
    """Explicit mapping of one CSV column name to a semantic role and quantity kind."""

    column: str
    role: str
    kind: LegacyColumnKind
    unit_scale: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column.strip():
            raise ValueError("LegacyAxisRoleMapping.column must be a non-empty string")
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("LegacyAxisRoleMapping.role must be a non-empty string")
        if self.kind not in _VALID_KINDS:
            raise ValueError(
                f"LegacyAxisRoleMapping.kind must be one of {sorted(_VALID_KINDS)}, "
                f"got {self.kind!r}"
            )
        if (
            isinstance(self.unit_scale, bool)
            or not isinstance(self.unit_scale, (int, float))
            or not math.isfinite(float(self.unit_scale))
            or float(self.unit_scale) <= 0.0
        ):
            raise ValueError(
                f"LegacyAxisRoleMapping.unit_scale must be a finite positive number, "
                f"got {self.unit_scale!r}"
            )


@dataclass(frozen=True)
class LegacyCsvColumnMapping:
    """Complete explicit mapping required before importing a historical CSV."""

    mappings: tuple[LegacyAxisRoleMapping, ...]
    inner_role: str
    outer_roles: tuple[str, ...] = ()
    constant_roles: tuple[str, ...] = ()
    split_on_direction_change: bool = False

    def validate(self, available_columns: tuple[str, ...]) -> None:
        col_set = set(available_columns)
        if not self.mappings:
            raise ValueError("At least one explicit column mapping is required")
        inner = self.inner_role.strip()
        if not inner:
            raise ValueError("inner_role must be a non-empty string")
        outer_clean = [r.strip() for r in self.outer_roles]
        const_clean = [r.strip() for r in self.constant_roles]
        if any(not r for r in outer_clean):
            raise ValueError("outer_roles entries must be non-empty strings")
        if any(not r for r in const_clean):
            raise ValueError("constant_roles entries must be non-empty strings")
        if len(set(outer_clean)) != len(outer_clean):
            raise ValueError(f"Duplicate role in outer_roles: {outer_clean}")
        if len(set(const_clean)) != len(const_clean):
            raise ValueError(f"Duplicate role in constant_roles: {const_clean}")
        if inner in outer_clean or inner in const_clean:
            raise ValueError(f"inner_role {inner!r} cannot also appear in outer/constant roles")
        overlap = set(outer_clean) & set(const_clean)
        if overlap:
            raise ValueError(f"Roles appear in both outer and constant: {sorted(overlap)}")

        seen_cols: set[str] = set()
        seen_targets: set[tuple[str, str]] = set()
        set_voltage_roles: set[str] = set()
        for item in self.mappings:
            if item.column not in col_set:
                raise ValueError(
                    f"Mapped CSV column {item.column!r} does not exist; "
                    f"available: {list(available_columns)}"
                )
            if item.column in seen_cols:
                raise ValueError(f"CSV column {item.column!r} is mapped more than once")
            seen_cols.add(item.column)
            role = item.role.strip()
            target = (role, item.kind)
            if target in seen_targets:
                raise ValueError(
                    f"Duplicate semantic mapping target role={role!r}, kind={item.kind!r}"
                )
            seen_targets.add(target)
            if item.kind == "set_voltage":
                set_voltage_roles.add(role)

        if inner not in set_voltage_roles:
            raise ValueError(
                f"inner_role {inner!r} must have an explicit 'set_voltage' column mapping"
            )
        for role in outer_clean:
            if role not in set_voltage_roles:
                raise ValueError(
                    f"outer_role {role!r} must have an explicit 'set_voltage' column mapping"
                )
        for role in const_clean:
            if role not in set_voltage_roles:
                raise ValueError(
                    f"constant_role {role!r} must have an explicit 'set_voltage' column mapping"
                )
        has_meas = any(m.kind in ("current", "voltage") for m in self.mappings)
        if not has_meas:
            raise ValueError("Map at least one 'current' or 'voltage' measurement column")


@dataclass(frozen=True)
class LegacyImportResult:
    """Semantic DataFrame produced from a historical CSV with honest provenance metadata."""

    dataframe: pd.DataFrame
    metadata: dict[str, object]
    warnings: tuple[str, ...]


def _read_csv_records(
    path: Path,
) -> tuple[tuple[str, ...], list[list[str]], tuple[str, ...]]:
    if not path.is_file():
        raise StorageError(f"CSV file not found: {path}")
    comment_lines: list[str] = []
    data_lines: list[str] = []
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise StorageError(f"Failed to read CSV file {path}: {exc}") from exc
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        if line.lstrip().startswith("#"):
            comment_lines.append(line)
            continue
        data_lines.append(line)
    if not data_lines:
        raise StorageError(f"CSV file contains no header or data rows: {path}")
    rows = list(csv.reader(data_lines))
    header = tuple(h.strip() for h in rows[0])
    if not header or any(not h for h in header):
        raise StorageError(f"CSV header contains empty column name(s): {list(header)}")
    if len(set(header)) != len(header):
        raise StorageError(f"CSV header contains duplicate column name(s): {list(header)}")
    body = rows[1:]
    for idx, row in enumerate(body, start=1):
        if len(row) != len(header):
            raise StorageError(
                f"CSV row {idx} has {len(row)} field(s), expected {len(header)}"
            )
    return header, body, tuple(comment_lines)


def inspect_legacy_csv(
    path: str | Path,
    *,
    sample_limit: int = 5,
) -> LegacyCsvInspection:
    """Return raw CSV column headers and sample rows without inferring electrical roles."""
    csv_path = Path(path)
    header, body, comments = _read_csv_records(csv_path)
    sample_rows = tuple(
        {col: row[idx] for idx, col in enumerate(header)}
        for row in body[: max(0, int(sample_limit))]
    )
    return LegacyCsvInspection(
        path=csv_path,
        columns=header,
        row_count=len(body),
        sample_rows=sample_rows,
        comment_lines=comments,
    )


def _parse_optional_float(raw: str, scale: float) -> tuple[float, str | None]:
    txt = raw.strip()
    if not txt:
        return math.nan, None
    try:
        val = float(txt)
    except ValueError:
        return math.nan, "bad_numeric"
    if not math.isfinite(val):
        return math.nan, "bad_numeric"
    if abs(val) >= _SENTINEL_THRESHOLD:
        return math.nan, "sentinel"
    return val * scale, None


def split_sweep_branches(values: list[float]) -> list[tuple[str, list[int]]]:
    """Split a 1-D commanded sweep into non-overlapping alternating forward/reverse segments.

    Handles repeated turnaround plateaus (e.g. [0, .5, 1, 1, .5, 0] -> 3 fwd / 3 rev) and
    multi-reversal sweeps (e.g. [0, 1, 0, 1, 0] -> fwd/rev/fwd/rev) with zero duplicates.
    """
    n = len(values)
    if n < 3:
        return [("single", list(range(n)))]

    first_dir = 0
    cur_dir = 0
    seg_start = 0
    segments: list[tuple[str, list[int]]] = []
    for i in range(1, n):
        prev_v = values[i - 1]
        cur_v = values[i]
        if not (math.isfinite(prev_v) and math.isfinite(cur_v)):
            continue
        delta = cur_v - prev_v
        if abs(delta) <= 1e-12:
            continue
        step_dir = 1 if delta > 0 else -1
        if first_dir == 0:
            first_dir = step_dir
            cur_dir = step_dir
        elif step_dir != cur_dir:
            plateau_start = i - 1
            while plateau_start > seg_start:
                p_prev = values[plateau_start - 1]
                p_turn = values[i - 1]
                if (
                    math.isfinite(p_prev)
                    and math.isfinite(p_turn)
                    and abs(p_prev - p_turn) <= 1e-12
                ):
                    plateau_start -= 1
                else:
                    break
            split_idx = plateau_start if plateau_start < i - 1 else (i - 1)
            label = "forward" if cur_dir == first_dir else "reverse"
            segments.append((label, list(range(seg_start, split_idx + 1))))
            seg_start = split_idx + 1
            cur_dir = step_dir

    if not segments:
        return [("single", list(range(n)))]
    if seg_start < n:
        label = "forward" if cur_dir == first_dir else "reverse"
        segments.append((label, list(range(seg_start, n))))
    return segments


def import_legacy_csv(
    path: str | Path,
    mapping: LegacyCsvColumnMapping,
) -> LegacyImportResult:
    """Convert a historical CSV using an explicit LegacyCsvColumnMapping.

    Original instrument status flags and compliance indicators are absent in historical CSVs,
    so imported rows are marked ``status_* = 'UNKNOWN'``, ``valid_* = False``, and
    ``is_point_valid = False`` rather than fabricating verified validity.
    """
    csv_path = Path(path)
    header, body, comments = _read_csv_records(csv_path)
    mapping.validate(header)
    col_idx = {col: i for i, col in enumerate(header)}

    bad_numeric_counts: dict[str, int] = {}
    sentinel_counts: dict[str, int] = {}
    parsed_records: list[dict[str, object]] = []
    for row in body:
        rec: dict[str, object] = {}
        for item in mapping.mappings:
            val, issue = _parse_optional_float(row[col_idx[item.column]], float(item.unit_scale))
            if issue == "bad_numeric":
                bad_numeric_counts[item.column] = bad_numeric_counts.get(item.column, 0) + 1
            elif issue == "sentinel":
                sentinel_counts[item.column] = sentinel_counts.get(item.column, 0) + 1
            role = item.role.strip()
            if item.kind == "set_voltage":
                rec[f"set_{role}_V"] = val
            elif item.kind == "reported_voltage":
                rec[f"reported_{role}_V"] = val
            elif item.kind == "current":
                rec[f"meas_{role}_I_A"] = val
                rec[f"status_{role}_I"] = "UNKNOWN"
                rec[f"valid_{role}_I"] = False
                rec[f"comp_{role}_I"] = pd.NA
            elif item.kind == "voltage":
                rec[f"meas_{role}_V_V"] = val
                rec[f"status_{role}_V"] = "UNKNOWN"
                rec[f"valid_{role}_V"] = False
                rec[f"comp_{role}_V"] = pd.NA
            elif item.kind == "temperature":
                rec[f"meas_temp_{role}_K"] = val
                rec[f"temp_{role}_status"] = "UNKNOWN"
                rec[f"temp_{role}_valid"] = False
                rec[f"temp_{role}_alarm_high"] = pd.NA
                rec[f"temp_{role}_alarm_low"] = pd.NA
        parsed_records.append(rec)

    inner_key = f"set_{mapping.inner_role.strip()}_V"
    outer_keys = [f"set_{r.strip()}_V" for r in mapping.outer_roles]

    # Assign deterministic chunk IDs by outer coordinates (and optional shared branch splitter).
    outer_groups: list[list[dict[str, object]]] = []
    prev_outer_sig: tuple[object, ...] | None = None
    for rec in parsed_records:
        outer_sig = tuple(
            ("NAN" if not math.isfinite(float(rec[k])) else round(float(rec[k]), 12))
            for k in outer_keys
        )
        if prev_outer_sig is None or outer_sig != prev_outer_sig:
            outer_groups.append([rec])
            prev_outer_sig = outer_sig
        else:
            outer_groups[-1].append(rec)

    rows_out: list[dict[str, object]] = []
    cur_chunk = 0
    for grp_recs in outer_groups:
        if mapping.split_on_direction_change:
            x_vals = [
                float(r[inner_key]) if isinstance(r.get(inner_key), (int, float)) else math.nan
                for r in grp_recs
            ]
            segments = split_sweep_branches(x_vals)
            for branch_label, idxs in segments:
                for pt_i, rec_i in enumerate(idxs):
                    row_out: dict[str, object] = {
                        "chunk_id": cur_chunk,
                        "point_index": pt_i,
                        "sweep_branch": branch_label,
                        "timestamp_utc": "",
                        "monotonic_s": math.nan,
                        "is_chunk_complete": False,
                        "is_point_valid": False,
                    }
                    row_out.update(grp_recs[rec_i])
                    rows_out.append(row_out)
                cur_chunk += 1
        else:
            # Omit sweep_branch so plotting can derive branches from commanded set_*_V if toggled.
            for pt_i, rec in enumerate(grp_recs):
                row_out = {
                    "chunk_id": cur_chunk,
                    "point_index": pt_i,
                    "timestamp_utc": "",
                    "monotonic_s": math.nan,
                    "is_chunk_complete": False,
                    "is_point_valid": False,
                }
                row_out.update(rec)
                rows_out.append(row_out)
            cur_chunk += 1

    df = pd.DataFrame(rows_out)
    warnings: list[str] = [
        "Historical CSV lacks instrument status/compliance provenance; "
        "points are marked status='UNKNOWN' and valid=False."
    ]
    for col, count in sorted(sentinel_counts.items()):
        warnings.append(
            f"Column {col!r} had {count} FLEX overflow sentinel value(s) "
            "(>=1.99e99 / 199.999E+99) quarantined as NaN."
        )
    for col, count in sorted(bad_numeric_counts.items()):
        warnings.append(
            f"Column {col!r} had {count} non-numeric/non-finite value(s) imported as NaN."
        )

    metadata: dict[str, object] = {
        "provenance": "legacy_csv_import",
        "source_path": str(csv_path),
        "legacy_status_unknown": True,
        "comment_line_count": len(comments),
        "row_count": len(rows_out),
        "inner_role": mapping.inner_role.strip(),
        "outer_roles": [r.strip() for r in mapping.outer_roles],
        "constant_roles": [r.strip() for r in mapping.constant_roles],
        "column_mapping": [
            {
                "column": m.column,
                "role": m.role.strip(),
                "kind": m.kind,
                "unit_scale": float(m.unit_scale),
            }
            for m in mapping.mappings
        ],
    }
    return LegacyImportResult(dataframe=df, metadata=metadata, warnings=tuple(warnings))
