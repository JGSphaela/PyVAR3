"""Derivative CSV exporters decoupled from RunStore acquisition durability (Issue #7)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

from pyvar3.exceptions import StorageError
from pyvar3.storage.run_store import (
    RunStore,
    _atomic_write_text,
    reconstruct_legacy_point_validity,
)


def _serialize_derivative_csv_body(df: pd.DataFrame) -> str:
    """Serialize DataFrame to CSV while double-quoting ``#`` fields for comment='#' readers."""
    csv_body = df.to_csv(index=False, lineterminator="\n")
    if "#" not in csv_body:
        return csv_body
    out = io.StringIO()
    for row in csv.reader(io.StringIO(csv_body)):
        for idx, cell in enumerate(row):
            if idx:
                out.write(",")
            if any(ch in cell for ch in ("#", ",", '"', "\n", "\r")):
                out.write('"' + cell.replace('"', '""') + '"')
            else:
                out.write(cell)
        out.write("\n")
    return out.getvalue()


def export_derivative_csv(
    run_dir: str | Path,
    destination: str | Path,
    *,
    include_invalid: bool = True,
    allow_unverified_legacy_validity: bool = False,
) -> Path:
    """Export a recovered RunStore dataset into a self-contained CSV with JSON metadata headers."""
    run_root = Path(run_dir).resolve()
    dest = Path(destination)
    dest_abs = dest.resolve()
    if dest_abs == run_root or run_root in dest_abs.parents:
        raise StorageError(
            f"Refusing to write derivative export inside source RunStore directory "
            f"{run_root}: {dest_abs}"
        )

    report = RunStore.recover(run_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)

    df = report.dataframe.copy()
    manifest = report.manifest
    status = report.status
    if not include_invalid and not df.empty:
        valid_cols = [c for c in df.columns if c.startswith("valid_")]
        temp_valid_cols = [
            c for c in df.columns if c.startswith("temp_") and c.endswith("_valid")
        ]
        temp_alarm_cols = [
            c
            for c in df.columns
            if c.startswith("temp_") and c.endswith(("_alarm_high", "_alarm_low"))
        ]
        has_drift_ok = "thermal_drift_ok" in df.columns
        has_stab = "thermal_stabilized" in df.columns
        has_pt_valid = "is_point_valid" in df.columns
        th_raw = manifest.get("thermal") if isinstance(manifest.get("thermal"), dict) else None
        req_raw = manifest.get("requested_plan")
        req_th = (
            req_raw.get("thermal")
            if isinstance(req_raw, dict) and isinstance(req_raw.get("thermal"), dict)
            else None
        )
        th_channels: list[str] = []
        for c in temp_valid_cols:
            ch = c[len("temp_") : -len("_valid")]
            if ch and ch not in th_channels:
                th_channels.append(ch)
        for src_th in (th_raw, req_th):
            raw_chs = src_th.get("monitor_channels") if isinstance(src_th, dict) else None
            if isinstance(raw_chs, list):
                for ch in raw_chs:
                    if isinstance(ch, str) and ch not in th_channels:
                        th_channels.append(ch)
        missing_alarm_cols = any(
            f"temp_{ch}_alarm_high" not in df.columns
            or f"temp_{ch}_alarm_low" not in df.columns
            for ch in th_channels
        )
        needs_reconstruct = (not has_pt_valid) or bool(df["is_point_valid"].isna().any())
        legacy_pt_valid = reconstruct_legacy_point_validity(report) if needs_reconstruct else None
        if (
            has_pt_valid
            or legacy_pt_valid is not None
            or valid_cols
            or temp_valid_cols
            or temp_alarm_cols
            or has_drift_ok
            or missing_alarm_cols
        ):
            if legacy_pt_valid is not None:
                mask = legacy_pt_valid.fillna(bool(allow_unverified_legacy_validity)).astype(bool)
            elif has_pt_valid:
                mask = df["is_point_valid"].fillna(False).astype(bool)
            else:
                mask = pd.Series(True, index=df.index, dtype=bool)
            if valid_cols:
                mask = mask & df[valid_cols].fillna(False).astype(bool).all(axis=1)
            if temp_valid_cols:
                mask = mask & df[temp_valid_cols].fillna(False).astype(bool).all(axis=1)
            if temp_alarm_cols:
                # Known True alarms always fail; unknown (NA) alarms fail closed by default.
                alarm_hit_known = df[temp_alarm_cols].fillna(False).astype(bool).any(axis=1)
                alarm_unknown = df[temp_alarm_cols].isna().any(axis=1)
                mask = mask & (~alarm_hit_known)
                if not allow_unverified_legacy_validity:
                    mask = mask & (~alarm_unknown)
            if missing_alarm_cols and not allow_unverified_legacy_validity:
                mask = pd.Series(False, index=df.index, dtype=bool)
            if has_drift_ok:
                mask = mask & df["thermal_drift_ok"].fillna(False).astype(bool)
            th_mode = (
                th_raw.get("mode")
                if th_raw is not None
                else (req_th.get("mode") if req_th is not None else None)
            )
            if th_mode == "controlled_sweep" and has_stab:
                mask = mask & df["thermal_stabilized"].fillna(False).astype(bool)
            df = df.loc[mask].copy()

    eff_raw = manifest.get("effective_plan")
    eff_plan = eff_raw if isinstance(eff_raw, dict) else {}
    inv_raw = manifest.get("inventory")
    inv_meta = inv_raw if isinstance(inv_raw, dict) else {}
    header_meta = {
        "run_id": manifest.get("run_id"),
        "schema_version": manifest.get("schema_version"),
        "created_utc": manifest.get("created_utc") if report.manifest_valid else None,
        "state": status.get("state") if report.status_valid else "UNVERIFIED",
        "status_verified": report.status_valid,
        "unverified_status_state": None if report.status_valid else status.get("state"),
        "manifest_verified": report.manifest_valid,
        "instrument_family": eff_plan.get("instrument_family") if report.manifest_valid else None,
        "model": inv_meta.get("model") if report.manifest_valid else None,
        "firmware": inv_meta.get("firmware") if report.manifest_valid else None,
        "units": manifest.get("units") if report.manifest_valid else None,
        "integrity_clean": report.is_clean,
        "integrity_errors": list(report.integrity_errors),
    }
    if report.manifest_valid and isinstance(manifest.get("thermal"), dict):
        header_meta["thermal"] = manifest["thermal"]
    if report.manifest_valid and isinstance(manifest.get("execution_provenance"), dict):
        header_meta["execution_provenance"] = dict(manifest["execution_provenance"])

    lines = [
        "# PyVAR3 v2 Derivative Export",
        f"# manifest: {json.dumps(header_meta, ensure_ascii=False)}",
        "# effective_plan: "
        + json.dumps(eff_plan if report.manifest_valid else None, ensure_ascii=False),
    ]
    csv_body = _serialize_derivative_csv_body(df)
    _atomic_write_text(dest, "\n".join(lines) + "\n" + csv_body)
    return dest


def read_derivative_csv(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read a derivative CSV file, parsing leading ``#`` metadata lines without stripping ``#``."""
    raw_lines = Path(path).read_bytes().decode("utf-8").splitlines(keepends=True)
    metadata: dict[str, Any] = {}
    body_start = 0
    for idx, line in enumerate(raw_lines):
        if line.startswith("#"):
            body_start = idx + 1
            stripped = line.rstrip("\r\n")
            if stripped.startswith("# manifest:"):
                payload = json.loads(stripped[len("# manifest:") :].strip())
                if isinstance(payload, dict):
                    metadata.update(payload)
            elif stripped.startswith("# effective_plan:"):
                metadata["effective_plan"] = json.loads(
                    stripped[len("# effective_plan:") :].strip()
                )
        else:
            break

    body_text = "".join(raw_lines[body_start:])
    if not body_text.strip():
        return pd.DataFrame(), metadata

    header_row = next(csv.reader([raw_lines[body_start].rstrip("\r\n")]), [])
    status_dtypes: dict[str, Any] = {}
    for col in header_row:
        if col.startswith("status_") or (
            col.startswith("temp_") and (col.endswith("_status") or col.endswith("_utc"))
        ):
            status_dtypes[col] = str
        elif col.startswith("temp_") and col.endswith(("_alarm_high", "_alarm_low")):
            status_dtypes[col] = "boolean"
    df = pd.read_csv(io.StringIO(body_text), dtype=status_dtypes)
    return df, metadata
