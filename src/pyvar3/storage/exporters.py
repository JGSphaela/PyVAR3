"""Derivative CSV exporters decoupled from RunStore acquisition durability (Issue #7)."""

from __future__ import annotations

import json
from pathlib import Path

from pyvar3.exceptions import StorageError
from pyvar3.storage.run_store import RunStore, _atomic_write_text


def export_derivative_csv(
    run_dir: str | Path,
    destination: str | Path,
    *,
    include_invalid: bool = True,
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
    if not include_invalid and not df.empty:
        valid_cols = [c for c in df.columns if c.startswith("valid_")]
        if valid_cols:
            mask = df[valid_cols].all(axis=1)
            df = df.loc[mask].copy()

    manifest = report.manifest
    status = report.status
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

    lines = [
        "# PyVAR3 v2 Derivative Export",
        f"# manifest: {json.dumps(header_meta, ensure_ascii=False)}",
        "# effective_plan: "
        + json.dumps(eff_plan if report.manifest_valid else None, ensure_ascii=False),
    ]
    csv_body = df.to_csv(index=False, lineterminator="\n")
    _atomic_write_text(dest, "\n".join(lines) + "\n" + csv_body)
    return dest
