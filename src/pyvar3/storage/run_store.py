"""Durable per-run chunk store, atomic checkpoints, and crash recovery (Issue #7)."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import itertools
import json
import math
import os
import re
import subprocess
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd

import pyvar3
from pyvar3.exceptions import StorageError
from pyvar3.experiment.compiler import CompiledExperimentPlan
from pyvar3.experiment.plan import (
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import MainframeInventory, SweepMode
from pyvar3.instruments.flex_parser import (
    ExpectedSweepSchema,
    ParsedSweepResult,
    default_source_grid_tolerance_v,
    parse_sweep_response,
)
from pyvar3.instruments.safety import ShutdownReport, _fsync_directory
from pyvar3.storage.dataframe import build_chunk_dataframe_from_spec


@dataclass(frozen=True)
class SweepChunk:
    """One streamed inner sweep execution with coordinates, raw payload, and DataFrame."""

    chunk_id: int
    outer_coords: dict[str, float]
    constant_biases: dict[str, float]
    parsed: ParsedSweepResult
    dataframe: pd.DataFrame
    started_utc: str
    completed_utc: str
    monotonic_s: float


@dataclass(frozen=True)
class ChunkReceipt:
    """Durable commit confirmation returned by RunStore.commit_chunk()."""

    chunk_id: int
    row_count: int
    is_complete: bool
    raw_file: str
    raw_sha256: str
    committed_utc: str


@dataclass(frozen=True)
class RecoveryReport:
    """Result of loading and validating an existing RunStore directory."""

    run_dir: Path
    manifest: dict[str, Any]
    status: dict[str, Any]
    committed_chunks: tuple[dict[str, Any], ...]
    dataframe: pd.DataFrame
    integrity_errors: tuple[str, ...] = field(default_factory=tuple)
    status_valid: bool = True

    @property
    def is_clean(self) -> bool:
        return len(self.integrity_errors) == 0


_VALID_STATUS_STATES = frozenset(
    {"RUNNING", "COMPLETED", "ABORTED", "FAILED", "UNKNOWN_OUTPUT_STATE"}
)


def _validate_status_metadata(
    manifest: dict[str, Any],
    status: dict[str, Any],
    committed_records: Sequence[dict[str, Any]],
    expected_total: int | None,
) -> list[str]:
    """Validate ``status.json`` identity, counts, and shutdown claims without losing rows."""
    errors: list[str] = []

    manifest_run_id = manifest.get("run_id")
    if (
        isinstance(manifest_run_id, str)
        and manifest_run_id.strip()
        and status.get("run_id") != manifest_run_id
    ):
        errors.append(
            f"status.json run_id {status.get('run_id')!r} does not match manifest run_id "
            f"{manifest_run_id!r}"
        )

    state = status.get("state")
    if not isinstance(state, str) or state not in _VALID_STATUS_STATES:
        errors.append(f"Invalid status.json state: {state!r}")
    elif state == "RUNNING":
        errors.append("status.json state is RUNNING (run was not finalized)")

    if "expected_chunks" in status and expected_total is not None:
        exp_c = status["expected_chunks"]
        if isinstance(exp_c, bool) or not isinstance(exp_c, int) or exp_c != expected_total:
            errors.append(
                f"status.json expected_chunks {exp_c!r} != manifest total_curves {expected_total}"
            )

    actual_complete = sum(1 for r in committed_records if r.get("is_complete") is True)
    actual_incomplete = len(committed_records) - actual_complete
    actual_last_cid = committed_records[-1]["chunk_id"] if committed_records else None

    if "completed_chunks" in status:
        comp_c = status["completed_chunks"]
        if isinstance(comp_c, bool) or not isinstance(comp_c, int) or comp_c != actual_complete:
            errors.append(
                f"status.json completed_chunks {comp_c!r} != committed complete chunks "
                f"{actual_complete}"
            )

    if "incomplete_chunks" in status:
        inc_c = status["incomplete_chunks"]
        if isinstance(inc_c, bool) or not isinstance(inc_c, int) or inc_c != actual_incomplete:
            errors.append(
                f"status.json incomplete_chunks {inc_c!r} != committed incomplete chunks "
                f"{actual_incomplete}"
            )

    if "last_chunk_id" in status:
        last_cid = status["last_chunk_id"]
        if (
            last_cid is not None
            and (isinstance(last_cid, bool) or not isinstance(last_cid, int))
        ) or last_cid != actual_last_cid:
            errors.append(
                f"status.json last_chunk_id {last_cid!r} != committed last chunk "
                f"{actual_last_cid!r}"
            )

    sd_rep = status.get("shutdown_report")
    sd_confirmed: bool | None = None
    if sd_rep is not None:
        if not isinstance(sd_rep, dict):
            errors.append(
                f"Invalid status.json shutdown_report type: {type(sd_rep).__name__}"
            )
        else:
            raw_conf = sd_rep.get("confirmed_safe")
            if not isinstance(raw_conf, bool):
                errors.append(
                    f"Invalid status.json shutdown_report.confirmed_safe: {raw_conf!r}"
                )
            else:
                sd_confirmed = raw_conf
                if not sd_confirmed and state != "UNKNOWN_OUTPUT_STATE":
                    errors.append(
                        f"status.json claims {state} despite shutdown_report.confirmed_safe=False"
                    )

    if state == "COMPLETED":
        if sd_confirmed is not True:
            errors.append(
                "status.json claims COMPLETED without verified shutdown_report.confirmed_safe=True"
            )
        if status.get("error") is not None:
            errors.append(
                f"status.json claims COMPLETED despite error={status.get('error')!r}"
            )
        if "close_errors" in status:
            c_errs = status["close_errors"]
            if not isinstance(c_errs, list) or len(c_errs) > 0:
                errors.append(f"status.json claims COMPLETED despite close_errors={c_errs!r}")

    return errors


def _sanitize_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return (slug[:40] or "run")


def _distribution_owns_package(
    dist: importlib.metadata.Distribution,
    pkg_file: Path | None,
) -> bool:
    """Return True only if ``dist`` owns the actually imported ``pyvar3.__file__``."""
    if pkg_file is None:
        return False
    try:
        located = dist.locate_file("pyvar3/__init__.py")
        if located is not None and Path(located).resolve() == pkg_file:
            return True
    except Exception:
        pass
    try:
        files = dist.files
        if files:
            for rel in files:
                rel_posix = Path(rel).as_posix()
                if rel_posix == "pyvar3/__init__.py" or rel_posix.endswith("/pyvar3/__init__.py"):
                    if Path(dist.locate_file(rel)).resolve() == pkg_file:
                        return True
    except Exception:
        pass
    return False


def _detect_pyvar3_git_commit() -> str:
    """Resolve PyVAR3's own package commit (never attributing an unrelated CWD repo)."""
    build_rev = getattr(pyvar3, "__git_commit__", None)
    if isinstance(build_rev, str) and build_rev.strip():
        return build_rev.strip()

    pkg_file_raw = getattr(pyvar3, "__file__", None)
    pkg_file: Path | None = None
    if isinstance(pkg_file_raw, str) and pkg_file_raw:
        pkg_file = Path(pkg_file_raw).resolve()

    try:
        dist = importlib.metadata.distribution("pyvar3")
        if _distribution_owns_package(dist, pkg_file):
            direct_url_raw = dist.read_text("direct_url.json")
            if direct_url_raw:
                direct_url = json.loads(direct_url_raw)
                vcs_info = direct_url.get("vcs_info")
                if isinstance(vcs_info, dict):
                    commit_id = vcs_info.get("commit_id")
                    if isinstance(commit_id, str) and commit_id.strip():
                        return commit_id.strip()
    except Exception:
        pass

    if (
        pkg_file is not None
        and "site-packages" not in pkg_file.parts
        and "dist-packages" not in pkg_file.parts
    ):
        try:
            top_res = subprocess.run(
                ["git", "-C", str(pkg_file.parent), "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            if top_res.returncode == 0 and top_res.stdout.strip():
                top_dir = Path(top_res.stdout.strip()).resolve()
                expected_init = (top_dir / "src" / "pyvar3" / "__init__.py").resolve()
                if expected_init == pkg_file:
                    rev_res = subprocess.run(
                        ["git", "-C", str(top_dir), "rev-parse", "--short", "HEAD"],
                        capture_output=True,
                        text=True,
                        stdin=subprocess.DEVNULL,
                        timeout=2.0,
                        check=False,
                    )
                    if rev_res.returncode == 0 and rev_res.stdout.strip():
                        return rev_res.stdout.strip()
        except Exception:
            pass

    return "unknown"


def _detect_working_dir_git_commit() -> str | None:
    """Return short HEAD SHA of the current working directory if inside a git repo."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return None


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text and fsync before replacing (NTFS-safe)."""
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        _fsync_directory(path.parent)
    except OSError as exc:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise StorageError(f"Failed atomic write to {path}: {exc}") from exc


def _extract_float_dict(val: Any) -> dict[str, float] | None:
    if not isinstance(val, dict):
        return None
    out: dict[str, float] = {}
    for k, v in val.items():
        if (
            not isinstance(k, str)
            or not k.strip()
            or isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(float(v))
        ):
            return None
        out[k] = float(v)
    return out


def _build_fallback_curves(
    req_plan: dict[str, Any],
) -> dict[int, tuple[dict[str, float], dict[str, float]]]:
    const_biases: dict[str, float] = {}
    raw_const = req_plan.get("constant_biases")
    if isinstance(raw_const, list):
        for cb in raw_const:
            if isinstance(cb, dict) and isinstance(cb.get("role"), str):
                v = cb.get("voltage_v")
                if (
                    not isinstance(v, bool)
                    and isinstance(v, (int, float))
                    and math.isfinite(float(v))
                ):
                    const_biases[cb["role"].strip()] = float(v)

    outer_roles: list[str] = []
    outer_lists: list[tuple[float, ...]] = []
    raw_outer = req_plan.get("outer_axes")
    if isinstance(raw_outer, list):
        for ax in raw_outer:
            if not isinstance(ax, dict) or not isinstance(ax.get("role"), str):
                return {}
            try:
                vals_raw = ax.get("values_v")
                vals_tuple = (
                    tuple(float(x) for x in vals_raw) if isinstance(vals_raw, list) else None
                )
                vals = OuterVoltageAxis(
                    role=ax["role"].strip(),
                    values_v=vals_tuple,
                    start_v=ax.get("start_v"),
                    stop_v=ax.get("stop_v"),
                    steps=ax.get("steps"),
                ).resolved_values()
            except Exception:
                return {}
            outer_roles.append(ax["role"].strip())
            outer_lists.append(vals)

    if not outer_roles:
        return {0: ({}, const_biases)}
    return {
        idx: (dict(zip(outer_roles, combo)), dict(const_biases))
        for idx, combo in enumerate(itertools.product(*outer_lists))
    }


def _build_recovery_spec(
    manifest: dict[str, Any],
) -> tuple[
    str,
    tuple[float, ...],
    list[TerminalMapping],
    ExpectedSweepSchema,
    dict[int, tuple[dict[str, float], dict[str, float]]],
]:
    """Reconstruct recovery schema and inner grid directly from recorded manifest."""
    req_plan = manifest.get("requested_plan")
    if not isinstance(req_plan, dict):
        raise ValueError("manifest missing requested_plan object")
    eff_raw = manifest.get("effective_plan")
    eff_plan = eff_raw if isinstance(eff_raw, dict) else {}

    raw_terms = req_plan.get("terminals")
    if not isinstance(raw_terms, list) or not raw_terms:
        raise ValueError("requested_plan.terminals must be a non-empty list")

    terminals: list[TerminalMapping] = []
    for idx, item in enumerate(raw_terms):
        if not isinstance(item, dict):
            raise ValueError(f"requested_plan.terminals[{idx}] must be an object")
        role = item.get("role")
        slot = item.get("slot")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"requested_plan.terminals[{idx}].role invalid")
        if isinstance(slot, bool) or not isinstance(slot, int):
            raise ValueError(f"requested_plan.terminals[{idx}].slot invalid")
        meas_i = item.get("measure_current", True)
        meas_v = item.get("measure_voltage", False)
        if not isinstance(meas_i, bool) or not isinstance(meas_v, bool):
            raise ValueError(f"requested_plan.terminals[{idx}] measure flags must be bool")
        terminals.append(
            TerminalMapping(
                role=role.strip(),
                slot=slot,
                measure_current=meas_i,
                measure_voltage=meas_v,
            )
        )

    inner = req_plan.get("inner_sweep")
    if not isinstance(inner, dict):
        raise ValueError("requested_plan missing inner_sweep object")
    inner_role_raw = inner.get("role")
    if not isinstance(inner_role_raw, str) or not inner_role_raw.strip():
        raise ValueError("requested_plan.inner_sweep.role invalid")
    inner_role = inner_role_raw.strip()

    start_v = inner.get("start_v")
    stop_v = inner.get("stop_v")
    steps = inner.get("steps")
    if (
        isinstance(start_v, bool)
        or not isinstance(start_v, (int, float))
        or not math.isfinite(float(start_v))
    ):
        raise ValueError(f"requested_plan.inner_sweep.start_v invalid: {start_v!r}")
    if (
        isinstance(stop_v, bool)
        or not isinstance(stop_v, (int, float))
        or not math.isfinite(float(stop_v))
    ):
        raise ValueError(f"requested_plan.inner_sweep.stop_v invalid: {stop_v!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"requested_plan.inner_sweep.steps invalid: {steps!r}")

    mode_raw = inner.get("mode", int(SweepMode.LINEAR_SINGLE))
    if isinstance(mode_raw, bool) or not isinstance(mode_raw, int):
        raise ValueError(f"requested_plan.inner_sweep.mode invalid: {mode_raw!r}")
    mode = SweepMode(mode_raw)

    inner_grid = InnerSweepAxis(
        role=inner_role,
        start_v=float(start_v),
        stop_v=float(stop_v),
        steps=steps,
        mode=mode,
    ).grid()

    acq = req_plan.get("acquisition")
    acq_dict = acq if isinstance(acq, dict) else {}
    timestamps_enabled = bool(acq_dict.get("timestamps_enabled", False))

    fmt = eff_plan.get("fmt")
    if isinstance(fmt, bool) or not isinstance(fmt, int):
        acq_fmt = acq_dict.get("output_format")
        if not isinstance(acq_fmt, bool) and isinstance(acq_fmt, int):
            fmt = acq_fmt
        else:
            family_str = eff_plan.get("instrument_family") or req_plan.get("instrument_family")
            fmt = 21 if family_str == "E5270B" else 11

    fmt_mode = eff_plan.get("fmt_mode", 1)
    if isinstance(fmt_mode, bool) or not isinstance(fmt_mode, int):
        fmt_mode = 1

    src_rng_raw = inner.get("source_range_code", 0)
    src_rng = (
        src_rng_raw
        if not isinstance(src_rng_raw, bool) and isinstance(src_rng_raw, int)
        else 0
    )
    inner_tol = default_source_grid_tolerance_v(inner_grid, source_range_code=src_rng)

    meas_terms = [t for t in terminals if t.measure_current or t.measure_voltage]
    if not meas_terms:
        raise ValueError("requested_plan has no measured terminals")
    mm_channels = tuple(t.slot for t in meas_terms)
    measured_types: dict[int, Literal["I", "V"]] = {
        t.slot: ("V" if t.measure_voltage else "I") for t in meas_terms
    }
    role_to_slot = {t.role: t.slot for t in terminals}
    source_channel = role_to_slot.get(inner_role) if fmt_mode == 1 else None
    schema = ExpectedSweepSchema(
        fmt=fmt,
        fmt_mode=fmt_mode,
        measured_channels=mm_channels,
        measured_types=measured_types,
        source_channel=source_channel,
        source_type="V",
        sweep_mode=mode,
        steps=steps,
        timestamps_enabled=timestamps_enabled,
        expected_source_values=inner_grid,
        source_value_tolerance=inner_tol,
    )
    fallback_curves = _build_fallback_curves(req_plan)
    return inner_role, inner_grid, meas_terms, schema, fallback_curves


RecoverySpec = tuple[
    str,
    tuple[float, ...],
    list[TerminalMapping],
    ExpectedSweepSchema,
    dict[int, tuple[dict[str, float], dict[str, float]]],
]


def _float_dicts_close(
    actual: dict[str, float] | None,
    expected: dict[str, float],
) -> bool:
    if actual is None or set(actual.keys()) != set(expected.keys()):
        return False
    return all(
        math.isclose(actual[k], expected[k], rel_tol=1e-9, abs_tol=1e-12)
        for k in expected
    )


def _validate_and_resolve_chunk_coords(
    rec: dict[str, Any],
    fallback_curves: dict[int, tuple[dict[str, float], dict[str, float]]],
) -> tuple[tuple[dict[str, float], dict[str, float]] | None, list[str]]:
    cid = int(rec["chunk_id"])
    outer_coords = _extract_float_dict(rec.get("outer_coords"))
    constant_biases = _extract_float_dict(rec.get("constant_biases"))
    if cid in fallback_curves:
        exp_outer, exp_const = fallback_curves[cid]
        errors: list[str] = []
        if not _float_dicts_close(outer_coords, exp_outer):
            errors.append(
                f"Journal outer_coords for chunk {cid} ({rec.get('outer_coords')!r}) "
                f"disagrees with compiled manifest plan ({exp_outer!r})"
            )
        if not _float_dicts_close(constant_biases, exp_const):
            errors.append(
                f"Journal constant_biases for chunk {cid} ({rec.get('constant_biases')!r}) "
                f"disagrees with compiled manifest plan ({exp_const!r})"
            )
        return (exp_outer, exp_const), errors
    if outer_coords is not None and constant_biases is not None:
        return (outer_coords, constant_biases), []
    return None, [f"Missing curve coordinates for committed chunk {cid}"]


def _expected_chunk_columns(rec: dict[str, Any], spec: RecoverySpec) -> list[str] | None:
    """Return canonical CSV column order for a committed chunk record."""
    inner_role, inner_grid, meas_terms, schema, fallback_curves = spec
    coords, _ = _validate_and_resolve_chunk_coords(rec, fallback_curves)
    if coords is None:
        return None
    outer_coords, constant_biases = coords
    empty_parsed = ParsedSweepResult(
        schema=schema,
        raw_text="",
        points=(),
        is_complete=True,
        total_tokens_parsed=0,
        raw_tokens=(),
    )
    empty_df = build_chunk_dataframe_from_spec(
        chunk_id=int(rec["chunk_id"]),
        inner_role=inner_role,
        inner_grid=inner_grid,
        meas_terms=meas_terms,
        timestamps_enabled=schema.timestamps_enabled,
        outer_coords=outer_coords,
        constant_biases=constant_biases,
        parsed=empty_parsed,
        monotonic_s=0.0,
        timestamp_utc="",
    )
    return list(empty_df.columns)


def _candidate_column_lists(rec: dict[str, Any], spec: RecoverySpec | None) -> list[list[str]]:
    """Return canonical column schema list plus legacy v2 schema (without ``reported_*``)."""
    if spec is None:
        return []
    cols = _expected_chunk_columns(rec, spec)
    if cols is None:
        return []
    candidates = [cols]
    rep_col = f"reported_{spec[0]}_V"
    if rep_col in cols:
        candidates.append([c for c in cols if c != rep_col])
    return candidates


def _candidate_headers_for_rec(
    rec: dict[str, Any],
    base_headers: Sequence[bytes],
    spec: RecoverySpec | None,
) -> list[bytes]:
    headers = list(base_headers)
    for cols in _candidate_column_lists(rec, spec):
        canon_hdr = _csv_row_line(cols)
        if canon_hdr not in headers:
            headers.append(canon_hdr)
    return headers


def _candidate_span_lengths(
    rec: dict[str, Any],
    run_len: int,
    spec: RecoverySpec | None,
    max_avail: int,
) -> list[int]:
    cands: list[int] = []
    raw_cands: list[Any] = [
        rec.get("row_count", 0),
        run_len,
        rec.get("expected_points"),
        spec[3].expected_points if spec is not None else None,
    ]
    for val in raw_cands:
        if not isinstance(val, bool) and isinstance(val, int) and 0 < val <= max_avail:
            if val not in cands:
                cands.append(val)
    return cands


def _rebuild_single_chunk_from_raw(
    rec: dict[str, Any],
    raw_file: Path,
    spec: RecoverySpec,
    *,
    emit_coord_errors: bool = True,
) -> tuple[pd.DataFrame | None, list[str]]:
    """Reconstruct one committed chunk DataFrame directly from its verified raw payload."""
    inner_role, inner_grid, meas_terms, schema, fallback_curves = spec
    cid = int(rec["chunk_id"])
    coords, coord_errors = _validate_and_resolve_chunk_coords(rec, fallback_curves)
    if coords is None:
        return None, coord_errors
    outer_coords, constant_biases = coords

    chunk_errors: list[str] = list(coord_errors) if emit_coord_errors else []
    try:
        raw_text = raw_file.read_text(encoding="utf-8")
    except Exception as exc:
        chunk_errors.append(f"Failed reading raw chunk {cid} ({raw_file.name}): {exc}")
        return None, chunk_errors

    parsed: ParsedSweepResult = parse_sweep_response(raw_text, schema)

    journal_complete = rec.get("is_complete")
    if journal_complete is False and parsed.is_complete:
        extra_anomalies = tuple(str(a) for a in (rec.get("anomalies") or ()))
        merged_anomalies = tuple(dict.fromkeys(parsed.anomalies + extra_anomalies))
        parsed = replace(
            parsed,
            is_complete=False,
            incomplete_reason=str(rec.get("incomplete_reason") or "journal_marked_incomplete"),
            anomalies=merged_anomalies,
        )
    elif journal_complete is True and not parsed.is_complete:
        chunk_errors.append(
            f"Rebuilt chunk {cid} parsed incomplete ({parsed.incomplete_reason}) "
            "contradicting journal is_complete=True"
        )

    mono_raw = rec.get("monotonic_s", 0.0)
    mono_s = (
        float(mono_raw)
        if not isinstance(mono_raw, bool)
        and isinstance(mono_raw, (int, float))
        and math.isfinite(float(mono_raw))
        else 0.0
    )

    df_chunk = build_chunk_dataframe_from_spec(
        chunk_id=cid,
        inner_role=inner_role,
        inner_grid=inner_grid,
        meas_terms=meas_terms,
        timestamps_enabled=schema.timestamps_enabled,
        outer_coords=outer_coords,
        constant_biases=constant_biases,
        parsed=parsed,
        monotonic_s=mono_s,
        timestamp_utc=str(rec.get("completed_utc") or ""),
    )
    row_cap = rec.get("row_count")
    if not isinstance(row_cap, bool) and isinstance(row_cap, int) and len(df_chunk) != row_cap:
        chunk_errors.append(
            f"Rebuilt chunk {cid} yielded {len(df_chunk)} row(s), "
            f"contradicting journal row_count={row_cap}"
        )

    if isinstance(journal_complete, bool) and not df_chunk.empty:
        if journal_complete is False:
            if bool(df_chunk["is_chunk_complete"].any()):
                chunk_errors.append(
                    f"Rebuilt chunk {cid} has is_chunk_complete=True contradicting journal"
                )
        elif not bool(df_chunk["is_chunk_complete"].all()):
            chunk_errors.append(
                f"Rebuilt chunk {cid} has is_chunk_complete=False contradicting journal"
            )

    return df_chunk, chunk_errors


def _rebuild_dataframe_from_raw(
    manifest: dict[str, Any],
    verified_raw_records: list[tuple[dict[str, Any], Path]],
) -> tuple[pd.DataFrame | None, list[str]]:
    """Reconstruct committed rows directly from verified raw chunk payloads + manifest."""
    try:
        spec = _build_recovery_spec(manifest)
    except Exception as exc:
        return None, [f"Cannot rebuild from raw chunks: invalid manifest metadata ({exc})"]

    frames: list[pd.DataFrame] = []
    rebuild_errors: list[str] = []
    for rec, raw_file in verified_raw_records:
        df_chunk, chunk_errors = _rebuild_single_chunk_from_raw(rec, raw_file, spec)
        rebuild_errors.extend(chunk_errors)
        if df_chunk is not None:
            frames.append(df_chunk)

    if not frames:
        return None, rebuild_errors
    return pd.concat(frames, ignore_index=True), rebuild_errors


_CSV_TOKEN_RE = re.compile(rb'"|,|\r\n|\r|\n')
_PHYS_LINE_RE = re.compile(rb"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")


def _split_csv_record_bytes(
    raw_bytes: bytes,
    *,
    start: int = 0,
    max_records: int | None = None,
) -> list[bytes]:
    """Split CSV bytes into logical RFC-4180 records without stripping newlines."""
    n = len(raw_bytes)
    if start >= n:
        return []
    records: list[bytes] = []
    in_quotes = False
    record_start = start
    field_start = start
    pos = start
    while pos < n:
        match = _CSV_TOKEN_RE.search(raw_bytes, pos)
        if match is None:
            break
        tok = match.group(0)
        tok_start = match.start()
        tok_end = match.end()
        if in_quotes:
            if tok == b'"':
                if tok_end < n and raw_bytes[tok_end : tok_end + 1] == b'"':
                    pos = tok_end + 1
                else:
                    in_quotes = False
                    field_start = -1
                    pos = tok_end
            else:
                pos = tok_end
        else:
            if tok == b'"':
                if tok_start == field_start:
                    in_quotes = True
                pos = tok_end
            elif tok == b",":
                field_start = tok_end
                pos = tok_end
            else:
                records.append(raw_bytes[record_start:tok_end])
                if max_records is not None and len(records) >= max_records:
                    return records
                record_start = tok_end
                field_start = tok_end
                pos = tok_end
    if record_start < n and (max_records is None or len(records) < max_records):
        records.append(raw_bytes[record_start:])
    return records


def _split_physical_csv_lines(raw_bytes: bytes) -> list[bytes]:
    """Split CSV bytes on physical line terminators while preserving line endings."""
    if not raw_bytes:
        return []
    return _PHYS_LINE_RE.findall(raw_bytes)


def _safe_csv_parse_row(rec_bytes: bytes) -> tuple[list[str] | None, str | None]:
    """Decode and parse one CSV record without letting csv.Error escape."""
    try:
        row = next(csv.reader([rec_bytes.decode("utf-8", errors="replace")]), [])
    except (csv.Error, ValueError) as exc:
        return None, str(exc)
    return row, None


def _csv_first_field(rec_bytes: bytes) -> str | None:
    row, err = _safe_csv_parse_row(rec_bytes)
    return row[0] if err is None and row else None


def _verify_csv_span_hash(
    span_bytes: bytes,
    expected_csv_sha: str,
    candidate_headers: Sequence[bytes],
) -> bytes | None:
    """Return matched header bytes (`b""` for data-only match), or `None` on mismatch."""
    for hdr in candidate_headers:
        if hdr and hashlib.sha256(hdr + span_bytes).hexdigest() == expected_csv_sha:
            return hdr
    if hashlib.sha256(span_bytes).hexdigest() == expected_csv_sha:
        return b""
    return None


def _csv_row_line(cols: Sequence[str]) -> bytes:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow(cols)
    return buf.getvalue().encode("utf-8")


def _parse_csv_chunk_slice(
    *,
    rec: dict[str, Any],
    data_slice: bytes,
    raw_header_bytes: bytes | None,
    raw_header_cols: list[str],
    chunk0_csv_verified: bool,
    spec: RecoverySpec | None,
    expected_rows: int | None = None,
) -> tuple[pd.DataFrame | None, list[str]]:
    """Parse one committed chunk's CSV data slice using an authenticated header."""
    cid = int(rec["chunk_id"])
    rec_rows = expected_rows if expected_rows is not None else int(rec.get("row_count", 0))
    data_records = _split_csv_record_bytes(data_slice)
    if len(data_records) != rec_rows or rec_rows <= 0:
        return None, [f"CSV slice row count mismatch for chunk {cid}"]

    first_fields, parse_err = _safe_csv_parse_row(data_records[0])
    if parse_err is not None or first_fields is None:
        return None, [f"Failed parsing CSV slice for chunk {cid}: {parse_err}"]
    use_header_bytes: bytes | None = None
    use_cols: list[str] = []

    if (
        chunk0_csv_verified
        and raw_header_bytes is not None
        and len(first_fields) == len(raw_header_cols)
    ):
        use_header_bytes = raw_header_bytes
        use_cols = raw_header_cols
    elif spec is not None:
        for cand_cols in _candidate_column_lists(rec, spec):
            if len(first_fields) == len(cand_cols):
                if raw_header_bytes is not None and raw_header_cols == cand_cols:
                    use_header_bytes = raw_header_bytes
                    use_cols = raw_header_cols
                else:
                    use_header_bytes = _csv_row_line(cand_cols)
                    use_cols = cand_cols
                break

    if use_header_bytes is None:
        return None, [
            f"Chunk {cid} CSV bytes matched csv_sha256, but column schema cannot be verified "
            "(unauthenticated header and unavailable manifest schema)"
        ]

    status_dtypes: dict[str, Any] = {col: str for col in use_cols if col.startswith("status_")}
    slice_text = (use_header_bytes + data_slice).decode("utf-8", errors="replace")
    try:
        chunk_df = pd.read_csv(io.StringIO(slice_text), dtype=status_dtypes)
    except Exception as exc:
        return None, [f"Failed parsing CSV slice for chunk {cid}: {exc}"]
    if len(chunk_df) != rec_rows:
        return None, [
            f"Recovered CSV slice for chunk {cid} yielded {len(chunk_df)}/{rec_rows} row(s)"
        ]
    if "chunk_id" not in chunk_df.columns:
        return None, [f"Recovered CSV slice for chunk {cid} missing chunk_id column"]
    bad_ids = [
        val for val in chunk_df["chunk_id"].tolist() if isinstance(val, bool) or val != cid
    ]
    if bad_ids:
        return None, [f"CSV chunk_id mismatch for journal chunk {cid}: found {bad_ids!r}"]
    return chunk_df, []


class RunStore:
    """Single-writer durable run directory store with crash-recovery checkpoints."""

    def __init__(self, run_dir: Path, *, expected_chunks: int) -> None:
        self.run_dir = run_dir
        self.expected_chunks = expected_chunks
        self.manifest_path = run_dir / "manifest.json"
        self.status_path = run_dir / "status.json"
        self.chunks_path = run_dir / "chunks.jsonl"
        self.data_csv_path = run_dir / "data.csv"
        self.raw_dir = run_dir / "raw"

        self._committed_ids: set[int] = set()
        self._completed_chunks: int = 0
        self._incomplete_chunks: int = 0
        self._last_chunk_id: int | None = None
        self._csv_columns: list[str] | None = None
        self._csv_header_written: bool = False
        self._finalized: bool = False

    @classmethod
    def create_run(
        cls,
        out_root: str | Path,
        compiled: CompiledExperimentPlan,
        inventory: MainframeInventory,
        requested_plan: ExperimentPlan,
    ) -> RunStore:
        root = Path(out_root)
        root.mkdir(parents=True, exist_ok=True)
        slug = _sanitize_slug(requested_plan.name)
        now = datetime.now(timezone.utc)
        stamp = now.strftime("%Y%m%d_%H%M%SZ")

        run_dir: Path | None = None
        for _ in range(16):
            short_id = uuid.uuid4().hex[:8]
            candidate = root / f"{stamp}_{short_id}_{slug}"
            try:
                candidate.mkdir(parents=True, exist_ok=False)
                run_dir = candidate
                break
            except FileExistsError:
                continue
        if run_dir is None:
            raise StorageError(f"Unable to allocate unique run directory under {root}")

        store = cls(run_dir, expected_chunks=compiled.total_curves)
        store.raw_dir.mkdir(parents=True, exist_ok=True)

        manifest = {
            "schema_version": 2,
            "run_id": run_dir.name,
            "created_utc": now.isoformat(),
            "pyvar3_version": pyvar3.__version__,
            "git_commit": _detect_pyvar3_git_commit(),
            "working_dir_git_commit": _detect_working_dir_git_commit(),
            "units": {
                "voltage": "V",
                "current": "A",
                "power": "W",
                "time": "s",
            },
            "requested_plan": requested_plan.to_dict(),
            "effective_plan": compiled.to_dict(),
            "inventory": inventory.to_dict(),
        }
        _atomic_write_text(store.manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False))
        store._write_status(state="RUNNING", shutdown_report=None, error=None)
        return store

    def _write_status(
        self,
        *,
        state: str,
        shutdown_report: ShutdownReport | None,
        error: str | None,
        close_errors: Sequence[str] = (),
    ) -> None:
        payload = {
            "run_id": self.run_dir.name,
            "state": state,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "expected_chunks": self.expected_chunks,
            "completed_chunks": self._completed_chunks,
            "incomplete_chunks": self._incomplete_chunks,
            "last_chunk_id": self._last_chunk_id,
            "error": error,
            "close_errors": list(close_errors),
            "shutdown_report": shutdown_report.to_dict() if shutdown_report else None,
        }
        _atomic_write_text(self.status_path, json.dumps(payload, indent=2, ensure_ascii=False))

    def commit_chunk(self, chunk: SweepChunk) -> ChunkReceipt:
        """Persist raw payload, CSV slice, JSONL record, and checkpoint atomically."""
        if self._finalized:
            raise StorageError(f"Cannot commit chunk {chunk.chunk_id}: RunStore already finalized")
        if chunk.chunk_id in self._committed_ids:
            raise StorageError(f"Duplicate chunk_id {chunk.chunk_id} rejected by RunStore")

        df = chunk.dataframe
        cols = list(df.columns)
        if self._csv_columns is None:
            self._csv_columns = cols
        elif cols != self._csv_columns:
            raise StorageError(
                f"Chunk {chunk.chunk_id} column schema mismatch: {cols} != {self._csv_columns}"
            )

        raw_rel = Path("raw") / f"chunk_{chunk.chunk_id:06d}.txt"
        raw_abs = self.run_dir / raw_rel
        raw_bytes = chunk.parsed.raw_text.encode("utf-8")
        raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        try:
            with open(raw_abs, "wb") as rf:
                rf.write(raw_bytes)
                rf.flush()
                os.fsync(rf.fileno())
            _fsync_directory(self.raw_dir)
        except OSError as exc:
            raise StorageError(f"Failed writing raw chunk {raw_abs}: {exc}") from exc

        # Serialize CSV chunk into memory first so column formatting and newline are deterministic.
        csv_buf = io.StringIO()
        df.to_csv(
            csv_buf,
            index=False,
            header=not self._csv_header_written,
            lineterminator="\n",
        )
        csv_text = csv_buf.getvalue()
        csv_sha256 = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()

        try:
            with open(self.data_csv_path, "a", encoding="utf-8", newline="") as cf:
                cf.write(csv_text)
                cf.flush()
                os.fsync(cf.fileno())
        except OSError as exc:
            raise StorageError(
                f"Failed appending chunk {chunk.chunk_id} to data.csv: {exc}"
            ) from exc

        committed_utc = datetime.now(timezone.utc).isoformat()
        record = {
            "chunk_id": chunk.chunk_id,
            "outer_coords": dict(chunk.outer_coords),
            "constant_biases": dict(chunk.constant_biases),
            "row_count": len(df),
            "expected_points": chunk.parsed.schema.expected_points,
            "is_complete": chunk.parsed.is_complete,
            "incomplete_reason": chunk.parsed.incomplete_reason,
            "anomalies": list(chunk.parsed.anomalies),
            "raw_file": raw_rel.as_posix(),
            "raw_sha256": raw_sha256,
            "csv_sha256": csv_sha256,
            "started_utc": chunk.started_utc,
            "completed_utc": chunk.completed_utc,
            "committed_utc": committed_utc,
            "monotonic_s": chunk.monotonic_s,
        }
        record_line = json.dumps(record, ensure_ascii=False) + "\n"

        try:
            with open(self.chunks_path, "a", encoding="utf-8", newline="") as jf:
                jf.write(record_line)
                jf.flush()
                os.fsync(jf.fileno())
            _fsync_directory(self.run_dir)
        except OSError as exc:
            raise StorageError(
                f"Failed committing chunk {chunk.chunk_id} to chunks.jsonl: {exc}"
            ) from exc

        # Mark committed in-memory only AFTER fsync'd write to chunks.jsonl succeeds.
        self._csv_header_written = True
        self._committed_ids.add(chunk.chunk_id)
        self._last_chunk_id = chunk.chunk_id
        if chunk.parsed.is_complete:
            self._completed_chunks += 1
        else:
            self._incomplete_chunks += 1

        self._write_status(state="RUNNING", shutdown_report=None, error=None)

        return ChunkReceipt(
            chunk_id=chunk.chunk_id,
            row_count=len(df),
            is_complete=chunk.parsed.is_complete,
            raw_file=raw_rel.as_posix(),
            raw_sha256=raw_sha256,
            committed_utc=committed_utc,
        )

    def finalize(
        self,
        requested_state: str,
        *,
        shutdown_report: ShutdownReport,
        error: str | None = None,
        close_errors: Sequence[str] = (),
    ) -> str:
        """Finalize run status, strictly forbidding COMPLETED on incomplete or unsafe runs."""
        if not shutdown_report.confirmed_safe:
            final_state = "UNKNOWN_OUTPUT_STATE"
        elif requested_state == "FAILED":
            final_state = "FAILED"
        elif (
            self._incomplete_chunks > 0
            or self._completed_chunks < self.expected_chunks
            or requested_state == "ABORTED"
        ):
            final_state = "ABORTED"
        elif error is not None or close_errors:
            final_state = "FAILED"
        elif requested_state == "COMPLETED":
            final_state = "COMPLETED"
        else:
            final_state = requested_state

        self._write_status(
            state=final_state,
            shutdown_report=shutdown_report,
            error=error,
            close_errors=close_errors,
        )
        self._finalized = True
        return final_state

    @staticmethod
    def recover(run_dir: str | Path) -> RecoveryReport:
        """Load and integrity-check an existing run directory (handles torn lines & crashes)."""
        rdir = Path(run_dir)
        manifest_path = rdir / "manifest.json"
        status_path = rdir / "status.json"
        chunks_path = rdir / "chunks.jsonl"
        data_csv_path = rdir / "data.csv"

        if not manifest_path.is_file():
            raise StorageError(f"Run directory {rdir} missing manifest.json")

        integrity_errors: list[str] = []
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise StorageError(
                    f"Invalid manifest.json root type in {rdir}: {type(manifest).__name__}"
                )
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(f"Corrupt manifest.json in {rdir}: {exc}") from exc

        status: dict[str, Any] = {}
        status_loaded = False
        status_errors: list[str] = []
        if status_path.is_file():
            try:
                loaded_status = json.loads(status_path.read_text(encoding="utf-8"))
                if isinstance(loaded_status, dict):
                    status = loaded_status
                    status_loaded = True
                else:
                    msg = f"Invalid status.json root type: {type(loaded_status).__name__}"
                    status_errors.append(msg)
                    integrity_errors.append(msg)
            except Exception as exc:
                msg = f"Corrupt status.json: {exc}"
                status_errors.append(msg)
                integrity_errors.append(msg)
        else:
            msg = "Missing status.json checkpoint"
            status_errors.append(msg)
            integrity_errors.append(msg)

        eff_plan = manifest.get("effective_plan")
        expected_total_raw = (
            eff_plan.get("total_curves") if isinstance(eff_plan, dict) else None
        )
        expected_total = (
            expected_total_raw
            if not isinstance(expected_total_raw, bool)
            and isinstance(expected_total_raw, int)
            and expected_total_raw >= 0
            else None
        )

        rdir_resolved = rdir.resolve()
        committed_records: list[dict[str, Any]] = []
        valid_domain_cids: set[int] = set()
        verified_raw_by_cid: dict[int, Path] = {}
        seen_ids: set[int] = set()
        prev_cid: int | None = None
        expected_csv_rows = 0

        if chunks_path.is_file():
            raw_lines = chunks_path.read_bytes().splitlines()
            for idx, raw_line in enumerate(raw_lines):
                if not raw_line.strip():
                    continue
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    integrity_errors.append(f"Torn/corrupt UTF-8 JSONL line {idx + 1}: {exc}")
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    integrity_errors.append(f"Torn/corrupt JSONL line {idx + 1}: {exc}")
                    continue
                if not isinstance(rec, dict):
                    integrity_errors.append(
                        f"Invalid JSONL object type on line {idx + 1}: {type(rec).__name__}"
                    )
                    continue

                cid = rec.get("chunk_id")
                if isinstance(cid, bool) or not isinstance(cid, int) or cid < 0:
                    integrity_errors.append(f"Invalid chunk_id in JSONL line {idx + 1}: {cid!r}")
                    continue
                if cid in seen_ids:
                    integrity_errors.append(f"Duplicate committed chunk_id {cid}")
                    continue

                raw_rel = rec.get("raw_file")
                if (
                    not isinstance(raw_rel, str)
                    or not raw_rel.strip()
                    or raw_rel.startswith(("/", "\\"))
                    or Path(raw_rel).is_absolute()
                    or ".." in raw_rel.replace("\\", "/").split("/")
                ):
                    integrity_errors.append(
                        f"Invalid raw_file in JSONL line {idx + 1}: {raw_rel!r}"
                    )
                    continue
                raw_file = rdir / raw_rel
                raw_path_ok = True
                try:
                    raw_resolved = raw_file.resolve()
                except OSError as exc:
                    integrity_errors.append(f"Failed resolving raw chunk file {raw_rel}: {exc}")
                    raw_path_ok = False
                else:
                    if rdir_resolved not in raw_resolved.parents:
                        integrity_errors.append(
                            f"raw_file escapes RunStore directory in JSONL line {idx + 1}: "
                            f"{raw_rel!r}"
                        )
                        continue

                row_count = rec.get("row_count", 0)
                if (
                    isinstance(row_count, bool)
                    or not isinstance(row_count, int)
                    or row_count < 0
                ):
                    integrity_errors.append(
                        f"Invalid row_count in JSONL line {idx + 1}: {row_count!r}"
                    )
                    continue

                if "is_complete" in rec and not isinstance(rec["is_complete"], bool):
                    integrity_errors.append(
                        f"Invalid is_complete in JSONL line {idx + 1}: {rec['is_complete']!r}"
                    )
                    continue
                is_complete = bool(rec.get("is_complete", False))

                seen_ids.add(cid)
                cid_in_domain = expected_total is None or cid < expected_total
                if not cid_in_domain:
                    integrity_errors.append(
                        f"Committed chunk_id {cid} out of expected range 0..{expected_total - 1}"
                    )
                else:
                    valid_domain_cids.add(cid)
                if prev_cid is not None and cid < prev_cid:
                    integrity_errors.append(
                        f"Out-of-order committed chunk_id {cid} after {prev_cid}"
                    )
                prev_cid = cid

                raw_rel_norm = raw_rel.replace("\\", "/")
                raw_name_match = re.fullmatch(r"raw/chunk_(\d+)\.txt", raw_rel_norm)
                raw_file_matches_cid = True
                if raw_name_match is not None and int(raw_name_match.group(1)) != cid:
                    integrity_errors.append(
                        f"Committed raw_file {raw_rel!r} does not match chunk_id {cid}"
                    )
                    raw_file_matches_cid = False

                raw_verified = False
                if raw_path_ok:
                    try:
                        if not raw_file.is_file():
                            integrity_errors.append(f"Missing raw chunk file {raw_rel}")
                        else:
                            actual_sha = hashlib.sha256(raw_file.read_bytes()).hexdigest()
                            expected_sha = rec.get("raw_sha256")
                            if actual_sha != expected_sha:
                                integrity_errors.append(
                                    f"Raw SHA-256 mismatch for chunk {cid}: "
                                    f"expected {expected_sha}, got {actual_sha}"
                                )
                            elif cid_in_domain and raw_file_matches_cid:
                                raw_verified = True
                    except OSError as exc:
                        integrity_errors.append(
                            f"Failed reading raw chunk file {raw_rel}: {exc}"
                        )

                if not is_complete:
                    integrity_errors.append(
                        f"Chunk {cid} marked incomplete ({rec.get('incomplete_reason')})"
                    )

                expected_csv_rows += row_count
                committed_records.append(rec)
                if raw_verified:
                    verified_raw_by_cid[cid] = raw_file
        else:
            integrity_errors.append("Missing chunks.jsonl")

        spec: RecoverySpec | None = None
        spec_error: str | None = None
        try:
            spec = _build_recovery_spec(manifest)
        except Exception as exc:
            spec_error = f"Cannot rebuild from raw chunks: invalid manifest metadata ({exc})"

        coord_errors_recorded: set[int] = set()
        if spec is not None:
            for rec in committed_records:
                cid = int(rec["chunk_id"])
                if cid not in valid_domain_cids:
                    continue
                _, c_errs = _validate_and_resolve_chunk_coords(rec, spec[4])
                if c_errs:
                    integrity_errors.extend(c_errs)
                coord_errors_recorded.add(cid)

        df = pd.DataFrame()
        csv_prefix_ok = False
        raw_csv_bytes = b""
        raw_csv_records: list[bytes] = []
        header_bytes: bytes | None = None
        header_cols: list[str] = []
        header_parse_ok = False
        verified_csv_slices: dict[int, bytes] = {}
        verified_csv_row_counts: dict[int, int] = {}
        csv_header_verified = False

        csv_has_bytes = False
        csv_read_error = False
        try:
            csv_has_bytes = data_csv_path.is_file() and data_csv_path.stat().st_size > 0
            if csv_has_bytes:
                raw_csv_bytes = data_csv_path.read_bytes()
        except OSError as exc:
            integrity_errors.append(f"Failed reading data.csv: {exc}")
            csv_read_error = True
            csv_has_bytes = False
            raw_csv_bytes = b""

        if csv_has_bytes and raw_csv_bytes:
            raw_csv_records = _split_csv_record_bytes(raw_csv_bytes)
            if raw_csv_records:
                header_bytes = raw_csv_records[0]
                parsed_hdr, hdr_err = _safe_csv_parse_row(header_bytes)
                if hdr_err is not None or parsed_hdr is None:
                    integrity_errors.append(f"Failed parsing data.csv header: {hdr_err}")
                else:
                    header_cols = parsed_hdr
                    header_parse_ok = True
            status_dtypes: dict[str, Any] = {
                col: str for col in header_cols if col.startswith("status_")
            }
            actual_data_lines = max(0, len(raw_csv_records) - 1)
            if actual_data_lines != expected_csv_rows:
                integrity_errors.append(
                    f"data.csv row count ({actual_data_lines}) != committed row total "
                    f"({expected_csv_rows}); recovering committed prefix"
                )

            csv_checksums_ok = header_parse_ok
            cursor = 0
            for idx, rec in enumerate(committed_records):
                cid = int(rec["chunk_id"])
                rec_rows = int(rec.get("row_count", 0))
                need_lines = rec_rows + (1 if idx == 0 else 0)
                chunk_slice = raw_csv_records[cursor : cursor + need_lines]
                cursor += need_lines
                if len(chunk_slice) != need_lines:
                    integrity_errors.append(
                        f"data.csv truncated at chunk {cid}: expected {need_lines} line(s), "
                        f"found {len(chunk_slice)}"
                    )
                    csv_checksums_ok = False
                    break
                data_only_slice = b"".join(chunk_slice[1:] if idx == 0 else chunk_slice)
                expected_csv_sha = rec.get("csv_sha256")
                if not isinstance(expected_csv_sha, str) or not expected_csv_sha:
                    integrity_errors.append(
                        f"Missing csv_sha256 for chunk {cid}; CSV slice cannot be hash-verified"
                    )
                    csv_checksums_ok = False
                else:
                    actual_csv_sha = hashlib.sha256(b"".join(chunk_slice)).hexdigest()
                    if actual_csv_sha != expected_csv_sha:
                        integrity_errors.append(
                            f"CSV SHA-256 mismatch for chunk {cid}: "
                            f"expected {expected_csv_sha}, got {actual_csv_sha}"
                        )
                        csv_checksums_ok = False
                    elif cid in valid_domain_cids:
                        verified_csv_slices[cid] = data_only_slice
                        verified_csv_row_counts[cid] = rec_rows
                        if idx == 0 and header_parse_ok:
                            csv_header_verified = True

            # Relocate shifted SHA-256-verified CSV chunks by matching chunk_id rows.
            candidate_headers = (
                [header_bytes] if (header_parse_ok and header_bytes is not None) else []
            )
            if not csv_checksums_ok and raw_csv_records:
                first_cols = [_csv_first_field(rec_b) for rec_b in raw_csv_records]
                for rec in committed_records:
                    cid = int(rec["chunk_id"])
                    if cid not in valid_domain_cids or cid in verified_csv_slices:
                        continue
                    rec_rows = int(rec.get("row_count", 0))
                    expected_csv_sha = rec.get("csv_sha256")
                    if not isinstance(expected_csv_sha, str) or not expected_csv_sha:
                        continue
                    rec_headers = _candidate_headers_for_rec(rec, candidate_headers, spec)
                    cid_str = str(cid)
                    for pos, first_val in enumerate(first_cols):
                        if first_val != cid_str:
                            continue
                        run_len = 0
                        while (
                            pos + run_len < len(raw_csv_records)
                            and first_cols[pos + run_len] == cid_str
                        ):
                            run_len += 1
                        matched_span: bytes | None = None
                        matched_hdr: bytes | None = None
                        matched_len = 0
                        for cand_len in _candidate_span_lengths(
                            rec, run_len, spec, len(raw_csv_records) - pos
                        ):
                            if cand_len > run_len:
                                continue
                            cand_span = b"".join(raw_csv_records[pos : pos + cand_len])
                            cand_hdr = _verify_csv_span_hash(
                                cand_span, expected_csv_sha, rec_headers
                            )
                            if cand_hdr is not None:
                                matched_span = cand_span
                                matched_hdr = cand_hdr
                                matched_len = cand_len
                                break
                        if matched_hdr is not None and matched_span is not None:
                            verified_csv_slices[cid] = matched_span
                            verified_csv_row_counts[cid] = matched_len
                            if matched_len != rec_rows:
                                integrity_errors.append(
                                    f"Journal row_count ({rec_rows}) for chunk {cid} disagrees "
                                    f"with SHA-256-verified CSV slice ({matched_len})"
                                )
                            if matched_hdr:
                                parsed_hdr, hdr_err = _safe_csv_parse_row(matched_hdr)
                                if hdr_err is None and parsed_hdr is not None:
                                    header_bytes = matched_hdr
                                    header_cols = parsed_hdr
                                    header_parse_ok = True
                                    csv_header_verified = True
                                    if matched_hdr not in candidate_headers:
                                        candidate_headers.append(matched_hdr)
                            break

            # Physical-line resync fallback when an unmatched quote swallowed later records.
            if not csv_checksums_ok:
                need_resync = [
                    rec
                    for rec in committed_records
                    if (
                        int(rec["chunk_id"]) in valid_domain_cids
                        and int(rec["chunk_id"]) not in verified_csv_slices
                        and isinstance(rec.get("csv_sha256"), str)
                        and bool(rec.get("csv_sha256"))
                    )
                ]
                if need_resync:
                    phys_lines = _split_physical_csv_lines(raw_csv_bytes)
                    phys_offsets: list[int] = []
                    off = 0
                    for pline in phys_lines:
                        phys_offsets.append(off)
                        off += len(pline)
                    resync_base_headers: list[bytes] = list(candidate_headers)
                    if phys_lines and phys_lines[0] not in resync_base_headers:
                        resync_base_headers.append(phys_lines[0])
                    for rec in need_resync:
                        cid = int(rec["chunk_id"])
                        rec_rows = int(rec.get("row_count", 0))
                        expected_csv_sha = str(rec["csv_sha256"])
                        rec_headers = _candidate_headers_for_rec(rec, resync_base_headers, spec)
                        cid_b = str(cid).encode("ascii")
                        prefix_match = [
                            line.startswith(cid_b + b",") or line.startswith(b'"' + cid_b + b'",')
                            for line in phys_lines
                        ]
                        for pos, is_start in enumerate(prefix_match):
                            if not is_start:
                                continue
                            run_len = 0
                            while (
                                pos + run_len < len(phys_lines)
                                and prefix_match[pos + run_len]
                            ):
                                run_len += 1
                            span_bytes = b""
                            matched_hdr = None
                            matched_len = 0
                            for cand_len in _candidate_span_lengths(
                                rec, run_len, spec, len(phys_lines) - pos
                            ):
                                phys_cand = b""
                                if cand_len <= run_len:
                                    phys_cand = b"".join(phys_lines[pos : pos + cand_len])
                                    matched_hdr = _verify_csv_span_hash(
                                        phys_cand, expected_csv_sha, rec_headers
                                    )
                                    if matched_hdr is not None:
                                        span_bytes = phys_cand
                                        matched_len = cand_len
                                        break
                                rec_list = _split_csv_record_bytes(
                                    raw_csv_bytes,
                                    start=phys_offsets[pos],
                                    max_records=cand_len,
                                )
                                if len(rec_list) == cand_len:
                                    cand_span = b"".join(rec_list)
                                    if cand_span != phys_cand:
                                        matched_hdr = _verify_csv_span_hash(
                                            cand_span, expected_csv_sha, rec_headers
                                        )
                                        if matched_hdr is not None:
                                            span_bytes = cand_span
                                            matched_len = cand_len
                                            break
                            if matched_hdr is not None:
                                verified_csv_slices[cid] = span_bytes
                                verified_csv_row_counts[cid] = matched_len
                                if matched_len != rec_rows:
                                    integrity_errors.append(
                                        f"Journal row_count ({rec_rows}) for chunk {cid} disagrees "
                                        f"with SHA-256-verified CSV slice ({matched_len})"
                                    )
                                if matched_hdr:
                                    parsed_hdr, hdr_err = _safe_csv_parse_row(matched_hdr)
                                    if hdr_err is None and parsed_hdr is not None:
                                        header_bytes = matched_hdr
                                        header_cols = parsed_hdr
                                        header_parse_ok = True
                                        csv_header_verified = True
                                break

            if not csv_checksums_ok:
                pass
            elif expected_csv_rows > 0 and len(raw_csv_records) >= 2:
                prefix_text = b"".join(raw_csv_records[: 1 + expected_csv_rows]).decode(
                    "utf-8", errors="replace"
                )
                try:
                    prefix_df = pd.read_csv(io.StringIO(prefix_text), dtype=status_dtypes)
                    if len(prefix_df) == expected_csv_rows:
                        id_mismatch = False
                        offset = 0
                        has_chunk_col = "chunk_id" in prefix_df.columns
                        for rec in committed_records:
                            cid = int(rec["chunk_id"])
                            rec_rows = int(rec.get("row_count", 0))
                            if cid not in valid_domain_cids:
                                id_mismatch = True
                                verified_csv_slices.pop(cid, None)
                            elif rec_rows > 0:
                                if not has_chunk_col:
                                    integrity_errors.append(
                                        f"data.csv missing chunk_id column for chunk {cid}"
                                    )
                                    id_mismatch = True
                                    verified_csv_slices.pop(cid, None)
                                else:
                                    slice_ids = (
                                        prefix_df["chunk_id"]
                                        .iloc[offset : offset + rec_rows]
                                        .tolist()
                                    )
                                    bad_ids = [
                                        val
                                        for val in slice_ids
                                        if isinstance(val, bool) or val != cid
                                    ]
                                    if bad_ids:
                                        integrity_errors.append(
                                            f"CSV chunk_id mismatch for journal chunk {cid}: "
                                            f"found {bad_ids!r}"
                                        )
                                        id_mismatch = True
                                        verified_csv_slices.pop(cid, None)
                            offset += rec_rows
                        if not id_mismatch:
                            if spec is not None:
                                inner_role, inner_grid, _, schema, fallback_curves = spec
                                inner_tol = (
                                    schema.source_value_tolerance
                                    if schema.source_value_tolerance is not None
                                    else default_source_grid_tolerance_v(inner_grid)
                                )
                                row_offset = 0
                                for rec in committed_records:
                                    cid = int(rec["chunk_id"])
                                    rec_rows = int(rec.get("row_count", 0))
                                    sub = (
                                        prefix_df.iloc[row_offset : row_offset + rec_rows]
                                        if rec_rows > 0
                                        else prefix_df.iloc[0:0]
                                    )
                                    if cid in fallback_curves and rec_rows > 0:
                                        exp_outer, exp_const = fallback_curves[cid]
                                        for role, exp_val in (
                                            list(exp_outer.items()) + list(exp_const.items())
                                        ):
                                            col = f"set_{role}_V"
                                            if col in sub.columns:
                                                vals = sub[col].tolist()
                                                if any(
                                                    isinstance(v, bool)
                                                    or not isinstance(v, (int, float))
                                                    or not math.isfinite(float(v))
                                                    or not math.isclose(
                                                        float(v),
                                                        exp_val,
                                                        rel_tol=1e-9,
                                                        abs_tol=1e-12,
                                                    )
                                                    for v in vals
                                                ):
                                                    integrity_errors.append(
                                                        f"CSV {col} values for chunk {cid} "
                                                        "disagree with compiled manifest plan "
                                                        f"({exp_val})"
                                                    )
                                                    break
                                    if (
                                        rec.get("is_complete") is True
                                        and rec_rows == len(inner_grid)
                                        and rec_rows > 0
                                    ):
                                        inner_set_col = f"set_{inner_role}_V"
                                        if inner_set_col in sub.columns:
                                            vals = sub[inner_set_col].tolist()
                                            if any(
                                                isinstance(v, bool)
                                                or not isinstance(v, (int, float))
                                                or not math.isfinite(float(v))
                                                or abs(float(v) - exp_v) > inner_tol
                                                for v, exp_v in zip(vals, inner_grid)
                                            ):
                                                integrity_errors.append(
                                                    f"CSV {inner_set_col} values for chunk {cid} "
                                                    "disagree with compiled inner sweep grid"
                                                )
                                        inner_rep_col = f"reported_{inner_role}_V"
                                        if schema.fmt_mode == 1 and inner_rep_col in sub.columns:
                                            vals = sub[inner_rep_col].tolist()
                                            if any(
                                                isinstance(v, bool)
                                                or not isinstance(v, (int, float))
                                                or not math.isfinite(float(v))
                                                or abs(float(v) - exp_v) > inner_tol
                                                for v, exp_v in zip(vals, inner_grid)
                                            ):
                                                integrity_errors.append(
                                                    f"CSV {inner_rep_col} values for chunk {cid} "
                                                    "disagree with compiled inner sweep grid"
                                                )
                                    row_offset += rec_rows
                            df = prefix_df
                            csv_prefix_ok = True
                    else:
                        integrity_errors.append(
                            f"Committed CSV prefix yielded {len(prefix_df)}/{expected_csv_rows} "
                            "rows; attempting rebuild from raw chunks"
                        )
                except Exception as exc:
                    integrity_errors.append(f"Failed parsing committed data.csv prefix: {exc}")
            elif expected_csv_rows == 0 and raw_csv_records:
                try:
                    header_text = raw_csv_records[0].decode("utf-8", errors="replace")
                    df = pd.read_csv(io.StringIO(header_text), dtype=status_dtypes)
                    csv_prefix_ok = True
                except Exception as exc:
                    integrity_errors.append(f"Failed reading data.csv header: {exc}")
        elif expected_csv_rows > 0 and not csv_read_error:
            integrity_errors.append("Missing or empty data.csv despite committed chunks")

        if not csv_prefix_ok and (verified_csv_slices or verified_raw_by_cid):
            raw_header_bytes = header_bytes if header_parse_ok else None

            frames: list[pd.DataFrame] = []
            recovered_csv_chunks = 0
            recovered_raw_chunks = 0
            spec_error_reported = False
            for rec in committed_records:
                cid = int(rec["chunk_id"])
                rec_rows = int(rec.get("row_count", 0))
                if cid not in valid_domain_cids:
                    continue
                if (
                    rec_rows == 0
                    and cid not in verified_csv_slices
                    and cid not in verified_raw_by_cid
                ):
                    continue

                chunk_df: pd.DataFrame | None = None
                if cid in verified_csv_slices:
                    chunk_df, csv_errs = _parse_csv_chunk_slice(
                        rec=rec,
                        data_slice=verified_csv_slices[cid],
                        raw_header_bytes=raw_header_bytes,
                        raw_header_cols=header_cols,
                        chunk0_csv_verified=csv_header_verified,
                        spec=spec,
                        expected_rows=verified_csv_row_counts.get(cid),
                    )
                    if chunk_df is not None:
                        frames.append(chunk_df)
                        recovered_csv_chunks += 1
                    else:
                        integrity_errors.extend(csv_errs)

                if chunk_df is None and cid in verified_raw_by_cid:
                    if spec is None:
                        if not spec_error_reported and spec_error is not None:
                            integrity_errors.append(spec_error)
                            spec_error_reported = True
                    else:
                        rebuilt_chunk, raw_errs = _rebuild_single_chunk_from_raw(
                            rec,
                            verified_raw_by_cid[cid],
                            spec,
                            emit_coord_errors=(cid not in coord_errors_recorded),
                        )
                        integrity_errors.extend(raw_errs)
                        if rebuilt_chunk is not None and not rebuilt_chunk.empty:
                            chunk_df = rebuilt_chunk
                            frames.append(rebuilt_chunk)
                            recovered_raw_chunks += 1

            if frames:
                df = pd.concat(frames, ignore_index=True)
                if recovered_csv_chunks > 0 and recovered_raw_chunks > 0:
                    integrity_errors.append(
                        f"Recovered {len(df)} row(s) per chunk "
                        f"({recovered_csv_chunks} verified CSV chunk(s), "
                        f"{recovered_raw_chunks} verified raw chunk file(s))"
                    )
                elif recovered_raw_chunks > 0:
                    integrity_errors.append(
                        f"Recovered {len(df)} row(s) from {recovered_raw_chunks} "
                        "verified raw chunk file(s)"
                    )
                else:
                    integrity_errors.append(
                        f"Recovered {len(df)} row(s) from {recovered_csv_chunks} "
                        "verified CSV chunk(s)"
                    )

        if (
            expected_total is not None
            and len(committed_records) != expected_total
        ):
            integrity_errors.append(
                f"Incomplete run: {len(committed_records)}/{expected_total} chunks committed"
            )
        elif expected_total is not None and len(committed_records) == expected_total:
            missing_ids = sorted(set(range(expected_total)) - seen_ids)
            if missing_ids:
                integrity_errors.append(
                    f"Missing committed chunk_id(s) {missing_ids} for expected range "
                    f"0..{expected_total - 1}"
                )

        if status_loaded:
            for st_err in _validate_status_metadata(
                manifest, status, committed_records, expected_total
            ):
                if st_err not in status_errors:
                    status_errors.append(st_err)
                if st_err not in integrity_errors:
                    integrity_errors.append(st_err)

        if status.get("state") == "COMPLETED" and integrity_errors:
            claim_err = "status.json claims COMPLETED despite integrity errors"
            if claim_err not in status_errors:
                status_errors.append(claim_err)
            if claim_err not in integrity_errors:
                integrity_errors.append(claim_err)

        return RecoveryReport(
            run_dir=rdir,
            manifest=manifest,
            status=status,
            committed_chunks=tuple(committed_records),
            dataframe=df,
            integrity_errors=tuple(integrity_errors),
            status_valid=(len(status_errors) == 0),
        )
