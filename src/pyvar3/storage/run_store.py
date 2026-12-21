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
from typing import Any, Callable, Literal, Sequence

import numpy as np
import pandas as pd

import pyvar3
from pyvar3.exceptions import StorageError
from pyvar3.experiment.compiler import (
    _ADC_INTEGRATION_MODE_NAMES,
    _DEFAULT_UNSPECIFIED_ICOMP_A,
    CompiledExperimentPlan,
    _describe_current_range,
    _describe_voltage_range,
)
from pyvar3.experiment.plan import (
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    TerminalMapping,
)
from pyvar3.experiment.presets import resolve_acquisition_profile
from pyvar3.instruments import flex_commands as fc
from pyvar3.instruments.capabilities import (
    ASU_ELIGIBLE_MODULE_TYPES,
    FAMILY_COMPATIBLE_MODULE_TYPES,
    VOLTAGE_RANGE_FULLSCALE_V,
    ADCType,
    InstrumentFamily,
    MainframeInventory,
    SMUModuleType,
    SMUSlotCapability,
    SweepMode,
    build_slot_capability,
    expected_slots_for_mainframe,
    parse_unt_inventory,
    validate_slot_footprints,
)
from pyvar3.instruments.flex_parser import (
    ExpectedSweepSchema,
    ParsedSweepResult,
    check_source_grid_distinguishable,
    parse_sweep_response,
    source_value_matches_expected_point,
)
from pyvar3.instruments.safety import ShutdownReport, _fsync_directory, _mkdir_durable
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
    thermal_context: dict[str, Any] | None = None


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
    manifest_valid: bool = True
    shutdown_verified: bool = False
    legacy_chunks_without_point_valid: frozenset[int] = field(default_factory=frozenset)

    @property
    def is_clean(self) -> bool:
        return len(self.integrity_errors) == 0


_VALID_STATUS_STATES = frozenset(
    {"RUNNING", "FINALIZING", "COMPLETED", "ABORTED", "FAILED", "UNKNOWN_OUTPUT_STATE"}
)
_TERMINAL_STATUS_STATES = frozenset(
    {"COMPLETED", "ABORTED", "FAILED", "UNKNOWN_OUTPUT_STATE"}
)
_PROVISIONAL_STATES = frozenset(
    {"FINALIZING", "ABORTED", "FAILED", "UNKNOWN_OUTPUT_STATE"}
)
_PROVISIONAL_SEVERITY: dict[str, int] = {
    "FINALIZING": 0,
    "ABORTED": 1,
    "FAILED": 2,
    "UNKNOWN_OUTPUT_STATE": 3,
}
_FINALIZING_STATUS_ERROR = (
    "status.json state is FINALIZING "
    "(hardware shutdown checkpoint recorded, but run was not finalized)"
)


def _is_forensic_only_record(rec: dict[str, Any]) -> bool:
    """Return True if a journal record is raw-only forensic evidence with zero CSV rows."""
    if rec.get("forensic_only") is True:
        return True
    return (
        rec.get("is_complete") is False
        and rec.get("incomplete_reason") == "abort_readback_error"
        and rec.get("row_count") == 0
    )


def _validate_forensic_only_record(rec: dict[str, Any]) -> str | None:
    """Return error description when a forensic-only record violates zero-row contract."""
    if not _is_forensic_only_record(rec):
        return None
    cid = rec.get("chunk_id")
    rec_rows = rec.get("row_count", 0)
    if (
        rec_rows != 0
        or rec.get("is_complete") is not False
        or rec.get("incomplete_reason") != "abort_readback_error"
    ):
        return (
            f"Forensic-only chunk {cid} has invalid row_count={rec_rows!r}, "
            f"is_complete={rec.get('is_complete')!r}, "
            f"or incomplete_reason={rec.get('incomplete_reason')!r}"
        )
    return None


def _csv_col_dtypes(cols: Sequence[str]) -> dict[str, Any]:
    dtypes: dict[str, Any] = {}
    for col in cols:
        if (
            col.startswith("status_")
            or col == "timestamp_utc"
            or (col.startswith("temp_") and (col.endswith("_status") or col.endswith("_utc")))
        ):
            dtypes[col] = str
        elif col.startswith("temp_") and col.endswith(("_alarm_high", "_alarm_low")):
            dtypes[col] = "boolean"
    return dtypes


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
    elif state == "FINALIZING":
        errors.append(_FINALIZING_STATUS_ERROR)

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
    if sd_rep is None:
        if state == "UNKNOWN_OUTPUT_STATE":
            errors.append(
                "status.json state is UNKNOWN_OUTPUT_STATE without shutdown_report"
            )
    else:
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
                elif sd_confirmed and state == "UNKNOWN_OUTPUT_STATE":
                    errors.append(
                        "status.json state is UNKNOWN_OUTPUT_STATE despite "
                        "shutdown_report.confirmed_safe=True"
                    )
                if sd_confirmed:
                    disc_raw = sd_rep.get("disconnect_verified")
                    if disc_raw is False or (
                        disc_raw is not None and not isinstance(disc_raw, bool)
                    ):
                        errors.append(
                            "status.json shutdown_report claims confirmed_safe=True despite "
                            f"disconnect_verified={disc_raw!r}"
                        )
                    trans_errs_raw = sd_rep.get("transition_errors")
                    if trans_errs_raw is not None and (
                        not isinstance(trans_errs_raw, list) or len(trans_errs_raw) > 0
                    ):
                        errors.append(
                            "status.json shutdown_report claims confirmed_safe=True despite "
                            f"non-empty or invalid transition_errors={trans_errs_raw!r}"
                        )
                    sd_errors_raw = sd_rep.get("errors")
                    if not isinstance(sd_errors_raw, list) or len(sd_errors_raw) > 0:
                        errors.append(
                            "status.json shutdown_report claims confirmed_safe=True despite "
                            f"non-empty or invalid errors={sd_errors_raw!r}"
                        )
                    latch_err_raw = sd_rep.get("latch_error")
                    if latch_err_raw is not None:
                        errors.append(
                            "status.json shutdown_report claims confirmed_safe=True despite "
                            f"non-null latch_error={latch_err_raw!r}"
                        )
                    raw_fa = sd_rep.get("failed_attempts")
                    if raw_fa is not None:
                        if not isinstance(raw_fa, list) or any(
                            not isinstance(item, dict) for item in raw_fa
                        ):
                            errors.append(
                                "status.json shutdown_report.failed_attempts must be a list of "
                                f"objects, got {raw_fa!r}"
                            )
                        else:
                            for idx_fa, item in enumerate(raw_fa):
                                fa_steps = item.get("steps_executed") or ()
                                fa_trans = item.get("transition_errors") or ()
                                if (isinstance(fa_trans, list) and len(fa_trans) > 0) or (
                                    isinstance(fa_steps, list)
                                    and (
                                        "PRE_ZERO_FAILED" in fa_steps
                                        or "DCL_FAILED" in fa_steps
                                    )
                                ):
                                    errors.append(
                                        "status.json shutdown_report claims confirmed_safe=True "
                                        f"despite transition failure in failed_attempts[{idx_fa}]"
                                    )
                                    break
                    sd_reason = sd_rep.get("reason")
                    inv_raw = manifest.get("inventory")
                    inv_dict = inv_raw if isinstance(inv_raw, dict) else {}
                    supports_lop = (
                        inv_dict["supports_lop_query"]
                        if isinstance(inv_dict.get("supports_lop_query"), bool)
                        else True
                    )
                    supports_wz = (
                        inv_dict["supports_wz_query"]
                        if isinstance(inv_dict.get("supports_wz_query"), bool)
                        else True
                    )
                    expected_lop_slots: int | None = None
                    if isinstance(inv_dict.get("family"), str):
                        try:
                            inv_fam = InstrumentFamily(inv_dict["family"])
                            expected_lop_slots = expected_slots_for_mainframe(
                                inv_fam, str(inv_dict.get("model", ""))
                            )
                        except ValueError:
                            expected_lop_slots = None

                    if sd_reason == "never_energized" and (
                        actual_complete > 0 or actual_incomplete > 0
                    ):
                        errors.append(
                            "status.json shutdown_report claims reason='never_energized' "
                            "despite committed sweep chunks"
                        )

                    steps_raw = sd_rep.get("steps_executed")
                    if not isinstance(steps_raw, list) or any(
                        not isinstance(s, str) for s in steps_raw
                    ):
                        errors.append(
                            "status.json shutdown_report.steps_executed must be a list of strings"
                        )
                    elif sd_reason != "never_energized":
                        required_steps = ["IN", "CL", "CM 0", "ERR?"]
                        if supports_lop:
                            required_steps.append("LOP?")
                        if supports_wz:
                            required_steps.append("WZ?")
                        missing_steps = [st for st in required_steps if st not in steps_raw]
                        if missing_steps:
                            errors.append(
                                "status.json shutdown_report claims confirmed_safe=True without "
                                f"required steps {missing_steps!r}"
                            )

                    lop_resp = sd_rep.get("lop_response")
                    if lop_resp is not None:
                        if not isinstance(lop_resp, str) or not lop_resp.strip().startswith("LOP"):
                            errors.append(
                                "status.json shutdown_report claims confirmed_safe=True despite "
                                f"malformed lop_response={lop_resp!r}"
                            )
                        else:
                            lop_body = lop_resp.strip()[3:].strip()
                            lop_codes = (
                                [c.strip() for c in lop_body.split(",")] if lop_body else []
                            )
                            valid_counts = (
                                (expected_lop_slots,)
                                if expected_lop_slots is not None
                                else (2, 8, 10)
                            )
                            if (
                                len(lop_codes) not in valid_counts
                                or any(not re.fullmatch(r"\d{2}", c) for c in lop_codes)
                                or any(c != "00" for c in lop_codes)
                            ):
                                errors.append(
                                    "status.json shutdown_report claims confirmed_safe=True "
                                    f"despite unsafe or incomplete lop_response={lop_resp!r}"
                                )
                    elif sd_reason != "never_energized" and supports_lop:
                        errors.append(
                            "status.json shutdown_report claims confirmed_safe=True without "
                            "lop_response"
                        )

                    wz_resp = sd_rep.get("wz_response")
                    if wz_resp is not None:
                        if not isinstance(wz_resp, str) or wz_resp.strip() != "0":
                            errors.append(
                                "status.json shutdown_report claims confirmed_safe=True despite "
                                f"non-zero wz_response={wz_resp!r}"
                            )
                    elif sd_reason != "never_energized" and supports_wz:
                        errors.append(
                            "status.json shutdown_report claims confirmed_safe=True without "
                            "wz_response"
                        )

                    err_resp = sd_rep.get("err_response")
                    if err_resp is not None:
                        if not isinstance(err_resp, str) or not err_resp.strip():
                            errors.append(
                                "status.json shutdown_report claims confirmed_safe=True despite "
                                f"malformed err_response={err_resp!r}"
                            )
                        else:
                            err_toks = [t.strip() for t in err_resp.strip().split(",")]
                            if (
                                len(err_toks) != 4
                                or any(not re.fullmatch(r"\d+", t) for t in err_toks)
                                or any(int(t) not in (0, 227) for t in err_toks)
                            ):
                                errors.append(
                                    "status.json shutdown_report claims confirmed_safe=True "
                                    f"despite unsafe or incomplete err_response={err_resp!r}"
                                )
                    elif sd_reason != "never_energized":
                        errors.append(
                            "status.json shutdown_report claims confirmed_safe=True without "
                            "err_response"
                        )
                else:
                    disc_raw = sd_rep.get("disconnect_verified")
                    if disc_raw is not None and not isinstance(disc_raw, bool):
                        errors.append(
                            "Invalid status.json shutdown_report.disconnect_verified: "
                            f"{disc_raw!r}"
                        )
                    trans_errs_raw = sd_rep.get("transition_errors")
                    if trans_errs_raw is not None and (
                        not isinstance(trans_errs_raw, list)
                        or any(not isinstance(t, str) for t in trans_errs_raw)
                    ):
                        errors.append(
                            "Invalid status.json shutdown_report.transition_errors: "
                            f"{trans_errs_raw!r}"
                        )
                    raw_fa = sd_rep.get("failed_attempts")
                    if raw_fa is not None and (
                        not isinstance(raw_fa, list)
                        or any(not isinstance(item, dict) for item in raw_fa)
                    ):
                        errors.append(
                            "status.json shutdown_report.failed_attempts must be a list of "
                            f"objects, got {raw_fa!r}"
                        )
                    latch_err_raw = sd_rep.get("latch_error")
                    if latch_err_raw is not None and not isinstance(latch_err_raw, str):
                        errors.append(
                            "Invalid status.json shutdown_report.latch_error: "
                            f"{latch_err_raw!r}"
                        )

    if state in ("COMPLETED", "FINALIZING"):
        if state == "COMPLETED":
            for rec in committed_records:
                if rec.get("abort_salvage_framing") is True:
                    errors.append(
                        f"status.json claims COMPLETED despite abort_salvage_framing on "
                        f"chunk {rec.get('chunk_id')}"
                    )
        if sd_confirmed is not True:
            errors.append(
                f"status.json claims {state} without verified shutdown_report.confirmed_safe=True"
            )
        if status.get("error") is not None:
            errors.append(
                f"status.json claims {state} despite error={status.get('error')!r}"
            )
        if "close_errors" in status:
            c_errs = status["close_errors"]
            if not isinstance(c_errs, list) or len(c_errs) > 0:
                errors.append(f"status.json claims {state} despite close_errors={c_errs!r}")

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


_UNSET = object()


@dataclass(frozen=True)
class _CommittedChunkExpectation:
    """In-memory per-chunk digest expectations recorded by commit_chunk()."""

    chunk_id: int
    line_sha256: str
    raw_rel: str
    raw_sha256: str
    csv_sha256: str
    csv_byte_len: int
    row_count: int
    is_complete: bool


@dataclass(frozen=True)
class _JournalAudit:
    """Non-mutating snapshot of chunks.jsonl integrity and record counts."""

    exists: bool
    unreadable_error: str | None
    corrupt_lines: int
    duplicate_ids: int
    committed_ids: set[int]
    completed: int
    incomplete: int
    last_cid: int | None
    records: tuple[dict[str, Any], ...] = ()
    line_sha256s: tuple[str, ...] = ()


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


def _atomic_write_text(
    path: Path,
    text: str,
    *,
    on_replace_attempted: Callable[[], None] | None = None,
    on_replaced: Callable[[], None] | None = None,
) -> None:
    """Atomically write UTF-8 text and fsync before replacing (NTFS-safe)."""
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if on_replace_attempted is not None:
            on_replace_attempted()
        os.replace(tmp_path, path)
        if on_replaced is not None:
            on_replaced()
        _fsync_directory(path.parent)
    except OSError as exc:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise StorageError(f"Failed atomic write to {path}: {exc}") from exc
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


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
            if isinstance(cb, dict) and isinstance(cb.get("role"), str) and cb["role"].strip():
                v = cb.get("voltage_v")
                if (
                    not isinstance(v, bool)
                    and isinstance(v, (int, float))
                    and math.isfinite(float(v))
                ):
                    const_biases[cb["role"]] = float(v)

    outer_roles: list[str] = []
    outer_lists: list[tuple[float, ...]] = []
    raw_outer = req_plan.get("outer_axes")
    if isinstance(raw_outer, list):
        for ax in raw_outer:
            if (
                not isinstance(ax, dict)
                or not isinstance(ax.get("role"), str)
                or not ax["role"].strip()
            ):
                return {}
            try:
                vals_raw = ax.get("values_v")
                if vals_raw is not None and not isinstance(vals_raw, list):
                    return {}
                vals_tuple = tuple(vals_raw) if vals_raw is not None else None
                vals = OuterVoltageAxis(
                    role=ax["role"],
                    values_v=vals_tuple,
                    start_v=ax.get("start_v"),
                    stop_v=ax.get("stop_v"),
                    steps=ax.get("steps"),
                ).resolved_values()
            except Exception:
                return {}
            outer_roles.append(ax["role"])
            outer_lists.append(vals)

    if not outer_roles:
        voltage_combos: list[tuple[dict[str, float], dict[str, float]]] = [({}, const_biases)]
    else:
        voltage_combos = [
            (dict(zip(outer_roles, combo)), dict(const_biases))
            for combo in itertools.product(*outer_lists)
        ]

    th_raw = req_plan.get("thermal")
    if isinstance(th_raw, dict) and th_raw.get("mode") == "controlled_sweep":
        sp_raw = th_raw.get("setpoints_k")
        if isinstance(sp_raw, list) and sp_raw:
            out: dict[int, tuple[dict[str, float], dict[str, float]]] = {}
            idx = 0
            for _sp in sp_raw:
                for o_coords, c_biases in voltage_combos:
                    out[idx] = (dict(o_coords), dict(c_biases))
                    idx += 1
            return out
    return {idx: pair for idx, pair in enumerate(voltage_combos)}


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
    seen_roles: set[str] = set()
    seen_slots: set[int] = set()
    for idx, item in enumerate(raw_terms):
        if not isinstance(item, dict):
            raise ValueError(f"requested_plan.terminals[{idx}] must be an object")
        role = item.get("role")
        slot = item.get("slot")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"requested_plan.terminals[{idx}].role invalid")
        role_clean = role
        if role_clean in seen_roles:
            raise ValueError(f"Duplicate terminal role in requested_plan: {role_clean!r}")
        seen_roles.add(role_clean)
        if isinstance(slot, bool) or not isinstance(slot, int):
            raise ValueError(f"requested_plan.terminals[{idx}].slot invalid")
        if slot in seen_slots:
            raise ValueError(f"Duplicate physical slot in requested_plan: {slot}")
        seen_slots.add(slot)
        meas_i = item.get("measure_current", True)
        meas_v = item.get("measure_voltage", False)
        if not isinstance(meas_i, bool) or not isinstance(meas_v, bool):
            raise ValueError(f"requested_plan.terminals[{idx}] measure flags must be bool")
        terminals.append(
            TerminalMapping(
                role=role_clean,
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
    inner_role = inner_role_raw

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
    pcomp_raw = inner.get("power_compliance_w")
    source_pcomp_w: float | None = (
        float(pcomp_raw)
        if pcomp_raw is not None
        and not isinstance(pcomp_raw, bool)
        and isinstance(pcomp_raw, (int, float))
        and math.isfinite(float(pcomp_raw))
        and float(pcomp_raw) > 0.0
        else None
    )
    icomp_raw = inner.get("current_compliance_a")
    if icomp_raw is None:
        prot_raw = req_plan.get("protection")
        if isinstance(prot_raw, dict) and prot_raw.get("require_explicit_compliance") is False:
            icomp_raw = _DEFAULT_UNSPECIFIED_ICOMP_A
    source_icomp_a: float | None = (
        float(icomp_raw)
        if icomp_raw is not None
        and not isinstance(icomp_raw, bool)
        and isinstance(icomp_raw, (int, float))
        and math.isfinite(float(icomp_raw))
        and float(icomp_raw) > 0.0
        else None
    )

    meas_terms = [t for t in terminals if t.measure_current or t.measure_voltage]
    if not meas_terms:
        raise ValueError("requested_plan has no measured terminals")
    mm_channels = tuple(t.slot for t in meas_terms)
    measured_types: dict[int, Literal["I", "V"]] = {
        t.slot: ("V" if t.measure_voltage else "I") for t in meas_terms
    }
    role_to_slot = {t.role: t.slot for t in terminals}
    if fmt_mode == 1 and inner_role not in role_to_slot:
        raise ValueError(
            f"requested_plan.inner_sweep.role {inner_role!r} is missing from terminals"
        )
    source_channel = role_to_slot.get(inner_role) if fmt_mode == 1 else None
    source_module_type: SMUModuleType | None = None
    if source_channel is not None:
        inv_raw = manifest.get("inventory")
        if isinstance(inv_raw, dict) and isinstance(inv_raw.get("slots"), dict):
            inv_slots_map = inv_raw["slots"]
            slot_entry = inv_slots_map.get(str(source_channel))
            if slot_entry is None:
                slot_entry = inv_slots_map.get(source_channel)
            if isinstance(slot_entry, dict) and isinstance(slot_entry.get("module_type"), str):
                try:
                    source_module_type = SMUModuleType(slot_entry["module_type"])
                except ValueError:
                    source_module_type = None
        if source_module_type is None and isinstance(eff_plan.get("channels"), list):
            for ch_entry in eff_plan["channels"]:
                if (
                    isinstance(ch_entry, dict)
                    and ch_entry.get("slot") == source_channel
                    and isinstance(ch_entry.get("module_type"), str)
                ):
                    try:
                        source_module_type = SMUModuleType(ch_entry["module_type"])
                    except ValueError:
                        source_module_type = None
                    break
    source_peak_v = max(abs(float(start_v)), abs(float(stop_v)))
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
        source_value_tolerance=None,
        source_range_code=src_rng,
        source_module_type=source_module_type,
        source_power_compliance_w=source_pcomp_w,
        source_current_compliance_a=source_icomp_a,
        source_peak_v=source_peak_v,
    )
    fallback_curves = _build_fallback_curves(req_plan)
    return inner_role, inner_grid, meas_terms, schema, fallback_curves


def _validate_manifest_metadata(
    manifest: dict[str, Any],
    spec: RecoverySpec | None,
    spec_error: str | None,
) -> list[str]:
    """Validate manifest sections directly without coupling to live compiler limits."""
    errors: list[str] = []

    sv = manifest.get("schema_version")
    if isinstance(sv, bool) or sv != 2:
        errors.append(f"manifest.json invalid schema_version: {sv!r}")

    rid = manifest.get("run_id")
    if not isinstance(rid, str) or not rid.strip():
        errors.append(f"manifest.json invalid run_id: {rid!r}")

    expected_units = {"voltage": "V", "current": "A", "power": "W", "time": "s"}
    has_thermal_plan = (
        isinstance(manifest.get("requested_plan"), dict)
        and manifest["requested_plan"].get("thermal") is not None
    )
    if manifest.get("thermal") is not None or has_thermal_plan:
        expected_units["temperature"] = "K"
    if manifest.get("units") != expected_units:
        errors.append(
            f"manifest.json units ({manifest.get('units')!r}) must equal canonical SI mapping "
            f"{expected_units!r}"
        )

    req_plan = manifest.get("requested_plan")
    req_name: str | None = None
    req_family: InstrumentFamily | None = None
    if not isinstance(req_plan, dict):
        errors.append("manifest.json missing requested_plan object")
    else:
        rsv = req_plan.get("schema_version")
        if isinstance(rsv, bool) or rsv != 2:
            errors.append(f"manifest.json requested_plan invalid schema_version: {rsv!r}")
        raw_name = req_plan.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            errors.append(f"manifest.json requested_plan invalid name: {raw_name!r}")
        else:
            req_name = raw_name
        raw_req_fam = req_plan.get("instrument_family")
        if not isinstance(raw_req_fam, str):
            errors.append(
                f"manifest.json requested_plan invalid instrument_family: {raw_req_fam!r}"
            )
        else:
            try:
                req_family = InstrumentFamily(raw_req_fam)
            except ValueError:
                errors.append(
                    f"manifest.json requested_plan invalid instrument_family: {raw_req_fam!r}"
                )

        if "outer_axes" in req_plan and req_plan["outer_axes"] is not None:
            raw_outer = req_plan["outer_axes"]
            if not isinstance(raw_outer, list):
                errors.append("manifest.json requested_plan.outer_axes must be a list")
            else:
                for idx, ax in enumerate(raw_outer):
                    if (
                        not isinstance(ax, dict)
                        or not isinstance(ax.get("role"), str)
                        or not ax["role"].strip()
                    ):
                        errors.append(
                            f"manifest.json requested_plan.outer_axes[{idx}] invalid"
                        )
                        continue
                    try:
                        vals_raw = ax.get("values_v")
                        if vals_raw is not None and not isinstance(vals_raw, list):
                            raise ValueError("values_v must be a list of numbers")
                        vals_tuple = tuple(vals_raw) if vals_raw is not None else None
                        OuterVoltageAxis(
                            role=ax["role"],
                            values_v=vals_tuple,
                            start_v=ax.get("start_v"),
                            stop_v=ax.get("stop_v"),
                            steps=ax.get("steps"),
                        ).resolved_values()
                    except Exception as exc:
                        errors.append(
                            f"manifest.json requested_plan.outer_axes[{idx}] invalid: {exc}"
                        )

        if "constant_biases" in req_plan and req_plan["constant_biases"] is not None:
            raw_const = req_plan["constant_biases"]
            if not isinstance(raw_const, list):
                errors.append("manifest.json requested_plan.constant_biases must be a list")
            else:
                for idx, cb in enumerate(raw_const):
                    if (
                        not isinstance(cb, dict)
                        or not isinstance(cb.get("role"), str)
                        or not cb["role"].strip()
                        or isinstance(cb.get("voltage_v"), bool)
                        or not isinstance(cb.get("voltage_v"), (int, float))
                        or not math.isfinite(float(cb["voltage_v"]))
                    ):
                        errors.append(
                            f"manifest.json requested_plan.constant_biases[{idx}] invalid"
                        )

    inv = manifest.get("inventory")
    inv_family: InstrumentFamily | None = None
    inv_slots: dict[Any, Any] | None = None
    parsed_slot_caps: dict[int, SMUSlotCapability] = {}
    if not isinstance(inv, dict):
        errors.append("manifest.json missing inventory object")
    else:
        raw_inv_fam = inv.get("family")
        if not isinstance(raw_inv_fam, str):
            errors.append(f"manifest.json inventory invalid family: {raw_inv_fam!r}")
        else:
            try:
                inv_family = InstrumentFamily(raw_inv_fam)
            except ValueError:
                errors.append(f"manifest.json inventory invalid family: {raw_inv_fam!r}")
        if req_family is not None and inv_family is not None and inv_family != req_family:
            errors.append(
                f"manifest.json inventory family {inv_family.value} disagrees with "
                f"requested_plan {req_family.value}"
            )
        inv_model = inv.get("model")
        inv_model_str = ""
        if not isinstance(inv_model, str) or not inv_model.strip():
            errors.append(f"manifest.json inventory.model invalid: {inv_model!r}")
        else:
            inv_model_str = inv_model.strip()
            if inv_family == InstrumentFamily.E5270B and (
                "E5270" not in inv_model_str.upper() and "E526" not in inv_model_str.upper()
            ):
                errors.append(
                    f"manifest.json inventory.model {inv_model!r} is incompatible with E5270B"
                )
            elif inv_family == InstrumentFamily.B1500 and "B150" not in inv_model_str.upper():
                errors.append(
                    f"manifest.json inventory.model {inv_model!r} is incompatible with B1500"
                )

        inv_fw = inv.get("firmware")
        if "firmware" in inv and not isinstance(inv_fw, str):
            errors.append(f"manifest.json inventory.firmware invalid: {inv_fw!r}")
        for bfield in ("verified_via_discovery", "supports_lop_query", "supports_wz_query"):
            if bfield in inv and not isinstance(inv[bfield], bool):
                errors.append(f"manifest.json inventory.{bfield} must be a bool")

        raw_idn = inv.get("raw_idn")
        if "raw_idn" in inv and not isinstance(raw_idn, str):
            errors.append("manifest.json inventory.raw_idn must be a string")
        elif isinstance(raw_idn, str) and raw_idn.strip():
            idn_parts = [p.strip() for p in raw_idn.strip().split(",")]
            if len(idn_parts) != 4 or not idn_parts[0] or not idn_parts[1]:
                errors.append(f"manifest.json inventory.raw_idn is malformed: {raw_idn!r}")
            else:
                if inv_model_str and idn_parts[1].upper() != inv_model_str.upper():
                    errors.append(
                        f"manifest.json inventory.model ({inv_model!r}) disagrees with "
                        f"inventory.raw_idn ({idn_parts[1]!r})"
                    )
                if isinstance(inv_fw, str) and idn_parts[3] != inv_fw:
                    errors.append(
                        f"manifest.json inventory.firmware ({inv_fw!r}) disagrees with "
                        f"inventory.raw_idn ({idn_parts[3]!r})"
                    )
                if inv_family == InstrumentFamily.E5270B and (
                    "E5270" not in idn_parts[1].upper()
                    and "E526" not in idn_parts[1].upper()
                ):
                    errors.append(
                        f"manifest.json inventory.raw_idn {raw_idn!r} is incompatible with E5270B"
                    )
                elif inv_family == InstrumentFamily.B1500 and "B150" not in idn_parts[1].upper():
                    errors.append(
                        f"manifest.json inventory.raw_idn {raw_idn!r} is incompatible with B1500"
                    )

        raw_inv_slots = inv.get("slots")
        if not isinstance(raw_inv_slots, dict) or not raw_inv_slots:
            errors.append("manifest.json inventory.slots must be a non-empty object")
        else:
            inv_slots = raw_inv_slots
            if inv_family is not None:
                max_inv_slots = expected_slots_for_mainframe(inv_family, inv_model_str)
                compatible_mods = FAMILY_COMPATIBLE_MODULE_TYPES[inv_family]
                slot_schema_bad = False
                for skey, sitem in raw_inv_slots.items():
                    try:
                        if isinstance(skey, bool):
                            raise ValueError("bool key")
                        snum = int(skey)
                    except (TypeError, ValueError):
                        errors.append(f"manifest.json inventory.slots invalid key {skey!r}")
                        slot_schema_bad = True
                        continue
                    if not (1 <= snum <= max_inv_slots):
                        errors.append(
                            f"manifest.json inventory slot {snum} outside {inv_family.value} "
                            f"frame range 1..{max_inv_slots}"
                        )
                        slot_schema_bad = True
                        continue
                    if not isinstance(sitem, dict):
                        errors.append(
                            f"manifest.json inventory.slots[{skey!r}] must be an object"
                        )
                        slot_schema_bad = True
                        continue
                    if sitem.get("slot") != snum or isinstance(sitem.get("slot"), bool):
                        errors.append(
                            f"manifest.json inventory.slots[{skey!r}].slot "
                            f"({sitem.get('slot')!r}) does not match slot key {snum}"
                        )
                        slot_schema_bad = True
                        continue
                    raw_mod = sitem.get("module_type")
                    try:
                        mod_type = SMUModuleType(str(raw_mod))
                    except ValueError:
                        errors.append(
                            f"manifest.json inventory slot {snum} invalid module_type: {raw_mod!r}"
                        )
                        slot_schema_bad = True
                        continue
                    if mod_type not in compatible_mods:
                        errors.append(
                            f"manifest.json inventory slot {snum} module {mod_type.value} "
                            f"incompatible with {inv_family.value}"
                        )
                        slot_schema_bad = True
                        continue
                    has_asu = sitem.get("has_verified_asu", False)
                    if not isinstance(has_asu, bool):
                        errors.append(
                            f"manifest.json inventory slot {snum} invalid has_verified_asu: "
                            f"{has_asu!r}"
                        )
                        slot_schema_bad = True
                        continue
                    if has_asu and mod_type not in ASU_ELIGIBLE_MODULE_TYPES:
                        errors.append(
                            f"manifest.json inventory slot {snum} ({mod_type.value}) "
                            "cannot have ASU"
                        )
                        slot_schema_bad = True
                        continue
                    try:
                        cap = build_slot_capability(
                            snum,
                            mod_type,
                            revision=str(sitem.get("revision", "")),
                            has_verified_asu=has_asu,
                        )
                    except Exception as exc:
                        errors.append(f"manifest.json inventory slot {snum} invalid: {exc}")
                        slot_schema_bad = True
                        continue
                    if "slot_span" in sitem and (
                        isinstance(sitem["slot_span"], bool)
                        or sitem["slot_span"] != cap.slot_span
                    ):
                        errors.append(
                            f"manifest.json inventory slot {snum} slot_span "
                            f"({sitem['slot_span']!r}) disagrees with {mod_type.value} "
                            f"({cap.slot_span})"
                        )
                        slot_schema_bad = True
                        continue
                    parsed_slot_caps[snum] = cap

                if not slot_schema_bad and parsed_slot_caps:
                    try:
                        validate_slot_footprints(
                            parsed_slot_caps,
                            family=inv_family,
                            max_slots=max_inv_slots,
                        )
                    except ValueError as exc:
                        errors.append(f"manifest.json inventory slot footprint invalid: {exc}")

                raw_unt = inv.get("raw_unt")
                if "raw_unt" in inv and not isinstance(raw_unt, str):
                    errors.append("manifest.json inventory.raw_unt must be a string")
                elif isinstance(raw_unt, str) and raw_unt.strip():
                    unt_parts = [p for p in raw_unt.strip().split(";")]
                    unt_mode = 0 if len(unt_parts) == max_inv_slots else 1
                    try:
                        parsed_unt = parse_unt_inventory(
                            raw_unt,
                            mode=unt_mode,
                            expected_slots=max_inv_slots,
                            family=inv_family,
                        )
                    except ValueError as exc:
                        errors.append(f"manifest.json inventory.raw_unt is malformed: {exc}")
                    else:
                        unt_mods = {
                            s: c.module_type.value
                            for s, c in parsed_unt.supported_slots.items()
                        }
                        inv_mods = {
                            s: c.module_type.value for s, c in parsed_slot_caps.items()
                        }
                        if unt_mods != inv_mods:
                            errors.append(
                                f"manifest.json inventory.slots ({inv_mods!r}) disagrees with "
                                f"inventory.raw_unt ({unt_mods!r})"
                            )

    eff_plan = manifest.get("effective_plan")
    if not isinstance(eff_plan, dict):
        errors.append("manifest.json missing effective_plan object")
    else:
        esv = eff_plan.get("schema_version")
        if isinstance(esv, bool) or esv != 2:
            errors.append(f"manifest.json effective_plan invalid schema_version: {esv!r}")
        eff_name = eff_plan.get("name")
        if not isinstance(eff_name, str) or not eff_name.strip():
            errors.append(f"manifest.json effective_plan invalid name: {eff_name!r}")
        elif req_name is not None and eff_name != req_name:
            errors.append(
                f"manifest.json effective_plan.name ({eff_name!r}) disagrees with "
                f"requested_plan.name ({req_name!r})"
            )

        raw_eff_fam = eff_plan.get("instrument_family")
        eff_family: InstrumentFamily | None = None
        if not isinstance(raw_eff_fam, str):
            errors.append(
                f"manifest.json effective_plan invalid instrument_family: {raw_eff_fam!r}"
            )
        else:
            try:
                eff_family = InstrumentFamily(raw_eff_fam)
            except ValueError:
                errors.append(
                    f"manifest.json effective_plan invalid instrument_family: {raw_eff_fam!r}"
                )
        if req_family is not None and eff_family is not None and eff_family != req_family:
            errors.append(
                f"manifest.json effective_plan.instrument_family ({eff_family.value}) disagrees "
                f"with requested_plan ({req_family.value})"
            )
        if inv_family is not None and eff_family is not None and eff_family != inv_family:
            errors.append(
                f"manifest.json effective_plan.instrument_family ({eff_family.value}) disagrees "
                f"with inventory ({inv_family.value})"
            )

        eff_fmt = eff_plan.get("fmt")
        if (
            isinstance(eff_fmt, bool)
            or not isinstance(eff_fmt, int)
            or eff_fmt not in (1, 5, 11, 15, 21, 25)
        ):
            errors.append(f"manifest.json effective_plan invalid fmt: {eff_fmt!r}")
        elif isinstance(req_plan, dict):
            acq = req_plan.get("acquisition")
            if "acquisition" in req_plan and acq is not None and not isinstance(acq, dict):
                errors.append("manifest.json requested_plan.acquisition must be an object")
            else:
                acq_dict = acq if isinstance(acq, dict) else {}
                req_fmt = acq_dict.get("output_format")
                if req_fmt is not None:
                    if isinstance(req_fmt, bool) or not isinstance(req_fmt, int):
                        errors.append(
                            f"manifest.json requested_plan.acquisition.output_format invalid: "
                            f"{req_fmt!r}"
                        )
                    elif eff_fmt != req_fmt:
                        errors.append(
                            f"manifest.json effective_plan.fmt ({eff_fmt}) disagrees with "
                            f"requested_plan.acquisition.output_format ({req_fmt})"
                        )
                elif req_family is not None:
                    exp_fmt = 21 if req_family == InstrumentFamily.E5270B else 11
                    if eff_fmt != exp_fmt:
                        errors.append(
                            f"manifest.json effective_plan.fmt ({eff_fmt}) disagrees with "
                            f"{req_family.value} default format ({exp_fmt})"
                        )

        eff_fmt_mode = eff_plan.get("fmt_mode")
        if isinstance(eff_fmt_mode, bool) or eff_fmt_mode not in (0, 1):
            errors.append(f"manifest.json effective_plan invalid fmt_mode: {eff_fmt_mode!r}")

    if spec is None:
        if isinstance(req_plan, dict):
            errors.append(spec_error or "Invalid manifest.json metadata")
    else:
        _, inner_grid, meas_terms, _, fallback_curves = spec
        if isinstance(req_plan, dict) and isinstance(req_plan.get("terminals"), list):
            req_rts = {
                item["role"]: item["slot"]
                for item in req_plan["terminals"]
            }
            req_ms = [t.slot for t in meas_terms]
            if inv_slots is not None:
                for role, slot in req_rts.items():
                    if str(slot) not in inv_slots and slot not in inv_slots:
                        errors.append(
                            f"manifest.json requested_plan terminal {role!r} slot {slot} "
                            "missing from inventory.slots"
                        )
            if isinstance(eff_plan, dict):
                eff_rts = eff_plan.get("role_to_slot")
                if (
                    not isinstance(eff_rts, dict)
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in eff_rts.values())
                    or eff_rts != req_rts
                ):
                    errors.append(
                        f"manifest.json effective_plan.role_to_slot ({eff_rts!r}) disagrees "
                        f"with requested_plan terminals ({req_rts!r})"
                    )
                eff_ms = eff_plan.get("measured_slots")
                if (
                    not isinstance(eff_ms, list)
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in eff_ms)
                    or eff_ms != req_ms
                ):
                    errors.append(
                        f"manifest.json effective_plan.measured_slots ({eff_ms!r}) disagrees "
                        f"with requested_plan measured terminals ({req_ms!r})"
                    )
                eff_igp = eff_plan.get("inner_grid_points")
                if isinstance(eff_igp, bool) or eff_igp != len(inner_grid):
                    errors.append(
                        f"manifest.json effective_plan.inner_grid_points ({eff_igp!r}) "
                        f"disagrees with requested_plan inner_sweep length ({len(inner_grid)})"
                    )
                eff_tc = eff_plan.get("total_curves")
                if isinstance(eff_tc, bool) or eff_tc != len(fallback_curves):
                    errors.append(
                        f"manifest.json effective_plan.total_curves ({eff_tc!r}) disagrees "
                        f"with requested_plan curves ({len(fallback_curves)})"
                    )
                eff_tp = eff_plan.get("total_points")
                exp_tp = len(fallback_curves) * len(inner_grid)
                if isinstance(eff_tp, bool) or eff_tp != exp_tp:
                    errors.append(
                        f"manifest.json effective_plan.total_points ({eff_tp!r}) disagrees "
                        f"with requested_plan total points ({exp_tp})"
                    )

                # Cross-check channel provenance, simultaneous-meas eligibility, & preview cmds.
                req_terms_raw = req_plan["terminals"]
                req_inner_raw = req_plan.get("inner_sweep") or {}
                req_inner_role = (
                    req_inner_raw["role"]
                    if isinstance(req_inner_raw, dict)
                    and isinstance(req_inner_raw.get("role"), str)
                    else ""
                )
                req_outer_map: dict[str, dict[str, Any]] = {}
                for ax in req_plan.get("outer_axes") or []:
                    if isinstance(ax, dict) and isinstance(ax.get("role"), str):
                        req_outer_map[ax["role"]] = ax
                req_const_map: dict[str, dict[str, Any]] = {}
                for cb in req_plan.get("constant_biases") or []:
                    if isinstance(cb, dict) and isinstance(cb.get("role"), str):
                        req_const_map[cb["role"]] = cb

                prot_raw = req_plan.get("protection")
                req_explicit_comp = True
                if "protection" in req_plan and prot_raw is not None:
                    if not isinstance(prot_raw, dict):
                        errors.append("manifest.json requested_plan.protection must be an object")
                    else:
                        raw_exp_c = prot_raw.get("require_explicit_compliance", True)
                        if not isinstance(raw_exp_c, bool):
                            errors.append(
                                "manifest.json requested_plan.protection."
                                f"require_explicit_compliance invalid: {raw_exp_c!r}"
                            )
                        else:
                            req_explicit_comp = raw_exp_c

                acq_raw = req_plan.get("acquisition")
                acq_dict = acq_raw if isinstance(acq_raw, dict) else {}
                adc_meta_valid = True
                for int_key in (
                    "adc_mode",
                    "adc_n",
                    "hsadc_mode",
                    "hsadc_n",
                    "hradc_mode",
                    "hradc_n",
                ):
                    if int_key in acq_dict and acq_dict[int_key] is not None:
                        ival = acq_dict[int_key]
                        if isinstance(ival, bool) or not isinstance(ival, int):
                            errors.append(
                                f"manifest.json requested_plan.acquisition.{int_key} invalid: "
                                f"{ival!r}"
                            )
                            adc_meta_valid = False
                if "auto_zero" in acq_dict and acq_dict["auto_zero"] is not None:
                    if not isinstance(acq_dict["auto_zero"], bool):
                        errors.append(
                            "manifest.json requested_plan.acquisition.auto_zero invalid: "
                            f"{acq_dict['auto_zero']!r}"
                        )
                        adc_meta_valid = False

                resolved_profile = None
                if adc_meta_valid:
                    try:
                        resolved_profile = resolve_acquisition_profile(acq_dict, req_terms_raw)
                    except ValueError as exc:
                        errors.append(f"manifest.json requested_plan acquisition invalid: {exc}")
                        adc_meta_valid = False

                if resolved_profile is not None and "effective_acquisition" in eff_plan:
                    eff_acq = eff_plan["effective_acquisition"]
                    if eff_acq != resolved_profile.to_dict():
                        errors.append(
                            "manifest.json effective_plan.effective_acquisition "
                            f"({eff_acq!r}) disagrees with requested_plan "
                            f"({resolved_profile.to_dict()!r})"
                        )
                if resolved_profile is not None:
                    hsadc_pair = (resolved_profile.hsadc_mode, resolved_profile.hsadc_n)
                    hradc_pair = (resolved_profile.hradc_mode, resolved_profile.hradc_n)
                    auto_zero_val = resolved_profile.auto_zero
                else:
                    hsadc_pair = (0, 1)
                    hradc_pair = (0, 6)
                    auto_zero_val = False

                eff_channels = eff_plan.get("channels")
                if not isinstance(eff_channels, list) or len(eff_channels) != len(req_terms_raw):
                    errors.append(
                        "manifest.json effective_plan.channels must match requested_plan "
                        f"terminals count ({len(req_terms_raw)})"
                    )
                else:
                    for c_idx, (ch_obj, t_raw) in enumerate(zip(eff_channels, req_terms_raw)):
                        if not isinstance(ch_obj, dict):
                            errors.append(
                                f"manifest.json effective_plan.channels[{c_idx}] must be an object"
                            )
                            continue
                        t_role = str(t_raw["role"])
                        t_slot = t_raw["slot"]
                        if ch_obj.get("role") != t_role or ch_obj.get("slot") != t_slot:
                            errors.append(
                                f"manifest.json effective_plan.channels[{c_idx}] "
                                f"({ch_obj.get('role')!r}, slot={ch_obj.get('slot')!r}) "
                                f"disagrees with terminal ({t_role!r}, slot={t_slot})"
                            )
                            continue
                        if t_slot in parsed_slot_caps:
                            exp_mod = parsed_slot_caps[t_slot].module_type.value
                            if ch_obj.get("module_type") != exp_mod:
                                errors.append(
                                    f"manifest.json effective_plan.channels[{c_idx}].module_type "
                                    f"({ch_obj.get('module_type')!r}) disagrees with inventory "
                                    f"({exp_mod!r})"
                                )
                        t_meas_i = t_raw.get("measure_current", True)
                        t_meas_v = t_raw.get("measure_voltage", False)
                        exp_qty = "V" if t_meas_v else ("I" if t_meas_i else "NONE")
                        exp_cmm = 2 if t_meas_v else 1
                        if (
                            ch_obj.get("measure_quantity") != exp_qty
                            or ch_obj.get("cmm_mode") != exp_cmm
                        ):
                            errors.append(
                                f"manifest.json effective_plan.channels[{c_idx}] measurement "
                                f"mode disagrees with terminal {t_role!r}"
                            )
                        exp_i_code = t_raw.get("current_range_code", 0)
                        exp_v_code = t_raw.get("voltage_range_code", 0)
                        if isinstance(exp_i_code, bool) or not isinstance(exp_i_code, int):
                            err_msg = (
                                f"manifest.json requested_plan.terminals[{c_idx}]."
                                f"current_range_code invalid: {exp_i_code!r}"
                            )
                            if err_msg not in errors:
                                errors.append(err_msg)
                        elif ch_obj.get("programmed_current_range") != (
                            _describe_current_range(exp_i_code) if t_meas_i else None
                        ):
                            errors.append(
                                f"manifest.json effective_plan.channels[{c_idx}] "
                                "programmed_current_range disagrees with terminal"
                            )
                        if isinstance(exp_v_code, bool) or not isinstance(exp_v_code, int):
                            err_msg = (
                                f"manifest.json requested_plan.terminals[{c_idx}]."
                                f"voltage_range_code invalid: {exp_v_code!r}"
                            )
                            if err_msg not in errors:
                                errors.append(err_msg)
                        elif ch_obj.get("programmed_voltage_range") != (
                            _describe_voltage_range(exp_v_code) if t_meas_v else None
                        ):
                            errors.append(
                                f"manifest.json effective_plan.channels[{c_idx}] "
                                "programmed_voltage_range disagrees with terminal"
                            )
                        exp_act_i = "unknown" if t_meas_i else None
                        exp_act_v = "unknown" if t_meas_v else None
                        if (
                            "actual_current_range" in ch_obj
                            and ch_obj.get("actual_current_range") != exp_act_i
                        ) or (
                            "actual_voltage_range" in ch_obj
                            and ch_obj.get("actual_voltage_range") != exp_act_v
                        ):
                            errors.append(
                                f"manifest.json effective_plan.channels[{c_idx}] "
                                "actual range field disagrees with terminal"
                            )

                        if t_role == req_inner_role:
                            exp_axis_kind = "inner_sweep"
                            exp_src_rng = req_inner_raw.get("source_range_code", 0)
                            raw_comp = req_inner_raw.get("current_compliance_a")
                            exp_pcomp = req_inner_raw.get("power_compliance_w")
                        elif t_role in req_outer_map:
                            exp_axis_kind = "outer_axis"
                            ax_obj = req_outer_map[t_role]
                            exp_src_rng = ax_obj.get("source_range_code", 0)
                            raw_comp = ax_obj.get("current_compliance_a")
                            exp_pcomp = None
                        else:
                            exp_axis_kind = "constant_bias"
                            cb_obj = req_const_map.get(t_role)
                            exp_src_rng = cb_obj.get("source_range_code", 0) if cb_obj else 0
                            raw_comp = cb_obj.get("current_compliance_a") if cb_obj else None
                            exp_pcomp = None

                        if ch_obj.get("axis_kind") != exp_axis_kind:
                            errors.append(
                                f"manifest.json effective_plan.channels[{c_idx}].axis_kind "
                                f"({ch_obj.get('axis_kind')!r}) disagrees with {exp_axis_kind!r}"
                            )
                        if isinstance(exp_src_rng, bool) or not isinstance(exp_src_rng, int):
                            errors.append(
                                "manifest.json requested_plan source_range_code invalid for "
                                f"terminal {t_role!r}: {exp_src_rng!r}"
                            )
                        else:
                            exp_mode = "AUTO" if exp_src_rng == 0 else "LIMITED_AUTO"
                            exp_floor = (
                                None
                                if exp_src_rng == 0
                                else VOLTAGE_RANGE_FULLSCALE_V.get(exp_src_rng)
                            )
                            if (
                                ch_obj.get("source_range_code") != exp_src_rng
                                or ch_obj.get("source_range_mode") != exp_mode
                                or ch_obj.get("source_range_floor_v") != exp_floor
                            ):
                                errors.append(
                                    f"manifest.json effective_plan.channels[{c_idx}] source range "
                                    f"disagrees with requested_plan"
                                )

                        exp_comp = (
                            raw_comp
                            if raw_comp is not None
                            else (
                                _DEFAULT_UNSPECIFIED_ICOMP_A
                                if req_explicit_comp is False
                                else None
                            )
                        )
                        exp_comp_valid = (
                            exp_comp is not None
                            and not isinstance(exp_comp, bool)
                            and isinstance(exp_comp, (int, float))
                            and math.isfinite(float(exp_comp))
                        )
                        actual_comp = ch_obj.get("source_compliance_a")
                        if not exp_comp_valid:
                            errors.append(
                                f"manifest.json requested_plan compliance invalid for {t_role!r}: "
                                f"{exp_comp!r}"
                            )
                        elif (
                            isinstance(actual_comp, bool)
                            or not isinstance(actual_comp, (int, float))
                            or not math.isfinite(float(actual_comp))
                            or not math.isclose(
                                float(actual_comp),
                                float(exp_comp),
                                rel_tol=1e-9,
                                abs_tol=1e-15,
                            )
                        ):
                            errors.append(
                                f"manifest.json effective_plan.channels[{c_idx}]."
                                f"source_compliance_a ({actual_comp!r}) disagrees with "
                                f"requested_plan ({exp_comp!r})"
                            )

                        actual_pcomp = ch_obj.get("power_compliance_w")
                        if exp_pcomp is None:
                            if actual_pcomp is not None:
                                errors.append(
                                    f"manifest.json effective_plan.channels[{c_idx}]."
                                    f"power_compliance_w ({actual_pcomp!r}) expected None"
                                )
                        elif (
                            isinstance(exp_pcomp, bool)
                            or not isinstance(exp_pcomp, (int, float))
                            or not math.isfinite(float(exp_pcomp))
                        ):
                            errors.append(
                                "manifest.json requested_plan.inner_sweep.power_compliance_w "
                                f"invalid: {exp_pcomp!r}"
                            )
                        elif (
                            isinstance(actual_pcomp, bool)
                            or not isinstance(actual_pcomp, (int, float))
                            or not math.isfinite(float(actual_pcomp))
                            or not math.isclose(
                                float(actual_pcomp),
                                float(exp_pcomp),
                                rel_tol=1e-9,
                                abs_tol=1e-15,
                            )
                        ):
                            errors.append(
                                f"manifest.json effective_plan.channels[{c_idx}]."
                                f"power_compliance_w ({actual_pcomp!r}) disagrees with "
                                f"requested_plan ({exp_pcomp!r})"
                            )

                        t_adc_raw = t_raw.get("adc_type")
                        t_adc: ADCType | None = None
                        if t_adc_raw is None:
                            if (
                                resolved_profile is not None
                                and t_role in resolved_profile.terminal_adcs
                            ):
                                t_adc = resolved_profile.terminal_adcs[t_role]
                            else:
                                t_adc = ADCType.HSADC
                        elif isinstance(t_adc_raw, bool) or not isinstance(t_adc_raw, int):
                            err_msg = (
                                f"manifest.json requested_plan.terminals[{c_idx}].adc_type "
                                f"invalid: {t_adc_raw!r}"
                            )
                            if err_msg not in errors:
                                errors.append(err_msg)
                        else:
                            try:
                                t_adc = ADCType(t_adc_raw)
                            except ValueError:
                                err_msg = (
                                    f"manifest.json requested_plan.terminals[{c_idx}].adc_type "
                                    f"invalid: {t_adc_raw!r}"
                                )
                                if err_msg not in errors:
                                    errors.append(err_msg)

                        t_filter_raw = t_raw.get("filter_enabled", False)
                        if not isinstance(t_filter_raw, bool):
                            errors.append(
                                f"manifest.json requested_plan.terminals[{c_idx}]."
                                f"filter_enabled invalid: {t_filter_raw!r}"
                            )

                        if t_adc is not None and adc_meta_valid and isinstance(t_filter_raw, bool):
                            exp_adc_pair = hsadc_pair if t_adc == ADCType.HSADC else hradc_pair
                            exp_adc_src = (
                                resolved_profile.terminal_adc_sources.get(t_role)
                                if resolved_profile is not None
                                else None
                            )
                            src_mismatch = (
                                "adc_source" in ch_obj
                                and exp_adc_src is not None
                                and ch_obj.get("adc_source") != exp_adc_src
                            )
                            if (
                                ch_obj.get("adc_type") != t_adc.name
                                or ch_obj.get("adc_type_code") != int(t_adc)
                                or src_mismatch
                                or ch_obj.get("adc_integration_mode") != exp_adc_pair[0]
                                or ch_obj.get("adc_integration_mode_name")
                                != _ADC_INTEGRATION_MODE_NAMES.get(
                                    exp_adc_pair[0], str(exp_adc_pair[0])
                                )
                                or ch_obj.get("adc_integration_n") != exp_adc_pair[1]
                                or ch_obj.get("auto_zero") != auto_zero_val
                                or ch_obj.get("filter_enabled") != t_filter_raw
                            ):
                                errors.append(
                                    f"manifest.json effective_plan.channels[{c_idx}] ADC/filter "
                                    f"provenance disagrees with requested_plan"
                                )

                sim_inputs_valid = True
                exp_sim_ok = True
                for t_idx, t_raw in enumerate(req_terms_raw):
                    if not (
                        t_raw.get("measure_current", True) or t_raw.get("measure_voltage", False)
                    ):
                        continue
                    t_role_s = str(t_raw.get("role", ""))
                    t_adc_v = t_raw.get("adc_type")
                    if t_adc_v is None:
                        if (
                            resolved_profile is not None
                            and t_role_s in resolved_profile.terminal_adcs
                        ):
                            t_adc_v = int(resolved_profile.terminal_adcs[t_role_s])
                        else:
                            t_adc_v = int(ADCType.HSADC)
                    elif isinstance(t_adc_v, bool) or not isinstance(t_adc_v, int):
                        err_msg = (
                            f"manifest.json requested_plan.terminals[{t_idx}].adc_type invalid: "
                            f"{t_adc_v!r}"
                        )
                        if err_msg not in errors:
                            errors.append(err_msg)
                        sim_inputs_valid = False
                        continue
                    rng_field = (
                        "voltage_range_code"
                        if t_raw.get("measure_voltage", False)
                        else "current_range_code"
                    )
                    t_rng_v = t_raw.get(rng_field, 0)
                    if isinstance(t_rng_v, bool) or not isinstance(t_rng_v, int):
                        err_msg = (
                            f"manifest.json requested_plan.terminals[{t_idx}].{rng_field} invalid: "
                            f"{t_rng_v!r}"
                        )
                        if err_msg not in errors:
                            errors.append(err_msg)
                        sim_inputs_valid = False
                        continue
                    if t_adc_v != int(ADCType.HSADC) or not (t_rng_v < 0):
                        exp_sim_ok = False

                if "simultaneous_measurement_eligible" in eff_plan:
                    actual_sim = eff_plan["simultaneous_measurement_eligible"]
                    if not isinstance(actual_sim, bool):
                        errors.append(
                            "manifest.json effective_plan.simultaneous_measurement_eligible "
                            f"({actual_sim!r}) must be a bool"
                        )
                    elif sim_inputs_valid and actual_sim != exp_sim_ok:
                        errors.append(
                            "manifest.json effective_plan.simultaneous_measurement_eligible "
                            f"({actual_sim!r}) disagrees with requested_plan ({exp_sim_ok})"
                        )

                if "preview_commands" in eff_plan:
                    preview_raw = eff_plan["preview_commands"]
                    if not isinstance(preview_raw, list) or any(
                        not isinstance(c, str) for c in preview_raw
                    ):
                        errors.append(
                            "manifest.json effective_plan.preview_commands must be a list "
                            "of strings"
                        )
                    elif (
                        not isinstance(eff_fmt, bool)
                        and eff_fmt in (1, 5, 11, 15, 21, 25)
                        and not isinstance(eff_fmt_mode, bool)
                        and eff_fmt_mode in (0, 1)
                        and eff_family is not None
                        and req_inner_role in req_rts
                    ):
                        exp_fmt_cmd = fc.cmd_output_format(eff_fmt, eff_fmt_mode)
                        if exp_fmt_cmd not in preview_raw:
                            errors.append(
                                "manifest.json effective_plan.preview_commands missing "
                                f"{exp_fmt_cmd!r}"
                            )
                        inner_comp = req_inner_raw.get("current_compliance_a")
                        if inner_comp is None and req_explicit_comp is False:
                            inner_comp = _DEFAULT_UNSPECIFIED_ICOMP_A
                        inner_src_rng = req_inner_raw.get("source_range_code", 0)
                        inner_mode_raw = req_inner_raw.get(
                            "mode", int(SweepMode.LINEAR_SINGLE)
                        )
                        inner_pcomp = req_inner_raw.get("power_compliance_w")
                        if (
                            inner_comp is not None
                            and not isinstance(inner_comp, bool)
                            and isinstance(inner_comp, (int, float))
                            and math.isfinite(float(inner_comp))
                            and not isinstance(inner_src_rng, bool)
                            and isinstance(inner_src_rng, int)
                            and not isinstance(inner_mode_raw, bool)
                            and isinstance(inner_mode_raw, int)
                            and (
                                inner_pcomp is None
                                or (
                                    not isinstance(inner_pcomp, bool)
                                    and isinstance(inner_pcomp, (int, float))
                                    and math.isfinite(float(inner_pcomp))
                                )
                            )
                        ):
                            try:
                                exp_wv_cmd = fc.cmd_voltage_sweep(
                                    channel=req_rts[req_inner_role],
                                    mode=inner_mode_raw,
                                    v_range=inner_src_rng,
                                    start=req_inner_raw.get("start_v"),
                                    stop=req_inner_raw.get("stop_v"),
                                    step=req_inner_raw.get("steps"),
                                    icomp=inner_comp,
                                    pcomp=inner_pcomp,
                                    family=eff_family,
                                )
                            except Exception:
                                exp_wv_cmd = None
                            if exp_wv_cmd is not None and exp_wv_cmd not in preview_raw:
                                errors.append(
                                    "manifest.json effective_plan.preview_commands disagrees with "
                                    f"requested_plan inner sweep ({exp_wv_cmd!r})"
                                )

    if "execution_provenance" in manifest:
        prov = manifest["execution_provenance"]
        if not isinstance(prov, dict):
            errors.append("manifest.json execution_provenance must be an object")
        else:
            for bkey in ("smu_is_simulated", "mixed_sim_live", "mixed_sim_live_allowed"):
                if bkey in prov and not isinstance(prov[bkey], bool):
                    errors.append(
                        f"manifest.json execution_provenance.{bkey} must be a bool, "
                        f"got {prov[bkey]!r}"
                    )
            if "thermal_is_simulated" in prov and prov["thermal_is_simulated"] is not None:
                if not isinstance(prov["thermal_is_simulated"], bool):
                    errors.append(
                        "manifest.json execution_provenance.thermal_is_simulated must be "
                        f"a bool or null, got {prov['thermal_is_simulated']!r}"
                    )
            if "smu_resource" in prov and not isinstance(prov["smu_resource"], str):
                errors.append(
                    "manifest.json execution_provenance.smu_resource must be a string, "
                    f"got {prov['smu_resource']!r}"
                )
            if "thermal_resource" in prov and prov["thermal_resource"] is not None:
                if not isinstance(prov["thermal_resource"], str):
                    errors.append(
                        "manifest.json execution_provenance.thermal_resource must be "
                        f"a string or null, got {prov['thermal_resource']!r}"
                    )

    return errors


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


def _rec_thermal_channels_and_ctx(
    rec: dict[str, Any],
) -> tuple[tuple[str, ...], dict[str, Any] | None]:
    th_raw = rec.get("thermal")
    if not isinstance(th_raw, dict):
        return (), None
    chs_raw = th_raw.get("channels")
    if not isinstance(chs_raw, list) or any(not isinstance(c, str) for c in chs_raw):
        return (), th_raw
    return tuple(chs_raw), th_raw


def _expected_chunk_columns(rec: dict[str, Any], spec: RecoverySpec) -> list[str] | None:
    """Return canonical CSV column order for a committed chunk record."""
    inner_role, inner_grid, meas_terms, schema, fallback_curves = spec
    coords, _ = _validate_and_resolve_chunk_coords(rec, fallback_curves)
    if coords is None:
        return None
    outer_coords, constant_biases = coords
    th_chs, th_ctx = _rec_thermal_channels_and_ctx(rec)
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
        thermal_channels=th_chs,
        thermal_context=th_ctx,
    )
    return list(empty_df.columns)


def _candidate_column_lists(rec: dict[str, Any], spec: RecoverySpec | None) -> list[list[str]]:
    """Return canonical column schema list plus legacy v2 schema variants."""
    if spec is None:
        return []
    cols = _expected_chunk_columns(rec, spec)
    if cols is None:
        return []
    rep_col = f"reported_{spec[0]}_V"
    alarm_cols = {
        c for c in cols if c.startswith("temp_") and c.endswith(("_alarm_high", "_alarm_low"))
    }
    base_variants: list[list[str]] = [cols]
    if alarm_cols:
        no_alarm = [c for c in cols if c not in alarm_cols]
        if no_alarm not in base_variants:
            base_variants.append(no_alarm)
    candidates: list[list[str]] = []
    for base in base_variants:
        if base not in candidates:
            candidates.append(base)
        no_pt = [c for c in base if c != "is_point_valid"]
        if no_pt != base and no_pt not in candidates:
            candidates.append(no_pt)
        if rep_col in base:
            no_rep = [c for c in base if c != rep_col]
            if no_rep not in candidates:
                candidates.append(no_rep)
            no_both = [c for c in no_rep if c != "is_point_valid"]
            if no_both not in candidates:
                candidates.append(no_both)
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


def _resolve_abort_salvage_framing(rec: dict[str, Any]) -> tuple[bool, str | None]:
    if "abort_salvage_framing" not in rec:
        return False, None
    val = rec["abort_salvage_framing"]
    if not isinstance(val, bool):
        cid = rec.get("chunk_id")
        return False, (
            f"Committed chunk {cid} has invalid abort_salvage_framing type: {type(val).__name__}"
        )
    return val, None


def _rebuild_single_chunk_from_raw(
    rec: dict[str, Any],
    raw_source: bytes | Path,
    spec: RecoverySpec,
    *,
    emit_coord_errors: bool = True,
    raw_label: str | None = None,
) -> tuple[pd.DataFrame | None, list[str]]:
    """Reconstruct one committed chunk DataFrame directly from its verified raw payload."""
    inner_role, inner_grid, meas_terms, schema, fallback_curves = spec
    cid = int(rec["chunk_id"])
    coords, coord_errors = _validate_and_resolve_chunk_coords(rec, fallback_curves)
    if coords is None:
        return None, coord_errors
    outer_coords, constant_biases = coords

    chunk_errors: list[str] = list(coord_errors) if emit_coord_errors else []
    label = raw_label or (
        raw_source.name
        if isinstance(raw_source, Path)
        else str(rec.get("raw_file") or f"chunk_{cid}")
    )
    raw_wire: bytes | None = None
    try:
        if isinstance(raw_source, (bytes, bytearray)):
            raw_wire = bytes(raw_source)
        else:
            raw_wire = raw_source.read_bytes()
        raw_text = raw_wire.decode("ascii", errors="replace")
    except Exception as exc:
        chunk_errors.append(f"Failed reading raw chunk {cid} ({label}): {exc}")
        return None, chunk_errors

    allow_abort_comma, salvage_flag_err = _resolve_abort_salvage_framing(rec)
    if salvage_flag_err is not None:
        chunk_errors.append(salvage_flag_err)
    parsed: ParsedSweepResult = parse_sweep_response(
        raw_text,
        schema,
        raw_bytes=raw_wire,
        allow_abort_trailing_comma=allow_abort_comma,
    )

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

    th_chs, th_ctx = _rec_thermal_channels_and_ctx(rec)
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
        thermal_channels=th_chs,
        thermal_context=th_ctx,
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
        if _is_forensic_only_record(rec):
            rec_rows = rec.get("row_count")
            if (
                rec_rows != 0
                or rec.get("is_complete") is not False
                or rec.get("incomplete_reason") != "abort_readback_error"
            ):
                cid = int(rec.get("chunk_id", -1))
                rebuild_errors.append(
                    f"Forensic-only chunk {cid} has invalid row_count={rec_rows!r}, "
                    f"is_complete={rec.get('is_complete')!r}, "
                    f"or incomplete_reason={rec.get('incomplete_reason')!r}"
                )
            continue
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


def _nums_close_or_both_nan(
    actual: Any, expected: Any, *, rel_tol: float, abs_tol: float
) -> bool:
    if isinstance(actual, (bool, np.bool_, str, bytes)):
        return False
    if not isinstance(actual, (int, float, np.number)):
        return False
    try:
        a = float(actual)
        e = float(expected)
    except (TypeError, ValueError):
        return False
    if math.isnan(a) and math.isnan(e):
        return True
    if not (math.isfinite(a) and math.isfinite(e)):
        return False
    return math.isclose(a, e, rel_tol=rel_tol, abs_tol=abs_tol)


def _strict_bool_match(actual: Any, expected: Any) -> bool:
    if not isinstance(actual, (bool, np.bool_)):
        return False
    return bool(actual) is bool(expected)


def _strict_nullable_bool_match(actual: Any, expected: Any) -> bool:
    act_na = bool(pd.isna(actual))
    exp_na = bool(pd.isna(expected))
    if act_na or exp_na:
        return act_na and exp_na
    return _strict_bool_match(actual, expected)


def _strict_int_match(actual: Any, expected: Any) -> bool:
    if isinstance(actual, (bool, np.bool_)) or not isinstance(actual, (int, np.integer)):
        return False
    return int(actual) == int(expected)


def _compare_csv_chunk_with_rebuilt_raw(
    cid: int,
    csv_df: pd.DataFrame,
    rebuilt_df: pd.DataFrame,
    *,
    spec: RecoverySpec,
    allow_missing_reported: bool = False,
) -> list[str]:
    """Compare a CSV chunk slice against canonical rows rebuilt from verified raw."""
    errors: list[str] = []
    if len(csv_df) != len(rebuilt_df):
        errors.append(
            f"Chunk {cid} CSV row count ({len(csv_df)}) disagrees with verified raw capture "
            f"({len(rebuilt_df)})"
        )
        return errors
    if len(rebuilt_df) == 0:
        return errors

    inner_role, _inner_grid, meas_terms, schema, _fallback = spec
    expected_cols = list(rebuilt_df.columns)
    rep_col = f"reported_{inner_role}_V"

    exact_int_cols = ["chunk_id", "point_index"]
    exact_bool_cols = ["is_chunk_complete"]
    set_cols = [c for c in expected_cols if c.startswith("set_") and c.endswith("_V")]
    meas_num_cols: list[str] = []
    status_cols: list[str] = []
    meas_bool_cols: list[str] = []
    for term in meas_terms:
        role = term.role
        suffix = "V" if term.measure_voltage else "I"
        unit = "V" if term.measure_voltage else "A"
        meas_num_cols.append(f"meas_{role}_{suffix}_{unit}")
        status_cols.append(f"status_{role}_{suffix}")
        meas_bool_cols.append(f"valid_{role}_{suffix}")
        meas_bool_cols.append(f"comp_{role}_{suffix}")
        if schema.timestamps_enabled:
            meas_num_cols.append(f"meas_{role}_t_s")

    for col in exact_int_cols:
        if col not in csv_df.columns:
            errors.append(f"CSV missing {col} column for chunk {cid}")
            continue
        actual_vals = csv_df[col].tolist()
        exp_vals = rebuilt_df[col].tolist()
        for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
            if not _strict_int_match(act, exp):
                errors.append(
                    f"Chunk {cid} CSV {col} row {row_idx} ({act!r}) disagrees with verified raw "
                    f"({exp!r})"
                )
                break

    for col in exact_bool_cols + meas_bool_cols:
        if col not in csv_df.columns:
            errors.append(f"CSV missing {col} column for chunk {cid}")
            continue
        actual_vals = csv_df[col].tolist()
        exp_vals = rebuilt_df[col].tolist()
        for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
            if not _strict_bool_match(act, exp):
                errors.append(
                    f"Chunk {cid} CSV {col} row {row_idx} ({act!r}) disagrees with verified raw "
                    f"({exp!r})"
                )
                break

    if "is_point_valid" in csv_df.columns:
        actual_vals = csv_df["is_point_valid"].tolist()
        exp_vals = rebuilt_df["is_point_valid"].tolist()
        for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
            if not _strict_bool_match(act, exp):
                errors.append(
                    f"Chunk {cid} CSV is_point_valid row {row_idx} ({act!r}) disagrees with "
                    f"verified raw ({exp!r})"
                )
                break
    elif not allow_missing_reported:
        errors.append(f"CSV missing is_point_valid column for chunk {cid}")

    if "timestamp_utc" not in csv_df.columns:
        errors.append(f"CSV missing timestamp_utc column for chunk {cid}")
    else:
        actual_vals = csv_df["timestamp_utc"].tolist()
        exp_vals = rebuilt_df["timestamp_utc"].tolist()
        for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
            exp_s = "" if exp is None else str(exp)
            act_s = "" if (isinstance(act, float) and math.isnan(act)) or act is None else act
            if not isinstance(act_s, str) or act_s != exp_s:
                errors.append(
                    f"Chunk {cid} CSV timestamp_utc row {row_idx} ({act!r}) disagrees with "
                    f"verified raw ({exp_s!r})"
                )
                break

    if "monotonic_s" not in csv_df.columns:
        errors.append(f"CSV missing monotonic_s column for chunk {cid}")
    else:
        actual_vals = csv_df["monotonic_s"].tolist()
        exp_vals = rebuilt_df["monotonic_s"].tolist()
        for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
            if not _nums_close_or_both_nan(act, exp, rel_tol=1e-9, abs_tol=1e-9):
                errors.append(
                    f"Chunk {cid} CSV monotonic_s row {row_idx} ({act!r}) disagrees with "
                    f"verified raw ({exp!r})"
                )
                break

    for col in set_cols:
        if col not in csv_df.columns:
            errors.append(f"CSV missing {col} column for chunk {cid}")
            continue
        actual_vals = csv_df[col].tolist()
        exp_vals = rebuilt_df[col].tolist()
        for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
            if not _nums_close_or_both_nan(act, exp, rel_tol=1e-9, abs_tol=1e-12):
                errors.append(
                    f"Chunk {cid} CSV {col} row {row_idx} ({act!r}) disagrees with verified raw "
                    f"({exp!r})"
                )
                break

    if rep_col in csv_df.columns:
        actual_vals = csv_df[rep_col].tolist()
        exp_vals = rebuilt_df[rep_col].tolist()
        for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
            if not _nums_close_or_both_nan(act, exp, rel_tol=1e-9, abs_tol=0.0):
                errors.append(
                    f"Chunk {cid} CSV {rep_col} row {row_idx} ({act!r}) disagrees with verified "
                    f"raw ({exp!r})"
                )
                break
    elif not allow_missing_reported:
        errors.append(f"CSV missing {rep_col} column for chunk {cid}")

    for col in meas_num_cols:
        if col not in csv_df.columns:
            errors.append(f"CSV missing {col} column for chunk {cid}")
            continue
        actual_vals = csv_df[col].tolist()
        exp_vals = rebuilt_df[col].tolist()
        for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
            if not _nums_close_or_both_nan(act, exp, rel_tol=1e-9, abs_tol=0.0):
                errors.append(
                    f"Chunk {cid} CSV {col} row {row_idx} ({act!r}) disagrees with verified raw "
                    f"({exp!r})"
                )
                break

    for col in status_cols:
        if col not in csv_df.columns:
            errors.append(f"CSV missing {col} column for chunk {cid}")
            continue
        actual_vals = csv_df[col].tolist()
        exp_vals = rebuilt_df[col].tolist()
        for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
            if not isinstance(act, str) or act != str(exp):
                errors.append(
                    f"Chunk {cid} CSV {col} row {row_idx} ({act!r}) disagrees with verified raw "
                    f"({exp!r})"
                )
                break

    # Cross-check any thermal provenance columns present in rebuilt_df.
    for col in expected_cols:
        is_th_col = col in (
            "set_temperature_K",
            "heater_output_pct",
            "thermal_stabilized",
            "thermal_drift_ok",
        ) or col.startswith(("meas_temp_", "temp_"))
        if not is_th_col:
            continue
        is_alarm_col = col.startswith("temp_") and col.endswith(("_alarm_high", "_alarm_low"))
        if col not in csv_df.columns:
            if (
                allow_missing_reported
                and is_alarm_col
                and bool(rebuilt_df[col].isna().all())
            ):
                continue
            errors.append(f"CSV missing {col} column for chunk {cid}")
            continue
        actual_vals = csv_df[col].tolist()
        exp_vals = rebuilt_df[col].tolist()
        if is_alarm_col:
            for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
                if not _strict_nullable_bool_match(act, exp):
                    errors.append(
                        f"Chunk {cid} CSV {col} row {row_idx} ({act!r}) disagrees with "
                        f"journal thermal record ({exp!r})"
                    )
                    break
        elif col in ("thermal_stabilized", "thermal_drift_ok") or col.endswith("_valid"):
            for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
                if not _strict_bool_match(act, exp):
                    errors.append(
                        f"Chunk {cid} CSV {col} row {row_idx} ({act!r}) disagrees with "
                        f"journal thermal record ({exp!r})"
                    )
                    break
        elif col.endswith("_status") or col.endswith("_utc"):
            for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
                exp_s = "" if exp is None else str(exp)
                act_s = "" if (isinstance(act, float) and math.isnan(act)) or act is None else act
                if not isinstance(act_s, str) or act_s != exp_s:
                    errors.append(
                        f"Chunk {cid} CSV {col} row {row_idx} ({act!r}) disagrees with "
                        f"journal thermal record ({exp_s!r})"
                    )
                    break
        else:
            for row_idx, (act, exp) in enumerate(zip(actual_vals, exp_vals)):
                if not _nums_close_or_both_nan(act, exp, rel_tol=1e-9, abs_tol=1e-9):
                    errors.append(
                        f"Chunk {cid} CSV {col} row {row_idx} ({act!r}) disagrees with "
                        f"journal thermal record ({exp!r})"
                    )
                    break

    return errors


def _validate_committed_chunks_against_spec(
    *,
    committed_records: Sequence[dict[str, Any]],
    spec: RecoverySpec,
    valid_domain_cids: set[int] | None = None,
    verified_raw_bytes_by_cid: dict[int, bytes] | None = None,
    prefix_df: pd.DataFrame | None = None,
    header_cols: Sequence[str] = (),
    check_header_cols: bool = False,
    check_csv_rows: bool = False,
    check_coords: bool = True,
    check_raw_name: bool = True,
    require_canonical_header: bool = False,
) -> list[str]:
    """Validate committed chunks, CSV slices, and raw payloads against manifest RecoverySpec."""
    errors: list[str] = []
    inner_role, inner_grid, _, schema, fallback_curves = spec
    if check_header_cols and committed_records:
        cand_cols_list = _candidate_column_lists(committed_records[0], spec)
        if cand_cols_list:
            expected_allowed = cand_cols_list[:1] if require_canonical_header else cand_cols_list
            if list(header_cols) not in expected_allowed:
                errors.append("data.csv header columns disagree with manifest schema")

    if check_csv_rows and schema.fmt_mode == 1 and schema.source_type == "V":
        dist_sweep_peak_v = (
            abs(float(schema.source_peak_v))
            if schema.source_peak_v is not None
            else max((abs(float(x)) for x in inner_grid), default=0.0)
        )
        unres_reasons = check_source_grid_distinguishable(
            inner_grid,
            source_range_code=schema.source_range_code,
            fmt=schema.fmt,
            sweep_mode=schema.sweep_mode,
            steps=schema.steps,
            source_module_type=schema.source_module_type,
            sweep_peak_v=dist_sweep_peak_v,
            power_compliance_w=schema.source_power_compliance_w,
            current_compliance_a=schema.source_current_compliance_a,
        )
        if unres_reasons:
            errors.append(unres_reasons[0])

    raw_map = verified_raw_bytes_by_cid or {}
    row_offset = 0
    for rec in committed_records:
        cid = int(rec["chunk_id"])
        rec_rows = int(rec.get("row_count", 0))
        if valid_domain_cids is not None and cid not in valid_domain_cids:
            row_offset += rec_rows
            continue

        if check_coords:
            _, c_errs = _validate_and_resolve_chunk_coords(rec, fallback_curves)
            errors.extend(c_errs)

        if check_raw_name:
            raw_rel = rec.get("raw_file")
            if isinstance(raw_rel, str):
                raw_rel_norm = raw_rel.replace("\\", "/")
                raw_name_match = re.fullmatch(r"raw/chunk_(\d+)\.txt", raw_rel_norm)
                if raw_name_match is not None and int(raw_name_match.group(1)) != cid:
                    errors.append(
                        f"Committed raw_file {raw_rel!r} does not match chunk_id {cid}"
                    )

        if rec.get("is_complete") is True:
            exp_pts_rec = rec.get("expected_points")
            if isinstance(exp_pts_rec, bool) or exp_pts_rec != schema.expected_points:
                errors.append(
                    f"Journal expected_points ({exp_pts_rec!r}) for chunk {cid} disagrees with "
                    f"manifest schema ({schema.expected_points})"
                )
            if rec_rows != len(inner_grid):
                errors.append(
                    f"Complete chunk {cid} row_count ({rec_rows}) disagrees with manifest inner "
                    f"grid length ({len(inner_grid)})"
                )

        if check_csv_rows and prefix_df is not None:
            sub = (
                prefix_df.iloc[row_offset : row_offset + rec_rows]
                if rec_rows > 0
                else prefix_df.iloc[0:0]
            )
            if rec_rows > 0:
                if "chunk_id" not in sub.columns:
                    errors.append(f"data.csv missing chunk_id column for chunk {cid}")
                else:
                    bad_ids = [
                        val
                        for val in sub["chunk_id"].tolist()
                        if isinstance(val, bool) or val != cid
                    ]
                    if bad_ids:
                        errors.append(
                            f"CSV chunk_id mismatch for journal chunk {cid}: found {bad_ids!r}"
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
                            errors.append(
                                f"CSV {col} values for chunk {cid} disagree with compiled "
                                f"manifest plan ({exp_val})"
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
                        or not math.isclose(
                            float(v),
                            exp_v,
                            rel_tol=1e-9,
                            abs_tol=1e-12,
                        )
                        for v, exp_v in zip(vals, inner_grid)
                    ):
                        errors.append(
                            f"CSV {inner_set_col} values for chunk {cid} "
                            "disagree with compiled inner sweep grid"
                        )
                inner_rep_col = f"reported_{inner_role}_V"
                if schema.fmt_mode == 1 and inner_rep_col in sub.columns:
                    vals = sub[inner_rep_col].tolist()
                    sweep_peak_v = (
                        abs(float(schema.source_peak_v))
                        if schema.source_peak_v is not None
                        else max((abs(float(x)) for x in inner_grid), default=0.0)
                    )
                    rep_bad = any(
                        isinstance(v, bool)
                        or not isinstance(v, (int, float))
                        or not math.isfinite(float(v))
                        or not source_value_matches_expected_point(
                            float(v),
                            exp_v,
                            source_range_code=schema.source_range_code,
                            fmt=schema.fmt,
                            explicit_tolerance=schema.source_value_tolerance,
                            source_module_type=schema.source_module_type,
                            sweep_peak_v=sweep_peak_v,
                            power_compliance_w=schema.source_power_compliance_w,
                            current_compliance_a=schema.source_current_compliance_a,
                        )
                        for v, exp_v in zip(vals, inner_grid)
                    )
                    if not rep_bad:
                        for p_i in range(len(vals) - 1):
                            if schema.sweep_mode.is_double and p_i == schema.steps - 1:
                                continue
                            d_exp = inner_grid[p_i + 1] - inner_grid[p_i]
                            if abs(d_exp) <= 1e-12:
                                continue
                            d_act = float(vals[p_i + 1]) - float(vals[p_i])
                            if (d_exp > 0.0 and not (d_act > 0.0)) or (
                                d_exp < 0.0 and not (d_act < 0.0)
                            ):
                                rep_bad = True
                                break
                    if rep_bad:
                        errors.append(
                            f"CSV {inner_rep_col} values for chunk {cid} "
                            "disagree with compiled inner sweep grid"
                        )

        if cid in raw_map:
            if _is_forensic_only_record(rec):
                f_err = _validate_forensic_only_record(rec)
                if f_err is not None:
                    errors.append(f_err)
                row_offset += rec_rows
                continue
            rebuilt_df, raw_errs = _rebuild_single_chunk_from_raw(
                rec,
                raw_map[cid],
                spec,
                emit_coord_errors=False,
                raw_label=str(rec.get("raw_file") or f"chunk_{cid}"),
            )
            errors.extend(raw_errs)
            allow_abort_comma, salvage_flag_err = _resolve_abort_salvage_framing(rec)
            if salvage_flag_err is not None:
                errors.append(salvage_flag_err)
            raw_text = raw_map[cid].decode("ascii", errors="replace")
            raw_parsed = parse_sweep_response(
                raw_text,
                schema,
                raw_bytes=raw_map[cid],
                allow_abort_trailing_comma=allow_abort_comma,
            )
            if rec.get("is_complete") is True and not raw_parsed.is_complete:
                detail = raw_parsed.incomplete_reason or "; ".join(raw_parsed.anomalies)
                msg = (
                    f"Verified raw chunk {cid} disagrees with manifest schema "
                    f"(FMT {schema.fmt}): {detail}"
                )
                if msg not in errors:
                    errors.append(msg)
            elif raw_text.strip() and raw_parsed.total_tokens_parsed == 0:
                errors.append(
                    f"Verified raw chunk {cid} yielded 0 tokens under manifest schema "
                    f"(FMT {schema.fmt})"
                )
            if (
                check_csv_rows
                and prefix_df is not None
                and rebuilt_df is not None
                and (rec_rows > 0 or len(rebuilt_df) > 0)
            ):
                sub = (
                    prefix_df.iloc[row_offset : row_offset + rec_rows]
                    if rec_rows > 0
                    else prefix_df.iloc[0:0]
                )
                errors.extend(
                    _compare_csv_chunk_with_rebuilt_raw(
                        cid,
                        sub,
                        rebuilt_df,
                        spec=spec,
                        allow_missing_reported=not require_canonical_header,
                    )
                )

        row_offset += rec_rows
    return errors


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

    status_dtypes = _csv_col_dtypes(use_cols)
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
        run_dir = Path(run_dir)
        if (
            isinstance(expected_chunks, bool)
            or not isinstance(expected_chunks, int)
            or expected_chunks < 0
        ):
            raise StorageError(
                f"Invalid RunStore expected_chunks={expected_chunks!r}; expected int >= 0"
            )
        if run_dir.exists():
            if not run_dir.is_dir():
                raise StorageError(f"RunStore path {run_dir} exists and is not a directory")
            try:
                has_entries = any(run_dir.iterdir())
            except OSError as exc:
                raise StorageError(
                    f"Failed inspecting RunStore directory {run_dir}: {exc}"
                ) from exc
            if has_entries:
                raise StorageError(
                    f"Refusing to open existing non-empty archive {run_dir} for writing; "
                    "use RunStore.recover(run_dir) to inspect existing runs or "
                    "RunStore.create_run(...) to create a new run"
                )
        self.run_dir = run_dir
        self.expected_chunks = expected_chunks
        self.manifest_path = run_dir / "manifest.json"
        self.status_path = run_dir / "status.json"
        self.chunks_path = run_dir / "chunks.jsonl"
        self.data_csv_path = run_dir / "data.csv"
        self.raw_dir = run_dir / "raw"

        self._committed_ids: set[int] = set()
        self._committed_records: list[_CommittedChunkExpectation] = []
        self._completed_chunks: int = 0
        self._incomplete_chunks: int = 0
        self._last_chunk_id: int | None = None
        self._csv_columns: list[str] = []
        self._csv_columns_set: bool = False
        self._csv_header_written: bool = False
        self._finalized: bool = False
        self._completed_commit_state: Literal["not_committed", "committed", "uncertain"] = (
            "not_committed"
        )
        self._terminal_state: str | None = None
        self._provisional_state: str | None = None
        self._provisional_error: str | None = None
        self._manifest_sha256: str | None = None
        self._recovery_spec: RecoverySpec | None = None

    def _audit_journal(self) -> _JournalAudit:
        """Inspect chunks.jsonl without mutating in-memory RunStore state."""
        if not self.chunks_path.exists():
            return _JournalAudit(
                exists=False,
                unreadable_error=None,
                corrupt_lines=0,
                duplicate_ids=0,
                committed_ids=set(),
                completed=0,
                incomplete=0,
                last_cid=None,
            )
        if not self.chunks_path.is_file():
            return _JournalAudit(
                exists=True,
                unreadable_error="chunks.jsonl is not a regular file",
                corrupt_lines=0,
                duplicate_ids=0,
                committed_ids=set(),
                completed=0,
                incomplete=0,
                last_cid=None,
            )
        try:
            raw_lines = self.chunks_path.read_bytes().splitlines()
        except OSError as exc:
            return _JournalAudit(
                exists=True,
                unreadable_error=str(exc),
                corrupt_lines=0,
                duplicate_ids=0,
                committed_ids=set(),
                completed=0,
                incomplete=0,
                last_cid=None,
            )

        committed_ids: set[int] = set()
        records_list: list[dict[str, Any]] = []
        line_sha_list: list[str] = []
        completed = 0
        incomplete = 0
        corrupt_lines = 0
        duplicate_ids = 0
        last_cid: int | None = None
        for raw_line in raw_lines:
            if not raw_line.strip():
                continue
            try:
                rec = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                corrupt_lines += 1
                continue
            if not isinstance(rec, dict):
                corrupt_lines += 1
                continue
            cid = rec.get("chunk_id")
            if isinstance(cid, bool) or not isinstance(cid, int) or cid < 0:
                corrupt_lines += 1
                continue
            if cid in committed_ids:
                duplicate_ids += 1
                continue
            raw_rel = rec.get("raw_file")
            if (
                not isinstance(raw_rel, str)
                or not raw_rel.strip()
                or raw_rel.startswith(("/", "\\"))
                or Path(raw_rel).is_absolute()
                or ".." in raw_rel.replace("\\", "/").split("/")
            ):
                corrupt_lines += 1
                continue
            row_count = rec.get("row_count", 0)
            if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 0:
                corrupt_lines += 1
                continue
            if "is_complete" in rec and not isinstance(rec["is_complete"], bool):
                corrupt_lines += 1
                continue
            if "forensic_only" in rec and not isinstance(rec["forensic_only"], bool):
                corrupt_lines += 1
                continue
            committed_ids.add(cid)
            records_list.append(rec)
            line_sha_list.append(hashlib.sha256(raw_line).hexdigest())
            last_cid = cid
            if rec.get("is_complete") is True:
                completed += 1
            else:
                incomplete += 1

        return _JournalAudit(
            exists=True,
            unreadable_error=None,
            corrupt_lines=corrupt_lines,
            duplicate_ids=duplicate_ids,
            committed_ids=committed_ids,
            completed=completed,
            incomplete=incomplete,
            last_cid=last_cid,
            records=tuple(records_list),
            line_sha256s=tuple(line_sha_list),
        )

    def _best_effort_counts_from_audit(
        self, audit: _JournalAudit
    ) -> tuple[int, int, int | None]:
        if audit.unreadable_error is not None:
            return self._completed_chunks, self._incomplete_chunks, self._last_chunk_id
        return audit.completed, audit.incomplete, audit.last_cid

    @property
    def completed_commit_state(self) -> Literal["not_committed", "committed", "uncertain"]:
        """Return monotonic COMPLETED commit status observed by this RunStore."""
        return self._completed_commit_state

    @classmethod
    def create_run(
        cls,
        out_root: str | Path,
        compiled: CompiledExperimentPlan,
        inventory: MainframeInventory,
        requested_plan: ExperimentPlan,
        *,
        thermal_inventory: Any = None,
        execution_provenance: dict[str, Any] | None = None,
    ) -> RunStore:
        root = Path(out_root)
        try:
            _mkdir_durable(root, exist_ok=True, fsync_dir=_fsync_directory)
        except OSError as exc:
            raise StorageError(f"Failed creating run output root {root}: {exc}") from exc
        slug = _sanitize_slug(requested_plan.name)
        now = datetime.now(timezone.utc)
        stamp = now.strftime("%Y%m%d_%H%M%SZ")

        run_dir: Path | None = None
        for _ in range(16):
            short_id = uuid.uuid4().hex[:8]
            candidate = root / f"{stamp}_{short_id}_{slug}"
            try:
                _mkdir_durable(candidate, exist_ok=False, fsync_dir=_fsync_directory)
                run_dir = candidate
                break
            except FileExistsError:
                continue
            except OSError as exc:
                raise StorageError(
                    f"Failed creating run directory {candidate}: {exc}"
                ) from exc
        if run_dir is None:
            raise StorageError(f"Unable to allocate unique run directory under {root}")

        store = cls(run_dir, expected_chunks=compiled.total_curves)
        try:
            _mkdir_durable(store.raw_dir, exist_ok=True, fsync_dir=_fsync_directory)
        except OSError as exc:
            raise StorageError(
                f"Failed creating raw chunk directory {store.raw_dir}: {exc}"
            ) from exc

        units_meta: dict[str, str] = {
            "voltage": "V",
            "current": "A",
            "power": "W",
            "time": "s",
        }
        if requested_plan.thermal is not None:
            units_meta["temperature"] = "K"
        manifest: dict[str, Any] = {
            "schema_version": 2,
            "run_id": run_dir.name,
            "created_utc": now.isoformat(),
            "pyvar3_version": pyvar3.__version__,
            "git_commit": _detect_pyvar3_git_commit(),
            "working_dir_git_commit": _detect_working_dir_git_commit(),
            "units": units_meta,
            "requested_plan": requested_plan.to_dict(),
            "effective_plan": compiled.to_dict(),
            "inventory": inventory.to_dict(),
        }
        if execution_provenance is not None:
            manifest["execution_provenance"] = dict(execution_provenance)
        if requested_plan.thermal is not None:
            th_meta: dict[str, Any] = {
                "mode": requested_plan.thermal.mode,
                "control_loop": requested_plan.thermal.control_loop,
                "control_channel": requested_plan.thermal.control_channel,
                "monitor_channels": list(requested_plan.thermal.monitor_channels),
                "sensor_labels": dict(requested_plan.thermal.sensor_labels),
                "abort_thermal_policy": requested_plan.thermal.abort_thermal_policy,
                "inventory": (
                    thermal_inventory.to_dict()
                    if thermal_inventory is not None and hasattr(thermal_inventory, "to_dict")
                    else thermal_inventory
                ),
                "junction_temperature_measured": False,
                "limitations": (
                    "Temperatures reflect cryostat/stage sensor readings from Lake Shore "
                    "Model 335, not direct DUT junction temperature."
                ),
            }
            if execution_provenance is not None:
                if "thermal_is_simulated" in execution_provenance:
                    th_meta["is_simulated"] = execution_provenance["thermal_is_simulated"]
                if "thermal_resource" in execution_provenance:
                    th_meta["resource"] = execution_provenance["thermal_resource"]
            manifest["thermal"] = th_meta
        manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False)
        store._manifest_sha256 = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
        store._recovery_spec = _build_recovery_spec(manifest)
        _atomic_write_text(store.manifest_path, manifest_text)
        store._write_status(state="RUNNING", shutdown_report=None, error=None)
        return store

    def _build_status_payload(
        self,
        *,
        state: str,
        shutdown_report: ShutdownReport | None,
        error: str | None,
        close_errors: Sequence[str] = (),
        completed_chunks: int | None = None,
        incomplete_chunks: int | None = None,
        last_chunk_id: Any = _UNSET,
        timing_summary: dict[str, Any] | None = None,
        thermal_shutdown_report: dict[str, Any] | None = None,
        stabilization_reports: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "run_id": self.run_dir.name,
            "state": state,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "expected_chunks": self.expected_chunks,
            "completed_chunks": (
                self._completed_chunks if completed_chunks is None else completed_chunks
            ),
            "incomplete_chunks": (
                self._incomplete_chunks if incomplete_chunks is None else incomplete_chunks
            ),
            "last_chunk_id": (
                self._last_chunk_id if last_chunk_id is _UNSET else last_chunk_id
            ),
            "manifest_sha256": self._manifest_sha256,
            "error": error,
            "close_errors": list(close_errors),
            "shutdown_report": shutdown_report.to_dict() if shutdown_report else None,
        }
        if timing_summary is not None:
            payload["timing_summary"] = timing_summary
        if thermal_shutdown_report is not None:
            payload["thermal_shutdown_report"] = thermal_shutdown_report
        if stabilization_reports is not None:
            payload["stabilization_reports"] = list(stabilization_reports)
        return payload

    def _write_status(
        self,
        *,
        state: str,
        shutdown_report: ShutdownReport | None,
        error: str | None,
        close_errors: Sequence[str] = (),
        completed_chunks: int | None = None,
        incomplete_chunks: int | None = None,
        last_chunk_id: Any = _UNSET,
        on_replace_attempted: Callable[[], None] | None = None,
        on_replaced: Callable[[], None] | None = None,
        timing_summary: dict[str, Any] | None = None,
        thermal_shutdown_report: dict[str, Any] | None = None,
        stabilization_reports: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        payload = self._build_status_payload(
            state=state,
            shutdown_report=shutdown_report,
            error=error,
            close_errors=close_errors,
            completed_chunks=completed_chunks,
            incomplete_chunks=incomplete_chunks,
            last_chunk_id=last_chunk_id,
            timing_summary=timing_summary,
            thermal_shutdown_report=thermal_shutdown_report,
            stabilization_reports=stabilization_reports,
        )
        _atomic_write_text(
            self.status_path,
            json.dumps(payload, indent=2, ensure_ascii=False),
            on_replace_attempted=on_replace_attempted,
            on_replaced=on_replaced,
        )

    def _resolve_recovery_spec(self) -> RecoverySpec | None:
        if self._recovery_spec is not None:
            return self._recovery_spec
        if self.manifest_path.is_file():
            manifest = json.loads(self.manifest_path.read_bytes().decode("utf-8"))
            if isinstance(manifest, dict):
                self._recovery_spec = _build_recovery_spec(manifest)
                return self._recovery_spec
        return None

    def commit_chunk(self, chunk: SweepChunk) -> ChunkReceipt:
        """Persist raw payload, CSV slice, JSONL record, and checkpoint atomically."""
        if self._completed_commit_state in ("committed", "uncertain"):
            raise StorageError(
                f"Cannot commit chunk {chunk.chunk_id}: RunStore with "
                f"completed_commit_state={self._completed_commit_state!r}"
            )
        if self._terminal_state is not None or self._finalized:
            state_desc = self._terminal_state or self._provisional_state or "FINALIZED"
            raise StorageError(
                f"Cannot commit chunk {chunk.chunk_id}: RunStore already finalized ({state_desc!r})"
            )
        if self._provisional_state is not None:
            raise StorageError(
                f"Cannot commit chunk {chunk.chunk_id}: RunStore already entered shutdown "
                f"checkpoint {self._provisional_state!r}"
            )
        readable_disk, disk_state = self._probe_status_state_on_disk()
        if readable_disk and disk_state in (_TERMINAL_STATUS_STATES | {"FINALIZING"}):
            raise StorageError(
                f"Cannot commit chunk {chunk.chunk_id}: archive status on disk is {disk_state!r}"
            )
        if (
            isinstance(chunk.chunk_id, bool)
            or not isinstance(chunk.chunk_id, int)
            or chunk.chunk_id < 0
            or chunk.chunk_id >= self.expected_chunks
        ):
            raise StorageError(
                f"Chunk chunk_id {chunk.chunk_id!r} out of expected range "
                f"0..{self.expected_chunks - 1}"
            )
        if chunk.chunk_id in self._committed_ids:
            raise StorageError(f"Duplicate chunk_id {chunk.chunk_id} rejected by RunStore")
        if self._last_chunk_id is not None and chunk.chunk_id <= self._last_chunk_id:
            raise StorageError(
                f"Out-of-order chunk_id {chunk.chunk_id} after {self._last_chunk_id}"
            )

        df = chunk.dataframe
        cols = list(df.columns)
        if not self._csv_columns_set:
            expected_cols = cols
        elif cols != self._csv_columns:
            raise StorageError(
                f"Chunk {chunk.chunk_id} column schema mismatch: {cols} != {self._csv_columns}"
            )
        else:
            expected_cols = self._csv_columns

        raw_rel = Path("raw") / f"chunk_{chunk.chunk_id:06d}.txt"
        raw_abs = self.run_dir / raw_rel
        raw_bytes = (
            chunk.parsed.raw_bytes
            if chunk.parsed.raw_bytes is not None
            else chunk.parsed.raw_text.encode("utf-8")
        )
        raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        spec = self._resolve_recovery_spec()
        if spec is not None:
            pre_rec = {
                "chunk_id": chunk.chunk_id,
                "outer_coords": dict(chunk.outer_coords),
                "constant_biases": dict(chunk.constant_biases),
                "row_count": len(df),
                "expected_points": chunk.parsed.schema.expected_points,
                "is_complete": chunk.parsed.is_complete,
                "incomplete_reason": chunk.parsed.incomplete_reason,
                "anomalies": list(chunk.parsed.anomalies),
                "raw_file": raw_rel.as_posix(),
                "completed_utc": chunk.completed_utc,
                "monotonic_s": chunk.monotonic_s,
            }
            if chunk.thermal_context is not None:
                pre_rec["thermal"] = chunk.thermal_context
            if chunk.parsed.abort_salvage_framing:
                pre_rec["abort_salvage_framing"] = True
            is_forensic_abort_readback = (
                not chunk.parsed.is_complete
                and chunk.parsed.incomplete_reason == "abort_readback_error"
                and len(df) == 0
                and chunk.parsed.total_tokens_parsed == 0
            )
            if is_forensic_abort_readback:
                _coords, coord_errs = _validate_and_resolve_chunk_coords(pre_rec, spec[4])
                if coord_errs:
                    raise StorageError(
                        f"Cannot commit chunk {chunk.chunk_id}: " + "; ".join(coord_errs)
                    )
                canon_cols = _expected_chunk_columns(pre_rec, spec)
                if canon_cols is not None and list(df.columns) != canon_cols:
                    raise StorageError(
                        f"Chunk {chunk.chunk_id} column schema disagrees with canonical raw "
                        f"schema: {list(df.columns)} != {canon_cols}"
                    )
            else:
                rebuilt_df, raw_errs = _rebuild_single_chunk_from_raw(
                    pre_rec,
                    raw_bytes,
                    spec,
                    emit_coord_errors=True,
                    raw_label=raw_rel.as_posix(),
                )
                if raw_errs:
                    raise StorageError(
                        f"Cannot commit chunk {chunk.chunk_id}: " + "; ".join(raw_errs)
                    )
                if rebuilt_df is not None:
                    if list(df.columns) != list(rebuilt_df.columns):
                        raise StorageError(
                            f"Chunk {chunk.chunk_id} column schema disagrees with canonical raw "
                            f"schema: {list(df.columns)} != {list(rebuilt_df.columns)}"
                        )
                    cmp_errs = _compare_csv_chunk_with_rebuilt_raw(
                        chunk.chunk_id,
                        df,
                        rebuilt_df,
                        spec=spec,
                        allow_missing_reported=False,
                    )
                    if cmp_errs:
                        raise StorageError(
                            f"Cannot commit chunk {chunk.chunk_id}: " + "; ".join(cmp_errs)
                        )

        if not self._csv_columns_set:
            self._csv_columns = expected_cols
            self._csv_columns_set = True

        try:
            with open(raw_abs, "xb") as rf:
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
        csv_bytes = csv_text.encode("utf-8")
        csv_sha256 = hashlib.sha256(csv_bytes).hexdigest()
        csv_byte_len = len(csv_bytes)

        try:
            with open(self.data_csv_path, "a", encoding="utf-8", newline="") as cf:
                cf.write(csv_text)
                cf.flush()
                os.fsync(cf.fileno())
        except OSError as exc:
            raise StorageError(
                f"Failed appending chunk {chunk.chunk_id} to data.csv: {exc}"
            ) from exc
        self._csv_header_written = True

        committed_utc = datetime.now(timezone.utc).isoformat()
        is_forensic_chunk = (
            not chunk.parsed.is_complete
            and chunk.parsed.incomplete_reason == "abort_readback_error"
            and len(df) == 0
        )
        record = {
            "chunk_id": chunk.chunk_id,
            "outer_coords": dict(chunk.outer_coords),
            "constant_biases": dict(chunk.constant_biases),
            "row_count": len(df),
            "expected_points": chunk.parsed.schema.expected_points,
            "is_complete": chunk.parsed.is_complete,
            "incomplete_reason": chunk.parsed.incomplete_reason,
            "forensic_only": is_forensic_chunk,
            "anomalies": list(chunk.parsed.anomalies),
            "raw_file": raw_rel.as_posix(),
            "raw_sha256": raw_sha256,
            "csv_sha256": csv_sha256,
            "started_utc": chunk.started_utc,
            "completed_utc": chunk.completed_utc,
            "committed_utc": committed_utc,
            "monotonic_s": chunk.monotonic_s,
        }
        if chunk.thermal_context is not None:
            record["thermal"] = chunk.thermal_context
        if chunk.parsed.abort_salvage_framing:
            record["abort_salvage_framing"] = True
        record_body = json.dumps(record, ensure_ascii=False)
        record_line = record_body + "\n"
        line_sha256 = hashlib.sha256(record_body.encode("utf-8")).hexdigest()
        expectation = _CommittedChunkExpectation(
            chunk_id=chunk.chunk_id,
            line_sha256=line_sha256,
            raw_rel=raw_rel.as_posix(),
            raw_sha256=raw_sha256,
            csv_sha256=csv_sha256,
            csv_byte_len=csv_byte_len,
            row_count=len(df),
            is_complete=chunk.parsed.is_complete,
        )

        try:
            with open(self.chunks_path, "a", encoding="utf-8", newline="") as jf:
                jf.write(record_line)
                jf.flush()
                os.fsync(jf.fileno())
            self._committed_ids.add(chunk.chunk_id)
            self._committed_records.append(expectation)
            self._last_chunk_id = chunk.chunk_id
            if chunk.parsed.is_complete:
                self._completed_chunks += 1
            else:
                self._incomplete_chunks += 1
            _fsync_directory(self.run_dir)
        except OSError as exc:
            audit = self._audit_journal()
            if audit.unreadable_error is None:
                self._committed_ids = set(audit.committed_ids)
                self._committed_records = [
                    r for r in self._committed_records if r.chunk_id in audit.committed_ids
                ]
                self._completed_chunks = audit.completed
                self._incomplete_chunks = audit.incomplete
                self._last_chunk_id = audit.last_cid
            raise StorageError(
                f"Failed committing chunk {chunk.chunk_id} to chunks.jsonl: {exc}"
            ) from exc

        self._write_status(state="RUNNING", shutdown_report=None, error=None)

        return ChunkReceipt(
            chunk_id=chunk.chunk_id,
            row_count=len(df),
            is_complete=chunk.parsed.is_complete,
            raw_file=raw_rel.as_posix(),
            raw_sha256=raw_sha256,
            committed_utc=committed_utc,
        )

    def _check_status_mutable(self, action: str) -> None:
        if self._completed_commit_state in ("committed", "uncertain"):
            raise StorageError(
                f"Cannot {action} on RunStore with "
                f"completed_commit_state={self._completed_commit_state!r}"
            )
        if self._terminal_state is not None:
            raise StorageError(
                f"Cannot {action} on RunStore already finalized as {self._terminal_state!r}"
            )
        readable_disk, disk_state = self._probe_status_state_on_disk()
        if readable_disk and disk_state == "COMPLETED":
            self._completed_commit_state = "committed"
            self._terminal_state = "COMPLETED"
            self._finalized = True
            raise StorageError(
                f"Cannot {action} on RunStore already finalized as 'COMPLETED' on disk"
            )
        if (
            readable_disk
            and self._provisional_state is None
            and disk_state in _TERMINAL_STATUS_STATES
        ):
            self._terminal_state = disk_state
            self._finalized = True
            raise StorageError(
                f"Cannot {action} on RunStore already finalized as {disk_state!r} on disk"
            )

    def _validate_monotonic_transition(
        self,
        next_state: str,
        *,
        error: str | None,
        allow_completed: bool,
    ) -> str | None:
        allowed = _PROVISIONAL_STATES | ({"COMPLETED"} if allow_completed else frozenset())
        if next_state not in allowed:
            raise StorageError(f"Invalid RunStore status transition target: {next_state!r}")
        prev = self._provisional_state
        if next_state == "COMPLETED":
            if prev in ("ABORTED", "FAILED", "UNKNOWN_OUTPUT_STATE"):
                raise StorageError(
                    f"Cannot finalize COMPLETED after provisional state {prev!r}"
                )
            return error
        if prev is not None and prev in _PROVISIONAL_SEVERITY:
            if _PROVISIONAL_SEVERITY[next_state] < _PROVISIONAL_SEVERITY[prev]:
                raise StorageError(
                    f"Cannot downgrade persisted provisional state {prev!r} to {next_state!r}"
                )
        if error is None and self._provisional_error and next_state in (
            "FAILED",
            "ABORTED",
            "UNKNOWN_OUTPUT_STATE",
        ):
            return self._provisional_error
        return error

    def _probe_status_state_on_disk(self) -> tuple[bool, str | None]:
        try:
            raw = self.status_path.read_text(encoding="utf-8")
            payload = json.loads(raw)
        except (OSError, ValueError):
            return False, None
        if not isinstance(payload, dict):
            return False, None
        st = payload.get("state")
        return True, st if isinstance(st, str) else None

    def _write_guarded_status(
        self,
        *,
        next_state: str,
        shutdown_report: ShutdownReport,
        error: str | None,
        close_errors: Sequence[str],
        completed_chunks: int,
        incomplete_chunks: int,
        last_chunk_id: int | None,
        as_terminal: bool,
        timing_summary: dict[str, Any] | None = None,
        thermal_shutdown_report: dict[str, Any] | None = None,
        stabilization_reports: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        """Persist status.json while preventing downgrade if post-replace sync fails."""
        prev_completed_state = self._completed_commit_state
        prev_terminal = self._terminal_state
        prev_provisional = self._provisional_state
        prev_prov_err = self._provisional_error
        prev_finalized = self._finalized

        replace_attempted = False
        replaced_confirmed = False

        def _on_replace_attempted() -> None:
            nonlocal replace_attempted
            replace_attempted = True
            if next_state == "COMPLETED":
                self._completed_commit_state = "uncertain"
                self._finalized = True
            elif as_terminal:
                self._terminal_state = next_state
                self._provisional_state = next_state
                self._provisional_error = error
                self._finalized = True
            else:
                self._provisional_state = next_state
                self._provisional_error = error

        def _on_replaced() -> None:
            nonlocal replaced_confirmed
            replaced_confirmed = True
            if next_state == "COMPLETED":
                self._completed_commit_state = "committed"
                self._finalized = True

        try:
            self._write_status(
                state=next_state,
                shutdown_report=shutdown_report,
                error=error,
                close_errors=close_errors,
                completed_chunks=completed_chunks,
                incomplete_chunks=incomplete_chunks,
                last_chunk_id=last_chunk_id,
                on_replace_attempted=_on_replace_attempted,
                on_replaced=_on_replaced,
                timing_summary=timing_summary,
                thermal_shutdown_report=thermal_shutdown_report,
                stabilization_reports=stabilization_reports,
            )
        except BaseException:
            if replace_attempted:
                if next_state == "COMPLETED":
                    self._probe_completed_commit_once()
                elif not replaced_confirmed:
                    readable, disk_state = self._probe_status_state_on_disk()
                    if readable and disk_state == next_state:
                        self._provisional_state = next_state
                        self._provisional_error = error
                        if as_terminal:
                            self._terminal_state = next_state
                            self._finalized = True
                    elif readable and disk_state == "COMPLETED":
                        self._completed_commit_state = "committed"
                        self._terminal_state = "COMPLETED"
                        self._provisional_state = "COMPLETED"
                        self._finalized = True
                    elif readable and disk_state in (
                        "UNKNOWN_OUTPUT_STATE",
                        "FAILED",
                        "ABORTED",
                    ):
                        if disk_state == prev_provisional:
                            self._completed_commit_state = prev_completed_state
                            self._terminal_state = prev_terminal
                            self._provisional_state = prev_provisional
                            self._provisional_error = prev_prov_err
                            self._finalized = prev_finalized
                        else:
                            self._provisional_state = disk_state
                            self._provisional_error = error
                            self._terminal_state = prev_terminal
                            self._finalized = prev_finalized
                    elif readable:
                        self._completed_commit_state = prev_completed_state
                        self._terminal_state = prev_terminal
                        self._provisional_state = prev_provisional
                        self._provisional_error = prev_prov_err
                        self._finalized = prev_finalized
            raise

        if next_state == "COMPLETED":
            self._completed_commit_state = "committed"
            self._terminal_state = "COMPLETED"
            self._provisional_state = "COMPLETED"
            self._provisional_error = error
            self._finalized = True
        elif as_terminal:
            self._terminal_state = next_state
            self._provisional_state = next_state
            self._provisional_error = error
            self._finalized = True
        else:
            if self._provisional_state is None or next_state != "FINALIZING":
                self._provisional_state = next_state
                self._provisional_error = error

    def checkpoint_shutdown(
        self,
        *,
        shutdown_report: ShutdownReport,
        close_errors: Sequence[str] = (),
        timing_summary: dict[str, Any] | None = None,
        thermal_shutdown_report: dict[str, Any] | None = None,
        stabilization_reports: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        """Record verified electrical shutdown state before blocking on user callbacks."""
        self._check_status_mutable("checkpoint shutdown")
        audit = self._audit_journal()
        completed_cnt, incomplete_cnt, last_cid = self._best_effort_counts_from_audit(audit)
        if not shutdown_report.confirmed_safe:
            err_msg = "; ".join(shutdown_report.errors) or shutdown_report.reason
            eff_err = self._validate_monotonic_transition(
                "UNKNOWN_OUTPUT_STATE", error=err_msg, allow_completed=False
            )
            self._write_guarded_status(
                next_state="UNKNOWN_OUTPUT_STATE",
                shutdown_report=shutdown_report,
                error=eff_err,
                close_errors=close_errors,
                completed_chunks=completed_cnt,
                incomplete_chunks=incomplete_cnt,
                last_chunk_id=last_cid,
                as_terminal=False,
                timing_summary=timing_summary,
                thermal_shutdown_report=thermal_shutdown_report,
                stabilization_reports=stabilization_reports,
            )
            return "UNKNOWN_OUTPUT_STATE"
        if close_errors:
            close_msg = (
                "Hardware safe shutdown verified, but releasing the VISA resource failed: "
                + "; ".join(close_errors)
            )
            eff_err = self._validate_monotonic_transition(
                "FAILED", error=close_msg, allow_completed=False
            )
            self._write_guarded_status(
                next_state="FAILED",
                shutdown_report=shutdown_report,
                error=eff_err,
                close_errors=close_errors,
                completed_chunks=completed_cnt,
                incomplete_chunks=incomplete_cnt,
                last_chunk_id=last_cid,
                as_terminal=False,
                timing_summary=timing_summary,
                thermal_shutdown_report=thermal_shutdown_report,
                stabilization_reports=stabilization_reports,
            )
            return "FAILED"
        self._validate_monotonic_transition("FINALIZING", error=None, allow_completed=False)
        self._write_guarded_status(
            next_state="FINALIZING",
            shutdown_report=shutdown_report,
            error=None,
            close_errors=(),
            completed_chunks=completed_cnt,
            incomplete_chunks=incomplete_cnt,
            last_chunk_id=last_cid,
            as_terminal=False,
            timing_summary=timing_summary,
            thermal_shutdown_report=thermal_shutdown_report,
            stabilization_reports=stabilization_reports,
        )
        return "FINALIZING"

    def checkpoint_provisional_status(
        self,
        requested_state: str,
        *,
        shutdown_report: ShutdownReport,
        error: str | None = None,
        close_errors: Sequence[str] = (),
        timing_summary: dict[str, Any] | None = None,
        thermal_shutdown_report: dict[str, Any] | None = None,
        stabilization_reports: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        """Persist or enrich a provisional non-COMPLETED teardown status without sealing."""
        self._check_status_mutable("checkpoint provisional status")
        if requested_state not in _PROVISIONAL_STATES:
            raise StorageError(
                f"Invalid provisional status requested: {requested_state!r}"
            )
        audit = self._audit_journal()
        completed_cnt, incomplete_cnt, last_cid = self._best_effort_counts_from_audit(audit)
        if audit.unreadable_error is None:
            self._committed_ids = set(audit.committed_ids)
            self._completed_chunks = audit.completed
            self._incomplete_chunks = audit.incomplete
            self._last_chunk_id = audit.last_cid
        if not shutdown_report.confirmed_safe:
            next_state = "UNKNOWN_OUTPUT_STATE"
        elif requested_state == "FAILED" or close_errors:
            next_state = "FAILED"
        elif (
            incomplete_cnt > 0
            or completed_cnt < self.expected_chunks
            or requested_state == "ABORTED"
        ):
            next_state = "ABORTED"
        elif error is not None:
            next_state = "FAILED"
        else:
            next_state = requested_state
        eff_err = self._validate_monotonic_transition(
            next_state, error=error, allow_completed=False
        )
        self._write_guarded_status(
            next_state=next_state,
            shutdown_report=shutdown_report,
            error=eff_err,
            close_errors=close_errors,
            completed_chunks=completed_cnt,
            incomplete_chunks=incomplete_cnt,
            last_chunk_id=last_cid,
            as_terminal=False,
            timing_summary=timing_summary,
            thermal_shutdown_report=thermal_shutdown_report,
            stabilization_reports=stabilization_reports,
        )
        return next_state

    def seal_provisional(self) -> str:
        """Seal an already-persisted non-COMPLETED provisional checkpoint as immutable."""
        self._check_status_mutable("seal provisional status")
        if self._provisional_state not in ("FAILED", "ABORTED", "UNKNOWN_OUTPUT_STATE"):
            raise StorageError(
                f"Cannot seal non-terminal provisional state {self._provisional_state!r}"
            )
        self._terminal_state = self._provisional_state
        self._finalized = True
        return self._terminal_state

    def is_completed_on_disk(self) -> bool:
        """Return True iff status.json on disk already records state == 'COMPLETED'."""
        if self._completed_commit_state == "committed":
            return True
        try:
            raw = self.status_path.read_text(encoding="utf-8")
            payload = json.loads(raw)
        except (OSError, ValueError):
            return False
        if isinstance(payload, dict) and payload.get("state") == "COMPLETED":
            self._completed_commit_state = "committed"
            self._finalized = True
            return True
        return False

    def _probe_completed_commit_once(
        self,
    ) -> Literal["not_committed", "committed", "uncertain"]:
        if self._completed_commit_state == "committed":
            return "committed"
        try:
            raw = self.status_path.read_text(encoding="utf-8")
            payload = json.loads(raw)
        except (OSError, ValueError):
            self._completed_commit_state = "uncertain"
            self._finalized = True
            return "uncertain"
        if not isinstance(payload, dict):
            self._completed_commit_state = "uncertain"
            self._finalized = True
            return "uncertain"
        if payload.get("state") == "COMPLETED":
            self._completed_commit_state = "committed"
            self._finalized = True
            return "committed"
        self._completed_commit_state = "not_committed"
        self._finalized = False
        return "not_committed"

    def _verify_completion_evidence(
        self, audit: _JournalAudit
    ) -> tuple[bytes | None, dict[int, bytes], bytes | None]:
        """Verify manifest, journal digests, and raw/CSV payloads match committed state."""
        manifest_raw_bytes: bytes | None = None
        if self._manifest_sha256 is not None:
            if not self.manifest_path.is_file():
                raise StorageError("Cannot finalize COMPLETED: manifest.json is missing")
            try:
                manifest_raw_bytes = self.manifest_path.read_bytes()
            except OSError as exc:
                raise StorageError(
                    f"Cannot finalize COMPLETED: failed reading manifest.json: {exc}"
                ) from exc
            actual_msha = hashlib.sha256(manifest_raw_bytes).hexdigest()
            if actual_msha != self._manifest_sha256:
                raise StorageError(
                    "Cannot finalize COMPLETED: manifest.json SHA-256 mismatch "
                    f"(expected {self._manifest_sha256}, got {actual_msha})"
                )

        rdir_resolved = self.run_dir.resolve()
        verified_raw_bytes_by_cid: dict[int, bytes] = {}
        csv_raw_bytes: bytes | None = None
        if self._committed_records:
            if len(audit.records) != len(self._committed_records):
                raise StorageError(
                    "Cannot finalize COMPLETED: chunks.jsonl record count disagrees with "
                    f"committed state ({len(audit.records)} != {len(self._committed_records)})"
                )
            for rec, line_sha, exp in zip(
                audit.records, audit.line_sha256s, self._committed_records
            ):
                if rec.get("chunk_id") != exp.chunk_id or line_sha != exp.line_sha256:
                    raise StorageError(
                        "Cannot finalize COMPLETED: chunks.jsonl digest mismatch for "
                        f"chunk {exp.chunk_id}"
                    )
                raw_file = self.run_dir / exp.raw_rel
                try:
                    raw_resolved = raw_file.resolve()
                    if rdir_resolved not in raw_resolved.parents or not raw_file.is_file():
                        raise StorageError(
                            f"Cannot finalize COMPLETED: missing raw chunk file {exp.raw_rel}"
                        )
                    raw_bytes = raw_file.read_bytes()
                    actual_raw_sha = hashlib.sha256(raw_bytes).hexdigest()
                except StorageError:
                    raise
                except OSError as exc:
                    raise StorageError(
                        f"Cannot finalize COMPLETED: failed reading {exp.raw_rel}: {exc}"
                    ) from exc
                if actual_raw_sha != exp.raw_sha256:
                    raise StorageError(
                        f"Cannot finalize COMPLETED: raw SHA-256 mismatch for chunk {exp.chunk_id}"
                    )
                verified_raw_bytes_by_cid[exp.chunk_id] = raw_bytes

            if not self.data_csv_path.is_file():
                raise StorageError("Cannot finalize COMPLETED: data.csv is missing")
            csv_parts: list[bytes] = []
            try:
                with open(self.data_csv_path, "rb") as cf:
                    for exp in self._committed_records:
                        chunk_bytes = cf.read(exp.csv_byte_len)
                        if len(chunk_bytes) != exp.csv_byte_len:
                            raise StorageError(
                                "Cannot finalize COMPLETED: data.csv truncated at chunk "
                                f"{exp.chunk_id}"
                            )
                        actual_csv_sha = hashlib.sha256(chunk_bytes).hexdigest()
                        if actual_csv_sha != exp.csv_sha256:
                            raise StorageError(
                                "Cannot finalize COMPLETED: data.csv SHA-256 mismatch at chunk "
                                f"{exp.chunk_id}"
                            )
                        csv_parts.append(chunk_bytes)
                    if cf.read(1):
                        raise StorageError(
                            "Cannot finalize COMPLETED: data.csv has unexpected trailing bytes"
                        )
            except StorageError:
                raise
            except OSError as exc:
                raise StorageError(
                    f"Cannot finalize COMPLETED: failed reading data.csv: {exc}"
                ) from exc
            csv_raw_bytes = b"".join(csv_parts)
            return manifest_raw_bytes, verified_raw_bytes_by_cid, csv_raw_bytes

        if not audit.records:
            return manifest_raw_bytes, verified_raw_bytes_by_cid, csv_raw_bytes

        total_expected_rows = 0
        for rec in audit.records:
            cid = int(rec["chunk_id"])
            raw_rel = str(rec["raw_file"])
            raw_sha = rec.get("raw_sha256")
            csv_sha = rec.get("csv_sha256")
            if not isinstance(raw_sha, str) or not raw_sha:
                raise StorageError(
                    f"Cannot finalize COMPLETED: missing raw_sha256 for chunk {cid}"
                )
            if not isinstance(csv_sha, str) or not csv_sha:
                raise StorageError(
                    f"Cannot finalize COMPLETED: missing csv_sha256 for chunk {cid}"
                )
            raw_file = self.run_dir / raw_rel
            try:
                raw_resolved = raw_file.resolve()
                if rdir_resolved not in raw_resolved.parents or not raw_file.is_file():
                    raise StorageError(
                        f"Cannot finalize COMPLETED: missing raw chunk file {raw_rel}"
                    )
                raw_bytes = raw_file.read_bytes()
                actual_raw_sha = hashlib.sha256(raw_bytes).hexdigest()
            except StorageError:
                raise
            except OSError as exc:
                raise StorageError(
                    f"Cannot finalize COMPLETED: failed reading {raw_rel}: {exc}"
                ) from exc
            if actual_raw_sha != raw_sha:
                raise StorageError(
                    f"Cannot finalize COMPLETED: raw SHA-256 mismatch for chunk {cid}"
                )
            verified_raw_bytes_by_cid[cid] = raw_bytes
            total_expected_rows += int(rec.get("row_count", 0))

        if total_expected_rows > 0:
            if not self.data_csv_path.is_file():
                raise StorageError("Cannot finalize COMPLETED: data.csv is missing")
            try:
                csv_bytes = self.data_csv_path.read_bytes()
            except OSError as exc:
                raise StorageError(
                    f"Cannot finalize COMPLETED: failed reading data.csv: {exc}"
                ) from exc
            csv_records = _split_csv_record_bytes(csv_bytes)
            if len(csv_records) != 1 + total_expected_rows:
                raise StorageError(
                    f"Cannot finalize COMPLETED: data.csv record count ({len(csv_records) - 1}) "
                    f"!= committed row total ({total_expected_rows})"
                )
            cursor = 0
            for idx, rec in enumerate(audit.records):
                cid = int(rec["chunk_id"])
                need_lines = int(rec.get("row_count", 0)) + (1 if idx == 0 else 0)
                chunk_slice = csv_records[cursor : cursor + need_lines]
                cursor += need_lines
                actual_csv_sha = hashlib.sha256(b"".join(chunk_slice)).hexdigest()
                if actual_csv_sha != rec["csv_sha256"]:
                    raise StorageError(
                        f"Cannot finalize COMPLETED: data.csv SHA-256 mismatch at chunk {cid}"
                    )
            csv_raw_bytes = csv_bytes
        return manifest_raw_bytes, verified_raw_bytes_by_cid, csv_raw_bytes

    def _verify_completed_semantics(
        self,
        *,
        audit: _JournalAudit,
        manifest_raw_bytes: bytes | None,
        verified_raw_bytes_by_cid: dict[int, bytes],
        csv_raw_bytes: bytes | None,
        shutdown_report: ShutdownReport,
        out_completed: int,
        out_incomplete: int,
        out_last_cid: int | None,
        error: str | None,
        close_errors: Sequence[str],
    ) -> None:
        """Enforce full recovery-equivalent semantic and shutdown checks before COMPLETED."""
        actual_ids = [int(rec["chunk_id"]) for rec in audit.records]
        expected_ids = list(range(self.expected_chunks))
        if actual_ids != expected_ids:
            raise StorageError(
                "Cannot finalize COMPLETED: committed chunk_id sequence "
                f"{actual_ids!r} disagrees with expected range 0..{self.expected_chunks - 1}"
            )
        for rec in audit.records:
            if rec.get("abort_salvage_framing") is True:
                raise StorageError(
                    f"Cannot finalize COMPLETED: chunk {rec.get('chunk_id')} used abort salvage "
                    "framing"
                )

        if manifest_raw_bytes is None:
            if not self.manifest_path.is_file():
                raise StorageError("Cannot finalize COMPLETED: manifest.json is missing")
            try:
                manifest_raw_bytes = self.manifest_path.read_bytes()
            except OSError as exc:
                raise StorageError(
                    f"Cannot finalize COMPLETED: failed reading manifest.json: {exc}"
                ) from exc
        try:
            manifest = json.loads(manifest_raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise StorageError(
                f"Cannot finalize COMPLETED: corrupt manifest.json: {exc}"
            ) from exc
        if not isinstance(manifest, dict):
            raise StorageError(
                "Cannot finalize COMPLETED: invalid manifest.json root type "
                f"{type(manifest).__name__}"
            )

        spec: RecoverySpec | None = None
        spec_error: str | None = None
        try:
            spec = _build_recovery_spec(manifest)
        except Exception as exc:
            spec_error = f"Cannot rebuild from raw chunks: invalid manifest metadata ({exc})"

        try:
            manifest_errors = _validate_manifest_metadata(manifest, spec, spec_error)
        except Exception as exc:
            manifest_errors = [f"Invalid manifest.json metadata ({exc})"]
        if manifest_errors:
            raise StorageError(
                "Cannot finalize COMPLETED: " + "; ".join(manifest_errors)
            )
        assert spec is not None

        total_expected_rows = sum(int(rec.get("row_count", 0)) for rec in audit.records)
        prefix_df: pd.DataFrame | None = None
        header_cols: list[str] = []
        if total_expected_rows > 0:
            if csv_raw_bytes is None:
                if not self.data_csv_path.is_file():
                    raise StorageError("Cannot finalize COMPLETED: data.csv is missing")
                try:
                    csv_raw_bytes = self.data_csv_path.read_bytes()
                except OSError as exc:
                    raise StorageError(
                        f"Cannot finalize COMPLETED: failed reading data.csv: {exc}"
                    ) from exc
            raw_csv_records = _split_csv_record_bytes(csv_raw_bytes)
            if len(raw_csv_records) != 1 + total_expected_rows:
                raise StorageError(
                    "Cannot finalize COMPLETED: data.csv record count "
                    f"({max(0, len(raw_csv_records) - 1)}) != committed row total "
                    f"({total_expected_rows})"
                )
            parsed_hdr, hdr_err = _safe_csv_parse_row(raw_csv_records[0])
            if hdr_err is not None or parsed_hdr is None:
                raise StorageError(
                    f"Cannot finalize COMPLETED: failed parsing data.csv header: {hdr_err}"
                )
            header_cols = parsed_hdr
            status_dtypes = _csv_col_dtypes(header_cols)
            prefix_text = b"".join(raw_csv_records[: 1 + total_expected_rows]).decode(
                "utf-8", errors="replace"
            )
            try:
                prefix_df = pd.read_csv(io.StringIO(prefix_text), dtype=status_dtypes)
            except Exception as exc:
                raise StorageError(
                    f"Cannot finalize COMPLETED: failed parsing data.csv: {exc}"
                ) from exc
            if len(prefix_df) != total_expected_rows:
                raise StorageError(
                    "Cannot finalize COMPLETED: data.csv yielded "
                    f"{len(prefix_df)}/{total_expected_rows} row(s)"
                )

        chunk_errors = _validate_committed_chunks_against_spec(
            committed_records=audit.records,
            spec=spec,
            valid_domain_cids=set(expected_ids),
            verified_raw_bytes_by_cid=verified_raw_bytes_by_cid,
            prefix_df=prefix_df,
            header_cols=header_cols,
            check_header_cols=(prefix_df is not None),
            check_csv_rows=(prefix_df is not None),
            check_coords=True,
            check_raw_name=True,
            require_canonical_header=True,
        )
        if chunk_errors:
            raise StorageError(
                "Cannot finalize COMPLETED: " + "; ".join(chunk_errors)
            )

        candidate_status = self._build_status_payload(
            state="COMPLETED",
            shutdown_report=shutdown_report,
            error=error,
            close_errors=close_errors,
            completed_chunks=out_completed,
            incomplete_chunks=out_incomplete,
            last_chunk_id=out_last_cid,
        )
        status_errors = _validate_status_metadata(
            manifest, candidate_status, audit.records, self.expected_chunks
        )
        if status_errors:
            raise StorageError(
                "Cannot finalize COMPLETED: " + "; ".join(status_errors)
            )

    def finalize(
        self,
        requested_state: str,
        *,
        shutdown_report: ShutdownReport,
        error: str | None = None,
        close_errors: Sequence[str] = (),
        timing_summary: dict[str, Any] | None = None,
        thermal_shutdown_report: dict[str, Any] | None = None,
        stabilization_reports: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        """Finalize run status, strictly forbidding COMPLETED on incomplete or unsafe runs."""
        self._check_status_mutable("finalize")
        if requested_state not in _TERMINAL_STATUS_STATES:
            raise StorageError(f"Invalid terminal status requested: {requested_state!r}")
        is_successful_completion = (
            requested_state == "COMPLETED"
            and shutdown_report.confirmed_safe
            and error is None
            and not close_errors
        )
        if is_successful_completion and self._provisional_state in (
            "FAILED",
            "ABORTED",
            "UNKNOWN_OUTPUT_STATE",
        ):
            raise StorageError(
                "Cannot finalize COMPLETED after provisional state "
                f"{self._provisional_state!r}"
            )
        audit = self._audit_journal()
        manifest_raw_bytes: bytes | None = None
        verified_raw_bytes_by_cid: dict[int, bytes] = {}
        csv_raw_bytes: bytes | None = None
        if is_successful_completion:
            if audit.unreadable_error is not None:
                raise StorageError(
                    "Cannot finalize COMPLETED: unreadable chunks.jsonl: "
                    f"{audit.unreadable_error}"
                )
            if audit.corrupt_lines > 0 or audit.duplicate_ids > 0:
                raise StorageError(
                    "Cannot finalize COMPLETED: chunks.jsonl has "
                    f"{audit.corrupt_lines} corrupt and "
                    f"{audit.duplicate_ids} duplicate record(s)"
                )
            if not audit.exists and (self._committed_ids or self.expected_chunks > 0):
                raise StorageError("Cannot finalize COMPLETED: chunks.jsonl is missing")
            if (
                audit.committed_ids != self._committed_ids
                or audit.completed != self._completed_chunks
                or audit.incomplete != self._incomplete_chunks
            ):
                raise StorageError(
                    "Cannot finalize COMPLETED: chunks.jsonl evidence "
                    f"({audit.completed} complete, {audit.incomplete} incomplete, "
                    f"{len(audit.committed_ids)} ids) disagrees with in-memory committed state "
                    f"({self._completed_chunks} complete, {self._incomplete_chunks} incomplete, "
                    f"{len(self._committed_ids)} ids)"
                )
            manifest_raw_bytes, verified_raw_bytes_by_cid, csv_raw_bytes = (
                self._verify_completion_evidence(audit)
            )
            out_completed = audit.completed
            out_incomplete = audit.incomplete
            out_last_cid = audit.last_cid
        else:
            out_completed, out_incomplete, out_last_cid = self._best_effort_counts_from_audit(
                audit
            )
            if audit.unreadable_error is None:
                self._committed_ids = set(audit.committed_ids)
                self._completed_chunks = audit.completed
                self._incomplete_chunks = audit.incomplete
                self._last_chunk_id = audit.last_cid

        if not shutdown_report.confirmed_safe:
            final_state = "UNKNOWN_OUTPUT_STATE"
        elif requested_state == "FAILED" or close_errors or self._provisional_state == "FAILED":
            final_state = "FAILED"
        elif (
            out_incomplete > 0
            or out_completed < self.expected_chunks
            or requested_state == "ABORTED"
        ):
            final_state = "ABORTED"
        elif error is not None:
            final_state = "FAILED"
        elif requested_state == "COMPLETED":
            final_state = "COMPLETED"
        else:
            final_state = requested_state

        effective_error = self._validate_monotonic_transition(
            final_state, error=error, allow_completed=True
        )

        if final_state == "COMPLETED":
            self._verify_completed_semantics(
                audit=audit,
                manifest_raw_bytes=manifest_raw_bytes,
                verified_raw_bytes_by_cid=verified_raw_bytes_by_cid,
                csv_raw_bytes=csv_raw_bytes,
                shutdown_report=shutdown_report,
                out_completed=out_completed,
                out_incomplete=out_incomplete,
                out_last_cid=out_last_cid,
                error=effective_error,
                close_errors=close_errors,
            )

        self._write_guarded_status(
            next_state=final_state,
            shutdown_report=shutdown_report,
            error=effective_error,
            close_errors=close_errors,
            completed_chunks=out_completed,
            incomplete_chunks=out_incomplete,
            last_chunk_id=out_last_cid,
            as_terminal=True,
            timing_summary=timing_summary,
            thermal_shutdown_report=thermal_shutdown_report,
            stabilization_reports=stabilization_reports,
        )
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
            manifest_raw_bytes = manifest_path.read_bytes()
            manifest = json.loads(manifest_raw_bytes.decode("utf-8"))
            if not isinstance(manifest, dict):
                raise StorageError(
                    f"Invalid manifest.json root type in {rdir}: {type(manifest).__name__}"
                )
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(f"Corrupt manifest.json in {rdir}: {exc}") from exc
        actual_manifest_sha = hashlib.sha256(manifest_raw_bytes).hexdigest()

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
        verified_raw_bytes_by_cid: dict[int, bytes] = {}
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
                if "forensic_only" in rec and not isinstance(rec["forensic_only"], bool):
                    integrity_errors.append(
                        f"Invalid forensic_only in JSONL line {idx + 1}: {rec['forensic_only']!r}"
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

                if raw_path_ok:
                    try:
                        if not raw_file.is_file():
                            integrity_errors.append(f"Missing raw chunk file {raw_rel}")
                        else:
                            raw_bytes = raw_file.read_bytes()
                            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                            expected_sha = rec.get("raw_sha256")
                            if actual_sha != expected_sha:
                                integrity_errors.append(
                                    f"Raw SHA-256 mismatch for chunk {cid}: "
                                    f"expected {expected_sha}, got {actual_sha}"
                                )
                            elif cid_in_domain and raw_file_matches_cid:
                                verified_raw_bytes_by_cid[cid] = raw_bytes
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
        else:
            integrity_errors.append("Missing chunks.jsonl")

        forensic_cids: set[int] = set()
        has_contradictory_forensic_rows = False
        for rec in committed_records:
            if _is_forensic_only_record(rec):
                cid = int(rec["chunk_id"])
                forensic_cids.add(cid)
                f_err = _validate_forensic_only_record(rec)
                if f_err is not None and f_err not in integrity_errors:
                    integrity_errors.append(f_err)
                if int(rec.get("row_count", 0)) > 0:
                    has_contradictory_forensic_rows = True

        spec: RecoverySpec | None = None
        spec_error: str | None = None
        try:
            spec = _build_recovery_spec(manifest)
        except Exception as exc:
            spec_error = f"Cannot rebuild from raw chunks: invalid manifest metadata ({exc})"

        try:
            manifest_errors = _validate_manifest_metadata(manifest, spec, spec_error)
        except Exception as exc:
            manifest_errors = [f"Invalid manifest.json metadata ({exc})"]
        if status_loaded and "manifest_sha256" in status and status["manifest_sha256"] is not None:
            exp_msha = status["manifest_sha256"]
            if not isinstance(exp_msha, str) or exp_msha != actual_manifest_sha:
                msha_err = (
                    "manifest.json SHA-256 mismatch against status.json manifest_sha256: "
                    f"expected {exp_msha!r}, got {actual_manifest_sha!r}"
                )
                manifest_errors.append(msha_err)
                if msha_err not in status_errors:
                    status_errors.append(msha_err)
        manifest_valid = len(manifest_errors) == 0
        for m_err in manifest_errors:
            if m_err not in integrity_errors:
                integrity_errors.append(m_err)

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
        legacy_no_pt_valid_cids: set[int] = set()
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
            status_dtypes = _csv_col_dtypes(header_cols)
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
                    elif cid in valid_domain_cids and cid not in forensic_cids:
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
                    if (
                        cid not in valid_domain_cids
                        or cid in verified_csv_slices
                        or cid in forensic_cids
                    ):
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
                        and int(rec["chunk_id"]) not in forensic_cids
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
                            fast_spec_errors: list[str] = []
                            if spec is not None:
                                fast_spec_errors = _validate_committed_chunks_against_spec(
                                    committed_records=committed_records,
                                    spec=spec,
                                    valid_domain_cids=valid_domain_cids,
                                    verified_raw_bytes_by_cid=verified_raw_bytes_by_cid,
                                    prefix_df=prefix_df,
                                    header_cols=header_cols,
                                    check_header_cols=True,
                                    check_csv_rows=True,
                                    check_coords=False,
                                    check_raw_name=False,
                                )
                            if has_contradictory_forensic_rows:
                                for f_err in fast_spec_errors:
                                    if f_err not in integrity_errors:
                                        integrity_errors.append(f_err)
                                csv_prefix_ok = False
                            elif any(
                                "disagrees with verified raw" in err
                                for err in fast_spec_errors
                            ) and spec is not None:
                                for f_err in fast_spec_errors:
                                    if f_err not in integrity_errors:
                                        integrity_errors.append(f_err)
                                csv_prefix_ok = False
                            else:
                                for f_err in fast_spec_errors:
                                    if f_err not in integrity_errors:
                                        integrity_errors.append(f_err)
                                df = prefix_df
                                csv_prefix_ok = True
                                if "is_point_valid" not in df.columns and "chunk_id" in df.columns:
                                    for c_val in df["chunk_id"].tolist():
                                        if (
                                            not isinstance(c_val, (bool, np.bool_))
                                            and isinstance(
                                                c_val, (int, float, np.integer, np.floating)
                                            )
                                            and math.isfinite(float(c_val))
                                        ):
                                            legacy_no_pt_valid_cids.add(int(c_val))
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

        if not csv_prefix_ok and (verified_csv_slices or verified_raw_bytes_by_cid):
            raw_header_bytes = header_bytes if header_parse_ok else None

            frame_entries: list[tuple[int, pd.DataFrame]] = []
            rebuilt_pt_valid_by_cid: dict[int, dict[int, bool]] = {}
            recovered_csv_chunks = 0
            recovered_raw_chunks = 0
            spec_error_reported = False
            for rec in committed_records:
                cid = int(rec["chunk_id"])
                rec_rows = int(rec.get("row_count", 0))
                if cid not in valid_domain_cids:
                    continue
                if cid in forensic_cids or _is_forensic_only_record(rec):
                    f_err = _validate_forensic_only_record(rec)
                    if f_err is not None and f_err not in integrity_errors:
                        integrity_errors.append(f_err)
                    continue
                if (
                    rec_rows == 0
                    and cid not in verified_csv_slices
                    and cid not in verified_raw_bytes_by_cid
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
                        raw_verified_cmp_ok = True
                        if cid in verified_raw_bytes_by_cid and spec is not None:
                            rebuilt_chk, raw_chk_errs = _rebuild_single_chunk_from_raw(
                                rec,
                                verified_raw_bytes_by_cid[cid],
                                spec,
                                emit_coord_errors=(cid not in coord_errors_recorded),
                                raw_label=str(rec.get("raw_file") or ""),
                            )
                            if (
                                rebuilt_chk is not None
                                and not rebuilt_chk.empty
                                and "is_point_valid" in rebuilt_chk.columns
                                and "point_index" in rebuilt_chk.columns
                            ):
                                rebuilt_pt_valid_by_cid[cid] = {
                                    int(pidx): bool(pval)
                                    for pidx, pval in zip(
                                        rebuilt_chk["point_index"].tolist(),
                                        rebuilt_chk["is_point_valid"]
                                        .fillna(False)
                                        .astype(bool)
                                        .tolist(),
                                    )
                                }
                            cmp_chk_errs: list[str] = []
                            if rebuilt_chk is not None:
                                cmp_chk_errs = _compare_csv_chunk_with_rebuilt_raw(
                                    cid,
                                    chunk_df,
                                    rebuilt_chk,
                                    spec=spec,
                                    allow_missing_reported=True,
                                )
                            if cmp_chk_errs:
                                for cerr in cmp_chk_errs:
                                    if cerr not in integrity_errors:
                                        integrity_errors.append(cerr)
                                for rerr in raw_chk_errs:
                                    if rerr not in integrity_errors:
                                        integrity_errors.append(rerr)
                                if (
                                    rebuilt_chk is not None
                                    and not rebuilt_chk.empty
                                    and not raw_chk_errs
                                ):
                                    raw_verified_cmp_ok = False
                                    chunk_df = rebuilt_chk
                                    frame_entries.append((cid, rebuilt_chk))
                                    recovered_raw_chunks += 1
                        if raw_verified_cmp_ok:
                            if "is_point_valid" not in chunk_df.columns:
                                legacy_no_pt_valid_cids.add(cid)
                            frame_entries.append((cid, chunk_df))
                            recovered_csv_chunks += 1
                    else:
                        integrity_errors.extend(csv_errs)

                if chunk_df is None and cid in verified_raw_bytes_by_cid:
                    if spec is None:
                        if not spec_error_reported and spec_error is not None:
                            integrity_errors.append(spec_error)
                            spec_error_reported = True
                    else:
                        rebuilt_chunk, raw_errs = _rebuild_single_chunk_from_raw(
                            rec,
                            verified_raw_bytes_by_cid[cid],
                            spec,
                            emit_coord_errors=(cid not in coord_errors_recorded),
                            raw_label=str(rec.get("raw_file") or ""),
                        )
                        integrity_errors.extend(raw_errs)
                        if rebuilt_chunk is not None and not rebuilt_chunk.empty:
                            chunk_df = rebuilt_chunk
                            frame_entries.append((cid, rebuilt_chunk))
                            recovered_raw_chunks += 1

            if frame_entries:
                has_any_pt_valid = any(
                    "is_point_valid" in f_df.columns for _, f_df in frame_entries
                )
                frames: list[pd.DataFrame] = []
                for f_cid, f_df in frame_entries:
                    if (
                        has_any_pt_valid
                        and "is_point_valid" not in f_df.columns
                        and f_cid in rebuilt_pt_valid_by_cid
                        and "point_index" in f_df.columns
                    ):
                        pt_map = rebuilt_pt_valid_by_cid[f_cid]
                        f_df = f_df.copy()
                        f_df["is_point_valid"] = [
                            pt_map.get(int(pidx), False)
                            if (
                                not isinstance(pidx, (bool, np.bool_))
                                and isinstance(pidx, (int, float, np.integer, np.floating))
                                and math.isfinite(float(pidx))
                            )
                            else False
                            for pidx in f_df["point_index"].tolist()
                        ]
                        legacy_no_pt_valid_cids.discard(f_cid)
                    frames.append(f_df)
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

        non_finalizing_status_errors = [
            e for e in status_errors if e != _FINALIZING_STATUS_ERROR
        ]
        sd_rep = status.get("shutdown_report")
        sd_reason = sd_rep.get("reason") if isinstance(sd_rep, dict) else None
        shutdown_verified = bool(
            status_loaded
            and manifest_valid
            and status.get("state") != "UNKNOWN_OUTPUT_STATE"
            and isinstance(sd_rep, dict)
            and sd_rep.get("confirmed_safe") is True
            and sd_reason != "never_energized"
            and len(non_finalizing_status_errors) == 0
        )

        return RecoveryReport(
            run_dir=rdir,
            manifest=manifest,
            status=status,
            committed_chunks=tuple(committed_records),
            dataframe=df,
            integrity_errors=tuple(integrity_errors),
            status_valid=(len(status_errors) == 0),
            manifest_valid=manifest_valid,
            shutdown_verified=shutdown_verified,
            legacy_chunks_without_point_valid=frozenset(legacy_no_pt_valid_cids),
        )


def reconstruct_legacy_point_validity(report: RecoveryReport) -> pd.Series | None:
    """Restore per-row point validity from verified raw chunks; legacy unverified rows are NA."""
    df = report.dataframe
    if df.empty:
        return None

    col_absent = "is_point_valid" not in df.columns
    has_missing_vals = col_absent or bool(df["is_point_valid"].isna().any())
    if not has_missing_vals:
        return None

    if "chunk_id" not in df.columns or "point_index" not in df.columns:
        return pd.Series([False] * len(df), index=df.index, dtype="boolean")

    def _as_finite_int(val: Any) -> int | None:
        if (
            not isinstance(val, (bool, np.bool_))
            and isinstance(val, (int, float, np.integer, np.floating))
            and math.isfinite(float(val))
        ):
            return int(val)
        return None

    affected_cids: set[int] = set()
    if col_absent:
        for cid_val in df["chunk_id"].tolist():
            cid_int = _as_finite_int(cid_val)
            if cid_int is not None:
                affected_cids.add(cid_int)
    else:
        missing_mask = df["is_point_valid"].isna().tolist()
        for is_na, cid_val in zip(missing_mask, df["chunk_id"].tolist()):
            if is_na:
                cid_int = _as_finite_int(cid_val)
                if cid_int is not None:
                    affected_cids.add(cid_int)

    spec: RecoverySpec | None = None
    if report.manifest_valid and affected_cids:
        try:
            spec = _build_recovery_spec(report.manifest)
        except Exception:
            spec = None

    run_root = report.run_dir.resolve()
    validity_map: dict[tuple[int, int], bool] = {}
    verified_chunks: set[int] = set()
    if spec is not None and affected_cids:
        for rec in report.committed_chunks:
            raw_cid = rec.get("chunk_id")
            if isinstance(raw_cid, bool) or not isinstance(raw_cid, int):
                continue
            if raw_cid not in affected_cids:
                continue
            raw_rc = rec.get("row_count", 0)
            if (
                _is_forensic_only_record(rec)
                or isinstance(raw_rc, bool)
                or not isinstance(raw_rc, int)
                or raw_rc <= 0
            ):
                continue
            raw_rel = rec.get("raw_file")
            expected_sha = rec.get("raw_sha256")
            if not isinstance(raw_rel, str) or not raw_rel.strip():
                continue
            if not isinstance(expected_sha, str) or not expected_sha:
                continue
            raw_path = report.run_dir / raw_rel
            try:
                if (
                    raw_path.is_symlink()
                    or not raw_path.is_file()
                    or run_root not in raw_path.resolve().parents
                ):
                    continue
                raw_bytes = raw_path.read_bytes()
            except OSError:
                continue
            if hashlib.sha256(raw_bytes).hexdigest() != expected_sha:
                continue
            rebuilt_df, _raw_errs = _rebuild_single_chunk_from_raw(
                rec,
                raw_bytes,
                spec,
                emit_coord_errors=False,
                raw_label=raw_rel,
            )
            if rebuilt_df is None or "is_point_valid" not in rebuilt_df.columns:
                continue
            verified_chunks.add(raw_cid)
            for pidx, pval in zip(
                rebuilt_df["point_index"].tolist(),
                rebuilt_df["is_point_valid"].fillna(False).astype(bool).tolist(),
            ):
                validity_map[(raw_cid, int(pidx))] = bool(pval)

    existing_vals = (
        [None] * len(df) if col_absent else df["is_point_valid"].tolist()
    )
    restored: list[Any] = []
    for existing_val, cid_val, pidx_val in zip(
        existing_vals, df["chunk_id"].tolist(), df["point_index"].tolist()
    ):
        if not col_absent and not pd.isna(existing_val):
            if isinstance(existing_val, (bool, np.bool_)):
                restored.append(bool(existing_val))
            elif isinstance(existing_val, str):
                restored.append(existing_val.strip().lower() == "true")
            else:
                restored.append(bool(existing_val))
            continue
        cid_int = _as_finite_int(cid_val)
        if cid_int is None:
            restored.append(False)
            continue
        if cid_int in verified_chunks:
            pidx_int = _as_finite_int(pidx_val)
            if pidx_int is None:
                restored.append(False)
            else:
                restored.append(validity_map.get((cid_int, pidx_int), False))
            continue
        if col_absent or cid_int in report.legacy_chunks_without_point_valid:
            restored.append(pd.NA)
            continue
        restored.append(False)
    return pd.Series(restored, index=df.index, dtype="boolean")
