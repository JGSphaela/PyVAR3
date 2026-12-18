"""Windows Lab PC bring-up probes, sacrificial-load validation, and golden capture (#12, #4)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import (
    MeasurementAbortedError,
    ProtocolError,
    ResourceBusyError,
    SafetyLatchError,
    ShutdownError,
    StorageError,
    TransportError,
)
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.b1500 import B1500Backend
from pyvar3.instruments.capabilities import (
    InstrumentFamily,
    SweepMode,
    worst_case_compliance_current_a,
)
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.flex_parser import (
    StatusFlag,
    decode_status_code,
    parse_sweep_response,
)
from pyvar3.instruments.safety import (
    CancellationToken,
    SafetyState,
    ShutdownReport,
    _fsync_directory,
    _mkdir_durable,
    attach_exception_note,
    default_state_root,
)
from pyvar3.instruments.session import CrossProcessResourceLock, TimeoutPolicy
from pyvar3.storage.run_store import RunStore, _atomic_write_text, _build_recovery_spec


def _make_backend(
    resource: str,
    family: InstrumentFamily,
    *,
    timeouts: TimeoutPolicy | None = None,
    transport_factory=None,
    resource_manager=None,
):
    if family == InstrumentFamily.E5270B:
        return E5270BBackend(
            resource,
            timeouts=timeouts,
            transport_factory=transport_factory,
            resource_manager=resource_manager,
        )
    if family == InstrumentFamily.B1500:
        return B1500Backend(
            resource,
            timeouts=timeouts,
            transport_factory=transport_factory,
            resource_manager=resource_manager,
        )
    raise ValueError(f"Unsupported family: {family}")


def run_read_only_probe(
    resource: str,
    family: InstrumentFamily = InstrumentFamily.E5270B,
    *,
    asu_slots: frozenset[int] = frozenset(),
    out_path: str | Path | None = None,
    timeouts: TimeoutPolicy | None = None,
    transport_factory=None,
) -> dict[str, Any]:
    """Perform a 100% read-only instrument discovery probe (zero CN/DV/WV/XE/*RST)."""
    backend = _make_backend(
        resource, family, timeouts=timeouts, transport_factory=transport_factory
    )
    backend.connect(sim_asu_slots=asu_slots)
    probe_exc: BaseException | None = None
    try:
        try:
            inventory = backend.discover_inventory(asu_slots=asu_slots)
            status = backend.probe_readonly_status()

            report: dict[str, Any] = {
                "probed_utc": datetime.now(timezone.utc).isoformat(),
                "resource": resource,
                "read_only_verified": True,
                "inventory": inventory.to_dict(),
                "lop": status["lop"],
                "wz": status["wz"],
                "err": status["err"],
                "serial_poll_supported": status["serial_poll_supported"],
                "serial_poll_value": status["serial_poll_value"],
                "serial_poll_error": status["serial_poll_error"],
            }
            if out_path is not None:
                dest = Path(out_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            return report
        except BaseException as exc:
            probe_exc = exc
            raise
    finally:
        close_errors = tuple(backend.close())
        if close_errors:
            if probe_exc is not None:
                attach_exception_note(
                    probe_exc,
                    "VISA session release failed after read-only probe: "
                    + "; ".join(close_errors),
                )
                try:
                    setattr(probe_exc, "close_errors", close_errors)
                except Exception:
                    pass
            else:
                close_err = TransportError(
                    "Read-only probe completed, but releasing the VISA resource failed: "
                    + "; ".join(close_errors)
                )
                try:
                    setattr(close_err, "close_errors", close_errors)
                except Exception:
                    pass
                raise close_err


def _validate_resistor_test_bounds(
    expected_ohms: float,
    max_v: float,
    icomp_a: float,
) -> float:
    """Validate sacrificial-resistor test limits and return strict tight compliance current."""
    if not math.isfinite(expected_ohms) or expected_ohms <= 0.0:
        raise ValueError(f"expected_ohms must be finite > 0, got {expected_ohms!r}")
    if not math.isfinite(max_v) or max_v <= 0.0:
        raise ValueError(f"max_v must be finite > 0, got {max_v!r}")
    if not math.isfinite(icomp_a) or icomp_a <= 0.0:
        raise ValueError(f"icomp_a must be finite > 0, got {icomp_a!r}")

    expected_peak_i = max_v / expected_ohms
    if icomp_a <= expected_peak_i:
        raise ValueError(
            f"Requested compliance icomp_a={icomp_a:.3e} A does not exceed expected peak "
            f"resistor current max_v/expected_ohms={expected_peak_i:.3e} A "
            f"({max_v} V / {expected_ohms} ohm); raise --icomp or lower --max-v so linear "
            "sweeps do not trip compliance"
        )

    tight_icomp = expected_peak_i * 0.25
    if tight_icomp < 1e-9:
        raise ValueError(
            f"Derived compliance-check current tight_icomp={tight_icomp:.3e} A "
            f"(25% of {max_v}/{expected_ohms}) is below the 1 nA minimum threshold; "
            "raise --max-v or use a lower resistance load"
        )
    return tight_icomp


def _parse_row_status_flags(val: Any) -> StatusFlag | None:
    if not isinstance(val, str):
        return None
    try:
        return decode_status_code(val)
    except ValueError:
        return None


def _evaluate_resistor_compliance(
    comp_df: Any,
    *,
    expected_ohms: float,
    tight_icomp: float,
    tolerance_pct: float,
    noise_floor_a: float,
    zero_i_tol_a: float | None = None,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    """Evaluate local Force compliance, zero local Return compliance, and current clamping."""
    zero_tol = noise_floor_a if zero_i_tol_a is None else float(zero_i_tol_a)
    comp_tol_frac = tolerance_pct / 100.0
    clamp_tol_a = max(0.05, comp_tol_frac) * tight_icomp + noise_floor_a
    comp_hits = 0
    unexpected_ret_local_comp_pts = 0
    expected_clamped_pts = 0
    clamped_pts_verified = 0
    expected_pre_clamp_pts = 0
    pre_clamp_pts_verified = 0
    pre_clamp_ohmic_clean = False
    transition_pts_clean = True
    zero_v_comp_clean = False
    max_obs_force_i = float("nan")
    max_obs_return_i = float("nan")
    clamp_i_within_tol = False
    all_comp_valid = False

    has_cols = (
        comp_df is not None
        and len(comp_df) > 0
        and (expected_rows is None or len(comp_df) == expected_rows)
        and "set_Force_V" in comp_df.columns
        and "meas_Force_I_A" in comp_df.columns
        and "meas_Return_I_A" in comp_df.columns
        and "valid_Force_I" in comp_df.columns
        and "valid_Return_I" in comp_df.columns
        and "comp_Force_I" in comp_df.columns
        and "comp_Return_I" in comp_df.columns
        and "status_Force_I" in comp_df.columns
        and "status_Return_I" in comp_df.columns
    )
    if has_cols:
        f_flags_list = [_parse_row_status_flags(v) for v in comp_df["status_Force_I"].tolist()]
        r_flags_list = [_parse_row_status_flags(v) for v in comp_df["status_Return_I"].tolist()]
        comp_hits = sum(
            1 for fl in f_flags_list if fl is not None and bool(fl & StatusFlag.THIS_COMPLIANCE)
        )
        unexpected_ret_local_comp_pts = sum(
            1 for fl in r_flags_list if fl is not None and bool(fl & StatusFlag.THIS_COMPLIANCE)
        )
        c_f_valid = comp_df["valid_Force_I"].fillna(False).astype(bool)
        c_r_valid = comp_df["valid_Return_I"].fillna(False).astype(bool)
        c_f_vals = comp_df["meas_Force_I_A"].tolist()
        c_r_vals = comp_df["meas_Return_I_A"].tolist()
        c_f_finite = all(
            not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
            for v in c_f_vals
        )
        c_r_finite = all(
            not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
            for v in c_r_vals
        )
        all_status_parsed = all(fl is not None for fl in f_flags_list) and all(
            fl is not None for fl in r_flags_list
        )
        all_comp_valid = (
            bool((c_f_valid & c_r_valid).all())
            and c_f_finite
            and c_r_finite
            and all_status_parsed
        )
        if c_f_finite and c_f_vals:
            max_obs_force_i = max(abs(float(v)) for v in c_f_vals)
        if c_r_finite and c_r_vals:
            max_obs_return_i = max(abs(float(v)) for v in c_r_vals)

        if all_comp_valid:
            comp_coord_col = (
                "reported_Force_V" if "reported_Force_V" in comp_df.columns else "set_Force_V"
            )
            zero_v_rows = 0
            zero_v_ok = True
            pre_clamp_ohmic_clean = True
            transition_pts_clean = True

            for row_pos in range(len(comp_df)):
                row = comp_df.iloc[row_pos]
                v_set = float(row["set_Force_V"])
                fi = float(row["meas_Force_I_A"])
                ri = float(row["meas_Return_I_A"])
                c_force = bool(row["comp_Force_I"])
                c_ret = bool(row["comp_Return_I"])
                f_flags = f_flags_list[row_pos]
                r_flags = r_flags_list[row_pos]
                assert f_flags is not None and r_flags is not None

                any_comp_flags = StatusFlag.THIS_COMPLIANCE | StatusFlag.OTHER_COMPLIANCE
                force_any_comp = c_force or bool(f_flags & any_comp_flags)
                ret_any_comp = c_ret or bool(r_flags & any_comp_flags)
                force_local_comp = bool(f_flags & StatusFlag.THIS_COMPLIANCE)
                ret_local_comp = bool(r_flags & StatusFlag.THIS_COMPLIANCE)

                if abs(v_set) <= 1e-6:
                    zero_v_rows += 1
                    if (
                        force_any_comp
                        or ret_any_comp
                        or abs(fi) > zero_tol
                        or abs(ri) > zero_tol
                    ):
                        zero_v_ok = False
                    continue

                v_raw = row[comp_coord_col]
                if (
                    isinstance(v_raw, bool)
                    or not isinstance(v_raw, (int, float))
                    or not math.isfinite(float(v_raw))
                ):
                    pre_clamp_ohmic_clean = False
                    transition_pts_clean = False
                    continue
                v_coord = float(v_raw)

                is_pre_clamp = (
                    comp_tol_frac < 1.0
                    and (abs(v_set) / (expected_ohms * (1.0 - comp_tol_frac)))
                    < (tight_icomp * 0.98)
                )
                is_clamped = (
                    abs(v_set) / (expected_ohms * (1.0 + comp_tol_frac))
                ) > (tight_icomp * 1.05)

                i_exp = v_coord / expected_ohms
                allowed_i_err = comp_tol_frac * abs(i_exp) + noise_floor_a
                ohmic_ok = (
                    not force_any_comp
                    and not ret_any_comp
                    and abs(fi - i_exp) <= allowed_i_err
                    and abs((-ri) - i_exp) <= allowed_i_err
                )
                exp_sign = 1.0 if v_set >= 0.0 else -1.0
                clamped_ok = (
                    c_force
                    and force_local_comp
                    and not ret_local_comp
                    and abs(fi - exp_sign * tight_icomp) <= clamp_tol_a
                    and abs((-ri) - exp_sign * tight_icomp) <= clamp_tol_a
                )

                if is_pre_clamp:
                    expected_pre_clamp_pts += 1
                    if ohmic_ok:
                        pre_clamp_pts_verified += 1
                    else:
                        pre_clamp_ohmic_clean = False
                elif is_clamped:
                    expected_clamped_pts += 1
                    if clamped_ok:
                        clamped_pts_verified += 1
                else:
                    if not (ohmic_ok or clamped_ok):
                        transition_pts_clean = False

            zero_v_comp_clean = bool(zero_v_rows > 0 and zero_v_ok)
            clamp_i_within_tol = bool(
                expected_clamped_pts > 0
                and clamped_pts_verified == expected_clamped_pts
                and math.isfinite(max_obs_force_i)
                and math.isfinite(max_obs_return_i)
                and max_obs_force_i <= tight_icomp + clamp_tol_a
                and max_obs_return_i <= tight_icomp + clamp_tol_a
            )

    return {
        "tight_icomp_a": tight_icomp,
        "clamp_tolerance_a": clamp_tol_a,
        "compliance_points_detected": comp_hits,
        "local_force_compliance_points": comp_hits,
        "unexpected_return_local_compliance_points": unexpected_ret_local_comp_pts,
        "expected_pre_clamp_points": expected_pre_clamp_pts,
        "pre_clamp_points_verified": pre_clamp_pts_verified,
        "pre_clamp_ohmic_clean": pre_clamp_ohmic_clean,
        "transition_points_clean": transition_pts_clean,
        "expected_clamped_points": expected_clamped_pts,
        "clamped_points_verified": clamped_pts_verified,
        "zero_v_compliance_clean": zero_v_comp_clean,
        "all_points_valid": all_comp_valid,
        "max_observed_force_current_a": max_obs_force_i,
        "max_observed_return_current_a": max_obs_return_i,
        "clamp_current_within_tolerance": clamp_i_within_tol,
        "ok": bool(
            comp_hits > 0
            and unexpected_ret_local_comp_pts == 0
            and all_comp_valid
            and zero_v_comp_clean
            and pre_clamp_ohmic_clean
            and pre_clamp_pts_verified == expected_pre_clamp_pts
            and transition_pts_clean
            and clamp_i_within_tol
        ),
    }


def _resistor_plan(
    *,
    family: InstrumentFamily,
    force_slot: int,
    sense_slot: int,
    start_v: float,
    stop_v: float,
    steps: int,
    icomp_a: float,
    output_format: int,
    sweep_mode: SweepMode = SweepMode.LINEAR_SINGLE,
    auto_abort: bool = True,
    step_delay_s: float = 0.0,
    max_abs_v: float | None = None,
    max_abs_i: float | None = None,
    return_icomp_a: float | None = None,
) -> ExperimentPlan:
    v_limit = max(abs(start_v), abs(stop_v)) if max_abs_v is None else max_abs_v
    ret_icomp = icomp_a if return_icomp_a is None else return_icomp_a
    f_i_limit = (
        worst_case_compliance_current_a(icomp_a, min_range_a=1e-12)
        if max_abs_i is None
        else max_abs_i
    )
    r_i_limit = (
        worst_case_compliance_current_a(ret_icomp, min_range_a=1e-12)
        if max_abs_i is None
        else max(max_abs_i, worst_case_compliance_current_a(ret_icomp, min_range_a=1e-12))
    )
    return ExperimentPlan(
        name=f"hil_resistor_fmt{output_format}",
        instrument_family=family,
        terminals=(
            TerminalMapping(role="Force", slot=force_slot, measure_current=True),
            TerminalMapping(role="Return", slot=sense_slot, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=start_v,
            stop_v=stop_v,
            steps=steps,
            mode=sweep_mode,
            current_compliance_a=icomp_a,
        ),
        constant_biases=(
            ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=ret_icomp),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": v_limit, "Return": v_limit},
            max_abs_current_by_role={"Force": f_i_limit, "Return": r_i_limit},
            max_differential_voltage={"Force-Return": v_limit},
            require_explicit_compliance=True,
        ),
        acquisition=AcquisitionSettings(
            output_format=output_format,
            auto_abort_on_compliance=auto_abort,
            step_delay_s=step_delay_s,
        ),
    )


def run_resistor_hil(
    resource: str,
    family: InstrumentFamily = InstrumentFamily.E5270B,
    *,
    force_slot: int,
    sense_slot: int,
    expected_ohms: float,
    max_v: float = 0.5,
    icomp_a: float = 0.01,
    confirm_sacrificial_load: bool = False,
    out_dir: str | Path = "hil_runs",
    tolerance_pct: float = 15.0,
    i_noise_floor_a: float = 1e-11,
    voltage_tolerance_v: float | None = None,
    zero_voltage_current_tolerance_a: float | None = None,
    transport_factory=None,
) -> dict[str, Any]:
    """Validate sweep precision, grid coverage, FMT 11/21 parsing, compliance, and abort."""
    if confirm_sacrificial_load is not True:
        raise ValueError(
            "Refusing live HIL stimulus without confirm_sacrificial_load=True. "
            "Connect a known sacrificial resistor before energizing outputs."
        )
    if (
        isinstance(i_noise_floor_a, bool)
        or not isinstance(i_noise_floor_a, (int, float))
        or not math.isfinite(float(i_noise_floor_a))
        or float(i_noise_floor_a) < 0.0
    ):
        raise ValueError(f"i_noise_floor_a must be finite >= 0, got {i_noise_floor_a!r}")
    noise_floor_a = float(i_noise_floor_a)
    tight_icomp = _validate_resistor_test_bounds(expected_ohms, max_v, icomp_a)

    steps = 11
    step_v = max_v / (steps - 1)
    if voltage_tolerance_v is not None:
        if (
            isinstance(voltage_tolerance_v, bool)
            or not isinstance(voltage_tolerance_v, (int, float))
            or not math.isfinite(float(voltage_tolerance_v))
            or float(voltage_tolerance_v) < 0.0
        ):
            raise ValueError(
                f"voltage_tolerance_v must be finite >= 0, got {voltage_tolerance_v!r}"
            )
        grid_tol_v = float(voltage_tolerance_v)
    else:
        grid_tol_v = min(max(1e-4, 1e-3 * max_v), 0.1 * step_v)
    if zero_voltage_current_tolerance_a is not None:
        if (
            isinstance(zero_voltage_current_tolerance_a, bool)
            or not isinstance(zero_voltage_current_tolerance_a, (int, float))
            or not math.isfinite(float(zero_voltage_current_tolerance_a))
            or float(zero_voltage_current_tolerance_a) < 0.0
        ):
            raise ValueError(
                "zero_voltage_current_tolerance_a must be finite >= 0, "
                f"got {zero_voltage_current_tolerance_a!r}"
            )
        zero_i_tol_a = float(zero_voltage_current_tolerance_a)
    else:
        zero_i_tol_a = (2.0 * grid_tol_v / expected_ohms) + noise_floor_a
    expected_grid = tuple(max_v * idx / (steps - 1) for idx in range(steps))

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    checks: dict[str, Any] = {}
    aborted_early_reason: str | None = None

    # 1. Sweep under primary format (FMT 21 for E5270B, FMT 11 for B1500) + alternate format.
    formats = [21, 11] if family == InstrumentFamily.E5270B else [11, 21]
    for fmt in formats:
        backend = _make_backend(resource, family, transport_factory=transport_factory)
        engine = SweepEngine(backend)
        plan = _resistor_plan(
            family=family,
            force_slot=force_slot,
            sense_slot=sense_slot,
            start_v=0.0,
            stop_v=max_v,
            steps=steps,
            icomp_a=icomp_a,
            output_format=fmt,
            max_abs_v=max_v,
        )
        abort_mode: str | None = None
        try:
            res = engine.run(plan, out_root)
        except MeasurementAbortedError as abort_exc:
            if abort_exc.run_dir is None or abort_exc.shutdown_report is None:
                raise
            run_dir = abort_exc.run_dir
            shutdown_confirmed = bool(abort_exc.shutdown_report.confirmed_safe)
            close_errors = tuple(getattr(abort_exc, "close_errors", ()) or ())
            abort_mode = abort_exc.mode
        else:
            run_dir = res.run_dir
            shutdown_confirmed = bool(res.shutdown_report.confirmed_safe)
            close_errors = tuple(res.close_errors)

        rec = RunStore.recover(run_dir)
        df = rec.dataframe

        archive_clean = bool(rec.is_clean)
        row_count_ok = len(df) == len(expected_grid)
        order_ok = row_count_ok and df["point_index"].tolist() == list(range(len(expected_grid)))
        has_reported_v = "reported_Force_V" in df.columns
        if order_ok:
            cmd_v = df["set_Force_V"].tolist()
            rep_v = df["reported_Force_V"].tolist() if has_reported_v else cmd_v
            cmd_finite = all(
                not isinstance(v, bool)
                and isinstance(v, (int, float))
                and math.isfinite(float(v))
                for v in cmd_v
            )
            rep_finite = all(
                not isinstance(v, bool)
                and isinstance(v, (int, float))
                and math.isfinite(float(v))
                for v in rep_v
            )
            if cmd_finite and rep_finite:
                max_cmd_err_v = max(
                    abs(float(v) - exp_v) for v, exp_v in zip(cmd_v, expected_grid)
                )
                max_rep_err_v = max(
                    abs(float(v) - exp_v) for v, exp_v in zip(rep_v, expected_grid)
                )
                max_grid_err_v = max_rep_err_v
                grid_matched = bool(
                    max_cmd_err_v <= grid_tol_v and max_rep_err_v <= grid_tol_v
                )
            else:
                max_grid_err_v = float("nan")
                grid_matched = False
        else:
            max_grid_err_v = float("nan")
            grid_matched = False

        # Explicit zero-voltage current check (tolerance separate from nonzero resistance ratio).
        zero_rows = (
            df[df["set_Force_V"].abs() <= 1e-6]
            if (not df.empty and "set_Force_V" in df.columns)
            else df.iloc[0:0]
        )
        zero_pts = len(zero_rows)
        max_zero_force_i = float("nan")
        max_zero_ret_i = float("nan")
        zero_v_within_tol = False
        if zero_pts > 0:
            z_force_finite = [
                v
                for v in zero_rows["meas_Force_I_A"].tolist()
                if not isinstance(v, bool)
                and isinstance(v, (int, float))
                and math.isfinite(float(v))
            ]
            z_ret_finite = [
                v
                for v in zero_rows["meas_Return_I_A"].tolist()
                if not isinstance(v, bool)
                and isinstance(v, (int, float))
                and math.isfinite(float(v))
            ]
            if len(z_force_finite) == zero_pts:
                max_zero_force_i = max(abs(float(v)) for v in z_force_finite)
            if len(z_ret_finite) == zero_pts:
                max_zero_ret_i = max(abs(float(v)) for v in z_ret_finite)
            z_force_valid = zero_rows["valid_Force_I"].fillna(False).astype(bool)
            z_ret_valid = zero_rows["valid_Return_I"].fillna(False).astype(bool)
            if (
                bool((z_force_valid & z_ret_valid).all())
                and math.isfinite(max_zero_force_i)
                and math.isfinite(max_zero_ret_i)
            ):
                zero_v_within_tol = bool(
                    max_zero_force_i <= zero_i_tol_a and max_zero_ret_i <= zero_i_tol_a
                )

        # Check Ohm's law on nonzero voltages across BOTH Force and Return terminals.
        nz = (
            df[df["set_Force_V"].abs() > 1e-6]
            if (not df.empty and "set_Force_V" in df.columns)
            else df.iloc[0:0]
        )
        coord_col = "reported_Force_V" if has_reported_v else "set_Force_V"
        if not nz.empty:
            coord_ok = nz[coord_col].notna() & nz[coord_col].apply(
                lambda x: (
                    not isinstance(x, bool)
                    and isinstance(x, (int, float))
                    and math.isfinite(float(x))
                )
            )
            force_ok = (
                coord_ok
                & nz["valid_Force_I"].fillna(False).astype(bool)
                & (nz["meas_Force_I_A"].abs() > 0.0)
            )
            return_ok = (
                coord_ok
                & nz["valid_Return_I"].fillna(False).astype(bool)
                & (nz["meas_Return_I_A"].abs() > 0.0)
            )
            both_ok = force_ok & return_ok
            valid_force_pts = int(force_ok.sum())
            valid_return_pts = int(return_ok.sum())
        else:
            force_ok = return_ok = both_ok = nz.index
            valid_force_pts = 0
            valid_return_pts = 0

        has_comp_cols = ("comp_Force_I" in df.columns) and ("comp_Return_I" in df.columns)
        if not df.empty and has_comp_cols:
            comp_f_flags = df["comp_Force_I"].fillna(False).astype(bool)
            comp_r_flags = df["comp_Return_I"].fillna(False).astype(bool)
            unexpected_comp_pts = int((comp_f_flags | comp_r_flags).sum())
            no_comp_flags = unexpected_comp_pts == 0
        else:
            unexpected_comp_pts = len(df)
            no_comp_flags = False

        if not nz.empty and bool(both_ok.all()):
            coord_v = nz[coord_col]
            measured_r = float((coord_v / nz["meas_Force_I_A"]).median())
            measured_return_r = float((coord_v / (-nz["meas_Return_I_A"])).median())
            rel_err_pct = abs(measured_r - expected_ohms) / expected_ohms * 100.0
            ret_rel_err_pct = abs(measured_return_r - expected_ohms) / expected_ohms * 100.0
            i_exp = coord_v / expected_ohms
            allowed_i_err = (tolerance_pct / 100.0) * i_exp.abs() + noise_floor_a
            force_pt_ok = (nz["meas_Force_I_A"] - i_exp).abs() <= allowed_i_err
            return_pt_ok = ((-nz["meas_Return_I_A"]) - i_exp).abs() <= allowed_i_err
            pointwise_ok = force_pt_ok & return_pt_ok
            pointwise_passed = int(pointwise_ok.sum())
            all_pts_within_tol = bool(pointwise_ok.all())
            force_pt_rel_err = (
                ((coord_v / nz["meas_Force_I_A"]) - expected_ohms).abs()
                / expected_ohms
                * 100.0
            )
            ret_pt_rel_err = (
                ((coord_v / (-nz["meas_Return_I_A"])) - expected_ohms).abs()
                / expected_ohms
                * 100.0
            )
            max_pt_rel_err_pct = float(force_pt_rel_err.max())
            max_ret_pt_rel_err_pct = float(ret_pt_rel_err.max())
            within_tol = bool(
                archive_clean
                and grid_matched
                and abort_mode is None
                and not close_errors
                and shutdown_confirmed
                and rel_err_pct <= tolerance_pct
                and ret_rel_err_pct <= tolerance_pct
                and all_pts_within_tol
                and zero_v_within_tol
                and no_comp_flags
            )
        else:
            measured_r = float("nan")
            measured_return_r = float("nan")
            rel_err_pct = 100.0
            ret_rel_err_pct = 100.0
            pointwise_passed = 0
            all_pts_within_tol = False
            max_pt_rel_err_pct = 100.0
            max_ret_pt_rel_err_pct = 100.0
            within_tol = False

        checks[f"fmt_{fmt}_sweep"] = {
            "run_dir": str(run_dir),
            "abort_mode": abort_mode,
            "rows": len(df),
            "expected_rows": len(expected_grid),
            "grid_tolerance_v": grid_tol_v,
            "max_grid_error_v": max_grid_err_v,
            "grid_matched": grid_matched,
            "archive_clean": archive_clean,
            "close_errors": list(close_errors),
            "unexpected_compliance_points": unexpected_comp_pts,
            "no_compliance_flags": no_comp_flags,
            "zero_voltage_points": zero_pts,
            "zero_voltage_current_tolerance_a": zero_i_tol_a,
            "max_zero_voltage_force_current_a": max_zero_force_i,
            "max_zero_voltage_return_current_a": max_zero_ret_i,
            "zero_voltage_within_tolerance": zero_v_within_tol,
            "nonzero_points": len(nz),
            "valid_force_points": valid_force_pts,
            "valid_return_points": valid_return_pts,
            "all_nonzero_valid": bool(
                not nz.empty and valid_force_pts == len(nz) and valid_return_pts == len(nz)
            ),
            "measured_ohms_median": measured_r,
            "relative_error_pct": float(rel_err_pct),
            "measured_return_ohms_median": measured_return_r,
            "return_relative_error_pct": float(ret_rel_err_pct),
            "pointwise_noise_floor_a": noise_floor_a,
            "max_point_relative_error_pct": max_pt_rel_err_pct,
            "max_return_point_relative_error_pct": max_ret_pt_rel_err_pct,
            "pointwise_passed_points": pointwise_passed,
            "all_nonzero_within_tolerance": all_pts_within_tol,
            "within_tolerance": within_tol,
            "shutdown_confirmed": shutdown_confirmed,
        }
        if abort_mode is not None or not shutdown_confirmed:
            aborted_early_reason = (
                f"fmt_{fmt}_sweep stopped unexpectedly "
                f"(abort_mode={abort_mode!r}, shutdown_confirmed={shutdown_confirmed})"
            )
            break

    for fmt in formats:
        if f"fmt_{fmt}_sweep" not in checks:
            checks[f"fmt_{fmt}_sweep"] = {
                "skipped": True,
                "skip_reason": aborted_early_reason,
                "within_tolerance": False,
                "grid_matched": False,
                "archive_clean": False,
                "shutdown_confirmed": False,
            }

    if aborted_early_reason is None:
        # 2. Compliance flag & current-clamp verification (tight low Force compliance).
        backend_comp = _make_backend(resource, family, transport_factory=transport_factory)
        comp_plan = _resistor_plan(
            family=family,
            force_slot=force_slot,
            sense_slot=sense_slot,
            start_v=0.0,
            stop_v=max_v,
            steps=6,
            icomp_a=tight_icomp,
            return_icomp_a=icomp_a,
            output_format=formats[0],
            auto_abort=False,
            max_abs_v=max_v,
        )
        comp_abort_mode: str | None = None
        comp_close_errors: tuple[str, ...] = ()
        comp_shutdown_confirmed = False
        comp_run_dir: Path | None = None
        try:
            comp_res = SweepEngine(backend_comp).run(comp_plan, out_root)
            comp_run_dir = comp_res.run_dir
            comp_shutdown_confirmed = comp_res.shutdown_report.confirmed_safe
            comp_close_errors = tuple(comp_res.close_errors)
        except MeasurementAbortedError as exc:
            comp_abort_mode = exc.mode
            comp_run_dir = exc.run_dir
            comp_close_errors = tuple(getattr(exc, "close_errors", ()) or ())
            if exc.shutdown_report is not None:
                comp_shutdown_confirmed = exc.shutdown_report.confirmed_safe

        comp_rec = RunStore.recover(comp_run_dir) if comp_run_dir is not None else None
        comp_df = comp_rec.dataframe if comp_rec is not None else None
        comp_archive_clean = bool(comp_rec is not None and comp_rec.is_clean)
        comp_eval = _evaluate_resistor_compliance(
            comp_df,
            expected_ohms=expected_ohms,
            tight_icomp=tight_icomp,
            tolerance_pct=tolerance_pct,
            noise_floor_a=noise_floor_a,
            zero_i_tol_a=zero_i_tol_a,
            expected_rows=6,
        )

        checks["compliance_flag_check"] = {
            "abort_mode": comp_abort_mode,
            "tight_icomp_a": comp_eval["tight_icomp_a"],
            "clamp_tolerance_a": comp_eval["clamp_tolerance_a"],
            "compliance_points_detected": comp_eval["compliance_points_detected"],
            "local_force_compliance_points": comp_eval["local_force_compliance_points"],
            "unexpected_return_local_compliance_points": comp_eval[
                "unexpected_return_local_compliance_points"
            ],
            "expected_pre_clamp_points": comp_eval["expected_pre_clamp_points"],
            "pre_clamp_points_verified": comp_eval["pre_clamp_points_verified"],
            "pre_clamp_ohmic_clean": comp_eval["pre_clamp_ohmic_clean"],
            "transition_points_clean": comp_eval["transition_points_clean"],
            "expected_clamped_points": comp_eval["expected_clamped_points"],
            "clamped_points_verified": comp_eval["clamped_points_verified"],
            "zero_v_compliance_clean": comp_eval["zero_v_compliance_clean"],
            "all_points_valid": comp_eval["all_points_valid"],
            "max_observed_force_current_a": comp_eval["max_observed_force_current_a"],
            "max_observed_return_current_a": comp_eval["max_observed_return_current_a"],
            "clamp_current_within_tolerance": comp_eval["clamp_current_within_tolerance"],
            "archive_clean": comp_archive_clean,
            "shutdown_confirmed": comp_shutdown_confirmed,
            "close_errors": list(comp_close_errors),
            "passed": bool(
                comp_abort_mode is None
                and comp_eval["ok"]
                and comp_shutdown_confirmed
                and comp_archive_clean
                and not comp_close_errors
            ),
        }
        if comp_abort_mode is not None or not comp_shutdown_confirmed:
            aborted_early_reason = (
                "compliance_flag_check stopped unexpectedly "
                f"(abort_mode={comp_abort_mode!r}, shutdown_confirmed={comp_shutdown_confirmed})"
            )
    else:
        checks["compliance_flag_check"] = {
            "skipped": True,
            "skip_reason": aborted_early_reason,
            "passed": False,
        }

    if aborted_early_reason is None:
        # 3. Deterministic in-flight active abort check (triggered after XE is in flight).
        backend_abort = _make_backend(resource, family, transport_factory=transport_factory)
        abort_plan = _resistor_plan(
            family=family,
            force_slot=force_slot,
            sense_slot=sense_slot,
            start_v=0.0,
            stop_v=max_v,
            steps=101,
            icomp_a=icomp_a,
            output_format=formats[0],
            step_delay_s=0.02,
            max_abs_v=max_v,
        )
        token = CancellationToken()
        xe_observed_in_flight = False

        def _abort_when_in_flight() -> None:
            nonlocal xe_observed_in_flight
            xe_observed_in_flight = True
            token.request_active_abort("HIL in-flight abort verification")

        abort_caught = False
        abort_shutdown_ok = False
        abort_latency: float | None = None
        abort_escalated = False
        sweep_interrupted = False
        salvaged_points: int | None = None
        expected_points: int | None = None
        abort_readback_ok = False
        abort_readback_error: str | None = None
        abort_close_errors: tuple[str, ...] = ()
        try:
            SweepEngine(backend_abort).run(
                abort_plan,
                out_root,
                cancel_token=token,
                on_xe_in_flight=_abort_when_in_flight,
            )
        except MeasurementAbortedError as exc:
            abort_caught = True
            sweep_interrupted = exc.sweep_interrupted
            salvaged_points = exc.salvaged_points
            expected_points = exc.expected_points
            abort_readback_ok = exc.abort_readback_ok
            abort_readback_error = exc.abort_readback_error
            abort_close_errors = tuple(getattr(exc, "close_errors", ()) or ())
            if exc.shutdown_report is not None:
                abort_shutdown_ok = exc.shutdown_report.confirmed_safe
                abort_latency = exc.shutdown_report.abort_latency_s
                abort_escalated = exc.shutdown_report.abort_escalated_to_device_clear

        abort_release_ok = len(abort_close_errors) == 0
        abort_passed = bool(
            xe_observed_in_flight
            and abort_caught
            and sweep_interrupted
            and abort_shutdown_ok
            and abort_release_ok
            and (
                abort_escalated
                or (
                    abort_readback_ok
                    and salvaged_points is not None
                    and expected_points is not None
                    and salvaged_points < expected_points
                )
            )
        )
        checks["active_abort_check"] = {
            "xe_observed_in_flight": xe_observed_in_flight,
            "aborted_mid_sweep": abort_caught,
            "interrupted_by_ab_or_dcl": sweep_interrupted,
            "escalated_to_device_clear": abort_escalated,
            "readback_ok": abort_readback_ok,
            "readback_error": abort_readback_error,
            "salvaged_points": salvaged_points,
            "expected_points": expected_points,
            "shutdown_confirmed": abort_shutdown_ok,
            "session_released": abort_release_ok,
            "close_errors": list(abort_close_errors),
            "abort_latency_s": abort_latency,
            "passed": abort_passed,
        }
    else:
        checks["active_abort_check"] = {
            "skipped": True,
            "skip_reason": aborted_early_reason,
            "passed": False,
        }

    overall_pass = (
        aborted_early_reason is None
        and all(checks[f"fmt_{f}_sweep"]["within_tolerance"] for f in formats)
        and all(checks[f"fmt_{f}_sweep"]["grid_matched"] for f in formats)
        and all(checks[f"fmt_{f}_sweep"]["archive_clean"] for f in formats)
        and all(checks[f"fmt_{f}_sweep"]["shutdown_confirmed"] for f in formats)
        and checks["compliance_flag_check"]["passed"]
        and checks["active_abort_check"]["passed"]
    )
    summary = {
        "resource": resource,
        "family": family.value,
        "expected_ohms": expected_ohms,
        "stopped_early": aborted_early_reason is not None,
        "stop_reason": aborted_early_reason,
        "overall_pass": overall_pass,
        "checks": checks,
    }
    (out_root / "hil_resistor_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def run_verified_safe_shutdown(
    resource: str,
    family: InstrumentFamily = InstrumentFamily.E5270B,
    *,
    timeouts: TimeoutPolicy | None = None,
    transport_factory=None,
    resource_manager=None,
) -> dict[str, Any]:
    """Connect to ``resource``, force 0V + CL + LOP?/WZ?/ERR?, and clear fault latch if safe."""
    backend = _make_backend(
        resource,
        family,
        timeouts=timeouts,
        transport_factory=transport_factory,
        resource_manager=resource_manager,
    )
    backend.connect()
    sd_exc: BaseException | None = None
    report = None
    out: dict[str, Any] = {}
    try:
        try:
            try:
                report = backend.verified_safe_shutdown("CLI verified safe-shutdown recovery")
            except SafetyLatchError as latch_exc:
                cand = (
                    getattr(latch_exc, "shutdown_report", None)
                    or backend.session_unconfirmed_shutdown
                )
                if not isinstance(cand, ShutdownReport):
                    raise
                report = cand
            out = report.to_dict()
            out["resource"] = resource
            out["canonical_resource"] = backend.session.normalized_resource
            out["family"] = family.value
            latch_state = backend.safety_latch.state
            out["latch_state"] = (
                SafetyState.UNKNOWN_OUTPUT_STATE.value
                if (not report.confirmed_safe and latch_state == SafetyState.SAFE)
                else latch_state.value
            )
            fault_reason = (
                backend.safety_latch.fault_reason
                or report.latch_error
                or ("; ".join(report.errors) if not report.confirmed_safe else None)
            )
            if fault_reason:
                out["latch_fault_reason"] = fault_reason
        except BaseException as exc:
            sd_exc = exc
            raise
    finally:
        close_errors = tuple(backend.close())
        if close_errors:
            if sd_exc is not None:
                attach_exception_note(
                    sd_exc,
                    "VISA session release failed after safe shutdown: "
                    + "; ".join(close_errors),
                )
                try:
                    setattr(sd_exc, "close_errors", close_errors)
                except Exception:
                    pass
            elif report is not None and not report.confirmed_safe:
                out["close_errors"] = list(close_errors)
            else:
                close_err = TransportError(
                    "Hardware safe shutdown verified, but releasing the VISA resource failed: "
                    + "; ".join(close_errors)
                )
                try:
                    setattr(close_err, "shutdown_report", report)
                    setattr(close_err, "close_errors", close_errors)
                except Exception:
                    pass
                raise close_err
    return out


_GOLDEN_BACKUP_RECEIPT_OWNER = "pyvar3.hil.bringup"
_GOLDEN_DEST_LOCK = threading.Lock()
_ACTIVE_GOLDEN_DESTS: set[str] = set()


def _golden_dest_key(dest_abs: Path) -> str:
    norm = os.path.normcase(str(dest_abs))
    return f"golden:{hashlib.sha256(norm.encode('utf-8')).hexdigest()}"


@contextmanager
def _golden_destination_lock(dest_abs: Path) -> Iterator[None]:
    """Serialize golden validation, backup recovery, and publish per destination."""
    key = _golden_dest_key(dest_abs)
    with _GOLDEN_DEST_LOCK:
        if key in _ACTIVE_GOLDEN_DESTS:
            raise ResourceBusyError(
                f"Golden capture destination {dest_abs} is already locked by another operation"
            )
        _ACTIVE_GOLDEN_DESTS.add(key)

    proc_lock = CrossProcessResourceLock(key, lock_dir=default_state_root() / "golden_locks")
    try:
        proc_lock.acquire()
        yield
    finally:
        try:
            proc_lock.release()
        finally:
            with _GOLDEN_DEST_LOCK:
                _ACTIVE_GOLDEN_DESTS.discard(key)


def _find_orphaned_golden_receipts(dest_abs: Path) -> list[Path]:
    """Return PyVAR3-owned backup receipt files left by an interrupted publish."""
    if not dest_abs.parent.is_dir():
        return []
    prefix = f".{dest_abs.name}.pyvar3-backup-"
    return sorted(
        p
        for p in dest_abs.parent.iterdir()
        if p.name.startswith(prefix) and p.name.endswith(".json")
    )


def _unlink_receipt(receipt_path: Path, parent_dir: Path) -> None:
    try:
        if receipt_path.exists():
            receipt_path.unlink()
            _fsync_directory(parent_dir)
    except OSError:
        pass


def _handle_orphaned_golden_backups(dest_abs: Path) -> None:
    """Recover or surface surviving PyVAR3-owned backup dirs from a hard-exit publish."""
    receipts = _find_orphaned_golden_receipts(dest_abs)
    if not receipts:
        return

    surviving: list[tuple[Path, Path]] = []
    expected_backup_prefix = f".{dest_abs.name}.backup-"
    for receipt_path in receipts:
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise StorageError(
                f"Corrupt or non-regular golden backup receipt {receipt_path.name!r} "
                f"for {dest_abs}."
            )
        try:
            payload = json.loads(receipt_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise StorageError(
                f"Unreadable golden backup receipt {receipt_path.name!r} for {dest_abs}: {exc}"
            ) from exc
        if not isinstance(payload, dict) or payload.get("owner") != _GOLDEN_BACKUP_RECEIPT_OWNER:
            raise StorageError(
                f"Unrecognized golden backup receipt {receipt_path.name!r} for {dest_abs}."
            )
        target_name = payload.get("target_name")
        backup_name = payload.get("backup_name")
        if (
            target_name != dest_abs.name
            or not isinstance(backup_name, str)
            or not backup_name.startswith(expected_backup_prefix)
            or "/" in backup_name
            or "\\" in backup_name
            or backup_name in (".", "..")
        ):
            raise StorageError(
                f"Invalid golden backup receipt {receipt_path.name!r} for {dest_abs}."
            )

        candidate = dest_abs.parent / backup_name
        if not candidate.exists() and not candidate.is_symlink():
            _unlink_receipt(receipt_path, dest_abs.parent)
            continue
        if not candidate.is_symlink() and candidate.is_dir():
            try:
                if not any(candidate.iterdir()):
                    os.rmdir(candidate)
                    _unlink_receipt(receipt_path, dest_abs.parent)
                    continue
            except OSError:
                pass
        surviving.append((receipt_path, candidate))

    if not surviving:
        return

    if (
        not dest_abs.exists()
        and len(surviving) == 1
        and not surviving[0][1].is_symlink()
        and surviving[0][1].is_dir()
    ):
        receipt_path, backup_dir = surviving[0]
        os.replace(backup_dir, dest_abs)
        _unlink_receipt(receipt_path, dest_abs.parent)
        _fsync_directory(dest_abs.parent)
        raise StorageError(
            f"Recovered interrupted golden capture backup {backup_dir.name!r} back to "
            f"{dest_abs}; refusing to overwrite recovered destination. Inspect {dest_abs} or "
            "choose a fresh --out-dir."
        )

    names = ", ".join(b.name for _r, b in surviving)
    raise StorageError(
        f"Interrupted golden capture backup(s) detected for {dest_abs}: {names}. "
        "Inspect or restore the surviving backup(s) before capturing into this destination."
    )


def _validate_golden_destination_locked(dest_abs: Path, raw_out_dir: str | Path) -> None:
    """Ensure ``dest_abs`` is missing or an empty directory, with no orphaned backups."""
    if dest_abs == dest_abs.parent:
        raise ValueError(f"Refusing root path as golden capture destination: {raw_out_dir!r}")
    if dest_abs.is_symlink():
        raise ValueError(
            f"Refusing symlink as golden capture destination: {raw_out_dir!r}"
        )
    _handle_orphaned_golden_backups(dest_abs)
    if not dest_abs.exists():
        return
    if not dest_abs.is_dir():
        raise ValueError(
            f"Golden capture destination exists and is not a regular directory: {raw_out_dir!r}"
        )
    if any(dest_abs.iterdir()):
        raise ValueError(
            f"Refusing to overwrite non-empty golden capture destination {dest_abs}; choose a "
            "new or empty --out-dir so prior fixtures and files remain intact."
        )


def _validate_golden_destination(dest_abs: Path, raw_out_dir: str | Path) -> None:
    """Validate and recover orphaned backups under the per-destination lock."""
    with _golden_destination_lock(dest_abs):
        _validate_golden_destination_locked(dest_abs, raw_out_dir)


def _publish_staged_directory_locked(
    stage_dir: Path,
    dest_abs: Path,
    raw_out_dir: str | Path | None = None,
) -> None:
    """Atomically publish staged golden fixtures to a missing or empty ``dest_abs``."""
    target_label = dest_abs if raw_out_dir is None else raw_out_dir
    if raw_out_dir is not None and Path(raw_out_dir).is_symlink():
        raise ValueError(f"Refusing symlink as golden capture destination: {raw_out_dir!r}")
    _validate_golden_destination_locked(dest_abs, target_label)

    if not dest_abs.exists():
        os.replace(stage_dir, dest_abs)
        _fsync_directory(dest_abs.parent)
        return

    tag = uuid.uuid4().hex[:8]
    backup_name = f".{dest_abs.name}.backup-{tag}"
    backup_dir = dest_abs.parent / backup_name
    receipt_path = dest_abs.parent / f".{dest_abs.name}.pyvar3-backup-{tag}.json"
    receipt_payload = {
        "owner": _GOLDEN_BACKUP_RECEIPT_OWNER,
        "schema_version": 1,
        "target": str(dest_abs),
        "target_name": dest_abs.name,
        "backup_name": backup_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(receipt_path, json.dumps(receipt_payload, indent=2, ensure_ascii=False))

    try:
        os.replace(dest_abs, backup_dir)
        _fsync_directory(dest_abs.parent)
    except OSError as exc:
        _unlink_receipt(receipt_path, dest_abs.parent)
        msg = (
            f"Cannot atomically replace golden capture destination {dest_abs} ({exc}); "
            "prior contents remain intact. Close open handles or choose a fresh --out-dir."
        )
        if isinstance(exc, PermissionError):
            raise PermissionError(msg) from exc
        raise OSError(msg) from exc

    try:
        if any(backup_dir.iterdir()):
            os.replace(backup_dir, dest_abs)
            _fsync_directory(dest_abs.parent)
            _unlink_receipt(receipt_path, dest_abs.parent)
            raise ValueError(
                f"Refusing to overwrite non-empty golden capture destination {dest_abs}; choose "
                "a new or empty --out-dir so prior fixtures and files remain intact."
            )
        os.replace(stage_dir, dest_abs)
        _fsync_directory(dest_abs.parent)
    except BaseException:
        if backup_dir.exists() and not dest_abs.exists():
            try:
                os.replace(backup_dir, dest_abs)
                _fsync_directory(dest_abs.parent)
                _unlink_receipt(receipt_path, dest_abs.parent)
            except OSError:
                pass
        raise
    else:
        try:
            os.rmdir(backup_dir)
        except FileNotFoundError:
            pass
        _unlink_receipt(receipt_path, dest_abs.parent)


def _publish_staged_directory(
    stage_dir: Path,
    dest_abs: Path,
    raw_out_dir: str | Path | None = None,
) -> None:
    """Publish staged golden fixtures under the per-destination lock."""
    with _golden_destination_lock(dest_abs):
        _publish_staged_directory_locked(stage_dir, dest_abs, raw_out_dir=raw_out_dir)


def run_capture_golden(
    resource: str,
    family: InstrumentFamily = InstrumentFamily.E5270B,
    *,
    force_slot: int,
    sense_slot: int,
    out_dir: str | Path,
    expected_ohms: float = 1000.0,
    max_v: float = 0.5,
    icomp_a: float = 0.01,
    confirm_sacrificial_load: bool = False,
    transport_factory=None,
) -> Path:
    """Capture real/emulated responses across modes into golden fixture files."""
    if confirm_sacrificial_load is not True:
        raise ValueError("Refusing live stimulus without confirm_sacrificial_load=True.")
    tight_icomp = _validate_resistor_test_bounds(expected_ohms, max_v, icomp_a)

    dest = Path(out_dir)
    if dest.is_symlink():
        raise ValueError(f"Refusing symlink as golden capture destination: {out_dir!r}")
    dest_abs = dest.resolve()

    scenarios = [
        (
            "normal_linear_fmt21",
            21,
            0.0,
            max_v,
            11,
            icomp_a,
            SweepMode.LINEAR_SINGLE,
            True,
            False,
            False,
        ),
        (
            "normal_linear_fmt11",
            11,
            0.0,
            max_v,
            11,
            icomp_a,
            SweepMode.LINEAR_SINGLE,
            True,
            False,
            False,
        ),
        (
            "single_point",
            21,
            max_v * 0.5,
            max_v * 0.5,
            1,
            icomp_a,
            SweepMode.LINEAR_SINGLE,
            True,
            False,
            False,
        ),
        (
            "reverse_linear",
            21,
            max_v,
            0.0,
            11,
            icomp_a,
            SweepMode.LINEAR_SINGLE,
            True,
            False,
            False,
        ),
        (
            "double_sweep",
            21,
            0.0,
            max_v,
            6,
            icomp_a,
            SweepMode.LINEAR_DOUBLE,
            True,
            False,
            False,
        ),
        (
            "compliance_no_abort",
            21,
            0.0,
            max_v,
            6,
            tight_icomp,
            SweepMode.LINEAR_SINGLE,
            False,
            False,
            True,
        ),
        (
            "compliance_auto_abort",
            21,
            0.0,
            max_v,
            6,
            tight_icomp,
            SweepMode.LINEAR_SINGLE,
            True,
            True,
            False,
        ),
    ]

    with _golden_destination_lock(dest_abs):
        _validate_golden_destination_locked(dest_abs, out_dir)
        _mkdir_durable(dest_abs.parent, exist_ok=True, fsync_dir=_fsync_directory)
        stage_dir = Path(
            tempfile.mkdtemp(prefix=f".{dest_abs.name}.staging-", dir=dest_abs.parent)
        )

        try:
            runs_dir = stage_dir / "_raw_runs"
            index: dict[str, Any] = {
                "captured_utc": datetime.now(timezone.utc).isoformat(),
                "cases": {},
            }
            for (
                label,
                fmt,
                v0,
                v1,
                steps,
                icomp,
                mode,
                auto_abort,
                expect_auto_abort,
                expect_compliance,
            ) in scenarios:
                backend = _make_backend(resource, family, transport_factory=transport_factory)
                plan = _resistor_plan(
                    family=family,
                    force_slot=force_slot,
                    sense_slot=sense_slot,
                    start_v=v0,
                    stop_v=v1,
                    steps=steps,
                    icomp_a=icomp,
                    return_icomp_a=(icomp_a if (expect_compliance or expect_auto_abort) else None),
                    output_format=fmt,
                    sweep_mode=mode,
                    auto_abort=auto_abort,
                    max_abs_v=max_v,
                )
                aborted = False
                instrument_errors: tuple[int, ...] = ()
                run_dir: Path
                try:
                    res = SweepEngine(backend).run(plan, runs_dir)
                    if not res.shutdown_report.confirmed_safe:
                        raise ShutdownError(
                            f"Golden capture scenario {label!r} completed without confirmed safe "
                            "shutdown",
                            shutdown_report=res.shutdown_report,
                        )
                    if res.close_errors:
                        raise TransportError(
                            f"Golden capture scenario {label!r} incurred VISA close errors: "
                            + "; ".join(res.close_errors)
                        )
                    if expect_auto_abort:
                        raise ProtocolError(
                            f"Golden capture scenario {label!r} expected compliance auto-abort, "
                            "but completed normally without hitting compliance/abort"
                        )
                    run_dir = res.run_dir
                except MeasurementAbortedError as exc:
                    if exc.shutdown_report is None or not exc.shutdown_report.confirmed_safe:
                        raise ShutdownError(
                            f"Golden capture scenario {label!r} aborted without confirmed safe "
                            "shutdown",
                            shutdown_report=exc.shutdown_report,
                        ) from exc
                    if exc.close_errors:
                        raise TransportError(
                            f"Golden capture scenario {label!r} incurred VISA close errors: "
                            + "; ".join(exc.close_errors)
                        ) from exc
                    # Require explicit instrument abort evidence (e.g. error 227) rather than an
                    # isolated ADC-overflow sentinel without hardware auto-abort.
                    is_compliance_auto_abort = bool(
                        exc.auto_aborted_by_instrument or 227 in exc.instrument_errors
                    )
                    if not expect_auto_abort or not is_compliance_auto_abort:
                        raise
                    if exc.run_dir is None:
                        raise ProtocolError(
                            f"Golden capture scenario {label!r} aborted without run_dir"
                        ) from exc
                    aborted = True
                    instrument_errors = exc.instrument_errors
                    run_dir = Path(exc.run_dir)

                rec = RunStore.recover(run_dir)
                status_close_errors = (
                    rec.status.get("close_errors") if isinstance(rec.status, dict) else None
                )
                if isinstance(status_close_errors, list) and status_close_errors:
                    raise TransportError(
                        f"Golden capture scenario {label!r} recorded VISA close errors in status: "
                        + "; ".join(str(e) for e in status_close_errors)
                    )
                if len(rec.committed_chunks) != 1:
                    raise ProtocolError(
                        f"Golden capture scenario {label!r} expected 1 committed chunk, "
                        f"got {len(rec.committed_chunks)}"
                    )
                chunk_rec = rec.committed_chunks[0]
                if chunk_rec.get("chunk_id") != 0:
                    raise ProtocolError(
                        f"Golden capture scenario {label!r} committed unexpected chunk_id "
                        f"{chunk_rec.get('chunk_id')!r}"
                    )

                raw_rel = chunk_rec.get("raw_file")
                if not isinstance(raw_rel, str) or not raw_rel.strip():
                    raise ProtocolError(
                        f"Golden capture scenario {label!r} missing committed raw_file path"
                    )
                run_dir_resolved = run_dir.resolve()
                raw_txt_path = run_dir / raw_rel
                if (
                    raw_txt_path.is_symlink()
                    or not raw_txt_path.is_file()
                    or run_dir_resolved not in raw_txt_path.resolve().parents
                ):
                    raise ProtocolError(
                        f"Golden capture scenario {label!r} raw fixture missing or invalid: "
                        f"{raw_rel!r}"
                    )

                raw_bytes = raw_txt_path.read_bytes()
                expected_sha = chunk_rec.get("raw_sha256")
                actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                if (
                    not isinstance(expected_sha, str)
                    or not expected_sha
                    or actual_sha != expected_sha
                ):
                    raise ProtocolError(
                        f"Golden capture scenario {label!r} raw SHA-256 mismatch: "
                        f"expected {expected_sha!r}, got {actual_sha!r}"
                    )

                expected_rows = chunk_rec.get("row_count")
                if (
                    not raw_bytes.strip()
                    or len(rec.dataframe) == 0
                    or (
                        not isinstance(expected_rows, bool)
                        and isinstance(expected_rows, int)
                        and len(rec.dataframe) != expected_rows
                    )
                ):
                    raise ProtocolError(
                        f"Golden capture scenario {label!r} produced empty raw fixture or "
                        f"zero rows (raw_bytes={len(raw_bytes)}, rows={len(rec.dataframe)}, "
                        f"expected_rows={expected_rows!r})"
                    )

                allowed_integrity_errors: set[str] = set()
                if aborted and chunk_rec.get("is_complete") is False:
                    inc_reason = chunk_rec.get("incomplete_reason")
                    if inc_reason in (
                        "auto_aborted_sentinel",
                        "point_count_mismatch",
                        "instrument_error_227",
                    ):
                        allowed_integrity_errors.add(
                            f"Chunk 0 marked incomplete ({inc_reason})"
                        )
                unexpected_integrity_errors = [
                    err for err in rec.integrity_errors if err not in allowed_integrity_errors
                ]
                if unexpected_integrity_errors:
                    raise ProtocolError(
                        f"Golden capture scenario {label!r} failed evidence integrity check: "
                        + "; ".join(unexpected_integrity_errors)
                    )

                _, _, _, rec_schema, _ = _build_recovery_spec(rec.manifest)
                parsed_raw = parse_sweep_response(
                    raw_bytes.decode("ascii", errors="replace"),
                    rec_schema,
                    raw_bytes=raw_bytes,
                )
                raw_local_force_hits = 0
                raw_local_ret_hits = 0
                for pt in parsed_raw.points:
                    f_tok = pt.measurements.get(force_slot)
                    if f_tok is not None and bool(f_tok.status_flags & StatusFlag.THIS_COMPLIANCE):
                        raw_local_force_hits += 1
                    r_tok = pt.measurements.get(sense_slot)
                    if r_tok is not None and bool(r_tok.status_flags & StatusFlag.THIS_COMPLIANCE):
                        raw_local_ret_hits += 1
                gold_noise_floor_a = max(1e-11, tight_icomp * 1e-4)
                gold_step_v = max_v / max(steps - 1, 1)
                gold_grid_tol_v = min(max(1e-4, 1e-3 * max_v), 0.1 * gold_step_v)
                gold_zero_i_tol_a = (2.0 * gold_grid_tol_v / expected_ohms) + gold_noise_floor_a
                if expect_compliance:
                    comp_eval = _evaluate_resistor_compliance(
                        rec.dataframe,
                        expected_ohms=expected_ohms,
                        tight_icomp=tight_icomp,
                        tolerance_pct=15.0,
                        noise_floor_a=gold_noise_floor_a,
                        zero_i_tol_a=gold_zero_i_tol_a,
                        expected_rows=steps,
                    )
                    if (
                        raw_local_force_hits == 0
                        or raw_local_ret_hits > 0
                        or not comp_eval["ok"]
                    ):
                        raise ProtocolError(
                            f"Golden capture scenario {label!r} expected compliance status "
                            f"evidence on Force slot {force_slot} "
                            f"(local_force={raw_local_force_hits}, "
                            f"local_return={raw_local_ret_hits}, eval_ok={comp_eval['ok']}, "
                            f"clamp_ok={comp_eval['clamp_current_within_tolerance']})"
                        )
                elif expect_auto_abort:
                    allowed_auto_abort_anomalies = {
                        "Sentinel overflow/auto-abort reading (199.999E+99) encountered",
                        "Instrument reported error 227 (auto-abort)",
                    }
                    if 0 < len(parsed_raw.points) < rec_schema.expected_points:
                        allowed_auto_abort_anomalies.add(
                            f"Expected {rec_schema.expected_points} sweep points, parsed "
                            f"{len(parsed_raw.points)}"
                        )
                    live_anomalies = [
                        str(a) for a in (chunk_rec.get("anomalies") or ())
                    ]
                    bad_anomalies = [
                        a
                        for a in (*live_anomalies, *parsed_raw.anomalies)
                        if a not in allowed_auto_abort_anomalies
                    ]
                    if (
                        bad_anomalies
                        or parsed_raw.incomplete_reason
                        not in (None, "auto_aborted_sentinel", "point_count_mismatch")
                        or len(parsed_raw.points) < 2
                        or len(parsed_raw.points) > rec_schema.expected_points
                        or len(rec.dataframe) != len(parsed_raw.points)
                        or any(
                            (not pt.is_complete) or (not pt.source_matches_expected)
                            for pt in parsed_raw.points
                        )
                    ):
                        raise ProtocolError(
                            f"Golden capture scenario {label!r} auto-abort chunk contains "
                            "unexpected protocol, count, grid, or timestamp anomalies: "
                            + ("; ".join(bad_anomalies) or str(parsed_raw.incomplete_reason))
                        )
                    clamp_tol_gold = max(0.05, 0.15) * tight_icomp + gold_noise_floor_a
                    df_gold = rec.dataframe
                    for pre_idx in range(len(parsed_raw.points) - 1):
                        pt_pre = parsed_raw.points[pre_idx]
                        f_pre = pt_pre.measurements.get(force_slot)
                        r_pre = pt_pre.measurements.get(sense_slot)
                        if (
                            f_pre is None
                            or r_pre is None
                            or not f_pre.is_valid
                            or not r_pre.is_valid
                            or f_pre.is_sentinel_overflow
                            or r_pre.is_sentinel_overflow
                            or f_pre.compliance_hit
                            or r_pre.compliance_hit
                            or not math.isfinite(float(f_pre.numeric_value))
                            or not math.isfinite(float(r_pre.numeric_value))
                        ):
                            raise ProtocolError(
                                f"Golden capture scenario {label!r} pre-trigger point {pre_idx} "
                                "contains invalid, overflow, or compliance status"
                            )
                        row_pre = df_gold.iloc[pre_idx]
                        has_pt_col = "is_point_valid" in df_gold.columns
                        if (
                            (has_pt_col and not bool(row_pre.get("is_point_valid", False)))
                            or not bool(row_pre.get("valid_Force_I", False))
                            or not bool(row_pre.get("valid_Return_I", False))
                        ):
                            raise ProtocolError(
                                f"Golden capture scenario {label!r} pre-trigger row {pre_idx} "
                                "is not valid across both Force and Return channels"
                            )
                        v_pre = float(
                            pt_pre.source_value
                            if pt_pre.source_value is not None
                            else row_pre["set_Force_V"]
                        )
                        fi_pre = float(row_pre["meas_Force_I_A"])
                        ri_pre = float(row_pre["meas_Return_I_A"])
                        if (
                            not math.isfinite(fi_pre)
                            or not math.isfinite(ri_pre)
                            or abs(fi_pre) > tight_icomp + clamp_tol_gold
                            or abs(ri_pre) > tight_icomp + clamp_tol_gold
                        ):
                            raise ProtocolError(
                                f"Golden capture scenario {label!r} pre-trigger point {pre_idx} "
                                "current exceeds auto-abort clamp bound"
                            )
                        if abs(v_pre) <= 1e-6:
                            if abs(fi_pre) > gold_zero_i_tol_a or abs(ri_pre) > gold_zero_i_tol_a:
                                raise ProtocolError(
                                    f"Golden capture scenario {label!r} zero-V point {pre_idx} "
                                    f"exceeded tolerance ({fi_pre!r}, {ri_pre!r})"
                                )
                        elif (abs(v_pre) / (expected_ohms * 0.85)) < (tight_icomp * 0.98):
                            i_exp_pre = v_pre / expected_ohms
                            tol_pre = 0.15 * abs(i_exp_pre) + gold_noise_floor_a
                            if (
                                abs(fi_pre - i_exp_pre) > tol_pre
                                or abs((-ri_pre) - i_exp_pre) > tol_pre
                            ):
                                raise ProtocolError(
                                    f"Golden capture scenario {label!r} pre-clamp point {pre_idx} "
                                    "failed ohmic check across Force/Return channels"
                                )

                    final_pt = parsed_raw.points[-1]
                    final_f_tok = final_pt.measurements.get(force_slot)
                    final_r_tok = final_pt.measurements.get(sense_slot)
                    if (
                        final_f_tok is None
                        or final_r_tok is None
                        or not bool(final_f_tok.status_flags & StatusFlag.THIS_COMPLIANCE)
                        or bool(final_r_tok.status_flags & StatusFlag.THIS_COMPLIANCE)
                    ):
                        raise ProtocolError(
                            f"Golden capture scenario {label!r} final auto-abort point lacked "
                            "Force-only local compliance evidence"
                        )
                    if final_f_tok.is_valid and (
                        not math.isfinite(float(final_f_tok.numeric_value))
                        or abs(float(final_f_tok.numeric_value)) > tight_icomp + clamp_tol_gold
                    ):
                        raise ProtocolError(
                            f"Golden capture scenario {label!r} final Force current exceeded clamp"
                        )
                    if final_r_tok.is_valid and (
                        not math.isfinite(float(final_r_tok.numeric_value))
                        or abs(float(final_r_tok.numeric_value)) > tight_icomp + clamp_tol_gold
                    ):
                        raise ProtocolError(
                            f"Golden capture scenario {label!r} final Return current exceeded clamp"
                        )
                    if raw_local_force_hits == 0 or raw_local_ret_hits > 0:
                        raise ProtocolError(
                            f"Golden capture scenario {label!r} expected local Force auto-abort "
                            f"compliance evidence (local_force={raw_local_force_hits}, "
                            f"local_return={raw_local_ret_hits})"
                        )

                (stage_dir / f"{label}.raw.txt").write_bytes(raw_bytes)
                index["cases"][label] = {
                    "fmt": fmt,
                    "sweep_mode": int(mode),
                    "steps": steps,
                    "auto_abort": auto_abort,
                    "aborted": aborted,
                    "instrument_errors": list(instrument_errors),
                    "shutdown_confirmed": True,
                    "rows": len(rec.dataframe),
                    "compliance_points": raw_local_force_hits,
                    "raw_file": f"{label}.raw.txt",
                    "raw_sha256": actual_sha,
                }

            (stage_dir / "golden_index.json").write_text(
                json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            _publish_staged_directory_locked(stage_dir, dest_abs, raw_out_dir=out_dir)
        except BaseException as cap_exc:
            has_raw_runs = runs_dir.is_dir() and any(runs_dir.iterdir())
            if has_raw_runs:
                preserved_dir = dest_abs.parent / (
                    f"{dest_abs.name}.failed-runs-"
                    f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
                )
                moved = False
                move_err: OSError | None = None
                fsync_err: OSError | None = None
                try:
                    os.replace(runs_dir, preserved_dir)
                    moved = True
                except OSError as exc:
                    move_err = exc

                if moved:
                    actual_preserved = preserved_dir
                    try:
                        _fsync_directory(dest_abs.parent)
                    except OSError as exc:
                        fsync_err = exc
                else:
                    actual_preserved = runs_dir

                try:
                    setattr(cap_exc, "preserved_raw_runs_dir", actual_preserved)
                    setattr(cap_exc, "preserved_raw_runs_fsync_error", fsync_err)
                    setattr(cap_exc, "preserved_raw_runs_move_error", move_err)
                except Exception:
                    pass

                if moved and fsync_err is not None:
                    note_msg = (
                        "Preserved raw RunStore evidence from failed golden capture at: "
                        f"{actual_preserved} (warning: parent directory fsync failed — "
                        f"durability unconfirmed: {fsync_err})"
                    )
                elif moved:
                    note_msg = (
                        "Preserved raw RunStore evidence from failed golden capture at: "
                        f"{actual_preserved}"
                    )
                else:
                    note_msg = (
                        "Preserved raw RunStore evidence from failed golden capture in "
                        f"staging dir: {actual_preserved} "
                        f"(warning: failed to move to {preserved_dir}: {move_err})"
                    )
                attach_exception_note(cap_exc, note_msg)

                if moved and stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)
            elif stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            raise
    return dest
