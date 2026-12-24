"""Qt-free tests for semantic plot series, bounded queue coalescing, and SafetyUiState."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from pyvar3.gui.event_queue import BoundedUiEventQueue
from pyvar3.gui.plot_data import (
    build_3d_dataset,
    build_plot_series,
    discover_semantic_columns,
    y_axis_label,
)
from pyvar3.gui.safety_state import SafetyUiState
from pyvar3.instruments.safety import SafetyLatchSnapshot, SafetyState, ShutdownReport
from pyvar3.storage.run_store import SweepChunk


def _make_nmos_pmos_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Chunk 0: NMOS double sweep at 77 K with zero, compliance, invalid, and NaN
            {
                "chunk_id": 0, "point_index": 0, "set_Gate_V": 0.0, "set_Drain_V": 0.5,
                "set_temperature_K": 77.0, "meas_temp_A_K": 77.02,
                "meas_Drain_I_A": 0.0, "status_Drain_I": "N",
                "valid_Drain_I": True, "comp_Drain_I": False,
            },
            {
                "chunk_id": 0, "point_index": 1, "set_Gate_V": 0.5, "set_Drain_V": 0.5,
                "set_temperature_K": 77.0, "meas_temp_A_K": 77.01,
                "meas_Drain_I_A": 1e-6, "status_Drain_I": "N",
                "valid_Drain_I": True, "comp_Drain_I": False,
            },
            {
                "chunk_id": 0, "point_index": 2, "set_Gate_V": 1.0, "set_Drain_V": 0.5,
                "set_temperature_K": 77.0, "meas_temp_A_K": 77.03,
                "meas_Drain_I_A": 1e-3, "status_Drain_I": "C",
                "valid_Drain_I": True, "comp_Drain_I": True,
            },
            {
                "chunk_id": 0, "point_index": 3, "set_Gate_V": 0.5, "set_Drain_V": 0.5,
                "set_temperature_K": 77.0, "meas_temp_A_K": 77.04,
                "meas_Drain_I_A": 9e-7, "status_Drain_I": "X",
                "valid_Drain_I": False, "comp_Drain_I": False,
            },
            {
                "chunk_id": 0, "point_index": 4, "set_Gate_V": 0.0, "set_Drain_V": 0.5,
                "set_temperature_K": 77.0, "meas_temp_A_K": 77.02,
                "meas_Drain_I_A": math.nan, "status_Drain_I": "V",
                "valid_Drain_I": False, "comp_Drain_I": False,
            },
            # Chunk 1: PMOS negative current at 300 K
            {
                "chunk_id": 1, "point_index": 0, "set_Gate_V": 0.0, "set_Drain_V": -1.0,
                "set_temperature_K": 300.0, "meas_temp_A_K": 300.0,
                "meas_Drain_I_A": -1e-9, "status_Drain_I": "N",
                "valid_Drain_I": True, "comp_Drain_I": False,
            },
            {
                "chunk_id": 1, "point_index": 1, "set_Gate_V": -1.0, "set_Drain_V": -1.0,
                "set_temperature_K": 300.0, "meas_temp_A_K": 300.0,
                "meas_Drain_I_A": -1e-4, "status_Drain_I": "N",
                "valid_Drain_I": True, "comp_Drain_I": False,
            },
        ]
    )


def test_plot_data_signed_linear_abs_log_branches_and_thermal_slices() -> None:
    df = _make_nmos_pmos_df()
    cols = discover_semantic_columns(df)
    assert "set_Gate_V" in cols.x_candidates
    assert "meas_Drain_I_A" in cols.y_candidates
    assert cols.temp_channels == ("A",)
    assert y_axis_label("meas_Drain_I_A", "abs_log") == "|I_Drain| (A, log10)"
    assert y_axis_label("meas_Drain_I_A", "linear") == "I_Drain (A)"

    lin_series = build_plot_series(
        df, x_col="set_Gate_V", y_col="meas_Drain_I_A", y_mode="linear", separate_branches=True
    )
    assert [s.branch for s in lin_series] == ["forward", "reverse", "single"]
    pmos = lin_series[2]
    assert pmos.sign_summary == "negative"
    assert np.all(pmos.y_plot < 0)

    log_series = build_plot_series(
        df, x_col="set_Gate_V", y_col="meas_Drain_I_A", y_mode="abs_log", separate_branches=True
    )
    fwd, rev, pmos_log = log_series
    assert fwd.omitted_zero_count == 1
    assert np.isnan(fwd.y_plot[0])  # zero is NEVER coerced to a fake floor
    assert math.isclose(fwd.y_plot[1], -6.0, rel_tol=1e-9)
    assert fwd.compliance_count == 1
    assert len(fwd.y_plot) == 3
    assert len(rev.y_plot) == 2
    assert rev.omitted_invalid_count == 1
    assert rev.omitted_nonfinite_count == 1
    assert np.isnan(rev.y_plot[0])  # invalid point stays NaN
    assert np.isnan(rev.y_plot[1])  # NaN point stays NaN
    assert pmos_log.sign_summary == "negative"
    assert math.isclose(pmos_log.y_plot[0], -9.0, rel_tol=1e-9)
    assert math.isclose(pmos_log.y_plot[1], -4.0, rel_tol=1e-9)
    assert pmos_log.y_signed[1] == -1e-4  # raw sign preserved

    sliced = build_plot_series(
        df,
        x_col="set_Gate_V",
        y_col="meas_Drain_I_A",
        y_mode="abs_log",
        temp_filter={300.0},
    )
    assert len(sliced) == 1
    assert sliced[0].set_temperature_k == 300.0

    ds3d = build_3d_dataset(
        df,
        x_col="set_Gate_V",
        y_col="set_Drain_V",
        z_col="meas_Drain_I_A",
        y_mode="abs_log",
    )
    assert len(ds3d.series) == 3
    assert ds3d.z_axis_label == "|I_Drain| (A, log10)"
    assert all(len(yv) == len(s.x) for s, yv in zip(ds3d.series, ds3d.y_values))


def test_bounded_ui_event_queue_coalesces_without_dropping_terminals() -> None:
    from types import SimpleNamespace
    q = BoundedUiEventQueue(max_chunks=3)
    parsed = SimpleNamespace(raw_text="", points=(), is_complete=True)
    for cid in range(7):
        q.push_chunk(
            SweepChunk(
                chunk_id=cid,
                outer_coords={},
                constant_biases={},
                parsed=parsed,  # type: ignore[arg-type]
                dataframe=pd.DataFrame(),
                started_utc="",
                completed_utc="",
                monotonic_s=float(cid),
            )
        )
    q.push_terminal("run_completed", {"ok": True})
    q.push_progress(7, 7, 1.2)
    batch = q.drain()
    assert [c.chunk_id for c in batch.chunks] == [4, 5, 6]
    assert batch.dropped_render_frames == 4
    assert batch.latest_progress == (7, 7, 1.2)
    assert len(batch.terminal_events) == 1
    assert batch.terminal_events[0].kind == "run_completed"


def test_safety_ui_state_fault_persists_across_save_errors() -> None:
    st = SafetyUiState("sim://e5270b")
    st.set_plan_valid(True)
    assert st.snapshot().can_start is True

    st.mark_run_started("run_1")
    assert st.snapshot().can_start is False
    assert st.snapshot().can_estop is True

    bad_report = ShutdownReport(confirmed_safe=False, reason="LOP? readback failed")
    st.apply_shutdown_report(bad_report)
    snap = st.snapshot()
    assert snap.level == "fault_unknown"
    assert snap.can_start is False
    assert snap.can_recover is True

    # Save error shown independently and dismissing it MUST NOT clear UNKNOWN_OUTPUT_STATE.
    st.set_save_error("Disk full writing profile.json")
    assert st.snapshot().save_error_banner == "Disk full writing profile.json"
    assert st.snapshot().level == "fault_unknown"
    st.clear_save_error()
    assert st.snapshot().save_error_banner == ""
    assert st.snapshot().level == "fault_unknown"
    assert st.snapshot().can_start is False

    # Latch recovery clears hardware fault only when SAFE is verified.
    st.sync_from_latch(
        SafetyLatchSnapshot(state=SafetyState.SAFE, last_report=None, fault_reason=None)
    )
    assert st.snapshot().level == "idle_safe"
    assert st.snapshot().can_start is True

    # Thermal fault stays active independently of SMU SAFE state.
    st.set_thermal_fault("HTRST=SHORT")
    assert st.snapshot().smu_fault_active is False
    assert st.snapshot().thermal_fault_active is True
    assert st.snapshot().level == "fault_unknown"
    assert st.snapshot().can_start is False


def test_plot_data_point_level_validity_and_turnaround_branch_identity() -> None:
    # Point-level mismatch: Drain channel valid=True, is_point_valid=False (e.g. V readback off).
    df_mismatch = pd.DataFrame(
        [
            {
                "chunk_id": 0, "point_index": 0, "is_point_valid": True,
                "set_Gate_V": 0.0, "meas_Drain_I_A": 1e-6,
                "status_Drain_I": "N", "valid_Drain_I": True, "comp_Drain_I": False,
            },
            {
                "chunk_id": 0, "point_index": 1, "is_point_valid": False,
                "set_Gate_V": 0.1, "meas_Drain_I_A": 1e-6,
                "status_Drain_I": "N", "valid_Drain_I": True, "comp_Drain_I": False,
            },
        ]
    )
    s_log = build_plot_series(
        df_mismatch, x_col="set_Gate_V", y_col="meas_Drain_I_A", y_mode="abs_log"
    )
    assert len(s_log) == 1
    assert math.isclose(s_log[0].y_plot[0], -6.0, rel_tol=1e-9)
    assert np.isnan(s_log[0].y_plot[1])
    assert s_log[0].omitted_invalid_count == 1
    ds3d = build_3d_dataset(
        df_mismatch,
        x_col="set_Gate_V",
        y_col="point_index",
        z_col="meas_Drain_I_A",
        y_mode="abs_log",
    )
    assert np.isnan(ds3d.series[0].y_plot[1])

    # Double-sweep repeated turnaround [0, .5, 1, 1, .5, 0] -> exact 3 fwd / 3 rev (no dup).
    df_dbl = pd.DataFrame(
        [
            {
                "chunk_id": 0, "point_index": i, "is_point_valid": True,
                "set_Gate_V": v, "meas_Drain_I_A": cur,
                "status_Drain_I": "C" if i == 2 else "N",
                "valid_Drain_I": True, "comp_Drain_I": i == 2,
            }
            for i, (v, cur) in enumerate(
                [(0.0, 1e-9), (0.5, 1e-6), (1.0, 1e-3), (1.0, 8e-4), (0.5, 9e-7), (0.0, 1.1e-9)]
            )
        ]
    )
    s_dbl = build_plot_series(
        df_dbl, x_col="set_Gate_V", y_col="meas_Drain_I_A", y_mode="linear"
    )
    assert [(s.branch, len(s.x), s.compliance_count) for s in s_dbl] == [
        ("forward", 3, 1),
        ("reverse", 3, 0),
    ]
    # Branch identity preserved even when displayed against point_index!
    s_idx = build_plot_series(
        df_dbl, x_col="point_index", y_col="meas_Drain_I_A", y_mode="linear"
    )
    assert [(s.branch, len(s.x)) for s in s_idx] == [("forward", 3), ("reverse", 3)]

    # Explicit imported sweep_branch column survives alternate display X axes.
    df_imp = pd.DataFrame(
        [
            {
                "chunk_id": 0, "point_index": 0, "sweep_branch": "forward",
                "set_Gate_V": 0.0, "meas_Drain_I_A": 1e-9,
                "status_Drain_I": "UNKNOWN", "valid_Drain_I": False, "comp_Drain_I": pd.NA,
            },
            {
                "chunk_id": 0, "point_index": 0, "sweep_branch": "reverse",
                "set_Gate_V": 0.5, "meas_Drain_I_A": 2e-6,
                "status_Drain_I": "UNKNOWN", "valid_Drain_I": False, "comp_Drain_I": pd.NA,
            },
        ]
    )
    s_imp = build_plot_series(
        df_imp,
        x_col="point_index",
        y_col="meas_Drain_I_A",
        include_legacy_unknown=True,
    )
    assert [s.branch for s in s_imp] == ["forward", "reverse"]
