"""Unified streaming SweepEngine over narrow instrument backends (Issues #5, #6, #7, #12)."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from pyvar3.exceptions import MeasurementAbortedError, ShutdownError
from pyvar3.experiment.compiler import CompiledExperimentPlan, CurvePointSet, PlanCompiler
from pyvar3.experiment.plan import ExperimentPlan
from pyvar3.instruments.base import SMUInstrumentBackend
from pyvar3.instruments.capabilities import MainframeInventory, SMUSlotCapability
from pyvar3.instruments.flex_parser import ParsedSweepResult
from pyvar3.instruments.safety import CancellationToken, CancelMode, SafetyState, ShutdownReport
from pyvar3.storage.run_store import RunStore, SweepChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    """Final auditable summary returned by SweepEngine.run()."""

    run_id: str
    run_dir: Path
    final_state: str
    completed_chunks: int
    incomplete_chunks: int
    total_expected_chunks: int
    shutdown_report: ShutdownReport
    observer_errors: tuple[str, ...] = ()
    error: str | None = None


def _build_chunk_dataframe(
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
        # Preserve deterministic column schema even for an empty chunk.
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


class SweepEngine:
    """Unified N-dimensional streaming measurement engine over SMUInstrumentBackend."""

    def __init__(self, backend: SMUInstrumentBackend) -> None:
        self.backend = backend

    def run(
        self,
        plan: ExperimentPlan,
        out_dir: str | Path,
        *,
        inventory: MainframeInventory | None = None,
        manual_slots: dict[int, SMUSlotCapability] | None = None,
        asu_slots: frozenset[int] = frozenset(),
        cancel_token: CancellationToken | None = None,
        on_chunk: Callable[[SweepChunk], None] | None = None,
        on_progress: Callable[[int, int, float], None] | None = None,
        reset_instrument: bool = True,
    ) -> RunResult:
        """Compile, validate, execute, stream to RunStore, and verify safe shutdown."""
        self.backend.safety_latch.assert_can_energize()
        token = cancel_token or CancellationToken()

        self.backend.connect()
        try:
            active_inventory = inventory
            if active_inventory is None:
                active_inventory = self.backend.discover_inventory(
                    asu_slots=asu_slots,
                    manual_slots=manual_slots,
                )

            # Validate & compile BEFORE sending any output-enabling commands!
            compiled = PlanCompiler.compile(plan, active_inventory)
            store = RunStore.create_run(out_dir, compiled, active_inventory, plan)

            completed_chunks = 0
            incomplete_chunks = 0
            observer_errors: list[str] = []
            primary_exc: BaseException | None = None
            aborted_flag = False
            abort_mode = "NONE"
            run_t0 = time.monotonic()

            try:
                self.backend.initialize_session(
                    fmt=compiled.execution_config.fmt,
                    fmt_mode=compiled.execution_config.fmt_mode,
                    reset_instrument=reset_instrument,
                    disable_auto_cal=True,
                )
                self.backend.configure_sweep(compiled.execution_config)

                for curve in compiled.curves:
                    if token.mode != CancelMode.NONE:
                        aborted_flag = True
                        abort_mode = token.mode.value
                        break

                    curve_start_utc = datetime.now(timezone.utc).isoformat()
                    self.backend.set_constant_biases(curve.bias_commands)
                    outcome = self.backend.execute_inner_sweep(
                        compiled.execution_config.expected_schema,
                        cancel_token=token,
                    )
                    done_monotonic = time.monotonic() - run_t0
                    done_utc = datetime.now(timezone.utc).isoformat()

                    df = _build_chunk_dataframe(
                        curve.curve_index,
                        curve,
                        compiled,
                        outcome.parsed,
                        monotonic_s=done_monotonic,
                        timestamp_utc=done_utc,
                    )
                    chunk = SweepChunk(
                        chunk_id=curve.curve_index,
                        outer_coords=dict(curve.outer_coords),
                        constant_biases=dict(curve.constant_biases),
                        parsed=outcome.parsed,
                        dataframe=df,
                        started_utc=curve_start_utc,
                        completed_utc=done_utc,
                        monotonic_s=done_monotonic,
                    )

                    # Durability FIRST: commit chunk to RunStore before invoking UI/plot callbacks.
                    if outcome.parsed.total_tokens_parsed > 0 or outcome.parsed.anomalies:
                        receipt = store.commit_chunk(chunk)
                        if receipt.is_complete:
                            completed_chunks += 1
                        else:
                            incomplete_chunks += 1

                    # Observer / plotting errors must never block cleanup or corrupt RunStore.
                    if on_chunk is not None:
                        try:
                            on_chunk(chunk)
                        except Exception as cb_exc:
                            err_msg = f"on_chunk error (chunk {curve.curve_index}): {cb_exc}"
                            observer_errors.append(err_msg)
                            logger.exception(
                                "Observer on_chunk failed on chunk %s", curve.curve_index
                            )

                    if on_progress is not None:
                        try:
                            on_progress(
                                curve.curve_index + 1,
                                compiled.total_curves,
                                done_monotonic,
                            )
                        except Exception as pg_exc:
                            observer_errors.append(f"on_progress error: {pg_exc}")
                            logger.exception("Observer on_progress failed")

                    if outcome.aborted_by_user:
                        aborted_flag = True
                        abort_mode = CancelMode.ACTIVE_ABORT.value
                        break
                    if outcome.auto_aborted_by_instrument or not outcome.parsed.is_complete:
                        aborted_flag = True
                        abort_mode = outcome.parsed.incomplete_reason or "INCOMPLETE_CHUNK"
                        break

                if token.mode != CancelMode.NONE and not aborted_flag:
                    aborted_flag = True
                    abort_mode = token.mode.value

            except BaseException as exc:
                primary_exc = exc
                logger.error("SweepEngine run %s aborted by exception: %s", store.run_dir.name, exc)

            # ALWAYS perform verified safe shutdown when outputs may have been energized.
            if self.backend.safety_latch.state == SafetyState.ENERGIZED:
                reason = (
                    "exception"
                    if primary_exc is not None
                    else ("abort" if aborted_flag else "normal_completion")
                )
                shutdown_report = self.backend.verified_safe_shutdown(reason)
            else:
                shutdown_report = ShutdownReport(confirmed_safe=True, reason="never_energized")

            if primary_exc is not None:
                req_state = "FAILED"
                err_str = str(primary_exc)
            elif aborted_flag:
                req_state = "ABORTED"
                err_str = f"Aborted ({abort_mode})"
            else:
                req_state = "COMPLETED"
                err_str = None

            try:
                final_state = store.finalize(
                    req_state,
                    shutdown_report=shutdown_report,
                    error=err_str,
                )
            except Exception as fin_exc:
                logger.exception(
                    "Failed finalizing RunStore checkpoint %s: %s", store.run_dir, fin_exc
                )
                final_state = "FAILED"
                if primary_exc is None:
                    primary_exc = fin_exc

            if primary_exc is not None:
                raise primary_exc

            if aborted_flag:
                raise MeasurementAbortedError(
                    f"Measurement {store.run_dir.name} aborted ({abort_mode}); "
                    f"{completed_chunks} complete chunk(s) preserved in {store.run_dir}",
                    mode=abort_mode,
                    run_dir=store.run_dir,
                    completed_chunks=completed_chunks,
                    shutdown_report=shutdown_report,
                )

            if not shutdown_report.confirmed_safe:
                raise ShutdownError(
                    f"Measurement data saved to {store.run_dir}, but hardware safe shutdown "
                    f"could not be verified: {'; '.join(shutdown_report.errors)}",
                    shutdown_report=shutdown_report,
                )

            return RunResult(
                run_id=store.run_dir.name,
                run_dir=store.run_dir,
                final_state=final_state,
                completed_chunks=completed_chunks,
                incomplete_chunks=incomplete_chunks,
                total_expected_chunks=compiled.total_curves,
                shutdown_report=shutdown_report,
                observer_errors=tuple(observer_errors),
                error=err_str,
            )
        finally:
            self.backend.close()
