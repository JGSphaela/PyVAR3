"""Unified streaming SweepEngine over narrow instrument backends (Issues #5, #6, #7, #12)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pyvar3.exceptions import MeasurementAbortedError, ProtocolError, ShutdownError
from pyvar3.experiment.compiler import PlanCompiler
from pyvar3.experiment.plan import ExperimentPlan
from pyvar3.instruments.base import SMUInstrumentBackend
from pyvar3.instruments.capabilities import MainframeInventory, SMUSlotCapability
from pyvar3.instruments.safety import (
    CancellationToken,
    CancelMode,
    SafetyLatchSnapshot,
    SafetyState,
    ShutdownReport,
    attach_exception_note,
)
from pyvar3.storage.dataframe import build_chunk_dataframe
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


def _validate_inventory_match(
    live: MainframeInventory, expected: MainframeInventory
) -> None:
    """Verify connected live hardware matches an explicit --inventory expectation."""
    mismatches: list[str] = []
    if live.family != expected.family:
        mismatches.append(f"family live={live.family.value} != expected={expected.family.value}")
    if expected.model and live.model.upper() != expected.model.upper():
        mismatches.append(f"model live={live.model!r} != expected={expected.model!r}")
    if (
        expected.raw_idn.strip()
        and live.raw_idn.strip()
        and live.raw_idn.strip() != expected.raw_idn.strip()
    ):
        mismatches.append(f"*IDN? live={live.raw_idn!r} != expected={expected.raw_idn!r}")

    live_slots = {s: c.module_type.value for s, c in live.slots.items()}
    exp_slots = {s: c.module_type.value for s, c in expected.slots.items()}
    if live_slots != exp_slots:
        mismatches.append(f"slots live={live_slots} != expected={exp_slots}")

    if mismatches:
        raise ProtocolError(
            "Connected instrument failed --inventory identity verification: "
            + "; ".join(mismatches)
        )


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
        on_xe_in_flight: Callable[[], None] | None = None,
        reset_instrument: bool = True,
    ) -> RunResult:
        """Compile, validate, execute, stream to RunStore, and verify safe shutdown."""
        self.backend.safety_latch.assert_can_energize()
        token = cancel_token or CancellationToken()

        self.backend.connect()
        try:
            # Re-verify latch AFTER connect() resolves any VISA alias to its canonical resource.
            self.backend.safety_latch.assert_can_energize()

            merged_asu = frozenset(asu_slots)
            if inventory is not None:
                merged_asu = merged_asu | frozenset(
                    s for s, cap in inventory.slots.items() if cap.has_verified_asu
                )

            # ALWAYS perform read-only identity & slot verification before compiling/energizing,
            # even when an explicit --inventory expectation file is supplied.
            active_inventory = self.backend.discover_inventory(
                asu_slots=merged_asu,
                manual_slots=manual_slots,
            )
            if inventory is not None:
                _validate_inventory_match(active_inventory, inventory)

            # Validate & compile BEFORE sending any output-enabling commands!
            compiled = PlanCompiler.compile(plan, active_inventory)
            prev_shutdown_report = self.backend.safety_latch.snapshot().last_report
            store = RunStore.create_run(out_dir, compiled, active_inventory, plan)

            completed_chunks = 0
            incomplete_chunks = 0
            observer_errors: list[str] = []
            primary_exc: BaseException | None = None
            aborted_flag = False
            abort_mode = "NONE"
            last_sweep_interrupted = False
            last_salvaged_points: int | None = None
            last_expected_points: int | None = None
            last_abort_readback_ok = True
            last_abort_readback_error: str | None = None
            last_auto_aborted_by_instrument = False
            last_instrument_errors: tuple[int, ...] = ()
            run_t0 = time.monotonic()

            try:
                if token.mode != CancelMode.NONE:
                    aborted_flag = True
                    abort_mode = token.mode.value
                else:
                    self.backend.initialize_session(
                        fmt=compiled.execution_config.fmt,
                        fmt_mode=compiled.execution_config.fmt_mode,
                        reset_instrument=reset_instrument,
                        disable_auto_cal=True,
                    )
                    if token.mode != CancelMode.NONE:
                        aborted_flag = True
                        abort_mode = token.mode.value
                    else:
                        self.backend.configure_sweep(
                            compiled.execution_config, cancel_token=token
                        )

                        if token.mode != CancelMode.NONE:
                            aborted_flag = True
                            abort_mode = token.mode.value
                        else:
                            for curve in compiled.curves:
                                if token.mode != CancelMode.NONE:
                                    aborted_flag = True
                                    abort_mode = token.mode.value
                                    break

                                curve_start_utc = datetime.now(timezone.utc).isoformat()
                                self.backend.set_constant_biases(
                                    curve.bias_commands, cancel_token=token
                                )
                                if token.mode != CancelMode.NONE:
                                    aborted_flag = True
                                    abort_mode = token.mode.value
                                    break

                                outcome = self.backend.execute_inner_sweep(
                                    compiled.execution_config.expected_schema,
                                    cancel_token=token,
                                    on_xe_in_flight=on_xe_in_flight,
                                )
                                done_monotonic = time.monotonic() - run_t0
                                done_utc = datetime.now(timezone.utc).isoformat()

                                df = build_chunk_dataframe(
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

                                # Durability FIRST: commit chunk before callbacks.
                                parsed_ok = outcome.parsed
                                if parsed_ok.total_tokens_parsed > 0 or parsed_ok.anomalies:
                                    receipt = store.commit_chunk(chunk)
                                    if receipt.is_complete:
                                        completed_chunks += 1
                                    else:
                                        incomplete_chunks += 1

                                # Observer errors must never block cleanup or corrupt RunStore.
                                if on_chunk is not None:
                                    try:
                                        on_chunk(chunk)
                                    except Exception as cb_exc:
                                        err_msg = (
                                            f"on_chunk error (chunk {curve.curve_index}): {cb_exc}"
                                        )
                                        observer_errors.append(err_msg)
                                        logger.exception(
                                            "Observer on_chunk failed on chunk %s",
                                            curve.curve_index,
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
                                    abort_mode = (
                                        token.mode.value
                                        if token.mode != CancelMode.NONE
                                        else CancelMode.ACTIVE_ABORT.value
                                    )
                                    last_sweep_interrupted = outcome.sweep_interrupted
                                    last_salvaged_points = outcome.salvaged_points
                                    last_expected_points = outcome.expected_points
                                    last_abort_readback_ok = outcome.abort_readback_ok
                                    last_abort_readback_error = outcome.abort_readback_error
                                    break
                                if (
                                    outcome.auto_aborted_by_instrument
                                    or not outcome.parsed.is_complete
                                ):
                                    aborted_flag = True
                                    abort_mode = (
                                        outcome.parsed.incomplete_reason or "INCOMPLETE_CHUNK"
                                    )
                                    last_auto_aborted_by_instrument = (
                                        outcome.auto_aborted_by_instrument
                                    )
                                    last_instrument_errors = outcome.instrument_errors
                                    break

                        if token.mode != CancelMode.NONE and not aborted_flag:
                            aborted_flag = True
                            abort_mode = token.mode.value

            except BaseException as exc:
                primary_exc = exc
                logger.error("SweepEngine run %s aborted by exception: %s", store.run_dir.name, exc)

            # ALWAYS perform verified safe shutdown when outputs may have been energized,
            # WITHOUT gating on persistent latch disk reads first.
            reason = (
                "exception"
                if primary_exc is not None
                else ("abort" if aborted_flag else "normal_completion")
            )
            if self.backend.outputs_may_be_energized:
                try:
                    shutdown_report = self.backend.verified_safe_shutdown(reason)
                except Exception as sd_exc:
                    logger.critical("Safe shutdown raised unexpectedly: %s", sd_exc)
                    prev = getattr(self.backend.safety_latch, "_last_report", None)
                    prev_steps = prev.steps_executed if isinstance(prev, ShutdownReport) else ()
                    prev_lop = prev.lop_response if isinstance(prev, ShutdownReport) else None
                    prev_wz = prev.wz_response if isinstance(prev, ShutdownReport) else None
                    prev_err = prev.err_response if isinstance(prev, ShutdownReport) else None
                    prev_errors = prev.errors if isinstance(prev, ShutdownReport) else ()
                    prev_dcl = (
                        prev.abort_escalated_to_device_clear
                        if isinstance(prev, ShutdownReport)
                        else False
                    )
                    prev_lat = prev.abort_latency_s if isinstance(prev, ShutdownReport) else None
                    all_errs = tuple(
                        dict.fromkeys((*prev_errors, f"Safe shutdown failed: {sd_exc}"))
                    )
                    shutdown_report = ShutdownReport(
                        confirmed_safe=False,
                        reason=reason,
                        steps_executed=prev_steps,
                        lop_response=prev_lop,
                        wz_response=prev_wz,
                        err_response=prev_err,
                        errors=all_errs,
                        abort_escalated_to_device_clear=prev_dcl,
                        abort_latency_s=prev_lat,
                    )
                    if primary_exc is None:
                        primary_exc = sd_exc
            else:
                latch_snap: SafetyLatchSnapshot | None = None
                latch_read_exc: Exception | None = None
                try:
                    latch_snap = self.backend.safety_latch.snapshot()
                except Exception as exc:
                    latch_read_exc = exc

                if latch_read_exc is not None:
                    logger.critical(
                        "Failed reading safety latch state on open session (%s); "
                        "attempting physical safe shutdown",
                        latch_read_exc,
                    )
                    try:
                        sd_rep = self.backend.verified_safe_shutdown("latch_read_error")
                    except Exception as sd_exc:
                        shutdown_report = ShutdownReport(
                            confirmed_safe=False,
                            reason="latch_read_error",
                            errors=(
                                f"Failed reading safety latch: {latch_read_exc}",
                                f"Safe shutdown failed: {sd_exc}",
                            ),
                        )
                    else:
                        shutdown_report = (
                            sd_rep
                            if not sd_rep.confirmed_safe
                            else ShutdownReport(
                                confirmed_safe=False,
                                reason="latch_read_error",
                                steps_executed=sd_rep.steps_executed,
                                lop_response=sd_rep.lop_response,
                                wz_response=sd_rep.wz_response,
                                err_response=sd_rep.err_response,
                                errors=(f"Failed reading safety latch: {latch_read_exc}",),
                                abort_escalated_to_device_clear=(
                                    sd_rep.abort_escalated_to_device_clear
                                ),
                                abort_latency_s=sd_rep.abort_latency_s,
                            )
                        )
                    if primary_exc is None:
                        primary_exc = latch_read_exc
                else:
                    assert latch_snap is not None
                    if latch_snap.state == SafetyState.ENERGIZED:
                        try:
                            shutdown_report = self.backend.verified_safe_shutdown(reason)
                        except Exception as sd_exc:
                            shutdown_report = ShutdownReport(
                                confirmed_safe=False,
                                reason=reason,
                                errors=(f"Safe shutdown failed: {sd_exc}",),
                            )
                            if primary_exc is None:
                                primary_exc = sd_exc
                    elif latch_snap.state == SafetyState.UNKNOWN_OUTPUT_STATE or (
                        primary_exc is not None
                        and latch_snap.last_report is not None
                        and latch_snap.last_report is not prev_shutdown_report
                    ):
                        shutdown_report = latch_snap.last_report or ShutdownReport(
                            confirmed_safe=False,
                            reason="unknown_output_state",
                            errors=(
                                latch_snap.fault_reason
                                or "Safety latch entered UNKNOWN_OUTPUT_STATE during run",
                            ),
                        )
                    else:
                        shutdown_report = ShutdownReport(
                            confirmed_safe=True, reason="never_energized"
                        )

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
                if not shutdown_report.confirmed_safe:
                    detail = "; ".join(shutdown_report.errors) or shutdown_report.reason
                    attach_exception_note(
                        primary_exc,
                        f"Hardware safe shutdown was not confirmed during run cleanup: {detail}",
                    )
                raise primary_exc

            if aborted_flag:
                raise MeasurementAbortedError(
                    f"Measurement {store.run_dir.name} aborted ({abort_mode}); "
                    f"{completed_chunks} complete chunk(s) preserved in {store.run_dir}",
                    mode=abort_mode,
                    run_dir=store.run_dir,
                    completed_chunks=completed_chunks,
                    shutdown_report=shutdown_report,
                    sweep_interrupted=last_sweep_interrupted,
                    salvaged_points=last_salvaged_points,
                    expected_points=last_expected_points,
                    abort_readback_ok=last_abort_readback_ok,
                    abort_readback_error=last_abort_readback_error,
                    auto_aborted_by_instrument=last_auto_aborted_by_instrument,
                    instrument_errors=last_instrument_errors,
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
