"""Shared narrow backend interface for FLEX-compatible parametric analyzers (#12)."""

from __future__ import annotations

import contextvars
import logging
import math
import re
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Sequence

from pyvar3.exceptions import (
    CommunicationLostError,
    DeviceNotConnectedError,
    IncompleteVisaWriteError,
    InstrumentError,
    InstrumentTimeoutError,
    ProtocolError,
    ResourceBusyError,
    ShutdownError,
    TransportError,
)
from pyvar3.instruments import flex_commands as fc
from pyvar3.instruments.capabilities import (
    VOLTAGE_RANGE_FULLSCALE_V,
    ADCType,
    InstrumentFamily,
    MainframeInventory,
    SMUSlotCapability,
    SweepMode,
    compute_sweep_grid,
    expected_slots_for_mainframe,
    parse_unt_inventory,
    validate_manual_slots,
)
from pyvar3.instruments.flex_parser import (
    FMT_COMMA_TERMINATED,
    ExpectedSweepSchema,
    ParsedSweepResult,
    StepBoundary,
    expected_ascii_byte_count,
    parse_sweep_response,
)
from pyvar3.instruments.resource_id import is_concrete_visa_resource, resolve_visa_identity
from pyvar3.instruments.safety import (
    CancellationToken,
    SafetyLatch,
    SafetyState,
    ShutdownReport,
    _defer_sigint_during_shutdown,
    _SigintDeferState,
    annotate_shutdown_report_latch_error,
    attach_exception_note,
)
from pyvar3.instruments.session import TimeoutPolicy, VisaSessionOwner
from pyvar3.sim.transport import VisaTransport

logger = logging.getLogger(__name__)
_MAX_EXPECTED_NUB = 500_000


def _parse_error_query_response(raw: str, *, mode: int = 0) -> tuple[int, ...]:
    """Parse a FLEX ``ERR?`` / ``ERR? 1`` reply strictly (fail closed on blank/malformed)."""
    if mode not in (0, 1):
        raise ValueError(f"ERR? mode must be 0 or 1, got {mode}")
    text = raw.strip()
    if not text:
        raise ProtocolError(f"Empty ERR? response: {raw!r}")
    parts = text.split(",")
    codes: list[int] = []
    for part in parts:
        tok = part.strip()
        if not tok or not re.fullmatch(r"\d+", tok):
            raise ProtocolError(f"Malformed ERR? response: {raw!r}")
        codes.append(int(tok))
    expected_len = 4 if mode == 0 else 1
    if len(codes) != expected_len:
        raise ProtocolError(
            f"Unexpected ERR? (mode={mode}) field count ({len(codes)}, expected {expected_len}) "
            f"in response: {raw!r}"
        )
    return tuple(codes)


def _check_idn_e5270_model_error(raw_idn: str) -> tuple[str | None, str | None]:
    idn_parts = [p.strip() for p in raw_idn.split(",")]
    if len(idn_parts) == 4 and idn_parts[0] and idn_parts[1]:
        model_candidate = idn_parts[1]
        if "E5270" in model_candidate.upper() or "E526" in model_candidate.upper():
            return model_candidate, None
        return None, f"Shutdown *IDN? {raw_idn!r} does not identify as E5270/E5260 family"
    return None, f"Malformed shutdown *IDN? response: {raw_idn!r}"


def _check_lop_off_error(lop_resp: str, expected_lop_slots: int) -> str | None:
    if not lop_resp.startswith("LOP"):
        return f"Unexpected LOP? response {lop_resp!r}"
    body = lop_resp[3:].strip()
    slot_codes = [s.strip() for s in body.split(",")] if body else []
    if len(slot_codes) != expected_lop_slots:
        return (
            f"Incomplete LOP? response {lop_resp!r}: expected "
            f"{expected_lop_slots} slot statuses, got {len(slot_codes)}"
        )
    if any(not re.fullmatch(r"\d{2}", code) for code in slot_codes):
        return f"Malformed LOP? status code in {lop_resp!r}"
    nonzero = [
        f"slot{idx + 1}={code}" for idx, code in enumerate(slot_codes) if code != "00"
    ]
    if nonzero:
        return f"LOP? reports active/faulted modules: {', '.join(nonzero)}"
    return None


def _is_clean_documented_auto_abort(
    parsed: ParsedSweepResult,
    parse_schema: ExpectedSweepSchema,
    auto_aborted: bool,
    *,
    auto_abort_capable: bool,
) -> bool:
    """Return True iff incomplete sweep reflects clean WM 2 / PCOMP auto-abort (error 227)."""
    if not auto_aborted or not auto_abort_capable:
        return False
    if parsed.incomplete_reason not in (
        "auto_aborted_sentinel",
        "point_count_mismatch",
        "instrument_error_227",
    ):
        return False
    n_pts = len(parsed.points)
    exp_pts = parse_schema.expected_points
    if n_pts <= 0 or n_pts > exp_pts:
        return False
    if any((not pt.is_complete) or (not pt.source_matches_expected) for pt in parsed.points):
        return False
    if (
        parse_schema.fmt_mode == 1
        and n_pts == exp_pts
        and parsed.points[-1].step_boundary != StepBoundary.FINAL
    ):
        return False
    allowed_anomalies = {
        "Sentinel overflow/auto-abort reading (199.999E+99) encountered",
        "Instrument reported error 227 (auto-abort)",
    }
    if n_pts < exp_pts:
        allowed_anomalies.add(f"Expected {exp_pts} sweep points, parsed {n_pts}")
    return all(anom in allowed_anomalies for anom in parsed.anomalies)


@dataclass(frozen=True)
class BiasCommandSpec:
    """Compiled constant DC voltage bias setting for one slot."""

    slot: int
    voltage_v: float
    source_range_code: int
    current_compliance_a: float
    comp_polarity: int = 0
    i_comp_range: int | None = None


@dataclass(frozen=True)
class ChannelSetupSpec:
    """Compiled per-slot ADC, filter, operation mode, and ranging setup."""

    slot: int
    adc_type: ADCType
    cmm_mode: int  # 1 = current meas, 2 = voltage meas, 0 = compliance side
    current_range_code: int
    voltage_range_code: int
    filter_enabled: bool = False
    initial_icomp_a: float | None = None
    zero_bias_v_range: int = 0


@dataclass(frozen=True)
class SweepExecutionConfig:
    """Hardware setup payload passed from PlanCompiler to SMUInstrumentBackend."""

    fmt: int
    fmt_mode: int
    channel_setups: tuple[ChannelSetupSpec, ...]
    mm_mode: int
    mm_channels: tuple[int, ...]
    hsadc_mode: int
    hsadc_n: int
    hradc_mode: int
    hradc_n: int
    auto_zero: bool
    wait_source_coeff: float
    wait_source_offset_s: float
    wait_meas_coeff: float
    wait_meas_offset_s: float
    hold_s: float
    delay_s: float
    step_delay_s: float
    auto_abort: int
    post_sweep_state: int
    timestamps_enabled: bool
    inner_slot: int
    inner_mode: SweepMode
    inner_v_range: int
    inner_start_v: float
    inner_stop_v: float
    inner_steps: int
    inner_icomp_a: float
    inner_pcomp_w: float | None
    expected_schema: ExpectedSweepSchema
    family: InstrumentFamily = InstrumentFamily.E5270B

    @property
    def enabled_slots(self) -> tuple[int, ...]:
        return tuple(sorted(spec.slot for spec in self.channel_setups))


@dataclass(frozen=True)
class SweepExecutionOutcome:
    """Result of executing one hardware inner sweep (`XE`)."""

    parsed: ParsedSweepResult
    aborted_by_user: bool = False
    sweep_interrupted: bool = False
    salvaged_points: int = 0
    expected_points: int = 0
    abort_readback_ok: bool = True
    abort_readback_error: str | None = None
    auto_aborted_by_instrument: bool = False
    abort_latency_s: float | None = None
    abort_escalated_to_device_clear: bool = False
    instrument_errors: tuple[int, ...] = field(default_factory=tuple)
    acquisition_s: float = 0.0
    readback_parse_s: float = 0.0
    acquisition_start_monotonic_s: float | None = None
    acquisition_end_monotonic_s: float | None = None
    acquisition_start_perf_ns: int | None = None
    acquisition_end_perf_ns: int | None = None


@dataclass(frozen=True)
class _ArmedSourceSpec:
    """Accepted sweep source configuration captured on successful configure_sweep()."""

    slot: int
    zero_rng: int
    v_range: int
    start_v: float
    stop_v: float
    peak_v: float
    icomp_a: float
    pcomp_w: float | None
    auto_abort: int
    mode: SweepMode
    steps: int
    expected_grid: tuple[float, ...]


@dataclass(frozen=True)
class _AbortReadbackResult:
    """Result of reading back the instrument output buffer after abort."""

    raw_text: str
    expected_nub: int | None
    readback_ok: bool
    buffer_empty_confirmed: bool
    readback_error: str | None = None
    raw_bytes: bytes | None = None
    fatal_reason: str | None = None
    instrument_errors: tuple[int, ...] = ()


class SMUInstrumentBackend(ABC):
    """Narrow shared backend interface for E5270B and B1500 analyzers."""

    def __init__(
        self,
        resource: str,
        *,
        family: InstrumentFamily,
        default_fmt: int,
        timeouts: TimeoutPolicy | None = None,
        safety_latch: SafetyLatch | None = None,
        transport_factory=None,
        resource_manager=None,
    ) -> None:
        self.resource = resource
        self.family = family
        self.default_fmt = default_fmt
        self.timeouts = timeouts or TimeoutPolicy()
        self.safety_latch = safety_latch or SafetyLatch(resource=resource)
        self.session = VisaSessionOwner(
            resource,
            timeouts=self.timeouts,
            transport_factory=transport_factory,
            resource_manager=resource_manager,
        )
        if resource_manager is not None or (
            transport_factory is None and not is_concrete_visa_resource(resource)
        ):
            canon, aliases = resolve_visa_identity(
                resource,
                resource_manager=resource_manager,
                allow_open_rm=(resource_manager is None and transport_factory is None),
            )
            self.safety_latch.bind_canonical_resource(canon, aliases=aliases)
        self._last_abort_escalated: bool = False
        self._last_abort_latency_s: float | None = None
        self._last_abort_command_ack: bool = False
        self._last_abort_dcl_succeeded: bool = False
        self._last_abort_session_generation: int | None = None
        self._last_abort_energization_generation: int | None = None
        self._abort_escalated_session_generation: int | None = None
        self._last_abort_fatal_stb: int | None = None
        self._last_abort_fatal_stb_errors: tuple[str, ...] = ()
        self._op_abort_failures: list[str] = []
        self._op_abort_ever_escalated: bool = False
        self._op_transition_errors: list[str] = []
        self._op_saw_pre_zero_failed: bool = False
        self._op_failed_shutdown_attempts: list[dict[str, Any]] = []
        self._abort_faults_consumed_gen: tuple[int, int] | None = None
        self._cl_attempted_gen: tuple[int, int] | None = None
        self._acquisition_active: bool = False
        self._unresolved_operation: bool = False
        self._outputs_may_be_energized: bool = False
        self._session_had_stimulus_or_mutation: bool = False
        self._session_unconfirmed_shutdown: ShutdownReport | None = None
        self._session_unconfirmed_latch_persisted: bool = False
        self._inventory: MainframeInventory | None = None
        self._inventory_session_generation: int | None = None
        self._pending_in_flight_hooks: list[
            tuple[
                threading.Thread,
                threading.Event,
                threading.Event,
                list[Exception],
                list[BaseException],
            ]
        ] = []
        self._deferred_shutdown_logs: list[tuple[int, str, tuple[Any, ...]]] = []
        self._last_shutdown_interrupted: BaseException | None = None
        self._last_shutdown_sigint_state: _SigintDeferState | None = None
        self._deferred_shutdown_depth: int = 0
        self._active_run_lock = threading.Lock()
        self._active_run: bool = False
        self._active_run_owner_tid: int | None = None
        self._in_before_close_hook: bool = False
        self._armed_session_generation: int | None = None
        self._armed_source_spec: _ArmedSourceSpec | None = None
        self._initialized_session_generation: int | None = None
        self._energization_generation: int = 0
        self._no_reset_unexpected_output: bool = False
        self._external_io_seen: bool = False
        self._bound_latch_identity: tuple[int, str, frozenset[str], int] | None = None
        self._channel_programmed_state: dict[int, tuple[int, float, float]] = {}
        self._channel_programmed_full_state: dict[
            int, tuple[int, float, float, int, int | None]
        ] = {}
        self._last_dv_elided_count: int = 0
        self._channel_attempted_nonzero: dict[int, tuple[int, float, float]] = {}
        self._channel_attempted_min_icomp: dict[int, tuple[int, float]] = {}
        self._in_verified_safe_shutdown: bool = False
        self.session._on_before_close = self._handle_session_before_close
        self.session._on_check_owner = self._assert_run_lease_owner
        self.session._on_external_io = self._handle_external_io
        self.session._on_after_open = self._handle_session_after_open

    @property
    def session_generation(self) -> int:
        return self.session.session_generation

    @property
    def energization_generation(self) -> int:
        return self._energization_generation

    def _assert_run_lease_owner(self, op_name: str) -> None:
        with self._active_run_lock:
            if self._active_run and self._active_run_owner_tid != threading.get_ident():
                raise ResourceBusyError(
                    f"Instrumentation backend for {self.resource!r} holds an active run lease; "
                    f"{op_name}() is forbidden from another thread"
                )

    @contextmanager
    def _acquire_run_lease(self) -> Iterator[None]:
        with self._active_run_lock:
            if self._active_run:
                raise ResourceBusyError(
                    f"Instrumentation backend for {self.resource!r} already has an active run"
                )
            self._active_run = True
            self._active_run_owner_tid = threading.get_ident()
        try:
            yield
        finally:
            with self._active_run_lock:
                self._active_run = False
                self._active_run_owner_tid = None

    @contextmanager
    def _deferred_shutdown_scope(self) -> Iterator[None]:
        self._deferred_shutdown_depth += 1
        try:
            yield
        finally:
            self._deferred_shutdown_depth -= 1

    @property
    def last_shutdown_interrupted(self) -> BaseException | None:
        """Return any KeyboardInterrupt/SIGINT captured during the latest shutdown."""
        return self._last_shutdown_interrupted

    def _consume_last_shutdown_interrupt(
        self,
    ) -> tuple[BaseException | None, _SigintDeferState | None]:
        """Return and clear the latest shutdown's captured interrupt state."""
        inter = self._last_shutdown_interrupted
        sig_state = self._last_shutdown_sigint_state
        self._last_shutdown_interrupted = None
        self._last_shutdown_sigint_state = None
        return inter, sig_state

    def drain_deferred_logs(self) -> list[tuple[int, str, tuple[Any, ...]]]:
        """Return and clear buffered shutdown/abort log entries."""
        logs = list(self._deferred_shutdown_logs)
        self._deferred_shutdown_logs.clear()
        return logs

    def _flush_deferred_logs(self) -> None:
        for level, msg, args in self.drain_deferred_logs():
            try:
                logger.log(level, msg, *args)
            except Exception:
                pass

    def consume_pending_in_flight_hooks(
        self,
    ) -> list[
        tuple[
            threading.Thread,
            threading.Event,
            threading.Event,
            list[Exception],
            list[BaseException],
        ]
    ]:
        """Return and clear pending background ``on_xe_in_flight`` hook handles."""
        hooks = list(self._pending_in_flight_hooks)
        self._pending_in_flight_hooks.clear()
        return hooks

    @property
    def outputs_may_be_energized(self) -> bool:
        return self._outputs_may_be_energized

    @property
    def session_had_stimulus_or_mutation(self) -> bool:
        return self._session_had_stimulus_or_mutation

    @property
    def session_unconfirmed_shutdown(self) -> ShutdownReport | None:
        return self._session_unconfirmed_shutdown

    @property
    def transport(self) -> VisaTransport:
        return self.session.transport

    @property
    def _io(self) -> VisaTransport:
        return self.session._raw_transport()

    def _sync_session_latch_identity(self, *, force: bool = False) -> None:
        if not self.session.is_open and self.session.session_generation <= 0:
            return
        target = (
            id(self.safety_latch),
            self.session.normalized_resource,
            self.session.aliases,
            self.session.session_generation,
        )
        if (
            force
            or self._bound_latch_identity != target
            or self.safety_latch.normalized_resource != self.session.normalized_resource
        ):
            self.safety_latch.bind_canonical_resource(
                self.session.normalized_resource,
                aliases=self.session.aliases,
            )
            self._bound_latch_identity = target

    def _current_session_inventory(self) -> MainframeInventory | None:
        if (
            self.session.is_open
            and self._inventory is not None
            and self._inventory_session_generation == self.session.session_generation
        ):
            return self._inventory
        return None

    def _reset_operation_shutdown_history(self) -> None:
        self._op_abort_failures.clear()
        self._op_abort_ever_escalated = False
        self._op_transition_errors.clear()
        self._op_saw_pre_zero_failed = False
        self._op_failed_shutdown_attempts.clear()

    @staticmethod
    def _failed_attempt_from_report(report: ShutdownReport) -> dict[str, Any]:
        return {
            "reason": report.reason,
            "confirmed_safe": False,
            "steps_executed": list(report.steps_executed),
            "lop_response": report.lop_response,
            "wz_response": report.wz_response,
            "err_response": report.err_response,
            "errors": list(report.errors),
            "abort_escalated_to_device_clear": report.abort_escalated_to_device_clear,
            "abort_latency_s": report.abort_latency_s,
            "disconnect_verified": report.disconnect_verified,
            "transition_errors": list(report.transition_errors),
            "latch_error": report.latch_error,
            "timestamp_utc": report.timestamp_utc,
        }

    def _handle_session_after_open(self) -> None:
        self._initialized_session_generation = None
        self._armed_session_generation = None
        self._armed_source_spec = None
        self._inventory = None
        self._inventory_session_generation = None
        self._acquisition_active = False
        self._unresolved_operation = False
        self._channel_programmed_state.clear()
        self._channel_programmed_full_state.clear()
        self._channel_attempted_nonzero.clear()
        self._channel_attempted_min_icomp.clear()
        self._no_reset_unexpected_output = False
        self._external_io_seen = False
        self._session_had_stimulus_or_mutation = False
        self._session_unconfirmed_shutdown = None
        self._session_unconfirmed_latch_persisted = False
        self._cl_attempted_gen = None
        self._reset_abort_tracking()
        self._reset_operation_shutdown_history()
        self._last_shutdown_interrupted = None
        self._last_shutdown_sigint_state = None
        self._sync_session_latch_identity(force=True)

    def _assert_no_unresolved_operation(self, op_name: str) -> None:
        if self._acquisition_active or self._unresolved_operation:
            raise InstrumentError(
                f"Cannot {op_name}(): prior sweep acquisition or XE delivery is unresolved; "
                "abort or run verified_safe_shutdown() before issuing new commands"
            )

    def _record_attempted_min_icomp(self, slot: int, v_range: int, icomp_a: float) -> None:
        ic = float(icomp_a)
        if not math.isfinite(ic) or ic <= 0.0:
            return
        prev = self._channel_attempted_min_icomp.get(slot)
        if prev is None or ic < prev[1]:
            self._channel_attempted_min_icomp[slot] = (int(v_range), ic)
        self._channel_programmed_full_state.pop(slot, None)

    @staticmethod
    def _select_pre_zero_range_and_icomp(
        slot: int,
        inv: MainframeInventory | None,
        acc: tuple[int, float, float] | None,
        att: tuple[int, float, float] | None,
        att_min: tuple[int, float] | None,
    ) -> tuple[int, float]:
        ic_cands = [
            float(val)
            for val in (
                acc[2] if acc is not None else None,
                att[2] if att is not None else None,
                att_min[1] if att_min is not None else None,
            )
            if val is not None and math.isfinite(float(val)) and float(val) > 0.0
        ]
        use_ic = min(ic_cands) if ic_cands else 0.001

        pref: list[int] = []
        if acc is not None:
            pref.append(acc[0])
        if att_min is not None:
            pref.append(att_min[0])
        if att is not None:
            pref.append(att[0])
        pref.append(0)

        if inv is not None and slot in inv.slots:
            cap = inv.slots[slot]
            allowed = cap.valid_v_source_ranges

            def _is_valid_zero_range(r: int) -> bool:
                if r not in allowed:
                    return False
                if r == 0:
                    return cap.max_icomp_for_voltage(0.0) >= use_ic - 1e-15
                if r < 0 or r not in VOLTAGE_RANGE_FULLSCALE_V:
                    return False
                fs = VOLTAGE_RANGE_FULLSCALE_V[r]
                return (
                    fs <= cap.max_voltage_v + 1e-12
                    and cap.max_icomp_for_voltage(0.0, output_range_v=fs) >= use_ic - 1e-15
                )

            for cand in pref:
                if _is_valid_zero_range(cand):
                    return cand, use_ic
            for cand in sorted(
                (r for r in allowed if r > 0 and r in VOLTAGE_RANGE_FULLSCALE_V),
                key=lambda r: VOLTAGE_RANGE_FULLSCALE_V[r],
            ):
                if _is_valid_zero_range(cand):
                    return cand, use_ic
            return (0 if 0 in allowed else (acc[0] if acc is not None else 0)), use_ic

        for cand in pref:
            if cand == 0 or (cand > 0 and cand in VOLTAGE_RANGE_FULLSCALE_V):
                return cand, use_ic
        return 0, use_ic

    def _handle_external_io(self, op_name: str, is_mutating: bool) -> None:
        self._assert_run_lease_owner(f"transport.{op_name}")
        if op_name != "close":
            self._assert_no_unresolved_operation(f"transport.{op_name}")
        self._sync_session_latch_identity()
        if is_mutating and op_name != "close":
            self.safety_latch.mark_energized()
        self._external_io_seen = True
        if is_mutating:
            self._energization_generation += 1
            self._initialized_session_generation = None
            self._armed_session_generation = None
            self._armed_source_spec = None
            self._channel_programmed_full_state.clear()
            if op_name != "close":
                self._outputs_may_be_energized = True
                self._session_had_stimulus_or_mutation = True

    def _reset_abort_tracking(self) -> None:
        self._last_abort_escalated = False
        self._last_abort_latency_s = None
        self._last_abort_command_ack = False
        self._last_abort_dcl_succeeded = False
        self._last_abort_session_generation = None
        self._last_abort_energization_generation = None
        self._abort_escalated_session_generation = None
        self._last_abort_fatal_stb = None
        self._last_abort_fatal_stb_errors = ()
        self._abort_faults_consumed_gen = None

    def _internal_device_clear(self) -> None:
        self._initialized_session_generation = None
        self._armed_session_generation = None
        self._armed_source_spec = None
        self._channel_programmed_full_state.clear()
        self._io.clear()

    def connect(self, *, sim_asu_slots: frozenset[int] | None = None) -> None:
        self._assert_run_lease_owner("connect")
        self.session.open(sim_asu_slots=sim_asu_slots)

    def _handle_session_before_close(self, expected_generation: int | None) -> list[str]:
        del expected_generation
        self._assert_run_lease_owner("close")
        if self._in_before_close_hook:
            return []
        self._in_before_close_hook = True
        try:
            was_open = self.session.is_open
            latch_was_energized = self.safety_latch.has_in_memory_energized_state()
            unconfirmed_rep = self._session_unconfirmed_shutdown
            outputs_still_uncertain = (
                self._outputs_may_be_energized or self._acquisition_active
            )
            needs_unknown = (
                outputs_still_uncertain
                or unconfirmed_rep is not None
                or latch_was_energized
            )
            self._initialized_session_generation = None
            self._armed_session_generation = None
            self._armed_source_spec = None
            self._inventory = None
            self._inventory_session_generation = None
            self._acquisition_active = False
            self._unresolved_operation = False
            self._channel_programmed_state.clear()
            self._channel_programmed_full_state.clear()
            self._channel_attempted_nonzero.clear()
            self._channel_attempted_min_icomp.clear()
            self._bound_latch_identity = None
            self._cl_attempted_gen = None
            self._session_had_stimulus_or_mutation = False
            self._session_unconfirmed_latch_persisted = False
            self._reset_abort_tracking()
            self._reset_operation_shutdown_history()
            if (
                was_open
                or needs_unknown
                or self._no_reset_unexpected_output
                or self._external_io_seen
            ):
                self._energization_generation += 1
            latch_errors: list[str] = []
            if needs_unknown:
                if not outputs_still_uncertain and unconfirmed_rep is not None:
                    err_summary = (
                        "; ".join(unconfirmed_rep.errors)
                        or unconfirmed_rep.latch_error
                        or unconfirmed_rep.reason
                    )
                    if self.is_disconnect_verified_report(unconfirmed_rep):
                        close_reason = (
                            "Electrical disconnect verified, but shutdown/latch remains "
                            f"unconfirmed: {err_summary}"
                        )
                    else:
                        close_reason = err_summary
                    close_report: ShutdownReport | None = unconfirmed_rep
                else:
                    close_reason = (
                        "Instrument session closed while outputs may be energized "
                        "without verified safe shutdown"
                    )
                    close_report = None
                try:
                    self.safety_latch.invalidate_owner_session(
                        mark_unknown_reason=close_reason,
                        report=close_report,
                    )
                except Exception as exc:
                    latch_errors.append(f"safety latch close error: {exc}")
                self._outputs_may_be_energized = False
                self._acquisition_active = False
            elif was_open:
                try:
                    self.safety_latch.invalidate_owner_session(mark_unknown_reason=None)
                except Exception as exc:
                    latch_errors.append(f"safety latch close error: {exc}")
            return latch_errors
        finally:
            self._in_before_close_hook = False

    def _close_if_generation(self, expected_generation: int) -> list[str]:
        self._assert_run_lease_owner("close")
        with self.session._op_lock:
            if self.session.session_generation != expected_generation:
                return []
            return self.close()

    def close(self, *, expected_generation: int | None = None) -> list[str]:
        self._assert_run_lease_owner("close")
        return self.session.close(expected_generation=expected_generation)

    def _resolve_latch_failure_report(
        self,
        report: ShutdownReport,
        latch_exc: BaseException,
    ) -> ShutdownReport:
        """Align session, SafetyLatch, and raised exception on one corrected ShutdownReport."""
        exc_rep = getattr(latch_exc, "shutdown_report", None)
        if (
            isinstance(exc_rep, ShutdownReport)
            and not exc_rep.confirmed_safe
            and exc_rep.timestamp_utc == report.timestamp_utc
        ):
            failed_rep = exc_rep
        else:
            failed_rep = annotate_shutdown_report_latch_error(report, latch_exc)
        if (
            getattr(self.safety_latch, "_last_report", None) is not failed_rep
            or self.safety_latch.in_memory_state != SafetyState.UNKNOWN_OUTPUT_STATE
        ):
            self.safety_latch.record_unpersisted_shutdown_failure(
                failed_rep,
                reason=failed_rep.latch_error or str(latch_exc),
            )
        try:
            setattr(latch_exc, "shutdown_report", failed_rep)
        except Exception:
            pass
        if failed_rep.disconnect_verified is True:
            note = (
                "Electrical disconnect was verified (IN/CL/CM 0/LOP?/WZ?/ERR? succeeded), "
                "but safety latch storage/cleanup failed; UNKNOWN_OUTPUT_STATE remains latched."
            )
            existing_notes = getattr(latch_exc, "__notes__", ()) or ()
            if not any("Electrical disconnect was verified" in str(n) for n in existing_notes):
                attach_exception_note(latch_exc, note)
        return failed_rep

    def _latch_unknown_on_short_write(
        self,
        exc: IncompleteVisaWriteError,
        context: str,
    ) -> None:
        self._energization_generation += 1
        self._initialized_session_generation = None
        self._armed_session_generation = None
        self._armed_source_spec = None
        self._no_reset_unexpected_output = True
        msg = f"Confirmed short VISA write during {context}: {exc}"
        report = ShutdownReport(
            confirmed_safe=False,
            reason="short_write_unknown_state",
            errors=(msg,),
            disconnect_verified=False,
        )
        self._session_unconfirmed_shutdown = report
        self._session_unconfirmed_latch_persisted = False
        try:
            self.safety_latch.invalidate_owner_session(mark_unknown_reason=msg, report=report)
        except Exception as latch_exc:
            failed_rep = annotate_shutdown_report_latch_error(report, latch_exc)
            self._session_unconfirmed_shutdown = failed_rep
            self.safety_latch.record_unpersisted_shutdown_failure(
                failed_rep, reason=failed_rep.latch_error or str(latch_exc)
            )
            attach_exception_note(
                exc,
                f"Safety latch persistence also failed during {context}: {latch_exc}",
            )

    def _record_unverified_no_reset_off(
        self,
        reason_msg: str,
        *,
        steps: Sequence[str] = (),
        lop_resp: str | None = None,
        wz_resp: str | None = None,
        err_resp: str | None = None,
        sd_reason: str = "no_reset_off_verification_failed",
        cause_exc: BaseException | None = None,
    ) -> ShutdownReport:
        self._initialized_session_generation = None
        self._armed_session_generation = None
        self._armed_source_spec = None
        self._no_reset_unexpected_output = True
        self._energization_generation += 1
        report = ShutdownReport(
            confirmed_safe=False,
            reason=sd_reason,
            steps_executed=tuple(steps),
            lop_response=lop_resp,
            wz_response=wz_resp,
            err_response=err_resp,
            errors=(reason_msg,),
            disconnect_verified=False,
        )
        self._session_unconfirmed_shutdown = report
        self._session_unconfirmed_latch_persisted = False
        try:
            self.safety_latch.record_shutdown(
                report, defer_log=self._deferred_shutdown_logs
            )
        except Exception as latch_exc:
            report = self._resolve_latch_failure_report(report, latch_exc)
            self._session_unconfirmed_shutdown = report
            self._session_unconfirmed_latch_persisted = False
            if cause_exc is not None:
                attach_exception_note(
                    cause_exc,
                    f"Safety latch persistence also failed during {sd_reason}: {latch_exc}",
                )
        else:
            self._session_unconfirmed_latch_persisted = True
        return report

    @abstractmethod
    def discover_inventory(
        self,
        *,
        asu_slots: frozenset[int] = frozenset(),
        manual_slots: dict[int, SMUSlotCapability] | None = None,
    ) -> MainframeInventory:
        """Strictly read-only identification and module discovery (zero CN/DV/WV/XE)."""

    def probe_readonly_status(self) -> dict[str, Any]:
        """Query read-only output/error/STB status without mutating or energizing outputs."""
        self._assert_run_lease_owner("probe_readonly_status")
        self._assert_no_unresolved_operation("probe_readonly_status")
        self._sync_session_latch_identity()
        lop = self._io.query(fc.cmd_query_lop()).strip()
        wz = self._io.query(fc.cmd_query_wz()).strip()
        err = self._io.query(fc.cmd_query_error(0)).strip()
        stb_ok = False
        stb_value: int | None = None
        stb_error: str | None = None
        try:
            stb_value = self._io.read_stb()
            stb_ok = True
        except Exception as exc:
            stb_error = str(exc)
        return {
            "lop": lop,
            "wz": wz,
            "err": err,
            "serial_poll_supported": stb_ok,
            "serial_poll_value": stb_value,
            "serial_poll_error": stb_error,
        }

    def _resolve_slots_via_unt(
        self,
        *,
        asu_slots: frozenset[int] = frozenset(),
        manual_slots: dict[int, SMUSlotCapability] | None = None,
        expected_slots: int | None = None,
    ) -> tuple[str, dict[int, SMUSlotCapability], bool]:
        """Query live `UNT? 1`; preserve per-slot live evidence and reject conflicts."""
        raw_unt = ""
        unt_unavailable_exc: Exception | None = None
        try:
            raw_unt = self._io.query(fc.cmd_unt(1)).strip()
            if not raw_unt:
                raise ProtocolError(f"Empty {self.family.value} UNT? 1 response")
        except IncompleteVisaWriteError as short_exc:
            self._latch_unknown_on_short_write(short_exc, "UNT? 1 discovery")
            raise
        except (CommunicationLostError, ResourceBusyError, DeviceNotConnectedError):
            raise
        except Exception as exc:
            unt_unavailable_exc = exc

        if unt_unavailable_exc is not None:
            if manual_slots is not None:
                logger.warning(
                    "Live UNT? 1 discovery failed for %s (%s); using manual_slots fallback",
                    self.family.value,
                    unt_unavailable_exc,
                )
                resolved_manual = validate_manual_slots(
                    manual_slots,
                    family=self.family,
                    expected_slots=expected_slots,
                    asu_slots=asu_slots,
                )
                return raw_unt, resolved_manual, False
            raise unt_unavailable_exc

        # Fail closed on subsequent ERR? errors without discarding valid live UNT? 1 evidence.
        try:
            codes = self._query_errors()
        except IncompleteVisaWriteError as short_exc:
            self._latch_unknown_on_short_write(short_exc, "UNT? 1 ERR? discovery check")
            raise
        if codes:
            raise InstrumentError(
                f"{self.family.value} reported errors during inventory query: {codes}",
                error_codes=tuple(codes),
            )

        # Live UNT? 1 returned a response: NEVER fall back to stale manual_slots once
        # live per-slot hardware evidence is available.
        parsed = parse_unt_inventory(
            raw_unt,
            mode=1,
            asu_slots=frozenset(),
            expected_slots=expected_slots,
            family=self.family,
        )
        if manual_slots is not None:
            conflict = False
            live_desc: dict[int, str] = {}
            all_slots = sorted(
                set(parsed.supported_slots) | set(manual_slots)
            )
            for slot_num in all_slots:
                manual_cap = manual_slots.get(slot_num)
                if slot_num in parsed.supported_slots:
                    live_mod = parsed.supported_slots[slot_num].module_type.value
                    live_desc[slot_num] = live_mod
                    if manual_cap is None or manual_cap.module_type.value != live_mod:
                        conflict = True
                elif slot_num in parsed.unsupported_slots:
                    live_desc[slot_num] = parsed.unsupported_slots[slot_num]
                    conflict = True
                else:
                    live_desc[slot_num] = "empty"
                    conflict = True
            if conflict:
                manual_map = {s: c.module_type.value for s, c in sorted(manual_slots.items())}
                raise ProtocolError(
                    f"Live UNT? 1 slot discovery {live_desc} conflicts with "
                    f"manual_slots fallback {manual_map}"
                )

        if not parsed.supported_slots:
            raise ProtocolError(
                f"No SMU modules detected in {self.family.value} UNT? 1 response: {raw_unt!r}"
            )

        if parsed.unsupported_slots:
            logger.warning(
                "Ignoring unsupported/non-SMU module(s) in %s UNT? 1 response: %s",
                self.family.value,
                dict(sorted(parsed.unsupported_slots.items())),
            )

        if asu_slots:
            parsed = parse_unt_inventory(
                raw_unt,
                mode=1,
                asu_slots=asu_slots,
                expected_slots=expected_slots,
                family=self.family,
            )
        return raw_unt, parsed.supported_slots, True

    def _query_errors(self) -> list[int]:
        raw = self._io.query(fc.cmd_query_error(0))
        codes = _parse_error_query_response(raw, mode=0)
        return [c for c in codes if c != 0]

    def _raise_if_errors(self, *, ignore_codes: frozenset[int] = frozenset()) -> list[int]:
        codes = self._query_errors()
        fatal = [c for c in codes if c not in ignore_codes]
        if fatal:
            msgs = []
            for c in fatal:
                try:
                    msgs.append(self._io.query(fc.cmd_query_error_message(c)).strip())
                except Exception as exc:
                    msgs.append(f"<EMG? failed: {exc}>")
            raise InstrumentError(
                f"{self.family.value} error codes {fatal}: {'; '.join(msgs)}",
                error_codes=tuple(fatal),
                messages=tuple(msgs),
            )
        return codes

    def _verify_outputs_off_readonly(self) -> None:
        inv = self._current_session_inventory()
        check_lop = True if inv is None else inv.supports_lop_query
        check_wz = True if inv is None else inv.supports_wz_query
        steps: list[str] = []
        lop_resp: str | None = None
        wz_resp: str | None = None
        err_resp: str | None = None
        if not check_lop and not check_wz:
            msg = (
                f"Cannot verify OFF state for {self.family.value} without *RST when "
                "inventory disables both LOP? and WZ?"
            )
            self._record_unverified_no_reset_off(msg, steps=steps)
            raise InstrumentError(msg)
        detected_model = inv.model if inv is not None else None
        if detected_model is None and self.family == InstrumentFamily.E5270B and check_lop:
            try:
                raw_idn = self._io.query(fc.cmd_idn()).strip()
            except BaseException as exc:
                self._record_unverified_no_reset_off(
                    f"No-reset *IDN? check failed: {exc}",
                    steps=steps,
                    cause_exc=exc,
                )
                raise
            steps.append("*IDN?")
            detected_model, idn_err = _check_idn_e5270_model_error(raw_idn)
            if idn_err is not None:
                self._record_unverified_no_reset_off(idn_err, steps=steps)
                raise ProtocolError(idn_err)
        expected_lop_slots = expected_slots_for_mainframe(self.family, detected_model or "")
        if check_lop:
            try:
                lop_resp = self._io.query(fc.cmd_query_lop()).strip()
            except BaseException as exc:
                self._record_unverified_no_reset_off(
                    f"No-reset LOP? query failed: {exc}",
                    steps=steps,
                    cause_exc=exc,
                )
                raise
            steps.append("LOP?")
            lop_err = _check_lop_off_error(lop_resp, expected_lop_slots)
            if lop_err is not None:
                msg = f"Cannot initialize session without *RST: {lop_err}"
                self._record_unverified_no_reset_off(msg, steps=steps, lop_resp=lop_resp)
                raise InstrumentError(msg)
        if check_wz:
            try:
                wz_resp = self._io.query(fc.cmd_query_wz(2.0)).strip()
            except BaseException as exc:
                self._record_unverified_no_reset_off(
                    f"No-reset WZ? query failed: {exc}",
                    steps=steps,
                    lop_resp=lop_resp,
                    cause_exc=exc,
                )
                raise
            steps.append("WZ?")
            if wz_resp != "0":
                msg = f"Cannot initialize session without *RST: WZ? reported {wz_resp!r}"
                self._record_unverified_no_reset_off(
                    msg, steps=steps, lop_resp=lop_resp, wz_resp=wz_resp
                )
                raise InstrumentError(msg)
        try:
            err_resp = self._io.query(fc.cmd_query_error(0)).strip()
            steps.append("ERR?")
            codes = [c for c in _parse_error_query_response(err_resp, mode=0) if c != 0]
            if codes:
                msgs = []
                for c in codes:
                    try:
                        msgs.append(self._io.query(fc.cmd_query_error_message(c)).strip())
                    except Exception as exc:
                        msgs.append(f"<EMG? failed: {exc}>")
                raise InstrumentError(
                    f"{self.family.value} error codes {codes}: {'; '.join(msgs)}",
                    error_codes=tuple(codes),
                    messages=tuple(msgs),
                )
        except BaseException as exc:
            self._record_unverified_no_reset_off(
                f"No-reset ERR? verification failed: {exc}",
                steps=steps,
                lop_resp=lop_resp,
                wz_resp=wz_resp,
                err_resp=err_resp,
                cause_exc=exc,
            )
            raise

    def initialize_session(
        self,
        *,
        fmt: int | None = None,
        fmt_mode: int = 1,
        reset_instrument: bool = True,
        disable_auto_cal: bool = True,
    ) -> None:
        """Establish a deterministic, clean session state before configuring channels."""
        self._assert_run_lease_owner("initialize_session")
        self._assert_no_unresolved_operation("initialize_session")
        self._sync_session_latch_identity()
        self.safety_latch.assert_can_energize()
        already_energized = (
            self._outputs_may_be_energized
            or self._session_unconfirmed_shutdown is not None
            or self._no_reset_unexpected_output
            or bool(self._channel_programmed_state)
            or bool(self._channel_attempted_nonzero)
            or bool(self._channel_attempted_min_icomp)
            or self.safety_latch.state == SafetyState.ENERGIZED
            or self.safety_latch.has_in_memory_energized_state()
        )
        if already_energized:
            raise InstrumentError(
                "Cannot initialize_session(): outputs may be energized or an ENERGIZED safety "
                "marker is active; run verified_safe_shutdown() to confirm OFF before "
                "reinitializing"
            )
        self._reset_operation_shutdown_history()
        self.session.set_deadline_s(self.timeouts.command_s)
        self._reset_abort_tracking()

        def _configure_init_state() -> None:
            self._io.write(fc.cmd_clear_buffer())
            if disable_auto_cal:
                self._io.write(fc.cmd_auto_calibration(False))
            use_fmt = self.default_fmt if fmt is None else fmt
            # FMT clears output buffer and must be sent standalone.
            self._io.write(fc.cmd_output_format(use_fmt, fmt_mode))
            self._raise_if_errors()

        if reset_instrument:
            self._initialized_session_generation = None
            self._armed_session_generation = None
            self._armed_source_spec = None
            created_provisional_marker = (
                self.safety_latch.state == SafetyState.SAFE
                and not self.safety_latch.has_in_memory_energized_state()
            )
            # *RST restores Table 2-5 CM 1 (auto-cal ON); latch before reset so any failure
            # runs verified_safe_shutdown() to verify CM 0 rather than leaving CM 1 behind.
            self.safety_latch.mark_energized()
            self._outputs_may_be_energized = True
            self._session_had_stimulus_or_mutation = True
            self._energization_generation += 1
            try:
                self._io.write(fc.cmd_reset())
                self._channel_programmed_state.clear()
                self._channel_programmed_full_state.clear()
                self._channel_attempted_nonzero.clear()
                self._channel_attempted_min_icomp.clear()
                _configure_init_state()
            except BaseException as init_exc:
                try:
                    sd_report = self.verified_safe_shutdown(
                        "initialize_session_after_reset_failed"
                    )
                except Exception as sd_exc:
                    logger.critical(
                        "Safe shutdown/latch persistence failed during initialize_session "
                        "cleanup: %s",
                        sd_exc,
                    )
                    attach_exception_note(
                        init_exc,
                        f"Safe shutdown/latch persistence failed during setup cleanup: {sd_exc}",
                    )
                    unconfirmed = self._session_unconfirmed_shutdown
                    if unconfirmed is not None:
                        if unconfirmed.errors:
                            attach_exception_note(
                                init_exc,
                                "Shutdown diagnostics during setup cleanup: "
                                + "; ".join(unconfirmed.errors),
                            )
                        try:
                            setattr(init_exc, "shutdown_report", unconfirmed)
                        except Exception:
                            pass
                    try:
                        setattr(init_exc, "shutdown_error", sd_exc)
                    except Exception:
                        pass
                else:
                    if not sd_report.confirmed_safe:
                        detail = "; ".join(sd_report.errors) or sd_report.reason
                        attach_exception_note(
                            init_exc,
                            "Hardware safe shutdown could not be verified during setup cleanup: "
                            f"{detail}",
                        )
                        try:
                            setattr(init_exc, "shutdown_report", sd_report)
                        except Exception:
                            pass
                raise
            if disable_auto_cal and created_provisional_marker:
                self.safety_latch.clear_provisional_marker()
                if self.safety_latch.state == SafetyState.SAFE:
                    self._outputs_may_be_energized = False
            self._initialized_session_generation = self.session.session_generation
            return

        # No-reset session: verify OFF (LOP?/WZ?), clear any stale ACH channel map, then init.
        self._initialized_session_generation = None
        self._armed_session_generation = None
        self._armed_source_spec = None
        self._verify_outputs_off_readonly()
        self._channel_programmed_state.clear()
        self._channel_programmed_full_state.clear()
        self._channel_attempted_nonzero.clear()
        self._channel_attempted_min_icomp.clear()
        try:
            self._io.write(fc.cmd_clear_channel_mapping())
            opc_resp = self._io.query(fc.cmd_query_opc()).strip()
            if opc_resp != "1":
                raise ProtocolError(
                    f"Expected *OPC? == '1' after clearing channel mapping (ACH), got {opc_resp!r}"
                )
            _configure_init_state()
        except BaseException as init_exc:
            self._record_unverified_no_reset_off(
                f"initialize_session(reset_instrument=False) failed after OFF verification: "
                f"{init_exc}",
                sd_reason="no_reset_init_failed",
                cause_exc=init_exc,
            )
            raise
        self._initialized_session_generation = self.session.session_generation

    def configure_sweep(
        self,
        setup: SweepExecutionConfig,
        *,
        cancel_token: CancellationToken | None = None,
    ) -> None:
        """Configure ADC, filters, ranges, timing, channels, and primary WV sweep."""
        self._assert_run_lease_owner("configure_sweep")
        self._assert_no_unresolved_operation("configure_sweep")
        self._sync_session_latch_identity()
        if (
            not self.session.is_open
            or self._initialized_session_generation is None
            or self._initialized_session_generation != self.session.session_generation
        ):
            raise InstrumentError(
                "Cannot configure_sweep(): current session generation has not completed "
                "initialize_session()"
            )
        self._armed_session_generation = None
        self._armed_source_spec = None

        def _cancelled() -> bool:
            return cancel_token is not None and cancel_token.is_cancelled

        def _write_if_active(cmd: str) -> bool:
            if _cancelled():
                return False
            self._io.write(cmd)
            return True

        self.safety_latch.assert_can_energize()
        if _cancelled():
            return
        self.session.set_deadline_s(self.timeouts.command_s)

        for spec in setup.channel_setups:
            if not _write_if_active(fc.cmd_adc_type(spec.slot, spec.adc_type)):
                return
        if not _write_if_active(
            fc.cmd_adc_integration(ADCType.HSADC, setup.hsadc_mode, setup.hsadc_n)
        ):
            return
        if not _write_if_active(
            fc.cmd_adc_integration(ADCType.HRADC, setup.hradc_mode, setup.hradc_n)
        ):
            return
        if not _write_if_active(fc.cmd_auto_zero(setup.auto_zero)):
            return
        if not _write_if_active(
            fc.cmd_wait_time(
                1, setup.wait_source_coeff, setup.wait_source_offset_s, family=self.family
            )
        ):
            return
        if not _write_if_active(
            fc.cmd_wait_time(
                2, setup.wait_meas_coeff, setup.wait_meas_offset_s, family=self.family
            )
        ):
            return

        filter_on_slots = [s.slot for s in setup.channel_setups if s.filter_enabled]
        filter_off_slots = [s.slot for s in setup.channel_setups if not s.filter_enabled]
        if filter_on_slots and not _write_if_active(fc.cmd_filter(True, filter_on_slots)):
            return
        if filter_off_slots and not _write_if_active(fc.cmd_filter(False, filter_off_slots)):
            return

        if not _write_if_active(fc.cmd_timestamp_enable(setup.timestamps_enabled)):
            return
        if not _write_if_active(fc.cmd_measurement_mode(setup.mm_mode, setup.mm_channels)):
            return

        for spec in setup.channel_setups:
            if not _write_if_active(fc.cmd_smu_meas_mode(spec.slot, spec.cmm_mode)):
                return
            if spec.slot in setup.mm_channels:
                if spec.cmm_mode in (0, 1):
                    if not _write_if_active(
                        fc.cmd_current_meas_range(spec.slot, spec.current_range_code)
                    ):
                        return
                if spec.cmm_mode in (2, 3):
                    if not _write_if_active(
                        fc.cmd_voltage_meas_range(spec.slot, spec.voltage_range_code)
                    ):
                        return

        if not _write_if_active(
            fc.cmd_sweep_timing(
                hold=setup.hold_s,
                delay=setup.delay_s,
                sdelay=setup.step_delay_s,
            )
        ):
            return
        if not _write_if_active(fc.cmd_auto_abort(setup.auto_abort, setup.post_sweep_state)):
            return
        if _cancelled():
            return
        self._raise_if_errors()
        if _cancelled():
            return

        # Enable channels, establish compliant 0 V biases, and program WV sweep source.
        self.safety_latch.mark_energized()
        self._outputs_may_be_energized = True
        self._session_had_stimulus_or_mutation = True
        self._energization_generation += 1
        self._reset_abort_tracking()
        if _cancelled():
            return
        for enabled_slot in setup.enabled_slots:
            self._channel_programmed_state.setdefault(enabled_slot, (12, 0.0, 100e-6))
        self._io.write(fc.cmd_enable_channels(setup.enabled_slots))
        zero_applied = False
        pending_zero_updates: dict[int, tuple[int, float, float]] = {}
        inner_zero_rng = 0
        for spec in setup.channel_setups:
            if spec.slot == setup.inner_slot:
                inner_zero_rng = spec.zero_bias_v_range
            if _cancelled():
                return
            target_icomp = spec.initial_icomp_a
            if target_icomp is None and spec.slot == setup.inner_slot:
                target_icomp = setup.inner_icomp_a
            if target_icomp is not None:
                self._record_attempted_min_icomp(
                    spec.slot, spec.zero_bias_v_range, float(target_icomp)
                )
                self._io.write(
                    fc.cmd_force_voltage(
                        channel=spec.slot,
                        v_range=spec.zero_bias_v_range,
                        voltage=0.0,
                        icomp=target_icomp,
                    )
                )
                pending_zero_updates[spec.slot] = (
                    spec.zero_bias_v_range,
                    0.0,
                    float(target_icomp),
                )
                zero_applied = True
        if _cancelled():
            return
        if zero_applied:
            self._raise_if_errors()
            for slot_z, state_z in pending_zero_updates.items():
                self._channel_programmed_state[slot_z] = state_z
                self._channel_programmed_full_state[slot_z] = (
                    state_z[0],
                    state_z[1],
                    state_z[2],
                    0,
                    None,
                )
                self._channel_attempted_nonzero.pop(slot_z, None)
                self._channel_attempted_min_icomp.pop(slot_z, None)
        if _cancelled():
            return
        self._io.write(
            fc.cmd_voltage_sweep(
                channel=setup.inner_slot,
                mode=setup.inner_mode,
                v_range=setup.inner_v_range,
                start=setup.inner_start_v,
                stop=setup.inner_stop_v,
                step=setup.inner_steps,
                icomp=setup.inner_icomp_a,
                pcomp=setup.inner_pcomp_w,
                family=self.family,
            )
        )
        if _cancelled():
            return
        self._raise_if_errors()
        self._armed_session_generation = self.session.session_generation
        armed_grid = compute_sweep_grid(
            setup.inner_mode,
            float(setup.inner_start_v),
            float(setup.inner_stop_v),
            setup.inner_steps,
        )
        self._armed_source_spec = _ArmedSourceSpec(
            slot=setup.inner_slot,
            zero_rng=inner_zero_rng,
            v_range=setup.inner_v_range,
            start_v=float(setup.inner_start_v),
            stop_v=float(setup.inner_stop_v),
            peak_v=max(abs(float(setup.inner_start_v)), abs(float(setup.inner_stop_v))),
            icomp_a=float(setup.inner_icomp_a),
            pcomp_w=None if setup.inner_pcomp_w is None else float(setup.inner_pcomp_w),
            auto_abort=int(setup.auto_abort),
            mode=setup.inner_mode,
            steps=setup.inner_steps,
            expected_grid=armed_grid,
        )

    def set_constant_biases(
        self,
        biases: Sequence[BiasCommandSpec],
        *,
        cancel_token: CancellationToken | None = None,
        skip_unchanged: bool = False,
    ) -> None:
        """Apply outer/constant DV voltages safely, establishing 0 V compliance first.

        When ``skip_unchanged=True`` (used by ``SweepEngine`` on curves > 0 within an
        already-energized sweep block), slots whose verified programmed state already
        matches voltage, range, compliance, polarity, and compliance range are elided
        to eliminate redundant GPIB round-trips.
        """
        self._assert_run_lease_owner("set_constant_biases")
        self._assert_no_unresolved_operation("set_constant_biases")
        self._sync_session_latch_identity()
        self._last_dv_elided_count = 0
        if (
            not self.session.is_open
            or self._initialized_session_generation is None
            or self._initialized_session_generation != self.session.session_generation
        ):
            raise InstrumentError(
                "Cannot set_constant_biases(): current session generation has not completed "
                "initialize_session()"
            )

        def _cancelled() -> bool:
            return cancel_token is not None and cancel_token.is_cancelled

        self.safety_latch.assert_can_energize()
        if _cancelled():
            return

        effective_biases: list[BiasCommandSpec] = []
        elided_count = 0
        can_elide = skip_unchanged and not self._external_io_seen
        for bias in biases:
            if (
                can_elide
                and bias.slot not in self._channel_attempted_nonzero
                and bias.slot not in self._channel_attempted_min_icomp
            ):
                cur_full = self._channel_programmed_full_state.get(bias.slot)
                if (
                    cur_full is not None
                    and cur_full[0] == bias.source_range_code
                    and math.isclose(
                        cur_full[1], float(bias.voltage_v), rel_tol=1e-12, abs_tol=1e-15
                    )
                    and math.isclose(
                        cur_full[2],
                        float(bias.current_compliance_a),
                        rel_tol=1e-12,
                        abs_tol=1e-15,
                    )
                    and cur_full[3] == int(bias.comp_polarity)
                    and cur_full[4] == bias.i_comp_range
                ):
                    elided_count += 1
                    continue
            effective_biases.append(bias)
        self._last_dv_elided_count = elided_count
        if skip_unchanged and not effective_biases:
            return

        self.session.set_deadline_s(self.timeouts.command_s)
        if _cancelled():
            return
        self.safety_latch.mark_energized()
        self._outputs_may_be_energized = True
        self._session_had_stimulus_or_mutation = True
        self._energization_generation += 1
        self._reset_abort_tracking()
        if _cancelled():
            return
        pre_zero_sent = False
        nonzero_biases: list[BiasCommandSpec] = []
        pending_zero_updates: dict[int, tuple[int, float, float, int, int | None]] = {}
        for bias in effective_biases:
            if _cancelled():
                return
            if bias.voltage_v == 0.0:
                self._record_attempted_min_icomp(
                    bias.slot, bias.source_range_code, bias.current_compliance_a
                )
                self._io.write(
                    fc.cmd_force_voltage(
                        channel=bias.slot,
                        v_range=bias.source_range_code,
                        voltage=0.0,
                        icomp=bias.current_compliance_a,
                        comp_polarity=bias.comp_polarity,
                        i_range=bias.i_comp_range,
                    )
                )
                pending_zero_updates[bias.slot] = (
                    bias.source_range_code,
                    0.0,
                    float(bias.current_compliance_a),
                    int(bias.comp_polarity),
                    bias.i_comp_range,
                )
                pre_zero_sent = True
            else:
                cur_state = self._channel_programmed_state.get(bias.slot)
                if cur_state is None or (
                    cur_state[1] == 0.0
                    and bias.slot not in self._channel_attempted_nonzero
                    and cur_state[2] > bias.current_compliance_a + 1e-15
                ):
                    self._record_attempted_min_icomp(
                        bias.slot, bias.source_range_code, bias.current_compliance_a
                    )
                    self._io.write(
                        fc.cmd_force_voltage(
                            channel=bias.slot,
                            v_range=bias.source_range_code,
                            voltage=0.0,
                            icomp=bias.current_compliance_a,
                            comp_polarity=bias.comp_polarity,
                            i_range=bias.i_comp_range,
                        )
                    )
                    pending_zero_updates[bias.slot] = (
                        bias.source_range_code,
                        0.0,
                        float(bias.current_compliance_a),
                        int(bias.comp_polarity),
                        bias.i_comp_range,
                    )
                    pre_zero_sent = True
                nonzero_biases.append(bias)
        if _cancelled():
            return
        if pre_zero_sent and nonzero_biases:
            self._raise_if_errors()
            for slot_z, state_full_z in pending_zero_updates.items():
                self._channel_programmed_state[slot_z] = state_full_z[:3]
                self._channel_programmed_full_state[slot_z] = state_full_z
                self._channel_attempted_nonzero.pop(slot_z, None)
                self._channel_attempted_min_icomp.pop(slot_z, None)
            pending_zero_updates.clear()
        written_nonzero: list[BiasCommandSpec] = []
        for bias in nonzero_biases:
            if _cancelled():
                return
            self._record_attempted_min_icomp(
                bias.slot, bias.source_range_code, bias.current_compliance_a
            )
            self._channel_attempted_nonzero[bias.slot] = (
                bias.source_range_code,
                float(bias.voltage_v),
                float(bias.current_compliance_a),
            )
            self._channel_programmed_full_state.pop(bias.slot, None)
            self._io.write(
                fc.cmd_force_voltage(
                    channel=bias.slot,
                    v_range=bias.source_range_code,
                    voltage=bias.voltage_v,
                    icomp=bias.current_compliance_a,
                    comp_polarity=bias.comp_polarity,
                    i_range=bias.i_comp_range,
                )
            )
            written_nonzero.append(bias)
        if _cancelled():
            return
        self._raise_if_errors()
        for slot_z, state_full_z in pending_zero_updates.items():
            self._channel_programmed_state[slot_z] = state_full_z[:3]
            self._channel_programmed_full_state[slot_z] = state_full_z
            self._channel_attempted_nonzero.pop(slot_z, None)
            self._channel_attempted_min_icomp.pop(slot_z, None)
        for bias in written_nonzero:
            self._channel_programmed_state[bias.slot] = (
                bias.source_range_code,
                float(bias.voltage_v),
                float(bias.current_compliance_a),
            )
            self._channel_programmed_full_state[bias.slot] = (
                bias.source_range_code,
                float(bias.voltage_v),
                float(bias.current_compliance_a),
                int(bias.comp_polarity),
                bias.i_comp_range,
            )
            self._channel_attempted_nonzero.pop(bias.slot, None)
            self._channel_attempted_min_icomp.pop(bias.slot, None)

    def execute_inner_sweep(
        self,
        schema: ExpectedSweepSchema,
        cancel_token: CancellationToken | None = None,
        *,
        on_xe_in_flight: Callable[[], None] | None = None,
    ) -> SweepExecutionOutcome:
        """Trigger `XE` standalone and wait via bounded out-of-band serial polling."""
        self._assert_run_lease_owner("execute_inner_sweep")
        self._assert_no_unresolved_operation("execute_inner_sweep")
        self._sync_session_latch_identity()
        self.safety_latch.assert_can_energize()
        if (
            not self.session.is_open
            or self._armed_session_generation is None
            or self._armed_session_generation != self.session.session_generation
            or self._armed_source_spec is None
        ):
            raise InstrumentError(
                "Cannot execute_inner_sweep(): current session generation does not own an "
                "armed sweep configuration"
            )
        armed = self._armed_source_spec
        if schema.source_type != "V":
            raise InstrumentError(
                f"ExpectedSweepSchema source_type {schema.source_type!r} disagrees with "
                "armed voltage sweep"
            )
        if schema.source_channel is not None and schema.source_channel != armed.slot:
            raise InstrumentError(
                f"ExpectedSweepSchema source_channel {schema.source_channel} disagrees with "
                f"armed inner sweep slot {armed.slot}"
            )
        if schema.sweep_mode != armed.mode or schema.steps != armed.steps:
            raise InstrumentError(
                f"ExpectedSweepSchema ({schema.sweep_mode.name}, steps={schema.steps}) "
                f"disagrees with armed sweep ({armed.mode.name}, steps={armed.steps})"
            )
        if (
            schema.source_current_compliance_a is not None
            and not math.isclose(
                float(schema.source_current_compliance_a),
                armed.icomp_a,
                rel_tol=1e-9,
                abs_tol=1e-15,
            )
        ):
            raise InstrumentError(
                f"ExpectedSweepSchema source_current_compliance_a "
                f"({schema.source_current_compliance_a!r}) disagrees with armed compliance "
                f"({armed.icomp_a!r})"
            )
        if schema.source_power_compliance_w is not None and (
            armed.pcomp_w is None
            or not math.isclose(
                float(schema.source_power_compliance_w),
                armed.pcomp_w,
                rel_tol=1e-9,
                abs_tol=1e-15,
            )
        ):
            raise InstrumentError(
                f"ExpectedSweepSchema source_power_compliance_w "
                f"({schema.source_power_compliance_w!r}) disagrees with armed power compliance "
                f"({armed.pcomp_w!r})"
            )
        if (
            schema.source_peak_v is not None
            and not math.isclose(
                abs(float(schema.source_peak_v)),
                armed.peak_v,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
        ):
            raise InstrumentError(
                f"ExpectedSweepSchema source_peak_v ({schema.source_peak_v!r}) disagrees with "
                f"armed peak voltage ({armed.peak_v!r})"
            )
        if (
            schema.fmt_mode == 1 or schema.source_range_code != 0
        ) and schema.source_range_code != armed.v_range:
            raise InstrumentError(
                f"ExpectedSweepSchema source_range_code ({schema.source_range_code}) disagrees "
                f"with armed range ({armed.v_range})"
            )
        cur_inv = self._current_session_inventory()
        if schema.source_module_type is not None and cur_inv is not None:
            armed_cap = cur_inv.slots.get(armed.slot)
            if armed_cap is not None and schema.source_module_type != armed_cap.module_type:
                raise InstrumentError(
                    f"ExpectedSweepSchema source_module_type ({schema.source_module_type.value}) "
                    f"disagrees with armed slot {armed.slot} module ({armed_cap.module_type.value})"
                )
        if schema.expected_source_values is not None:
            if len(schema.expected_source_values) != len(armed.expected_grid) or any(
                not math.isclose(float(act), float(exp), rel_tol=1e-9, abs_tol=1e-12)
                for act, exp in zip(schema.expected_source_values, armed.expected_grid)
            ):
                raise InstrumentError(
                    "ExpectedSweepSchema expected_source_values disagrees with armed sweep grid"
                )

        if schema.fmt_mode == 1:
            parse_schema = replace(
                schema,
                source_channel=(
                    schema.source_channel if schema.source_channel is not None else armed.slot
                ),
                expected_source_values=(
                    schema.expected_source_values
                    if schema.expected_source_values is not None
                    else armed.expected_grid
                ),
                source_current_compliance_a=(
                    schema.source_current_compliance_a
                    if schema.source_current_compliance_a is not None
                    else armed.icomp_a
                ),
                source_power_compliance_w=(
                    schema.source_power_compliance_w
                    if schema.source_power_compliance_w is not None
                    else armed.pcomp_w
                ),
                source_peak_v=(
                    schema.source_peak_v if schema.source_peak_v is not None else armed.peak_v
                ),
            )
        else:
            parse_schema = schema

        token = cancel_token or CancellationToken()
        self._reset_abort_tracking()

        def _pre_xe_cancel_outcome() -> SweepExecutionOutcome:
            now_c = time.monotonic()
            now_perf_ns = time.perf_counter_ns()
            return SweepExecutionOutcome(
                parsed=parse_sweep_response("", parse_schema, raw_bytes=b""),
                aborted_by_user=True,
                sweep_interrupted=False,
                salvaged_points=0,
                expected_points=parse_schema.expected_points,
                abort_readback_ok=True,
                abort_readback_error=None,
                abort_latency_s=0.0,
                abort_escalated_to_device_clear=False,
                acquisition_start_monotonic_s=now_c,
                acquisition_end_monotonic_s=now_c,
                acquisition_start_perf_ns=now_perf_ns,
                acquisition_end_perf_ns=now_perf_ns,
            )

        if token.is_cancelled:
            return _pre_xe_cancel_outcome()

        self.session.set_deadline_s(self.timeouts.command_s)
        if parse_schema.timestamps_enabled:
            self._io.write(fc.cmd_timestamp_reset())

        if token.is_cancelled:
            return _pre_xe_cancel_outcome()

        # Latch BEFORE XE so an interrupted/ambiguous XE never leaves outputs untracked.
        self.safety_latch.mark_energized()
        self._outputs_may_be_energized = True
        self._session_had_stimulus_or_mutation = True
        self._energization_generation += 1
        if token.is_cancelled:
            return _pre_xe_cancel_outcome()
        self._record_attempted_min_icomp(armed.slot, armed.zero_rng, armed.icomp_a)
        self._channel_attempted_nonzero[armed.slot] = (
            armed.zero_rng,
            armed.peak_v if armed.peak_v != 0.0 else 1.0,
            armed.icomp_a,
        )

        start_t = time.monotonic()
        start_perf_ns = time.perf_counter_ns()
        sweep_deadline = start_t + self.timeouts.sweep_s
        aborted_by_user = False
        abort_attempted_in_try = False
        fatal_hw_fault_in_try = False
        xe_in_flight_notified = False
        abort_wake = threading.Event()
        unsub_abort = token._register_wake_event(abort_wake, active_abort_only=True)

        try:
            # CRITICAL (E5260-90010 p. 4-19): Send XE alone; NEVER queue *OPC? behind XE.
            self._acquisition_active = True
            self._unresolved_operation = True
            self._io.write(fc.cmd_execute())

            while True:
                abort_wake.clear()
                if token.is_active_abort:
                    aborted_by_user = True
                    break

                stb = self._io.read_stb()
                if stb & 128:  # Shutdown bit
                    fatal_hw_fault_in_try = True
                    if not (stb & 16):
                        abort_attempted_in_try = True
                        self._interrupt_active_operation()
                    else:
                        self._acquisition_active = False
                    try:
                        codes = self._query_errors()
                    except Exception:
                        codes = []
                    msg_sd = f"{self.family.value} reported hardware Shutdown bit (STB={stb})"
                    if msg_sd not in self._op_abort_failures:
                        self._op_abort_failures.append(msg_sd)
                    raise InstrumentError(
                        msg_sd,
                        error_codes=tuple(codes),
                    )
                if stb & 8:  # Interlock open
                    fatal_hw_fault_in_try = True
                    if not (stb & 16):
                        abort_attempted_in_try = True
                        self._interrupt_active_operation()
                    else:
                        self._acquisition_active = False
                    try:
                        codes = self._query_errors()
                    except Exception:
                        codes = []
                    msg_il = f"{self.family.value} interlock open during sweep (STB={stb})"
                    if msg_il not in self._op_abort_failures:
                        self._op_abort_failures.append(msg_il)
                    raise InstrumentError(
                        msg_il,
                        error_codes=tuple(codes),
                    )
                if stb & 16:  # Set Ready: keep _unresolved_operation until result classified
                    self._acquisition_active = False
                    break

                if not xe_in_flight_notified and on_xe_in_flight is not None:
                    xe_in_flight_notified = True
                    hook_ctx = contextvars.copy_context()
                    hook_done = threading.Event()
                    hook_wake = threading.Event()
                    hook_exc: list[Exception] = []
                    hook_fatal: list[BaseException] = []
                    unsub_hook = token._register_wake_event(hook_wake, active_abort_only=True)

                    def _run_hook(
                        _fn: Callable[[], None] = on_xe_in_flight,
                        _ctx: contextvars.Context = hook_ctx,
                        _done: threading.Event = hook_done,
                        _wake: threading.Event = hook_wake,
                        _exc: list[Exception] = hook_exc,
                        _fatal: list[BaseException] = hook_fatal,
                        _tok: CancellationToken = token,
                    ) -> None:
                        try:
                            _ctx.run(_fn)
                        except Exception as exc:
                            _exc.append(exc)
                        except BaseException as fatal_exc:
                            _fatal.append(fatal_exc)
                            _abort_tok = getattr(_tok, "_parent_token", None) or _tok
                            _changed, listeners = _abort_tok._transition_active_abort(
                                type(fatal_exc).__name__
                            )
                            if _abort_tok is not _tok:
                                _tok._transition_active_abort(type(fatal_exc).__name__)
                            if listeners:
                                try:
                                    threading.Thread(
                                        target=CancellationToken._invoke_listeners,
                                        args=(listeners,),
                                        name="pyvar3-abort-listeners",
                                        daemon=True,
                                    ).start()
                                except Exception:
                                    pass
                        finally:
                            _done.set()
                            _wake.set()

                    hook_thread = threading.Thread(
                        target=_run_hook,
                        name="pyvar3-in-flight-hook",
                        daemon=True,
                    )
                    try:
                        hook_started = False
                        try:
                            hook_thread.start()
                            hook_started = True
                        finally:
                            if (
                                hook_started
                                or hook_thread.is_alive()
                                or hook_thread.ident is not None
                            ):
                                self._pending_in_flight_hooks.append(
                                    (
                                        hook_thread,
                                        hook_done,
                                        hook_wake,
                                        hook_exc,
                                        hook_fatal,
                                    )
                                )
                        wait_slice = min(
                            self.timeouts.poll_interval_s,
                            max(0.001, sweep_deadline - time.monotonic()),
                        )
                        hook_wake.wait(timeout=wait_slice)
                    finally:
                        unsub_hook()

                    if token.is_active_abort or hook_fatal:
                        aborted_by_user = True
                        break
                    if hook_done.is_set():
                        continue

                now = time.monotonic()
                if now >= sweep_deadline:
                    # Sweep timed out: perform active abort + device clear.
                    abort_attempted_in_try = True
                    self._interrupt_active_operation()
                    raise InstrumentTimeoutError(
                        f"Sweep execution exceeded finite deadline {self.timeouts.sweep_s:.1f}s"
                    )

                abort_wake.wait(
                    timeout=min(self.timeouts.poll_interval_s, max(0.001, sweep_deadline - now))
                )
        except BaseException:
            self._armed_session_generation = None
            self._armed_source_spec = None
            if self._acquisition_active and not abort_attempted_in_try:
                self._interrupt_active_operation()
            if (
                self._acquisition_active
                or fatal_hw_fault_in_try
                or bool(self._last_abort_fatal_stb_errors)
                or (abort_attempted_in_try and not self._last_abort_command_ack)
            ):
                self._initialized_session_generation = None
                self._unresolved_operation = True
            else:
                self._unresolved_operation = False
            raise
        finally:
            unsub_abort()

        if aborted_by_user:
            self._interrupt_active_operation()
            readback_t0 = time.monotonic()
            readback_perf_ns = time.perf_counter_ns()
            abort_acquisition_s = max(0.0, readback_t0 - start_t)
            if not self._last_abort_command_ack or self._last_abort_fatal_stb_errors:
                self._armed_session_generation = None
                self._armed_source_spec = None
                self._initialized_session_generation = None
                self._unresolved_operation = True

            expected_pts = parse_schema.expected_points
            if not self._last_abort_command_ack or self._last_abort_fatal_stb_errors:
                if self._last_abort_fatal_stb_errors:
                    fatal_reason = (
                        "hardware_shutdown"
                        if (self._last_abort_fatal_stb and (self._last_abort_fatal_stb & 128))
                        else "interlock_open"
                    )
                    err_summary = "; ".join(self._last_abort_fatal_stb_errors)
                    unconf_note = (
                        (
                            "Active sweep abort (AB/DCL) was not confirmed; "
                            "skipping partial readback",
                        )
                        if not self._last_abort_command_ack
                        else ()
                    )
                    anomalies = tuple(
                        dict.fromkeys((*self._last_abort_fatal_stb_errors, *unconf_note))
                    )
                else:
                    fatal_reason = "abort_unconfirmed"
                    err_summary = (
                        "Active sweep abort (AB/DCL) was not confirmed; partial readback skipped"
                    )
                    anomalies = (err_summary,)
                parsed = ParsedSweepResult(
                    schema=parse_schema,
                    raw_text="",
                    points=(),
                    is_complete=False,
                    incomplete_reason=fatal_reason,
                    anomalies=anomalies,
                    total_tokens_parsed=0,
                    raw_tokens=(),
                    raw_bytes=None,
                    abort_salvage_framing=True,
                )
                return SweepExecutionOutcome(
                    parsed=parsed,
                    aborted_by_user=True,
                    sweep_interrupted=False,
                    salvaged_points=0,
                    expected_points=expected_pts,
                    abort_readback_ok=False,
                    abort_readback_error=err_summary,
                    abort_latency_s=self._last_abort_latency_s,
                    abort_escalated_to_device_clear=self._last_abort_escalated,
                    acquisition_s=abort_acquisition_s,
                    readback_parse_s=max(0.0, time.monotonic() - readback_t0),
                    acquisition_start_monotonic_s=start_t,
                    acquisition_end_monotonic_s=readback_t0,
                    acquisition_start_perf_ns=start_perf_ns,
                    acquisition_end_perf_ns=readback_perf_ns,
                )

            try:
                readback = self._salvage_partial_buffer(parse_schema)
                abort_readback_ok = readback.readback_ok
                abort_readback_error = readback.readback_error

                if readback.readback_ok and readback.raw_text.strip():
                    parsed = parse_sweep_response(
                        readback.raw_text,
                        parse_schema,
                        expected_nub=readback.expected_nub,
                        raw_bytes=readback.raw_bytes,
                        allow_abort_trailing_comma=True,
                    )
                elif readback.readback_ok:
                    raw_fallback = readback.raw_bytes if readback.raw_bytes is not None else b""
                    parsed = parse_sweep_response(
                        "",
                        parse_schema,
                        raw_bytes=raw_fallback,
                        allow_abort_trailing_comma=True,
                    )
                else:
                    parsed = ParsedSweepResult(
                        schema=parse_schema,
                        raw_text=readback.raw_text,
                        points=(),
                        is_complete=False,
                        incomplete_reason=readback.fatal_reason or "abort_readback_error",
                        anomalies=(f"Abort readback failed: {readback.readback_error}",),
                        total_tokens_parsed=0,
                        raw_tokens=(),
                        raw_bytes=readback.raw_bytes,
                        abort_salvage_framing=True,
                    )

                salvaged_pts = len(parsed.points)

                if (
                    readback.readback_ok
                    and not readback.buffer_empty_confirmed
                    and not parsed.is_complete
                ):
                    short_msg = f"Expected {expected_pts} sweep points, parsed {salvaged_pts}"
                    unexpected_abort_parse = (
                        parsed.incomplete_reason != "point_count_mismatch"
                        or salvaged_pts > expected_pts
                        or any(
                            (not pt.is_complete) or (not pt.source_matches_expected)
                            for pt in parsed.points
                        )
                        or any(anom != short_msg for anom in parsed.anomalies)
                    )
                    if unexpected_abort_parse:
                        abort_readback_ok = False
                        detail = "; ".join(parsed.anomalies) or str(parsed.incomplete_reason)
                        abort_readback_error = (
                            f"Corrupt abort readback ({parsed.incomplete_reason}): {detail}"
                        )

                if readback.fatal_reason is not None:
                    sweep_interrupted = False
                elif self._last_abort_escalated:
                    sweep_interrupted = bool(self._last_abort_dcl_succeeded)
                else:
                    valid_short_payload = abort_readback_ok and (
                        readback.buffer_empty_confirmed
                        or (
                            salvaged_pts < expected_pts
                            and parsed.incomplete_reason == "point_count_mismatch"
                            and all(p.is_complete for p in parsed.points)
                            and not any(
                                p.step_boundary == StepBoundary.FINAL for p in parsed.points
                            )
                            and (
                                readback.expected_nub is None
                                or readback.expected_nub == len(parsed.raw_tokens)
                            )
                        )
                    )
                    sweep_interrupted = bool(self._last_abort_command_ack and valid_short_payload)
            except BaseException:
                self._armed_session_generation = None
                self._armed_source_spec = None
                self._initialized_session_generation = None
                self._unresolved_operation = True
                raise

            if (
                abort_readback_ok
                and readback.fatal_reason is None
                and self._last_abort_command_ack
                and not self._last_abort_fatal_stb_errors
            ):
                self._unresolved_operation = False
            else:
                self._armed_session_generation = None
                self._armed_source_spec = None
                self._initialized_session_generation = None
                self._unresolved_operation = True

            return SweepExecutionOutcome(
                parsed=parsed,
                aborted_by_user=True,
                sweep_interrupted=sweep_interrupted,
                salvaged_points=salvaged_pts,
                expected_points=expected_pts,
                abort_readback_ok=abort_readback_ok,
                abort_readback_error=abort_readback_error,
                abort_latency_s=self._last_abort_latency_s,
                abort_escalated_to_device_clear=self._last_abort_escalated,
                instrument_errors=readback.instrument_errors,
                acquisition_s=abort_acquisition_s,
                readback_parse_s=max(0.0, time.monotonic() - readback_t0),
                acquisition_start_monotonic_s=start_t,
                acquisition_end_monotonic_s=readback_t0,
                acquisition_start_perf_ns=start_perf_ns,
                acquisition_end_perf_ns=readback_perf_ns,
            )

        # Normal XE completion (or WM 2 auto-abort code 227): keep _unresolved_operation
        # active through error query, NUB?, payload readback, post-read STB, and parsing.
        readback_t0 = time.monotonic()
        readback_perf_ns = time.perf_counter_ns()
        acquisition_s = max(0.0, readback_t0 - start_t)
        all_codes: list[int] = []
        auto_aborted = False
        readback_anomalies: list[str] = []
        readback_incomplete_reason: str | None = None
        post_read_quarantined = False

        def _check_post_read_fatal_stb(stb_val: int) -> bool:
            nonlocal auto_aborted, readback_incomplete_reason, post_read_quarantined
            has_fatal = bool(stb_val & (128 | 8))
            has_err_bit = bool(stb_val & 32)
            if not (has_fatal or has_err_bit):
                return False
            post_read_quarantined = True
            post_codes: list[int] = []
            err_query_exc: Exception | None = None
            try:
                post_codes = self._query_errors()
            except Exception as exc:
                err_query_exc = exc
            for code in post_codes:
                if code not in all_codes:
                    all_codes.append(code)
            if 227 in post_codes:
                auto_aborted = True
            non_227 = [c for c in post_codes if c != 227]
            self._armed_session_generation = None
            self._armed_source_spec = None
            self._initialized_session_generation = None
            self._unresolved_operation = True
            if has_fatal:
                if stb_val & 128:
                    readback_anomalies.append(
                        f"{self.family.value} reported hardware Shutdown bit after readback "
                        f"(STB={stb_val})"
                    )
                    if readback_incomplete_reason is None:
                        readback_incomplete_reason = "hardware_shutdown"
                if stb_val & 8:
                    readback_anomalies.append(
                        f"{self.family.value} interlock open after readback (STB={stb_val})"
                    )
                    if readback_incomplete_reason is None:
                        readback_incomplete_reason = "interlock_open"
                if err_query_exc is not None:
                    readback_anomalies.append(
                        f"Post-read ERR? query failed after fatal STB={stb_val}: {err_query_exc}"
                    )
            elif has_err_bit:
                if err_query_exc is not None:
                    readback_anomalies.append(
                        f"Post-read ERR? query failed after STB Error bit (STB={stb_val}): "
                        f"{err_query_exc}"
                    )
                    if readback_incomplete_reason is None:
                        readback_incomplete_reason = "post_read_error"
                elif non_227:
                    readback_anomalies.append(
                        f"{self.family.value} reported late error codes {non_227} after readback "
                        f"(STB={stb_val})"
                    )
                    if readback_incomplete_reason is None:
                        readback_incomplete_reason = "post_read_instrument_error"
                elif 227 in post_codes:
                    readback_anomalies.append(
                        f"Late {self.family.value} error 227 (auto-abort) reported after readback "
                        f"(STB={stb_val})"
                    )
                    if readback_incomplete_reason is None:
                        readback_incomplete_reason = "instrument_error_227"
                else:
                    readback_anomalies.append(
                        f"{self.family.value} STB Error bit set after readback (STB={stb_val}), "
                        "but ERR? returned no error codes"
                    )
                    if readback_incomplete_reason is None:
                        readback_incomplete_reason = "post_read_instrument_error"
            return has_fatal

        try:
            all_codes = list(self._raise_if_errors(ignore_codes=frozenset({227})))
            auto_aborted = 227 in all_codes

            nub_raw = self._io.query(fc.cmd_query_nub()).strip()
            if not nub_raw:
                expected_nub: int | None = None
                if parse_schema.fmt not in FMT_COMMA_TERMINATED:
                    readback_anomalies.append(
                        "Blank NUB? response: missing output item count"
                    )
                    readback_incomplete_reason = "missing_nub_count"
            else:
                try:
                    expected_nub = int(nub_raw)
                except ValueError as exc:
                    raise ProtocolError(f"Invalid NUB? response: {nub_raw!r}") from exc

            if expected_nub is not None and (expected_nub < 0 or expected_nub > _MAX_EXPECTED_NUB):
                raise ProtocolError(f"Out-of-range NUB? response: {expected_nub}")

            self.session.set_deadline_s(self.timeouts.command_s)
            raw_bytes: bytes
            if expected_nub == 0:
                raw_bytes = b""
                raw_data = ""
                try:
                    stb_after = self._io.read_stb()
                    fatal_stb = _check_post_read_fatal_stb(stb_after)
                    if not fatal_stb and (stb_after & 1):
                        self._io.write(fc.cmd_clear_buffer())
                        readback_anomalies.append(
                            "NUB?=0 disagreed with output buffer: "
                            f"STB Data Ready bit remained set (STB={stb_after})"
                        )
                except Exception as exc:
                    post_read_quarantined = True
                    self._armed_session_generation = None
                    self._armed_source_spec = None
                    self._initialized_session_generation = None
                    self._unresolved_operation = True
                    if readback_incomplete_reason is None:
                        readback_incomplete_reason = "post_read_error"
                    readback_anomalies.append(
                        f"Failed verifying empty output buffer after NUB?=0: {exc}"
                    )
            elif parse_schema.fmt in FMT_COMMA_TERMINATED:
                if expected_nub is None:
                    raise ProtocolError(
                        f"FMT {parse_schema.fmt} requires integer NUB? for counted VISA read, "
                        f"got {nub_raw!r}"
                    )
                byte_count = expected_ascii_byte_count(
                    parse_schema.fmt, expected_nub, include_trailing_comma=True
                )
                raw_bytes = self._io.read_bytes(byte_count, break_on_termchar=False)
                raw_data = raw_bytes.decode("ascii", errors="replace")
                if len(raw_bytes) != byte_count:
                    readback_anomalies.append(
                        f"Counted VISA read length mismatch for FMT {parse_schema.fmt}: "
                        f"expected {byte_count} bytes for NUB?={expected_nub}, got {len(raw_bytes)}"
                    )
                if not raw_bytes.endswith(b","):
                    readback_anomalies.append(
                        f"Comma-terminated FMT {parse_schema.fmt} readback missing trailing "
                        f"comma terminator for NUB?={expected_nub}"
                    )
                try:
                    stb_after = self._io.read_stb()
                    fatal_stb = _check_post_read_fatal_stb(stb_after)
                    if not fatal_stb and (stb_after & 1):
                        try:
                            rem_nub_raw = self._io.query(fc.cmd_query_nub()).strip()
                        except Exception:
                            rem_nub_raw = "<error>"
                        self._io.write(fc.cmd_clear_buffer())
                        readback_anomalies.append(
                            f"NUB?={expected_nub} disagreed with output buffer: unread data "
                            f"remained after counted read (remaining NUB?={rem_nub_raw!r})"
                        )
                except Exception as exc:
                    post_read_quarantined = True
                    self._armed_session_generation = None
                    self._armed_source_spec = None
                    self._initialized_session_generation = None
                    self._unresolved_operation = True
                    if readback_incomplete_reason is None:
                        readback_incomplete_reason = "post_read_error"
                    readback_anomalies.append(
                        f"Failed verifying frame boundary after FMT {parse_schema.fmt} "
                        f"readback: {exc}"
                    )
            else:
                if hasattr(self._io, "read_raw"):
                    raw_bytes = self._io.read_raw()
                    raw_data = raw_bytes.decode("ascii", errors="replace")
                    if raw_bytes and not raw_bytes.endswith(b"\n"):
                        readback_anomalies.append(
                            f"Line-terminated FMT {parse_schema.fmt} readback missing LF line "
                            "terminator"
                        )
                else:
                    raw_data = self._io.read()
                    raw_bytes = raw_data.encode("utf-8")
                try:
                    stb_after = self._io.read_stb()
                    fatal_stb = _check_post_read_fatal_stb(stb_after)
                    if not fatal_stb and (stb_after & 1):
                        try:
                            rem_nub_raw = self._io.query(fc.cmd_query_nub()).strip()
                        except Exception:
                            rem_nub_raw = "<error>"
                        self._io.write(fc.cmd_clear_buffer())
                        readback_anomalies.append(
                            f"Unread data remained in output buffer after FMT {parse_schema.fmt} "
                            f"readback (remaining NUB?={rem_nub_raw!r})"
                        )
                except Exception as exc:
                    post_read_quarantined = True
                    self._armed_session_generation = None
                    self._armed_source_spec = None
                    self._initialized_session_generation = None
                    self._unresolved_operation = True
                    if readback_incomplete_reason is None:
                        readback_incomplete_reason = "post_read_error"
                    readback_anomalies.append(
                        f"Failed verifying frame boundary after FMT {parse_schema.fmt} "
                        f"readback: {exc}"
                    )

            parsed = parse_sweep_response(
                raw_data, parse_schema, expected_nub=expected_nub, raw_bytes=raw_bytes
            )
            if readback_anomalies:
                eff_reason = (
                    readback_incomplete_reason
                    if readback_incomplete_reason
                    in (
                        "hardware_shutdown",
                        "interlock_open",
                        "post_read_instrument_error",
                        "post_read_error",
                    )
                    else (
                        parsed.incomplete_reason
                        or readback_incomplete_reason
                        or "protocol_anomaly"
                    )
                )
                parsed = replace(
                    parsed,
                    is_complete=False,
                    incomplete_reason=eff_reason,
                    anomalies=tuple(dict.fromkeys((*parsed.anomalies, *readback_anomalies))),
                )
            if auto_aborted and parsed.is_complete:
                # Guard: if instrument flagged error 227, chunk cannot be treated complete.
                parsed = replace(
                    parsed,
                    is_complete=False,
                    incomplete_reason="instrument_error_227",
                    anomalies=parsed.anomalies + ("Instrument reported error 227 (auto-abort)",),
                )
        except BaseException:
            self._armed_session_generation = None
            self._armed_source_spec = None
            self._initialized_session_generation = None
            self._unresolved_operation = True
            raise

        auto_abort_capable = armed.auto_abort == 2 or armed.pcomp_w is not None
        unexpected_incomplete = (
            not parsed.is_complete
            and not _is_clean_documented_auto_abort(
                parsed,
                parse_schema,
                auto_aborted,
                auto_abort_capable=auto_abort_capable,
            )
        )
        if post_read_quarantined or readback_anomalies or unexpected_incomplete:
            self._armed_session_generation = None
            self._armed_source_spec = None
            self._initialized_session_generation = None
            self._unresolved_operation = True
        elif not parsed.is_complete:
            # Clean documented WM 2 compliance/power auto-abort (error 227 with valid
            # prefix/sentinel payload and no unexpected anomalies): keep session usable
            # for inspection/reconfiguration/shutdown, but disarm sweep so callers must
            # explicitly reconfigure before re-triggering XE.
            self._armed_session_generation = None
            self._armed_source_spec = None
            self._unresolved_operation = False
        else:
            self._unresolved_operation = False
        return SweepExecutionOutcome(
            parsed=parsed,
            salvaged_points=len(parsed.points),
            expected_points=parse_schema.expected_points,
            auto_aborted_by_instrument=auto_aborted,
            instrument_errors=tuple(all_codes),
            acquisition_s=acquisition_s,
            readback_parse_s=max(0.0, time.monotonic() - readback_t0),
            acquisition_start_monotonic_s=start_t,
            acquisition_end_monotonic_s=readback_t0,
            acquisition_start_perf_ns=start_perf_ns,
            acquisition_end_perf_ns=readback_perf_ns,
        )

    def _interrupt_active_operation(self) -> None:
        t0 = time.monotonic()
        escalated = False
        ab_sent = False
        ready_confirmed = False
        dcl_succeeded = False
        fatal_stb_observed = 0
        fatal_stb_errors: list[str] = []
        abort_steps: list[str] = []
        abort_errors: list[str] = []
        self._last_abort_command_ack = False
        self._last_abort_dcl_succeeded = False
        self._last_abort_fatal_stb = None
        self._last_abort_fatal_stb_errors = ()
        self._abort_faults_consumed_gen = None

        try:
            try:
                self.session.set_deadline_s(self.timeouts.abort_s)
            except Exception as exc:
                self._deferred_shutdown_logs.append(
                    (
                        logging.WARNING,
                        "Failed setting abort deadline (%s); proceeding with AB/DCL",
                        (exc,),
                    )
                )
            try:
                self._io.write(fc.cmd_abort())
                ab_sent = True
            except Exception as exc:
                abort_steps.append("AB_FAILED")
                abort_errors.append(f"AB command failed: {exc}")
                self._deferred_shutdown_logs.append(
                    (
                        logging.WARNING,
                        "AB command failed (%s); escalating to VISA Device Clear",
                        (exc,),
                    )
                )
                escalated = True
                try:
                    self._internal_device_clear()
                    dcl_succeeded = True
                    abort_steps.append("DCL")
                except Exception as clr_exc:
                    abort_steps.append("DCL_FAILED")
                    abort_errors.append(f"Device Clear failed: {clr_exc}")
                    self._deferred_shutdown_logs.append(
                        (logging.WARNING, "Device Clear also failed: %s", (clr_exc,))
                    )

            if ab_sent and not escalated:
                deadline = t0 + self.timeouts.abort_s
                while time.monotonic() < deadline:
                    try:
                        stb = self._io.read_stb()
                        if stb & 128:
                            fatal_stb_observed |= 128
                            msg = (
                                f"{self.family.value} reported hardware Shutdown bit during AB "
                                f"poll (STB={stb})"
                            )
                            if msg not in fatal_stb_errors:
                                fatal_stb_errors.append(msg)
                        if stb & 8:
                            fatal_stb_observed |= 8
                            msg = (
                                f"{self.family.value} interlock open during AB poll (STB={stb})"
                            )
                            if msg not in fatal_stb_errors:
                                fatal_stb_errors.append(msg)
                        if stb & 16:  # Set Ready
                            ready_confirmed = True
                            abort_steps.append("AB")
                            break
                    except Exception as exc:
                        abort_errors.append(f"read_stb failed during AB poll: {exc}")
                        self._deferred_shutdown_logs.append(
                            (
                                logging.WARNING,
                                "read_stb failed while awaiting AB completion (%s); "
                                "escalating to VISA Device Clear",
                                (exc,),
                            )
                        )
                        break
                    time.sleep(min(0.02, self.timeouts.poll_interval_s))

                if not ready_confirmed:
                    self._deferred_shutdown_logs.append(
                        (
                            logging.WARNING,
                            "AB did not confirm Set Ready; escalating to VISA Device Clear",
                            (),
                        )
                    )
                    escalated = True
                    try:
                        self._internal_device_clear()
                        dcl_succeeded = True
                        abort_steps.append("DCL")
                    except Exception as clr_exc:
                        abort_steps.append("DCL_FAILED")
                        abort_errors.append(f"Device Clear failed after AB: {clr_exc}")
                        self._deferred_shutdown_logs.append(
                            (logging.WARNING, "Device Clear failed after AB: %s", (clr_exc,))
                        )

            self._last_abort_escalated = escalated
            if escalated:
                self._op_abort_ever_escalated = True
            self._last_abort_session_generation = self.session.session_generation
            self._last_abort_energization_generation = self._energization_generation
            self._abort_escalated_session_generation = (
                self.session.session_generation if escalated else None
            )
            self._last_abort_dcl_succeeded = dcl_succeeded
            self._last_abort_command_ack = bool(ready_confirmed or dcl_succeeded)
            self._last_abort_latency_s = time.monotonic() - t0
            self._last_abort_fatal_stb = fatal_stb_observed or None
            self._last_abort_fatal_stb_errors = tuple(dict.fromkeys(fatal_stb_errors))

            attempt_trans: list[str] = list(dict.fromkeys(fatal_stb_errors))
            if fatal_stb_errors:
                self._initialized_session_generation = None
                self._armed_session_generation = None
                self._armed_source_spec = None
                self._unresolved_operation = True
                for err_msg in fatal_stb_errors:
                    if err_msg not in self._op_abort_failures:
                        self._op_abort_failures.append(err_msg)
            if not (ready_confirmed or dcl_succeeded):
                self._initialized_session_generation = None
                self._armed_session_generation = None
                self._armed_source_spec = None
                self._unresolved_operation = True
                unconf_msg = (
                    "Prior active sweep interrupt Device Clear failed; transition state uncertain"
                    if escalated
                    else "Active sweep interrupt failed without confirmation"
                )
                attempt_trans.append(unconf_msg)
                if unconf_msg not in self._op_abort_failures:
                    self._op_abort_failures.append(unconf_msg)
            if not self._in_verified_safe_shutdown and (
                fatal_stb_errors or not (ready_confirmed or dcl_succeeded)
            ):
                all_att_errs = tuple(dict.fromkeys((*attempt_trans, *abort_errors)))
                self._op_failed_shutdown_attempts.append(
                    {
                        "reason": "interrupt_active_operation",
                        "confirmed_safe": False,
                        "steps_executed": list(abort_steps),
                        "lop_response": None,
                        "wz_response": None,
                        "err_response": None,
                        "errors": list(all_att_errs),
                        "abort_escalated_to_device_clear": escalated,
                        "abort_latency_s": self._last_abort_latency_s,
                        "disconnect_verified": False,
                        "transition_errors": list(dict.fromkeys(attempt_trans)),
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                )
        finally:
            if ready_confirmed or dcl_succeeded:
                self._acquisition_active = False

    def _salvage_partial_buffer(self, schema: ExpectedSweepSchema) -> _AbortReadbackResult:
        collected_raw = bytearray()
        observed_nub: int | None = None
        err_codes_seen: tuple[int, ...] = ()

        def _invalidate_unresolved() -> None:
            self._armed_session_generation = None
            self._armed_source_spec = None
            self._initialized_session_generation = None
            self._unresolved_operation = True

        def _preserved_wire() -> tuple[str, bytes | None]:
            raw_b = bytes(collected_raw) if collected_raw else None
            return (raw_b.decode("ascii", errors="replace") if raw_b is not None else ""), raw_b

        def _check_salvage_stb(stb_val: int) -> _AbortReadbackResult | None:
            if not (stb_val & (128 | 8)):
                return None
            _invalidate_unresolved()
            raw_txt, raw_b = _preserved_wire()
            fatal_msgs: list[str] = []
            if stb_val & 128:
                fatal_msgs.append(
                    f"{self.family.value} reported hardware Shutdown bit during abort readback "
                    f"(STB={stb_val})"
                )
            if stb_val & 8:
                fatal_msgs.append(
                    f"{self.family.value} interlock open during abort readback (STB={stb_val})"
                )
            return _AbortReadbackResult(
                raw_text=raw_txt,
                expected_nub=observed_nub,
                readback_ok=False,
                buffer_empty_confirmed=False,
                readback_error="; ".join(fatal_msgs),
                raw_bytes=raw_b,
                fatal_reason=("hardware_shutdown" if (stb_val & 128) else "interlock_open"),
            )

        def _check_salvage_terminal_error(
            stb_val: int, *, buf_empty: bool
        ) -> _AbortReadbackResult | None:
            nonlocal err_codes_seen
            fatal_res = _check_salvage_stb(stb_val)
            if fatal_res is not None:
                return fatal_res
            if not (stb_val & 32):
                return None
            _invalidate_unresolved()
            raw_txt, raw_b = _preserved_wire()
            if buf_empty and raw_b is None:
                raw_b = b""
            try:
                codes = self._query_errors()
            except Exception as exc:
                return _AbortReadbackResult(
                    raw_text=raw_txt,
                    expected_nub=observed_nub,
                    readback_ok=False,
                    buffer_empty_confirmed=buf_empty,
                    readback_error=(
                        f"Post-abort ERR? query failed after STB Error bit (STB={stb_val}): {exc}"
                    ),
                    raw_bytes=raw_b,
                    fatal_reason="post_read_error",
                )
            err_codes_seen = tuple(codes)
            non_227 = [c for c in codes if c != 227]
            if non_227:
                msg = (
                    f"{self.family.value} reported late error codes {non_227} during abort "
                    f"readback (STB={stb_val})"
                )
            elif 227 in codes:
                msg = (
                    f"{self.family.value} reported error 227 alongside abort readback "
                    f"(STB={stb_val})"
                )
            else:
                msg = (
                    f"{self.family.value} STB Error bit set during abort readback (STB={stb_val}), "
                    "but ERR? returned no error codes"
                )
            return _AbortReadbackResult(
                raw_text=raw_txt,
                expected_nub=observed_nub,
                readback_ok=False,
                buffer_empty_confirmed=buf_empty,
                readback_error=msg,
                raw_bytes=raw_b,
                fatal_reason="post_read_instrument_error",
                instrument_errors=err_codes_seen,
            )

        try:
            stb = self._io.read_stb()
            fatal_init = _check_salvage_stb(stb)
            if fatal_init is not None:
                return fatal_init
            if not (stb & 1):
                observed_nub = 0
                term_empty = _check_salvage_terminal_error(stb, buf_empty=True)
                if term_empty is not None:
                    return term_empty
                return _AbortReadbackResult(
                    raw_text="",
                    expected_nub=0,
                    readback_ok=True,
                    buffer_empty_confirmed=True,
                    raw_bytes=b"",
                    instrument_errors=err_codes_seen,
                )
            nub_str = self._io.query(fc.cmd_query_nub()).strip()
            try:
                nub = int(nub_str)
            except ValueError:
                return _AbortReadbackResult(
                    raw_text="",
                    expected_nub=None,
                    readback_ok=False,
                    buffer_empty_confirmed=False,
                    readback_error=f"Invalid NUB? response during abort readback: {nub_str!r}",
                )
            observed_nub = nub
            if nub < 0 or nub > _MAX_EXPECTED_NUB:
                return _AbortReadbackResult(
                    raw_text="",
                    expected_nub=nub,
                    readback_ok=False,
                    buffer_empty_confirmed=False,
                    readback_error=f"Out-of-range NUB? response during abort readback: {nub}",
                )
            if nub == 0:
                stb_after = self._io.read_stb()
                fatal_zero = _check_salvage_stb(stb_after)
                if fatal_zero is not None:
                    return fatal_zero
                if stb_after & 1:
                    self._io.write(fc.cmd_clear_buffer())
                    return _AbortReadbackResult(
                        raw_text="",
                        expected_nub=0,
                        readback_ok=False,
                        buffer_empty_confirmed=False,
                        readback_error=(
                            "NUB?=0 disagreed with output buffer: "
                            f"STB Data Ready bit remained set (STB={stb_after})"
                        ),
                    )
                term_zero = _check_salvage_terminal_error(stb_after, buf_empty=True)
                if term_zero is not None:
                    return term_zero
                return _AbortReadbackResult(
                    raw_text="",
                    expected_nub=0,
                    readback_ok=True,
                    buffer_empty_confirmed=True,
                    raw_bytes=b"",
                    instrument_errors=err_codes_seen,
                )
            if schema.fmt in FMT_COMMA_TERMINATED:
                byte_count = expected_ascii_byte_count(
                    schema.fmt, nub, include_trailing_comma=True
                )
                payload_bytes = self._io.read_bytes(byte_count, break_on_termchar=False)
                collected_raw.extend(payload_bytes)
                raw = payload_bytes.decode("ascii", errors="replace")
                if not raw.endswith(","):
                    stb_miss = self._io.read_stb()
                    fatal_miss = _check_salvage_stb(stb_miss)
                    if fatal_miss is not None:
                        return fatal_miss
                    if stb_miss & 1:
                        self._io.write(fc.cmd_clear_buffer())
                    return _AbortReadbackResult(
                        raw_text=raw,
                        expected_nub=nub,
                        readback_ok=False,
                        buffer_empty_confirmed=False,
                        readback_error=(
                            f"Comma-terminated FMT {schema.fmt} abort readback missing trailing "
                            f"comma terminator for NUB?={nub}"
                        ),
                        raw_bytes=bytes(collected_raw),
                    )
            else:
                min_bytes = expected_ascii_byte_count(
                    schema.fmt, nub, include_trailing_comma=False
                )
                payload_bytes = self._io.read_bytes(min_bytes, break_on_termchar=True)
                collected_raw.extend(payload_bytes)
                raw = payload_bytes.decode("ascii", errors="replace")

            last_stb = self._io.read_stb()
            fatal_post = _check_salvage_stb(last_stb)
            if fatal_post is not None:
                return fatal_post
            if last_stb & 1:
                rem_nub_raw = self._io.query(fc.cmd_query_nub()).strip()
                try:
                    rem_nub = int(rem_nub_raw)
                except ValueError:
                    rem_nub = -1
                unread_non_terminator = rem_nub != 0
                if not unread_non_terminator:
                    if schema.fmt in FMT_COMMA_TERMINATED:
                        unread_non_terminator = True
                    else:
                        # On FMT 1/11/21 only an empty buffer, optional trailing comma, and/or
                        # CR/LF line ending (leaving STB&1 == 0) is permissible after N tokens.
                        saw_comma = False
                        for _ in range(3):
                            last_stb = self._io.read_stb()
                            fatal_drain = _check_salvage_stb(last_stb)
                            if fatal_drain is not None:
                                return fatal_drain
                            if not (last_stb & 1):
                                break
                            tail = self._io.read_bytes(1, break_on_termchar=True)
                            collected_raw.extend(tail)
                            if tail == b"," and not saw_comma:
                                saw_comma = True
                                continue
                            if tail in (b"\r", b"\n"):
                                saw_comma = True  # Comma must precede CR/LF, never follow it.
                                continue
                            unread_non_terminator = True
                            break
                        if not unread_non_terminator:
                            last_stb = self._io.read_stb()
                            fatal_drain_end = _check_salvage_stb(last_stb)
                            if fatal_drain_end is not None:
                                return fatal_drain_end
                            if last_stb & 1:
                                unread_non_terminator = True
                if unread_non_terminator:
                    self._io.write(fc.cmd_clear_buffer())
                    raw_all = bytes(collected_raw)
                    return _AbortReadbackResult(
                        raw_text=raw_all.decode("ascii", errors="replace"),
                        expected_nub=nub,
                        readback_ok=False,
                        buffer_empty_confirmed=False,
                        readback_error=(
                            f"NUB?={nub} disagreed with output buffer: unread data remained after "
                            f"counted read (remaining NUB?={rem_nub_raw!r})"
                        ),
                        raw_bytes=raw_all,
                    )

            term_payload = _check_salvage_terminal_error(last_stb, buf_empty=False)
            if term_payload is not None:
                return term_payload

            if not raw.strip():
                raw_all = bytes(collected_raw)
                return _AbortReadbackResult(
                    raw_text="",
                    expected_nub=nub,
                    readback_ok=False,
                    buffer_empty_confirmed=False,
                    readback_error=f"Empty readback despite NUB?={nub}",
                    raw_bytes=raw_all if raw_all else None,
                )
            full_wire_bytes = bytes(collected_raw)
            return _AbortReadbackResult(
                raw_text=full_wire_bytes.decode("ascii", errors="replace"),
                expected_nub=nub,
                readback_ok=True,
                buffer_empty_confirmed=False,
                raw_bytes=full_wire_bytes,
                instrument_errors=err_codes_seen,
            )
        except Exception as exc:
            _invalidate_unresolved()
            self._deferred_shutdown_logs.append(
                (logging.WARNING, "Unable to salvage partial buffer after abort: %s", (exc,))
            )
            preserved_bytes = bytes(collected_raw) if collected_raw else None
            preserved_text = (
                preserved_bytes.decode("ascii", errors="replace")
                if preserved_bytes is not None
                else ""
            )
            return _AbortReadbackResult(
                raw_text=preserved_text,
                expected_nub=observed_nub,
                readback_ok=False,
                buffer_empty_confirmed=False,
                readback_error=str(exc),
                raw_bytes=preserved_bytes,
                fatal_reason="post_read_error",
            )

    @staticmethod
    def extract_transition_faults(report: ShutdownReport) -> list[str]:
        """Return transition-safety faults that remain relevant even after later OFF."""
        faults: list[str] = list(report.transition_errors)
        pre_zero_ran = (
            "PRE_ZERO" in report.steps_executed
            or "PRE_ZERO_FAILED" in report.steps_executed
        )
        for err in report.errors:
            if (
                err.startswith("Pre-IN compliant zeroing")
                or err.startswith("Shutdown ERR? nonzero codes:")
                or (pre_zero_ran and err.startswith("ERR? query failed during shutdown:"))
                or err.startswith("IN failed:")
                or err.startswith("IN retry failed:")
                or "Active sweep interrupt" in err
                or "Device Clear failed" in err
            ):
                faults.append(err)
        return list(dict.fromkeys(faults))

    def is_disconnect_verified_report(self, report: ShutdownReport) -> bool:
        """Return True iff non-transition disconnect and OFF verification succeeded."""
        if report.disconnect_verified is not None:
            return bool(report.disconnect_verified)
        inv = self._current_session_inventory()
        check_lop = True if inv is None else inv.supports_lop_query
        check_wz = True if inv is None else inv.supports_wz_query
        pre_zero_errs = {
            e for e in report.errors if e.startswith("Pre-IN compliant zeroing")
        }
        non_pre_zero_errors = [
            e
            for e in report.errors
            if e not in pre_zero_errs
            and not e.startswith("Prior active sweep interrupt Device Clear failed")
        ]
        return (
            len(non_pre_zero_errors) == 0
            and (("IN" in report.steps_executed) or ("IN(retry)" in report.steps_executed))
            and ("CL" in report.steps_executed)
            and ("CM 0" in report.steps_executed)
            and ("ERR?" in report.steps_executed)
            and (report.err_response is not None)
            and (
                not check_lop
                or ("LOP?" in report.steps_executed and report.lop_response is not None)
            )
            and (
                not check_wz
                or ("WZ?" in report.steps_executed and report.wz_response is not None)
            )
        )

    def verified_safe_shutdown(self, reason: str) -> ShutdownReport:
        """Zero outputs (`IN`), disconnect switches (`CL`), and verify `LOP?` + `WZ?`.

        Updates `self.safety_latch` to SAFE only if shutdown verification passes,
        otherwise latches UNKNOWN_OUTPUT_STATE. Tolerates SIGINT / KeyboardInterrupt
        during execution so electrical disconnect and latch verification complete before
        interrupts unwind, and defers diagnostic logging until after electrical shutdown.
        """
        self._assert_run_lease_owner("verified_safe_shutdown")
        self._armed_session_generation = None
        self._armed_source_spec = None
        defer_side_effects = self._deferred_shutdown_depth > 0
        flush_logs = not defer_side_effects
        reraise_interrupt = not defer_side_effects
        self._last_shutdown_interrupted = None
        self._last_shutdown_sigint_state = None
        synthetic_ki: KeyboardInterrupt | None = None
        report: ShutdownReport | None = None

        def _note_ki(ki: KeyboardInterrupt) -> None:
            nonlocal synthetic_ki
            if synthetic_ki is None:
                synthetic_ki = ki

        def _run_step_with_ki_retry(fn: Callable[[], Any]) -> Any:
            try:
                return fn()
            except KeyboardInterrupt as ki:
                _note_ki(ki)
                return fn()

        cur_gen = (self.session.session_generation, self._energization_generation)
        abort_this_op = (
            self._last_abort_latency_s is not None
            and self._last_abort_session_generation == self.session.session_generation
            and self._last_abort_energization_generation == self._energization_generation
        )
        abort_dcl_requested_this_op = abort_this_op and self._last_abort_escalated
        abort_dcl_succeeded_this_op = (
            abort_dcl_requested_this_op and self._last_abort_dcl_succeeded
        )
        prior_failed_attempts = tuple(dict(a) for a in self._op_failed_shutdown_attempts)
        prior_ever_escalated = bool(self._op_abort_ever_escalated)
        prior_saw_pre_zero_failed = bool(self._op_saw_pre_zero_failed)
        extra_prior_trans: list[str] = list(
            dict.fromkeys((*self._op_abort_failures, *self._op_transition_errors))
        )
        for att in prior_failed_attempts:
            att_steps = att.get("steps_executed") or ()
            if isinstance(att_steps, (list, tuple)) and "PRE_ZERO_FAILED" in att_steps:
                prior_saw_pre_zero_failed = True
            att_trans = att.get("transition_errors") or ()
            if isinstance(att_trans, (list, tuple)) and att_trans:
                for msg in att_trans:
                    s_msg = str(msg)
                    if s_msg not in extra_prior_trans:
                        extra_prior_trans.append(s_msg)
            elif isinstance(att_steps, (list, tuple)) and (
                "PRE_ZERO_FAILED" in att_steps or "DCL_FAILED" in att_steps
            ):
                att_errs = att.get("errors") or ()
                if isinstance(att_errs, (list, tuple)) and att_errs:
                    for msg in att_errs:
                        s_msg = str(msg)
                        if s_msg not in extra_prior_trans:
                            extra_prior_trans.append(s_msg)
                else:
                    fallback_msg = (
                        "Prior shutdown attempt recorded transition failure in steps "
                        f"{list(att_steps)}"
                    )
                    if fallback_msg not in extra_prior_trans:
                        extra_prior_trans.append(fallback_msg)
        prior_trans_faults = tuple(extra_prior_trans)

        try:
            with _defer_sigint_during_shutdown() as sigint_state:
                if not self.session.is_open:
                    unsafe_closed = (
                        self._outputs_may_be_energized
                        or self._acquisition_active
                        or self._session_unconfirmed_shutdown is not None
                        or self._no_reset_unexpected_output
                        or self._external_io_seen
                    )
                    latch_safe = False
                    if not unsafe_closed:
                        try:
                            latch_safe = self.safety_latch.state == SafetyState.SAFE
                        except Exception:
                            latch_safe = False
                    if not unsafe_closed and latch_safe:
                        self._channel_programmed_state.clear()
                        self._channel_programmed_full_state.clear()
                        self._channel_attempted_nonzero.clear()
                        report = ShutdownReport(
                            confirmed_safe=False,
                            reason="not_attempted",
                            steps_executed=(),
                            errors=(
                                f"Safe shutdown ({reason}) not attempted: "
                                "instrument session is not open",
                            ),
                            abort_escalated_to_device_clear=False,
                            abort_latency_s=None,
                            disconnect_verified=False,
                            transition_errors=(),
                            failed_attempts=prior_failed_attempts,
                        )
                    else:
                        if self.session.session_generation > 0:
                            try:
                                self._sync_session_latch_identity()
                            except Exception:
                                pass
                        self._outputs_may_be_energized = False
                        self._acquisition_active = False
                        self._unresolved_operation = False
                        self._channel_programmed_state.clear()
                        self._channel_programmed_full_state.clear()
                        self._channel_attempted_nonzero.clear()
                        self._channel_attempted_min_icomp.clear()
                        closed_trans = tuple(
                            dict.fromkeys((*prior_trans_faults, *self._op_transition_errors))
                        )
                        closed_errs = tuple(
                            dict.fromkeys(
                                (
                                    "Instrument session closed while outputs may be energized",
                                    *closed_trans,
                                )
                            )
                        )
                        report = ShutdownReport(
                            confirmed_safe=False,
                            reason=reason,
                            errors=closed_errs,
                            abort_escalated_to_device_clear=bool(
                                abort_dcl_requested_this_op or prior_ever_escalated
                            ),
                            abort_latency_s=(
                                self._last_abort_latency_s if abort_this_op else None
                            ),
                            disconnect_verified=False,
                            transition_errors=closed_trans,
                            failed_attempts=prior_failed_attempts,
                        )
                        self._session_unconfirmed_shutdown = report
                        self._session_unconfirmed_latch_persisted = False
                        try:
                            _run_step_with_ki_retry(
                                lambda: self.safety_latch.record_shutdown(
                                    report, defer_log=self._deferred_shutdown_logs
                                )
                            )
                        except Exception as latch_exc:
                            failed_rep = self._resolve_latch_failure_report(report, latch_exc)
                            self._op_failed_shutdown_attempts.append(
                                self._failed_attempt_from_report(failed_rep)
                            )
                            self._session_unconfirmed_shutdown = failed_rep
                            self._session_unconfirmed_latch_persisted = False
                            raise
                        except KeyboardInterrupt as ki:
                            _note_ki(ki)
                            ki_msg = f"Latch interrupted: {ki}"
                            failed_rep = annotate_shutdown_report_latch_error(
                                report,
                                ki_msg,
                                raw_latch_error=ki_msg,
                            )
                            self.safety_latch.record_unpersisted_shutdown_failure(
                                failed_rep, reason=ki_msg
                            )
                            report = failed_rep
                            self._op_failed_shutdown_attempts.append(
                                self._failed_attempt_from_report(failed_rep)
                            )
                            self._session_unconfirmed_shutdown = failed_rep
                            self._session_unconfirmed_latch_persisted = False
                        else:
                            self._op_failed_shutdown_attempts.append(
                                self._failed_attempt_from_report(report)
                            )
                            self._session_unconfirmed_latch_persisted = True
                else:
                    steps: list[str] = []
                    errors: list[str] = []
                    transition_errors: list[str] = []
                    lop_resp: str | None = None
                    wz_resp: str | None = None
                    err_resp: str | None = None

                    if self._acquisition_active:
                        prev_in_sd = self._in_verified_safe_shutdown
                        self._in_verified_safe_shutdown = True
                        try:
                            _run_step_with_ki_retry(self._interrupt_active_operation)
                        except KeyboardInterrupt as ki:
                            _note_ki(ki)
                            self._acquisition_active = False
                            msg = f"Active sweep interrupt interrupted: {ki}"
                            errors.append(msg)
                            transition_errors.append(msg)
                            self._deferred_shutdown_logs.append(
                                (logging.WARNING, "Active sweep interrupt interrupted: %s", (ki,))
                            )
                        except Exception as exc:
                            self._acquisition_active = False
                            msg = f"Active sweep interrupt failed: {exc}"
                            errors.append(msg)
                            transition_errors.append(msg)
                            self._deferred_shutdown_logs.append(
                                (
                                    logging.WARNING,
                                    "Active sweep interrupt raised unexpected error: %s",
                                    (exc,),
                                )
                            )
                        else:
                            if self._last_abort_escalated:
                                steps.append(
                                    "DCL" if self._last_abort_dcl_succeeded else "DCL_FAILED"
                                )
                                if not self._last_abort_dcl_succeeded:
                                    msg = "Active sweep interrupt DCL failed"
                                    errors.append(msg)
                                    transition_errors.append(msg)
                            elif self._last_abort_command_ack:
                                steps.append("AB")
                            else:
                                msg = "Active sweep interrupt failed without confirmation"
                                errors.append(msg)
                                transition_errors.append(msg)
                            if self._last_abort_fatal_stb_errors:
                                for fatal_err in self._last_abort_fatal_stb_errors:
                                    errors.append(fatal_err)
                                    transition_errors.append(fatal_err)
                        finally:
                            self._in_verified_safe_shutdown = prev_in_sd

                        # Recompute operation-scoped flags after _interrupt_active_operation().
                        abort_this_op = (
                            self._last_abort_latency_s is not None
                            and self._last_abort_session_generation
                            == self.session.session_generation
                            and self._last_abort_energization_generation
                            == self._energization_generation
                        )
                        abort_dcl_requested_this_op = abort_this_op and self._last_abort_escalated
                        abort_dcl_succeeded_this_op = (
                            abort_dcl_requested_this_op and self._last_abort_dcl_succeeded
                        )
                    elif abort_this_op and self._abort_faults_consumed_gen != cur_gen:
                        if abort_dcl_requested_this_op and not abort_dcl_succeeded_this_op:
                            msg = (
                                "Prior active sweep interrupt Device Clear failed; "
                                "transition state uncertain"
                            )
                            errors.append(msg)
                            transition_errors.append(msg)
                        if self._last_abort_fatal_stb_errors:
                            for fatal_err in self._last_abort_fatal_stb_errors:
                                errors.append(fatal_err)
                                transition_errors.append(fatal_err)

                    try:
                        _run_step_with_ki_retry(
                            lambda: self.session.set_deadline_s(self.timeouts.shutdown_s)
                        )
                    except KeyboardInterrupt as ki:
                        _note_ki(ki)
                        errors.append(f"Failed to set shutdown deadline: {ki}")
                    except Exception as exc:
                        errors.append(f"Failed to set shutdown deadline: {exc}")

                    cur_gen_open = (self.session.session_generation, self._energization_generation)
                    inv = self._current_session_inventory()
                    check_lop = True if inv is None else inv.supports_lop_query
                    check_wz = True if inv is None else inv.supports_wz_query
                    nonzero_entries: list[tuple[int, int, float, float]] = []
                    for slot in set(self._channel_programmed_state) | set(
                        self._channel_attempted_nonzero
                    ):
                        acc = self._channel_programmed_state.get(slot)
                        att = self._channel_attempted_nonzero.get(slot)
                        if not ((acc is not None and acc[1] != 0.0) or att is not None):
                            continue
                        sort_v = max(
                            abs(acc[1]) if acc is not None else 0.0,
                            abs(att[1]) if att is not None else 0.0,
                        )
                        use_rng, use_ic = self._select_pre_zero_range_and_icomp(
                            slot,
                            inv,
                            acc,
                            att,
                            self._channel_attempted_min_icomp.get(slot),
                        )
                        nonzero_entries.append((slot, use_rng, sort_v, use_ic))
                    nonzero_tracked = sorted(
                        nonzero_entries,
                        key=lambda item: (-abs(item[2]), item[0]),
                    )
                    if (
                        nonzero_tracked
                        and not abort_dcl_succeeded_this_op
                        and self._cl_attempted_gen != cur_gen_open
                    ):
                        steps.append("PRE_ZERO")
                        pre_zero_deadline = time.monotonic() + self.timeouts.shutdown_s
                        pre_zero_failed_recorded = False
                        for idx, (z_slot, z_rng, _z_v, z_icomp) in enumerate(nonzero_tracked):
                            if idx > 0 and time.monotonic() >= pre_zero_deadline:
                                if not pre_zero_failed_recorded:
                                    steps.append("PRE_ZERO_FAILED")
                                    pre_zero_failed_recorded = True
                                rem_slots = ", ".join(
                                    str(item[0]) for item in nonzero_tracked[idx:]
                                )
                                msg = (
                                    "Pre-IN compliant zeroing timed out before "
                                    f"slot(s) {rem_slots}"
                                )
                                errors.append(msg)
                                transition_errors.append(msg)
                                break
                            try:
                                _run_step_with_ki_retry(
                                    lambda s=z_slot, r=z_rng, ic=z_icomp: self._io.write(
                                        fc.cmd_force_voltage(
                                            channel=s,
                                            v_range=r,
                                            voltage=0.0,
                                            icomp=ic,
                                        )
                                    )
                                )
                            except KeyboardInterrupt as ki:
                                _note_ki(ki)
                                if not pre_zero_failed_recorded:
                                    steps.append("PRE_ZERO_FAILED")
                                    pre_zero_failed_recorded = True
                                msg = (
                                    f"Pre-IN compliant zeroing interrupted on slot {z_slot}: {ki}"
                                )
                                errors.append(msg)
                                transition_errors.append(msg)
                                self._deferred_shutdown_logs.append(
                                    (
                                        logging.WARNING,
                                        "Pre-IN compliant zeroing interrupted on slot %s (%s); "
                                        "continuing with remaining slots / emergency IN+CL",
                                        (z_slot, ki),
                                    )
                                )
                            except Exception as zero_exc:
                                if not pre_zero_failed_recorded:
                                    steps.append("PRE_ZERO_FAILED")
                                    pre_zero_failed_recorded = True
                                msg = (
                                    f"Pre-IN compliant zeroing failed on slot {z_slot}: {zero_exc}"
                                )
                                errors.append(msg)
                                transition_errors.append(msg)
                                self._deferred_shutdown_logs.append(
                                    (
                                        logging.WARNING,
                                        "Pre-IN compliant zeroing failed on slot %s (%s); "
                                        "continuing with remaining slots / emergency IN+CL",
                                        (z_slot, zero_exc),
                                    )
                                )

                    try:
                        _run_step_with_ki_retry(lambda: self._io.write(fc.cmd_zero_outputs()))
                        steps.append("IN")
                    except (Exception, KeyboardInterrupt) as exc:
                        if isinstance(exc, KeyboardInterrupt):
                            _note_ki(exc)
                        in_msg = f"IN failed: {exc}; attempting Device Clear + CL"
                        errors.append(in_msg)
                        transition_errors.append(in_msg)
                        try:
                            _run_step_with_ki_retry(self._internal_device_clear)
                            steps.append("DCL")
                            _run_step_with_ki_retry(
                                lambda: self._io.write(fc.cmd_zero_outputs())
                            )
                            steps.append("IN(retry)")
                        except (Exception, KeyboardInterrupt) as retry_exc:
                            if isinstance(retry_exc, KeyboardInterrupt):
                                _note_ki(retry_exc)
                            retry_msg = f"IN retry failed: {retry_exc}"
                            errors.append(retry_msg)
                            transition_errors.append(retry_msg)

                    try:
                        # Bare CL has no high-voltage restriction (E5260-90010 p. 4-43).
                        _run_step_with_ki_retry(
                            lambda: self._io.write(fc.cmd_disable_channels())
                        )
                        steps.append("CL")
                        self._cl_attempted_gen = cur_gen_open
                    except (Exception, KeyboardInterrupt) as exc:
                        if isinstance(exc, KeyboardInterrupt):
                            _note_ki(exc)
                        errors.append(f"CL failed: {exc}")

                    try:
                        # E5260-90010 pp. 2-42 & 4-44: Device Clear / *RST restores auto-cal ON;
                        # disable it before returning so a DUT is never exposed to 30-min cal.
                        _run_step_with_ki_retry(
                            lambda: self._io.write(fc.cmd_auto_calibration(False))
                        )
                        steps.append("CM 0")
                    except (Exception, KeyboardInterrupt) as exc:
                        if isinstance(exc, KeyboardInterrupt):
                            _note_ki(exc)
                        errors.append(f"CM 0 failed: {exc}")

                    detected_model = inv.model if inv is not None else None
                    if (
                        detected_model is None
                        and self.family == InstrumentFamily.E5270B
                        and check_lop
                    ):
                        try:
                            raw_idn = _run_step_with_ki_retry(
                                lambda: self._io.query(fc.cmd_idn()).strip()
                            )
                            steps.append("*IDN?")
                            model_candidate, idn_err = _check_idn_e5270_model_error(raw_idn)
                            if model_candidate is not None:
                                detected_model = model_candidate
                            elif idn_err is not None:
                                errors.append(idn_err)
                        except (Exception, KeyboardInterrupt) as exc:
                            if isinstance(exc, KeyboardInterrupt):
                                _note_ki(exc)
                            errors.append(f"Shutdown *IDN? model identification failed: {exc}")

                    expected_lop_slots = expected_slots_for_mainframe(
                        self.family, detected_model or ""
                    )

                    if check_lop:
                        try:
                            lop_resp = _run_step_with_ki_retry(
                                lambda: self._io.query(fc.cmd_query_lop()).strip()
                            )
                            steps.append("LOP?")
                            lop_err = _check_lop_off_error(lop_resp, expected_lop_slots)
                            if lop_err is not None:
                                errors.append(lop_err)
                        except (Exception, KeyboardInterrupt) as exc:
                            if isinstance(exc, KeyboardInterrupt):
                                _note_ki(exc)
                            errors.append(f"LOP? verification failed: {exc}")

                    if check_wz:
                        try:
                            wz_resp = _run_step_with_ki_retry(
                                lambda: self._io.query(fc.cmd_query_wz(2.0)).strip()
                            )
                            steps.append("WZ?")
                            if wz_resp != "0":
                                errors.append(f"WZ? reported non-zero voltage state: {wz_resp!r}")
                        except (Exception, KeyboardInterrupt) as exc:
                            if isinstance(exc, KeyboardInterrupt):
                                _note_ki(exc)
                            errors.append(f"WZ? verification failed: {exc}")

                    try:
                        err_resp = _run_step_with_ki_retry(
                            lambda: self._io.query(fc.cmd_query_error(0)).strip()
                        )
                        steps.append("ERR?")
                        err_codes = _parse_error_query_response(err_resp, mode=0)
                        nonzero_err = [c for c in err_codes if c not in (0, 227)]
                        if nonzero_err:
                            err_msg = f"Shutdown ERR? nonzero codes: {nonzero_err}"
                            errors.append(err_msg)
                            transition_errors.append(err_msg)
                    except (Exception, KeyboardInterrupt) as exc:
                        if isinstance(exc, KeyboardInterrupt):
                            _note_ki(exc)
                        q_msg = f"ERR? query failed during shutdown: {exc}"
                        errors.append(q_msg)
                        if "PRE_ZERO" in steps or "PRE_ZERO_FAILED" in steps:
                            transition_errors.append(q_msg)

                    self._outputs_may_be_energized = False
                    abort_fatal_errs = (
                        set(self._last_abort_fatal_stb_errors) if abort_this_op else set()
                    )
                    non_pre_zero_errors = [
                        e
                        for e in errors
                        if not e.startswith("Pre-IN compliant zeroing")
                        and not e.startswith("Prior active sweep interrupt Device Clear failed")
                        and e not in abort_fatal_errs
                    ]
                    disconnect_verified = (
                        len(non_pre_zero_errors) == 0
                        and (("IN" in steps) or ("IN(retry)" in steps))
                        and ("CL" in steps)
                        and ("CM 0" in steps)
                        and ("ERR?" in steps)
                        and (err_resp is not None)
                        and (not check_lop or ("LOP?" in steps and lop_resp is not None))
                        and (not check_wz or ("WZ?" in steps and wz_resp is not None))
                    )
                    if disconnect_verified:
                        self._acquisition_active = False
                        self._unresolved_operation = False
                        self._channel_programmed_state.clear()
                        self._channel_programmed_full_state.clear()
                        self._channel_attempted_nonzero.clear()
                        self._channel_attempted_min_icomp.clear()
                        self._cl_attempted_gen = None
                    if prior_saw_pre_zero_failed and "PRE_ZERO_FAILED" not in steps:
                        steps.append("PRE_ZERO_FAILED")
                    combined_trans = list(prior_trans_faults)
                    for t_err in transition_errors:
                        if t_err not in combined_trans:
                            combined_trans.append(t_err)
                    combined_errors = list(combined_trans)
                    for err_item in errors:
                        if err_item not in combined_errors:
                            combined_errors.append(err_item)
                    dedup_trans = tuple(combined_trans)
                    dedup_errors = tuple(combined_errors)
                    confirmed = (
                        len(dedup_errors) == 0
                        and len(dedup_trans) == 0
                        and disconnect_verified
                    )
                    report = ShutdownReport(
                        confirmed_safe=confirmed,
                        reason=reason,
                        steps_executed=tuple(steps),
                        lop_response=lop_resp,
                        wz_response=wz_resp,
                        err_response=err_resp,
                        errors=dedup_errors,
                        abort_escalated_to_device_clear=bool(
                            abort_dcl_requested_this_op
                            or prior_ever_escalated
                            or self._op_abort_ever_escalated
                        ),
                        abort_latency_s=(
                            self._last_abort_latency_s if abort_this_op else None
                        ),
                        disconnect_verified=disconnect_verified,
                        transition_errors=dedup_trans,
                        failed_attempts=prior_failed_attempts,
                    )
                    def _record_op_failure_history(rep: ShutdownReport) -> None:
                        self._op_failed_shutdown_attempts.append(
                            self._failed_attempt_from_report(rep)
                        )
                        for t_err in self.extract_transition_faults(rep):
                            if t_err not in self._op_transition_errors:
                                self._op_transition_errors.append(t_err)
                        if "PRE_ZERO_FAILED" in rep.steps_executed:
                            self._op_saw_pre_zero_failed = True
                        if rep.abort_escalated_to_device_clear:
                            self._op_abort_ever_escalated = True

                    self._session_unconfirmed_latch_persisted = False
                    if not confirmed:
                        self._session_unconfirmed_shutdown = report
                    try:
                        _run_step_with_ki_retry(self._sync_session_latch_identity)
                        _run_step_with_ki_retry(
                            lambda: self.safety_latch.record_shutdown(
                                report, defer_log=self._deferred_shutdown_logs
                            )
                        )
                    except Exception as latch_exc:
                        failed_rep = self._resolve_latch_failure_report(report, latch_exc)
                        self._session_unconfirmed_shutdown = failed_rep
                        self._session_unconfirmed_latch_persisted = False
                        _record_op_failure_history(failed_rep)
                        raise
                    except KeyboardInterrupt as ki:
                        _note_ki(ki)
                        ki_msg = f"Latch interrupted: {ki}"
                        failed_rep = annotate_shutdown_report_latch_error(
                            report,
                            ki_msg,
                            raw_latch_error=ki_msg,
                        )
                        self.safety_latch.record_unpersisted_shutdown_failure(
                            failed_rep, reason=ki_msg
                        )
                        report = failed_rep
                        self._session_unconfirmed_shutdown = failed_rep
                        self._session_unconfirmed_latch_persisted = False
                        _record_op_failure_history(failed_rep)
                    else:
                        if confirmed:
                            self._session_unconfirmed_shutdown = None
                            self._session_unconfirmed_latch_persisted = False
                            self._no_reset_unexpected_output = False
                            self._external_io_seen = False
                            # Retire operation history only after latch persistence succeeds so a
                            # SafetyLatchError never drops prior transition history.
                            self._abort_faults_consumed_gen = cur_gen_open
                            self._reset_operation_shutdown_history()
                        elif disconnect_verified:
                            # Preserve transition-fault UNKNOWN_OUTPUT_STATE on latch & session.
                            self._session_unconfirmed_shutdown = report
                            self._session_unconfirmed_latch_persisted = True
                            self._abort_faults_consumed_gen = cur_gen_open
                            self._reset_operation_shutdown_history()
                        else:
                            self._session_unconfirmed_shutdown = report
                            self._session_unconfirmed_latch_persisted = True
                            _record_op_failure_history(report)

            if sigint_state.received:
                self._last_shutdown_sigint_state = sigint_state

            if synthetic_ki is not None:
                self._last_shutdown_interrupted = synthetic_ki
            elif sigint_state.received and sigint_state.is_default_handler:
                disconnect_note = (
                    "electrical disconnect completed"
                    if (report is not None and report.confirmed_safe)
                    else "electrical disconnect was NOT verified"
                )
                self._last_shutdown_interrupted = KeyboardInterrupt(
                    f"SIGINT received during verified_safe_shutdown; {disconnect_note}"
                )
        finally:
            if flush_logs:
                self._flush_deferred_logs()

        assert report is not None
        if reraise_interrupt and not sigint_state.nested:
            if self._last_shutdown_interrupted is not None:
                inter_exc = self._last_shutdown_interrupted
                self._last_shutdown_interrupted = None
                self._last_shutdown_sigint_state = None
                attach_exception_note(
                    inter_exc,
                    "SIGINT/KeyboardInterrupt occurred during verified_safe_shutdown; "
                    f"confirmed_safe={report.confirmed_safe}",
                )
                try:
                    setattr(inter_exc, "shutdown_report", report)
                except Exception:
                    pass
                raise inter_exc
            if sigint_state.received and not sigint_state.is_default_handler:
                self._last_shutdown_sigint_state = None
                try:
                    sigint_state.replay_deferred()
                except BaseException as sig_exc:
                    self._last_shutdown_interrupted = None
                    self._last_shutdown_sigint_state = None
                    attach_exception_note(
                        sig_exc,
                        "SIGINT/KeyboardInterrupt occurred during verified_safe_shutdown; "
                        f"confirmed_safe={report.confirmed_safe}",
                    )
                    try:
                        setattr(sig_exc, "shutdown_report", report)
                    except Exception:
                        pass
                    raise
        return report

    def __enter__(self) -> SMUInstrumentBackend:
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        active_exc: BaseException | None = exc_val
        exit_to_raise: BaseException | None = None
        exit_logs: list[tuple[int, str, tuple[Any, ...]]] = []
        exit_sigint_received = False
        exit_synthetic_ki: KeyboardInterrupt | None = None
        exit_shutdown_interrupted: BaseException | None = None
        exit_need_shutdown = False
        exit_latch_read_exc: Exception | None = None
        exit_latch_state: SafetyState | None = None
        exit_shutdown_report: ShutdownReport | None = None
        close_errors: tuple[str, ...] = ()

        try:
            with _defer_sigint_during_shutdown() as exit_sigint:
                try:
                    no_reset_latched = (
                        self._no_reset_unexpected_output
                        and not self._outputs_may_be_energized
                        and not self._acquisition_active
                    )
                    already_disconnected_unconfirmed = (
                        not self._outputs_may_be_energized
                        and not self._acquisition_active
                        and not self._unresolved_operation
                        and self._session_unconfirmed_shutdown is not None
                        and self._session_unconfirmed_latch_persisted
                        and self.is_disconnect_verified_report(self._session_unconfirmed_shutdown)
                        and not no_reset_latched
                    )
                    need_shutdown = (
                        self._outputs_may_be_energized
                        or self._acquisition_active
                        or self._unresolved_operation
                        or (
                            self._session_unconfirmed_shutdown is not None
                            and self._session_had_stimulus_or_mutation
                            and not no_reset_latched
                            and not already_disconnected_unconfirmed
                        )
                    )
                    latch_read_exc: Exception | None = None
                    if no_reset_latched:
                        exit_latch_state = self.safety_latch.in_memory_state
                        exit_shutdown_report = self._session_unconfirmed_shutdown
                        msg_nr = (
                            "Session detected unexpected/unverified output state without reset; "
                            "UNKNOWN_OUTPUT_STATE remains latched requiring verified recovery"
                        )
                        if exc_type is None:
                            err_sd = ShutdownError(
                                msg_nr,
                                shutdown_report=self._session_unconfirmed_shutdown,
                            )
                            exit_to_raise = err_sd
                            active_exc = err_sd
                        else:
                            exit_logs.append((logging.CRITICAL, "%s", (msg_nr,)))
                            if exc_val is not None:
                                attach_exception_note(exc_val, msg_nr)
                                try:
                                    setattr(
                                        exc_val,
                                        "shutdown_report",
                                        self._session_unconfirmed_shutdown,
                                    )
                                except Exception:
                                    pass
                    elif already_disconnected_unconfirmed:
                        exit_latch_state = self.safety_latch.in_memory_state
                        sd_existing = self._session_unconfirmed_shutdown
                        exit_shutdown_report = sd_existing
                        assert sd_existing is not None
                        detail = "; ".join(sd_existing.errors) or sd_existing.reason
                        msg_dc = (
                            "Hardware disconnect was verified, but prior transition faults remain "
                            "unconfirmed (UNKNOWN_OUTPUT_STATE requires explicit verified "
                            f"recovery): {detail}"
                        )
                        if exc_type is None:
                            err_sd = ShutdownError(msg_dc, shutdown_report=sd_existing)
                            exit_to_raise = err_sd
                            active_exc = err_sd
                        else:
                            exit_logs.append((logging.CRITICAL, "%s", (msg_dc,)))
                            if exc_val is not None:
                                attach_exception_note(exc_val, msg_dc)
                                try:
                                    setattr(exc_val, "shutdown_report", sd_existing)
                                except Exception:
                                    pass
                    elif not need_shutdown:
                        try:
                            exit_latch_state = self.safety_latch.snapshot().state
                            need_shutdown = exit_latch_state == SafetyState.ENERGIZED
                        except KeyboardInterrupt as ki:
                            exit_synthetic_ki = ki
                            need_shutdown = self.session.is_open
                        except Exception as exc:
                            latch_read_exc = exc
                            need_shutdown = self.session.is_open
                    exit_need_shutdown = need_shutdown
                    exit_latch_read_exc = latch_read_exc
                    if need_shutdown:
                        sd_reason = (
                            "context manager exit"
                            if latch_read_exc is None
                            else "latch_read_error"
                        )
                        report: ShutdownReport | None = None
                        sd_failed = False
                        try:
                            with self._deferred_shutdown_scope():
                                report = self.verified_safe_shutdown(sd_reason)
                            exit_shutdown_report = report
                        except Exception as sd_exc:
                            sd_failed = True
                            exit_shutdown_report = (
                                getattr(sd_exc, "shutdown_report", None)
                                or self._session_unconfirmed_shutdown
                            )
                            if exc_type is None:
                                exit_to_raise = sd_exc
                                active_exc = sd_exc
                            else:
                                exit_logs.append(
                                    (
                                        logging.ERROR,
                                        "Verified safe shutdown failed during __exit__: %s",
                                        (sd_exc,),
                                    )
                                )
                                if exc_val is not None:
                                    attach_exception_note(
                                        exc_val,
                                        f"Safe shutdown raised during context exit: {sd_exc}",
                                    )
                                    try:
                                        setattr(exc_val, "shutdown_error", sd_exc)
                                    except Exception:
                                        pass
                                    if (
                                        exit_shutdown_report is not None
                                        and getattr(exc_val, "shutdown_report", None) is None
                                    ):
                                        try:
                                            setattr(
                                                exc_val,
                                                "shutdown_report",
                                                exit_shutdown_report,
                                            )
                                        except Exception:
                                            pass
                        finally:
                            sd_inter, _sd_sig = self._consume_last_shutdown_interrupt()
                            if sd_inter is not None and exit_shutdown_interrupted is None:
                                exit_shutdown_interrupted = sd_inter
                                if (
                                    isinstance(sd_inter, KeyboardInterrupt)
                                    and exit_synthetic_ki is None
                                ):
                                    exit_synthetic_ki = sd_inter

                        if not sd_failed:
                            assert report is not None
                            if not report.confirmed_safe:
                                detail = "; ".join(report.errors) or report.reason
                                msg = (
                                    "Hardware safe shutdown could not be verified on context exit: "
                                    f"{detail}"
                                )
                                if exc_type is None:
                                    err_sd = ShutdownError(msg, shutdown_report=report)
                                    if latch_read_exc is not None:
                                        err_sd.__cause__ = latch_read_exc
                                    exit_to_raise = err_sd
                                    active_exc = err_sd
                                else:
                                    exit_logs.append((logging.CRITICAL, "%s", (msg,)))
                                    if exc_val is not None:
                                        attach_exception_note(exc_val, msg)
                                        try:
                                            setattr(exc_val, "shutdown_report", report)
                                        except Exception:
                                            pass
                            elif latch_read_exc is not None:
                                if exc_type is None:
                                    exit_to_raise = latch_read_exc
                                    active_exc = latch_read_exc
                                else:
                                    exit_logs.append(
                                        (
                                            logging.CRITICAL,
                                            "Safety latch read failed during __exit__: %s",
                                            (latch_read_exc,),
                                        )
                                    )
                                    if exc_val is not None:
                                        attach_exception_note(
                                            exc_val,
                                            "Safety latch read failed during context exit: "
                                            f"{latch_read_exc}",
                                        )
                    elif latch_read_exc is not None:
                        if exc_type is None:
                            exit_to_raise = latch_read_exc
                            active_exc = latch_read_exc
                        else:
                            exit_logs.append(
                                (
                                    logging.WARNING,
                                    "Safety latch read failed during __exit__: %s",
                                    (latch_read_exc,),
                                )
                            )
                            if exc_val is not None:
                                attach_exception_note(
                                    exc_val,
                                    f"Safety latch read failed during context exit: "
                                    f"{latch_read_exc}",
                                )
                except BaseException as exit_exc:
                    exit_to_raise = exit_exc
                    active_exc = exit_exc
                finally:
                    try:
                        close_errors = tuple(self.close())
                    except KeyboardInterrupt as ki:
                        if exit_synthetic_ki is None:
                            exit_synthetic_ki = ki
                        close_errors = tuple(self.close())
            exit_sigint_received = exit_sigint.received
        finally:
            self._flush_deferred_logs()
            for level, msg, args in exit_logs:
                try:
                    logger.log(level, msg, *args)
                except Exception:
                    pass

        interrupted = (
            exit_sigint_received
            or exit_synthetic_ki is not None
            or exit_shutdown_interrupted is not None
        )
        verified_disconnect = (
            exit_need_shutdown
            and exit_shutdown_report is not None
            and exit_shutdown_report.confirmed_safe
        )
        read_only_known_safe = (
            not exit_need_shutdown
            and exit_latch_read_exc is None
            and self._session_unconfirmed_shutdown is None
            and exit_latch_state == SafetyState.SAFE
        )
        if verified_disconnect:
            exit_sigint_detail = "context exit safe shutdown; electrical disconnect completed"
            close_err_prefix = (
                "Hardware safe shutdown verified, but releasing the VISA resource failed: "
            )
        elif read_only_known_safe:
            exit_sigint_detail = (
                "read-only context exit (no outputs energized by this session; safety latch SAFE)"
            )
            close_err_prefix = (
                "Read-only context exit (no outputs energized by this session; "
                "safety latch SAFE), but releasing the VISA resource failed: "
            )
        elif exit_need_shutdown:
            exit_sigint_detail = (
                "context exit safe shutdown; electrical disconnect was NOT verified"
            )
            close_err_prefix = (
                "Hardware safe shutdown was NOT verified, and releasing the VISA resource failed: "
            )
        else:
            latch_desc = (
                exit_latch_state.value if exit_latch_state is not None else "unreadable"
            )
            exit_sigint_detail = (
                "read-only context exit; electrical disconnect was NOT performed and "
                f"output safety is NOT verified (safety latch={latch_desc})"
            )
            close_err_prefix = (
                "Read-only context exit did not verify electrical disconnect "
                f"(safety latch={latch_desc}), and releasing the VISA resource failed: "
            )

        if close_errors:
            if active_exc is not None:
                attach_exception_note(
                    active_exc,
                    "VISA session release failed during context exit: "
                    + "; ".join(close_errors),
                )
                try:
                    setattr(active_exc, "close_errors", close_errors)
                except Exception:
                    pass
                if interrupted:
                    attach_exception_note(
                        active_exc,
                        f"KeyboardInterrupt/SIGINT received during {exit_sigint_detail}",
                    )
            elif interrupted:
                if (
                    exit_sigint_received
                    and exit_synthetic_ki is None
                    and exit_shutdown_interrupted is None
                    and not exit_sigint.is_default_handler
                ):
                    try:
                        exit_sigint.replay_deferred()
                    except BaseException as sig_exc:
                        attach_exception_note(
                            sig_exc,
                            "VISA session release failed during context exit: "
                            + "; ".join(close_errors),
                        )
                        attach_exception_note(
                            sig_exc,
                            f"KeyboardInterrupt/SIGINT received during {exit_sigint_detail}",
                        )
                        try:
                            setattr(sig_exc, "close_errors", close_errors)
                        except Exception:
                            pass
                        raise
                    err = TransportError(close_err_prefix + "; ".join(close_errors))
                    try:
                        setattr(err, "close_errors", close_errors)
                    except Exception:
                        pass
                    raise err
                inter_exc: BaseException = exit_synthetic_ki or KeyboardInterrupt(
                    f"SIGINT received during {exit_sigint_detail}"
                )
                attach_exception_note(
                    inter_exc,
                    "VISA session release failed during context exit: "
                    + "; ".join(close_errors),
                )
                if exit_synthetic_ki is not None:
                    attach_exception_note(
                        inter_exc,
                        f"KeyboardInterrupt/SIGINT received during {exit_sigint_detail}",
                    )
                try:
                    setattr(inter_exc, "close_errors", close_errors)
                except Exception:
                    pass
                raise inter_exc
            else:
                err = TransportError(close_err_prefix + "; ".join(close_errors))
                try:
                    setattr(err, "close_errors", close_errors)
                except Exception:
                    pass
                raise err
        elif interrupted:
            if active_exc is not None:
                attach_exception_note(
                    active_exc,
                    f"KeyboardInterrupt/SIGINT received during {exit_sigint_detail}",
                )
            elif (
                exit_sigint_received
                and exit_synthetic_ki is None
                and exit_shutdown_interrupted is None
                and not exit_sigint.is_default_handler
            ):
                try:
                    exit_sigint.replay_deferred()
                except BaseException as sig_exc:
                    attach_exception_note(
                        sig_exc,
                        f"KeyboardInterrupt/SIGINT received during {exit_sigint_detail}",
                    )
                    raise
            else:
                out_inter_exc: BaseException = (
                    exit_synthetic_ki
                    or exit_shutdown_interrupted
                    or KeyboardInterrupt(f"SIGINT received during {exit_sigint_detail}")
                )
                if exit_synthetic_ki is not None or exit_shutdown_interrupted is not None:
                    attach_exception_note(
                        out_inter_exc,
                        f"KeyboardInterrupt/SIGINT received during {exit_sigint_detail}",
                    )
                raise out_inter_exc

        if exit_to_raise is not None:
            raise exit_to_raise
