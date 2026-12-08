"""Shared narrow backend interface for FLEX-compatible parametric analyzers (#12)."""

from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

from pyvar3.exceptions import (
    InstrumentError,
    InstrumentTimeoutError,
    ProtocolError,
    TransportError,
)
from pyvar3.instruments import flex_commands as fc
from pyvar3.instruments.capabilities import (
    ADCType,
    InstrumentFamily,
    MainframeInventory,
    SMUSlotCapability,
    SweepMode,
)
from pyvar3.instruments.flex_parser import (
    ExpectedSweepSchema,
    ParsedSweepResult,
    parse_sweep_response,
)
from pyvar3.instruments.safety import CancellationToken, SafetyLatch, SafetyState, ShutdownReport
from pyvar3.instruments.session import TimeoutPolicy, VisaSessionOwner
from pyvar3.sim.transport import VisaTransport

logger = logging.getLogger(__name__)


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
    auto_aborted_by_instrument: bool = False
    abort_latency_s: float | None = None
    abort_escalated_to_device_clear: bool = False
    instrument_errors: tuple[int, ...] = field(default_factory=tuple)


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
        )
        self._last_abort_escalated: bool = False
        self._last_abort_latency_s: float | None = None
        self._acquisition_active: bool = False
        self._inventory: MainframeInventory | None = None

    @property
    def transport(self) -> VisaTransport:
        return self.session.transport

    def connect(self) -> None:
        self.session.open()

    def close(self) -> list[str]:
        return self.session.close()

    @abstractmethod
    def discover_inventory(
        self,
        *,
        asu_slots: frozenset[int] = frozenset(),
        manual_slots: dict[int, SMUSlotCapability] | None = None,
    ) -> MainframeInventory:
        """Strictly read-only identification and module discovery (zero CN/DV/WV/XE)."""

    def _query_errors(self) -> list[int]:
        raw = self.transport.query(fc.cmd_query_error(0)).strip()
        if not raw:
            return []
        codes: list[int] = []
        for part in raw.split(","):
            part_s = part.strip()
            if part_s:
                code = int(part_s)
                if code != 0:
                    codes.append(code)
        return codes

    def _raise_if_errors(self, *, ignore_codes: frozenset[int] = frozenset()) -> list[int]:
        codes = self._query_errors()
        fatal = [c for c in codes if c not in ignore_codes]
        if fatal:
            msgs = []
            for c in fatal:
                try:
                    msgs.append(self.transport.query(fc.cmd_query_error_message(c)).strip())
                except Exception as exc:
                    msgs.append(f"<EMG? failed: {exc}>")
            raise InstrumentError(
                f"{self.family.value} error codes {fatal}: {'; '.join(msgs)}",
                error_codes=tuple(fatal),
                messages=tuple(msgs),
            )
        return codes

    def initialize_session(
        self,
        *,
        fmt: int | None = None,
        fmt_mode: int = 1,
        reset_instrument: bool = True,
        disable_auto_cal: bool = True,
    ) -> None:
        """Establish a deterministic, clean session state before configuring channels."""
        self.safety_latch.assert_can_energize()
        self.session.set_deadline_s(self.timeouts.command_s)

        if reset_instrument:
            self.transport.write(fc.cmd_reset())
        self.transport.write(fc.cmd_clear_buffer())
        if disable_auto_cal:
            self.transport.write(fc.cmd_auto_calibration(False))
        use_fmt = self.default_fmt if fmt is None else fmt
        # FMT clears output buffer and must be sent standalone.
        self.transport.write(fc.cmd_output_format(use_fmt, fmt_mode))
        self._raise_if_errors()

    def configure_sweep(self, setup: SweepExecutionConfig) -> None:
        """Configure ADC, filters, ranges, timing, channels, and primary WV sweep."""
        self.safety_latch.assert_can_energize()
        self.session.set_deadline_s(self.timeouts.command_s)

        for spec in setup.channel_setups:
            self.transport.write(fc.cmd_adc_type(spec.slot, spec.adc_type))
        self.transport.write(fc.cmd_adc_integration(ADCType.HSADC, setup.hsadc_mode, setup.hsadc_n))
        self.transport.write(fc.cmd_adc_integration(ADCType.HRADC, setup.hradc_mode, setup.hradc_n))
        self.transport.write(fc.cmd_auto_zero(setup.auto_zero))
        self.transport.write(
            fc.cmd_wait_time(
                1, setup.wait_source_coeff, setup.wait_source_offset_s, family=self.family
            )
        )
        self.transport.write(
            fc.cmd_wait_time(
                2, setup.wait_meas_coeff, setup.wait_meas_offset_s, family=self.family
            )
        )

        filter_on_slots = [s.slot for s in setup.channel_setups if s.filter_enabled]
        filter_off_slots = [s.slot for s in setup.channel_setups if not s.filter_enabled]
        if filter_on_slots:
            self.transport.write(fc.cmd_filter(True, filter_on_slots))
        if filter_off_slots:
            self.transport.write(fc.cmd_filter(False, filter_off_slots))

        self.transport.write(fc.cmd_timestamp_enable(setup.timestamps_enabled))
        self.transport.write(fc.cmd_measurement_mode(setup.mm_mode, setup.mm_channels))

        for spec in setup.channel_setups:
            self.transport.write(fc.cmd_smu_meas_mode(spec.slot, spec.cmm_mode))
            if spec.slot in setup.mm_channels:
                if spec.cmm_mode in (0, 1):
                    self.transport.write(
                        fc.cmd_current_meas_range(spec.slot, spec.current_range_code)
                    )
                if spec.cmm_mode in (2, 3):
                    self.transport.write(
                        fc.cmd_voltage_meas_range(spec.slot, spec.voltage_range_code)
                    )

        self.transport.write(
            fc.cmd_sweep_timing(
                hold=setup.hold_s,
                delay=setup.delay_s,
                sdelay=setup.step_delay_s,
            )
        )
        self.transport.write(fc.cmd_auto_abort(setup.auto_abort, setup.post_sweep_state))
        self._raise_if_errors()

        # Enable channels and program primary staircase sweep source only after pre-setup validates.
        self.safety_latch.mark_energized()
        self.transport.write(fc.cmd_enable_channels(setup.enabled_slots))
        self.transport.write(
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
        self._raise_if_errors()

    def set_constant_biases(self, biases: Sequence[BiasCommandSpec]) -> None:
        """Apply outer/constant DV voltages and verify ERR? == 0 before triggering XE."""
        self.safety_latch.assert_can_energize()
        self.session.set_deadline_s(self.timeouts.command_s)
        self.safety_latch.mark_energized()
        for bias in biases:
            self.transport.write(
                fc.cmd_force_voltage(
                    channel=bias.slot,
                    v_range=bias.source_range_code,
                    voltage=bias.voltage_v,
                    icomp=bias.current_compliance_a,
                    comp_polarity=bias.comp_polarity,
                    i_range=bias.i_comp_range,
                )
            )
        self._raise_if_errors()

    def execute_inner_sweep(
        self,
        schema: ExpectedSweepSchema,
        cancel_token: CancellationToken | None = None,
        *,
        on_xe_in_flight: Callable[[], None] | None = None,
    ) -> SweepExecutionOutcome:
        """Trigger `XE` standalone and wait via bounded out-of-band serial polling."""
        self.safety_latch.assert_can_energize()
        token = cancel_token or CancellationToken()
        self._last_abort_escalated = False
        self._last_abort_latency_s = None

        self.session.set_deadline_s(self.timeouts.command_s)
        if schema.timestamps_enabled:
            self.transport.write(fc.cmd_timestamp_reset())

        # CRITICAL (E5260-90010 p. 4-19): Send XE alone; NEVER queue *OPC? behind XE.
        self._acquisition_active = True
        self.transport.write(fc.cmd_execute())

        start_t = time.monotonic()
        sweep_deadline = start_t + self.timeouts.sweep_s
        aborted_by_user = False
        xe_in_flight_notified = False

        try:
            while True:
                if token.is_active_abort:
                    aborted_by_user = True
                    break

                stb = self.transport.read_stb()
                if stb & 128:  # Shutdown bit
                    if not (stb & 16):
                        self._interrupt_active_operation()
                    else:
                        self._acquisition_active = False
                    codes = self._query_errors()
                    raise InstrumentError(
                        f"{self.family.value} reported hardware Shutdown bit (STB={stb})",
                        error_codes=tuple(codes),
                    )
                if stb & 8:  # Interlock open
                    if not (stb & 16):
                        self._interrupt_active_operation()
                    else:
                        self._acquisition_active = False
                    codes = self._query_errors()
                    raise InstrumentError(
                        f"{self.family.value} interlock open during sweep (STB={stb})",
                        error_codes=tuple(codes),
                    )
                if stb & 16:  # Set Ready: XE completed
                    self._acquisition_active = False
                    break

                if not xe_in_flight_notified and on_xe_in_flight is not None:
                    xe_in_flight_notified = True
                    on_xe_in_flight()
                    if token.is_active_abort:
                        aborted_by_user = True
                        break

                now = time.monotonic()
                if now >= sweep_deadline:
                    # Sweep timed out: perform active abort + device clear.
                    self._interrupt_active_operation()
                    raise InstrumentTimeoutError(
                        f"Sweep execution exceeded finite deadline {self.timeouts.sweep_s:.1f}s"
                    )

                time.sleep(min(self.timeouts.poll_interval_s, max(0.001, sweep_deadline - now)))
        except BaseException:
            if self._acquisition_active:
                self._interrupt_active_operation()
            raise

        if aborted_by_user:
            self._interrupt_active_operation()
            raw_partial, expected_nub = self._salvage_partial_buffer()
            if raw_partial.strip():
                parsed = parse_sweep_response(raw_partial, schema, expected_nub=expected_nub)
                if parsed.is_complete:
                    # Force incomplete marker since user explicitly aborted mid-sweep.
                    parsed = replace(
                        parsed,
                        is_complete=False,
                        incomplete_reason="user_active_abort",
                        anomalies=parsed.anomalies + ("Aborted by operator mid-sweep",),
                    )
            else:
                parsed = parse_sweep_response("", schema)
            return SweepExecutionOutcome(
                parsed=parsed,
                aborted_by_user=True,
                abort_latency_s=self._last_abort_latency_s,
                abort_escalated_to_device_clear=self._last_abort_escalated,
            )

        # Normal XE completion (or WM 2 auto-abort code 227).
        all_codes = self._raise_if_errors(ignore_codes=frozenset({227}))
        auto_aborted = 227 in all_codes

        nub_raw = self.transport.query(fc.cmd_query_nub()).strip()
        try:
            expected_nub = int(nub_raw) if nub_raw else None
        except ValueError as exc:
            raise ProtocolError(f"Invalid NUB? response: {nub_raw!r}") from exc

        self.session.set_deadline_s(self.timeouts.command_s)
        raw_data = self.transport.read()
        parsed = parse_sweep_response(raw_data, schema, expected_nub=expected_nub)
        if auto_aborted and parsed.is_complete:
            # Guard: if instrument flagged error 227, chunk cannot be treated complete.
            parsed = replace(
                parsed,
                is_complete=False,
                incomplete_reason="instrument_error_227",
                anomalies=parsed.anomalies + ("Instrument reported error 227 (auto-abort)",),
            )
        return SweepExecutionOutcome(
            parsed=parsed,
            auto_aborted_by_instrument=auto_aborted,
            instrument_errors=tuple(all_codes),
        )

    def _interrupt_active_operation(self) -> None:
        t0 = time.monotonic()
        escalated = False
        ab_sent = False

        try:
            self.session.set_deadline_s(self.timeouts.abort_s)
            try:
                self.transport.write(fc.cmd_abort())
                ab_sent = True
            except TransportError as exc:
                logger.warning("AB command failed (%s); escalating to VISA Device Clear", exc)
                escalated = True
                try:
                    self.transport.clear()
                except Exception as clr_exc:
                    logger.warning("Device Clear also failed: %s", clr_exc)

            if ab_sent and not escalated:
                ready_confirmed = False
                deadline = t0 + self.timeouts.abort_s
                while time.monotonic() < deadline:
                    try:
                        stb = self.transport.read_stb()
                        if stb & 16:  # Set Ready
                            ready_confirmed = True
                            break
                    except TransportError as exc:
                        logger.warning(
                            "read_stb failed while awaiting AB completion (%s); "
                            "escalating to VISA Device Clear",
                            exc,
                        )
                        break
                    time.sleep(min(0.02, self.timeouts.poll_interval_s))

                if not ready_confirmed:
                    logger.warning(
                        "AB did not confirm Set Ready; escalating to VISA Device Clear"
                    )
                    escalated = True
                    try:
                        self.transport.clear()
                    except Exception as clr_exc:
                        logger.warning("Device Clear failed after AB: %s", clr_exc)

            self._last_abort_escalated = escalated
            self._last_abort_latency_s = time.monotonic() - t0
        finally:
            self._acquisition_active = False

    def _salvage_partial_buffer(self) -> tuple[str, int | None]:
        try:
            stb = self.transport.read_stb()
            if not (stb & 1):
                return "", None
            nub_str = self.transport.query(fc.cmd_query_nub()).strip()
            nub = int(nub_str) if nub_str else None
            if nub == 0:
                return "", 0
            raw = self.transport.read()
            return raw, nub
        except Exception as exc:
            logger.warning("Unable to salvage partial buffer after abort: %s", exc)
            return "", None

    def verified_safe_shutdown(self, reason: str) -> ShutdownReport:
        """Zero outputs (`IN`), disconnect switches (`CL`), and verify `LOP?` + `WZ?`.

        Updates `self.safety_latch` to SAFE only if shutdown verification passes,
        otherwise latches UNKNOWN_OUTPUT_STATE.
        """
        if not self.session.is_open:
            was_safe = self.safety_latch.state == SafetyState.SAFE
            report = ShutdownReport(
                confirmed_safe=was_safe,
                reason=reason,
                errors=(
                    ()
                    if was_safe
                    else ("Instrument session closed while outputs may be energized",)
                ),
                abort_escalated_to_device_clear=self._last_abort_escalated,
                abort_latency_s=self._last_abort_latency_s,
            )
            self.safety_latch.record_shutdown(report)
            return report

        steps: list[str] = []
        errors: list[str] = []
        lop_resp: str | None = None
        wz_resp: str | None = None
        err_resp: str | None = None

        if self._acquisition_active:
            self._interrupt_active_operation()
            steps.append("DCL" if self._last_abort_escalated else "AB")

        try:
            self.session.set_deadline_s(self.timeouts.shutdown_s)
        except Exception as exc:
            errors.append(f"Failed to set shutdown deadline: {exc}")

        try:
            self.transport.write(fc.cmd_zero_outputs())
            steps.append("IN")
        except Exception as exc:
            errors.append(f"IN failed: {exc}; attempting Device Clear + CL")
            try:
                self.transport.clear()
                steps.append("DCL")
                self.transport.write(fc.cmd_zero_outputs())
                steps.append("IN(retry)")
            except Exception as retry_exc:
                errors.append(f"IN retry failed: {retry_exc}")

        try:
            # Bare CL has no high-voltage restriction (E5260-90010 p. 4-43).
            self.transport.write(fc.cmd_disable_channels())
            steps.append("CL")
        except Exception as exc:
            errors.append(f"CL failed: {exc}")

        inv = self._inventory
        check_lop = True if inv is None else inv.supports_lop_query
        check_wz = True if inv is None else inv.supports_wz_query
        if self.family == InstrumentFamily.B1500:
            expected_lop_slots = 10
        elif inv is not None and ("E5262" in inv.model.upper() or "E5263" in inv.model.upper()):
            expected_lop_slots = 2
        else:
            expected_lop_slots = 8

        if check_lop:
            try:
                lop_resp = self.transport.query(fc.cmd_query_lop()).strip()
                steps.append("LOP?")
                if not lop_resp.startswith("LOP"):
                    errors.append(f"Unexpected LOP? response {lop_resp!r}")
                else:
                    body = lop_resp[3:].strip()
                    slot_codes = [s.strip() for s in body.split(",")] if body else []
                    if len(slot_codes) != expected_lop_slots:
                        errors.append(
                            f"Incomplete LOP? response {lop_resp!r}: expected "
                            f"{expected_lop_slots} slot statuses, got {len(slot_codes)}"
                        )
                    elif any(not re.fullmatch(r"\d{2}", code) for code in slot_codes):
                        errors.append(f"Malformed LOP? status code in {lop_resp!r}")
                    else:
                        nonzero = [
                            f"slot{idx + 1}={code}"
                            for idx, code in enumerate(slot_codes)
                            if code != "00"
                        ]
                        if nonzero:
                            errors.append(
                                f"LOP? reports active/faulted modules: {', '.join(nonzero)}"
                            )
            except Exception as exc:
                errors.append(f"LOP? verification failed: {exc}")

        if check_wz:
            try:
                wz_resp = self.transport.query(fc.cmd_query_wz(2.0)).strip()
                steps.append("WZ?")
                if wz_resp != "0":
                    errors.append(f"WZ? reported non-zero voltage state: {wz_resp!r}")
            except Exception as exc:
                errors.append(f"WZ? verification failed: {exc}")

        try:
            err_resp = self.transport.query(fc.cmd_query_error(0)).strip()
            steps.append("ERR?")
            err_codes = [int(x.strip()) for x in err_resp.split(",") if x.strip()]
            nonzero_err = [c for c in err_codes if c not in (0, 227)]
            if nonzero_err:
                errors.append(f"Shutdown ERR? nonzero codes: {nonzero_err}")
        except Exception as exc:
            errors.append(f"ERR? query failed during shutdown: {exc}")

        confirmed = (
            len(errors) == 0
            and ("CL" in steps)
            and (not check_lop or lop_resp is not None)
            and (not check_wz or wz_resp is not None)
        )
        report = ShutdownReport(
            confirmed_safe=confirmed,
            reason=reason,
            steps_executed=tuple(steps),
            lop_response=lop_resp,
            wz_response=wz_resp,
            err_response=err_resp,
            errors=tuple(errors),
            abort_escalated_to_device_clear=self._last_abort_escalated,
            abort_latency_s=self._last_abort_latency_s,
        )
        self.safety_latch.record_shutdown(report)
        return report

    def __enter__(self) -> SMUInstrumentBackend:
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            if self.safety_latch.state == SafetyState.ENERGIZED:
                self.verified_safe_shutdown("context manager exit")
        finally:
            self.close()
