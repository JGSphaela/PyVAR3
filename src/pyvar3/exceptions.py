"""Custom exception hierarchy for PyVAR3 v2."""

from __future__ import annotations

from typing import Any


class PyVARError(Exception):
    """Base exception for all PyVAR3 errors."""


class TransportError(PyVARError):
    """VISA / GPIB transport-level failure."""


class DeviceNotConnectedError(TransportError):
    """Attempted to communicate with an instrument before opening a session."""


class ResourceBusyError(TransportError):
    """Attempted to open a VISA resource already owned by an active session."""


class InstrumentTimeoutError(TransportError):
    """Instrument operation exceeded its finite deadline."""


class CommunicationLostError(TransportError):
    """Communication with the instrument was lost during an operation."""


class IncompleteVisaWriteError(CommunicationLostError):
    """Confirmed short/incomplete VISA write leaving device/command state uncertain."""


class InstrumentError(PyVARError):
    """Instrument reported one or more error codes via ERR? / status byte."""

    def __init__(
        self,
        message: str,
        *,
        error_codes: tuple[int, ...] = (),
        messages: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.error_codes = error_codes
        self.messages = messages


class ProtocolError(PyVARError):
    """Protocol grammar, response framing, or schema mismatch error."""


class ResponseParseError(ProtocolError):
    """Failed to strictly parse an instrument measurement payload."""

    def __init__(self, message: str, *, raw_response: str = "", partial_result: Any = None) -> None:
        super().__init__(message)
        self.raw_response = raw_response
        self.partial_result = partial_result


class PlanValidationError(PyVARError):
    """Experiment plan failed static or capability validation before energizing."""

    def __init__(self, errors: tuple[str, ...] | list[str]) -> None:
        self.errors = tuple(errors)
        summary = "; ".join(self.errors) if self.errors else "Invalid experiment plan"
        super().__init__(summary)


class SafetyViolationError(PlanValidationError):
    """Experiment plan violates electrical, compliance, or interlock safety limits."""


class SafetyLatchError(PyVARError):
    """Safety latch is in UNKNOWN_OUTPUT_STATE and blocks energizing outputs."""

    def __init__(self, message: str, *, shutdown_report: Any = None) -> None:
        super().__init__(message)
        self.shutdown_report = shutdown_report


class ShutdownError(PyVARError):
    """Verified safe shutdown failed or could not confirm zero/open output state."""

    def __init__(self, message: str, *, shutdown_report: Any = None) -> None:
        super().__init__(message)
        self.shutdown_report = shutdown_report


class StorageError(PyVARError):
    """Durable RunStore write, commit, or integrity recovery failure."""


class ThermalError(PyVARError):
    """Base exception for Lake Shore Model 335 / thermal subsystem errors."""


class ThermalConfigurationError(ThermalError):
    """Invalid thermal plan, sensor/unit mismatch, loop mismatch, or TLIMIT violation."""


class ThermalFaultError(ThermalError):
    """Sensor alarm (RDGST?), heater fault (HTRST?), comm loss, or unrecoverable thermal drift."""


class ThermalTimeoutError(ThermalError):
    """Thermal ramp, settle, or continuous dwell exceeded its finite timeout."""


class ThermalStaleReadingError(ThermalError):
    """Cached thermal reading exceeded max allowed age or was unavailable."""


class MeasurementAbortedError(PyVARError):
    """Measurement stopped due to user abort or graceful cancellation."""

    def __init__(
        self,
        message: str,
        *,
        mode: str = "ACTIVE_ABORT",
        run_dir: Any = None,
        completed_chunks: int = 0,
        shutdown_report: Any = None,
        sweep_interrupted: bool = False,
        salvaged_points: int | None = None,
        expected_points: int | None = None,
        abort_readback_ok: bool = True,
        abort_readback_error: str | None = None,
        auto_aborted_by_instrument: bool = False,
        instrument_errors: tuple[int, ...] = (),
        close_errors: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.mode = mode
        self.run_dir = run_dir
        self.completed_chunks = completed_chunks
        self.shutdown_report = shutdown_report
        self.sweep_interrupted = sweep_interrupted
        self.salvaged_points = salvaged_points
        self.expected_points = expected_points
        self.abort_readback_ok = abort_readback_ok
        self.abort_readback_error = abort_readback_error
        self.auto_aborted_by_instrument = auto_aborted_by_instrument
        self.instrument_errors = instrument_errors
        self.close_errors = tuple(close_errors)
