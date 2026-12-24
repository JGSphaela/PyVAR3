"""Layer 1 VISA transport protocol, deterministic mock, and fault injection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from pyvar3.exceptions import (
    CommunicationLostError,
    DeviceNotConnectedError,
    InstrumentTimeoutError,
    TransportError,
)


@runtime_checkable
class VisaTransport(Protocol):
    """Minimal VISA transport interface shared by PyVISA and simulator transports."""

    @property
    def timeout_ms(self) -> float:
        """Finite I/O deadline in milliseconds."""
        ...

    @timeout_ms.setter
    def timeout_ms(self, value: float) -> None:
        ...

    def write(self, command: str) -> None:
        ...

    def read(self) -> str:
        ...

    def read_raw(self) -> bytes:
        ...

    def read_bytes(self, count: int, *, break_on_termchar: bool = False) -> bytes:
        ...

    def query(self, command: str) -> str:
        ...

    def read_stb(self) -> int:
        ...

    def clear(self) -> None:
        ...

    def close(self) -> None:
        ...


@dataclass
class FaultInjectionConfig:
    """Deterministic transport/hardware fault triggers for resilience testing."""

    timeout_on_cmd_prefix: str | None = None
    timeout_on_read: bool = False
    disconnect_on_cmd_prefix: str | None = None
    fail_abort_write: bool = False
    ignore_abort_write: bool = False
    fail_shutdown_cmd_prefix: str | None = None
    fail_close: bool = False
    fail_read_stb: bool = False
    truncate_response_chars: int | None = None
    append_garbage_to_response: str | None = None
    drop_serial_poll_ready_once: bool = False
    hang_xe_forever: bool = False
    _triggered: set[str] = field(default_factory=set, repr=False)


class MockVisaTransport:
    """In-memory VisaTransport backed by a stateful instrument emulator."""

    is_simulated: bool = True

    def __init__(
        self,
        emulator: object,
        *,
        faults: FaultInjectionConfig | None = None,
    ) -> None:
        self.emulator = emulator
        self.faults = faults or FaultInjectionConfig()
        self._timeout_ms: float = 5000.0
        self.closed: bool = False
        self.history: list[tuple[str, str]] = []

    @property
    def timeout_ms(self) -> float:
        return self._timeout_ms

    @timeout_ms.setter
    def timeout_ms(self, value: float) -> None:
        if value is None or value <= 0:
            raise ValueError(f"Transport timeout_ms must be positive finite, got {value!r}")
        self._timeout_ms = float(value)

    def _ensure_open(self) -> None:
        if self.closed:
            raise DeviceNotConnectedError("MockVisaTransport session is closed")

    def _check_faults_for_cmd(self, cmd: str) -> None:
        stripped = cmd.strip()
        if self.faults.fail_abort_write and stripped == "AB":
            raise CommunicationLostError("Injected AB write failure")
        if self.faults.fail_shutdown_cmd_prefix and stripped.startswith(
            self.faults.fail_shutdown_cmd_prefix
        ):
            raise CommunicationLostError(f"Injected shutdown failure on {stripped!r}")
        if self.faults.timeout_on_cmd_prefix and stripped.startswith(
            self.faults.timeout_on_cmd_prefix
        ):
            raise InstrumentTimeoutError(f"Injected timeout on {stripped!r}")
        if self.faults.disconnect_on_cmd_prefix and stripped.startswith(
            self.faults.disconnect_on_cmd_prefix
        ):
            raise CommunicationLostError(f"Injected disconnect on {stripped!r}")

    def write(self, command: str) -> None:
        self._ensure_open()
        self._check_faults_for_cmd(command)
        self.history.append(("WRITE", command))
        if self.faults.ignore_abort_write and command.strip().upper() == "AB":
            return
        if self.faults.hang_xe_forever and command.strip() == "XE":
            self.emulator.hang_indefinitely()  # type: ignore[attr-defined]
            return
        self.emulator.handle_write(command)  # type: ignore[attr-defined]

    def read(self) -> str:
        self._ensure_open()
        if self.faults.timeout_on_read:
            raise InstrumentTimeoutError("Injected VISA timeout on read()")
        resp = self.emulator.handle_read_terminated("\n")  # type: ignore[attr-defined]
        if self.faults.truncate_response_chars is not None:
            resp = resp[: self.faults.truncate_response_chars]
        if self.faults.append_garbage_to_response:
            resp = resp + self.faults.append_garbage_to_response
        self.history.append(("READ", resp))
        return resp

    def read_raw(self) -> bytes:
        return self.read().encode("ascii")

    def read_bytes(self, count: int, *, break_on_termchar: bool = False) -> bytes:
        self._ensure_open()
        if count <= 0:
            raise ValueError(f"count must be > 0, got {count}")
        if self.faults.timeout_on_read:
            raise InstrumentTimeoutError("Injected VISA timeout on read_bytes()")
        raw_bytes = self.emulator.handle_read_bytes(  # type: ignore[attr-defined]
            count, break_on_termchar=break_on_termchar
        )
        if self.faults.truncate_response_chars is not None:
            raw_bytes = raw_bytes[: self.faults.truncate_response_chars]
        if self.faults.append_garbage_to_response:
            raw_bytes = raw_bytes + self.faults.append_garbage_to_response.encode("ascii")
        self.history.append(("READ_BYTES", raw_bytes.decode("ascii", errors="replace")))
        return raw_bytes

    def query(self, command: str) -> str:
        self._ensure_open()
        self._check_faults_for_cmd(command)
        self.history.append(("QUERY_TX", command))
        resp = self.emulator.handle_query(command)  # type: ignore[attr-defined]
        if self.faults.truncate_response_chars is not None:
            resp = resp[: self.faults.truncate_response_chars]
        if self.faults.append_garbage_to_response:
            resp = resp + self.faults.append_garbage_to_response
        self.history.append(("QUERY_RX", resp))
        return resp

    def read_stb(self) -> int:
        self._ensure_open()
        if self.faults.fail_read_stb:
            raise TransportError("Injected read_stb failure")
        stb = self.emulator.read_stb()  # type: ignore[attr-defined]
        if self.faults.drop_serial_poll_ready_once and "stb" not in self.faults._triggered:
            self.faults._triggered.add("stb")
            stb = stb & ~0x11
        self.history.append(("STB", str(stb)))
        return stb

    def clear(self) -> None:
        self._ensure_open()
        self.history.append(("CLEAR", "DCL"))
        self.emulator.handle_clear()  # type: ignore[attr-defined]

    def close(self) -> None:
        if self.faults.fail_close:
            self.closed = True
            raise TransportError("Injected close() failure")
        self.closed = True
        self.history.append(("CLOSE", ""))
