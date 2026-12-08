"""Agilent/Keysight E5270B instrument backend (Issue #12)."""

from __future__ import annotations

from pyvar3.exceptions import InstrumentError, ProtocolError
from pyvar3.instruments import flex_commands as fc
from pyvar3.instruments.base import SMUInstrumentBackend
from pyvar3.instruments.capabilities import (
    InstrumentFamily,
    MainframeInventory,
    SMUSlotCapability,
    parse_unt_response,
)
from pyvar3.instruments.safety import SafetyLatch
from pyvar3.instruments.session import TimeoutPolicy


class E5270BBackend(SMUInstrumentBackend):
    """Backend for Agilent/Keysight E5270B 8-slot mainframe (E5281B, E5287A, E5280B)."""

    def __init__(
        self,
        resource: str,
        *,
        default_fmt: int = 21,
        timeouts: TimeoutPolicy | None = None,
        safety_latch: SafetyLatch | None = None,
        transport_factory=None,
    ) -> None:
        super().__init__(
            resource,
            family=InstrumentFamily.E5270B,
            default_fmt=default_fmt,
            timeouts=timeouts,
            safety_latch=safety_latch,
            transport_factory=transport_factory,
        )

    def discover_inventory(
        self,
        *,
        asu_slots: frozenset[int] = frozenset(),
        manual_slots: dict[int, SMUSlotCapability] | None = None,
    ) -> MainframeInventory:
        """Strictly read-only identity & slot discovery via `*IDN?` and `UNT? 1`."""
        self.session.set_deadline_s(self.timeouts.command_s)
        raw_idn = self.transport.query(fc.cmd_idn()).strip()
        if not raw_idn:
            raise ProtocolError("E5270B returned empty *IDN? response")

        idn_parts = [p.strip() for p in raw_idn.split(",")]
        model = idn_parts[1] if len(idn_parts) >= 2 else "E5270B"
        firmware = idn_parts[3] if len(idn_parts) >= 4 else ""
        if "E5270" not in model.upper() and "E526" not in model.upper():
            raise ProtocolError(
                f"Connected instrument *IDN? {raw_idn!r} does not identify as E5270/E5260 family"
            )

        raw_unt = self.transport.query(fc.cmd_unt(1)).strip()
        codes = self._query_errors()
        if codes:
            raise InstrumentError(
                f"E5270B reported errors during inventory query: {codes}",
                error_codes=tuple(codes),
            )

        if manual_slots is not None:
            slots = dict(manual_slots)
            verified = False
        else:
            _, slots = parse_unt_response(raw_unt, mode=1, asu_slots=asu_slots)
            if not slots:
                raise ProtocolError(f"No SMU modules detected in UNT? 1 response: {raw_unt!r}")
            verified = True

        inv = MainframeInventory(
            family=InstrumentFamily.E5270B,
            model=model,
            firmware=firmware,
            raw_idn=raw_idn,
            raw_unt=raw_unt,
            slots=slots,
            verified_via_discovery=verified,
            supports_lop_query=True,
            supports_wz_query=True,
        )
        self._inventory = inv
        return inv
