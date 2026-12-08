"""Keysight B1500 family instrument backend preserving v2 compatibility."""

from __future__ import annotations

from pyvar3.exceptions import ProtocolError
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


class B1500Backend(SMUInstrumentBackend):
    """Backend for Keysight B1500A/B1505A/B1506A/B1507A over shared FLEX core."""

    def __init__(
        self,
        resource: str,
        *,
        default_fmt: int = 11,
        timeouts: TimeoutPolicy | None = None,
        safety_latch: SafetyLatch | None = None,
        transport_factory=None,
    ) -> None:
        super().__init__(
            resource,
            family=InstrumentFamily.B1500,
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
        """Strictly read-only `*IDN?` and `UNT? 1` discovery for B1500."""
        self.session.set_deadline_s(self.timeouts.command_s)
        raw_idn = self.transport.query(fc.cmd_idn()).strip()
        if not raw_idn:
            raise ProtocolError("B1500 returned empty *IDN? response")

        idn_parts = [p.strip() for p in raw_idn.split(",")]
        model = idn_parts[1] if len(idn_parts) >= 2 else "B1500A"
        firmware = idn_parts[3] if len(idn_parts) >= 4 else ""
        if "B150" not in model.upper():
            raise ProtocolError(
                f"Connected instrument *IDN? {raw_idn!r} does not identify as B150x family"
            )

        raw_unt = ""
        try:
            raw_unt = self.transport.query(fc.cmd_unt(1)).strip()
            _ = self._query_errors()
        except Exception:
            if manual_slots is None:
                raise

        if manual_slots is not None:
            slots = dict(manual_slots)
            verified = False
        else:
            _, slots = parse_unt_response(raw_unt, mode=1, asu_slots=asu_slots)
            if not slots:
                raise ProtocolError(
                    f"No SMU modules detected in B1500 UNT? 1 response: {raw_unt!r}"
                )
            verified = True

        inv = MainframeInventory(
            family=InstrumentFamily.B1500,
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
