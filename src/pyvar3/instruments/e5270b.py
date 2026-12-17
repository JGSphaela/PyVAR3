"""Agilent/Keysight E5270B instrument backend (Issue #12)."""

from __future__ import annotations

from pyvar3.exceptions import IncompleteVisaWriteError, ProtocolError
from pyvar3.instruments import flex_commands as fc
from pyvar3.instruments.base import SMUInstrumentBackend
from pyvar3.instruments.capabilities import (
    InstrumentFamily,
    MainframeInventory,
    SMUSlotCapability,
    expected_slots_for_mainframe,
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
        resource_manager=None,
    ) -> None:
        super().__init__(
            resource,
            family=InstrumentFamily.E5270B,
            default_fmt=default_fmt,
            timeouts=timeouts,
            safety_latch=safety_latch,
            transport_factory=transport_factory,
            resource_manager=resource_manager,
        )

    def discover_inventory(
        self,
        *,
        asu_slots: frozenset[int] = frozenset(),
        manual_slots: dict[int, SMUSlotCapability] | None = None,
    ) -> MainframeInventory:
        """Strictly read-only identity & slot discovery via `*IDN?` and `UNT? 1`."""
        self._assert_run_lease_owner("discover_inventory")
        self._assert_no_unresolved_operation("discover_inventory")
        self._sync_session_latch_identity()
        self.session.set_deadline_s(self.timeouts.command_s)
        try:
            raw_idn = self._io.query(fc.cmd_idn()).strip()
        except IncompleteVisaWriteError as short_exc:
            self._latch_unknown_on_short_write(short_exc, "*IDN? discovery")
            raise
        if not raw_idn:
            raise ProtocolError("E5270B returned empty *IDN? response")

        idn_parts = [p.strip() for p in raw_idn.split(",")]
        if len(idn_parts) != 4 or not idn_parts[0] or not idn_parts[1]:
            raise ProtocolError(
                f"Malformed E5270B *IDN? response (expected 4 IEEE 488.2 fields): {raw_idn!r}"
            )
        model = idn_parts[1]
        firmware = idn_parts[3]
        if "E5270" not in model.upper() and "E526" not in model.upper():
            raise ProtocolError(
                f"Connected instrument *IDN? {raw_idn!r} does not identify as E5270/E5260 family"
            )

        expected_slots = expected_slots_for_mainframe(InstrumentFamily.E5270B, model)
        raw_unt, slots, verified = self._resolve_slots_via_unt(
            asu_slots=asu_slots,
            manual_slots=manual_slots,
            expected_slots=expected_slots,
        )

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
        self._inventory_session_generation = self.session.session_generation
        return inv
