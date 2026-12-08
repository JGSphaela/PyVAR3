"""Layer 3 deterministic scientific DUT models for simulation and tests."""

from __future__ import annotations

import math
from typing import Literal, Protocol


class DUTModel(Protocol):
    """Evaluates steady-state terminal currents (in A) from applied slot voltages (in V)."""

    def evaluate(
        self,
        slot_voltages: dict[int, float],
        *,
        temperature_k: float = 300.0,
    ) -> dict[int, float]:
        """Return signed terminal currents keyed by slot number."""
        ...


class OpenCircuitDUT:
    """Open-circuit / leakage reference returning zero (or sub-pA deterministic offset)."""

    def __init__(self, leakage_a: float = 0.0) -> None:
        self.leakage_a = float(leakage_a)

    def evaluate(
        self,
        slot_voltages: dict[int, float],
        *,
        temperature_k: float = 300.0,
    ) -> dict[int, float]:
        del temperature_k
        return {slot: self.leakage_a for slot in slot_voltages}


class ResistorDUT:
    """Two-terminal Ohmic resistor between ``slot_a`` and ``slot_b`` (or GND if None)."""

    def __init__(
        self,
        slot_a: int,
        slot_b: int | None = None,
        *,
        resistance_ohm: float = 1000.0,
    ) -> None:
        if resistance_ohm <= 0.0 or not math.isfinite(resistance_ohm):
            raise ValueError(f"resistance_ohm must be positive finite, got {resistance_ohm}")
        if slot_b is not None and slot_a == slot_b:
            raise ValueError("slot_a and slot_b must be distinct")
        self.slot_a = slot_a
        self.slot_b = slot_b
        self.resistance_ohm = float(resistance_ohm)

    def evaluate(
        self,
        slot_voltages: dict[int, float],
        *,
        temperature_k: float = 300.0,
    ) -> dict[int, float]:
        del temperature_k
        va = slot_voltages.get(self.slot_a, 0.0)
        vb = slot_voltages.get(self.slot_b, 0.0) if self.slot_b is not None else 0.0
        current_ab = (va - vb) / self.resistance_ohm
        out = {slot: 0.0 for slot in slot_voltages}
        if self.slot_a in slot_voltages:
            out[self.slot_a] = current_ab
        if self.slot_b is not None and self.slot_b in slot_voltages:
            out[self.slot_b] = -current_ab
        return out


class MosfetDUT:
    """Smooth, KCL-conserving compact MOSFET model supporting NMOS and PMOS.

    Models subthreshold exponential behavior, linear/saturation regions with CLM,
    body effect, gate leakage, and temperature scaling for realistic Id-Vg / Id-Vd
    testing without physical hardware.
    """

    def __init__(
        self,
        *,
        gate_slot: int,
        drain_slot: int,
        source_slot: int,
        bulk_slot: int | None = None,
        polarity: Literal["nmos", "pmos"] = "nmos",
        vth0_v: float = 0.45,
        k_beta: float = 2.0e-3,
        subthreshold_slope_v_dec: float = 0.075,
        i_off_a: float = 1.0e-11,
        lambda_clm: float = 0.05,
        gamma_body: float = 0.25,
        gate_leakage_s: float = 1.0e-12,
        bulk_leakage_s: float = 5.0e-13,
    ) -> None:
        if polarity not in ("nmos", "pmos"):
            raise ValueError(f"polarity must be 'nmos' or 'pmos', got {polarity!r}")
        self.gate_slot = gate_slot
        self.drain_slot = drain_slot
        self.source_slot = source_slot
        self.bulk_slot = bulk_slot
        self.polarity = polarity
        self.vth0_v = abs(vth0_v)
        self.k_beta = k_beta
        self.subthreshold_slope_v_dec = subthreshold_slope_v_dec
        self.i_off_a = i_off_a
        self.lambda_clm = lambda_clm
        self.gamma_body = gamma_body
        self.gate_leakage_s = gate_leakage_s
        self.bulk_leakage_s = bulk_leakage_s

    def evaluate(
        self,
        slot_voltages: dict[int, float],
        *,
        temperature_k: float = 300.0,
    ) -> dict[int, float]:
        vg = slot_voltages.get(self.gate_slot, 0.0)
        vd = slot_voltages.get(self.drain_slot, 0.0)
        vs = slot_voltages.get(self.source_slot, 0.0)
        vb = slot_voltages.get(self.bulk_slot, vs) if self.bulk_slot is not None else vs

        sign = 1.0 if self.polarity == "nmos" else -1.0
        vgs = sign * (vg - vs)
        vds = sign * (vd - vs)
        vbs = sign * (vb - vs)

        # Temperature shift: cryo raises |Vth| and carrier mobility moderately.
        temp_ratio = max(temperature_k, 4.0) / 300.0
        vth = self.vth0_v + 0.08 * (1.0 - temp_ratio)
        # Reverse body bias (vbs < 0) increases Vth.
        phi_f = 0.35
        vth_eff = vth + self.gamma_body * (
            math.sqrt(max(2.0 * phi_f - vbs, 0.1)) - math.sqrt(2.0 * phi_f)
        )
        mu_scale = min(4.0, (300.0 / max(temperature_k, 50.0)) ** 0.7)

        # Smooth subthreshold-to-strong-inversion transition.
        n_vt = (self.subthreshold_slope_v_dec / math.log(10.0)) * temp_ratio
        n_vt = max(n_vt, 0.004)
        vov_eff = 2.0 * n_vt * math.log1p(math.exp(min((vgs - vth_eff) / (2.0 * n_vt), 40.0)))

        # Bidirectional drain/source current magnitude.
        vds_abs = abs(vds)
        vds_dir = 1.0 if vds >= 0.0 else -1.0
        vds_eff = vds_abs
        beta = self.k_beta * mu_scale

        if vov_eff <= 0.0:
            i_chan = 0.0
        elif vds_eff < vov_eff:
            i_chan = beta * ((vov_eff * vds_eff) - 0.5 * (vds_eff**2)) * (
                1.0 + self.lambda_clm * vds_eff
            )
        else:
            i_chan = 0.5 * beta * (vov_eff**2) * (1.0 + self.lambda_clm * vds_eff)

        i_sub = self.i_off_a * math.exp(min((vgs - vth_eff) / n_vt, 0.0)) * (
            1.0 - math.exp(-vds_eff / max(n_vt, 1e-3))
        )
        id_mag = (i_chan + i_sub) * vds_dir
        i_drain = sign * id_mag

        i_gate = (vg - vs) * self.gate_leakage_s
        i_bulk = (vb - vs) * self.bulk_leakage_s
        i_source = -(i_drain + i_gate + i_bulk)

        currents = {slot: 0.0 for slot in slot_voltages}
        if self.drain_slot in currents:
            currents[self.drain_slot] = i_drain
        if self.gate_slot in currents:
            currents[self.gate_slot] = i_gate
        if self.source_slot in currents:
            currents[self.source_slot] = i_source
        if self.bulk_slot is not None and self.bulk_slot in currents:
            currents[self.bulk_slot] = i_bulk
        return currents
