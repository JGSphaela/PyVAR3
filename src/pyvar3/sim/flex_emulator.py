"""Layer 2 stateful FLEX instrument emulator for E5270B and B1500 (Issues #10 & #12).

Models internal instrument state, command validation, status byte bits,
error queue, output buffer, AB/Device-Clear interaction, WM auto-abort,
and exact FMT 1/5/11/15/21/25 output encoding per E5260-90010 (Ed. 4).
"""

from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyvar3.exceptions import InstrumentTimeoutError
from pyvar3.instruments.capabilities import (
    ASU_ELIGIBLE_MODULE_TYPES,
    CURRENT_RANGE_FULLSCALE_A,
    VOLTAGE_RANGE_FULLSCALE_V,
    ADCType,
    InstrumentFamily,
    MainframeInventory,
    SweepMode,
    compute_sweep_grid,
    default_b1500_inventory,
    default_lab_e5270b_inventory,
    max_sweep_steps_for_family,
    normal_voltage_range_fullscale_v,
    worst_case_compliance_current_a,
)
from pyvar3.instruments.flex_parser import (
    SLOT_TO_CHANNEL_CHAR,
    StatusFlag,
    quantize_dac_voltage_v,
)
from pyvar3.sim.dut_models import DUTModel, MosfetDUT, ResistorDUT

if TYPE_CHECKING:
    from pyvar3.sim.transport import MockVisaTransport

_ERROR_MESSAGES: dict[int, str] = {
    100: "Undefined GPIB command.",
    102: "Incorrect numeric data syntax.",
    103: "Incorrect terminator position.",
    120: "Incorrect parameter value.",
    121: "Channel number must be 1 to 8.",
    122: "Number of channels must be corrected.",
    123: "Compliance must be set correctly.",
    124: "Incorrect range value for this channel.",
    130: "Start and stop must be same polarity.",
    150: "Command input buffer is full.",
    153: "No module for the specified channel.",
    200: "Channel output switch must be ON.",
    202: "Interlock circuit must be closed.",
    203: "Cannot enable channel.",
    204: "Cannot disable channel.",
    214: "Send MM before measurement trigger.",
    220: "Send WV or WI to set primary sweep source.",
    227: "Sweep measurement was aborted.",
}


_FULLSCALE_V_TO_RANGE_CODE: dict[float, int] = {
    0.5: 5,
    2.0: 11,
    5.0: 50,
    20.0: 12,
    40.0: 13,
    100.0: 14,
    200.0: 15,
}


@dataclass
class _SweepConfig:
    channel: int
    mode: SweepMode
    v_range: int
    start_v: float
    stop_v: float
    steps: int
    icomp_a: float
    pcomp_w: float | None = None
    program_channel: int | None = None


class FlexInstrumentEmulator:
    """Stateful protocol-grounded emulator for Agilent/Keysight E5270B and B1500."""

    def __init__(
        self,
        *,
        family: InstrumentFamily = InstrumentFamily.E5270B,
        inventory: MainframeInventory | None = None,
        dut: DUTModel | None = None,
        interlock_closed: bool = True,
        step_delay_sim_s: float = 0.0,
        temperature_k: float = 300.0,
        simulate_adc_timing: bool = False,
        timing_scale: float = 1.0,
        noise_seed: int | None = None,
    ) -> None:
        self.family = family
        if inventory is not None:
            self.inventory = inventory
        elif family == InstrumentFamily.E5270B:
            self.inventory = default_lab_e5270b_inventory(verified_via_discovery=True)
        else:
            self.inventory = default_b1500_inventory(verified_via_discovery=True)

        if dut is not None:
            self.dut: DUTModel = dut
        else:
            self.dut = MosfetDUT(gate_slot=4, drain_slot=1, source_slot=2, bulk_slot=3)

        self.interlock_closed = interlock_closed
        self.step_delay_sim_s = step_delay_sim_s
        self.temperature_k = temperature_k
        self.simulate_adc_timing = bool(simulate_adc_timing)
        self.timing_scale = float(timing_scale)
        self.noise_seed = noise_seed
        self._noise_rng = random.Random(noise_seed) if noise_seed is not None else None

        self._lock = threading.RLock()
        self._sweep_thread: threading.Thread | None = None
        self._abort_event = threading.Event()
        self._clear_generation: int = 0
        self._hang_forever = False

        self.reset_state()

    def _apply_initial_settings_locked(self) -> None:
        """Apply E5260-90010 Ed. 4 Table 2-5 initial settings (power-on, *RST, Device Clear)."""
        self.auto_cal_enabled: bool = True  # E5260-90010 p. 2-42 / p. 4-44 initial setting is ON!
        self.enabled_channels: set[int] = set()
        self.forced_voltages: dict[int, float] = {}
        self.forced_v_range: dict[int, int] = {}
        self.forced_icomp: dict[int, float] = {}
        self.dz_saved: dict[int, tuple[float, float]] = {}
        self.channel_map: dict[int, int] = {}
        self.transient_current_trace: list[dict[int, float]] = []
        self.fmt: int = 1
        self.fmt_mode: int = 0
        self.mm_mode: int | None = None
        self.mm_channels: list[int] = []
        self.mm_program_channels: list[int] = []
        self.cmm: dict[int, int] = {s: 0 for s in self.inventory.slots}
        self.ri: dict[int, int] = {s: 0 for s in self.inventory.slots}
        self.rv: dict[int, int] = {s: 0 for s in self.inventory.slots}
        self.aad: dict[int, ADCType] = {s: ADCType.HSADC for s in self.inventory.slots}
        self.ait: dict[ADCType, tuple[int, int]] = {
            ADCType.HSADC: (0, 1),
            ADCType.HRADC: (0, 6),
        }
        self.az_enabled: bool = False
        self.fl_enabled: dict[int, bool] = {s: False for s in self.inventory.slots}
        self.wt: tuple[float, ...] = (0.0, 0.0)
        self.wat: dict[int, tuple[float, float]] = {1: (1.0, 0.0), 2: (1.0, 0.0)}
        self.wm_abort: int = 1
        self.wm_post: int = 1
        self.tsc_enabled: bool = False
        self.sweep: _SweepConfig | None = None

        self.error_queue: list[int] = []
        self.data_buffer: list[str] = []
        self.query_buffer: str | None = None

        self.set_ready: bool = True
        self.executing_xe: bool = False
        self.queued_after_xe: list[str] = []
        self.interlock_tripped_bit: bool = False
        self.shutdown_bit: bool = False
        self._hang_forever = False

    def reset_state(self) -> None:
        with self._lock:
            self._apply_initial_settings_locked()

    def hang_indefinitely(self) -> None:
        with self._lock:
            self.executing_xe = True
            self.set_ready = False
            self._hang_forever = True

    def _push_error(self, code: int) -> None:
        if len(self.error_queue) < 4:
            self.error_queue.append(code)

    def _any_high_voltage(self) -> bool:
        for ch in self.enabled_channels:
            if abs(self.forced_voltages.get(ch, 0.0)) > 42.0:
                return True
        if self.sweep and self.sweep.channel in self.enabled_channels:
            if max(abs(self.sweep.start_v), abs(self.sweep.stop_v)) > 42.0:
                return True
        return False

    def read_stb(self) -> int:
        with self._lock:
            stb = 0
            if self.data_buffer or self.query_buffer is not None:
                stb |= 1  # Bit 0: Data Ready
            if self.interlock_tripped_bit:
                stb |= 8  # Bit 3: Interlock Open
            if self.set_ready:
                stb |= 16  # Bit 4: Set Ready
            if self.error_queue:
                stb |= 32  # Bit 5: Error
            if self.shutdown_bit:
                stb |= 128  # Bit 7: Shutdown
            return stb

    def handle_clear(self) -> None:
        """Emulate GPIB Device Clear (DCL/SDC): immediately breaks queued/hung XE."""
        with self._lock:
            self._clear_generation += 1
            self._abort_event.set()
            self._hang_forever = False
            thread = self._sweep_thread

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)

        with self._lock:
            # E5260-90010 p. 2-42: Device Clear initializes the E5260/E5270 to Initial Settings,
            # which re-enables Auto Calibration (`CM 1`) and opens switches (`CL`).
            self._apply_initial_settings_locked()
            self._sweep_thread = None

    def handle_write(self, raw_command: str) -> None:
        cmd = raw_command.strip()
        if not cmd:
            return
        if len(raw_command.encode("ascii", errors="replace")) > 256:
            with self._lock:
                self._push_error(150)
                return

        with self._lock:
            # E5260-90010 p. 4-19: if XE is currently executing and another command
            # arrived before AB, AB is queued and cannot interrupt XE!
            if self.executing_xe:
                if cmd.upper() == "AB" and not self.queued_after_xe and not self._hang_forever:
                    self._abort_event.set()
                    return
                self.queued_after_xe.append(cmd)
                return

        self._dispatch_command(cmd)

    def handle_query(self, raw_command: str) -> str:
        cmd = raw_command.strip()
        with self._lock:
            if self.executing_xe:
                self.queued_after_xe.append(cmd)
                return ""
        self._dispatch_command(cmd)
        return self.handle_read()

    def handle_read(self) -> str:
        with self._lock:
            if self.query_buffer is not None:
                out = self.query_buffer
                self.query_buffer = None
                return out
            if self.data_buffer:
                out = self.data_buffer.pop(0)
                return out
            return ""

    def handle_read_terminated(self, term: str = "\n") -> str:
        """Read one terminated frame, raising timeout without consuming if ``term`` is absent."""
        with self._lock:
            if self.query_buffer is not None:
                if term not in self.query_buffer:
                    raise InstrumentTimeoutError("VISA timeout waiting for read termination")
                out = self.query_buffer
                self.query_buffer = None
                return out
            if self.data_buffer:
                if term not in self.data_buffer[0]:
                    raise InstrumentTimeoutError("VISA timeout waiting for read termination")
                return self.data_buffer.pop(0)
            raise InstrumentTimeoutError("VISA timeout on empty instrument output buffer")

    def handle_read_bytes(self, count: int, *, break_on_termchar: bool = False) -> bytes:
        """Read ``count`` bytes (or through ``\\n`` when ``break_on_termchar=True``)."""
        if count <= 0:
            raise ValueError(f"count must be > 0, got {count}")
        with self._lock:
            reading_query = False
            if self.query_buffer is not None:
                reading_query = True
                src = self.query_buffer
            elif self.data_buffer:
                src = self.data_buffer[0]
            else:
                raise InstrumentTimeoutError("VISA timeout on empty instrument output buffer")

            buf_bytes = src.encode("ascii")
            if break_on_termchar:
                lf_idx = buf_bytes.find(b"\n")
                if lf_idx != -1 and lf_idx < count:
                    take = lf_idx + 1
                elif len(buf_bytes) >= count:
                    take = count
                else:
                    raise InstrumentTimeoutError(
                        f"VISA timeout in read_bytes({count}): only {len(buf_bytes)} B available"
                    )
            else:
                if len(buf_bytes) < count:
                    raise InstrumentTimeoutError(
                        f"VISA timeout in read_bytes({count}): only {len(buf_bytes)} B available"
                    )
                take = count

            chunk = buf_bytes[:take]
            rem = buf_bytes[take:]
            if reading_query:
                self.query_buffer = rem.decode("ascii") if rem else None
            elif rem:
                self.data_buffer[0] = rem.decode("ascii")
            else:
                self.data_buffer.pop(0)
            return chunk

    def _dispatch_command(self, cmd: str) -> None:
        with self._lock:
            # Multi-command string check: FMT is explicitly forbidden in ';' chains!
            if ";" in cmd:
                parts = [p.strip() for p in cmd.split(";") if p.strip()]
                for p in parts:
                    if p.upper().startswith("FMT"):
                        self._push_error(103)
                        return
                for p in parts:
                    self._dispatch_single(p)
                return
            self._dispatch_single(cmd)

    def _dispatch_single(self, cmd: str) -> None:
        upper = cmd.upper()
        if upper == "*RST":
            self.reset_state()
            return
        if upper == "*IDN?":
            self.query_buffer = f"{self.inventory.raw_idn}\r\n"
            return
        if upper == "*OPC?":
            self.query_buffer = "1\r\n"
            return
        if upper == "*STB?":
            self.query_buffer = f"{self.read_stb()}\r\n"
            return
        if upper.startswith("UNT?"):
            arg = cmd[4:].strip()
            mode = int(arg) if arg else 0
            if mode not in (0, 1):
                self._push_error(120)
                return
            self.query_buffer = f"{self.inventory.format_unt(mode=mode)}\r\n"
            return
        if upper.startswith("ERR?"):
            arg = cmd[4:].strip()
            mode = int(arg) if arg else 0
            if mode == 1:
                code = self.error_queue[0] if self.error_queue else 0
                self.query_buffer = f"{code}\r\n"
            else:
                padded = (self.error_queue + [0, 0, 0, 0])[:4]
                self.query_buffer = ",".join(str(c) for c in padded) + "\r\n"
            self.error_queue.clear()
            return
        if upper.startswith("EMG?"):
            arg = cmd[4:].strip()
            code = int(arg)
            msg = _ERROR_MESSAGES.get(code, f"Unknown error {code}")
            self.query_buffer = f"{msg}\r\n"
            return
        if upper == "LOP?":
            statuses: list[str] = []
            model_upper = self.inventory.model.upper()
            if self.family == InstrumentFamily.B1500:
                max_slot = 10
            elif "E5262" in model_upper or "E5263" in model_upper:
                max_slot = 2
            else:
                max_slot = 8
            for slot in range(1, max_slot + 1):
                if slot not in self.inventory.slots or slot not in self.enabled_channels:
                    statuses.append("00")
                else:
                    statuses.append("01")
            self.query_buffer = "LOP" + ",".join(statuses) + "\r\n"
            return
        if upper.startswith("WZ?"):
            any_gt_2v = any(
                abs(self.forced_voltages.get(ch, 0.0)) > 2.0 for ch in self.enabled_channels
            )
            self.query_buffer = ("1\r\n" if any_gt_2v else "0\r\n")
            return
        if upper == "NUB?":
            if not self.data_buffer:
                self.query_buffer = "0\r\n"
            else:
                tok_count = len([t for t in self.data_buffer[0].split(",") if t.strip()])
                self.query_buffer = f"{tok_count}\r\n"
            return
        if upper == "WNU?":
            if not self.sweep:
                self.query_buffer = "0\r\n"
            else:
                self.query_buffer = (
                    f"{self.sweep.steps * self.sweep.mode.branch_multiplier}\r\n"
                )
            return
        if upper == "BC":
            self.data_buffer.clear()
            return
        if upper.startswith("CM "):
            val = int(cmd[3:].strip())
            if val not in (0, 1):
                self._push_error(120)
                return
            self.auto_cal_enabled = bool(val)
            return
        if upper.startswith("FMT"):
            arg = cmd[3:].strip()
            if not arg:
                self._push_error(102)
                return
            parts = [int(p.strip()) for p in arg.split(",")]
            fmt = parts[0]
            mode = parts[1] if len(parts) > 1 else 0
            if fmt not in {1, 2, 3, 4, 5, 11, 12, 15, 21, 22, 25}:
                self._push_error(120)
                return
            self.fmt = fmt
            self.fmt_mode = mode
            self.data_buffer.clear()
            return
        if upper == "ACH" or upper.startswith("ACH "):
            arg = cmd[3:].strip()
            if not arg:
                self.channel_map.clear()
                return
            try:
                parts = [int(x.strip()) for x in arg.split(",")]
            except ValueError:
                self._push_error(102)
                return
            if len(parts) == 1:
                actual = parts[0]
                if actual not in self.inventory.slots:
                    self._push_error(153)
                    return
                self.channel_map.pop(actual, None)
                return
            if len(parts) == 2:
                actual, program = parts
                if actual not in self.inventory.slots:
                    self._push_error(153)
                    return
                if not (1 <= program <= 10):
                    self._push_error(120)
                    return
                self.channel_map[program] = actual
                return
            self._push_error(102)
            return
        if upper == "CN" or upper.startswith("CN "):
            if self._any_high_voltage() and not self.interlock_closed:
                self.interlock_tripped_bit = True
                self._push_error(202)
                return
            arg = cmd[2:].strip()
            raw_chs = [int(x) for x in arg.split(",")] if arg else sorted(self.inventory.slots)
            chs = [self._resolve_slot(x) for x in raw_chs]
            for ch in chs:
                if ch not in self.inventory.slots:
                    self._push_error(153)
                    return
            changed = False
            for ch in chs:
                if ch in self.enabled_channels:
                    continue
                self.enabled_channels.add(ch)
                self.forced_voltages[ch] = 0.0
                self.forced_v_range[ch] = 12
                self.forced_icomp[ch] = 100e-6
                changed = True
            if changed:
                self._record_dc_transition_locked()
            return
        if upper == "CL" or upper.startswith("CL "):
            arg = cmd[2:].strip()
            if not arg:
                # Bare CL disables all channels even in high voltage state (p. 4-43).
                self.enabled_channels.clear()
                self.forced_voltages.clear()
                self.forced_v_range.clear()
                self.dz_saved.clear()
                return
            if self._any_high_voltage():
                self._push_error(204)
                return
            chs = [self._resolve_slot(int(x)) for x in arg.split(",")]
            for ch in chs:
                if ch not in self.inventory.slots:
                    self._push_error(153)
                    return
            for ch in chs:
                self.enabled_channels.discard(ch)
                self.forced_voltages.pop(ch, None)
                self.forced_v_range.pop(ch, None)
                self.dz_saved.pop(ch, None)
            return
        if upper == "IN" or upper.startswith("IN "):
            arg = cmd[2:].strip()
            if arg:
                chs = [self._resolve_slot(int(x)) for x in arg.split(",")]
            else:
                def _in_order_key(s: int) -> tuple[float, int]:
                    vr_fs = VOLTAGE_RANGE_FULLSCALE_V.get(abs(self.forced_v_range.get(s, 12)), 20.0)
                    rv_fs = VOLTAGE_RANGE_FULLSCALE_V.get(abs(self.rv.get(s, 0)), 0.0)
                    return (-max(vr_fs, rv_fs), s)

                chs = sorted(self.enabled_channels, key=_in_order_key)
            for ch in chs:
                if ch in self.enabled_channels:
                    self.forced_voltages[ch] = 0.0
                    self.forced_v_range[ch] = 12
                    self.forced_icomp[ch] = 100e-6
                    self._record_dc_transition_locked()
            return
        if upper == "DZ" or upper.startswith("DZ "):
            arg = cmd[2:].strip()
            chs = (
                [self._resolve_slot(int(x)) for x in arg.split(",")]
                if arg
                else list(self.enabled_channels)
            )
            for ch in chs:
                if ch in self.enabled_channels:
                    self.dz_saved[ch] = (
                        self.forced_voltages.get(ch, 0.0),
                        self.forced_icomp.get(ch, 100e-6),
                    )
                    self.forced_voltages[ch] = 0.0
                    self._record_dc_transition_locked()
            return
        if upper.startswith("FL"):
            rest = cmd[2:].strip()
            # Reject space-separated legacy bug like "FL 1 1,2,3" -> error 102!
            if " " in rest:
                self._push_error(102)
                return
            parts = [int(x) for x in rest.split(",") if x]
            if not parts or parts[0] not in (0, 1):
                self._push_error(120)
                return
            en = bool(parts[0])
            targets = (
                [self._resolve_slot(x) for x in parts[1:]]
                if len(parts) > 1
                else sorted(self.inventory.slots)
            )
            for ch in targets:
                if ch not in self.inventory.slots:
                    self._push_error(153)
                    return
                self.fl_enabled[ch] = en
            return
        if upper.startswith("AAD "):
            raw_ch, adc = [int(x.strip()) for x in cmd[4:].split(",")]
            ch = self._resolve_slot(raw_ch)
            if ch not in self.inventory.slots:
                self._push_error(153)
                return
            self.aad[ch] = ADCType(adc)
            return
        if upper.startswith("AIT "):
            parts = [int(x.strip()) for x in cmd[4:].split(",")]
            adc = ADCType(parts[0])
            mode = parts[1]
            if mode not in (0, 1, 2):
                self._push_error(120)
                return
            default_n = 1 if adc == ADCType.HSADC else (6 if mode == 0 else 3)
            n = parts[2] if len(parts) > 2 else default_n
            max_n = (100 if mode == 2 else 1023) if adc == ADCType.HSADC else (
                100 if mode == 2 else 127
            )
            if not (1 <= n <= max_n):
                self._push_error(120)
                return
            self.ait[adc] = (mode, n)
            return
        if upper.startswith("AZ "):
            self.az_enabled = bool(int(cmd[3:].strip()))
            return
        if upper.startswith("WAT "):
            parts = [float(x.strip()) for x in cmd[4:].split(",")]
            wtype = int(parts[0])
            allowed_wtypes = (1, 2, 3) if self.family == InstrumentFamily.B1500 else (1, 2)
            if wtype not in allowed_wtypes:
                self._push_error(120)
                return
            self.wat[wtype] = (parts[1], parts[2] if len(parts) > 2 else 0.0)
            return
        if upper.startswith("MM "):
            parts = [int(x.strip()) for x in cmd[3:].split(",")]
            self.mm_mode = parts[0]
            self.mm_program_channels = parts[1:]
            self.mm_channels = [self._resolve_slot(c) for c in self.mm_program_channels]
            for ch in self.mm_channels:
                if ch not in self.inventory.slots:
                    self._push_error(153)
                    return
            return
        if upper.startswith("CMM "):
            raw_ch, mode = [int(x.strip()) for x in cmd[4:].split(",")]
            ch = self._resolve_slot(raw_ch)
            if ch not in self.inventory.slots:
                self._push_error(153)
                return
            self.cmm[ch] = mode
            return
        if upper.startswith("RI "):
            raw_ch, rng = [int(x.strip()) for x in cmd[3:].split(",")]
            ch = self._resolve_slot(raw_ch)
            cap = self.inventory.slots.get(ch)
            if cap is None:
                self._push_error(153)
                return
            if rng not in cap.valid_i_meas_ranges:
                self._push_error(124)
                return
            self.ri[ch] = rng
            return
        if upper.startswith("RV "):
            raw_ch, rng = [int(x.strip()) for x in cmd[3:].split(",")]
            ch = self._resolve_slot(raw_ch)
            cap = self.inventory.slots.get(ch)
            if cap is None:
                self._push_error(153)
                return
            if rng not in cap.valid_v_meas_ranges:
                self._push_error(124)
                return
            self.rv[ch] = rng
            return
        if upper.startswith("WT "):
            self.wt = tuple(float(x.strip()) for x in cmd[3:].split(","))
            return
        if upper.startswith("WM "):
            parts = [int(x.strip()) for x in cmd[3:].split(",")]
            self.wm_abort = parts[0]
            self.wm_post = parts[1] if len(parts) > 1 else 1
            return
        if upper.startswith("TSC "):
            self.tsc_enabled = bool(int(cmd[4:].strip()))
            return
        if upper == "TSR":
            return
        if upper.startswith("DV "):
            parts = [x.strip() for x in cmd[3:].split(",")]
            prog_ch = int(parts[0])
            ch = self._resolve_slot(prog_ch)
            v_range = int(parts[1])
            voltage = float(parts[2])
            icomp = float(parts[3]) if len(parts) >= 4 else self.forced_icomp.get(ch, 100e-6)
            cap = self.inventory.slots.get(ch)
            if cap is None:
                self._push_error(153)
                return
            if ch not in self.enabled_channels:
                self._push_error(200)
                return
            if v_range not in cap.valid_v_source_ranges or abs(voltage) > cap.max_voltage_v:
                self._push_error(124)
                return
            if abs(voltage) > 42.0 and not self.interlock_closed:
                self.interlock_tripped_bit = True
                self._push_error(202)
                return
            range_floor_v = VOLTAGE_RANGE_FULLSCALE_V.get(v_range) if v_range > 0 else None
            if abs(icomp) > cap.max_icomp_for_voltage(abs(voltage), output_range_v=range_floor_v):
                self._push_error(123)
                return
            v_actual = quantize_dac_voltage_v(
                voltage,
                source_range_code=v_range,
                source_module_type=cap.module_type,
                sweep_peak_v=abs(voltage),
            )
            eff_fs, _ = normal_voltage_range_fullscale_v(
                abs(voltage),
                source_range_code=v_range,
                source_module_type=cap.module_type,
            )
            self.forced_voltages[ch] = v_actual
            self.forced_v_range[ch] = (
                v_range
                if v_range != 0
                else _FULLSCALE_V_TO_RANGE_CODE.get(eff_fs, 12)
            )
            self.forced_icomp[ch] = abs(icomp)
            self._record_dc_transition_locked()
            return
        if upper.startswith("WV "):
            parts = [x.strip() for x in cmd[3:].split(",")]
            prog_ch = int(parts[0])
            ch = self._resolve_slot(prog_ch)
            mode = SweepMode(int(parts[1]))
            v_range = int(parts[2])
            start_v = float(parts[3])
            stop_v = float(parts[4])
            steps = int(parts[5])
            icomp = float(parts[6]) if len(parts) >= 7 else self.forced_icomp.get(ch, 100e-6)
            pcomp = float(parts[7]) if len(parts) >= 8 else None
            cap = self.inventory.slots.get(ch)
            if cap is None:
                self._push_error(153)
                return
            peak_v = max(abs(start_v), abs(stop_v))
            max_steps = max_sweep_steps_for_family(self.family)
            if not (1 <= steps <= max_steps):
                self._push_error(120)
                return
            if v_range not in cap.valid_v_source_ranges or peak_v > cap.max_voltage_v:
                self._push_error(124)
                return
            if pcomp is not None:
                if not math.isfinite(pcomp) or pcomp < 0.001 or pcomp > cap.max_power_w:
                    self._push_error(123)
                    return
                hw_max_i = cap.max_icomp_for_voltage(0.0)
            else:
                range_floor_v = VOLTAGE_RANGE_FULLSCALE_V.get(v_range) if v_range > 0 else None
                hw_max_i = cap.max_icomp_for_voltage(peak_v, output_range_v=range_floor_v)
            if abs(icomp) > hw_max_i:
                self._push_error(123)
                return
            if mode.is_log and (start_v == 0.0 or stop_v == 0.0 or start_v * stop_v < 0):
                self._push_error(130)
                return
            self.sweep = _SweepConfig(
                channel=ch,
                mode=mode,
                v_range=v_range,
                start_v=start_v,
                stop_v=stop_v,
                steps=steps,
                icomp_a=abs(icomp),
                pcomp_w=pcomp,
                program_channel=prog_ch,
            )
            return
        if upper == "AB":
            self._abort_event.set()
            return
        if upper == "XE":
            if self.mm_mode is None or not self.mm_channels:
                self._push_error(214)
                return
            if self.sweep is None:
                self._push_error(220)
                return
            if (
                max(abs(self.sweep.start_v), abs(self.sweep.stop_v)) > 42.0
                and not self.interlock_closed
            ):
                self.interlock_tripped_bit = True
                self._push_error(202)
                return
            self._start_xe()
            return

        self._push_error(100)

    def _compute_sweep_grid(self, cfg: _SweepConfig) -> list[float]:
        return list(compute_sweep_grid(cfg.mode, cfg.start_v, cfg.stop_v, cfg.steps))

    def _format_num(self, value: float, *, digits: int) -> str:
        # Format 12-char (FMT 1/5) or 13-char (FMT 11/15/21/25) mantissa/exponent.
        prec = digits - 7  # e.g. +1.234560E+00 -> 13 chars has 6 decimal digits.
        s = f"{value:+.{prec}E}"
        mant, exp = s.split("E")
        exp_sign = exp[0]
        exp_digits = f"{int(exp[1:]):02d}"
        return f"{mant}E{exp_sign}{exp_digits}"

    def _encode_meas_token(
        self,
        slot: int,
        dtype: str,
        value: float,
        flags: StatusFlag,
        *,
        is_sentinel: bool = False,
    ) -> str:
        ch_char = SLOT_TO_CHANNEL_CHAR[slot]
        if self.fmt in (21, 25):
            wire_flags = flags & ~StatusFlag.FORCE_SATURATION
            if flags & StatusFlag.FORCE_SATURATION:
                wire_flags |= StatusFlag.OSCILLATION_OR_FORCE_SATURATION
            eee = f"{int(wire_flags):03d}"
            num = "+199.9999E+99" if is_sentinel else self._format_num(value, digits=13)
            return f"{eee}{ch_char}{dtype}{num}"
        digits = 12 if self.fmt in (1, 5) else 13
        if flags & (StatusFlag.ADC_OVERFLOW | StatusFlag.INVALID_DATA) or is_sentinel:
            a = "V"
            num = "+199.999E+99" if digits == 12 else "+199.9999E+99"
        elif flags & StatusFlag.OSCILLATION_OR_FORCE_SATURATION:
            a = "X"
            num = self._format_num(value, digits=digits)
        elif flags & StatusFlag.FORCE_SATURATION:
            a = "F"
            num = self._format_num(value, digits=digits)
        elif flags & StatusFlag.THIS_COMPLIANCE:
            a = "C"
            num = self._format_num(value, digits=digits)
        elif flags & StatusFlag.OTHER_COMPLIANCE:
            a = "T"
            num = self._format_num(value, digits=digits)
        else:
            a = "N"
            num = self._format_num(value, digits=digits)
        return f"{a}{ch_char}{dtype}{num}"

    def _encode_source_token(self, slot: int, value: float, *, is_last: bool) -> str:
        ch_char = SLOT_TO_CHANNEL_CHAR[slot]
        marker = "E" if is_last else "W"
        if self.fmt in (21, 25):
            num = self._format_num(value, digits=13)
            return f"  {marker}{ch_char}v{num}"
        digits = 12 if self.fmt in (1, 5) else 13
        num = self._format_num(value, digits=digits)
        return f"{marker}{ch_char}V{num}"

    def _format_buffer_payload(self, tokens: list[str], *, aborted: bool = False) -> str:
        # FMT 5/15/25 terminate with comma (Table 4-11 p. 4-60); mid-sweep AB on FMT 1/11/21
        # omits CR/LF/EOI so line-terminated read() times out like a physical E5270B.
        if self.fmt in (5, 15, 25):
            return ",".join(tokens) + ","
        if aborted:
            return ",".join(tokens)
        return ",".join(tokens) + "\r\n"

    def _estimated_adc_step_time_s(self) -> float:
        """Approximate per-step integration + ranging time for offline speed benchmarks."""
        if not self.mm_channels:
            return 0.0
        az_mult = 2.0 if self.az_enabled else 1.0
        all_hsadc = all(self.aad.get(ch, ADCType.HSADC) == ADCType.HSADC for ch in self.mm_channels)
        all_fixed = all(
            (self.rv.get(ch, 0) < 0)
            if self.cmm.get(ch, 0) in (2, 3)
            else (self.ri.get(ch, 0) < 0)
            for ch in self.mm_channels
        )
        ch_times: list[float] = []
        for ch in self.mm_channels:
            adc = self.aad.get(ch, ADCType.HSADC)
            ait_mode, ait_n = self.ait.get(adc, (0, 1))
            if adc == ADCType.HSADC:
                if ait_mode == 2:
                    t_ch = (ait_n / 60.0) * az_mult
                elif ait_mode == 1:
                    t_ch = max(0.0005, ait_n * 0.00002) * az_mult
                else:
                    t_ch = max(0.00064, ait_n * 0.00064) * az_mult
            else:
                if ait_mode == 2:
                    t_ch = (ait_n / 60.0) * az_mult
                elif ait_mode == 1:
                    t_ch = max(0.002, ait_n * 0.001) * az_mult
                else:
                    t_ch = max(0.0167, ait_n * 0.0167) * az_mult
            is_fixed = (
                (self.rv.get(ch, 0) < 0)
                if self.cmm.get(ch, 0) in (2, 3)
                else (self.ri.get(ch, 0) < 0)
            )
            if not is_fixed:
                t_ch += 0.0025  # simulated auto-range overhead
            ch_times.append(t_ch)
        raw_s = max(ch_times) if (all_hsadc and all_fixed) else sum(ch_times)
        return max(0.0, raw_s * self.timing_scale)

    def _effective_step_delay_s(self) -> float:
        wt_sdelay = self.wt[2] if len(self.wt) >= 3 else 0.0
        if self.step_delay_sim_s > 0.0:
            return self.step_delay_sim_s
        if self.simulate_adc_timing:
            return wt_sdelay + self._estimated_adc_step_time_s()
        return wt_sdelay

    def _start_xe(self) -> None:
        self._abort_event.clear()
        self.executing_xe = True
        self.set_ready = False
        gen = self._clear_generation

        if self._effective_step_delay_s() <= 0.0:
            self._run_sweep_loop(gen)
        else:
            self._sweep_thread = threading.Thread(
                target=self._run_sweep_loop,
                args=(gen,),
                daemon=True,
            )
            self._sweep_thread.start()

    def _resolve_slot(self, program_ch: int) -> int:
        return self.channel_map.get(program_ch, program_ch)

    def _compute_clamped_currents_locked(
        self,
        voltages: dict[int, float],
        raw_currents: dict[int, float],
        *,
        sweep_cfg: _SweepConfig | None = None,
    ) -> tuple[dict[int, float], dict[int, bool]]:
        clamped: dict[int, float] = {}
        ch_comp_hit: dict[int, bool] = {}

        def _icomp_for(ch: int) -> float:
            if sweep_cfg is not None and ch == sweep_cfg.channel:
                return sweep_cfg.icomp_a
            return self.forced_icomp.get(ch, 100e-6)

        candidate_pair: tuple[int, int] | None = None
        if (
            isinstance(self.dut, ResistorDUT)
            and self.dut.slot_b is not None
            and self.dut.slot_a in self.enabled_channels
            and self.dut.slot_b in self.enabled_channels
        ):
            candidate_pair = (self.dut.slot_a, self.dut.slot_b)
        elif len(self.enabled_channels) == 2:
            ch_a, ch_b = sorted(self.enabled_channels)
            if math.isclose(
                raw_currents.get(ch_a, 0.0),
                -raw_currents.get(ch_b, 0.0),
                rel_tol=1e-9,
                abs_tol=1e-15,
            ):
                candidate_pair = (ch_a, ch_b)

        series_resistor_pair: tuple[int, int] | None = None
        if candidate_pair is not None:
            slot_a, slot_b = candidate_pair
            i_raw_a = raw_currents.get(slot_a, 0.0)
            i_raw_b = raw_currents.get(slot_b, 0.0)
            eff_icomp_a = self._effective_polarity_icomp(
                slot_a, _icomp_for(slot_a), voltages.get(slot_a, 0.0), i_raw_a
            )
            eff_icomp_b = self._effective_polarity_icomp(
                slot_b, _icomp_for(slot_b), voltages.get(slot_b, 0.0), i_raw_b
            )
            i_lim = min(eff_icomp_a, eff_icomp_b)
            if abs(i_raw_a) >= i_lim and i_raw_a != 0.0:
                i_c = math.copysign(i_lim, i_raw_a)
                clamped[slot_a] = i_c
                clamped[slot_b] = -i_c
                ch_comp_hit[slot_a] = eff_icomp_a <= eff_icomp_b + 1e-18
                ch_comp_hit[slot_b] = eff_icomp_b <= eff_icomp_a + 1e-18
                series_resistor_pair = (slot_a, slot_b)

        for ch in self.enabled_channels:
            if series_resistor_pair is not None and ch in series_resistor_pair:
                continue
            i_raw = raw_currents.get(ch, 0.0)
            eff_icomp = self._effective_polarity_icomp(
                ch, _icomp_for(ch), voltages.get(ch, 0.0), i_raw
            )
            hit = abs(i_raw) >= eff_icomp
            i_meas = math.copysign(eff_icomp, i_raw) if hit and i_raw != 0.0 else i_raw
            clamped[ch] = i_meas
            ch_comp_hit[ch] = hit

        return clamped, ch_comp_hit

    def _record_dc_transition_locked(self) -> None:
        if not self.enabled_channels:
            return
        voltages = {ch: self.forced_voltages.get(ch, 0.0) for ch in sorted(self.enabled_channels)}
        raw_currents = self.dut.evaluate(voltages, temperature_k=self.temperature_k)
        clamped, _ = self._compute_clamped_currents_locked(voltages, raw_currents, sweep_cfg=None)
        self.transient_current_trace.append(clamped)

    def _solve_single_compliant_voltage(
        self,
        voltages: dict[int, float],
        ch: int,
        target_i: float,
    ) -> float | None:
        v_hi = voltages.get(ch, 0.0)

        def _f(v_trial: float) -> float:
            probe_v = dict(voltages)
            probe_v[ch] = v_trial
            eval_i = self.dut.evaluate(probe_v, temperature_k=self.temperature_k).get(ch, 0.0)
            return eval_i - target_i

        f_hi = _f(v_hi)
        tol = 1e-6 * max(abs(target_i), 1e-12) + 1e-15
        if abs(f_hi) <= tol:
            return v_hi

        cand_refs = list(dict.fromkeys([0.0] + [voltages[o] for o in sorted(voltages) if o != ch]))
        bracket: tuple[float, float, float, float] | None = None
        for ref_v in cand_refs:
            f_ref = _f(ref_v)
            if abs(f_ref) <= tol:
                return ref_v
            if (f_ref < 0.0 < f_hi) or (f_hi < 0.0 < f_ref):
                bracket = (ref_v, v_hi, f_ref, f_hi)
                break
        if bracket is None:
            return None

        a_v, b_v, f_a, _f_b = bracket
        for _ in range(64):
            mid = 0.5 * (a_v + b_v)
            f_m = _f(mid)
            if abs(f_m) <= tol:
                a_v = b_v = mid
                break
            if (f_a < 0.0 < f_m) or (f_m < 0.0 < f_a):
                b_v = mid
            else:
                a_v = mid
                f_a = f_m
        return 0.5 * (a_v + b_v)

    def _solve_compliant_measured_voltages(
        self,
        voltages: dict[int, float],
        clamped: dict[int, float],
        ch_comp_hit: dict[int, bool],
        *,
        sweep_cfg: _SweepConfig | None = None,
    ) -> tuple[dict[int, float], set[int]]:
        """Solve actual terminal voltage(s) when a channel operates in current compliance."""
        meas_v = dict(voltages)
        unavail: set[int] = set()
        compliant_chs = [ch for ch, hit in ch_comp_hit.items() if hit]
        if not compliant_chs:
            return meas_v, unavail

        if isinstance(self.dut, ResistorDUT):
            r = self.dut.resistance_ohm
            if self.dut.slot_b is None:
                if ch_comp_hit.get(self.dut.slot_a, False):
                    meas_v[self.dut.slot_a] = clamped.get(self.dut.slot_a, 0.0) * r
                unsolved = [ch for ch in compliant_chs if ch != self.dut.slot_a]
                if not unsolved:
                    return meas_v, unavail
            else:
                sa, sb = self.dut.slot_a, self.dut.slot_b
                hit_a = ch_comp_hit.get(sa, False)
                hit_b = ch_comp_hit.get(sb, False)
                if hit_a and hit_b:
                    unavail.update((sa, sb))
                elif hit_a:
                    meas_v[sa] = voltages.get(sb, 0.0) + clamped.get(sa, 0.0) * r
                elif hit_b:
                    meas_v[sb] = voltages.get(sa, 0.0) - clamped.get(sa, 0.0) * r
                unsolved = [ch for ch in compliant_chs if ch not in (sa, sb)]
                if not unsolved:
                    return meas_v, unavail
            unavail.update(unsolved)
            return meas_v, unavail

        if len(compliant_chs) == 1:
            ch = compliant_chs[0]
            v_sol = self._solve_single_compliant_voltage(voltages, ch, clamped.get(ch, 0.0))
            if v_sol is None:
                unavail.add(ch)
            else:
                meas_v[ch] = v_sol
            return meas_v, unavail

        def _icomp_for(slot_ch: int) -> float:
            if sweep_cfg is not None and slot_ch == sweep_cfg.channel:
                return sweep_cfg.icomp_a
            return self.forced_icomp.get(slot_ch, 100e-6)

        consistent_solutions: list[tuple[int, float]] = []
        for cand_ch in compliant_chs:
            v_sol = self._solve_single_compliant_voltage(
                voltages, cand_ch, clamped.get(cand_ch, 0.0)
            )
            if v_sol is None:
                continue
            trial_v = dict(voltages)
            trial_v[cand_ch] = v_sol
            trial_raw = self.dut.evaluate(trial_v, temperature_k=self.temperature_k)
            others_within_limit = True
            for other_ch in self.enabled_channels:
                if other_ch == cand_ch:
                    continue
                other_i = trial_raw.get(other_ch, 0.0)
                eff_icomp_other = self._effective_polarity_icomp(
                    other_ch, _icomp_for(other_ch), trial_v.get(other_ch, 0.0), other_i
                )
                if abs(other_i) >= eff_icomp_other * (1.0 - 1e-6):
                    others_within_limit = False
                    break
            if others_within_limit:
                consistent_solutions.append((cand_ch, v_sol))

        if len(consistent_solutions) == 1:
            dom_ch, dom_v = consistent_solutions[0]
            meas_v[dom_ch] = dom_v
            for c in list(self.enabled_channels):
                ch_comp_hit[c] = c == dom_ch
            return meas_v, unavail

        unavail.update(compliant_chs)
        return meas_v, unavail

    def _effective_polarity_icomp(
        self,
        slot: int,
        configured_icomp: float,
        v_forced: float,
        i_raw: float,
    ) -> float:
        if i_raw == 0.0:
            return configured_icomp
        # Keysight 9018-01855 pp. 6-9–6-10: 0 V defaults to positive polarity; opposite
        # polarity increases the active compliance limit by 2.5%–12% of the covering range.
        same_polarity_positive = v_forced >= 0.0
        is_opposite = (i_raw < 0.0) if same_polarity_positive else (i_raw > 0.0)
        if not is_opposite:
            return configured_icomp
        cap = self.inventory.slots.get(slot)
        if cap is not None:
            return cap.opposite_polarity_compliance_a(configured_icomp)
        return worst_case_compliance_current_a(configured_icomp)

    def _run_sweep_loop(self, clear_gen: int) -> None:
        assert self.sweep is not None
        cfg = self.sweep
        grid = self._compute_sweep_grid(cfg)
        sweep_cap = self.inventory.slots.get(cfg.channel)
        sweep_mod = sweep_cap.module_type if sweep_cap is not None else None
        peak_v = max(abs(cfg.start_v), abs(cfg.stop_v))
        start_actual = quantize_dac_voltage_v(
            cfg.start_v,
            source_range_code=cfg.v_range,
            source_module_type=sweep_mod,
            sweep_peak_v=peak_v,
            power_compliance_w=cfg.pcomp_w,
            current_compliance_a=cfg.icomp_a,
        )
        stop_actual = quantize_dac_voltage_v(
            cfg.stop_v,
            source_range_code=cfg.v_range,
            source_module_type=sweep_mod,
            sweep_peak_v=peak_v,
            power_compliance_w=cfg.pcomp_w,
            current_compliance_a=cfg.icomp_a,
        )
        tokens: list[str] = []
        t_step = 0.0
        step_delay = self._effective_step_delay_s()

        for idx, v_sweep in enumerate(grid):
            v_actual = quantize_dac_voltage_v(
                v_sweep,
                source_range_code=cfg.v_range,
                source_module_type=sweep_mod,
                sweep_peak_v=peak_v,
                power_compliance_w=cfg.pcomp_w,
                current_compliance_a=cfg.icomp_a,
            )

            if self._abort_event.is_set():
                # AB stops sweep and returns sweep channel to start value (no dummy fill).
                with self._lock:
                    if clear_gen != self._clear_generation:
                        return
                    self.forced_voltages[cfg.channel] = start_actual
                    if tokens:
                        self.data_buffer.append(
                            self._format_buffer_payload(tokens, aborted=True)
                        )
                    self.executing_xe = False
                    self.set_ready = True
                return

            if step_delay > 0.0:
                time.sleep(step_delay)
                if self._abort_event.is_set():
                    with self._lock:
                        if clear_gen != self._clear_generation:
                            return
                        self.forced_voltages[cfg.channel] = start_actual
                        if tokens:
                            self.data_buffer.append(
                                self._format_buffer_payload(tokens, aborted=True)
                            )
                        self.executing_xe = False
                        self.set_ready = True
                    return

            with self._lock:
                if clear_gen != self._clear_generation:
                    return
                self.forced_voltages[cfg.channel] = v_actual
                voltages = dict(self.forced_voltages)
                raw_currents = self.dut.evaluate(voltages, temperature_k=self.temperature_k)
                clamped, ch_comp_hit = self._compute_clamped_currents_locked(
                    voltages, raw_currents, sweep_cfg=cfg
                )

                meas_voltages, unavail_v_chs = self._solve_compliant_measured_voltages(
                    voltages, clamped, ch_comp_hit, sweep_cfg=cfg
                )
                if any(ch_comp_hit.values()) and not unavail_v_chs:
                    re_raw_currents = self.dut.evaluate(
                        meas_voltages, temperature_k=self.temperature_k
                    )
                    re_clamped, re_comp_hit = self._compute_clamped_currents_locked(
                        meas_voltages, re_raw_currents, sweep_cfg=cfg
                    )
                    newly_compliant = [
                        ch
                        for ch, hit in re_comp_hit.items()
                        if hit and not ch_comp_hit.get(ch, False)
                    ]
                    if newly_compliant:
                        unavail_v_chs.update(ch for ch, hit in ch_comp_hit.items() if hit)
                        unavail_v_chs.update(newly_compliant)
                    for ch in self.enabled_channels:
                        if ch_comp_hit.get(ch, False):
                            continue
                        clamped[ch] = re_clamped.get(ch, 0.0)
                        if ch in newly_compliant:
                            ch_comp_hit[ch] = True

                # Fixed current range (RI < 0) and fixed voltage range (RV < 0) overflow checks.
                ch_overrange: dict[int, bool] = {}
                for ch in self.enabled_channels:
                    cmm_mode = self.cmm.get(ch, 0)
                    overrange = False
                    if cmm_mode in (2, 3):
                        rv_code = self.rv.get(ch, 0)
                        if rv_code < 0 and ch not in unavail_v_chs:
                            v_fs = VOLTAGE_RANGE_FULLSCALE_V.get(abs(rv_code))
                            if v_fs is not None and abs(meas_voltages.get(ch, 0.0)) > v_fs * 1.15:
                                overrange = True
                    else:
                        ri_code = self.ri.get(ch, 0)
                        if ri_code < 0:
                            fs = CURRENT_RANGE_FULLSCALE_A[abs(ri_code)]
                            if abs(clamped.get(ch, 0.0)) > fs * 1.15:
                                overrange = True
                    ch_overrange[ch] = overrange

            any_comp = any(ch_comp_hit.values())
            any_overrange = any(ch_overrange.values())
            pcomp_hit = False
            if cfg.pcomp_w is not None:
                op_v = (
                    meas_voltages.get(cfg.channel, v_actual)
                    if cfg.channel not in unavail_v_chs
                    else v_actual
                )
                power = abs(op_v * clamped.get(cfg.channel, 0.0))
                if power > cfg.pcomp_w:
                    pcomp_hit = True

            auto_aborted = (
                ((self.wm_abort == 2 or cfg.pcomp_w is not None) and (any_comp or any_overrange))
                or pcomp_hit
            )
            is_last = (idx == len(grid) - 1) or auto_aborted

            t_step += 0.002
            prog_chs = (
                self.mm_program_channels
                if len(self.mm_program_channels) == len(self.mm_channels)
                else self.mm_channels
            )
            src_prog_ch = cfg.program_channel if cfg.program_channel is not None else cfg.channel
            for prog_ch, ch in zip(prog_chs, self.mm_channels):
                if self.tsc_enabled:
                    t_str = self._format_num(t_step, digits=13 if self.fmt >= 11 else 12)
                    prefix = "000" if self.fmt in (21, 25) else "N"
                    ch_c = SLOT_TO_CHANNEL_CHAR[prog_ch]
                    tokens.append(f"{prefix}{ch_c}T{t_str}")

                cmm_mode = self.cmm.get(ch, 0)
                meas_dtype = "V" if cmm_mode in (2, 3) else "I"
                v_unavail = meas_dtype == "V" and ch in unavail_v_chs
                flags = StatusFlag.NONE
                if ch_comp_hit.get(ch, False):
                    flags |= StatusFlag.THIS_COMPLIANCE
                elif any_comp:
                    flags |= StatusFlag.OTHER_COMPLIANCE
                if ch_overrange.get(ch, False) or auto_aborted or v_unavail:
                    flags |= StatusFlag.ADC_OVERFLOW | StatusFlag.INVALID_DATA

                val = (
                    meas_voltages.get(ch, 0.0)
                    if meas_dtype == "V"
                    else clamped.get(ch, 0.0)
                )
                if (
                    self._noise_rng is not None
                    and not (auto_aborted or v_unavail)
                    and not ch_comp_hit.get(ch, False)
                    and not ch_overrange.get(ch, False)
                ):
                    adc_used = self.aad.get(ch, ADCType.HSADC)
                    _, ait_n = self.ait.get(adc_used, (0, 1))
                    base_sigma = 1.5e-12 if adc_used == ADCType.HRADC else 2.5e-11
                    if self.az_enabled:
                        base_sigma *= 0.7
                    val += self._noise_rng.gauss(0.0, base_sigma / math.sqrt(max(1, ait_n)))
                tokens.append(
                    self._encode_meas_token(
                        prog_ch,
                        meas_dtype,
                        val,
                        flags,
                        is_sentinel=(auto_aborted or v_unavail),
                    )
                )

            if self.fmt_mode == 1:
                tokens.append(self._encode_source_token(src_prog_ch, v_actual, is_last=is_last))

            if auto_aborted:
                with self._lock:
                    if clear_gen != self._clear_generation:
                        return
                    self._push_error(227)
                    self.forced_voltages[cfg.channel] = start_actual
                    self.data_buffer.append(self._format_buffer_payload(tokens))
                    self.executing_xe = False
                    self.set_ready = True
                return

        with self._lock:
            if clear_gen != self._clear_generation:
                return
            self.forced_voltages[cfg.channel] = stop_actual if self.wm_post == 2 else start_actual
            self.data_buffer.append(self._format_buffer_payload(tokens))
            self.executing_xe = False
            self.set_ready = True


def create_sim_transport(
    resource: str,
    *,
    asu_slots: frozenset[int] = frozenset(),
    **kwargs: object,
) -> MockVisaTransport:
    """Create a MockVisaTransport for ``sim://...`` URIs."""
    from pyvar3.sim.transport import MockVisaTransport

    norm = resource.strip().lower()
    asu_set = frozenset(asu_slots)
    sim_kwargs = dict(kwargs)
    explicit_inv = sim_kwargs.get("inventory")
    if explicit_inv is None and asu_set:
        base_inv = (
            default_b1500_inventory(verified_via_discovery=True)
            if norm == "sim://b1500"
            else default_lab_e5270b_inventory(verified_via_discovery=True)
        )
        for s in sorted(asu_set):
            cap = base_inv.slots.get(s)
            if cap is None:
                raise ValueError(
                    f"ASU cannot be attached to empty or missing simulator slot {s}"
                )
            if cap.module_type not in ASU_ELIGIBLE_MODULE_TYPES:
                raise ValueError(
                    f"ASU cannot be attached to {cap.module_type.value} in slot {s}"
                )
        sim_kwargs["inventory"] = (
            default_b1500_inventory(asu_slots=asu_set, verified_via_discovery=True)
            if norm == "sim://b1500"
            else default_lab_e5270b_inventory(asu_slots=asu_set, verified_via_discovery=True)
        )

    if norm in ("sim://e5270b", "sim://e5270b-nmos"):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=MosfetDUT(gate_slot=4, drain_slot=1, source_slot=2, bulk_slot=3, polarity="nmos"),
            **sim_kwargs,  # type: ignore[arg-type]
        )
    elif norm == "sim://e5270b-pmos":
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=MosfetDUT(gate_slot=4, drain_slot=1, source_slot=2, bulk_slot=3, polarity="pmos"),
            **sim_kwargs,  # type: ignore[arg-type]
        )
    elif norm == "sim://e5270b-resistor":
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            **sim_kwargs,  # type: ignore[arg-type]
        )
    elif norm == "sim://b1500":
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.B1500,
            dut=MosfetDUT(gate_slot=2, drain_slot=1, source_slot=3, bulk_slot=4, polarity="nmos"),
            **sim_kwargs,  # type: ignore[arg-type]
        )
    elif norm == "sim://model335":
        from pyvar3.sim.model335_emulator import Model335Emulator

        m335_emu = Model335Emulator(**sim_kwargs)  # type: ignore[arg-type]
        return MockVisaTransport(m335_emu)
    elif norm == "sim://model335-fast":
        from pyvar3.sim.model335_emulator import Model335Emulator

        sim_kwargs.setdefault("time_scale", 200.0)
        sim_kwargs.setdefault("noise_sigma_k", 0.01)
        m335_emu = Model335Emulator(**sim_kwargs)  # type: ignore[arg-type]
        return MockVisaTransport(m335_emu)
    else:
        raise ValueError(f"Unknown simulator URI: {resource!r}")

    return MockVisaTransport(emu)
