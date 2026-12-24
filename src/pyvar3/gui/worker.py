"""Background worker threads keeping VISA I/O and SweepEngine off the Qt event loop."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pyvar3.engine.sweep_engine import RunResult, SweepEngine
from pyvar3.exceptions import (
    MeasurementAbortedError,
    PyVARError,
    SafetyLatchError,
    SafetyViolationError,
)
from pyvar3.experiment.plan import ExperimentPlan
from pyvar3.gui.event_queue import BoundedUiEventQueue
from pyvar3.hil.bringup import run_read_only_probe, run_verified_safe_shutdown
from pyvar3.instruments.b1500 import B1500Backend
from pyvar3.instruments.capabilities import InstrumentFamily, MainframeInventory
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.model335 import Model335Backend, ThermalSnapshot
from pyvar3.instruments.resource_id import is_sim_resource
from pyvar3.instruments.safety import CancellationToken, SafetyLatch
from pyvar3.sim.dut_models import MosfetDUT, ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.model335_emulator import Model335Emulator
from pyvar3.sim.transport import MockVisaTransport


@dataclass(frozen=True)
class SweepLaunchSpec:
    """Immutable snapshot captured when Start is clicked (mid-run edits cannot mutate it)."""

    plan: ExperimentPlan
    resource: str
    out_dir: Path
    thermal_resource: str | None = None
    inventory: MainframeInventory | None = None
    asu_slots: frozenset[int] = frozenset()
    allow_unvalidated_serial: bool = False
    allow_mixed_sim_live: bool = False


def resolve_family(plan: ExperimentPlan, resource: str) -> InstrumentFamily:
    rl = resource.strip().lower()
    if rl.startswith("sim://b1500"):
        return InstrumentFamily.B1500
    if rl.startswith("sim://e5270b"):
        return InstrumentFamily.E5270B
    return plan.instrument_family


def build_backends(
    spec: SweepLaunchSpec,
) -> tuple[E5270BBackend | B1500Backend, Model335Backend | None]:
    """Instantiate SMU and optional Model 335 backends matching CLI rules identically."""
    family = resolve_family(spec.plan, spec.resource)
    th_res = spec.thermal_resource.strip() if spec.thermal_resource else ""
    smu_is_sim = is_sim_resource(spec.resource)
    if th_res:
        th_is_sim = is_sim_resource(th_res)
        if smu_is_sim != th_is_sim and not spec.allow_mixed_sim_live:
            raise SafetyViolationError(
                [
                    "Refusing mixed live and simulated instruments "
                    f"(resource={spec.resource!r} sim={smu_is_sim}, "
                    f"thermal_resource={th_res!r} sim={th_is_sim})."
                ]
            )
    if smu_is_sim:
        res_l = spec.resource.strip().lower()
        if res_l == "sim://e5270b-pmos":
            dut = MosfetDUT(gate_slot=4, drain_slot=1, source_slot=2, bulk_slot=3, polarity="pmos")
        elif res_l == "sim://e5270b-resistor":
            dut = ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0)
        elif family == InstrumentFamily.B1500:
            dut = MosfetDUT(gate_slot=2, drain_slot=1, source_slot=3, bulk_slot=4, polarity="nmos")
        else:
            dut = MosfetDUT(gate_slot=4, drain_slot=1, source_slot=2, bulk_slot=3, polarity="nmos")
        smu_emu = FlexInstrumentEmulator(family=family, dut=dut)
        backend: E5270BBackend | B1500Backend = (
            E5270BBackend(
                spec.resource,
                transport_factory=lambda _r, _t: MockVisaTransport(smu_emu),
            )
            if family == InstrumentFamily.E5270B
            else B1500Backend(
                spec.resource,
                transport_factory=lambda _r, _t: MockVisaTransport(smu_emu),
            )
        )
        thermal_backend: Model335Backend | None = None
        if th_res and is_sim_resource(th_res):
            fast_th = th_res.lower() == "sim://model335-fast"
            m335_emu = Model335Emulator(
                time_scale=200.0 if fast_th else 1.0,
                noise_sigma_k=0.01 if fast_th else 0.0,
                on_temperature_change=lambda t: setattr(smu_emu, "temperature_k", t),
            )
            thermal_backend = Model335Backend(
                th_res,
                transport_factory=lambda _r, _t: MockVisaTransport(m335_emu),
                allow_unvalidated_serial=spec.allow_unvalidated_serial,
            )
        elif th_res:
            thermal_backend = Model335Backend(
                th_res,
                allow_unvalidated_serial=spec.allow_unvalidated_serial,
            )
        return backend, thermal_backend

    backend = (
        E5270BBackend(spec.resource)
        if family == InstrumentFamily.E5270B
        else B1500Backend(spec.resource)
    )
    thermal_backend = (
        Model335Backend(
            th_res,
            allow_unvalidated_serial=spec.allow_unvalidated_serial,
        )
        if th_res
        else None
    )
    return backend, thermal_backend


class SweepWorker:
    """Runs one immutable SweepLaunchSpec on a daemon thread with bounded UI delivery."""

    def __init__(
        self,
        spec: SweepLaunchSpec,
        event_queue: BoundedUiEventQueue,
        *,
        generation: int | None = None,
    ) -> None:
        self.spec = spec
        self.event_queue = event_queue
        self.generation = event_queue.generation if generation is None else int(generation)
        self.cancel_token = CancellationToken()
        self._engine_lock = threading.Lock()
        self._engine: SweepEngine | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("SweepWorker is already running")
        self._thread = threading.Thread(
            target=self._run,
            name="pyvar3-sweep-worker",
            daemon=True,
        )
        self._thread.start()

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def latest_thermal_snapshot(self) -> ThermalSnapshot | None:
        with self._engine_lock:
            engine = self._engine
        if engine is None:
            return None
        return getattr(engine, "latest_thermal_snapshot", None)

    def _run(self) -> None:
        try:
            backend, thermal_backend = build_backends(self.spec)
            engine = SweepEngine(backend, thermal_backend=thermal_backend)
            with self._engine_lock:
                self._engine = engine
            self.event_queue.push_log(
                f"Starting {self.spec.plan.name} on {self.spec.resource}"
            )
            result: RunResult = engine.run(
                self.spec.plan,
                self.spec.out_dir,
                inventory=self.spec.inventory,
                asu_slots=self.spec.asu_slots,
                cancel_token=self.cancel_token,
                on_chunk=lambda c: self.event_queue.push_chunk(c, generation=self.generation),
                on_progress=lambda cur, tot, el: self.event_queue.push_progress(
                    cur, tot, el, generation=self.generation
                ),
                allow_mixed_sim_live=self.spec.allow_mixed_sim_live,
            )
            self.event_queue.push_terminal("run_completed", result, generation=self.generation)
        except MeasurementAbortedError as exc:
            self.event_queue.push_terminal("run_aborted", exc, generation=self.generation)
        except SafetyLatchError as exc:
            self.event_queue.push_terminal("run_error", exc, generation=self.generation)
        except PyVARError as exc:
            self.event_queue.push_terminal("run_error", exc, generation=self.generation)
        except Exception as exc:  # pragma: no cover - defensive boundary
            self.event_queue.push_terminal("run_error", exc, generation=self.generation)


def launch_probe_worker(
    resource: str,
    family: InstrumentFamily,
    asu_slots: frozenset[int],
    event_queue: BoundedUiEventQueue,
) -> threading.Thread:
    """Run read-only E5270B/B1500 probe off the Qt event loop."""

    def _target() -> None:
        try:
            report = run_read_only_probe(resource, family=family, asu_slots=asu_slots)
            payload = dict(report)
            payload.setdefault("resource", resource)
            event_queue.push_terminal("probe_ok", payload)
        except Exception as exc:
            event_queue.push_terminal("probe_error", {"resource": resource, "error": str(exc)})

    t = threading.Thread(target=_target, name="pyvar3-probe-worker", daemon=True)
    t.start()
    return t


def launch_thermal_probe_worker(
    resource: str,
    allow_unvalidated_serial: bool,
    event_queue: BoundedUiEventQueue,
) -> threading.Thread:
    """Run read-only Model 335 probe off the Qt event loop."""

    def _target() -> None:
        try:
            with Model335Backend(
                resource, allow_unvalidated_serial=allow_unvalidated_serial
            ) as th:
                inv = th.discover_inventory(query_heater_status=False)
            payload = inv.to_dict()
            payload.setdefault("resource", resource)
            event_queue.push_terminal("probe_thermal_ok", payload)
        except Exception as exc:
            event_queue.push_terminal(
                "probe_thermal_error", {"resource": resource, "error": str(exc)}
            )

    t = threading.Thread(target=_target, name="pyvar3-thermal-probe-worker", daemon=True)
    t.start()
    return t


def evaluate_thermal_recovery_policy(
    snap: ThermalSnapshot,
    *,
    monitor_channels: tuple[str, ...],
    abort_thermal_policy: str = "hold_current",
    safe_standby_setpoint_k: float | None = None,
    tolerance_k: float = 0.5,
) -> list[str]:
    """Verify Model 335 snapshot satisfies both baseline health and prescribed abort policy."""
    import math

    from pyvar3.instruments.model335_commands import HeaterStatus

    problems: list[str] = []
    if not snap.comm_ok:
        problems.append(snap.last_error or "communication failure")
    if snap.heater_status != HeaterStatus.NO_ERROR:
        problems.append(f"heater fault {snap.heater_status.name}")
    for ch in monitor_channels or ("A", "B"):
        obs_al = snap.observed_alarms.get(ch)
        if obs_al is not None and (obs_al[0] or obs_al[1]):
            problems.append(f"sensor {ch} active alarm")
        r = snap.readings.get(ch)
        if r is None or not r.is_valid or r.raw_status_code != 0:
            problems.append(f"sensor {ch} invalid/missing")
        elif r.alarm_active:
            problems.append(f"sensor {ch} active alarm")

    if abort_thermal_policy == "disable_heater":
        if snap.heater_range != 0:
            problems.append(
                f"disable_heater policy violated (heater_range={snap.heater_range}, expected 0)"
            )
        if snap.heater_output_pct is not None and snap.heater_output_pct > 0.0:
            problems.append(
                "disable_heater policy violated "
                f"(heater_output_pct={snap.heater_output_pct:.2f}%, expected 0%)"
            )
    elif abort_thermal_policy == "restore_safe_setpoint":
        if safe_standby_setpoint_k is None or not math.isfinite(safe_standby_setpoint_k):
            problems.append("restore_safe_setpoint policy missing safe_standby_setpoint_k")
        else:
            unit_norm = str(snap.setpoint_units or "").strip().upper()
            if unit_norm not in ("KELVIN", "K"):
                problems.append(
                    "restore_safe_setpoint policy requires Kelvin setpoint units, "
                    f"got {snap.setpoint_units!r}"
                )
            elif snap.setpoint_value is None or not math.isfinite(snap.setpoint_value):
                problems.append("restore_safe_setpoint policy missing setpoint readback")
            elif abs(snap.setpoint_value - safe_standby_setpoint_k) > max(float(tolerance_k), 1e-3):
                problems.append(
                    "restore_safe_setpoint policy violated "
                    f"(setpoint={snap.setpoint_value:.3f} K, "
                    f"expected {safe_standby_setpoint_k:.3f}±{max(float(tolerance_k), 1e-3):.3f} K)"
                )
    elif abort_thermal_policy == "hold_current":
        if snap.setpoint_value is None or not math.isfinite(snap.setpoint_value):
            problems.append("hold_current policy missing setpoint readback")
        if snap.heater_range is None:
            problems.append("hold_current policy missing heater range readback")
    else:
        problems.append(f"unknown abort_thermal_policy {abort_thermal_policy!r}")
    return problems


def launch_thermal_recovery_worker(
    resource: str,
    allow_unvalidated_serial: bool,
    monitor_channels: tuple[str, ...],
    control_loop: int,
    event_queue: BoundedUiEventQueue,
    *,
    abort_thermal_policy: str = "hold_current",
    safe_standby_setpoint_k: float | None = None,
    tolerance_k: float = 0.5,
    acknowledge_offline_note: str | None = None,
) -> threading.Thread:
    """Verify Model 335 heater/sensor/alarm state and abort policy separately from SMU recovery."""

    def _target() -> None:
        try:
            if acknowledge_offline_note is not None:
                event_queue.push_terminal(
                    "thermal_recovery_ok",
                    {
                        "resource": resource,
                        "mode": "offline_acknowledge",
                        "policy": abort_thermal_policy,
                        "confirmed": True,
                        "note": acknowledge_offline_note,
                    },
                )
                return

            with Model335Backend(
                resource, allow_unvalidated_serial=allow_unvalidated_serial
            ) as th:
                inv = th.discover_inventory(query_heater_status=True)
                snap = th.poll_once(
                    monitor_channels=monitor_channels or ("A", "B"),
                    control_loop=control_loop,
                    sequence_id=1,
                )
            problems = evaluate_thermal_recovery_policy(
                snap,
                monitor_channels=monitor_channels,
                abort_thermal_policy=abort_thermal_policy,
                safe_standby_setpoint_k=safe_standby_setpoint_k,
                tolerance_k=tolerance_k,
            )
            event_queue.push_terminal(
                "thermal_recovery_ok",
                {
                    "resource": resource,
                    "mode": "verified_probe",
                    "policy": abort_thermal_policy,
                    "confirmed": len(problems) == 0,
                    "problems": problems,
                    "idn": inv.idn,
                },
            )
        except Exception as exc:
            event_queue.push_terminal(
                "thermal_recovery_error", {"resource": resource, "error": str(exc)}
            )

    t = threading.Thread(target=_target, name="pyvar3-thermal-recovery-worker", daemon=True)
    t.start()
    return t


def launch_safe_shutdown_worker(
    resource: str,
    family: InstrumentFamily,
    event_queue: BoundedUiEventQueue,
    *,
    acknowledge_offline_note: str | None = None,
) -> threading.Thread:
    """Run verified safe shutdown or explicit offline latch clear off the Qt event loop."""

    def _target() -> None:
        try:
            if acknowledge_offline_note is not None:
                latch = SafetyLatch(resource)
                latch.acknowledge_recovery(acknowledge_offline_note)
                snap = latch.snapshot()
                payload: dict[str, Any] = {
                    "resource": resource,
                    "mode": "offline_acknowledge",
                    "confirmed_safe": snap.state.value == "SAFE",
                    "shutdown_report": (
                        snap.last_report.to_dict() if snap.last_report is not None else None
                    ),
                }
            else:
                payload = dict(run_verified_safe_shutdown(resource, family=family))
                payload.setdefault("resource", resource)
            event_queue.push_terminal("safe_shutdown_ok", payload)
        except Exception as exc:
            event_queue.push_terminal(
                "safe_shutdown_error", {"resource": resource, "error": str(exc)}
            )

    t = threading.Thread(target=_target, name="pyvar3-safe-shutdown-worker", daemon=True)
    t.start()
    return t
