"""Qt-free command line interface for PyVAR3 v2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from pyvar3.benchmark.runner import BENCHMARK_FIXTURES, run_speed_benchmark
from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import (
    MeasurementAbortedError,
    PyVARError,
    SafetyLatchError,
    SafetyViolationError,
    ShutdownError,
)
from pyvar3.experiment.compiler import PlanCompiler
from pyvar3.experiment.plan import ExperimentPlan, reject_duplicate_json_keys
from pyvar3.hil.bringup import (
    run_capture_golden,
    run_read_only_probe,
    run_resistor_hil,
    run_verified_safe_shutdown,
)
from pyvar3.instruments.b1500 import B1500Backend
from pyvar3.instruments.capabilities import (
    InstrumentFamily,
    MainframeInventory,
    default_b1500_inventory,
    default_lab_e5270b_inventory,
)
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.model335 import Model335Backend
from pyvar3.instruments.resource_id import is_sim_resource
from pyvar3.instruments.safety import (
    CancellationToken,
    SafetyLatch,
    SafetyState,
    SigintCancellationBridge,
)
from pyvar3.instruments.session import exclusive_resource_guard
from pyvar3.sim.dut_models import MosfetDUT, ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.model335_emulator import Model335Emulator
from pyvar3.sim.transport import MockVisaTransport
from pyvar3.storage.exporters import export_derivative_csv
from pyvar3.storage.run_store import RunStore


def _load_plan(path: str) -> ExperimentPlan:
    return ExperimentPlan.from_json_file(path)


def _load_inventory(path: str | None, backend_key: str) -> MainframeInventory:
    if path:
        raw = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=lambda pairs: reject_duplicate_json_keys(
                pairs,
                exc_factory=ValueError,
                source_desc=f"inventory {path}",
            ),
        )
        if not isinstance(raw, dict):
            raise ValueError(f"Inventory JSON must be an object, got {type(raw).__name__}")
        # Accept either direct inventory.json or probe output containing "inventory".
        if "inventory" in raw and isinstance(raw["inventory"], dict):
            raw = raw["inventory"]
        return MainframeInventory.from_dict(raw)
    if backend_key in ("sim-b1500", "b1500"):
        return default_b1500_inventory(verified_via_discovery=False)
    return default_lab_e5270b_inventory(verified_via_discovery=False)


def _family_from_plan_or_resource(plan: ExperimentPlan, resource: str) -> InstrumentFamily:
    if resource.lower().startswith("sim://b1500"):
        return InstrumentFamily.B1500
    if resource.lower().startswith("sim://e5270b"):
        return InstrumentFamily.E5270B
    return plan.instrument_family


def _cmd_validate(args: argparse.Namespace) -> int:
    plan = _load_plan(args.plan)
    inv = _load_inventory(args.inventory, args.backend)
    compiled = PlanCompiler.compile(plan, inv)
    if args.json:
        print(json.dumps(compiled.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"Plan OK: {plan.name} ({compiled.inventory.family.value})")
        print(f"  Curves: {compiled.total_curves}, Total points: {compiled.total_points}")
        print(
            f"  Simultaneous meas eligible: {compiled.simultaneous_measurement_eligible}"
        )
        for reason in compiled.simultaneous_measurement_reasons:
            print(f"    note: {reason}")
        print(f"  Command sequence ({len(compiled.preview_commands)} cmds):")
        for c in compiled.preview_commands:
            print(f"    {c}")
    return 0


def _format_commit_durability_warning(exc: BaseException) -> str | None:
    """Return human-facing disclosure when COMPLETED visibility or durability is uncertain."""
    run_dir = getattr(exc, "run_dir", None)
    loc = f" (run_dir={run_dir})" if run_dir is not None else ""
    recover_hint = f"; verify with `pyvar3 recover {run_dir}`" if run_dir is not None else ""
    if getattr(exc, "post_commit_durability_error", False):
        return (
            f"Warning: Run COMPLETED status is visible on disk{loc}, "
            f"but post-commit durability sync failed (durability unconfirmed){recover_hint}."
        )
    if getattr(exc, "post_commit_interrupt", False):
        return (
            f"Warning: Run COMPLETED status is visible on disk{loc}, "
            "but post-commit interruption occurred before durability sync completed "
            f"(durability uncertain){recover_hint}."
        )
    if getattr(exc, "commit_state_uncertain", False):
        return (
            f"Warning: Run COMPLETED commit visibility and durability are uncertain{loc}"
            f"{recover_hint}."
        )
    return None


def _format_unconfirmed_shutdown_warning(exc: BaseException) -> str | None:
    """Return CRITICAL safety disclosure when safe OFF was not confirmed or is unknown."""
    sd_err = getattr(exc, "shutdown_error", None)
    sd = getattr(exc, "shutdown_report", None)
    if sd is None:
        sd = getattr(sd_err, "shutdown_report", None)
    if sd is not None:
        if getattr(sd, "confirmed_safe", False) is True:
            return None
        errors = "; ".join(getattr(sd, "errors", ()) or ())
        if getattr(sd, "disconnect_verified", None) is True:
            trans = getattr(sd, "transition_errors", ()) or ()
            latch_err = getattr(sd, "latch_error", None)
            if latch_err and not trans:
                return (
                    "CRITICAL: Hardware electrical disconnect WAS verified (outputs OFF), "
                    "but safety latch storage/cleanup failed (UNKNOWN_OUTPUT_STATE remains "
                    f"latched: {latch_err}). Fix latch storage and run `pyvar3 safe-shutdown` "
                    "before re-energizing."
                )
            detail = (
                "; ".join(filter(None, (*trans, latch_err)))
                or errors
                or str(getattr(sd, "reason", "unconfirmed"))
            )
            return (
                "CRITICAL: Hardware electrical disconnect WAS verified, but shutdown remains "
                f"unconfirmed (UNKNOWN_OUTPUT_STATE: {detail}). Run `pyvar3 safe-shutdown` "
                "before re-energizing."
            )
        detail = errors or str(getattr(sd, "reason", "unconfirmed"))
        return (
            "CRITICAL: Hardware safe shutdown was NOT confirmed "
            f"(UNKNOWN_OUTPUT_STATE: {detail}). Physically verify outputs are OFF and run "
            "`pyvar3 safe-shutdown`."
        )
    if isinstance(exc, SafetyLatchError):
        return (
            "CRITICAL: Instrument safety latch is in UNKNOWN_OUTPUT_STATE or latched unsafe. "
            "Physically verify outputs are OFF and run `pyvar3 safe-shutdown` before "
            "re-energizing."
        )
    if sd_err is not None:
        return (
            f"CRITICAL: Hardware safe shutdown FAILED ({sd_err}); instrument outputs may "
            "still be energized (UNKNOWN_OUTPUT_STATE). Physically verify outputs are OFF and "
            "run `pyvar3 safe-shutdown`."
        )
    if isinstance(exc, (ShutdownError, MeasurementAbortedError)):
        return (
            "CRITICAL: Run ended without a verified safe shutdown report "
            "(UNKNOWN_OUTPUT_STATE). Physically verify outputs are OFF and run "
            "`pyvar3 safe-shutdown`."
        )
    return None


def _format_preserved_evidence_notice(exc: BaseException) -> str | None:
    """Return human-facing notice when failed golden capture preserved raw RunStore evidence."""
    preserved = getattr(exc, "preserved_raw_runs_dir", None)
    if preserved is None:
        return None
    move_err = getattr(exc, "preserved_raw_runs_move_error", None)
    fsync_err = getattr(exc, "preserved_raw_runs_fsync_error", None)
    if move_err is not None:
        return (
            f"Preserved raw RunStore evidence in staging dir: {preserved} "
            f"(warning: failed to move out of staging dir: {move_err})"
        )
    if fsync_err is not None:
        return (
            f"Preserved raw RunStore evidence at: {preserved} "
            f"(warning: parent directory fsync failed — durability unconfirmed: {fsync_err})"
        )
    return f"Preserved raw RunStore evidence at: {preserved}"


def _format_benchmark_report_warning(exc: BaseException) -> str | None:
    """Return disclosure when benchmark report artifact replacement partially or fully failed."""
    rep_errs = getattr(exc, "benchmark_report_errors", None)
    if not isinstance(rep_errs, dict) or not rep_errs:
        return None
    inv_id = getattr(exc, "benchmark_invocation_id", None)
    json_p = getattr(exc, "benchmark_json_path", None)
    csv_p = getattr(exc, "benchmark_csv_path", None)
    updated = [str(p) for p in (json_p, csv_p) if p]
    failed_desc = "; ".join(f"{k}: {v}" for k, v in rep_errs.items())
    parts = [f"Benchmark report replacement failed ({failed_desc})"]
    if inv_id:
        parts.append(f"invocation_id={inv_id}")
    if updated:
        parts.append(f"updated={updated}")
    return (
        "Warning: "
        + "; ".join(parts)
        + ". Unreplaced benchmark report files on disk may reflect an earlier invocation."
    )


def _format_unconfirmed_thermal_shutdown_warning(obj: object) -> str | None:
    """Return CRITICAL disclosure when thermal abort/teardown was not confirmed."""
    th_sd = getattr(obj, "thermal_shutdown_report", None)
    if th_sd is None:
        return None
    if getattr(th_sd, "confirmed", False) is True:
        return None
    policy = getattr(th_sd, "policy", "unknown")
    action = getattr(th_sd, "action_taken", "unknown")
    errors = "; ".join(getattr(th_sd, "errors", ()) or ())
    detail = errors or action
    return (
        f"CRITICAL: Cryostat/thermal abort action (policy={policy!r}, action={action!r}) "
        f"was NOT confirmed ({detail}). Physically verify Lake Shore Model 335 setpoint "
        "and heater output."
    )


def _cmd_run(args: argparse.Namespace) -> int:
    plan = _load_plan(args.plan)
    inv = _load_inventory(args.inventory, "e5270b") if args.inventory else None
    family = _family_from_plan_or_resource(plan, args.resource)

    thermal_backend: Model335Backend | None = None
    th_res = args.thermal_resource
    smu_is_sim = is_sim_resource(args.resource)
    if th_res:
        th_is_sim = is_sim_resource(th_res)
        if smu_is_sim != th_is_sim and not args.allow_mixed_sim_live:
            raise SafetyViolationError(
                [
                    "Refusing mixed live and simulated instruments "
                    f"(resource={args.resource!r} sim={smu_is_sim}, "
                    f"thermal_resource={th_res!r} sim={th_is_sim}); "
                    "pass --allow-mixed-sim-live to override."
                ]
            )
    if th_res and smu_is_sim and is_sim_resource(th_res):
        res_l = args.resource.strip().lower()
        if res_l == "sim://e5270b-pmos":
            dut = MosfetDUT(gate_slot=4, drain_slot=1, source_slot=2, bulk_slot=3, polarity="pmos")
        elif res_l == "sim://e5270b-resistor":
            dut = ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0)
        elif family == InstrumentFamily.B1500:
            dut = MosfetDUT(gate_slot=2, drain_slot=1, source_slot=3, bulk_slot=4, polarity="nmos")
        else:
            dut = MosfetDUT(gate_slot=4, drain_slot=1, source_slot=2, bulk_slot=3, polarity="nmos")
        smu_emu = FlexInstrumentEmulator(family=family, dut=dut)
        fast_th = th_res.strip().lower() == "sim://model335-fast"
        m335_emu = Model335Emulator(
            time_scale=200.0 if fast_th else 1.0,
            noise_sigma_k=0.01 if fast_th else 0.0,
            on_temperature_change=lambda t: setattr(smu_emu, "temperature_k", t),
        )
        backend = (
            E5270BBackend(
                args.resource,
                transport_factory=lambda _r, _t: MockVisaTransport(smu_emu),
            )
            if family == InstrumentFamily.E5270B
            else B1500Backend(
                args.resource, transport_factory=lambda _r, _t: MockVisaTransport(smu_emu)
            )
        )
        thermal_backend = Model335Backend(
            th_res,
            transport_factory=lambda _r, _t: MockVisaTransport(m335_emu),
            allow_unvalidated_serial=args.allow_unvalidated_serial,
        )
    else:
        backend = (
            E5270BBackend(args.resource)
            if family == InstrumentFamily.E5270B
            else B1500Backend(args.resource)
        )
        if th_res:
            thermal_backend = Model335Backend(
                th_res,
                allow_unvalidated_serial=args.allow_unvalidated_serial,
            )

    engine = SweepEngine(backend, thermal_backend=thermal_backend)
    token = CancellationToken()

    # 1st SIGINT -> graceful stop after current curve; 2nd SIGINT -> immediate active abort.
    with SigintCancellationBridge(token, stream=sys.stderr):
        asu = frozenset(int(x) for x in args.asu_slot)
        try:
            result = engine.run(
                plan,
                args.out_dir,
                inventory=inv,
                cancel_token=token,
                asu_slots=asu,
                on_progress=lambda cur, tot, elapsed: print(
                    f"[{cur}/{tot}] elapsed={elapsed:.2f}s"
                ),
                allow_mixed_sim_live=args.allow_mixed_sim_live,
            )
            print(f"Run {result.final_state}: {result.run_dir}")
            th_warn = _format_unconfirmed_thermal_shutdown_warning(result)
            if th_warn is not None:
                print(th_warn, file=sys.stderr)
            if args.export_csv:
                dest = export_derivative_csv(result.run_dir, args.export_csv)
                print(f"Exported CSV: {dest}")
            return 2 if th_warn is not None else 0
        except MeasurementAbortedError as exc:
            print(f"Run aborted: {exc}", file=sys.stderr)
            dur_warn = _format_commit_durability_warning(exc)
            if dur_warn is not None:
                print(dur_warn, file=sys.stderr)
            off_warn = _format_unconfirmed_shutdown_warning(exc)
            if off_warn is not None:
                print(off_warn, file=sys.stderr)
            th_warn = _format_unconfirmed_thermal_shutdown_warning(exc)
            if th_warn is not None:
                print(th_warn, file=sys.stderr)
            if args.export_csv and exc.run_dir:
                export_derivative_csv(exc.run_dir, args.export_csv)
            return 2 if (off_warn is not None or th_warn is not None) else 130
        except KeyboardInterrupt as exc:
            warn = _format_commit_durability_warning(exc)
            if warn is not None:
                print(warn, file=sys.stderr)
            else:
                print(f"Run interrupted: {exc}", file=sys.stderr)
            off_warn = _format_unconfirmed_shutdown_warning(exc)
            if off_warn is not None:
                print(off_warn, file=sys.stderr)
            th_warn = _format_unconfirmed_thermal_shutdown_warning(exc)
            if th_warn is not None:
                print(th_warn, file=sys.stderr)
            if off_warn is not None or th_warn is not None:
                return 2
            return 130


def _cmd_probe(args: argparse.Namespace) -> int:
    family = InstrumentFamily.E5270B if args.backend == "e5270b" else InstrumentFamily.B1500
    asu = frozenset(int(x) for x in args.asu_slot)
    report = run_read_only_probe(
        args.resource,
        family=family,
        asu_slots=asu,
        out_path=args.out,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_probe_thermal(args: argparse.Namespace) -> int:
    with Model335Backend(
        args.resource,
        allow_unvalidated_serial=args.allow_unvalidated_serial,
    ) as th:
        inv = th.discover_inventory(query_heater_status=args.check_heater_fault)
    payload = inv.to_dict()
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    family = InstrumentFamily.E5270B if args.backend == "e5270b" else InstrumentFamily.B1500
    report = run_speed_benchmark(
        args.resource,
        family=family,
        out_dir=args.out_dir,
        workloads=args.workload or None,
        fixture=args.fixture,
        confirm_fixture=args.confirm_fixture,
        repeats=args.repeats,
        confirm_sacrificial_load=args.confirm_sacrificial_load,
        force_slot=args.force_slot,
        sense_slot=args.sense_slot,
        gate_slot=args.gate_slot,
        drain_slot=args.drain_slot,
        source_slot=args.source_slot,
        bulk_slot=args.bulk_slot,
        expected_ohms=args.expected_ohms,
    )
    status = str(report.get("status", "unknown"))
    integrity_errors = list(report.get("integrity_errors", ()) or ())
    results = list(report.get("results", ()) or ())
    invalid_rows = sum(1 for r in results if r.get("status") != "completed")
    print(
        json.dumps(
            {
                "invocation_id": report.get("invocation_id"),
                "status": status,
                "is_simulated": report["environment"]["is_simulated"],
                "json_path": report["json_path"],
                "csv_path": report["csv_path"],
                "rows": len(results),
                "invalid_rows": invalid_rows,
                "integrity_errors": integrity_errors,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if status == "completed" else 2


def _cmd_hil_resistor(args: argparse.Namespace) -> int:
    family = InstrumentFamily.E5270B if args.backend == "e5270b" else InstrumentFamily.B1500
    report = run_resistor_hil(
        args.resource,
        family=family,
        force_slot=args.force_slot,
        sense_slot=args.sense_slot,
        expected_ohms=args.expected_ohms,
        max_v=args.max_v,
        icomp_a=args.icomp,
        confirm_sacrificial_load=args.confirm_sacrificial_load,
        out_dir=args.out_dir,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["overall_pass"] else 1


def _cmd_capture_golden(args: argparse.Namespace) -> int:
    family = InstrumentFamily.E5270B if args.backend == "e5270b" else InstrumentFamily.B1500
    dest = run_capture_golden(
        args.resource,
        family=family,
        force_slot=args.force_slot,
        sense_slot=args.sense_slot,
        out_dir=args.out_dir,
        expected_ohms=args.expected_ohms,
        max_v=args.max_v,
        icomp_a=args.icomp,
        confirm_sacrificial_load=args.confirm_sacrificial_load,
    )
    print(f"Captured golden fixtures to {dest}")
    return 0


def _cmd_recover(args: argparse.Namespace) -> int:
    rec = RunStore.recover(args.run_dir)
    summary = {
        "run_dir": str(rec.run_dir),
        "state": rec.status.get("state") if rec.status_valid else "UNVERIFIED",
        "status_verified": rec.status_valid,
        "shutdown_verified": rec.shutdown_verified,
        "unverified_status_state": None if rec.status_valid else rec.status.get("state"),
        "manifest_verified": rec.manifest_valid,
        "committed_chunks": len(rec.committed_chunks),
        "rows": len(rec.dataframe),
        "is_clean": rec.is_clean,
        "integrity_errors": list(rec.integrity_errors),
    }
    if args.export_csv:
        dest = export_derivative_csv(rec.run_dir, args.export_csv)
        summary["exported_csv"] = str(dest)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if (rec.status_valid and rec.manifest_valid) else 2


def _cmd_safe_shutdown(args: argparse.Namespace) -> int:
    if args.acknowledge_offline_note:
        with exclusive_resource_guard(args.resource, allow_open_rm=True) as (
            resolved_canon,
            aliases,
        ):
            latch = SafetyLatch(args.resource)
            latch.bind_canonical_resource(resolved_canon, aliases=aliases)
            latch.acknowledge_recovery(args.acknowledge_offline_note)
            summary = {
                "resource": args.resource,
                "canonical_resource": resolved_canon,
                "recovered_offline": True,
                "note": args.acknowledge_offline_note,
                "latch_state": latch.state.value,
            }
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

    family = InstrumentFamily.E5270B if args.backend == "e5270b" else InstrumentFamily.B1500
    report = run_verified_safe_shutdown(args.resource, family=family)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    ok = bool(report["confirmed_safe"] and report["latch_state"] == SafetyState.SAFE.value)
    if not ok and report.get("disconnect_verified") is True and report.get("latch_error"):
        trans = report.get("transition_errors") or ()
        if trans:
            print(
                "CRITICAL: Hardware electrical disconnect was verified, but prior transition "
                "fault(s) and safety latch persistence/cleanup failed (UNKNOWN_OUTPUT_STATE "
                f"remains active: {report['latch_error']}).",
                file=sys.stderr,
            )
        else:
            print(
                "CRITICAL: Hardware electrical disconnect WAS verified (outputs OFF), but safety "
                f"latch cleanup/storage failed (UNKNOWN_OUTPUT_STATE remains active: "
                f"{report['latch_error']}).",
                file=sys.stderr,
            )
    return 0 if ok else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pyvar3", description="PyVAR3 v2 headless CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Compile and safety-check an ExperimentPlan")
    p_val.add_argument("plan", help="Path to v2 ExperimentPlan JSON")
    p_val.add_argument(
        "--backend",
        choices=["sim-e5270b", "sim-b1500", "e5270b", "b1500"],
        default="sim-e5270b",
    )
    p_val.add_argument("--inventory", default=None, help="Optional hardware_inventory.json path")
    p_val.add_argument("--json", action="store_true", help="Output compiled summary as JSON")
    p_val.set_defaults(func=_cmd_validate)

    p_run = sub.add_parser("run", help="Execute a validated ExperimentPlan")
    p_run.add_argument("plan", help="Path to v2 ExperimentPlan JSON")
    p_run.add_argument("--resource", required=True, help="VISA resource or sim://e5270b")
    p_run.add_argument("--out-dir", default="runs", help="Root directory for RunStore folders")
    p_run.add_argument("--inventory", default=None, help="Optional inventory override JSON")
    p_run.add_argument("--export-csv", default=None, help="Optional derivative CSV path")
    p_run.add_argument("--asu-slot", action="append", default=[], help="Confirmed E5288A ASU slot")
    p_run.add_argument(
        "--thermal-resource",
        default=None,
        help="Optional Lake Shore Model 335 VISA resource or sim://model335-fast",
    )
    p_run.add_argument(
        "--allow-mixed-sim-live",
        action="store_true",
        help="Explicitly allow pairing a simulated SMU/thermal instrument with a live one",
    )
    p_run.add_argument(
        "--allow-unvalidated-serial",
        action="store_true",
        help=(
            "Opt in to unvalidated Model 335 ASRL serial transport "
            "(57600 7O1 CRLF, 50ms post-transaction pacing)"
        ),
    )
    p_run.set_defaults(func=_cmd_run)

    p_probe = sub.add_parser("probe", help="Read-only *IDN?, UNT?, LOP?, WZ? discovery probe")
    p_probe.add_argument("--resource", required=True, help="VISA resource or sim://e5270b")
    p_probe.add_argument("--backend", choices=["e5270b", "b1500"], default="e5270b")
    p_probe.add_argument(
        "--out", default=None, help="Optional path to save hardware_inventory.json"
    )
    p_probe.add_argument(
        "--asu-slot", action="append", default=[], help="Confirmed E5288A ASU slot"
    )
    p_probe.set_defaults(func=_cmd_probe)

    p_pt = sub.add_parser(
        "probe-thermal",
        help="Read-only Lake Shore Model 335 identity, sensor unit, loop & TLIMIT probe",
    )
    p_pt.add_argument("--resource", required=True, help="VISA resource or sim://model335")
    p_pt.add_argument(
        "--out", default=None, help="Optional path to save thermal_inventory.json"
    )
    p_pt.add_argument(
        "--check-heater-fault",
        action="store_true",
        help="Query HTRST? (warning: clears latched heater fault indicator on real Model 335)",
    )
    p_pt.add_argument(
        "--allow-unvalidated-serial",
        action="store_true",
        help=(
            "Opt in to unvalidated Model 335 ASRL serial transport "
            "(57600 7O1 CRLF, 50ms post-transaction pacing)"
        ),
    )
    p_pt.set_defaults(func=_cmd_probe_thermal)

    p_bench = sub.add_parser(
        "benchmark",
        help="Run reproducible EasyEXPERT speed/noise benchmarks across presets & workloads",
    )
    p_bench.add_argument("--resource", required=True, help="VISA resource or sim://e5270b")
    p_bench.add_argument("--backend", choices=["e5270b", "b1500"], default="e5270b")
    p_bench.add_argument("--out-dir", default="bench_runs")
    p_bench.add_argument("--repeats", type=int, default=2)
    p_bench.add_argument(
        "--fixture",
        choices=sorted(BENCHMARK_FIXTURES),
        default=None,
        help="Explicit physical fixture group (required on live hardware)",
    )
    p_bench.add_argument(
        "--confirm-fixture",
        choices=sorted(BENCHMARK_FIXTURES),
        default=None,
        help="Confirm connected fixture matches --fixture (required on live hardware)",
    )
    p_bench.add_argument(
        "--workload",
        action="append",
        default=[],
        help="Optional workload filter (repeatable; live workloads must match --fixture)",
    )
    p_bench.add_argument(
        "--force-slot",
        type=int,
        default=None,
        help="Resistor/probe force slot (defaults: 4 for E5270B, 1 for B1500)",
    )
    p_bench.add_argument(
        "--sense-slot",
        type=int,
        default=None,
        help="Resistor sense slot (defaults: 5 for E5270B, 2 for B1500)",
    )
    p_bench.add_argument("--gate-slot", type=int, default=None, help="MOSFET Gate slot")
    p_bench.add_argument("--drain-slot", type=int, default=None, help="MOSFET Drain slot")
    p_bench.add_argument("--source-slot", type=int, default=None, help="MOSFET Source slot")
    p_bench.add_argument("--bulk-slot", type=int, default=None, help="MOSFET Bulk slot")
    p_bench.add_argument("--expected-ohms", type=float, default=1000.0)
    p_bench.add_argument("--confirm-sacrificial-load", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_hil = sub.add_parser(
        "hil-resistor",
        help="Validate formatting, compliance, and abort safety on a sacrificial resistor",
    )
    p_hil.add_argument("--resource", required=True)
    p_hil.add_argument("--backend", choices=["e5270b", "b1500"], default="e5270b")
    p_hil.add_argument("--force-slot", type=int, required=True)
    p_hil.add_argument("--sense-slot", type=int, required=True)
    p_hil.add_argument("--expected-ohms", type=float, required=True)
    p_hil.add_argument("--max-v", type=float, default=0.5)
    p_hil.add_argument("--icomp", type=float, default=0.01)
    p_hil.add_argument("--out-dir", default="hil_runs")
    p_hil.add_argument("--confirm-sacrificial-load", action="store_true")
    p_hil.set_defaults(func=_cmd_hil_resistor)

    p_gold = sub.add_parser(
        "capture-golden",
        help="Capture real raw ASCII responses across modes into golden fixture files",
    )
    p_gold.add_argument("--resource", required=True)
    p_gold.add_argument("--backend", choices=["e5270b", "b1500"], default="e5270b")
    p_gold.add_argument("--force-slot", type=int, required=True)
    p_gold.add_argument("--sense-slot", type=int, required=True)
    p_gold.add_argument("--out-dir", required=True)
    p_gold.add_argument("--expected-ohms", type=float, default=1000.0)
    p_gold.add_argument("--max-v", type=float, default=0.5)
    p_gold.add_argument("--icomp", type=float, default=0.01)
    p_gold.add_argument("--confirm-sacrificial-load", action="store_true")
    p_gold.set_defaults(func=_cmd_capture_golden)

    p_rec = sub.add_parser("recover", help="Inspect/recover an existing RunStore directory")
    p_rec.add_argument("run_dir", help="Path to RunStore folder")
    p_rec.add_argument("--export-csv", default=None, help="Optional recovered CSV export path")
    p_rec.set_defaults(func=_cmd_recover)

    p_sd = sub.add_parser(
        "safe-shutdown",
        help="Force IN + CL, verify LOP?/WZ?/ERR?, and clear persisted latch if safe",
    )
    p_sd.add_argument("--resource", required=True, help="VISA resource or sim://e5270b")
    p_sd.add_argument("--backend", choices=["e5270b", "b1500"], default="e5270b")
    p_sd.add_argument(
        "--acknowledge-offline-note",
        default=None,
        help="Clear fault latch offline after physical inspection (use only if powered OFF)",
    )
    p_sd.set_defaults(func=_cmd_safe_shutdown)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except PyVARError as exc:
        print(f"PyVAR3 error: {exc}", file=sys.stderr)
        off_warn = _format_unconfirmed_shutdown_warning(exc)
        if off_warn is not None:
            print(off_warn, file=sys.stderr)
        th_warn = _format_unconfirmed_thermal_shutdown_warning(exc)
        if th_warn is not None:
            print(th_warn, file=sys.stderr)
        warn = _format_commit_durability_warning(exc)
        if warn is not None:
            print(warn, file=sys.stderr)
        preserved_notice = _format_preserved_evidence_notice(exc)
        if preserved_notice is not None:
            print(preserved_notice, file=sys.stderr)
        bench_warn = _format_benchmark_report_warning(exc)
        if bench_warn is not None:
            print(bench_warn, file=sys.stderr)
        return 2
    except KeyboardInterrupt as exc:
        print(f"Interrupted: {exc}", file=sys.stderr)
        off_warn = _format_unconfirmed_shutdown_warning(exc)
        if off_warn is not None:
            print(off_warn, file=sys.stderr)
        th_warn = _format_unconfirmed_thermal_shutdown_warning(exc)
        if th_warn is not None:
            print(th_warn, file=sys.stderr)
        warn = _format_commit_durability_warning(exc)
        if warn is not None:
            print(warn, file=sys.stderr)
        preserved_notice = _format_preserved_evidence_notice(exc)
        if preserved_notice is not None:
            print(preserved_notice, file=sys.stderr)
        bench_warn = _format_benchmark_report_warning(exc)
        if bench_warn is not None:
            print(bench_warn, file=sys.stderr)
        return (
            2
            if (off_warn is not None or th_warn is not None or bench_warn is not None)
            else 130
        )
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        off_warn = _format_unconfirmed_shutdown_warning(exc)
        if off_warn is not None:
            print(off_warn, file=sys.stderr)
        th_warn = _format_unconfirmed_thermal_shutdown_warning(exc)
        if th_warn is not None:
            print(th_warn, file=sys.stderr)
        warn = _format_commit_durability_warning(exc)
        if warn is not None:
            print(warn, file=sys.stderr)
        preserved_notice = _format_preserved_evidence_notice(exc)
        if preserved_notice is not None:
            print(preserved_notice, file=sys.stderr)
        bench_warn = _format_benchmark_report_warning(exc)
        if bench_warn is not None:
            print(bench_warn, file=sys.stderr)
        return (
            2
            if (off_warn is not None or th_warn is not None or bench_warn is not None)
            else 1
        )


if __name__ == "__main__":
    raise SystemExit(main())
