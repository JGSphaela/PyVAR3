"""End-to-end integration tests for SweepEngine, B1500/E5270B, HIL kit, and CLI (#10, #12)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pyvar3.cli import main as cli_main
from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import (
    InstrumentTimeoutError,
    MeasurementAbortedError,
    ProtocolError,
    SafetyLatchError,
    ShutdownError,
    StorageError,
)
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.hil.bringup import (
    run_capture_golden,
    run_read_only_probe,
    run_resistor_hil,
)
from pyvar3.instruments.b1500 import B1500Backend
from pyvar3.instruments.capabilities import InstrumentFamily, SweepMode
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.flex_parser import ExpectedSweepSchema, parse_sweep_response
from pyvar3.instruments.safety import (
    CancellationToken,
    SafetyLatch,
    SafetyState,
    ShutdownReport,
)
from pyvar3.instruments.session import TimeoutPolicy
from pyvar3.sim.dut_models import OpenCircuitDUT, ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import FaultInjectionConfig, MockVisaTransport
from pyvar3.storage.run_store import RunStore

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "plans"


def test_cli_validate_and_run_e5270b_nmos_pmos_and_3axis_idvd_vsub(tmp_path):
    nmos_plan = EXAMPLES_DIR / "e5270b_nmos_idvg.json"
    pmos_plan = EXAMPLES_DIR / "e5270b_pmos_idvg.json"
    idvd_plan = EXAMPLES_DIR / "e5270b_nmos_idvd_vsub.json"

    assert cli_main(["validate", str(nmos_plan), "--backend", "sim-e5270b", "--json"]) == 0
    assert cli_main(["validate", str(pmos_plan), "--backend", "sim-e5270b"]) == 0
    assert cli_main(["validate", str(idvd_plan), "--backend", "sim-e5270b"]) == 0

    nmos_runs = tmp_path / "nmos"
    assert (
        cli_main(
            [
                "run",
                str(nmos_plan),
                "--resource",
                "sim://e5270b",
                "--out-dir",
                str(nmos_runs),
                "--export-csv",
                str(tmp_path / "nmos_export.csv"),
            ]
        )
        == 0
    )
    run_dir = next(p for p in nmos_runs.iterdir() if p.is_dir())
    rec = RunStore.recover(run_dir)
    assert rec.is_clean is True
    assert rec.status["state"] == "COMPLETED"
    # 2 outer Vds curves * 37 Gate points = 74 rows; NMOS Drain current rises strongly when on.
    assert len(rec.dataframe) == 74
    assert rec.dataframe["meas_Drain_I_A"].max() > 1e-4

    # PMOS run preserves negative signed drain currents!
    pmos_runs = tmp_path / "pmos"
    assert (
        cli_main(
            [
                "run",
                str(pmos_plan),
                "--resource",
                "sim://e5270b-pmos",
                "--out-dir",
                str(pmos_runs),
            ]
        )
        == 0
    )
    pmos_rec = RunStore.recover(next(p for p in pmos_runs.iterdir() if p.is_dir()))
    assert pmos_rec.dataframe["meas_Drain_I_A"].min() < -1e-4

    # 3-axis Id-Vd x Vg x Vsub (3 * 4 = 12 outer curves * 19 inner points = 228 rows).
    idvd_runs = tmp_path / "idvd"
    assert (
        cli_main(
            [
                "run",
                str(idvd_plan),
                "--resource",
                "sim://e5270b",
                "--out-dir",
                str(idvd_runs),
            ]
        )
        == 0
    )
    idvd_rec = RunStore.recover(next(p for p in idvd_runs.iterdir() if p.is_dir()))
    assert idvd_rec.is_clean is True
    assert len(idvd_rec.dataframe) == 228
    assert {"set_Drain_V", "set_Gate_V", "set_Bulk_V", "set_Source_V"} <= set(
        idvd_rec.dataframe.columns
    )


def test_b1500_backend_e2e_compatibility(tmp_path):
    plan = ExperimentPlan(
        name="b1500_nmos_check",
        instrument_family=InstrumentFamily.B1500,
        terminals=(
            TerminalMapping(role="Gate", slot=2, measure_current=True),
            TerminalMapping(role="Drain", slot=1, measure_current=True),
            TerminalMapping(role="Source", slot=3, measure_current=False),
            TerminalMapping(role="Bulk", slot=4, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Gate",
            start_v=0.0,
            stop_v=1.2,
            steps=13,
            mode=SweepMode.LINEAR_DOUBLE,  # Tests 2x branch points on B1500!
            current_compliance_a=0.01,
        ),
        outer_axes=(
            OuterVoltageAxis(role="Drain", values_v=(0.1, 1.0), current_compliance_a=0.01),
        ),
        constant_biases=(
            ConstantBias(role="Source", voltage_v=0.0, current_compliance_a=0.01),
            ConstantBias(role="Bulk", voltage_v=0.0, current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Gate": 2.0, "Drain": 2.0, "Source": 0.5, "Bulk": 0.5},
            max_abs_current_by_role={"Gate": 0.02, "Drain": 0.02, "Source": 0.02, "Bulk": 0.02},
        ),
        acquisition=AcquisitionSettings(),
    )
    res = SweepEngine(B1500Backend("sim://b1500")).run(plan, tmp_path)
    rec = RunStore.recover(res.run_dir)
    assert rec.is_clean is True
    assert res.final_state == "COMPLETED"
    # 2 outer points * (13 * 2 double sweep points) = 52 rows!
    assert len(rec.dataframe) == 52


def test_read_only_probe_never_emits_energizing_or_reset_commands(tmp_path):
    emu = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    transport = MockVisaTransport(emu)
    out_file = tmp_path / "hw_inv.json"

    report = run_read_only_probe(
        "MOCK::PROBE",
        family=InstrumentFamily.E5270B,
        out_path=out_file,
        transport_factory=lambda _r, _t: transport,
    )
    assert report["read_only_verified"] is True
    assert report["lop"] == "LOP00,00,00,00,00,00,00,00"
    assert report["wz"] == "0"
    assert out_file.is_file()

    # Strictly zero CN/DV/WV/XE/*RST commands sent!
    all_tx = [cmd for op, cmd in transport.history if op in ("WRITE", "QUERY_TX")]
    forbidden = ("CN", "DV", "WV", "DI", "WI", "XE", "*RST")
    assert not any(c.upper().startswith(forbidden) for c in all_tx)


def test_cli_hil_resistor_capture_golden_and_recover(tmp_path, capsys):
    hil_dir = tmp_path / "hil"
    # Refuses without --confirm-sacrificial-load!
    assert (
        cli_main(
            [
                "hil-resistor",
                "--resource",
                "sim://e5270b-resistor",
                "--force-slot",
                "4",
                "--sense-slot",
                "5",
                "--expected-ohms",
                "1000",
                "--out-dir",
                str(hil_dir),
            ]
        )
        != 0
    )

    assert (
        cli_main(
            [
                "hil-resistor",
                "--resource",
                "sim://e5270b-resistor",
                "--force-slot",
                "4",
                "--sense-slot",
                "5",
                "--expected-ohms",
                "1000",
                "--confirm-sacrificial-load",
                "--out-dir",
                str(hil_dir),
            ]
        )
        == 0
    )
    report = json.loads((hil_dir / "hil_resistor_report.json").read_text(encoding="utf-8"))
    assert report["overall_pass"] is True
    assert report["checks"]["fmt_21_sweep"]["measured_ohms_median"] == pytest.approx(
        1000.0, rel=1e-3
    )
    assert report["checks"]["fmt_21_sweep"]["measured_return_ohms_median"] == pytest.approx(
        1000.0, rel=1e-3
    )
    assert report["checks"]["fmt_21_sweep"]["all_nonzero_valid"] is True
    assert report["checks"]["compliance_flag_check"]["passed"] is True
    abort_chk = report["checks"]["active_abort_check"]
    assert abort_chk["xe_observed_in_flight"] is True
    assert abort_chk["aborted_mid_sweep"] is True
    assert abort_chk["interrupted_by_ab_or_dcl"] is True
    assert abort_chk["shutdown_confirmed"] is True
    assert abort_chk["passed"] is True

    gold_dir = tmp_path / "golden"
    assert (
        cli_main(
            [
                "capture-golden",
                "--resource",
                "sim://e5270b-resistor",
                "--force-slot",
                "4",
                "--sense-slot",
                "5",
                "--out-dir",
                str(gold_dir),
                "--confirm-sacrificial-load",
            ]
        )
        == 0
    )
    idx = json.loads((gold_dir / "golden_index.json").read_text(encoding="utf-8"))
    assert "compliance_auto_abort" in idx["cases"]
    assert idx["cases"]["compliance_auto_abort"]["aborted"] is True

    # Recover command works on one of the captured runs and flags tampered/unverified archives.
    raw_run = Path(report["checks"]["fmt_21_sweep"]["run_dir"])
    assert (
        cli_main(["recover", str(raw_run), "--export-csv", str(tmp_path / "recovered.csv")]) == 0
    )
    assert (tmp_path / "recovered.csv").is_file()

    # Tampered terminal status -> CLI recover reports UNVERIFIED, status_verified=False, exit 2.
    bad_status_path = raw_run / "status.json"
    bad_status = json.loads(bad_status_path.read_text(encoding="utf-8"))
    bad_status["state"] = "COMPLETED"
    bad_status["shutdown_report"]["confirmed_safe"] = False
    bad_status_path.write_text(json.dumps(bad_status, indent=2), encoding="utf-8")
    assert (
        cli_main(["recover", str(raw_run), "--export-csv", str(tmp_path / "recovered_unv.csv")])
        == 2
    )
    out_txt = capsys.readouterr().out
    rec_cli = json.loads(out_txt[out_txt.rfind("{") :])
    assert rec_cli["state"] == "UNVERIFIED"
    assert rec_cli["status_verified"] is False
    assert rec_cli["unverified_status_state"] == "COMPLETED"
    assert rec_cli["is_clean"] is False


def test_hil_resistor_fails_on_open_return_lead_and_cli_latch_recovery(tmp_path):
    # Open circuit (missing Return continuity) must fail hil-resistor overall_pass!
    emu_open = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=OpenCircuitDUT(leakage_a=1e-12),
    )
    open_report = run_resistor_hil(
        "MOCK::OPEN_RES",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_open",
        transport_factory=lambda _r, _t: MockVisaTransport(emu_open),
    )
    assert open_report["overall_pass"] is False

    # CLI safe-shutdown clears persisted latch both via live verify and offline ack.
    latch = SafetyLatch("sim://e5270b")
    latch.record_shutdown(ShutdownReport(confirmed_safe=False, reason="simulated power drop"))
    nmos_plan = EXAMPLES_DIR / "e5270b_nmos_idvg.json"
    assert (
        cli_main(
            [
                "run",
                str(nmos_plan),
                "--resource",
                "sim://e5270b",
                "--out-dir",
                str(tmp_path / "blk"),
            ]
        )
        == 2
    )
    assert cli_main(["safe-shutdown", "--resource", "sim://e5270b", "--backend", "e5270b"]) == 0
    assert SafetyLatch("sim://e5270b").state == SafetyState.SAFE

    latch2 = SafetyLatch("MOCK::OFFLINE_LATCH")
    latch2.record_shutdown(ShutdownReport(confirmed_safe=False, reason="brownout"))
    with pytest.raises(SafetyLatchError):
        latch2.assert_can_energize()
    assert (
        cli_main(
            [
                "safe-shutdown",
                "--resource",
                "MOCK::OFFLINE_LATCH",
                "--acknowledge-offline-note",
                "Verified powered OFF",
            ]
        )
        == 0
    )
    assert SafetyLatch("MOCK::OFFLINE_LATCH").state == SafetyState.SAFE


def test_hil_resistor_rejects_ignored_abort_and_fast_uninterrupted_sweep(tmp_path):
    # 1. Transport deliberately ignores AB: all 101 points finish within abort_s -> HIL MUST FAIL!
    # Use step_delay_sim_s=0.003 (~0.3-0.8s total) so 101 points reliably complete well before
    # TimeoutPolicy.abort_s (3.0s) even with CI VM timer coalescing (never triggering DCL).
    emu_ignored = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.003,
    )
    ignored_report = run_resistor_hil(
        "MOCK::IGNORE_AB",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_ignore_ab",
        transport_factory=lambda _r, _t: MockVisaTransport(
            emu_ignored, faults=FaultInjectionConfig(ignore_abort_write=True)
        ),
    )
    assert ignored_report["overall_pass"] is False
    abort_chk = ignored_report["checks"]["active_abort_check"]
    assert abort_chk["xe_observed_in_flight"] is True
    assert abort_chk["aborted_mid_sweep"] is True
    assert abort_chk["interrupted_by_ab_or_dcl"] is False
    assert abort_chk["escalated_to_device_clear"] is False
    assert abort_chk["salvaged_points"] == 101
    assert abort_chk["expected_points"] == 101
    assert abort_chk["passed"] is False

    # Recovered chunk from that ignored-AB 101-point run must reflect the complete payload!
    abort_runs = [
        p
        for p in (tmp_path / "hil_ignore_ab").iterdir()
        if p.is_dir()
        and json.loads((p / "status.json").read_text(encoding="utf-8")).get("state") == "ABORTED"
    ]
    assert len(abort_runs) == 1
    rec_ignored = RunStore.recover(abort_runs[0])
    assert len(rec_ignored.dataframe) == 101
    assert bool(rec_ignored.dataframe["is_chunk_complete"].all())

    # 2. Sweep that finishes synchronously before XE is observed in flight MUST also fail!
    class _InstantTransport(MockVisaTransport):
        def write(self, command: str) -> None:
            if command.strip().upper().startswith("WT "):
                super().write("WT 0.0,0.0,0.0")
                return
            super().write(command)

    emu_fast = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    fast_report = run_resistor_hil(
        "MOCK::FAST_SWEEP",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_fast",
        transport_factory=lambda _r, _t: _InstantTransport(emu_fast),
    )
    assert fast_report["overall_pass"] is False
    assert fast_report["checks"]["active_abort_check"]["xe_observed_in_flight"] is False
    assert fast_report["checks"]["active_abort_check"]["passed"] is False


@pytest.mark.parametrize(
    ("readback_mode", "expect_err_substr"),
    [
        ("timeout", "timeout"),
        ("truncate", "Corrupt abort readback"),
        ("garbage", "Corrupt abort readback"),
        ("bad_nub", "Invalid NUB? response"),
    ],
)
def test_hil_resistor_rejects_ignored_abort_when_readback_times_out_or_corrupts(
    tmp_path, readback_mode, expect_err_substr
):
    call_idx = {"n": 0}

    def _factory(_res, _to):
        idx = call_idx["n"]
        call_idx["n"] += 1
        # First 3 HIL sweeps run normally; only the 4th (101-pt abort check) faults readback!
        if idx == 3:
            emu = FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
                step_delay_sim_s=0.003,
            )
            tr = MockVisaTransport(emu, faults=FaultInjectionConfig(ignore_abort_write=True))
            orig_write = tr.write
            orig_read_bytes = tr.read_bytes
            orig_query = tr.query
            armed = {"active": False}

            def _arm_on_ab(cmd: str) -> None:
                orig_write(cmd)
                if cmd.strip().upper() == "AB":
                    armed["active"] = True
                    if readback_mode == "timeout":
                        tr.faults.timeout_on_read = True

            def _fault_once_read_bytes(count: int, *, break_on_termchar: bool = False) -> bytes:
                if armed["active"] and readback_mode == "timeout":
                    armed["active"] = False
                    try:
                        return orig_read_bytes(count, break_on_termchar=break_on_termchar)
                    finally:
                        tr.faults.timeout_on_read = False
                data = orig_read_bytes(count, break_on_termchar=break_on_termchar)
                if armed["active"] and readback_mode in ("truncate", "garbage"):
                    armed["active"] = False
                    return data[:40] if readback_mode == "truncate" else (data + b",BADTOKEN")
                return data

            def _fault_once_query(cmd: str) -> str:
                resp = orig_query(cmd)
                if armed["active"] and readback_mode == "bad_nub" and cmd.strip().upper() == "NUB?":
                    armed["active"] = False
                    return "NOT_AN_INT\r\n"
                return resp

            tr.write = _arm_on_ab  # type: ignore[method-assign]
            tr.read_bytes = _fault_once_read_bytes  # type: ignore[method-assign]
            tr.query = _fault_once_query  # type: ignore[method-assign]
            return tr
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        return MockVisaTransport(emu)

    report = run_resistor_hil(
        f"MOCK::READBACK_FAIL::{readback_mode}",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_bad_rb",
        transport_factory=_factory,
    )
    assert report["overall_pass"] is False
    chk = report["checks"]["active_abort_check"]
    assert chk["xe_observed_in_flight"] is True
    assert chk["aborted_mid_sweep"] is True
    assert chk["escalated_to_device_clear"] is False
    assert chk["interrupted_by_ab_or_dcl"] is False
    assert chk["readback_ok"] is False
    assert expect_err_substr in str(chk["readback_error"])
    assert chk["shutdown_confirmed"] is True
    assert chk["passed"] is False


def test_fmt5_15_25_line_read_times_out_and_counted_visa_read_succeeds(tmp_path):
    # Comma-terminated formats lack CR/LF so line-terminated read() times out without consuming.
    emu_raw = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    tr_raw = MockVisaTransport(emu_raw)
    tr_raw.write("CM 0")
    tr_raw.write("FMT 25,1")
    tr_raw.write("MM 16,4,5")
    tr_raw.write("CN 4,5")
    tr_raw.write("DV 5,0,0.0,0.01")
    tr_raw.write("WV 4,1,0,0.0,0.2,3,0.01")
    tr_raw.write("XE")
    nub = int(tr_raw.query("NUB?").strip())
    assert nub == 9
    with pytest.raises(InstrumentTimeoutError):
        tr_raw.read()
    # Timeout left buffer intact for counted read_bytes().
    payload = tr_raw.read_bytes(nub * (18 + 1), break_on_termchar=False).decode("ascii")
    assert payload.endswith(",")
    assert len(payload.rstrip(",").split(",")) == nub

    # Full end-to-end SweepEngine runs across all comma-terminated formats: FMT 5, 15, 25.
    for fmt in (5, 15, 25):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        plan = ExperimentPlan(
            name=f"e2e_fmt{fmt}",
            instrument_family=InstrumentFamily.E5270B,
            terminals=(
                TerminalMapping(role="Force", slot=4, measure_current=True),
                TerminalMapping(role="Return", slot=5, measure_current=True),
            ),
            inner_sweep=InnerSweepAxis(
                role="Force",
                start_v=0.0,
                stop_v=0.5,
                steps=6,
                current_compliance_a=0.01,
            ),
            constant_biases=(
                ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
            ),
            protection=ProtectionPolicy(
                max_abs_voltage_by_role={"Force": 0.5, "Return": 0.5},
                max_abs_current_by_role={"Force": 0.011, "Return": 0.011},
                max_differential_voltage={"Force-Return": 0.5},
            ),
            acquisition=AcquisitionSettings(output_format=fmt),
        )
        backend = E5270BBackend(
            f"MOCK::FMT_{fmt}",
            transport_factory=lambda _r, _t, e=emu: MockVisaTransport(e),
        )
        res = SweepEngine(backend).run(plan, tmp_path / f"fmt_{fmt}")
        assert res.final_state == "COMPLETED"
        assert res.shutdown_report.confirmed_safe is True
        rec = RunStore.recover(res.run_dir)
        assert rec.is_clean is True
        assert len(rec.dataframe) == 6
        nz = rec.dataframe[rec.dataframe["set_Force_V"].abs() > 0.05]
        measured_r = float((nz["set_Force_V"] / nz["meas_Force_I_A"]).median())
        assert measured_r == pytest.approx(1000.0, rel=1e-2)


@pytest.mark.parametrize("fmt", [1, 11, 21, 25])
def test_delayed_ab_salvages_partial_points_and_clears_buffer(tmp_path, fmt):
    import threading
    import time

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.02,
    )
    backend = E5270BBackend(
        f"MOCK::DELAYED_AB_FMT{fmt}",
        timeouts=TimeoutPolicy(command_s=1.0, poll_interval_s=0.01, abort_s=1.0, sweep_s=5.0),
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    plan = ExperimentPlan(
        name=f"delayed_ab_fmt{fmt}",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.0,
            stop_v=0.5,
            steps=21,
            current_compliance_a=0.01,
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 0.5, "Return": 0.5},
            max_abs_current_by_role={"Force": 0.011, "Return": 0.011},
            max_differential_voltage={"Force-Return": 0.5},
        ),
        acquisition=AcquisitionSettings(output_format=fmt),
    )

    token = CancellationToken()
    xe_started = threading.Event()

    def _delayed_abort() -> None:
        assert xe_started.wait(timeout=3.0)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with emu._lock:
                # Step 0=0.0 V, step 1=0.025 V, step 2=0.05 V => >= 2 complete points committed.
                if emu.forced_voltages.get(4, 0.0) >= 0.05:
                    break
            time.sleep(0.005)
        time.sleep(0.01)
        token.request_active_abort("Delayed AB after partial points")

    abort_thread = threading.Thread(target=_delayed_abort, daemon=True)
    abort_thread.start()
    try:
        with pytest.raises(MeasurementAbortedError) as exc_info:
            SweepEngine(backend).run(
                plan,
                tmp_path / f"ab_fmt{fmt}",
                cancel_token=token,
                on_xe_in_flight=xe_started.set,
            )
    finally:
        abort_thread.join(timeout=3.0)

    exc = exc_info.value
    assert exc.sweep_interrupted is True
    assert exc.abort_readback_ok is True
    assert exc.salvaged_points is not None
    assert 2 <= exc.salvaged_points < 21
    assert exc.shutdown_report is not None and exc.shutdown_report.confirmed_safe is True
    assert emu.data_buffer == []
    assert (emu.read_stb() & 1) == 0
    assert emu.handle_query("NUB?").strip() == "0"
    rec = RunStore.recover(exc.run_dir)
    assert len(rec.dataframe) == exc.salvaged_points


@pytest.mark.parametrize(
    ("wire_suffix", "expected_wire_len"),
    [
        ("", 189),      # 10 * 19 - 1: no trailing comma, no CR/LF
        (",", 190),     # trailing comma, no CR/LF
        ("\r\n", 191),  # CR/LF terminated
    ],
)
def test_salvage_partial_buffer_handles_all_fmt21_wire_endings(wire_suffix, expected_wire_len):
    tokens = [
        tok
        for i in range(5)
        for tok in (f"000DI+0.0000{i}0E+00", f"  WDv+0.0000{i}0E+00")
    ]
    assert len(tokens) == 10
    wire_payload = ",".join(tokens) + wire_suffix
    assert len(wire_payload) == expected_wire_len

    emu = FlexInstrumentEmulator(family=InstrumentFamily.E5270B)
    tr = MockVisaTransport(emu)
    backend = E5270BBackend("MOCK::WIRE_ENDINGS", transport_factory=lambda _r, _t: tr)
    backend.connect()
    try:
        emu.data_buffer.append(wire_payload)
        schema = ExpectedSweepSchema(
            fmt=21,
            fmt_mode=1,
            measured_channels=(4,),
            measured_types={4: "I"},
            source_channel=4,
            source_type="V",
            sweep_mode=SweepMode.LINEAR_SINGLE,
            steps=31,
        )
        rb = backend._salvage_partial_buffer(schema)
        assert rb.readback_ok is True
        assert rb.raw_bytes is not None
        assert rb.raw_text == rb.raw_bytes.decode("ascii")
        assert rb.expected_nub == 10
        assert (emu.read_stb() & 1) == 0
        assert emu.handle_query("NUB?").strip() == "0"
        parsed = parse_sweep_response(
            rb.raw_text,
            schema,
            expected_nub=rb.expected_nub,
            raw_bytes=rb.raw_bytes,
            allow_abort_trailing_comma=True,
        )
        assert len(parsed.raw_tokens) == 10
        assert len(parsed.points) == 5
        assert all(p.is_complete for p in parsed.points)
        assert parsed.incomplete_reason == "point_count_mismatch"
    finally:
        backend.close()


def test_hil_and_capture_golden_enforce_requested_ceilings_and_reject_invalid_bounds(tmp_path):
    factory_called = False

    def _never_called_factory(_res, _to):
        nonlocal factory_called
        factory_called = True
        return MockVisaTransport(FlexInstrumentEmulator(family=InstrumentFamily.E5270B))

    # Impossible bounds (max_v / expected_ohms = 1e-4 A >= icomp = 1e-6 A) fail BEFORE VISA connect!
    with pytest.raises(ValueError, match="does not exceed expected peak"):
        run_resistor_hil(
            "MOCK::BAD_BOUNDS",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            expected_ohms=1000.0,
            max_v=0.1,
            icomp_a=1e-6,
            confirm_sacrificial_load=True,
            out_dir=tmp_path / "bad_hil",
            transport_factory=_never_called_factory,
        )
    with pytest.raises(ValueError, match="does not exceed expected peak"):
        run_capture_golden(
            "MOCK::BAD_BOUNDS",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=tmp_path / "bad_gold",
            expected_ohms=1000.0,
            max_v=0.1,
            icomp_a=1e-6,
            confirm_sacrificial_load=True,
            transport_factory=_never_called_factory,
        )
    with pytest.raises(ValueError, match="below the 1 nA minimum"):
        run_resistor_hil(
            "MOCK::SUB_NA",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            expected_ohms=1000.0,
            max_v=1e-7,
            icomp_a=1e-5,
            confirm_sacrificial_load=True,
            out_dir=tmp_path / "bad_sub_na",
            transport_factory=_never_called_factory,
        )
    assert factory_called is False

    # Valid low-voltage / low-current ceilings (max_v=0.1, icomp=1e-3) must be strictly obeyed!
    transports: list[MockVisaTransport] = []

    def _recording_factory(_res, _to):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        transports.append(tr)
        return tr

    gold_dir = run_capture_golden(
        "MOCK::LOW_CEILING_GOLD",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        out_dir=tmp_path / "low_gold",
        expected_ohms=1000.0,
        max_v=0.1,
        icomp_a=1e-3,
        confirm_sacrificial_load=True,
        transport_factory=_recording_factory,
    )
    assert len(transports) == 7
    dv_wv_cmds = [
        cmd
        for tr in transports
        for op, cmd in tr.history
        if op == "WRITE" and cmd.startswith(("DV ", "WV "))
    ]
    assert dv_wv_cmds
    single_point_wvs: list[tuple[float, float]] = []
    for cmd in dv_wv_cmds:
        if cmd.startswith("DV "):
            parts = [float(x) for x in cmd[3:].split(",")]
            assert abs(parts[2]) <= 0.1 + 1e-12
            assert abs(parts[3]) <= 1e-3 + 1e-12
        elif cmd.startswith("WV "):
            parts = [float(x) for x in cmd[3:].split(",")]
            assert abs(parts[3]) <= 0.1 + 1e-12
            assert abs(parts[4]) <= 0.1 + 1e-12
            assert abs(parts[6]) <= 1e-3 + 1e-12
            if int(parts[5]) == 1:
                single_point_wvs.append((parts[3], parts[4]))

    assert single_point_wvs == [(pytest.approx(0.05), pytest.approx(0.05))]
    idx = json.loads((gold_dir / "golden_index.json").read_text(encoding="utf-8"))
    assert len(idx["cases"]) == 7
    assert all(case["shutdown_confirmed"] is True for case in idx["cases"].values())
    assert idx["cases"]["compliance_auto_abort"]["aborted"] is True


def test_capture_golden_propagates_unsafe_shutdown_and_unexpected_abort(tmp_path):
    # 1. Inject CL failure ONLY on 7th scenario (compliance_auto_abort) -> must raise ShutdownError!
    call_idx = {"n": 0}

    def _fail_7th_cl_factory(_res, _to):
        idx = call_idx["n"]
        call_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        faults = (
            FaultInjectionConfig(fail_shutdown_cmd_prefix="CL")
            if idx == 6
            else FaultInjectionConfig()
        )
        return MockVisaTransport(emu, faults=faults)

    gold_bad = tmp_path / "gold_bad_sd"
    with pytest.raises(ShutdownError, match="without confirmed safe shutdown"):
        run_capture_golden(
            "MOCK::GOLD_FAIL_SD",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=gold_bad,
            expected_ohms=1000.0,
            max_v=0.5,
            icomp_a=0.01,
            confirm_sacrificial_load=True,
            transport_factory=_fail_7th_cl_factory,
        )
    assert not (gold_bad / "golden_index.json").exists()
    assert SafetyLatch("MOCK::GOLD_FAIL_SD").state == SafetyState.UNKNOWN_OUTPUT_STATE
    SafetyLatch("MOCK::GOLD_FAIL_SD").acknowledge_recovery("Cleared after verifying fault latch")

    # 2. If compliance_auto_abort (scenario 6) fails to abort, must raise ProtocolError!
    no_abort_idx = {"n": 0}

    def _open_on_7th_factory(_res, _to):
        idx = no_abort_idx["n"]
        no_abort_idx["n"] += 1
        dut = (
            OpenCircuitDUT(leakage_a=1e-12)
            if idx == 6
            else ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0)
        )
        return MockVisaTransport(FlexInstrumentEmulator(family=InstrumentFamily.E5270B, dut=dut))

    gold_no_abort = tmp_path / "gold_open"
    with pytest.raises(ProtocolError, match="expected compliance auto-abort"):
        run_capture_golden(
            "MOCK::GOLD_NO_ABORT",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=gold_no_abort,
            expected_ohms=1000.0,
            max_v=0.5,
            icomp_a=0.01,
            confirm_sacrificial_load=True,
            transport_factory=_open_on_7th_factory,
        )
    assert not (gold_no_abort / "golden_index.json").exists()


def test_capture_golden_rejects_isolated_adc_overflow_sentinel_without_error_227(tmp_path):
    import re

    call_idx = {"n": 0}

    def _isolated_overflow_on_7th_factory(_res, _to):
        idx = call_idx["n"]
        call_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        if idx == 6:
            orig_write = tr.write
            orig_read = tr.read

            def _disable_wm_abort(cmd: str) -> None:
                if cmd.strip().upper().startswith("WM "):
                    orig_write("WM 1,1")
                    return
                orig_write(cmd)

            def _inject_adc_overflow_sentinel() -> str:
                raw = orig_read()
                return re.sub(
                    r"\d{3}DI[+-]\d+\.\d+E[+-]\d{2}",
                    "001DI+199.9999E+99",
                    raw,
                    count=1,
                )

            tr.write = _disable_wm_abort  # type: ignore[method-assign]
            tr.read = _inject_adc_overflow_sentinel  # type: ignore[method-assign]
        return tr

    gold_dest = tmp_path / "gold_overflow_no_227"
    with pytest.raises(MeasurementAbortedError) as exc_info:
        run_capture_golden(
            "MOCK::GOLD_OVERFLOW_NO_227",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=gold_dest,
            expected_ohms=1000.0,
            max_v=0.1,
            icomp_a=1e-3,
            confirm_sacrificial_load=True,
            transport_factory=_isolated_overflow_on_7th_factory,
        )

    assert exc_info.value.mode == "auto_aborted_sentinel"
    assert exc_info.value.auto_aborted_by_instrument is False
    assert exc_info.value.instrument_errors == ()
    assert not gold_dest.exists()
    assert [p for p in tmp_path.iterdir() if ".staging-" in p.name] == []


def test_capture_golden_preserves_prior_baseline_when_recapture_fails(tmp_path):
    gold_dest = tmp_path / "gold_baseline"
    resource = "MOCK::GOLD_ATOMIC_STAGE"

    def _clean_factory(_res, _to):
        return MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
        )

    run_capture_golden(
        resource,
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        out_dir=gold_dest,
        expected_ohms=1000.0,
        max_v=0.1,
        icomp_a=1e-3,
        confirm_sacrificial_load=True,
        transport_factory=_clean_factory,
    )

    baseline_tree = _snapshot_tree(gold_dest)
    assert any(k.startswith("_raw_runs/") for k in baseline_tree)
    assert "+5.000000E-02" in baseline_tree["single_point.raw.txt"].decode("utf-8")

    # 1. Failed recapture on a fresh destination leaves out_dir absent & no .staging-* leftovers.
    gold_fail_dest = tmp_path / "gold_fail_fresh"
    call_idx = {"n": 0}

    def _fail_7th_cl(_res, _to):
        idx = call_idx["n"]
        call_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        faults = (
            FaultInjectionConfig(fail_shutdown_cmd_prefix="CL")
            if idx == 6
            else FaultInjectionConfig()
        )
        return MockVisaTransport(emu, faults=faults)

    with pytest.raises(ShutdownError, match="without confirmed safe shutdown"):
        run_capture_golden(
            resource,
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=gold_fail_dest,
            expected_ohms=1000.0,
            max_v=0.08,
            icomp_a=1e-3,
            confirm_sacrificial_load=True,
            transport_factory=_fail_7th_cl,
        )

    assert not gold_fail_dest.exists()
    assert _snapshot_tree(gold_dest) == baseline_tree
    assert [
        p for p in tmp_path.iterdir() if ".staging-" in p.name or ".backup-" in p.name
    ] == []

    # 2. Capturing into an already-populated golden directory is refused pre-stimulus.
    SafetyLatch(resource).acknowledge_recovery("Verified hardware safe before recapture")
    never_called = False

    def _never_factory(_res, _to):
        nonlocal never_called
        never_called = True
        return _clean_factory(_res, _to)

    with pytest.raises(ValueError, match="non-empty golden capture destination"):
        run_capture_golden(
            resource,
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=gold_dest,
            expected_ohms=1000.0,
            max_v=0.08,
            icomp_a=1e-3,
            confirm_sacrificial_load=True,
            transport_factory=_never_factory,
        )
    assert never_called is False
    assert _snapshot_tree(gold_dest) == baseline_tree

    # 3. Clean capture into gold_fail_dest succeeds cleanly at 0.08 V.
    run_capture_golden(
        resource,
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        out_dir=gold_fail_dest,
        expected_ohms=1000.0,
        max_v=0.08,
        icomp_a=1e-3,
        confirm_sacrificial_load=True,
        transport_factory=_clean_factory,
    )
    new_single = (gold_fail_dest / "single_point.raw.txt").read_text(encoding="utf-8")
    assert "+4.000000E-02" in new_single
    assert "+5.000000E-02" not in new_single
    new_idx = json.loads((gold_fail_dest / "golden_index.json").read_text(encoding="utf-8"))
    assert all(case["shutdown_confirmed"] is True for case in new_idx["cases"].values())
    assert [
        p for p in tmp_path.iterdir() if ".staging-" in p.name or ".backup-" in p.name
    ] == []


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_capture_golden_rejects_unrelated_files_pre_stimulus_and_mid_capture(tmp_path):
    factory_called = False

    def _never_called_factory(_res, _to):
        nonlocal factory_called
        factory_called = True
        return MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
        )

    def _clean_factory(_res, _to):
        return MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
        )

    # (a) Non-empty dir containing unrelated bench-notes.txt fails pre-stimulus cleanly.
    notes_dir = tmp_path / "notes_dir"
    notes_dir.mkdir()
    (notes_dir / "bench-notes.txt").write_text("keep my lab notes\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty golden capture destination"):
        run_capture_golden(
            "MOCK::GOLD_NOTES_ONLY",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=notes_dir,
            expected_ohms=1000.0,
            max_v=0.1,
            icomp_a=1e-3,
            confirm_sacrificial_load=True,
            transport_factory=_never_called_factory,
        )
    assert factory_called is False
    assert (notes_dir / "bench-notes.txt").read_text(encoding="utf-8") == "keep my lab notes\n"

    # (b) Valid baseline + _raw_runs/operator-notes.txt is refused pre-stimulus & preserves notes.
    gold_with_subnotes = tmp_path / "gold_with_subnotes"
    run_capture_golden(
        "MOCK::GOLD_SUBNOTES_SEED",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        out_dir=gold_with_subnotes,
        expected_ohms=1000.0,
        max_v=0.1,
        icomp_a=1e-3,
        confirm_sacrificial_load=True,
        transport_factory=_clean_factory,
    )
    (gold_with_subnotes / "_raw_runs" / "operator-notes.txt").write_text(
        "important sample note\n", encoding="utf-8"
    )
    before_subnotes_tree = _snapshot_tree(gold_with_subnotes)
    with pytest.raises(ValueError, match="non-empty golden capture destination"):
        run_capture_golden(
            "MOCK::GOLD_SUBNOTES_CONTAM",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=gold_with_subnotes,
            expected_ohms=1000.0,
            max_v=0.08,
            icomp_a=1e-3,
            confirm_sacrificial_load=True,
            transport_factory=_never_called_factory,
        )
    assert factory_called is False
    assert _snapshot_tree(gold_with_subnotes) == before_subnotes_tree

    # (c) Mid-capture contamination of an initially empty dir fails TOCTOU check cleanly.
    empty_toctou = tmp_path / "empty_toctou"
    empty_toctou.mkdir()
    call_idx = {"n": 0}

    def _contaminate_on_7th_factory(_res, _to):
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 6:
            (empty_toctou / "late-note.txt").write_bytes(b"created during capture")
        return _clean_factory(_res, _to)

    with pytest.raises(ValueError, match="non-empty golden capture destination"):
        run_capture_golden(
            "MOCK::GOLD_TOCTOU",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=empty_toctou,
            expected_ohms=1000.0,
            max_v=0.08,
            icomp_a=1e-3,
            confirm_sacrificial_load=True,
            transport_factory=_contaminate_on_7th_factory,
        )
    assert _snapshot_tree(empty_toctou) == {"late-note.txt": b"created during capture"}

    # (d) Pre-created empty regular directory is accepted and populated cleanly.
    empty_dir = tmp_path / "empty_gold_dir"
    empty_dir.mkdir()
    run_capture_golden(
        "MOCK::GOLD_EMPTY_DIR",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        out_dir=empty_dir,
        expected_ohms=1000.0,
        max_v=0.1,
        icomp_a=1e-3,
        confirm_sacrificial_load=True,
        transport_factory=_clean_factory,
    )
    idx = json.loads((empty_dir / "golden_index.json").read_text(encoding="utf-8"))
    assert len(idx["cases"]) == 7
    assert [
        p for p in tmp_path.iterdir() if ".staging-" in p.name or ".backup-" in p.name
    ] == []


def test_capture_golden_preserves_prior_baseline_on_publish_rename_failure(
    tmp_path, monkeypatch
):
    from pyvar3.hil import bringup as bringup_mod

    gold_dest = tmp_path / "gold_empty_publish_fail"
    gold_dest.mkdir()

    def _clean_factory(_res, _to):
        return MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
        )

    real_replace = bringup_mod.os.replace
    dest_resolved = gold_dest.resolve()

    # (a) PermissionError moving pre-created empty destination aside leaves it intact.
    def _deny_backup_replace(src, dst):
        if Path(src).resolve() == dest_resolved and ".backup-" in Path(dst).name:
            raise PermissionError("[WinError 5] Access is denied")
        return real_replace(src, dst)

    monkeypatch.setattr(bringup_mod.os, "replace", _deny_backup_replace)
    with pytest.raises(PermissionError, match="prior contents remain intact"):
        run_capture_golden(
            "MOCK::GOLD_DENY_BACKUP",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=gold_dest,
            expected_ohms=1000.0,
            max_v=0.08,
            icomp_a=1e-3,
            confirm_sacrificial_load=True,
            transport_factory=_clean_factory,
        )
    assert gold_dest.is_dir()
    assert list(gold_dest.iterdir()) == []
    assert [
        p for p in tmp_path.iterdir() if ".staging-" in p.name or ".backup-" in p.name
    ] == []

    # (b) Failure moving stage -> dest rolls back backup -> dest so destination stays intact.
    def _fail_stage_promote_replace(src, dst):
        if ".staging-" in Path(src).name and Path(dst).resolve() == dest_resolved:
            raise OSError("simulated publish rename failure")
        return real_replace(src, dst)

    monkeypatch.setattr(bringup_mod.os, "replace", _fail_stage_promote_replace)
    with pytest.raises(OSError, match="simulated publish rename failure"):
        run_capture_golden(
            "MOCK::GOLD_FAIL_PROMOTE",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=gold_dest,
            expected_ohms=1000.0,
            max_v=0.08,
            icomp_a=1e-3,
            confirm_sacrificial_load=True,
            transport_factory=_clean_factory,
        )
    assert gold_dest.is_dir()
    assert list(gold_dest.iterdir()) == []
    assert [
        p for p in tmp_path.iterdir() if ".staging-" in p.name or ".backup-" in p.name
    ] == []


def test_capture_golden_subprocess_hard_exit_and_backup_recovery(tmp_path):
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    sub_env = os.environ.copy()
    sub_env["PYVAR3_STATE_DIR"] = str(tmp_path / "sub_state")
    existing_pp = sub_env.get("PYTHONPATH", "")
    sub_env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{existing_pp}" if existing_pp else repo_src

    def _clean_factory(_res, _to):
        return MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
        )

    # 1. Simulate a subprocess hard-exit (os._exit(1)) right after dest -> backup rename
    #    where backup contains surviving user/fixture data, while dest_abs is absent.
    interrupted_dest = tmp_path / "hard_exit_gold"
    interrupted_dest.mkdir()
    child_code = (
        "import os, pathlib\n"
        "from pyvar3.hil import bringup\n"
        "dest = pathlib.Path(os.environ['TARGET_DEST'])\n"
        "stage = dest.parent / f'.{dest.name}.staging-subproc'\n"
        "stage.mkdir(parents=True)\n"
        "(stage / 'golden_index.json').write_text('{\"cases\": {}}', encoding='utf-8')\n"
        "real_replace = bringup.os.replace\n"
        "def _exit_between_renames(src, dst):\n"
        "    if '.backup-' in pathlib.Path(dst).name:\n"
        "        real_replace(src, dst)\n"
        "        pathlib.Path(dst, 'survived.txt').write_text('do not lose me', encoding='utf-8')\n"
        "        os._exit(1)\n"
        "    return real_replace(src, dst)\n"
        "bringup.os.replace = _exit_between_renames\n"
        "bringup._publish_staged_directory(stage, dest.resolve(), raw_out_dir=dest)\n"
    )
    child_env = {**sub_env, "TARGET_DEST": str(interrupted_dest)}
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert not interrupted_dest.exists()
    orphans = [p for p in tmp_path.iterdir() if p.name.startswith(".hard_exit_gold.backup-")]
    assert len(orphans) == 1

    # Next invocation recovers the stranded backup back to public path and refuses overwrite!
    never_called = False

    def _never_factory(_res, _to):
        nonlocal never_called
        never_called = True
        return _clean_factory(_res, _to)

    with pytest.raises(StorageError, match="Recovered interrupted golden capture backup"):
        run_capture_golden(
            "MOCK::GOLD_RECOVER_ORPHAN",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=interrupted_dest,
            expected_ohms=1000.0,
            max_v=0.1,
            icomp_a=1e-3,
            confirm_sacrificial_load=True,
            transport_factory=_never_factory,
        )
    assert never_called is False
    assert interrupted_dest.is_dir()
    assert (interrupted_dest / "survived.txt").read_text(encoding="utf-8") == "do not lose me"
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".hard_exit_gold.backup-")] == []

    # 2. Hard-exit mid-capture on a fresh destination leaves public path absent and cleans up.
    fresh_dest = tmp_path / "hard_exit_fresh"
    child_mid = (
        "import os, pathlib\n"
        "from pyvar3.hil.bringup import run_capture_golden\n"
        "from pyvar3.instruments.capabilities import InstrumentFamily\n"
        "from pyvar3.sim.dut_models import ResistorDUT\n"
        "from pyvar3.sim.flex_emulator import FlexInstrumentEmulator\n"
        "from pyvar3.sim.transport import MockVisaTransport\n"
        "count = {'n': 0}\n"
        "def _factory(_r, _t):\n"
        "    count['n'] += 1\n"
        "    if count['n'] == 7:\n"
        "        os._exit(1)\n"
        "    return MockVisaTransport(FlexInstrumentEmulator(\n"
        "        family=InstrumentFamily.E5270B,\n"
        "        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),\n"
        "    ))\n"
        "run_capture_golden(\n"
        "    'sim://e5270b-resistor',\n"
        "    family=InstrumentFamily.E5270B,\n"
        "    force_slot=4,\n"
        "    sense_slot=5,\n"
        "    out_dir=pathlib.Path(os.environ['FRESH_DEST']),\n"
        "    expected_ohms=1000.0,\n"
        "    max_v=0.1,\n"
        "    icomp_a=1e-3,\n"
        "    confirm_sacrificial_load=True,\n"
        "    transport_factory=_factory,\n"
        ")\n"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", child_mid],
        env={**sub_env, "FRESH_DEST": str(fresh_dest)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 1
    assert not fresh_dest.exists()
    run_capture_golden(
        "MOCK::GOLD_AFTER_HARD_EXIT",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        out_dir=fresh_dest,
        expected_ohms=1000.0,
        max_v=0.1,
        icomp_a=1e-3,
        confirm_sacrificial_load=True,
        transport_factory=_clean_factory,
    )
    idx = json.loads((fresh_dest / "golden_index.json").read_text(encoding="utf-8"))
    assert len(idx["cases"]) == 7


def test_capture_golden_preserves_wire_crlf_and_leaves_unowned_backups_untouched(tmp_path):
    gold_dest = tmp_path / "gold"
    gold_dest.mkdir()
    # Unrelated sibling directories without PyVAR3 backup receipts MUST remain untouched!
    user_empty = tmp_path / ".gold.backup-user-empty"
    user_empty.mkdir()
    user_notes = tmp_path / ".gold.backup-user-notes"
    user_notes.mkdir()
    (user_notes / "keep.txt").write_text("user folder", encoding="utf-8")

    def _clean_factory(_res, _to):
        return MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
        )

    run_capture_golden(
        "MOCK::GOLD_BIN_AND_RECEIPT",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        out_dir=gold_dest,
        expected_ohms=1000.0,
        max_v=0.1,
        icomp_a=1e-3,
        confirm_sacrificial_load=True,
        transport_factory=_clean_factory,
    )

    assert user_empty.is_dir()
    assert user_notes.is_dir()
    assert (user_notes / "keep.txt").read_text(encoding="utf-8") == "user folder"
    assert [p for p in tmp_path.iterdir() if ".pyvar3-backup-" in p.name] == []

    raw_bytes = (gold_dest / "normal_linear_fmt21.raw.txt").read_bytes()
    assert raw_bytes.endswith(b"\r\n")


def test_golden_capture_serializes_concurrent_publish_and_validation(tmp_path, monkeypatch):
    import threading

    from pyvar3.exceptions import ResourceBusyError
    from pyvar3.hil import bringup as bringup_mod

    gold_dest = tmp_path / "gold_race"
    gold_dest.mkdir()
    dest_abs = gold_dest.resolve()

    in_rmdir = threading.Event()
    release_rmdir = threading.Event()
    real_rmdir = bringup_mod.os.rmdir

    def _paused_backup_rmdir(path):
        if ".backup-" in str(path):
            in_rmdir.set()
            assert release_rmdir.wait(timeout=5.0)
        return real_rmdir(path)

    monkeypatch.setattr(bringup_mod.os, "rmdir", _paused_backup_rmdir)

    def _clean_factory(_res, _to):
        return MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
        )

    pub_errors: list[BaseException] = []

    def _publisher() -> None:
        try:
            run_capture_golden(
                "MOCK::GOLD_SERIAL_PUB",
                family=InstrumentFamily.E5270B,
                force_slot=4,
                sense_slot=5,
                out_dir=gold_dest,
                expected_ohms=1000.0,
                max_v=0.1,
                icomp_a=1e-3,
                confirm_sacrificial_load=True,
                transport_factory=_clean_factory,
            )
        except BaseException as exc:
            pub_errors.append(exc)

    pub_thread = threading.Thread(target=_publisher)
    pub_thread.start()
    try:
        assert in_rmdir.wait(timeout=5.0)
        # While Publisher A is mid-publish with receipt & backup_dir live on disk, concurrent
        # validation/capture on the same destination MUST be blocked cleanly (never rmdir backup!).
        with pytest.raises(ResourceBusyError, match="locked"):
            bringup_mod._validate_golden_destination(dest_abs, gold_dest)
        with pytest.raises(ResourceBusyError, match="locked"):
            run_capture_golden(
                "MOCK::GOLD_SERIAL_CONCURRENT",
                family=InstrumentFamily.E5270B,
                force_slot=4,
                sense_slot=5,
                out_dir=gold_dest,
                expected_ohms=1000.0,
                max_v=0.1,
                icomp_a=1e-3,
                confirm_sacrificial_load=True,
                transport_factory=_clean_factory,
            )
        assert any(p.name.startswith(".gold_race.backup-") for p in tmp_path.iterdir())
        assert any(p.name.startswith(".gold_race.pyvar3-backup-") for p in tmp_path.iterdir())
    finally:
        release_rmdir.set()
        pub_thread.join(timeout=5.0)

    assert pub_errors == []
    assert (gold_dest / "golden_index.json").is_file()
    assert [
        p for p in tmp_path.iterdir() if ".backup-" in p.name or ".pyvar3-backup-" in p.name
    ] == []


def test_hil_and_capture_golden_require_strict_bool_confirmation_and_nonempty_fixture(tmp_path):
    for bad_confirm in ("false", 1, 0):
        with pytest.raises(ValueError, match="confirm_sacrificial_load=True"):
            run_resistor_hil(
                "sim://e5270b-resistor",
                force_slot=4,
                sense_slot=5,
                expected_ohms=1000.0,
                confirm_sacrificial_load=bad_confirm,  # type: ignore[arg-type]
                out_dir=tmp_path / f"bad_hil_{bad_confirm}",
            )
        with pytest.raises(ValueError, match="confirm_sacrificial_load=True"):
            run_capture_golden(
                "sim://e5270b-resistor",
                force_slot=4,
                sense_slot=5,
                out_dir=tmp_path / f"bad_gold_{bad_confirm}",
                confirm_sacrificial_load=bad_confirm,  # type: ignore[arg-type]
            )

    # Empty compliance_auto_abort fixture (NUB?=0 + error 227) MUST be rejected by capture-golden.
    call_idx = {"n": 0}

    def _empty_abort_7th_factory(_res, _to):
        idx = call_idx["n"]
        call_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        if idx == 6:
            orig_query = tr.query
            state = {"after_xe": False}
            orig_write = tr.write

            def _watch_xe(cmd: str) -> None:
                orig_write(cmd)
                if cmd.strip().upper() == "XE":
                    state["after_xe"] = True

            def _empty_227_query(cmd: str) -> str:
                if state["after_xe"] and cmd.strip().upper().startswith("ERR?"):
                    state["after_xe"] = False
                    return "227,0,0,0\r\n"
                if cmd.strip().upper() == "NUB?":
                    return "0\r\n"
                return orig_query(cmd)

            tr.write = _watch_xe  # type: ignore[method-assign]
            tr.query = _empty_227_query  # type: ignore[method-assign]
        return tr

    empty_dest = tmp_path / "gold_empty_abort"
    with pytest.raises(ProtocolError, match="produced empty raw fixture or zero rows"):
        run_capture_golden(
            "MOCK::GOLD_EMPTY_ABORT",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=empty_dest,
            expected_ohms=1000.0,
            max_v=0.1,
            icomp_a=1e-3,
            confirm_sacrificial_load=True,
            transport_factory=_empty_abort_7th_factory,
        )
    assert not empty_dest.exists()


def test_capture_golden_rejects_corrupt_raw_bytes_even_when_csv_intact(tmp_path, monkeypatch):
    from pyvar3.hil import bringup as bringup_mod

    def _clean_factory(_res, _to):
        return MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
        )

    real_engine_cls = bringup_mod.SweepEngine

    for target_case in ("normal", "compliance_auto_abort"):
        call_counter = {"n": 0}

        class _TamperingEngine(real_engine_cls):
            def run(self, plan, out_dir, *args, **kwargs):
                idx = call_counter["n"]
                call_counter["n"] += 1
                should_tamper = (target_case == "normal" and idx == 0) or (
                    target_case == "compliance_auto_abort" and idx == 6
                )
                try:
                    res = super().run(plan, out_dir, *args, **kwargs)
                    run_dir = res.run_dir
                except MeasurementAbortedError as exc:
                    if should_tamper and exc.run_dir is not None:
                        (Path(exc.run_dir) / "raw" / "chunk_000000.txt").write_bytes(
                            b"TAMPERED_RAW_BYTES\r\n"
                        )
                    raise
                if should_tamper:
                    (run_dir / "raw" / "chunk_000000.txt").write_bytes(b"TAMPERED_RAW_BYTES\r\n")
                return res

        monkeypatch.setattr(bringup_mod, "SweepEngine", _TamperingEngine)
        tamper_dest = tmp_path / f"gold_tampered_{target_case}"
        with pytest.raises(ProtocolError, match="SHA-256 mismatch"):
            run_capture_golden(
                f"MOCK::GOLD_TAMPER_{target_case}",
                family=InstrumentFamily.E5270B,
                force_slot=4,
                sense_slot=5,
                out_dir=tamper_dest,
                expected_ohms=1000.0,
                max_v=0.1,
                icomp_a=1e-3,
                confirm_sacrificial_load=True,
                transport_factory=_clean_factory,
            )
        assert not tamper_dest.exists()


def test_capture_golden_requires_compliance_evidence_in_compliance_no_abort(tmp_path):
    import hashlib

    # Negative control: open circuit on compliance_no_abort (no compliance bits in FMT 21) MUST
    # fail fail-closed and refuse to publish golden_index.json!
    neg_call = {"n": 0}

    def _open_on_compliance_no_abort_factory(_res, _to):
        idx = neg_call["n"]
        neg_call["n"] += 1
        dut = (
            OpenCircuitDUT(leakage_a=1e-12)
            if idx == 5
            else ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0)
        )
        return MockVisaTransport(FlexInstrumentEmulator(family=InstrumentFamily.E5270B, dut=dut))

    neg_dest = tmp_path / "gold_missing_comp"
    with pytest.raises(ProtocolError, match="expected compliance status evidence"):
        run_capture_golden(
            "MOCK::GOLD_NEG_COMP",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=neg_dest,
            expected_ohms=1000.0,
            max_v=0.5,
            icomp_a=0.01,
            confirm_sacrificial_load=True,
            transport_factory=_open_on_compliance_no_abort_factory,
        )
    assert not neg_dest.exists()

    # Positive control: real compliance on 1 kOhm resistor succeeds and records compliance_points.
    pos_dest = tmp_path / "gold_pos_comp"
    run_capture_golden(
        "MOCK::GOLD_POS_COMP",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        out_dir=pos_dest,
        expected_ohms=1000.0,
        max_v=0.5,
        icomp_a=0.01,
        confirm_sacrificial_load=True,
        transport_factory=lambda _r, _t: MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
        ),
    )
    idx = json.loads((pos_dest / "golden_index.json").read_text(encoding="utf-8"))
    comp_entry = idx["cases"]["compliance_no_abort"]
    assert comp_entry["compliance_points"] > 0
    assert (
        hashlib.sha256((pos_dest / comp_entry["raw_file"]).read_bytes()).hexdigest()
        == comp_entry["raw_sha256"]
    )


def test_hil_resistor_rejects_piecewise_ten_x_outlier_despite_valid_median(tmp_path):
    class _PiecewiseOutlierDUT:
        def evaluate(self, voltages: dict[int, float], temperature_k: float = 300.0):
            del temperature_k
            v = voltages.get(4, 0.0) - voltages.get(5, 0.0)
            r = 1000.0 if abs(v) <= 0.30 + 1e-9 else 10_000.0
            i = v / r
            return {4: i, 5: -i}

    rep = run_resistor_hil(
        "MOCK::HIL_OUTLIER",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_outlier",
        transport_factory=lambda _r, _t: MockVisaTransport(
            FlexInstrumentEmulator(family=InstrumentFamily.E5270B, dut=_PiecewiseOutlierDUT())
        ),
    )
    assert rep["overall_pass"] is False
    for fmt_key in ("fmt_21_sweep", "fmt_11_sweep"):
        chk = rep["checks"][fmt_key]
        assert chk["measured_ohms_median"] == pytest.approx(1000.0, rel=1e-3)
        assert chk["all_nonzero_valid"] is True
        assert chk["pointwise_passed_points"] == 6
        assert chk["max_point_relative_error_pct"] == pytest.approx(900.0, rel=1e-3)
        assert chk["all_nonzero_within_tolerance"] is False
        assert chk["within_tolerance"] is False


def test_resistor_hil_rejects_wrong_source_grid_and_abort_close_failure(tmp_path):
    # 1. Synthetic 1 kOhm response returning 0.0 V + ten 0.05 V points (consistent I=V/R at 0.05 V)
    #    MUST fail grid coverage AND stop bring-up early before running remaining sweeps!
    for fmt_key, target_idx in (("fmt_21_sweep", 0), ("fmt_11_sweep", 1)):
        sweep_idx = {"n": 0}

        def _wrong_grid_factory(_res, _to, _target_idx=target_idx, _sweep_idx=sweep_idx):
            idx = _sweep_idx["n"]
            _sweep_idx["n"] += 1
            emu = FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
            tr = MockVisaTransport(emu)
            orig_read = tr.read

            def _skewed_grid_read() -> str:
                payload = orig_read()
                if idx == _target_idx and _target_idx == 0 and "WDv" in payload:
                    tokens = ["000DI+0.000000E+00,000EI+0.000000E+00,  WDv+0.000000E+00"]
                    for step_i in range(1, 11):
                        boundary = "E" if step_i == 10 else "W"
                        tokens.append(
                            f"000DI+5.000000E-05,000EI-5.000000E-05,  {boundary}Dv+0.050000E+00"
                        )
                    return ",".join(tokens) + "\r\n"
                if idx == _target_idx and _target_idx == 1 and "WDV" in payload:
                    tokens = ["NDI+0.000000E+00,NEI+0.000000E+00,WDV+0.000000E+00"]
                    for step_i in range(1, 11):
                        boundary = "E" if step_i == 10 else "W"
                        tokens.append(
                            f"NDI+5.000000E-05,NEI-5.000000E-05,{boundary}DV+0.050000E+00"
                        )
                    return ",".join(tokens) + "\r\n"
                return payload

            tr.read = _skewed_grid_read  # type: ignore[method-assign]
            return tr

        grid_rep = run_resistor_hil(
            f"MOCK::HIL_WRONG_GRID::{fmt_key}",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            expected_ohms=1000.0,
            confirm_sacrificial_load=True,
            out_dir=tmp_path / f"hil_wrong_grid_{fmt_key}",
            transport_factory=_wrong_grid_factory,
        )
        assert grid_rep["overall_pass"] is False
        assert grid_rep["stopped_early"] is True
        assert sweep_idx["n"] == target_idx + 1
        if target_idx == 0:
            assert grid_rep["checks"]["fmt_11_sweep"]["skipped"] is True
        else:
            assert grid_rep["checks"]["fmt_21_sweep"]["within_tolerance"] is True
        assert grid_rep["checks"]["compliance_flag_check"]["skipped"] is True
        assert grid_rep["checks"]["active_abort_check"]["skipped"] is True

        chk = grid_rep["checks"][fmt_key]
        assert chk["abort_mode"] == "source_grid_mismatch"
        assert chk["archive_clean"] is False
        assert chk["pointwise_passed_points"] == 10
        assert chk["all_nonzero_within_tolerance"] is True
        assert chk["grid_matched"] is False
        assert chk["max_grid_error_v"] == pytest.approx(0.45, rel=1e-4)
        assert chk["within_tolerance"] is False
        rec_g = RunStore.recover(chk["run_dir"])
        assert rec_g.dataframe["set_Force_V"].tolist() == pytest.approx(
            [0.5 * i / 10 for i in range(11)]
        )
        assert rec_g.dataframe["reported_Force_V"].tolist() == pytest.approx([0.0] + [0.05] * 10)

    # 2. Close failure injected ONLY on the active-abort subtest surfaces session_released=False
    #    and fails active_abort_check + overall_pass while still confirming electrical safety.
    abort_idx = {"n": 0}

    def _fail_abort_close_factory(_res, _to):
        idx = abort_idx["n"]
        abort_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.02 if idx == 3 else 0.0,
        )
        faults = FaultInjectionConfig(fail_close=True) if idx == 3 else FaultInjectionConfig()
        return MockVisaTransport(emu, faults=faults)

    abort_close_rep = run_resistor_hil(
        "MOCK::HIL_ABORT_CLOSE",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_abort_close",
        transport_factory=_fail_abort_close_factory,
    )
    assert abort_close_rep["overall_pass"] is False
    achk = abort_close_rep["checks"]["active_abort_check"]
    assert achk["shutdown_confirmed"] is True
    assert achk["session_released"] is False
    assert achk["close_errors"]
    assert achk["passed"] is False


def test_resistor_hil_rejects_gross_zero_voltage_current_and_tolerates_noise_floor(tmp_path):
    class _ZeroOffsetDUT:
        def __init__(self, zero_i_a: float) -> None:
            self.zero_i_a = zero_i_a

        def evaluate(self, voltages: dict[int, float], temperature_k: float = 300.0):
            del temperature_k
            v = voltages.get(4, 0.0) - voltages.get(5, 0.0)
            i = self.zero_i_a if abs(v) <= 1e-9 else v / 1000.0
            return {4: i, 5: -i}

    # 1. Gross +0.8 mA / -0.8 mA at 0 V MUST fail qualification despite nominal nonzero points.
    bad_rep = run_resistor_hil(
        "MOCK::HIL_ZERO_OFFSET_BAD",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "zero_bad",
        transport_factory=lambda _r, _t: MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B, dut=_ZeroOffsetDUT(zero_i_a=0.8e-3)
            )
        ),
    )
    assert bad_rep["overall_pass"] is False
    for fmt_key in ("fmt_21_sweep", "fmt_11_sweep"):
        chk = bad_rep["checks"][fmt_key]
        assert chk["all_nonzero_within_tolerance"] is True
        assert chk["grid_matched"] is True
        assert chk["zero_voltage_points"] == 1
        assert chk["max_zero_voltage_force_current_a"] == pytest.approx(0.8e-3)
        assert chk["max_zero_voltage_return_current_a"] == pytest.approx(0.8e-3)
        assert chk["zero_voltage_within_tolerance"] is False
        assert chk["within_tolerance"] is False

    # 2. Small +5 nA / -5 nA noise floor at 0 V stays within tolerance and passes cleanly.
    ok_rep = run_resistor_hil(
        "MOCK::HIL_ZERO_OFFSET_OK",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "zero_ok",
        transport_factory=lambda _r, _t: MockVisaTransport(
            FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B, dut=_ZeroOffsetDUT(zero_i_a=5e-9)
            )
        ),
    )
    assert ok_rep["overall_pass"] is True
    for fmt_key in ("fmt_21_sweep", "fmt_11_sweep"):
        chk = ok_rep["checks"][fmt_key]
        assert chk["zero_voltage_points"] == 1
        assert chk["max_zero_voltage_force_current_a"] == pytest.approx(5e-9)
        assert chk["max_zero_voltage_return_current_a"] == pytest.approx(5e-9)
        assert chk["zero_voltage_within_tolerance"] is True
        assert chk["within_tolerance"] is True


def test_resistor_hil_rejects_unclamped_compliance_and_spoofed_low_nub(tmp_path):
    # 1. Unclamped 500 uA compliance curve (against 125 uA tight clamp) with bogus 0 V
    #    compliance flag MUST fail compliance_flag_check and overall_pass.
    comp_idx = {"n": 0}

    def _unclamped_comp_factory(_res, _to):
        idx = comp_idx["n"]
        comp_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.02 if idx == 3 else 0.0,
        )
        tr = MockVisaTransport(emu)
        orig_read = tr.read

        def _fake_unclamped_comp_read() -> str:
            payload = orig_read()
            if idx == 2 and "WDv" in payload:
                # Replace 6-point tight compliance curve with unclamped ohmic currents up to 500 uA
                # and set bogus compliance bit 8 on 0.0 V only.
                voltages = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)

                # Normalize 2-digit exponents explicitly for strict FLEX 13-char mantissa/exponent.
                def _fmt13(val: float) -> str:
                    m, e = f"{val:+.6E}".split("E")
                    return f"{m}E{e[0]}{int(e[1:]):02d}"

                fixed_tokens: list[str] = []
                for step_i, v_val in enumerate(voltages):
                    i_val = v_val / 1000.0
                    st = "008" if step_i == 0 else "000"
                    boundary = "E" if step_i == len(voltages) - 1 else "W"
                    fixed_tokens.append(f"{st}DI{_fmt13(i_val)}")
                    fixed_tokens.append(f"{st}EI{_fmt13(-i_val)}")
                    fixed_tokens.append(f"  {boundary}Dv{_fmt13(v_val)}")
                return ",".join(fixed_tokens) + "\r\n"
            return payload

        tr.read = _fake_unclamped_comp_read  # type: ignore[method-assign]
        return tr

    unclamped_rep = run_resistor_hil(
        "MOCK::HIL_UNCLAMPED_COMP",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_unclamped_comp",
        transport_factory=_unclamped_comp_factory,
    )
    assert unclamped_rep["overall_pass"] is False
    cchk = unclamped_rep["checks"]["compliance_flag_check"]
    assert cchk["compliance_points_detected"] == 1
    assert cchk["expected_clamped_points"] == 4
    assert cchk["clamped_points_verified"] == 0
    assert cchk["zero_v_compliance_clean"] is False
    assert cchk["clamp_current_within_tolerance"] is False
    assert cchk["passed"] is False

    # 2. Ignored AB on abort check completing 101 pts (303 tokens) with spoofed NUB? = 300
    #    MUST detect unread tail before BC and fail readback_ok + interrupted + overall_pass.
    nub_idx = {"n": 0}

    def _spoofed_nub_factory(_res, _to):
        idx = nub_idx["n"]
        nub_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.002 if idx == 3 else 0.0,
        )
        tr = MockVisaTransport(
            emu,
            faults=FaultInjectionConfig(ignore_abort_write=(idx == 3)),
        )
        orig_query = tr.query
        first_nub_spoofed = {"done": False}

        def _spoof_nub_query(cmd: str) -> str:
            resp = orig_query(cmd)
            if (
                idx == 3
                and cmd.strip().upper() == "NUB?"
                and not first_nub_spoofed["done"]
                and resp.strip() == "303"
            ):
                first_nub_spoofed["done"] = True
                return "300\r\n"
            return resp

        tr.query = _spoof_nub_query  # type: ignore[method-assign]
        return tr

    spoof_rep = run_resistor_hil(
        "MOCK::HIL_SPOOF_NUB",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_spoof_nub",
        transport_factory=_spoofed_nub_factory,
    )
    assert spoof_rep["overall_pass"] is False
    achk = spoof_rep["checks"]["active_abort_check"]
    assert achk["readback_ok"] is False
    assert "unread data remained" in str(achk["readback_error"])
    assert achk["interrupted_by_ab_or_dcl"] is False
    assert achk["passed"] is False

    # 3. Ignored AB returning NUB? = 0 while STB Data Ready bit 0 stays set MUST fail readback_ok,
    #    issue BC to clear the contradictory buffer, and fail overall_pass.
    zero_nub_idx = {"n": 0}

    def _zero_nub_factory(_res, _to):
        idx = zero_nub_idx["n"]
        zero_nub_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.002 if idx == 3 else 0.0,
        )
        tr = MockVisaTransport(
            emu,
            faults=FaultInjectionConfig(ignore_abort_write=(idx == 3)),
        )
        orig_query = tr.query
        spoofed_zero = {"done": False}

        def _zero_nub_query(cmd: str) -> str:
            resp = orig_query(cmd)
            if (
                idx == 3
                and cmd.strip().upper() == "NUB?"
                and not spoofed_zero["done"]
                and int(resp.strip()) > 0
            ):
                spoofed_zero["done"] = True
                return "0\r\n"
            return resp

        tr.query = _zero_nub_query  # type: ignore[method-assign]
        return tr

    zero_nub_rep = run_resistor_hil(
        "MOCK::HIL_ZERO_NUB",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_zero_nub",
        transport_factory=_zero_nub_factory,
    )
    assert zero_nub_rep["overall_pass"] is False
    zachk = zero_nub_rep["checks"]["active_abort_check"]
    assert zachk["readback_ok"] is False
    assert "NUB?=0 disagreed with output buffer" in str(zachk["readback_error"])
    assert zachk["interrupted_by_ab_or_dcl"] is False
    assert zachk["passed"] is False

    # 4. Unexpected compliance flag on pre-clamp 0.1 V row in tight clamp sweep MUST fail.
    pre_idx = {"n": 0}

    def _pre_clamp_flagged_factory(_res, _to):
        idx = pre_idx["n"]
        pre_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.02 if idx == 3 else 0.0,
        )
        tr = MockVisaTransport(emu)
        orig_read = tr.read

        def _fmt13(val: float) -> str:
            m, e = f"{val:+.6E}".split("E")
            return f"{m}E{e[0]}{int(e[1:]):02d}"

        def _tampered_pre_clamp_read() -> str:
            payload = orig_read()
            if idx == 2 and "WDv" in payload:
                voltages = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
                fixed_tokens: list[str] = []
                for step_i, v_val in enumerate(voltages):
                    if step_i == 0:
                        i_val, st = 0.0, "000"
                    elif step_i == 1:
                        # 0.1 V should be ~100 uA unflagged, NOT 0 A + compliance!
                        i_val, st = 0.0, "008"
                    else:
                        i_val, st = 125e-6, "008"
                    boundary = "E" if step_i == len(voltages) - 1 else "W"
                    fixed_tokens.append(f"{st}DI{_fmt13(i_val)}")
                    st_ret = "004" if (st == "008" and step_i > 1) else st
                    fixed_tokens.append(f"{st_ret}EI{_fmt13(-i_val)}")
                    fixed_tokens.append(f"  {boundary}Dv{_fmt13(v_val)}")
                return ",".join(fixed_tokens) + "\r\n"
            return payload

        tr.read = _tampered_pre_clamp_read  # type: ignore[method-assign]
        return tr

    pre_rep = run_resistor_hil(
        "MOCK::HIL_PRE_CLAMP_FLAG",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_pre_clamp_flag",
        transport_factory=_pre_clamp_flagged_factory,
    )
    assert pre_rep["overall_pass"] is False
    pcchk = pre_rep["checks"]["compliance_flag_check"]
    assert pcchk["expected_pre_clamp_points"] == 1
    assert pcchk["pre_clamp_points_verified"] == 0
    assert pcchk["pre_clamp_ohmic_clean"] is False
    assert pcchk["passed"] is False

    # 5. Marking nominal 10 mA-limit FMT 21 / FMT 11 sweeps as in compliance MUST fail both.
    nom_idx = {"n": 0}

    def _nominal_flagged_factory(_res, _to):
        idx = nom_idx["n"]
        nom_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.02 if idx == 3 else 0.0,
        )
        tr = MockVisaTransport(emu)
        orig_read = tr.read

        def _flagged_nominal_read() -> str:
            payload = orig_read()
            if idx == 0:
                return payload.replace("000DI", "008DI")
            if idx == 1:
                return payload.replace("NDI", "CDI")
            return payload

        tr.read = _flagged_nominal_read  # type: ignore[method-assign]
        return tr

    nom_rep = run_resistor_hil(
        "MOCK::HIL_NOMINAL_FLAG",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_nominal_flag",
        transport_factory=_nominal_flagged_factory,
    )
    assert nom_rep["overall_pass"] is False
    for fmt_key in ("fmt_21_sweep", "fmt_11_sweep"):
        fchk = nom_rep["checks"][fmt_key]
        assert fchk["no_compliance_flags"] is False
        assert fchk["unexpected_compliance_points"] == 11
        assert fchk["within_tolerance"] is False


def test_resistor_hil_requires_local_force_compliance_not_other_only(tmp_path):
    # 0. Clean 1 kOhm run passes compliance_flag_check with Force=008 and Return=004 on clamp pts.
    clean_rep = run_resistor_hil(
        "sim://e5270b-resistor",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "clean_ok",
    )
    assert clean_rep["overall_pass"] is True
    clean_chk = clean_rep["checks"]["compliance_flag_check"]
    assert clean_chk["local_force_compliance_points"] == 4
    assert clean_chk["unexpected_return_local_compliance_points"] == 0
    assert clean_chk["passed"] is True

    # Confirm the recovered 6-point compliance archive explicitly recorded Force=008, Return=004.
    runs_root = tmp_path / "clean_ok"
    comp_rec = next(
        RunStore.recover(p)
        for p in runs_root.iterdir()
        if (
            p.is_dir()
            and (p / "manifest.json").is_file()
            and len(RunStore.recover(p).dataframe) == 6
        )
    )
    clamped_rows = comp_rec.dataframe[comp_rec.dataframe["set_Force_V"] >= 0.19]
    assert len(clamped_rows) == 4
    assert list(clamped_rows["status_Force_I"]) == ["008", "008", "008", "008"]
    assert list(clamped_rows["status_Return_I"]) == ["004", "004", "004", "004"]

    # 1. Spoofing 004 (OTHER_COMPLIANCE only) on both Force & Return at clamp points MUST fail.
    both_other_idx = {"n": 0}

    def _both_other_only_factory(_res, _to):
        idx = both_other_idx["n"]
        both_other_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.02 if idx == 3 else 0.0,
        )
        tr = MockVisaTransport(emu)
        orig_read = tr.read

        def _read_both_other() -> str:
            payload = orig_read()
            if idx == 2 and "WDv" in payload:
                return payload.replace("008DI", "004DI").replace("008EI", "004EI")
            return payload

        tr.read = _read_both_other  # type: ignore[method-assign]
        return tr

    both_other_rep = run_resistor_hil(
        "MOCK::HIL_BOTH_OTHER_ONLY",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "both_other",
        transport_factory=_both_other_only_factory,
    )
    assert both_other_rep["overall_pass"] is False
    bo_chk = both_other_rep["checks"]["compliance_flag_check"]
    assert bo_chk["local_force_compliance_points"] == 0
    assert bo_chk["compliance_points_detected"] == 0
    assert bo_chk["clamped_points_verified"] == 0
    assert bo_chk["passed"] is False

    # 2. Swapping Force=004 (other-only) and Return=008 (unexpected local comp) MUST also fail.
    swapped_idx = {"n": 0}

    def _swapped_comp_factory(_res, _to):
        idx = swapped_idx["n"]
        swapped_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            step_delay_sim_s=0.02 if idx == 3 else 0.0,
        )
        tr = MockVisaTransport(emu)
        orig_read = tr.read

        def _read_swapped() -> str:
            payload = orig_read()
            if idx == 2 and "WDv" in payload:
                return payload.replace("008DI", "004DI").replace("004EI", "008EI")
            return payload

        tr.read = _read_swapped  # type: ignore[method-assign]
        return tr

    swapped_rep = run_resistor_hil(
        "MOCK::HIL_SWAPPED_COMP",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "swapped",
        transport_factory=_swapped_comp_factory,
    )
    assert swapped_rep["overall_pass"] is False
    sw_chk = swapped_rep["checks"]["compliance_flag_check"]
    assert sw_chk["local_force_compliance_points"] == 0
    assert sw_chk["unexpected_return_local_compliance_points"] == 4
    assert sw_chk["clamped_points_verified"] == 0
    assert sw_chk["passed"] is False

    # 3. FMT 11 alpha 'T' (other-only) on both Force & Return at clamp points MUST also fail.
    fmt11_other_idx = {"n": 0}

    def _fmt11_other_factory(_res, _to):
        idx = fmt11_other_idx["n"]
        fmt11_other_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.B1500,
            dut=ResistorDUT(slot_a=1, slot_b=2, resistance_ohm=1000.0),
            step_delay_sim_s=0.02 if idx == 3 else 0.0,
        )
        tr = MockVisaTransport(emu)
        orig_read = tr.read

        def _read_fmt11_other() -> str:
            payload = orig_read()
            if idx == 2 and "WAV" in payload:
                return payload.replace("CAI", "TAI").replace("CBI", "TBI")
            return payload

        tr.read = _read_fmt11_other  # type: ignore[method-assign]
        return tr

    fmt11_rep = run_resistor_hil(
        "MOCK::HIL_FMT11_OTHER",
        family=InstrumentFamily.B1500,
        force_slot=1,
        sense_slot=2,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "fmt11_other",
        transport_factory=_fmt11_other_factory,
    )
    assert fmt11_rep["overall_pass"] is False
    f11_chk = fmt11_rep["checks"]["compliance_flag_check"]
    assert f11_chk["local_force_compliance_points"] == 0
    assert f11_chk["clamped_points_verified"] == 0
    assert f11_chk["passed"] is False


def test_sim_uri_asu_slots_propagation_and_pcomp_dynamic_range_e2e(tmp_path):
    from pyvar3.instruments.b1500 import B1500Backend
    from pyvar3.sim.flex_emulator import create_sim_transport

    # 1. Invalid ASU slots on sim:// URIs fail cleanly.
    with pytest.raises(ValueError, match="cannot be attached"):
        create_sim_transport("sim://e5270b", asu_slots=frozenset({1}))
    with pytest.raises(ValueError, match="empty or missing"):
        create_sim_transport("sim://b1500", asu_slots=frozenset({8}))

    # 2. run_read_only_probe and SweepEngine propagate asu_slots to sim://e5270b and sim://b1500.
    probe_path = tmp_path / "sim_probe.json"
    run_read_only_probe(
        "sim://e5270b",
        family=InstrumentFamily.E5270B,
        asu_slots=frozenset({4}),
        out_path=probe_path,
    )
    probe_disk = json.loads(probe_path.read_text(encoding="utf-8"))
    assert probe_disk["inventory"]["slots"]["4"]["has_verified_asu"] is True

    e5270b_1pa = ExperimentPlan(
        name="sim_e5270b_1pa",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True, current_range_code=-8),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=1e-6
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=1e-3),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 1.1e-3, "Return": 1.1e-3},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    res_asu = SweepEngine(E5270BBackend("sim://e5270b")).run(
        e5270b_1pa, tmp_path / "sim_asu_run", asu_slots=frozenset({4})
    )
    assert res_asu.final_state == "COMPLETED"
    assert RunStore.recover(res_asu.run_dir).is_clean is True

    # 3. WV with Pcomp completes and recovers cleanly under >= 20 V dynamic DAC resolution.
    pcomp_plan = ExperimentPlan(
        name="pcomp_e2e",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.0,
            stop_v=25.0,
            steps=6,
            current_compliance_a=0.05,
            power_compliance_w=1.0,
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.05),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 30.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.06, "Return": 0.06},
            max_differential_voltage={"Force-Return": 30.0},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    res_pc = SweepEngine(E5270BBackend("sim://e5270b-resistor")).run(
        pcomp_plan, tmp_path / "pcomp_run"
    )
    assert res_pc.final_state == "COMPLETED"
    assert RunStore.recover(res_pc.run_dir).is_clean is True

    b1500_1pa = ExperimentPlan(
        name="sim_b1500_1pa",
        instrument_family=InstrumentFamily.B1500,
        terminals=(
            TerminalMapping(role="Gate", slot=2, measure_current=True),
            TerminalMapping(role="Drain", slot=1, measure_current=True, current_range_code=8),
            TerminalMapping(role="Source", slot=3, measure_current=False),
            TerminalMapping(role="Bulk", slot=4, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Gate", start_v=0.0, stop_v=0.4, steps=3, current_compliance_a=1e-3
        ),
        constant_biases=(
            ConstantBias(role="Drain", voltage_v=0.1, current_compliance_a=1e-3),
            ConstantBias(role="Source", voltage_v=0.0, current_compliance_a=1e-3),
            ConstantBias(role="Bulk", voltage_v=0.0, current_compliance_a=1e-3),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Gate": 1.0, "Drain": 1.0, "Source": 1.0, "Bulk": 1.0},
            max_abs_current_by_role={
                "Gate": 1.1e-3,
                "Drain": 1.1e-3,
                "Source": 1.1e-3,
                "Bulk": 1.1e-3,
            },
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    res_b = SweepEngine(B1500Backend("sim://b1500")).run(
        b1500_1pa, tmp_path / "sim_b1500_asu", asu_slots=frozenset({1})
    )
    assert res_b.final_state == "COMPLETED"


def test_offline_ack_uses_locked_identity_snapshot_once(tmp_path, monkeypatch, capsys):
    """Finding 9a: safe-shutdown offline ack uses exclusive_resource_guard's locked identity."""
    from pyvar3 import cli as cli_mod
    from pyvar3.instruments import session as session_mod
    from pyvar3.instruments.safety import SafetyLatch, SafetyState

    monkeypatch.setenv("PYVAR3_STATE_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    canon_gpib = "GPIB0::17::INSTR"
    latch_concrete = SafetyLatch(canon_gpib)
    latch_concrete.bind_canonical_resource(canon_gpib)
    latch_concrete.mark_energized()
    latch_concrete.invalidate_owner_session(mark_unknown_reason="concrete gpib still unverified")

    latch_alias = SafetyLatch("LAB_SMU")
    latch_alias._persist_state_locked  # type: ignore[attr-defined]
    latch_alias.bind_canonical_resource("LAB_SMU")
    with latch_alias._lock:
        latch_alias._persist_state_locked(
            SafetyState.UNKNOWN_OUTPUT_STATE, "alias latch before reboot"
        )

    calls = {"n": 0}

    def _shifting_resolve(resource: str, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return ("LAB_SMU", frozenset())
        return (canon_gpib, frozenset({"LAB_SMU"}))

    monkeypatch.setattr(session_mod, "resolve_visa_identity", _shifting_resolve)
    rc = cli_mod.main(
        [
            "safe-shutdown",
            "--resource",
            "LAB_SMU",
            "--acknowledge-offline-note",
            "verified physically off",
        ]
    )
    assert rc == 0
    assert calls["n"] == 1
    out = json.loads(capsys.readouterr().out)
    assert out["canonical_resource"] == "LAB_SMU"
    assert SafetyLatch(canon_gpib).state == SafetyState.UNKNOWN_OUTPUT_STATE
    SafetyLatch(canon_gpib).acknowledge_recovery("clean test state")


def test_emulator_compliant_voltage_measurement_and_indeterminate_dual_compliance(tmp_path):
    """Finding 10: Emulator reports compliant terminal voltage, never unclamped setpoint."""
    from pyvar3.instruments.capabilities import InstrumentFamily
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.run_store import RunStore

    # 1. 1 kOhm resistor, Force=1.0 V with 100 uA compliance, Return=0 V (10 mA) -> V_Force = 0.1 V!
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    plan_v = ExperimentPlan(
        name="compliant_v_resistor",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(
                role="Force",
                slot=4,
                measure_current=False,
                measure_voltage=True,
                voltage_range_code=0,
            ),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=1.0, steps=2, current_compliance_a=1e-4
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 2.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 2e-4, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21, auto_abort_on_compliance=False),
    )
    res_v = SweepEngine(
        E5270BBackend("MOCK::COMP_V", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(plan_v, tmp_path / "comp_v_run")
    df_v = RunStore.recover(res_v.run_dir).dataframe
    assert float(df_v.iloc[-1]["meas_Force_V_V"]) == pytest.approx(0.1)
    assert float(df_v.iloc[-1]["reported_Force_V"]) == pytest.approx(1.0)

    # 2. Both terminals at compliant ceiling across ideal resistor -> indeterminate -> INVALID_DATA.
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    # 102.5 uA Force vs 100 uA Return (+2.5% opposite polarity = 102.5 uA exact tie!)
    plan_tie = ExperimentPlan(
        name="dual_compliant_tie",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(
                role="Force",
                slot=4,
                measure_current=False,
                measure_voltage=True,
                voltage_range_code=0,
            ),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=1.0, stop_v=1.0, steps=1, current_compliance_a=1.025e-4
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=1e-4),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 2.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 2e-4, "Return": 2e-4},
        ),
        acquisition=AcquisitionSettings(output_format=21, auto_abort_on_compliance=False),
    )
    with pytest.raises(MeasurementAbortedError) as exc_tie:
        SweepEngine(
            E5270BBackend(
                "MOCK::COMP_TIE",
                transport_factory=lambda _r, _t: MockVisaTransport(emu2),
            )
        ).run(plan_tie, tmp_path / "comp_tie_run")
    assert exc_tie.value.mode == "auto_aborted_sentinel"


def test_emulator_fixed_rv_overflow_compliant_kcl_and_golden_guards(tmp_path):
    """Findings 5d, 5f & 5g: RV overrange, compliant KCL, and golden compliance/close guards."""
    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.exceptions import MeasurementAbortedError, ProtocolError, TransportError
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.hil.bringup import run_capture_golden
    from pyvar3.instruments.capabilities import InstrumentFamily
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.sim.dut_models import MosfetDUT, ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport

    # 1. Fixed RV = -11 (2 V range) measuring 5 V must flag ADC_OVERFLOW | INVALID_DATA.
    emu_rv = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, resistance_ohm=1000.0),
    )
    plan_rv = ExperimentPlan(
        name="fixed_rv_overflow",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(
                role="Force",
                slot=4,
                measure_current=False,
                measure_voltage=True,
                voltage_range_code=-11,
            ),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=5.0, stop_v=5.0, steps=1, current_compliance_a=0.05
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 10.0},
            max_abs_current_by_role={"Force": 0.1},
        ),
        acquisition=AcquisitionSettings(output_format=21, auto_abort_on_compliance=False),
    )
    res_rv = SweepEngine(
        E5270BBackend("MOCK::RV_OVER", transport_factory=lambda _r, _t: MockVisaTransport(emu_rv))
    ).run(plan_rv, tmp_path / "rv_over_run")
    df_rv = RunStore.recover(res_rv.run_dir).dataframe
    assert bool(df_rv.iloc[0]["valid_Force_V"]) is False

    # 2. Compliant Drain measurement on MosfetDUT recomputes Source current -> KCL holds.
    emu_kcl = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=MosfetDUT(gate_slot=3, drain_slot=4, source_slot=5, vth0_v=0.45, k_beta=0.01),
    )
    plan_kcl = ExperimentPlan(
        name="compliant_mosfet_kcl",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Gate", slot=3, measure_current=True),
            TerminalMapping(
                role="Drain",
                slot=4,
                measure_current=False,
                measure_voltage=True,
                voltage_range_code=0,
            ),
            TerminalMapping(role="Source", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Drain", start_v=2.0, stop_v=2.0, steps=1, current_compliance_a=0.001
        ),
        constant_biases=(
            ConstantBias(role="Gate", voltage_v=3.0, current_compliance_a=0.01),
            ConstantBias(role="Source", voltage_v=0.0, current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Gate": 5.0, "Drain": 5.0, "Source": 1.0},
            max_abs_current_by_role={"Gate": 0.02, "Drain": 0.02, "Source": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21, auto_abort_on_compliance=False),
    )
    res_kcl = SweepEngine(
        E5270BBackend("MOCK::KCL_COMP", transport_factory=lambda _r, _t: MockVisaTransport(emu_kcl))
    ).run(plan_kcl, tmp_path / "kcl_comp_run")
    df_kcl = RunStore.recover(res_kcl.run_dir).dataframe
    i_gate = float(df_kcl.iloc[0]["meas_Gate_I_A"])
    i_source = float(df_kcl.iloc[0]["meas_Source_I_A"])
    assert float(df_kcl.iloc[0]["meas_Drain_V_V"]) < 2.0
    assert abs(i_source + i_gate + 0.001) <= 1e-6

    # 3. Finding 5f: Golden capture rejects compliance_no_abort when Return trips instead of Force.
    gold_neg_idx = {"n": 0}

    def _return_only_comp_factory(_res, _to):
        idx = gold_neg_idx["n"]
        gold_neg_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        if idx == 5:
            orig_w = tr.write

            def _swap_comp(cmd: str) -> None:
                if cmd.startswith("DV 5,"):
                    orig_w("DV 5,0,0,0.000125")
                elif cmd.startswith("WV 4,"):
                    parts = cmd.split(",")
                    parts[6] = "0.01"
                    orig_w(",".join(parts))
                else:
                    orig_w(cmd)

            tr.write = _swap_comp  # type: ignore[method-assign]
        return tr

    with pytest.raises(ProtocolError, match="expected compliance status evidence"):
        run_capture_golden(
            "MOCK::GOLD_RET_COMP",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=tmp_path / "gold_ret_comp",
            expected_ohms=1000.0,
            max_v=0.5,
            icomp_a=0.01,
            confirm_sacrificial_load=True,
            transport_factory=_return_only_comp_factory,
        )

    # 4. Finding 5g: Golden capture rejects publication when compliance_auto_abort has close_errors.
    gold_cls_idx = {"n": 0}

    def _abort_close_err_factory(_res, _to):
        idx = gold_cls_idx["n"]
        gold_cls_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        if idx == 6:
            tr.close = lambda: (_ for _ in ()).throw(RuntimeError("close_fail_gold"))  # type: ignore[method-assign]
        return tr

    gold_cls_dest = tmp_path / "gold_close_err"
    with pytest.raises((TransportError, MeasurementAbortedError)):
        run_capture_golden(
            "MOCK::GOLD_CLOSE_ERR",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=gold_cls_dest,
            expected_ohms=1000.0,
            max_v=0.5,
            icomp_a=0.01,
            confirm_sacrificial_load=True,
            transport_factory=_abort_close_err_factory,
        )
    assert not gold_cls_dest.exists()


def test_review_6371868258_golden_auto_abort_rejects_hidden_anomalies(tmp_path):
    """Verify Finding 9: compliance_auto_abort rejects wrong-grid / framing / NUB? errors."""
    idx_box = {"n": 0}

    def _corrupt_abort_factory(_res, _to):
        idx = idx_box["n"]
        idx_box["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        if idx == 6:
            orig_rr = tr.read_raw

            def _bad_grid_auto_abort_rr() -> bytes:
                raw = orig_rr().decode("ascii")
                # Corrupt point 0 source token from 0.0 V to 0.35 V (grid mismatch hidden by
                # sentinel + ERR? 227 auto_aborted_sentinel / protocol_anomaly masking).
                corrupted = raw.replace("  WDv+0.000000E+00", "  WDv+3.500000E-01", 1)
                return corrupted.encode("ascii")

            tr.read_raw = _bad_grid_auto_abort_rr  # type: ignore[method-assign]
        return tr

    gold_dest = tmp_path / "gold_bad_auto_abort"
    with pytest.raises((ProtocolError, MeasurementAbortedError)):
        run_capture_golden(
            "MOCK::GOLD_BAD_ABORT",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=gold_dest,
            expected_ohms=1000.0,
            max_v=0.5,
            icomp_a=0.01,
            confirm_sacrificial_load=True,
            transport_factory=_corrupt_abort_factory,
        )
    assert not gold_dest.exists()


def test_review_6387408395_cli_example_hil_and_golden_evidence(tmp_path, capsys, monkeypatch):
    """Verify Review #6387408395 Findings 1c (HIL), 2c (CLI), 3a (example), 4a, and 4b."""
    import importlib.util

    from pyvar3.exceptions import PlanValidationError, TransportError

    # 1c (bring-up): Unexpected hardware abort in fmt_21_sweep stops run_resistor_hil immediately.
    xe_calls_hil = {"n": 0}

    def _hil_post_read_abort_factory(_res, _to):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        orig_w = tr.write
        orig_rr = tr.read_raw
        orig_stb = tr.read_stb
        flag = {"seen": False}

        def _w(cmd: str) -> None:
            if cmd.strip() == "XE":
                xe_calls_hil["n"] += 1
            orig_w(cmd)

        def _rr() -> bytes:
            flag["seen"] = True
            return orig_rr()

        def _stb() -> int:
            val = orig_stb()
            if flag["seen"]:
                flag["seen"] = False
                return val | 128
            return val

        tr.write = _w  # type: ignore[method-assign]
        tr.read_raw = _rr  # type: ignore[method-assign]
        tr.read_stb = _stb  # type: ignore[method-assign]
        return tr

    hil_early = run_resistor_hil(
        "MOCK::R43_HIL_STOP",
        family=InstrumentFamily.E5270B,
        force_slot=4,
        sense_slot=5,
        expected_ohms=1000.0,
        confirm_sacrificial_load=True,
        out_dir=tmp_path / "hil_stop",
        transport_factory=_hil_post_read_abort_factory,
    )
    assert hil_early["overall_pass"] is False
    assert hil_early["stopped_early"] is True
    assert hil_early["stop_reason"]
    assert xe_calls_hil["n"] == 1
    assert hil_early["checks"]["fmt_11_sweep"]["skipped"] is True
    assert hil_early["checks"]["compliance_flag_check"]["skipped"] is True
    assert hil_early["checks"]["active_abort_check"]["skipped"] is True

    # 2c (CLI): Aborted `pyvar3 run` exits 130 when OFF confirmed vs 2 + CRITICAL warning when OFF
    #           is unconfirmed.
    nmos_plan = EXAMPLES_DIR / "e5270b_nmos_idvg.json"

    def _run_cli_abort(confirmed_off: bool, tag: str) -> tuple[int, str]:
        def _abort_run(*_a, **_kw):
            rep = ShutdownReport(
                confirmed_safe=confirmed_off,
                reason="test_abort",
                errors=() if confirmed_off else ("CL failed",),
            )
            raise MeasurementAbortedError(
                f"aborted {tag}",
                mode="active_abort",
                shutdown_report=rep,
            )

        with monkeypatch.context() as mp:
            mp.setattr("pyvar3.cli.SweepEngine.run", _abort_run)
            rc = cli_main(
                ["run", str(nmos_plan), "--resource", "sim://e5270b", "--out-dir", str(tmp_path)]
            )
        captured = capsys.readouterr()
        return rc, captured.err

    rc_conf, err_conf = _run_cli_abort(True, "confirmed")
    assert rc_conf == 130
    assert "UNKNOWN_OUTPUT_STATE" not in err_conf

    rc_unconf, err_unconf = _run_cli_abort(False, "unconfirmed")
    assert rc_unconf == 2
    assert "CRITICAL" in err_unconf
    assert "UNKNOWN_OUTPUT_STATE" in err_unconf
    assert "pyvar3 safe-shutdown" in err_unconf

    # 3a (Example): examples/run_e5270b_headless.py rejects duplicate protection keys pre-VISA I/O.
    dup_plan = tmp_path / "dup_protection.json"
    raw_nmos = nmos_plan.read_text(encoding="utf-8")
    dup_text = raw_nmos.replace(
        '"max_abs_current_by_role": {',
        '"max_abs_current_by_role": {\n      "Gate": 1.0,\n      "Gate": 0.001,',
        1,
    )
    assert dup_text != raw_nmos
    dup_plan.write_text(dup_text, encoding="utf-8")
    ex_path = Path(__file__).resolve().parent.parent / "examples" / "run_e5270b_headless.py"
    spec_ex = importlib.util.spec_from_file_location("run_e5270b_headless_mod", ex_path)
    assert spec_ex is not None and spec_ex.loader is not None
    mod_ex = importlib.util.module_from_spec(spec_ex)
    spec_ex.loader.exec_module(mod_ex)
    with monkeypatch.context() as mp:
        mp.setattr(sys, "argv", ["run_e5270b_headless.py", "--plan", str(dup_plan)])
        with pytest.raises(PlanValidationError, match="Duplicate JSON key"):
            mod_ex.main()

    # 4a (Golden evidence retention): Failed run_capture_golden preserves non-empty _raw_runs
    #    outside out_dir with exception note / preserved_raw_runs_dir & cleans stage/out_dir.
    fail_gold_idx = {"n": 0}

    def _fail_at_5_factory(_res, _to):
        idx = fail_gold_idx["n"]
        fail_gold_idx["n"] += 1
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        tr = MockVisaTransport(emu)
        if idx == 5:
            orig_xe_w = tr.write

            def _boom_on_xe(cmd: str) -> None:
                if cmd.strip() == "XE":
                    raise TransportError("injected XE failure on scenario 5")
                orig_xe_w(cmd)

            tr.write = _boom_on_xe  # type: ignore[method-assign]
        return tr

    gold_ret_dest = tmp_path / "gold_retain"
    with pytest.raises(TransportError, match="injected XE failure on scenario 5") as exc_gold:
        run_capture_golden(
            "MOCK::R43_GOLD_RETAIN",
            family=InstrumentFamily.E5270B,
            force_slot=4,
            sense_slot=5,
            out_dir=gold_ret_dest,
            expected_ohms=1000.0,
            max_v=0.5,
            icomp_a=0.01,
            confirm_sacrificial_load=True,
            transport_factory=_fail_at_5_factory,
        )
    preserved_dir = getattr(exc_gold.value, "preserved_raw_runs_dir", None)
    assert isinstance(preserved_dir, Path)
    assert preserved_dir.is_dir()
    assert preserved_dir.name.startswith("gold_retain.failed-runs-")
    assert preserved_dir.parent == tmp_path
    assert any(preserved_dir.iterdir())
    assert not gold_ret_dest.exists()
    assert not any(p.name.startswith(".staging-") for p in tmp_path.iterdir())

    # 4b (Golden auto-abort validation): Reject <2 points, invalid pre-trigger status, and Return
    #    current exceeding clamp on auto-abort scenario.
    for inject_mode in ("one_point", "bad_pre_status", "return_over_clamp"):
        idx_4b = {"n": 0}

        def _bad_auto_abort_4b(_res, _to, _m=inject_mode, _idx=idx_4b):
            cur_i = _idx["n"]
            _idx["n"] += 1
            emu = FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
            tr = MockVisaTransport(emu)
            if cur_i == 6:
                orig_rr = tr.read_raw

                def _tamper_4b(_orig=orig_rr, _mode=_m) -> bytes:
                    raw = _orig().decode("ascii")
                    if _mode == "one_point":
                        # Keep only the final compliance trigger point (< 2 points).
                        toks = raw.strip().split(",")
                        return (",".join(toks[-3:]) + "\r\n").encode("ascii")
                    if _mode == "bad_pre_status":
                        # Corrupt point 0 status 000 -> 001 (A/D overflow) on Force channel.
                        return raw.replace("000DI+", "001DI+", 1).encode("ascii")
                    # Corrupt Return channel current on pre-trigger point to exceed clamp bound.
                    return raw.replace("000EI-1.000000E-04", "000EI-5.000000E-03", 1).encode(
                        "ascii"
                    )

                tr.read_raw = _tamper_4b  # type: ignore[method-assign]
            return tr

        dest_4b = tmp_path / f"gold_4b_{inject_mode}"
        with pytest.raises((ProtocolError, MeasurementAbortedError)):
            run_capture_golden(
                f"MOCK::R43_4B::{inject_mode}",
                family=InstrumentFamily.E5270B,
                force_slot=4,
                sense_slot=5,
                out_dir=dest_4b,
                expected_ohms=1000.0,
                max_v=0.5,
                icomp_a=0.01,
                confirm_sacrificial_load=True,
                transport_factory=_bad_auto_abort_4b,
            )
        assert not dest_4b.exists()


def test_review_6394737227_golden_evidence_move_fsync_split_and_cli_reporting(
    tmp_path, monkeypatch, capsys
):
    """Verify Finding 4: separate move vs fsync error reporting and CLI preserved-path output."""
    from pyvar3 import cli as cli_mod
    from pyvar3.exceptions import TransportError
    from pyvar3.hil import bringup as bringup_mod
    from pyvar3.hil.bringup import run_capture_golden
    from pyvar3.instruments.capabilities import InstrumentFamily
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport

    def _fail_at_4_factory_builder():
        cnt = {"n": 0}

        def _fac(_res, _to):
            idx = cnt["n"]
            cnt["n"] += 1
            emu = FlexInstrumentEmulator(
                family=InstrumentFamily.E5270B,
                dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
            )
            tr = MockVisaTransport(emu)
            if idx == 3:
                orig_w = tr.write

                def _boom(cmd: str) -> None:
                    if cmd.strip() == "XE":
                        raise TransportError("injected XE failure on scenario 4")
                    orig_w(cmd)

                tr.write = _boom  # type: ignore[method-assign]
            return tr

        return _fac

    # 4a: Move succeeds -> _fsync_directory fails -> preserved_raw_runs_dir points to the NEW
    # failed-runs dir, stage_dir is removed, fsync error attribute + note are recorded.
    dest_fsync = tmp_path / "gold_fsync_fail"
    orig_fsync = bringup_mod._fsync_directory
    fsync_state = {"armed": True}

    def _fail_parent_fsync(path: Path) -> None:
        if fsync_state["armed"] and Path(path).resolve() == tmp_path.resolve():
            # Trigger on the parent fsync after staging dir is already created.
            if any(p.name.startswith("gold_fsync_fail.failed-runs-") for p in tmp_path.iterdir()):
                raise OSError("injected parent fsync failure")
        orig_fsync(path)

    with monkeypatch.context() as mp:
        mp.setattr(bringup_mod, "_fsync_directory", _fail_parent_fsync)
        with pytest.raises(TransportError, match="injected XE failure") as exc_fsync:
            run_capture_golden(
                "MOCK::R44_FSYNC",
                family=InstrumentFamily.E5270B,
                force_slot=4,
                sense_slot=5,
                out_dir=dest_fsync,
                expected_ohms=1000.0,
                max_v=0.5,
                icomp_a=0.01,
                confirm_sacrificial_load=True,
                transport_factory=_fail_at_4_factory_builder(),
            )
    landed = getattr(exc_fsync.value, "preserved_raw_runs_dir", None)
    assert isinstance(landed, Path)
    assert landed.is_dir()
    assert landed.name.startswith("gold_fsync_fail.failed-runs-")
    assert landed.parent == tmp_path
    assert isinstance(getattr(exc_fsync.value, "preserved_raw_runs_fsync_error", None), OSError)
    assert getattr(exc_fsync.value, "preserved_raw_runs_move_error", None) is None
    assert not any(p.name.startswith(".gold_fsync_fail.staging-") for p in tmp_path.iterdir())
    notes_str = " ".join(getattr(exc_fsync.value, "__notes__", ()))
    assert str(landed) in notes_str
    assert "fsync" in notes_str.lower()

    # 4b: os.replace fails -> preserved_raw_runs_dir points to staging _raw_runs dir and stage_dir
    # is NOT deleted.
    dest_mv = tmp_path / "gold_mv_fail"
    orig_replace = bringup_mod.os.replace

    def _fail_failed_runs_replace(src, dst):
        if "failed-runs-" in str(dst):
            raise OSError("injected cross-device move failure")
        return orig_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(bringup_mod.os, "replace", _fail_failed_runs_replace)
        with pytest.raises(TransportError, match="injected XE failure") as exc_mv:
            run_capture_golden(
                "MOCK::R44_MV",
                family=InstrumentFamily.E5270B,
                force_slot=4,
                sense_slot=5,
                out_dir=dest_mv,
                expected_ohms=1000.0,
                max_v=0.5,
                icomp_a=0.01,
                confirm_sacrificial_load=True,
                transport_factory=_fail_at_4_factory_builder(),
            )
    staged_kept = getattr(exc_mv.value, "preserved_raw_runs_dir", None)
    assert isinstance(staged_kept, Path)
    assert staged_kept.is_dir()
    assert staged_kept.name == "_raw_runs"
    assert any(staged_kept.iterdir())
    assert isinstance(getattr(exc_mv.value, "preserved_raw_runs_move_error", None), OSError)

    # 4c: CLI `capture-golden` reports actual landed path on both ordinary & fsync-failure rescue.
    for fail_fsync_cli in (False, True):
        tag = "cli_fsync" if fail_fsync_cli else "cli_ok"
        cli_dest = tmp_path / tag
        fac_fn = _fail_at_4_factory_builder()

        def _cli_wrap_capture(*args, _fac=fac_fn, _fail_fs=fail_fsync_cli, **kwargs):
            with monkeypatch.context() as inner_mp:
                if _fail_fs:

                    def _fsync_fail_cli(path: Path) -> None:
                        if any(
                            p.name.startswith(f"{tag}.failed-runs-") for p in tmp_path.iterdir()
                        ):
                            raise OSError("cli parent fsync failure")
                        orig_fsync(path)

                    inner_mp.setattr(bringup_mod, "_fsync_directory", _fsync_fail_cli)
                return bringup_mod.run_capture_golden(*args, transport_factory=_fac, **kwargs)

        capsys.readouterr()
        with monkeypatch.context() as mp_cli:
            mp_cli.setattr(cli_mod, "run_capture_golden", _cli_wrap_capture)
            rc = cli_mod.main(
                [
                    "capture-golden",
                    "--resource",
                    f"MOCK::R44_{tag}",
                    "--backend",
                    "e5270b",
                    "--force-slot",
                    "4",
                    "--sense-slot",
                    "5",
                    "--out-dir",
                    str(cli_dest),
                    "--confirm-sacrificial-load",
                ]
            )
        assert rc == 2
        captured = capsys.readouterr()
        preserved_hits = [
            p for p in tmp_path.iterdir() if p.name.startswith(f"{tag}.failed-runs-")
        ]
        assert len(preserved_hits) == 1
        assert str(preserved_hits[0]) in captured.err
        assert "Preserved raw RunStore evidence at:" in captured.err
        if fail_fsync_cli:
            assert "fsync failed" in captured.err
