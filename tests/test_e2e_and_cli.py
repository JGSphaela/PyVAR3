"""End-to-end integration tests for SweepEngine, B1500/E5270B, HIL kit, and CLI (#10, #12)."""

import json
from pathlib import Path

import pytest

from pyvar3.cli import main as cli_main
from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import SafetyLatchError
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ConstantBias,
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.hil.bringup import run_read_only_probe, run_resistor_hil
from pyvar3.instruments.b1500 import B1500Backend
from pyvar3.instruments.capabilities import InstrumentFamily, SweepMode
from pyvar3.instruments.safety import SafetyLatch, SafetyState, ShutdownReport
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


def test_cli_hil_resistor_capture_golden_and_recover(tmp_path):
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

    # Recover command works on one of the captured runs.
    raw_run = next(p for p in hil_dir.iterdir() if p.is_dir())
    assert (
        cli_main(["recover", str(raw_run), "--export-csv", str(tmp_path / "recovered.csv")]) == 0
    )
    assert (tmp_path / "recovered.csv").is_file()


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
            orig_read = tr.read
            orig_query = tr.query
            armed = {"active": False}

            def _arm_on_ab(cmd: str) -> None:
                orig_write(cmd)
                if cmd.strip().upper() == "AB":
                    armed["active"] = True
                    if readback_mode == "timeout":
                        tr.faults.timeout_on_read = True

            def _fault_once_read() -> str:
                if armed["active"] and readback_mode == "timeout":
                    armed["active"] = False
                    try:
                        return orig_read()
                    finally:
                        tr.faults.timeout_on_read = False
                data = orig_read()
                if armed["active"] and readback_mode in ("truncate", "garbage"):
                    armed["active"] = False
                    return data[:40] if readback_mode == "truncate" else (data + ",BADTOKEN")
                return data

            def _fault_once_query(cmd: str) -> str:
                resp = orig_query(cmd)
                if armed["active"] and readback_mode == "bad_nub" and cmd.strip().upper() == "NUB?":
                    armed["active"] = False
                    return "NOT_AN_INT\r\n"
                return resp

            tr.write = _arm_on_ab  # type: ignore[method-assign]
            tr.read = _fault_once_read  # type: ignore[method-assign]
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
