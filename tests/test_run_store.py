"""Tests for durable RunStore, crash/torn recovery, and derivative export (Issue #7)."""


import pandas as pd
import pytest

from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import StorageError
from pyvar3.experiment.compiler import PlanCompiler
from pyvar3.experiment.plan import (
    AcquisitionSettings,
    ExperimentPlan,
    InnerSweepAxis,
    OuterVoltageAxis,
    ProtectionPolicy,
    TerminalMapping,
)
from pyvar3.instruments.capabilities import InstrumentFamily, default_lab_e5270b_inventory
from pyvar3.instruments.e5270b import E5270BBackend
from pyvar3.instruments.flex_parser import parse_sweep_response
from pyvar3.instruments.safety import ShutdownReport
from pyvar3.sim.dut_models import ResistorDUT
from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
from pyvar3.sim.transport import MockVisaTransport
from pyvar3.storage.exporters import export_derivative_csv
from pyvar3.storage.run_store import RunStore, SweepChunk


def _plan_2d() -> ExperimentPlan:
    return ExperimentPlan(
        name="runstore/test:run",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Sense", slot=5, measure_current=False, measure_voltage=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=0.0,
            stop_v=0.4,
            steps=5,
            current_compliance_a=0.01,
        ),
        outer_axes=(
            OuterVoltageAxis(role="Sense", values_v=(0.0, 0.1), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Sense": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Sense": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )


def test_runs_never_collide_and_separate_set_vs_measured_voltages(tmp_path):
    emu1 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    plan = _plan_2d()
    r1 = SweepEngine(
        E5270BBackend("SIM1", transport_factory=lambda _r, _t: MockVisaTransport(emu1))
    ).run(plan, tmp_path)
    r2 = SweepEngine(
        E5270BBackend("SIM2", transport_factory=lambda _r, _t: MockVisaTransport(emu2))
    ).run(plan, tmp_path)

    assert r1.run_dir != r2.run_dir
    assert ":" not in r1.run_dir.name

    rec = RunStore.recover(r1.run_dir)
    assert rec.is_clean is True
    assert len(rec.committed_chunks) == 2
    assert len(rec.dataframe) == 10
    # Commanded outer voltage `set_Sense_V` NEVER overwrites measured `meas_Sense_V_V`!
    assert "set_Sense_V" in rec.dataframe.columns
    assert "meas_Sense_V_V" in rec.dataframe.columns
    assert "set_Force_V" in rec.dataframe.columns
    assert "meas_Force_I_A" in rec.dataframe.columns

    exported = export_derivative_csv(r1.run_dir, tmp_path / "out.csv")
    text = exported.read_text(encoding="utf-8")
    assert "# PyVAR3 v2 Derivative Export" in text
    df_back = pd.read_csv(exported, comment="#")
    assert len(df_back) == 10


def test_run_store_detects_torn_jsonl_duplicate_chunks_and_checksum_tamper(tmp_path):
    plan = _plan_2d()
    inv = default_lab_e5270b_inventory(verified_via_discovery=True)
    compiled = PlanCompiler.compile(plan, inv)
    store = RunStore.create_run(tmp_path, compiled, inv, plan)

    raw_ok = (
        "000DI+0.000000E+00,000EV+0.000000E+00,  WDv+0.000000E+00,"
        "000DI+1.000000E-04,000EV+0.000000E+00,  WDv+1.000000E-01,"
        "000DI+2.000000E-04,000EV+0.000000E+00,  WDv+2.000000E-01,"
        "000DI+3.000000E-04,000EV+0.000000E+00,  WDv+3.000000E-01,"
        "000DI+4.000000E-04,000EV+0.000000E+00,  EDv+4.000000E-01"
    )
    parsed = parse_sweep_response(raw_ok, compiled.execution_config.expected_schema)
    assert parsed.is_complete is True

    df = pd.DataFrame(
        {
            "chunk_id": [0] * 5,
            "point_index": [0, 1, 2, 3, 4],
            "set_Force_V": [0.0, 0.1, 0.2, 0.3, 0.4],
            "set_Sense_V": [0.0] * 5,
            "meas_Force_I_A": [0.0, 1e-4, 2e-4, 3e-4, 4e-4],
            "status_Force_I": ["000"] * 5,
            "valid_Force_I": [True] * 5,
            "comp_Force_I": [False] * 5,
            "meas_Sense_V_V": [0.0] * 5,
            "status_Sense_V": ["000"] * 5,
            "valid_Sense_V": [True] * 5,
            "comp_Sense_V": [False] * 5,
        }
    )
    chunk0 = SweepChunk(
        chunk_id=0,
        outer_coords={"Sense": 0.0},
        constant_biases={},
        parsed=parsed,
        dataframe=df,
        started_utc="2026-12-08T00:00:00Z",
        completed_utc="2026-12-08T00:00:01Z",
        monotonic_s=1.0,
    )
    store.commit_chunk(chunk0)

    # Duplicate chunk_id rejected.
    with pytest.raises(StorageError, match="Duplicate chunk_id"):
        store.commit_chunk(chunk0)

    # Even if caller passes COMPLETED, incomplete run (1/2 chunks) MUST NOT finalize as COMPLETED!
    final_state = store.finalize(
        "COMPLETED",
        shutdown_report=ShutdownReport(confirmed_safe=True, reason="test"),
    )
    assert final_state == "ABORTED"

    # Simulate torn trailing line in chunks.jsonl + raw tamper -> recover detects both!
    with open(store.chunks_path, "a", encoding="utf-8") as jf:
        jf.write('{"chunk_id": 1, "truncated')
    (store.raw_dir / "chunk_000000.txt").write_text("CORRUPTED", encoding="utf-8")

    rec = RunStore.recover(store.run_dir)
    assert rec.is_clean is False
    assert len(rec.dataframe) == 5  # Chunk 0 rows still recoverable!
    assert any("Torn/corrupt JSONL line" in e for e in rec.integrity_errors)
    assert any("SHA-256 mismatch" in e for e in rec.integrity_errors)
    assert any("Incomplete run: 1/2" in e for e in rec.integrity_errors)


def test_storage_failure_during_sweep_preserves_cleanup_and_prior_chunks(tmp_path, monkeypatch):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend = E5270BBackend(
        "MOCK::DISKFULL",
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    orig_commit = RunStore.commit_chunk
    calls = {"n": 0}

    def _fail_second_chunk(self, chunk):
        calls["n"] += 1
        if calls["n"] == 2:
            raise StorageError("Simulated disk full on chunk 1")
        return orig_commit(self, chunk)

    monkeypatch.setattr(RunStore, "commit_chunk", _fail_second_chunk)

    with pytest.raises(StorageError, match="Simulated disk full"):
        SweepEngine(backend).run(_plan_2d(), tmp_path)

    # Hardware outputs were STILL safely shut down!
    assert emu.enabled_channels == set()
    run_dir = next(p for p in tmp_path.iterdir() if p.is_dir())
    rec = RunStore.recover(run_dir)
    assert len(rec.committed_chunks) == 1
    assert len(rec.dataframe) == 5
    assert rec.status["state"] == "FAILED"


def test_run_store_recovers_committed_rows_after_torn_csv_and_missing_csv(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend("MOCK::TORN_CSV", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path)

    csv_path = res.run_dir / "data.csv"
    orig_csv = csv_path.read_text(encoding="utf-8")

    # 1. Append a malformed trailing CSV row (simulating crash mid-append after 10 valid rows).
    csv_path.write_text(
        orig_csv + '999,corrupt_row,"unterminated_quote,broken,fields\n',
        encoding="utf-8",
    )
    rec_torn = RunStore.recover(res.run_dir)
    assert rec_torn.is_clean is False
    assert len(rec_torn.dataframe) == 10
    assert any("recovering committed prefix" in e for e in rec_torn.integrity_errors)

    # 2. If data.csv is deleted, recover() rebuilds committed rows from verified raw!
    csv_path.unlink()
    rec_rebuilt = RunStore.recover(res.run_dir)
    assert rec_rebuilt.is_clean is False
    assert len(rec_rebuilt.dataframe) == 10
    assert any("verified raw chunk" in e for e in rec_rebuilt.integrity_errors)
