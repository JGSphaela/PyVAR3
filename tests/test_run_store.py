"""Tests for durable RunStore, crash/torn recovery, and derivative export (Issue #7)."""


import csv
import importlib.metadata
import io
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import pyvar3
from pyvar3.engine.sweep_engine import SweepEngine
from pyvar3.exceptions import MeasurementAbortedError, PlanValidationError, StorageError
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
            "timestamp_utc": ["2026-12-08T00:00:01Z"] * 5,
            "monotonic_s": [1.0] * 5,
            "is_chunk_complete": [True] * 5,
            "is_point_valid": [True] * 5,
            "set_Force_V": [0.0, 0.1, 0.2, 0.3, 0.4],
            "reported_Force_V": [0.0, 0.1, 0.2, 0.3, 0.4],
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

    # 1. Append a malformed trailing CSV row (preserving \n line endings across OSes).
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        f.write(orig_csv + '999,corrupt_row,"unterminated_quote,broken,fields\n')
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


def test_run_store_detects_value_tamper_via_csv_sha256_and_rebuilds_from_raw(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend("MOCK::CSV_TAMPER", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path)

    clean_rec = RunStore.recover(res.run_dir)
    assert clean_rec.is_clean is True

    # Mutate one measurement value without changing row count (exact \n line endings preserved).
    csv_path = res.run_dir / "data.csv"
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    col_idx = header.index("meas_Force_I_A")
    tampered_row = lines[2].split(",")
    tampered_row[col_idx] = "0.123"
    lines[2] = ",".join(tampered_row)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines) + "\n")

    rec = RunStore.recover(res.run_dir)
    assert rec.is_clean is False
    assert any("CSV SHA-256 mismatch" in e for e in rec.integrity_errors)
    assert any("verified raw chunk" in e for e in rec.integrity_errors)
    assert 0.123 not in rec.dataframe["meas_Force_I_A"].values
    assert rec.dataframe["meas_Force_I_A"].tolist() == clean_rec.dataframe[
        "meas_Force_I_A"
    ].tolist()


def test_run_store_raw_rebuild_preserves_journal_incomplete_flag_on_error_227(tmp_path):
    from pyvar3.experiment.plan import ConstantBias

    plan = ExperimentPlan(
        name="err227_complete_payload",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=11, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21, auto_abort_on_compliance=True),
    )
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    transport = MockVisaTransport(emu)
    orig_query = transport.query
    state = {"inject_next_err": False}

    def _inject_227_after_xe(cmd: str) -> str:
        if cmd.strip().upper().startswith("ERR?") and state["inject_next_err"]:
            state["inject_next_err"] = False
            return "227,0,0,0\r\n"
        resp = orig_query(cmd)
        if cmd.strip().upper() == "WM 2,1":
            # Arm error 227 for the post-XE ERR? check right after WM/WV configuration finishes.
            pass
        return resp

    orig_write = transport.write

    def _arm_on_xe(cmd: str) -> None:
        orig_write(cmd)
        if cmd.strip().upper() == "XE":
            state["inject_next_err"] = True

    transport.write = _arm_on_xe  # type: ignore[method-assign]
    transport.query = _inject_227_after_xe  # type: ignore[method-assign]

    backend = E5270BBackend("MOCK::ERR227_FULL", transport_factory=lambda _r, _t: transport)
    with pytest.raises(MeasurementAbortedError) as exc_info:
        SweepEngine(backend).run(plan, tmp_path)

    run_dir = exc_info.value.run_dir
    assert run_dir is not None

    rec_csv = RunStore.recover(run_dir)
    assert len(rec_csv.dataframe) == 11
    assert not bool(rec_csv.dataframe["is_chunk_complete"].any())

    # Remove derived CSV so recovery must rebuild exclusively from raw payload + chunks.jsonl!
    (run_dir / "data.csv").unlink()
    rec_rebuilt = RunStore.recover(run_dir)
    assert len(rec_rebuilt.dataframe) == 11
    assert not bool(rec_rebuilt.dataframe["is_chunk_complete"].any())
    assert not any("contradicting journal" in e for e in rec_rebuilt.integrity_errors)


def test_manifest_does_not_attribute_cwd_git_commit_to_installed_pyvar3(tmp_path, monkeypatch):
    lab_repo = tmp_path / "lab_analysis_repo"
    lab_repo.mkdir()
    git_env_args = [
        "git",
        "-C",
        str(lab_repo),
        "-c",
        "user.name=Lab User",
        "-c",
        "user.email=lab@example.com",
    ]
    subprocess.run([*git_env_args, "init"], check=True, capture_output=True, text=True)
    subprocess.run(
        [*git_env_args, "commit", "--allow-empty", "-m", "unrelated lab repo"],
        check=True,
        capture_output=True,
        text=True,
    )
    lab_sha = subprocess.check_output(
        ["git", "-C", str(lab_repo), "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()

    site_root = lab_repo / ".venv" / "lib" / "python3.12" / "site-packages"
    fake_pkg_init = site_root / "pyvar3" / "__init__.py"
    fake_pkg_init.parent.mkdir(parents=True)
    fake_pkg_init.write_text("", encoding="utf-8")

    class _FakeDist:
        def __init__(self, direct_url_text: str | None, root: Path = site_root) -> None:
            self._direct_url_text = direct_url_text
            self._root = root

        def read_text(self, filename: str) -> str | None:
            if filename == "direct_url.json":
                return self._direct_url_text
            return None

        def locate_file(self, filename: str) -> Path:
            return self._root / filename

    monkeypatch.setattr(pyvar3, "__file__", str(fake_pkg_init))
    monkeypatch.delattr(pyvar3, "__git_commit__", raising=False)
    monkeypatch.chdir(lab_repo)

    inv = default_lab_e5270b_inventory()
    plan = _plan_2d()
    compiled = PlanCompiler.compile(plan, inv)

    # 1. Wheel with no direct_url VCS metadata -> git_commit='unknown', CWD recorded separately.
    monkeypatch.setattr(importlib.metadata, "distribution", lambda _name: _FakeDist(None))
    store1 = RunStore.create_run(tmp_path / "runs_no_vcs", compiled, inv, plan)
    m1 = json.loads(store1.manifest_path.read_text(encoding="utf-8"))
    assert m1["git_commit"] == "unknown"
    assert m1["git_commit"] != lab_sha
    assert m1["working_dir_git_commit"] == lab_sha

    # 2. Wheel with direct_url VCS metadata owning pyvar3.__file__ -> uses wheel commit_id.
    vcs_json = json.dumps({"vcs_info": {"vcs": "git", "commit_id": "deadbeef1234"}})
    monkeypatch.setattr(importlib.metadata, "distribution", lambda _name: _FakeDist(vcs_json))
    store2 = RunStore.create_run(tmp_path / "runs_with_vcs", compiled, inv, plan)
    m2 = json.loads(store2.manifest_path.read_text(encoding="utf-8"))
    assert m2["git_commit"] == "deadbeef1234"
    assert m2["working_dir_git_commit"] == lab_sha

    # 3. Mixed install (4844068521): installed dist does NOT own PYTHONPATH checkout -> ignore dist.
    alt_repo = tmp_path / "alt_checkout"
    alt_init = alt_repo / "src" / "pyvar3" / "__init__.py"
    alt_init.parent.mkdir(parents=True)
    alt_init.write_text("", encoding="utf-8")
    alt_git_args = [
        "git",
        "-C",
        str(alt_repo),
        "-c",
        "user.name=Alt Dev",
        "-c",
        "user.email=alt@example.com",
    ]
    subprocess.run([*alt_git_args, "init"], check=True, capture_output=True, text=True)
    subprocess.run([*alt_git_args, "add", "."], check=True, capture_output=True, text=True)
    subprocess.run(
        [*alt_git_args, "commit", "-m", "alternate checkout"],
        check=True,
        capture_output=True,
        text=True,
    )
    alt_sha = subprocess.check_output(
        ["git", "-C", str(alt_repo), "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()

    monkeypatch.setattr(pyvar3, "__file__", str(alt_init))
    store3 = RunStore.create_run(tmp_path / "runs_mixed_git", compiled, inv, plan)
    m3 = json.loads(store3.manifest_path.read_text(encoding="utf-8"))
    assert m3["git_commit"] == alt_sha
    assert m3["git_commit"] != "deadbeef1234"
    assert m3["working_dir_git_commit"] == lab_sha

    # 4. Mixed install where active pyvar3 is an unpacked non-git copy -> 'unknown' (not dist).
    unpacked_init = tmp_path / "unpacked_copy" / "pyvar3" / "__init__.py"
    unpacked_init.parent.mkdir(parents=True)
    unpacked_init.write_text("", encoding="utf-8")
    monkeypatch.setattr(pyvar3, "__file__", str(unpacked_init))
    store4 = RunStore.create_run(tmp_path / "runs_mixed_nongit", compiled, inv, plan)
    m4 = json.loads(store4.manifest_path.read_text(encoding="utf-8"))
    assert m4["git_commit"] == "unknown"


def test_run_store_recovers_valid_prefix_when_chunks_jsonl_has_torn_utf8(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend = E5270BBackend(
        "MOCK::TORN_UTF8", transport_factory=lambda _r, _t: MockVisaTransport(emu)
    )
    res = SweepEngine(backend).run(_plan_2d(), tmp_path)
    chunks_file = res.run_dir / "chunks.jsonl"
    chunks_file.write_bytes(chunks_file.read_bytes() + b"\xff\xfe\x80{\"chunk_id\": 99\n")

    rec = RunStore.recover(res.run_dir)
    assert len(rec.committed_chunks) == 2
    assert len(rec.dataframe) == 10
    assert any("Torn/corrupt UTF-8 JSONL line" in err for err in rec.integrity_errors)


def test_derivative_csv_rejects_self_overwrite_and_includes_channel_provenance(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend = E5270BBackend(
        "MOCK::EXPORT_GUARD", transport_factory=lambda _r, _t: MockVisaTransport(emu)
    )
    res = SweepEngine(backend).run(_plan_2d(), tmp_path)
    manifest_before = (res.run_dir / "manifest.json").read_bytes()
    csv_before = (res.run_dir / "data.csv").read_bytes()

    for bad_dest in (
        res.run_dir,
        res.run_dir / "data.csv",
        res.run_dir / "manifest.json",
        res.run_dir / "export.csv",
        res.run_dir / "raw" / "nested.csv",
    ):
        with pytest.raises(StorageError, match="inside source RunStore"):
            export_derivative_csv(res.run_dir, bad_dest)

    assert (res.run_dir / "manifest.json").read_bytes() == manifest_before
    assert (res.run_dir / "data.csv").read_bytes() == csv_before

    ext_csv = export_derivative_csv(res.run_dir, tmp_path / "derived.csv")
    header_lines = [
        line for line in ext_csv.read_text(encoding="utf-8").splitlines() if line.startswith("# ")
    ]
    eff_line = next(line for line in header_lines if line.startswith("# effective_plan: "))
    eff = json.loads(eff_line.removeprefix("# effective_plan: "))
    force_ch = next(c for c in eff["channels"] if c["role"] == "Force")
    assert force_ch["programmed_current_range"]["mode"] == "AUTO"
    assert force_ch["actual_current_range"] == "unknown"
    assert force_ch["source_compliance_a"] == pytest.approx(0.01)


def test_run_store_raw_rebuild_decoupled_from_plan_compiler_and_preserves_status_dtypes(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend(
            "MOCK::DECOUPLED_REBUILD",
            transport_factory=lambda _r, _t: MockVisaTransport(emu),
        )
    ).run(_plan_2d(), tmp_path / "decoupled")

    rec_csv = RunStore.recover(res.run_dir)
    assert rec_csv.is_clean is True
    assert rec_csv.dataframe["status_Force_I"].iloc[0] == "000"
    assert isinstance(rec_csv.dataframe["status_Force_I"].iloc[0], str)
    assert rec_csv.dataframe["status_Sense_V"].iloc[0] == "000"

    # Mutate archived manifest beyond current compiler limits & drop inventory; delete data.csv.
    manifest_path = res.run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["requested_plan"]["acquisition"]["step_delay_s"] = 5.0
    manifest["requested_plan"]["future_archived_field"] = "v1"
    manifest.pop("inventory", None)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (res.run_dir / "data.csv").unlink()

    rec_rebuilt = RunStore.recover(res.run_dir)
    assert len(rec_rebuilt.dataframe) == 10
    assert rec_rebuilt.dataframe["status_Force_I"].iloc[0] == "000"
    assert isinstance(rec_rebuilt.dataframe["status_Force_I"].iloc[0], str)
    assert not any("failed recompiling" in e for e in rec_rebuilt.integrity_errors)

    exported = export_derivative_csv(res.run_dir, tmp_path / "rebuilt_export.csv")
    assert ",000," in exported.read_text(encoding="utf-8")


def test_run_store_rejects_malformed_journal_field_types_preserving_valid_prefix(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend(
            "MOCK::BAD_JOURNAL_TYPES",
            transport_factory=lambda _r, _t: MockVisaTransport(emu),
        )
    ).run(_plan_2d(), tmp_path / "bad_journal")

    chunks_path = res.run_dir / "chunks.jsonl"
    bad_lines = [
        json.dumps({"chunk_id": True, "raw_file": "raw/chunk_000000.txt", "row_count": 5}),
        json.dumps({"chunk_id": 2, "raw_file": 123, "row_count": 5}),
        json.dumps({"chunk_id": 3, "raw_file": "../outside.txt", "row_count": 5}),
        json.dumps({"chunk_id": 4, "raw_file": "raw/chunk_000000.txt", "row_count": "five"}),
        json.dumps({"chunk_id": 5, "raw_file": "raw/chunk_000000.txt", "row_count": -1}),
        json.dumps(
            {
                "chunk_id": 6,
                "raw_file": "raw/chunk_000000.txt",
                "row_count": 5,
                "is_complete": "yes",
            }
        ),
    ]
    with open(chunks_path, "a", encoding="utf-8") as jf:
        for line in bad_lines:
            jf.write(line + "\n")

    rec = RunStore.recover(res.run_dir)
    assert rec.is_clean is False
    assert len(rec.committed_chunks) == 2
    assert len(rec.dataframe) == 10
    assert rec.dataframe["status_Force_I"].iloc[0] == "000"
    assert len(rec.integrity_errors) >= len(bad_lines)


def test_run_store_recovers_valid_copy_per_chunk_under_mixed_csv_and_raw_corruption(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )

    # (1) Chunk 0 CSV intact / raw corrupted + chunk 1 raw intact / CSV corrupted -> all 10 rows.
    res1 = SweepEngine(
        E5270BBackend(
            "MOCK::MIXED_RECOVER_1",
            transport_factory=lambda _r, _t: MockVisaTransport(emu),
        )
    ).run(_plan_2d(), tmp_path / "orient1")
    clean1 = RunStore.recover(res1.run_dir)
    assert clean1.is_clean is True

    (res1.run_dir / "raw" / "chunk_000000.txt").write_bytes(b"CORRUPT_RAW_CHUNK_0\r\n")
    csv1_lines = (res1.run_dir / "data.csv").read_bytes().splitlines(keepends=True)
    # Chunk 0 uses header + 5 rows (lines 0..5); line 6 belongs to chunk 1.
    csv1_lines[6] = csv1_lines[6].replace(b",000,", b",999,", 1)
    (res1.run_dir / "data.csv").write_bytes(b"".join(csv1_lines))

    rec1 = RunStore.recover(res1.run_dir)
    assert rec1.is_clean is False
    assert len(rec1.dataframe) == 10
    assert rec1.dataframe["chunk_id"].tolist() == [0] * 5 + [1] * 5
    assert rec1.dataframe["status_Force_I"].tolist() == ["000"] * 10
    assert all(isinstance(v, str) for v in rec1.dataframe["status_Force_I"])
    assert rec1.dataframe["meas_Force_I_A"].tolist() == clean1.dataframe["meas_Force_I_A"].tolist()
    assert any("Raw SHA-256 mismatch for chunk 0" in e for e in rec1.integrity_errors)
    assert any("CSV SHA-256 mismatch for chunk 1" in e for e in rec1.integrity_errors)
    assert any(
        "1 verified CSV chunk(s), 1 verified raw chunk file(s)" in e
        for e in rec1.integrity_errors
    )

    # (2) Chunk 0 CSV (with header) corrupted / raw intact + chunk 1 raw corrupted / CSV intact.
    res2 = SweepEngine(
        E5270BBackend(
            "MOCK::MIXED_RECOVER_2",
            transport_factory=lambda _r, _t: MockVisaTransport(emu),
        )
    ).run(_plan_2d(), tmp_path / "orient2")
    clean2 = RunStore.recover(res2.run_dir)
    assert clean2.is_clean is True

    (res2.run_dir / "raw" / "chunk_000001.txt").write_bytes(b"CORRUPT_RAW_CHUNK_1\r\n")
    csv2_lines = (res2.run_dir / "data.csv").read_bytes().splitlines(keepends=True)
    csv2_lines[0] = csv2_lines[0].replace(b"meas_Force_I_A", b"CORRUPTED_HEADER", 1)
    csv2_lines[1] = csv2_lines[1].replace(b",000,", b",888,", 1)
    (res2.run_dir / "data.csv").write_bytes(b"".join(csv2_lines))

    rec2 = RunStore.recover(res2.run_dir)
    assert rec2.is_clean is False
    assert len(rec2.dataframe) == 10
    assert "meas_Force_I_A" in rec2.dataframe.columns
    assert "CORRUPTED_HEADER" not in rec2.dataframe.columns
    assert rec2.dataframe["chunk_id"].tolist() == [0] * 5 + [1] * 5
    assert rec2.dataframe["status_Force_I"].tolist() == ["000"] * 10
    assert all(isinstance(v, str) for v in rec2.dataframe["status_Force_I"])
    assert rec2.dataframe["meas_Force_I_A"].tolist() == clean2.dataframe["meas_Force_I_A"].tolist()
    assert any("CSV SHA-256 mismatch for chunk 0" in e for e in rec2.integrity_errors)
    assert any("Raw SHA-256 mismatch for chunk 1" in e for e in rec2.integrity_errors)
    assert any(
        "1 verified CSV chunk(s), 1 verified raw chunk file(s)" in e
        for e in rec2.integrity_errors
    )


def test_run_store_recovery_matrix_shifted_missing_sha_untrusted_header_ids_and_multiline(
    tmp_path,
):
    import csv
    import hashlib
    import io

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )

    # (1) Missing/deleted row in chunk 0 CSV + corrupt raw chunk 1 -> relocates hash-verified
    #     chunk 1 CSV slice and recovers all 10 rows (5 verified raw + 5 verified CSV).
    res1 = SweepEngine(
        E5270BBackend("MOCK::SHIFTED_CSV", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "case1_shifted")
    clean1 = RunStore.recover(res1.run_dir)
    csv1_lines = (res1.run_dir / "data.csv").read_bytes().splitlines(keepends=True)
    del csv1_lines[1]  # delete first row of chunk 0 so chunk 1 shifts earlier
    (res1.run_dir / "data.csv").write_bytes(b"".join(csv1_lines))
    (res1.run_dir / "raw" / "chunk_000001.txt").write_bytes(b"CORRUPT_RAW_1\r\n")

    rec1 = RunStore.recover(res1.run_dir)
    assert rec1.is_clean is False
    assert len(rec1.dataframe) == 10
    assert rec1.dataframe["chunk_id"].tolist() == [0] * 5 + [1] * 5
    assert rec1.dataframe["status_Force_I"].tolist() == ["000"] * 10
    assert rec1.dataframe["meas_Force_I_A"].tolist() == clean1.dataframe["meas_Force_I_A"].tolist()
    assert any(
        "1 verified CSV chunk(s), 1 verified raw chunk file(s)" in e
        for e in rec1.integrity_errors
    )

    # (2) Missing csv_sha256 + altered CSV '999' + damaged raw 1 -> only chunk 0 verified raw;
    #     unchecksummed '999' row MUST NOT enter dataframe or be labeled verified.
    res2 = SweepEngine(
        E5270BBackend("MOCK::MISSING_SHA", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "case2_missing_sha")
    (res2.run_dir / "raw" / "chunk_000001.txt").write_bytes(b"CORRUPT_RAW_1\r\n")
    csv2_lines = (res2.run_dir / "data.csv").read_bytes().splitlines(keepends=True)
    csv2_lines[1] = csv2_lines[1].replace(b",000,", b",777,", 1)  # corrupt chunk 0 CSV too
    csv2_lines[6] = csv2_lines[6].replace(b",000,", b",999,", 1)  # tamper unchecksummed chunk 1
    (res2.run_dir / "data.csv").write_bytes(b"".join(csv2_lines))
    jsonl2 = [
        json.loads(line)
        for line in (res2.run_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    jsonl2[1].pop("csv_sha256", None)
    (res2.run_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in jsonl2) + "\n", encoding="utf-8"
    )

    rec2 = RunStore.recover(res2.run_dir)
    assert rec2.is_clean is False
    assert len(rec2.dataframe) == 5
    assert rec2.dataframe["chunk_id"].tolist() == [0] * 5
    assert "999" not in rec2.dataframe["status_Force_I"].tolist()
    assert any("Missing csv_sha256 for chunk 1" in e for e in rec2.integrity_errors)
    assert any("1 verified raw chunk file(s)" in e for e in rec2.integrity_errors)
    assert not any("verified CSV chunk" in e for e in rec2.integrity_errors)

    # (3) Mutated header + missing requested_plan + damaged raw 1 -> refuses unverified labels.
    res3 = SweepEngine(
        E5270BBackend("MOCK::BAD_HDR", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "case3_bad_header")
    (res3.run_dir / "raw" / "chunk_000001.txt").write_bytes(b"CORRUPT_RAW_1\r\n")
    csv3_lines = (res3.run_dir / "data.csv").read_bytes().splitlines(keepends=True)
    csv3_lines[0] = csv3_lines[0].replace(b"meas_Force_I_A", b"meas_OTHER_I_A", 1)
    (res3.run_dir / "data.csv").write_bytes(b"".join(csv3_lines))
    m3 = json.loads((res3.run_dir / "manifest.json").read_text(encoding="utf-8"))
    m3.pop("requested_plan", None)
    (res3.run_dir / "manifest.json").write_text(json.dumps(m3, indent=2), encoding="utf-8")

    rec3 = RunStore.recover(res3.run_dir)
    assert rec3.is_clean is False
    assert len(rec3.dataframe) == 0
    assert "meas_OTHER_I_A" not in rec3.dataframe.columns
    assert any("column schema cannot be verified" in e for e in rec3.integrity_errors)
    assert not any("verified CSV chunk" in e for e in rec3.integrity_errors)

    # (4) Journal chunk_id mutated [0, 9] vs CSV [0, 1] -> flags domain/ID mismatch, keeps chunk 0.
    res4 = SweepEngine(
        E5270BBackend("MOCK::BAD_CID", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "case4_bad_cid")
    jsonl4 = [
        json.loads(line)
        for line in (res4.run_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    jsonl4[1]["chunk_id"] = 9
    (res4.run_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in jsonl4) + "\n", encoding="utf-8"
    )
    rec4 = RunStore.recover(res4.run_dir)
    assert rec4.is_clean is False
    assert len(rec4.dataframe) == 5
    assert rec4.dataframe["chunk_id"].tolist() == [0] * 5
    assert any("out of expected range" in e for e in rec4.integrity_errors)
    assert any("Missing committed chunk_id(s) [1]" in e for e in rec4.integrity_errors)

    # Also verify CSV chunk_id vs journal chunk_id mismatch even with recomputed csv_sha256.
    res4b = SweepEngine(
        E5270BBackend("MOCK::BAD_CSV_CID", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "case4b_bad_csv_cid")
    clean4b = RunStore.recover(res4b.run_dir)
    csv4b = (res4b.run_dir / "data.csv").read_bytes().splitlines(keepends=True)
    csv4b[6] = b"2," + csv4b[6].split(b",", 1)[1]
    (res4b.run_dir / "data.csv").write_bytes(b"".join(csv4b))
    j4b = [
        json.loads(line)
        for line in (res4b.run_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    j4b[1]["csv_sha256"] = hashlib.sha256(b"".join(csv4b[6:11])).hexdigest()
    (res4b.run_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in j4b) + "\n", encoding="utf-8"
    )
    rec4b = RunStore.recover(res4b.run_dir)
    assert rec4b.is_clean is False
    assert any("CSV chunk_id mismatch for journal chunk 1" in e for e in rec4b.integrity_errors)
    assert len(rec4b.dataframe) == 10
    assert rec4b.dataframe["meas_Force_I_A"].tolist() == clean4b.dataframe[
        "meas_Force_I_A"
    ].tolist()

    # (5) Multiline terminal role rejected upfront, while RFC-4180 multiline CSV headers frame ok.
    bad_dict = _plan_2d().to_dict()
    bad_dict["terminals"][0]["role"] = "Gate\n1"
    with pytest.raises(PlanValidationError, match="newlines or control characters"):
        ExperimentPlan.from_dict(bad_dict)

    bad_plan = ExperimentPlan(
        name="bad_multiline_role",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Gate\n1", slot=4, measure_current=True),
            TerminalMapping(role="Sense", slot=5, measure_current=False, measure_voltage=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Gate\n1", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
        ),
        outer_axes=(
            OuterVoltageAxis(role="Sense", values_v=(0.0, 0.1), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Gate\n1": 1.0, "Sense": 1.0},
            max_abs_current_by_role={"Gate\n1": 0.02, "Sense": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    with pytest.raises(PlanValidationError, match="newlines or control characters"):
        PlanCompiler.compile(bad_plan, default_lab_e5270b_inventory())

    # Simulate an archived CSV with a RFC-4180 quoted multiline header and verify exact framing.
    res5 = SweepEngine(
        E5270BBackend("MOCK::RFC4180_HDR", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "case5_rfc4180")
    raw5 = (res5.run_dir / "data.csv").read_bytes()
    lines5 = raw5.splitlines(keepends=True)
    hdr_fields5 = next(csv.reader([lines5[0].decode("utf-8")]))
    hdr_fields5[5] = "set_For\nce_V"
    buf5 = io.StringIO()
    csv.writer(buf5, lineterminator="\n").writerow(hdr_fields5)
    new_hdr5 = buf5.getvalue().encode("utf-8")
    (res5.run_dir / "data.csv").write_bytes(b"".join([new_hdr5, *lines5[1:]]))
    jsonl5 = [
        json.loads(line)
        for line in (res5.run_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    jsonl5[0]["csv_sha256"] = hashlib.sha256(b"".join([new_hdr5, *lines5[1:6]])).hexdigest()
    (res5.run_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in jsonl5) + "\n", encoding="utf-8"
    )
    rec5 = RunStore.recover(res5.run_dir)
    assert rec5.is_clean is False
    assert rec5.status_valid is False
    assert len(rec5.dataframe) == 10
    assert "set_For\nce_V" in rec5.dataframe.columns
    assert any("header columns disagree" in e for e in rec5.integrity_errors)


def test_run_store_recovers_stray_quote_unmatched_quote_missing_first_journal_and_oversized_hdr(
    tmp_path,
):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )

    # Case A (Windows inline): mid-field stray quote (`0",`) in CSV with both raw chunks intact
    # must NOT raise csv.Error during relocation and MUST recover all 10 rows.
    res_a = SweepEngine(
        E5270BBackend(
            "MOCK::STRAY_MIDQUOTE",
            transport_factory=lambda _r, _t: MockVisaTransport(emu),
        )
    ).run(_plan_2d(), tmp_path / "case_a_stray_midquote")
    clean_a = RunStore.recover(res_a.run_dir)
    csv_a = (res_a.run_dir / "data.csv").read_bytes().splitlines(keepends=True)
    assert csv_a[1].startswith(b"0,")
    csv_a[1] = b'0",' + csv_a[1][2:]
    (res_a.run_dir / "data.csv").write_bytes(b"".join(csv_a))

    rec_a = RunStore.recover(res_a.run_dir)
    assert rec_a.is_clean is False
    assert len(rec_a.dataframe) == 10
    assert rec_a.dataframe["chunk_id"].tolist() == [0] * 5 + [1] * 5
    assert rec_a.dataframe["meas_Force_I_A"].tolist() == (
        clean_a.dataframe["meas_Force_I_A"].tolist()
    )
    assert any("CSV SHA-256 mismatch for chunk 0" in e for e in rec_a.integrity_errors)

    # Case B: field-boundary unmatched quote in chunk 0 CSV + damaged raw chunk 1 MUST still
    # recover all 10 rows (5 from raw chunk 0 + 5 from hash-verified physical-resynced CSV 1).
    res_b = SweepEngine(
        E5270BBackend(
            "MOCK::UNMATCHED_QUOTE",
            transport_factory=lambda _r, _t: MockVisaTransport(emu),
        )
    ).run(_plan_2d(), tmp_path / "case_b_unmatched_quote")
    clean_b = RunStore.recover(res_b.run_dir)
    csv_b = (res_b.run_dir / "data.csv").read_bytes().splitlines(keepends=True)
    csv_b[1] = b'0,"corrupt_' + csv_b[1][2:]
    (res_b.run_dir / "data.csv").write_bytes(b"".join(csv_b))
    (res_b.run_dir / "raw" / "chunk_000001.txt").write_bytes(b"CORRUPT_RAW_1\r\n")

    rec_b = RunStore.recover(res_b.run_dir)
    assert rec_b.is_clean is False
    assert len(rec_b.dataframe) == 10
    assert rec_b.dataframe["chunk_id"].tolist() == [0] * 5 + [1] * 5
    assert rec_b.dataframe["status_Force_I"].tolist() == ["000"] * 10
    assert rec_b.dataframe["meas_Force_I_A"].tolist() == (
        clean_b.dataframe["meas_Force_I_A"].tolist()
    )
    assert any(
        "1 verified CSV chunk(s), 1 verified raw chunk file(s)" in e
        for e in rec_b.integrity_errors
    )

    # Case B2: unmatched quote inside the CSV header itself + damaged raw chunk 1 -> 10/10 rows.
    csv_b2 = (res_b.run_dir / "data.csv").read_bytes().splitlines(keepends=True)
    csv_b2[0] = b'chunk_id,"unterminated_hdr_' + csv_b2[0].split(b",", 1)[1]
    clean_b_row0 = (res_a.run_dir / "data.csv").read_bytes().splitlines(keepends=True)[1]
    assert clean_b_row0.startswith(b"0")
    (res_b.run_dir / "data.csv").write_bytes(b"".join([csv_b2[0], clean_b_row0, *csv_b[2:]]))
    rec_b2 = RunStore.recover(res_b.run_dir)
    assert rec_b2.is_clean is False
    assert len(rec_b2.dataframe) == 10
    assert rec_b2.dataframe["meas_Force_I_A"].tolist() == clean_b.dataframe[
        "meas_Force_I_A"
    ].tolist()

    # Case C: missing first journal entry (chunk 0) + damaged raw chunk 1 + intact data.csv ->
    # recovers chunk 1's 5 hash-verified CSV rows via manifest schema, and refuses if no manifest.
    res_c = SweepEngine(
        E5270BBackend("MOCK::MISSING_JNL0", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "case_c_missing_jnl0")
    clean_c = RunStore.recover(res_c.run_dir)
    j_lines_c = (res_c.run_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(j_lines_c) == 2
    (res_c.run_dir / "chunks.jsonl").write_text(j_lines_c[1] + "\n", encoding="utf-8")
    (res_c.run_dir / "raw" / "chunk_000001.txt").unlink()

    rec_c = RunStore.recover(res_c.run_dir)
    assert rec_c.is_clean is False
    assert len(rec_c.dataframe) == 5
    assert rec_c.dataframe["chunk_id"].tolist() == [1] * 5
    assert rec_c.dataframe["meas_Force_I_A"].tolist() == clean_c.dataframe[
        clean_c.dataframe["chunk_id"] == 1
    ]["meas_Force_I_A"].tolist()
    assert any("1 verified CSV chunk(s)" in e for e in rec_c.integrity_errors)

    # Without manifest.json, unauthenticated header + missing chunk 0 refuses CSV chunk 1.
    m_c = json.loads((res_c.run_dir / "manifest.json").read_text(encoding="utf-8"))
    m_c.pop("requested_plan", None)
    (res_c.run_dir / "manifest.json").write_text(json.dumps(m_c, indent=2), encoding="utf-8")
    rec_c_nom = RunStore.recover(res_c.run_dir)
    assert len(rec_c_nom.dataframe) == 0
    assert any("column schema cannot be verified" in e for e in rec_c_nom.integrity_errors)

    # Case D: oversized (>128 KiB) corrupt CSV header does NOT raise and recovers raw chunks.
    res_d = SweepEngine(
        E5270BBackend(
            "MOCK::OVERSIZED_HDR",
            transport_factory=lambda _r, _t: MockVisaTransport(emu),
        )
    ).run(_plan_2d(), tmp_path / "case_d_oversized_hdr")
    clean_d = RunStore.recover(res_d.run_dir)
    csv_d = (res_d.run_dir / "data.csv").read_bytes().splitlines(keepends=True)
    csv_d[0] = (b"X" * 200_000) + b"," + csv_d[0]
    (res_d.run_dir / "data.csv").write_bytes(b"".join(csv_d))

    rec_d = RunStore.recover(res_d.run_dir)
    assert rec_d.is_clean is False
    assert len(rec_d.dataframe) == 10
    assert rec_d.dataframe["meas_Force_I_A"].tolist() == (
        clean_d.dataframe["meas_Force_I_A"].tolist()
    )
    assert any("Failed parsing data.csv header:" in e for e in rec_d.integrity_errors)


def test_run_store_recovers_chunk0_via_canonical_manifest_header_and_quarantines_raw_io_error(
    tmp_path, monkeypatch
):
    import errno

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )

    # 1. Corrupt CSV header + unavailable raw chunk 0 -> recovers all 10/10 rows via canonical
    #    manifest header matching chunk 0's exact csv_sha256; also handles deleted header line.
    res1 = SweepEngine(
        E5270BBackend("MOCK::CANON_HDR", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "canon_hdr")
    clean1 = RunStore.recover(res1.run_dir)
    (res1.run_dir / "raw" / "chunk_000000.txt").unlink()
    csv_lines = (res1.run_dir / "data.csv").read_bytes().splitlines(keepends=True)

    mutated_csv = [csv_lines[0].replace(b"meas_Force_I_A", b"meas_CORRUPT_A", 1), *csv_lines[1:]]
    (res1.run_dir / "data.csv").write_bytes(b"".join(mutated_csv))
    rec1 = RunStore.recover(res1.run_dir)
    assert rec1.is_clean is False
    assert len(rec1.dataframe) == 10
    assert "meas_Force_I_A" in rec1.dataframe.columns
    assert "meas_CORRUPT_A" not in rec1.dataframe.columns
    assert rec1.dataframe["meas_Force_I_A"].tolist() == clean1.dataframe[
        "meas_Force_I_A"
    ].tolist()

    # Deleted header line with raw chunk 0 missing -> still recovers 10/10 rows!
    (res1.run_dir / "data.csv").write_bytes(b"".join(csv_lines[1:]))
    rec1_no_hdr = RunStore.recover(res1.run_dir)
    assert rec1_no_hdr.is_clean is False
    assert len(rec1_no_hdr.dataframe) == 10
    assert rec1_no_hdr.dataframe["meas_Force_I_A"].tolist() == clean1.dataframe[
        "meas_Force_I_A"
    ].tolist()

    # Removing requested_plan from manifest refuses unverified CSV schema as before.
    m1 = json.loads((res1.run_dir / "manifest.json").read_text(encoding="utf-8"))
    m1.pop("requested_plan", None)
    (res1.run_dir / "manifest.json").write_text(json.dumps(m1, indent=2), encoding="utf-8")
    rec1_nom = RunStore.recover(res1.run_dir)
    assert len(rec1_nom.dataframe) == 0
    assert any("column schema cannot be verified" in e for e in rec1_nom.integrity_errors)

    # 2. Unreadable raw chunk (OSError EIO) quarantines raw failure per chunk & uses intact CSV.
    res2 = SweepEngine(
        E5270BBackend("MOCK::RAW_EIO", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "raw_eio")
    raw0_path = res2.run_dir / "raw" / "chunk_000000.txt"
    orig_read_bytes = Path.read_bytes

    def _eio_read_bytes(self: Path) -> bytes:
        if self == raw0_path:
            raise OSError(errno.EIO, "Simulated raw chunk I/O error")
        return orig_read_bytes(self)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_bytes", _eio_read_bytes)
        rec2 = RunStore.recover(res2.run_dir)
    assert rec2.is_clean is False
    assert len(rec2.dataframe) == 10
    assert any(
        "Failed reading raw chunk file raw/chunk_000000.txt" in e
        for e in rec2.integrity_errors
    )


def test_run_store_rejects_damaged_journal_row_count_and_outer_coordinates(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )

    # 1. Damaged journal row_count (5 -> 4): intact CSV recovers 10/10 rows with explicit error.
    res_rc = SweepEngine(
        E5270BBackend("MOCK::DAMAGED_RC", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "damaged_rc")
    clean_rc = RunStore.recover(res_rc.run_dir)
    j_rc = [
        json.loads(line)
        for line in (res_rc.run_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    j_rc[0]["row_count"] = 4
    (res_rc.run_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in j_rc) + "\n", encoding="utf-8"
    )

    rec_rc_csv = RunStore.recover(res_rc.run_dir)
    assert rec_rc_csv.is_clean is False
    assert len(rec_rc_csv.dataframe) == 10
    assert rec_rc_csv.dataframe["meas_Force_I_A"].tolist() == clean_rc.dataframe[
        "meas_Force_I_A"
    ].tolist()
    assert any("row_count" in e for e in rec_rc_csv.integrity_errors)

    # Deleting CSV and rebuilding from raw ALSO recovers all 10/10 rows (no silent truncation!).
    (res_rc.run_dir / "data.csv").unlink()
    rec_rc_raw = RunStore.recover(res_rc.run_dir)
    assert rec_rc_raw.is_clean is False
    assert len(rec_rc_raw.dataframe) == 10
    assert any("contradicting journal row_count=4" in e for e in rec_rc_raw.integrity_errors)

    # 2. Damaged journal outer_coords (0.1 V -> 0.9 V): surfaces disagreement and uses manifest
    #    compiled coordinates during raw fallback instead of silently labeling 0.9 V!
    res_oc = SweepEngine(
        E5270BBackend(
            "MOCK::DAMAGED_COORD", transport_factory=lambda _r, _t: MockVisaTransport(emu)
        )
    ).run(_plan_2d(), tmp_path / "damaged_coord")
    j_oc = [
        json.loads(line)
        for line in (res_oc.run_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    j_oc[1]["outer_coords"] = {"Sense": 0.9}
    (res_oc.run_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in j_oc) + "\n", encoding="utf-8"
    )

    rec_oc_csv = RunStore.recover(res_oc.run_dir)
    assert rec_oc_csv.is_clean is False
    assert any("Journal outer_coords for chunk 1" in e for e in rec_oc_csv.integrity_errors)
    chunk1_csv = rec_oc_csv.dataframe[rec_oc_csv.dataframe["chunk_id"] == 1]
    assert chunk1_csv["set_Sense_V"].unique().tolist() == [pytest.approx(0.1)]

    (res_oc.run_dir / "data.csv").unlink()
    rec_oc_raw = RunStore.recover(res_oc.run_dir)
    assert rec_oc_raw.is_clean is False
    assert len(rec_oc_raw.dataframe) == 10
    assert any("Journal outer_coords for chunk 1" in e for e in rec_oc_raw.integrity_errors)
    chunk1_raw = rec_oc_raw.dataframe[rec_oc_raw.dataframe["chunk_id"] == 1]
    assert chunk1_raw["set_Sense_V"].unique().tolist() == [pytest.approx(0.1)]


def test_run_store_and_export_reject_foreign_and_contradictory_status_metadata(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res_a = SweepEngine(
        E5270BBackend("MOCK::STATUS_A", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "run_a")
    res_b = SweepEngine(
        E5270BBackend("MOCK::STATUS_B", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(_plan_2d(), tmp_path / "run_b")

    orig_status_a_bytes = (res_a.run_dir / "status.json").read_bytes()
    orig_status_b_bytes = (res_b.run_dir / "status.json").read_bytes()

    # 1. Substituting status.json from another completed run preserves rows, flags run_id
    #    mismatch (is_clean=False, status_valid=False), and export refuses COMPLETED attestation.
    (res_a.run_dir / "status.json").write_bytes(orig_status_b_bytes)
    rec_foreign = RunStore.recover(res_a.run_dir)
    assert len(rec_foreign.dataframe) == 10
    assert rec_foreign.is_clean is False
    assert rec_foreign.status_valid is False
    assert any("does not match manifest run_id" in e for e in rec_foreign.integrity_errors)

    exp_foreign = export_derivative_csv(res_a.run_dir, tmp_path / "export_foreign.csv")
    meta_foreign = json.loads(
        next(
            line.removeprefix("# manifest: ")
            for line in exp_foreign.read_text(encoding="utf-8").splitlines()
            if line.startswith("# manifest: ")
        )
    )
    assert meta_foreign["state"] == "UNVERIFIED"
    assert meta_foreign["status_verified"] is False
    assert meta_foreign["unverified_status_state"] == "COMPLETED"
    assert meta_foreign["integrity_clean"] is False

    # Restore clean status_a, then inject COMPLETED with shutdown_report.confirmed_safe=False.
    (res_a.run_dir / "status.json").write_bytes(orig_status_a_bytes)
    st_unsafe = json.loads(orig_status_a_bytes.decode("utf-8"))
    st_unsafe["shutdown_report"]["confirmed_safe"] = False
    (res_a.run_dir / "status.json").write_text(json.dumps(st_unsafe, indent=2), encoding="utf-8")

    rec_unsafe = RunStore.recover(res_a.run_dir)
    assert len(rec_unsafe.dataframe) == 10
    assert rec_unsafe.is_clean is False
    assert rec_unsafe.status_valid is False
    assert any("confirmed_safe=False" in e for e in rec_unsafe.integrity_errors)

    exp_unsafe = export_derivative_csv(res_a.run_dir, tmp_path / "export_unsafe.csv")
    meta_unsafe = json.loads(
        next(
            line.removeprefix("# manifest: ")
            for line in exp_unsafe.read_text(encoding="utf-8").splitlines()
            if line.startswith("# manifest: ")
        )
    )
    assert meta_unsafe["state"] == "UNVERIFIED"
    assert meta_unsafe["status_verified"] is False
    assert meta_unsafe["integrity_clean"] is False

    # Also catch unfinalized RUNNING status and count mismatches.
    st_running = json.loads(orig_status_a_bytes.decode("utf-8"))
    st_running["state"] = "RUNNING"
    st_running["completed_chunks"] = 1
    (res_a.run_dir / "status.json").write_text(json.dumps(st_running, indent=2), encoding="utf-8")
    rec_running = RunStore.recover(res_a.run_dir)
    assert len(rec_running.dataframe) == 10
    assert rec_running.is_clean is False
    assert rec_running.status_valid is False
    assert any("RUNNING" in e for e in rec_running.integrity_errors)
    assert any("completed_chunks" in e for e in rec_running.integrity_errors)

    # Also verify non-terminal FINALIZING shutdown checkpoint vs tampered FINALIZING state.
    st_fin = json.loads(orig_status_a_bytes.decode("utf-8"))
    st_fin["state"] = "FINALIZING"
    st_fin["error"] = None
    st_fin["close_errors"] = []
    (res_a.run_dir / "status.json").write_text(json.dumps(st_fin, indent=2), encoding="utf-8")
    rec_fin_valid = RunStore.recover(res_a.run_dir)
    assert rec_fin_valid.status_valid is False
    assert rec_fin_valid.shutdown_verified is True

    st_fin_bad_err = dict(st_fin, error="spurious error")
    (res_a.run_dir / "status.json").write_text(
        json.dumps(st_fin_bad_err, indent=2), encoding="utf-8"
    )
    rec_fin_bad_err = RunStore.recover(res_a.run_dir)
    assert rec_fin_bad_err.status_valid is False
    assert rec_fin_bad_err.shutdown_verified is False

    st_fin_bad_sd = dict(st_fin)
    st_fin_bad_sd["shutdown_report"] = dict(st_fin["shutdown_report"], lop_response="LOP99,00")
    (res_a.run_dir / "status.json").write_text(
        json.dumps(st_fin_bad_sd, indent=2), encoding="utf-8"
    )
    rec_fin_bad_sd = RunStore.recover(res_a.run_dir)
    assert rec_fin_bad_sd.status_valid is False
    assert rec_fin_bad_sd.shutdown_verified is False


def test_run_store_and_export_reject_tampered_manifest_and_contradictory_lop_evidence(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend(
            "MOCK::MANIFEST_TAMPER",
            transport_factory=lambda _r, _t: MockVisaTransport(emu),
        )
    ).run(_plan_2d(), tmp_path / "clean_base")

    manifest_path = res.run_dir / "manifest.json"
    status_path = res.run_dir / "status.json"
    orig_manifest_bytes = manifest_path.read_bytes()
    orig_status_bytes = status_path.read_bytes()
    orig_manifest = json.loads(orig_manifest_bytes.decode("utf-8"))
    orig_status = json.loads(orig_status_bytes.decode("utf-8"))

    # 1. Manifest edits that previously left CSV fast-path clean MUST fail manifest_valid & is_clean
    #    while retaining salvaged rows.
    # (a) requested inner step count 5 -> 4
    m_steps = json.loads(orig_manifest_bytes.decode("utf-8"))
    m_steps["requested_plan"]["inner_sweep"]["steps"] = 4
    manifest_path.write_text(json.dumps(m_steps, indent=2), encoding="utf-8")
    rec_steps = RunStore.recover(res.run_dir)
    assert len(rec_steps.dataframe) == 10
    assert rec_steps.manifest_valid is False
    assert rec_steps.is_clean is False
    assert rec_steps.status_valid is False

    # (b) effective_plan.fmt 21 -> 11 (single edit and coordinated requested+effective 21->11)
    m_fmt = json.loads(orig_manifest_bytes.decode("utf-8"))
    m_fmt["effective_plan"]["fmt"] = 11
    manifest_path.write_text(json.dumps(m_fmt, indent=2), encoding="utf-8")
    rec_fmt = RunStore.recover(res.run_dir)
    assert len(rec_fmt.dataframe) == 10
    assert rec_fmt.manifest_valid is False
    assert rec_fmt.is_clean is False
    assert rec_fmt.status_valid is False

    m_coord = json.loads(orig_manifest_bytes.decode("utf-8"))
    m_coord["requested_plan"]["acquisition"]["output_format"] = 11
    m_coord["effective_plan"]["fmt"] = 11
    manifest_path.write_text(json.dumps(m_coord, indent=2), encoding="utf-8")
    rec_coord = RunStore.recover(res.run_dir)
    assert len(rec_coord.dataframe) == 10
    assert rec_coord.is_clean is False
    assert rec_coord.status_valid is False
    assert any("Verified raw chunk" in e for e in rec_coord.integrity_errors)

    # (c) measured role rename in requested_plan
    m_role = json.loads(orig_manifest_bytes.decode("utf-8"))
    m_role["requested_plan"]["terminals"][0]["role"] = "Gate"
    m_role["requested_plan"]["inner_sweep"]["role"] = "Gate"
    manifest_path.write_text(json.dumps(m_role, indent=2), encoding="utf-8")
    rec_role = RunStore.recover(res.run_dir)
    assert len(rec_role.dataframe) == 10
    assert rec_role.manifest_valid is False
    assert rec_role.is_clean is False
    assert rec_role.status_valid is False

    # (d) requested_plan = null -> salvages verified CSV rows, marks manifest invalid
    m_null_req = dict(orig_manifest, requested_plan=None)
    manifest_path.write_text(json.dumps(m_null_req, indent=2), encoding="utf-8")
    rec_null_req = RunStore.recover(res.run_dir)
    assert len(rec_null_req.dataframe) == 10
    assert rec_null_req.manifest_valid is False
    assert rec_null_req.is_clean is False
    assert rec_null_req.status_valid is False

    # (e) effective_plan = null -> MUST NOT crash export_derivative_csv() and marks unverified
    m_null_eff = dict(orig_manifest, effective_plan=None)
    manifest_path.write_text(json.dumps(m_null_eff, indent=2), encoding="utf-8")
    rec_null_eff = RunStore.recover(res.run_dir)
    assert len(rec_null_eff.dataframe) == 10
    assert rec_null_eff.manifest_valid is False
    assert rec_null_eff.is_clean is False
    exp_null_eff = export_derivative_csv(res.run_dir, tmp_path / "export_null_eff.csv")
    meta_null_eff = json.loads(
        next(
            line.removeprefix("# manifest: ")
            for line in exp_null_eff.read_text(encoding="utf-8").splitlines()
            if line.startswith("# manifest: ")
        )
    )
    assert meta_null_eff["manifest_verified"] is False
    assert meta_null_eff["status_verified"] is False
    assert meta_null_eff["state"] == "UNVERIFIED"

    # (f) effective_plan.instrument_family="B1500" on E5270B -> refused & never exported as B1500
    m_fam = json.loads(orig_manifest_bytes.decode("utf-8"))
    m_fam["effective_plan"]["instrument_family"] = "B1500"
    manifest_path.write_text(json.dumps(m_fam, indent=2), encoding="utf-8")
    exp_fam = export_derivative_csv(res.run_dir, tmp_path / "export_fam_mismatch.csv")
    meta_fam = json.loads(
        next(
            line.removeprefix("# manifest: ")
            for line in exp_fam.read_text(encoding="utf-8").splitlines()
            if line.startswith("# manifest: ")
        )
    )
    assert meta_fam["manifest_verified"] is False
    assert meta_fam["status_verified"] is False
    assert meta_fam["instrument_family"] is None

    # 2. Restore manifest, then tamper status.json shutdown_report LOP evidence to show active ch4.
    manifest_path.write_bytes(orig_manifest_bytes)
    st_bad_lop = json.loads(json.dumps(orig_status))
    st_bad_lop["shutdown_report"]["confirmed_safe"] = True
    st_bad_lop["shutdown_report"]["lop_response"] = "LOP00,00,00,01,00,00,00,00"
    status_path.write_text(json.dumps(st_bad_lop, indent=2), encoding="utf-8")
    rec_bad_lop = RunStore.recover(res.run_dir)
    assert len(rec_bad_lop.dataframe) == 10
    assert rec_bad_lop.status_valid is False
    assert rec_bad_lop.is_clean is False
    assert any("lop_response" in e for e in rec_bad_lop.integrity_errors)
    exp_bad_lop = export_derivative_csv(res.run_dir, tmp_path / "export_bad_lop.csv")
    meta_bad_lop = json.loads(
        next(
            line.removeprefix("# manifest: ")
            for line in exp_bad_lop.read_text(encoding="utf-8").splitlines()
            if line.startswith("# manifest: ")
        )
    )
    assert meta_bad_lop["state"] == "UNVERIFIED"
    assert meta_bad_lop["status_verified"] is False
    assert meta_bad_lop["unverified_status_state"] == "COMPLETED"

    # 3. Independently tampering provenance fields (effective compliance, inventory model vs
    #    raw_idn, or units) MUST fail manifest_valid, status_valid, and is_clean BOTH when
    #    manifest_sha256 is present and when omitted (simulating legacy archives).
    for include_msha in (True, False):
        status_for_test = json.loads(json.dumps(orig_status))
        if not include_msha:
            status_for_test.pop("manifest_sha256", None)
        status_path.write_text(json.dumps(status_for_test, indent=2), encoding="utf-8")

        def _assert_tampered_rejected(tampered_manifest: dict, exp_sub_key: str, tag: str) -> None:
            manifest_path.write_text(json.dumps(tampered_manifest, indent=2), encoding="utf-8")
            rec_t = RunStore.recover(res.run_dir)
            assert len(rec_t.dataframe) == 10
            assert rec_t.manifest_valid is False
            assert rec_t.status_valid is False
            assert rec_t.is_clean is False
            exp_t = export_derivative_csv(
                res.run_dir, tmp_path / f"export_{tag}_{include_msha}.csv"
            )
            meta_t = json.loads(
                next(
                    line.removeprefix("# manifest: ")
                    for line in exp_t.read_text(encoding="utf-8").splitlines()
                    if line.startswith("# manifest: ")
                )
            )
            assert meta_t["state"] == "UNVERIFIED"
            assert meta_t["manifest_verified"] is False
            assert meta_t["status_verified"] is False
            assert meta_t[exp_sub_key] is None

        # (g) Effective compliance 10 mA -> 1 nA
        m_comp = json.loads(orig_manifest_bytes.decode("utf-8"))
        m_comp["effective_plan"]["channels"][0]["source_compliance_a"] = 1e-9
        _assert_tampered_rejected(m_comp, "instrument_family", "comp")

        # (h) Inventory model E5270B -> B1500A with raw_idn unchanged
        m_mod = json.loads(orig_manifest_bytes.decode("utf-8"))
        m_mod["inventory"]["model"] = "B1500A"
        _assert_tampered_rejected(m_mod, "model", "model")

        # (i) Units current A -> mA
        m_units = json.loads(orig_manifest_bytes.decode("utf-8"))
        m_units["units"]["current"] = "mA"
        _assert_tampered_rejected(m_units, "units", "units")


def test_recover_malformed_manifest_range_fields_preserves_rows_and_unverified_export(tmp_path):
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend(
            "MOCK::MALFORMED_MANIFEST",
            transport_factory=lambda _r, _t: MockVisaTransport(emu),
        )
    ).run(_plan_2d(), tmp_path / "clean_run")

    manifest_path = res.run_dir / "manifest.json"
    orig_manifest_bytes = manifest_path.read_bytes()
    csv_path = res.run_dir / "data.csv"

    def _mut_null_range(m: dict) -> None:
        m["requested_plan"]["terminals"][0]["current_range_code"] = None

    def _mut_bad_adc_mode(m: dict) -> None:
        m["requested_plan"]["acquisition"]["adc_mode"] = []

    def _mut_bad_comp(m: dict) -> None:
        m["requested_plan"]["inner_sweep"]["current_compliance_a"] = "bad"

    def _mut_bad_fmt_mode(m: dict) -> None:
        m["effective_plan"]["fmt_mode"] = 99

    for tag, mutator, exp_substr in (
        ("null_range", _mut_null_range, "current_range_code"),
        ("bad_adc_mode", _mut_bad_adc_mode, "adc_mode"),
        ("bad_comp", _mut_bad_comp, "compliance"),
        ("bad_fmt_mode", _mut_bad_fmt_mode, "fmt_mode"),
    ):
        m = json.loads(orig_manifest_bytes.decode("utf-8"))
        mutator(m)
        manifest_path.write_text(json.dumps(m, indent=2), encoding="utf-8")

        rec = RunStore.recover(res.run_dir)
        assert len(rec.dataframe) == 10
        assert rec.manifest_valid is False
        assert rec.status_valid is False
        assert rec.is_clean is False
        assert any(exp_substr in err for err in rec.integrity_errors)
        assert any("SHA-256 mismatch" in err for err in rec.integrity_errors)

        exp_out = export_derivative_csv(res.run_dir, tmp_path / f"export_{tag}.csv")
        lines = exp_out.read_text(encoding="utf-8").splitlines()
        meta = json.loads(
            next(
                line.removeprefix("# manifest: ")
                for line in lines
                if line.startswith("# manifest: ")
            )
        )
        assert meta["manifest_verified"] is False
        assert meta["status_verified"] is False
        assert meta["state"] == "UNVERIFIED"
        assert meta["units"] is None
        data_lines = [line for line in lines if not line.startswith("#") and line.strip()]
        assert len(data_lines) == 11  # header + 10 recovered rows

    # With data.csv removed and current_range_code = None, raw rebuild still salvages all 10 rows.
    m_raw = json.loads(orig_manifest_bytes.decode("utf-8"))
    m_raw["requested_plan"]["terminals"][0]["current_range_code"] = None
    manifest_path.write_text(json.dumps(m_raw, indent=2), encoding="utf-8")
    csv_path.unlink()

    rec_raw = RunStore.recover(res.run_dir)
    assert len(rec_raw.dataframe) == 10
    assert rec_raw.manifest_valid is False
    assert rec_raw.is_clean is False
    assert any("current_range_code" in err for err in rec_raw.integrity_errors)
    assert any("SHA-256 mismatch" in err for err in rec_raw.integrity_errors)


def test_journal_dir_fsync_failure_reconciles_counters_and_preserves_shutdown_verified(
    tmp_path, monkeypatch
):
    """Dir-fsync EIO after chunks.jsonl append retains StorageError and reconciles counts."""
    import errno

    import pyvar3.storage.run_store as run_store_mod
    from pyvar3.experiment.plan import ConstantBias

    plan = ExperimentPlan(
        name="journal_dir_fsync_reconcile",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=9, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    backend = E5270BBackend(
        "MOCK::JOURNAL_DIR_EIO",
        transport_factory=lambda _r, _t: MockVisaTransport(emu),
    )
    orig_fsync_dir = run_store_mod._fsync_directory
    injected = {"done": False}

    def _fail_after_journal_append(directory):
        chunks_p = Path(directory) / "chunks.jsonl"
        if not injected["done"] and chunks_p.is_file() and chunks_p.stat().st_size > 0:
            injected["done"] = True
            raise OSError(errno.EIO, "injected journal dir fsync EIO")
        return orig_fsync_dir(directory)

    with monkeypatch.context() as mp:
        mp.setattr(run_store_mod, "_fsync_directory", _fail_after_journal_append)
        with pytest.raises(StorageError, match="injected journal dir fsync EIO"):
            SweepEngine(backend).run(plan, tmp_path)

    assert injected["done"] is True
    run_dir = next(p for p in tmp_path.iterdir() if p.is_dir())
    rec = RunStore.recover(run_dir)
    assert rec.status["state"] == "FAILED"
    assert rec.status["completed_chunks"] == 1
    assert rec.status["last_chunk_id"] == 0
    assert len(rec.committed_chunks) == 1
    assert len(rec.dataframe) == 9
    assert rec.status_valid is True
    assert rec.shutdown_verified is True


def test_recover_requires_complete_shutdown_evidence_and_consistent_unknown_state(tmp_path):
    """Recover rejects missing/1-field ERR? evidence, missing steps, or paradoxical states."""
    from pyvar3.experiment.plan import ConstantBias

    plan = ExperimentPlan(
        name="shutdown_evidence_completeness",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=11, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend("MOCK::SD_COMPLETE", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(plan, tmp_path / "base")

    status_path = res.run_dir / "status.json"
    orig_status = json.loads(status_path.read_text(encoding="utf-8"))

    # Clean baseline passes
    base_rec = RunStore.recover(res.run_dir)
    assert base_rec.is_clean is True
    assert base_rec.shutdown_verified is True

    # (a) Missing/null err_response
    st_null_err = json.loads(json.dumps(orig_status))
    st_null_err["shutdown_report"]["err_response"] = None
    status_path.write_text(json.dumps(st_null_err, indent=2), encoding="utf-8")
    rec_null_err = RunStore.recover(res.run_dir)
    assert rec_null_err.status_valid is False
    assert rec_null_err.shutdown_verified is False
    assert rec_null_err.is_clean is False

    # (b) Single-field err_response="0" (not mode-0 4-field response)
    st_one_err = json.loads(json.dumps(orig_status))
    st_one_err["shutdown_report"]["err_response"] = "0"
    status_path.write_text(json.dumps(st_one_err, indent=2), encoding="utf-8")
    rec_one_err = RunStore.recover(res.run_dir)
    assert rec_one_err.status_valid is False
    assert rec_one_err.shutdown_verified is False
    assert rec_one_err.is_clean is False

    # (c) Missing required IN / ERR? step
    for dropped in ("IN", "ERR?"):
        st_step = json.loads(json.dumps(orig_status))
        st_step["shutdown_report"]["steps_executed"] = [
            s for s in st_step["shutdown_report"]["steps_executed"] if s != dropped
        ]
        status_path.write_text(json.dumps(st_step, indent=2), encoding="utf-8")
        rec_step = RunStore.recover(res.run_dir)
        assert rec_step.status_valid is False
        assert rec_step.shutdown_verified is False
        assert rec_step.is_clean is False

    # (d) UNKNOWN_OUTPUT_STATE paired with confirmed_safe=True
    st_paradox = json.loads(json.dumps(orig_status))
    st_paradox["state"] = "UNKNOWN_OUTPUT_STATE"
    status_path.write_text(json.dumps(st_paradox, indent=2), encoding="utf-8")
    rec_paradox = RunStore.recover(res.run_dir)
    assert rec_paradox.status_valid is False
    assert rec_paradox.shutdown_verified is False
    assert rec_paradox.is_clean is False


def test_recover_rebuilds_from_cached_verified_raw_bytes_without_reopening_file(
    tmp_path, monkeypatch
):
    """Raw fallback rebuild uses hash-verified cached bytes instead of re-reading from disk."""
    import pyvar3.storage.run_store as run_store_mod
    from pyvar3.experiment.plan import ConstantBias

    plan = ExperimentPlan(
        name="raw_cached_bytes_toctou",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=9, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend(
            "MOCK::RAW_CACHE_TOCTOU",
            transport_factory=lambda _r, _t: MockVisaTransport(emu),
        )
    ).run(plan, tmp_path)

    raw_file = res.run_dir / "raw" / "chunk_000000.txt"
    orig_raw_bytes = raw_file.read_bytes()
    (res.run_dir / "data.csv").unlink()
    expected_df = RunStore.recover(res.run_dir).dataframe.copy()
    assert len(expected_df) == 9

    orig_validate_manifest = run_store_mod._validate_manifest_metadata
    for mode in ("replace", "unlink"):
        raw_file.write_bytes(orig_raw_bytes)
        hook_state = {"done": False}

        def _tamper_between_hash_and_rebuild(manifest, spec, spec_error, _m=mode, _hs=hook_state):
            errs = orig_validate_manifest(manifest, spec, spec_error)
            if not _hs["done"]:
                _hs["done"] = True
                if _m == "replace":
                    altered = orig_raw_bytes.decode("utf-8").replace("NCI+9", "NCI+1")
                    if altered == orig_raw_bytes.decode("utf-8"):
                        altered = "NCI+9.999999E-03,NCV+0.000000E+00," * 9
                    raw_file.write_text(altered, encoding="utf-8")
                else:
                    raw_file.unlink()
            return errs

        with monkeypatch.context() as mp:
            mp.setattr(
                run_store_mod,
                "_validate_manifest_metadata",
                _tamper_between_hash_and_rebuild,
            )
            rec = RunStore.recover(res.run_dir)

        assert hook_state["done"] is True
        assert not any("Raw SHA-256 mismatch" in e for e in rec.integrity_errors)
        pd.testing.assert_frame_equal(rec.dataframe, expected_df)


def test_historical_padded_terminal_role_archive_recovers_cleanly(tmp_path):
    """Untouched historical archives with consistently padded role spelling recover cleanly."""
    import hashlib

    from pyvar3.experiment.plan import ConstantBias

    plan = ExperimentPlan(
        name="historical_padded_role",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=9, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend("MOCK::HIST_PAD", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(plan, tmp_path)

    # Rewrite archive consistently with legacy unstripped SDK role spelling " Force ".
    manifest_p = res.run_dir / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest["requested_plan"]["terminals"][0]["role"] = " Force "
    manifest["requested_plan"]["inner_sweep"]["role"] = " Force "
    manifest["effective_plan"]["role_to_slot"] = {
        " Force ": manifest["effective_plan"]["role_to_slot"]["Force"],
        "Return": manifest["effective_plan"]["role_to_slot"]["Return"],
    }
    manifest["effective_plan"]["channels"][0]["role"] = " Force "
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False)
    manifest_p.write_bytes(manifest_text.encode("utf-8"))
    new_msha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()

    csv_p = res.run_dir / "data.csv"
    csv_bytes = csv_p.read_bytes().decode("utf-8").replace("Force", " Force ").encode("utf-8")
    csv_p.write_bytes(csv_bytes)
    new_csha = hashlib.sha256(csv_bytes).hexdigest()

    chunks_p = res.run_dir / "chunks.jsonl"
    rec_line = json.loads(chunks_p.read_text(encoding="utf-8").strip())
    rec_line["csv_sha256"] = new_csha
    chunks_p.write_bytes((json.dumps(rec_line, ensure_ascii=False) + "\n").encode("utf-8"))

    status_p = res.run_dir / "status.json"
    st = json.loads(status_p.read_text(encoding="utf-8"))
    st["manifest_sha256"] = new_msha
    status_p.write_bytes(json.dumps(st, indent=2, ensure_ascii=False).encode("utf-8"))

    rec = RunStore.recover(res.run_dir)
    assert rec.manifest_valid is True
    assert rec.status_valid is True
    assert rec.shutdown_verified is True
    assert rec.is_clean is True
    assert len(rec.dataframe) == 9
    assert "set_ Force _V" in rec.dataframe.columns

    # Inconsistent role spelling between effective_plan and requested_plan is still rejected.
    manifest["effective_plan"]["channels"][0]["role"] = "Force"
    manifest_p.write_bytes(json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"))
    rec_bad = RunStore.recover(res.run_dir)
    assert rec_bad.manifest_valid is False
    assert rec_bad.status_valid is False
    assert rec_bad.is_clean is False


def test_double_interrupt_during_completed_commit_never_demotes_and_guards_repeated_finalize(
    tmp_path, monkeypatch
):
    """2nd KI during post-replace probe preserves COMPLETED; repeated finalize/checkpoint raises."""
    import os

    from pyvar3.experiment.plan import ConstantBias
    from pyvar3.instruments.safety import SafetyLatch

    plan = ExperimentPlan(
        name="double_ki_uncertain_commit",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.5, steps=10, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    orig_replace = os.replace
    orig_read_text = Path.read_text

    for idx, with_obs in enumerate((False, True)):
        emu = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        backend = E5270BBackend(
            f"MOCK::DBL_KI_{idx}",
            safety_latch=SafetyLatch(f"MOCK::DBL_KI_{idx}", state_dir=tmp_path / f"latch_{idx}"),
            transport_factory=lambda _r, _t, e=emu: MockVisaTransport(e),
        )
        state = {"renamed": False, "second_ki": False}
        observed_chunks: list[int] = []

        def _ki_after_replace(src, dst, st=state):
            if Path(dst).name == "status.json":
                txt = orig_read_text(Path(src), encoding="utf-8")
                if '"COMPLETED"' in txt and not st["renamed"]:
                    orig_replace(src, dst)
                    st["renamed"] = True
                    raise KeyboardInterrupt("1st interrupt post os.replace")
            return orig_replace(src, dst)

        def _ki_during_probe(self, *args, **kwargs):
            if self.name == "status.json" and state["renamed"] and not state["second_ki"]:
                state["second_ki"] = True
                raise KeyboardInterrupt("2nd interrupt during commit probe")
            return orig_read_text(self, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(os, "replace", _ki_after_replace)
            mp.setattr(Path, "read_text", _ki_during_probe)
            with pytest.raises(KeyboardInterrupt) as exc_info:
                SweepEngine(backend).run(
                    plan,
                    tmp_path / f"runs_{idx}",
                    on_chunk=(lambda ch: observed_chunks.append(ch.chunk_id)) if with_obs else None,
                )

        assert state == {"renamed": True, "second_ki": True}, state
        exc = exc_info.value
        assert getattr(exc, "commit_state_uncertain", False) is True
        assert getattr(exc, "final_state", None) == "UNKNOWN"
        run_dir = getattr(exc, "run_dir", None)
        assert run_dir is not None
        rec = RunStore.recover(run_dir)
        assert rec.status["state"] == "COMPLETED"
        assert rec.status_valid is True
        assert rec.shutdown_verified is True
        assert rec.is_clean is True
        assert len(rec.dataframe) == 10

    # Repeated SDK finalize/checkpoint on committed or uncertain store raises StorageError.
    compiled = PlanCompiler.compile(plan, default_lab_e5270b_inventory())
    emu2 = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    captured_chunks: list = []
    res_clean = SweepEngine(
        E5270BBackend("MOCK::REFINALIZE", transport_factory=lambda _r, _t: MockVisaTransport(emu2))
    ).run(plan, tmp_path / "clean_sdk", on_chunk=captured_chunks.append)
    assert res_clean.completed_chunks == 1 and len(captured_chunks) == 1
    store_clean = RunStore.create_run(
        tmp_path / "sdk_direct", compiled, default_lab_e5270b_inventory(), plan
    )
    store_clean.commit_chunk(captured_chunks[0])
    ok_sd = ShutdownReport(
        confirmed_safe=True,
        reason="verified",
        steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
        lop_response="LOP00,00,00,00,00,00,00,00",
        wz_response="0",
        err_response="0,0,0,0",
    )
    assert store_clean.finalize("COMPLETED", shutdown_report=ok_sd) == "COMPLETED"
    with pytest.raises(StorageError, match="completed_commit_state='committed'"):
        store_clean.finalize("FAILED", shutdown_report=ok_sd, error="late")
    with pytest.raises(StorageError, match="completed_commit_state='committed'"):
        store_clean.checkpoint_shutdown(shutdown_report=ok_sd)
    assert json.loads(store_clean.status_path.read_text(encoding="utf-8"))["state"] == "COMPLETED"

    store_clean._completed_commit_state = "uncertain"
    with pytest.raises(StorageError, match="completed_commit_state='uncertain'"):
        store_clean.finalize("FAILED", shutdown_report=ok_sd, error="late")
    with pytest.raises(StorageError, match="completed_commit_state='uncertain'"):
        store_clean.checkpoint_shutdown(shutdown_report=ok_sd)
    assert json.loads(store_clean.status_path.read_text(encoding="utf-8"))["state"] == "COMPLETED"


def test_successful_finalization_fails_on_missing_or_torn_journal_while_failed_run_preserves_counts(
    tmp_path,
):
    """Completed sweeps fail exit=2 on torn/missing chunks.jsonl; already-failed keeps counts."""
    from pyvar3.cli import main as cli_main
    from pyvar3.experiment.plan import OuterVoltageAxis

    plan = ExperimentPlan(
        name="journal_evidence_strict",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
        ),
        outer_axes=(
            OuterVoltageAxis(
                role="Return", values_v=(0.0, 0.1), current_compliance_a=0.01
            ),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # (a) Torn chunks.jsonl on a healthy sweep fails with StorageError / CLI exit 2 (not 0).
    plan_file = tmp_path / "journal_plan.json"
    plan_file.write_bytes(json.dumps(plan.to_dict(), indent=2).encode("utf-8"))
    orig_finalize = RunStore.finalize

    def _corrupt_journal_before_finalize(mode: str):
        seen = {"done": False}

        def _hook(self, req_state, **kwargs):
            if not seen["done"] and req_state == "COMPLETED":
                seen["done"] = True
                if mode == "torn":
                    lines = self.chunks_path.read_bytes().splitlines()
                    self.chunks_path.write_bytes(lines[0] + b'\n{"chunk_id": 1, "truncated')
                elif mode == "missing":
                    self.chunks_path.unlink()
            return orig_finalize(self, req_state, **kwargs)

        return _hook

    orig_run_finalize = SweepEngine
    del orig_run_finalize
    import unittest.mock as mock

    for mode, expected_cnt in (("torn", 1), ("missing", 0)):
        out_dir = tmp_path / f"cli_{mode}"
        with mock.patch.object(
            RunStore, "finalize", _corrupt_journal_before_finalize(mode)
        ):
            rc = cli_main(
                [
                    "run",
                    str(plan_file),
                    "--resource",
                    "sim://e5270b-resistor",
                    "--out-dir",
                    str(out_dir),
                ]
            )
        assert rc == 2
        run_dir = next(p for p in out_dir.iterdir() if p.is_dir())
        st = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
        assert st["state"] == "FAILED", st
        assert st["completed_chunks"] == expected_cnt, st
        rec = RunStore.recover(run_dir)
        assert rec.shutdown_verified is True

    # (b) Already-failed run with torn or missing journal keeps FAILED + best-effort counts.
    for fail_mode, exp_fail_cnt in (("torn", 1), ("missing", 0)):
        compiled = PlanCompiler.compile(plan, default_lab_e5270b_inventory())
        store = RunStore.create_run(
            tmp_path / f"already_failed_{fail_mode}",
            compiled,
            default_lab_e5270b_inventory(),
            plan,
        )
        emu_f = FlexInstrumentEmulator(
            family=InstrumentFamily.E5270B,
            dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        )
        res_good = SweepEngine(
            E5270BBackend(
                f"MOCK::FAIL_{fail_mode}", transport_factory=lambda _r, _t: MockVisaTransport(emu_f)
            )
        ).run(plan, tmp_path / f"seed_{fail_mode}")
        good_lines = (res_good.run_dir / "chunks.jsonl").read_bytes().splitlines()
        if fail_mode == "torn":
            store.chunks_path.write_bytes(good_lines[0] + b'\n{"chunk_id": 1, "truncated')
        sd = ShutdownReport(
            confirmed_safe=True,
            reason="verified",
            steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
            err_response="0,0,0,0",
        )
        st_name = store.finalize("FAILED", shutdown_report=sd, error="primary sweep error")
        assert st_name == "FAILED"
        disk_st = json.loads(store.status_path.read_text(encoding="utf-8"))
        assert disk_st["state"] == "FAILED"
        assert disk_st["completed_chunks"] == exp_fail_cnt


def test_successful_finalization_rejects_digest_tamper_and_payload_truncation(tmp_path):
    """Finalizing COMPLETED rejects 1-byte journal digest or payload corruption (exit 2)."""
    import unittest.mock as mock

    from pyvar3.cli import main as cli_main
    from pyvar3.experiment.plan import ConstantBias

    plan = ExperimentPlan(
        name="digest_tamper_check",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    plan_file = tmp_path / "tamper_plan.json"
    plan_file.write_bytes(json.dumps(plan.to_dict(), indent=2).encode("utf-8"))

    orig_finalize = RunStore.finalize

    def _tamper_hook(tamper_mode: str):
        done = {"ran": False}

        def _hook(self, req_state, **kwargs):
            if not done["ran"] and req_state == "COMPLETED":
                done["ran"] = True
                if tamper_mode == "row_count":
                    rec = json.loads(self.chunks_path.read_bytes().splitlines()[0].decode("utf-8"))
                    rec["row_count"] = int(rec["row_count"]) + 1
                    self.chunks_path.write_bytes(
                        (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
                    )
                elif tamper_mode == "raw_sha_in_journal":
                    rec = json.loads(self.chunks_path.read_bytes().splitlines()[0].decode("utf-8"))
                    old_sha = str(rec["raw_sha256"])
                    flipped = ("1" if old_sha[0] == "0" else "0") + old_sha[1:]
                    rec["raw_sha256"] = flipped
                    self.chunks_path.write_bytes(
                        (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
                    )
                elif tamper_mode == "raw_truncated":
                    raw_p = self.raw_dir / "chunk_000000.txt"
                    raw_p.write_bytes(raw_p.read_bytes()[:-1])
                elif tamper_mode == "csv_truncated":
                    self.data_csv_path.write_bytes(self.data_csv_path.read_bytes()[:-1])
                elif tamper_mode == "csv_trailing":
                    self.data_csv_path.write_bytes(self.data_csv_path.read_bytes() + b"\n")
                elif tamper_mode == "manifest_tampered":
                    self.manifest_path.write_bytes(self.manifest_path.read_bytes() + b" ")
            return orig_finalize(self, req_state, **kwargs)

        return _hook

    for mode in (
        "row_count",
        "raw_sha_in_journal",
        "raw_truncated",
        "csv_truncated",
        "csv_trailing",
        "manifest_tampered",
    ):
        out_dir = tmp_path / f"tamper_{mode}"
        with mock.patch.object(RunStore, "finalize", _tamper_hook(mode)):
            rc = cli_main(
                [
                    "run",
                    str(plan_file),
                    "--resource",
                    "sim://e5270b-resistor",
                    "--out-dir",
                    str(out_dir),
                ]
            )
        assert rc == 2, f"{mode}: expected exit 2, got {rc}"
        run_dir = next(p for p in out_dir.iterdir() if p.is_dir())
        st = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
        assert st["state"] == "FAILED", f"{mode}: {st}"
        assert st["shutdown_report"]["confirmed_safe"] is True
        rec = RunStore.recover(run_dir)
        assert rec.is_clean is False
        if mode == "manifest_tampered":
            assert rec.manifest_valid is False
        else:
            assert rec.shutdown_verified is True


def test_run_store_create_run_fsyncs_owning_parent_directories_on_posix(tmp_path, monkeypatch):
    """RunStore.create_run syncs owning parents for fresh out_root, run_dir, and raw_dir."""
    import errno
    import os

    from pyvar3.experiment.plan import ConstantBias
    from pyvar3.storage import run_store as run_store_mod

    if os.name == "nt":
        pytest.skip("Directory fsync test applies on POSIX hosts")

    plan = ExperimentPlan(
        name="fsync_create_run",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    inv = default_lab_e5270b_inventory()
    compiled = PlanCompiler.compile(plan, inv)

    synced: list[Path] = []
    real_fsync_dir = run_store_mod._fsync_directory

    def _spy(directory: Path) -> None:
        synced.append(directory)
        real_fsync_dir(directory)

    monkeypatch.setattr(run_store_mod, "_fsync_directory", _spy)
    fresh_parent = tmp_path / "fresh_parent"
    out_root = fresh_parent / "runs"
    store = RunStore.create_run(out_root, compiled, inv, plan)

    scoped_synced = [d for d in synced if d == tmp_path or tmp_path in d.parents]
    assert scoped_synced[:4] == [tmp_path, fresh_parent, out_root, store.run_dir]

    # Inject EIO on syncing out_root when creating run_dir -> StorageError before run writes.
    fail_parent = tmp_path / "fail_root"
    fail_out_root = fail_parent / "runs"

    def _fail_on_out_root(directory: Path) -> None:
        if directory == fail_out_root:
            raise OSError(errno.EIO, "injected out_root parent fsync failure")
        real_fsync_dir(directory)

    monkeypatch.setattr(run_store_mod, "_fsync_directory", _fail_on_out_root)
    with pytest.raises(StorageError, match="Failed creating run directory"):
        RunStore.create_run(fail_out_root, compiled, inv, plan)


def test_direct_sdk_finalize_completed_matches_recovery_semantics(tmp_path):
    """Direct SDK commit_chunk/finalize enforces expected IDs, plan match, and LOP/WZ."""
    import hashlib
    from dataclasses import replace

    from pyvar3.experiment.plan import OuterVoltageAxis

    plan = ExperimentPlan(
        name="sdk_finalize_semantics",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
        ),
        outer_axes=(
            OuterVoltageAxis(role="Return", values_v=(0.0, 0.1), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    inv = default_lab_e5270b_inventory()
    compiled = PlanCompiler.compile(plan, inv)
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    captured: list[SweepChunk] = []
    res_seed = SweepEngine(
        E5270BBackend("MOCK::SDK_SEED", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(plan, tmp_path / "seed", on_chunk=captured.append)
    assert res_seed.completed_chunks == 2 and len(captured) == 2

    valid_sd = ShutdownReport(
        confirmed_safe=True,
        reason="verified",
        steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
        lop_response="LOP00,00,00,00,00,00,00,00",
        wz_response="0",
        err_response="0,0,0,0",
    )

    # 1. Clean 2-curve control via direct SDK RunStore recovers all 10 rows cleanly.
    store_ok = RunStore.create_run(tmp_path / "ctrl", compiled, inv, plan)
    for ch in captured:
        store_ok.commit_chunk(ch)
    assert store_ok.finalize("COMPLETED", shutdown_report=valid_sd) == "COMPLETED"
    rec_ok = RunStore.recover(store_ok.run_dir)
    assert rec_ok.is_clean is True and len(rec_ok.dataframe) == 10

    # 2. Direct commit_chunk rejects out-of-range chunk_id=2 or out-of-order chunk_id.
    store_oor = RunStore.create_run(tmp_path / "oor", compiled, inv, plan)
    bad_chunk2 = replace(captured[1], chunk_id=2)
    with pytest.raises(StorageError, match="out of expected range"):
        store_oor.commit_chunk(bad_chunk2)
    store_oor.commit_chunk(captured[0])
    with pytest.raises(StorageError, match="Duplicate chunk_id|Out-of-order"):
        store_oor.commit_chunk(captured[0])

    # 3. Direct SDK finalize rejects committed IDs [0, 2] even if file hashes match.
    store_gap = RunStore.create_run(tmp_path / "gap", compiled, inv, plan)
    store_gap.commit_chunk(captured[0])
    store_gap.commit_chunk(captured[1])
    gap_recs = [
        json.loads(line.decode("utf-8"))
        for line in store_gap.chunks_path.read_bytes().splitlines()
        if line.strip()
    ]
    df1_mod = captured[1].dataframe.copy()
    df1_mod["chunk_id"] = 2
    csv0_bytes = (
        captured[0].dataframe.to_csv(index=False, header=True, lineterminator="\n").encode("utf-8")
    )
    csv1_bytes = (
        df1_mod.to_csv(index=False, header=False, lineterminator="\n").encode("utf-8")
    )
    (store_gap.raw_dir / "chunk_000002.txt").write_bytes(
        (store_gap.raw_dir / "chunk_000001.txt").read_bytes()
    )
    (store_gap.raw_dir / "chunk_000001.txt").unlink()
    gap_recs[1]["chunk_id"] = 2
    gap_recs[1]["raw_file"] = "raw/chunk_000002.txt"
    gap_recs[1]["csv_sha256"] = hashlib.sha256(csv1_bytes).hexdigest()
    store_gap.data_csv_path.write_bytes(csv0_bytes + csv1_bytes)
    store_gap.chunks_path.write_bytes(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gap_recs).encode("utf-8")
    )
    store_gap._committed_ids = {0, 2}
    store_gap._committed_records = []
    with pytest.raises(StorageError, match="disagrees with expected range"):
        store_gap.finalize("COMPLETED", shutdown_report=valid_sd)
    assert json.loads(store_gap.status_path.read_text(encoding="utf-8"))["state"] != "COMPLETED"

    # 4. Direct SDK commit_chunk and finalize reject plan/chunk coordinate mismatch.
    store_coord = RunStore.create_run(tmp_path / "coord_bad", compiled, inv, plan)
    bad_coord_ch1 = replace(captured[1], outer_coords={"Return": 0.9})
    store_coord.commit_chunk(captured[0])
    with pytest.raises(StorageError, match="outer_coords"):
        store_coord.commit_chunk(bad_coord_ch1)
    store_coord.commit_chunk(captured[1])
    coord_recs = [
        json.loads(line.decode("utf-8"))
        for line in store_coord.chunks_path.read_bytes().splitlines()
        if line.strip()
    ]
    coord_recs[1]["outer_coords"] = {"Return": 0.9}
    coord_lines = [
        (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8") for r in coord_recs
    ]
    store_coord.chunks_path.write_bytes(b"".join(coord_lines))
    store_coord._committed_records[1] = replace(
        store_coord._committed_records[1],
        line_sha256=hashlib.sha256(coord_lines[1].rstrip(b"\n")).hexdigest(),
    )
    with pytest.raises(StorageError, match="outer_coords"):
        store_coord.finalize("COMPLETED", shutdown_report=valid_sd)
    assert json.loads(store_coord.status_path.read_text(encoding="utf-8"))["state"] != "COMPLETED"

    # 5. Direct SDK finalize rejects stub ShutdownReport missing LOP?/WZ? evidence.
    store_stub = RunStore.create_run(tmp_path / "stub_sd", compiled, inv, plan)
    store_stub.commit_chunk(captured[0])
    store_stub.commit_chunk(captured[1])
    stub_sd = ShutdownReport(
        confirmed_safe=True,
        reason="verified",
        steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
        err_response="0,0,0,0",
    )
    with pytest.raises(StorageError, match="lop_response"):
        store_stub.finalize("COMPLETED", shutdown_report=stub_sd)
    assert json.loads(store_stub.status_path.read_text(encoding="utf-8"))["state"] != "COMPLETED"


def test_run_store_create_run_retry_syncs_unconfirmed_ancestors_after_eio(tmp_path, monkeypatch):
    """Retrying RunStore.create_run after an ancestor sync EIO syncs skipped directories."""
    import errno
    import os

    from pyvar3.experiment.plan import ConstantBias
    from pyvar3.storage import run_store as run_store_mod

    if os.name == "nt":
        pytest.skip("Directory fsync test applies on POSIX hosts")

    plan = ExperimentPlan(
        name="retry_anc_create_run",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    inv = default_lab_e5270b_inventory()
    compiled = PlanCompiler.compile(plan, inv)

    real_fsync_dir = run_store_mod._fsync_directory
    fail_parent = tmp_path / "retry_parent"
    fail_nested = fail_parent / "nested"
    fail_out_root = fail_nested / "runs"
    injected = {"done": False}
    synced: list[Path] = []

    def _fail_once(directory: Path) -> None:
        if directory == fail_parent and not injected["done"]:
            injected["done"] = True
            raise OSError(errno.EIO, "injected one-shot ancestor fsync failure")
        synced.append(directory)
        real_fsync_dir(directory)

    monkeypatch.setattr(run_store_mod, "_fsync_directory", _fail_once)
    with pytest.raises(StorageError, match="Failed creating run output root"):
        RunStore.create_run(fail_out_root, compiled, inv, plan)
    assert injected["done"] is True

    def _spy_retry(directory: Path) -> None:
        synced.append(directory)
        real_fsync_dir(directory)

    synced.clear()
    monkeypatch.setattr(run_store_mod, "_fsync_directory", _spy_retry)
    store = RunStore.create_run(fail_out_root, compiled, inv, plan)
    assert fail_parent in synced
    assert fail_nested in synced
    assert fail_out_root in synced
    assert store.run_dir in synced


def test_commit_finalize_and_recover_enforce_raw_csv_equivalence(tmp_path):
    """Contradictory raw vs CSV rows/statuses/flags are rejected at commit, finalize & recover."""
    import hashlib
    from dataclasses import replace

    from pyvar3.experiment.plan import ConstantBias

    plan = ExperimentPlan(
        name="raw_csv_consistency",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    inv = default_lab_e5270b_inventory()
    compiled = PlanCompiler.compile(plan, inv)

    captured: list[SweepChunk] = []
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    SweepEngine(
        E5270BBackend("MOCK::RAW_CSV_SEED", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(plan, tmp_path / "seed", on_chunk=captured.append)
    assert len(captured) == 1
    good_chunk = captured[0]
    raw_i1 = float(good_chunk.dataframe["meas_Force_I_A"].iloc[1])
    assert abs(raw_i1 - 1.0e-4) < 1e-12

    # 1. Direct commit_chunk rejects contradictory measurement, status, valid flag, and point_index.
    for col, bad_val in (
        ("meas_Force_I_A", 1.23e-3),
        ("status_Force_I", "C00"),
        ("valid_Force_I", False),
        ("point_index", 9),
    ):
        store_bad = RunStore.create_run(tmp_path / f"commit_{col}", compiled, inv, plan)
        bad_df = good_chunk.dataframe.copy()
        bad_df.loc[1, col] = bad_val
        bad_chunk = replace(good_chunk, dataframe=bad_df)
        with pytest.raises(StorageError, match=f"CSV {col}"):
            store_bad.commit_chunk(bad_chunk)
        assert not store_bad.chunks_path.exists()

    # 2. Tampered CSV on disk with matching forged csv_sha256 (0.10 mA raw vs 1.23 mA CSV):
    #    finalize("COMPLETED") rejects it, and RunStore.recover() flags unclean & recovers raw.
    valid_sd = ShutdownReport(
        confirmed_safe=True,
        reason="verified",
        steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
        lop_response="LOP00,00,00,00,00,00,00,00",
        wz_response="0",
        err_response="0,0,0,0",
    )
    store_tamper = RunStore.create_run(tmp_path / "tamper_equiv", compiled, inv, plan)
    store_tamper.commit_chunk(good_chunk)

    bad_df = good_chunk.dataframe.copy()
    bad_df.loc[1, "meas_Force_I_A"] = 1.23e-3
    forged_csv_bytes = bad_df.to_csv(index=False, header=True, lineterminator="\n").encode("utf-8")
    forged_csv_sha = hashlib.sha256(forged_csv_bytes).hexdigest()
    rec_line = json.loads(store_tamper.chunks_path.read_bytes().decode("utf-8").strip())
    rec_line["csv_sha256"] = forged_csv_sha
    rec_raw = (json.dumps(rec_line, ensure_ascii=False) + "\n").encode("utf-8")
    store_tamper.data_csv_path.write_bytes(forged_csv_bytes)
    store_tamper.chunks_path.write_bytes(rec_raw)
    store_tamper._committed_records[0] = replace(
        store_tamper._committed_records[0],
        line_sha256=hashlib.sha256(rec_raw.rstrip(b"\n")).hexdigest(),
        csv_sha256=forged_csv_sha,
        csv_byte_len=len(forged_csv_bytes),
    )
    with pytest.raises(StorageError, match="meas_Force_I_A"):
        store_tamper.finalize("COMPLETED", shutdown_report=valid_sd)

    # Even if status.json was forged to COMPLETED, recover() flags unclean and uses verified raw!
    store_tamper._write_status(state="COMPLETED", shutdown_report=valid_sd, error=None)
    rec_fast = RunStore.recover(store_tamper.run_dir)
    assert rec_fast.is_clean is False
    assert rec_fast.status_valid is False
    assert any("meas_Force_I_A" in e for e in rec_fast.integrity_errors)
    assert abs(float(rec_fast.dataframe["meas_Force_I_A"].iloc[1]) - raw_i1) < 1e-12

    # Per-chunk fallback path (extra trailing junk line forcing csv_checksums_ok=False -> relocate).
    store_tamper.data_csv_path.write_bytes(forged_csv_bytes + b"99,garbage\n")
    rec_fallback = RunStore.recover(store_tamper.run_dir)
    assert rec_fallback.is_clean is False
    assert any("meas_Force_I_A" in e for e in rec_fallback.integrity_errors)
    assert abs(float(rec_fallback.dataframe["meas_Force_I_A"].iloc[1]) - raw_i1) < 1e-12


def test_repeated_sdk_finalize_preserves_terminal_evidence_and_allows_provisional_enrichment(
    tmp_path,
):
    """Terminal FAILED/ABORTED/UNKNOWN states are immutable; provisional enrichment is monotonic."""
    from pyvar3.experiment.plan import ConstantBias

    plan = ExperimentPlan(
        name="immutable_terminal_status",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    inv = default_lab_e5270b_inventory()
    compiled = PlanCompiler.compile(plan, inv)

    captured: list[SweepChunk] = []
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    SweepEngine(
        E5270BBackend("MOCK::IMMUT_TERM", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(plan, tmp_path / "seed", on_chunk=captured.append)

    valid_sd = ShutdownReport(
        confirmed_safe=True,
        reason="verified",
        steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
        lop_response="LOP00,00,00,00,00,00,00,00",
        wz_response="0",
        err_response="0,0,0,0",
    )
    unsafe_sd = ShutdownReport(
        confirmed_safe=False,
        reason="abort",
        errors=("WZ? non-zero",),
    )

    for term_req, sd, err_msg, expected_state in (
        ("FAILED", valid_sd, "primary sweep error", "FAILED"),
        ("ABORTED", valid_sd, "user stopped", "ABORTED"),
        ("COMPLETED", unsafe_sd, "unsafe shutdown", "UNKNOWN_OUTPUT_STATE"),
    ):
        st_dir = tmp_path / f"term_{expected_state}"
        store = RunStore.create_run(st_dir, compiled, inv, plan)
        store.commit_chunk(captured[0])
        out_state = store.finalize(term_req, shutdown_report=sd, error=err_msg)
        assert out_state == expected_state
        with pytest.raises(StorageError, match="already finalized"):
            store.finalize("COMPLETED", shutdown_report=valid_sd)
        with pytest.raises(StorageError, match="already finalized"):
            store.checkpoint_shutdown(shutdown_report=valid_sd)
        disk = json.loads(store.status_path.read_text(encoding="utf-8"))
        assert disk["state"] == expected_state
        assert disk["error"] == err_msg

    # Explicit provisional checkpoint allows monotonic enrichment while forbidding downgrade.
    prov_store = RunStore.create_run(tmp_path / "prov_enrich", compiled, inv, plan)
    prov_store.commit_chunk(captured[0])
    assert (
        prov_store.checkpoint_provisional_status(
            "FAILED", shutdown_report=valid_sd, error="primary failure"
        )
        == "FAILED"
    )
    with pytest.raises(StorageError, match="Cannot downgrade|COMPLETED"):
        prov_store.checkpoint_provisional_status("ABORTED", shutdown_report=valid_sd)
    with pytest.raises(StorageError, match="Cannot downgrade"):
        prov_store.checkpoint_shutdown(shutdown_report=valid_sd)
    with pytest.raises(StorageError, match="provisional state"):
        prov_store.finalize("COMPLETED", shutdown_report=valid_sd)
    # Enrich with close_errors; seal via final finalize("FAILED", error=None) keeps primary error!
    assert (
        prov_store.checkpoint_provisional_status(
            "FAILED", shutdown_report=valid_sd, error=None, close_errors=("close failed",)
        )
        == "FAILED"
    )
    assert (
        prov_store.finalize(
            "FAILED", shutdown_report=valid_sd, error=None, close_errors=("close failed",)
        )
        == "FAILED"
    )
    disk_prov = json.loads(prov_store.status_path.read_text(encoding="utf-8"))
    assert disk_prov["state"] == "FAILED"
    assert disk_prov["error"] == "primary failure"
    assert disk_prov["close_errors"] == ["close failed"]
    with pytest.raises(StorageError, match="already finalized"):
        prov_store.finalize("COMPLETED", shutdown_report=valid_sd)


def test_derivative_csv_export_and_reader_preserve_hash_role_names(tmp_path):
    """Valid role names containing '#' export & re-read cleanly via pandas & read_derivative_csv."""
    from pyvar3.experiment.plan import ConstantBias
    from pyvar3.storage.exporters import read_derivative_csv

    plan = ExperimentPlan(
        name="hash_role_export",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Gate#1", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Gate#1", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Gate#1": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Gate#1": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend("MOCK::HASH_ROLE", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(plan, tmp_path / "run_root")

    exported = export_derivative_csv(res.run_dir, tmp_path / "hash_export.csv")
    df_comment = pd.read_csv(exported, comment="#")
    assert len(df_comment) == 3
    for expected_col in (
        "set_Gate#1_V",
        "reported_Gate#1_V",
        "meas_Gate#1_I_A",
        "status_Gate#1_I",
        "set_Return_V",
        "meas_Return_I_A",
    ):
        assert expected_col in df_comment.columns, df_comment.columns

    df_reader, meta = read_derivative_csv(exported)
    assert len(df_reader) == 3
    assert list(df_reader.columns) == list(df_comment.columns)
    assert meta["integrity_clean"] is True
    assert meta["state"] == "COMPLETED"


def test_run_store_post_replace_status_downgrade_guard_and_terminal_validation(
    tmp_path, monkeypatch
):
    from pyvar3.experiment.plan import ConstantBias
    from pyvar3.instruments.safety import _fsync_directory

    plan = ExperimentPlan(
        name="status_guard",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=3, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    inv = default_lab_e5270b_inventory()
    compiled = PlanCompiler.compile(plan, inv)
    valid_sd = ShutdownReport(confirmed_safe=True, reason="ok")

    # 1. finalize() rejects non-terminal "FINALIZING".
    st1 = RunStore.create_run(tmp_path / "r_nonterm", compiled, inv, plan)
    with pytest.raises(StorageError, match="Invalid terminal status"):
        st1.finalize("FINALIZING", shutdown_report=valid_sd)

    # 2. Aborted run with close_errors after checkpoint_shutdown -> "FAILED" (no downgrade).
    st2 = RunStore.create_run(tmp_path / "r_abort_close_err", compiled, inv, plan)
    assert (
        st2.checkpoint_shutdown(shutdown_report=valid_sd, close_errors=("VISA close failed",))
        == "FAILED"
    )
    assert (
        st2.finalize(
            "ABORTED",
            shutdown_report=valid_sd,
            error="User cancelled",
            close_errors=("VISA close failed",),
        )
        == "FAILED"
    )

    # 3. Post-replace fsync_dir failure still blocks downgrade; pre-replace failure restores state.
    import pyvar3.storage.run_store as rs_mod

    st3 = RunStore.create_run(tmp_path / "r_post_replace", compiled, inv, plan)
    real_fsync = _fsync_directory
    fail_on_status_sync = {"active": True}

    def _fail_post_replace(directory: Path) -> None:
        status_file = st3.run_dir / "status.json"
        if fail_on_status_sync["active"] and directory == st3.run_dir and status_file.exists():
            # status.json already exists before replace in RunStore.create_run(); fail only after
            # replace wrote "FAILED" to status.json!
            if json.loads(st3.status_path.read_text(encoding="utf-8")).get("state") == "FAILED":
                raise OSError(5, "injected post-replace dir sync failure")
        real_fsync(directory)

    monkeypatch.setattr(rs_mod, "_fsync_directory", _fail_post_replace)
    with pytest.raises(StorageError, match="injected post-replace dir sync failure"):
        st3.checkpoint_shutdown(shutdown_report=valid_sd, close_errors=("close err",))
    fail_on_status_sync["active"] = False
    with pytest.raises(StorageError, match="Cannot downgrade"):
        st3.checkpoint_shutdown(shutdown_report=valid_sd)
    with pytest.raises(StorageError, match="Cannot finalize COMPLETED"):
        st3.finalize("COMPLETED", shutdown_report=valid_sd)

    st4 = RunStore.create_run(tmp_path / "r_pre_replace", compiled, inv, plan)

    def _fail_pre_replace(*_args, **_kwargs):
        raise OSError(5, "injected pre-replace failure")

    monkeypatch.setattr(rs_mod, "_fsync_directory", real_fsync)
    monkeypatch.setattr(rs_mod.os, "replace", _fail_pre_replace)
    with pytest.raises(StorageError, match="injected pre-replace failure"):
        st4.finalize("FAILED", shutdown_report=valid_sd, error="boom")
    assert st4._provisional_state is None
    assert st4._finalized is False


def test_run_store_forensic_only_abort_chunk_and_timestamp_csv_tampering(tmp_path):
    plan = ExperimentPlan(
        name="forensic_and_ts",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=2, current_compliance_a=0.01
        ),
        outer_axes=(
            OuterVoltageAxis(role="Return", values_v=(0.0, 0.1), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    inv = default_lab_e5270b_inventory()
    compiled = PlanCompiler.compile(plan, inv)
    schema = compiled.execution_config.expected_schema
    raw0 = (
        "000DI+0.000000E+00,  WDv+0.000000E+00,"
        "000DI+2.000000E-04,  EDv+2.000000E-01\r\n"
    )
    parsed0 = parse_sweep_response(raw0, schema)
    assert parsed0.is_complete is True
    parsed1_forensic = parse_sweep_response("", schema)
    from dataclasses import replace as dc_replace

    parsed1_forensic = dc_replace(
        parsed1_forensic,
        is_complete=False,
        incomplete_reason="abort_readback_error",
        anomalies=("abort readback failed",),
    )

    from pyvar3.storage.dataframe import build_chunk_dataframe

    store = RunStore.create_run(tmp_path / "r_forensic", compiled, inv, plan)
    df0 = build_chunk_dataframe(
        chunk_id=0,
        curve=compiled.curves[0],
        compiled=compiled,
        parsed=parsed0,
        monotonic_s=1.25,
        timestamp_utc="2026-01-01T00:00:01+00:00",
    )
    df1 = build_chunk_dataframe(
        chunk_id=1,
        curve=compiled.curves[1],
        compiled=compiled,
        parsed=parsed1_forensic,
        monotonic_s=2.5,
        timestamp_utc="2026-01-01T00:00:02+00:00",
    )
    store.commit_chunk(
        SweepChunk(
            chunk_id=0,
            outer_coords={"Return": 0.0},
            constant_biases={},
            parsed=parsed0,
            dataframe=df0,
            started_utc="2026-01-01T00:00:00+00:00",
            completed_utc="2026-01-01T00:00:01+00:00",
            monotonic_s=1.25,
        )
    )
    store.commit_chunk(
        SweepChunk(
            chunk_id=1,
            outer_coords={"Return": 0.1},
            constant_biases={},
            parsed=parsed1_forensic,
            dataframe=df1,
            started_utc="2026-01-01T00:00:01+00:00",
            completed_utc="2026-01-01T00:00:02+00:00",
            monotonic_s=2.5,
        )
    )
    valid_sd = ShutdownReport(
        confirmed_safe=True,
        reason="aborted",
        steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
        lop_response="LOP00,00,00,00,00,00,00,00",
        wz_response="0",
        err_response="0,0,0,0",
    )
    store.finalize(
        "ABORTED",
        shutdown_report=valid_sd,
        error="aborted",
    )

    # Normal recovery skips forensic chunk 1 cleanly without spurious CSV/rebuild errors.
    rec_ok = RunStore.recover(store.run_dir)
    assert rec_ok.shutdown_verified is True
    assert rec_ok.integrity_errors == ("Chunk 1 marked incomplete (abort_readback_error)",)
    assert len(rec_ok.dataframe) == 2

    # Tampered forensic_only flag or invalid type in chunks.jsonl MUST be rejected.
    import shutil

    tamper_forensic_dir = tmp_path / "r_forensic_tamper"
    shutil.copytree(store.run_dir, tamper_forensic_dir)
    jlines = (
        (tamper_forensic_dir / "chunks.jsonl").read_bytes().decode("utf-8").splitlines()
    )
    rec0_bad = json.loads(jlines[0])
    rec0_bad["forensic_only"] = True  # invalid while row_count == 2 & is_complete == True
    (tamper_forensic_dir / "chunks.jsonl").write_bytes(
        (json.dumps(rec0_bad) + "\n" + jlines[1] + "\n").encode("utf-8")
    )
    rec_for_bad = RunStore.recover(tamper_forensic_dir)
    assert rec_for_bad.is_clean is False

    tamper_type_dir = tmp_path / "r_forensic_type"
    shutil.copytree(store.run_dir, tamper_type_dir)
    jlines2 = (tamper_type_dir / "chunks.jsonl").read_bytes().decode("utf-8").splitlines()
    rec1_bad = json.loads(jlines2[1])
    rec1_bad["forensic_only"] = "yes"
    (tamper_type_dir / "chunks.jsonl").write_bytes(
        (jlines2[0] + "\n" + json.dumps(rec1_bad) + "\n").encode("utf-8")
    )
    assert RunStore.recover(tamper_type_dir).is_clean is False

    # Tampering timestamp_utc or monotonic_s in data.csv (even with updated csv_sha256)
    # MUST be flagged against raw/journal truth by RunStore.recover().
    import hashlib

    def _rewrite_csv_and_hash(target_dir: Path, old: str, new: str) -> None:
        raw_bytes = (target_dir / "data.csv").read_bytes().replace(
            old.encode("utf-8"), new.encode("utf-8")
        )
        (target_dir / "data.csv").write_bytes(raw_bytes)
        data_slice = b"".join(raw_bytes.splitlines(keepends=True)[1:])
        jlines_cur = (target_dir / "chunks.jsonl").read_bytes().decode("utf-8").splitlines()
        r0 = json.loads(jlines_cur[0])
        r0["csv_sha256"] = hashlib.sha256(data_slice).hexdigest()
        (target_dir / "chunks.jsonl").write_bytes(
            (json.dumps(r0) + "\n" + jlines_cur[1] + "\n").encode("utf-8")
        )

    ts_tamper_dir = tmp_path / "r_ts_tamper"
    shutil.copytree(store.run_dir, ts_tamper_dir)
    _rewrite_csv_and_hash(
        ts_tamper_dir, "2026-01-01T00:00:01+00:00", "2026-01-01T09:00:00+00:00"
    )
    rec_ts_bad = RunStore.recover(ts_tamper_dir)
    assert rec_ts_bad.is_clean is False
    assert any("timestamp_utc" in e for e in rec_ts_bad.integrity_errors)

    mono_tamper_dir = tmp_path / "r_mono_tamper"
    shutil.copytree(store.run_dir, mono_tamper_dir)
    _rewrite_csv_and_hash(mono_tamper_dir, ",1.25,", ",9.99,")
    rec_mono_bad = RunStore.recover(mono_tamper_dir)
    assert rec_mono_bad.is_clean is False
    assert any("monotonic_s" in e for e in rec_mono_bad.integrity_errors)

    # Deleting data.csv STILL rebuilds chunk 0 cleanly while skipping forensic chunk 1.
    raw_only_dir = tmp_path / "r_raw_only"
    shutil.copytree(store.run_dir, raw_only_dir)
    (raw_only_dir / "data.csv").unlink()
    rec_raw = RunStore.recover(raw_only_dir)
    assert len(rec_raw.dataframe) == 2
    assert not any(
        "chunk 1" in e.lower() and e != "Chunk 1 marked incomplete (abort_readback_error)"
        for e in rec_raw.integrity_errors
    )

    # Finding 8: Forensic-only chunk tampered with nonzero row_count & matching CSV rows/hash
    # must NEVER leak rows via CSV fast path (with/without manifest or export_derivative_csv).
    from pyvar3.storage.exporters import export_derivative_csv

    for corrupt_manifest in (False, True):
        contradict_dir = tmp_path / f"r_forensic_contradict_{int(corrupt_manifest)}"
        shutil.copytree(store.run_dir, contradict_dir)
        csv_lines = (contradict_dir / "data.csv").read_bytes().splitlines(keepends=True)
        # Fabricate an explicit chunk_id=1 row appended to data.csv with matching csv_sha256.
        row_raw = csv_lines[2]
        line_ending = (
            b"\r\n"
            if row_raw.endswith(b"\r\n")
            else (b"\n" if row_raw.endswith(b"\n") else b"")
        )
        row_fields = next(csv.reader([row_raw.decode("utf-8").rstrip("\r\n")]))
        row_fields[0] = "1"
        row_fields[1] = "0"
        buf = io.StringIO()
        csv.writer(buf, lineterminator="").writerow(row_fields)
        row1_bytes = buf.getvalue().encode("utf-8") + line_ending
        assert next(csv.reader([row1_bytes.decode("utf-8")]))[0] == "1"
        (contradict_dir / "data.csv").write_bytes(b"".join(csv_lines) + row1_bytes)
        jlines_c = (contradict_dir / "chunks.jsonl").read_bytes().decode("utf-8").splitlines()
        r1_c = json.loads(jlines_c[1])
        r1_c["row_count"] = 1
        r1_c["csv_sha256"] = hashlib.sha256(row1_bytes).hexdigest()
        (contradict_dir / "chunks.jsonl").write_bytes(
            (jlines_c[0] + "\n" + json.dumps(r1_c) + "\n").encode("utf-8")
        )
        if corrupt_manifest:
            manifest_obj = json.loads(
                (contradict_dir / "manifest.json").read_bytes().decode("utf-8")
            )
            manifest_obj["effective_plan"] = "corrupt"
            (contradict_dir / "manifest.json").write_bytes(
                json.dumps(manifest_obj).encode("utf-8")
            )

        rec_c = RunStore.recover(contradict_dir)
        assert len(rec_c.dataframe) == 2
        assert list(rec_c.dataframe["chunk_id"]) == [0, 0]
        assert any("Forensic-only chunk 1" in e for e in rec_c.integrity_errors)

        out_csv = tmp_path / f"export_c_{int(corrupt_manifest)}.csv"
        export_derivative_csv(contradict_dir, out_csv)
        exported_lines = [
            ln
            for ln in out_csv.read_bytes().decode("utf-8").splitlines()
            if ln and not ln.startswith("#")
        ]
        assert len(exported_lines) == 3  # 1 CSV header + 2 chunk-0 rows (0 forensic rows)


def test_run_store_preserves_wire_raw_bytes_and_escalates_abort_close_errors(tmp_path):
    """Findings 5e & 5g: Store exact wire bytes and escalate aborted close_errors to FAILED."""
    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.exceptions import MeasurementAbortedError
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.instruments.capabilities import InstrumentFamily, default_lab_e5270b_inventory
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.instruments.flex_parser import parse_sweep_response
    from pyvar3.instruments.safety import CancellationToken, ShutdownReport
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.dataframe import build_chunk_dataframe

    plan = ExperimentPlan(
        name="raw_bytes_and_abort_close",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=2, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    inv = default_lab_e5270b_inventory()
    compiled = PlanCompiler.compile(plan, inv)
    wire_bytes = b"000DI+1.000000E-04,  EDv\xff+2.000000E-01\r\n"
    decoded_text = wire_bytes.decode("ascii", errors="replace")
    parsed = parse_sweep_response(
        decoded_text, compiled.execution_config.expected_schema, raw_bytes=wire_bytes
    )
    chunk = SweepChunk(
        chunk_id=0,
        outer_coords={},
        constant_biases={"Return": 0.0},
        parsed=parsed,
        dataframe=build_chunk_dataframe(
            0, compiled.curves[0], compiled, parsed,
            monotonic_s=0.5, timestamp_utc="2026-01-01T00:00:01+00:00",
        ),
        started_utc="2026-01-01T00:00:00+00:00",
        completed_utc="2026-01-01T00:00:01+00:00",
        monotonic_s=0.5,
    )
    store = RunStore.create_run(tmp_path / "raw_bytes_run", compiled, inv, plan)
    store.commit_chunk(chunk)
    sd_ok = ShutdownReport(
        confirmed_safe=True,
        reason="normal_completion",
        steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
        lop_response="LOP00,00,00,00,00,00,00,00",
        wz_response="0",
        err_response="0,0,0,0",
    )
    store.finalize("FAILED", shutdown_report=sd_ok, error="malformed raw chunk")
    saved_raw = (store.run_dir / "raw" / "chunk_000000.txt").read_bytes()
    assert saved_raw == wire_bytes
    rec_raw = RunStore.recover(store.run_dir)
    assert rec_raw.integrity_errors == ("Chunk 0 marked incomplete (protocol_anomaly)",)
    assert any("Malformed FLEX token" in a for a in rec_raw.committed_chunks[0]["anomalies"])

    # Finding 5g: Direct checkpoint_provisional_status("ABORTED", close_errors=...) -> FAILED.
    store2 = RunStore.create_run(tmp_path / "prov_close_err", compiled, inv, plan)
    st_prov = store2.checkpoint_provisional_status(
        "ABORTED",
        shutdown_report=sd_ok,
        error="Aborted (stop_after_curve)",
        close_errors=("VISA close failed",),
    )
    assert st_prov == "FAILED"
    assert store2.seal_provisional() == "FAILED"
    st_prov_disk = json.loads((store2.run_dir / "status.json").read_text(encoding="utf-8"))
    assert st_prov_disk["state"] == "FAILED"

    # End-to-end SweepEngine aborted run with close_errors publishes FAILED + close_errors.
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.05,
    )
    tr = MockVisaTransport(emu)
    tr.close = lambda: (_ for _ in ()).throw(RuntimeError("closeboom"))  # type: ignore[method-assign]
    tok = CancellationToken()

    def _abort_in_flight() -> None:
        tok.request_active_abort("abort with close error")

    plan2 = ExperimentPlan(
        name="abort_close_err",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=10, current_compliance_a=0.01
        ),
        outer_axes=(
            OuterVoltageAxis(role="Return", values_v=(0.0, 0.1), current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Return": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21, step_delay_s=0.02),
    )
    backend = E5270BBackend("MOCK::ABORT_CLOSE_ERR", transport_factory=lambda _r, _t: tr)
    with pytest.raises(MeasurementAbortedError) as exc_ab:
        SweepEngine(backend).run(
            plan2, tmp_path / "abort_close_run", cancel_token=tok, on_xe_in_flight=_abort_in_flight
        )
    assert exc_ab.value.close_errors
    st_ab = json.loads((exc_ab.value.run_dir / "status.json").read_text(encoding="utf-8"))
    assert st_ab["state"] == "FAILED"
    assert st_ab["close_errors"]
    assert "releasing the VISA resource failed" in st_ab["error"]


def test_review_6371276878_sealed_archive_immutability_and_peak_validation(tmp_path):
    """Verify Round 41 cross-instance RunStore immutability, ShutdownReport audit, and log peak."""
    import math

    from pyvar3.experiment.plan import ConstantBias
    from pyvar3.instruments.capabilities import (
        InstrumentFamily,
        MainframeInventory,
        SMUModuleType,
        SweepMode,
        build_slot_capability,
    )
    from pyvar3.instruments.safety import ShutdownReport
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator, ResistorDUT
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.run_store import (
        _build_recovery_spec,
        _validate_committed_chunks_against_spec,
        _validate_status_metadata,
    )

    # R2-3(a): New RunStore writer cannot target existing non-empty archive or overwrite chunks.
    plan = ExperimentPlan(
        name="sealed_immutability",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=2, current_compliance_a=0.01
        ),
        constant_biases=(
            ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
            max_abs_current_by_role={"Force": 0.02, "Return": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    captured: list = []
    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res = SweepEngine(
        E5270BBackend("MOCK::SEAL_IMMUT", transport_factory=lambda _r, _t: MockVisaTransport(emu))
    ).run(plan, tmp_path / "sealed_run", on_chunk=captured.append)
    assert res.final_state == "COMPLETED"
    assert len(captured) == 1

    with pytest.raises(StorageError, match="existing non-empty archive"):
        RunStore(res.run_dir, expected_chunks=1)

    # Defense-in-depth across two writer instances sharing an initially empty directory.
    inv = MainframeInventory(
        family=InstrumentFamily.E5270B,
        model="E5270B",
        firmware="REV",
        raw_idn="Agilent Technologies,E5270B,0,REV",
        raw_unt="",
        slots={
            4: build_slot_capability(4, SMUModuleType.E5287A),
            5: build_slot_capability(5, SMUModuleType.E5287A),
        },
        verified_via_discovery=True,
    )
    compiled = PlanCompiler.compile(plan, inv)
    store1 = RunStore.create_run(tmp_path / "shared_empty", compiled, inv, plan)
    store2 = object.__new__(RunStore)
    store2.run_dir = store1.run_dir
    store2.expected_chunks = store1.expected_chunks
    store2.manifest_path = store1.manifest_path
    store2.status_path = store1.status_path
    store2.chunks_path = store1.chunks_path
    store2.data_csv_path = store1.data_csv_path
    store2.raw_dir = store1.raw_dir
    store2._committed_ids = set()
    store2._committed_records = []
    store2._completed_chunks = 0
    store2._incomplete_chunks = 0
    store2._last_chunk_id = None
    store2._csv_columns = []
    store2._csv_columns_set = False
    store2._csv_header_written = False
    store2._finalized = False
    store2._completed_commit_state = "not_committed"
    store2._terminal_state = None
    store2._provisional_state = None
    store2._provisional_error = None
    store2._manifest_sha256 = None
    store2._recovery_spec = None

    store1.commit_chunk(captured[0])
    ok_sd = ShutdownReport(
        confirmed_safe=True,
        reason="ok",
        steps_executed=("IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
        lop_response="LOP00,00,00,00,00,00,00,00",
        wz_response="0",
        err_response="0,0,0,0",
        disconnect_verified=True,
    )
    assert store1.finalize("COMPLETED", shutdown_report=ok_sd) == "COMPLETED"
    orig_raw0 = (store1.run_dir / "raw" / "chunk_000000.txt").read_bytes()
    with pytest.raises(StorageError, match="archive status on disk is 'COMPLETED'"):
        store2.commit_chunk(captured[0])
    with pytest.raises(StorageError, match="already finalized as 'COMPLETED' on disk"):
        store2.finalize("FAILED", shutdown_report=ok_sd, error="late")
    assert (store1.run_dir / "raw" / "chunk_000000.txt").read_bytes() == orig_raw0
    assert RunStore.recover(store1.run_dir).is_clean is True

    # Verify RunStore status validator rejects confirmed_safe=True with disconnect_verified=False or
    # non-empty transition_errors.
    manifest_obj = json.loads(store1.manifest_path.read_text(encoding="utf-8"))
    rec_clean = RunStore.recover(store1.run_dir)
    bad_disc_status = dict(rec_clean.status)
    bad_disc_status["shutdown_report"] = {
        **rec_clean.status["shutdown_report"],
        "disconnect_verified": False,
    }
    assert any(
        "disconnect_verified=False" in e
        for e in _validate_status_metadata(
            manifest_obj, bad_disc_status, rec_clean.committed_chunks, 1
        )
    )
    bad_trans_status = dict(rec_clean.status)
    bad_trans_status["shutdown_report"] = {
        **rec_clean.status["shutdown_report"],
        "transition_errors": ["Shutdown ERR? nonzero codes: [124]"],
    }
    assert any(
        "transition_errors" in e
        for e in _validate_status_metadata(
            manifest_obj, bad_trans_status, rec_clean.committed_chunks, 1
        )
    )

    # R2-5: E5287A AUTO log sweep stopping at exact 5.0 V retains peak <= 5.0 V (250 uV DAC).
    log_axis = InnerSweepAxis(
        role="Force",
        start_v=1.0,
        stop_v=5.0,
        steps=2400,
        mode=SweepMode.LOG_SINGLE,
        source_range_code=0,
        current_compliance_a=0.02,
    )
    grid = log_axis.grid()
    assert grid[0] == 1.0
    assert grid[-1] == 5.0
    assert max(abs(v) for v in grid) <= 5.0

    # Also test _validate_committed_chunks_against_spec uses recorded schema.source_peak_v=5.0 even
    # if an unpinned grid ended at 10**log10(5.0) = 5.000000000000001.
    unpinned_last = 10.0 ** math.log10(5.0)
    assert unpinned_last > 5.0
    tiny_log_steps = 5
    plan_log = ExperimentPlan(
        name="log_5v_boundary",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force",
            start_v=4.9985,
            stop_v=5.0,
            steps=tiny_log_steps,
            mode=SweepMode.LOG_SINGLE,
            source_range_code=0,
            current_compliance_a=0.02,
        ),
        constant_biases=(
            ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.02),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 6.0, "Return": 6.0},
            max_abs_current_by_role={"Force": 0.05, "Return": 0.05},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    emu_log = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    res_log = SweepEngine(
        E5270BBackend(
            "MOCK::LOG_5V_BOUNDARY",
            transport_factory=lambda _r, _t: MockVisaTransport(emu_log),
        )
    ).run(plan_log, tmp_path / "log_5v_run")
    assert res_log.final_state == "COMPLETED"
    rec_log = RunStore.recover(res_log.run_dir)
    assert rec_log.is_clean is True

    # Confirm unpinned 5.000000000000001 in grid fails WITHOUT source_peak_v override, and passes
    # cleanly in _validate_committed_chunks_against_spec because source_peak_v == 5.0 is passed!
    m_log = json.loads((res_log.run_dir / "manifest.json").read_text(encoding="utf-8"))
    spec_log = _build_recovery_spec(m_log)
    perturbed_spec = (
        spec_log[0],
        (*spec_log[1][:-1], unpinned_last),
        spec_log[2],
        spec_log[3],
        spec_log[4],
    )
    df_p = rec_log.dataframe
    errs_with_peak = _validate_committed_chunks_against_spec(
        committed_records=rec_log.committed_chunks,
        spec=perturbed_spec,
        check_csv_rows=True,
        check_coords=False,
        check_raw_name=False,
    )
    assert not any("cannot be distinguished" in e for e in errs_with_peak)
    # Build dummy single check with parsed/build to keep imports used.
    assert len(df_p) == tiny_log_steps


def test_review_6371868258_late_abort_framing_and_point_valid_exports(tmp_path):
    """Verify Review #6371868258 Findings 7 (late-abort framing) & 8 (point-level validity)."""
    from dataclasses import replace

    from pyvar3.engine.sweep_engine import SweepEngine
    from pyvar3.experiment.compiler import PlanCompiler
    from pyvar3.experiment.plan import (
        AcquisitionSettings,
        ConstantBias,
        ExperimentPlan,
        InnerSweepAxis,
        ProtectionPolicy,
        TerminalMapping,
    )
    from pyvar3.instruments.capabilities import InstrumentFamily, default_lab_e5270b_inventory
    from pyvar3.instruments.e5270b import E5270BBackend
    from pyvar3.instruments.flex_parser import parse_sweep_response
    from pyvar3.instruments.safety import CancellationToken
    from pyvar3.sim.dut_models import ResistorDUT
    from pyvar3.sim.flex_emulator import FlexInstrumentEmulator
    from pyvar3.sim.transport import MockVisaTransport
    from pyvar3.storage.dataframe import build_chunk_dataframe
    from pyvar3.storage.exporters import export_derivative_csv, read_derivative_csv

    plan = ExperimentPlan(
        name="r42_store_check",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Return", slot=5, measure_current=False),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.4, steps=5, current_compliance_a=0.01
        ),
        constant_biases=(
            ConstantBias(role="Return", voltage_v=0.0, current_compliance_a=0.01),
        ),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 2.0, "Return": 2.0},
            max_abs_current_by_role={"Force": 0.05, "Return": 0.05},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )

    # 1. Finding 7: Complete FMT 21 frame ending in trailing comma during late abort salvage
    # commits and recovers cleanly without raw/live contradiction, while normal FMT 21 & COMPLETED
    # still forbid trailing commas.
    complete_comma_wire = (
        b"000DI+0.000000E+00,  WDv+0.000000E+00,"
        b"000DI+1.000000E-04,  WDv+1.000000E-01,"
        b"000DI+2.000000E-04,  WDv+2.000000E-01,"
        b"000DI+3.000000E-04,  WDv+3.000000E-01,"
        b"000DI+4.000000E-04,  EDv+4.000000E-01,"
    )
    compiled = PlanCompiler.compile(plan, default_lab_e5270b_inventory())
    schema = compiled.execution_config.expected_schema
    assert (
        parse_sweep_response(
            complete_comma_wire.decode("ascii"), schema, allow_abort_trailing_comma=False
        ).is_complete
        is False
    )

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
        step_delay_sim_s=0.02,
    )
    tr = MockVisaTransport(emu)
    tok = CancellationToken()
    orig_salvage = E5270BBackend._salvage_partial_buffer
    backend = E5270BBackend("MOCK::LATE_ABORT_COMMA", transport_factory=lambda _r, _t: tr)
    # Feed a complete FMT 21 frame carrying trailing comma when AB salvage runs.
    def _inject_complete_buffer(self_b, sch):
        emu.data_buffer.clear()
        emu.data_buffer.append(complete_comma_wire.decode("ascii"))
        return orig_salvage(self_b, sch)

    backend._salvage_partial_buffer = (  # type: ignore[method-assign]
        lambda sch: _inject_complete_buffer(backend, sch)
    )
    with pytest.raises(MeasurementAbortedError) as exc_abort:
        SweepEngine(backend).run(
            plan,
            tmp_path / "run_late_comma",
            cancel_token=tok,
            on_xe_in_flight=lambda: tok.request_active_abort("late complete frame comma"),
        )
    rec_comma = RunStore.recover(exc_abort.value.run_dir)
    assert rec_comma.status["state"] == "ABORTED"
    assert len(rec_comma.committed_chunks) == 1
    assert rec_comma.committed_chunks[0].get("abort_salvage_framing") is True
    assert len(rec_comma.dataframe) == 5
    assert rec_comma.integrity_errors == ()
    assert (exc_abort.value.run_dir / rec_comma.committed_chunks[0]["raw_file"]).read_bytes() == (
        complete_comma_wire
    )

    # COMPLETED finalization must still reject abort_salvage_framing=True chunks.
    store_comp = RunStore.create_run(
        tmp_path / "store_comp_reject", compiled, emu.inventory, plan
    )
    parsed_salvaged = parse_sweep_response(
        complete_comma_wire.decode("ascii"),
        schema,
        expected_nub=10,
        raw_bytes=complete_comma_wire,
        allow_abort_trailing_comma=True,
    )
    df_salvaged = build_chunk_dataframe(
        0, compiled.curves[0], compiled, parsed_salvaged, monotonic_s=0.1, timestamp_utc="T"
    )
    store_comp.commit_chunk(
        SweepChunk(
            chunk_id=0,
            outer_coords={},
            constant_biases={"Return": 0.0},
            parsed=parsed_salvaged,
            dataframe=df_salvaged,
            started_utc="T",
            completed_utc="T",
            monotonic_s=0.1,
        )
    )
    with pytest.raises(StorageError, match="abort salvage framing"):
        store_comp.finalize(
            "COMPLETED",
            shutdown_report=ShutdownReport(
                confirmed_safe=True,
                reason="test",
                steps_executed=("PRE_ZERO", "IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
                lop_response="LOP00,00,00,00,00,00,00,00",
                wz_response="0",
                err_response="0,0,0,0",
                disconnect_verified=True,
            ),
        )

    # 2. Finding 8: include_invalid=False filters by is_point_valid + valid_*, keeping valid
    # prefix points while excluding bad-source, wrong-grid, and bad-timestamp points.
    ts_plan = replace(
        plan,
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.3, steps=4, current_compliance_a=0.01
        ),
        acquisition=AcquisitionSettings(output_format=21, timestamps_enabled=True),
    )
    ts_comp = PlanCompiler.compile(ts_plan, default_lab_e5270b_inventory())
    ts_schema = ts_comp.execution_config.expected_schema
    ts_raw = (
        "000DT+0.001000E+00,000DI+0.000000E+00,  WDv+0.000000E+00,"  # pt 0: fully valid
        "000DT+0.002000E+00,000DI+1.000000E-04,  WDv+5.000000E-01,"  # pt 1: wrong grid 0.5 vs 0.1
        "132DT+0.003000E+00,000DI+2.000000E-04,  WDv+2.000000E-01"   # pt 2: bad timestamp status
    )
    parsed_ts = parse_sweep_response(ts_raw, ts_schema)
    assert parsed_ts.is_complete is False
    df_ts = build_chunk_dataframe(
        0, ts_comp.curves[0], ts_comp, parsed_ts, monotonic_s=0.1, timestamp_utc="T"
    )
    assert list(df_ts["is_chunk_complete"]) == [False, False, False]
    assert list(df_ts["valid_Force_I"]) == [True, True, True]
    assert list(df_ts["is_point_valid"]) == [True, False, False]

    store_pt = RunStore.create_run(
        tmp_path / "store_pt_valid", ts_comp, emu.inventory, ts_plan
    )
    store_pt.commit_chunk(
        SweepChunk(
            chunk_id=0,
            outer_coords={},
            constant_biases={"Return": 0.0},
            parsed=parsed_ts,
            dataframe=df_ts,
            started_utc="T",
            completed_utc="T",
            monotonic_s=0.1,
        )
    )
    store_pt.finalize(
        "ABORTED",
        shutdown_report=ShutdownReport(confirmed_safe=True, reason="abort"),
        error="aborted",
    )
    export_path = tmp_path / "filtered.csv"
    export_derivative_csv(store_pt.run_dir, export_path, include_invalid=False)
    exported_df, _meta = read_derivative_csv(export_path)
    assert list(exported_df["point_index"]) == [0]
    assert list(exported_df["is_point_valid"]) == [True]


def test_review_6387408395_legacy_export_restores_point_validity_from_raw(tmp_path):
    """Verify Finding 4c: legacy archives lacking is_point_valid restore it from raw chunks."""
    import hashlib

    from pyvar3.engine.sweep_engine import build_chunk_dataframe
    from pyvar3.experiment.plan import ConstantBias
    from pyvar3.storage.exporters import read_derivative_csv

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    ts_plan = ExperimentPlan(
        name="r43_legacy_pt_valid",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Sense", slot=5, measure_current=False, measure_voltage=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=0.01
        ),
        constant_biases=(ConstantBias(role="Sense", voltage_v=0.0, current_compliance_a=0.01),),
        protection=ProtectionPolicy(
            max_abs_voltage_by_role={"Force": 1.0, "Sense": 1.0},
            max_abs_current_by_role={"Force": 0.02, "Sense": 0.02},
        ),
        acquisition=AcquisitionSettings(output_format=21),
    )
    compiled = PlanCompiler.compile(ts_plan, default_lab_e5270b_inventory())
    schema = compiled.execution_config.expected_schema
    # Point 1 has source voltage 0.15 V instead of 0.1 V (strictly monotonic, yet
    # source_matches_expected=False -> invalid), while per-channel valid_* flags are all True.
    raw_wire = (
        "000DI+0.000000E+00,000EV+0.000000E+00,  WDv+0.000000E+00,"
        "000DI+1.000000E-04,000EV+0.000000E+00,  WDv+1.500000E-01,"
        "000DI+2.000000E-04,000EV+0.000000E+00,  EDv+2.000000E-01"
    )
    parsed = parse_sweep_response(raw_wire, schema, raw_bytes=raw_wire.encode("ascii"))
    df = build_chunk_dataframe(
        0, compiled.curves[0], compiled, parsed, monotonic_s=0.1, timestamp_utc="T"
    )
    assert list(df["is_point_valid"]) == [True, False, True]
    assert list(df["valid_Force_I"]) == [True, True, True]

    store = RunStore.create_run(tmp_path / "legacy_run", compiled, emu.inventory, ts_plan)
    store.commit_chunk(
        SweepChunk(
            chunk_id=0,
            outer_coords={},
            constant_biases={"Sense": 0.0},
            parsed=parsed,
            dataframe=df,
            started_utc="T",
            completed_utc="T",
            monotonic_s=0.1,
        )
    )
    store.finalize(
        "ABORTED",
        shutdown_report=ShutdownReport(
            confirmed_safe=True,
            reason="abort",
            steps_executed=("PRE_ZERO", "IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
            lop_response="LOP00,00,00,00,00,00,00,00",
            wz_response="0",
            err_response="0,0,0,0",
            disconnect_verified=True,
        ),
    )

    # Strip `is_point_valid` from stored data.csv and update its SHA-256 in chunks.jsonl
    # to simulate a legacy v2 archive written before the `is_point_valid` column existed.
    data_csv = store.run_dir / "data.csv"
    rows_in = list(csv.reader(io.StringIO(data_csv.read_text(encoding="utf-8"))))
    drop_idx = rows_in[0].index("is_point_valid")
    buf_out = io.StringIO()
    writer = csv.writer(buf_out, lineterminator="\n")
    for r in rows_in:
        writer.writerow([val for idx, val in enumerate(r) if idx != drop_idx])
    legacy_csv_bytes = buf_out.getvalue().encode("utf-8")
    data_csv.write_bytes(legacy_csv_bytes)
    new_csv_sha = hashlib.sha256(legacy_csv_bytes).hexdigest()

    chunks_jsonl = store.run_dir / "chunks.jsonl"
    rec_json = json.loads(chunks_jsonl.read_text(encoding="utf-8").strip())
    rec_json["csv_sha256"] = new_csv_sha
    chunks_jsonl.write_text(
        json.dumps(rec_json, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    rec_legacy = RunStore.recover(store.run_dir)
    assert rec_legacy.status_valid is True
    assert rec_legacy.manifest_valid is True
    assert rec_legacy.integrity_errors == ("Chunk 0 marked incomplete (source_grid_mismatch)",)
    assert "is_point_valid" not in rec_legacy.dataframe.columns

    out_filtered = tmp_path / "legacy_filtered.csv"
    export_derivative_csv(store.run_dir, out_filtered, include_invalid=False)
    filtered_df, _ = read_derivative_csv(out_filtered)
    assert "is_point_valid" not in filtered_df.columns
    assert list(filtered_df["point_index"]) == [0, 2]

    out_all = tmp_path / "legacy_all.csv"
    export_derivative_csv(store.run_dir, out_all, include_invalid=True)
    all_df, _ = read_derivative_csv(out_all)
    assert list(all_df["point_index"]) == [0, 1, 2]


def test_review_6394737227_mixed_legacy_archive_valid_only_export(tmp_path):
    """Verify Finding 3: mixed legacy + raw-rebuilt archives restore per-chunk validity."""
    import hashlib
    from dataclasses import replace

    from pyvar3.engine.sweep_engine import build_chunk_dataframe
    from pyvar3.storage.exporters import read_derivative_csv
    from pyvar3.storage.run_store import RecoveryReport, reconstruct_legacy_point_validity

    emu = FlexInstrumentEmulator(
        family=InstrumentFamily.E5270B,
        dut=ResistorDUT(slot_a=4, slot_b=5, resistance_ohm=1000.0),
    )
    plan_2c = ExperimentPlan(
        name="r44_mixed_legacy",
        instrument_family=InstrumentFamily.E5270B,
        terminals=(
            TerminalMapping(role="Force", slot=4, measure_current=True),
            TerminalMapping(role="Sense", slot=5, measure_current=False, measure_voltage=True),
        ),
        inner_sweep=InnerSweepAxis(
            role="Force", start_v=0.0, stop_v=0.2, steps=3, current_compliance_a=0.01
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
    inv = default_lab_e5270b_inventory()
    compiled = PlanCompiler.compile(plan_2c, inv)
    schema = compiled.execution_config.expected_schema

    # Chunk 0: point 1 has wrong source voltage (0.15 V vs 0.10 V -> is_point_valid=False) while
    # valid_* columns are all True. Chunk 1: all 3 points valid.
    raw0 = (
        "000DI+0.000000E+00,000EV+0.000000E+00,  WDv+0.000000E+00,"
        "000DI+1.000000E-04,000EV+0.000000E+00,  WDv+1.500000E-01,"
        "000DI+2.000000E-04,000EV+0.000000E+00,  EDv+2.000000E-01"
    )
    raw1 = (
        "000DI+0.000000E+00,000EV+1.000000E-01,  WDv+0.000000E+00,"
        "000DI+1.000000E-04,000EV+1.000000E-01,  WDv+1.000000E-01,"
        "000DI+2.000000E-04,000EV+1.000000E-01,  EDv+2.000000E-01"
    )
    parsed0 = parse_sweep_response(raw0, schema, raw_bytes=raw0.encode("ascii"))
    parsed1 = parse_sweep_response(raw1, schema, raw_bytes=raw1.encode("ascii"))
    df0 = build_chunk_dataframe(
        0, compiled.curves[0], compiled, parsed0, monotonic_s=0.1, timestamp_utc="T0"
    )
    df1 = build_chunk_dataframe(
        1, compiled.curves[1], compiled, parsed1, monotonic_s=0.2, timestamp_utc="T1"
    )

    store = RunStore.create_run(tmp_path / "mixed_legacy_run", compiled, emu.inventory, plan_2c)
    store.commit_chunk(
        SweepChunk(
            chunk_id=0,
            outer_coords={"Sense": 0.0},
            constant_biases={},
            parsed=parsed0,
            dataframe=df0,
            started_utc="T0",
            completed_utc="T0",
            monotonic_s=0.1,
        )
    )
    store.commit_chunk(
        SweepChunk(
            chunk_id=1,
            outer_coords={"Sense": 0.1},
            constant_biases={},
            parsed=parsed1,
            dataframe=df1,
            started_utc="T1",
            completed_utc="T1",
            monotonic_s=0.2,
        )
    )
    store.finalize(
        "ABORTED",
        shutdown_report=ShutdownReport(
            confirmed_safe=True,
            reason="abort",
            steps_executed=("PRE_ZERO", "IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
            lop_response="LOP00,00,00,00,00,00,00,00",
            wz_response="0",
            err_response="0,0,0,0",
            disconnect_verified=True,
        ),
    )

    # Convert data.csv to legacy format (no `is_point_valid` column), update chunk 0's csv_sha256,
    # and corrupt chunk 1's CSV bytes so RunStore.recover mixes chunk 0 (verified legacy CSV) and
    # chunk 1 (rebuilt from verified raw with `is_point_valid`).
    data_csv = store.run_dir / "data.csv"
    rows_in = list(csv.reader(io.StringIO(data_csv.read_text(encoding="utf-8"))))
    drop_idx = rows_in[0].index("is_point_valid")
    hdr_legacy = [v for i, v in enumerate(rows_in[0]) if i != drop_idx]
    c0_rows = [[v for i, v in enumerate(r) if i != drop_idx] for r in rows_in[1:4]]
    c1_rows = [[v for i, v in enumerate(r) if i != drop_idx] for r in rows_in[4:7]]

    def _csv_bytes(rows: list[list[str]]) -> bytes:
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rows)
        return buf.getvalue().encode("utf-8")

    hdr_b = _csv_bytes([hdr_legacy])
    c0_b = _csv_bytes(c0_rows)
    corrupt_c1_rows = [list(r) for r in c1_rows]
    corrupt_c1_rows[0][0] = "99"  # Force chunk 1 CSV mismatch -> raw fallback
    c1_b = _csv_bytes(corrupt_c1_rows)
    data_csv.write_bytes(hdr_b + c0_b + c1_b)

    chunks_jsonl = store.run_dir / "chunks.jsonl"
    raw_lines = chunks_jsonl.read_text(encoding="utf-8").splitlines()
    recs = [json.loads(line) for line in raw_lines if line]
    recs[0]["csv_sha256"] = hashlib.sha256(hdr_b + c0_b).hexdigest()
    chunks_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
    )

    # Case A: Chunk 0 verified legacy CSV + verified raw; Chunk 1 raw-rebuilt with is_point_valid.
    rec_mixed = RunStore.recover(store.run_dir)
    assert len(rec_mixed.dataframe) == 6
    assert "is_point_valid" in rec_mixed.dataframe.columns
    assert not rec_mixed.dataframe["is_point_valid"].isna().any()

    out_a = tmp_path / "mixed_a_valid.csv"
    export_derivative_csv(store.run_dir, out_a, include_invalid=False)
    df_a, _ = read_derivative_csv(out_a)
    pairs_a = list(zip(df_a["chunk_id"].tolist(), df_a["point_index"].tolist()))
    assert pairs_a == [(0, 0), (0, 2), (1, 0), (1, 1), (1, 2)]

    # Case B: Simulate an unbackfilled mixed RecoveryReport where chunk 0 has NaN in
    # `is_point_valid` (both with verified raw available AND with raw removed).
    mixed_nan_df = rec_mixed.dataframe.copy()
    mixed_nan_df["is_point_valid"] = mixed_nan_df["is_point_valid"].astype(object)
    mixed_nan_df.loc[mixed_nan_df["chunk_id"] == 0, "is_point_valid"] = float("nan")
    mixed_nan_df.loc[
        (mixed_nan_df["chunk_id"] == 1) & (mixed_nan_df["point_index"] == 1),
        "is_point_valid",
    ] = False
    rep_with_raw = replace(
        rec_mixed,
        dataframe=mixed_nan_df,
        legacy_chunks_without_point_valid=frozenset({0}),
    )
    series_with_raw = reconstruct_legacy_point_validity(rep_with_raw)
    assert series_with_raw is not None
    assert series_with_raw.tolist() == [True, False, True, True, False, True]

    # Now remove chunk 0's raw file so RunStore.recover creates genuine NaN for chunk 0 while
    # chunk 1 rebuilds `is_point_valid` from raw; strict valid-only export must keep unverifiable
    # chunk 0 points OUT (pd.NA), while include_invalid=True retains all rows and
    # allow_unverified_legacy_validity=True explicitly opts into legacy compatibility filtering.
    raw0_path = store.run_dir / recs[0]["raw_file"]
    raw0_bytes = raw0_path.read_bytes()
    raw0_path.unlink()
    rec_missing_raw = RunStore.recover(store.run_dir)
    assert 0 in rec_missing_raw.legacy_chunks_without_point_valid
    assert rec_missing_raw.dataframe.loc[
        rec_missing_raw.dataframe["chunk_id"] == 0, "is_point_valid"
    ].isna().all()
    series_missing = reconstruct_legacy_point_validity(rec_missing_raw)
    assert series_missing is not None
    assert str(series_missing.dtype) == "boolean"
    assert all(pd.isna(series_missing.iloc[i]) for i in range(3))
    assert series_missing.iloc[3:].tolist() == [True, True, True]

    out_b = tmp_path / "mixed_b_valid.csv"
    export_derivative_csv(store.run_dir, out_b, include_invalid=False)
    df_b, _ = read_derivative_csv(out_b)
    pairs_b = list(zip(df_b["chunk_id"].tolist(), df_b["point_index"].tolist()))
    assert pairs_b == [(1, 0), (1, 1), (1, 2)]

    out_b_all = tmp_path / "mixed_b_all.csv"
    export_derivative_csv(store.run_dir, out_b_all, include_invalid=True)
    df_b_all, _ = read_derivative_csv(out_b_all)
    pairs_b_all = list(zip(df_b_all["chunk_id"].tolist(), df_b_all["point_index"].tolist()))
    assert pairs_b_all == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]

    out_b_legacy = tmp_path / "mixed_b_legacy_compat.csv"
    export_derivative_csv(
        store.run_dir,
        out_b_legacy,
        include_invalid=False,
        allow_unverified_legacy_validity=True,
    )
    df_b_leg, _ = read_derivative_csv(out_b_legacy)
    pairs_b_leg = list(zip(df_b_leg["chunk_id"].tolist(), df_b_leg["point_index"].tolist()))
    assert pairs_b_leg == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]

    # Case C: Modern chunk (not in legacy_chunks_without_point_valid) with missing raw and NaN in
    # `is_point_valid` drops corrupt NaN rows even if allow_unverified_legacy_validity=True.
    raw0_path.write_bytes(raw0_bytes)
    modern_nan_rep = RecoveryReport(
        run_dir=store.run_dir,
        manifest=rec_mixed.manifest,
        status=rec_mixed.status,
        committed_chunks=tuple(r for r in rec_mixed.committed_chunks if r["chunk_id"] == 1),
        dataframe=mixed_nan_df,
        integrity_errors=(),
        status_valid=True,
        manifest_valid=True,
        shutdown_verified=True,
        legacy_chunks_without_point_valid=frozenset(),
    )
    series_modern_nan = reconstruct_legacy_point_validity(modern_nan_rep)
    assert series_modern_nan is not None
    assert series_modern_nan.tolist() == [False, False, False, True, False, True]
    assert series_modern_nan.fillna(True).astype(bool).tolist() == [
        False,
        False,
        False,
        True,
        False,
        True,
    ]

    # Case D: Pure legacy archive (no `is_point_valid` column anywhere) whose raw file is lost
    # treats all rows as unknown (pd.NA) and excludes them from strict valid-only export unless
    # allow_unverified_legacy_validity=True or include_invalid=True is requested.
    pure_store = RunStore.create_run(tmp_path / "pure_legacy_run", compiled, emu.inventory, plan_2c)
    pure_store.commit_chunk(
        SweepChunk(
            chunk_id=0,
            outer_coords={"Sense": 0.0},
            constant_biases={},
            parsed=parsed0,
            dataframe=df0,
            started_utc="T0",
            completed_utc="T0",
            monotonic_s=0.1,
        )
    )
    pure_store.finalize(
        "ABORTED",
        shutdown_report=ShutdownReport(
            confirmed_safe=True,
            reason="abort",
            steps_executed=("PRE_ZERO", "IN", "CL", "CM 0", "LOP?", "WZ?", "ERR?"),
            lop_response="LOP00,00,00,00,00,00,00,00",
            wz_response="0",
            err_response="0,0,0,0",
            disconnect_verified=True,
        ),
    )
    pure_csv_b = _csv_bytes([hdr_legacy, *c0_rows])
    (pure_store.run_dir / "data.csv").write_bytes(pure_csv_b)
    pure_chunks = pure_store.run_dir / "chunks.jsonl"
    pure_rec = json.loads(pure_chunks.read_text(encoding="utf-8").strip())
    pure_rec["csv_sha256"] = hashlib.sha256(pure_csv_b).hexdigest()
    pure_chunks.write_text(json.dumps(pure_rec, ensure_ascii=False) + "\n", encoding="utf-8")
    (pure_store.run_dir / pure_rec["raw_file"]).unlink()

    rec_pure = RunStore.recover(pure_store.run_dir)
    assert "is_point_valid" not in rec_pure.dataframe.columns
    series_pure = reconstruct_legacy_point_validity(rec_pure)
    assert series_pure is not None
    assert all(pd.isna(v) for v in series_pure.tolist())

    out_pure_strict = tmp_path / "pure_strict.csv"
    export_derivative_csv(pure_store.run_dir, out_pure_strict, include_invalid=False)
    df_pure_strict, _ = read_derivative_csv(out_pure_strict)
    assert df_pure_strict.empty

    out_pure_all = tmp_path / "pure_all.csv"
    export_derivative_csv(pure_store.run_dir, out_pure_all, include_invalid=True)
    df_pure_all, _ = read_derivative_csv(out_pure_all)
    assert list(df_pure_all["point_index"]) == [0, 1, 2]

    out_pure_compat = tmp_path / "pure_compat.csv"
    export_derivative_csv(
        pure_store.run_dir,
        out_pure_compat,
        include_invalid=False,
        allow_unverified_legacy_validity=True,
    )
    df_pure_compat, _ = read_derivative_csv(out_pure_compat)
    assert list(df_pure_compat["point_index"]) == [0, 1, 2]
