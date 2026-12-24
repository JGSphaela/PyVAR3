"""Qt-free unit tests for versioned MeasurementProfile validation, migration, and atomic save."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pyvar3.exceptions import PlanValidationError, StorageError
from pyvar3.experiment.compiler import PlanCompiler
from pyvar3.experiment.plan import ExperimentPlan
from pyvar3.experiment.profiles import (
    PROFILE_SCHEMA_VERSION,
    MeasurementProfile,
    UiPlotPreferences,
    list_builtin_plan_paths,
    migrate_profile_dict,
)
from pyvar3.instruments.capabilities import default_lab_e5270b_inventory


def _sample_plan() -> ExperimentPlan:
    plan_path = next(p for p in list_builtin_plan_paths() if p.name == "e5270b_nmos_idvg.json")
    return ExperimentPlan.from_json_file(plan_path)


def test_profile_roundtrip_atomic_save_and_cli_parity(tmp_path: Path) -> None:
    plan = _sample_plan()
    profile = MeasurementProfile(
        name="nmos_idvg_default",
        description="180 nm NMOS baseline",
        tags=("nmos", "e5270b"),
        plan=plan,
        ui_preferences=UiPlotPreferences(
            y_mode="abs_log",
            x_axis="set_Gate_V",
            y_axis="meas_Drain_I_A",
            show_compliance_markers=True,
            show_invalid_markers=True,
            separate_branches=True,
        ),
    )
    out = tmp_path / "profiles" / "nmos.json"
    profile.save_json_atomic(out)
    assert out.is_file()
    raw_text = out.read_text(encoding="utf-8")
    raw_obj = json.loads(raw_text)
    assert raw_obj["profile_schema_version"] == PROFILE_SCHEMA_VERSION
    assert "output_filename" not in raw_obj
    assert "output_path" not in raw_obj
    assert "out_dir" not in raw_obj

    loaded = MeasurementProfile.from_json_file(out)
    assert loaded.name == profile.name
    assert loaded.description == profile.description
    assert loaded.tags == profile.tags
    assert loaded.ui_preferences == profile.ui_preferences

    # Verify identical PlanCompiler output between raw CLI plan and profile.plan.
    inv = default_lab_e5270b_inventory(verified_via_discovery=False)
    assert PlanCompiler.compile(loaded.plan, inv).to_dict() == PlanCompiler.compile(
        plan, inv
    ).to_dict()


def test_profile_rejects_duplicate_unknown_missing_and_output_keys() -> None:
    plan = _sample_plan()
    base = MeasurementProfile(name="p", plan=plan).to_dict()

    with pytest.raises(PlanValidationError, match="Duplicate JSON key"):
        MeasurementProfile.from_json('{"name": "a", "name": "b"}')

    for bad_key in ("output_filename", "output_path", "out_dir", "unexpected_field"):
        d = dict(base)
        d[bad_key] = "x"
        with pytest.raises(PlanValidationError):
            MeasurementProfile.from_dict(d)

    for missing_key in ("profile_schema_version", "name", "description", "tags", "ui_preferences"):
        d = dict(base)
        d.pop(missing_key)
        with pytest.raises(PlanValidationError, match="missing required"):
            MeasurementProfile.from_dict(d)

    bad_ver = dict(base)
    bad_ver["profile_schema_version"] = 99
    with pytest.raises(PlanValidationError, match="Unsupported profile_schema_version"):
        MeasurementProfile.from_dict(bad_ver)

    bad_prefs = dict(base)
    bad_prefs["ui_preferences"] = {
        "y_mode": "db_magic",
        "x_axis": None,
        "y_axis": None,
        "show_compliance_markers": True,
        "show_invalid_markers": True,
        "separate_branches": True,
    }
    with pytest.raises(PlanValidationError, match="y_mode"):
        MeasurementProfile.from_dict(bad_prefs)


def test_profile_explicit_migration_and_v1_rejection() -> None:
    plan_dict = _sample_plan().to_dict()
    migrated = migrate_profile_dict(plan_dict)
    assert migrated.source_kind == "experiment_plan_v2"
    assert migrated.profile.plan.name == plan_dict["name"]
    assert migrated.changes

    with_output = dict(plan_dict)
    with_output["output_filename"] = "should_not_persist.csv"
    with pytest.raises(PlanValidationError, match="output_filename"):
        migrate_profile_dict(with_output)
    stripped = migrate_profile_dict(with_output, drop_output_path_keys=True)
    assert any("output_filename" in c for c in stripped.changes)

    with pytest.raises(PlanValidationError, match="Cannot auto-migrate"):
        migrate_profile_dict({"schema_version": 1, "name": "legacy"})


def test_profile_save_rejects_directory_destination(tmp_path: Path) -> None:
    profile = MeasurementProfile(name="p", plan=_sample_plan())
    with pytest.raises(StorageError, match="directory"):
        profile.save_json_atomic(tmp_path)
