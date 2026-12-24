"""Qt-free tests for explicit-mapping historical CSV import (zero positional guessing)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pyvar3.storage.legacy_import import (
    LegacyAxisRoleMapping,
    LegacyCsvColumnMapping,
    import_legacy_csv,
    inspect_legacy_csv,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_inspect_legacy_csv_returns_raw_headers_without_guessing() -> None:
    insp = inspect_legacy_csv(FIXTURES / "legacy_semantic.csv")
    assert insp.columns == ("Gate_V", "Sub_V", "Drain_V", "Drain_I", "Gate_I")
    assert insp.row_count == 8
    assert len(insp.sample_rows) == 5
    assert insp.comment_lines == ("# Legacy semantic CSV fixture (synthetic, anonymized)",)


def test_import_legacy_semantic_csv_explicit_mapping_and_honest_provenance() -> None:
    mapping = LegacyCsvColumnMapping(
        mappings=(
            LegacyAxisRoleMapping("Gate_V", "Gate", "set_voltage"),
            LegacyAxisRoleMapping("Drain_V", "Drain", "set_voltage"),
            LegacyAxisRoleMapping("Sub_V", "Bulk", "set_voltage"),
            LegacyAxisRoleMapping("Drain_I", "Drain", "current"),
            LegacyAxisRoleMapping("Gate_I", "Gate", "current"),
        ),
        inner_role="Gate",
        outer_roles=("Drain",),
        constant_roles=("Bulk",),
        split_on_direction_change=True,
    )
    res = import_legacy_csv(FIXTURES / "legacy_semantic.csv", mapping)
    assert res.metadata["provenance"] == "legacy_csv_import"
    assert res.metadata["legacy_status_unknown"] is True
    df = res.dataframe
    assert "set_Gate_V" in df.columns
    assert "meas_Drain_I_A" in df.columns
    assert (df["status_Drain_I"] == "UNKNOWN").all()
    assert (~df["valid_Drain_I"]).all()
    assert (~df["is_point_valid"]).all()
    # Chunk 0: Drain=0.05 fwd (3 pts), Chunk 1: Drain=0.05 rev (2 pts), Chunk 2: Drain=1.0 (3 pts)
    assert list(df["chunk_id"].unique()) == [0, 1, 2]
    assert list(df[df["chunk_id"] == 0]["sweep_branch"].unique()) == ["forward"]
    assert list(df[df["chunk_id"] == 1]["sweep_branch"].unique()) == ["reverse"]
    assert list(df[df["chunk_id"] == 2]["sweep_branch"].unique()) == ["single"]
    assert len(df) == 8


def test_import_quarantines_flex_overflow_sentinel_before_scaling(tmp_path: Path) -> None:
    csv_path = tmp_path / "sentinel.csv"
    csv_path.write_text(
        "Gate_V,Drain_I\n0.0,1.0e-9\n0.5,199.999E+99\n1.0,-199.999E+99\n",
        encoding="utf-8",
    )
    mapping = LegacyCsvColumnMapping(
        mappings=(
            LegacyAxisRoleMapping("Gate_V", "Gate", "set_voltage"),
            LegacyAxisRoleMapping("Drain_I", "Drain", "current", unit_scale=1e-3),
        ),
        inner_role="Gate",
    )
    res = import_legacy_csv(csv_path, mapping)
    assert math.isclose(float(res.dataframe["meas_Drain_I_A"].iloc[0]), 1e-12, rel_tol=1e-9)
    assert math.isnan(float(res.dataframe["meas_Drain_I_A"].iloc[1]))
    assert math.isnan(float(res.dataframe["meas_Drain_I_A"].iloc[2]))
    assert any("sentinel" in w.lower() for w in res.warnings)


def test_import_legacy_raw_channels_handles_non_numeric_as_nan() -> None:
    mapping = LegacyCsvColumnMapping(
        mappings=(
            LegacyAxisRoleMapping("A_V", "Gate", "set_voltage"),
            LegacyAxisRoleMapping("B_V", "Drain", "set_voltage"),
            LegacyAxisRoleMapping("C_V", "Source", "set_voltage"),
            LegacyAxisRoleMapping("A_I", "Drain", "current"),
            LegacyAxisRoleMapping("B_I", "Gate", "current"),
        ),
        inner_role="Gate",
        outer_roles=("Drain",),
        constant_roles=("Source",),
        split_on_direction_change=False,
    )
    res = import_legacy_csv(FIXTURES / "legacy_raw_channels.csv", mapping)
    assert math.isnan(float(res.dataframe["meas_Gate_I_A"].iloc[2]))
    assert any("non-numeric" in w for w in res.warnings)
    assert (res.dataframe["meas_Drain_I_A"] < 0).all()


def test_import_rejects_ambiguous_or_incomplete_mappings() -> None:
    path = FIXTURES / "legacy_semantic.csv"

    # Missing inner set_voltage mapping
    with pytest.raises(ValueError, match="inner_role"):
        import_legacy_csv(
            path,
            LegacyCsvColumnMapping(
                mappings=(LegacyAxisRoleMapping("Drain_I", "Drain", "current"),),
                inner_role="Gate",
            ),
        )

    # Duplicate source column
    with pytest.raises(ValueError, match="mapped more than once"):
        import_legacy_csv(
            path,
            LegacyCsvColumnMapping(
                mappings=(
                    LegacyAxisRoleMapping("Gate_V", "Gate", "set_voltage"),
                    LegacyAxisRoleMapping("Gate_V", "Drain", "set_voltage"),
                    LegacyAxisRoleMapping("Drain_I", "Drain", "current"),
                ),
                inner_role="Gate",
            ),
        )

    # Unknown column
    with pytest.raises(ValueError, match="does not exist"):
        import_legacy_csv(
            path,
            LegacyCsvColumnMapping(
                mappings=(
                    LegacyAxisRoleMapping("NoSuchCol", "Gate", "set_voltage"),
                    LegacyAxisRoleMapping("Drain_I", "Drain", "current"),
                ),
                inner_role="Gate",
            ),
        )

    # Invalid scale
    with pytest.raises(ValueError, match="unit_scale"):
        LegacyAxisRoleMapping("Gate_V", "Gate", "set_voltage", unit_scale=0.0)


def test_import_branch_metadata_unsplit_plateau_and_multi_reversal(tmp_path: Path) -> None:
    from pyvar3.gui.plot_data import build_plot_series

    # Unsplit mode MUST omit sweep_branch so plotting can still split double sweeps.
    unsplit = import_legacy_csv(
        FIXTURES / "legacy_semantic.csv",
        LegacyCsvColumnMapping(
            mappings=(
                LegacyAxisRoleMapping("Gate_V", "Gate", "set_voltage"),
                LegacyAxisRoleMapping("Drain_V", "Drain", "set_voltage"),
                LegacyAxisRoleMapping("Drain_I", "Drain", "current"),
            ),
            inner_role="Gate",
            outer_roles=("Drain",),
            split_on_direction_change=False,
        ),
    )
    assert "sweep_branch" not in unsplit.dataframe.columns
    series_u = build_plot_series(
        unsplit.dataframe,
        x_col="set_Gate_V",
        y_col="meas_Drain_I_A",
        separate_branches=True,
        include_legacy_unknown=True,
    )
    assert [s.branch for s in series_u] == ["forward", "reverse", "single"]

    # Repeated turnaround [0,.5,1,1,.5,0] -> exact 3 fwd / 3 rev with zero duplicates.
    p_plat = tmp_path / "plateau.csv"
    p_plat.write_text(
        "Gate_V,Drain_I\n0.0,1e-9\n0.5,1e-6\n1.0,1e-3\n1.0,9e-4\n0.5,8e-7\n0.0,1e-9\n",
        encoding="utf-8",
    )
    res_plat = import_legacy_csv(
        p_plat,
        LegacyCsvColumnMapping(
            mappings=(
                LegacyAxisRoleMapping("Gate_V", "Gate", "set_voltage"),
                LegacyAxisRoleMapping("Drain_I", "Drain", "current"),
            ),
            inner_role="Gate",
            split_on_direction_change=True,
        ),
    )
    assert [
        (int(cid), list(grp["sweep_branch"].unique())[0], len(grp))
        for cid, grp in res_plat.dataframe.groupby("chunk_id", sort=True)
    ] == [(0, "forward", 3), (1, "reverse", 3)]

    # Multi-reversal [0,1,0,1,0] -> alternating fwd / rev / fwd / rev.
    p_osc = tmp_path / "osc.csv"
    p_osc.write_text(
        "Gate_V,Drain_I\n0,1e-9\n1,1e-5\n0,1e-9\n1,1e-5\n0,1e-9\n",
        encoding="utf-8",
    )
    res_osc = import_legacy_csv(
        p_osc,
        LegacyCsvColumnMapping(
            mappings=(
                LegacyAxisRoleMapping("Gate_V", "Gate", "set_voltage"),
                LegacyAxisRoleMapping("Drain_I", "Drain", "current"),
            ),
            inner_role="Gate",
            split_on_direction_change=True,
        ),
    )
    assert [
        list(grp["sweep_branch"].unique())[0]
        for _cid, grp in res_osc.dataframe.groupby("chunk_id", sort=True)
    ] == ["forward", "reverse", "forward", "reverse"]
