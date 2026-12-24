"""Versioned measurement profiles with strict validation, explicit migration, and atomic save."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pyvar3.exceptions import PlanValidationError, StorageError
from pyvar3.experiment.plan import (
    EXPERIMENT_SCHEMA_VERSION,
    ExperimentPlan,
    reject_duplicate_json_keys,
)
from pyvar3.storage.run_store import _atomic_write_text

PROFILE_SCHEMA_VERSION = 1

_PROFILE_ALLOWED_KEYS = frozenset(
    {
        "profile_schema_version",
        "name",
        "description",
        "tags",
        "plan",
        "ui_preferences",
        "created_utc",
        "updated_utc",
    }
)
_PROFILE_REQUIRED_KEYS = frozenset(
    {
        "profile_schema_version",
        "name",
        "description",
        "tags",
        "plan",
        "ui_preferences",
    }
)
_FORBIDDEN_OUTPUT_KEYS = frozenset(
    {
        "output_filename",
        "default_output_filename",
        "output_path",
        "out_dir",
        "output_dir",
        "save_path",
    }
)
_UI_PREFS_ALLOWED_KEYS = frozenset(
    {
        "y_mode",
        "x_axis",
        "y_axis",
        "show_compliance_markers",
        "show_invalid_markers",
        "separate_branches",
    }
)
_UI_PREFS_REQUIRED_KEYS = frozenset(
    {
        "y_mode",
        "x_axis",
        "y_axis",
        "show_compliance_markers",
        "show_invalid_markers",
        "separate_branches",
    }
)

YMode = Literal["linear", "abs_log"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _reject_unknown_keys(
    raw: dict[str, Any], allowed: frozenset[str], context: str
) -> None:
    forbidden = sorted(k for k in raw if k in _FORBIDDEN_OUTPUT_KEYS)
    if forbidden:
        raise PlanValidationError(
            [
                f"{context} must not persist reusable output path/filename keys: "
                f"{', '.join(forbidden)}"
            ]
        )
    unknown = sorted(k for k in raw if k not in allowed)
    if unknown:
        raise PlanValidationError([f"Unknown key(s) in {context}: {', '.join(unknown)}"])


def _req_str(raw: dict[str, Any], key: str, context: str, *, allow_empty: bool = False) -> str:
    if key not in raw:
        raise PlanValidationError([f"{context} missing required field '{key}'"])
    val = raw[key]
    if not isinstance(val, str):
        raise PlanValidationError([f"{context}.{key} must be a string, got {type(val).__name__}"])
    if not allow_empty and not val.strip():
        raise PlanValidationError([f"{context}.{key} must be a non-empty string"])
    return val


def _opt_str(raw: dict[str, Any], key: str, context: str) -> str | None:
    val = raw.get(key)
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise PlanValidationError([f"{context}.{key} must be a non-empty string or null"])
    return val


def _req_bool(raw: dict[str, Any], key: str, context: str) -> bool:
    if key not in raw:
        raise PlanValidationError([f"{context} missing required field '{key}'"])
    val = raw[key]
    if not isinstance(val, bool):
        raise PlanValidationError([f"{context}.{key} must be a bool, got {type(val).__name__}"])
    return val


@dataclass(frozen=True)
class UiPlotPreferences:
    """Display-only plot preferences persisted inside a MeasurementProfile."""

    y_mode: YMode = "linear"
    x_axis: str | None = None
    y_axis: str | None = None
    show_compliance_markers: bool = True
    show_invalid_markers: bool = True
    separate_branches: bool = True

    def __post_init__(self) -> None:
        if self.y_mode not in ("linear", "abs_log"):
            raise PlanValidationError(
                [f"ui_preferences.y_mode must be 'linear' or 'abs_log', got {self.y_mode!r}"]
            )
        for field_name in ("x_axis", "y_axis"):
            val = getattr(self, field_name)
            if val is not None and (not isinstance(val, str) or not val.strip()):
                raise PlanValidationError(
                    [f"ui_preferences.{field_name} must be a non-empty string or null"]
                )
        for field_name in (
            "show_compliance_markers",
            "show_invalid_markers",
            "separate_branches",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise PlanValidationError([f"ui_preferences.{field_name} must be a bool"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "y_mode": self.y_mode,
            "x_axis": self.x_axis,
            "y_axis": self.y_axis,
            "show_compliance_markers": self.show_compliance_markers,
            "show_invalid_markers": self.show_invalid_markers,
            "separate_branches": self.separate_branches,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> UiPlotPreferences:
        if not isinstance(raw, dict):
            raise PlanValidationError(
                [f"profile.ui_preferences must be an object, got {type(raw).__name__}"]
            )
        _reject_unknown_keys(raw, _UI_PREFS_ALLOWED_KEYS, "profile.ui_preferences")
        missing = sorted(k for k in _UI_PREFS_REQUIRED_KEYS if k not in raw)
        if missing:
            raise PlanValidationError(
                [f"profile.ui_preferences missing required field(s): {', '.join(missing)}"]
            )
        y_mode = raw["y_mode"]
        if y_mode not in ("linear", "abs_log"):
            raise PlanValidationError(
                [f"profile.ui_preferences.y_mode must be 'linear' or 'abs_log', got {y_mode!r}"]
            )
        return cls(
            y_mode=y_mode,
            x_axis=_opt_str(raw, "x_axis", "profile.ui_preferences"),
            y_axis=_opt_str(raw, "y_axis", "profile.ui_preferences"),
            show_compliance_markers=_req_bool(
                raw, "show_compliance_markers", "profile.ui_preferences"
            ),
            show_invalid_markers=_req_bool(raw, "show_invalid_markers", "profile.ui_preferences"),
            separate_branches=_req_bool(raw, "separate_branches", "profile.ui_preferences"),
        )


@dataclass(frozen=True)
class MeasurementProfile:
    """Versioned, reusable measurement profile wrapping an ExperimentPlan (no output path)."""

    name: str
    plan: ExperimentPlan
    description: str = ""
    tags: tuple[str, ...] = ()
    ui_preferences: UiPlotPreferences = field(default_factory=UiPlotPreferences)
    profile_schema_version: int = PROFILE_SCHEMA_VERSION
    created_utc: str | None = None
    updated_utc: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PlanValidationError(["profile.name must be a non-empty string"])
        if not isinstance(self.description, str):
            raise PlanValidationError(["profile.description must be a string"])
        if isinstance(self.profile_schema_version, bool) or (
            self.profile_schema_version != PROFILE_SCHEMA_VERSION
        ):
            raise PlanValidationError(
                [
                    f"Unsupported profile_schema_version {self.profile_schema_version!r}; "
                    f"expected {PROFILE_SCHEMA_VERSION}"
                ]
            )
        for tag in self.tags:
            if not isinstance(tag, str) or not tag.strip():
                raise PlanValidationError(["profile.tags entries must be non-empty strings"])

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "profile_schema_version": self.profile_schema_version,
            "name": self.name,
            "description": self.description,
            "tags": list(self.tags),
            "plan": self.plan.to_dict(),
            "ui_preferences": self.ui_preferences.to_dict(),
        }
        if self.created_utc is not None:
            out["created_utc"] = self.created_utc
        if self.updated_utc is not None:
            out["updated_utc"] = self.updated_utc
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    def with_updated_timestamp(self, *, now_utc: str | None = None) -> MeasurementProfile:
        stamp = now_utc if now_utc is not None else _utc_now_iso()
        return MeasurementProfile(
            name=self.name,
            plan=self.plan,
            description=self.description,
            tags=self.tags,
            ui_preferences=self.ui_preferences,
            profile_schema_version=self.profile_schema_version,
            created_utc=self.created_utc or stamp,
            updated_utc=stamp,
        )

    def save_json_atomic(self, path: str | Path) -> Path:
        """Atomically persist the profile JSON without persisting reusable output paths."""
        dest = Path(path)
        raw_str = str(dest)
        if "\x00" in raw_str or not raw_str.strip():
            raise StorageError(f"Invalid profile destination path: {path!r}")
        if dest.exists() and dest.is_dir():
            raise StorageError(f"Profile destination is a directory, not a file: {dest}")
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(f"Failed to create directory for profile {dest}: {exc}") from exc
        if os.name != "nt" and dest.parent.is_symlink() and not dest.parent.exists():
            raise StorageError(f"Profile parent symlink does not exist: {dest.parent}")
        stamped = self.with_updated_timestamp()
        _atomic_write_text(dest, stamped.to_json())
        return dest

    @classmethod
    def from_dict(cls, raw: Any) -> MeasurementProfile:
        if not isinstance(raw, dict):
            raise PlanValidationError(
                [f"Profile JSON must be an object, got {type(raw).__name__}"]
            )
        _reject_unknown_keys(raw, _PROFILE_ALLOWED_KEYS, "profile")
        missing = sorted(k for k in _PROFILE_REQUIRED_KEYS if k not in raw)
        if missing:
            raise PlanValidationError(
                [f"profile missing required field(s): {', '.join(missing)}"]
            )
        ver = raw["profile_schema_version"]
        if isinstance(ver, bool) or not isinstance(ver, int):
            raise PlanValidationError(
                [
                    "profile.profile_schema_version must be an int, "
                    f"got {type(ver).__name__}"
                ]
            )
        if ver != PROFILE_SCHEMA_VERSION:
            raise PlanValidationError(
                [
                    f"Unsupported profile_schema_version {ver}; "
                    f"expected {PROFILE_SCHEMA_VERSION}"
                ]
            )
        name = _req_str(raw, "name", "profile")
        description = _req_str(raw, "description", "profile", allow_empty=True)
        tags_raw = raw["tags"]
        if not isinstance(tags_raw, list) or not all(
            isinstance(t, str) and bool(t.strip()) for t in tags_raw
        ):
            raise PlanValidationError(["profile.tags must be a list of non-empty strings"])
        plan_raw = raw["plan"]
        if not isinstance(plan_raw, dict):
            raise PlanValidationError(
                [f"profile.plan must be an object, got {type(plan_raw).__name__}"]
            )
        plan = ExperimentPlan.from_dict(plan_raw)
        ui_prefs = UiPlotPreferences.from_dict(raw["ui_preferences"])
        created_utc = _opt_str(raw, "created_utc", "profile") if "created_utc" in raw else None
        updated_utc = _opt_str(raw, "updated_utc", "profile") if "updated_utc" in raw else None
        return cls(
            name=name,
            plan=plan,
            description=description,
            tags=tuple(tags_raw),
            ui_preferences=ui_prefs,
            profile_schema_version=ver,
            created_utc=created_utc,
            updated_utc=updated_utc,
        )

    @classmethod
    def from_json(cls, raw_text: str, *, source_desc: str = "profile JSON") -> MeasurementProfile:
        raw = json.loads(
            raw_text,
            object_pairs_hook=lambda pairs: reject_duplicate_json_keys(
                pairs,
                exc_factory=lambda msg: PlanValidationError([msg]),
                source_desc=source_desc,
            ),
        )
        return cls.from_dict(raw)

    @classmethod
    def from_json_file(cls, path: str | Path) -> MeasurementProfile:
        profile_path = Path(path)
        return cls.from_json(
            profile_path.read_text(encoding="utf-8"),
            source_desc=f"profile {profile_path}",
        )


@dataclass(frozen=True)
class ProfileMigrationResult:
    """Explicit, auditable result from migrating a raw plan or older profile dict."""

    profile: MeasurementProfile
    source_kind: str
    changes: tuple[str, ...]


def migrate_profile_dict(
    raw: Any,
    *,
    drop_output_path_keys: bool = False,
) -> ProfileMigrationResult:
    """Explicitly migrate a raw ExperimentPlan v2 object into MeasurementProfile v1.

    Never fabricates safety limits, compliance values, or missing ExperimentPlan v2 fields.
    """
    if not isinstance(raw, dict):
        raise PlanValidationError(
            [f"Migration input must be a JSON object, got {type(raw).__name__}"]
        )

    if "profile_schema_version" in raw:
        ver = raw["profile_schema_version"]
        if ver != PROFILE_SCHEMA_VERSION:
            raise PlanValidationError(
                [
                    f"Cannot migrate unsupported profile_schema_version {ver!r}; "
                    f"expected {PROFILE_SCHEMA_VERSION}"
                ]
            )
        found_output_keys = sorted(k for k in raw if k in _FORBIDDEN_OUTPUT_KEYS)
        if found_output_keys and not drop_output_path_keys:
            raise PlanValidationError(
                [
                    "Profile contains reusable output path/filename key(s): "
                    f"{', '.join(found_output_keys)}. Re-run explicit migration with "
                    "drop_output_path_keys=True to remove them."
                ]
            )
        cleaned = {k: v for k, v in raw.items() if k not in _FORBIDDEN_OUTPUT_KEYS}
        changes: list[str] = []
        if found_output_keys:
            changes.append(
                f"Removed reusable output path/filename key(s): {', '.join(found_output_keys)}"
            )
        profile = MeasurementProfile.from_dict(cleaned)
        return ProfileMigrationResult(
            profile=profile,
            source_kind=f"profile_v{PROFILE_SCHEMA_VERSION}",
            changes=tuple(changes),
        )

    if "schema_version" not in raw:
        raise PlanValidationError(
            [
                "Input object has neither 'profile_schema_version' nor 'schema_version'; "
                "refusing silent migration"
            ]
        )

    plan_ver = raw["schema_version"]
    if plan_ver != EXPERIMENT_SCHEMA_VERSION:
        raise PlanValidationError(
            [
                f"Cannot auto-migrate ExperimentPlan schema_version {plan_ver!r}; "
                "v2 requires explicit terminal roles, protection limits, and compliance values."
            ]
        )

    found_output_keys = sorted(k for k in raw if k in _FORBIDDEN_OUTPUT_KEYS)
    if found_output_keys and not drop_output_path_keys:
        raise PlanValidationError(
            [
                "Raw plan contains reusable output path/filename key(s): "
                f"{', '.join(found_output_keys)}. Pass drop_output_path_keys=True to strip them."
            ]
        )
    plan_payload = {k: v for k, v in raw.items() if k not in _FORBIDDEN_OUTPUT_KEYS}
    plan = ExperimentPlan.from_dict(plan_payload)
    changes = [
        f"Wrapped raw ExperimentPlan v{EXPERIMENT_SCHEMA_VERSION} in "
        f"MeasurementProfile v{PROFILE_SCHEMA_VERSION}",
        "Initialized empty description, empty tags, and explicit default UiPlotPreferences "
        "(y_mode='linear', show_compliance_markers=true, show_invalid_markers=true, "
        "separate_branches=true)",
    ]
    if found_output_keys:
        changes.append(
            f"Removed reusable output path/filename key(s): {', '.join(found_output_keys)}"
        )
    profile = MeasurementProfile(
        name=plan.name,
        plan=plan,
        description="",
        tags=(),
        ui_preferences=UiPlotPreferences(),
    )
    return ProfileMigrationResult(
        profile=profile,
        source_kind=f"experiment_plan_v{EXPERIMENT_SCHEMA_VERSION}",
        changes=tuple(changes),
    )


def list_builtin_plan_paths(base_dir: str | Path | None = None) -> tuple[Path, ...]:
    """Return sorted built-in example plan JSON paths when running from a repo checkout."""
    if base_dir is not None:
        plans_dir = Path(base_dir)
    else:
        plans_dir = Path(__file__).resolve().parents[3] / "examples" / "plans"
    if not plans_dir.is_dir():
        return ()
    return tuple(sorted(p for p in plans_dir.glob("*.json") if p.is_file()))
