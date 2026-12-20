"""Keysight EasyEXPERT-style acquisition presets and shared resolution logic (#2, #8)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from pyvar3.instruments.capabilities import ADCType

AdcSource = Literal["override", "preset", "default"]


class AcquisitionPreset(str, Enum):
    """Named E5270B / B1500 ADC & Auto-Zero presets grounded in E5260-90010 Table 4-8.

    Presets never disable settling (`WAT`), compliance limits, auto-abort, or safety checks.
    """

    FAST = "fast"
    BALANCED = "balanced"
    PRECISION = "precision"


@dataclass(frozen=True)
class AcquisitionPresetSpec:
    """Explicit FLEX ADC, integration, and Auto-Zero parameters for a named preset."""

    preset: AcquisitionPreset
    default_adc_type: ADCType
    hsadc_mode: int
    hsadc_n: int
    hradc_mode: int
    hradc_n: int
    auto_zero: bool
    description: str


ACQUISITION_PRESET_SPECS: dict[AcquisitionPreset, AcquisitionPresetSpec] = {
    AcquisitionPreset.FAST: AcquisitionPresetSpec(
        preset=AcquisitionPreset.FAST,
        default_adc_type=ADCType.HSADC,
        hsadc_mode=0,
        hsadc_n=1,
        hradc_mode=0,
        hradc_n=1,
        auto_zero=False,
        description="HSADC Auto N=1, AZ 0 (fastest; simultaneous-eligible with fixed RI/RV)",
    ),
    AcquisitionPreset.BALANCED: AcquisitionPresetSpec(
        preset=AcquisitionPreset.BALANCED,
        default_adc_type=ADCType.HSADC,
        hsadc_mode=2,
        hsadc_n=1,
        hradc_mode=2,
        hradc_n=1,
        auto_zero=False,
        description=(
            "HSADC 1 PLC, AZ 0 (50/60 Hz rejection; simultaneous-eligible with fixed RI/RV)"
        ),
    ),
    AcquisitionPreset.PRECISION: AcquisitionPresetSpec(
        preset=AcquisitionPreset.PRECISION,
        default_adc_type=ADCType.HRADC,
        hsadc_mode=2,
        hsadc_n=1,
        hradc_mode=0,
        hradc_n=6,
        auto_zero=True,
        description="HRADC Auto N=6, AZ 1 (high-accuracy low-current; sequential per channel)",
    ),
}


def parse_acquisition_preset(value: Any) -> AcquisitionPreset | None:
    """Parse an optional preset name strictly (returning None if ``value is None``)."""
    if value is None:
        return None
    if isinstance(value, AcquisitionPreset):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"acquisition.preset must be one of "
            f"{sorted(p.value for p in AcquisitionPreset)} or null, got {value!r}"
        )
    norm = value.strip().lower()
    try:
        return AcquisitionPreset(norm)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported acquisition.preset {value!r}; expected one of "
            f"{sorted(p.value for p in AcquisitionPreset)}"
        ) from exc


def get_preset_spec(preset: AcquisitionPreset | str) -> AcquisitionPresetSpec:
    """Return the immutable specification for a named AcquisitionPreset."""
    parsed = parse_acquisition_preset(preset)
    if parsed is None:
        raise ValueError("preset cannot be None")
    return ACQUISITION_PRESET_SPECS[parsed]


@dataclass(frozen=True)
class ResolvedAcquisitionProfile:
    """Canonical resolved ADC, integration, and Auto-Zero profile shared by compiler & RunStore."""

    preset: AcquisitionPreset | None
    terminal_adcs: dict[str, ADCType]
    terminal_adc_sources: dict[str, AdcSource]
    hsadc_mode: int
    hsadc_n: int
    hradc_mode: int
    hradc_n: int
    auto_zero: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset.value if self.preset is not None else None,
            "hsadc_mode": self.hsadc_mode,
            "hsadc_n": self.hsadc_n,
            "hradc_mode": self.hradc_mode,
            "hradc_n": self.hradc_n,
            "auto_zero": self.auto_zero,
        }


def _extract_field(obj_or_map: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj_or_map, Mapping):
        return obj_or_map.get(key, default)
    return getattr(obj_or_map, key, default)


def _has_field(obj_or_map: Any, key: str) -> bool:
    if isinstance(obj_or_map, Mapping):
        return key in obj_or_map
    return hasattr(obj_or_map, key)


def resolve_acquisition_profile(
    acquisition: Any,
    terminals: Sequence[Any],
) -> ResolvedAcquisitionProfile:
    """Resolve preset, per-ADC overrides, legacy fields, and terminal ADCs deterministically.

    Accepts either dataclass objects (`AcquisitionSettings` / `TerminalMapping`) or raw
    manifest JSON dicts so `PlanCompiler` and `RunStore._validate_manifest_metadata()`
    compute identical effective settings.
    """
    acq_obj = acquisition if acquisition is not None else {}
    raw_preset = _extract_field(acq_obj, "preset", None)
    preset = parse_acquisition_preset(raw_preset)
    spec = ACQUISITION_PRESET_SPECS[preset] if preset is not None else None

    # 1. Resolve per-terminal ADC type and provenance source.
    terminal_adcs: dict[str, ADCType] = {}
    terminal_adc_sources: dict[str, AdcSource] = {}
    used_adcs: set[ADCType] = set()

    for term in terminals:
        role = str(_extract_field(term, "role", ""))
        raw_adc = _extract_field(term, "adc_type", None)
        if raw_adc is not None:
            if isinstance(raw_adc, bool) or not isinstance(raw_adc, int):
                raise ValueError(
                    f"Terminal {role!r} adc_type must be an int or null, got {raw_adc!r}"
                )
            adc = ADCType(raw_adc)
            source: AdcSource = "override"
        elif spec is not None:
            adc = spec.default_adc_type
            source = "preset"
        else:
            adc = ADCType.HSADC
            source = "default"
        terminal_adcs[role] = adc
        terminal_adc_sources[role] = source

        meas_i = bool(_extract_field(term, "measure_current", True))
        meas_v = bool(_extract_field(term, "measure_voltage", False))
        if meas_i or meas_v:
            used_adcs.add(adc)

    # 2. Extract optional per-ADC overrides & legacy fields (strict non-bool int check).
    def _opt_int_field(key: str) -> int | None:
        val = _extract_field(acq_obj, key, None)
        if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
            raise ValueError(f"acquisition.{key} invalid: {val!r}")
        return val

    hsadc_mode_raw = _opt_int_field("hsadc_mode")
    hsadc_n_raw = _opt_int_field("hsadc_n")
    hradc_mode_raw = _opt_int_field("hradc_mode")
    hradc_n_raw = _opt_int_field("hradc_n")

    legacy_mode_raw = _opt_int_field("adc_mode")
    legacy_n_raw = _opt_int_field("adc_n")
    legacy_mode_present = _has_field(acq_obj, "adc_mode") and legacy_mode_raw is not None
    legacy_n_present = _has_field(acq_obj, "adc_n") and legacy_n_raw is not None
    legacy_mode = legacy_mode_raw if legacy_mode_raw is not None else 0
    legacy_n = legacy_n_raw if legacy_n_raw is not None else 1

    # Detect whether legacy adc_mode/adc_n were explicitly specified on a preset plan
    # (when called with an AcquisitionSettings dataclass, _legacy_adc_*_explicit tracks it;
    # when called with a manifest dict, presence of adc_mode/adc_n without hsadc_*/hradc_*
    # and with preset set implies legacy override unless equal to default sentinel (0, 1)).
    if isinstance(acq_obj, Mapping):
        per_adc_present = any(
            x is not None for x in (hsadc_mode_raw, hsadc_n_raw, hradc_mode_raw, hradc_n_raw)
        )
        legacy_mode_explicit = (
            legacy_mode_present if (preset is None or not per_adc_present) else False
        )
        legacy_n_explicit = (
            legacy_n_present if (preset is None or not per_adc_present) else False
        )
    else:
        legacy_mode_explicit = bool(getattr(acq_obj, "_legacy_adc_mode_explicit", preset is None))
        legacy_n_explicit = bool(getattr(acq_obj, "_legacy_adc_n_explicit", preset is None))

    # 3. Resolve HSADC and HRADC integration parameters independently.
    if spec is None:
        base_hs_mode = legacy_mode if ADCType.HSADC in used_adcs else 0
        base_hs_n = legacy_n if ADCType.HSADC in used_adcs else 1
        base_hr_mode = legacy_mode if ADCType.HRADC in used_adcs else 0
        base_hr_n = legacy_n if ADCType.HRADC in used_adcs else 6
    else:
        base_hs_mode = spec.hsadc_mode
        base_hs_n = spec.hsadc_n
        base_hr_mode = spec.hradc_mode
        base_hr_n = spec.hradc_n
        if ADCType.HSADC in used_adcs and hsadc_mode_raw is None and legacy_mode_explicit:
            base_hs_mode = legacy_mode
        if ADCType.HSADC in used_adcs and hsadc_n_raw is None and legacy_n_explicit:
            base_hs_n = legacy_n
        if ADCType.HRADC in used_adcs and hradc_mode_raw is None and legacy_mode_explicit:
            base_hr_mode = legacy_mode
        if ADCType.HRADC in used_adcs and hradc_n_raw is None and legacy_n_explicit:
            base_hr_n = legacy_n

    hsadc_mode = base_hs_mode if hsadc_mode_raw is None else hsadc_mode_raw
    hsadc_n = base_hs_n if hsadc_n_raw is None else hsadc_n_raw
    hradc_mode = base_hr_mode if hradc_mode_raw is None else hradc_mode_raw
    hradc_n = base_hr_n if hradc_n_raw is None else hradc_n_raw

    # 4. Resolve Auto-Zero.
    auto_zero_raw = _extract_field(acq_obj, "auto_zero", None)
    if auto_zero_raw is not None:
        if not isinstance(auto_zero_raw, bool):
            raise ValueError(f"acquisition.auto_zero must be a bool, got {auto_zero_raw!r}")
        auto_zero = auto_zero_raw
    elif spec is not None:
        auto_zero = spec.auto_zero
    else:
        auto_zero = False

    return ResolvedAcquisitionProfile(
        preset=preset,
        terminal_adcs=terminal_adcs,
        terminal_adc_sources=terminal_adc_sources,
        hsadc_mode=hsadc_mode,
        hsadc_n=hsadc_n,
        hradc_mode=hradc_mode,
        hradc_n=hradc_n,
        auto_zero=auto_zero,
    )
