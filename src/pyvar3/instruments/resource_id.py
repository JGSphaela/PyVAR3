"""Canonical VISA resource naming, alias resolution, and latch/lock keying."""

from __future__ import annotations

import hashlib
import threading
from typing import TYPE_CHECKING

from pyvisa import rname

if TYPE_CHECKING:
    import pyvisa

_SHARED_RM_LOCK = threading.Lock()
_SHARED_RM: pyvisa.ResourceManager | None = None
_SHARED_RM_FACTORY: object | None = None


def _is_resource_manager_usable(rm: object) -> bool:
    """Return True if a cached ResourceManager is still open and has a valid session."""
    if getattr(rm, "closed", False):
        return False
    has_session_attr = hasattr(type(rm), "session") or "session" in getattr(rm, "__dict__", {})
    if has_session_attr:
        try:
            sess = getattr(rm, "session")
        except Exception:
            return False
        if sess is None:
            return False
    return True


def get_shared_resource_manager() -> pyvisa.ResourceManager:
    """Return a process-shared default PyVISA ResourceManager (never closed per-session)."""
    import pyvisa as pv

    factory = pv.ResourceManager
    with _SHARED_RM_LOCK:
        global _SHARED_RM, _SHARED_RM_FACTORY
        if (
            _SHARED_RM is None
            or _SHARED_RM_FACTORY is not factory
            or not _is_resource_manager_usable(_SHARED_RM)
        ):
            _SHARED_RM = factory()
            _SHARED_RM_FACTORY = factory
        return _SHARED_RM


def close_shared_resource_manager(*, only_real_pyvisa: bool = False) -> None:
    """Close the cached shared ResourceManager (explicit process teardown/tests only)."""
    import pyvisa as pv

    with _SHARED_RM_LOCK:
        global _SHARED_RM, _SHARED_RM_FACTORY
        if only_real_pyvisa and _SHARED_RM_FACTORY is not pv.ResourceManager:
            return
        rm = _SHARED_RM
        _SHARED_RM = None
        _SHARED_RM_FACTORY = None
    if rm is not None:
        try:
            rm.close()
        except Exception:
            pass

_VISA_RESOURCE_CLASSES = frozenset(
    {"INSTR", "SOCKET", "INTFC", "RAW", "BACKPLANE", "MEMACC", "SERVANT"}
)


def is_sim_resource(resource: str) -> bool:
    """Return True if ``resource`` is an offline ``sim://`` simulator URI."""
    return resource.strip().lower().startswith("sim://")


def raw_legacy_resource_key(resource: str) -> str:
    """Return the pre-canonicalization normalized resource key used before v2.0 canonicalization."""
    stripped = resource.strip()
    if not stripped:
        raise ValueError("VISA resource string must be non-empty")
    return stripped.lower() if is_sim_resource(stripped) else stripped.upper()


def _prepare_rname_input(stripped: str) -> str:
    """Normalize interface prefix and trailing class case for ``pyvisa.rname`` parsing."""
    parts = stripped.split("::")
    if not parts:
        return stripped
    parts[0] = parts[0].upper()
    if len(parts) >= 2 and parts[-1].upper() in _VISA_RESOURCE_CLASSES:
        parts[-1] = parts[-1].upper()
    return "::".join(parts)


def is_concrete_visa_resource(resource: str) -> bool:
    """Return True if ``resource`` is a concrete VISA resource address or ``sim://`` URI."""
    stripped = resource.strip()
    if not stripped:
        return False
    if is_sim_resource(stripped):
        return True
    prepared = _prepare_rname_input(stripped)
    try:
        rname.to_canonical_name(prepared)
        return True
    except rname.InvalidResourceName:
        return False


def canonicalize_resource_name(resource: str) -> str:
    """Return a canonical uppercase VISA identity (preserving lowercase ``sim://`` URIs)."""
    stripped = resource.strip()
    if not stripped:
        raise ValueError("VISA resource string must be non-empty")
    if is_sim_resource(stripped):
        return stripped.lower()

    prepared = _prepare_rname_input(stripped)
    try:
        canonical = str(rname.to_canonical_name(prepared))
        return canonical.upper()
    except rname.InvalidResourceName:
        return stripped.upper()


def resource_digest(key: str) -> str:
    """Return stable 24-hex-char SHA-256 prefix for a canonical resource key."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def resolve_visa_identity(
    resource: str,
    *,
    resource_manager: pyvisa.ResourceManager | None = None,
    allow_open_rm: bool = False,
) -> tuple[str, frozenset[str]]:
    """Resolve a VISA resource string or alias to ``(canonical_resource, aliases)``."""
    canonical = canonicalize_resource_name(resource)
    aliases: set[str] = set()
    raw_key = raw_legacy_resource_key(resource)
    if raw_key != canonical:
        aliases.add(raw_key)

    if not canonical.startswith("sim://"):
        rm = resource_manager
        if rm is None and allow_open_rm:
            try:
                rm = get_shared_resource_manager()
            except Exception:
                rm = None

        if rm is not None:
            try:
                info = rm.resource_info(resource.strip())
                rname_val = getattr(info, "resource_name", None)
                if isinstance(rname_val, str) and rname_val.strip():
                    resolved = canonicalize_resource_name(rname_val)
                    if resolved != canonical:
                        aliases.add(canonical)
                    raw_resolved = raw_legacy_resource_key(rname_val)
                    if raw_resolved != resolved:
                        aliases.add(raw_resolved)
                    canonical = resolved
                alias_val = getattr(info, "alias", None)
                if isinstance(alias_val, str) and alias_val.strip():
                    aliases.add(alias_val.strip().upper())
            except Exception:
                pass

    aliases.discard(canonical)
    return canonical, frozenset(aliases)
