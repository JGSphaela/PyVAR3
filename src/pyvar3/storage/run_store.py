"""Durable per-run chunk store, atomic checkpoints, and crash recovery (Issue #7)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import pyvar3
from pyvar3.exceptions import StorageError
from pyvar3.experiment.compiler import CompiledExperimentPlan
from pyvar3.experiment.plan import ExperimentPlan
from pyvar3.instruments.capabilities import MainframeInventory
from pyvar3.instruments.flex_parser import ParsedSweepResult
from pyvar3.instruments.safety import ShutdownReport


@dataclass(frozen=True)
class SweepChunk:
    """One streamed inner sweep execution with coordinates, raw payload, and DataFrame."""

    chunk_id: int
    outer_coords: dict[str, float]
    constant_biases: dict[str, float]
    parsed: ParsedSweepResult
    dataframe: pd.DataFrame
    started_utc: str
    completed_utc: str
    monotonic_s: float


@dataclass(frozen=True)
class ChunkReceipt:
    """Durable commit confirmation returned by RunStore.commit_chunk()."""

    chunk_id: int
    row_count: int
    is_complete: bool
    raw_file: str
    raw_sha256: str
    committed_utc: str


@dataclass(frozen=True)
class RecoveryReport:
    """Result of loading and validating an existing RunStore directory."""

    run_dir: Path
    manifest: dict[str, Any]
    status: dict[str, Any]
    committed_chunks: tuple[dict[str, Any], ...]
    dataframe: pd.DataFrame
    integrity_errors: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_clean(self) -> bool:
        return len(self.integrity_errors) == 0


def _sanitize_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return (slug[:40] or "run")


def _detect_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text and fsync before replacing (NTFS-safe)."""
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise StorageError(f"Failed atomic write to {path}: {exc}") from exc


class RunStore:
    """Single-writer durable run directory store with crash-recovery checkpoints."""

    def __init__(self, run_dir: Path, *, expected_chunks: int) -> None:
        self.run_dir = run_dir
        self.expected_chunks = expected_chunks
        self.manifest_path = run_dir / "manifest.json"
        self.status_path = run_dir / "status.json"
        self.chunks_path = run_dir / "chunks.jsonl"
        self.data_csv_path = run_dir / "data.csv"
        self.raw_dir = run_dir / "raw"

        self._committed_ids: set[int] = set()
        self._completed_chunks: int = 0
        self._incomplete_chunks: int = 0
        self._last_chunk_id: int | None = None
        self._csv_columns: list[str] | None = None
        self._csv_header_written: bool = False
        self._finalized: bool = False

    @classmethod
    def create_run(
        cls,
        out_root: str | Path,
        compiled: CompiledExperimentPlan,
        inventory: MainframeInventory,
        requested_plan: ExperimentPlan,
    ) -> RunStore:
        root = Path(out_root)
        root.mkdir(parents=True, exist_ok=True)
        slug = _sanitize_slug(requested_plan.name)
        now = datetime.now(timezone.utc)
        stamp = now.strftime("%Y%m%d_%H%M%SZ")

        run_dir: Path | None = None
        for _ in range(16):
            short_id = uuid.uuid4().hex[:8]
            candidate = root / f"{stamp}_{short_id}_{slug}"
            try:
                candidate.mkdir(parents=True, exist_ok=False)
                run_dir = candidate
                break
            except FileExistsError:
                continue
        if run_dir is None:
            raise StorageError(f"Unable to allocate unique run directory under {root}")

        store = cls(run_dir, expected_chunks=compiled.total_curves)
        store.raw_dir.mkdir(parents=True, exist_ok=True)

        manifest = {
            "schema_version": 2,
            "run_id": run_dir.name,
            "created_utc": now.isoformat(),
            "pyvar3_version": pyvar3.__version__,
            "git_commit": _detect_git_commit(),
            "units": {
                "voltage": "V",
                "current": "A",
                "power": "W",
                "time": "s",
            },
            "requested_plan": requested_plan.to_dict(),
            "effective_plan": compiled.to_dict(),
            "inventory": inventory.to_dict(),
        }
        _atomic_write_text(store.manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False))
        store._write_status(state="RUNNING", shutdown_report=None, error=None)
        return store

    def _write_status(
        self,
        *,
        state: str,
        shutdown_report: ShutdownReport | None,
        error: str | None,
    ) -> None:
        payload = {
            "run_id": self.run_dir.name,
            "state": state,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "expected_chunks": self.expected_chunks,
            "completed_chunks": self._completed_chunks,
            "incomplete_chunks": self._incomplete_chunks,
            "last_chunk_id": self._last_chunk_id,
            "error": error,
            "shutdown_report": shutdown_report.to_dict() if shutdown_report else None,
        }
        _atomic_write_text(self.status_path, json.dumps(payload, indent=2, ensure_ascii=False))

    def commit_chunk(self, chunk: SweepChunk) -> ChunkReceipt:
        """Persist raw payload, CSV slice, JSONL record, and checkpoint atomically."""
        if self._finalized:
            raise StorageError(f"Cannot commit chunk {chunk.chunk_id}: RunStore already finalized")
        if chunk.chunk_id in self._committed_ids:
            raise StorageError(f"Duplicate chunk_id {chunk.chunk_id} rejected by RunStore")

        df = chunk.dataframe
        cols = list(df.columns)
        if self._csv_columns is None:
            self._csv_columns = cols
        elif cols != self._csv_columns:
            raise StorageError(
                f"Chunk {chunk.chunk_id} column schema mismatch: {cols} != {self._csv_columns}"
            )

        raw_rel = Path("raw") / f"chunk_{chunk.chunk_id:06d}.txt"
        raw_abs = self.run_dir / raw_rel
        raw_bytes = chunk.parsed.raw_text.encode("utf-8")
        raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        try:
            with open(raw_abs, "wb") as rf:
                rf.write(raw_bytes)
                rf.flush()
                os.fsync(rf.fileno())
        except OSError as exc:
            raise StorageError(f"Failed writing raw chunk {raw_abs}: {exc}") from exc

        # Serialize CSV chunk into memory first so column formatting and newline are deterministic.
        csv_buf = io.StringIO()
        df.to_csv(
            csv_buf,
            index=False,
            header=not self._csv_header_written,
            lineterminator="\n",
        )
        csv_text = csv_buf.getvalue()
        csv_sha256 = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()

        try:
            with open(self.data_csv_path, "a", encoding="utf-8", newline="") as cf:
                cf.write(csv_text)
                cf.flush()
                os.fsync(cf.fileno())
        except OSError as exc:
            raise StorageError(
                f"Failed appending chunk {chunk.chunk_id} to data.csv: {exc}"
            ) from exc

        committed_utc = datetime.now(timezone.utc).isoformat()
        record = {
            "chunk_id": chunk.chunk_id,
            "outer_coords": dict(chunk.outer_coords),
            "constant_biases": dict(chunk.constant_biases),
            "row_count": len(df),
            "expected_points": chunk.parsed.schema.expected_points,
            "is_complete": chunk.parsed.is_complete,
            "incomplete_reason": chunk.parsed.incomplete_reason,
            "anomalies": list(chunk.parsed.anomalies),
            "raw_file": raw_rel.as_posix(),
            "raw_sha256": raw_sha256,
            "csv_sha256": csv_sha256,
            "started_utc": chunk.started_utc,
            "completed_utc": chunk.completed_utc,
            "committed_utc": committed_utc,
            "monotonic_s": chunk.monotonic_s,
        }
        record_line = json.dumps(record, ensure_ascii=False) + "\n"

        try:
            with open(self.chunks_path, "a", encoding="utf-8", newline="") as jf:
                jf.write(record_line)
                jf.flush()
                os.fsync(jf.fileno())
        except OSError as exc:
            raise StorageError(
                f"Failed committing chunk {chunk.chunk_id} to chunks.jsonl: {exc}"
            ) from exc

        # Mark committed in-memory only AFTER fsync'd write to chunks.jsonl succeeds.
        self._csv_header_written = True
        self._committed_ids.add(chunk.chunk_id)
        self._last_chunk_id = chunk.chunk_id
        if chunk.parsed.is_complete:
            self._completed_chunks += 1
        else:
            self._incomplete_chunks += 1

        self._write_status(state="RUNNING", shutdown_report=None, error=None)

        return ChunkReceipt(
            chunk_id=chunk.chunk_id,
            row_count=len(df),
            is_complete=chunk.parsed.is_complete,
            raw_file=raw_rel.as_posix(),
            raw_sha256=raw_sha256,
            committed_utc=committed_utc,
        )

    def finalize(
        self,
        requested_state: str,
        *,
        shutdown_report: ShutdownReport,
        error: str | None = None,
    ) -> str:
        """Finalize run status, strictly forbidding COMPLETED on incomplete or unsafe runs."""
        if not shutdown_report.confirmed_safe:
            final_state = "UNKNOWN_OUTPUT_STATE"
        elif requested_state == "FAILED":
            final_state = "FAILED"
        elif (
            self._incomplete_chunks > 0
            or self._completed_chunks < self.expected_chunks
            or requested_state == "ABORTED"
        ):
            final_state = "ABORTED"
        elif error is not None:
            final_state = "FAILED"
        elif requested_state == "COMPLETED":
            final_state = "COMPLETED"
        else:
            final_state = requested_state

        self._write_status(
            state=final_state,
            shutdown_report=shutdown_report,
            error=error,
        )
        self._finalized = True
        return final_state

    @staticmethod
    def recover(run_dir: str | Path) -> RecoveryReport:
        """Load and integrity-check an existing run directory (handles torn lines & crashes)."""
        rdir = Path(run_dir)
        manifest_path = rdir / "manifest.json"
        status_path = rdir / "status.json"
        chunks_path = rdir / "chunks.jsonl"
        data_csv_path = rdir / "data.csv"

        if not manifest_path.is_file():
            raise StorageError(f"Run directory {rdir} missing manifest.json")

        integrity_errors: list[str] = []
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise StorageError(f"Corrupt manifest.json in {rdir}: {exc}") from exc

        status: dict[str, Any] = {}
        if status_path.is_file():
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
            except Exception as exc:
                integrity_errors.append(f"Corrupt status.json: {exc}")
        else:
            integrity_errors.append("Missing status.json checkpoint")

        committed_records: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        expected_csv_rows = 0

        if chunks_path.is_file():
            lines = chunks_path.read_text(encoding="utf-8").splitlines()
            for idx, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    integrity_errors.append(f"Torn/corrupt JSONL line {idx + 1}: {exc}")
                    continue

                cid = rec.get("chunk_id")
                if not isinstance(cid, int):
                    integrity_errors.append(f"Invalid chunk_id in JSONL line {idx + 1}")
                    continue
                if cid in seen_ids:
                    integrity_errors.append(f"Duplicate committed chunk_id {cid}")
                    continue
                seen_ids.add(cid)

                raw_rel = rec.get("raw_file", "")
                raw_file = rdir / raw_rel
                if not raw_file.is_file():
                    integrity_errors.append(f"Missing raw chunk file {raw_rel}")
                else:
                    actual_sha = hashlib.sha256(raw_file.read_bytes()).hexdigest()
                    expected_sha = rec.get("raw_sha256")
                    if actual_sha != expected_sha:
                        integrity_errors.append(
                            f"Raw SHA-256 mismatch for chunk {cid}: "
                            f"expected {expected_sha}, got {actual_sha}"
                        )

                if not rec.get("is_complete", False):
                    integrity_errors.append(
                        f"Chunk {cid} marked incomplete ({rec.get('incomplete_reason')})"
                    )

                expected_csv_rows += int(rec.get("row_count", 0))
                committed_records.append(rec)
        else:
            integrity_errors.append("Missing chunks.jsonl")

        if data_csv_path.is_file() and data_csv_path.stat().st_size > 0:
            try:
                df = pd.read_csv(data_csv_path)
            except Exception as exc:
                integrity_errors.append(f"Failed reading data.csv: {exc}")
                df = pd.DataFrame()
            if len(df) != expected_csv_rows:
                integrity_errors.append(
                    f"data.csv row count ({len(df)}) != committed row total "
                    f"({expected_csv_rows}); truncating to committed rows"
                )
                if len(df) > expected_csv_rows:
                    df = df.iloc[:expected_csv_rows].copy()
        else:
            df = pd.DataFrame()
            if expected_csv_rows > 0:
                integrity_errors.append("Missing or empty data.csv despite committed chunks")

        expected_total = manifest.get("effective_plan", {}).get("total_curves")
        if isinstance(expected_total, int) and len(committed_records) != expected_total:
            integrity_errors.append(
                f"Incomplete run: {len(committed_records)}/{expected_total} chunks committed"
            )

        if status.get("state") == "COMPLETED" and integrity_errors:
            integrity_errors.append("status.json claims COMPLETED despite integrity errors")

        return RecoveryReport(
            run_dir=rdir,
            manifest=manifest,
            status=status,
            committed_chunks=tuple(committed_records),
            dataframe=df,
            integrity_errors=tuple(integrity_errors),
        )
