"""Durable per-run chunk store, atomic checkpoints, and crash recovery (Issue #7)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import re
import subprocess
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import pyvar3
from pyvar3.exceptions import StorageError
from pyvar3.experiment.compiler import CompiledExperimentPlan, PlanCompiler
from pyvar3.experiment.plan import ExperimentPlan
from pyvar3.instruments.capabilities import MainframeInventory
from pyvar3.instruments.flex_parser import ParsedSweepResult, parse_sweep_response
from pyvar3.instruments.safety import ShutdownReport, _fsync_directory
from pyvar3.storage.dataframe import build_chunk_dataframe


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


def _distribution_owns_package(
    dist: importlib.metadata.Distribution,
    pkg_file: Path | None,
) -> bool:
    """Return True only if ``dist`` owns the actually imported ``pyvar3.__file__``."""
    if pkg_file is None:
        return False
    try:
        located = dist.locate_file("pyvar3/__init__.py")
        if located is not None and Path(located).resolve() == pkg_file:
            return True
    except Exception:
        pass
    try:
        files = dist.files
        if files:
            for rel in files:
                rel_posix = Path(rel).as_posix()
                if rel_posix == "pyvar3/__init__.py" or rel_posix.endswith("/pyvar3/__init__.py"):
                    if Path(dist.locate_file(rel)).resolve() == pkg_file:
                        return True
    except Exception:
        pass
    return False


def _detect_pyvar3_git_commit() -> str:
    """Resolve PyVAR3's own package commit (never attributing an unrelated CWD repo)."""
    build_rev = getattr(pyvar3, "__git_commit__", None)
    if isinstance(build_rev, str) and build_rev.strip():
        return build_rev.strip()

    pkg_file_raw = getattr(pyvar3, "__file__", None)
    pkg_file: Path | None = None
    if isinstance(pkg_file_raw, str) and pkg_file_raw:
        pkg_file = Path(pkg_file_raw).resolve()

    try:
        dist = importlib.metadata.distribution("pyvar3")
        if _distribution_owns_package(dist, pkg_file):
            direct_url_raw = dist.read_text("direct_url.json")
            if direct_url_raw:
                direct_url = json.loads(direct_url_raw)
                vcs_info = direct_url.get("vcs_info")
                if isinstance(vcs_info, dict):
                    commit_id = vcs_info.get("commit_id")
                    if isinstance(commit_id, str) and commit_id.strip():
                        return commit_id.strip()
    except Exception:
        pass

    if (
        pkg_file is not None
        and "site-packages" not in pkg_file.parts
        and "dist-packages" not in pkg_file.parts
    ):
        try:
            top_res = subprocess.run(
                ["git", "-C", str(pkg_file.parent), "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            if top_res.returncode == 0 and top_res.stdout.strip():
                top_dir = Path(top_res.stdout.strip()).resolve()
                expected_init = (top_dir / "src" / "pyvar3" / "__init__.py").resolve()
                if expected_init == pkg_file:
                    rev_res = subprocess.run(
                        ["git", "-C", str(top_dir), "rev-parse", "--short", "HEAD"],
                        capture_output=True,
                        text=True,
                        stdin=subprocess.DEVNULL,
                        timeout=2.0,
                        check=False,
                    )
                    if rev_res.returncode == 0 and rev_res.stdout.strip():
                        return rev_res.stdout.strip()
        except Exception:
            pass

    return "unknown"


def _detect_working_dir_git_commit() -> str | None:
    """Return short HEAD SHA of the current working directory if inside a git repo."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return None


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text and fsync before replacing (NTFS-safe)."""
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        _fsync_directory(path.parent)
    except OSError as exc:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise StorageError(f"Failed atomic write to {path}: {exc}") from exc


def _rebuild_dataframe_from_raw(
    manifest: dict[str, Any],
    verified_raw_records: list[tuple[dict[str, Any], Path]],
) -> tuple[pd.DataFrame | None, list[str]]:
    """Reconstruct committed rows from verified raw chunk payloads + manifest."""
    req_plan = manifest.get("requested_plan")
    inv_dict = manifest.get("inventory")
    if not isinstance(req_plan, dict) or not isinstance(inv_dict, dict):
        return None, [
            "Cannot rebuild from raw chunks: manifest missing requested_plan or inventory"
        ]
    try:
        plan = ExperimentPlan.from_dict(req_plan)
        inventory = MainframeInventory.from_dict(inv_dict)
        compiled = PlanCompiler.compile(plan, inventory)
    except Exception as exc:
        return None, [f"Cannot rebuild from raw chunks: failed recompiling plan ({exc})"]

    frames: list[pd.DataFrame] = []
    rebuild_errors: list[str] = []
    schema = compiled.execution_config.expected_schema
    curve_by_id = {c.curve_index: c for c in compiled.curves}
    for rec, raw_file in verified_raw_records:
        cid = int(rec["chunk_id"])
        curve = curve_by_id.get(cid)
        if curve is None:
            rebuild_errors.append(f"Missing compiled curve for committed chunk {cid}")
            continue
        raw_text = raw_file.read_text(encoding="utf-8")
        parsed: ParsedSweepResult = parse_sweep_response(raw_text, schema)

        journal_complete = rec.get("is_complete")
        if journal_complete is False and parsed.is_complete:
            extra_anomalies = tuple(str(a) for a in (rec.get("anomalies") or ()))
            merged_anomalies = tuple(dict.fromkeys(parsed.anomalies + extra_anomalies))
            parsed = replace(
                parsed,
                is_complete=False,
                incomplete_reason=str(
                    rec.get("incomplete_reason") or "journal_marked_incomplete"
                ),
                anomalies=merged_anomalies,
            )
        elif journal_complete is True and not parsed.is_complete:
            rebuild_errors.append(
                f"Rebuilt chunk {cid} parsed incomplete ({parsed.incomplete_reason}) "
                "contradicting journal is_complete=True"
            )

        df_chunk = build_chunk_dataframe(
            cid,
            curve,
            compiled,
            parsed,
            monotonic_s=float(rec.get("monotonic_s", 0.0)),
            timestamp_utc=str(rec.get("completed_utc") or ""),
        )
        row_cap = rec.get("row_count")
        if isinstance(row_cap, int):
            if len(df_chunk) > row_cap:
                df_chunk = df_chunk.iloc[:row_cap].copy()
            elif len(df_chunk) != row_cap:
                rebuild_errors.append(
                    f"Rebuilt chunk {cid} yielded {len(df_chunk)} row(s), "
                    f"expected {row_cap} per journal"
                )

        if isinstance(journal_complete, bool) and not df_chunk.empty:
            if journal_complete is False:
                if bool(df_chunk["is_chunk_complete"].any()):
                    rebuild_errors.append(
                        f"Rebuilt chunk {cid} has is_chunk_complete=True contradicting journal"
                    )
            elif not bool(df_chunk["is_chunk_complete"].all()):
                rebuild_errors.append(
                    f"Rebuilt chunk {cid} has is_chunk_complete=False contradicting journal"
                )

        frames.append(df_chunk)

    if not frames:
        return None, rebuild_errors
    return pd.concat(frames, ignore_index=True), rebuild_errors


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
            "git_commit": _detect_pyvar3_git_commit(),
            "working_dir_git_commit": _detect_working_dir_git_commit(),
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
            _fsync_directory(self.raw_dir)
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
            _fsync_directory(self.run_dir)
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
        verified_raw_records: list[tuple[dict[str, Any], Path]] = []
        seen_ids: set[int] = set()
        expected_csv_rows = 0

        if chunks_path.is_file():
            raw_lines = chunks_path.read_bytes().splitlines()
            for idx, raw_line in enumerate(raw_lines):
                if not raw_line.strip():
                    continue
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    integrity_errors.append(f"Torn/corrupt UTF-8 JSONL line {idx + 1}: {exc}")
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    integrity_errors.append(f"Torn/corrupt JSONL line {idx + 1}: {exc}")
                    continue
                if not isinstance(rec, dict):
                    integrity_errors.append(
                        f"Invalid JSONL object type on line {idx + 1}: {type(rec).__name__}"
                    )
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
                raw_verified = False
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
                    else:
                        raw_verified = True

                if not rec.get("is_complete", False):
                    integrity_errors.append(
                        f"Chunk {cid} marked incomplete ({rec.get('incomplete_reason')})"
                    )

                expected_csv_rows += int(rec.get("row_count", 0))
                committed_records.append(rec)
                if raw_verified:
                    verified_raw_records.append((rec, raw_file))
        else:
            integrity_errors.append("Missing chunks.jsonl")

        df = pd.DataFrame()
        csv_prefix_ok = False
        if data_csv_path.is_file() and data_csv_path.stat().st_size > 0:
            raw_csv_bytes = data_csv_path.read_bytes()
            raw_csv_line_bytes = raw_csv_bytes.splitlines(keepends=True)
            actual_data_lines = max(0, len(raw_csv_line_bytes) - 1)
            if actual_data_lines != expected_csv_rows:
                integrity_errors.append(
                    f"data.csv row count ({actual_data_lines}) != committed row total "
                    f"({expected_csv_rows}); recovering committed prefix"
                )

            csv_checksums_ok = True
            cursor = 0
            for idx, rec in enumerate(committed_records):
                cid = rec.get("chunk_id")
                rec_rows = int(rec.get("row_count", 0))
                need_lines = rec_rows + (1 if idx == 0 else 0)
                chunk_slice = raw_csv_line_bytes[cursor : cursor + need_lines]
                cursor += need_lines
                if len(chunk_slice) != need_lines:
                    integrity_errors.append(
                        f"data.csv truncated at chunk {cid}: expected {need_lines} line(s), "
                        f"found {len(chunk_slice)}"
                    )
                    csv_checksums_ok = False
                    break
                expected_csv_sha = rec.get("csv_sha256")
                if isinstance(expected_csv_sha, str) and expected_csv_sha:
                    actual_csv_sha = hashlib.sha256(b"".join(chunk_slice)).hexdigest()
                    if actual_csv_sha != expected_csv_sha:
                        integrity_errors.append(
                            f"CSV SHA-256 mismatch for chunk {cid}: "
                            f"expected {expected_csv_sha}, got {actual_csv_sha}"
                        )
                        csv_checksums_ok = False

            if not csv_checksums_ok:
                pass
            elif expected_csv_rows > 0 and len(raw_csv_line_bytes) >= 2:
                prefix_text = b"".join(raw_csv_line_bytes[: 1 + expected_csv_rows]).decode(
                    "utf-8", errors="replace"
                )
                try:
                    prefix_df = pd.read_csv(io.StringIO(prefix_text))
                    if len(prefix_df) == expected_csv_rows:
                        df = prefix_df
                        csv_prefix_ok = True
                    else:
                        integrity_errors.append(
                            f"Committed CSV prefix yielded {len(prefix_df)}/{expected_csv_rows} "
                            "rows; attempting rebuild from raw chunks"
                        )
                except Exception as exc:
                    integrity_errors.append(f"Failed parsing committed data.csv prefix: {exc}")
            elif expected_csv_rows == 0 and raw_csv_line_bytes:
                try:
                    header_text = raw_csv_line_bytes[0].decode("utf-8", errors="replace")
                    df = pd.read_csv(io.StringIO(header_text))
                    csv_prefix_ok = True
                except Exception as exc:
                    integrity_errors.append(f"Failed reading data.csv header: {exc}")
        elif expected_csv_rows > 0:
            integrity_errors.append("Missing or empty data.csv despite committed chunks")

        if expected_csv_rows > 0 and not csv_prefix_ok and verified_raw_records:
            rebuilt_df, rebuild_errors = _rebuild_dataframe_from_raw(
                manifest, verified_raw_records
            )
            integrity_errors.extend(rebuild_errors)
            if rebuilt_df is not None:
                df = rebuilt_df
                integrity_errors.append(
                    f"Recovered {len(df)} row(s) from {len(verified_raw_records)} "
                    "verified raw chunk file(s)"
                )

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
