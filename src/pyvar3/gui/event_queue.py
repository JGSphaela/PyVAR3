"""Bounded, non-blocking UI event queue decoupling SweepEngine from Qt rendering."""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any

from pyvar3.storage.run_store import SweepChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UiTerminalEvent:
    """Undroppable terminal lifecycle event (completed, aborted, fault, or probe result)."""

    kind: str
    payload: Any


@dataclass(frozen=True)
class UiBatch:
    """Coalesced batch drained by the GUI timer on the owning Qt thread."""

    chunks: tuple[SweepChunk, ...]
    latest_progress: tuple[int, int, float] | None
    dropped_render_frames: int
    terminal_events: tuple[UiTerminalEvent, ...]
    log_lines: tuple[str, ...]


class BoundedUiEventQueue:
    """Thread-safe bounded render queue that never blocks acquisition callbacks.

    Chunks dropped from the render buffer are counted in ``dropped_render_frames`` while
    remaining durably committed in ``RunStore`` so the user can reload full data anytime.
    """

    def __init__(self, *, max_chunks: int = 64, max_logs: int = 400) -> None:
        if max_chunks < 1:
            raise ValueError(f"max_chunks must be >= 1, got {max_chunks}")
        if max_logs < 1:
            raise ValueError(f"max_logs must be >= 1, got {max_logs}")
        self._lock = threading.Lock()
        self._max_chunks = max_chunks
        self._chunks: deque[SweepChunk] = deque()
        self._latest_progress: tuple[int, int, float] | None = None
        self._dropped_render_frames = 0
        self._terminal_events: deque[UiTerminalEvent] = deque()
        self._logs: deque[str] = deque(maxlen=max_logs)

    @property
    def max_chunks(self) -> int:
        return self._max_chunks

    @property
    def dropped_render_frames(self) -> int:
        with self._lock:
            return self._dropped_render_frames

    def push_chunk(self, chunk: SweepChunk) -> None:
        """Enqueue a committed chunk copy in O(1), coalescing oldest render copy if full."""
        dropped_now = False
        with self._lock:
            if len(self._chunks) >= self._max_chunks:
                self._chunks.popleft()
                self._dropped_render_frames += 1
                dropped_now = self._dropped_render_frames in (1, 10, 100)
            self._chunks.append(chunk)
        if dropped_now:
            logger.debug(
                "UI render queue full (max_chunks=%d); coalescing oldest render chunk",
                self._max_chunks,
            )

    def push_progress(self, completed: int, total: int, elapsed_s: float) -> None:
        with self._lock:
            self._latest_progress = (int(completed), int(total), float(elapsed_s))

    def push_log(self, message: str) -> None:
        with self._lock:
            self._logs.append(str(message))

    def push_terminal(self, kind: str, payload: Any) -> None:
        """Push an undroppable terminal/control event (completed, error, probe, shutdown)."""
        with self._lock:
            self._terminal_events.append(UiTerminalEvent(kind=kind, payload=payload))

    def drain(self, *, max_chunks: int | None = None) -> UiBatch:
        """Drain queued items atomically for one GUI frame."""
        with self._lock:
            if max_chunks is None or max_chunks >= len(self._chunks):
                chunks = tuple(self._chunks)
                self._chunks.clear()
            else:
                chunks = tuple(self._chunks.popleft() for _ in range(max(0, max_chunks)))
            progress = self._latest_progress
            self._latest_progress = None
            dropped = self._dropped_render_frames
            terminals = tuple(self._terminal_events)
            self._terminal_events.clear()
            logs = tuple(self._logs)
            self._logs.clear()
        return UiBatch(
            chunks=chunks,
            latest_progress=progress,
            dropped_render_frames=dropped,
            terminal_events=terminals,
            log_lines=logs,
        )

    def reset_run_counters(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._latest_progress = None
            self._dropped_render_frames = 0
