"""Opt-in, payload-free local timing trace for Worker/backend WebSockets.

The recorder is deliberately best-effort: a bounded in-memory queue drops
events under pressure, and file errors never propagate into request handling.
Only explicitly allow-listed metadata can enter the trace.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

SCHEMA = "network-trace.v1"
QUEUE_SIZE = 2048
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_FILES = 2000
MAX_TOTAL_BYTES = 512 * 1024 * 1024
RETENTION_SECONDS = 7 * 24 * 60 * 60
PRUNE_INTERVAL_NS = 5 * 1_000_000_000
_STORAGE_LOCK = threading.Lock()
_LAST_PRUNE_NS = 0
_CLOCK_ID = uuid.uuid4().hex
_SUMMARY_RESERVE_BYTES = 1024
_SAFE_ID = re.compile(r"[^A-Za-z0-9_.:-]+")
_SAFE_FIELDS = {
    "direction", "stage", "frame_type", "frame_kind", "related_frame_id", "session_id",
    "input_id", "unit_index", "response_id", "local_frame_seq", "bytes",
    "duration_ns", "await_ns", "queue_wait_ns", "elapsed_ns", "queue_depth",
    "reason", "error_kind", "mode", "worker_id", "backend_session_id",
    "worker_connection_id",
}


def _safe_id(value: Any, limit: int = 160) -> Optional[str]:
    if value is None or value == "":
        return None
    return _SAFE_ID.sub("_", str(value))[:limit] or None


def frame_metadata(raw: Any) -> dict[str, Any]:
    """Extract small allow-listed frame metadata without retaining payload."""
    if isinstance(raw, str):
        byte_count = len(raw.encode("utf-8", errors="replace"))
        text = raw
    elif isinstance(raw, (bytes, bytearray, memoryview)):
        data = bytes(raw)
        byte_count = len(data)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = ""
    else:
        return {"bytes": 0}
    try:
        frame = json.loads(text)
    except (TypeError, ValueError):
        return {"bytes": byte_count}
    return metadata_from_obj(frame, byte_count=byte_count)


def metadata_from_obj(frame: Any, *, byte_count: Optional[int] = None) -> dict[str, Any]:
    """Extract allow-listed metadata from an already parsed frame.

    Callers on the WebSocket hot path should use this helper after their normal
    protocol parse. It avoids a second JSON parse (and an extra copy of large
    base64 audio/video frames) just for diagnostics.
    """
    result: dict[str, Any] = {}
    if byte_count is not None:
        result["bytes"] = max(0, int(byte_count))
    if not isinstance(frame, dict):
        return result
    frame_type = frame.get("type")
    if isinstance(frame_type, str):
        result["frame_type"] = frame_type[:80]
    if isinstance(frame.get("kind"), str):
        result["frame_kind"] = frame["kind"][:40]
    for key in ("input_id", "event_id", "unit_index", "response_id", "tool_call_id"):
        value = frame.get(key)
        if value is None and key == "input_id":
            nested = frame.get("input")
            if isinstance(nested, dict):
                value = nested.get("input_id")
        if isinstance(value, (str, int)):
            result["related_frame_id"] = f"{key}:{_safe_id(value, 100)}"
            if key == "input_id":
                result["input_id"] = _safe_id(value, 120)
            elif key == "unit_index":
                try:
                    result["unit_index"] = int(value)
                except (TypeError, ValueError, OverflowError):
                    pass
            break
    for key in ("session_id", "input_id", "response_id", "unit_index"):
        value = frame.get(key)
        if isinstance(value, (str, int)):
            if key == "unit_index":
                try:
                    result[key] = int(value)
                except (TypeError, ValueError, OverflowError):
                    pass
            else:
                result[key] = _safe_id(value, 120)
        elif key == "input_id" and isinstance(frame.get("input"), dict):
            value = frame["input"].get("input_id")
            if isinstance(value, (str, int)):
                result[key] = _safe_id(value, 120)
    return result


class LocalNetworkTrace:
    def __init__(self, node: str, trace_id: Optional[str], directory: str) -> None:
        self.node = node
        self.trace_id = _safe_id(trace_id)
        self.connection_id = uuid.uuid4().hex
        self.session_id: Optional[str] = None
        self._queue: asyncio.Queue[Optional[dict[str, Any]]] = asyncio.Queue(maxsize=QUEUE_SIZE)
        self._path = Path(directory) / node / f"{self.connection_id}.jsonl"
        self._root = Path(directory)
        self._bytes_written = 0
        self._closed = False
        self._event_seq = 0
        self._dropped_events = 0
        self._capped_events = 0
        self._writer_task = asyncio.create_task(self._writer())

    def set_session_id(self, session_id: Any) -> None:
        self.session_id = _safe_id(session_id)

    def emit(self, event: str, *, mono_ns: Optional[int] = None, **fields: Any) -> None:
        if self._closed:
            return
        self._event_seq += 1
        row: dict[str, Any] = {
            "schema": SCHEMA,
            "trace_id": self.trace_id,
            "node": self.node,
            "connection_id": self.connection_id,
            "clock_id": _CLOCK_ID,
            "event_seq": self._event_seq,
            "session_id": self.session_id,
            "event": str(event)[:80],
            "mono_ns": int(mono_ns if mono_ns is not None else time.monotonic_ns()),
        }
        for key, value in fields.items():
            if key not in _SAFE_FIELDS or value is None:
                continue
            if key in {"frame_type", "frame_kind", "direction", "stage", "reason", "error_kind", "mode"}:
                if isinstance(value, str):
                    row[key] = value[:100]
            elif key in {"related_frame_id", "session_id", "input_id", "response_id", "worker_id", "backend_session_id", "worker_connection_id"}:
                row[key] = _safe_id(value, 160)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                row[key] = value
        try:
            self._queue.put_nowait(row)
        except asyncio.QueueFull:
            self._dropped_events += 1
            return

    async def _writer(self) -> None:
        try:
            await asyncio.to_thread(self._prepare_storage)
        except Exception:
            self._closed = True
            return
        batch: list[dict[str, Any]] = []
        while True:
            timed_out = False
            try:
                record = await asyncio.wait_for(self._queue.get(), timeout=0.02)
            except asyncio.TimeoutError:
                record = None
                timed_out = True
            stop = record is None and not timed_out
            if record is not None:
                batch.append(record)
                while len(batch) < 128:
                    try:
                        item = self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if item is None:
                        stop = True
                        break
                    batch.append(item)
            try:
                if batch:
                    lines: list[bytes] = []
                    size = self._bytes_written
                    for index, row in enumerate(batch):
                        line = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                        if size + len(line) > MAX_FILE_BYTES - _SUMMARY_RESERVE_BYTES:
                            self._capped_events += len(batch) - index
                            break
                        lines.append(line)
                        size += len(line)
                    if lines:
                        await asyncio.to_thread(self._append, b"".join(lines))
                        self._bytes_written = size
            except Exception:
                self._closed = True
                return
            finally:
                batch.clear()
            if stop:
                summary = {
                    "schema": SCHEMA, "trace_id": self.trace_id, "node": self.node,
                    "connection_id": self.connection_id, "clock_id": _CLOCK_ID,
                    "event": "trace_summary", "mono_ns": time.monotonic_ns(),
                    "events_attempted": self._event_seq,
                    "dropped_events": self._dropped_events,
                    "capped_events": self._capped_events,
                }
                try:
                    line = (json.dumps(summary, separators=(",", ":")) + "\n").encode()
                    await asyncio.to_thread(self._append, line)
                except Exception:
                    pass
                return

    def _prepare_storage(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._prune(force=True)

    def _append(self, data: bytes) -> None:
        with _STORAGE_LOCK:
            with self._path.open("ab") as stream:
                stream.write(data)
            self._prune_locked()

    def _prune(self, *, force: bool = False) -> None:
        """Apply process/directory-wide retention from the background task."""
        with _STORAGE_LOCK:
            self._prune_locked(force=force)

    def _prune_locked(self, *, force: bool = False) -> None:
        global _LAST_PRUNE_NS
        now_ns = time.monotonic_ns()
        if not force and now_ns - _LAST_PRUNE_NS < PRUNE_INTERVAL_NS:
            return
        _LAST_PRUNE_NS = now_ns
        try:
            files = sorted(
                (path for path in self._root.glob("*/*.jsonl") if path.is_file()),
                key=lambda path: path.stat().st_mtime,
            )
            now = time.time()
            total = sum(path.stat().st_size for path in files)
            while files and (
                len(files) > MAX_FILES
                or total > MAX_TOTAL_BYTES
                or now - files[0].stat().st_mtime > RETENTION_SECONDS
            ):
                oldest = files.pop(0)
                size = oldest.stat().st_size
                oldest.unlink(missing_ok=True)
                total -= size
        except Exception:
            return

    async def close(self) -> None:
        self._closed = True
        if self._writer_task.done():
            return
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            try:
                await asyncio.wait_for(self._queue.put(None), timeout=0.01)
            except Exception:
                self._writer_task.cancel()
                self._closed = True
                return
        try:
            await asyncio.wait_for(self._writer_task, timeout=1.0)
        except Exception:
            self._closed = True
            self._writer_task.cancel()


def create_local_trace(node: str, trace_id: Any) -> Optional[LocalNetworkTrace]:
    directory = os.environ.get("O5_NETWORK_TRACE_DIR")
    if not directory:
        return None
    try:
        return LocalNetworkTrace(node, _safe_id(trace_id), directory)
    except Exception:
        return None
