"""Optional, payload-free Gateway timing trace.

The recorder uses a bounded in-memory queue and a background writer. Failure or
backpressure drops diagnostic events; it must never affect WebSocket forwarding.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

SCHEMA = "network-trace.v1"
MAX_SESSION_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024
MAX_SESSION_FILES = 2000
RETENTION_SECONDS = 7 * 24 * 60 * 60
QUEUE_SIZE = 4096
INPUT_START_MAX_ENTRIES = 1024
INPUT_START_TTL_NS = 120 * 1_000_000_000
_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]+")
_CLOCK_ID = uuid.uuid4().hex
_STORAGE_LOCK = threading.Lock()
_SUMMARY_RESERVE_BYTES = 1024
_LAST_PRUNE_NS: Dict[str, int] = {}


def _safe(value: Optional[str], limit: int = 160) -> Optional[str]:
    if not value:
        return None
    return _SAFE_ID.sub("_", value)[:limit] or None


def frame_metadata(raw: Any) -> Dict[str, Any]:
    """Return only frame byte count and allow-listed protocol identifiers."""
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
        text = ""
        byte_count = 0
    try:
        frame = json.loads(text)
    except (TypeError, ValueError):
        return {"bytes": byte_count}
    return metadata_from_obj(frame, byte_count=byte_count)


def metadata_from_obj(frame: Any, *, byte_count: Optional[int] = None) -> Dict[str, Any]:
    """Use an already parsed business frame without re-decoding media JSON."""
    result: Dict[str, Any] = {}
    if byte_count is not None:
        result["bytes"] = byte_count
    if not isinstance(frame, dict):
        return result
    frame_type = frame.get("type")
    if isinstance(frame_type, str):
        result["frame_type"] = frame_type[:80]
    if isinstance(frame.get("kind"), str):
        result["frame_kind"] = frame["kind"][:40]
    for key in ("input_id", "unit_index", "event_id", "response_id"):
        value = frame.get(key)
        if value is None and key == "input_id" and isinstance(frame.get("input"), dict):
            value = frame["input"].get(key)
        if isinstance(value, (str, int)):
            result[key] = value if isinstance(value, int) else _safe(value, 120)
    for key in ("input_id", "event_id", "unit_index", "tool_call_id", "response_id"):
        value = frame.get(key)
        if value is None and key == "input_id":
            nested_input = frame.get("input")
            if isinstance(nested_input, dict):
                value = nested_input.get("input_id")
        if isinstance(value, (str, int)):
            result["related_frame_id"] = f"{key}:{_safe(str(value), 100)}"
            break
    # Deliberately never include arbitrary frame fields, media payload, or hashes.
    return result


class InputStartWindow:
    """Bounded input start times used for one-to-many worker output correlation."""

    def __init__(self, *, max_entries: int = INPUT_START_MAX_ENTRIES, ttl_ns: int = INPUT_START_TTL_NS):
        self.max_entries = max_entries
        self.ttl_ns = ttl_ns
        self._starts: "OrderedDict[str, int]" = OrderedDict()

    def _prune(self, now_ns: int) -> None:
        expired = [key for key, start in self._starts.items() if now_ns - start > self.ttl_ns]
        for key in expired:
            self._starts.pop(key, None)
        while len(self._starts) > self.max_entries:
            self._starts.popitem(last=False)

    def put(self, related_frame_id: str, start_ns: int) -> None:
        self._prune(start_ns)
        self._starts.pop(related_frame_id, None)
        self._starts[related_frame_id] = start_ns
        self._prune(start_ns)

    def get(self, related_frame_id: Optional[str], now_ns: int) -> Optional[int]:
        if not related_frame_id:
            return None
        self._prune(now_ns)
        return self._starts.get(related_frame_id)


def _prune(directory: Path) -> None:
    """Best-effort retention and total-cap cleanup, performed only at startup."""
    try:
        files = sorted(
            (p for p in directory.glob("*.jsonl") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        now = time.time()
        total = sum(p.stat().st_size for p in files)
        while files and (
            len(files) > MAX_SESSION_FILES
            or total > MAX_TOTAL_BYTES
            or now - files[0].stat().st_mtime > RETENTION_SECONDS
        ):
            oldest = files.pop(0)
            size = oldest.stat().st_size
            oldest.unlink(missing_ok=True)
            total -= size
    except Exception:
        logger.debug("network trace retention cleanup failed", exc_info=True)


class GatewayTrace:
    """One connection's bounded trace stream; disabled unless explicitly configured."""

    def __init__(self, directory: str, *, identity: Dict[str, Any], node: str = "gateway"):
        self.directory = Path(directory)
        self.connection_id = uuid.uuid4().hex
        self.instance_id = _safe(os.environ.get("HOSTNAME")) or f"pid-{os.getpid()}"
        self.trace_id = _safe(str(identity.get("trace_id") or ""))
        self.page_session_id = _safe(str(identity.get("page_session_id") or ""))
        self.client_id = _safe(str(identity.get("client_id") or ""))
        self.node = node
        self.api_session_id: Optional[str] = None
        self._seq = {"up": 0, "down": 0, "internal": 0}
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_SIZE)
        self._path = self.directory / f"{self.connection_id}.jsonl"
        self._bytes_written = 0
        self._closed = False
        self._event_seq = 0
        self._dropped_events = 0
        self._capped_events = 0
        self._writer_task = asyncio.create_task(self._writer())

    def new_frame_seq(self, direction: str) -> int:
        direction = direction if direction in self._seq else "internal"
        self._seq[direction] += 1
        return self._seq[direction]

    def set_api_session(self, session_id: Optional[str]) -> None:
        self.api_session_id = _safe(session_id)

    def emit(
        self,
        event: str,
        *,
        direction: str = "internal",
        mono_ns: Optional[int] = None,
        local_frame_seq: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> None:
        if self._closed:
            return
        self._event_seq += 1
        record: Dict[str, Any] = {
            "schema": SCHEMA,
            "trace_id": self.trace_id,
            "page_session_id": self.page_session_id,
            "client_id": self.client_id,
            "api_session_id": self.api_session_id,
            "node": self.node,
            "instance_id": self.instance_id,
            "connection_id": self.connection_id,
            "clock_id": _CLOCK_ID,
            "event_seq": self._event_seq,
            "direction": direction,
            "local_frame_seq": local_frame_seq,
            "event": event,
            "mono_ns": mono_ns if mono_ns is not None else time.monotonic_ns(),
        }
        if metadata:
            record.update(metadata)
        record.update(extra)
        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            # Never await queue capacity on the WebSocket path.
            self._dropped_events += 1
            return

    async def _writer(self) -> None:
        try:
            await asyncio.to_thread(self._prepare_storage)
        except Exception:
            self._closed = True
            return
        batch = []
        while True:
            stop = False
            timed_out = False
            try:
                record = await asyncio.wait_for(self._queue.get(), timeout=0.02)
            except asyncio.TimeoutError:
                record = None
                timed_out = True
            if record is None and not timed_out:
                stop = True
            if record is not None:
                batch.append(record)
                while len(batch) < 128:
                    try:
                        more = self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if more is None:
                        stop = True
                        record = None
                        break
                    batch.append(more)
            if batch:
                try:
                    lines = []
                    size = self._bytes_written
                    for index, event in enumerate(batch):
                        line = (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                        if size + len(line) > MAX_SESSION_BYTES - _SUMMARY_RESERVE_BYTES:
                            self._capped_events += len(batch) - index
                            break
                        lines.append(line)
                        size += len(line)
                    if lines:
                        await asyncio.to_thread(self._append, b"".join(lines))
                        self._bytes_written = size
                except Exception:
                    logger.debug("network trace write failed", exc_info=True)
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
        with _STORAGE_LOCK:
            self.directory.mkdir(parents=True, exist_ok=True)
            _prune(self.directory)
            _LAST_PRUNE_NS[str(self.directory)] = time.monotonic_ns()

    def _append(self, line: bytes) -> None:
        with _STORAGE_LOCK:
            with self._path.open("ab") as stream:
                stream.write(line)
            now = time.monotonic_ns()
            if now - _LAST_PRUNE_NS.get(str(self.directory), 0) >= 5_000_000_000:
                _prune(self.directory)
                _LAST_PRUNE_NS[str(self.directory)] = now

    async def close(self) -> None:
        self._closed = True
        if self._writer_task.done():
            return
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            # Avoid waiting for storage; let writer drain and caller proceed.
            try:
                await asyncio.wait_for(self._queue.put(None), timeout=0.01)
            except Exception:
                self._writer_task.cancel()
                return
        try:
            await asyncio.wait_for(self._writer_task, timeout=1.0)
        except Exception:
            self._closed = True
            self._writer_task.cancel()


def create_gateway_trace(identity: Dict[str, Any]) -> Optional[GatewayTrace]:
    """Construct a trace only when O5_NETWORK_TRACE_DIR is explicitly set."""
    directory = os.environ.get("O5_NETWORK_TRACE_DIR")
    if not directory:
        return None
    try:
        return GatewayTrace(directory, identity=identity)
    except Exception:
        logger.debug("network trace initialization failed", exc_info=True)
        return None
