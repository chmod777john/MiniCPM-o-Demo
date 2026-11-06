"""Thin client for the backend-server protocol."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Optional
from urllib.parse import quote, urlsplit, urlunsplit

import httpx
import websockets

from gateway_modules.worker_backend_trace import create_local_trace, metadata_from_obj


def _join_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def _ws_url_for(base_url: str, path: str) -> str:
    parsed = urlsplit(_join_url(base_url, path))
    if parsed.scheme == "http":
        scheme = "ws"
    elif parsed.scheme == "https":
        scheme = "wss"
    else:
        scheme = parsed.scheme
    return urlunsplit((scheme, parsed.netloc, parsed.path, parsed.query, parsed.fragment))


class RemoteBackendSession:
    """One remote backend session using init/push/pull/close primitives."""

    def __init__(
        self,
        *,
        base_url: str,
        mode: str,
        session_id: Optional[str] = None,
        ws_path: str = "/backend",
        close_timeout_s: float = 30.0,
        max_ws_size: int = 128 * 1024 * 1024,
        trace_id: Optional[str] = None,
        worker_connection_id: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.mode = mode
        self.session_id = session_id
        self.ws_path = ws_path
        self.close_timeout_s = close_timeout_s
        self.max_ws_size = max_ws_size
        self.trace_id = trace_id
        self.worker_connection_id = worker_connection_id
        self._ws: Any = None
        self._closed = False
        self._trace = None

    async def _finish_trace(self) -> None:
        # Receiving session.closed is a terminal protocol boundary even when
        # the caller does not subsequently call close()/aclose(). Detach first
        # so concurrent terminal paths cannot close the same recorder twice.
        trace, self._trace = self._trace, None
        if trace is not None:
            trace.emit("connection_close", direction="worker_to_backend")
            await trace.close()

    @property
    def initialized(self) -> bool:
        return self._ws is not None and self.session_id is not None and not self._closed

    async def init(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self._ws is not None:
            raise RuntimeError("backend session is already initialized")

        init_params = dict(params or {})
        init_params.setdefault("mode", self.mode)
        # session identity 由 backend 分配：不向 init 发送建议的 session_id（见协议 schema §3.1）。
        # backend 在 session.created 中回传真实 id，下面 pull 后读回。
        init_params.pop("session_id", None)

        ws_url = _ws_url_for(self.base_url, self.ws_path)
        parsed = urlsplit(ws_url)
        query = parsed.query
        extra = []
        if self.trace_id:
            extra.append(f"trace_id={quote(str(self.trace_id), safe='')}")
        if self.worker_connection_id:
            extra.append(f"worker_connection_id={quote(str(self.worker_connection_id), safe='')}")
        if extra:
            query = "&".join(filter(None, [query, *extra]))
            ws_url = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, parsed.fragment))
        self._trace = create_local_trace("worker_backend", self.trace_id)
        if self._trace:
            self._trace.emit("connection_start", direction="worker_to_backend")
        connect_started = time.monotonic_ns()
        self._ws = await websockets.connect(
            ws_url,
            max_size=self.max_ws_size,
            ping_interval=None,
        )
        if self._trace:
            self._trace.emit("connection_ready", direction="worker_to_backend", duration_ns=time.monotonic_ns() - connect_started)
        init_message = {
            "type": "session.init",
            "payload": init_params,
        }
        init_frame = json.dumps(init_message)
        send_started = time.monotonic_ns()
        if self._trace:
            self._trace.emit("frame_send_started", direction="worker_to_backend", **metadata_from_obj(init_message))
        await self._ws.send(init_frame)
        if self._trace:
            self._trace.emit("frame_send_done", direction="worker_to_backend", duration_ns=time.monotonic_ns() - send_started, **metadata_from_obj(init_message))

        event = await self.pull()
        if event.get("type") == "session.closed":
            # backend 在准备阶段就拒绝了会话（例如协议版本不对）：把带原因的关闭事件原样交给调用方。
            return event
        if event.get("type") not in {"session.created", "initialized"}:
            raise RuntimeError(f"backend init returned unexpected event: {event.get('type')}")
        if event.get("session_id"):
            self.session_id = str(event["session_id"])
        return event

    async def push(self, input_payload: Dict[str, Any]) -> None:
        if self._ws is None or self._closed:
            raise RuntimeError("backend session is not active")
        message = {
            "type": "input.append",
            "input": input_payload,
        }
        frame = json.dumps(message)
        send_started = time.monotonic_ns()
        if self._trace:
            self._trace.emit("frame_send_started", direction="worker_to_backend", **metadata_from_obj(message))
        await self._ws.send(frame)
        if self._trace:
            self._trace.emit("frame_send_done", direction="worker_to_backend", duration_ns=time.monotonic_ns() - send_started, **metadata_from_obj(message))

    async def pull(self) -> Dict[str, Any]:
        if self._ws is None:
            raise RuntimeError("backend session WebSocket is not connected")
        recv_started = time.monotonic_ns()
        if self._trace:
            self._trace.emit("frame_receive_wait_started", direction="backend_to_worker")
        raw = await self._ws.recv()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        event = json.loads(raw)
        if not isinstance(event, dict):
            raise RuntimeError("backend event must be a JSON object")
        if event.get("type") == "session.created" and event.get("session_id"):
            self.session_id = str(event["session_id"])
        if event.get("type") == "session.closed":
            self._closed = True
        if self._trace:
            self._trace.emit("frame_received", direction="backend_to_worker", duration_ns=time.monotonic_ns() - recv_started, **metadata_from_obj(event))
            if event.get("session_id"):
                self._trace.set_session_id(event["session_id"])
        if event.get("type") == "session.closed":
            await self._finish_trace()
        return event

    async def unary(self, method: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Generic one-shot RPC to the backend. The only method today is "close"."""
        payload = payload or {}
        if method in {"close", "backend.close", "session.close"}:
            return await self.close(reason=str(payload.get("reason") or "client_closed"))
        raise ValueError(f"unsupported backend unary method: {method}")

    async def close(self, *, reason: str = "client_closed") -> Dict[str, Any]:
        if self._closed:
            if self._ws is not None:
                await self._ws.close()
                self._ws = None
            await self._finish_trace()
            return {"ok": True, "session_id": self.session_id, "closed": True}

        result: Dict[str, Any]
        if self.session_id is not None:
            async with httpx.AsyncClient(timeout=self.close_timeout_s) as client:
                response = await client.post(
                    _join_url(self.base_url, f"/sessions/{self.session_id}/close"),
                    json={"reason": reason},
                )
                response.raise_for_status()
                result = response.json()
        else:
            result = {"ok": True, "session_id": None, "closed": True}

        self._closed = True
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
        await self._finish_trace()
        return result

    async def aclose(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
        self._closed = True
        await self._finish_trace()
