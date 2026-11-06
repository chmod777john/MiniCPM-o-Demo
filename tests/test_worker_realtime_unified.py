"""Worker exposes one realtime API and owns public-mode normalization."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import worker as worker_module
from runtime.events import RuntimeEvent


class _FakeRuntimeSession:
    instances: list["_FakeRuntimeSession"] = []

    def __init__(self, *, backend_base_url: str, mode: str, session_id=None, **trace_options) -> None:
        self.backend_base_url = backend_base_url
        self.mode = mode
        self.session_id = session_id
        self.init_params = None
        self.pushed = []
        self._stop = asyncio.Event()
        self.pull_finished = False
        self.transport_closed = False
        self.__class__.instances.append(self)

    async def init(self, params=None):
        self.init_params = dict(params or {})
        self.session_id = "sess_fake"
        return RuntimeEvent(
            channel="session",
            payload={
                "event": {
                    "type": "session.created",
                    "session_id": self.session_id,
                    "mode": self.mode,
                }
            },
        )

    async def push(self, payload):
        self.pushed.append(payload)

    async def pull(self):
        try:
            await self._stop.wait()
        finally:
            self.pull_finished = True
        return RuntimeEvent(
            channel="session",
            payload={
                "event": {
                    "type": "session.closed",
                    "session_id": self.session_id,
                    "reason": "closed",
                }
            },
        )

    async def unary(self, method, payload=None):
        assert method == "close"
        self._stop.set()
        return RuntimeEvent(
            channel="session",
            payload={
                "event": {
                    "type": "session.closed",
                    "session_id": self.session_id,
                    "reason": (payload or {}).get("reason", "client_closed"),
                }
            },
        )

    async def aclose(self):
        self.transport_closed = True


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("chat", "turn_based"),
        ("turn_based", "turn_based"),
        ("audio", "full_duplex"),
        ("video", "full_duplex"),
        ("omni", "full_duplex"),
        ("full_duplex", "full_duplex"),
    ],
)
def test_public_modes_normalize(mode: str, expected: str) -> None:
    assert worker_module._normalize_runtime_mode(mode, source="test") == expected


def test_session_mode_payload_precedence_and_default() -> None:
    init = {"type": "session.init", "payload": {"mode": "turn_based"}}
    assert worker_module._resolve_runtime_mode(init, "chat") == "turn_based"
    assert worker_module._resolve_runtime_mode(
        {"type": "session.init", "payload": {"input_mode": "omni"}}, None
    ) == "full_duplex"
    assert worker_module._resolve_runtime_mode(
        {"type": "session.init", "payload": {}}, None
    ) == "full_duplex"


@pytest.mark.parametrize(("url_mode", "runtime_mode", "input_mode"), [
    ("chat", "turn_based", None), ("audio", "full_duplex", "audio"),
    ("video", "full_duplex", "omni"), ("omni", "full_duplex", "omni"),
])
def test_url_mode_alone_builds_backend_fields(url_mode, runtime_mode, input_mode):
    original = {"type": "session.init", "payload": {"protocol_version": "5"}}
    mode, prepared = worker_module._resolve_runtime_init(original, url_mode)
    assert mode == runtime_mode
    assert prepared["mode"] == runtime_mode
    assert prepared.get("input_mode") == input_mode
    assert original["payload"] == {"protocol_version": "5"}


def test_conflicting_modes_are_rejected() -> None:
    with pytest.raises(RuntimeError, match="conflicting session modes"):
        worker_module._resolve_runtime_mode(
            {"type": "session.init", "payload": {"mode": "turn_based"}},
            "audio",
        )


def test_worker_route_table_has_only_unified_realtime_endpoint() -> None:
    paths = {getattr(route, "path", None) for route in worker_module.app.routes}
    assert "/v1/realtime" in paths
    assert "/v1/worker/chat" not in paths
    assert "/v1/worker/duplex" not in paths


def test_worker_dispatches_init_mode_without_gateway_path_split(monkeypatch) -> None:
    _FakeRuntimeSession.instances.clear()
    monkeypatch.setattr(worker_module, "BackendRuntimeSession", _FakeRuntimeSession)
    monkeypatch.setitem(worker_module.WORKER_CONFIG, "backend_server_url", "http://backend.test")

    with TestClient(worker_module.app) as client:
        with client.websocket_connect("/v1/realtime?mode=chat") as ws:
            ws.send_json(
                {
                    "type": "session.init",
                    "payload": {"mode": "turn_based", "client": "unit-test"},
                }
            )
            created = ws.receive_json()
            assert created["mode"] == "turn_based"
            ws.send_json({"type": "session.close", "reason": "test_done"})
            closed = ws.receive_json()
            assert closed["reason"] == "test_done"

    runtime = _FakeRuntimeSession.instances[-1]
    assert runtime.mode == "turn_based"
    assert runtime.init_params["mode"] == "turn_based"
    assert runtime.init_params["client"] == "unit-test"
    assert worker_module.worker.state.status.value == "idle"


@pytest.fixture
def worker_client(monkeypatch):
    _FakeRuntimeSession.instances.clear()
    monkeypatch.setattr(worker_module, "BackendRuntimeSession", _FakeRuntimeSession)
    monkeypatch.setitem(worker_module.WORKER_CONFIG, "backend_server_url", "http://backend.test")
    with TestClient(worker_module.app) as client:
        yield client


@pytest.mark.parametrize(("mode", "input_mode"), [("audio", "audio"), ("video", "omni")])
def test_fc_explicit_mode_trace_and_runtime_cleanup(worker_client, tmp_path, monkeypatch, mode, input_mode):
    monkeypatch.setenv("O5_NETWORK_TRACE_DIR", str(tmp_path))
    with worker_client.websocket_connect(f"/v1/realtime?mode={mode}&trace_id=fc-init") as ws:
        ws.send_json({"type": "session.init", "payload": {
            "protocol_version": "5", "input_mode": input_mode, "system_prompt": "private-prompt",
        }})
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "input.append", "input": {
            "input_id": "unit-1", "audio_base64": "private-audio",
        }})
        ws.send_json({"type": "session.close"})
        assert ws.receive_json()["type"] == "session.closed"
    for _ in range(100):
        worker_client.portal.call(lambda: asyncio.sleep(0.01))
        files = list((tmp_path / "worker").glob("*.jsonl"))
        if files and '"trace_summary"' in files[0].read_text():
            break
    runtime = _FakeRuntimeSession.instances[-1]
    assert runtime.init_params["input_mode"] == input_mode
    assert runtime.init_params["mode"] == "full_duplex"
    assert runtime.pushed[0]["input_id"] == "unit-1"
    assert runtime.pull_finished
    assert runtime.transport_closed
    assert worker_module.worker.state.is_idle
    content = next((tmp_path / "worker").glob("*.jsonl")).read_text()
    rows = [json.loads(line) for line in content.splitlines()]
    assert rows[-1]["event"] == "trace_summary" and rows[-1]["dropped_events"] == 0
    assert any(row["event"] == "connection_close" for row in rows)
    assert any(row.get("input_id") == "unit-1" for row in rows)
    assert any(row.get("session_id") == "sess_fake" for row in rows)
    assert "private-prompt" not in content and "private-audio" not in content


@pytest.mark.parametrize("invalid", [[], {"type": "input.append"}, {
    "type": "session.init", "payload": {"mode": "chat"},
}])
def test_invalid_admission_does_not_poison_next_session(worker_client, invalid):
    with worker_client.websocket_connect("/v1/realtime?mode=audio") as ws:
        ws.send_json(invalid)
        assert ws.receive_json()["reason"] == "backend_error"
    with worker_client.websocket_connect("/v1/realtime?mode=audio") as ws:
        ws.send_json({"type": "session.init", "payload": {}})
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.close"})
        ws.receive_json()


def test_init_timeout_releases_admission_reservation(worker_client, monkeypatch):
    monkeypatch.setattr(worker_module, "_REALTIME_ADMISSION_TIMEOUT_S", 0.02)
    with worker_client.websocket_connect("/v1/realtime?mode=audio") as ws:
        assert ws.receive_json()["reason"] == "backend_error"
    with worker_client.websocket_connect("/v1/realtime?mode=audio") as ws:
        ws.send_json({"type": "session.init", "payload": {}})
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.close"})
        ws.receive_json()


def test_one_active_session_rejects_second_and_recovers(worker_client):
    with worker_client.websocket_connect("/v1/realtime?mode=audio") as first:
        first.send_json({"type": "session.init", "payload": {}})
        first.receive_json()
        with pytest.raises(WebSocketDisconnect) as error:
            with worker_client.websocket_connect("/v1/realtime?mode=audio"):
                pass
        assert error.value.code == 1013
        first.send_json({"type": "session.close"})
        first.receive_json()
    with worker_client.websocket_connect("/v1/realtime?mode=audio") as next_session:
        next_session.send_json({"type": "session.init", "payload": {}})
        assert next_session.receive_json()["type"] == "session.created"
        next_session.send_json({"type": "session.close"})
        next_session.receive_json()


@pytest.mark.parametrize(("url_mode", "input_mode"), [("audio", "audio"), ("video", "omni")])
def test_url_only_audio_video_reaches_runtime(worker_client, url_mode, input_mode):
    with worker_client.websocket_connect(f"/v1/realtime?mode={url_mode}") as ws:
        ws.send_json({"type": "session.init", "payload": {"protocol_version": "5", "fc_duplex": True}})
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.close"})
        ws.receive_json()
    assert _FakeRuntimeSession.instances[-1].init_params["input_mode"] == input_mode


@pytest.mark.parametrize(("url_mode", "compatibility"), [
    ("audio", {"input_mode": "omni"}), ("video", {"input_mode": "audio"}),
    ("audio", {"mode": "video"}), ("video", {"mode": "audio"}),
    ("audio", {"input_mode": "invalid"}),
])
def test_modality_conflict_rejects_before_backend_creation(worker_client, url_mode, compatibility):
    with worker_client.websocket_connect(f"/v1/realtime?mode={url_mode}") as ws:
        ws.send_json({"type": "session.init", "payload": {"protocol_version": "5", **compatibility}})
        assert ws.receive_json()["reason"] == "input_mode_error"
    assert _FakeRuntimeSession.instances == []


@pytest.mark.parametrize("pending_type", ["response.output.delta", "session.closed"])
def test_pending_pull_cannot_send_after_client_terminal(monkeypatch, caplog, pending_type):
    """Closing the socket yields to a pull that was already awaiting its result."""
    async def scenario():
        pull_started = asyncio.Event()
        release_pull = asyncio.Event()

        class Runtime(_FakeRuntimeSession):
            async def pull(self):
                pull_started.set()
                try:
                    await release_pull.wait()
                    return RuntimeEvent(channel="session", payload={"event": {
                        "type": pending_type, "session_id": self.session_id,
                        "input_id": "input-1", "kind": "audio",
                    }})
                finally:
                    self.pull_finished = True

        class Socket:
            query_params = {}

            def __init__(self):
                self.read_count = 0
                self.closed = False
                self.sent = []
                self.sends_after_close = 0

            async def accept(self):
                pass

            async def receive_text(self):
                self.read_count += 1
                if self.read_count == 1:
                    return json.dumps({"type": "session.init", "payload": {}})
                await pull_started.wait()
                return json.dumps({"type": "session.close", "reason": "test_done"})

            async def send_json(self, payload):
                if self.closed:
                    self.sends_after_close += 1
                    raise RuntimeError('Cannot call "send" once a close message has been sent.')
                self.sent.append(payload)

            async def close(self, **kwargs):
                self.closed = True
                release_pull.set()
                # Deterministically give backend_to_client its pending result
                # before client_to_backend finishes and the supervisor cancels it.
                await asyncio.sleep(0)

        monkeypatch.setattr(worker_module, "BackendRuntimeSession", Runtime)
        monkeypatch.setattr(worker_module, "create_local_trace", lambda *a: None)
        monkeypatch.setattr(worker_module, "_REALTIME_ADMISSION_LOCK", asyncio.Lock())
        monkeypatch.setattr(worker_module, "worker", worker_module.RemoteBackendWorker(
            backend_server_url="http://backend.test"))
        monkeypatch.setitem(worker_module.WORKER_CONFIG, "backend_server_url", "http://backend.test")
        ws = Socket()
        await asyncio.wait_for(worker_module._handle_remote_backend_runtime_ws(ws, query_mode="audio"), 2)
        assert [e["type"] for e in ws.sent] == ["session.created", "session.closed"]
        assert ws.sent[-1]["reason"] == "test_done"
        assert ws.sends_after_close == 0
        runtime = Runtime.instances[-1]
        assert runtime.pull_finished and runtime.transport_closed
        assert worker_module.worker.state.is_idle

    asyncio.run(scenario())
    assert "Remote backend runtime failed" not in caplog.text
