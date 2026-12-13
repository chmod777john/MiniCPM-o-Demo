"""模型路由：每个模型独立的 Worker 组与队列、强制关闭、Worker 连不上时重新排队、API-only 模式。

端到端部分起真实的 Gateway 应用（TestClient）+ 不带模型的假 Worker（uvicorn 线程），
不碰 GPU、不碰集群。
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from typing import Iterator, List

import pytest
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.testclient import TestClient

import config
import gateway
from gateway_modules.endpoints import EndpointError, EndpointRegistry, validate_endpoint_name
from gateway_modules.models import GatewayWorkerStatus
from gateway_modules.worker_pool import WorkerPool


# ---------------------------------------------------------------- 纯逻辑


def _pool() -> WorkerPool:
    return WorkerPool(worker_addresses=[])


def _add_idle(pool: WorkerPool, worker_id: str):
    from gateway_modules.worker_pool import WorkerConnection

    pool.workers[worker_id] = WorkerConnection(
        worker_id=worker_id, host="127.0.0.1", port=1, gpu_id=0, status=GatewayWorkerStatus.IDLE,
    )
    return pool.workers[worker_id]


def test_endpoint_names_are_validated() -> None:
    assert validate_endpoint_name("f9t4-rejection") == "f9t4-rejection"
    for bad in ("", "Upper", "-lead", "has space", "a/b", "x" * 41):
        with pytest.raises(EndpointError):
            validate_endpoint_name(bad)


def test_registry_create_delete_and_find() -> None:
    async def go() -> None:
        reg = EndpointRegistry(_pool)
        await reg.start()
        alpha = await reg.create("alpha")
        _add_idle(alpha, "w1")
        assert reg.find_worker("w1")[0] == "alpha"
        with pytest.raises(EndpointError):
            await reg.create("alpha")
        with pytest.raises(EndpointError, match="还有 1 个 Worker"):
            await reg.delete("alpha")
        with pytest.raises(EndpointError):
            await reg.delete("default")
        alpha.remove_worker("w1")
        await reg.delete("alpha")
        assert reg.names() == ["default"]
        await reg.stop()

    asyncio.run(go())


def test_removed_busy_worker_is_not_resurrected_on_release() -> None:
    async def go() -> None:
        pool = _pool()
        _add_idle(pool, "w1")
        _, future = pool.enqueue("audio_duplex")
        worker = future.result()
        assert pool.remove_worker("w1") is worker
        pool.release_worker(worker, request_type="audio_duplex", duration_s=3.0)
        assert "w1" not in pool.workers
        _, waiting = pool.enqueue("audio_duplex")     # 池里已经没有 Worker：只能排队
        assert not waiting.done()

    asyncio.run(go())


def test_drain_and_remove_removes_offline_worker_immediately() -> None:
    pool = _pool()
    worker = _add_idle(pool, "w1")
    worker.status = GatewayWorkerStatus.OFFLINE

    assert pool.drain_and_remove("w1") is worker
    assert "w1" not in pool.workers


def test_failed_release_marks_offline_instead_of_idle() -> None:
    async def go() -> None:
        pool = _pool()
        _add_idle(pool, "w1")
        _, future = pool.enqueue("audio_duplex")
        worker = future.result()
        pool.release_worker(worker, failed=True)
        assert worker.status == GatewayWorkerStatus.OFFLINE and not worker.is_idle

    asyncio.run(go())


# ---------------------------------------------------------------- 端到端（假 Worker）


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _fake_worker_app(name: str, close_fields: dict, realtime_path: str) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"worker_status": "idle"}

    @app.websocket(realtime_path)
    async def duplex(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                raw = message.get("text")
                if raw is None:
                    await ws.send_bytes(message["bytes"])
                    continue
                frame = json.loads(raw)
                if frame.get("type") == "session.init":
                    await ws.send_json({"type": "session.created", "session_id": f"s_{name}_{time.time_ns()}",
                                        "worker": name,
                                        "input_mode": (frame.get("payload") or {}).get("input_mode"),
                                        "received_payload": frame.get("payload"),
                                        "transport_mode": ws.query_params.get("mode"),
                                        "source_mode": ws.query_params.get("source_mode")})
                elif frame.get("type") == "session.close":
                    await ws.send_json({"type": "session.closed", "reason": "client", **close_fields})
                    return
                elif frame.get("type") == "opaque.echo":
                    await ws.send_text(raw)
                elif frame.get("type") == "opaque.emit":
                    for event in frame.get("events", []):
                        await ws.send_text(event)
                else:
                    await ws.send_json({"type": "echo", "worker": name})
        except WebSocketDisconnect:
            pass

    return app


class _FakeWorker:
    def __init__(self, name: str, *, close_fields=None, realtime_path="/v1/realtime") -> None:
        self.name = name
        self.port = _free_port()
        self.server = uvicorn.Server(uvicorn.Config(_fake_worker_app(name, close_fields or {}, realtime_path), host="127.0.0.1",
                                                    port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> "_FakeWorker":
        self.thread.start()
        for _ in range(100):
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("fake worker did not start")

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)


@pytest.fixture
def gw(monkeypatch) -> Iterator[TestClient]:
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setattr(config.get_config().recording, "enabled", False)    # 不往仓库里写会话录音
    monkeypatch.setitem(gateway.GATEWAY_CONFIG, "workers", [])
    with TestClient(gateway.app) as client:
        yield client


def _register(client: TestClient, endpoint: str, worker_id: str, port: int, **model) -> None:
    async def go() -> None:
        pool = gateway.endpoint_registry.get(endpoint) or await gateway.endpoint_registry.create(endpoint)
        model.setdefault("profile_id", endpoint)
        await pool.register_worker(worker_id=worker_id, endpoint=f"127.0.0.1:{port}", model_info=model)

    client.portal.call(go)


def _open(client: TestClient, endpoint: str, mode: str = "audio"):
    pool = gateway.endpoint_registry.get(endpoint)
    model_id = next(iter(pool.workers.values())).model_info["profile_id"]
    ws = client.websocket_connect(f"/v1/realtime?model={model_id}&mode={mode}")
    return ws.__enter__(), ws


def _until(ws, wanted: str) -> List[dict]:
    seen = []
    while True:
        frame = ws.receive_json()
        seen.append(frame)
        if frame.get("type") == wanted:
            return seen


def test_each_endpoint_routes_to_its_own_workers(gw: TestClient) -> None:
    with _FakeWorker("A") as a, _FakeWorker("B") as b:
        _register(gw, "alpha", "wa", a.port, profile_id="model-a")
        _register(gw, "beta", "wb", b.port, profile_id="model-b")
        for endpoint, expected in (("alpha", "A"), ("beta", "B")):
            ws, cm = _open(gw, endpoint)
            ws.send_json({"type": "session.init"})
            assert _until(ws, "session.created")[-1]["worker"] == expected
            ws.send_json({"type": "session.close"})
            _until(ws, "session.closed")
            cm.__exit__(None, None, None)


def test_second_session_queues_until_the_worker_is_free(gw: TestClient) -> None:
    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port)
        first, cm1 = _open(gw, "alpha")
        first.send_json({"type": "session.init"})
        _until(first, "session.created")

        second, cm2 = _open(gw, "alpha")
        assert second.receive_json()["type"] == "session.queued"

        first.send_json({"type": "session.close"})
        _until(first, "session.closed")
        cm1.__exit__(None, None, None)

        assert _until(second, "session.queue_done")
        second.send_json({"type": "session.init"})
        assert _until(second, "session.created")[-1]["worker"] == "A"
        cm2.__exit__(None, None, None)


def test_force_close_ends_the_live_session(gw: TestClient) -> None:
    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port)
        ws, cm = _open(gw, "alpha")
        ws.send_json({"type": "session.init"})
        _until(ws, "session.created")
        assert gw.portal.call(lambda: _close_async("wa"))
        closed = _until(ws, "session.closed")[-1]
        assert closed["reason"] == "worker_removed"
        cm.__exit__(None, None, None)


async def _close_async(worker_id: str) -> bool:
    return gateway.live_sessions.request_close(worker_id, "worker_removed")


def test_unreachable_worker_is_marked_offline_and_session_requeued(gw: TestClient) -> None:
    with _FakeWorker("B") as b:
        _register(gw, "alpha", "a-dead", _free_port())      # 没人监听：注册时健康检查就会判离线
        _register(gw, "alpha", "b-live", b.port)

        async def pretend_dead_is_idle() -> None:            # 模拟「刚挂、健康检查还没发现」
            gateway.endpoint_registry.get("alpha").workers["a-dead"].status = GatewayWorkerStatus.IDLE

        gw.portal.call(pretend_dead_is_idle)
        ws, cm = _open(gw, "alpha")
        ws.send_json({"type": "session.init"})
        assert _until(ws, "session.created")[-1]["worker"] == "B"
        dead = gateway.endpoint_registry.get("alpha").workers["a-dead"]
        assert dead.status == GatewayWorkerStatus.OFFLINE
        cm.__exit__(None, None, None)


def test_unknown_endpoint_is_rejected(gw: TestClient) -> None:
    from starlette.websockets import WebSocketDisconnect as StarletteDisconnect

    with pytest.raises(StarletteDisconnect) as info:
        with gw.websocket_connect("/v1/realtime?model=nope&mode=audio") as ws:
            assert ws.receive_json()["error"]["code"] == "model_not_found"
            ws.receive_json()
    assert info.value.code == 4404


def test_info_is_public_and_hides_worker_addresses(gw: TestClient) -> None:
    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port, profile_id="model-a",
                  checkpoint_path="/private/checkpoint.pt", session_defaults={"tts_pad_protocol": "revised"})
        r = gw.get("/v1/info")
        assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "*"
        body = r.json()
        assert body["protocol_version"] == "5" and body["available_workers"] == 1
        assert body["realtime_paths"] == {"audio": "/v1/realtime?model=model-a&mode=audio",
                                          "video": "/v1/realtime?model=model-a&mode=video",
                                          "omni": "/v1/realtime?model=model-a&mode=omni"}
        assert body["models"] == [{"model": {"profile_id": "model-a", "model_family": "o5",
                                             "session_defaults": {"tts_pad_protocol": "revised"}},
                                   "workers": 1, "available": 1}]
        assert "127.0.0.1" not in r.text and str(a.port) not in r.text
        assert "/private" not in r.text
        assert body["workers"][0]["status"] == "idle"
        assert body["workers"][0]["draining"] is False


def test_info_rejects_ambiguous_models(gw: TestClient) -> None:
    with _FakeWorker("A") as a, _FakeWorker("B") as b:
        _register(gw, "alpha", "wa", a.port)
        _register(gw, "beta", "wb", b.port)
        assert gw.get("/v1/info").status_code == 503


def test_info_reports_real_busy_and_draining_status(gw: TestClient):
    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port)

        async def mark_busy():
            record = gateway.endpoint_registry.get("alpha").workers["wa"]
            record.status = GatewayWorkerStatus.DUPLEX_ACTIVE
            record.draining = True

        gw.portal.call(mark_busy)
        body = gw.get("/v1/info").json()
        assert body["available_workers"] == 0
        assert body["models"][0]["available"] == 0
        assert body["workers"][0]["status"] == "duplex_active"
        assert body["workers"][0]["draining"] is True


def test_legacy_registration_requires_explicit_dedicated_binding(gw, monkeypatch):
    from fastapi import HTTPException
    from gateway_modules.models import WorkerRegistrationRequest

    monkeypatch.setenv("GATEWAY_SINGLE_MODEL_ID", "served-model")
    with _FakeWorker("A") as a:
        async def register(payload):
            return await gateway.register_worker("legacy-worker", WorkerRegistrationRequest(**payload))

        gw.portal.call(register, {"endpoint": f"127.0.0.1:{a.port}"})
        assert gw.get("/v1/models").json()["data"][0]["id"] == "served-model"
        assert gw.get("/v1/info").json()["models"][0]["model"]["identity_source"] == "deployment_binding"
        with pytest.raises(HTTPException) as error:
            gw.portal.call(register, {"endpoint": f"127.0.0.1:{a.port}", "model_id": "other-model"})
        assert error.value.status_code == 409


def test_api_only_mode_hides_everything_else(gw: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(gateway, "_API_ONLY", True)
    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port)
        assert gw.get("/health").status_code == 200
        assert gw.get("/v1/info").status_code == 200
        assert gw.get("/v1/models").status_code == 200
        for path in ("/status", "/workers", "/api/queue", "/sessions", "/", "/admin", "/api/config/eta"):
            assert gw.get(path).status_code == 404, path


def test_lis_api_only_status_and_unit_metrics_passthrough(gw: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(gateway, "_API_ONLY", True)
    monkeypatch.setenv("GATEWAY_STATUS_GROUP_BY_POD", "1")
    monkeypatch.setenv("GATEWAY_LIS_CPP_WORKER", "1")
    monkeypatch.setenv("GATEWAY_ALLOW_SINGLE_MODEL_DEFAULT", "1")

    with _FakeWorker("cpp", realtime_path="/v1/worker/duplex") as worker:
        _register(gw, "default", "cpp-0", worker.port, profile_id="worker-model")
        status = gw.get("/status")
        assert status.status_code == 200
        assert status.json()["total_workers"] == 1
        assert status.json()["idle_workers"] == 1
        assert status.json()["running_tasks"] == []

        with gw.websocket_connect("/v1/realtime?model=lis-served-model&mode=omni&source_mode=audio") as ws:
            ws.send_json({"type": "session.init"})
            assert _until(ws, "session.created")[-1]["source_mode"] == "video"

            committed = '{ "type": "response.unit.committed", "unit_index": 0, "metrics": {"cost_llm_ms": 12.50, "future_field": [null, 3]} }'
            metrics = '{"type":"response.unit.metrics","unit_index":0,"input_id":"unit-0","missing":["cost_tts_ms"]}'
            ws.send_json({"type": "opaque.emit", "events": [committed, metrics]})
            assert [ws.receive_text(), ws.receive_text()] == [committed, metrics]

            ws.send_json({"type": "session.close"})
            _until(ws, "session.closed")


def test_messages_sent_while_queued_are_forwarded_after_dispatch(gw: TestClient) -> None:
    """排队期间客户端连接也一直在读（否则 uvicorn 暂停读 socket、ping 得不到 pong）；提前发来的消息按序缓存转发。"""

    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port)
        first, cm1 = _open(gw, "alpha")
        first.send_json({"type": "session.init"})
        _until(first, "session.created")

        second, cm2 = _open(gw, "alpha")
        second.send_json({"type": "session.init"})              # 还在排队就发
        second.send_json({"type": "ping-me"})
        assert second.receive_json()["type"] == "session.queued"

        first.send_json({"type": "session.close"})
        _until(first, "session.closed")
        cm1.__exit__(None, None, None)

        frames = _until(second, "echo")
        kinds = [f["type"] for f in frames]
        assert kinds.index("session.queue_done") < kinds.index("session.created") < kinds.index("echo")
        cm2.__exit__(None, None, None)


def test_disconnect_while_queued_releases_the_ticket(gw: TestClient) -> None:
    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port)
        first, cm1 = _open(gw, "alpha")
        first.send_json({"type": "session.init"})
        _until(first, "session.created")
        second, cm2 = _open(gw, "alpha")
        assert second.receive_json()["type"] == "session.queued"
        assert gateway.endpoint_registry.get("alpha").queue_length == 1
        cm2.__exit__(None, None, None)                           # 排队中断开
        for _ in range(50):
            if gateway.endpoint_registry.get("alpha").queue_length == 0:
                break
            time.sleep(0.1)
        assert gateway.endpoint_registry.get("alpha").queue_length == 0
        cm1.__exit__(None, None, None)


@pytest.mark.parametrize("query", ["", "&mode=unknown", "&mode=Omni"])
def test_model_rejects_unsupported_mode(gw: TestClient, query: str) -> None:
    """Current mainline routes by public model; audio/video/omni are valid capabilities."""
    from starlette.websockets import WebSocketDisconnect as StarletteDisconnect

    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port)
        with pytest.raises(StarletteDisconnect) as info:
            with gw.websocket_connect(f"/v1/realtime?model=alpha{query}") as ws:
                while True:
                    ws.receive_json()
        assert info.value.code == 1008


@pytest.mark.parametrize("mode", ["audio", "omni"])
def test_url_mode_does_not_rewrite_session_init(gw: TestClient, mode: str) -> None:
    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port)
        ws, cm = _open(gw, "alpha", mode=mode)
        ws.send_json({"type": "session.init", "payload": {"protocol_version": "5"}})
        created = _until(ws, "session.created")[-1]
        assert created["input_mode"] is None
        assert created["received_payload"] == {"protocol_version": "5"}
        assert created["transport_mode"] == mode
        ws.send_json({"type": "session.close"})
        _until(ws, "session.closed")
        cm.__exit__(None, None, None)


def test_video_keeps_explicit_omni_init_for_map(gw: TestClient) -> None:
    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port)
        ws, cm = _open(gw, "alpha", mode="video")
        ws.send_json({"type": "session.init", "payload": {"protocol_version": "4", "input_mode": "omni"}})
        assert _until(ws, "session.created")[-1]["input_mode"] == "omni"
        ws.send_json({"type": "session.close"})
        _until(ws, "session.closed")
        cm.__exit__(None, None, None)


def test_named_video_alias_stays_an_opaque_gateway_route(gw):
    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port)
        with gw.websocket_connect("/e/alpha/v1/realtime?mode=video") as ws:
            ws.send_json({"type": "session.init", "payload": {"protocol_version": "5"}})
            created = _until(ws, "session.created")[-1]
            assert created["transport_mode"] == "video"
            assert created["received_payload"] == {"protocol_version": "5"}
            ws.send_json({"type": "session.close"})
            _until(ws, "session.closed")


def test_dedicated_default_preserves_resolved_model_identity(gw: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("GATEWAY_ALLOW_SINGLE_MODEL_DEFAULT", "1")
    with _FakeWorker("A") as a:
        _register(gw, "alpha", "wa", a.port, profile_id="served-model")
        with gw.websocket_connect("/v1/realtime?mode=audio") as ws:
            ws.send_json({"type": "session.init"})
            assert _until(ws, "session.created")[-1]["worker"] == "A"
            ws.send_json({"type": "session.close"})
            _until(ws, "session.closed")
        with gw.websocket_connect("/v1/realtime?model=wrong&mode=audio") as ws:
            assert ws.receive_json()["error"]["code"] == "model_not_found"


def test_single_default_does_not_choose_between_two_models(gw, monkeypatch):
    monkeypatch.setenv("GATEWAY_ALLOW_SINGLE_MODEL_DEFAULT", "1")
    with _FakeWorker("A") as a, _FakeWorker("B") as b:
        _register(gw, "alpha", "wa", a.port)
        _register(gw, "beta", "wb", b.port)
        with gw.websocket_connect("/v1/realtime?mode=audio") as ws:
            assert ws.receive_json()["error"]["code"] == "model_required"


def test_gateway_no_longer_serves_application_pages(gw: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(gateway, "_API_ONLY", False)
    assert gw.get("/").json()["service"] == "o5-realtime-gateway"
    for path in ("/omni", "/audio_duplex", "/turnbased", "/mobile/", "/admin", "/docs/",
                 "/static/index.html", "/api/presets", "/api/assets/ref_audio", "/api/sessions", "/api/apps"):
        assert gw.get(path).status_code == 404, path


@pytest.mark.parametrize("retained", [False, True])
def test_real_relay_preserves_text_bytes_and_finalizes_trace(gw, tmp_path, monkeypatch, retained):
    """The default relay is opaque even when payload-free tracing is enabled."""
    monkeypatch.setenv("O5_NETWORK_TRACE_DIR", str(tmp_path))
    with _FakeWorker("opaque") as fake:
        _register(gw, "alpha", "wa", fake.port)
        query = "&ordinary_reconnect=1" if retained else ""
        with gw.websocket_connect(f"/v1/realtime?model=alpha&mode=audio{query}") as ws:
            ws.send_json({"type": "session.init", "payload": {"input_mode": "audio"}})
            _until(ws, "session.created")
            opaque = '{ "type" : "opaque.echo", "text" : "私密文本", "input_id" : "opaque-unit" }'
            ws.send_text(opaque)
            assert ws.receive_text() == opaque
            binary = b"\x00\xff\xfeopaque-binary"
            ws.send_bytes(binary)
            assert ws.receive_bytes() == binary
            ws.send_json({"type": "session.close"})
            _until(ws, "session.closed")
    for _ in range(100):
        files = list(tmp_path.glob("*.jsonl"))
        if files and '"trace_summary"' in files[0].read_text():
            break
        time.sleep(0.01)
    assert len(files) == 1
    content = files[0].read_text()
    rows = [json.loads(line) for line in content.splitlines()]
    assert rows[-1]["event"] == "trace_summary"
    assert rows[-1]["dropped_events"] == 0
    assert any(row.get("input_id") == "opaque-unit" for row in rows)
    assert any(str(row.get("api_session_id") or "").startswith("s_opaque_") for row in rows)
    assert "私密文本" not in content and "opaque-binary" not in content


@pytest.mark.parametrize("fatal", [False, True])
def test_gateway_quarantines_only_fatal_backend_close(gw, fatal):
    close_fields = {"reason": "backend_error"}
    if fatal:
        close_fields["backend_fatal"] = True
    with _FakeWorker("worker", close_fields=close_fields) as fake:
        _register(gw, "alpha", "wa", fake.port)
        with gw.websocket_connect("/v1/realtime?model=alpha&mode=audio") as ws:
            ws.send_json({"type": "session.init", "payload": {}})
            _until(ws, "session.created")
            ws.send_json({"type": "session.close"})
            terminal = _until(ws, "session.closed")[-1]
            assert terminal == {"type": "session.closed", "reason": "backend_error"}
        pool = gateway.endpoint_registry.get("alpha")
        assert ("wa" not in pool.workers) is fatal


def test_gateway_checks_realtime_audio_without_rewriting_pcm(gw):
    import base64
    import struct

    with _FakeWorker("worker") as fake:
        _register(gw, "alpha", "wa", fake.port)
        with gw.websocket_connect("/v1/realtime?model=alpha&mode=audio") as ws:
            ws.send_json({"type": "session.init", "payload": {}})
            _until(ws, "session.created")
            pcm = base64.b64encode(struct.pack("<ff", 0.25, -0.25)).decode("ascii")
            ws.send_json({"type": "input.append", "input": {"audio": {"data": pcm}}})
            assert ws.receive_json()["type"] == "echo"
            ws.send_json({"type": "input.append", "input": {"audio": {"data": "invalid base64"}}})
            assert ws.receive_json()["error"]["code"] == "invalid_audio_input"
        assert "wa" in gateway.endpoint_registry.get("alpha").workers
