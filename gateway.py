"""modeling.o5 Realtime API Gateway.

The Gateway owns only model discovery, Worker registration, FIFO scheduling,
health/lifecycle and transparent WebSocket relay. It does not load a model or
serve application pages. Chat, ordinary duplex and FC duplex all enter the same
Worker transport at ``/v1/realtime``.

启动方式：
    cd /user/sunweiyue/lib/swy-dev/minicpmo45_service
    PYTHONPATH=. .venv/base/bin/python gateway.py \\
        --port 10024 --internal-port 10025
"""

import os
import json
import asyncio
import argparse
import copy
import logging
import time
import re
from typing import Optional, List, Dict, Any
from datetime import datetime
from contextlib import asynccontextmanager
from urllib.parse import urlencode

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import JSONResponse

from gateway_modules.models import (
    GatewayWorkerStatus,
    ServiceStatus,
    WorkersResponse,
    WorkerRegistrationRequest,
    WorkerDrainRequest,
    QueueStatus,
    EtaConfig,
    EtaStatus,
)
from gateway_modules.worker_pool import WorkerPool, WorkerConnection
from gateway_modules.endpoints import DEFAULT_ENDPOINT, EndpointError, EndpointRegistry
from gateway_modules.model_catalog import ModelCatalogError, catalog_entries, pool_model_id
from gateway_modules.binary_media import BinaryMedia
from gateway_modules.live_sessions import LiveSession, LiveSessionRegistry
from runtime.input_audio import extract_audio_base64, validate_pcm_audio
from runtime.protocol import API_INPUT_MODES, API_PROTOCOL_VERSION, BACKEND_FATAL_FIELD
from gateway_modules.network_trace import InputStartWindow, create_gateway_trace, frame_metadata, metadata_from_obj
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("gateway")



_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


def _sanitize_session_id(session_id: str) -> str:
    """Keep recorder directory names path-safe."""
    return session_id if _SESSION_ID_RE.fullmatch(session_id) else re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)


def _sessions_root() -> str:
    """Resolve the configured Session recording root.

    ``O5_SESSION_DATA_DIR`` and ``--session-dir`` override config. Legacy
    ``recording.dir`` and ``<service.data_dir>/sessions`` remain supported.
    """
    from config import get_config
    cfg = get_config()
    override = GATEWAY_CONFIG.get("session_dir") or os.environ.get("O5_SESSION_DATA_DIR")
    raw = override or cfg.recording.dir or os.path.join(cfg.data_dir, "sessions")
    return os.path.realpath(raw if os.path.isabs(raw) else os.path.join(_BASE_DIR, raw))


def _ws_debug_enabled() -> bool:
    return os.environ.get("MCPMO_WS_DEBUG", "").lower() in {"1", "true", "yes", "on"}


def _uvicorn_log_config(*, debug: bool) -> Dict[str, Any]:
    config = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    fmt = "%(asctime)s [%(levelprefix)s] %(name)s: %(message)s"
    config["formatters"]["default"]["fmt"] = fmt
    config["formatters"]["access"]["fmt"] = (
        '%(asctime)s [%(levelprefix)s] %(name)s: %(client_addr)s - "%(request_line)s" %(status_code)s'
    )
    if debug:
        config["loggers"]["uvicorn.error"]["level"] = "DEBUG"
        config["loggers"]["websockets"] = {"handlers": ["default"], "level": "DEBUG", "propagate": False}
        config["loggers"]["websockets.client"] = {"handlers": ["default"], "level": "DEBUG", "propagate": False}
        config["loggers"]["websockets.server"] = {"handlers": ["default"], "level": "DEBUG", "propagate": False}
    return config


def _enable_ws_debug_logging() -> bool:
    enabled = _ws_debug_enabled()
    if not enabled:
        return False
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    for handler in logging.getLogger().handlers:
        handler.setFormatter(formatter)
    for name in ("websockets", "websockets.client", "websockets.server", "uvicorn.error"):
        logging.getLogger(name).setLevel(logging.DEBUG)
    logger.info("WebSocket protocol debug logging enabled")
    return True



def _client_ip_from_ws(ws: WebSocket) -> Optional[str]:
    xff = ws.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return ws.headers.get("x-real-ip") or (ws.client.host if ws.client else None)


def _identity_dict(
    ws: WebSocket,
    *,
    source_channel: str,
    source_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Collect all client/page/source identity meta from the incoming WS.

    单一数据源:既用于透传给 worker(urlencode),也直接作为录制 meta。
    前端新增任何 identity 字段,只要在这里收集一次,即同时流入两处。
    """
    client_id = (
        ws.query_params.get("client_id")
        or ws.headers.get("x-client-id")
        or ws.cookies.get("client_id")
    )
    page_session_id = (
        ws.query_params.get("page_session_id")
        or ws.headers.get("x-page-session-id")
        or ws.cookies.get("page_session_id")
    )
    return {
        "trace_id": ws.query_params.get("trace_id"),
        "client_id": client_id,
        "page_session_id": page_session_id,
        "client_ip": _client_ip_from_ws(ws),
        "user_agent": ws.headers.get("user-agent"),
        "origin": ws.headers.get("origin"),
        "source_channel": source_channel,
        "source_mode": source_mode,
        "source_path": ws.url.path,
        "page_route": ws.query_params.get("page_route"),
        "client_surface": ws.query_params.get("client_surface"),
    }


# ============ 全局变量 ============

worker_pool: Optional[WorkerPool] = None
"""默认内部池；公开会话通过 model ID 解析池，不使用隐式 default 路由。"""
endpoint_registry: Optional[EndpointRegistry] = None
live_sessions = LiveSessionRegistry()
_model_registration_lock = asyncio.Lock()

# 配置（通过 main() 传入）
GATEWAY_CONFIG: Dict[str, Any] = {}


# ============ 应用初始化 ============

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期"""
    global worker_pool, endpoint_registry

    workers = GATEWAY_CONFIG.get("workers", [])
    max_queue = GATEWAY_CONFIG.get("max_queue_size", 1000)
    timeout = GATEWAY_CONFIG.get("timeout", 300.0)

    # 从 config 读取 ETA 参数
    eta_config_data = GATEWAY_CONFIG.get("eta_config")
    eta_config = EtaConfig(**eta_config_data) if eta_config_data else EtaConfig()

    def pool_factory(worker_addresses: Optional[List[str]] = None) -> WorkerPool:
        return WorkerPool(
            worker_addresses=worker_addresses or [],
            max_queue_size=max_queue,
            request_timeout=timeout,
            eta_config=eta_config.model_copy(),
            ema_alpha=GATEWAY_CONFIG.get("eta_ema_alpha", 0.3),
            ema_min_samples=GATEWAY_CONFIG.get("eta_ema_min_samples", 3),
            placement=GATEWAY_CONFIG.get("placement", "spread"),
        )

    endpoint_registry = EndpointRegistry(pool_factory)
    worker_pool = await endpoint_registry.start(pool_factory(workers))

    logger.info("Gateway started, %d workers", len(worker_pool.workers))

    yield

    await endpoint_registry.stop()
    logger.info("Gateway stopped")


app = FastAPI(
    title="modeling.o5 Gateway",
    description="modeling.o5 多模态推理网关",
    version="1.0.0-alpha.2",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)

internal_app = FastAPI(
    title="modeling.o5 Gateway Internal",
    description="Internal worker registration API",
    version="1.0.0-alpha.2",
    docs_url=None,
    redoc_url=None,
)


# Public deployments expose only health, model discovery and named realtime
# endpoints. Application, recording and administrative APIs are served elsewhere.
_API_ONLY = os.getenv("GATEWAY_API_ONLY", "").lower() in {"1", "true", "yes", "on"}
_API_ONLY_PREFIXES = ("/e/",)
_API_ONLY_EXACT = {"/health", "/v1/models", "/v1/info"}
_WORKER_REALTIME_PATH = "/v1/realtime"


def api_only_allows(path: str) -> bool:
    if path == "/status" and os.environ.get("GATEWAY_STATUS_GROUP_BY_POD") == "1":
        return True
    return path in _API_ONLY_EXACT or path.startswith(_API_ONLY_PREFIXES)


@app.middleware("http")
async def restrict_api_only(request: Request, call_next):
    if _API_ONLY and not api_only_allows(request.url.path):
        return JSONResponse({"detail": "Not found"}, status_code=404)
    return await call_next(request)


# ============ 健康检查 ============

@app.get("/health")
async def health():
    """健康检查"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/status", response_model=ServiceStatus)
async def status():
    """服务状态"""
    if worker_pool is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    if os.environ.get("GATEWAY_STATUS_GROUP_BY_POD") == "1":
        return ServiceStatus(
            gateway_healthy=True,
            **worker_pool.pod_status_counts(),
            queue_length=worker_pool.queue_length,
            max_queue_size=worker_pool.max_queue_size,
            running_tasks=[] if _API_ONLY else worker_pool._get_running_tasks(),
        )

    return ServiceStatus(
        gateway_healthy=True,
        total_workers=len(worker_pool.workers),
        idle_workers=worker_pool.idle_count,
        busy_workers=worker_pool.busy_count,
        duplex_workers=worker_pool.duplex_count,
        loading_workers=worker_pool.loading_count,
        error_workers=worker_pool.error_count,
        offline_workers=worker_pool.offline_count,
        queue_length=worker_pool.queue_length,
        max_queue_size=worker_pool.max_queue_size,
        running_tasks=worker_pool._get_running_tasks(),
    )


@app.get("/workers", response_model=WorkersResponse)
async def list_workers():
    """Worker 列表"""
    if worker_pool is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    return WorkersResponse(
        total=len(worker_pool.workers),
        workers=worker_pool.get_all_workers(),
    )


@internal_app.get("/health")
async def internal_health():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
    }


@internal_app.put("/internal/workers/{worker_id}")
async def register_worker(worker_id: str, payload: WorkerRegistrationRequest):
    """Register or update a worker endpoint from the internal control plane."""
    if endpoint_registry is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    async with _model_registration_lock:
        target = payload.endpoint_name or DEFAULT_ENDPOINT
        pool = endpoint_registry.get(target)
        if pool is None:
            raise HTTPException(status_code=404, detail=f"unknown endpoint {target}")
        found = endpoint_registry.find_worker(worker_id)
        if found is not None and found[0] != target:
            raise HTTPException(status_code=409, detail=f"worker {worker_id} 已属于端点 {found[0]}")
        # Legacy dedicated publishers register only endpoints. The deployment
        # may explicitly bind that pool to its loaded model, never guess it.
        publisher_model = os.environ.get("GATEWAY_SINGLE_MODEL_ID", "").strip()
        if publisher_model:
            if target != DEFAULT_ENDPOINT:
                raise HTTPException(status_code=409, detail="Dedicated publisher only accepts the default pool")
            declared = payload.model_id or payload.model_info.get("model_id") or payload.model_info.get("profile_id")
            if declared and declared != publisher_model:
                raise HTTPException(status_code=409, detail="Worker model conflicts with dedicated publisher binding")
            if not payload.model_info:
                payload = payload.model_copy(update={
                    "model_id": publisher_model,
                    "model_info": {"model_id": publisher_model, "identity_source": "deployment_binding"},
                })
        model_id = (payload.model_id or getattr(pool, "public_model_id", None)
                    or payload.model_info.get("model_id") or payload.model_info.get("profile_id"))
        if model_id:
            bound = getattr(pool, "public_model_id", None)
            if bound and bound != model_id:
                raise HTTPException(status_code=409, detail="Model pool already bound to a different model ID")
            for name, other in endpoint_registry.items():
                if name != target and (getattr(other, "public_model_id", None) == model_id or pool_model_id(other) == model_id):
                    raise HTTPException(status_code=409, detail="Model ID already belongs to another pool")
        try:
            worker = await pool.register_worker(
                worker_id=worker_id,
                endpoint=payload.endpoint,
                gpu_group=payload.gpu_group,
                labels=payload.labels,
                model_info=payload.model_info or None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if model_id:
            pool.public_model_id = model_id
        return {
            "ok": True,
            "worker": worker.to_info(),
        }


@internal_app.post("/internal/workers/{worker_id}/drain")
async def drain_worker(worker_id: str, payload: WorkerDrainRequest):
    """摘流 / 恢复一个 Worker：摘流后不再接新会话，手上的会话照常跑完。

    离线评测的弹性缩容用它：控制器先摘流某台扩容主机的全部 Worker，确认都空闲后再让该主机退出，
    这样退出时不会掐断会话，也不会在退出前一刻又被分到新会话。
    """
    if endpoint_registry is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    found = endpoint_registry.find_worker(worker_id)
    if found:
        pool = found[1]
        worker = (pool.drain_and_remove(worker_id) if payload.draining
                  else pool.set_draining(worker_id, False))
    else:
        worker = None
    if worker is None:
        raise HTTPException(status_code=404, detail=f"unknown worker {worker_id}")
    return {"ok": True, "worker": worker.to_info()}



# ============ Chat WebSocket 代理 ============

async def _api_worker_passthrough_ws(
    ws: WebSocket,
    *,
    request_type: str,
    worker_status: GatewayWorkerStatus,
    source_channel: str,
    source_mode: Optional[str],
    max_duration_s: Optional[float] = None,
    pool: Optional[WorkerPool] = None,
    endpoint_name: str = DEFAULT_ENDPOINT,
) -> None:
    """Schedule a session and relay business frames unchanged over one Worker endpoint.

    URL model/mode select admission and scheduling. All business initialization
    belongs to the Worker; instrumentation only observes frame metadata.
    """

    pool = pool or worker_pool
    if pool is None:
        await ws.close(code=1013, reason="Service not ready")
        return

    await ws.accept()

    # Connection identity is carried in the WS query/header context only. It is
    # never injected into business frames. Trace output is opt-in and fail-open.
    identity = _identity_dict(
        ws,
        source_channel=source_channel,
        source_mode=source_mode,
    )
    identity["endpoint"] = endpoint_name
    identity["model_id"] = getattr(ws.state, "public_model_id", None) or ws.query_params.get("model")
    trace = create_gateway_trace(identity)
    if trace:
        # Ports connect an opaque TCP bridge to this semantic connection without
        # recording either endpoint's address or any additional business data.
        client_address = ws.scope.get("client") or (None, None)
        server_address = ws.scope.get("server") or (None, None)
        trace.emit(
            "connection_accepted",
            client_peer_port=client_address[1],
            gateway_local_port=server_address[1],
        )
    # One input can produce multiple listen/text/audio frames. Keep the first
    # downstream send start in a bounded, expiring window rather than popping it
    # after the first output.
    worker_pending = InputStartWindow()

    # 客户端连接从接受起就持续读取，进入队列，排队期间也不停：uvicorn（sansio 实现）收到一条消息后
    # 会暂停读 socket，直到应用 receive()；若排队时不读，客户端的 ping 得不到 pong，排队超过约 40 秒
    # 就会被客户端判为 keepalive 超时断开。排队期间提前发来的消息（如 session.init）按序缓存，
    # 分到 Worker 后先转发它们。读到 None 表示客户端已断开。
    client_frames: "asyncio.Queue[Optional[tuple]]" = asyncio.Queue()
    client_gone = asyncio.Event()

    binary_media = (
        BinaryMedia()
        if request_type != "chat" and ws.query_params.get("binary_input") == "1"
        else None
    )

    async def read_client() -> None:
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                raw = message.get("text")
                if raw is None:
                    raw = message.get("bytes")
                if raw is None:
                    continue
                wall = time.time()
                mono = time.monotonic_ns()
                seq = trace.new_frame_seq("up") if trace else None
                metadata = frame_metadata(raw) if trace else None
                if trace:
                    trace.emit(
                        "ws_frame_received",
                        direction="up",
                        mono_ns=mono,
                        local_frame_seq=seq,
                        metadata=metadata,
                    )
                await client_frames.put((wall, raw, mono, seq, metadata))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            client_gone.set()
            await client_frames.put(None)

    client_reader = asyncio.create_task(read_client())

    # ---- API 往返数据录制(旁路,fail-safe:任何异常都不影响转发主路径)----
    # 网关只认 session_id,不知道这个 Session 拿来干什么。从连接建立起就开始缓冲,
    # 包括排队阶段网关自己发的帧;拿到 worker 在 session.created 里返回的 session_id
    # 后才建 <recording_root>/<session_id>/ 并补写缓冲。始终没拿到 session_id 的连接
    # (排队满、排队中断开)不落盘。
    recording_enabled = False
    recorder_cls = None
    recorder_sessions_dir: Optional[str] = None
    try:
        from config import get_config
        _cfg = get_config()
        if _cfg.recording.enabled:
            from gateway_modules.session_recording import SessionRecorder
            recorder_cls = SessionRecorder
            recorder_sessions_dir = _sessions_root()
            recording_enabled = True
    except Exception:
        recording_enabled = False
        recorder_cls = None
        recorder_sessions_dir = None
    recorder_mode = "turn_based" if request_type == "chat" else "full_duplex"
    pending_record_frames: List[tuple] = []
    recorder = None

    def record_or_buffer(
        direction: str,
        frame: Dict[str, Any],
        *,
        recv_ts: float,
        send_ts: Optional[float],
        src: str,
    ) -> None:
        if not recording_enabled:
            return
        if recorder is None:
            pending_record_frames.append((direction, frame, recv_ts, send_ts, src))
            return
        try:
            recorder.record(direction, frame, recv_ts=recv_ts, send_ts=send_ts, src=src)
        except Exception:
            pass

    async def gateway_send(frame: Dict[str, Any]) -> None:
        """网关自己产生的帧(排队/错误/超时):发给客户端并录制。"""
        produced = time.time()
        produced_mono = time.monotonic_ns()
        seq = trace.new_frame_seq("down") if trace else None
        if trace:
            trace.emit(
                "ws_frame_send_start",
                direction="down",
                mono_ns=produced_mono,
                local_frame_seq=seq,
                metadata=metadata_from_obj(frame),
            )
        sent: Optional[float] = None
        try:
            await ws.send_json(frame)
            sent = time.time()
            if trace:
                trace.emit(
                    "ws_frame_send_done",
                    direction="down",
                    mono_ns=time.monotonic_ns(),
                    local_frame_seq=seq,
                )
        finally:
            record_or_buffer("down", frame, recv_ts=produced, send_ts=sent, src="gateway")

    async def acquire_worker() -> Optional[tuple]:
        """排队直到分到一个 Worker；失败时已经通知客户端并关闭，返回 None。"""

        try:
            ticket, future = pool.enqueue(request_type)
        except WorkerPool.QueueFullError:
            await gateway_send({
                "type": "error",
                "error": {"code": "queue_full", "message": "Queue full", "type": "server_error"},
            })
            await ws.close(code=1013, reason="Queue full")
            return None

        worker: Optional[WorkerConnection] = None
        if future.done():
            worker = future.result()
        else:
            try:
                await gateway_send({
                    "type": "session.queued",
                    "position": ticket.position,
                    "estimated_wait_s": ticket.estimated_wait_s,
                    "ticket_id": ticket.ticket_id,
                    "queue_length": pool.queue_length,
                })
                while not future.done():
                    try:
                        worker = await asyncio.wait_for(asyncio.shield(future), timeout=3.0)
                        break
                    except asyncio.TimeoutError:
                        if client_gone.is_set():
                            logger.info("API WS disconnected during queue: ticket=%s", ticket.ticket_id)
                            pool.cancel(ticket.ticket_id)
                            return None
                        updated = pool.get_ticket(ticket.ticket_id)
                        if updated:
                            await gateway_send({
                                "type": "session.queue_update",
                                "position": updated.position,
                                "estimated_wait_s": updated.estimated_wait_s,
                                "queue_length": pool.queue_length,
                            })
                    except asyncio.CancelledError:
                        pool.cancel(ticket.ticket_id)
                        return None
            except (WebSocketDisconnect, Exception) as exc:
                logger.info("API WS disconnected during queue: ticket=%s (%s)", ticket.ticket_id, exc)
                pool.cancel(ticket.ticket_id)
                return None
            if worker is None and future.done():
                worker = future.result()

        if worker is None:
            await gateway_send({
                "type": "error",
                "error": {"code": "worker_busy", "message": "No worker available", "type": "server_error"},
            })
            await ws.close(code=1013, reason="No worker available")
            return None
        return ticket, worker

    import websockets
    legacy_cpp_worker = os.environ.get("GATEWAY_LIS_CPP_WORKER") == "1"
    worker_path = _WORKER_REALTIME_PATH
    if legacy_cpp_worker:
        worker_path = "/v1/worker/chat" if request_type == "chat" else "/v1/worker/duplex"
        if source_mode == "omni":
            identity = {**identity, "source_mode": "video"}
    forwarded_query = list(ws.query_params.multi_items())
    if legacy_cpp_worker:
        # The legacy worker derives FC input_mode from the resolved source mode.
        forwarded_query = [(key, value) for key, value in forwarded_query if key != "source_mode"]
    present = {key for key, _ in forwarded_query}
    forwarded_query.extend((key, value) for key, value in identity.items() if value and key not in present)
    identity_qs = urlencode(forwarded_query)

    # 分到的 Worker 连不上（例如刚挂掉、健康检查还没发现）：标为离线并重新排队一次，
    # 而不是直接让这次会话失败。
    worker_ws = None
    for attempt in range(4 if legacy_cpp_worker else 2):
        queue_start_mono = time.monotonic_ns()
        acquired = await acquire_worker()
        if acquired is None:
            client_reader.cancel()
            await asyncio.gather(client_reader, return_exceptions=True)
            if trace:
                await trace.close()
            return
        ticket, worker = acquired
        if trace:
            trace.emit(
                "worker_assigned",
                direction="internal",
                mono_ns=time.monotonic_ns(),
                queue_wait_ns=max(0, time.monotonic_ns() - queue_start_mono),
            )
        worker.mark_busy(worker_status, request_type, ticket_id=ticket.ticket_id)
        worker_endpoint = worker.endpoint
        ws_url = f"ws://{worker_endpoint}{worker_path}?{identity_qs}"
        connect_start = time.monotonic_ns()
        if trace:
            trace.emit("worker_connection_start", direction="internal", mono_ns=connect_start)
        try:
            worker_ws = await websockets.connect(
                ws_url,
                open_timeout=5,
                max_size=128 * 1024 * 1024,
                # 内部链路不做 keepalive ping（Worker 侧窗口放宽到 360s，与 worker→backend 一致）：
                # 对端忙于处理时读不到 pong 会被误判超时；存活由每 10 秒的健康检查负责。
                ping_interval=None,
            )
            if trace:
                trace.emit(
                    "worker_connection_ready",
                    direction="internal",
                    mono_ns=time.monotonic_ns(),
                    duration_ns=time.monotonic_ns() - connect_start,
                )
            break
        except Exception as exc:
            if trace:
                trace.emit(
                    "worker_connection_failed",
                    direction="internal",
                    mono_ns=time.monotonic_ns(),
                    duration_ns=time.monotonic_ns() - connect_start,
                )
            logger.warning(
                "Worker %s unreachable (%s), marking offline; attempt=%d ticket=%s",
                worker.worker_id, exc, attempt + 1, ticket.ticket_id,
            )
            pool.release_worker(worker, failed=True)
    if worker_ws is None:
        await gateway_send({
            "type": "error",
            "error": {"code": "session_failed", "message": "Assigned worker is unreachable", "type": "server_error"},
        })
        await ws.close(code=1011, reason="Worker unreachable")
        client_reader.cancel()
        await asyncio.gather(client_reader, return_exceptions=True)
        if trace:
            await trace.close()
        return

    task_start = datetime.now()
    session_closed = asyncio.Event()
    live = LiveSession(worker_id=worker.worker_id, ticket_id=ticket.ticket_id, endpoint=endpoint_name)
    live_sessions.register(live)
    recorder_worker = {"host": worker.host, "port": worker.port, "gpu_id": getattr(worker, "gpu_id", None)}
    tasks = []

    try:
        # Include the handoff notification in the worker-release scope: an
        # ordinary client can leave while its connection is being assigned.
        await gateway_send({"type": "session.queue_done", "worker_id": worker.worker_id})

        def ensure_recorder(session_id: Optional[str]) -> None:
            nonlocal recorder
            if trace and session_id:
                trace.set_api_session(session_id)
            if (
                not recording_enabled
                or recorder is not None
                or recorder_cls is None
                or recorder_sessions_dir is None
                or not session_id
            ):
                return
            safe_session_id = _sanitize_session_id(session_id)
            recording_identity = dict(identity)
            recording_identity["session_id"] = safe_session_id
            recording_identity["ticket_id"] = ticket.ticket_id
            try:
                recorder = recorder_cls(
                    safe_session_id,
                    recorder_mode,
                    sessions_dir=recorder_sessions_dir,
                    identity=recording_identity,
                    worker=recorder_worker,
                )
            except Exception:
                recorder = None
                return
            buffered = list(pending_record_frames)
            pending_record_frames.clear()
            for direction, frame, recv_ts, send_ts, src in buffered:
                try:
                    recorder.record(direction, frame, recv_ts=recv_ts, send_ts=send_ts, src=src)
                except Exception:
                    pass

        def _as_frame(raw: Any) -> Dict[str, Any]:
            """解析失败的帧也原样留下,不丢。"""
            if isinstance(raw, (bytes, bytearray)):
                import base64 as _b64
                return {"_raw_bytes_base64": _b64.b64encode(bytes(raw)).decode("ascii")}
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {"_raw_json": parsed}
            except Exception:
                return {"_raw_text": raw}

        async def client_to_worker() -> None:
            while True:
                item = await client_frames.get()
                if item is None:
                    return                      # 客户端断开
                recv, raw, recv_mono, seq, metadata = item
                if isinstance(raw, bytes) and binary_media is not None:
                    wire_bytes = len(raw)
                    try:
                        frame = binary_media.decode(raw)
                    except ValueError:
                        await gateway_send({
                            "type": "error",
                            "error": {"code": "invalid_binary_input", "message": "Invalid binary input.append"},
                        })
                        await ws.close(code=1003, reason="Invalid binary input.append")
                        return
                    raw = json.dumps(frame, separators=(",", ":"))
                    if trace:
                        metadata = metadata_from_obj(frame, byte_count=wire_bytes)
                else:
                    frame = _as_frame(raw)
                if frame.get("type") == "input.append" and isinstance(frame.get("input"), dict):
                    audio = extract_audio_base64(frame["input"])
                    if audio is not None:
                        try:
                            validate_pcm_audio(audio)
                        except ValueError as exc:
                            await gateway_send({
                                "type": "error",
                                "error": {"code": "invalid_audio_input", "message": str(exc)},
                            })
                            await ws.close(code=1007, reason="Invalid audio input")
                            return
                sent: Optional[float] = None
                send_start = time.monotonic_ns()
                if trace:
                    trace.emit(
                        "downstream_send_start",
                        direction="up",
                        mono_ns=send_start,
                        local_frame_seq=seq,
                        metadata=metadata,
                        queue_wait_ns=max(0, send_start - recv_mono),
                    )
                try:
                    await worker_ws.send(raw)
                    sent = time.time()
                    if trace:
                        if metadata.get("related_frame_id"):
                            worker_pending.put(metadata["related_frame_id"], time.monotonic_ns())
                        trace.emit(
                            "downstream_send_done",
                            direction="up",
                            mono_ns=time.monotonic_ns(),
                            local_frame_seq=seq,
                        )
                finally:
                    record_or_buffer("up", frame, recv_ts=recv, send_ts=sent, src="client")

        async def worker_to_client() -> None:
            async for raw in worker_ws:
                recv = time.time()
                recv_mono = time.monotonic_ns()
                seq = trace.new_frame_seq("down") if trace else None
                frame = _as_frame(raw)
                if frame.get("type") == "session.closed" and BACKEND_FATAL_FIELD in frame:
                    if frame.pop(BACKEND_FATAL_FIELD) is True:
                        pool.quarantine_worker(worker, endpoint=worker_endpoint)
                    raw = json.dumps(frame, ensure_ascii=False, separators=(",", ":"))
                if frame.get("type") == "session.created":
                    ensure_recorder(frame.get("session_id"))
                    if binary_media is not None:
                        binary_media.ready = True
                        frame["binary_input"] = {"version": 1, "audio_codecs": binary_media.codecs}
                        raw = json.dumps(frame, ensure_ascii=False, separators=(",", ":"))
                sent: Optional[float] = None
                if trace:
                    metadata = metadata_from_obj(frame, byte_count=len(raw) if isinstance(raw, str) and raw.isascii() else len(raw.encode("utf-8")) if isinstance(raw, str) else len(raw))
                    trace.emit(
                        "downstream_frame_received",
                        direction="down",
                        mono_ns=recv_mono,
                        local_frame_seq=seq,
                        metadata=metadata,
                    )
                    related = metadata.get("related_frame_id")
                    pending_start = worker_pending.get(related, recv_mono)
                    if pending_start is not None:
                        trace.emit(
                            "input_to_worker_output_elapsed",
                            direction="internal",
                            mono_ns=recv_mono,
                            related_frame_id=related,
                            duration_ns=max(0, recv_mono - pending_start),
                        )
                try:
                    if trace:
                        send_start = time.monotonic_ns()
                        trace.emit(
                            "upstream_send_start",
                            direction="down",
                            mono_ns=send_start,
                            local_frame_seq=seq,
                        )
                    if isinstance(raw, str):
                        await ws.send_text(raw)
                    else:
                        await ws.send_bytes(raw)
                    sent = time.time()
                    if trace:
                        trace.emit(
                            "upstream_send_done",
                            direction="down",
                            mono_ns=time.monotonic_ns(),
                            local_frame_seq=seq,
                        )
                finally:
                    record_or_buffer("down", frame, recv_ts=recv, send_ts=sent, src="worker")
                if frame.get("type") == "session.closed":
                    session_closed.set()
                    return

        tasks = [
            asyncio.create_task(client_to_worker()),
            asyncio.create_task(worker_to_client()),
        ]

        if max_duration_s is not None:
            async def session_timeout_watchdog() -> None:
                await asyncio.sleep(max_duration_s)
                if session_closed.is_set():
                    return
                logger.info("API session timeout (%ss): ticket=%s", max_duration_s, ticket.ticket_id)
                await gateway_send({"type": "session.closed", "reason": "timeout"})
                session_closed.set()

            tasks.append(asyncio.create_task(session_timeout_watchdog()))

        async def forced_close_watcher() -> None:
            # 控制面强制关闭该 Worker：告诉客户端会话被服务端终止，然后收尾。
            await live.close_event.wait()
            logger.info("API session force-closed (%s): worker=%s ticket=%s",
                        live.close_reason, worker.worker_id, ticket.ticket_id)
            await gateway_send({"type": "session.closed", "reason": live.close_reason or "worker_removed"})
            session_closed.set()

        tasks.append(asyncio.create_task(forced_close_watcher()))

        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            task.result()

    except Exception as exc:
        logger.error("API worker passthrough failed: ticket=%s error=%s", ticket.ticket_id, exc, exc_info=True)
        try:
            await gateway_send({
                "type": "error",
                "error": {"code": "session_failed", "message": str(exc), "type": "server_error"},
            })
        except Exception:
            pass
    finally:
        async def cleanup() -> None:
            for task in tasks:
                if not task.done():
                    task.cancel()
            client_reader.cancel()
            await asyncio.gather(client_reader, *tasks, return_exceptions=True)
            if recorder is not None:
                try:
                    recorder.close(reason="session_end" if session_closed.is_set() else "disconnected")
                except Exception:
                    pass
            if worker_ws:
                try:
                    await worker_ws.close()
                except Exception:
                    pass
            if binary_media is not None:
                binary_media.close()
            live_sessions.unregister(live)
            duration = (datetime.now() - task_start).total_seconds()
            if legacy_cpp_worker:
                await pool.release_cpp_worker(worker, worker_endpoint, request_type, duration)
            else:
                pool.release_worker(worker, request_type=request_type, duration_s=duration)
            if trace:
                await trace.close()
            try:
                await ws.close()
            except Exception:
                pass

        await asyncio.shield(asyncio.create_task(cleanup()))

# ============ 队列状态 API ============

@app.get("/api/queue", response_model=QueueStatus)
async def get_queue():
    """获取当前队列状态"""
    if worker_pool is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    return worker_pool.get_queue_status()


@app.get("/api/queue/{ticket_id}")
async def get_queue_ticket(ticket_id: str):
    """获取指定排队项的状态（前端轮询用）"""
    if worker_pool is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    ticket = worker_pool.get_ticket(ticket_id)
    if ticket is None:
        return {"found": False, "message": "Ticket not in queue (may have been assigned or cancelled)"}
    return {"found": True, "ticket": ticket.model_dump()}


@app.delete("/api/queue/{ticket_id}")
async def cancel_queue_item(ticket_id: str):
    """取消排队项（Admin 用）"""
    if worker_pool is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    ok = worker_pool.cancel(ticket_id)
    return {"success": ok}


# ============ ETA 配置 API ============

@app.get("/api/config/eta", response_model=EtaStatus)
async def get_eta_config():
    """获取 ETA 配置和 EMA 状态"""
    if worker_pool is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    return worker_pool.eta_tracker.get_status()


@app.put("/api/config/eta", response_model=EtaStatus)
async def update_eta_config(new_config: EtaConfig):
    """更新 ETA 基准配置（运行时生效，无需重启）"""
    if worker_pool is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    worker_pool.eta_tracker.update_config(new_config)
    alpha_str = f", ema_alpha={new_config.ema_alpha}" if new_config.ema_alpha is not None else ""
    logger.info(
        f"ETA config updated: chat={new_config.eta_chat_s}s, "
        f"half_duplex={new_config.eta_half_duplex_s}s, "
        f"audio_duplex={new_config.eta_audio_duplex_s}s, "
        f"omni_duplex={new_config.eta_omni_duplex_s}s{alpha_str}"
    )
    return worker_pool.eta_tracker.get_status()


# ============ 缓存状态 API ============

@app.get("/cache")
async def list_cache():
    """查看各 Worker 的 KV cache 状态"""
    if worker_pool is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    return {
        "workers": [
            {
                "worker_id": w.worker_id,
                "status": w.status.value,
            }
            for w in worker_pool.workers.values()
        ],
    }


@app.get("/", include_in_schema=False)
async def index():
    """Gateway is API-only; application pages are served by the demo service."""
    return {
        "service": "o5-realtime-gateway",
        "models": "/v1/models",
        "realtime": "/v1/realtime",
    }


# ============ Realtime API (OpenAI Realtime Protocol) ============

_PUBLIC_CORS_HEADERS = {"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"}

@app.get("/v1/models")
async def list_models():
    """Public catalog: model IDs, loaded identity/capabilities and recommended defaults."""
    try:
        data = [entry for _, _, entry in catalog_entries(endpoint_registry)]
    except ModelCatalogError as exc:
        return JSONResponse({"error": {"code": "model_catalog_unavailable", "message": str(exc)}},
                            status_code=503, headers=_PUBLIC_CORS_HEADERS)
    return JSONResponse({"object": "list", "data": data}, headers=_PUBLIC_CORS_HEADERS)


@app.get("/v1/info")
async def realtime_info():
    """Native EA discovery for one unambiguous advertised model pool."""
    from urllib.parse import urlencode

    try:
        entries = catalog_entries(endpoint_registry)
    except ModelCatalogError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if len(entries) != 1:
        raise HTTPException(status_code=503, detail="Native discovery requires exactly one advertised model")
    _, pool, model = entries[0]

    def public_identity(value):
        if isinstance(value, dict):
            return {key: public_identity(item) for key, item in value.items()
                    if not key.endswith(("_path", "_dir"))}
        if isinstance(value, list):
            return [public_identity(item) for item in value]
        return value

    identity = public_identity(model.get("loaded_model") or {})
    identity.setdefault("model_family", "o5")
    identity.setdefault("profile_id", model["id"])
    workers = list(pool.workers.values())
    payload = {
        "protocol_version": API_PROTOCOL_VERSION,
        "available_workers": pool.idle_count,
        "queue_length": pool.queue_length,
        "workers": [{"worker_id": worker.worker_id, "status": worker.status.value,
                     "draining": worker.draining, "profile_id": identity["profile_id"]}
                    for worker in workers],
        "models": [{"model": identity, "workers": len(workers), "available": pool.idle_count}],
        "realtime_paths": {
            mode: "/v1/realtime?" + urlencode({"model": model["id"], "mode": mode})
            for mode in ("audio", "video", "omni") if mode in model["capabilities"]["modes"]
        },
    }
    return JSONResponse(payload, headers=_PUBLIC_CORS_HEADERS)


@app.websocket("/v1/realtime")
async def realtime_ws(ws: WebSocket):
    """Resolve one public model ID to its pool; instances stay an internal concern."""
    model_id = ws.query_params.get("model")
    legacy_cpp_worker = os.environ.get("GATEWAY_LIS_CPP_WORKER") == "1"
    mode = ws.query_params.get("mode", "video" if legacy_cpp_worker else None)
    async def reject(code: str, message: str, close_code: int):
        await ws.accept()
        await ws.send_json({"type": "error", "error": {"code": code, "message": message}})
        await ws.close(code=close_code)
    # Dedicated publishers may consume their service selector before forwarding.
    # Opt in only for an unambiguous catalog; explicit model IDs stay strict.
    allow_single_model = os.environ.get("GATEWAY_ALLOW_SINGLE_MODEL_DEFAULT") == "1"
    if not model_id and not allow_single_model:
        await reject("model_required", "The model query parameter is required", 1008)
        return
    try:
        entries = catalog_entries(endpoint_registry)
        if legacy_cpp_worker and allow_single_model and len(entries) == 1:
            # LIS can pass a served-model selector distinct from the Worker identity.
            selected = entries[0]
        elif not model_id:
            if len(entries) != 1:
                await reject("model_required", "An explicit model is required unless exactly one model is registered", 1008)
                return
            selected = entries[0]
        else:
            selected = next((item for item in entries if item[2]["id"] == model_id), None)
    except ModelCatalogError as exc:
        await reject("model_catalog_unavailable", str(exc), 1013)
        return
    if selected is None:
        await reject("model_not_found", f"Unknown model: {model_id}", 4404)
        return
    pool_name, pool, model = selected
    ws.state.public_model_id = model["id"]
    if mode not in model["capabilities"]["modes"]:
        await reject("unsupported_mode", f"Unsupported mode for this model: {mode}", 1008)
        return
    await _realtime_entry(ws, pool=pool, endpoint_name=pool_name, allow_chat=True, mode=mode)


@app.websocket("/e/{endpoint}/v1/realtime")
async def endpoint_realtime_ws(ws: WebSocket, endpoint: str):
    """Route a named API endpoint to its own Worker pool."""
    pool = endpoint_registry.get(endpoint) if endpoint_registry is not None else None
    if pool is None:
        await ws.close(code=4404, reason=f"Unknown endpoint: {endpoint}")
        return
    mode = ws.query_params.get("mode")
    if mode not in API_INPUT_MODES:
        await ws.close(code=1008, reason=f"mode must be one of {API_INPUT_MODES}, got {mode!r}")
        return
    await _realtime_entry(ws, pool=pool, endpoint_name=endpoint, allow_chat=False)


async def _realtime_entry(
    ws: WebSocket, *, pool: Optional[WorkerPool], endpoint_name: str, allow_chat: bool,
    mode: Optional[str] = None,
) -> None:
    """Schedule one session and relay it through the common Worker transport."""
    if mode is None:
        mode = ws.query_params.get("mode")

    if mode == "chat":
        if not allow_chat:
            await ws.close(code=1008, reason="chat is not exposed by named endpoints")
            return
        await _api_worker_passthrough_ws(
            ws,
            request_type="chat",
            worker_status=GatewayWorkerStatus.BUSY_CHAT,
            source_channel="realtime_api",
            source_mode=mode,
            pool=pool,
            endpoint_name=endpoint_name,
        )
        return

    if mode not in {"video", "audio", "omni"}:
        await ws.close(code=1008, reason=f"Unsupported realtime mode: {mode}")
        return

    # Sessions are unlimited by default for every realtime mode (omni/audio, FC/no-FC).
    # An operator can still opt into a cap explicitly through the environment.
    max_duration_s: Optional[float] = None
    override = os.environ.get("FC_API_SESSION_MAX_DURATION_S")
    if override is not None:
        max_duration_s = float(override) or None
    request_type = "omni_duplex" if mode in ("video", "omni") else "audio_duplex"

    if ws.query_params.get("ordinary_reconnect") == "1":
        from gateway_modules.ordinary_reconnect import serve

        async def run_retained(retained):
            await _api_worker_passthrough_ws(
                retained,
                request_type=request_type,
                worker_status=GatewayWorkerStatus.DUPLEX_ACTIVE,
                source_channel="realtime_api",
                source_mode=mode,
                max_duration_s=max_duration_s,
                pool=pool,
                endpoint_name=endpoint_name,
            )

        await serve(ws, identity=(endpoint_name, mode), run=run_retained)
        return

    await _api_worker_passthrough_ws(
        ws,
        request_type=request_type,
        worker_status=GatewayWorkerStatus.DUPLEX_ACTIVE,
        source_channel="realtime_api",
        source_mode=mode,
        max_duration_s=max_duration_s,
        pool=pool,
        endpoint_name=endpoint_name,
    )


@app.get("/e/{endpoint}/v1/info")
async def endpoint_info(endpoint: str):
    """Public endpoint metadata without Worker addresses."""
    pool = endpoint_registry.get(endpoint) if endpoint_registry is not None else None
    if pool is None:
        return JSONResponse({"detail": f"unknown endpoint {endpoint}"}, status_code=404,
                            headers=_PUBLIC_CORS_HEADERS)
    return JSONResponse(build_endpoint_info(endpoint, pool), headers=_PUBLIC_CORS_HEADERS)


def build_endpoint_info(endpoint: str, pool: WorkerPool) -> Dict[str, Any]:
    """公开的端点描述。不含 Worker 的内网地址。"""

    workers = []
    models: Dict[str, Dict[str, Any]] = {}
    for w in pool.workers.values():
        key = json.dumps(w.model_info, sort_keys=True, ensure_ascii=False)
        models.setdefault(key, {"model": w.model_info, "workers": 0, "available": 0})
        models[key]["workers"] += 1
        if w.is_idle:
            models[key]["available"] += 1
        workers.append({
            "worker_id": w.worker_id,
            "status": w.status.value,
            "draining": w.draining,
            "profile_id": w.model_info.get("profile_id"),
        })
    return {
        "endpoint": endpoint,
        "protocol_version": API_PROTOCOL_VERSION,
        "model_id": pool_model_id(pool),
        "realtime_path": f"/e/{endpoint}/v1/realtime?mode=audio",
        "realtime_paths": {m: f"/e/{endpoint}/v1/realtime?mode={m}" for m in API_INPUT_MODES},
        "workers": workers,
        "available_workers": pool.idle_count,
        "queue_length": pool.queue_length,
        "models": list(models.values()),
    }


# ============ 入口 ============

def main():
    from config import get_config
    ws_debug = _enable_ws_debug_logging()
    cfg = get_config()

    parser = argparse.ArgumentParser(description="modeling.o5 Gateway")
    parser.add_argument("--port", type=int, default=None, help=f"Gateway port (default: {cfg.gateway_port})")
    parser.add_argument("--internal-port", type=int, default=8007, help="Internal worker registration port")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host")
    parser.add_argument("--internal-host", type=str, default=None,
                        help="内部注册接口绑定地址（默认同 --host；对外部署设 127.0.0.1，注册接口没有鉴权）")
    parser.add_argument("--max-queue-size", type=int, default=None, help="Max queue size")
    parser.add_argument("--timeout", type=float, default=None, help="Request timeout (s)")
    parser.add_argument(
        "--session-dir",
        default=None,
        help="Session recording root; overrides O5_SESSION_DATA_DIR and config recording.dir",
    )
    # 协议选择：默认 HTTPS，--http 可降级为 HTTP
    proto_group = parser.add_mutually_exclusive_group()
    proto_group.add_argument("--https", action="store_true", default=True,
                             help="启用 HTTPS（默认，自签名证书）")
    proto_group.add_argument("--http", action="store_true",
                             help="降级为 HTTP（不推荐，麦克风等浏览器 API 需要 HTTPS）")
    parser.add_argument("--ssl-certfile", type=str, default="certs/cert.pem", help="SSL cert file path")
    parser.add_argument("--ssl-keyfile", type=str, default="certs/key.pem", help="SSL key file path")
    args = parser.parse_args()

    # --http 被指定时，关闭 HTTPS
    use_https = not args.http

    port = args.port or cfg.gateway_port

    GATEWAY_CONFIG.update({
        "workers": [],
        "max_queue_size": args.max_queue_size or cfg.max_queue_size,
        "timeout": args.timeout or cfg.request_timeout,
        "eta_config": {
            "eta_chat_s": cfg.eta_chat_s,
            "eta_half_duplex_s": cfg.eta_half_duplex_s,
            "eta_audio_duplex_s": cfg.eta_audio_duplex_s,
            "eta_omni_duplex_s": cfg.eta_omni_duplex_s,
        },
        "eta_ema_alpha": cfg.eta_ema_alpha,
        "eta_ema_min_samples": cfg.eta_ema_min_samples,
        "placement": cfg.placement,
        "session_dir": args.session_dir or os.environ.get("O5_SESSION_DATA_DIR"),
    })

    proto_label = "HTTPS" if use_https else "HTTP"
    logger.info(f"Starting Gateway on port {port} ({proto_label})")
    logger.info(f"Starting internal registry on port {args.internal_port} (HTTP)")
    logger.info("Workers: dynamic registration only")

    ssl_kwargs = {}
    if use_https:
        cert = args.ssl_certfile
        key = args.ssl_keyfile
        if not os.path.exists(cert) or not os.path.exists(key):
            logger.error(f"SSL cert/key not found: {cert}, {key}")
            logger.error("Generate with: openssl req -x509 -newkey rsa:2048 -keyout certs/key.pem -out certs/cert.pem -days 365 -nodes -subj '/CN=dev'")
            logger.error("Or use --http to start without HTTPS")
            return
        ssl_kwargs = {"ssl_certfile": cert, "ssl_keyfile": key}
        logger.info(f"HTTPS enabled: cert={cert}, key={key}")
    else:
        logger.warning("Running in HTTP mode (no TLS). Browser microphone/camera APIs may not work.")

    # Bump WS max payload from uvicorn's 16 MiB default to 128 MiB so that
    # base64-encoded video attachments coming in from the browser can be
    # proxied to a worker without being rejected with code 1009.
    async def serve() -> None:
        public_config = uvicorn.Config(
            app,
            host=args.host,
            port=port,
            ws="websockets" if ws_debug else "auto",
            log_level="debug" if ws_debug else "info",
            log_config=_uvicorn_log_config(debug=ws_debug),
            ws_max_size=128 * 1024 * 1024,
            # 对外客户端：仍用 ping 发现死连接，但窗口放宽 —— 本端忙于转发时读 pong 会滞后，
            # 默认的 20s/20s 会把健康的会话误判为超时。
            ws_ping_interval=30.0,
            ws_ping_timeout=120.0,
            **ssl_kwargs,
        )
        internal_config = uvicorn.Config(
            internal_app,
            host=args.internal_host or args.host,
            port=args.internal_port,
            log_level="info",
            log_config=_uvicorn_log_config(debug=ws_debug),
        )
        public_server = uvicorn.Server(public_config)
        internal_server = uvicorn.Server(internal_config)
        await asyncio.gather(public_server.serve(), internal_server.serve())

    asyncio.run(serve())


if __name__ == "__main__":
    main()
