"""Experimental backend protocol server.

This process exposes the draft backend-server protocol while reusing the
current Python/C++ backend methods.  It is intentionally an adapter layer:
strong request/response schemas can replace the loose parsing here later
without changing inference code.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect

from core.processors.backend_factory import create_backend
from runtime.input_audio import extract_audio_base64
from runtime.protocol import BACKEND_FATAL_FIELD
from py_backend.media import decode_audio_base64, decode_frame_base64_list
from py_backend.voice import resolve_duplex_voice_refs
from py_backend.fc_duplex_runtime import FcDuplexSessionRuntime, InputModeError, fc_duplex_enabled
from core.fc_duplex_resume import FcDuplexResumeError
from core.fc_duplex.protocol_errors import ConstrainedDecodingError, ModelProtocolError
from py_backend.chat_util import (
    convert_to_model_msgs,
    parse_raw_messages,
    parse_worker_chat_request_message,
)
from gateway_modules.worker_backend_trace import create_local_trace, metadata_from_obj


logger = logging.getLogger("backend_server")

SERVER_CONFIG: Dict[str, Any] = {}
_backend: Any = None
_server_state: Optional["BackendServerState"] = None


def _ws_debug_enabled() -> bool:
    return os.environ.get("MCPMO_WS_DEBUG", "").lower() in {"1", "true", "yes", "on"}


def _uvicorn_log_config(*, debug: bool) -> Dict[str, Any]:
    import uvicorn

    config = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    fmt = "%(asctime)s [%(levelprefix)s] %(name)s: %(message)s"
    config["formatters"]["default"]["fmt"] = fmt
    config["formatters"]["access"]["fmt"] = (
        '%(asctime)s [%(levelprefix)s] %(name)s: %(client_addr)s - "%(request_line)s" %(status_code)s'
    )
    if debug:
        config["loggers"]["uvicorn.error"]["level"] = "DEBUG"
        config["loggers"]["websockets"] = {"handlers": ["default"], "level": "DEBUG", "propagate": False}
        config["loggers"]["websockets.server"] = {"handlers": ["default"], "level": "DEBUG", "propagate": False}
    return config


def _enable_ws_debug_logging() -> bool:
    enabled = _ws_debug_enabled()
    if not enabled:
        return False
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    for handler in logging.getLogger().handlers:
        handler.setFormatter(formatter)
    for name in ("websockets", "websockets.server", "uvicorn.error"):
        logging.getLogger(name).setLevel(logging.DEBUG)
    logger.info("WebSocket protocol debug logging enabled")
    return True


def _payload(message: Dict[str, Any]) -> Dict[str, Any]:
    payload = message.get("payload")
    if not isinstance(payload, dict):
        raise RuntimeError("message must carry an object `payload`")
    return payload


def _message_type(message: Dict[str, Any]) -> str:
    return str(message.get("type") or "")


def _first_dict(*values: Any) -> Dict[str, Any]:
    for value in values:
        if isinstance(value, dict):
            return value
    return {}


def _coalesce(*values: Any, default: Any = None) -> Any:
    for value in values:
        if value is not None:
            return value
    return default


def _get_input_payload(message: Dict[str, Any]) -> Dict[str, Any]:
    value = message.get("input")
    if not isinstance(value, dict):
        raise RuntimeError("input.append must carry an object `input`")
    return value


def _extract_frame_base64_list(payload: Dict[str, Any]) -> Optional[list[str]]:
    direct = payload.get("frame_base64_list") or payload.get("video_frames")
    if direct:
        return list(direct)

    frames = payload.get("frames")
    if not frames:
        return None
    out: list[str] = []
    for frame in frames:
        if isinstance(frame, str):
            out.append(frame)
        elif isinstance(frame, dict):
            data = frame.get("data") or frame.get("base64")
            if data:
                out.append(data)
    return out or None


def _result_metrics(result: Any, base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    metrics = dict(base or {})
    for attr, key in (
        ("cost_all_ms", "generate_ms"),
        ("cost_llm_ms", "cost_llm_ms"),
        ("cost_tts_prep_ms", "cost_tts_prep_ms"),
        ("cost_tts_ms", "cost_tts_ms"),
        ("cost_token2wav_ms", "cost_token2wav_ms"),
        ("n_tokens", "n_tokens"),
        ("n_tts_tokens", "n_tts_tokens"),
        ("p_speak", "p_speak"),
        ("ls_decision", "ls_decision"),
    ):
        value = getattr(result, attr, None)
        if value is not None:
            metrics[key] = value
    return {key: value for key, value in metrics.items() if value is not None}


def _fatal_reason(error: BaseException) -> tuple[str, Dict[str, Any]]:
    """把致命异常映射成 `session.closed` 的 (reason, diagnostic)。

    🔴 模型自身违反 FC 流协议（ModelProtocolError）用独立的 reason
    `model_protocol_error`，与 OOM / CUDA / 服务 bug 等 `backend_error` 分开 ——
    评测侧据此把样本判为「模型失败、只跑一次」，而不是可重试的基础设施故障。
    diagnostic 里带违例类型和模型最近生成的原文，供定位。
    """

    if isinstance(error, InputModeError):
        # 客户端没按会话模式传帧(audio 带帧 / omni 缺帧、多帧)或 URL 与 payload 冲突:客户端错误,不重试
        return "input_mode_error", {"message": str(error)}
    if isinstance(error, ModelProtocolError):
        return "model_protocol_error", error.diagnostic()
    if isinstance(error, ConstrainedDecodingError):
        # 限制解码下约束失效 = 框架 bug：按基础设施故障关 Session（评测侧重试），
        # diagnostic.infra_kind = constrained_decoding_<kind>，事后按它检索（用户 2026-10-07 定）。
        return "backend_error", error.diagnostic()
    return "backend_error", {"message": str(error)}


class BackendUnavailableError(RuntimeError):
    """The backend cannot safely take a new session."""


def _is_fatal_cuda_error(error: Optional[BaseException]) -> bool:
    while error is not None:
        message = str(error).lower()
        if "cuda" in message and any(marker in message for marker in (
            "device-side assert", "illegal memory access", "unspecified launch failure",
            "operation not permitted when stream is capturing",
        )):
            return True
        error = error.__cause__
    return False


@dataclass
class BackendServerState:
    backend: Any
    sessions: Dict[str, "BackendProtocolSession"] = field(default_factory=dict)
    active_session_id: Optional[str] = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    fatal: bool = False

    async def register(self, session: "BackendProtocolSession") -> None:
        async with self.lock:
            if self.fatal:
                raise BackendUnavailableError("backend requires restart")
            if self.active_session_id is not None:
                raise BackendUnavailableError("backend already has an active session")
            self.active_session_id = session.session_id
            self.sessions[session.session_id] = session

    async def forget(self, session_id: str) -> None:
        async with self.lock:
            self.sessions.pop(session_id, None)
            if self.active_session_id == session_id:
                self.active_session_id = None


class BackendProtocolSession:
    def __init__(
        self,
        *,
        session_id: str,
        mode: str,
        backend: Any,
        ws: WebSocket,
        state: BackendServerState,
        trace: Any = None,
    ) -> None:
        self.session_id = session_id
        self.mode = mode
        self.backend = backend
        self.ws = ws
        self.state = state
        self.trace = trace
        self.closed = False
        self.initialized = False
        self._finalize_done = asyncio.Event()
        self._finalize_done.set()
        self._finalize_task: Optional[asyncio.Task[None]] = None
        self._op_lock = asyncio.Lock()
        from threading import Event
        self._chat_cancel = Event()
        self._chat_generation_done = asyncio.Event()
        self._chat_generation_done.set()
        self._active_response_id: Optional[str] = None
        self._fc_runtime: Optional[FcDuplexSessionRuntime] = None

    async def send(self, event_type: str, **fields: Any) -> None:
        data = {"type": event_type, **{k: v for k, v in fields.items() if v is not None}}
        data["server_send_ts"] = time.time()
        send_started = time.monotonic_ns()
        if self.trace:
            self.trace.emit(
                "frame_send_started",
                direction="backend_to_worker",
                **metadata_from_obj(data),
            )
        await self.ws.send_json(data)
        if self.trace:
            self.trace.emit(
                "frame_send_done",
                direction="backend_to_worker",
                duration_ns=time.monotonic_ns() - send_started,
                **metadata_from_obj(data),
            )

    async def send_output_delta(self, kind: str, **fields: Any) -> None:
        await self.send("response.output.delta", kind=kind, **fields)

    async def init(self, params: Dict[str, Any]) -> None:
        if self.initialized:
            raise RuntimeError("session is already initialized")
        if self.mode == "full_duplex":
            await self._init_duplex(params)
        self.initialized = True
        await self.send(
            "session.created",
            session_id=self.session_id,
            mode=self.mode,
            resume=(
                self._fc_runtime.resume_identity
                if self._fc_runtime is not None
                else None
            ),
            system_prefill=(
                self._fc_runtime.system_prefill
                if self._fc_runtime is not None
                else None
            ),
            model=(
                self._fc_runtime.model_info
                if self._fc_runtime is not None
                else None
            ),
            session_config=(
                self._fc_runtime.session_config
                if self._fc_runtime is not None
                else getattr(self, "_ordinary_config", None)
            ),
            metrics=self._safe_metrics(),
        )

    async def resume(self, params: Dict[str, Any]) -> None:
        """Initialize a new backend Session by statelessly replaying public history."""

        if self.initialized:
            raise RuntimeError("session is already initialized")
        if self.mode != "full_duplex":
            raise RuntimeError("session.resume only supports full_duplex")
        self._fc_runtime = FcDuplexSessionRuntime(
            session_id=self.session_id,
            backend=self.backend,
            send=self.send,
            on_fatal=self._handle_fc_runtime_fatal,
            trace=self.trace,
        )
        await self._fc_runtime.resume(params)
        self.initialized = True

    async def push(self, message: Dict[str, Any]) -> None:
        if self.closed:
            raise RuntimeError("session is closed")
        if not self.initialized:
            raise RuntimeError("session is not initialized")
        payload = _get_input_payload(message)
        if self.trace:
            self.trace.emit("input_received", direction="worker_to_backend", **metadata_from_obj(message))
        if self.mode == "turn_based":
            await self._push_turn_based(payload)
            return
        if self.mode == "full_duplex":
            await self._push_full_duplex(payload)
            return
        raise RuntimeError(f"unsupported mode: {self.mode}")

    async def close(self, *, reason: str = "client_closed", emit_event: bool = True) -> None:
        if self.closed:
            return
        self.closed = True
        if self.mode == "turn_based":
            self._chat_cancel.set()
            await self._chat_generation_done.wait()
        try:
            await self._drain_finalize()
            if self.state.fatal:
                return
            if self.mode == "full_duplex":
                if self._fc_runtime is not None:
                    await self._fc_runtime.close()
                else:
                    try:
                        await asyncio.to_thread(self.backend.duplex_stop)
                    except Exception as exc:
                        if _is_fatal_cuda_error(exc):
                            raise
                    await asyncio.to_thread(self.backend.duplex_cleanup)
        except Exception as exc:
            if not _is_fatal_cuda_error(exc):
                raise
            self.state.fatal = True
            reason, diagnostic = _fatal_reason(exc)
            await self.fatal(reason, diagnostic=diagnostic, backend_fatal=True, cleanup=False)
            return

        if emit_event:
            with suppress(Exception):
                await self.send("session.closed", session_id=self.session_id, reason=reason)
        with suppress(Exception):
            await self.ws.close(code=1000, reason=reason)
        await self.state.forget(self.session_id)

    async def fatal(
        self,
        reason: str,
        *,
        message: Optional[str] = None,
        diagnostic: Optional[Dict[str, Any]] = None,
        backend_fatal: bool = False,
        cleanup: bool = True,
    ) -> None:
        logger.error("fatal backend session termination: session=%s reason=%s message=%s", self.session_id, reason, message)
        self.closed = True
        if diagnostic is None and message:
            diagnostic = {"message": message}
        with suppress(Exception):
            await self.send(
                "session.closed",
                session_id=self.session_id,
                reason=reason,
                diagnostic=diagnostic,
                **{BACKEND_FATAL_FIELD: True if backend_fatal else None},
            )
        with suppress(Exception):
            await self.ws.close(code=1011, reason=reason)
        with suppress(Exception):
            if cleanup and self.mode == "full_duplex":
                if self._fc_runtime is not None:
                    await self._fc_runtime.close()
                else:
                    await asyncio.to_thread(self.backend.duplex_stop)
                    await self._drain_finalize()
                    await asyncio.to_thread(self.backend.duplex_cleanup)
        await self.state.forget(self.session_id)

    async def _handle_fc_runtime_fatal(self, error: Exception) -> None:
        """Close the protocol connection from the detached FC queue worker."""

        backend_fatal = _is_fatal_cuda_error(error)
        if backend_fatal:
            self.state.fatal = True
        if self.closed and not backend_fatal:
            return
        self.closed = True
        if not backend_fatal:
            try:
                await self._fc_runtime.cleanup_failed_session()
            except Exception as exc:
                if _is_fatal_cuda_error(exc):
                    self.state.fatal = backend_fatal = True
                    error = exc
                else:
                    logger.exception("FC backend cleanup failed")
        reason, diagnostic = _fatal_reason(error)
        await self.fatal(reason, diagnostic=diagnostic, backend_fatal=backend_fatal, cleanup=False)

    async def _init_duplex(self, params: Dict[str, Any]) -> None:
        if fc_duplex_enabled(params):
            self._fc_runtime = FcDuplexSessionRuntime(
                session_id=self.session_id,
                backend=self.backend,
                send=self.send,
                on_fatal=self._handle_fc_runtime_fatal,
                trace=self.trace,
            )
            await self._fc_runtime.prepare(params)
            return

        config = _first_dict(params.get("config"), params.get("duplex"))
        config = dict(config)
        if params.get("max_slice_nums") is not None:
            config["max_slice_nums"] = params["max_slice_nums"]
        if "use_tts" in params:
            config = dict(config)
            config["generate_audio"] = bool(params.get("use_tts"))
        await asyncio.to_thread(self.backend.set_duplex_config, config)

        voice = _first_dict(params.get("voice"), params.get("defaults"))
        refs = resolve_duplex_voice_refs(
            ref_audio_path=_coalesce(params.get("ref_audio_path"), voice.get("ref_audio_path")),
            ref_audio_base64=_coalesce(
                params.get("ref_audio_base64"),
                voice.get("ref_audio_base64"),
                voice.get("ref_audio"),
            ),
            tts_ref_audio_base64=_coalesce(
                params.get("tts_ref_audio_base64"),
                voice.get("tts_ref_audio_base64"),
                voice.get("tts_ref_audio"),
            ),
        )
        try:
            await asyncio.to_thread(
                self.backend.duplex_prepare,
                system_prompt_text=_coalesce(
                    params.get("system_prompt"),
                    params.get("instructions"),
                    default="You are a helpful assistant.",
                ),
                ref_audio_path=refs.llm_ref_audio_path,
                prompt_wav_path=refs.tts_ref_audio_path,
                length_penalty=float(config.get("length_penalty", 1.1) if config else 1.1),
                sampling=config or None,
            )
            read_config = getattr(self.backend, "ordinary_session_config", None)
            self._ordinary_config = read_config() if read_config is not None else config
        finally:
            refs.cleanup()

    async def _push_turn_based(self, payload: Dict[str, Any]) -> None:
        async with self._op_lock:
            if self.closed:
                return
            self._chat_cancel.clear()
            self._chat_generation_done.clear()
            try:
                request = parse_worker_chat_request_message({"type": "chat.request", "payload": payload})
                response_id = str(payload.get("response_id") or f"resp_{uuid.uuid4().hex[:12]}")
                input_id = payload.get("input_id")

                messages = parse_raw_messages(request.messages)

                if request.streaming:
                    model_msgs = convert_to_model_msgs(messages)
                    await asyncio.to_thread(
                        self.backend.chat_prefill,
                        session_id=self.session_id,
                        msgs=model_msgs,
                        omni_mode=request.omni_mode,
                        max_slice_nums=request.max_slice_nums,
                        use_tts_template=request.use_tts_template,
                        enable_thinking=request.enable_thinking,
                    )
                    if request.generate_audio:
                        await asyncio.to_thread(self.backend.chat_init_tts, request.tts_ref_audio)
                    await self._stream_turn_based(request, response_id=response_id, input_id=input_id)
                else:
                    await self._non_stream_turn_based(
                        request,
                        messages=messages,
                        response_id=response_id,
                        input_id=input_id,
                    )

            finally:
                self._chat_generation_done.set()

    async def _stream_turn_based(self, request: Any, *, response_id: str, input_id: Optional[str]) -> None:
        cancelled = self._chat_cancel
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _run_generate() -> None:
            try:
                iterator = self.backend.chat_streaming_generate(
                    session_id=self.session_id,
                    generate_audio=request.generate_audio,
                    max_new_tokens=request.max_new_tokens,
                    do_sample=request.do_sample,
                    **({"generation_options": request.generation_options}
                       if getattr(request, "generation_options", None) else {}),
                )
                try:
                    for chunk in iterator:
                        if cancelled.is_set():
                            if request.generate_audio:
                                break
                            # HF text streaming owns a producer thread. It has no
                            # cancellation contract, so drain it without output
                            # before releasing this worker to the next request.
                            continue
                        loop.call_soon_threadsafe(queue.put_nowait, ("chunk", chunk))
                finally:
                    iterator.close()
                loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))

        task = loop.run_in_executor(None, _run_generate)
        full_text = ""
        try:
            while True:
                tag, payload = await queue.get()
                if self.closed:
                    return
                if tag == "chunk":
                    if payload.text_delta:
                        full_text += payload.text_delta
                        await self.send_output_delta(
                            "text",
                            session_id=self.session_id,
                            response_id=response_id,
                            input_id=input_id,
                            text=payload.text_delta,
                        )
                    if payload.audio_data:
                        await self.send_output_delta(
                            "audio",
                            session_id=self.session_id,
                            response_id=response_id,
                            input_id=input_id,
                            audio=payload.audio_data,
                        )
                    continue
                if tag == "done":
                    await self.send(
                        "response.done",
                        session_id=self.session_id,
                        response_id=response_id,
                        input_id=input_id,
                        text=full_text,
                        reason="turn_end",
                        metrics=self._safe_metrics(),
                    )
                    return
                if tag == "error":
                    raise payload
        finally:
            cancelled.set()
            await asyncio.shield(task)

    async def _non_stream_turn_based(
        self,
        request: Any,
        *,
        messages: list,
        response_id: str,
        input_id: Optional[str],
    ) -> None:
        options = {}
        if request.generation_options:
            options["generation_options"] = request.generation_options
        if request.return_completion_metadata:
            options["return_completion_metadata"] = True
        result = await asyncio.to_thread(
            self.backend.chat_complete,
            messages=messages,
            max_new_tokens=request.max_new_tokens,
            generate_audio=request.generate_audio,
            use_tts_template=request.use_tts_template,
            omni_mode=request.omni_mode,
            max_slice_nums=request.max_slice_nums,
            enable_thinking=request.enable_thinking,
            tts_ref_audio=request.tts_ref_audio,
            do_sample=request.do_sample,
            **options,
        )

        if self.closed:
            return
        text = result
        waveform = None
        completion_fields = {}
        if isinstance(result, dict):
            text, waveform = result["text"], result.get("waveform")
            completion_fields["completion_metadata"] = result["completion_metadata"]
        elif isinstance(result, tuple):
            text, waveform = result

        if waveform is not None:
            audio_base64 = base64.b64encode(waveform.astype(np.float32).tobytes()).decode("utf-8")
        else:
            audio_base64 = None

        if audio_base64:
            await self.send_output_delta(
                "audio",
                session_id=self.session_id,
                response_id=response_id,
                input_id=input_id,
                audio=audio_base64,
            )

        await self.send(
            "response.done",
            session_id=self.session_id,
            response_id=response_id,
            input_id=input_id,
            text=text or "",
            audio=audio_base64,
            reason="turn_end",
            metrics=self._safe_metrics(),
            **completion_fields,
        )

    async def _push_full_duplex(self, payload: Dict[str, Any]) -> None:
        input_id = payload.get("input_id")
        input_entry_ns = time.monotonic_ns()
        if self.trace:
            self.trace.emit(
                "input_entry",
                direction="worker_to_backend",
                input_id=input_id,
            )
        lock_wait_started_ns = time.monotonic_ns()
        async with self._op_lock:
            if self.trace:
                self.trace.emit(
                    "input_lock_acquired",
                    direction="worker_runtime",
                    input_id=input_id,
                    duration_ns=time.monotonic_ns() - lock_wait_started_ns,
                )
            if self._fc_runtime is not None:
                await self._fc_runtime.push(payload)
                return

            finalize_wait_started_ns = time.monotonic_ns()
            if self.trace:
                self.trace.emit(
                    "previous_finalize_wait_started",
                    direction="worker_runtime",
                    input_id=input_id,
                )
            await self._wait_finalize()
            if self.closed:
                return
            if self.trace:
                self.trace.emit(
                    "previous_finalize_wait_finished",
                    direction="worker_runtime",
                    input_id=input_id,
                    duration_ns=time.monotonic_ns() - finalize_wait_started_ns,
                )
            audio_base64 = extract_audio_base64(payload)
            if not audio_base64:
                raise RuntimeError("full_duplex input requires audio")

            decode_started_ns = time.monotonic_ns()
            if self.trace:
                self.trace.emit(
                    "input_decode_started",
                    direction="worker_runtime",
                    input_id=input_id,
                )
            audio_waveform = decode_audio_base64(audio_base64)
            decoded_frames = decode_frame_base64_list(_extract_frame_base64_list(payload))
            if self.trace:
                self.trace.emit(
                    "input_decode_finished",
                    direction="worker_runtime",
                    input_id=input_id,
                    duration_ns=time.monotonic_ns() - decode_started_ns,
                )
            hints = _first_dict(payload.get("hints"))
            force_listen = bool(_coalesce(payload.get("force_listen"), hints.get("force_listen"), default=False))
            raw_slices = _coalesce(payload.get("max_slice_nums"), hints.get("max_slice_nums"))
            max_slice_nums = int(raw_slices) if raw_slices is not None else None
            if max_slice_nums is not None and not 1 <= max_slice_nums <= 9:
                raise ValueError("max_slice_nums must be in [1, 9]")

            t0 = time.perf_counter()

            def _duplex_step() -> tuple[Any, int, int, int, int, Dict[str, Any], Dict[str, Any]]:
                prefill_started_ns = time.monotonic_ns()
                prefill_result = self.backend.duplex_prefill(
                    audio_waveform=audio_waveform,
                    frame_list=decoded_frames.frame_list,
                    max_slice_nums=max_slice_nums,
                )
                prefill_finished_ns = time.monotonic_ns()
                generate_started_ns = prefill_finished_ns
                result = self.backend.duplex_generate(force_listen=force_listen)
                generate_finished_ns = time.monotonic_ns()
                return (
                    result,
                    prefill_started_ns,
                    prefill_finished_ns,
                    generate_started_ns,
                    generate_finished_ns,
                    prefill_result,
                    self._safe_metrics(),
                )

            (
                result,
                prefill_started_ns,
                prefill_finished_ns,
                generate_started_ns,
                generate_finished_ns,
                prefill_result,
                backend_metrics,
            ) = await asyncio.to_thread(_duplex_step)
            prefill_ms = (prefill_finished_ns - prefill_started_ns) / 1_000_000
            if self.trace:
                self.trace.emit(
                    "unit_stage_started",
                    direction="worker_runtime",
                    stage="duplex_prefill",
                    input_id=input_id,
                    mono_ns=prefill_started_ns,
                )
                self.trace.emit(
                    "unit_stage_finished",
                    direction="worker_runtime",
                    stage="duplex_prefill",
                    input_id=input_id,
                    mono_ns=prefill_finished_ns,
                    duration_ns=prefill_finished_ns - prefill_started_ns,
                )
                self.trace.emit(
                    "unit_stage_started",
                    direction="worker_runtime",
                    stage="duplex_generate",
                    input_id=input_id,
                    mono_ns=generate_started_ns,
                )
                self.trace.emit(
                    "unit_stage_finished",
                    direction="worker_runtime",
                    stage="duplex_generate",
                    input_id=input_id,
                    mono_ns=generate_finished_ns,
                    duration_ns=generate_finished_ns - generate_started_ns,
                )
                self.trace.emit(
                    "input_backend_returned",
                    direction="worker_runtime",
                    input_id=input_id,
                    mono_ns=generate_finished_ns,
                    duration_ns=generate_finished_ns - input_entry_ns,
                )
            wall_clock_ms = (time.perf_counter() - t0) * 1000
            metrics = _result_metrics(result, backend_metrics)
            metrics["prefill_ms"] = round(prefill_ms, 1)
            metrics["wall_clock_ms"] = round(wall_clock_ms, 1)
            if isinstance(prefill_result, dict):
                if "effective_max_slice_nums" in prefill_result:
                    metrics["effective_max_slice_nums"] = prefill_result["effective_max_slice_nums"]
                n_vision_images = prefill_result.get("n_vision_images")
                if n_vision_images is not None:
                    metrics["vision_slices"] = n_vision_images
                    metrics["vision_tokens"] = int(n_vision_images) * 64

            if result.is_listen:
                output_send_started_ns = time.monotonic_ns()
                if self.trace:
                    self.trace.emit(
                        "output_send_started",
                        direction="backend_to_worker",
                        stage="output_send",
                        input_id=input_id,
                    )
                await self.send_output_delta(
                    "listen",
                    session_id=self.session_id,
                    response_id=self._active_response_id,
                    input_id=input_id,
                    metrics=metrics,
                )
                if self.trace:
                    self.trace.emit(
                        "output_send_finished",
                        direction="backend_to_worker",
                        stage="output_send",
                        input_id=input_id,
                        duration_ns=time.monotonic_ns() - output_send_started_ns,
                    )
                self._active_response_id = None
                self._schedule_finalize(input_id=input_id)
                return

            if self._active_response_id is None:
                self._active_response_id = str(payload.get("response_id") or f"resp_{uuid.uuid4().hex[:12]}")

            if result.text:
                output_send_started_ns = time.monotonic_ns()
                if self.trace:
                    self.trace.emit(
                        "output_send_started",
                        direction="backend_to_worker",
                        stage="output_send",
                        input_id=input_id,
                    )
                await self.send_output_delta(
                    "text",
                    session_id=self.session_id,
                    response_id=self._active_response_id,
                    input_id=input_id,
                    text=result.text,
                    metrics=metrics,
                )
                if self.trace:
                    self.trace.emit(
                        "output_send_finished",
                        direction="backend_to_worker",
                        stage="output_send",
                        input_id=input_id,
                        duration_ns=time.monotonic_ns() - output_send_started_ns,
                    )
            if result.audio_data:
                output_send_started_ns = time.monotonic_ns()
                if self.trace:
                    self.trace.emit(
                        "output_send_started",
                        direction="backend_to_worker",
                        stage="output_send",
                        input_id=input_id,
                    )
                await self.send_output_delta(
                    "audio",
                    session_id=self.session_id,
                    response_id=self._active_response_id,
                    input_id=input_id,
                    audio=result.audio_data,
                    metrics=metrics,
                )
                if self.trace:
                    self.trace.emit(
                        "output_send_finished",
                        direction="backend_to_worker",
                        stage="output_send",
                        input_id=input_id,
                        duration_ns=time.monotonic_ns() - output_send_started_ns,
                    )
            if result.end_of_turn:
                output_send_started_ns = time.monotonic_ns()
                if self.trace:
                    self.trace.emit(
                        "output_send_started",
                        direction="backend_to_worker",
                        stage="output_send",
                        input_id=input_id,
                    )
                await self.send_output_delta(
                    "listen",
                    session_id=self.session_id,
                    response_id=self._active_response_id,
                    input_id=input_id,
                    metrics=metrics,
                )
                if self.trace:
                    self.trace.emit(
                        "output_send_finished",
                        direction="backend_to_worker",
                        stage="output_send",
                        input_id=input_id,
                        duration_ns=time.monotonic_ns() - output_send_started_ns,
                    )
                self._active_response_id = None

            self._schedule_finalize(input_id=input_id)

    def _safe_metrics(self) -> Dict[str, Any]:
        try:
            metrics = self.backend.metrics()
            return dict(metrics or {})
        except Exception:
            logger.exception("backend metrics failed")
            return {}

    async def _wait_finalize(self) -> None:
        await self._finalize_done.wait()
        if self._finalize_task is not None and self._finalize_task.done():
            self._finalize_task.result()
            self._finalize_task = None

    def _schedule_finalize(self, *, input_id: Optional[str] = None) -> None:
        if self._finalize_task is not None and not self._finalize_task.done():
            raise RuntimeError("duplex finalize already in flight")

        self._finalize_done.clear()

        async def _run() -> None:
            try:
                finalize_started_ns = time.monotonic_ns()
                if self.trace:
                    self.trace.emit(
                        "unit_stage_started",
                        direction="worker_runtime",
                        stage="duplex_finalize",
                        input_id=input_id,
                        mono_ns=finalize_started_ns,
                    )
                finalize_start = time.perf_counter()
                def finish():
                    self.backend.duplex_finalize()
                    read = getattr(self.backend, "ordinary_unit_metrics", None)
                    return read() if read is not None else {}
                metrics = await asyncio.to_thread(finish)
                finalize_finished_ns = time.monotonic_ns()
                if self.trace:
                    self.trace.emit(
                        "unit_stage_finished",
                        direction="worker_runtime",
                        stage="duplex_finalize",
                        input_id=input_id,
                        mono_ns=finalize_finished_ns,
                        duration_ns=finalize_finished_ns - finalize_started_ns,
                    )
                metrics["finalize_ms"] = round((time.perf_counter() - finalize_start) * 1000, 3)
                await self.send("response.metrics", session_id=self.session_id,
                                input_id=input_id, unit_finalized=True, **metrics)
            except Exception as exc:
                if not _is_fatal_cuda_error(exc):
                    raise
                self.state.fatal = True
                reason, diagnostic = _fatal_reason(exc)
                await self.fatal(reason, diagnostic=diagnostic, backend_fatal=True, cleanup=False)
            finally:
                self._finalize_done.set()

        self._finalize_task = asyncio.create_task(_run())

    async def _drain_finalize(self) -> None:
        task = self._finalize_task
        if task is None:
            return
        if task.done():
            task.result()
            self._finalize_task = None
            return
        try:
            await asyncio.wait_for(task, timeout=5.0)
        finally:
            self._finalize_task = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _backend, _server_state
    logging.basicConfig(level=logging.INFO)
    logger.info("Loading backend server backend: pytorch")
    _backend = create_backend(SERVER_CONFIG)
    await asyncio.to_thread(_backend.load_model)
    _server_state = BackendServerState(_backend)
    logger.info("Backend server ready")
    try:
        yield
    finally:
        for session in list((_server_state.sessions if _server_state else {}).values()):
            with suppress(Exception):
                await session.close(reason="server_shutdown")
        if _backend is not None and hasattr(_backend, "shutdown"):
            await asyncio.to_thread(_backend.shutdown)


app = FastAPI(title="modeling.o5 Backend Protocol Server", lifespan=lifespan)


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "error" if _server_state and _server_state.fatal else (
            "ready" if _backend is not None else "loading"
        ),
        "backend": "pytorch",
        "worker_status": getattr(_backend, "status", None),
        "active_session_id": _server_state.active_session_id if _server_state else None,
    }


@app.websocket("/backend")
async def backend_ws(ws: WebSocket) -> None:
    if _server_state is None or _backend is None:
        await ws.close(code=1013, reason="backend not ready")
        return

    await ws.accept()
    trace = create_local_trace("backend", ws.query_params.get("trace_id"))
    worker_connection_id = ws.query_params.get("worker_connection_id")
    if trace:
        trace.emit("connection_open", direction="worker_to_backend", worker_connection_id=worker_connection_id)
    session: Optional[BackendProtocolSession] = None
    try:
        receive_started_ns = time.monotonic_ns()
        if trace:
            trace.emit("frame_receive_wait_started", direction="worker_to_backend")
        first = json.loads(await ws.receive_text())
        if trace:
            trace.emit("frame_received", direction="worker_to_backend", duration_ns=time.monotonic_ns() - receive_started_ns, **metadata_from_obj(first))
        first_type = _message_type(first)
        if first_type not in {"session.init", "session.resume"}:
            raise RuntimeError("first message must be session.init or session.resume")

        params = _payload(first)
        mode = (
            "full_duplex"
            if first_type == "session.resume"
            else str(params.get("mode") or "full_duplex")
        )
        # session identity 由 backend 分配，不接受客户端建议的 session_id（见协议 schema §3.1）
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        session = BackendProtocolSession(
            session_id=session_id,
            mode=mode,
            backend=_backend,
            ws=ws,
            state=_server_state,
            trace=trace,
        )
        if trace:
            trace.set_session_id(session_id)
        await _server_state.register(session)
        if first_type == "session.resume":
            await session.resume(params)
        else:
            await session.init(params)

        while not session.closed:
            receive_started_ns = time.monotonic_ns()
            if trace:
                trace.emit("frame_receive_wait_started", direction="worker_to_backend")
            message = json.loads(await ws.receive_text())
            if trace:
                trace.emit("frame_received", direction="worker_to_backend", duration_ns=time.monotonic_ns() - receive_started_ns, **metadata_from_obj(message))
            msg_type = _message_type(message)
            if msg_type == "input.append":
                await session.push(message)
                continue
            if msg_type in {"input.tool_result", "input.tool_result.delta", "input.tool_result.done", "input.standalone_event"}:
                payload = dict(message)
                payload["type"] = msg_type.removeprefix("input.")
                await session.push({"type": "input.append", "input": payload})
                continue
            # close 只走 HTTP unary 控制通道（见协议 network §3.2），WS 上不接受 close
            raise RuntimeError(f"unsupported message type: {msg_type}")

    except WebSocketDisconnect:
        if session is not None:
            await session.close(reason="client_disconnected", emit_event=False)
    except FcDuplexResumeError as exc:
        if session is not None:
            with suppress(Exception):
                await session.send(
                    "session.resume.failed",
                    code=exc.code,
                    unit_index=exc.unit_index,
                    stream_id=exc.stream_id,
                    pending_from_step=exc.pending_from_step,
                    message=str(exc),
                )
            await session.close(reason="resume_failed", emit_event=False)
        else:
            with suppress(Exception):
                await ws.close(code=1008, reason="resume_failed")
    except Exception as exc:
        backend_fatal = _is_fatal_cuda_error(exc)
        if backend_fatal:
            _server_state.fatal = True
        if session is not None:
            reason, diagnostic = _fatal_reason(exc)
            admission_failed = isinstance(exc, BackendUnavailableError)
            await session.fatal(
                reason, message=str(exc), diagnostic=diagnostic,
                backend_fatal=backend_fatal or admission_failed,
                cleanup=not (backend_fatal or admission_failed),
            )
        else:
            with suppress(Exception):
                await ws.close(code=1011, reason="backend_error")
    finally:
        if trace:
            trace.emit("connection_close", direction="worker_to_backend")
            await trace.close()


@app.post("/sessions/{session_id}/close")
async def close_session(session_id: str, request: Request) -> Dict[str, Any]:
    if _server_state is None:
        raise HTTPException(status_code=503, detail="backend not ready")

    session = _server_state.sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")

    reason = "client_closed"
    with suppress(Exception):
        body = await request.json()
        if isinstance(body, dict) and body.get("reason"):
            reason = str(body["reason"])

    await session.close(reason=reason)
    if _server_state.fatal:
        return {
            "type": "session.closed", "session_id": session_id, "reason": "backend_error",
            BACKEND_FATAL_FIELD: True,
        }
    return {"ok": True, "session_id": session_id, "closed": True}


def main() -> None:
    from config import get_config
    import uvicorn

    ws_debug = _enable_ws_debug_logging()
    cfg = get_config()
    parser = argparse.ArgumentParser(description="modeling.o5 backend protocol server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=22500)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--pt-path", default=None)
    parser.add_argument("--fc-deployment-profile", default=None)
    parser.add_argument("--ref-audio-path", default=None)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--duplex-pause-timeout", type=float, default=None)
    args = parser.parse_args()

    profile_path = (
        args.fc_deployment_profile
        or os.environ.get("FC_DEPLOYMENT_PROFILE")
        or getattr(cfg.model, "fc_deployment_profile_path", None)
    )
    model_path = args.model_path or cfg.model.model_path
    if not model_path and not profile_path:
        parser.error(
            "model path or FC deployment profile is required for the backend"
        )

    SERVER_CONFIG.update({
        "model_path": model_path,
        "gpu_id": args.gpu_id,
        "fc_deployment_profile_path": profile_path,
        "pt_path": args.pt_path or cfg.model.pt_path,
        "ref_audio_path": args.ref_audio_path or cfg.ref_audio_path,
        "duplex_pause_timeout": args.duplex_pause_timeout or cfg.duplex_pause_timeout,
        "compile": cfg.compile,
        "chat_vocoder": cfg.chat_vocoder,
        "attn_implementation": os.environ.get("O5_ATTN_IMPLEMENTATION", cfg.attn_implementation),
        "deployment_mode": getattr(cfg.model, "deployment_mode", "single_eager"),
        "backbone_dir": getattr(cfg.model, "backbone_dir", None),
        "llm_cache_len": getattr(cfg.model, "llm_cache_len", 8192),
        "stage_experts_on_cpu": cfg.model.stage_experts_on_cpu,
        "acceleration_config": cfg.model.acceleration_config,
    })

    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or int(os.environ.get("RANK", "0")) != 0:
        parser.error("External HF/accel runs in one process; launch without torchrun")

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ws="websockets" if ws_debug else "auto",
        log_level="debug" if ws_debug else "info",
        log_config=_uvicorn_log_config(debug=ws_debug),
        # Temporary guard for the internal worker<->backend WebSocket.
        # In video duplex, the worker can enqueue input.append frames faster than
        # the backend consumes full model/TTS units. With uvicorn's legacy
        # websockets server, incoming data messages sit in an internal max_queue;
        # when that queue stays full, the protocol reader may not reach an
        # already-sent PONG control frame before the default 20s timeout. Logs
        # showed the worker replying to backend PING immediately while backend
        # timed out after continuing to process queued input units. A longer
        # keepalive window avoids false backend_error closes until inference
        # speed/backpressure makes consumption keep up with input rate.
        ws_ping_interval=360.0,
        ws_ping_timeout=360.0,
        ws_max_size=128 * 1024 * 1024,
    )


if __name__ == "__main__":
    main()
