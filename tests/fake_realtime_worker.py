"""CPU-only fake for the demo-adapter-fc Gateway's realtime Worker boundary.

This intentionally implements the existing /v1/worker/duplex wire contract.
It does not implement the newer unified-realtime worker protocol.
"""

from __future__ import annotations

import argparse
from array import array
import asyncio
import base64
import json
import logging
import math
import time
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

LOG = logging.getLogger("fake-realtime-worker")
SAMPLE_RATE = 24_000
AUDIO_SECONDS = 0.5
WORKER_CONFIG: dict[str, Any] = {}
ACTIVE_SESSIONS = 0

app = FastAPI(title="Fake Realtime Worker", docs_url=None, redoc_url=None)


def _mono_ns() -> int:
    return time.monotonic_ns()


def make_audio_b64() -> str:
    """Return a recognizable, enveloped 440 Hz tone as 24 kHz mono f32le PCM."""
    count = round(SAMPLE_RATE * AUDIO_SECONDS)
    pcm = array("f")
    for index in range(count):
        t = index / SAMPLE_RATE
        envelope = min(1.0, t / 0.025, (AUDIO_SECONDS - t) / 0.04)
        pcm.append(0.2 * envelope * math.sin(2.0 * math.pi * 440.0 * t))
    # array('f') follows the host float representation. Emit little-endian PCM.
    if pcm.itemsize != 4:
        raise RuntimeError("fake worker requires 32-bit float support")
    if __import__("sys").byteorder != "little":
        pcm.byteswap()
    return base64.b64encode(pcm.tobytes()).decode("ascii")


def _metadata(frame: dict[str, Any], raw_size: int | None = None) -> tuple[str, int]:
    """Extract only type/id/size; never retain or log input media/text."""
    frame_type = str(frame.get("type") or "unknown")
    if raw_size is not None:
        size = raw_size
    else:
        # Output frames are generated locally and have no user payload. For
        # input frames callers should pass the WebSocket raw length so that
        # parsing does not serialize/copy media a second time.
        try:
            size = len(json.dumps(frame, ensure_ascii=False, separators=(",", ":")).encode())
        except (TypeError, ValueError):
            size = 0
    return frame_type, size


def _protocol_input_id(frame: dict[str, Any]) -> str:
    """Return the existing input correlation id without retaining payloads.

    Current Gateway input frames carry it as ``input.input_id``; older callers
    may put it at the top level.  Keep both forms compatible.
    """
    nested = frame.get("input")
    if isinstance(nested, dict):
        value = nested.get("input_id") or nested.get("event_id") or nested.get("id")
        if value:
            return str(value)
    return str(frame.get("input_id") or frame.get("event_id") or frame.get("id") or "")


def _processing_event(
    event: str,
    *,
    session_id: str,
    input_key: str,
    protocol_input_id: str,
    input_seq: int,
    stage: str,
    configured_ms: float,
    mono_ns: int,
    start_mono_ns: int | None = None,
) -> dict[str, Any]:
    """Build an explicit, joinable local processing boundary event."""
    record: dict[str, Any] = {
        "event": event,
        "node": "worker",
        "session_id": session_id,
        "input_key": input_key,
        "protocol_input_id": protocol_input_id,
        "input_seq": input_seq,
        "stage": stage,
        "configured_ms": configured_ms,
        "mono_ns": mono_ns,
    }
    if start_mono_ns is not None:
        record["start_mono_ns"] = start_mono_ns
        record["elapsed_ns"] = mono_ns - start_mono_ns
    return record


async def _sleep_ms(value: float) -> None:
    if value > 0:
        await asyncio.sleep(value / 1000.0)


async def _send(ws: WebSocket, frame: dict[str, Any], session_id: str, direction: str) -> None:
    cfg = WORKER_CONFIG
    frame_type, size = _metadata(frame)
    sequence = int(cfg.setdefault("out_sequence", 0)) + 1
    cfg["out_sequence"] = sequence

    ingress_delay = float(cfg["ingress_network_delay_ms"])
    if ingress_delay:
        LOG.info("event=network_injected node=worker side=ingress session=%s frame=%s delay_ms=%.3f mono_ns=%d",
                 session_id, frame_type, ingress_delay, _mono_ns())
        await _sleep_ms(ingress_delay)

    egress_delay = float(cfg["egress_network_delay_ms"])
    stall_every = int(cfg["stall_every"])
    stall_ms = float(cfg["stall_ms"])
    if stall_every > 0 and sequence % stall_every == 0:
        egress_delay += stall_ms
        LOG.info("event=network_stall_injected node=worker side=egress session=%s frame=%s seq=%d delay_ms=%.3f mono_ns=%d",
                 session_id, frame_type, sequence, stall_ms, _mono_ns())
    if egress_delay:
        LOG.info("event=network_injected node=worker side=egress session=%s frame=%s delay_ms=%.3f mono_ns=%d",
                 session_id, frame_type, egress_delay, _mono_ns())
        await _sleep_ms(egress_delay)

    started = _mono_ns()
    await ws.send_text(json.dumps(frame, separators=(",", ":")))
    LOG.info("event=frame_sent node=worker session=%s seq=%d direction=%s type=%s bytes=%d mono_ns=%d send_await_ns=%d",
             session_id, sequence, direction, frame_type, size, started, _mono_ns() - started)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "worker_status": "duplex_active" if ACTIVE_SESSIONS else "idle",
        "gpu_id": 0,
        "model_loaded": True,
        "current_ticket_id": None,
        "total_requests": 0,
        "avg_inference_time_ms": 0.0,
        "kv_cache_length": 0,
        "capabilities": ["audio_duplex", "omni_duplex"],
    }


@app.websocket("/v1/worker/duplex")
async def duplex(ws: WebSocket) -> None:
    global ACTIVE_SESSIONS
    await ws.accept()
    ACTIVE_SESSIONS += 1
    session_id = f"fake_{uuid.uuid4().hex[:16]}"
    mode = "full_duplex"
    LOG.info("event=connection_open node=worker session=%s mono_ns=%d", session_id, _mono_ns())
    input_seq = 0
    try:
        async for raw in ws.iter_text():
            received = _mono_ns()
            try:
                frame = json.loads(raw)
            except json.JSONDecodeError:
                await _send(ws, {"type": "session.closed", "session_id": session_id,
                                 "reason": "invalid_json"}, session_id, "down")
                return
            if not isinstance(frame, dict):
                continue
            frame_type, size = _metadata(frame, len(raw.encode("utf-8")))
            protocol_input_id = _protocol_input_id(frame)
            LOG.info("event=frame_received node=worker session=%s direction=up type=%s input_id=%s bytes=%d mono_ns=%d",
                     session_id, frame_type, protocol_input_id, size, received)

            if frame_type == "session.init":
                payload = frame.get("payload")
                if isinstance(payload, dict):
                    mode = str(payload.get("mode") or mode)
                await _send(ws, {"type": "session.created", "session_id": session_id,
                                 "mode": mode}, session_id, "down")
            elif frame_type == "input.append":
                input_seq += 1
                input_key = protocol_input_id or f"local-{input_seq}"
                process_started = _mono_ns()
                listen_delay = float(WORKER_CONFIG["listen_delay_ms"])
                LOG.info("%s", json.dumps(_processing_event(
                    "processing_start", session_id=session_id, input_key=input_key,
                    protocol_input_id=protocol_input_id, input_seq=input_seq,
                    stage="listen", configured_ms=listen_delay, mono_ns=process_started),
                    separators=(",", ":")))
                await _sleep_ms(listen_delay)
                process_ended = _mono_ns()
                LOG.info("%s", json.dumps(_processing_event(
                    "processing_end", session_id=session_id, input_key=input_key,
                    protocol_input_id=protocol_input_id, input_seq=input_seq,
                    stage="listen", configured_ms=listen_delay, mono_ns=process_ended,
                    start_mono_ns=process_started), separators=(",", ":")))
                await _send(ws, {"type": "response.output.delta", "kind": "listen",
                                 "session_id": session_id, "input_id": protocol_input_id,
                                 "metrics": {"fake_worker": True}}, session_id, "down")
                process_started = _mono_ns()
                speak_delay = float(WORKER_CONFIG["speak_delay_ms"])
                LOG.info("%s", json.dumps(_processing_event(
                    "processing_start", session_id=session_id, input_key=input_key,
                    protocol_input_id=protocol_input_id, input_seq=input_seq,
                    stage="speak", configured_ms=speak_delay, mono_ns=process_started),
                    separators=(",", ":")))
                await _sleep_ms(speak_delay)
                process_ended = _mono_ns()
                LOG.info("%s", json.dumps(_processing_event(
                    "processing_end", session_id=session_id, input_key=input_key,
                    protocol_input_id=protocol_input_id, input_seq=input_seq,
                    stage="speak", configured_ms=speak_delay, mono_ns=process_ended,
                    start_mono_ns=process_started), separators=(",", ":")))
                await _send(ws, {"type": "response.output.delta", "kind": "text",
                                 "session_id": session_id, "input_id": protocol_input_id,
                                 "text": "Fake worker response. This is a network test."}, session_id, "down")
                await _send(ws, {"type": "response.output.delta", "kind": "audio",
                                 "session_id": session_id, "input_id": protocol_input_id,
                                 "audio": make_audio_b64()}, session_id, "down")
            elif frame_type == "session.close":
                await _send(ws, {"type": "session.closed", "session_id": session_id,
                                 "reason": str(frame.get("reason") or "client_closed")}, session_id, "down")
                await ws.close(code=1000, reason="client_closed")
                return
            else:
                await _send(ws, {"type": "session.closed", "session_id": session_id,
                                 "reason": "unsupported_message"}, session_id, "down")
                return
    except WebSocketDisconnect:
        pass
    finally:
        ACTIVE_SESSIONS = max(0, ACTIVE_SESSIONS - 1)
        LOG.info("event=connection_close node=worker session=%s mono_ns=%d", session_id, _mono_ns())


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only fake realtime Worker for demo-adapter-fc")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18131)
    parser.add_argument("--listen-delay-ms", type=float, default=200.0,
                        help="simulated model processing before listen output")
    parser.add_argument("--speak-delay-ms", type=float, default=800.0,
                        help="simulated model processing before text/audio output")
    parser.add_argument("--ingress-network-delay-ms", type=float, default=0.0,
                        help="separate synthetic delay before handling received client frames")
    parser.add_argument("--egress-network-delay-ms", type=float, default=0.0,
                        help="separate synthetic delay before sending each server frame")
    parser.add_argument("--stall-every", type=int, default=0,
                        help="add a one-off egress stall every Nth output frame; 0 disables")
    parser.add_argument("--stall-ms", type=float, default=0.0,
                        help="duration of the periodic egress stall")
    args = parser.parse_args()
    for name in ("listen_delay_ms", "speak_delay_ms", "ingress_network_delay_ms",
                 "egress_network_delay_ms", "stall_ms"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} cannot be negative")
    if args.stall_every < 0:
        parser.error("--stall-every cannot be negative")
    WORKER_CONFIG.update(vars(args))
    # Keep exactly the configured behavior and reset this process-local counter.
    WORKER_CONFIG["out_sequence"] = 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    LOG.info("starting host=%s port=%d listen_delay_ms=%.3f speak_delay_ms=%.3f "
             "ingress_network_delay_ms=%.3f egress_network_delay_ms=%.3f stall_every=%d stall_ms=%.3f",
             args.host, args.port, args.listen_delay_ms, args.speak_delay_ms,
             args.ingress_network_delay_ms, args.egress_network_delay_ms,
             args.stall_every, args.stall_ms)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
