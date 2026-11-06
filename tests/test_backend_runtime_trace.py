"""Payload-free backend timing trace tests with a CPU-only fake backend."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

import py_backend.server as backend_server
from gateway_modules.worker_backend_trace import LocalNetworkTrace


class _FakeBackend:
    def duplex_prefill(self, **_: Any) -> dict[str, int]:
        return {"n_vision_images": 0}

    def duplex_generate(self, **_: Any) -> Any:
        return SimpleNamespace(
            is_listen=True,
            text="",
            audio_data=None,
            end_of_turn=False,
        )

    def metrics(self) -> dict[str, Any]:
        return {}

    def duplex_finalize(self) -> None:
        return

    def ordinary_unit_metrics(self) -> dict[str, Any]:
        return {}


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)


@pytest.mark.asyncio
async def test_ordinary_full_duplex_fake_backend_trace_has_local_spans(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(backend_server, "decode_audio_base64", lambda _: object())
    monkeypatch.setattr(
        backend_server,
        "decode_frame_base64_list",
        lambda _: SimpleNamespace(frame_list=[]),
    )
    trace = LocalNetworkTrace("backend", "ordinary-trace", str(tmp_path))
    ws = _FakeWebSocket()
    state = backend_server.BackendServerState(backend=_FakeBackend())
    session = backend_server.BackendProtocolSession(
        session_id="sess_ordinary_trace",
        mode="full_duplex",
        backend=state.backend,
        ws=ws,
        state=state,
        trace=trace,
    )

    await session._push_full_duplex(
        {"input_id": "input_ordinary_trace", "audio_base64": "never-record-this-payload"}
    )
    await session._drain_finalize()
    await trace.close()

    trace_path = tmp_path / "backend" / f"{trace.connection_id}.jsonl"
    records = [json.loads(line) for line in trace_path.read_text().splitlines()]
    stages = {
        row.get("stage")
        for row in records
        if row["event"] in {"unit_stage_started", "unit_stage_finished"}
    }
    assert stages == {"duplex_prefill", "duplex_generate", "duplex_finalize"}
    assert any(row["event"] == "input_lock_acquired" for row in records)
    assert any(row["event"] == "previous_finalize_wait_finished" for row in records)
    assert any(row["event"] == "output_send_finished" for row in records)
    assert any(row["event"] == "frame_send_started" for row in records)
    assert any(row["event"] == "frame_send_done" for row in records)
    assert all(row.get("input_id") == "input_ordinary_trace" for row in records if row["event"] != "trace_summary")
    assert "never-record-this-payload" not in json.dumps(records)
    forbidden_fields = {
        "audio_base64",
        "audio_data",
        "audio_waveform",
        "text",
        "prompt",
    }
    assert all(forbidden_fields.isdisjoint(row) for row in records)
