"""Unit tests for the payload-free local trace recorder."""

from __future__ import annotations

import asyncio
import json

from gateway_modules.worker_backend_trace import (
    LocalNetworkTrace,
    create_local_trace,
    metadata_from_obj,
)


def test_metadata_from_parsed_frame_is_allow_listed() -> None:
    metadata = metadata_from_obj(
        {
            "type": "input.append",
            "input": {
                "input_id": "input-1",
                "audio_base64": "private-audio",
                "prompt": "private-prompt",
            },
            "text": "private-text",
        }
    )

    assert metadata == {
        "frame_type": "input.append",
        "related_frame_id": "input_id:input-1",
        "input_id": "input-1",
    }
    assert "private" not in json.dumps(metadata)


def test_trace_writer_is_payload_free_and_fail_open(tmp_path, monkeypatch) -> None:
    async def write_trace() -> None:
        trace = LocalNetworkTrace("worker", "trace-1", str(tmp_path))
        trace.emit(
            "frame_received",
            direction="gateway_to_worker",
            worker_connection_id="worker-link-1",
            **metadata_from_obj(
                {
                    "type": "input.append",
                    "input": {"input_id": "input-1", "audio_base64": "private-audio"},
                }
            ),
        )
        await trace.close()
        path = tmp_path / "worker" / f"{trace.connection_id}.jsonl"
        content = path.read_text()
        assert "input-1" in content
        assert "worker-link-1" in content
        rows = [json.loads(line) for line in content.splitlines()]
        assert rows[-1]["event"] == "trace_summary"
        assert "private-audio" not in content

    asyncio.run(write_trace())

    bad_parent = tmp_path / "file-not-directory"
    bad_parent.write_text("x")
    monkeypatch.setenv("O5_NETWORK_TRACE_DIR", str(bad_parent / "child"))

    async def emit_when_storage_is_unavailable() -> None:
        trace = create_local_trace("worker", "trace-bad-path")
        assert trace is not None
        trace.emit("connection_open", direction="gateway_to_worker")
        await trace.close()

    asyncio.run(emit_when_storage_is_unavailable())
