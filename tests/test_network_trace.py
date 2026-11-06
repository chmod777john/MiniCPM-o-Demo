import asyncio
import json

import pytest

from gateway_modules.network_trace import GatewayTrace, InputStartWindow, create_gateway_trace, frame_metadata


def test_frame_metadata_is_payload_free_and_uses_protocol_id():
    raw = json.dumps({
        "type": "input.append",
        "input_id": "input-7",
        "audio": "should-never-be-written",
    })
    metadata = frame_metadata(raw)
    assert metadata["bytes"] == len(raw.encode())
    assert metadata["frame_type"] == "input.append"
    assert metadata["related_frame_id"] == "input_id:input-7"
    assert "audio" not in metadata
    assert "should-never-be-written" not in json.dumps(metadata)

    nested = frame_metadata(json.dumps({
        "type": "input.append",
        "input": {"input_id": "nested-input-9", "audio": "payload"},
    }))
    assert nested["related_frame_id"] == "input_id:nested-input-9"
    assert "nested-input-9" in nested["related_frame_id"]
    assert "payload" not in json.dumps(nested)


def test_input_start_window_keeps_one_to_many_outputs_and_expires():
    window = InputStartWindow(max_entries=2, ttl_ns=10)
    window.put("input_id:a", 100)
    assert window.get("input_id:a", 105) == 100
    # The same input remains available for later text/audio outputs.
    assert window.get("input_id:a", 109) == 100
    window.put("input_id:b", 110)
    window.put("input_id:c", 111)
    assert window.get("input_id:a", 111) is None
    assert window.get("input_id:b", 111) == 110
    assert window.get("input_id:b", 121) is None


def test_sequence_correlation_and_explicit_monotonic_boundary(tmp_path):
    async def run():
        trace = GatewayTrace(str(tmp_path), identity={
            "trace_id": "trace-1",
            "page_session_id": "page-1",
            "client_id": "client-1",
        })
        up_seq = trace.new_frame_seq("up")
        trace.emit("ws_frame_received", direction="up", local_frame_seq=up_seq,
                   mono_ns=100, metadata=frame_metadata('{"type":"input.append","input_id":"i1"}'))
        trace.set_api_session("sess-1")
        trace.emit("downstream_send_done", direction="up", local_frame_seq=up_seq, mono_ns=250)
        await trace.close()

        records = [json.loads(line) for line in (tmp_path / f"{trace.connection_id}.jsonl").read_text().splitlines()]
        assert records[-1]["event"] == "trace_summary"
        assert records[-1]["dropped_events"] == 0
        records = records[:-1]
        assert [r["local_frame_seq"] for r in records] == [1, 1]
        assert records[0]["mono_ns"] == 100
        assert records[1]["mono_ns"] == 250
        assert records[1]["api_session_id"] == "sess-1"
        assert all("audio" not in r for r in records)
        assert all("wall_ts" not in r and "time.time" not in r for r in records)

    asyncio.run(run())


def test_writer_fail_open_and_disabled(tmp_path, monkeypatch):
    # Explicit opt-in only.
    monkeypatch.delenv("O5_NETWORK_TRACE_DIR", raising=False)
    assert create_gateway_trace({}) is None

    bad_parent = tmp_path / "not-a-directory"
    bad_parent.write_text("x")
    monkeypatch.setenv("O5_NETWORK_TRACE_DIR", str(bad_parent / "child"))
    async def run():
        trace = create_gateway_trace({})
        assert trace is not None  # Directory IO happens off the event loop.
        await trace.close()
        trace = GatewayTrace(str(tmp_path / "ok"), identity={})
        trace.emit("ws_frame_received", mono_ns=1, direction="up")
        # Make storage fail after construction. The event path must not raise.
        trace._append = lambda line: (_ for _ in ()).throw(OSError("injected"))
        trace.emit("ws_frame_send_done", mono_ns=2, direction="up")
        await asyncio.sleep(0.05)
        # The writer is failed; emit stays non-raising and close is safe.
        trace.emit("ws_frame_send_done", mono_ns=3, direction="up")
        await trace.close()

    asyncio.run(run())


def test_writer_close_drains_empty_queue_without_timeout(tmp_path):
    async def run():
        trace = GatewayTrace(str(tmp_path), identity={})
        trace.emit("connection_open")
        await asyncio.sleep(0.06)
        # The old sentinel handling slept until the one-second timeout when
        # the writer had already drained its queue before close().
        await asyncio.wait_for(trace.close(), timeout=0.3)
        assert trace._writer_task.done()
        records = [json.loads(line) for line in trace._path.read_text().splitlines()]
        assert records[-1]["event"] == "trace_summary"

    asyncio.run(run())


def test_trace_loss_and_storage_cap_are_explicit(tmp_path, monkeypatch):
    import gateway_modules.network_trace as module
    monkeypatch.setattr(module, "QUEUE_SIZE", 2)
    monkeypatch.setattr(module, "MAX_SESSION_BYTES", 4096)

    async def run():
        trace = GatewayTrace(str(tmp_path), identity={"trace_id": "loss-test"})
        for n in range(10):
            trace.emit("frame", mono_ns=n)
        await trace.close()
        rows = [json.loads(line) for line in trace._path.read_text().splitlines()]
        assert rows[-1]["dropped_events"] == 8
        assert rows[-1]["events_attempted"] == 10
        assert trace._path.stat().st_size <= module.MAX_SESSION_BYTES

        trace = GatewayTrace(str(tmp_path), identity={"trace_id": "cap-test"})
        for n in range(80):
            trace.emit("frame", mono_ns=n)
            await asyncio.sleep(0.001)
        await trace.close()
        rows = [json.loads(line) for line in trace._path.read_text().splitlines()]
        assert rows[-1]["capped_events"] > 0
        assert trace._path.stat().st_size <= module.MAX_SESSION_BYTES

    asyncio.run(run())
