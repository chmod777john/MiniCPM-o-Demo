import json
from unittest.mock import AsyncMock

import pytest

from runtime.backend_client import RemoteBackendSession
from gateway_modules.worker_backend_trace import LocalNetworkTrace


@pytest.mark.asyncio
async def test_backend_terminal_event_finalizes_recorder_without_explicit_close(tmp_path):
    session = RemoteBackendSession(base_url="http://unused", mode="full_duplex")
    session._ws = AsyncMock()
    terminal = {"type": "session.closed", "session_id": "s1", "reason": "finished"}
    session._ws.recv.return_value = json.dumps(terminal)
    trace = LocalNetworkTrace("worker_backend", "t1", str(tmp_path))
    session._trace = trace
    assert await session.pull() == terminal
    assert session._trace is None
    rows = [json.loads(line) for line in next((tmp_path / "worker_backend").glob("*.jsonl")).read_text().splitlines()]
    assert rows[-1]["event"] == "trace_summary"
    assert rows[-1]["dropped_events"] == 0
    assert sum(row["event"] == "connection_close" for row in rows) == 1
    await session.close()
    await session.aclose()
    session._ws = None
    assert len(list((tmp_path / "worker_backend").glob("*.jsonl"))) == 1
