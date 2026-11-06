"""Regression for FC audio queue ownership handoff."""

from __future__ import annotations

import asyncio

import pytest

from py_backend.fc_duplex_runtime import FcDuplexSessionRuntime


class _Backend:
    pass


async def _send(*args, **kwargs):
    return None


@pytest.mark.asyncio
async def test_enqueue_restores_owner_after_previous_consumer_exits(monkeypatch) -> None:
    runtime = FcDuplexSessionRuntime(
        session_id="queue-handoff",
        backend=_Backend(),
        send=_send,
    )
    runtime._non_spoken_scheduling = "quality"
    processed: list[str] = []

    async def process(payload):
        processed.append(str(payload["input_id"]))

    monkeypatch.setattr(runtime, "_process_audio_payload", process)
    old_worker = asyncio.create_task(asyncio.sleep(0.01))
    runtime._queue_worker = old_worker

    # Hold the handoff lock so enqueue cannot inspect the old consumer until
    # that consumer has definitely exited.  The second lookup under the lock
    # must then create a new owner for the already queued input.
    await runtime._queue_lock.acquire()
    enqueue = asyncio.create_task(runtime.enqueue_audio_input({
        "input_id": "unit_001",
        "audio": "AAAA",
        "sample_rate": 16000,
    }))
    await asyncio.sleep(0)
    assert not enqueue.done()
    await old_worker
    runtime._queue_lock.release()

    await asyncio.wait_for(enqueue, timeout=1)
    for _ in range(20):
        if processed:
            break
        await asyncio.sleep(0)
    assert processed == ["unit_001"]
    for _ in range(20):
        if runtime._queue_worker is None:
            break
        await asyncio.sleep(0)
    assert runtime._queue_worker is None
    assert runtime._input_queue.empty()
