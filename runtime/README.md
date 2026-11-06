# Runtime Layer

This package is the worker-local boundary between transport handlers and model
backends.

## Current Shape

The worker exposes one realtime endpoint for turn-based chat and duplex requests:

- `/v1/realtime`：公开 URL `mode=chat/audio/video`；Worker 推导内部运行模式与 input_mode，并检查兼容 payload 声明一致，历史无 URL 客户端仍可用 payload 模式。

Public clients may enter through the Gateway at `/v1/realtime`. After Worker
assignment, the Gateway forwards realtime frames without splitting chat/duplex
Worker APIs or translating payloads. URL mode still controls admission and
scheduling; the Worker resolves and validates the runtime mode internally.

Inside the worker, duplex sessions flow through:

```text
worker.py WebSocket handler
  -> RuntimeManager
  -> DuplexSessionRuntime
  -> DuplexBackendAdapter
  -> PyTorch model methods (or future C++/SGLang/vLLM adapters)
```

Gateway worker scheduling now also has a small capability contract.  Worker
health responses report capabilities such as `chat`, `streaming`,
`audio_duplex`, and `omni_duplex`; `WorkerPool` keeps these on
`WorkerConnection` and only assigns a request to an idle worker that advertises
the required capability.  Existing workers default to all capabilities, so this
is a compatibility-preserving boundary for future specialized runtimes.

## Responsibilities

### worker.py

- Host the unified Worker realtime WebSocket endpoint.
- Parse worker runtime protocol messages.
- Own worker process state and expose health/status endpoints.
- Delegate inference lifecycle to runtime/backend boundaries.

### RuntimeManager

- Own worker-local runtime instances by session id.
- Close runtimes on session end or worker shutdown.

### DuplexSessionRuntime

- Own per-session inference lifecycle.
- Convert one input frame into backend prefill/generate work.
- Manage deferred finalize internally.
- Drain finalize before stop/cleanup.

### BackendAdapter

- Hide backend-specific execution mechanics.
- PyTorch may need explicit finalize.
- C++ may treat finalize as a no-op and produce audio asynchronously.
- Future backends should satisfy the same adapter contract.

## Design Rule

`finalize`, KV-cache edits, prompt-cache artifacts, and backend-specific stream
mechanics should not leak into gateway or scheduler code.  They belong inside
runtime/backend boundaries.
