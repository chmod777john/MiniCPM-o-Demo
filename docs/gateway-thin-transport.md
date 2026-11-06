# O5 Gateway / Worker transport contract

Candidate: `integration/demo-adapter-fc-unified-materials-20261106`. This is a
composition of current mainline, diagnostics, thin transport and accel adapters.
It does not implement EPP or modify the LIS control plane.

## Service boundary

The Gateway owns model discovery, Worker registration/health/draining, FIFO
scheduling, session limits and transparent forwarding. It does not serve HTML,
frontend assets, presets, application tools or a documentation site. Application
pages belong to `demo_server.py` or the separate Jemio service.

Public APIs:

- `WS /v1/realtime?model=<model-id>&mode=chat|audio|video|omni`
- `GET /v1/models`
- `GET /v1/info` for native single-model EA discovery
- Historical `WS /e/<endpoint>/v1/realtime` and `GET /e/<endpoint>/v1/info` remain.

`model` selects the pool; URL `mode` supplies admission/scheduling information.
Every mode connects to the same Worker route, `/v1/realtime`. The original query
parameters are preserved; absent trace/connection identity fields may be added
to that transport context. The default relay preserves both text bytes and
binary WS frames without rewriting Worker business fields. Diagnostic and
recording code may parse side copies of a frame but cannot change forwarding.

The Gateway can produce `session.queued`, `session.queue_update`,
`session.queue_done`, `error`, and `session.closed` for its own queue, timeout or
draining events. These are distinguishable from relayed Worker frames.

One historical, explicitly enabled compatibility feature is an exception:
`ordinary_reconnect=1` retains the backend connection and adds transport token
fields to `session.created`. This feature is not used to define the default
raw/EA/MAP contract. It remains opt-in; removing it requires a separate decision.

## Worker protocol

The first text message must be `session.init` with an object `payload`. The
Worker reconciles `payload.mode`, `payload.input_mode`, and URL `mode`, rejecting
contradictory turn-based/full-duplex declarations. It maps public spellings to
the backend runtime internally. Gateway does not fill `input_mode`, rename an
API or modify `session.created` model fields.

Public clients specify URL `mode=chat|audio|video`; the Worker derives backend
runtime mode and `input_mode="audio"` or `input_mode="omni"`. Repeating input
mode in the public payload is unnecessary. Historical payload mode/input_mode
fields remain accepted when consistent with the URL; an audio/video conflict
ends with `input_mode_error` before backend creation. The historical URL `omni`
alias and direct payload-only Worker clients remain compatible.

For FC, the client still supplies `protocol_version="5"` and its FC enablement
and business settings in `session.init.payload`. Protocol 5 video uses one
frame per 1-second input unit. Prompt, tool and
generation fields remain inside `session.init.payload`. Existing iter1275
quality scheduling and legacy TTS pad semantics must be kept in deployment
profiles; this candidate does not silently switch to the iter500 defaults.

The Worker admits one stateful session. The admission reservation covers reading
the first init so concurrent requests cannot initialize the same slot. Invalid
init, timeout, busy rejection and disconnect release owned resources. Closing
cleans the runtime and trace before the slot is reused. `/health` continues to
report loading/idle/busy/duplex and capabilities. Worker failure ends its session;
this contract does not migrate state.

## Discovery, recording and correlation

`/v1/info` requires exactly one advertised catalog model and uses that model's
actual pool, Worker status and draining state. It removes deployment path fields.
Multi-model publishers use `/v1/models`. API-only mode allows both discovery APIs.

Dedicated LIS compatibility is explicit: `GATEWAY_SINGLE_MODEL_ID` may bind an
otherwise identity-free legacy registration to the deployment's model name;
conflicts are rejected. `GATEWAY_ALLOW_SINGLE_MODEL_DEFAULT=1` can accept a missing
model only when exactly one catalog model exists. An explicitly wrong model is
never redirected. Neither switch alters a business frame.

Raw session recording is optional. Its root precedence is `--session-dir`,
`O5_SESSION_DATA_DIR`, config `recording.dir`, then `data/sessions`. Each session
gets its own directory. Files are local unless the deployment mounts persistent
storage; configurable paths do not themselves provide persistence.

`O5_NETWORK_TRACE_DIR` separately enables bounded, payload-free, asynchronous
Gateway/Worker/backend traces. Each node records monotonic local boundaries and
its downstream send/receive boundaries. Trace identity stays out of strict
business schemas. Session ID, connection, input ID and unit index support joins
when intermediaries discard optional URL trace fields. Trace files finish with
explicit loss/cap summaries; missing terminal summaries mean incomplete evidence.

## External entry points

EA registration/discovery and MAP browser authentication stay platform concerns.
MAP currently selects its endpoint by `model`, allows `mode=chat/audio/video`,
and drops arbitrary query parameters while preserving WS business frames.
Keeping URL `model`/`mode` and payload-owned business settings is compatible with
that behavior. Direct browser LIS cannot set an arbitrary Bearer header; CDP
header injection is diagnostic evidence, not a general browser auth solution.

CPU regression proves contract and lifecycle behavior with loopback fake peers.
It does not prove image startup, GPU correctness, sandbox operation or actual
raw/EA/MAP browser acceptance. See [material evidence](unified-materials-20261106.md).
