# API replay cadence adapter

Owner: `ea_replay_cadence_reports`; only `report_adapter.py` and this note are owned here. No model/service/GPU changes, no package installation.

Run:

```bash
python report_adapter.py CASE_DIR --out CASE_DIR/report.html
```

Outputs `report.html`, full `report.json`, and compact `report.summary.json`. Uses the existing Jemio analyzer, runtime joiner and interactive HTML at `DEFAULT_DIAGNOSTICS` (override `--diagnostics PATH`). Only the adapter directory is changed; no product worktree edits.

Input: `session.json` with `session_id`, optional `source_session_id`, `case_id`, `gateway_trace_dir`, `worker_trace_dir`, `model_trace_dir`, and `output_audio_sample_rate` (raw protocol float32 defaults to 24000 Hz). `client-events.jsonl` lines have `kind`, process-relative monotonic `t_ms`, `wall_ms`, complete protocol `frame`. Every `input.append` needs a unique `input.input_id` or top-level `input_id`; retain all response `input_id`, `unit_index`, `kind`, `reason` metadata. `@blob/foo` resolves to `CASE_DIR/blob/foo`; payload is measured from WAV header + actual payload or actual raw float32 byte count. A terminal `kind: close` is needed for safe ordinal joining. Record protocol/client errors. No timestamp subtraction across machines.

Playback is **API prediction, never observed Browser/WebAudio**. Ported from `shared/core/audio-player.js` and FC controller lines 1643–1660: first chunk waits 200 ms; `listen`/`turn_eos` ends the turn and flushes pending startup audio early; queued audio continues draining; a new turn only restarts prebuffer when old playback has depleted; only explicit interrupt clears audio. Decode, resampling, timer/event-loop/device overhead are assumed zero. Every generated native-shaped playback event carries prediction provenance. Adapted browser-shaped events exist only inside the analyzer and are not presented as native browser captures.

The native graph retains all internal schedule gaps. Summary `predicted_underflow_*` counts only gaps >10 ms within the same continuous SPEAK segment; natural listen/turn/reset gaps are separate. First startup and final trailing silence are excluded. Silence inside audio content is not measured. `network` = API client input→response span − same Gateway span. Native Worker stages/waits are clipped to that output; model `units_info.cost_*` are separately shown and never summed (they may overlap) or substituted for early-output spans.

`evidence_ready` is a conservative data gate: measured audio exists, client closed without recorded errors, native Gateway/Worker traces are terminally complete, response ordinal counts agree, and all measured audio has latency + runtime joins. This gate says the evidence is usable, not that underflow performance passed. Root decides whether the pilot permits the 100-case run.

Offline synthetic probe passed: `/tmp/ea-cadence-offline-yg6o3ur2/` has a full HTML/JSON output from three actual 24 kHz float32 byte payloads (3000 ms total). The same SPEAK segment contains one 200 ms predicted underflow; a later listen boundary creates one separately classified natural gap. With no Gateway/Worker files, `evidence_ready=false`, as required. This is only an adapter/policy probe, not model or browser evidence. Root owns experiment data, Git commit and final acceptance.

First real pilot reports generated under `pilot/CASE_ID/report.{html,json}` and `report.summary.json`. Native terminal Gateway and runtime logs joined all measured audio: `101-zh-MB` 24/24 chunks, `18-zh` 19/19, `54-en` 18/18; all three `evidence_ready=true`, `response_counts_equal=true`, model trace unit counts 59/68/75 agree with completed input counts. Continuous-SPEAK predictions respectively show 5 gaps / 1075.877 ms, 4 / 416.747 ms, 4 / 696.722 ms. Natural/reset gaps are excluded. `51-zh` failed before session creation with upstream_unavailable; its report preserves failure and has `evidence_ready=false`, `prediction_complete=false`, underflow metrics null. This pilot proves usable evidence for three successful API sessions; it does not prove four successful concurrent sessions or observed browser smoothness. Root will run a separate four-success pilot before the 100-case stage.
