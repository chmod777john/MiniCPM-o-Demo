# Session cadence replay

This snapshot runs recorded FC-v5 sessions against an existing EA service, caps concurrent sessions at four, and renders one predicted-playback HTML per session with Jemio diagnostics. It changes neither model-service configuration nor source cases.

## Inputs

Provide a selection JSON with `manifest`, `service_run`, `ea_url`, `pilot_case_ids`, and `full_case_ids`. The manifest is JSONL keyed by `case_id`; each case supplies `session_id`, `session_dir`, `stream_path`, and ordered `inputs` containing `input_id`. `stream_path` contains protocol `frame` records; source media references are relative to `session_dir`. The runner preserves session initialization, sends one input per second, and receives concurrently. External tools only use historical exact name/arguments fixtures; missing fixtures are counted. `show_card` receives a local acknowledgement.

Use an existing project venv with `aiohttp`. Supply the EA credential through `--api-key-file`; no key is archived here. Configure that key to permit the requested concurrency through your existing EA management process, and restore any temporary setting after the run.

```sh
python phase_driver.py --selection /path/selection.json --phase pilot --out-dir /path/pilot --api-key-file /private/key
python phase_driver.py --selection /path/selection.json --phase full --out-dir /path/full --api-key-file /private/key
```

Do not reuse an existing output directory. Keep failed attempts and use a new directory for retries. The driver caps replay at four sessions and generates reports and an index as cases finish. For an individual report:

```sh
python report_adapter.py /path/case --diagnostics /path/jemio/playground/diagnostics --out /path/case/report.html
python build_index.py /path/phase
```

`report_adapter.py` defaults to the tested Jemio worktree and deployment paths recorded in its source. Session metadata overrides native Gateway/Worker/model trace paths. A different Jemio checkout can be selected explicitly for standalone generation. The phase driver uses the adapter default.

## Meaning of the results

Observed evidence consists of API monotonic send/receive times, exact output audio sample lengths, and matching native Gateway/Worker traces. Playback scheduling is predicted using the frontend 200ms initial prebuffer, turn handling and interruption policy. No browser WebAudio or speaker output is observed. Only a gap greater than 10ms within a continuous SPEAK segment counts as an underflow; natural listen/turn boundaries are listed separately.

Network time is the client input-to-response span minus the corresponding Gateway span. In this experiment the client was a Cybertron langfang_train CPU Job, so it measures that route through EA to Gateway. It cannot be generalized to all user locations. Worker queue waits and processing to the selected output are shown separately. Model cost fields can overlap and must not be summed.

Failures and incomplete evidence have unknown underflow results. Aggregates include only sessions passing the complete-evidence gate. The index links per-session HTML and exports CSV/JSON.

## Recorded validation

Experiment: `/user/weihongliang/analysis-runs/20261110-ea-four-worker-cadence-benchmark/`.
Pilot-r2 Job 1539343 completed four cases, all unit commits and four reports with `evidence_ready=true`. Gateway logs identified four different Worker hosts, with all four sessions overlapping for 47.70s. First pilot Job 1539246 had one connection failure; its artifacts remain intact. Full Job 1539367 was then started for 100 distinct cases, maximum concurrency four. Final full-run results are recorded separately after completion.

## Final summary and evidence coverage

The added postprocessing snapshots keep playback, network and strict runtime coverage separate. Complete client audio can still reconstruct playback when a native trace is capped. A retry is listed separately and never replaces the first run's timing distribution.

```sh
python audit_longest_paths.py /path/run/full
python finalize_results.py /path/run/full /path/run/evidence-r1 --run-dir /path/run
```

The run directory contains `selection.json`, the original per-case artifacts and the saved deployment/credential-restoration metadata. Omit the retry directory argument if there was no retry. The finalizer emits `final-index.html`, `FINAL_REPORT.md`, `GAP_STORIES.md`, `final-results.json` and `final-cases.csv`.

The 100-case first run completed all 14,640 units and generated 100 HTML reports. Playback/network/strict runtime coverage was 100/99/98; the separate retry recovered the missing Gateway evidence. See [the acceptance record](../../docs/diagnostics/ea-four-worker-cadence-20261110/README.md) for results, provenance and cleanup. The original frozen replay-code checksums remain in `snapshot.json`; the later postprocessing snapshot is recorded in the acceptance directory's `final-freeze-manifest.json`.
