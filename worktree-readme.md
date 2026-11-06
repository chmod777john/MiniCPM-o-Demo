# Unified instrumentation / platform / accel adapter candidate

- Created 2026-11-06 UTC from remote `codehub/demo-adapter-fc` at `dd208705551e1ad0d7660ff8a263ea86f5b9a17f`.
- Branch: `integration/demo-adapter-fc-unified-materials-20261106`.
- Owner: `/root/unified_materials_hf_accel`; deployment owned separately by root's designated operator.
- Purpose: preserve current mainline, integrate Gateway/Worker instrumentation and EA/LIS dedicated publisher compatibility, and align public initialization/config with accel package isolation + A100 single configuration.
- Scope: Demo Gateway/Worker/backend trace, thin transport, one Worker endpoint, configurable session recording, FC queue/WAV correctness, and public accel deploy adapter. No Jemio edits, EPP implementation, or live deployment changes.
- Material candidates: HF `fc=528cb102`; accel `accel/package-isolation-20261103=551480d`.
- Sources: diagnostic snapshot `129045d5`, EA native info `bf25b519`, LIS dedicated model patches `4942e971` + `29bc7ffd`, deploy adapter `b86bfd86`; thin transport `31bde672` / `29ced479` / `de68633c`; queue `f02585c7`, WAV `40d88024`.
- Validation evidence: `/user/weihongliang/analysis-runs/20261106-unified-materials-three-channel/demo/`; CPU checks only until explicitly recorded otherwise.
- Handoff: exact Git commit and source manifest; do not push or modify formal branch.
