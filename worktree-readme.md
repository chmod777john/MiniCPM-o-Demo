# 1108-pre-merge Demo integration

- Created: 2026-11-08 UTC.
- Base branch: `1108-pre-merge`, initially identical to `integration/demo-adapter-fc-unified-materials-20261106`.
- Base commit: `aa0e59b38c7ca74bf8c3d9c71d0148f9a75a85fb`.
- Owner: root.
- Purpose: integrate qualified staged TP loading and package configuration for the A100 deploy/EA and PRO5000 LIS/MAP candidate release.
- Allowed scope: Demo loading, startup configuration, packaging contracts and deployment documentation. HF sources and existing services are not edited by this worktree.
- Handoff: committed `1108-pre-merge` SHA and release evidence in `/user/weihongliang/analysis-runs/20261108-pre-merge-release`.

## 2026-11-30 FC slice support candidate

- Created from detached deployment baseline `3ebaca91fa84cb132c3b3f135fa738469ee92107`.
- Candidate branch: `demo-adapter-fc-fc-slice-20261130`.
- Purpose: pass FC Omni `max_slice_nums` through schema, runtime, backend, Unified View and resume replay.
- Scope: FC parameter plumbing only. No deployment, no-FC or unrelated UI changes.
