# EA 四 Worker 回放验收

本目录保存 2026-11-10 的脱离媒体的汇总与验收证据；全部 HTML、原始协议日志和人评媒体保留在实验目录。

- 实验目录：`/user/weihongliang/analysis-runs/20261110-ea-four-worker-cadence-benchmark/`
- 入口：实验目录的 `final-index.html`，链接首轮 100 份会话报告和一份独立补跑。
- 结果与口径：[FINAL_REPORT.md](FINAL_REPORT.md)；具体耗尽与恢复时间：[GAP_STORIES.md](GAP_STORIES.md)。
- 首轮 4 路并发，100/100 正常完成，14,640 units 全部提交；播放/网络/严格推理细分证据分别 100/99/98。
- 前置小样首轮一次建连失败保留；第二轮四路完成后才启动正式 100 条。补跑与首轮分开。
- Root 独立核对了 100 个不同源会话/新会话、所有提交数、逐条断裂数组与汇总、四个 Worker 分配及冻结脚本 hash；又经实时 EA API 确认 token28 并发恢复 0、原服务 healthy 且 4/4 空闲。

`final-freeze-manifest.json` 的路径相对于原实验目录；后处理脚本原样归档在 `scripts/session_cadence_replay/`，媒体和逐会话 HTML 未复制进 Git。实际分析使用的 Jemio diagnostics 版本和源码 hash 见 `diagnostics-provenance.json`。
